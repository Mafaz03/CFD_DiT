"""Convert wide COMSOL DAT exports to per-Re, regular-grid CSV files.

Column names are parsed so exports with either shared x/y columns or an x/y
pair for every Reynolds case are handled correctly. A local-spacing alpha shape
keeps the fluid region's outer and enclosed boundaries from being filled by
the convex-hull triangulation. NaNs and excluded triangles define the CSV mask
used by ``label_boundaries.py``.

Examples:
    python Data/convert_comsol_dat.py Data/re_06_verti.dat --overwrite
    python Data/convert_comsol_dat.py --overwrite  # convert all four defaults
"""

from __future__ import annotations

import argparse
import csv
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.tri as mtri

try:
    from Data.geometry import alpha_shape_triangulation
except ModuleNotFoundError:  # direct execution as `python Data/convert_comsol_dat.py`
    from geometry import alpha_shape_triangulation


DEFAULT_INPUTS = [
    "Data/re_full.dat",
    "Data/re_06_hori.dat",
    "Data/re_06_verti.dat",
    "Data/re_rand.dat",
]
HEADER_RE = re.compile(r"^\s*([xyuvp])\s*@\s*Re\s*=\s*([0-9.eE+-]+)\s*$", re.I)


def read_comsol_table(path: Path) -> tuple[list[str], np.ndarray]:
    """Read the comma-separated COMSOL table and its ``% x,y,...`` header."""
    header = None
    rows: list[np.ndarray] = []
    with path.open("r", encoding="utf-8", errors="replace") as stream:
        for line_no, line in enumerate(stream, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("%"):
                candidate = stripped[1:].strip()
                if candidate.lower().startswith("x,y,") or candidate.lower() == "x,y":
                    header = next(csv.reader([candidate]))
                continue
            if stripped[0] in "#!/@;":
                continue
            if header is None:
                raise ValueError(f"{path}:{line_no}: numeric data found before the '% x,y,...' header")
            values = np.fromstring(stripped.replace("D", "E").replace("d", "e"), sep=",")
            if values.size != len(header):
                raise ValueError(
                    f"{path}:{line_no}: expected {len(header)} values from header, got {values.size}"
                )
            rows.append(values)

    if header is None or not rows:
        raise ValueError(f"Could not find a header and numeric rows in {path}")
    return header, np.vstack(rows)


def cases_from_header(header: list[str]) -> dict[str, dict[str, int]]:
    """Map each Reynolds number to x, y, u, v, and p column indices."""
    shared = {
        name.strip().lower(): index
        for index, name in enumerate(header)
        if name.strip().lower() in {"x", "y"}
    }
    cases: dict[str, dict[str, int]] = {}
    for index, name in enumerate(header):
        match = HEADER_RE.match(name)
        if match:
            field, re_value = match.groups()
            key = format(float(re_value), ".12g")
            cases.setdefault(key, {})[field.lower()] = index

    if not cases:
        raise ValueError("No Reynolds case columns found in the COMSOL header")
    for re_value, columns in cases.items():
        for coordinate in ("x", "y"):
            columns.setdefault(coordinate, shared.get(coordinate, -1))
        missing = {"x", "y", "u", "v", "p"}.difference(columns)
        missing.update(name for name in ("x", "y") if columns[name] < 0)
        if missing:
            raise ValueError(f"Re={re_value} is missing columns: {', '.join(sorted(missing))}")
    return cases


def normalize_coordinates(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit coordinates into [0, 1]^2 while preserving their aspect ratio."""
    x_span, y_span = float(np.ptp(x)), float(np.ptp(y))
    scale = max(x_span, y_span)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("COMSOL coordinates must span a nonzero 2D area")
    return (
        (x - x.min()) / scale + (1.0 - x_span / scale) / 2.0,
        (y - y.min()) / scale + (1.0 - y_span / scale) / 2.0,
    )


def _average_duplicate_values(inverse: np.ndarray, values: np.ndarray, n_unique: int) -> np.ndarray:
    finite = np.isfinite(values)
    sums = np.bincount(inverse, weights=np.where(finite, values, 0.0), minlength=n_unique)
    counts = np.bincount(inverse, weights=finite.astype(float), minlength=n_unique)
    return np.divide(sums, counts, out=np.full(n_unique, np.nan), where=counts > 0)


def convert_case(
    data: np.ndarray,
    columns: dict[str, int],
    grid_size: int = 256,
    alpha: float = 3.0,
) -> pd.DataFrame:
    """Interpolate one case while retaining outer and enclosed mesh boundaries."""
    x_raw = data[:, columns["x"]].astype(float)
    y_raw = data[:, columns["y"]].astype(float)
    xy_valid = np.isfinite(x_raw) & np.isfinite(y_raw)
    if xy_valid.sum() < 3:
        raise ValueError("Fewer than three finite COMSOL coordinate pairs")

    x, y = normalize_coordinates(x_raw[xy_valid], y_raw[xy_valid])
    points = np.column_stack((x, y))
    unique_points, inverse = np.unique(points, axis=0, return_inverse=True)
    if len(unique_points) < 3:
        raise ValueError("Fewer than three distinct COMSOL coordinate pairs")

    # Reuse the same Qhull triangulation for u, v, and p. Keeping each field's
    # NaNs in its values preserves the original griddata behavior at the mesh
    # boundary and around missing COMSOL samples.
    triangulation = alpha_shape_triangulation(unique_points, alpha=alpha)
    axis = np.linspace(0.0, 1.0, grid_size)
    X, Y = np.meshgrid(axis, axis)
    output = {"x": X.ravel(), "y": Y.ravel()}
    finite_fields = []
    for name, column, output_name in (
        ("u", columns["u"], "u (m/s)"),
        ("v", columns["v"], "v (m/s)"),
        ("p", columns["p"], "p (Pa)"),
    ):
        source = data[xy_valid, column].astype(float)
        field = _average_duplicate_values(inverse, source, len(unique_points))
        interpolated = mtri.LinearTriInterpolator(triangulation, field)(X, Y)
        interpolated = np.ma.filled(interpolated, np.nan)
        output[output_name] = interpolated.ravel()
        finite_fields.append(np.isfinite(interpolated))

    mask = np.logical_and.reduce(finite_fields)
    output["mask"] = mask.ravel().astype(np.uint8)
    return pd.DataFrame(output)


def convert_file(
    path: Path,
    output_root: Path,
    grid_size: int,
    overwrite: bool,
    only_re: str | None = None,
    alpha: float = 3.0,
) -> None:
    header, data = read_comsol_table(path)
    cases = cases_from_header(header)
    if only_re is not None:
        requested = format(float(only_re), ".12g")
        cases = {re_value: columns for re_value, columns in cases.items() if re_value == requested}
        if not cases:
            raise ValueError(f"Re={only_re} was not found in {path}")
    output_dir = output_root / path.stem
    planned = [output_dir / f"Re_{re_value}.csv" for re_value in cases]
    existing = [file for file in planned if file.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            f"{len(existing)} output CSV(s) already exist under {output_dir}. "
            "Use --overwrite to replace the converted Re_*.csv files."
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"{path}: {len(data):,} mesh rows, {len(cases)} Reynolds cases")
    for (re_value, columns), output_path in zip(cases.items(), planned):
        case = convert_case(data, columns, grid_size, alpha=alpha)
        # Write beside the destination and atomically replace it only once the
        # entire CSV is complete, so an interrupted run cannot leave a partial
        # Re_*.csv that looks like a valid conversion result.
        temporary_path = output_path.with_name(output_path.name + ".tmp")
        case.to_csv(temporary_path, index=False)
        os.replace(temporary_path, output_path)
        print(f"  Re={re_value}: {int(case['mask'].sum()):,}/{len(case):,} valid cells -> {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", help="COMSOL DAT files; defaults to all four Data/*.dat exports")
    parser.add_argument("--output-root", default="Data/Problems", help="Root directory for output folders")
    parser.add_argument("--grid-size", type=int, default=256, help="Output grid width and height (default: 256)")
    parser.add_argument(
        "--alpha", type=float, default=3.0,
        help="local-spacing alpha-shape threshold; lower retains tighter geometry (default: 3)",
    )
    parser.add_argument("--re", dest="only_re", help="Convert only this Reynolds case, e.g. 1291.3")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing Re_*.csv outputs")
    args = parser.parse_args()

    files = [Path(item) for item in (args.files or DEFAULT_INPUTS)]
    if args.grid_size < 2:
        parser.error("--grid-size must be at least 2")
    missing = [path for path in files if not path.is_file()]
    if missing:
        parser.error("Input DAT file(s) not found: " + ", ".join(str(path) for path in missing))
    for path in files:
        convert_file(path, Path(args.output_root), args.grid_size, args.overwrite, args.only_re, args.alpha)


if __name__ == "__main__":
    main()
