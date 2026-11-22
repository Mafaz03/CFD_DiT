import pandas as pd
import numpy as np
import re
from pathlib import Path
import json
import matplotlib.tri as mtri

try:
    from Data.geometry import alpha_shape_triangulation
except ModuleNotFoundError:  # direct execution as `python Data/reconstruction_dat.py`
    from geometry import alpha_shape_triangulation


def _average_duplicate_values(inverse, values, n_unique):
    finite = np.isfinite(values)
    sums = np.bincount(inverse, weights=np.where(finite, values, 0.0), minlength=n_unique)
    counts = np.bincount(inverse, weights=finite.astype(float), minlength=n_unique)
    return np.divide(sums, counts, out=np.full(n_unique, np.nan), where=counts > 0)


def _comsol_fields_by_re(columns):
    """Map each COMSOL Re tag to its x/y/u/v/p column positions.

    COMSOL repeats x and y for every parameter value, so columns cannot be
    consumed as fixed u/v/p triplets after the first coordinate pair.
    """
    fields_by_re = {}
    for column_index, column in enumerate(columns):
        name = str(column).strip()
        match = re.search(r"\s*@\s*Re\s*=\s*([0-9.eE+-]+)\s*$", name, re.IGNORECASE)
        if match is None:
            continue

        expression = name[:match.start()].strip()
        re_value = match.group(1)
        if expression in {"x", "y"}:
            field = expression
        elif re.search(r"\bu\b", expression):
            field = "u"
        elif re.search(r"\bv\b", expression):
            field = "v"
        elif re.search(r"\bp\b", expression):
            field = "p"
        else:
            continue

        re_fields = fields_by_re.setdefault(re_value, {})
        if field in re_fields:
            raise ValueError(
                f"Multiple {field} columns found for Re={re_value}: "
                f"{columns[re_fields[field]]!r} and {column!r}"
            )
        re_fields[field] = column_index

    required_fields = {"u", "v", "p"}
    for re_value, field_indices in fields_by_re.items():
        missing = required_fields - field_indices.keys()
        if missing:
            raise ValueError(
                f"Missing {', '.join(sorted(missing))} column(s) for Re={re_value}; "
                f"recognized fields: {sorted(field_indices)}"
            )
    if not fields_by_re:
        raise ValueError("No COMSOL columns tagged with '@ Re=...' were recognized")
    return fields_by_re


# ============================================================
# COMSOL DAT FILES -> CSV CONVERSION
# ============================================================

file_paths = ["Data/inlet_outlet_1_1.dat", "Data/inlet_outlet_1_2.dat", "Data/inlet_outlet_2_1.dat", "Data/inlet_outlet_2_2.dat"]
output_dirs = [Path("Data/Problems/inlet_outlet_1_1"), Path("Data/Problems/inlet_outlet_1_2"), Path("Data/Problems/inlet_outlet_2_1"), Path("Data/Problems/inlet_outlet_2_2")]

for file_path, output_dir in zip(file_paths, output_dirs):
    comment_chars = ("%", "#", "!", "/", ";", "@")

    skip = 0
    lines = []

    with open(file_path, "r") as fh:

        for line in fh:

            stripped = line.strip()

            if stripped and stripped[0] in comment_chars:

                skip += 1

                if stripped.startswith("% x,y"):

                    print("header found")

                    stripped = stripped[2:]

                    # Header is comma separated
                    lines.append(stripped.split(","))

            elif stripped:

                # Numerical data is comma separated
                values = stripped.split(",")
                values = [float(v) for v in values]

                lines.append(values)


    if skip:
        print(f"Skipping {skip} header line(s)")


    df = pd.DataFrame(lines)

    df.columns = df.iloc[0]
    df = df[1:].reset_index(drop=True)

    print("Original COMSOL data:", df.shape)


    fields_by_re = _comsol_fields_by_re(df.columns)
    re_values = list(fields_by_re)

    print("Number of Reynolds numbers:", len(re_values))



    # The first two columns are the shared base x,y coordinates. COMSOL also
    # exports repeated x/y columns alongside each Re's u/v/p expressions.
    x = pd.to_numeric(df.iloc[:, 0], errors="coerce").to_numpy(dtype=float)
    y = pd.to_numeric(df.iloc[:, 1], errors="coerce").to_numpy(dtype=float)
    coordinate_valid = np.isfinite(x) & np.isfinite(y)
    df = df.loc[coordinate_valid].reset_index(drop=True)
    x, y = x[coordinate_valid], y[coordinate_valid]


    N = 256

    # Preserve the original aspect ratio
    x_range = x.max() - x.min()
    y_range = y.max() - y.min()

    scale = max(x_range, y_range)

    x = (x - x.min()) / scale
    y = (y - y.min()) / scale

    # Center the smaller dimension inside the [0, 1] square
    x += (1 - x_range / scale) / 2
    y += (1 - y_range / scale) / 2

    xi = np.linspace(0, 1, N)
    yi = np.linspace(0, 1, N)

    X, Y = np.meshgrid(xi, yi)

    points = np.column_stack((x, y))
    points, inverse = np.unique(points, axis=0, return_inverse=True)
    triangulation = alpha_shape_triangulation(points, alpha=3.0)

    output_dir.mkdir(exist_ok=True, parents=True)

    re_json = {}

    for Re, field_indices in fields_by_re.items():

        print(f"Processing Re = {Re}")

        u = _average_duplicate_values(
            inverse, pd.to_numeric(df.iloc[:, field_indices["u"]], errors="coerce").to_numpy(dtype=float), len(points)
        )
        v = _average_duplicate_values(
            inverse, pd.to_numeric(df.iloc[:, field_indices["v"]], errors="coerce").to_numpy(dtype=float), len(points)
        )
        p = _average_duplicate_values(
            inverse, pd.to_numeric(df.iloc[:, field_indices["p"]], errors="coerce").to_numpy(dtype=float), len(points)
        )

        U = np.ma.filled(mtri.LinearTriInterpolator(triangulation, u)(X, Y), np.nan)
        V = np.ma.filled(mtri.LinearTriInterpolator(triangulation, v)(X, Y), np.nan)
        P = np.ma.filled(mtri.LinearTriInterpolator(triangulation, p)(X, Y), np.nan)


        output = pd.DataFrame({
            "x": X.ravel(),
            "y": Y.ravel(),
            "u (m/s)": U.ravel(),
            "v (m/s)": V.ravel(),
            "p (Pa)": P.ravel(),
            "mask": (np.isfinite(U) & np.isfinite(V) & np.isfinite(P)).ravel().astype(np.uint8),
        })


        filename = f"Re_{Re}.csv"

        output.to_csv(
            output_dir / filename,
            index=False
        )

        print(f"Saved {filename}")

    print("Done.")
