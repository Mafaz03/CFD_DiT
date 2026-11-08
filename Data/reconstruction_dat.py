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


# ============================================================
# COMSOL DAT FILES -> CSV CONVERSION
# ============================================================

file_paths = ["Data/re_full.dat", "Data/re_06_hori.dat", "Data/re_06_verti.dat", "Data/re_rand.dat"]
output_dirs = [Path("Data/Problems/re_full"), Path("Data/Problems/re_06_hori"), Path("Data/Problems/re_06_verti"), Path("Data/Problems/re_rand")]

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


    re_values = []

    for col in df.columns:

        match = re.search(r"Re=([0-9.]+)", str(col))

        if match:

            Re = match.group(1)

            if Re not in re_values:
                re_values.append(Re)

    print("Number of Reynolds numbers:", len(re_values))



    x = df["x"].astype(float).values
    y = df["y"].astype(float).values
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

    for i in range(2, len(df.columns), 3):
        # Prevent index out of bounds if columns don't align in exact triplets at the end
        if i + 2 >= len(df.columns):
            break

        u_col = df.columns[i]
        v_col = df.columns[i + 1]
        p_col = df.columns[i + 2]

        # Extract Re from actual column name
        match = re.search(r"Re=([0-9.]+)", str(u_col))

        if match is None:
            raise ValueError(f"Could not find Re in {u_col}")

        Re = match.group(1)

        print(f"Processing Re = {Re}")

        u = _average_duplicate_values(inverse, df[u_col].astype(float).values, len(points))
        v = _average_duplicate_values(inverse, df[v_col].astype(float).values, len(points))
        p = _average_duplicate_values(inverse, df[p_col].astype(float).values, len(points))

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
