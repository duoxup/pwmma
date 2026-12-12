"""Compare complex port-1 reflection with the CST equal-bore misalignment sweep.

Run from the repository root:
    python examples/compare_cst_offset_joint.py local/cst_data/valid_misalign

CST offsets are in mm. Both vacuum-filled PEC guides have r=4.2 mm and
l=5 mm. The frequency is 26 GHz and the far port is matched.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from offset_circular_joint import joint_s, lens_projections
from threadpoolctl import threadpool_limits
from waveguides import CirWG


def read_cst(directory):
    positions = {}
    with (directory / "result_navigator.csv").open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        reader.fieldnames = [name.strip() for name in reader.fieldnames]
        for row in reader:
            run = int(row["3D Run ID"])
            if run == 0:  # The current/latest CST result aliases a numbered run.
                continue
            if run in positions:
                raise ValueError(f"Duplicate coordinate entry for run {run}")
            positions[run] = float(row["x0"]), float(row["y0"])

    cases = {}
    for run, real, imag in np.loadtxt(directory / "s-pars.txt", usecols=(0, 1, 2), ndmin=2):
        if run == 0:
            continue
        if not run.is_integer() or run not in positions or run in cases:
            raise ValueError(f"Unmatched or duplicate S-parameter run ID {run}")
        cases[int(run)] = (*positions[run], complex(real, imag))
    return cases


def port_reflections(x_mm, y_mm, orders):
    n, m, radial_order, arc_order = orders
    left = CirWG(r=4.2e-3, l=5e-3, N=n, sigma=np.inf)
    right = CirWG(r=left.r, l=left.l, N=n, x0=x_mm * 1e-3, y0=y_mm * 1e-3, sigma=np.inf)
    projections = lens_projections(left, right, m, radial_order, arc_order)
    freq = 26e9
    s11 = joint_s(projections, left.impedance_at(freq), right.impedance_at(freq))[0]
    modes = [left.mode_name_list.index(name) for name in ("TE1,1S", "TE1,1C")]
    # Each diagonal reflection traverses the input section twice.
    return s11.diagonal()[modes] * left.propagation_factor_at(freq)[modes] ** 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--orders",
        nargs=4,
        type=int,
        default=(513, 321, 36, 84),
        metavar=("PORT", "APERTURE", "RADIAL", "ARC"),
    )
    parser.add_argument("--run-ids", nargs="+", type=int, help="compute selected numbered runs")
    parser.add_argument("--output", type=Path, help="output CSV path")
    args = parser.parse_args()
    cases = read_cst(args.directory)
    selected = sorted(set(args.run_ids) if args.run_ids else cases)
    if not selected or not set(selected).issubset(cases):
        parser.error("Each requested run needs a numbered S-parameter result and coordinates.")

    rows = []
    with threadpool_limits(limits=1, user_api="blas"):
        for run in selected:
            x, y, cst = cases[run]
            s, c = port_reflections(x, y, args.orders)
            rows.append(
                (
                    run,
                    x,
                    y,
                    cst.real,
                    cst.imag,
                    s.real,
                    s.imag,
                    c.real,
                    c.imag,
                    abs(s - cst),
                    abs(c - cst),
                )
            )

    suffix = "_".join(map(str, args.orders))
    if args.run_ids:
        suffix += "_runs_" + "-".join(map(str, selected))
    path = args.output or args.directory / "comparison" / f"s11_{suffix}.csv"
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            (
                "run_id",
                "x0_mm",
                "y0_mm",
                "cst_re",
                "cst_im",
                "te11s_re",
                "te11s_im",
                "te11c_re",
                "te11c_im",
                "te11s_abs_error",
                "te11c_abs_error",
            )
        )
        writer.writerows(rows)
    print(f"{len(rows)} runs written to {path}")


if __name__ == "__main__":
    main()
