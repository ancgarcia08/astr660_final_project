"""Plot total gas mass conservation from GAMER's Record__Conservation."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
# Code time unit recorded in the HSE notebook.
UNIT_T_S = 3.15569252e17
GYR_S = 365.25*86400*1e9


def read_record(path):
    with path.open() as f:
        for line in f:
            columns = line.lstrip().lstrip("#").split()
            if line.lstrip().startswith("#") and {"Time", "Mass_Gas"} <= set(columns):
                break
        else:
            raise ValueError("Cannot find GAMER Time and Mass_Gas header columns.")
    rows = np.loadtxt(path, comments="#", usecols=(columns.index("Time"),
                     columns.index("Mass_Gas")), ndmin=2)
    t, mass = rows.T
    if (len(t) < 2 or not np.all(np.isfinite(rows)) or np.any(mass <= 0)
            or np.any(np.diff(t)<0)):
        raise ValueError("Invalid conservation record: require ordered times and positive masses.")
    return t, mass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", type=Path, default=ROOT/"data"/"hse"/"Record__Conservation")
    parser.add_argument("--time-unit-s", type=float, default=UNIT_T_S)
    parser.add_argument("--output-dir", type=Path, default=ROOT/"data"/"processed"/"hse_verification")
    parser.add_argument("--figure-dir", type=Path, default=ROOT/"figures"/"hse_verification")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    if not np.isfinite(args.time_unit_s) or args.time_unit_s <= 0:
        parser.error("--time-unit-s must be positive and finite.")
    if not args.show:
        plt.switch_backend("Agg")
    start = perf_counter()
    csv_path = args.output_dir/"hse_mass_conservation.csv"
    fig_path = args.figure_dir/"hse_mass_conservation.png"
    if not args.overwrite and (csv_path.exists() or fig_path.exists()):
        raise FileExistsError("Output exists; use --overwrite.")
    time, mass = read_record(args.record)
    time_gyr = time * args.time_unit_s / GYR_S
    delta = 100*(mass/mass[0]-1)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.figure_dir.mkdir(parents=True, exist_ok=True)
    np.savetxt(csv_path, np.column_stack([time_gyr, mass, delta]), delimiter=",",
               header="time_gyr,mass_code,relative_mass_deviation_percent", comments="")
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix", "font.size": 12})
    fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
    ax.plot(time_gyr, delta)
    ax.axhline(0, color="black", ls="--", lw=.8)
    ax.set(xlabel="Time [Gyr]", ylabel=r"$\Delta M_{\rm gas}/M_{\rm gas,0}$ [%]")
    fig.savefig(fig_path, dpi=300)
    print(f"Maximum absolute mass deviation: {np.max(np.abs(delta)):.6g}%")
    print(f"Saved {csv_path}\nSaved {fig_path}")
    if args.show:
        plt.show()
    plt.close(fig)
    print(f"Runtime: {perf_counter()-start:.2f} s")


if __name__ == "__main__":
    main()
