"""Verify HSE from GAMER snapshots or a previously extracted HSE profile NPZ.

Use 50 logarithmic radial bins over 1--100 kpc. Thermodynamic profiles
are volume-weighted; velocity moments are mass-weighted.
"""
import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
R_MIN, R_MAX, N_BINS = 1.0, 100.0, 50
G, KPC, MSUN = 6.67430e-8, 3.08567758149e21, 1.9885e33
# Fixed external potential parameters used in the HSE notebook/run.
A_SNFW, M_SNFW = 520.3488 * KPC, 1.9469e15 * MSUN
THERMO = {
    "density": ("g/cm**3", r"$\rho$ [g cm$^{-3}$]", r"$\Delta\rho/\rho_0$ [%]"),
    "kT": ("keV", r"$kT$ [keV]", r"$\Delta T/T_0$ [%]"),
    "pressure": ("dyn/cm**2", r"$P$ [dyn cm$^{-2}$]", r"$\Delta P/P_0$ [%]"),
}
VELOCITY = {
    "radial_velocity": r"$\langle v_r\rangle_m$",
    "rms_velocity": r"$v_{\rm rms}$",
    "radial_velocity_dispersion": r"$\sigma_r$",
}


def velocity_squared(field, data):
    return sum(data["gas", f"velocity_{a}"]**2 for a in "xyz")


def radial_velocity_squared(field, data):
    return data["gas", "radial_velocity"]**2


def profile_snapshot(path):
    import yt
    ds = yt.load(str(path))
    for name, function in (("velocity_squared", velocity_squared),
                           ("radial_velocity_squared", radial_velocity_squared)):
        ds.add_field(("gas", name), function=function, sampling_type="cell",
                     units="cm**2/s**2")
    sphere = ds.sphere(ds.domain_center, (R_MAX, "kpc"))
    sphere.set_field_parameter("bulk_velocity", ds.arr([0., 0., 0.], "km/s"))
    radius = ("index", "radius")
    kwargs = dict(n_bins=N_BINS, extrema={radius: ((R_MIN, "kpc"),
                                                   (R_MAX, "kpc"))},
                  logs={radius: True})
    thermo = yt.create_profile(sphere, radius, [("gas", f) for f in THERMO],
                               weight_field=("index", "cell_volume"), **kwargs)
    r = thermo.x.to_value("kpc")
    values = {}
    for f, (unit, _, _) in THERMO.items():
        x = thermo["gas", f].to_value(unit)
        valid = thermo.used & np.isfinite(x) & (x > 0)
        values[f] = np.where(valid, x, np.nan)

    vel = yt.create_profile(sphere, radius,
                            [("gas", f) for f in ("radial_velocity",
                             "radial_velocity_squared", "velocity_squared")],
                            weight_field=("gas", "cell_mass"), **kwargs)
    np.testing.assert_allclose(vel.x.to_value("kpc"), r)
    vr = vel["gas", "radial_velocity"].to_value("km/s")
    vr2 = vel["gas", "radial_velocity_squared"].to_value("km**2/s**2")
    v2 = vel["gas", "velocity_squared"].to_value("km**2/s**2")
    valid = vel.used & np.isfinite(vr) & np.isfinite(vr2) & np.isfinite(v2)
    valid &= (vr2 >= 0) & (v2 >= 0)
    for key, x in zip(VELOCITY, (vr, np.sqrt(np.maximum(v2, 0)),
                                  np.sqrt(np.maximum(vr2-vr**2, 0)))):
        values[key] = np.where(valid, x, np.nan)
    return r, float(ds.current_time.to_value("Myr")), values


def extract_profiles(input_dir, snapshots):
    import yt
    yt.funcs.mylog.setLevel("ERROR")
    paths = [input_dir/f"Data_{n:06d}" for n in snapshots]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing HSE snapshots: " + ", ".join(missing))
    rows, times = [], []
    reference_r = None
    for path in paths:
        print(f"Processing {path}", flush=True)
        r, t, values = profile_snapshot(path)
        if reference_r is None:
            reference_r = r
        np.testing.assert_allclose(r, reference_r)
        rows.append(values)
        times.append(t)
        print(f"  t = {t:.6g} Myr; valid density bins: "
              f"{np.isfinite(values['density']).sum()}/{N_BINS}", flush=True)
    return dict(radius_kpc=reference_r, time_myr=np.asarray(times),
                snapshot_number=np.asarray(snapshots),
                **{key: np.stack([v[key] for v in rows])
                   for key in (*THERMO, *VELOCITY)})


def validate(data):
    r = data["radius_kpc"]
    t = data["time_myr"]
    n = data["snapshot_number"]
    if (r.shape != (N_BINS,) or not np.all(np.isfinite(r))
            or not np.all(np.diff(r) > 0) or r[0] < R_MIN or r[-1] > R_MAX):
        raise ValueError("Expected 50 increasing radial bin centers in 1--100 kpc.")
    if t.ndim != 1 or not len(t) or not np.all(np.isfinite(t)):
        raise ValueError("Invalid snapshot times.")
    if n.shape != t.shape or n[0] != 0 or not np.all(np.diff(n) > 0):
        raise ValueError("Snapshots must be ordered, unique and start with Data_000000.")
    if not np.all(np.diff(t) > 0):
        raise ValueError("Snapshot times must be strictly increasing.")
    for f in (*THERMO, *VELOCITY):
        x = data[f]
        if x.shape != (len(t), N_BINS) or np.any(np.isinf(x)):
            raise ValueError(f"Invalid profile: {f}")
        if f in THERMO and np.any(np.isfinite(x) & (x <= 0)):
            raise ValueError(f"Nonpositive thermodynamic profile: {f}")
        if f in ("rms_velocity", "radial_velocity_dispersion") and np.any(x < 0):
            raise ValueError(f"Negative speed/dispersion: {f}")


def g_snfw(r_cm):
    """Positive magnitude of the fixed inward acceleration."""
    t = np.sqrt(1 + r_cm/A_SNFW)
    return (G*M_SNFW/A_SNFW**2)*(2*t+1)/(2*t**3*(t+1)**2)


def force_balance(r_kpc, rho, pressure):
    """Notebook's logarithmic pressure derivative; no differentiation over gaps."""
    r = r_kpc*KPC
    valid = np.isfinite(rho) & np.isfinite(pressure) & (rho > 0) & (pressure > 0)
    indices = np.flatnonzero(valid)
    segments = np.split(indices, np.where(np.diff(indices) != 1)[0]+1)
    gradient = np.full_like(pressure, np.nan, dtype=float)
    for idx in segments:
        if len(idx) >= 3:
            dlnp_dlnr = np.gradient(np.log(pressure[idx]), np.log(r[idx]), edge_order=2)
            gradient[idx[1:-1]] = (pressure[idx]/r[idx]*dlnp_dlnr)[1:-1]
    rhs = -rho*g_snfw(r)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = gradient/rhs
    return gradient, rhs, ratio, np.abs(ratio-1)


def derive(data):
    for f in THERMO:
        x = data[f]
        residual = np.full_like(x, np.nan)
        np.divide(x-x[0], x[0], out=residual, where=np.isfinite(x[0]) & (x[0]>0))
        data[f+"_residual_percent"] = 100*residual
    # Initial velocities are zero in this HSE run, so absolute differences
    # are meaningful; a percentage residual would divide by zero.
    for f in VELOCITY:
        data[f+"_residual_kms"] = data[f]-data[f][0]
    hse = [force_balance(data["radius_kpc"], rho, p)
           for rho, p in zip(data["density"], data["pressure"])]
    for f, x in zip(("dP_dr", "hse_rhs", "hse_ratio", "hse_error"), zip(*hse)):
        data[f] = np.stack(x)


def write_stats(data, out):
    def stats(values):
        finite = np.abs(values[np.isfinite(values)])
        if not len(finite):
            return (np.nan,)*3
        return finite.max(), finite.mean(), np.sqrt(np.mean(finite**2))
    with (out/"hse_thermodynamic_statistics.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["field", "max_absolute_deviation_percent",
                         "mean_absolute_deviation_percent", "rms_deviation_percent",
                         "final_max_deviation_percent"])
        for name in THERMO:
            x = data[name+"_residual_percent"]
            writer.writerow([name, *stats(x), stats(x[-1])[0]])
    with (out/"hse_force_balance_statistics.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["time_myr", "valid_bins", "median_error_percent",
                         "rms_error_percent", "max_error_percent", "fraction_below_1percent"])
        for t, row in zip(data["time_myr"], data["hse_error"]):
            x = row[np.isfinite(row)]
            writer.writerow([t, len(x), *( [100*np.median(x), 100*np.sqrt(np.mean(x**2)),
                             100*x.max(), np.mean(x<.01)] if len(x) else [np.nan]*4)])
    with (out/"hse_velocity_statistics.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["time_myr", *["max_abs_"+v+"_kms" for v in VELOCITY]])
        for i, t in enumerate(data["time_myr"]):
            writer.writerow([t, *[stats(data[v][i])[0] for v in VELOCITY]])


def plot_results(data):
    plt.rcParams.update({"font.family": "serif", "font.size": 12,
                         "mathtext.fontset": "stix", "legend.frameon": False})
    r, times = data["radius_kpc"], data["time_myr"]
    colors = plt.cm.viridis(np.linspace(0.05, .9, len(times)))

    def draw(ax, values, ylabel, log_y=False):
        for t, row, color in zip(times, values, colors):
            ax.plot(r, row, color=color, label=f"{t:.3g} Myr")
        ax.set(xscale="log", xlim=(R_MIN, R_MAX), ylabel=ylabel)
        if log_y:
            ax.set_yscale("log")

    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True, layout="constrained")
    for i, (f, (_, label, delta_label)) in enumerate(THERMO.items()):
        draw(axes[0,i], data[f], label, True)
        draw(axes[1,i], data[f+"_residual_percent"], delta_label)
        axes[1,i].axhline(0, color="k", ls="--", lw=.8)
        axes[1,i].set_xlabel("Radius [kpc]")
    axes[0,-1].legend(fontsize=9)
    yield "hse_thermodynamic_profiles_and_residuals.png", fig

    initial_zero = all(np.all(data[f][0][np.isfinite(data[f][0])] == 0)
                       for f in VELOCITY)
    # Avoid a redundant residual row when the initial velocities are zero.
    rows = 1 if initial_zero else 2
    fig, axes = plt.subplots(rows, 3, figsize=(13, 4*rows), sharex=True,
                             squeeze=False, layout="constrained")
    for i, (f, label) in enumerate(VELOCITY.items()):
        draw(axes[0,i], data[f], label+" [km/s]")
        axes[0,i].axhline(0, color="k", ls="--", lw=.8)
        if rows == 2:
            draw(axes[1,i], data[f+"_residual_kms"], r"$\Delta$"+label+" [km/s]")
            axes[1,i].axhline(0, color="k", ls="--", lw=.8)
        axes[-1,i].set_xlabel("Radius [kpc]")
    axes[0,-1].legend(fontsize=9)
    yield "hse_velocity_profiles.png", fig

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True, layout="constrained")
    draw(axes[0], data["hse_ratio"], r"$(dP/dr)/(-\rho g)$")
    axes[0].axhline(1, color="k", ls="--", lw=.8)
    # A log plot cannot show exact zero; retain zeros in numerical outputs.
    error = np.where(data["hse_error"]>0, data["hse_error"], np.nan)
    draw(axes[1], error, r"$|\mathcal{R}_{\rm HSE}-1|$", True)
    for ax in axes:
        ax.set_xlabel("Radius [kpc]")
    axes[-1].legend(fontsize=9)
    yield "hse_force_balance.png", fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT/"data"/"hse")
    parser.add_argument("--snapshots", nargs="+", type=int, default=[0,50,100,150,200,250,300])
    parser.add_argument("--profiles", type=Path, help="Read an existing profile NPZ instead of snapshots.")
    parser.add_argument("--output-dir", type=Path, default=ROOT/"data"/"processed"/"hse_verification")
    parser.add_argument("--figure-dir", type=Path, default=ROOT/"figures"/"hse_verification")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    if not args.show:
        plt.switch_backend("Agg")
    start = perf_counter()
    out, figs = args.output_dir, args.figure_dir
    paths = [out/x for x in ("hse_thermodynamic_statistics.csv", 
                             "hse_force_balance_statistics.csv", 
                             "hse_velocity_statistics.csv")]
    if args.profiles is None:
        paths.insert(0, out/"hse_profiles.npz")
    paths += [figs/f"hse_{name}.png" for name in ("thermodynamic_profiles_and_residuals",
              "velocity_profiles", "force_balance")]
    if not args.overwrite and any(p.exists() for p in paths):
        raise FileExistsError("Output exists; use --overwrite or a different output directory.")
    if args.profiles is not None:
        with np.load(args.profiles, allow_pickle=False) as z:
            data = {k: z[k] for k in ("radius_kpc", "time_myr", "snapshot_number", *THERMO, *VELOCITY)}
    else:
        if args.snapshots[0] != 0 or any(b<=a for a,b in zip(args.snapshots,args.snapshots[1:])):
            parser.error("--snapshots must start at 0 and be strictly increasing.")
        data = extract_profiles(args.input_dir, args.snapshots)
    validate(data)
    derive(data)
    out.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)
    if args.profiles is None:
        np.savez_compressed(out/"hse_profiles.npz", **data)
    write_stats(data, out)
    for name, fig in plot_results(data):
        fig.savefig(figs/name, dpi=300)
        if not args.show:
            plt.close(fig)
    for path in paths:
        print(f"Saved {path}")
    if args.show:
        plt.show()
    print(f"Runtime: {perf_counter()-start:.2f} s")


if __name__ == "__main__":
    main()
