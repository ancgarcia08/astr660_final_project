"""Analyze filtered GAMER NPZ files and reproduce turbulence figures.

Default: analyze filtered fields, save compact results and plot them.
--plot-only: regenerate figures from saved compact NPZ files without
the original filtered data. Requires NumPy and Matplotlib only.

Scientific calculations and plotting follow general_science.ipynb,
cells 164–171. All statistics use the spherical analysis mask.
"""
import argparse
import csv
from pathlib import Path
import time

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from mpl_toolkits.axes_grid1 import ImageGrid

KPC = 3.08567758149e21
GYR = 3.15569252e16
FIELDS = ("original_speed", "bulk_speed", "turbulent_speed")
SNAPSHOTS = [170, 260, 480]
ROOT = Path(__file__).resolve().parents[2]


TITLES = ["Total speed", "Bulk speed", "Turbulent residual speed"]
FIGURES = ["velocity_decomposition.png", "radial_rms_profiles.png",
           "kinetic_energy_comparison.png"]


def analyze_snapshot(source, number, n_bins=20):
    """Return small arrays and scalar diagnostics for one filtered snapshot."""
    with np.load(source, allow_pickle=False) as d:
        for key, expected in {"axis_order": "xyz", "length_unit": "cm",
                              "velocity_unit": "cm/s", "density_unit": "g/cm**3",
                              "time_unit": "s", "analysis_geometry": "sphere",
                              "filtering_scale_unit": "cell"}.items():
            if str(d[key]) != expected:
                raise ValueError(f"{source}: unexpected {key}")
        if int(d["snapshot_number"]) != number:
            raise ValueError(f"{source}: snapshot number mismatch")

        rho = d["density"]
        mask = d["analysis_mask"].astype(bool)
        h = d["cell_size_cm"]
        center = d["analysis_center"]
        left = d["grid_left_cm"]
        right = d["grid_right_cm"]
        core = float(d["core_radius"]) / KPC
        if (rho.ndim != 3 or mask.shape != rho.shape or not mask.any()
                or h.shape != (3,) or not np.all(np.isfinite(h) & (h > 0))
                or not np.isfinite(core) or core <= 0
                or not np.allclose(right-left, np.array(rho.shape)*h,
                                   rtol=1e-9, atol=0)
                or not np.all(np.isfinite(rho[mask]) & (rho[mask] > 0))):
            raise ValueError(f"{source}: invalid grid or density")

        # Central y-normal layer, with z horizontal and x vertical (jets).
        # Retain the enclosing square exactly as in the original notebook.
        iy = rho.shape[1] // 2
        left_kpc = (left-center)/KPC
        right_kpc = (right-center)/KPC
        extent = [left_kpc[2], right_kpc[2], left_kpc[0], right_kpc[0]]
        coords = [(left[i]-center[i] + (np.arange(rho.shape[i])+0.5)*h[i])/KPC
                  for i in range(3)]
        x, y, z = np.meshgrid(*coords, indexing="ij", sparse=True)
        radius = np.sqrt(x*x + y*y + z*z)
        bins = np.linspace(0, core, n_bins+1)
        r_mid = (bins[:-1]+bins[1:])/2

        profiles = np.full((2, 3, n_bins), np.nan)
        slices = []
        for j, field in enumerate(FIELDS):
            speed = d[field]
            if speed.shape != rho.shape or not np.all(np.isfinite(speed[mask])):
                raise ValueError(f"{source}: invalid {field}")
            slices.append(speed[:, iy, :].copy()/1e5)
            for i in range(n_bins):
                shell = mask & (radius >= bins[i]) & (radius < bins[i+1])
                if shell.any():
                    v2 = (speed[shell]/1e5)**2
                    profiles[0, j, i] = np.sqrt(np.mean(v2))
                    profiles[1, j, i] = np.sqrt(np.average(v2, weights=rho[shell]))
            del speed

        # Integrate within the spherical science region, not the whole cube.
        mass = rho[mask] * np.prod(h)
        v = d["original_velocity"][:, mask]
        b = d["bulk_velocity"][:, mask]
        u = d["turbulent_velocity"][:, mask]
        energy = np.array([
            0.5*np.sum(mass*np.sum(w*w, axis=0)) for w in (v, b, u)
        ] + [np.sum(mass*np.sum(b*u, axis=0))])
        delta = energy[0]-sum(energy[1:])
        relative_error = abs(delta)/energy[0] if energy[0] > 0 else np.nan
        if not np.isclose(energy[0], sum(energy[1:]), rtol=1e-10,
                          atol=1e-10*np.max(np.abs(energy))):
            raise ValueError(f"{source}: energy reconstruction failed")
        del v, b, u

        conv = d["convergence_masks"]
        if conv.shape != (3,)+rho.shape:
            raise ValueError(f"{source}: invalid convergence mask")
        n_total = int(mask.sum())
        n_converged = int(np.count_nonzero(mask & conv.all(axis=0)))
        scales = d["filtering_scales"]
        if scales.shape != conv.shape or not np.allclose(h, h[0]):
            raise ValueError(f"{source}: invalid scales or noncubic grid")
        return dict(
            snapshot_number=number, time_gyr=float(d["time"])/GYR,
            core_radius_kpc=core, extent_kpc=extent,
            slice_y_kpc=coords[1][iy], slice_axis="y", horizontal_axis="z",
            vertical_axis="x", speed_slices_kms=np.stack(slices),
            fields=FIELDS, weighting=str(d["weighting"]),
            radius_kpc=r_mid, radial_edges_kpc=bins,
            rms_kms=profiles, rms_weightings=["volume", "mass"],
            energy_erg=energy, energy_components=["total","bulk","turbulent","cross"],
            energy_reconstruction_relative_error=relative_error,
            total_cells=n_total, converged_cells=n_converged,
            unconverged_cells=n_total-n_converged,
            unconverged_percent=100*(n_total-n_converged)/n_total,
            mean_filtering_radius_kpc=float(scales[:, mask].mean()*h[0]/KPC),
            level=int(d["level"]),
        )


def set_style():
    plt.style.use("default")
    plt.rcParams.update({
        "font.family": "serif", "font.size": 13, "mathtext.fontset": "stix",
        "axes.titlesize": 15, "axes.labelsize": 15, "axes.linewidth": 1.2,
        "axes.labelpad": 6, "lines.linewidth": 1.5, "lines.markersize": 5,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.minor.visible": True, "ytick.minor.visible": True,
        "xtick.labelsize": 13, "ytick.labelsize": 13,
        "xtick.major.size": 6, "ytick.major.size": 6,
        "xtick.minor.size": 3, "ytick.minor.size": 3,
        "legend.fontsize": 12, "legend.frameon": False,
        "savefig.dpi": 300, "savefig.bbox": "tight",
        "savefig.facecolor": "white",
    })


def velocity_maps(results, vmin=1, vmax=1e4):
    n = len(results)
    fig = plt.figure(figsize=(11, max(3.8, 10*n/3)))
    grid = ImageGrid(fig, 111, nrows_ncols=(n, 3), axes_pad=0,
                     share_all=True, cbar_location="right", cbar_mode="single",
                     cbar_size="3%", cbar_pad=0.08)
    norm = LogNorm(vmin=vmin, vmax=vmax)
    for i, d in enumerate(results):
        for j, title in enumerate(TITLES):
            ax = grid[i*3+j]
            im = ax.imshow(d["speed_slices_kms"][j], origin="lower",
                           extent=d["extent_kpc"], cmap="viridis",
                           norm=norm, interpolation="nearest")
            # True intersection of the sphere with the selected cell layer.
            core = float(d["core_radius_kpc"])
            y = float(d["slice_y_kpc"])
            radius = np.sqrt(max(0, core**2-y**2))
            ax.add_patch(plt.Circle((0,0), radius, fill=False, color="white",
                                    linestyle="--", linewidth=0.8))
            ax.tick_params(direction="in", top=True, right=True, color="white")
            if i == 0:
                ax.set_title(title)
            if j == 0:
                ax.set_ylabel(f"$t={float(d['time_gyr']):.2f}$ Gyr\n$x$ [kpc]")
            if i == n-1:
                ax.set_xlabel("$z$ [kpc]")
    half = min(float(d["core_radius_kpc"]) for d in results)/2
    grid[0].set_xticks([-half,0,half])
    grid[0].set_yticks([-half,0,half])
    grid.cbar_axes[0].colorbar(im, label=r"Speed [km s$^{-1}$]")
    return fig


def radial_profiles(results):
    fig, axes = plt.subplots(2, 3, figsize=(14,7), sharex=True,
                             sharey=True, constrained_layout=True)
    for j, title in enumerate(TITLES):
        for k, d in enumerate(results):
            for i in range(2):
                axes[i,j].plot(d["radius_kpc"], d["rms_kms"][i,j],
                               color=f"C{k%10}", linewidth=1.8,
                               label=f"$t={float(d['time_gyr']):.2f}$ Gyr")
        axes[0,j].set_title(title)
        axes[1,j].set_xlabel("$r$ [kpc]")
    axes[0,0].set_ylabel("Volume-weighted RMS\n"+r"[km s$^{-1}$]")
    axes[1,0].set_ylabel("Mass-weighted RMS\n"+r"[km s$^{-1}$]")
    for ax in axes.flat:
        ax.set_yscale("log", nonpositive="mask")
        ax.set_xlim(0, max(float(d["core_radius_kpc"]) for d in results))
        ax.grid(alpha=0.15)
    axes[0,2].legend(frameon=False)
    return fig


def kinetic_energies(results):
    fig, axes = plt.subplots(1,2,figsize=(12,5),constrained_layout=True)
    x = np.arange(len(results))
    width = 0.18
    energies = np.stack([d["energy_erg"] for d in results])
    for i,(label,color) in enumerate(zip(
            ["Total","Bulk","Turbulent residual","Cross term"],
            ["gray","tab:blue","tab:orange","tab:green"])):
        frac = np.divide(energies[:,i], energies[:,0],
                         out=np.full(len(results),np.nan),
                         where=energies[:,0]!=0)
        offset = (i-1.5)*width
        axes[0].bar(x+offset, energies[:,i]/1e60, width, color=color, label=label)
        axes[1].bar(x+offset, frac, width, color=color, label=label)
    for ax in axes:
        ax.set_xticks(x,[f"{float(d['time_gyr']):.2f}" for d in results])
        ax.set_xlabel("Time [Gyr]")
        ax.axhline(0,color="black",linewidth=0.8)
    axes[0].set_ylabel(r"Kinetic energy [$10^{60}$ erg]")
    axes[1].set_ylabel(r"$E/E_{\rm kin}$")
    axes[1].axhline(1,color="black",linestyle="--",linewidth=0.8)
    axes[0].legend(frameon=False)
    return fig


def analyze_batch(input_dir, data_dir, snapshots, bins):
    """Process one snapshot at a time; retain only compact products."""
    rows = []
    for n in snapshots:
        start = time.perf_counter()
        source = input_dir / f"filtered_{n:06d}.npz"
        path = data_dir / f"science_{n:06d}.npz"
        result = analyze_snapshot(source, n, bins)
        np.savez_compressed(path, **result)
        keys = ("snapshot_number", "time_gyr", "weighting", "total_cells",
                "converged_cells", "unconverged_cells", "unconverged_percent",
                "mean_filtering_radius_kpc", "energy_reconstruction_relative_error")
        row = {key: result[key] for key in keys}
        row.update({f"E_{key}_erg": float(value) for key, value in
                    zip(result["energy_components"], result["energy_erg"])})
        rows.append(row)
        print(f"Saved {path} ({path.stat().st_size/1024:.1f} KiB), "
              f"{time.perf_counter()-start:.2f} s", flush=True)
        print(f"  Unconverged: {row['unconverged_cells']}/{row['total_cells']} "
              f"({row['unconverged_percent']:.4f}%); "
              f"mean radius: {row['mean_filtering_radius_kpc']:.3f} kpc",
              flush=True)
    summary = data_dir / "turbulence_summary.csv"
    with summary.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {summary}", flush=True)


def load_results(data_dir, snapshots):
    results = []
    for n in snapshots:
        with np.load(data_dir / f"science_{n:06d}.npz", allow_pickle=False) as d:
            if int(d["snapshot_number"]) != n:
                raise ValueError("Snapshot number mismatch")
            results.append(dict(d))
    if len({str(d["weighting"]) for d in results}) != 1:
        raise ValueError("Do not mix filtering weightings in a single comparison.")
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir", type=Path,
                   help="Directory containing filtered_XXXXXX.npz files.")
    p.add_argument("--output-dir", "--data-dir", dest="data_dir", type=Path,
                   default=ROOT/"data"/"processed"/"turbulence",
                   help="Directory for compact science NPZ files and summary CSV.")
    p.add_argument("--figure-dir", type=Path, default=ROOT/"figures"/"turbulence")
    p.add_argument("--snapshots", nargs="+", type=int, default=SNAPSHOTS)
    p.add_argument("--bins", type=int, default=20)
    p.add_argument("--vmin", type=float, default=1)
    p.add_argument("--vmax", type=float, default=1e4)
    p.add_argument("--plot-only", action="store_true",
                   help="Use existing compact NPZ files instead of filtered fields.")
    p.add_argument("--show", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    if args.bins < 1 or len(set(args.snapshots)) != len(args.snapshots):
        p.error("Use positive bins and unique snapshot numbers.")
    if not 0 < args.vmin < args.vmax:
        p.error("Require 0 < vmin < vmax.")
    if not args.plot_only and args.input_dir is None:
        p.error("--input-dir is required unless --plot-only is used.")
    if not args.show:
        plt.switch_backend("Agg")

    t0 = time.perf_counter()
    figures = [args.figure_dir / name for name in FIGURES]
    outputs = list(figures)
    if not args.plot_only:
        sources = [args.input_dir / f"filtered_{n:06d}.npz" for n in args.snapshots]
        # Check existence, IDs and consistent weighting before writing any files.
        weightings = set()
        for n, source in zip(args.snapshots, sources):
            with np.load(source, allow_pickle=False) as d:
                if int(d["snapshot_number"]) != n:
                    raise ValueError(f"{source}: snapshot number mismatch")
                weightings.add(str(d["weighting"]))
        if len(weightings) != 1:
            raise ValueError("Do not mix filtering weightings in a single comparison.")
        outputs.extend(args.data_dir / f"science_{n:06d}.npz" for n in args.snapshots)
        outputs.append(args.data_dir / "turbulence_summary.csv")
    if not args.overwrite:
        existing = [str(path) for path in outputs if path.exists()]
        if existing:
            raise FileExistsError("Output already exists; use --overwrite or "
                                  "another directory: " + ", ".join(existing))

    if not args.plot_only:
        args.data_dir.mkdir(parents=True, exist_ok=True)
        analyze_batch(args.input_dir, args.data_dir, args.snapshots, args.bins)

    results = load_results(args.data_dir, args.snapshots)
    args.figure_dir.mkdir(parents=True, exist_ok=True)
    set_style()
    for path, plot in zip(figures, (lambda: velocity_maps(results, args.vmin, args.vmax),
                                    lambda: radial_profiles(results),
                                    lambda: kinetic_energies(results))):
        fig = plot()
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print(f"Saved {path}", flush=True)
        if not args.show:
            plt.close(fig)
    if args.show:
        plt.show()
    print(f"Total runtime: {time.perf_counter()-t0:.2f} s")


if __name__ == "__main__":
    main()
