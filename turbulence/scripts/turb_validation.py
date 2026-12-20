"""Recover prescribed velocity fields using the production multiscale filter.

Three cases: uniform, linear shear, shear plus band-limited fluctuations.
All inputs are generated in memory; no GAMER snapshots or yt are needed.
"""
import argparse
import csv
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np

import turb_filter as filt

ROOT = Path(__file__).resolve().parents[2]
N_CORE = 64
PADDING = 16
CELL_SIZE_KPC = 1.0
KM = 1e5
RHO_0 = 1e-25
SEED = 42
CASES = ("uniform", "shear", "mixed")


def velocity_rms(velocity, mask=None):
    speed_squared = np.sum(velocity**2, axis=0)
    if mask is not None:
        speed_squared = speed_squared[mask]
    return np.sqrt(np.mean(speed_squared))


def make_grid():
    n = N_CORE + 2*PADDING
    shape = (n,)*3
    coords = (np.arange(n)-n/2+0.5)*CELL_SIZE_KPC
    x, y, z = np.meshgrid(coords, coords, coords, indexing="ij", sparse=True)
    crop = (slice(PADDING, PADDING+N_CORE),)*3
    radius = np.sqrt(x*x+y*y+z*z)
    core_radius = N_CORE*CELL_SIZE_KPC/2
    mask = radius[crop] <= core_radius
    return shape, y, crop, mask


def uniform_flow(shape):
    velocity = np.zeros((3, *shape))
    velocity[0] = 300*KM
    return velocity


def shear_flow(shape, y, crop, mask):
    velocity = np.zeros((3, *shape))
    velocity[0] = y
    velocity *= 300*KM/velocity_rms(velocity[(slice(None), *crop)], mask)
    return velocity


def random_fluctuations(shape, crop, mask):
    # Same unprojected, band-limited Gaussian field as the validation notebook.
    rng = np.random.default_rng(SEED)
    k = 2*np.pi*np.fft.fftfreq(shape[0], d=CELL_SIZE_KPC)
    kx, ky, kz = np.meshgrid(k, k, k, indexing="ij", sparse=True)
    magnitude = np.sqrt(kx*kx+ky*ky+kz*kz)
    band = (magnitude >= 2*np.pi/6) & (magnitude <= 2*np.pi/3)
    velocity = np.empty((3, *shape))
    for c in range(3):
        noise_k = np.fft.fftn(rng.normal(size=shape))
        noise_k *= band
        velocity[c] = np.fft.ifftn(noise_k).real
    velocity *= 100*KM/velocity_rms(velocity[(slice(None), *crop)], mask)
    return velocity


def generate_mock_field(case, shape, y, crop, mask):
    bulk = uniform_flow(shape) if case == "uniform" else shear_flow(shape, y, crop, mask)
    turbulent = random_fluctuations(shape, crop, mask) if case == "mixed" else np.zeros_like(bulk)
    return bulk+turbulent, bulk, turbulent


def evaluate(case, true, recovered, mask, scales, converged):
    _, bulk_true, turb_true = (x[:, mask] for x in true)
    _, bulk_rec, turb_rec = (x[:, mask] for x in recovered)
    turb_norm = np.linalg.norm(turb_true)
    result = {
        "case": case,
        "bulk_rms_true": velocity_rms(bulk_true)/KM,
        "bulk_rms_rec": velocity_rms(bulk_rec)/KM,
        "turb_rms_true": velocity_rms(turb_true)/KM,
        "turb_rms_rec": velocity_rms(turb_rec)/KM,
        "bulk_error": np.linalg.norm(bulk_rec-bulk_true)/np.linalg.norm(bulk_true),
        "turb_error": np.linalg.norm(turb_rec-turb_true)/turb_norm if turb_norm>0 else np.nan,
        "max_residual_error": np.max(np.linalg.norm(turb_rec-turb_true, axis=0))/KM,
        "converged_fraction": converged[:,mask].all(axis=0).mean(),
        "mean_radius": scales[:,mask].mean()*CELL_SIZE_KPC,
    }
    np.testing.assert_allclose(recovered[0], true[0], rtol=0, atol=0)
    np.testing.assert_allclose(recovered[0], recovered[1]+recovered[2], rtol=1e-12, atol=1e-5)
    if case != "mixed":
        # These affine fields should be recovered to floating-point accuracy.
        if result["bulk_error"] > 1e-10 or result["max_residual_error"] > 1e-7:
            raise AssertionError(f"{case}: failed zero-fluctuation recovery test: {result}")
    return result


def speed_slice(v):
    return np.linalg.norm(v[:, :, :, N_CORE//2], axis=0).T/KM


def plot_slices(rows, labels, titles, path, show):
    fig, axes = plt.subplots(len(rows), 3, figsize=(11, 3.5*len(rows)),
                             sharex=True, sharey=True, squeeze=False,
                             constrained_layout=True)
    half = N_CORE*CELL_SIZE_KPC/2
    extent = [-half, half, -half, half]
    # The displayed cell layer is offset half a cell from z=0.
    slice_radius = np.sqrt(half**2-(CELL_SIZE_KPC/2)**2)
    for i, (label, row) in enumerate(zip(labels, rows)):
        for j, image in enumerate(row):
            ax = axes[i,j]
            im = ax.imshow(image, origin="lower", extent=extent, cmap="viridis",
                           vmin=0, vmax=700, interpolation="nearest")
            ax.add_patch(plt.Circle((0,0), slice_radius, fill=False,
                                    color="white", ls="--", lw=0.8))
            if i == 0:
                ax.set_title(titles[j])
            if j == 0:
                ax.set_ylabel(label+"\n"+r"$y$ [kpc]")
            if i == len(rows)-1:
                ax.set_xlabel(r"$x$ [kpc]")
    fig.colorbar(im, ax=axes, label=r"Speed [km s$^{-1}$]")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    if not show:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT/"data"/"processed"/"turbulence")
    parser.add_argument("--figure-dir", type=Path, default=ROOT/"figures"/"turbulence")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    if not args.show:
        plt.switch_backend("Agg")
    start = perf_counter()
    csv_path = args.output_dir/"turb_validation_statistics.csv"
    mock_path = args.figure_dir/"turb_validation_mock_fields.png"
    recovery_path = args.figure_dir/"turb_validation_velocity_recovery.png"
    if not args.overwrite and any(p.exists() for p in (csv_path,mock_path,recovery_path)):
        raise FileExistsError("Validation outputs exist; use --overwrite.")
    # Pin the notebook's filter configuration, in this process only.
    # This does not rewrite turb_filter.py or change its production settings on disk.
    filt.INITIAL_RADIUS = 4
    filt.RADIUS_INCREMENT = 1
    filt.TOLERANCE = 0.1
    filt.VELOCITY_FLOOR = 0.1
    filt.WEIGHTING = "density"
    shape, y, crop, mask = make_grid()
    rho = np.full(shape, RHO_0)
    print(f"Padded grid: {shape}; analysis grid: {mask.shape}; sphere cells: {mask.sum()}")
    print("Filter: density weighting, L=4..16 cells, tolerance=0.1, floor=0.1 cm/s")
    rows, results = [], []
    for case in CASES:
        print(f"\nCase: {case}", flush=True)
        total, bulk, turbulent = generate_mock_field(case, shape, y, crop, mask)
        true = tuple(v[(slice(None), *crop)] for v in (total,bulk,turbulent))
        original, rec_bulk, rec_turb, scales, converged = filt.filter_fields(rho,total,crop,PADDING)
        recovered = (original,rec_bulk,rec_turb)
        result = evaluate(case,true,recovered,mask,scales,converged)
        results.append(result)
        rows.append([speed_slice(v) for v in true])
        if case == "mixed":
            mixed_rows = [rows[-1], [speed_slice(v) for v in recovered]]
        print("  "+"; ".join(f"{k}={v:.6g}" for k,v in result.items() if k!="case"))
        del total,bulk,turbulent,true,original,rec_bulk,rec_turb,scales,converged,recovered
        
    import pandas as pd
    df_results = pd.DataFrame(results).set_index("case")
    print("\n" + "="*80) 
    print("TURBULENCE FILTER VALIDATION RESULTS")
    print("="*80)
    print(df_results.to_string(float_format=lambda x: f"{x:.6g}"))
    
    args.output_dir.mkdir(parents=True,exist_ok=True)
    args.figure_dir.mkdir(parents=True,exist_ok=True)
    with csv_path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    plt.rcParams.update({"font.family":"serif","font.size":12,"mathtext.fontset":"stix"})
    plot_slices(rows,[s.capitalize() for s in CASES],
                ["Total speed","True bulk speed","True fluctuation speed"],mock_path,args.show)
    plot_slices(mixed_rows,["Ground truth","Recovered"],
                ["Total speed","Bulk speed","Fluctuation speed"],recovery_path,args.show)
    for p in (csv_path,mock_path,recovery_path):
        print(f"Saved {p}")
    print(f"Total runtime: {perf_counter()-start:.2f} s")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
