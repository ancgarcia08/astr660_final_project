"""Convergence of the modified cluster_generator HSE constructor.

Compare from_temp_and_tden() against an independent adaptive-quadrature
reference, with an analytic sNFW enclosed mass and the same central-core
normalization and physical constants as the constructor.

Run after installing the modified cluster_generator fork.
No GAMER snapshots or precomputed reference data are required.
"""
import argparse
import csv
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad

ROOT = Path(__file__).resolve().parents[2]
M200 = 6.65e14      # Msun
R200 = 1790.0       # kpc
C_NFW = 5
F_GAS = 0.165
RMIN = 0.1          # kpc
RMAX = 5000.0       # kpc
N_POINTS = [100, 250, 500, 1000, 2000, 5000, 10000]
N_PRODUCTION = 2000
N_EVAL = 2000
TOLERANCES = (1e-10, 1e-12)


def make_reference(temperature, m_snfw, a_snfw, G_value, q_per_keV, tol):
    """Return gas-density reference callable and normalization (Msun/kpc^3).

    Radii are in kpc, masses in Msun, G in kpc^3/(Msun Myr^2), and
    q_per_keV in kpc^2/Myr^2 per keV. The independent mass formula uses
    a cancellation-resistant expression for the analytical sNFW mass.
    Both HSE and gas-mass normalization integrals use scipy.integrate.quad
    in log radius. The unresolved inner region has constant density.
    """
    def mass_exact(r):
        x = np.asarray(r) / a_snfw
        t = np.sqrt(1.0 + x)
        return m_snfw * (x/(t+1))**2 * (2*t+1)/(2*t**3)

    np.testing.assert_allclose(mass_exact(R200), M200, rtol=1e-10)
    umin = np.log(RMIN)
    T_min = float(temperature(RMIN))

    def integrand(u):
        r = np.exp(u)
        q = q_per_keV * float(temperature(r))
        return G_value * float(mass_exact(r)) / (r*q)

    @lru_cache(maxsize=None)
    def F(r):
        if r < RMIN:
            return 1.0
        I, _ = quad(integrand, umin, np.log(r), epsabs=tol, epsrel=tol)
        return T_min / float(temperature(r)) * np.exp(-I)

    # In log-radius coordinates, F(r) r^2 dr = F(r) r^3 du.
    scaled_integral, _ = quad(
        lambda u: F(float(np.exp(u))) * (np.exp(u)/R200)**3,
        umin, np.log(R200), epsabs=tol*1e-3, epsrel=tol
    )
    shape_mass = 4*np.pi * (RMIN**3/3 + R200**3 * scaled_integral)
    rho_norm = F_GAS * M200 / shape_mass

    def density(radii):
        radii = np.asarray(radii, dtype=float)
        if not np.all(np.isfinite(radii)) or np.any(radii < 0):
            raise ValueError("Reference radii must be finite and nonnegative.")
        return rho_norm * np.array([F(float(r)) for r in radii.ravel()]).reshape(radii.shape)

    return density, rho_norm


def interpolate_density(model, r_eval):
    rr = model["radius"].to_value("kpc")
    rho = model["density"].to_value("Msun/kpc**3")
    if (not np.all(np.diff(rr) > 0) or not np.all(np.isfinite(rho) & (rho > 0))
            or r_eval[0] < rr[0] or r_eval[-1] > rr[-1]):
        raise ValueError("Invalid model density or evaluation grid.")
    return np.exp(np.interp(np.log(r_eval), np.log(rr), np.log(rho)))


def calculate_convergence():
    # Use the constants from the installed fork, not separate CGS values.
    import cluster_generator as cg
    from cluster_generator import ClusterModel
    from cluster_generator.model import G, mp, mu
    from cluster_generator.radial_profiles import perseus_cluster_temp_profile
    from unyt import unyt_quantity

    if not hasattr(ClusterModel, "from_temp_and_tden"):
        raise RuntimeError("Install the modified cluster_generator fork first.")
    print("cluster_generator:", cg.__file__, flush=True)

    c_snfw = cg.snfw_conc(C_NFW)
    a_snfw = 3*R200/(2*c_snfw)
    m_snfw = cg.snfw_total_mass(M200, R200, a_snfw)
    rho_total = cg.snfw_density_profile(m_snfw, a_snfw)
    M_total = cg.snfw_mass_profile(m_snfw, a_snfw)
    temperature = perseus_cluster_temp_profile()

    # Cross-check the independent analytical mass against the package.
    rr_check = np.geomspace(1.0, R200, 100)
    x = rr_check / a_snfw
    t = np.sqrt(1+x)
    m_exact = m_snfw*(x/(t+1))**2*(2*t+1)/(2*t**3)
    np.testing.assert_allclose(m_exact, M_total(rr_check), rtol=1e-8)
    np.testing.assert_allclose(M_total(R200), M200, rtol=1e-10)
    print(f"c_sNFW = {c_snfw:.6f}; a_sNFW = {a_snfw:.6f} kpc")
    print(f"M_sNFW = {m_snfw:.8e} Msun; mu = {mu}")

    G_value = G.to_value("kpc**3/(Msun*Myr**2)")
    q_per_keV = (unyt_quantity(1.0, "keV")/(mu*mp)).to_value("kpc**2/Myr**2")
    r_eval = np.geomspace(1.0, R200, N_EVAL)
    ref_loose, _ = make_reference(temperature, m_snfw, a_snfw, G_value,
                                  q_per_keV, TOLERANCES[0])
    ref_tight, rho_norm = make_reference(temperature, m_snfw, a_snfw, G_value,
                                         q_per_keV, TOLERANCES[1])
    rho_ref = ref_tight(r_eval)
    if not np.all(np.isfinite(rho_ref) & (rho_ref > 0)):
        raise ValueError("Invalid quadrature reference density.")
    ref_change = float(np.max(np.abs(ref_loose(r_eval)/rho_ref - 1)))
    print(f"Reference normalization: {rho_norm:.8e} Msun/kpc^3")
    print(f"Maximum reference change when tightening tolerance: {ref_change:.3e}")

    actual_points, timings, density_models = [], [], []
    for n in N_POINTS:
        start = perf_counter()
        model = ClusterModel.from_temp_and_tden(
            rmin=RMIN, rmax=RMAX, temperature=temperature,
            total_density=rho_total, r200=R200, m200=M200,
            f_gas_200=F_GAS, num_points=n,
        )
        actual_points.append(len(model["radius"]))
        density_models.append(interpolate_density(model, r_eval))
        timings.append(perf_counter()-start)
        del model

    density_models = np.stack(density_models)
    err = (density_models-rho_ref)/rho_ref
    rms = np.sqrt(np.mean(err**2, axis=1))
    maximum = np.max(np.abs(err), axis=1)
    n = np.asarray(N_POINTS, dtype=float)
    if np.any(rms <= 0) or np.any(maximum <= 0):
        raise ValueError("Zero errors prevent a logarithmic convergence fit.")
    # Independent reference: fit all resolutions (as in the quadrature notebook).
    p_rms = -np.polyfit(np.log(n), np.log(rms), 1)[0]
    p_max = -np.polyfit(np.log(n), np.log(maximum), 1)[0]

    for i, count in enumerate(N_POINTS):
        print(f"N = {count:6d} | actual = {actual_points[i]:6d} | "
              f"RMS = {rms[i]:.6e} | max = {maximum[i]:.6e} | "
              f"{timings[i]:.3f} s")
    print(f"RMS convergence order: {p_rms:.4f}")
    print(f"Maximum convergence order: {p_max:.4f}")
    print(f"Reference sensitivity / smallest RMS error: {ref_change/min(rms):.3e}")
    if ref_change > 0.01*min(rms):
        print("WARNING: quadrature sensitivity may affect the finest results.")
    prod = N_POINTS.index(N_PRODUCTION)
    print(f"Production N={N_PRODUCTION}: RMS={rms[prod]:.6e}, max={maximum[prod]:.6e}")
    return dict(
        requested_points=np.array(N_POINTS), actual_points=np.array(actual_points),
        runtime_s=np.array(timings), radius_kpc=r_eval,
        density_reference_msun_kpc3=rho_ref, density_models_msun_kpc3=density_models,
        relative_error=err, rms_relative_error=rms, max_relative_error=maximum,
        p_rms=p_rms, p_max=p_max, reference_change=ref_change,
        quadrature_tolerances=TOLERANCES, rho_norm_msun_kpc3=rho_norm,
        production_points=N_PRODUCTION, M200_msun=M200, r200_kpc=R200,
        c_nfw=C_NFW, c_snfw=c_snfw, a_snfw_kpc=a_snfw, M_snfw_msun=m_snfw,
        f_gas200=F_GAS, rmin_kpc=RMIN, rmax_kpc=RMAX,
        G_kpc3_msun_myr2=G_value, q_per_keV_kpc2_myr2=q_per_keV
    )


def set_style():
    plt.style.use("default")
    plt.rcParams.update({
        "figure.figsize": (7, 5), "figure.dpi": 120, "figure.facecolor": "white",
        "font.family": "serif", "font.size": 13, "mathtext.fontset": "stix",
        "axes.titlesize": 15, "axes.labelsize": 15, "axes.linewidth": 1.2,
        "axes.labelpad": 6, "axes.grid": False, "lines.linewidth": 1.5,
        "lines.markersize": 5, "xtick.direction": "in", "ytick.direction": "in",
        "xtick.minor.visible": True, "ytick.minor.visible": True,
        "xtick.labelsize": 13, "ytick.labelsize": 13,
        "xtick.major.size": 6, "ytick.major.size": 6,
        "xtick.minor.size": 3, "ytick.minor.size": 3,
        "legend.fontsize": 12, "legend.frameon": False,
        "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.facecolor": "white",
    })


def plot_convergence(result):
    n = result["requested_points"].astype(float)
    rms = result["rms_relative_error"]
    maximum = result["max_relative_error"]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.loglog(n, rms, "o-", label=rf"RMS error ($p_{{\rm RMS}}={result['p_rms']:.4f}$)")
    ax.loglog(n, maximum, "s-", label=rf"Maximum error ($p_{{\rm max}}={result['p_max']:.4f}$)")
    ax.loglog(n, rms[0]*(n/n[0])**(-2), "k--", label=r"$\propto N^{-2}$", zorder=1)
    ax.axvline(int(result["production_points"]), color="gray", ls=":",
               label="Production IC resolution")
    ax.set_xlabel("Number of radial grid points")
    ax.set_ylabel(r"Relative $\rho_{\rm gas}$ error")
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def plot_radial_errors(result):
    fig, ax = plt.subplots(figsize=(7, 5))
    for n, error in zip(result["requested_points"], result["relative_error"]):
        error = np.abs(error)
        ax.loglog(result["radius_kpc"], np.where(error > 0, error, np.nan),
                  label=f"N={n}")
    ax.set(xlabel="Radius [kpc]", ylabel=r"Absolute relative $\rho_{\rm gas}$ error")
    ax.legend(ncol=2)
    fig.tight_layout()
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT/"data"/"processed"/"initial_conditions")
    parser.add_argument("--figure-dir", type=Path,
                        default=ROOT/"figures"/"initial_conditions")
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if not args.show:
        plt.switch_backend("Agg")

    csv_path = args.output_dir/"ic_convergence.csv"
    npz_path = args.output_dir/"ic_convergence.npz"
    figure_names = ["ic_convergence", "ic_convergence_radial_errors"]
    paths = [csv_path, npz_path] + [
        args.figure_dir/f"{name}.{ext}"
        for name in figure_names for ext in ("png", "pdf")
    ]
    if not args.overwrite and any(path.exists() for path in paths):
        raise FileExistsError("Output already exists; use --overwrite or another directory.")

    start = perf_counter()
    result = calculate_convergence()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.figure_dir.mkdir(parents=True, exist_ok=True)

    keys = ["requested_points", "actual_points", "rms_relative_error",
            "max_relative_error", "runtime_s"]
    with csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["N", "actual_points", "rms_relative_error",
                         "max_relative_error", "runtime_s"])
        writer.writerows(zip(*(result[key] for key in keys)))
    np.savez_compressed(npz_path, **result)
    print(f"Saved {csv_path}")
    print(f"Saved {npz_path}")

    set_style()
    for name, plot in zip(figure_names, (plot_convergence, plot_radial_errors)):
        fig = plot(result)
        for ext in ("png", "pdf"):
            path = args.figure_dir/f"{name}.{ext}"
            fig.savefig(path, dpi=300, bbox_inches="tight")
            print(f"Saved {path}")
        if not args.show:
            plt.close(fig)
    if args.show:
        plt.show()
    print(f"Total runtime: {perf_counter()-start:.2f} s")


if __name__ == "__main__":
    main()
