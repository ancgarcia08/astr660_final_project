"""Generate and verify the gas-only Perseus-like initial conditions for GAMER.

Requires the modified cluster_generator fork (from_temp_and_tden branch).
The radial convergence study is performed separately by ic_convergence.py.
Outputs: package-unit and CGS HDF5 profiles, and one PNG validation figure.
No particle realization or GAMER snapshot is generated.
"""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

# Adopt the production settings used in the original Perseus IC construction.
M200 = 6.65e14       # Msun
R200 = 1790.0        # kpc
C_NFW = 5.0
F_GAS_200 = 0.165
RMIN = 0.1           # kpc
RMAX = 5000.0        # kpc
NUM_POINTS = 2000

PACKAGE_NAME = "perseus_profile.h5"
GAMER_NAME = "perseus_profile_PP_sNFW_gamer.h5"
FIGURE_NAME = "perseus_ic_validation.png"


def build_model(num_points):
    import cluster_generator as cg
    from cluster_generator import ClusterModel
    from cluster_generator.radial_profiles import perseus_cluster_temp_profile

    if not hasattr(ClusterModel, "from_temp_and_tden"):
        raise RuntimeError("Install the modified cluster_generator fork first.")

    c_snfw = cg.snfw_conc(C_NFW)
    a_snfw = 3.0*R200/(2.0*c_snfw)
    m_snfw = cg.snfw_total_mass(M200, R200, a_snfw)
    total_density = cg.snfw_density_profile(m_snfw, a_snfw)
    total_mass = cg.snfw_mass_profile(m_snfw, a_snfw)
    temperature = perseus_cluster_temp_profile()

    np.testing.assert_allclose(total_mass(R200), M200, rtol=1e-10)
    print(f"cluster_generator: {cg.__file__}")
    print(f"c_sNFW: {c_snfw:.6f}")
    print(f"a_sNFW: {a_snfw:.6f} kpc")
    print(f"M_sNFW: {m_snfw:.8e} Msun")
    print(f"M(<r200): {total_mass(R200):.8e} Msun")

    model = ClusterModel.from_temp_and_tden(
        rmin=RMIN, rmax=RMAX,
        temperature=temperature, total_density=total_density,
        r200=R200, m200=M200, f_gas_200=F_GAS_200,
        num_points=num_points,
    )
    print(f"Requested radial samples: {num_points}")
    print(f"Actual radial samples: {len(model['radius'])}")
    return model, total_mass, temperature


def validate_model(model, total_mass, temperature):
    """Check the production profile using analytic sNFW gravity and CGS units."""
    from cluster_generator.model import G
    from unyt import unyt_quantity

    r = model["radius"].to_value("kpc")
    r_cm = model["radius"].to_value("cm")
    rho = model["density"].to_value("g/cm**3")
    rho_total = model["total_density"].to_value("g/cm**3")
    pressure = model["pressure"].to_value("erg/cm**3")
    kT = model["temperature"].to_value("keV")
    gas_mass = model["gas_mass"].to_value("Msun")

    if not np.all(np.isfinite(r)) or not np.all(np.diff(r) > 0):
        raise ValueError("Invalid radial grid.")
    for field, values in (("density", rho), ("total density", rho_total),
                          ("pressure", pressure), ("temperature", kT)):
        if not np.all(np.isfinite(values) & (values > 0)):
            raise ValueError(f"Invalid {field} profile.")
    np.testing.assert_allclose(kT, temperature(r), rtol=1e-8)

    # The modified constructor explicitly includes r200 in the grid.
    idx = np.searchsorted(r, R200)
    if idx >= len(r) or not np.isclose(r[idx], R200, rtol=0, atol=1e-9):
        raise ValueError("r200 is missing from the radial grid.")
    mgas = float(gas_mass[idx])
    fgas = mgas/M200
    np.testing.assert_allclose(fgas, F_GAS_200, rtol=1e-8)

    # Independent analytic gravitating mass, not the constructor's stored g.
    mass_g = total_mass(r)*unyt_quantity(1.0, "Msun").to_value("g")
    g = -G.to_value("cm**3/(g*s**2)")*mass_g/r_cm**2
    dP_dr = np.gradient(pressure, r_cm, edge_order=2)
    residual = np.abs(dP_dr/(rho*g)-1.0)
    # Same diagnostic interval as the notebook; omit derivative boundaries.
    valid = (r >= 1.0) & (r <= R200)
    valid[[0, -1]] = False
    if not valid.any() or not np.isfinite(residual[valid]).all():
        raise ValueError("Invalid HSE residual in the diagnostic interval.")

    print(f"Mgas(<r200): {mgas:.8e} Msun")
    print(f"Gas fraction: {fgas:.8f} (target {F_GAS_200})")
    print(f"Mean absolute HSE residual (1 kpc to r200): {residual[valid].mean():.6e}")
    print(f"Maximum absolute HSE residual (1 kpc to r200): {residual[valid].max():.6e}")
    print(f"Minimum total minus gas density: {np.min(rho_total-rho):.6e} g/cm^3")
    if np.any(rho > rho_total):
        raise ValueError("Gas density exceeds the total density.")
    return dict(radius=r, density=rho, total_density=rho_total,
                pressure=pressure, temperature=kT,
                hse_residual=residual, valid=valid)


def plot_validation(profile):
    plt.style.use("default")
    plt.rcParams.update({
        "font.family": "serif", "font.size": 13, "mathtext.fontset": "stix",
        "axes.titlesize": 15, "axes.labelsize": 15, "axes.linewidth": 1.2,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.minor.visible": True, "ytick.minor.visible": True,
        "legend.frameon": False, "savefig.dpi": 300, "savefig.facecolor": "white",
    })
    r = profile["radius"]
    valid = profile["valid"]
    fig, axes = plt.subplots(2, 2, figsize=(9, 7), constrained_layout=True)
    axes[0, 0].loglog(r, profile["density"], label="Gas")
    axes[0, 0].loglog(r, profile["total_density"], "--", label="Total")
    axes[0, 0].set_ylabel(r"Density [g cm$^{-3}$]")
    axes[0, 0].legend()
    axes[0, 1].semilogx(r, profile["temperature"])
    axes[0, 1].set_ylabel(r"$k_BT$ [keV]")
    axes[1, 0].loglog(r, profile["pressure"])
    axes[1, 0].set_ylabel(r"Pressure [erg cm$^{-3}$]")
    e = profile["hse_residual"][valid]
    axes[1, 1].loglog(r[valid], np.where(e > 0, e, np.nan))
    axes[1, 1].set_ylabel("Absolute fractional HSE residual")
    for ax in axes.flat:
        ax.set_xlabel("Radius [kpc]")
        ax.axvline(R200, ls=":", color="gray")
    return fig


def describe_hdf5(path):
    import h5py

    print(f"Saved {path}")
    with h5py.File(path, "r") as f:
        def describe(name, obj):
            if isinstance(obj, h5py.Dataset):
                print(f"  {name}: shape={obj.shape}, dtype={obj.dtype}, "
                      f"attrs={dict(obj.attrs)}")
        f.visititems(describe)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--num-points", type=int, default=NUM_POINTS)
    p.add_argument("--output-dir", type=Path,
                   default=ROOT/"data"/"processed"/"initial_conditions")
    p.add_argument("--figure-dir", type=Path,
                   default=ROOT/"figures"/"initial_conditions")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--show", action="store_true")
    args = p.parse_args()
    if args.num_points < 3:
        p.error("--num-points must be at least 3.")
    if not args.show:
        plt.switch_backend("Agg")

    package_path = args.output_dir/PACKAGE_NAME
    gamer_path = args.output_dir/GAMER_NAME
    figure_path = args.figure_dir/FIGURE_NAME
    if not args.overwrite and any(path.exists() for path in
                                  (package_path, gamer_path, figure_path)):
        raise FileExistsError("Output already exists; use --overwrite or another directory.")

    start = perf_counter()
    model, total_mass, temperature = build_model(args.num_points)
    profile = validate_model(model, total_mass, temperature)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.figure_dir.mkdir(parents=True, exist_ok=True)

    # Package-native profile for cluster_generator and CGS gas-only GAMER profile.
    model.write_model_to_h5(str(package_path), overwrite=args.overwrite)
    model.write_model_to_h5(str(gamer_path), overwrite=args.overwrite,
                            in_cgs=True, r_max=RMAX)
    describe_hdf5(package_path)
    describe_hdf5(gamer_path)

    fig = plot_validation(profile)
    fig.savefig(figure_path, dpi=300, bbox_inches="tight")
    print(f"Saved {figure_path}")
    if args.show:
        plt.show()
    else:
        plt.close(fig)
    print(f"Total runtime: {perf_counter()-start:.2f} s")


if __name__ == "__main__":
    main()
