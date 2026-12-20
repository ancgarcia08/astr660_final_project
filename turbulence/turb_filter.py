"""Multiscale density-weighted filtering of padded field_extractor.py NPZ files.

CGS float64; spherical top-hat; independent component convergence. Residuals
can contain coherent jets, waves and shocks (no shock rejection).
"""
from pathlib import Path
import argparse
import gc
import time
import numpy as np
from scipy.signal import fftconvolve

ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = (ROOT / "data" / "processed" / "turbulence" / "reduced_L5_core200kpc_Rmax50kpc")
OUTPUT_DIR = (ROOT / "data" / "processed" / "turbulence" / "filtered_L5_core200kpc_Rmax50kpc")
SNAPSHOT_NUMBERS = [480]
INITIAL_RADIUS = 4  # cells
RADIUS_INCREMENT = 1  # cells
TOLERANCE = 0.1
VELOCITY_FLOOR = 0.1  # cm/s
OVERWRITE = False
KPC = 3.08567758149e21

WEIGHTING = "density"  # "density" or "volume"


def spherical_kernel(radius):
    n = int(np.ceil(radius))
    a = np.arange(-n, n+1, dtype=np.float64)
    return (a[:, None, None]**2 + a[None, :, None]**2
            + a[None, None, :]**2 <= radius**2).astype(np.float64)


def filter_fields(rho, velocity, crop, max_radius):
    """Convolve padded fields; retain estimates only inside the analysis cube."""
    original = velocity[(slice(None),) + crop].copy()
    bulk = np.zeros_like(original)
    residual = np.zeros_like(original)
    previous = np.zeros_like(original)
    scales = np.zeros_like(original)
    converged = np.zeros(original.shape, dtype=bool)
    radii = range(INITIAL_RADIUS, max_radius+1, RADIUS_INCREMENT)
    for i, radius in enumerate(radii):
        if WEIGHTING == "density":
            weights = rho
        elif WEIGHTING == "volume":
            weights = np.ones_like(rho)
        else:
            raise ValueError(f"Invalid weighting: {WEIGHTING}")
        print(f'Filtering radius: {radius}/{max_radius} cells', flush=True)
        kernel = spherical_kernel(radius)
        denom = fftconvolve(weights, kernel, mode='same')[crop].copy()
        if not np.all(np.isfinite(denom) & (denom > 0)):
            raise ValueError('Invalid convolution denominator')
        for c in range(3):
            active = ~converged[c]
            if not active.any():
                continue
            numer = fftconvolve(weights * velocity[c], kernel, mode='same')[crop].copy()
            mean = numer / denom
            current = original[c] - mean
            if not np.isfinite(current).all():
                raise ValueError('Nonfinite residual')
            bulk[c][active] = mean[active]
            residual[c][active] = current[active]
            scales[c][active] = radius
            if i:
                # Preserve the existing implementation's current-residual denominator.
                change = np.abs(current - previous[c]) / np.maximum(np.abs(current), VELOCITY_FLOOR)
                converged[c] |= active & (change <= TOLERANCE)
            previous[c] = current
        if converged.all():
            break
    return original, bulk, residual, scales, converged


def process(number, input_dir, output_dir, overwrite):
    source = input_dir / f'reduced_{number:06d}.npz'
    output = output_dir / f'filtered_{number:06d}.npz'
    if output.exists() and not overwrite:
        print(f'Skipping {output}', flush=True)
        return False
    t0 = time.perf_counter()
    with np.load(source, allow_pickle=False) as d:
        rho = np.asarray(d['density'], dtype=np.float64)
        velocity = np.empty((3,) + rho.shape, dtype=np.float64)
        for c, axis in enumerate('xyz'):
            arr = d[f'velocity_{axis}']
            if arr.shape != rho.shape:
                raise ValueError('Velocity shape mismatch')
            velocity[c] = arr
            del arr
        h = float(d['cell_size'])
        start, stop = d['analysis_start'], d['analysis_stop']
        left, right = d['analysis_left_edge'], d['analysis_right_edge']
        grid_left, grid_right = d['left_edge'], d['right_edge']
        center, core_radius = d['analysis_center'], float(d['core_radius'])
        radius_limit = float(d['max_radius'])
        meta = {key: d[key] for key in ('snapshot', 'snapshot_number', 'level', 'time', 'axis_order', 'length_unit', 'velocity_unit', 'density_unit', 'time_unit', 'analysis_geometry', 'core_diameter')}
    if any(str(meta[k]) != v for k,v in {'axis_order':'xyz','length_unit':'cm','velocity_unit':'cm/s','density_unit':'g/cm**3','time_unit':'s','analysis_geometry':'sphere'}.items()):
        raise ValueError('Unexpected units, axis order or geometry')
    if int(meta['snapshot_number']) != number:
        raise ValueError('Snapshot number mismatch')
    if rho.ndim != 3 or not np.all(np.isfinite(rho) & (rho > 0)) or not np.isfinite(velocity).all():
        raise ValueError('Invalid physical arrays')
    if not np.all(np.isfinite([h, core_radius, radius_limit])) or min(h, core_radius, radius_limit) <= 0:
        raise ValueError('Invalid geometry')
    shape = np.array(rho.shape)
    if start.shape != (3,) or stop.shape != (3,) or start.dtype.kind not in 'iu' or stop.dtype.kind not in 'iu' or np.any(start < 0) or np.any(stop > shape) or np.any(stop <= start):
        raise ValueError('Invalid crop')
    if not (np.allclose(grid_right-grid_left, shape*h, rtol=0, atol=h*1e-7) and np.allclose(left, grid_left+start*h, rtol=0, atol=h*1e-7) and np.allclose(right, grid_left+stop*h, rtol=0, atol=h*1e-7)):
        raise ValueError('Inconsistent grid boundaries')
    if not np.all(np.isfinite(center)) or np.any(center-core_radius < left-h*1e-7) or np.any(center+core_radius > right+h*1e-7):
        raise ValueError('Science sphere outside crop')
    max_radius = int(np.floor(radius_limit/h + 1e-10))
    if max_radius < INITIAL_RADIUS or np.any(np.minimum(start, shape-stop) < max_radius):
        raise ValueError('Insufficient radius or padding')
    crop = tuple(slice(int(a), int(b)) for a,b in zip(start,stop))
    print(f'{source.name}: {rho.shape} -> {tuple(stop-start)}; max radius {max_radius} cells ({max_radius*h/KPC:.3f} kpc)', flush=True)
    filter_start = time.perf_counter()
    original, bulk, turb, scales, converged = filter_fields(rho, velocity, crop, max_radius)
    filter_elapsed = time.perf_counter() - filter_start
    rho = rho[crop].copy()
    del velocity
    coords = [left[i] + (np.arange(rho.shape[i])+0.5)*h-center[i] for i in range(3)]
    x,y,z = np.meshgrid(*coords,indexing='ij',sparse=True)
    mask = x*x+y*y+z*z <= core_radius**2
    if not mask.any():
        raise ValueError('Empty science mask')
    error = float(np.max(np.abs(original-bulk-turb)))
    if not np.allclose(original, bulk+turb, rtol=1e-12, atol=max(1e-8, np.max(np.abs(original))*1e-12)):
        raise ValueError('Velocity reconstruction failed')
    speeds = [np.sqrt(np.einsum('i...,i...->...',v,v)) for v in (original,bulk,turb)]
    mass = rho[mask]*h**3
    energies = []
    for label,speed in zip(('Total','Bulk','Turbulent'),speeds):
        v2 = speed[mask]**2
        energy = 0.5*np.sum(mass*v2)
        energies.append(energy)
        print(f'{label}: volume RMS={np.sqrt(v2.mean())/1e5:.4f}, mass RMS={np.sqrt(np.average(v2,weights=mass))/1e5:.4f} km/s; KE={energy:.6e} erg')
    cross = np.sum(mass*np.einsum('i...,i...->...',bulk,turb)[mask])
    if not np.isclose(energies[0], energies[1]+energies[2]+cross, rtol=1e-10, atol=1e-10*max(energies)):
        raise ValueError('Energy reconstruction failed')
    print(f'Cross term: {cross:.6e} erg; reconstruction error: {error:.6e} cm/s')
    print('Component convergence:', converged[:,mask].mean(axis=1))
    print(f'Fully converged: {converged.all(axis=0)[mask].mean():.2%}; mean radius: {scales[:,mask].mean()*h/KPC:.3f} kpc')
    tmp = output.with_suffix('.tmp.npz')
    result = dict(density=rho, original_velocity=original, bulk_velocity=bulk,
                 turbulent_velocity=turb, original_speed=speeds[0], bulk_speed=speeds[1],
                 turbulent_speed=speeds[2], bulk_kinetic_energy_density=0.5*rho*speeds[1]**2,
                 turbulent_kinetic_energy_density=0.5*rho*speeds[2]**2,
                 filtering_scales=scales, convergence_masks=converged, analysis_mask=mask,
                 cell_size_cm=np.full(3,h), grid_left_cm=left, grid_right_cm=right,
                 simulation_time_s=meta['time'], analysis_center=center, core_radius=core_radius,
                 filtering_scale_unit='cell', energy_density_unit='erg/cm**3',
                 initial_radius_cells=INITIAL_RADIUS, radius_increment_cells=RADIUS_INCREMENT,
                 max_radius_cells=max_radius, max_radius=radius_limit,
                 convergence_tolerance=TOLERANCE, velocity_floor=VELOCITY_FLOOR,
                 convergence_denominator='current_residual', weighting = WEIGHTING, **meta)
    print('\nOutput contents:', flush=True)
    for key, value in result.items():
        arr = np.asarray(value)
        detail = f'value={arr}' if arr.size <= 3 else f'shape={arr.shape}'
        print(f'  {key}: {detail}; dtype={arr.dtype}', flush=True)
    save_start = time.perf_counter()
    try:
        np.savez(tmp, **result)
        tmp.replace(output)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    save_elapsed = time.perf_counter() - save_start
    elapsed = time.perf_counter() - t0
    print(f'\nSaved: {output.resolve()}')
    print(f'File size: {output.stat().st_size / 1024**3:.3f} GiB')
    print(f'Filtering runtime: {filter_elapsed:.2f} s')
    print(f'Writing runtime: {save_elapsed:.2f} s')
    print(f'Total snapshot runtime: {elapsed:.2f} s ({elapsed/60:.2f} min)', flush=True)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshots', nargs='+', type=int, default=SNAPSHOT_NUMBERS)
    parser.add_argument('--input-dir', type=Path, default=INPUT_DIR)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT_DIR)
    parser.add_argument('--overwrite', action='store_true', default=OVERWRITE)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    batch_start = time.perf_counter()
    completed = 0
    try:
        for number in args.snapshots:
            completed += int(process(number, args.input_dir, args.output_dir, args.overwrite))
            gc.collect()
    finally:
        elapsed = time.perf_counter() - batch_start
        print(f'\nBatch: {completed}/{len(args.snapshots)} snapshots newly saved')
        print(f'Total batch wall time: {elapsed:.2f} s ({elapsed/60:.2f} min)', flush=True)


if __name__ == '__main__':
    main()
