"""Extract padded GAMER core fields for multiscale velocity filtering.

One uncompressed NPZ per snapshot. Physical quantities are stored in CGS.
"""
from pathlib import Path
import gc
import time

import numpy as np

# Repository root
ROOT = Path(__file__).resolve().parents[1]

# User parameters
SNAPSHOT_DIR = ROOT / "data"
SNAPSHOT_NUMBERS = [480]

CENTER_KPC = (2000.0, 2000.0, 2000.0)
CORE_DIAMETER_KPC = 200.0
LEVEL = 5
MAX_RADIUS_KPC = 50.0

OUTPUT_DIR = (
    ROOT / "data" / "processed" / "turbulence"
    / f"reduced_L{LEVEL}_core{CORE_DIAMETER_KPC:g}kpc_Rmax{MAX_RADIUS_KPC:g}kpc"
)

OVERWRITE = False


def extract_snapshot(number):
    import yt

    snapshot = SNAPSHOT_DIR / f'Data_{number:06d}'
    output = OUTPUT_DIR / f'reduced_{number:06d}.npz'
    if output.exists() and not OVERWRITE:
        print(f'Skipping {output}', flush=True)
        return
    if not snapshot.is_file():
        raise FileNotFoundError(snapshot)

    t0 = time.perf_counter()
    ds = yt.load(str(snapshot))
    if not 0 <= LEVEL <= ds.index.max_level:
        raise ValueError(f'Available levels: 0 to {ds.index.max_level}')

    lo = ds.domain_left_edge.to_value('cm')
    hi = ds.domain_right_edge.to_value('cm')
    dims = np.asarray(ds.domain_dimensions, dtype=np.int64) * int(ds.refine_by)**LEVEL
    spacing = (hi - lo) / dims
    h = float(spacing[0])
    if not np.isfinite(h) or h <= 0 or not np.allclose(spacing, h, rtol=1e-10, atol=0):
        raise ValueError('Positive cubic cells required')

    center = ds.arr(CENTER_KPC, 'kpc').to_value('cm')
    width = float(ds.quan(CORE_DIAMETER_KPC, 'kpc').to_value('cm'))
    core_radius = width / 2
    max_radius = float(ds.quan(MAX_RADIUS_KPC, 'kpc').to_value('cm'))
    if not np.isfinite(width) or not np.isfinite(max_radius) or width <= 0 or max_radius < 4*h:
        raise ValueError('Invalid analysis width or filtering radius')

    # Round the science cube outward and add a complete filtering halo.
    a = np.floor((center - core_radius - lo)/h + 1e-10).astype(np.int64)
    b = np.ceil((center + core_radius - lo)/h - 1e-10).astype(np.int64)
    pad = int(np.ceil(max_radius/h))
    p, q = a - pad, b + pad
    if np.any(p < 0) or np.any(q > dims):
        raise ValueError('Padded extraction exceeds simulation domain')
    shape = tuple(int(n) for n in q - p)
    analysis_shape = tuple(int(n) for n in b - a)

    print(f'Snapshot: {snapshot.name}; time: {ds.current_time.to("Gyr")}', flush=True)
    print(f'Level: {LEVEL}; h: {ds.quan(h, "cm").to_value("kpc"):.6f} kpc')
    print(f'Analysis grid: {analysis_shape}; padded grid: {shape}; padding: {pad}')

    # Explicit code_length conversion avoids the earlier yt unit mismatch.
    left_code = ds.arr(lo + p*h, 'cm').to('code_length')
    cg = ds.covering_grid(level=LEVEL, left_edge=left_code, dims=shape)
    if not np.allclose(cg.LeftEdge.to_value('cm'), lo + p*h, rtol=0, atol=h*1e-8):
        raise ValueError('Unexpected covering-grid left edge')
    if not np.allclose(cg.RightEdge.to_value('cm'), lo + q*h, rtol=0, atol=h*1e-8):
        raise ValueError('Unexpected covering-grid right edge')

    fields = {'density': 'g/cm**3', **{f'velocity_{axis}': 'cm/s' for axis in 'xyz'}}
    data = {}
    for name, unit in fields.items():
        print(f'Extracting {name}...', flush=True)
        data[name] = np.asarray(cg['gas', name].to_value(unit), dtype=np.float64)
        if data[name].shape != shape or not np.isfinite(data[name]).all():
            raise ValueError(f'Invalid field: {name}')
    if np.any(data['density'] <= 0):
        raise ValueError('Expected strictly positive density')

    # Publish the final filename only after successful writing.
    temporary = output.with_suffix('.tmp.npz')
    try:
        np.savez(
            temporary, **data,
            cell_size=h, left_edge=lo+p*h, right_edge=lo+q*h,
            analysis_start=a-p, analysis_stop=b-p,
            analysis_left_edge=lo+a*h, analysis_right_edge=lo+b*h,
            analysis_center=center, core_radius=core_radius,
            core_diameter=width, analysis_geometry='sphere',
            max_radius=max_radius, padding_cells=pad,
            level=LEVEL, time=float(ds.current_time.to_value('s')),
            snapshot=snapshot.name, snapshot_number=number,
            axis_order='xyz', length_unit='cm', velocity_unit='cm/s',
            density_unit='g/cm**3', time_unit='s',
        )
        temporary.replace(output)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    print(f'Saved {output} ({output.stat().st_size/1e9:.3f} GB)')
    print(f'Elapsed: {time.perf_counter()-t0:.2f} s', flush=True)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for i, number in enumerate(SNAPSHOT_NUMBERS, 1):
        print(f'\n[{i}/{len(SNAPSHOT_NUMBERS)}] Data_{number:06d}', flush=True)
        extract_snapshot(number)
        gc.collect()
    print('\nExtraction complete.', flush=True)


if __name__ == '__main__':
    main()
