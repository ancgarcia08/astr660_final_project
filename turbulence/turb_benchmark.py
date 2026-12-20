"""Benchmark direct versus FFT spherical density-weighted local averaging.

Measures one velocity component at one fixed radius, not the full adaptive
multiscale decomposition. Both methods use identical physically padded data,
kernels and crops. Times are median wall-clock seconds over repeated calls.
"""
import argparse
import csv
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import convolve, fftconvolve

from turb_filter import spherical_kernel

ROOT = Path(__file__).resolve().parents[1]
GRID_SIZES = [16,32,48,64]
FILTER_RADII = [4,8]
N_REPEATS = 3
SEED = 42


def generate_fields(n,padding,rng):
    shape = (n+2*padding,)*3
    rho = 1e-25*np.exp(rng.normal(0,0.5,size=shape))
    velocity = rng.normal(0,300e5,size=shape)
    crop = (slice(padding,padding+n),)*3
    return rho,velocity,crop


def direct_average(rho,velocity,kernel,crop):
    denominator = convolve(rho,kernel,mode="same",method="direct")[crop]
    numerator = convolve(rho*velocity,kernel,mode="same",method="direct")[crop]
    return numerator/denominator


def fft_average(rho,velocity,kernel,crop):
    # Same convolution operations used in turb_filter.filter_fields.
    denominator = fftconvolve(rho,kernel,mode="same")[crop]
    numerator = fftconvolve(rho*velocity,kernel,mode="same")[crop]
    return numerator/denominator


def benchmark(function,*args,repeats):
    times=[]
    for _ in range(repeats):
        t0=perf_counter()
        result=function(*args)
        times.append(perf_counter()-t0)
    return result,float(np.median(times))


def run_benchmark(grid_sizes,radii,repeats):
    rng=np.random.default_rng(SEED)
    records=[]
    for radius in radii:
        kernel=spherical_kernel(radius)
        for n in grid_sizes:
            rho,velocity,crop=generate_fields(n,radius,rng)
            print(f"Grid: {n}^3 | Radius: {radius} cells",flush=True)
            args=(rho,velocity,kernel,crop)
            direct,t_direct=benchmark(direct_average,*args,repeats=repeats)
            fft,t_fft=benchmark(fft_average,*args,repeats=repeats)
            error=np.linalg.norm(fft-direct)/np.linalg.norm(direct)
            max_error=np.max(np.abs(fft-direct))
            speedup=t_direct/t_fft
            if not np.isfinite(error) or error>1e-10:
                raise AssertionError(f"FFT and direct convolution disagree: relative L2 error {error}")
            records.append(dict(grid_size=n,analysis_cells=n**3,padded_cells=rho.size,
                           radius_cells=radius,kernel_cells=int(kernel.sum()),
                           direct_time=t_direct,fft_time=t_fft,speedup=speedup,
                           relative_error=error,max_abs_error=max_error))
            print(f"  Direct: {t_direct:.6f} s | FFT: {t_fft:.6f} s | "
                  f"Speedup: {speedup:.2f}x | Relative L2: {error:.6e} | "
                  f"Max absolute error: {max_error:.6e} cm/s",flush=True)
    return records


def make_plot(records,radii,path,show):
    plt.rcParams.update({"font.family":"serif","font.size":12,"mathtext.fontset":"stix"})
    fig,axes=plt.subplots(1,3,figsize=(14,4.5),constrained_layout=True)
    for i,radius in enumerate(radii):
        color=f"C{i%10}"
        subset=[row for row in records if row["radius_cells"]==radius]
        def values(key):
            return np.asarray([row[key] for row in subset])
        n=values("analysis_cells")
        axes[0].loglog(n,values("direct_time"),"o-",color=color,label=f"Direct, L={radius}")
        axes[0].loglog(n,values("fft_time"),"s--",color=color,label=f"FFT, L={radius}")
        axes[1].semilogx(n,values("speedup"),"o-",color=color,label=f"L={radius}")
        errors=values("relative_error")
        axes[2].loglog(n,np.where(errors>0,errors,np.nan),"o-",color=color,label=f"L={radius}")
    axes[0].set(title="Computational cost",ylabel="Execution time [s]")
    axes[1].set(title="FFT speedup",ylabel=r"$t_{\rm direct}/t_{\rm FFT}$")
    axes[2].set(title="Numerical agreement",ylabel=r"Relative $L_2$ error")
    axes[1].axhline(1,color="gray",ls=":")
    for ax in axes:
        ax.set_xlabel("Number of analysis cells")
        ax.legend(frameon=False)
        ax.grid(alpha=.15,which="both")
    fig.savefig(path,dpi=300,bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid-sizes",nargs="+",type=int,default=GRID_SIZES)
    parser.add_argument("--radii",nargs="+",type=int,default=FILTER_RADII)
    parser.add_argument("--repeats",type=int,default=N_REPEATS)
    parser.add_argument("--output-dir",type=Path,default=ROOT/"data"/"processed"/"turbulence")
    parser.add_argument("--figure-dir",type=Path,default=ROOT/"figures"/"turbulence")
    parser.add_argument("--overwrite",action="store_true")
    parser.add_argument("--show",action="store_true")
    args=parser.parse_args()
    if min(*args.grid_sizes,*args.radii,args.repeats)<1:
        parser.error("Grid sizes, radii and repeat count must be positive.")
    if len(set(args.grid_sizes))!=len(args.grid_sizes) or len(set(args.radii))!=len(args.radii):
        parser.error("Grid sizes and radii must be unique.")
    if not args.show:
        plt.switch_backend("Agg")
    csv_path=args.output_dir/"turb_fft_benchmark.csv"
    fig_path=args.figure_dir/"turb_fft_benchmark.png"
    if not args.overwrite and (csv_path.exists() or fig_path.exists()):
        raise FileExistsError("Benchmark outputs exist; use --overwrite.")
    start=perf_counter()
    records=run_benchmark(args.grid_sizes,args.radii,args.repeats)
    import pandas as pd
    df_benchmark = pd.DataFrame(records)
    print("\n" + "="*100)
    print("DIRECT VS. FFT CONVOLUTION BENCHMARK")
    print("="*100)
    print(df_benchmark.to_string(
        index=False,
        float_format=lambda x: f"{x:.6g}"
    ))
    args.output_dir.mkdir(parents=True,exist_ok=True)
    args.figure_dir.mkdir(parents=True,exist_ok=True)
    with csv_path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    print(f"Saved {csv_path}")
    make_plot(records,args.radii,fig_path,args.show)
    print(f"Saved {fig_path}")
    print(f"Total runtime: {perf_counter()-start:.2f} s")


if __name__=="__main__":
    main()
