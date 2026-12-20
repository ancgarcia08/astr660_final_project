# Numerical Modeling and Multi-scale Velocity Filtering of a Perseus-like Galaxy Cluster using GAMER

ASTR 660 — Computational Astrophysics Final Project

**Author:** Allen Neil C. Garcia

**Student No.:** 115025892

This repository contains the Python scripts and reference data required to reproduce the computational and scientific analyses presented in the final project report.

## 1. Installation

### Clone the repository

```bash
git clone https://github.com/ancgarcia08/astr660_final_project.git
cd astr660_final_project
```

### Create the Conda environment

```bash
conda env create -f environment.yml
conda activate astr660-proj
```

### Install the modified cluster_generator package

The initial condition generation and convergence scripts require the modified version of `cluster_generator` developed for this project.

Clone the package **outside the project repository**:

```bash
cd ..

git clone -b from_temp_and_tden \
    https://github.com/ancgarcia08/cluster_generator.git

cd cluster_generator

git checkout c63a208a615d01dd8554b9c5aa4991e8f7d19d03
```

### For users running on CICA, load the following:

```bash
module load python/3.12_miniforge
module load gcc/9.4.0
```

Users on other systems should ensure that a compatible C compiler is available.

Install the package:

```bash
python -m pip install -e . --no-build-isolation
```

Verify the installation:

```bash
python -m pip check
```

Return to the project repository:

```bash
cd ../astr660_final_project
```

## 2. Data Preparation

The HSE reference data are already included in the repository:

- `data/hse_profiles.npz`
- `data/Record__Conservation`

The original GAMER snapshots are not included due to their large file sizes.

To reproduce the turbulence analysis, download the representative AGN-cooling simulation snapshot:

**https://drive.google.com/file/d/10b39eZaiCxGAyNOvcbvmfF63Cw7SYxkt/view?usp=sharing**

Place the downloaded snapshot in the `data/` directory without
changing its filename.

The directory should contain:

```text
data/
├── README.md
├── Data_000480
├── hse_profiles.npz
└── Record__Conservation
```

## 3. Initial Condition Generation

Generate the Perseus-like hydrostatic cluster model and GAMER-compatible initial conditions:

```bash
python initial_conditions/ic_generation.py
```

Perform the numerical convergence test:

```bash
python initial_conditions/ic_convergence.py
```


## 4. Hydrostatic Equilibrium Verification

Reproduce the HSE analysis using the supplied reference profiles:

```bash
python hse_verification/hse_analysis.py \
    --profiles data/hse_profiles.npz
```

Reproduce the gas mass conservation analysis:

```bash
python hse_verification/hse_conservation.py \
    --record data/Record__Conservation
```


## 5. Turbulence Analysis

The following three scripts must be executed sequentially.

### Step 1: Extract simulation fields

```bash
python turbulence/field_extractor.py
```

### Step 2: Separate bulk and residual motions

```bash
python turbulence/turb_filter.py
```

### Step 3: Generate scientific analysis and figures

```bash
python turbulence/turb_analysis.py
```

By default, these scripts process `Data_000480` using a 200 kpc diameter analysis region, AMR level 5, and a maximum filtering radius of 50 kpc.

## 6. Numerical Validation

Validate the multiscale filtering implementation using synthetic uniform, shear, and mixed velocity fields:

```bash
python turbulence/turb_validation.py
```

The synthetic fields are generated internally.

## 7. FFT Performance Benchmark

Compare direct convolution and FFT-based convolution:

```bash
python turbulence/turb_benchmark.py
```

The default benchmark uses analysis grid sizes of $16^3$, $32^3$, $48^3$, and $64^3$ cells, filtering radii of $4$ and $8$ cells, and three repetitions per configuration.

For a faster preliminary test:

```bash
python turbulence/turb_benchmark.py \
    --grid-sizes 8 16 \
    --radii 2 4 \
    --repeats 1
```


## 8. Generated Outputs

Generated numerical results and figures are automatically saved in the following directories:

```text
data/processed/
├── initial_conditions/
├── hse_verification/
└── turbulence/

figures/
├── initial_conditions/
├── hse_verification/
└── turbulence/
```

To replace existing outputs, use the `--overwrite` argument
for scripts supporting this option.

## 9. Computational Requirements

The original simulations and analysis were performed on the CICA high-performance computing cluster.

The Python analysis scripts do not require a GPU or a compiled GAMER executable.

However, AMR field extraction, multiscale FFT filtering, and direct convolution benchmarking can be computationally demanding. Substantially longer execution times may be experienced on machines with more limited computational resources.

Execution times and measured speedups are hardware-dependent and may vary between repeated trials.

## 10. Simulation Configuration

For reference, the GAMER compilation configuration, simulation input parameters, and initial condition files are provided in the `simulation/` directory.

Rerunning the original hydrodynamical simulations is not required to reproduce the supplied analyses.