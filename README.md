# Predicting roundoff-induced correlations in invariant increments of Hamiltonian splitting methods

**Hong Chang** · [Preprint](paper/manuscript.pdf) · [Supplement S1–S19](paper/supplement.pdf) · [Release v1.2.1](https://github.com/changhong94/roundoff-correlations-paper/tree/v1.2.1)

This repository supplies the code, parameters and numerical records for reproducing the paper. The measured quantity is the sum of adjacent inner products of invariant increments divided by their total squared norm. Forecasts, calibration sets and observed trajectories have different roles. Preserve each seed's entire grid when resampling. Stored outputs include the reductions used by the analysis, rather than every state of every trajectory. The solvers generate the trajectories.

## Start from a clean checkout

Use the supplied ZIP or clone the tag. Linux x86-64, Bash, GNU coreutils and CPython 3.10 are the reference platform. Run from the directory containing this README. No credentials or accelerator are needed to analyze the supplied data. Dependency installation needs network access unless packages are available locally.

~~~bash
git clone --depth 1 --branch v1.2.1 https://github.com/changhong94/roundoff-correlations-paper.git
cd roundoff-correlations-paper
# For a ZIP, start here after entering the extracted directory.
bash reproduce_cpu.sh quick       # archived analyses
bash reproduce_cpu.sh standard    # CPU, BFSS through 16,384 steps
bash reproduce_cpu.sh full        # CPU, BFSS through 100,000 steps (default)
# Hardware mode in a matching vendor environment. Choose one.
python3 run.py hardware --device cuda --rank16-only
python3 run.py hardware --device npu --rank16-only
~~~

### What the four modes check

* **Quick** verifies the manifest, runs nine analysis groups, checks the phase kernel, replays statistical summaries and recreates three paper figures from archived data.
* **Standard** adds nine CPU groups including both sampling cohorts, independent S19 controls and three rank-16 BFSS arms. It compares the first two CPU checkpoints (4,096 and 16,384) with the corresponding rows of the longer records.
* **Full** runs the same checks and continues the BFSS calculation through 32,768, 65,536 and 100,000 steps. Both CPU modes start from the supplied inputs and save the fresh records and paired intervals in cpu-matrix. The fresh rank-16 Gauss ratios use only CPU trajectories. The physical-error analysis uses the archived CUDA binary64 reference. Device-specific experiments and the larger ranks use stored records in CPU modes.
* **Hardware** with --rank16-only runs all three native single-precision arms on the selected device and compares five checkpoints per seed against the archives. Omit that flag for the broader suite (117 files for CUDA or 28 for Ascend). Outputs include device-data and comparison.json. There is no CPU fallback. Different hardware, libraries and operation order can lead to divergent long trajectories. Inspect the field differences and ratios before interpreting a numerical failure. The rank-16 path was exercised on both devices. The broader suite's comparator was tested on archived files.

CPU modes require CPython 3.10 with venv and pip. Standard and full also use g++, clang++, awk and sed. The driver reuses matching packages or creates isolated environments in .repro-env (NumPy 1.21.5 for analysis, NumPy 2.2.6 and Matplotlib 3.10.9 for plots). Use PYTHON=python3.10 bash reproduce_cpu.sh to choose the interpreter. BLAS implementations can affect BFSS results. The reference CPU run used Ubuntu NumPy 1.21.5 with the distribution reference BLAS. For a reference installation on Ubuntu 22.04, install python3-numpy, libblas3, python3-venv, python3-pip, g++ and clang from the distribution. Standard and full prefer /usr/bin/python3 for analysis when the matching distribution NumPy and reference BLAS 3.10.0 are available. The driver puts the reference BLAS directory first in the child library path. Otherwise, a pip wheel may use a different BLAS. In a one-seed check of the equal arm at step 4096, the wheel gave g2 = 4.32465e-7 versus 4.37201e-7 in the reference environment. Use the reference environment for strict replay.

Each run writes logs, report.html and report.json under runs in a new directory. Use bash reproduce_cpu.sh full --jobs 2 --output runs/my-run to limit concurrent groups. Individual experiments can start additional workers. An unsuccessful check returns a nonzero exit status. The driver first compares file bytes. For numeric CSV comparisons the relative tolerance is 1e-8 with zero absolute tolerance. Text, binary and internal script checks may be stricter. Image hashes are reported separately because fonts and rendering libraries can change PNG bytes.

### Optional manual analysis

~~~bash
python3 reproduce.py verify
python3 -m venv .analysis
source .analysis/bin/activate
python3 -m pip install numpy==1.21.5
for task in kernel kepler transfer matrix particles charges sampling risk
do
    python3 reproduce.py "$task" || exit 1
done
deactivate
python3 -m venv .plots
source .plots/bin/activate
python3 -m pip install -r orbits/requirements.txt
python3 reproduce.py orbits
deactivate
~~~

The two environments separate the original statistical routines from the newer plotting stack. Use the corresponding environment for each command below. Results go to stdout. The driver verifies SHA-256 digests and runs scripts in disposable copies. Some tasks compare stored files directly, while others print results for comparison with the tables. Run the verification before editing anything. Floating-point results can change with hardware, fused instructions, library versions and random number implementations. Exact file comparisons apply to matching environments. Hashes establish file identity, not external preregistration.

## Find a result

|Paper location|Directory and inputs|Computation and checks|
|---|---|---|
|§§2–5, Fig. 1, Table 1|[orbits](orbits) · results/universal|symmetry.py and step_scan.py simulate the stage decomposition. universal_stats.py produces summary.csv. The 1:2 soft Kepler row separates the negative shared term and the positive remainder. plot_universal.py draws transfer.png.|
|§5, S5|[kernel](kernel) · kernel.txt|kernel.py integrates linear factors between jumps with exact rational arithmetic. independent.py uses three interior nodes per interval to check all 1,015 cases.|
|§§5–8, Figs. 2–3, Tables 2 and 5|[orbits/results/orbits](orbits/results/orbits)|orbit_stats.py produces curves, scores, strata, speed, stages and windows. paired_audit.py matches seeds by key, pilot_resolution.py varies quadrature. plot_orbits.py draws phase.png and extrapolation.png. The Kepler cell MAE in scores.csv is about 0.00216 for pred.|
|§6, Tables 3–4, S6–S7|[kepler](kepler/README.md) · prediction.npy, cal.npy, test.npy|score.py evaluates five forecasts and the simultaneous grid band. See the five seed MAEs beginning 0.27871 and ending 0.01623. diagnostic.py, phasecheck.py and meter.py isolate readout and phase effects.|
|§8, Table 6, S1–S3|[particles](particles) · hold, hold-target, n64-pred, n64-out, la, sp8/sp32 and st8/st32 CSVs|reproduce.sh generates full-grid.csv, grouped estimates and audits in a new subdirectory. study and interior compare pilot and probe costs. thermostat.cpp evaluates selective merging. stages.cpp and stage-repeat.cpp compare coefficients and position errors. Use the 84000 and 87000 groups in full-grid.csv for Table 6.|
|§8, S4|[charges](charges) · p/t pairs, hp/ht and gp/gt files|results.py transfer produces cross.csv. checks.py evaluates independent rotor replication, gate_score.py includes Toda. The fixed 1:2 rotor means at the first two steps are about +0.06956 and −0.12578.|
|§8, S8–S9|[transfer](transfer/README.md) · forecasts.csv, cal.csv, test.csv|score.py covers the four transferred systems, error contrasts, readout variants and sign calibration. verify.cpp and verify.py provide additional checks.|
|§9, S10–S12|[sampling](sampling/README.md) · initial panel and follow/|score.py, follow/compare.py and follow/certificate.py evaluate forecasts and coverage. budget.py uses recorded timings. A visit covers one midpoint and one setting. Static is cheaper.|
|§9, Table 7, S14–S19|[risk](risk/README.md) · history.npz, params, pred-*, obs-*, decomp.npy, transfer/, s19/|train.py estimates slopes. analyze.py and transfer/check.py evaluate original and changed splits. Mechanisms are decomposed in mechanism.py. stress.py refits and holds out systems. amortize.py uses timing inputs. s19/check.py compares numerator corrections with normalization fixed. Direct-fit MSE times one million is 769.90 and 848.38.|
|§9 and S13|[orbits](orbits) and [matrix](matrix)|paper/matrix.csv, paper/repeat.csv and results/orbits/methods.csv cover small-window controls in orbits. In matrix, native_stats.py computes paired ratios in results/native/summary.csv. At rank 16, step 100000 and field g2 the split/equal ratios round to 0.495 for CPU, 0.497 for CUDA and 0.491 for Ascend.|

The supplement gives model equations, seed schedules, bootstraps, stopping rules and timing protocols. For the five-system experiments, the order is chain, rotors, ring, field and softened Kepler. A grid contains six step sizes and five splits. File rows sharing the same seed are paired. A held-out test is separate from an exploratory analysis of the same records. Older labels in methods notes identify experimental cohorts. The PDFs in paper/ define the reported results.

## Regenerate results

Use a fresh working copy for each experiment. Scripts may overwrite intermediate files or require output files to be absent. Use one BLAS thread. For the C++ experiments use GCC 11.4 or Clang 14 with libstdc++ and C++17, as specified in the individual directories. Avoid fast math and floating-point contraction. The timing experiments used a pinned i7-9700 core. New elapsed times are machine dependent.

~~~bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
# In the analysis environment, from a disposable checkout
(cd kernel && python3 kernel.py | cmp - kernel.txt && python3 independent.py)
(cd particles && bash reproduce.sh recompute)
(cd charges && bash replay.sh)
(cd sampling && bash replicate.sh)
(cd risk && bash replay.sh && bash repeats.sh && python3 mechanism.py)
~~~

In particles the first command with recompute compiles the C++ solvers and creates a replay.* directory. Compare full-grid.csv and the paired summaries to the archived files, keeping measured time columns separate. In charges replay.sh checks cross.csv, holdout.csv, gated.csv and nonmerge.csv. In sampling the two panels each use 160 seeds per system. In risk the main 256-seed and changed 160-seed trials reuse the fitted parameters. The repeated ordering test writes about 150 MiB of scratch arrays. For fitting from stored history use python3 train.py in risk before comparing params with a pristine copy. See the linked folder READMEs for the Kepler and four-system regeneration commands, timing reruns and S19 solver.

### Orbital CPU calculations

Use NumPy 1.21.5 for new trajectories. Start with an empty output directory. The pilot and target calculations share initial states. Keep both sets of files.

~~~bash
export R="$PWD/orbits" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir orbital-run && cd orbital-run
set -e
for s in phase_forecast phase_probe composition_forecast lag_forecast
do python3 "$R/$s.py"; done
for s in orbital_regimes native_check unseen
do python3 "$R/$s.py" forecast; done
for i in 0 1 2 second; do python3 "$R/validate_phase.py" "$i"; done
for i in 0 1 2 3 4; do python3 "$R/orbit_tests.py" "$i"; done
for i in 0 1 2 3; do python3 "$R/validate_composition.py" "$i"; done
python3 "$R/validate_lags.py"
python3 "$R/orbital_regimes.py" actual
python3 "$R/native_check.py" actual
python3 "$R/unseen.py" outcome
mkdir universal && cd universal
python3 "$R/symmetry.py"
python3 "$R/step_scan.py"
~~~

Compare new files to orbits/results/orbits and the universal subdirectory to orbits/results/universal. To analyze changed inputs, place them into the corresponding folders of a scratch copy and run the following from the repository root with the plots environment. This skips the frozen input hash check. It retains the regenerated PNGs and tables.

~~~bash
(cd orbits && for s in universal_stats orbit_stats paired_audit pilot_resolution plot_universal plot_orbits
do python3 "$s.py" || exit 1; done)
~~~

### Rank-16 analysis and rank-512 timing

For the CPU-only Gauss reduction run `python3 matrix/gauss_report.py matrix/results/native 100000` from the repository root. For each checkpoint, average squared Frobenius displacements from the stored initial charge across seeds 42000–42031 within each arm, then divide by the equal-arm average. Use 20,000 paired bootstrap draws over seeds. The extension beyond 16,384 CPU steps followed inspection of the accelerator results. CPU prediction-error cells are blank because the separate accelerator calibration panel has no CPU counterpart.

The [recorded timings](matrix/costs.json) cover the three rank-16 arms together, excluding environment setup. They also include a separate rank-512 probe. Run `python3 matrix/step_cost.py cpu` with the reference BLAS or replace cpu by cuda or npu on the corresponding host. The probe uses a synthetic Hermitian state and zero velocity. It measures one equal-split trajectory after warm-up, without diagnostic readout. Projected times for 100,000 steps multiply the median step time by 100,000. Multiplying again by 96 models three sets of 32 serial trajectories. These projections exclude parallel speedup, resource contention and performance changes over time. The paper's actual rank-512 science experiment spans 256 steps.

### Matrix hardware controls

For new hardware runs, use separate environments and an empty output directory per platform. Use one visible accelerator per process. The recorded NVIDIA environment was RTX 4080 SUPER, PyTorch 2.6.0+cu124 and NumPy 1.26.4. Ascend used 910B2, CANN 9.1.0, Python 3.11, PyTorch 2.10.0+cpu and torch_npu 2.10.0.post4. Disable TF32/HF32 as in the code. The stored native inputs are projected on CPU before FP32 conversion. Retain the input files for cross-platform comparisons. Values from new device runs need not be bitwise identical to earlier runs.

~~~bash
# Start in a disposable copy of the repository root
export R="$PWD/orbits" M="$PWD/matrix" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir device-run && cd device-run
# Link the archived initial states, or run python3 "$M/native_inputs.py" instead.
for f in "$M"/init*.npz; do ln -s "$f" .; done
sha256sum -c "$M/results/native/inputs.sha256"
# CPU only
mkdir -p results/native
python3 "$M/native_cpu.py" init16_42000.npz 100000
# CUDA only
for spec in "64 30 1024" "128 12 512" "256 12 512" "512 4 256"
do python3 "$R/scale_split.py" cuda32 $spec; done
for i in 0 1; do python3 "$R/replicate.py" "$i"; done
python3 "$M/native_transfer.py" cuda 16 41000
for n in 16 32 64 128; do python3 "$M/native_transfer.py" cuda "$n" 42000 equal split merged ref; done
# Ascend only
python3 "$R/scale_split.py" fp32 32 30 1024
for m in verlet dkd minimum_norm yoshida
do python3 "$R/bfss_methods.py" "$m:1" "$m:2" "$m:3"; done
python3 "$M/native_transfer.py" npu 16 41000
for n in 16 32; do python3 "$M/native_transfer.py" npu "$n" 42000; done
~~~

Place scale_split outputs in orbits/results/universal and replicate and bfss_methods outputs in orbits/results/orbits. The native CSVs belong in matrix/results/native, including those in the CPU output subdirectory. Run native_stats.py and python3 -m unittest test_native from matrix. The paired device summaries compare means over matched seeds. They do not measure prediction of an individual chaotic trajectory. See the preprint's disclosure on AI use for the scope of AI assistance in this work.
