# Calibration and model error • Section 9 and S14–S19

No external data access required. Tested with Linux x86-64, Clang 14, libstdc++, NumPy 1.21.5, Python 3.10. Use a fresh extraction. This package covers the new studies only. See ../sampling for the earlier adaptive experiments. Floating point, random normal and shuffle implementations can change results across machines.

Read-only analysis of saved arrays:

```sh
sha256sum -c SHA256SUMS
python3 analyze.py
python3 paired.py
python3 checks.py
python3 decisions.py
python3 timing.py
(cd transfer && python3 check.py)
```

To recompute the two panels run bash replay.sh. It checks locked manifests, rebuilds the solver, regenerates the cohorts and compares predictions and observed statistics byte for byte. To regenerate the permutation diagnostics run bash repeats.sh then python3 mechanism.py. It generates about 150 MiB of temporary arrays. The first ordering is checked against both stored forecasts. decomp.npy axes are system, seed, ordering, and component. Components are the dense squared-error contrast, cross term, final loss difference, stopping, linear, nonlinear ratio, last switch, and an additional numerator-only diagnostic. Units are one millionth. For timing use clang++ -O3 -ffp-contract=off -std=c++17 clock.cc -o clock then run on one available pinned core, for example taskset -c 6 ./clock > wall. Times vary. Rerun timing.py to check prediction totals.

history.npz contains the original V5.3 second panel forecasts and labels and the later 512-node replay for those same inputs. The five systems are chain, rotors, ring, field, Kepler. Keys s,d,y,f,sw,ad,se are static, raw minus static, observed statistic, dense reference, fixed switch, adaptive and sampling scale. train.py fits params and matched.npz from that file only. The 25 rows of params are five systems each for direct weights, dense weights, cross moments, second moments of d and model MSE. Six columns span step sizes from .0005 to .016 by doubling. weights.csv also gives observed losses for inspection. Only the first five columns and decision were available before evaluating the new grid. Decision raw vs static compares endpoints, not the two fitted weights. The calibrated blend is static + weight times d.

pred-3-I contains fixed-density predictions before the final switch, pred-2-I is the adaptive analogue and pred-512-I is the dense diagnostic. The four columns give estimate, static, scale, and refinement count. Only the first column of obs--1-I is used. Rows are ordered by seed then step then split. All methods use the exact same target within a setting. The matched historical threshold is trained using only the earlier panel. Transfer never uses old cell-specific controls or labels to adjust its slopes. The broken Kepler input range on the first transfer attempt produced no Kepler forecasts or targets.  The corrected panel is locked in transfer/locked. SHA files are evidence of local file identity, not external preregistration.

The operating comparison fixes online work. Direct fitting requires historical target integrations; the dense fit can be trained without them. Wall-clock results exclude training and seed generation. These studies optimize a lag statistic, not positions, velocities or future physical trajectories.

## S17 and S18

Run OPENBLAS_NUM_THREADS=1 python3 stress.py > local-stress.txt and compare with stress.txt. Each fixed line gives five observed paired differences. The seven refit lines per panel give the bootstrap mean and central 95% range for all systems, excluding chain, then each system separately. LOSO 0 and 1 pool observed and dense fits respectively. The two cheap lines list policy indices (0 historical, 1 sampled, 2 static), MSE and excess over the direct fit with conditional test intervals. These are post hoc analyses. Run python3 amortize.py to check the arithmetic based on published rounded timings. S12 historical timings come from the earlier study. No new hardware timing is claimed.

## S19
Run python3 s19/check.py > out.txt and compare with s19/results.txt. Run python3 s19/table.py for the ten table rows. Columns in results.txt are system, panel (0 A, 1 B), exclude equal splits, five MAEs in Table 3 order, then paired differences and pointwise interval endpoints in thousandths for full minus persistence and full minus corrected denominator. Panel A uses archive.npz arrays P and Y. Panel B uses the second half of each r-128 and r-0 file. To regenerate these latter files in a scratch copy, enter s19, run python3 starts.py and compile clang++ -std=c++17 -O3 -ffp-contract=off independent.cc -o independent. Run ./independent i n > r-n-i with i from 0 to 4 and n in 0,128, substituting numbers throughout. This is an internal implementation check.
