# Replication of the Section 9 phase-sampling experiments

The root holds the initial study. follow/ holds the revised rule. No external data are needed for these experiments. The older orbital, device and matrix results are separate. Environment: Linux x86-64, Intel Core i7-9700, Clang 14, libstdc++, Python 3.10 and NumPy 1.21.5. Do not use fast math. The normal distribution, shuffle, transcendental calls, precision settings and library versions can affect reproducibility. Use a fresh extraction.

```sh
sha256sum -c SHA256SUMS
python3 audit.py
python3 score.py
python3 budget.py
(cd follow && python3 compare.py && python3 certificate.py && python3 budget.py)
bash replicate.sh
```

replicate.sh regenerates starting states and headers, builds C++ and compares the main adaptive, gated uniform, raw uniform and target outputs byte for byte for both panels. To reproduce every additional schedule, run bash launch.sh in each folder separately in a disposable copy. This rewrites the local manifest. Original locked predictions are in pred-* and original hashes in frozen. Confirmation of local order is not third-party registration. Follow-up results were generated after seeing the first study. The historical design search is documented in S10. The model source orig.cc is used only to generate model.hpp. The actual sampler is adaptive.cc in each folder.

For a timing rerun compile timing.cc using clang++ -O3 -std=c++17 -ffp-contract=off and run on one available core via taskset -c 6 ./a.out > timed in a fresh copy. Use a core allowed on the local system. Run python3 budget.py with the recorded timed to reconstruct the manuscript estimates. Wall times vary. In follow/ use the same compiler options on direct.cc and save the pinned output as direct.log. The timing harness renames the application entry point, which is never called. The recorded timing uses only the final single-core sweeps. The time mixture may fail to bracket on another machine.

pred-M-I stores 160 x 30 rows, columns candidate prediction, static, sampling scale and additional rounds. For mode 2 (adaptive) and 3 (equal-weight switch) apply the three-scale test in score.py. Mode 1 fixes the remainder expansion at two additional nodes per stratum in the initial panel. 128 is stratified uniform, 129 regular offset, 103/105/106 use three/five/six nodes per stratum for time interpolation. 512 uses the whole pilot in the initial study. I indexes chain, rotor, ring, field and Kepler from 0. Each seed has six doubling step sizes starting at .0005, five splits in order 1:1, 1:2, 1:3, 2:3, 3:5. obs--1-I stores the binary64, sequential and balanced low-precision targets. Only column one enters these tests. The score scripts print differences relative to each comparator. Calibration uses the first 64 full grids, validation the last 96. All 160 grids enter point forecast loss because point forecasts do not use the calibrated radius.
