# Transfer tests

C++17 (GCC 11.4, libstdc++ on x86-64 Linux), Python 3.10.12, NumPy 1.21.5. No network, GPU or NPU required. Long double has 64 significand bits here. The C++ standard does not specify all random distribution implementations. Different math libraries and operation orders may affect last bits and trajectories. Work in a fresh extracted directory to retain the recorded evidence. This package covers new S8–S9 only. See ../kepler for the Kepler tests.

```sh
set -eu
sha256sum -c SHA256SUMS
g++ -O3 -std=c++17 -ffp-contract=off forecast.cpp -o forecast
./forecast > forecasts.csv
bash run.sh
python3 score.py > scores.new
cmp scores.new scores
g++ -O3 -std=c++17 -ffp-contract=off verify.cpp -o verify
./verify > alternate.csv
python3 verify.py > controls.new
cmp controls.new controls
```

The locked file records the plan, predictor, model definitions and predictions before continuous runs. This is a local sequence, not external preregistration. run.sh checks these digests, runs calibration, saves radii, then evaluates validation. A fresh-directory repeat reproduced forecasts.csv, cal.csv, radius.txt, test.csv and scores byte for byte. The verification script also recomputes selected cells by the original unsplit numerator and denominator formulas, and recomputes observables after reconstructing integer momentum. It shares the solver. The Low transfer diagnostic with the original binary64 bands is exploratory.

CSV files have no header. The first five fields are model m (chain, rotor, ring, field indexed from zero), seed index i (seed 850000+1000m+i), step index k (h=.0005 times two to the k), a, b. forecasts.csv then contains Static, Persistence, Add M, Add W and Full. cal.csv and test.csv each contain four blocks (extended reference, binary64, Store, Low). Each block has the statistic, norm perturbation bound against extended, then A,B,C of S7 using binary64 increments as baseline. For each m, alternate.csv has 30 settings in original order for each of i=0,64,159, with recomputed forecast and observation. scores and controls contain all printed summaries, including sensitivity comparisons.
