# Kepler replication

This package covers the new tests in Section 6 and S6–S7, plus the retrospective five-model comparison. Other experiments (including BFSS, figures and coupled tests) are in sibling directories. No external access is required for these scripts. Tested with Python 3.10.12 and NumPy 1.21.5 on Linux with a 64-bit long-double significand. Last-bit and tie behavior may change across platforms. Work in a fresh copy to retain the original records.

Run the following commands from the extracted directory.

```sh
sha256sum -c SHA256SUMS
python3 predict.py
sha256sum -c locked
python3 measure.py
python3 score.py
python3 diagnostic.py
python3 phasecheck.py
python3 meter.py
python3 history_check.py
```

The first two scripts regenerate the pilot and targets, including calibration before validation. Compare subsequent stdout with score.log, verified.log, conditional.log, meter.log and history.log respectively. The last script uses archived observations in history. The local manifest locked dates from before continuous runs and establishes file identity only. It is not third-party registration.

- prediction.npy has axes [30 conditions, 10 fields, 160 seeds]. Conditions follow predict.pairs, ordered by ascending step then split. Fields are the five Table 3 rows, B, H, P, M, W. The last five quantities use local averages and the common factor 12 convention.
- cal.npy and test.npy are 30 by 64 and 30 by 96. radius.npy is a scalar. The maximum is taken within seed across all conditions, including equal splitting. score.py prints results with and without equal splitting before the all-grid coverage summary.
- diagnostic.py recomputes trajectories for the 16-seed subset. Mode labels raw, low, ext, direct, centered, only, last denote reconstructed FP64, low, direct extended, direct FP64, centered FP64, stored FP32 determinant from FP64 reconstructed or direct momentum respectively. Bound indices 0,1,4 correspond to FP64, Low, Store. The line labelled ties counts possible quarter-grid hits (a superset of ties). Moment rows give signed then absolute seed means.
- phasecheck.py uses observed displacements. meter.py decomposes the readout effect. These are retrospective diagnostic calculations. None uses inference based on treating time samples or particles as independent seeds.
