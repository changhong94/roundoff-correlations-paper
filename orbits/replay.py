"""Verify the archive then reproduce its derived files in an isolated copy."""

import csv
from hashlib import sha256
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile
import math

ROOT = Path(__file__).resolve().parent


def verify():
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        if sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(name)
    with (ROOT / "provenance.csv").open() as file:
        rows = list(csv.DictReader(file))
    if len(rows) != 12:
        raise ValueError("Expected 12 outcome links")
    for r in rows:
        for key in ("forecast", "outcome"):
            if sha256((ROOT / r[key]).read_bytes()).hexdigest() != r[key + "_hash"]:
                raise ValueError(r[key])
    print("Manifest and prediction records verified", flush=True)


def compare(a, b):
    with a.open() as left, b.open() as right:
        for i, (x, y) in enumerate(
            zip(csv.reader(left), csv.reader(right), strict=True)
        ):
            for u, v in zip(x, y, strict=True):
                if u != v and not math.isclose(
                    float(u), float(v), rel_tol=1e-8, abs_tol=1e-10
                ):
                    raise ValueError((a.name, i, u, v))


def main():
    verify()
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / "replay"
        shutil.copytree(ROOT, dest)
        paths = [
            Path("results/orbits") / (n + ".csv")
            for n in "curves scores methods differences strata resolution replication speed stages windows paired paired_cells".split()
        ]
        paths.extend(
            map(
                Path,
                (
                    "results/universal/summary.csv",
                    "paper/matrix.csv",
                    "paper/repeat.csv",
                ),
            )
        )
        images = [
            Path("paper") / (n + ".png") for n in ("transfer", "phase", "extrapolation")
        ]
        for path in paths + images:
            (dest / path).unlink()
        env = {
            **os.environ,
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "MPLCONFIGDIR": str(Path(tmp) / "mpl"),
        }

        def run(*args):
            print("Running", args[0], flush=True)
            subprocess.run([sys.executable, *args], cwd=dest, env=env, check=True)

        run(
            "-m", "unittest", "test_orbits", "test_gauss", "test_universal", "test_warm"
        )
        for name in (
            "audit_math",
            "universal_stats",
            "orbit_stats",
            "paired_audit",
            "pilot_resolution",
            "plot_universal",
            "plot_orbits",
        ):
            run(name + ".py")
        for path in paths:
            compare(ROOT / path, dest / path)
        for path in images:
            if not (dest / path).read_bytes().startswith(b"\x89PNG\r\n\x1a\n"):
                raise ValueError(path)
        if os.environ.get("PAPER_PLOTS"):
            out = Path(os.environ["PAPER_PLOTS"])
            out.mkdir()
            for path in images:
                shutil.copyfile(dest / path, out / path.name)
        print("Verified 15 CSV files and regenerated three plots.")
if __name__ == "__main__":
    main()
