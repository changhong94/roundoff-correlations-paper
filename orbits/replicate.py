"""Independent large-rank replication. One half of the seeds per GPU."""

import multiprocessing as mp
import sys
from scale_split import study, PAIRS

if __name__ == "__main__":
    half = int(sys.argv[1])
    assert half in (0, 1)
    start = 14000 + 15 * half
    with mp.get_context("spawn").Pool(5) as pool:
        for n, batch, steps in [(128, 15, 512), (256, 15, 512), (512, 5, 256)]:
            for first in range(start, start + 15, batch):
                study("cuda32", n, batch, steps, range(len(PAIRS)), first, pool)
