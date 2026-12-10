"""Generate uniformly distributed or clustered test data.

Usage: gen_data.py <n> <d> <k> <output> [seed] [spread]

Every coordinate is drawn from the uniform distribution on [-100, 100].
With spread, k centers are drawn that way instead, and every point is
a random center plus Gaussian noise with standard deviation spread.
The seed defaults to 1, so the same arguments give the same data.
"""

import array
import random
import struct
import sys

CHUNK = 100_000  # points generated and written at once


def chunks(n, d, k, spread):
    """Yield the coordinates point by point, CHUNK points at a time."""
    if spread:
        centers = [[random.uniform(-100, 100) for _ in range(d)] for _ in range(k)]
    for start in range(0, n, CHUNK):
        m = min(CHUNK, n - start)
        if spread:
            yield [x + random.gauss(0, spread) for _ in range(m) for x in random.choice(centers)]
        else:
            yield [random.uniform(-100, 100) for _ in range(m * d)]


def main():
    if len(sys.argv) not in (5, 6, 7):
        sys.exit(__doc__)
    n, d, k, path = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    seed = int(sys.argv[5]) if len(sys.argv) >= 6 else 1
    spread = float(sys.argv[6]) if len(sys.argv) == 7 else 0.0
    if not path.endswith((".txt", ".dat", ".bin")):
        path += ".dat"
    if not 1 <= d <= 20 or not 2 <= k <= 20 or n < k:
        sys.exit("Error: d must be in [1, 20], k in [2, 20] and n >= k") # same restriction as code, maybe better to get rid of them

    random.seed(seed)
    if path.endswith(".txt"):
        with open(path, "w") as f:
            f.write(f"{n} {d} {k}\n")
            for values in chunks(n, d, k, spread):
                f.writelines(" ".join(map(repr, values[i:i + d])) + "\n"
                             for i in range(0, len(values), d))
    else:
        with open(path, "wb") as f:
            f.write(struct.pack("<3i", n, d, k))
            for values in chunks(n, d, k, spread):
                array.array("d", values).tofile(f)
    kind = f"clusters, spread = {spread:g}" if spread else "uniform"
    print(f"Saved {n} points ({kind}, d = {d}, k = {k}, seed = {seed}) to {path}")


if __name__ == "__main__":
    main()
