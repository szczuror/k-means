# K-means in CUDA

K-means clustering in C++17 and CUDA, with a sequential CPU version and two GPU versions: custom kernels and Thrust.

<table>
  <tr>
    <td><img src="docs/visualization-clusters.png" alt="KMeansVis, 20,000,000 points in 10 Gaussian clusters"></td>
    <td><img src="docs/visualization-uniform.png" alt="KMeansVis, 20,000,000 uniformly distributed points, k = 15"></td>
  </tr>
  <tr>
    <td align="center">20,000,000 points, 10 Gaussian clusters</td>
    <td align="center">20,000,000 uniform points, k = 15</td>
  </tr>
</table>

---

## Results

Clustering time on an RTX 3050 Laptop GPU (4 GB), without reading the input and copying it to the GPU:

| Data | Iterations | `cpu` | `gpu1` | `gpu2` |
|------|-----------:|------:|-------:|-------:|
| 5M points, d = 4, k = 5 | 44 | 2.10 s | 0.44 s | 0.38 s |
| 20M points, d = 20, k = 20 | 100 | – | 35.9 s | 39.0 s |

> TODO: benchmarks on an NVIDIA RTX 6000 (Eden cluster), with more data sets

The 20M-point data set takes 3.2 GB of GPU memory and doesn't converge within the 100-iteration limit. All three versions give the same clustering. GPU centroids can differ from the CPU in the last digits, because `nvcc` uses fused multiply-adds and `gpu1` adds up coordinates with atomics in no fixed order.

## Algorithm

Standard k-means (Lloyd's algorithm). It minimizes the within-cluster sum of squares

$$J = \sum_{i=1}^{N} \lVert x_i - \mu_{c_i} \rVert^2$$

where $c_i$ is the cluster of point $x_i$ and $\mu_j$ is the centroid of cluster $j$, by alternating two steps:

1. **Assignment:** $c_i = \arg\min_j \lVert x_i - \mu_j \rVert^2$
2. **Update:** $\mu_j = \frac{1}{|S_j|} \sum_{i \in S_j} x_i$, where $S_j$ is the set of points with $c_i = j$

Neither step can increase $J$, so the algorithm converges to a local minimum. The first $k$ points are the initial centroids. On a tie, the lower index wins, and an empty cluster keeps its previous centroid. The loop stops after an iteration with no label changes, or after 100 iterations.

## Implementations

**`cpu`:** a single loop over the points that assigns labels and accumulates cluster sums in the same pass.

**`gpu1`:** custom kernels. Each iteration:

1. **Assign:** every block loads the centroids into shared memory. Each thread finds the nearest centroid for its points in a grid-stride loop and counts label changes.
2. **Accumulate:** the same kernel sums coordinates and counts per cluster in shared memory, then adds them to global memory with one `atomicAdd` per value per block.
3. **Update:** a second kernel divides the sums by the counts, with one thread per centroid coordinate.
4. **Check:** the change count is copied to the host, and the loop stops when it reaches 0.

**`gpu2`:** the same assignment kernel, without accumulation. The update is done in Thrust:

1. Labels are converted to `uint8_t` keys, and `sort_by_key` sorts a permutation of point indices.
2. `reduce_by_key` with a `constant_iterator` counts the points in each cluster.
3. For each dimension, `reduce_by_key` over a `permutation_iterator` sums the coordinates.
4. A `for_each` with a device lambda writes the new centroids.

In all versions, points are stored as a structure of arrays (`points[j * n + i]`), so GPU reads are coalesced. The dimension is a template parameter (1 to 20), so each point's coordinates stay in registers.

## Building

Requires the CUDA Toolkit, a GPU with compute capability 6.0+ (for double-precision `atomicAdd`) and CMake 3.24+.

```sh
cmake -B build
cmake --build build --config Release --parallel

# with the 3D viewer (on Linux, needs X11 development headers)
cmake -B build-vis -DKMEANS_VIS=ON
cmake --build build-vis --config Release --parallel
```

The code is built for the local GPU by default. To target another one, pass e.g. `-DCMAKE_CUDA_ARCHITECTURES=86`. GLFW and glad are included in `external/`. On Linux, `make` builds `build/KMeans` with a single `nvcc` call, as an alternative to CMake.

## Usage

### Generate data

```sh
python3 scripts/gen_data.py <n> <d> <k> <output> [seed] [spread]
python3 scripts/gen_data.py 5000000 4 5 points.dat 1 10
```

Without `spread`, the coordinates are uniform on [-100, 100]. With `spread`, the points form `k` Gaussian clusters with that standard deviation. A name ending in `.txt` gives a text file.

### Run

```sh
./build/KMeans <txt|bin> <cpu|gpu1|gpu2> <input_file> <output_file>
./build/KMeans bin gpu1 points.dat result.txt
```

The program prints the time of each phase and the number of label changes in each iteration. On error, it removes the output file and exits with code 1.

### Visualize

```sh
python3 scripts/gen_data.py 20000000 3 10 clusters.dat 1 10
./build-vis/KMeansVis bin gpu2 clusters.dat result.txt
```

`KMeansVis` takes the same arguments as `KMeans` and requires d = 3. After saving the results, it opens the window from the screenshots above. The second screenshot uses uniform data (`gen_data.py 20000000 3 15 uniform.dat`), which k-means splits into cells. Drag with the left mouse button to rotate, scroll to zoom, press `R` to reset the view and `Esc` or `Q` to close.

## Data format

Text input starts with a header `N d k`, followed by one point per line:

```
4 2 2
1.0 2.0
1.5 1.8
8.0 8.0
9.0 9.5
```

Binary input has the same layout: three `int32` values (`N`, `d`, `k`), then `N·d` doubles, point by point.

The output lists the `k` centroids, then the cluster of each point, numbered from 0. For the input above:

```
    1.2500    1.9000
    8.5000    8.7500
  0
  0
  1
  1
```

Supported sizes are $1 \le d \le 20$ and $2 \le k \le 20$, with $k \le N$.
