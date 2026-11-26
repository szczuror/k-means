#include "gpu/kmeans_gpu.h"

#include <cfloat>

#include "core/dims.h"
#include "gpu/gpu_common.cuh"
#include "core/timer.h"

namespace {

// nearest centroid for each point, then add the point to its cluster sums
// sums and counts are accumulated per block in shared mem, then added to global
template <int D>
__global__ void assign_kernel(const double* __restrict__ pts, std::size_t n,
                              const double* __restrict__ cent, int k, int* __restrict__ labels,
                              unsigned int* changes, double* sums, unsigned int* counts) {
    __shared__ double s_cent[MAX_K * D];
    __shared__ double s_sums[MAX_K * D];
    __shared__ unsigned int s_counts[MAX_K];
    __shared__ unsigned int s_changes;

    for (int t = threadIdx.x; t < k * D; t += blockDim.x) {
        s_cent[t] = cent[t];
        s_sums[t] = 0.0;
    }
    for (int t = threadIdx.x; t < k; t += blockDim.x)
        s_counts[t] = 0;
    if (threadIdx.x == 0)
        s_changes = 0;
    __syncthreads();

    unsigned int my_changes = 0;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += stride) {
        double p[D];
        for (int j = 0; j < D; ++j)
            p[j] = pts[static_cast<std::size_t>(j) * n + i];

        int best = 0;
        double best_dist = DBL_MAX;
        for (int c = 0; c < k; ++c) {
            double s = 0.0;
            for (int j = 0; j < D; ++j) {
                double t = p[j] - s_cent[c * D + j];
                s += t * t;
            }
            if (s < best_dist) {
                best = c;
                best_dist = s;
            }
        }
        if (labels[i] != best) {
            labels[i] = best;
            ++my_changes;
        }
        atomicAdd(&s_counts[best], 1u);
        for (int j = 0; j < D; ++j)
            atomicAdd(&s_sums[best * D + j], p[j]);
    }

    if (my_changes)
        atomicAdd(&s_changes, my_changes);
    __syncthreads();

    if (threadIdx.x == 0 && s_changes)
        atomicAdd(changes, s_changes);
    for (int t = threadIdx.x; t < k * D; t += blockDim.x)
        atomicAdd(&sums[t], s_sums[t]);
    for (int t = threadIdx.x; t < k; t += blockDim.x)
        if (s_counts[t])
            atomicAdd(&counts[t], s_counts[t]);
}

template <int D>
__global__ void update_centroids(double* cent, const double* sums, const unsigned int* counts,
                                 int k) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < k * D) {
        unsigned int cnt = counts[t / D];
        if (cnt > 0)
            cent[t] = sums[t] / static_cast<double>(cnt);
    }
}

template <int D>
void gpu1(const Dataset& ds, Result& r) {
    const std::size_t n = ds.n;
    const int k = ds.k;
    const std::size_t kd = static_cast<std::size_t>(k) * D;

    Phase copy_in("Copying data to GPU");
    DeviceBuffer<double> d_pts(n * D);
    DeviceBuffer<int> d_labels(n);
    DeviceBuffer<double> d_cent(kd);
    DeviceBuffer<double> d_sums(kd);
    DeviceBuffer<unsigned int> d_counts(k);
    DeviceBuffer<unsigned int> d_changes(1);

    CUDA_CHECK(cudaMemcpy(d_pts.get(), ds.points.get(), d_pts.bytes(), cudaMemcpyHostToDevice));
    for (int c = 0; c < k; ++c)
        for (int j = 0; j < D; ++j)
            r.centroids[c * D + j] = ds.at(static_cast<std::size_t>(c), j);
    CUDA_CHECK(cudaMemcpy(d_cent.get(), r.centroids.get(), d_cent.bytes(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_labels.get(), 0, d_labels.bytes()));
    CUDA_CHECK(cudaDeviceSynchronize());
    copy_in.finish("Data copied");

    Phase compute("Computing on GPU (custom kernels)");
    const int grid = grid_size(assign_kernel<D>, n);
    const int update_grid = static_cast<int>((kd + BLOCK_SIZE - 1) / BLOCK_SIZE);
    for (int it = 0; it < MAX_ITER; ++it) {
        CUDA_CHECK(cudaMemsetAsync(d_sums.get(), 0, d_sums.bytes()));
        CUDA_CHECK(cudaMemsetAsync(d_counts.get(), 0, d_counts.bytes()));
        CUDA_CHECK(cudaMemsetAsync(d_changes.get(), 0, d_changes.bytes()));
        assign_kernel<D><<<grid, BLOCK_SIZE>>>(d_pts.get(), n, d_cent.get(), k, d_labels.get(),
                                               d_changes.get(), d_sums.get(), d_counts.get());
        CUDA_CHECK(cudaGetLastError());
        update_centroids<D><<<update_grid, BLOCK_SIZE>>>(d_cent.get(), d_sums.get(),
                                                         d_counts.get(), k);
        CUDA_CHECK(cudaGetLastError());

        unsigned int changes = 0;
        CUDA_CHECK(cudaMemcpy(&changes, d_changes.get(), sizeof(changes), cudaMemcpyDeviceToHost));
        print_iteration(it, changes);
        if (changes == 0)
            break;
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    compute.finish("Computation completed");

    Phase copy_out("Copying results to CPU");
    CUDA_CHECK(cudaMemcpy(r.centroids.get(), d_cent.get(), d_cent.bytes(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r.labels.get(), d_labels.get(), d_labels.bytes(), cudaMemcpyDeviceToHost));
    copy_out.finish("Results copied");
}

}  // namespace

Result run_gpu1(const Dataset& ds) {
    Result r;
    r.centroids = std::make_unique<double[]>(static_cast<std::size_t>(ds.k) * ds.d);
    r.labels = std::make_unique<int[]>(ds.n);
    dispatch_dim(ds.d, [&](auto dim) {
        constexpr int D = decltype(dim)::value;
        gpu1<D>(ds, r);
    });
    return r;
}
