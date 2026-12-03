#include "gpu/kmeans_gpu.h"

#include <cstdint>

#include <thrust/copy.h>
#include <thrust/execution_policy.h>
#include <thrust/for_each.h>
#include <thrust/iterator/constant_iterator.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/discard_iterator.h>
#include <thrust/iterator/permutation_iterator.h>
#include <thrust/reduce.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>

#include "core/dims.h"
#include "gpu/gpu_common.cuh"
#include "core/timer.h"

namespace {

template <int D>
void gpu2(const Dataset& ds, Result& r) {
    const std::size_t n = ds.n;
    const int k = ds.k;
    const std::size_t kd = static_cast<std::size_t>(k) * D;

    init_device();
    Phase copy_in("Copying data to GPU");
    check_gpu_memory(n * D * sizeof(double) + 2 * n * sizeof(int) + n * sizeof(std::uint8_t) +
                     2 * kd * sizeof(double) + 2 * k * sizeof(int) + sizeof(unsigned int) +
                     n * (sizeof(int) + sizeof(std::uint8_t)) + (std::size_t(16) << 20));
    DeviceBuffer<double> d_pts(n * D);
    DeviceBuffer<int> d_labels(n);
    DeviceBuffer<double> d_cent(kd);
    DeviceBuffer<unsigned int> d_changes(1);
    DeviceBuffer<std::uint8_t> d_keys(n);
    DeviceBuffer<int> d_idx(n);
    DeviceBuffer<std::uint8_t> d_out_keys(k);
    DeviceBuffer<int> d_counts(k);
    DeviceBuffer<double> d_sums(kd);

    CUDA_CHECK(cudaMemcpy(d_pts.get(), ds.points.get(), d_pts.bytes(), cudaMemcpyHostToDevice));
    for (int c = 0; c < k; ++c)
        for (int j = 0; j < D; ++j)
            r.centroids[c * D + j] = ds.at(static_cast<std::size_t>(c), j);
    CUDA_CHECK(cudaMemcpy(d_cent.get(), r.centroids.get(), d_cent.bytes(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_labels.get(), 0, d_labels.bytes()));
    CUDA_CHECK(cudaDeviceSynchronize());
    copy_in.finish("Data copied");

    Phase compute("Computing on GPU (Thrust)");
    const int grid = grid_size(assign_kernel<D, false>, n);
    const auto policy = thrust::device;
    std::uint8_t* keys = d_keys.get();
    int* idx = d_idx.get();
    const long long ln = static_cast<long long>(n);
    for (int it = 0; it < MAX_ITER; ++it) {
        CUDA_CHECK(cudaMemsetAsync(d_changes.get(), 0, d_changes.bytes()));
        assign_kernel<D, false><<<grid, BLOCK_SIZE>>>(d_pts.get(), n, d_cent.get(), k,
                                                      d_labels.get(), d_changes.get(), nullptr,
                                                      nullptr);
        CUDA_CHECK(cudaGetLastError());

        thrust::copy(policy, d_labels.get(), d_labels.get() + ln, keys);  // int -> uint8_t
        thrust::sequence(policy, idx, idx + ln);
        thrust::sort_by_key(policy, keys, keys + ln, idx);

        auto ends = thrust::reduce_by_key(policy, keys, keys + ln,
                                          thrust::constant_iterator<int>(1), d_out_keys.get(),
                                          d_counts.get());
        const int m = static_cast<int>(ends.first - d_out_keys.get());

        for (int j = 0; j < D; ++j) {
            auto column = thrust::make_permutation_iterator(
                d_pts.get() + static_cast<std::size_t>(j) * n, idx);
            thrust::reduce_by_key(policy, keys, keys + ln, column,
                                  thrust::make_discard_iterator(), d_sums.get() + j * k);
        }

        double* cent = d_cent.get();
        const double* sums = d_sums.get();
        const int* counts = d_counts.get();
        const std::uint8_t* out_keys = d_out_keys.get();
        thrust::for_each(policy, thrust::counting_iterator<int>(0),
                         thrust::counting_iterator<int>(m * D), [=] __device__(int t) {
                             int i = t % m;
                             int j = t / m;
                             int c = out_keys[i];
                             cent[c * D + j] = sums[j * k + i] / static_cast<double>(counts[i]);
                         });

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

Result run_gpu2(const Dataset& ds) {
    Result r;
    r.centroids = allocate<double>(static_cast<std::size_t>(ds.k) * ds.d, "centroids");
    r.labels = allocate<int>(ds.n, "labels");
    dispatch_dim(ds.d, [&](auto dim) {
        constexpr int D = decltype(dim)::value;
        gpu2<D>(ds, r);
    });
    return r;
}
