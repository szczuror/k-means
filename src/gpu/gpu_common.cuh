#pragma once
// shared CUDA code for gpu1 and gpu2

#include <cuda_runtime.h>

#include <cstdio>
#include <string>

#include "core/common.h"
#include "core/timer.h"

// throws KMeansError on CUDA error
#define CUDA_CHECK(expr) cuda_check((expr), #expr, __FILE__, __LINE__)

inline void cuda_check(cudaError_t err, const char* expr, const char* file, int line) {
    if (err != cudaSuccess)
        throw KMeansError(std::string("CUDA error: ") + cudaGetErrorString(err) + " in " + expr +
                          " (" + file + ":" + std::to_string(line) + ")");
}

template <class T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t count) : count_(count) {
        if (count > 0)
            CUDA_CHECK(cudaMalloc(&ptr_, count * sizeof(T)));
    }
    ~DeviceBuffer() {
        if (ptr_)
            cudaFree(ptr_);
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    T* get() const { return ptr_; }
    std::size_t bytes() const { return count_ * sizeof(T); }

private:
    T* ptr_ = nullptr;
    std::size_t count_ = 0;
};

inline void init_device() {
    Phase init("Initializing GPU");
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    std::printf("  GPU: %s (%d SMs, %.1f GB)\n", prop.name, prop.multiProcessorCount,
                prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
    std::fflush(stdout);
    CUDA_CHECK(cudaFree(nullptr)); 
    init.finish("GPU initialized");
}

inline void check_gpu_memory(std::size_t bytes) {
    std::size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    if (bytes > free_b)
        throw KMeansError("not enough GPU memory: need " + std::to_string(bytes >> 20) +
                          " MB, free " + std::to_string(free_b >> 20) + " MB of " +
                          std::to_string(total_b >> 20) + " MB");
}

constexpr int BLOCK_SIZE = 128;

// enough blocks to fill all SMs 
template <class Kernel>
int grid_size(Kernel kernel, std::size_t n) {
    int dev = 0, sms = 0, per_sm = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, BLOCK_SIZE, 0));
    std::size_t blocks = static_cast<std::size_t>(sms) * (per_sm > 0 ? per_sm : 1);
    std::size_t needed = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    return static_cast<int>(blocks < needed ? blocks : needed);
}

// nearest centroid + change count (same arithmetic and ties as cpu)
// ACCUM flag: also sums and counts, per block in shared mem, then to global
template <int D, bool ACCUM>
__global__ void assign_kernel(const double* __restrict__ pts, std::size_t n,
                              const double* __restrict__ cent, int k, int* __restrict__ labels,
                              unsigned int* changes, double* sums, unsigned int* counts) {
    __shared__ double s_cent[MAX_K * D];
    __shared__ double s_sums[ACCUM ? MAX_K * D : 1];
    __shared__ unsigned int s_counts[ACCUM ? MAX_K : 1];
    __shared__ unsigned int s_changes;

    for (int t = threadIdx.x; t < k * D; t += blockDim.x) {
        s_cent[t] = cent[t];
        if constexpr (ACCUM)
            s_sums[t] = 0.0;
    }
    if constexpr (ACCUM)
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
        double best_dist = 0.0;
        for (int c = 0; c < k; ++c) {
            double s = 0.0;
            for (int j = 0; j < D; ++j) {
                double t = p[j] - s_cent[c * D + j];
                s += t * t;
            }
            if (c == 0 || s < best_dist) {
                best = c;
                best_dist = s;
            }
        }
        if (labels[i] != best) {
            labels[i] = best;
            ++my_changes;
        }
        if constexpr (ACCUM) {
            atomicAdd(&s_counts[best], 1u);
            for (int j = 0; j < D; ++j)
                atomicAdd(&s_sums[best * D + j], p[j]);
        }
    }

    if (my_changes)
        atomicAdd(&s_changes, my_changes);
    __syncthreads();

    if (threadIdx.x == 0 && s_changes)
        atomicAdd(changes, s_changes);
    if constexpr (ACCUM) {
        for (int t = threadIdx.x; t < k * D; t += blockDim.x)
            atomicAdd(&sums[t], s_sums[t]);
        for (int t = threadIdx.x; t < k; t += blockDim.x)
            if (s_counts[t])
                atomicAdd(&counts[t], s_counts[t]);
    }
}
