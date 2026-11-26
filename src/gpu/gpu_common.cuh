#pragma once

#include <cuda_runtime.h>

#include <string>

#include "core/common.h"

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
