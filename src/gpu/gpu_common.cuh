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
