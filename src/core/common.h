#pragma once

#include <cstddef>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>

constexpr int MAX_DIM = 20;
constexpr int MIN_K = 2;
constexpr int MAX_K = 20;
constexpr int MAX_ITER = 100;

// SoA: coord j of point i is points[j * n + i]
struct Dataset {
    std::size_t n = 0;
    int d = 0;
    int k = 0;
    std::unique_ptr<double[]> points;

    double at(std::size_t i, int j) const { return points[static_cast<std::size_t>(j) * n + i]; }
};

// centroids [k * d], labels [n]
struct Result {
    std::unique_ptr<double[]> centroids;
    std::unique_ptr<int[]> labels;
};

// all errors, main() prints them and exits with 1
struct KMeansError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

template <class T>
std::unique_ptr<T[]> allocate(std::size_t count, const char* what) {
    T* p = new (std::nothrow) T[count];
    if (!p)
        throw KMeansError(std::string("not enough host memory for ") + what + " (" +
                          std::to_string(count * sizeof(T) / (1024 * 1024)) + " MB)");
    return std::unique_ptr<T[]>(p);
}

inline void print_iteration(int iteration, unsigned long long changes) {
    std::printf("  iteration: %4d,  changes: %9llu\n", iteration, changes);
    std::fflush(stdout);
}
