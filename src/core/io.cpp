#include "core/io.h"

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

namespace {

struct File {
    FILE* f;
    explicit File(FILE* file) : f(file) {}
    ~File() {
        if (f)
            std::fclose(f);
    }
};

std::string err_prefix(const char* path) { return std::string(path) + ": "; }

FILE* open_input(const char* path, const char* mode) {
    FILE* f = std::fopen(path, mode);
    if (!f)
        throw KMeansError("cannot open input file " + std::string(path) + ": " + std::strerror(errno));
    return f;
}

void validate_header(const char* path, long long n, long long d, long long k) {
    if (n < 1)
        throw KMeansError(err_prefix(path) + "invalid number of points: " + std::to_string(n));
    if (d < 1 || d > MAX_DIM)
        throw KMeansError(err_prefix(path) + "number of dimensions must be in [1, " +
                          std::to_string(MAX_DIM) + "], got " + std::to_string(d));
    if (k < MIN_K || k > MAX_K)
        throw KMeansError(err_prefix(path) + "number of clusters must be in [" + std::to_string(MIN_K) +
                          ", " + std::to_string(MAX_K) + "], got " + std::to_string(k));
    if (k > n)
        throw KMeansError(err_prefix(path) + "number of clusters (" + std::to_string(k) +
                          ") is larger than number of points (" + std::to_string(n) + ")");
}

Dataset make_dataset(const char* path, long long n, long long d, long long k) {
    validate_header(path, n, d, k);
    Dataset ds;
    ds.n = static_cast<std::size_t>(n);
    ds.d = static_cast<int>(d);
    ds.k = static_cast<int>(k);
    ds.points = std::make_unique<double[]>(ds.n * ds.d);
    return ds;
}

Dataset read_bin(const char* path) {
    File in(open_input(path, "rb"));
    std::int32_t header[3];
    if (std::fread(header, sizeof(std::int32_t), 3, in.f) != 3)
        throw KMeansError(err_prefix(path) + "file truncated (incomplete 12-byte header)");
    Dataset ds = make_dataset(path, header[0], header[1], header[2]);

    const std::size_t want = ds.n * ds.d;
    if (std::fread(ds.points.get(), sizeof(double), want, in.f) != want)
        throw KMeansError(err_prefix(path) + "file truncated (expected " + std::to_string(ds.n) +
                          " points of " + std::to_string(ds.d) + " doubles)");
    return ds;
}

Dataset read_txt(const char* path) {
    File in(open_input(path, "r"));

    long long n, d, k;
    if (std::fscanf(in.f, "%lld %lld %lld", &n, &d, &k) != 3)
        throw KMeansError(err_prefix(path) + "invalid header (expected: N d k)");
    Dataset ds = make_dataset(path, n, d, k);

    for (std::size_t i = 0; i < ds.n; ++i) {
        for (int j = 0; j < ds.d; ++j) {
            if (std::fscanf(in.f, "%lf", &ds.points[i * ds.d + j]) != 1)
                throw KMeansError(err_prefix(path) + "invalid or missing number at point " +
                                  std::to_string(i + 1));
        }
    }
    return ds;
}

}  // namespace

Dataset read_input(const char* path, Format format) {
    return format == Format::Bin ? read_bin(path) : read_txt(path);
}

FILE* open_output(const char* path) {
    FILE* f = std::fopen(path, "w");
    if (!f)
        throw KMeansError("cannot open output file " + std::string(path) + ": " + std::strerror(errno));
    return f;
}

void write_results(FILE* f, const char* path, const Dataset& ds, const Result& r) {
    for (int c = 0; c < ds.k; ++c) {
        for (int j = 0; j < ds.d; ++j)
            std::fprintf(f, "%.4f ", r.centroids[c * ds.d + j]);
        std::fputc('\n', f);
    }
    for (std::size_t i = 0; i < ds.n; ++i)
        std::fprintf(f, "%d\n", r.labels[i]);

    bool failed = std::ferror(f) != 0;
    failed |= std::fclose(f) != 0;
    if (failed)
        throw KMeansError("error writing output file " + std::string(path));
}
