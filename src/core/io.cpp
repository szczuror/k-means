#include "core/io.h"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace {

// progress in % on one line
class Progress {
public:
    explicit Progress(std::size_t total) : total_(total) {
        std::printf("  progress:");
        std::fflush(stdout);
    }
    void update(std::size_t done) {
        while (next_ <= 100 && done * 100 >= total_ * static_cast<std::size_t>(next_)) {
            std::printf(" %d%%", next_);
            std::fflush(stdout);
            next_ += 10;
        }
    }
    void finish() {
        update(total_);
        std::printf("\n");
        std::fflush(stdout);
        finished_ = true;
    }
    ~Progress() {
        if (!finished_) {
            std::printf("\n");
            std::fflush(stdout);
        }
    }

private:
    std::size_t total_;
    int next_ = 10;
    bool finished_ = false;
};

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

void print_info(const char* format, const Dataset& ds) {
    std::printf("  data format:          %s\n", format);
    std::printf("  data type:            double\n");
    std::printf("  number of points:     %zu\n", ds.n);
    std::printf("  number of dimensions: %d\n", ds.d);
    std::printf("  number of clusters:   %d\n", ds.k);
    std::fflush(stdout);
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
    ds.points = allocate<double>(ds.n * ds.d, "points");
    return ds;
}

Dataset read_bin(const char* path) {
    File in(open_input(path, "rb"));
    std::int32_t header[3];
    if (std::fread(header, sizeof(std::int32_t), 3, in.f) != 3)
        throw KMeansError(err_prefix(path) + "file truncated (incomplete 12-byte header)");
    Dataset ds = make_dataset(path, header[0], header[1], header[2]);
    print_info("binary", ds);

    const std::size_t chunk = 1 << 16;
    std::vector<double> buf(chunk * ds.d);
    Progress progress(ds.n);
    for (std::size_t first = 0; first < ds.n; first += chunk) {
        std::size_t count = std::min(chunk, ds.n - first);
        std::size_t want = count * ds.d;
        if (std::fread(buf.data(), sizeof(double), want, in.f) != want) {
            if (std::ferror(in.f))
                throw KMeansError(err_prefix(path) + "read error: " + std::strerror(errno));
            throw KMeansError(err_prefix(path) + "file truncated (expected " + std::to_string(ds.n) +
                              " points of " + std::to_string(ds.d) + " doubles)");
        }
        for (int j = 0; j < ds.d; ++j) {
            double* dst = ds.points.get() + static_cast<std::size_t>(j) * ds.n + first;
            const double* src = buf.data() + j;
            for (std::size_t i = 0; i < count; ++i)
                dst[i] = src[i * ds.d];
        }
        progress.update(first + count);
    }
    progress.finish();
    return ds;
}

Dataset read_txt(const char* path) {
    File in(open_input(path, "r"));
    std::setvbuf(in.f, nullptr, _IOFBF, 1 << 20);

    long long n, d, k;
    if (std::fscanf(in.f, "%lld %lld %lld", &n, &d, &k) != 3)
        throw KMeansError(err_prefix(path) + "invalid header (expected: N d k)");
    Dataset ds = make_dataset(path, n, d, k);
    print_info("text", ds);

    Progress progress(ds.n);
    const std::size_t step = ds.n / 10 + 1;
    for (std::size_t i = 0; i < ds.n; ++i) {
        for (int j = 0; j < ds.d; ++j) {
            int got = std::fscanf(in.f, "%lf", &ds.points[static_cast<std::size_t>(j) * ds.n + i]);
            if (got == 1)
                continue;
            std::string what = std::ferror(in.f) ? std::string("read error: ") + std::strerror(errno)
                               : got == EOF     ? std::string("unexpected end of file")
                                                : "invalid number at coordinate " + std::to_string(j + 1);
            throw KMeansError(err_prefix(path) + "point " + std::to_string(i + 1) + ": " + what +
                              " (expected " + std::to_string(ds.n) + " points of " +
                              std::to_string(ds.d) + " numbers)");
        }
        if (i % step == 0)
            progress.update(i);
    }
    progress.finish();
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
    std::vector<char> iobuf(8 << 20);
    std::setvbuf(f, iobuf.data(), _IOFBF, iobuf.size());

    for (int c = 0; c < ds.k; ++c) {
        for (int j = 0; j < ds.d; ++j)
            std::fprintf(f, j == 0 ? "%10.4f" : " %9.4f", r.centroids[c * ds.d + j]);
        std::fputc('\n', f);
    }

    Progress progress(ds.n);
    const std::size_t step = ds.n / 10 + 1;
    for (std::size_t i = 0; i < ds.n; ++i) {
        std::fprintf(f, "%3d\n", r.labels[i]);
        if (i % step == 0)
            progress.update(i);
    }
    progress.finish();

    bool failed = std::ferror(f) != 0;
    failed |= std::fclose(f) != 0;
    if (failed)
        throw KMeansError("error writing output file " + std::string(path));
}
