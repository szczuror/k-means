#include "cpu/kmeans_cpu.h"

#include <algorithm>
#include <limits>
#include <vector>

#include "core/dims.h"
#include "core/timer.h"

namespace {

template <int D>
void kmeans(const Dataset& ds, double* cent, int* labels) {
    const std::size_t n = ds.n;
    const int k = ds.k;
    const double* pts = ds.points.get();

    for (int c = 0; c < k; ++c)
        for (int j = 0; j < D; ++j)
            cent[c * D + j] = ds.at(static_cast<std::size_t>(c), j);
    std::fill(labels, labels + n, 0);

    std::vector<double> sums(static_cast<std::size_t>(k) * D);
    std::vector<std::size_t> counts(k);

    for (int it = 0; it < MAX_ITER; ++it) {
        std::fill(sums.begin(), sums.end(), 0.0);
        std::fill(counts.begin(), counts.end(), 0);
        unsigned long long changes = 0;

        for (std::size_t i = 0; i < n; ++i) {
            double p[D];
            for (int j = 0; j < D; ++j)
                p[j] = pts[static_cast<std::size_t>(j) * n + i];
            int best = 0;
            double best_dist = std::numeric_limits<double>::max();
            for (int c = 0; c < k; ++c) {
                double s = 0.0;
                for (int j = 0; j < D; ++j) {
                    double t = p[j] - cent[c * D + j];
                    s += t * t;
                }
                if (s < best_dist) {
                    best = c;
                    best_dist = s;
                }
            }
            if (labels[i] != best) {
                labels[i] = best;
                ++changes;
            }
            ++counts[best];
            for (int j = 0; j < D; ++j)
                sums[best * D + j] += p[j];
        }

        for (int c = 0; c < k; ++c)
            if (counts[c] > 0)
                for (int j = 0; j < D; ++j)
                    cent[c * D + j] = sums[c * D + j] / static_cast<double>(counts[c]);

        print_iteration(it, changes);
        if (changes == 0)
            break;
    }
}

}  // namespace

Result run_cpu(const Dataset& ds) {
    Result r;
    r.centroids = allocate<double>(static_cast<std::size_t>(ds.k) * ds.d, "centroids");
    r.labels = allocate<int>(ds.n, "labels");

    Phase phase("Computing on CPU (sequential)");
    dispatch_dim(ds.d, [&](auto dim) {
        constexpr int D = decltype(dim)::value;
        kmeans<D>(ds, r.centroids.get(), r.labels.get());
    });
    phase.finish("Computation completed");
    return r;
}
