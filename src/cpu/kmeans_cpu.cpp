#include "cpu/kmeans_cpu.h"

#include <algorithm>
#include <limits>
#include <vector>

#include "core/timer.h"

Result run_cpu(const Dataset& ds) {
    const std::size_t n = ds.n;
    const int d = ds.d;
    const int k = ds.k;

    Result r;
    r.centroids = std::make_unique<double[]>(static_cast<std::size_t>(k) * d);
    r.labels = std::make_unique<int[]>(n);
    const double* pts = ds.points.get();
    double* cent = r.centroids.get();
    int* labels = r.labels.get();

    for (int c = 0; c < k; ++c)
        for (int j = 0; j < d; ++j)
            cent[c * d + j] = ds.at(static_cast<std::size_t>(c), j);
    std::fill(labels, labels + n, 0);

    std::vector<double> sums(static_cast<std::size_t>(k) * d);
    std::vector<std::size_t> counts(k);

    Phase phase("Computing on CPU (sequential)");

    for (int it = 0; it < MAX_ITER; ++it) {
        std::fill(sums.begin(), sums.end(), 0.0);
        std::fill(counts.begin(), counts.end(), 0);
        unsigned long long changes = 0;

        for (std::size_t i = 0; i < n; ++i) {
            double p[MAX_DIM];
            for (int j = 0; j < d; ++j)
                p[j] = pts[static_cast<std::size_t>(j) * n + i];
            int best = 0;
            double best_dist = std::numeric_limits<double>::max();
            for (int c = 0; c < k; ++c) {
                double s = 0.0;
                for (int j = 0; j < d; ++j) {
                    double t = p[j] - cent[c * d + j];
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
            for (int j = 0; j < d; ++j)
                sums[best * d + j] += p[j];
        }

        for (int c = 0; c < k; ++c)
            if (counts[c] > 0)
                for (int j = 0; j < d; ++j)
                    cent[c * d + j] = sums[c * d + j] / static_cast<double>(counts[c]);

        print_iteration(it, changes);
        if (changes == 0)
            break;
    }
    phase.finish("Computation completed");
    return r;
}
