#include <cstdio>
#include <exception>

#include "core/args.h"
#include "core/common.h"
#include "core/io.h"

int main(int argc, char** argv) {
    Args args;
    if (!parse_args(argc, argv, args)) {
        print_usage(argv[0]);
        return 1;
    }
    try {
        Dataset ds = read_input(args.input, args.format);
        std::printf("N = %zu, d = %d, k = %d\n", ds.n, ds.d, ds.k);

        // for now: first k points as centroids, everything in cluster 0
        Result r;
        r.centroids = std::make_unique<double[]>(static_cast<std::size_t>(ds.k) * ds.d);
        r.labels = std::make_unique<int[]>(ds.n);
        for (int c = 0; c < ds.k; ++c)
            for (int j = 0; j < ds.d; ++j)
                r.centroids[c * ds.d + j] = ds.at(c, j);

        write_results(open_output(args.output), args.output, ds, r);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Error: %s\n", e.what());
        return 1;
    }
    return 0;
}
