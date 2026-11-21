#include <cstdio>
#include <exception>

#include "core/args.h"
#include "core/common.h"
#include "core/io.h"
#include "cpu/kmeans_cpu.h"

int main(int argc, char** argv) {
    Args args;
    if (!parse_args(argc, argv, args)) {
        print_usage(argv[0]);
        return 1;
    }
    try {
        Dataset ds = read_input(args.input, args.format);
        std::printf("N = %zu, d = %d, k = %d\n", ds.n, ds.d, ds.k);

        if (args.method != Method::Cpu)
            throw KMeansError("GPU methods not implemented yet");
        Result r = run_cpu(ds);
        write_results(open_output(args.output), args.output, ds, r);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Error: %s\n", e.what());
        return 1;
    }
    return 0;
}
