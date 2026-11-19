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
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Error: %s\n", e.what());
        return 1;
    }
    return 0;
}
