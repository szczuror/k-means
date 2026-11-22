#include <cstdio>
#include <exception>

#include "core/args.h"
#include "core/common.h"
#include "core/io.h"
#include "core/timer.h"
#include "cpu/kmeans_cpu.h"

int main(int argc, char** argv) {
    Args args;
    if (!parse_args(argc, argv, args)) {
        print_usage(argv[0]);
        return 1;
    }
    try {
        Timer total;
        std::printf("Computation method: %s\n\n", method_name(args.method));

        Phase read("Reading data to CPU");
        Dataset ds = read_input(args.input, args.format);
        read.finish("Data read");

        if (args.method != Method::Cpu)
            throw KMeansError("GPU methods not implemented yet");
        Result r = run_cpu(ds);

        Phase save("Saving results to file");
        write_results(open_output(args.output), args.output, ds, r);
        save.finish("Results saved");

        std::printf("Total execution time: %.3f seconds\n", total.seconds());
    } catch (const std::exception& e) {
        std::fflush(stdout);
        std::fprintf(stderr, "Error: %s\n", e.what());
        return 1;
    }
    return 0;
}
