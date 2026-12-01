#include "core/app.h"

#include <cstdio>
#include <cstring>
#include <exception>
#include <new>
#include <string>

#include "core/args.h"
#include "core/io.h"
#include "cpu/kmeans_cpu.h"
#include "gpu/kmeans_gpu.h"
#include "core/timer.h"

namespace {

Result compute(const Dataset& ds, Method method) {
    switch (method) {
        case Method::Cpu: return run_cpu(ds);
        case Method::Gpu1: return run_gpu1(ds);
        case Method::Gpu2: return run_gpu2(ds);
    }
    throw KMeansError("unknown method");
}

int run(const Args& args, const AppOptions& opt) {
    Timer total;
    std::printf("Computation method: %s\n\n", method_name(args.method));

    if (std::strcmp(args.input, args.output) == 0)
        throw KMeansError(std::string("input and output file must be different: ") + args.input);

    // open output first, fail fast on bad path
    FILE* out = open_output(args.output);
    Dataset ds;
    Result r;
    try {
        Phase read("Reading data to CPU");
        ds = read_input(args.input, args.format);
        read.finish("Data read");

        if (opt.required_dim != 0 && ds.d != opt.required_dim)
            throw KMeansError(std::string(opt.name) + " needs data with " +
                              std::to_string(opt.required_dim) + " dimensions, " + args.input +
                              " has " + std::to_string(ds.d));

        r = compute(ds, args.method);

        Phase save("Saving results to file");
        FILE* f = out;
        out = nullptr;  // write_results closes it
        write_results(f, args.output, ds, r);
        save.finish("Results saved");
    } catch (...) {
        if (out)
            std::fclose(out);
        std::remove(args.output);
        throw;
    }

    std::printf("Total execution time: %.3f seconds\n", total.seconds());
    std::fflush(stdout);

    if (opt.after_save)
        opt.after_save(ds, r);
    return 0;
}

}  // namespace

int app_main(int argc, char** argv, const AppOptions& opt) {
    Args args;
    if (!parse_args(argc, argv, args)) {
        print_usage(opt.name);
        return 1;
    }
    try {
        return run(args, opt);
    } catch (const std::bad_alloc&) {
        std::fflush(stdout);
        std::fprintf(stderr, "Error: not enough host memory\n");
    } catch (const std::exception& e) {
        std::fflush(stdout);
        std::fprintf(stderr, "Error: %s\n", e.what());
    }
    return 1;
}
