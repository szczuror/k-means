#include "core/args.h"

#include <cstdio>
#include <cstring>

bool parse_args(int argc, char** argv, Args& out) {
    if (argc != 5)
        return false;
    if (std::strcmp(argv[1], "txt") == 0)
        out.format = Format::Txt;
    else if (std::strcmp(argv[1], "bin") == 0)
        out.format = Format::Bin;
    else
        return false;
    if (std::strcmp(argv[2], "cpu") == 0)
        out.method = Method::Cpu;
    else if (std::strcmp(argv[2], "gpu1") == 0)
        out.method = Method::Gpu1;
    else if (std::strcmp(argv[2], "gpu2") == 0)
        out.method = Method::Gpu2;
    else
        return false;
    out.input = argv[3];
    out.output = argv[4];
    return true;
}

void print_usage(const char* program) {
    std::fprintf(stderr,
                 "Usage: %s data_format computation_method input_file output_file\n"
                 "  data_format         txt | bin\n"
                 "  computation_method  gpu1 (custom kernels) | gpu2 (Thrust) | cpu\n"
                 "  input_file          path to the input data\n"
                 "  output_file         path to the results file (created/overwritten)\n"
                 "All parameters are required and case-sensitive.\n",
                 program);
}

const char* method_name(Method m) {
    switch (m) {
        case Method::Cpu: return "CPU (sequential)";
        case Method::Gpu1: return "GPU (custom kernels)";
        case Method::Gpu2: return "GPU (Thrust)";
    }
    return "?";
}
