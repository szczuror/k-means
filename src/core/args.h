#pragma once

enum class Format { Txt, Bin };
enum class Method { Cpu, Gpu1, Gpu2 };

struct Args {
    Format format;
    Method method;
    const char* input;
    const char* output;
};

bool parse_args(int argc, char** argv, Args& out);
void print_usage(const char* program);
const char* method_name(Method m);
