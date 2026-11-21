#pragma once

#include <cstdio>

#include "core/args.h"
#include "core/common.h"

Dataset read_input(const char* path, Format format);

FILE* open_output(const char* path);

void write_results(FILE* f, const char* path, const Dataset& ds, const Result& r);
