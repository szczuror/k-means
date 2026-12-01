#pragma once

#include "core/common.h"

struct AppOptions {
    const char* name = "KMeans";
    int required_dim = 0;
    void (*after_save)(const Dataset&, const Result&) = nullptr; // for visualization
};

int app_main(int argc, char** argv, const AppOptions& opt);
