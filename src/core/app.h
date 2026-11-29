#pragma once

#include "core/common.h"

struct AppOptions {
    const char* name = "KMeans";
};

int app_main(int argc, char** argv, const AppOptions& opt);
