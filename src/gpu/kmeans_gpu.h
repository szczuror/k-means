#pragma once
#include "core/common.h"

// gpu1: own kernels, gpu2: Thrust for the centroid update
Result run_gpu1(const Dataset& ds);
Result run_gpu2(const Dataset& ds);
