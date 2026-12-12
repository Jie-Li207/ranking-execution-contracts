#pragma once
#include "hnswlib/hnswlib.h"
#ifdef SIFT
constexpr size_t dim = 128;
using Metric = hnswlib::L2Space;
#else
constexpr size_t dim = 200;
using Metric = hnswlib::InnerProductSpace;
#endif
