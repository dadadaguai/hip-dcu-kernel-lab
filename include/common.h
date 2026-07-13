#pragma once

#include <hip/hip_runtime.h>
#include <iostream>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <string>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <algorithm>
#include <numeric>
#include <cstring>

using std::cout;
using std::cerr;
using std::endl;
using std::vector;
using std::string;

#define DIV_CEIL(a, b) (((a) + (b) - 1) / (b))

constexpr int DEFAULT_BLOCK_SIZE = 256;

inline int get_block_count(int n, int block_size = DEFAULT_BLOCK_SIZE) {
    return DIV_CEIL(n, block_size);
}
