#include <cmath>
#include <algorithm>
void swish_cpu(const float* x, float* y, int n) {
    for (int i = 0; i < n; i++) y[i] = x[i] / (1.0f + std::exp(-x[i]));
}
