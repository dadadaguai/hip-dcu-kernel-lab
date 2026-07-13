#include <cmath>
#include <algorithm>
void softplus_cpu(const float* x, float* y, int n) {
    for (int i = 0; i < n; i++) y[i] = std::log(1.0f + std::exp(x[i]));
}
