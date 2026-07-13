#include <cmath>
#include <algorithm>
void mish_cpu(const float* x, float* y, int n) {
    for (int i = 0; i < n; i++) y[i] = x[i] * std::tanh(std::log(1.0f + std::exp(x[i])));
}
