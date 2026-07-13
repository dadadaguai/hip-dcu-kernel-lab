#include <cmath>
#include <algorithm>
void hardsigmoid_cpu(const float* x, float* y, int n) {
    for (int i = 0; i < n; i++) y[i] = std::max(0.0f, std::min(1.0f, (x[i]+3.0f)/6.0f));
}
