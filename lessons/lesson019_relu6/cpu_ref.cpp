#include <cmath>
#include <algorithm>
void relu6_cpu(const float* x, float* y, int n) {
    for (int i = 0; i < n; i++) y[i] = std::min(6.0f, std::max(0.0f, x[i]));
}
