#include <cmath>
#include <algorithm>
void clamp_cpu(const float* x, float* y, int n) {
    for (int i = 0; i < n; i++) y[i] = std::max(-1.0f, std::min(1.0f, x[i]));
}
