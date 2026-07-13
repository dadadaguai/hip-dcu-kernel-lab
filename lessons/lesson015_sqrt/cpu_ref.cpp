#include <cmath>
void sqrt_cpu(const float* x, float* y, int n) {
    for (int i = 0; i < n; i++) y[i] = std::sqrt(x[i]);
}
