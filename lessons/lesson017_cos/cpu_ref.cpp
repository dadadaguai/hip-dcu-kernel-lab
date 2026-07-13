#include <cmath>
void cos_cpu(const float* x, float* y, int n) {
    for (int i = 0; i < n; i++) y[i] = std::cos(x[i]);
}
