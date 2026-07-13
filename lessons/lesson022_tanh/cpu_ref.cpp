#include <cmath>
#include <algorithm>
void tanh_cpu(const float* x, float* y, int n) {
    for (int i = 0; i < n; i++) y[i] = std::tanh(x[i]);
}
