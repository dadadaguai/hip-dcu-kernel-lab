#include <vector>
void vector_div_cpu(const float* a, const float* b, float* c, int n) {
    for (int i = 0; i < n; i++) c[i] = (b[i] != 0.0f) ? a[i] / b[i] : 0.0f;
}
