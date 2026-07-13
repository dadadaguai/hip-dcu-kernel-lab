#include <cfloat>
float max_cpu(const float* x, int n) {
    float m = -FLT_MAX;
    for (int i = 0; i < n; i++) if (x[i] > m) m = x[i];
    return m;
}
