#include <cfloat>
int argmin_cpu(const float* x, int n) {
    int idx = 0;
    float min_val = x[0];
    for (int i = 1; i < n; i++) { if (x[i] < min_val) { min_val = x[i]; idx = i; } }
    return idx;
}
