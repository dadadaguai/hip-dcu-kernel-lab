#include <cstring>
void flatten_cpu(const float* src, float* dst, int n) {
    memcpy(dst, src, n * sizeof(float));
}
