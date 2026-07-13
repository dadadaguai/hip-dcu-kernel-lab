#include <cstring>

void vector_copy_cpu(const float* src, float* dst, int n) {
    for (int i = 0; i < n; ++i) {
        dst[i] = src[i];
    }
}
