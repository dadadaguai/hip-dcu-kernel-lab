#include <cstring>
void scatter_cpu(const float* src, float* dst, const int* indices, int n, int dst_size) {
    memset(dst, 0, dst_size * sizeof(float));
    for (int i = 0; i < n; i++)
        dst[indices[i]] = src[i];
}
