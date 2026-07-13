#include <cstring>
// Split: 沿第 0 维将向量拆成两部分
void split_cpu(const float* src, float* a, float* b, int na, int nb) {
    memcpy(a, src, na * sizeof(float));
    memcpy(b, src + na, nb * sizeof(float));
}
