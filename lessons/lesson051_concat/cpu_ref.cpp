#include <cstring>
// Concat: 沿第 0 维拼接两个向量
void concat_cpu(const float* a, const float* b, float* c, int na, int nb) {
    memcpy(c, a, na * sizeof(float));
    memcpy(c + na, b, nb * sizeof(float));
}
