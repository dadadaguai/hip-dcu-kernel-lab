// Reshape: 数据不变，只改变形状解释
// CPU 端实际上不需要做任何计算，这里用 memcpy 模拟
#include <cstring>
void reshape_cpu(const float* src, float* dst, int n) {
    memcpy(dst, src, n * sizeof(float));
}
