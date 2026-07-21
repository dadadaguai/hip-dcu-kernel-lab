#include <vector>
#include <cmath>

// CPU版本: SiLU 激活函数
void silu_cpu(const float* input, float* output, int n) {
    for (int i = 0; i < n; i++) {
        float x = input[i];
        float sigmoid = 1.0f / (1.0f + expf(-x));
        output[i] = x * sigmoid;
    }
}
