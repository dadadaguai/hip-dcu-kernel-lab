#include <cmath>

// CPU参考实现: RMS归一化
void rms_norm_cpu(const float* input, float* output, float gamma, float beta,
                  int N, float eps) {
    // 计算平方和
    float sum_sq = 0.0f;
    for (int i = 0; i < N; i++) {
        sum_sq += input[i] * input[i];
    }

    // 计算rms
    float rms = sqrtf(sum_sq / N + eps);

    // 归一化
    for (int i = 0; i < N; i++) {
        output[i] = gamma * (input[i] / rms) + beta;
    }
}
