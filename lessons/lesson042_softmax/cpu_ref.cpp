#include <cmath>
#include <algorithm>

// CPU版本: Softmax
void softmax_cpu(const float* input, float* output, int N) {
    float max_val = input[0];
    for (int i = 1; i < N; i++) {
        max_val = std::max(max_val, input[i]);
    }
    float sum_exp = 0.0f;
    for (int i = 0; i < N; i++) {
        output[i] = expf(input[i] - max_val);
        sum_exp += output[i];
    }
    for (int i = 0; i < N; i++) {
        output[i] /= sum_exp;
    }
}
