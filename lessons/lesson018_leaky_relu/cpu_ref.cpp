#include <vector>

// CPU版本: Leaky ReLU
void leaky_relu_cpu(const float* input, float* output, float alpha, int n) {
    for (int i = 0; i < n; i++) {
        float x = input[i];
        output[i] = x > 0.0f ? x : alpha * x;
    }
}
