#include <vector>
#include <cmath>
#include <algorithm>

// CPU版本: 简单推理
void simple_inference_cpu(const float* input, const float* W1, const float* b1,
                          const float* W2, const float* b2,
                          float* output, int batch, int hidden, int out_dim) {
    for (int b = 0; b < batch; b++) {
        for (int o = 0; o < out_dim; o++) {
            float sum = b2[o];
            for (int h = 0; h < hidden; h++) {
                float h_val = b1[h];
                for (int i = 0; i < hidden; i++) {
                    h_val += input[b * hidden + i] * W1[i * hidden + h];
                }
                h_val = std::max(0.0f, h_val); // ReLU
                sum += h_val * W2[h * out_dim + o];
            }
            output[b * out_dim + o] = sum;
        }
    }
}
