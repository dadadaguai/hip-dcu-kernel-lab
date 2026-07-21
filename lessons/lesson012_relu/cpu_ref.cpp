#include <vector>
#include <algorithm>

// CPU版本: ReLU
void relu_cpu(const float* input, float* output, int n) {
    for (int i = 0; i < n; i++) {
        output[i] = std::max(0.0f, input[i]);
    }
}
