#include <vector>

// CPU版本: Prefix Sum (前缀和)
void prefix_sum_cpu(const float* input, float* output, int n) {
    output[0] = input[0];
    for (int i = 1; i < n; i++) {
        output[i] = output[i - 1] + input[i];
    }
}
