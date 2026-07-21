#include <vector>

// CPU版本: 分段前缀和 (排他)
void seg_prefix_sum_cpu(const float* values, const int* flags, float* output, int n) {
    float running = 0.0f;
    for (int i = 0; i < n; i++) {
        if (flags[i] == 1) {
            output[i] = 0.0f;
            running = values[i];
        } else {
            output[i] = running;
            running += values[i];
        }
    }
}
