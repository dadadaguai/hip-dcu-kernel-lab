#include <vector>
#include <algorithm>

// CPU版本: Value Clipping
void value_clipping_cpu(const float* input, float* output, float min_val, float max_val, int n) {
    for (int i = 0; i < n; i++) {
        output[i] = std::min(std::max(input[i], min_val), max_val);
    }
}
