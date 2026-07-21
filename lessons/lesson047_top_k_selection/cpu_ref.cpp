#include <vector>
#include <algorithm>
#include <cfloat>

// CPU版本: Top-K选择 (降序)
void top_k_cpu(const float* input, float* output, int N, int k) {
    std::vector<int> used(N, 0);
    for (int i = 0; i < k; i++) {
        float max_val = -FLT_MAX;
        int max_idx = -1;
        for (int j = 0; j < N; j++) {
            if (!used[j] && input[j] > max_val) {
                max_val = input[j];
                max_idx = j;
            }
        }
        output[i] = max_val;
        if (max_idx >= 0) used[max_idx] = 1;
    }
}
