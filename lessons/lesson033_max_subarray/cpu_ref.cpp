#include <vector>
#include <algorithm>

// CPU版本: 最大子数组和 (滑动窗口)
int max_subarray_cpu(const int* input, int n, int window_size) {
    int sum = 0;
    for (int i = 0; i < window_size; i++) sum += input[i];
    int max_sum = sum;
    for (int i = window_size; i < n; i++) {
        sum += input[i] - input[i - window_size];
        max_sum = std::max(max_sum, sum);
    }
    return max_sum;
}
