#include <vector>

// CPU版本: 统计2D数组中值等于k的元素个数
int count_2d_cpu(const int* input, int n, int k) {
    int count = 0;
    for (int i = 0; i < n; i++) {
        if (input[i] == k) count++;
    }
    return count;
}
