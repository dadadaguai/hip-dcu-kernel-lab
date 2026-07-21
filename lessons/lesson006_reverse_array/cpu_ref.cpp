#include <vector>
#include <algorithm>

// CPU版本: 数组反转
void reverse_array_cpu(float* input, int n) {
    std::reverse(input, input + n);
}
