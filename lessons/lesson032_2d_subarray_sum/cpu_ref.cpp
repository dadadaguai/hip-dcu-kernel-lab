#include <vector>

// CPU版本: 2D子数组求和
int subarray_sum_2d_cpu(const int* input, int M, int s_row, int e_row, int s_col, int e_col) {
    int sum = 0;
    for (int i = s_row; i <= e_row; i++) {
        for (int j = s_col; j <= e_col; j++) {
            sum += input[i * M + j];
        }
    }
    return sum;
}
