#include <vector>
#include <cstring>

// CPU版本: 矩阵拷贝
void matrix_copy_cpu(const float* A, float* B, int M, int N) {
    std::memcpy(B, A, M * N * sizeof(float));
}
