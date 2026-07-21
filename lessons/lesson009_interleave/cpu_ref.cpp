#include <vector>

// CPU版本: 数组交错
void interleave_cpu(const float* A, const float* B, float* C, int n) {
    for (int i = 0; i < n; i++) {
        C[2 * i] = A[i];
        C[2 * i + 1] = B[i];
    }
}
