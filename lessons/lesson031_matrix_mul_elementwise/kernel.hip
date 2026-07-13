#include <hip/hip_runtime.h>

// TODO: 实现 matrix_mul_elementwise kernel
__global__ void matrix_mul_elementwise_kernel(const float* a, const float* b, float* c, int rows, int cols) {
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // int total = rows * cols;
    // if (idx < total) c[idx] = a[i] * b[i];
}

void matrix_mul_elementwise_gpu(const float* d_a, const float* d_b, float* d_c, int rows, int cols) {
    int total = rows * cols;
    int bs = 256, gs = (total + bs - 1) / bs;
    // matrix_mul_elementwise_kernel<<<gs, bs>>>(d_a, d_b, d_c, rows, cols);
}
