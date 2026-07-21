#include <hip/hip_runtime.h>

// TODO: 实现矩阵幂 A^P
// 使用重复矩阵乘法: result = A * A * ... * A (P次)
// 或使用快速幂: 二进制分解P

__global__ void matmul_kernel(const float* A, const float* B, float* C, int N) {
    // int row = blockIdx.y * blockDim.y + threadIdx.y;
    // int col = blockIdx.x * blockDim.x + threadIdx.x;
    // if (row >= N || col >= N) return;
    //
    // float sum = 0.0f;
    // for (int k = 0; k < N; k++) {
    //     sum += A[row * N + k] * B[k * N + col];
    // }
    // C[row * N + col] = sum;
}

void matrix_power_gpu(const float* d_input, float* d_output, int N, int P) {
    // // 初始化 output = input (A^1)
    // hipMemcpy(d_output, d_input, N * N * sizeof(float), hipMemcpyDeviceToDevice);
    //
    // if (P == 1) return;
    //
    // float* d_temp;
    // hipMalloc(&d_temp, N * N * sizeof(float));
    //
    // dim3 block(16, 16);
    // dim3 grid((N + 15) / 16, (N + 15) / 16);
    //
    // for (int i = 1; i < P; i++) {
    //     matmul_kernel<<<grid, block>>>(d_output, d_input, d_temp, N);
    //     hipMemcpy(d_output, d_temp, N * N * sizeof(float), hipMemcpyDeviceToDevice);
    // }
    //
    // hipFree(d_temp);
}
