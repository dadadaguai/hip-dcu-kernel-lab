#include <hip/hip_runtime.h>

// TODO: 实现矩阵转置 kernel: B[j][i] = A[i][j]
__global__ void matrix_transpose_kernel(const float* A, float* B, int M, int N) {
    // int x = blockIdx.x * blockDim.x + threadIdx.x; // col
    // int y = blockIdx.y * blockDim.y + threadIdx.y; // row
    // if (x < N && y < M) {
    //     B[x * M + y] = A[y * N + x];
    // }
}

void matrix_transpose_gpu(const float* d_A, float* d_B, int M, int N) {
    // dim3 block(16, 16);
    // dim3 grid((N + 15) / 16, (M + 15) / 16);
    // matrix_transpose_kernel<<<grid, block>>>(d_A, d_B, M, N);
}
