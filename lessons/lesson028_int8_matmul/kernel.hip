#include <hip/hip_runtime.h>
#include <cstdint>

// TODO: 实现 INT8 量化矩阵乘法 kernel
// C_quant(i,j) = clamp(round(sum_k (A[i,k]-zA)(B[k,j]-zB) * sA*sB / sC) + zC, -128, 127)
__global__ void int8_matmul_kernel(const int8_t* A, const int8_t* B, int8_t* C,
                                   int M, int N, int K,
                                   float scale_A, float scale_B, float scale_C,
                                   int zp_A, int zp_B, int zp_C) {
    // int row = blockIdx.y * blockDim.y + threadIdx.y;
    // int col = blockIdx.x * blockDim.x + threadIdx.x;
    //
    // if (row < M && col < N) {
    //     int32_t acc = 0;
    //     for (int k = 0; k < K; k++) {
    //         acc += ((int32_t)A[row * K + k] - zp_A) * ((int32_t)B[k * N + col] - zp_B);
    //     }
    //     float val = (float)acc * scale_A * scale_B / scale_C;
    //     int result = (int)roundf(val) + zp_C;
    //     result = max(-128, min(127, result));
    //     C[row * N + col] = (int8_t)result;
    // }
}

void int8_matmul_gpu(const int8_t* d_A, const int8_t* d_B, int8_t* d_C,
                     int M, int N, int K,
                     float scale_A, float scale_B, float scale_C,
                     int zp_A, int zp_B, int zp_C) {
    // dim3 block(16, 16);
    // dim3 grid((N + 15) / 16, (M + 15) / 16);
    // int8_matmul_kernel<<<grid, block>>>(d_A, d_B, d_C, M, N, K,
    //     scale_A, scale_B, scale_C, zp_A, zp_B, zp_C);
}
