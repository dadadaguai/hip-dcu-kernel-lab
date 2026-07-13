#include <hip/hip_runtime.h>

// TODO: 实现 general GEMM kernel (支持任意大小)
// 提示: 使用 tiled GEMM，分块加载 shared memory
#define TILE_SIZE 16
__global__ void general_gemm_kernel(const float* A, const float* B, float* C, int M, int N, int K) {
    // __shared__ float sA[TILE_SIZE][TILE_SIZE], sB[TILE_SIZE][TILE_SIZE];
    // int row = blockIdx.y * TILE_SIZE + threadIdx.y;
    // int col = blockIdx.x * TILE_SIZE + threadIdx.x;
    // float sum = 0.0f;
    // for (int t = 0; t < (K + TILE_SIZE - 1) / TILE_SIZE; t++) {
    //     // load tiles
    //     // __syncthreads();
    //     // compute partial sum
    // }
    // if (row < M && col < N) C[row*N+col] = sum;
}

void general_gemm_gpu(const float* d_A, const float* d_B, float* d_C, int M, int N, int K) {
    // dim3 block(TILE_SIZE, TILE_SIZE);
    // dim3 grid((N+TILE_SIZE-1)/TILE_SIZE, (M+TILE_SIZE-1)/TILE_SIZE);
    // general_gemm_kernel<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
}
