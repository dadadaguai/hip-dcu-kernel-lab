#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

// TODO: 实现 INT4 量化矩阵乘法 (W4A16)
// y = x @ W^T, 其中W从INT4打包格式反量化

__global__ void int4_matmul_kernel(const __half* x, const uint8_t* w_q,
                                   const __half* scales, __half* y,
                                   int M, int N, int K, int group_size) {
    // int row = blockIdx.y * blockDim.y + threadIdx.y;
    // int col = blockIdx.x * blockDim.x + threadIdx.x;
    // if (row >= M || col >= N) return;
    //
    // float sum = 0.0f;
    // for (int k = 0; k < K; k += 2) {
    //     int byte_idx = col * (K / 2) + k / 2;
    //     uint8_t packed = w_q[byte_idx];
    //
    //     int w0 = (packed >> 4) - 8;  // 高4位
    //     int w1 = (packed & 0x0F) - 8; // 低4位
    //
    //     float scale0 = __half2float(scales[col * (K / group_size) + k / group_size]);
    //     float scale1 = __half2float(scales[col * (K / group_size) + (k+1) / group_size]);
    //
    //     sum += __half2float(x[row * K + k]) * w0 * scale0;
    //     sum += __half2float(x[row * K + k + 1]) * w1 * scale1;
    // }
    // y[row * N + col] = __float2half(sum);
}

void int4_matmul_gpu(const __half* d_x, const uint8_t* d_w_q, const __half* d_scales,
                     __half* d_y, int M, int N, int K, int group_size) {
    // dim3 block(16, 16);
    // dim3 grid((N + 15) / 16, (M + 15) / 16);
    // int4_matmul_kernel<<<grid, block>>>(d_x, d_w_q, d_scales, d_y, M, N, K, group_size);
}
