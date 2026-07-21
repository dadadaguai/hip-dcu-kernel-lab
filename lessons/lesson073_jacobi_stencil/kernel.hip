#include <hip/hip_runtime.h>

// TODO: 实现2D雅可比模板
// 内部点: output[i,j] = 0.25 * (top + bottom + left + right)
// 边界点: 直接复制
__global__ void jacobi_kernel(const float* input, float* output, int rows, int cols) {
    // int i = blockIdx.y * blockDim.y + threadIdx.y;
    // int j = blockIdx.x * blockDim.x + threadIdx.x;
    //
    // if (i >= rows || j >= cols) return;
    //
    // int idx = i * cols + j;
    //
    // // 边界处理
    // if (i == 0 || i == rows - 1 || j == 0 || j == cols - 1) {
    //     output[idx] = input[idx];
    //     return;
    // }
    //
    // // 5点模板
    // float top = input[(i - 1) * cols + j];
    // float bottom = input[(i + 1) * cols + j];
    // float left = input[i * cols + (j - 1)];
    // float right = input[i * cols + (j + 1)];
    //
    // output[idx] = 0.25f * (top + bottom + left + right);
}

void jacobi_gpu(const float* d_input, float* d_output, int rows, int cols) {
    // dim3 block(16, 16);
    // dim3 grid((cols + 15) / 16, (rows + 15) / 16);
    // jacobi_kernel<<<grid, block>>>(d_input, d_output, rows, cols);
}
