#include <hip/hip_runtime.h>

// TODO: 实现 2D Convolution kernel
// 对输入矩阵执行2D卷积 (valid模式)
// output[i][j] = sum_m sum_n input[i+m][j+n] * kernel[m][n]
__global__ void conv2d_kernel(const float* input, const float* kernel, float* output,
                              int input_rows, int input_cols,
                              int kernel_rows, int kernel_cols,
                              int output_rows, int output_cols) {
    // int row = blockIdx.y * blockDim.y + threadIdx.y;
    // int col = blockIdx.x * blockDim.x + threadIdx.x;
    //
    // if (row < output_rows && col < output_cols) {
    //     float sum = 0.0f;
    //     for (int m = 0; m < kernel_rows; m++) {
    //         for (int n = 0; n < kernel_cols; n++) {
    //             sum += input[(row + m) * input_cols + (col + n)] * kernel[m * kernel_cols + n];
    //         }
    //     }
    //     output[row * output_cols + col] = sum;
    // }
}

void conv2d_gpu(const float* d_input, const float* d_kernel, float* d_output,
                int input_rows, int input_cols,
                int kernel_rows, int kernel_cols,
                int output_rows, int output_cols) {
    // dim3 block(16, 16);
    // dim3 grid((output_cols + 15) / 16, (output_rows + 15) / 16);
    // conv2d_kernel<<<grid, block>>>(d_input, d_kernel, d_output,
    //     input_rows, input_cols, kernel_rows, kernel_cols, output_rows, output_cols);
}
