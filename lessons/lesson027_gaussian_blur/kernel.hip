#include <hip/hip_runtime.h>

// TODO: 实现 Gaussian Blur kernel
// 对2D图像应用高斯模糊，使用零填充处理边界
// output[i,j] = sum over kernel window of input[i+m,j+n] * kernel[m,n]
__global__ void gaussian_blur_kernel(const float* input, const float* kernel, float* output,
                                     int rows, int cols, int k_rows, int k_cols) {
    // int row = blockIdx.y * blockDim.y + threadIdx.y;
    // int col = blockIdx.x * blockDim.x + threadIdx.x;
    //
    // if (row < rows && col < cols) {
    //     float sum = 0.0f;
    //     int kh = k_rows / 2, kw = k_cols / 2;
    //     for (int m = 0; m < k_rows; m++) {
    //         for (int n = 0; n < k_cols; n++) {
    //             int ir = row + m - kh;
    //             int ic = col + n - kw;
    //             if (ir >= 0 && ir < rows && ic >= 0 && ic < cols) {
    //                 sum += input[ir * cols + ic] * kernel[m * k_cols + n];
    //             }
    //         }
    //     }
    //     output[row * cols + col] = sum;
    // }
}

void gaussian_blur_gpu(const float* d_input, const float* d_kernel, float* d_output,
                       int rows, int cols, int k_rows, int k_cols) {
    // dim3 block(16, 16);
    // dim3 grid((cols + 15) / 16, (rows + 15) / 16);
    // gaussian_blur_kernel<<<grid, block>>>(d_input, d_kernel, d_output, rows, cols, k_rows, k_cols);
}
