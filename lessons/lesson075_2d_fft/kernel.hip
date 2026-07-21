#include <hip/hip_runtime.h>
#include <cmath>

// TODO: 实现2D DFT (使用行-列分解)
// 先对每行做1D DFT，再对每列做1D DFT
// 数据格式: 交错存储 [re, im, re, im, ...]

// 1D DFT kernel: 对一行或一列进行DFT
__global__ void dft_1d_kernel(const float* input, float* output, int length, int stride, int batch_stride) {
    // int batch = blockIdx.y;
    // int k = blockIdx.x * blockDim.x + threadIdx.x;
    // if (k >= length) return;
    //
    // float sum_re = 0.0f, sum_im = 0.0f;
    // for (int n = 0; n < length; n++) {
    //     float angle = -2.0f * M_PI * k * n / length;
    //     float cos_val = cosf(angle);
    //     float sin_val = sinf(angle);
    //     int idx = batch * batch_stride + n * stride;
    //     float re = input[idx * 2];
    //     float im = input[idx * 2 + 1];
    //     sum_re += re * cos_val - im * sin_val;
    //     sum_im += re * sin_val + im * cos_val;
    // }
    // int out_idx = batch * batch_stride + k * stride;
    // output[out_idx * 2] = sum_re;
    // output[out_idx * 2 + 1] = sum_im;
}

void fft2d_gpu(const float* d_signal, float* d_spectrum, int M, int N) {
    // 步骤1: 对每行做1D DFT
    // dim3 block_rows(256);
    // dim3 grid_rows((N + 255) / 256, M);
    // dft_1d_kernel<<<grid_rows, block_rows>>>(d_signal, d_temp, N, 1, N);
    //
    // 步骤2: 对每列做1D DFT
    // dim3 block_cols(256);
    // dim3 grid_cols((M + 255) / 256, N);
    // dft_1d_kernel<<<grid_cols, block_cols>>>(d_temp, d_spectrum, M, N, 1);
}
