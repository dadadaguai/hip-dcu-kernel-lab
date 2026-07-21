#include <hip/hip_runtime.h>
#include <cfloat>

// TODO: 实现 2D Max Pooling kernel
__global__ void maxpool2d_kernel(const float* input, float* output,
                                 int N, int C, int H, int W,
                                 int out_H, int out_W,
                                 int kernel_size, int stride, int padding) {
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // int total = N * C * out_H * out_W;
    // if (idx >= total) return;
    //
    // int w_out = idx % out_W;
    // int h_out = (idx / out_W) % out_H;
    // int c = (idx / (out_W * out_H)) % C;
    // int n = idx / (out_W * out_H * C);
    //
    // int h_start = h_out * stride - padding;
    // int w_start = w_out * stride - padding;
    //
    // float max_val = -FLT_MAX;
    // for (int kh = 0; kh < kernel_size; kh++) {
    //     for (int kw = 0; kw < kernel_size; kw++) {
    //         int h_in = h_start + kh;
    //         int w_in = w_start + kw;
    //         if (h_in >= 0 && h_in < H && w_in >= 0 && w_in < W) {
    //             int in_idx = ((n * C + c) * H + h_in) * W + w_in;
    //             max_val = fmaxf(max_val, input[in_idx]);
    //         }
    //     }
    // }
    // output[idx] = max_val;
}

void maxpool2d_gpu(const float* d_input, float* d_output,
                   int N, int C, int H, int W,
                   int kernel_size, int stride, int padding) {
    // int out_H = (H + 2 * padding - kernel_size) / stride + 1;
    // int out_W = (W + 2 * padding - kernel_size) / stride + 1;
    // int total = N * C * out_H * out_W;
    // int bs = 256;
    // int gs = (total + bs - 1) / bs;
    // maxpool2d_kernel<<<gs, bs>>>(d_input, d_output, N, C, H, W,
    //     out_H, out_W, kernel_size, stride, padding);
}
