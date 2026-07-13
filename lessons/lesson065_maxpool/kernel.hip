#include <hip/hip_runtime.h>
#include <cfloat>

// TODO: 实现 MaxPool 2D kernel (kernel=2, stride=2)
__global__ void maxpool_kernel(const float* input, float* output, int C, int H, int W) {
    // int oH = H/2, oW = W/2;
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // int total = C * oH * oW;
    // if (idx < total) {
    //     int c = idx / (oH*oW); int rem = idx % (oH*oW);
    //     int oh = rem / oW, ow = rem % oW;
    //     float m = -FLT_MAX;
    //     for (int kh=0; kh<2; kh++) for (int kw=0; kw<2; kw++) {
    //         float v = input[c*H*W + (oh*2+kh)*W + (ow*2+kw)];
    //         if (v > m) m = v;
    //     }
    //     output[idx] = m;
    // }
}

void maxpool_gpu(const float* d_input, float* d_output, int C, int H, int W) {
    int oH = H/2, oW = W/2;
    int total = C * oH * oW;
    int bs = 256, gs = (total + bs - 1) / bs;
    // maxpool_kernel<<<gs, bs>>>(d_input, d_output, C, H, W);
}
