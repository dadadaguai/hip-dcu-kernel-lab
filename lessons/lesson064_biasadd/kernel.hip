#include <hip/hip_runtime.h>

// TODO: 实现 biasadd kernel
__global__ void biasadd_kernel(const float* input, const float* bias, float* output, int C, int spatial) {
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // int total = C * spatial;
    // if (idx < total) {
    //     int c = idx / spatial;
    //     output[idx] = input[idx] + bias[c];
    // }
}

void biasadd_gpu(const float* d_input, const float* d_bias, float* d_output, int C, int spatial) {
    int total = C * spatial;
    int bs = 256, gs = (total + bs - 1) / bs;
    // biasadd_kernel<<<gs, bs>>>(d_input, d_bias, d_output, C, spatial);
}
