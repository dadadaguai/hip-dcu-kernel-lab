#include <hip/hip_runtime.h>

// TODO: 实现 1D 卷积 kernel
// output[i] = sum(input[i+j] * kernel[j]) for j in [0, K)
__global__ void conv1d_kernel(const float* input, const float* kernel, float* output, int N, int K) {
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (idx < N) {
    //     float sum = 0.0f;
    //     for (int j = 0; j < K; j++) {
    //         if (idx + j < N) {
    //             sum += input[idx + j] * kernel[j];
    //         }
    //     }
    //     output[idx] = sum;
    // }
}

void conv1d_gpu(const float* d_input, const float* d_kernel, float* d_output, int N, int K) {
    // int bs = 256, gs = (N + bs - 1) / bs;
    // conv1d_kernel<<<gs, bs>>>(d_input, d_kernel, d_output, N, K);
}
