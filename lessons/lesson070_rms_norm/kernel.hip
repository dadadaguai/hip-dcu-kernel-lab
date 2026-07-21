#include <hip/hip_runtime.h>
#include <cmath>

// TODO: 实现RMS归一化
// rms = sqrt(mean(x^2) + eps)
// output = gamma * (x / rms) + beta
__global__ void rms_norm_kernel(const float* input, float* output, float gamma, float beta,
                                int N, float eps) {
    // extern __shared__ float sdata[];
    // int tid = threadIdx.x;
    //
    // // 第一步: 计算平方和
    // float local_sum = 0.0f;
    // for (int i = tid; i < N; i += blockDim.x) {
    //     local_sum += input[i] * input[i];
    // }
    // sdata[tid] = local_sum;
    // __syncthreads();
    //
    // // Block内归约
    // for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    //     if (tid < s) sdata[tid] += sdata[tid + s];
    //     __syncthreads();
    // }
    //
    // // 第二步: 计算rms并归一化
    // __shared__ float rms;
    // if (tid == 0) {
    //     rms = sqrtf(sdata[0] / N + eps);
    // }
    // __syncthreads();
    //
    // for (int i = tid; i < N; i += blockDim.x) {
    //     output[i] = gamma * (input[i] / rms) + beta;
    // }
}

void rms_norm_gpu(const float* d_input, float* d_output, float gamma, float beta,
                  int N, float eps) {
    // int block_size = 256;
    // rms_norm_kernel<<<1, block_size, block_size * sizeof(float)>>>(
    //     d_input, d_output, gamma, beta, N, eps);
}
