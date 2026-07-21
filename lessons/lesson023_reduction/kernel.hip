#include <hip/hip_runtime.h>

// TODO: 实现并行归约求和 kernel
// 使用共享内存进行block内归约，再将各block结果累加
__global__ void reduction_kernel(const float* input, float* output, int n) {
    // extern __shared__ float sdata[];
    // int tid = threadIdx.x;
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    //
    // sdata[tid] = (idx < n) ? input[idx] : 0.0f;
    // __syncthreads();
    //
    // for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    //     if (tid < s) sdata[tid] += sdata[tid + s];
    //     __syncthreads();
    // }
    //
    // if (tid == 0) atomicAdd(output, sdata[0]);
}

void reduction_gpu(const float* d_input, float* d_output, int n) {
    // hipMemset(d_output, 0, sizeof(float));
    // int bs = 256;
    // int gs = (n + bs - 1) / bs;
    // reduction_kernel<<<gs, bs, bs * sizeof(float)>>>(d_input, d_output, n);
}
