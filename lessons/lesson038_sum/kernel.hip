#include <hip/hip_runtime.h>

// TODO: 实现 sum reduction kernel
// 提示: 使用 shared memory 进行 block 内归约，然后 atomicAdd 合并
__global__ void sum_kernel(const float* x, float* result, int n) {
    // __shared__ float sdata[256];
    // int tid = threadIdx.x;
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // // 加载数据到 shared memory
    // sdata[tid] = (idx < n) ? x[idx] : 0.0f;
    // __syncthreads();
    // // 归约
    // for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    //     if (tid < s) sdata[tid] += sdata[tid + s];
    //     __syncthreads();
    // }
    // if (tid == 0) atomicAdd(result, sdata[0]);
}

void sum_gpu(const float* d_x, float* d_result, int n) {
    // HIP_CHECK(hipMemset(d_result, 0, sizeof(float)));
    // int bs = 256, gs = (n + bs - 1) / bs;
    // sum_kernel<<<gs, bs>>>(d_x, d_result, n);
}
