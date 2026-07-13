#include <hip/hip_runtime.h>

// TODO: 实现 dot product kernel
// 提示: 类似 sum reduction，但每线程先算 a[i]*b[i]，再归约
__global__ void dot_kernel(const float* a, const float* b, float* result, int n) {
    // __shared__ float sdata[256];
    // int tid = threadIdx.x, idx = blockIdx.x * blockDim.x + threadIdx.x;
    // sdata[tid] = (idx < n) ? a[idx] * b[idx] : 0.0f;
    // __syncthreads();
    // for (int s = blockDim.x/2; s > 0; s >>= 1) {
    //     if (tid < s) sdata[tid] += sdata[tid+s];
    //     __syncthreads();
    // }
    // if (tid == 0) atomicAdd(result, sdata[0]);
}

void dot_gpu(const float* d_a, const float* d_b, float* d_result, int n) {
    // HIP_CHECK(hipMemset(d_result, 0, sizeof(float)));
    // int bs = 256, gs = (n + bs - 1) / bs;
    // dot_kernel<<<gs, bs>>>(d_a, d_b, d_result, n);
}
