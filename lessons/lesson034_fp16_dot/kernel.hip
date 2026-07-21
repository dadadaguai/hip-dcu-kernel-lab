#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

// TODO: 实现 FP16 点积 kernel
// dot = sum(A[i] * B[i]), 累加用FP32, 结果转FP16
__global__ void fp16_dot_kernel(const half* A, const half* B, float* partial, int n) {
    // extern __shared__ float sdata[];
    // int tid = threadIdx.x;
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    //
    // sdata[tid] = (idx < n) ? __half2float(A[idx]) * __half2float(B[idx]) : 0.0f;
    // __syncthreads();
    //
    // for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    //     if (tid < s) sdata[tid] += sdata[tid + s];
    //     __syncthreads();
    // }
    //
    // if (tid == 0) atomicAdd(partial, sdata[0]);
}

void fp16_dot_gpu(const half* d_A, const half* d_B, half* d_result, int n) {
    // float* d_partial;
    // hipMalloc(&d_partial, sizeof(float));
    // hipMemset(d_partial, 0, sizeof(float));
    // int bs = 256;
    // int gs = (n + bs - 1) / bs;
    // fp16_dot_kernel<<<gs, bs, bs * sizeof(float)>>>(d_A, d_B, d_partial, n);
    // // 将float结果转为half
    // float h_result;
    // hipMemcpy(&h_result, d_partial, sizeof(float), hipMemcpyDeviceToHost);
    // half h_half = __float2half(h_result);
    // hipMemcpy(d_result, &h_half, sizeof(half), hipMemcpyHostToDevice);
    // hipFree(d_partial);
}
