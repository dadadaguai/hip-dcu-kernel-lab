#include <hip/hip_runtime.h>

// TODO: 实现点积 kernel (使用shared memory归约)
__global__ void dot_product_kernel(const float* A, const float* B, float* partial, int N) {
    // extern __shared__ float sdata[];
    // int tid = threadIdx.x;
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    //
    // float sum = 0.0f;
    // for (int i = idx; i < N; i += blockDim.x * gridDim.x) {
    //     sum += A[i] * B[i];
    // }
    // sdata[tid] = sum;
    // __syncthreads();
    //
    // for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    //     if (tid < s) sdata[tid] += sdata[tid + s];
    //     __syncthreads();
    // }
    // if (tid == 0) partial[blockIdx.x] = sdata[0];
}

void dot_product_gpu(const float* d_A, const float* d_B, float* d_result, int N) {
    // int bs = 256;
    // int gs = min((N + bs - 1) / bs, 1024);
    // float* d_partial;
    // hipMalloc(&d_partial, gs * sizeof(float));
    //
    // dot_product_kernel<<<gs, bs, bs * sizeof(float)>>>(d_A, d_B, d_partial, N);
    //
    // // 最终归约
    // dot_product_kernel<<<1, bs, bs * sizeof(float)>>>(d_partial, d_partial, d_result, gs);
    // // 注意: 需要特殊处理，或使用单独的归约kernel
    //
    // hipFree(d_partial);
}
