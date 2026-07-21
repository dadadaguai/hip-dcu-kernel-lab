#include <hip/hip_runtime.h>

// TODO: 实现统计3D数组中等于p的元素个数
__global__ void count_3d_kernel(const int* input, int* count, int total, int p) {
    // extern __shared__ int sdata[];
    // int tid = threadIdx.x;
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    //
    // int local_count = 0;
    // for (int i = idx; i < total; i += blockDim.x * gridDim.x) {
    //     if (input[i] == p) local_count++;
    // }
    // sdata[tid] = local_count;
    // __syncthreads();
    //
    // for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    //     if (tid < s) sdata[tid] += sdata[tid + s];
    //     __syncthreads();
    // }
    // if (tid == 0) atomicAdd(count, sdata[0]);
}

void count_3d_gpu(const int* d_input, int* d_count, int N, int M, int K, int p) {
    // int total = N * M * K;
    // int bs = 256;
    // int gs = min((total + bs - 1) / bs, 1024);
    // hipMemset(d_count, 0, sizeof(int));
    // count_3d_kernel<<<gs, bs, bs * sizeof(int)>>>(d_input, d_count, total, p);
}
