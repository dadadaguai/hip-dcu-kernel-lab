#include <hip/hip_runtime.h>
#include <cfloat>

// TODO: 实现 Top-K 选择 kernel
// 策略: 迭代k次，每次找当前最大值并标记为已使用
// 或使用基于阈值的并行过滤方法
__global__ void find_max_kernel(const float* input, float* max_val, int* max_idx,
                                const int* used, int N) {
    // extern __shared__ char shared[];
    // float* s_val = (float*)shared;
    // int* s_idx = (int*)(shared + blockDim.x * sizeof(float));
    //
    // int tid = threadIdx.x;
    // float local_max = -FLT_MAX;
    // int local_idx = -1;
    //
    // for (int i = blockIdx.x * blockDim.x + tid; i < N; i += blockDim.x * gridDim.x) {
    //     if (!used[i] && input[i] > local_max) {
    //         local_max = input[i];
    //         local_idx = i;
    //     }
    // }
    // s_val[tid] = local_max;
    // s_idx[tid] = local_idx;
    // __syncthreads();
    //
    // for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    //     if (tid < s && s_val[tid + s] > s_val[tid]) {
    //         s_val[tid] = s_val[tid + s];
    //         s_idx[tid] = s_idx[tid + s];
    //     }
    //     __syncthreads();
    // }
    // if (tid == 0) {
    //     atomicMax((int*)max_val, __float_as_int(s_val[0]));
    //     // 注意: 需要配合max_val更新max_idx
    // }
}

void top_k_gpu(const float* d_input, float* d_output, int N, int k) {
    // 简化实现: 迭代k次找最大值
    // int bs = 256;
    // int gs = min((N + bs - 1) / bs, 256);
    // int* d_used; hipMalloc(&d_used, N * sizeof(int));
    // hipMemset(d_used, 0, N * sizeof(int));
    //
    // for (int i = 0; i < k; i++) {
    //     float* d_max; int* d_max_idx;
    //     hipMalloc(&d_max, sizeof(float));
    //     hipMalloc(&d_max_idx, sizeof(int));
    //     float neg = -FLT_MAX;
    //     hipMemcpy(d_max, &neg, sizeof(float), hipMemcpyHostToDevice);
    //
    //     find_max_kernel<<<gs, bs, bs*(sizeof(float)+sizeof(int))>>>(
    //         d_input, d_max, d_max_idx, d_used, N);
    //
    //     // 标记已使用，写入output[i]
    //     hipFree(d_max); hipFree(d_max_idx);
    // }
    // hipFree(d_used);
}
