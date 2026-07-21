#include <hip/hip_runtime.h>
#include <cmath>

// TODO: 实现 Softmax kernel
// 步骤: 1. 找最大值 2. 计算exp(x_i - max) 3. 归一化
__global__ void softmax_max_kernel(const float* input, float* max_val, int N) {
    // extern __shared__ float sdata[];
    // int tid = threadIdx.x;
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    //
    // float local_max = -1e30f;
    // for (int i = idx; i < N; i += blockDim.x * gridDim.x) {
    //     local_max = fmaxf(local_max, input[i]);
    // }
    // sdata[tid] = local_max;
    // __syncthreads();
    //
    // for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    //     if (tid < s) sdata[tid] = fmaxf(sdata[tid], sdata[tid + s]);
    //     __syncthreads();
    // }
    // if (tid == 0) atomicMax((int*)max_val, __float_as_int(sdata[0]));
}

__global__ void softmax_exp_sum_kernel(const float* input, float* output, float* sum_exp,
                                       float max_val, int N) {
    // extern __shared__ float sdata[];
    // int tid = threadIdx.x;
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    //
    // float local_sum = 0.0f;
    // for (int i = idx; i < N; i += blockDim.x * gridDim.x) {
    //     float val = expf(input[i] - max_val);
    //     output[i] = val;
    //     local_sum += val;
    // }
    // sdata[tid] = local_sum;
    // __syncthreads();
    //
    // for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    //     if (tid < s) sdata[tid] += sdata[tid + s];
    //     __syncthreads();
    // }
    // if (tid == 0) atomicAdd(sum_exp, sdata[0]);
}

__global__ void softmax_normalize_kernel(float* output, float sum_exp, int N) {
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (idx < N) {
    //     output[idx] /= sum_exp;
    // }
}

void softmax_gpu(const float* d_input, float* d_output, int N) {
    // int bs = 256;
    // int gs = (N + bs - 1) / bs;
    // if (gs > 256) gs = 256;
    //
    // float* d_max; hipMalloc(&d_max, sizeof(float));
    // float* d_sum; hipMalloc(&d_sum, sizeof(float));
    // float neg_inf = -1e30f;
    // hipMemcpy(d_max, &neg_inf, sizeof(float), hipMemcpyHostToDevice);
    // float zero = 0.0f;
    // hipMemcpy(d_sum, &zero, sizeof(float), hipMemcpyHostToDevice);
    //
    // softmax_max_kernel<<<gs, bs, bs * sizeof(float)>>>(d_input, d_max, N);
    //
    // float h_max;
    // hipMemcpy(&h_max, d_max, sizeof(float), hipMemcpyDeviceToHost);
    //
    // softmax_exp_sum_kernel<<<gs, bs, bs * sizeof(float)>>>(d_input, d_output, d_sum, h_max, N);
    //
    // float h_sum;
    // hipMemcpy(&h_sum, d_sum, sizeof(float), hipMemcpyDeviceToHost);
    //
    // int gs2 = (N + bs - 1) / bs;
    // softmax_normalize_kernel<<<gs2, bs>>>(d_output, h_sum, N);
    //
    // hipFree(d_max);
    // hipFree(d_sum);
}
