#include <hip/hip_runtime.h>
#include <cmath>

// TODO: 实现交叉熵损失 kernel
// 每个线程处理一个样本的损失，然后归约求平均
__global__ void cross_entropy_kernel(const float* logits, const int* true_labels,
                                     float* losses, int N, int C) {
    // int j = blockIdx.x * blockDim.x + threadIdx.x;
    // if (j >= N) return;
    //
    // const float* row = logits + j * C;
    // int label = true_labels[j];
    //
    // // 找最大值 (数值稳定)
    // float max_val = row[0];
    // for (int k = 1; k < C; k++) max_val = fmaxf(max_val, row[k]);
    //
    // // 计算 log(sum(exp(z_k - max))) + max - z_label
    // float sum_exp = 0.0f;
    // for (int k = 0; k < C; k++) sum_exp += expf(row[k] - max_val);
    //
    // losses[j] = logf(sum_exp) + max_val - row[label];
}

__global__ void reduce_sum_kernel(const float* losses, float* result, int N) {
    // extern __shared__ float sdata[];
    // int tid = threadIdx.x;
    // float sum = 0.0f;
    // for (int i = tid; i < N; i += blockDim.x) sum += losses[i];
    // sdata[tid] = sum;
    // __syncthreads();
    // for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    //     if (tid < s) sdata[tid] += sdata[tid + s];
    //     __syncthreads();
    // }
    // if (tid == 0) *result = sdata[0] / (float)N;
}

void cross_entropy_gpu(const float* d_logits, const int* d_labels, float* d_loss, int N, int C) {
    // int bs = 256;
    // int gs = (N + bs - 1) / bs;
    // float* d_losses;
    // hipMalloc(&d_losses, N * sizeof(float));
    //
    // cross_entropy_kernel<<<gs, bs>>>(d_logits, d_labels, d_losses, N, C);
    // reduce_sum_kernel<<<1, 256, 256 * sizeof(float)>>>(d_losses, d_loss, N);
    //
    // hipFree(d_losses);
}
