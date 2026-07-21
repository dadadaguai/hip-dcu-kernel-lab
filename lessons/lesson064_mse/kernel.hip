#include <hip/hip_runtime.h>

// TODO: 实现均方误差 (MSE) 计算
// MSE = (1/N) * Σ(predictions[i] - targets[i])^2
__global__ void mse_kernel(const float* predictions, const float* targets,
                           float* partial_sums, int N) {
    // extern __shared__ float sdata[];
    // int tid = threadIdx.x;
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    //
    // // 计算局部平方误差和
    // float local_sum = 0.0f;
    // for (int i = idx; i < N; i += blockDim.x * gridDim.x) {
    //     float diff = predictions[i] - targets[i];
    //     local_sum += diff * diff;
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
    // if (tid == 0) partial_sums[blockIdx.x] = sdata[0];
}

void mse_gpu(const float* d_predictions, const float* d_targets, float* d_mse, int N) {
    // int block_size = 256;
    // int grid_size = min(1024, (N + block_size - 1) / block_size);
    // float* d_partial;
    // hipMalloc(&d_partial, grid_size * sizeof(float));
    // mse_kernel<<<grid_size, block_size, block_size * sizeof(float)>>>(
    //     d_predictions, d_targets, d_partial, N);
    // // 最终归约并除以N
    // hipFree(d_partial);
}
