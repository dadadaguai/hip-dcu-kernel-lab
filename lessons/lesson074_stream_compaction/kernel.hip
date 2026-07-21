#include <hip/hip_runtime.h>

// TODO: 实现流压缩 (Stream Compaction)
// 使用并行前缀和将正元素压缩到数组前部
__global__ void stream_compaction_kernel(const float* A, float* out, int* scan_result, int N) {
    // 步骤1: 标记正元素 (flag[i] = A[i] > 0 ? 1 : 0)
    // 步骤2: 对flag进行exclusive scan
    // 步骤3: 根据scan结果scatter正元素到输出位置
    //
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (idx >= N) return;
    //
    // if (A[idx] > 0.0f) {
    //     out[scan_result[idx]] = A[idx];
    // }
}

void stream_compaction_gpu(const float* d_A, float* d_out, int N) {
    // hipMemset(d_out, 0, N * sizeof(float));
    //
    // // 需要实现:
    // // 1. 创建flag数组 (A[i] > 0 ? 1 : 0)
    // // 2. 对flag进行exclusive prefix sum (scan)
    // // 3. 根据scan结果scatter元素
    //
    // int block_size = 256;
    // int grid_size = (N + block_size - 1) / block_size;
    // stream_compaction_kernel<<<grid_size, block_size>>>(d_A, d_out, ...);
}
