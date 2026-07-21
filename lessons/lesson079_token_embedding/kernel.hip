#include <hip/hip_runtime.h>
#include <cmath>

// TODO: 实现Token嵌入层
// 1. Gather: s = token_embeddings[token_id] + position_embeddings[position_id]
// 2. LayerNorm: y = gamma * (s - mean) / sqrt(var + eps) + beta
__global__ void token_embedding_kernel(
    const int* token_ids, const int* position_ids,
    const float* token_embeddings, const float* position_embeddings,
    const float* gamma, const float* beta, float* output,
    int B, int T, int V, int P, int D, float eps) {

    // int b = blockIdx.x;
    // int t = blockIdx.y;
    // if (b >= B || t >= T) return;
    //
    // int token_id = token_ids[b * T + t];
    // int pos_id = position_ids[t];
    //
    // extern __shared__ float sdata[];
    // float* s = sdata;  // 存储合并后的嵌入
    //
    // // 步骤1: Gather并相加
    // for (int d = threadIdx.x; d < D; d += blockDim.x) {
    //     s[d] = token_embeddings[token_id * D + d] + position_embeddings[pos_id * D + d];
    // }
    // __syncthreads();
    //
    // // 步骤2: 计算均值 (需要归约)
    // // 步骤3: 计算方差 (需要归约)
    // // 步骤4: 归一化 + 缩放偏移
    // for (int d = threadIdx.x; d < D; d += blockDim.x) {
    //     output[(b * T + t) * D + d] = gamma[d] * (s[d] - mean) / sqrtf(var + eps) + beta[d];
    // }
}

void token_embedding_gpu(
    const int* d_token_ids, const int* d_position_ids,
    const float* d_token_embeddings, const float* d_position_embeddings,
    const float* d_gamma, const float* d_beta, float* d_output,
    int B, int T, int V, int P, int D, float eps) {
    // dim3 grid(B, T);
    // int block_size = 256;
    // int shared_mem = D * sizeof(float);
    // token_embedding_kernel<<<grid, block_size, shared_mem>>>(
    //     d_token_ids, d_position_ids, d_token_embeddings, d_position_embeddings,
    //     d_gamma, d_beta, d_output, B, T, V, P, D, eps);
}
