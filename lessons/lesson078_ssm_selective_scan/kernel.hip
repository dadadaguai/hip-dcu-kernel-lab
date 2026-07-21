#include <hip/hip_runtime.h>
#include <cmath>

// TODO: 实现SSM选择性扫描
// 每个block处理一个(batch, d_model)对
__global__ void ssm_scan_kernel(
    const float* u, const float* delta, const float* A,
    const float* B, const float* C, const float* skip, float* y,
    int batch, int seq_len, int d_model, int d_state) {

    // int b = blockIdx.x;
    // int d = blockIdx.y * blockDim.x + threadIdx.x;
    // if (b >= batch || d >= d_model) return;
    //
    // // 隐藏状态 h[d_state]
    // float h[64];  // 假设d_state <= 64
    // for (int n = 0; n < d_state; n++) h[n] = 0.0f;
    //
    // for (int t = 0; t < seq_len; t++) {
    //     float u_val = u[b * seq_len * d_model + t * d_model + d];
    //     float delta_val = delta[b * seq_len * d_model + t * d_model + d];
    //
    //     // 更新隐藏状态
    //     for (int n = 0; n < d_state; n++) {
    //         float A_bar = expf(delta_val * A[d * d_state + n]);
    //         float B_bar = delta_val * B[b * seq_len * d_state + t * d_state + n];
    //         h[n] = A_bar * h[n] + B_bar * u_val;
    //     }
    //
    //     // 计算输出
    //     float y_val = 0.0f;
    //     for (int n = 0; n < d_state; n++) {
    //         y_val += C[b * seq_len * d_state + t * d_state + n] * h[n];
    //     }
    //     y_val += skip[d] * u_val;
    //     y[b * seq_len * d_model + t * d_model + d] = y_val;
    // }
}

void ssm_scan_gpu(const float* d_u, const float* d_delta, const float* d_A,
                  const float* d_B, const float* d_C, const float* d_skip, float* d_y,
                  int batch, int seq_len, int d_model, int d_state) {
    // int block_size = 64;
    // dim3 grid(batch, (d_model + block_size - 1) / block_size);
    // ssm_scan_kernel<<<grid, block_size>>>(d_u, d_delta, d_A, d_B, d_C, d_skip, d_y,
    //                                       batch, seq_len, d_model, d_state);
}
