#include <hip/hip_runtime.h>

// TODO: 实现 LoRA Linear: output = x @ W^T + scale * (x @ A^T) @ B^T
__global__ void lora_linear_kernel(const float* x, const float* W, const float* A, const float* B,
                                   float* output, float lora_scale,
                                   int batch, int d_in, int d_out, int rank) {
    // int row = blockIdx.y * blockDim.y + threadIdx.y;
    // int col = blockIdx.x * blockDim.x + threadIdx.x;
    // if (row >= batch || col >= d_out) return;
    //
    // // 基础: x @ W^T
    // float base = 0.0f;
    // for (int k = 0; k < d_in; k++)
    //     base += x[row * d_in + k] * W[col * d_in + k];
    //
    // // LoRA: (x @ A^T) @ B^T
    // float lora = 0.0f;
    // for (int r = 0; r < rank; r++) {
    //     float xa = 0.0f;
    //     for (int k = 0; k < d_in; k++)
    //         xa += x[row * d_in + k] * A[r * d_in + k];
    //     lora += xa * B[col * rank + r];
    // }
    //
    // output[row * d_out + col] = base + lora_scale * lora;
}

void lora_linear_gpu(const float* d_x, const float* d_W, const float* d_A, const float* d_B,
                     float* d_output, float lora_scale, int batch, int d_in, int d_out, int rank) {
    // dim3 block(16, 16);
    // dim3 grid((d_out + 15) / 16, (batch + 15) / 16);
    // lora_linear_kernel<<<grid, block>>>(d_x, d_W, d_A, d_B, d_output, lora_scale,
    //     batch, d_in, d_out, rank);
}
