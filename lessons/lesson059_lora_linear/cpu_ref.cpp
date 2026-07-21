// CPU版本: LoRA Linear
void lora_linear_cpu(const float* x, const float* W, const float* A, const float* B,
                     float* output, float lora_scale, int batch, int d_in, int d_out, int rank) {
    for (int b = 0; b < batch; b++) {
        for (int o = 0; o < d_out; o++) {
            float base = 0.0f;
            for (int k = 0; k < d_in; k++)
                base += x[b * d_in + k] * W[o * d_in + k];

            float lora = 0.0f;
            for (int r = 0; r < rank; r++) {
                float xa = 0.0f;
                for (int k = 0; k < d_in; k++)
                    xa += x[b * d_in + k] * A[r * d_in + k];
                lora += xa * B[o * rank + r];
            }
            output[b * d_out + o] = base + lora_scale * lora;
        }
    }
}
