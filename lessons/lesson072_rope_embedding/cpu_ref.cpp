// CPU参考实现: 旋转位置编码 (RoPE)
void rope_cpu(const float* Q, const float* cos, const float* sin,
              float* output, int M, int D) {
    int half_d = D / 2;

    for (int m = 0; m < M; m++) {
        for (int d = 0; d < D; d++) {
            int idx = m * D + d;
            float q_val = Q[idx];
            float cos_val = cos[idx];
            float sin_val = sin[idx];

            // rotate_half
            float rotated;
            if (d < half_d) {
                rotated = -Q[m * D + d + half_d];
            } else {
                rotated = Q[m * D + d - half_d];
            }

            output[idx] = q_val * cos_val + rotated * sin_val;
        }
    }
}
