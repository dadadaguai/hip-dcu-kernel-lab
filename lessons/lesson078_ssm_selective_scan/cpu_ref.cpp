#include <cmath>
#include <cstring>

// CPU参考实现: SSM选择性扫描
void ssm_scan_cpu(const float* u, const float* delta, const float* A,
                  const float* B, const float* C, const float* skip, float* y,
                  int batch, int seq_len, int d_model, int d_state) {
    for (int b = 0; b < batch; b++) {
        for (int d = 0; d < d_model; d++) {
            // 隐藏状态
            float h[64];
            memset(h, 0, d_state * sizeof(float));

            for (int t = 0; t < seq_len; t++) {
                float u_val = u[b * seq_len * d_model + t * d_model + d];
                float delta_val = delta[b * seq_len * d_model + t * d_model + d];

                // 更新隐藏状态
                for (int n = 0; n < d_state; n++) {
                    float A_bar = expf(delta_val * A[d * d_state + n]);
                    float B_bar = delta_val * B[b * seq_len * d_state + t * d_state + n];
                    h[n] = A_bar * h[n] + B_bar * u_val;
                }

                // 计算输出
                float y_val = 0.0f;
                for (int n = 0; n < d_state; n++) {
                    y_val += C[b * seq_len * d_state + t * d_state + n] * h[n];
                }
                y_val += skip[d] * u_val;
                y[b * seq_len * d_model + t * d_model + d] = y_val;
            }
        }
    }
}
