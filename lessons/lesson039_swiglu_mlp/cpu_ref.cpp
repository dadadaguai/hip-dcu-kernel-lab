#include <vector>
#include <cmath>

// CPU版本: SwiGLU MLP
void swiglu_mlp_cpu(const float* x, const float* W_gate, const float* W_up,
                    const float* W_down, float* output, int M, int d_model, int d_ffn) {
    std::vector<float> gate(M * d_ffn), up(M * d_ffn), hidden(M * d_ffn);
    // gate = x @ W_gate, up = x @ W_up
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < d_ffn; j++) {
            float g = 0.0f, u = 0.0f;
            for (int k = 0; k < d_model; k++) {
                g += x[i * d_model + k] * W_gate[k * d_ffn + j];
                u += x[i * d_model + k] * W_up[k * d_ffn + j];
            }
            gate[i * d_ffn + j] = g;
            up[i * d_ffn + j] = u;
        }
    }
    // hidden = SiLU(gate) * up
    for (int i = 0; i < M * d_ffn; i++) {
        float sig = 1.0f / (1.0f + expf(-gate[i]));
        hidden[i] = gate[i] * sig * up[i];
    }
    // output = hidden @ W_down
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < d_model; j++) {
            float val = 0.0f;
            for (int k = 0; k < d_ffn; k++) {
                val += hidden[i * d_ffn + k] * W_down[k * d_model + j];
            }
            output[i * d_model + j] = val;
        }
    }
}
