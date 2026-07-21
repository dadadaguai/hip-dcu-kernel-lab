#include <vector>
#include <cmath>

// CPU版本: GEGLU
void geglu_cpu(const float* x, const float* gate, float* output, int n) {
    const float sqrt_2_over_pi = 0.7978845608f;
    for (int i = 0; i < n; i++) {
        float g = gate[i];
        float inner = sqrt_2_over_pi * (g + 0.044715f * g * g * g);
        float gelu_g = 0.5f * g * (1.0f + tanhf(inner));
        output[i] = gelu_g * x[i];
    }
}
