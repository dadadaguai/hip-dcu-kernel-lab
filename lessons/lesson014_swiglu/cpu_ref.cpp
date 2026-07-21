#include <vector>
#include <cmath>

// CPU版本: SwiGLU
void swiglu_cpu(const float* x, const float* gate, float* output, int n) {
    for (int i = 0; i < n; i++) {
        float g = gate[i];
        float sigmoid_g = 1.0f / (1.0f + expf(-g));
        float silu_g = g * sigmoid_g;
        output[i] = silu_g * x[i];
    }
}
