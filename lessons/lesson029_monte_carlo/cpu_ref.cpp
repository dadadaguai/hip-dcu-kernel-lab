#include <vector>

// CPU版本: Monte Carlo Integration
float monte_carlo_cpu(const float* y_samples, int n, float a, float b) {
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        sum += y_samples[i];
    }
    return (b - a) * sum / (float)n;
}
