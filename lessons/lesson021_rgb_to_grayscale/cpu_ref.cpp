#include <vector>

// CPU版本: RGB to Grayscale
void rgb_to_grayscale_cpu(const float* input, float* output, int num_pixels) {
    for (int i = 0; i < num_pixels; i++) {
        float r = input[i * 3 + 0];
        float g = input[i * 3 + 1];
        float b = input[i * 3 + 2];
        output[i] = 0.299f * r + 0.587f * g + 0.114f * b;
    }
}
