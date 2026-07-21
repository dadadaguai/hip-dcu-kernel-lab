#include <vector>

// CPU版本: 颜色反转
void color_inversion_cpu(unsigned char* image, int width, int height) {
    int total_pixels = width * height;
    for (int i = 0; i < total_pixels; i++) {
        int base = i * 4;
        image[base + 0] = 255 - image[base + 0]; // R
        image[base + 1] = 255 - image[base + 1]; // G
        image[base + 2] = 255 - image[base + 2]; // B
        // Alpha 不变
    }
}
