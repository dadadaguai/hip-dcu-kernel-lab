#include <iostream>
#include <vector>
#include <cmath>
#include <cstdlib>
#include <hip/hip_runtime.h>

#define HIP_CHECK(call) \
do { \
    hipError_t err = (call); \
    if (err != hipSuccess) { \
        std::cerr << "HIP Error: " << hipGetErrorString(err) \
                  << " (" << __FILE__ << ":" << __LINE__ << ")" << std::endl; \
        exit(EXIT_FAILURE); \
    } \
} while (0)

void rgb_to_grayscale_cpu(const float* input, float* output, int num_pixels);
void rgb_to_grayscale_gpu(const float* d_input, float* d_output, int num_pixels);

int main() {
    std::cout << "==============================" << std::endl;
    std::cout << "Lesson 021 : RGB to Grayscale" << std::endl;
    std::cout << "==============================" << std::endl;

    const int WIDTH = 64, HEIGHT = 64;
    const int num_pixels = WIDTH * HEIGHT;
    std::vector<float> h_input(num_pixels * 3), h_cpu(num_pixels), h_gpu(num_pixels);

    for (int i = 0; i < num_pixels * 3; i++) h_input[i] = (float)(rand() % 256);

    rgb_to_grayscale_cpu(h_input.data(), h_cpu.data(), num_pixels);

    float *d_input, *d_output;
    HIP_CHECK(hipMalloc(&d_input, num_pixels * 3 * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_output, num_pixels * sizeof(float)));
    HIP_CHECK(hipMemcpy(d_input, h_input.data(), num_pixels * 3 * sizeof(float), hipMemcpyHostToDevice));

    rgb_to_grayscale_gpu(d_input, d_output, num_pixels);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(h_gpu.data(), d_output, num_pixels * sizeof(float), hipMemcpyDeviceToHost));

    bool pass = true;
    for (int i = 0; i < num_pixels; i++) {
        if (std::abs(h_cpu[i] - h_gpu[i]) > 1e-3f) {
            std::cout << "Mismatch at pixel " << i << ": cpu=" << h_cpu[i] << " gpu=" << h_gpu[i] << std::endl;
            pass = false;
            break;
        }
    }

    std::cout << (pass ? "\nPASS!" : "\nFAIL!") << std::endl;
    HIP_CHECK(hipFree(d_input));
    HIP_CHECK(hipFree(d_output));
    return pass ? 0 : 1;
}
