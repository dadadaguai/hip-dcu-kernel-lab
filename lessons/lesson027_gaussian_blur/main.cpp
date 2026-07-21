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

void gaussian_blur_cpu(const float* input, const float* kernel, float* output,
                       int rows, int cols, int k_rows, int k_cols);
void gaussian_blur_gpu(const float* d_input, const float* d_kernel, float* d_output,
                       int rows, int cols, int k_rows, int k_cols);

int main() {
    std::cout << "==============================" << std::endl;
    std::cout << "Lesson 027 : Gaussian Blur" << std::endl;
    std::cout << "==============================" << std::endl;

    const int ROWS = 64, COLS = 64, KR = 3, KC = 3;
    std::vector<float> h_input(ROWS * COLS), h_kernel(KR * KC);
    std::vector<float> h_cpu(ROWS * COLS), h_gpu(ROWS * COLS);

    for (int i = 0; i < ROWS * COLS; i++) h_input[i] = (float)(rand() % 256);
    // 简单3x3高斯核
    float k_data[] = {0.0625f, 0.125f, 0.0625f, 0.125f, 0.25f, 0.125f, 0.0625f, 0.125f, 0.0625f};
    for (int i = 0; i < KR * KC; i++) h_kernel[i] = k_data[i];

    gaussian_blur_cpu(h_input.data(), h_kernel.data(), h_cpu.data(), ROWS, COLS, KR, KC);

    float *d_input, *d_kernel, *d_output;
    HIP_CHECK(hipMalloc(&d_input, ROWS * COLS * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_kernel, KR * KC * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_output, ROWS * COLS * sizeof(float)));
    HIP_CHECK(hipMemcpy(d_input, h_input.data(), ROWS * COLS * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_kernel, h_kernel.data(), KR * KC * sizeof(float), hipMemcpyHostToDevice));

    gaussian_blur_gpu(d_input, d_kernel, d_output, ROWS, COLS, KR, KC);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(h_gpu.data(), d_output, ROWS * COLS * sizeof(float), hipMemcpyDeviceToHost));

    bool pass = true;
    for (int i = 0; i < ROWS * COLS; i++) {
        if (std::abs(h_cpu[i] - h_gpu[i]) > 1e-3f) {
            std::cout << "Mismatch at index " << i << ": cpu=" << h_cpu[i] << " gpu=" << h_gpu[i] << std::endl;
            pass = false;
            break;
        }
    }

    std::cout << (pass ? "\nPASS!" : "\nFAIL!") << std::endl;
    HIP_CHECK(hipFree(d_input));
    HIP_CHECK(hipFree(d_kernel));
    HIP_CHECK(hipFree(d_output));
    return pass ? 0 : 1;
}
