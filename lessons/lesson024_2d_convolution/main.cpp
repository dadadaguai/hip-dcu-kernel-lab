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

void conv2d_cpu(const float* input, const float* kernel, float* output,
                int input_rows, int input_cols,
                int kernel_rows, int kernel_cols,
                int output_rows, int output_cols);
void conv2d_gpu(const float* d_input, const float* d_kernel, float* d_output,
                int input_rows, int input_cols,
                int kernel_rows, int kernel_cols,
                int output_rows, int output_cols);

int main() {
    std::cout << "==============================" << std::endl;
    std::cout << "Lesson 024 : 2D Convolution" << std::endl;
    std::cout << "==============================" << std::endl;

    const int IR = 64, IC = 64, KR = 3, KC = 3;
    const int OR = IR - KR + 1, OC = IC - KC + 1;

    std::vector<float> h_input(IR * IC), h_kernel(KR * KC);
    std::vector<float> h_cpu(OR * OC), h_gpu(OR * OC);

    for (int i = 0; i < IR * IC; i++) h_input[i] = (float)(rand() % 100) / 10.0f;
    for (int i = 0; i < KR * KC; i++) h_kernel[i] = (float)(rand() % 10) / 5.0f;

    conv2d_cpu(h_input.data(), h_kernel.data(), h_cpu.data(), IR, IC, KR, KC, OR, OC);

    float *d_input, *d_kernel, *d_output;
    HIP_CHECK(hipMalloc(&d_input, IR * IC * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_kernel, KR * KC * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_output, OR * OC * sizeof(float)));
    HIP_CHECK(hipMemcpy(d_input, h_input.data(), IR * IC * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_kernel, h_kernel.data(), KR * KC * sizeof(float), hipMemcpyHostToDevice));

    conv2d_gpu(d_input, d_kernel, d_output, IR, IC, KR, KC, OR, OC);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(h_gpu.data(), d_output, OR * OC * sizeof(float), hipMemcpyDeviceToHost));

    bool pass = true;
    for (int i = 0; i < OR * OC; i++) {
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
