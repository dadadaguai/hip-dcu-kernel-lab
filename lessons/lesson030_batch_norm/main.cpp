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

void batchnorm_cpu(const float* input, float* output, const float* gamma, const float* beta, int N, int C, float eps);
void batchnorm_gpu(const float* d_input, float* d_output, const float* d_gamma, const float* d_beta, int N, int C, float eps);

int main() {
    std::cout << "==============================" << std::endl;
    std::cout << "Lesson 030 : Batch Normalization" << std::endl;
    std::cout << "==============================" << std::endl;

    const int N = 128, C = 16;
    const float eps = 1e-5f;
    std::vector<float> h_input(N * C), h_gamma(C), h_beta(C);
    std::vector<float> h_cpu(N * C), h_gpu(N * C);

    for (int i = 0; i < N * C; i++) h_input[i] = (rand() % 200 - 100) / 10.0f;
    for (int i = 0; i < C; i++) { h_gamma[i] = 1.0f; h_beta[i] = 0.0f; }

    batchnorm_cpu(h_input.data(), h_cpu.data(), h_gamma.data(), h_beta.data(), N, C, eps);

    float *d_input, *d_output, *d_gamma, *d_beta;
    HIP_CHECK(hipMalloc(&d_input, N * C * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_output, N * C * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_gamma, C * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_beta, C * sizeof(float)));
    HIP_CHECK(hipMemcpy(d_input, h_input.data(), N * C * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_gamma, h_gamma.data(), C * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_beta, h_beta.data(), C * sizeof(float), hipMemcpyHostToDevice));

    batchnorm_gpu(d_input, d_output, d_gamma, d_beta, N, C, eps);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(h_gpu.data(), d_output, N * C * sizeof(float), hipMemcpyDeviceToHost));

    bool pass = true;
    for (int i = 0; i < N * C; i++) {
        if (std::abs(h_cpu[i] - h_gpu[i]) > 1e-4f) {
            std::cout << "Mismatch at index " << i << ": cpu=" << h_cpu[i] << " gpu=" << h_gpu[i] << std::endl;
            pass = false;
            break;
        }
    }

    std::cout << (pass ? "\nPASS!" : "\nFAIL!") << std::endl;
    HIP_CHECK(hipFree(d_input));
    HIP_CHECK(hipFree(d_output));
    HIP_CHECK(hipFree(d_gamma));
    HIP_CHECK(hipFree(d_beta));
    return pass ? 0 : 1;
}
