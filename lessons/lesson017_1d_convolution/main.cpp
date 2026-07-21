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

void conv1d_cpu(const float* input, const float* kernel, float* output, int N, int K);
void conv1d_gpu(const float* d_input, const float* d_kernel, float* d_output, int N, int K);

int main() {
    std::cout << "==============================" << std::endl;
    std::cout << "Lesson 017 : 1D Convolution" << std::endl;
    std::cout << "==============================" << std::endl;

    const int N = 1024, K = 5;
    std::vector<float> h_input(N), h_kernel(K), h_cpu(N), h_gpu(N);

    for (int i = 0; i < N; i++) h_input[i] = static_cast<float>(rand() % 100) / 10.0f;
    for (int i = 0; i < K; i++) h_kernel[i] = static_cast<float>(rand() % 10) / 5.0f;

    conv1d_cpu(h_input.data(), h_kernel.data(), h_cpu.data(), N, K);

    float *d_input, *d_kernel, *d_output;
    HIP_CHECK(hipMalloc(&d_input, N * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_kernel, K * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_output, N * sizeof(float)));

    HIP_CHECK(hipMemcpy(d_input, h_input.data(), N * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_kernel, h_kernel.data(), K * sizeof(float), hipMemcpyHostToDevice));

    conv1d_gpu(d_input, d_kernel, d_output, N, K);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(h_gpu.data(), d_output, N * sizeof(float), hipMemcpyDeviceToHost));

    bool pass = true;
    for (int i = 0; i < N; i++) {
        if (std::abs(h_cpu[i] - h_gpu[i]) > 1e-4f) {
            std::cout << "Mismatch at index " << i << std::endl;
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
