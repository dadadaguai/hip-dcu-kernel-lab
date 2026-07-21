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

float reduction_cpu(const float* input, int n);
void reduction_gpu(const float* d_input, float* d_output, int n);

int main() {
    std::cout << "==============================" << std::endl;
    std::cout << "Lesson 023 : Reduction (Sum)" << std::endl;
    std::cout << "==============================" << std::endl;

    const int N = 4096;
    std::vector<float> h_input(N);

    for (int i = 0; i < N; i++) h_input[i] = (rand() % 2001 - 1000) / 100.0f;

    float cpu_sum = reduction_cpu(h_input.data(), N);

    float *d_input, *d_output;
    HIP_CHECK(hipMalloc(&d_input, N * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_output, sizeof(float)));
    HIP_CHECK(hipMemcpy(d_input, h_input.data(), N * sizeof(float), hipMemcpyHostToDevice));

    reduction_gpu(d_input, d_output, N);
    HIP_CHECK(hipDeviceSynchronize());

    float gpu_sum;
    HIP_CHECK(hipMemcpy(&gpu_sum, d_output, sizeof(float), hipMemcpyDeviceToHost));

    float rel_err = std::abs(cpu_sum - gpu_sum) / (std::abs(cpu_sum) + 1e-8f);
    bool pass = rel_err < 1e-4f;

    std::cout << "CPU sum: " << cpu_sum << std::endl;
    std::cout << "GPU sum: " << gpu_sum << std::endl;
    std::cout << (pass ? "\nPASS!" : "\nFAIL!") << std::endl;

    HIP_CHECK(hipFree(d_input));
    HIP_CHECK(hipFree(d_output));
    return pass ? 0 : 1;
}
