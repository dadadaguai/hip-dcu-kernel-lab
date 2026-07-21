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

float monte_carlo_cpu(const float* y_samples, int n, float a, float b);
void monte_carlo_gpu(const float* d_y_samples, float* d_result, int n, float a, float b);

int main() {
    std::cout << "==============================" << std::endl;
    std::cout << "Lesson 029 : Monte Carlo Integration" << std::endl;
    std::cout << "==============================" << std::endl;

    const int N = 4096;
    const float A = 0.0f, B = 2.0f;
    std::vector<float> h_y(N);

    for (int i = 0; i < N; i++) {
        float x = A + (B - A) * (float)rand() / RAND_MAX;
        h_y[i] = x * x;  // f(x) = x^2
    }

    float cpu_result = monte_carlo_cpu(h_y.data(), N, A, B);

    float *d_y, *d_result;
    HIP_CHECK(hipMalloc(&d_y, N * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_result, sizeof(float)));
    HIP_CHECK(hipMemcpy(d_y, h_y.data(), N * sizeof(float), hipMemcpyHostToDevice));

    monte_carlo_gpu(d_y, d_result, N, A, B);
    HIP_CHECK(hipDeviceSynchronize());

    float gpu_result;
    HIP_CHECK(hipMemcpy(&gpu_result, d_result, sizeof(float), hipMemcpyDeviceToHost));

    float rel_err = std::abs(cpu_result - gpu_result) / (std::abs(cpu_result) + 1e-8f);
    bool pass = rel_err < 1e-2f;

    std::cout << "CPU result: " << cpu_result << std::endl;
    std::cout << "GPU result: " << gpu_result << std::endl;
    std::cout << (pass ? "\nPASS!" : "\nFAIL!") << std::endl;

    HIP_CHECK(hipFree(d_y));
    HIP_CHECK(hipFree(d_result));
    return pass ? 0 : 1;
}
