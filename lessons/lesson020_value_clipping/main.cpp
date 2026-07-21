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

void value_clipping_cpu(const float* input, float* output, float min_val, float max_val, int n);
void value_clipping_gpu(const float* d_input, float* d_output, float min_val, float max_val, int n);

int main() {
    std::cout << "==============================" << std::endl;
    std::cout << "Lesson 020 : Value Clipping" << std::endl;
    std::cout << "==============================" << std::endl;

    const int N = 1024;
    const float MIN_VAL = -1.0f, MAX_VAL = 1.0f;
    std::vector<float> h_input(N), h_cpu(N), h_gpu(N);

    for (int i = 0; i < N; i++) h_input[i] = (rand() % 400 - 200) / 100.0f;

    value_clipping_cpu(h_input.data(), h_cpu.data(), MIN_VAL, MAX_VAL, N);

    float *d_input, *d_output;
    HIP_CHECK(hipMalloc(&d_input, N * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_output, N * sizeof(float)));
    HIP_CHECK(hipMemcpy(d_input, h_input.data(), N * sizeof(float), hipMemcpyHostToDevice));

    value_clipping_gpu(d_input, d_output, MIN_VAL, MAX_VAL, N);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(h_gpu.data(), d_output, N * sizeof(float), hipMemcpyDeviceToHost));

    bool pass = true;
    for (int i = 0; i < N; i++) {
        if (std::abs(h_cpu[i] - h_gpu[i]) > 1e-5f) {
            std::cout << "Mismatch at index " << i << std::endl;
            pass = false;
            break;
        }
    }

    std::cout << (pass ? "\nPASS!" : "\nFAIL!") << std::endl;
    HIP_CHECK(hipFree(d_input));
    HIP_CHECK(hipFree(d_output));
    return pass ? 0 : 1;
}
