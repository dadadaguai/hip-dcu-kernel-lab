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

void reverse_array_cpu(float* input, int n);
void reverse_array_gpu(float* d_input, int n);

int main() {
    std::cout << "==============================" << std::endl;
    std::cout << "Lesson 006 : Reverse Array" << std::endl;
    std::cout << "==============================" << std::endl;

    const int N = 1024;
    std::vector<float> h_orig(N), h_cpu(N), h_gpu(N);

    for (int i = 0; i < N; i++) h_orig[i] = static_cast<float>(i);
    h_cpu = h_orig;
    h_gpu = h_orig;

    reverse_array_cpu(h_cpu.data(), N);

    float* d_input;
    HIP_CHECK(hipMalloc(&d_input, N * sizeof(float)));
    HIP_CHECK(hipMemcpy(d_input, h_gpu.data(), N * sizeof(float), hipMemcpyHostToDevice));

    reverse_array_gpu(d_input, N);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(h_gpu.data(), d_input, N * sizeof(float), hipMemcpyDeviceToHost));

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
    return pass ? 0 : 1;
}
