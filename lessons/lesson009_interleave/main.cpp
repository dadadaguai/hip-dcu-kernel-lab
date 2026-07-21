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

void interleave_cpu(const float* A, const float* B, float* C, int n);
void interleave_gpu(const float* d_A, const float* d_B, float* d_C, int n);

int main() {
    std::cout << "==============================" << std::endl;
    std::cout << "Lesson 009 : Interleave Arrays" << std::endl;
    std::cout << "==============================" << std::endl;

    const int N = 512;
    std::vector<float> h_A(N), h_B(N), h_cpu(2*N), h_gpu(2*N);

    for (int i = 0; i < N; i++) {
        h_A[i] = static_cast<float>(i);
        h_B[i] = static_cast<float>(i + N);
    }

    interleave_cpu(h_A.data(), h_B.data(), h_cpu.data(), N);

    float *d_A, *d_B, *d_C;
    HIP_CHECK(hipMalloc(&d_A, N * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_B, N * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_C, 2 * N * sizeof(float)));

    HIP_CHECK(hipMemcpy(d_A, h_A.data(), N * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_B, h_B.data(), N * sizeof(float), hipMemcpyHostToDevice));

    interleave_gpu(d_A, d_B, d_C, N);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(h_gpu.data(), d_C, 2 * N * sizeof(float), hipMemcpyDeviceToHost));

    bool pass = true;
    for (int i = 0; i < 2 * N; i++) {
        if (std::abs(h_cpu[i] - h_gpu[i]) > 1e-5f) {
            std::cout << "Mismatch at index " << i << std::endl;
            pass = false;
            break;
        }
    }

    std::cout << (pass ? "\nPASS!" : "\nFAIL!") << std::endl;
    HIP_CHECK(hipFree(d_A));
    HIP_CHECK(hipFree(d_B));
    HIP_CHECK(hipFree(d_C));
    return pass ? 0 : 1;
}
