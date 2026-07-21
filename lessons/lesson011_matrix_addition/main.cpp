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

void matrix_add_cpu(const float* A, const float* B, float* C, int M, int N);
void matrix_add_gpu(const float* d_A, const float* d_B, float* d_C, int M, int N);

int main() {
    std::cout << "==============================" << std::endl;
    std::cout << "Lesson 011 : Matrix Addition" << std::endl;
    std::cout << "==============================" << std::endl;

    const int M = 128, N = 128;
    const int total = M * N;
    std::vector<float> h_A(total), h_B(total), h_cpu(total), h_gpu(total);

    for (int i = 0; i < total; i++) {
        h_A[i] = static_cast<float>(rand() % 1000) / 100.0f;
        h_B[i] = static_cast<float>(rand() % 1000) / 100.0f;
    }

    matrix_add_cpu(h_A.data(), h_B.data(), h_cpu.data(), M, N);

    float *d_A, *d_B, *d_C;
    HIP_CHECK(hipMalloc(&d_A, total * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_B, total * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_C, total * sizeof(float)));

    HIP_CHECK(hipMemcpy(d_A, h_A.data(), total * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_B, h_B.data(), total * sizeof(float), hipMemcpyHostToDevice));

    matrix_add_gpu(d_A, d_B, d_C, M, N);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(h_gpu.data(), d_C, total * sizeof(float), hipMemcpyDeviceToHost));

    bool pass = true;
    for (int i = 0; i < total; i++) {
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
