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

void matrix_copy_cpu(const float* A, float* B, int M, int N);
void matrix_copy_gpu(const float* d_A, float* d_B, int M, int N);

int main() {
    std::cout << "==============================" << std::endl;
    std::cout << "Lesson 013 : Matrix Copy" << std::endl;
    std::cout << "==============================" << std::endl;

    const int M = 128, N = 128;
    const int total = M * N;
    std::vector<float> h_A(total), h_cpu(total), h_gpu(total);

    for (int i = 0; i < total; i++) h_A[i] = static_cast<float>(rand() % 1000) / 100.0f;

    matrix_copy_cpu(h_A.data(), h_cpu.data(), M, N);

    float *d_A, *d_B;
    HIP_CHECK(hipMalloc(&d_A, total * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_B, total * sizeof(float)));
    HIP_CHECK(hipMemcpy(d_A, h_A.data(), total * sizeof(float), hipMemcpyHostToDevice));

    matrix_copy_gpu(d_A, d_B, M, N);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(h_gpu.data(), d_B, total * sizeof(float), hipMemcpyDeviceToHost));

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
    return pass ? 0 : 1;
}
