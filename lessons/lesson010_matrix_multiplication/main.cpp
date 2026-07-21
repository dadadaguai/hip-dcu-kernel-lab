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

void matrix_mul_cpu(const float* A, const float* B, float* C, int M, int N, int K);
void matrix_mul_gpu(const float* d_A, const float* d_B, float* d_C, int M, int N, int K);

int main() {
    std::cout << "==============================" << std::endl;
    std::cout << "Lesson 010 : Matrix Multiplication" << std::endl;
    std::cout << "==============================" << std::endl;

    const int M = 64, N = 64, K = 64;
    std::vector<float> h_A(M*K), h_B(K*N), h_cpu(M*N), h_gpu(M*N);

    for (int i = 0; i < M*K; i++) h_A[i] = static_cast<float>(rand() % 100) / 10.0f;
    for (int i = 0; i < K*N; i++) h_B[i] = static_cast<float>(rand() % 100) / 10.0f;

    matrix_mul_cpu(h_A.data(), h_B.data(), h_cpu.data(), M, N, K);

    float *d_A, *d_B, *d_C;
    HIP_CHECK(hipMalloc(&d_A, M*K * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_B, K*N * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_C, M*N * sizeof(float)));

    HIP_CHECK(hipMemcpy(d_A, h_A.data(), M*K * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_B, h_B.data(), K*N * sizeof(float), hipMemcpyHostToDevice));

    matrix_mul_gpu(d_A, d_B, d_C, M, N, K);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(h_gpu.data(), d_C, M*N * sizeof(float), hipMemcpyDeviceToHost));

    bool pass = true;
    for (int i = 0; i < M*N; i++) {
        if (std::abs(h_cpu[i] - h_gpu[i]) > 1e-3f) {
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
