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

void spmm_cpu(const float* A, const float* B, float* C, int M, int N, int K);
void spmm_gpu(const float* d_A, const float* d_B, float* d_C, int M, int N, int K);

int main() {
    std::cout << "==============================" << std::endl;
    std::cout << "Lesson 037 : Sparse×Dense MatMul" << std::endl;
    std::cout << "==============================" << std::endl;

    const int M = 32, N = 64, K = 16;
    std::vector<float> h_A(M * N), h_B(N * K), h_C_cpu(M * K), h_C_gpu(M * K);

    // A 约70%稀疏
    for (int i = 0; i < M * N; i++) h_A[i] = (rand() % 10 < 3) ? (float)(rand() % 20 - 10) : 0.0f;
    for (int i = 0; i < N * K; i++) h_B[i] = (float)(rand() % 20 - 10) / 2.0f;

    spmm_cpu(h_A.data(), h_B.data(), h_C_cpu.data(), M, N, K);

    float *d_A, *d_B, *d_C;
    HIP_CHECK(hipMalloc(&d_A, M * N * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_B, N * K * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_C, M * K * sizeof(float)));
    HIP_CHECK(hipMemcpy(d_A, h_A.data(), M * N * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_B, h_B.data(), N * K * sizeof(float), hipMemcpyHostToDevice));

    spmm_gpu(d_A, d_B, d_C, M, N, K);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(h_C_gpu.data(), d_C, M * K * sizeof(float), hipMemcpyDeviceToHost));

    bool pass = true;
    for (int i = 0; i < M * K; i++) {
        if (std::abs(h_C_cpu[i] - h_C_gpu[i]) > 1e-3f) {
            std::cout << "Mismatch at index " << i << ": cpu=" << h_C_cpu[i] << " gpu=" << h_C_gpu[i] << std::endl;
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
