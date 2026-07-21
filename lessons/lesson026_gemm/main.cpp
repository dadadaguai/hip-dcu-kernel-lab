#include <iostream>
#include <vector>
#include <cmath>
#include <cstdlib>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#define HIP_CHECK(call) \
do { \
    hipError_t err = (call); \
    if (err != hipSuccess) { \
        std::cerr << "HIP Error: " << hipGetErrorString(err) \
                  << " (" << __FILE__ << ":" << __LINE__ << ")" << std::endl; \
        exit(EXIT_FAILURE); \
    } \
} while (0)

void gemm_cpu(const half* A, const half* B, half* C, int M, int N, int K, float alpha, float beta);
void gemm_gpu(const half* d_A, const half* d_B, half* d_C, int M, int N, int K, float alpha, float beta);

int main() {
    std::cout << "==============================" << std::endl;
    std::cout << "Lesson 026 : GEMM" << std::endl;
    std::cout << "==============================" << std::endl;

    const int M = 64, N = 64, K = 64;
    const float alpha = 1.0f, beta = 0.0f;

    std::vector<half> h_A(M * K), h_B(K * N), h_C_cpu(M * N), h_C_gpu(M * N);

    for (int i = 0; i < M * K; i++) h_A[i] = __float2half((float)(rand() % 100) / 50.0f - 1.0f);
    for (int i = 0; i < K * N; i++) h_B[i] = __float2half((float)(rand() % 100) / 50.0f - 1.0f);
    for (int i = 0; i < M * N; i++) { h_C_cpu[i] = __float2half(0.0f); h_C_gpu[i] = __float2half(0.0f); }

    gemm_cpu(h_A.data(), h_B.data(), h_C_cpu.data(), M, N, K, alpha, beta);

    half *d_A, *d_B, *d_C;
    HIP_CHECK(hipMalloc(&d_A, M * K * sizeof(half)));
    HIP_CHECK(hipMalloc(&d_B, K * N * sizeof(half)));
    HIP_CHECK(hipMalloc(&d_C, M * N * sizeof(half)));
    HIP_CHECK(hipMemcpy(d_A, h_A.data(), M * K * sizeof(half), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_B, h_B.data(), K * N * sizeof(half), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_C, h_C_gpu.data(), M * N * sizeof(half), hipMemcpyHostToDevice));

    gemm_gpu(d_A, d_B, d_C, M, N, K, alpha, beta);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(h_C_gpu.data(), d_C, M * N * sizeof(half), hipMemcpyDeviceToHost));

    bool pass = true;
    for (int i = 0; i < M * N; i++) {
        float diff = std::abs(__half2float(h_C_cpu[i]) - __half2float(h_C_gpu[i]));
        if (diff > 0.1f) {
            std::cout << "Mismatch at index " << i << ": cpu=" << __half2float(h_C_cpu[i])
                      << " gpu=" << __half2float(h_C_gpu[i]) << std::endl;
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
