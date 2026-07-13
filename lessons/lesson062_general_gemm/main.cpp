#include <iostream>
#include <vector>
#include <cmath>
#include <cstdlib>
#include <hip/hip_runtime.h>

#define HIP_CHECK(call) do { \
    hipError_t err = call; \
    if (err != hipSuccess) { \
        fprintf(stderr, "[HIP ERROR] %s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(err)); \
        exit(EXIT_FAILURE); \
    } \
} while(0)


void general_gemm_cpu(const float* A, const float* B, float* C, int M, int N, int K);
void general_gemm_gpu(const float* d_A, const float* d_B, float* d_C, int M, int N, int K);

int main() {
    std::cout << "=== Lesson 062: General GEMM ===\n\n";
    const int M = 256, N = 256, K = 256;
    std::vector<float> h_A(M*K), h_B(K*N), h_C_cpu(M*N), h_C_gpu(M*N);
    for (int i = 0; i < M*K; i++) h_A[i] = (float)(rand()%1000)/100.0f;
    for (int i = 0; i < K*N; i++) h_B[i] = (float)(rand()%1000)/100.0f;

    general_gemm_cpu(h_A.data(), h_B.data(), h_C_cpu.data(), M, N, K);

    float *d_A, *d_B, *d_C;
    HIP_CHECK(hipMalloc(&d_A, M*K*sizeof(float)));
    HIP_CHECK(hipMalloc(&d_B, K*N*sizeof(float)));
    HIP_CHECK(hipMalloc(&d_C, M*N*sizeof(float)));
    HIP_CHECK(hipMemcpy(d_A, h_A.data(), M*K*sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_B, h_B.data(), K*N*sizeof(float), hipMemcpyHostToDevice));
    general_gemm_gpu(d_A, d_B, d_C, M, N, K);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(h_C_gpu.data(), d_C, M*N*sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(d_A)); HIP_CHECK(hipFree(d_B)); HIP_CHECK(hipFree(d_C));

    bool pass = true;
    for (int i = 0; i < M*N; i++) {
        if (std::abs(h_C_cpu[i] - h_C_gpu[i]) > 1e-2f) { pass = false; break; }
    }
    std::cout << "\n=== " << (pass ? "PASS" : "FAIL") << " ===" << std::endl;
    return pass ? 0 : 1;
}
