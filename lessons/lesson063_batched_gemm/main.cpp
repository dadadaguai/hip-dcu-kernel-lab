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


void batched_gemm_cpu(const float* A, const float* B, float* C, int batch, int M, int N, int K);
void batched_gemm_gpu(const float* d_A, const float* d_B, float* d_C, int batch, int M, int N, int K);

int main() {
    std::cout << "=== Lesson 063: Batched GEMM ===\n\n";
    const int BATCH = 8, M = 64, N = 64, K = 64;
    const int sizeA = BATCH*M*K, sizeB = BATCH*K*N, sizeC = BATCH*M*N;
    std::vector<float> h_A(sizeA), h_B(sizeB), h_C_cpu(sizeC), h_C_gpu(sizeC);
    for (int i = 0; i < sizeA; i++) h_A[i] = (float)(rand()%1000)/100.0f;
    for (int i = 0; i < sizeB; i++) h_B[i] = (float)(rand()%1000)/100.0f;

    batched_gemm_cpu(h_A.data(), h_B.data(), h_C_cpu.data(), BATCH, M, N, K);

    float *d_A, *d_B, *d_C;
    HIP_CHECK(hipMalloc(&d_A, sizeA*sizeof(float)));
    HIP_CHECK(hipMalloc(&d_B, sizeB*sizeof(float)));
    HIP_CHECK(hipMalloc(&d_C, sizeC*sizeof(float)));
    HIP_CHECK(hipMemcpy(d_A, h_A.data(), sizeA*sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_B, h_B.data(), sizeB*sizeof(float), hipMemcpyHostToDevice));
    batched_gemm_gpu(d_A, d_B, d_C, BATCH, M, N, K);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(h_C_gpu.data(), d_C, sizeC*sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(d_A)); HIP_CHECK(hipFree(d_B)); HIP_CHECK(hipFree(d_C));

    bool pass = true;
    for (int i = 0; i < sizeC; i++) {
        if (std::abs(h_C_cpu[i] - h_C_gpu[i]) > 1e-2f) { pass = false; break; }
    }
    std::cout << "\n=== " << (pass ? "PASS" : "FAIL") << " ===" << std::endl;
    return pass ? 0 : 1;
}
