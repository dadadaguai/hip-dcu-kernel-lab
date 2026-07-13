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


void gemv_cpu(const float* A, const float* x, float* y, int M, int N);
void gemv_gpu(const float* d_A, const float* d_x, float* d_y, int M, int N);

int main() {
    std::cout << "=== Lesson 060: GEMV ===\n\n";
    const int M = 512, N = 512;
    std::vector<float> h_A(M*N), h_x(N), h_y_cpu(M), h_y_gpu(M);
    for (int i = 0; i < M*N; i++) h_A[i] = (float)(rand()%1000)/100.0f;
    for (int i = 0; i < N; i++) h_x[i] = (float)(rand()%1000)/100.0f;

    gemv_cpu(h_A.data(), h_x.data(), h_y_cpu.data(), M, N);

    float *d_A, *d_x, *d_y;
    HIP_CHECK(hipMalloc(&d_A, M*N*sizeof(float)));
    HIP_CHECK(hipMalloc(&d_x, N*sizeof(float)));
    HIP_CHECK(hipMalloc(&d_y, M*sizeof(float)));
    HIP_CHECK(hipMemcpy(d_A, h_A.data(), M*N*sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_x, h_x.data(), N*sizeof(float), hipMemcpyHostToDevice));
    gemv_gpu(d_A, d_x, d_y, M, N);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(h_y_gpu.data(), d_y, M*sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(d_A)); HIP_CHECK(hipFree(d_x)); HIP_CHECK(hipFree(d_y));

    bool pass = true;
    for (int i = 0; i < M; i++) {
        if (std::abs(h_y_cpu[i] - h_y_gpu[i]) > 1e-2f) { pass = false; break; }
    }
    std::cout << "\n=== " << (pass ? "PASS" : "FAIL") << " ===" << std::endl;
    return pass ? 0 : 1;
}
