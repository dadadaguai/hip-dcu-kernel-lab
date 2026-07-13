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


void outer_product_cpu(const float* x, const float* y, float* dst, int m, int n);
void outer_product_gpu(const float* d_x, const float* d_y, float* d_dst, int m, int n);

int main() {
    std::cout << "=== Lesson 059: Outer Product ===\n\n";
    const int M = 1024, N = 1024, TOTAL = M * N;
    std::vector<float> h_x(M), h_y(N), h_dst_cpu(TOTAL), h_dst_gpu(TOTAL);
    for (int i = 0; i < M; i++) h_x[i] = (float)(rand()%1000)/100.0f;
    for (int i = 0; i < N; i++) h_y[i] = (float)(rand()%1000)/100.0f;

    outer_product_cpu(h_x.data(), h_y.data(), h_dst_cpu.data(), M, N);

    float *d_x, *d_y, *d_dst;
    HIP_CHECK(hipMalloc(&d_x, M*sizeof(float)));
    HIP_CHECK(hipMalloc(&d_y, N*sizeof(float)));
    HIP_CHECK(hipMalloc(&d_dst, TOTAL*sizeof(float)));
    HIP_CHECK(hipMemcpy(d_x, h_x.data(), M*sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_y, h_y.data(), N*sizeof(float), hipMemcpyHostToDevice));
    outer_product_gpu(d_x, d_y, d_dst, M, N);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(h_dst_gpu.data(), d_dst, TOTAL*sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(d_x)); HIP_CHECK(hipFree(d_y)); HIP_CHECK(hipFree(d_dst));

    bool pass = true;
    for (int i = 0; i < TOTAL; i++) {
        if (std::abs(h_dst_cpu[i] - h_dst_gpu[i]) > 1e-3f) { pass = false; break; }
    }
    std::cout << "\n=== " << (pass ? "PASS" : "FAIL") << " ===" << std::endl;
    return pass ? 0 : 1;
}
