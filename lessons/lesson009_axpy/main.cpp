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


void axpy_cpu(const float* x, float* y, float alpha, int n);
void axpy_gpu(const float* d_x, float* d_y, float alpha, int n);

int main() {
    std::cout << "=== Lesson 009: AXPY (y = alpha*x + y) ===\n\n";
    const int N = 1 << 20;
    const float alpha = 2.5f;
    std::vector<float> h_x(N), h_y_cpu(N), h_y_gpu(N);
    for (int i = 0; i < N; i++) {
        h_x[i] = (float)(rand() % 1000) / 100.0f;
        h_y_cpu[i] = h_y_gpu[i] = (float)(rand() % 1000) / 100.0f;
    }

    axpy_cpu(h_x.data(), h_y_cpu.data(), alpha, N);

    float *d_x, *d_y;
    HIP_CHECK(hipMalloc(&d_x, N*sizeof(float)));
    HIP_CHECK(hipMalloc(&d_y, N*sizeof(float)));
    HIP_CHECK(hipMemcpy(d_x, h_x.data(), N*sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_y, h_y_gpu.data(), N*sizeof(float), hipMemcpyHostToDevice));
    axpy_gpu(d_x, d_y, alpha, N);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(h_y_gpu.data(), d_y, N*sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(d_x)); HIP_CHECK(hipFree(d_y));

    bool pass = true;
    for (int i = 0; i < N; i++) {
        if (std::abs(h_y_cpu[i] - h_y_gpu[i]) > 1e-4f) { pass = false; break; }
    }
    std::cout << "\n=== " << (pass ? "PASS" : "FAIL") << " ===" << std::endl;
    return pass ? 0 : 1;
}
