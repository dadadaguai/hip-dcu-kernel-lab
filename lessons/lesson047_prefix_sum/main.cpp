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


void prefix_sum_cpu(const float* x, float* y, int n);
void prefix_sum_gpu(const float* d_x, float* d_y, int n);

int main() {
    std::cout << "=== Lesson 047: Prefix Sum ===\n\n";
    const int N = 1 << 16; // smaller for prefix sum
    std::vector<float> h_x(N), h_y_cpu(N), h_y_gpu(N);
    for (int i = 0; i < N; i++) h_x[i] = (float)(rand() % 100) / 10.0f;

    prefix_sum_cpu(h_x.data(), h_y_cpu.data(), N);

    float *d_x, *d_y;
    HIP_CHECK(hipMalloc(&d_x, N * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_y, N * sizeof(float)));
    HIP_CHECK(hipMemcpy(d_x, h_x.data(), N * sizeof(float), hipMemcpyHostToDevice));
    prefix_sum_gpu(d_x, d_y, N);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(h_y_gpu.data(), d_y, N * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(d_x)); HIP_CHECK(hipFree(d_y));

    bool pass = true;
    for (int i = 0; i < N; i++) {
        if (std::abs(h_y_cpu[i] - h_y_gpu[i]) > 1e-2f) { pass = false; break; }
    }
    std::cout << "\n=== " << (pass ? "PASS" : "FAIL") << " ===" << std::endl;
    return pass ? 0 : 1;
}
