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


float dot_cpu(const float* a, const float* b, int n);
void dot_gpu(const float* d_a, const float* d_b, float* d_result, int n);

int main() {
    std::cout << "=== Lesson 058: Dot Product ===\n\n";
    const int N = 1 << 20;
    std::vector<float> h_a(N), h_b(N);
    for (int i = 0; i < N; i++) { h_a[i] = (float)(rand()%1000)/100.0f; h_b[i] = (float)(rand()%1000)/100.0f; }

    float cpu_result = dot_cpu(h_a.data(), h_b.data(), N);

    float *d_a, *d_b, *d_r;
    HIP_CHECK(hipMalloc(&d_a, N*sizeof(float)));
    HIP_CHECK(hipMalloc(&d_b, N*sizeof(float)));
    HIP_CHECK(hipMalloc(&d_r, sizeof(float)));
    HIP_CHECK(hipMemcpy(d_a, h_a.data(), N*sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_b, h_b.data(), N*sizeof(float), hipMemcpyHostToDevice));
    dot_gpu(d_a, d_b, d_r, N);
    HIP_CHECK(hipDeviceSynchronize());
    float gpu_result;
    HIP_CHECK(hipMemcpy(&gpu_result, d_r, sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(d_a)); HIP_CHECK(hipFree(d_b)); HIP_CHECK(hipFree(d_r));

    float diff = std::abs(cpu_result - gpu_result);
    bool pass = diff < 1.0f;
    std::cout << "CPU: " << cpu_result << "  GPU: " << gpu_result << "  diff: " << diff << "\n";
    std::cout << "\n=== " << (pass ? "PASS" : "FAIL") << " ===" << std::endl;
    return pass ? 0 : 1;
}
