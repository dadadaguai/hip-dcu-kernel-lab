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


int argmax_cpu(const float* x, int n);
void argmax_gpu(const float* d_x, int* d_result, int n);

int main() {
    std::cout << "=== Lesson 044: ArgMax ===\n\n";
    const int N = 1 << 20;
    std::vector<float> h_x(N);
    for (int i = 0; i < N; i++) h_x[i] = (float)(rand() % 2000 - 1000) / 100.0f;

    int cpu_result = argmax_cpu(h_x.data(), N);

    float *d_x; int *d_result;
    HIP_CHECK(hipMalloc(&d_x, N * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_result, sizeof(int)));
    HIP_CHECK(hipMemcpy(d_x, h_x.data(), N * sizeof(float), hipMemcpyHostToDevice));

    argmax_gpu(d_x, d_result, N);
    HIP_CHECK(hipDeviceSynchronize());

    int gpu_result;
    HIP_CHECK(hipMemcpy(&gpu_result, d_result, sizeof(int), hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(d_x)); HIP_CHECK(hipFree(d_result));

    bool pass = (cpu_result == gpu_result);
    std::cout << "CPU argmax: " << cpu_result << " (val=" << h_x[cpu_result] << ")\n";
    std::cout << "GPU argmax: " << gpu_result << " (val=" << h_x[gpu_result] << ")\n";
    std::cout << "\n=== " << (pass ? "PASS" : "FAIL") << " ===" << std::endl;
    return pass ? 0 : 1;
}
