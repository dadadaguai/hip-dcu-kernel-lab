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

{cpu_decl}
{gpu_decl}

int main() {
    std::cout << "=== Lesson 042: Variance ===\n\n";
    const int N = 1 << 20;
    std::vector<float> h_x(N);
    for (int i = 0; i < N; i++) h_x[i] = (float)(rand() % 2000 - 1000) / 100.0f;

    float cpu_result = variance_cpu(h_x.data(), N);

    float *d_x, *d_result;
    HIP_CHECK(hipMalloc(&d_x, N * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_result, sizeof(float)));
    HIP_CHECK(hipMemcpy(d_x, h_x.data(), N * sizeof(float), hipMemcpyHostToDevice));

    variance_gpu(d_x, d_result, N);
    HIP_CHECK(hipDeviceSynchronize());

    float gpu_result;
    HIP_CHECK(hipMemcpy(&gpu_result, d_result, sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(d_x)); HIP_CHECK(hipFree(d_result));

    float diff = std::abs(cpu_result - gpu_result);
    bool pass = diff < 0.1f;
    std::cout << "CPU result: " << cpu_result << "\n";
    std::cout << "GPU result: " << gpu_result << "\n";
    std::cout << "Diff: " << diff << "\n";
    std::cout << "\n=== " << (pass ? "PASS" : "FAIL") << " ===" << std::endl;
    return pass ? 0 : 1;
}
