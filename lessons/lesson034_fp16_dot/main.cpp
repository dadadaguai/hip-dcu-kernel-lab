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

half fp16_dot_cpu(const half* A, const half* B, int n);
void fp16_dot_gpu(const half* d_A, const half* d_B, half* d_result, int n);

int main() {
    std::cout << "==============================" << std::endl;
    std::cout << "Lesson 034 : FP16 Dot Product" << std::endl;
    std::cout << "==============================" << std::endl;

    const int N = 1024;
    std::vector<half> h_A(N), h_B(N);
    for (int i = 0; i < N; i++) {
        h_A[i] = __float2half((float)(rand() % 100) / 50.0f);
        h_B[i] = __float2half((float)(rand() % 100) / 50.0f);
    }

    half cpu_result = fp16_dot_cpu(h_A.data(), h_B.data(), N);

    half *d_A, *d_B, *d_result;
    HIP_CHECK(hipMalloc(&d_A, N * sizeof(half)));
    HIP_CHECK(hipMalloc(&d_B, N * sizeof(half)));
    HIP_CHECK(hipMalloc(&d_result, sizeof(half)));
    HIP_CHECK(hipMemcpy(d_A, h_A.data(), N * sizeof(half), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_B, h_B.data(), N * sizeof(half), hipMemcpyHostToDevice));

    fp16_dot_gpu(d_A, d_B, d_result, N);
    HIP_CHECK(hipDeviceSynchronize());

    half gpu_result;
    HIP_CHECK(hipMemcpy(&gpu_result, d_result, sizeof(half), hipMemcpyDeviceToHost));

    float diff = std::abs(__half2float(cpu_result) - __half2float(gpu_result));
    bool pass = diff < 1.0f;

    std::cout << "CPU result: " << __half2float(cpu_result) << std::endl;
    std::cout << "GPU result: " << __half2float(gpu_result) << std::endl;
    std::cout << (pass ? "\nPASS!" : "\nFAIL!") << std::endl;

    HIP_CHECK(hipFree(d_A));
    HIP_CHECK(hipFree(d_B));
    HIP_CHECK(hipFree(d_result));
    return pass ? 0 : 1;
}
