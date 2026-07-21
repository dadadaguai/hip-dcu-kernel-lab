#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>

#define HIP_CHECK(call) do { \
    hipError_t err = call; \
    if (err != hipSuccess) { \
        printf("HIP Error at %s:%d - %s\n", __FILE__, __LINE__, hipGetErrorString(err)); \
        exit(1); \
    } \
} while(0)

void dot_product_gpu(const float* d_A, const float* d_B, float* d_result, int N);
float dot_product_cpu(const float* A, const float* B, int N);

int main() {
    const int N = 100000;

    std::vector<float> h_A(N), h_B(N);
    srand(42);
    for (int i = 0; i < N; i++) {
        h_A[i] = (float)rand() / RAND_MAX;
        h_B[i] = (float)rand() / RAND_MAX;
    }

    float cpu_result = dot_product_cpu(h_A.data(), h_B.data(), N);

    float *d_A, *d_B, *d_result;
    HIP_CHECK(hipMalloc(&d_A, N * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_B, N * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_result, sizeof(float)));

    HIP_CHECK(hipMemcpy(d_A, h_A.data(), N * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_B, h_B.data(), N * sizeof(float), hipMemcpyHostToDevice));

    dot_product_gpu(d_A, d_B, d_result, N);
    HIP_CHECK(hipDeviceSynchronize());

    float gpu_result;
    HIP_CHECK(hipMemcpy(&gpu_result, d_result, sizeof(float), hipMemcpyDeviceToHost));

    float err = fabsf(gpu_result - cpu_result) / (fabsf(cpu_result) + 1e-8f);
    printf("CPU result: %f\n", cpu_result);
    printf("GPU result: %f\n", gpu_result);
    printf("Relative error: %e\n", err);
    printf(err < 1e-4f ? "PASS\n" : "FAIL\n");

    HIP_CHECK(hipFree(d_A));
    HIP_CHECK(hipFree(d_B));
    HIP_CHECK(hipFree(d_result));
    return 0;
}
