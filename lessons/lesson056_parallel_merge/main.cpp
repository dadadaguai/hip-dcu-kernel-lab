#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>

#define HIP_CHECK(call) do { \
    hipError_t err = call; \
    if (err != hipSuccess) { \
        printf("HIP Error at %s:%d - %s\n", __FILE__, __LINE__, hipGetErrorString(err)); \
        exit(1); \
    } \
} while(0)

void parallel_merge_gpu(const float* d_A, const float* d_B, float* d_C, int M, int N);
void parallel_merge_cpu(const float* A, const float* B, float* C, int M, int N);

int main() {
    const int M = 1000, N = 1000;

    std::vector<float> h_A(M), h_B(N);
    std::vector<float> h_C_gpu(M + N, 0.0f), h_C_cpu(M + N, 0.0f);

    srand(42);
    for (auto& v : h_A) v = (float)rand() / RAND_MAX * 1000.0f;
    for (auto& v : h_B) v = (float)rand() / RAND_MAX * 1000.0f;
    std::sort(h_A.begin(), h_A.end());
    std::sort(h_B.begin(), h_B.end());

    parallel_merge_cpu(h_A.data(), h_B.data(), h_C_cpu.data(), M, N);

    float *d_A, *d_B, *d_C;
    HIP_CHECK(hipMalloc(&d_A, M * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_B, N * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_C, (M + N) * sizeof(float)));

    HIP_CHECK(hipMemcpy(d_A, h_A.data(), M * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_B, h_B.data(), N * sizeof(float), hipMemcpyHostToDevice));

    parallel_merge_gpu(d_A, d_B, d_C, M, N);
    HIP_CHECK(hipDeviceSynchronize());

    HIP_CHECK(hipMemcpy(h_C_gpu.data(), d_C, (M + N) * sizeof(float), hipMemcpyDeviceToHost));

    float max_err = 0.0f;
    for (int i = 0; i < M + N; i++)
        max_err = fmaxf(max_err, fabsf(h_C_gpu[i] - h_C_cpu[i]));

    printf("Max error: %e\n", max_err);
    printf(max_err < 1e-6f ? "PASS\n" : "FAIL\n");

    HIP_CHECK(hipFree(d_A));
    HIP_CHECK(hipFree(d_B));
    HIP_CHECK(hipFree(d_C));
    return 0;
}
