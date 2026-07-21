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

void batched_matmul_gpu(const float* d_A, const float* d_B, float* d_C,
                        int batch, int M, int K, int N);
void batched_matmul_cpu(const float* A, const float* B, float* C,
                        int batch, int M, int K, int N);

int main() {
    const int batch = 4, M = 32, K = 64, N = 32;

    std::vector<float> h_A(batch * M * K), h_B(batch * K * N);
    std::vector<float> h_C_gpu(batch * M * N, 0.0f), h_C_cpu(batch * M * N, 0.0f);

    srand(42);
    for (auto& v : h_A) v = ((float)rand() / RAND_MAX - 0.5f) * 2.0f;
    for (auto& v : h_B) v = ((float)rand() / RAND_MAX - 0.5f) * 2.0f;

    batched_matmul_cpu(h_A.data(), h_B.data(), h_C_cpu.data(), batch, M, K, N);

    float *d_A, *d_B, *d_C;
    HIP_CHECK(hipMalloc(&d_A, batch * M * K * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_B, batch * K * N * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_C, batch * M * N * sizeof(float)));

    HIP_CHECK(hipMemcpy(d_A, h_A.data(), batch * M * K * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_B, h_B.data(), batch * K * N * sizeof(float), hipMemcpyHostToDevice));

    batched_matmul_gpu(d_A, d_B, d_C, batch, M, K, N);
    HIP_CHECK(hipDeviceSynchronize());

    HIP_CHECK(hipMemcpy(h_C_gpu.data(), d_C, batch * M * N * sizeof(float), hipMemcpyDeviceToHost));

    float max_err = 0.0f;
    for (int i = 0; i < batch * M * N; i++)
        max_err = fmaxf(max_err, fabsf(h_C_gpu[i] - h_C_cpu[i]));

    printf("Max error: %e\n", max_err);
    printf(max_err < 1e-3f ? "PASS\n" : "FAIL\n");

    HIP_CHECK(hipFree(d_A));
    HIP_CHECK(hipFree(d_B));
    HIP_CHECK(hipFree(d_C));
    return 0;
}
