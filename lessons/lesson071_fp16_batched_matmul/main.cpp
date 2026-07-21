#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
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

void fp16_batched_matmul_gpu(const half* d_A, const half* d_B, half* d_C,
                             int batch, int M, int K, int N);
void fp16_batched_matmul_cpu(const half* A, const half* B, half* C,
                             int batch, int M, int K, int N);

int main() {
    const int batch = 2, M = 16, K = 32, N = 16;

    std::vector<half> h_A(batch * M * K), h_B(batch * K * N);
    std::vector<half> h_C_gpu(batch * M * N), h_C_cpu(batch * M * N);

    srand(42);
    for (auto& v : h_A) v = __float2half(((float)rand() / RAND_MAX - 0.5f) * 2.0f);
    for (auto& v : h_B) v = __float2half(((float)rand() / RAND_MAX - 0.5f) * 2.0f);

    fp16_batched_matmul_cpu(h_A.data(), h_B.data(), h_C_cpu.data(), batch, M, K, N);

    half *d_A, *d_B, *d_C;
    HIP_CHECK(hipMalloc(&d_A, batch * M * K * sizeof(half)));
    HIP_CHECK(hipMalloc(&d_B, batch * K * N * sizeof(half)));
    HIP_CHECK(hipMalloc(&d_C, batch * M * N * sizeof(half)));

    HIP_CHECK(hipMemcpy(d_A, h_A.data(), batch * M * K * sizeof(half), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_B, h_B.data(), batch * K * N * sizeof(half), hipMemcpyHostToDevice));

    fp16_batched_matmul_gpu(d_A, d_B, d_C, batch, M, K, N);
    HIP_CHECK(hipDeviceSynchronize());

    HIP_CHECK(hipMemcpy(h_C_gpu.data(), d_C, batch * M * N * sizeof(half), hipMemcpyDeviceToHost));

    float max_err = 0.0f;
    for (int i = 0; i < batch * M * N; i++) {
        float gpu_val = __half2float(h_C_gpu[i]);
        float cpu_val = __half2float(h_C_cpu[i]);
        max_err = fmaxf(max_err, fabsf(gpu_val - cpu_val));
    }

    printf("Max error: %e\n", max_err);
    printf(max_err < 0.1f ? "PASS\n" : "FAIL\n");

    HIP_CHECK(hipFree(d_A));
    HIP_CHECK(hipFree(d_B));
    HIP_CHECK(hipFree(d_C));
    return 0;
}
