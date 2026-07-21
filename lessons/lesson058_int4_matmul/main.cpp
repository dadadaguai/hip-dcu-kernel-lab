#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstdint>
#include <vector>

#define HIP_CHECK(call) do { \
    hipError_t err = call; \
    if (err != hipSuccess) { \
        printf("HIP Error at %s:%d - %s\n", __FILE__, __LINE__, hipGetErrorString(err)); \
        exit(1); \
    } \
} while(0)

void int4_matmul_gpu(const __half* d_x, const uint8_t* d_w_q, const __half* d_scales,
                     __half* d_y, int M, int N, int K, int group_size);
void int4_matmul_cpu(const __half* x, const uint8_t* w_q, const __half* scales,
                     __half* y, int M, int N, int K, int group_size);

int main() {
    const int M = 4, N = 8, K = 8, group_size = 4;

    std::vector<__half> h_x(M * K), h_scales(N * (K / group_size));
    std::vector<uint8_t> h_w_q(N * (K / 2));
    std::vector<__half> h_y_gpu(M * N), h_y_cpu(M * N);

    srand(42);
    for (auto& v : h_x) v = __float2half((float)rand() / RAND_MAX);
    for (auto& v : h_scales) v = __float2half(0.5f);
    for (auto& v : h_w_q) v = rand() % 256;

    int4_matmul_cpu(h_x.data(), h_w_q.data(), h_scales.data(), h_y_cpu.data(), M, N, K, group_size);

    __half *d_x, *d_scales, *d_y;
    uint8_t *d_w_q;
    HIP_CHECK(hipMalloc(&d_x, M * K * sizeof(__half)));
    HIP_CHECK(hipMalloc(&d_w_q, N * (K / 2) * sizeof(uint8_t)));
    HIP_CHECK(hipMalloc(&d_scales, N * (K / group_size) * sizeof(__half)));
    HIP_CHECK(hipMalloc(&d_y, M * N * sizeof(__half)));

    HIP_CHECK(hipMemcpy(d_x, h_x.data(), M * K * sizeof(__half), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_w_q, h_w_q.data(), N * (K / 2) * sizeof(uint8_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_scales, h_scales.data(), N * (K / group_size) * sizeof(__half), hipMemcpyHostToDevice));

    int4_matmul_gpu(d_x, d_w_q, d_scales, d_y, M, N, K, group_size);
    HIP_CHECK(hipDeviceSynchronize());

    HIP_CHECK(hipMemcpy(h_y_gpu.data(), d_y, M * N * sizeof(__half), hipMemcpyDeviceToHost));

    float max_err = 0.0f;
    for (int i = 0; i < M * N; i++)
        max_err = fmaxf(max_err, fabsf(__half2float(h_y_gpu[i]) - __half2float(h_y_cpu[i])));

    printf("Max error: %e\n", max_err);
    printf(max_err < 0.1f ? "PASS\n" : "FAIL\n");

    HIP_CHECK(hipFree(d_x));
    HIP_CHECK(hipFree(d_w_q));
    HIP_CHECK(hipFree(d_scales));
    HIP_CHECK(hipFree(d_y));
    return 0;
}
