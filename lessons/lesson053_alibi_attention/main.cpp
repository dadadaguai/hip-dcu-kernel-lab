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

void alibi_attention_gpu(const float* d_Q, const float* d_K, const float* d_V,
                         float* d_output, float alpha, int M, int N, int d);
void alibi_attention_cpu(const float* Q, const float* K, const float* V,
                         float* output, float alpha, int M, int N, int d);

int main() {
    const int M = 8, N = 16, d = 32;
    const float alpha = 0.5f;

    std::vector<float> h_Q(M * d), h_K(N * d), h_V(N * d);
    std::vector<float> h_out_gpu(M * d, 0.0f), h_out_cpu(M * d, 0.0f);

    srand(42);
    for (auto& v : h_Q) v = ((float)rand() / RAND_MAX - 0.5f) * 2.0f;
    for (auto& v : h_K) v = ((float)rand() / RAND_MAX - 0.5f) * 2.0f;
    for (auto& v : h_V) v = ((float)rand() / RAND_MAX - 0.5f) * 2.0f;

    alibi_attention_cpu(h_Q.data(), h_K.data(), h_V.data(), h_out_cpu.data(), alpha, M, N, d);

    float *d_Q, *d_K, *d_V, *d_output;
    HIP_CHECK(hipMalloc(&d_Q, M * d * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_K, N * d * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_V, N * d * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_output, M * d * sizeof(float)));

    HIP_CHECK(hipMemcpy(d_Q, h_Q.data(), M * d * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_K, h_K.data(), N * d * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_V, h_V.data(), N * d * sizeof(float), hipMemcpyHostToDevice));

    alibi_attention_gpu(d_Q, d_K, d_V, d_output, alpha, M, N, d);
    HIP_CHECK(hipDeviceSynchronize());

    HIP_CHECK(hipMemcpy(h_out_gpu.data(), d_output, M * d * sizeof(float), hipMemcpyDeviceToHost));

    float max_err = 0.0f;
    for (int i = 0; i < M * d; i++)
        max_err = fmaxf(max_err, fabsf(h_out_gpu[i] - h_out_cpu[i]));

    printf("Max error: %e\n", max_err);
    printf(max_err < 1e-4f ? "PASS\n" : "FAIL\n");

    HIP_CHECK(hipFree(d_Q));
    HIP_CHECK(hipFree(d_K));
    HIP_CHECK(hipFree(d_V));
    HIP_CHECK(hipFree(d_output));
    return 0;
}
