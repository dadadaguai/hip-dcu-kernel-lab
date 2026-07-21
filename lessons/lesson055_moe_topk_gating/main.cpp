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

void moe_topk_gating_gpu(const float* d_logits, float* d_topk_weights, int* d_topk_indices, int M, int E, int k);
void moe_topk_gating_cpu(const float* logits, float* topk_weights, int* topk_indices, int M, int E, int k);

int main() {
    const int M = 8, E = 16, k = 2;

    std::vector<float> h_logits(M * E);
    std::vector<float> h_weights_gpu(M * k, 0.0f), h_weights_cpu(M * k, 0.0f);
    std::vector<int> h_indices_gpu(M * k, -1), h_indices_cpu(M * k, -1);

    srand(42);
    for (auto& v : h_logits) v = ((float)rand() / RAND_MAX - 0.5f) * 10.0f;

    moe_topk_gating_cpu(h_logits.data(), h_weights_cpu.data(), h_indices_cpu.data(), M, E, k);

    float *d_logits, *d_weights;
    int *d_indices;
    HIP_CHECK(hipMalloc(&d_logits, M * E * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_weights, M * k * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_indices, M * k * sizeof(int)));

    HIP_CHECK(hipMemcpy(d_logits, h_logits.data(), M * E * sizeof(float), hipMemcpyHostToDevice));

    moe_topk_gating_gpu(d_logits, d_weights, d_indices, M, E, k);
    HIP_CHECK(hipDeviceSynchronize());

    HIP_CHECK(hipMemcpy(h_weights_gpu.data(), d_weights, M * k * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_indices_gpu.data(), d_indices, M * k * sizeof(int), hipMemcpyDeviceToHost));

    bool pass = true;
    for (int i = 0; i < M * k; i++) {
        if (h_indices_gpu[i] != h_indices_cpu[i]) pass = false;
        if (fabsf(h_weights_gpu[i] - h_weights_cpu[i]) > 1e-5f) pass = false;
    }

    printf("Top-K indices match: %s\n", pass ? "YES" : "NO");
    printf(pass ? "PASS\n" : "FAIL\n");

    HIP_CHECK(hipFree(d_logits));
    HIP_CHECK(hipFree(d_weights));
    HIP_CHECK(hipFree(d_indices));
    return 0;
}
