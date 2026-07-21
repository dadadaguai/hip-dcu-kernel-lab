#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>

#define HIP_CHECK(call) do { \
    hipError_t err = call; \
    if (err != hipSuccess) { \
        printf("HIP Error at %s:%d - %s\n", __FILE__, __LINE__, hipGetErrorString(err)); \
        exit(1); \
    } \
} while(0)

void speculative_decoding_gpu(
    const int* d_draft_tokens, const float* d_draft_probs, const float* d_target_probs,
    const float* d_uniform_samples, int* d_output_tokens, int B, int T, int V);
void speculative_decoding_cpu(
    const int* draft_tokens, const float* draft_probs, const float* target_probs,
    const float* uniform_samples, int* output_tokens, int B, int T, int V);

int main() {
    const int B = 4, T = 4, V = 16;

    std::vector<int> h_draft_tokens(B * T);
    std::vector<float> h_draft_probs(B * T * V), h_target_probs(B * T * V);
    std::vector<float> h_uniform_samples(B * (T + 1));
    std::vector<int> h_out_gpu(B * (T + 1), 0), h_out_cpu(B * (T + 1), 0);

    srand(42);
    // 初始化draft tokens
    for (int i = 0; i < B * T; i++)
        h_draft_tokens[i] = rand() % V;

    // 初始化概率分布（归一化）
    for (int i = 0; i < B * T; i++) {
        float sum_p = 0.0f, sum_q = 0.0f;
        for (int v = 0; v < V; v++) {
            h_draft_probs[i * V + v] = (float)rand() / RAND_MAX + 0.01f;
            h_target_probs[i * V + v] = (float)rand() / RAND_MAX + 0.01f;
            sum_p += h_draft_probs[i * V + v];
            sum_q += h_target_probs[i * V + v];
        }
        for (int v = 0; v < V; v++) {
            h_draft_probs[i * V + v] /= sum_p;
            h_target_probs[i * V + v] /= sum_q;
        }
    }

    // 初始化uniform samples
    for (auto& v : h_uniform_samples) v = (float)rand() / RAND_MAX;

    speculative_decoding_cpu(h_draft_tokens.data(), h_draft_probs.data(), h_target_probs.data(),
                             h_uniform_samples.data(), h_out_cpu.data(), B, T, V);

    int *d_draft_tokens, *d_output_tokens;
    float *d_draft_probs, *d_target_probs, *d_uniform_samples;
    HIP_CHECK(hipMalloc(&d_draft_tokens, B * T * sizeof(int)));
    HIP_CHECK(hipMalloc(&d_draft_probs, B * T * V * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_target_probs, B * T * V * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_uniform_samples, B * (T + 1) * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_output_tokens, B * (T + 1) * sizeof(int)));

    HIP_CHECK(hipMemcpy(d_draft_tokens, h_draft_tokens.data(), B * T * sizeof(int), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_draft_probs, h_draft_probs.data(), B * T * V * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_target_probs, h_target_probs.data(), B * T * V * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_uniform_samples, h_uniform_samples.data(), B * (T + 1) * sizeof(float), hipMemcpyHostToDevice));

    speculative_decoding_gpu(d_draft_tokens, d_draft_probs, d_target_probs,
                             d_uniform_samples, d_output_tokens, B, T, V);
    HIP_CHECK(hipDeviceSynchronize());

    HIP_CHECK(hipMemcpy(h_out_gpu.data(), d_output_tokens, B * (T + 1) * sizeof(int), hipMemcpyDeviceToHost));

    int errors = 0;
    for (int i = 0; i < B * (T + 1); i++) {
        if (h_out_gpu[i] != h_out_cpu[i]) {
            errors++;
            if (errors <= 5)
                printf("Mismatch at %d: GPU=%d, CPU=%d\n", i, h_out_gpu[i], h_out_cpu[i]);
        }
    }

    printf("Errors: %d / %d\n", errors, B * (T + 1));
    printf(errors == 0 ? "PASS\n" : "FAIL\n");

    HIP_CHECK(hipFree(d_draft_tokens));
    HIP_CHECK(hipFree(d_draft_probs));
    HIP_CHECK(hipFree(d_target_probs));
    HIP_CHECK(hipFree(d_uniform_samples));
    HIP_CHECK(hipFree(d_output_tokens));
    return 0;
}
