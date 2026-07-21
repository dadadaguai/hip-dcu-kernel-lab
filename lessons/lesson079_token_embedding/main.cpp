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

void token_embedding_gpu(
    const int* d_token_ids, const int* d_position_ids,
    const float* d_token_embeddings, const float* d_position_embeddings,
    const float* d_gamma, const float* d_beta, float* d_output,
    int B, int T, int V, int P, int D, float eps);
void token_embedding_cpu(
    const int* token_ids, const int* position_ids,
    const float* token_embeddings, const float* position_embeddings,
    const float* gamma, const float* beta, float* output,
    int B, int T, int V, int P, int D, float eps);

int main() {
    const int B = 4, T = 32, V = 1000, P = 64, D = 128;
    const float eps = 1e-5f;

    std::vector<int> h_token_ids(B * T), h_position_ids(T);
    std::vector<float> h_token_emb(V * D), h_pos_emb(P * D);
    std::vector<float> h_gamma(D), h_beta(D);
    std::vector<float> h_out_gpu(B * T * D, 0.0f), h_out_cpu(B * T * D, 0.0f);

    srand(42);
    for (int i = 0; i < B * T; i++) h_token_ids[i] = rand() % V;
    for (int i = 0; i < T; i++) h_position_ids[i] = i % P;
    for (auto& v : h_token_emb) v = ((float)rand() / RAND_MAX - 0.5f) * 2.0f;
    for (auto& v : h_pos_emb) v = ((float)rand() / RAND_MAX - 0.5f) * 2.0f;
    for (auto& v : h_gamma) v = 0.5f + (float)rand() / RAND_MAX;
    for (auto& v : h_beta) v = ((float)rand() / RAND_MAX - 0.5f) * 0.2f;

    token_embedding_cpu(h_token_ids.data(), h_position_ids.data(),
                        h_token_emb.data(), h_pos_emb.data(),
                        h_gamma.data(), h_beta.data(), h_out_cpu.data(),
                        B, T, V, P, D, eps);

    int *d_token_ids, *d_position_ids;
    float *d_token_emb, *d_pos_emb, *d_gamma, *d_beta, *d_output;
    HIP_CHECK(hipMalloc(&d_token_ids, B * T * sizeof(int)));
    HIP_CHECK(hipMalloc(&d_position_ids, T * sizeof(int)));
    HIP_CHECK(hipMalloc(&d_token_emb, V * D * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_pos_emb, P * D * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_gamma, D * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_beta, D * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_output, B * T * D * sizeof(float)));

    HIP_CHECK(hipMemcpy(d_token_ids, h_token_ids.data(), B * T * sizeof(int), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_position_ids, h_position_ids.data(), T * sizeof(int), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_token_emb, h_token_emb.data(), V * D * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_pos_emb, h_pos_emb.data(), P * D * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_gamma, h_gamma.data(), D * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_beta, h_beta.data(), D * sizeof(float), hipMemcpyHostToDevice));

    token_embedding_gpu(d_token_ids, d_position_ids, d_token_emb, d_pos_emb,
                        d_gamma, d_beta, d_output, B, T, V, P, D, eps);
    HIP_CHECK(hipDeviceSynchronize());

    HIP_CHECK(hipMemcpy(h_out_gpu.data(), d_output, B * T * D * sizeof(float), hipMemcpyDeviceToHost));

    float max_err = 0.0f;
    for (int i = 0; i < B * T * D; i++)
        max_err = fmaxf(max_err, fabsf(h_out_gpu[i] - h_out_cpu[i]));

    printf("Max error: %e\n", max_err);
    printf(max_err < 1e-4f ? "PASS\n" : "FAIL\n");

    HIP_CHECK(hipFree(d_token_ids));
    HIP_CHECK(hipFree(d_position_ids));
    HIP_CHECK(hipFree(d_token_emb));
    HIP_CHECK(hipFree(d_pos_emb));
    HIP_CHECK(hipFree(d_gamma));
    HIP_CHECK(hipFree(d_beta));
    HIP_CHECK(hipFree(d_output));
    return 0;
}
