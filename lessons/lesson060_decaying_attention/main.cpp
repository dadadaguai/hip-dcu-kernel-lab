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

void decaying_attention_gpu(const float* d_Q, const float* d_K, const float* d_V,
                            float* d_output, float gamma, int seq_len, int d_model);
void decaying_attention_cpu(const float* Q, const float* K, const float* V,
                            float* output, float gamma, int seq_len, int d_model);

int main() {
    const int seq_len = 16, d_model = 32;
    const float gamma = 0.9f;

    std::vector<float> h_Q(seq_len * d_model), h_K(seq_len * d_model), h_V(seq_len * d_model);
    std::vector<float> h_out_gpu(seq_len * d_model, 0.0f), h_out_cpu(seq_len * d_model, 0.0f);

    srand(42);
    for (auto& v : h_Q) v = ((float)rand() / RAND_MAX - 0.5f) * 2.0f;
    for (auto& v : h_K) v = ((float)rand() / RAND_MAX - 0.5f) * 2.0f;
    for (auto& v : h_V) v = ((float)rand() / RAND_MAX - 0.5f) * 2.0f;

    decaying_attention_cpu(h_Q.data(), h_K.data(), h_V.data(), h_out_cpu.data(),
                           gamma, seq_len, d_model);

    float *d_Q, *d_K, *d_V, *d_output;
    HIP_CHECK(hipMalloc(&d_Q, seq_len * d_model * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_K, seq_len * d_model * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_V, seq_len * d_model * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_output, seq_len * d_model * sizeof(float)));

    HIP_CHECK(hipMemcpy(d_Q, h_Q.data(), seq_len * d_model * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_K, h_K.data(), seq_len * d_model * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_V, h_V.data(), seq_len * d_model * sizeof(float), hipMemcpyHostToDevice));

    decaying_attention_gpu(d_Q, d_K, d_V, d_output, gamma, seq_len, d_model);
    HIP_CHECK(hipDeviceSynchronize());

    HIP_CHECK(hipMemcpy(h_out_gpu.data(), d_output, seq_len * d_model * sizeof(float), hipMemcpyDeviceToHost));

    float max_err = 0.0f;
    for (int i = 0; i < seq_len * d_model; i++)
        max_err = fmaxf(max_err, fabsf(h_out_gpu[i] - h_out_cpu[i]));

    printf("Max error: %e\n", max_err);
    printf(max_err < 1e-3f ? "PASS\n" : "FAIL\n");

    HIP_CHECK(hipFree(d_Q));
    HIP_CHECK(hipFree(d_K));
    HIP_CHECK(hipFree(d_V));
    HIP_CHECK(hipFree(d_output));
    return 0;
}
