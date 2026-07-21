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

void top_p_sampling_gpu(const float* d_logits, int* d_sampled_token, float p, unsigned int seed, int vocab_size);
int top_p_sampling_cpu(const float* logits, float p, unsigned int seed, int vocab_size);

int main() {
    const int vocab_size = 100;
    const float p = 0.9f;
    const unsigned int seed = 42;

    std::vector<float> h_logits(vocab_size);
    srand(42);
    for (auto& v : h_logits) v = ((float)rand() / RAND_MAX - 0.5f) * 20.0f;

    int cpu_token = top_p_sampling_cpu(h_logits.data(), p, seed, vocab_size);

    float *d_logits;
    int *d_sampled_token;
    HIP_CHECK(hipMalloc(&d_logits, vocab_size * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_sampled_token, sizeof(int)));

    HIP_CHECK(hipMemcpy(d_logits, h_logits.data(), vocab_size * sizeof(float), hipMemcpyHostToDevice));

    top_p_sampling_gpu(d_logits, d_sampled_token, p, seed, vocab_size);
    HIP_CHECK(hipDeviceSynchronize());

    int gpu_token;
    HIP_CHECK(hipMemcpy(&gpu_token, d_sampled_token, sizeof(int), hipMemcpyDeviceToHost));

    printf("p = %.2f, seed = %u\n", p, seed);
    printf("CPU sampled token: %d\n", cpu_token);
    printf("GPU sampled token: %d\n", gpu_token);
    printf(cpu_token == gpu_token ? "PASS\n" : "FAIL\n");

    HIP_CHECK(hipFree(d_logits));
    HIP_CHECK(hipFree(d_sampled_token));
    return 0;
}
