#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>

#define PROMPT_LEN 31
#define DECODE_STEPS 11
#define VOCAB_SIZE 10

#define HIP_CHECK(call) do { \
    hipError_t err = call; \
    if (err != hipSuccess) { \
        printf("HIP Error at %s:%d - %s\n", __FILE__, __LINE__, hipGetErrorString(err)); \
        exit(1); \
    } \
} while(0)

void adder_transformer_gpu(const int* d_prompts, float* d_output, const float* d_weights, int batch_size);
void adder_transformer_cpu(const int* prompts, float* output, const float* weights, int batch_size);

int main() {
    const int batch_size = 2;

    // 示例: 3 + 5 = 8, 99 + 1 = 100
    std::vector<int> h_prompts(batch_size * PROMPT_LEN, 0);
    // 简化: 仅设置几个token
    h_prompts[1] = 3;  // 第一个数: 3
    h_prompts[21] = 5; // 第二个数: 5
    h_prompts[PROMPT_LEN + 1] = 9;
    h_prompts[PROMPT_LEN + 2] = 9;
    h_prompts[PROMPT_LEN + 21] = 1;

    // 10个权重 (示例值)
    std::vector<float> h_weights = {1.0f, 0.1f, 1.0f, 1.0f, 1.0f, 1.0f, 0.5f, 1.0f, 1.0f, 1.0f};

    int out_size = batch_size * DECODE_STEPS * VOCAB_SIZE;
    std::vector<float> h_out_gpu(out_size, 0.0f), h_out_cpu(out_size, 0.0f);

    adder_transformer_cpu(h_prompts.data(), h_out_cpu.data(), h_weights.data(), batch_size);

    int *d_prompts;
    float *d_output, *d_weights;
    HIP_CHECK(hipMalloc(&d_prompts, batch_size * PROMPT_LEN * sizeof(int)));
    HIP_CHECK(hipMalloc(&d_output, out_size * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_weights, 10 * sizeof(float)));

    HIP_CHECK(hipMemcpy(d_prompts, h_prompts.data(), batch_size * PROMPT_LEN * sizeof(int), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_weights, h_weights.data(), 10 * sizeof(float), hipMemcpyHostToDevice));

    adder_transformer_gpu(d_prompts, d_output, d_weights, batch_size);
    HIP_CHECK(hipDeviceSynchronize());

    HIP_CHECK(hipMemcpy(h_out_gpu.data(), d_output, out_size * sizeof(float), hipMemcpyDeviceToHost));

    float max_err = 0.0f;
    for (int i = 0; i < out_size; i++)
        max_err = fmaxf(max_err, fabsf(h_out_gpu[i] - h_out_cpu[i]));

    printf("Output shape: [%d, %d, %d]\n", batch_size, DECODE_STEPS, VOCAB_SIZE);
    printf("Max error: %e\n", max_err);
    printf(max_err < 1e-4f ? "PASS\n" : "FAIL\n");

    HIP_CHECK(hipFree(d_prompts));
    HIP_CHECK(hipFree(d_output));
    HIP_CHECK(hipFree(d_weights));
    return 0;
}
