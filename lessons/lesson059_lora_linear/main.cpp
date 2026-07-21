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

void lora_linear_gpu(const float* d_x, const float* d_W, const float* d_A, const float* d_B,
                     float* d_output, float lora_scale, int batch, int d_in, int d_out, int rank);
void lora_linear_cpu(const float* x, const float* W, const float* A, const float* B,
                     float* output, float lora_scale, int batch, int d_in, int d_out, int rank);

int main() {
    const int batch = 4, d_in = 16, d_out = 8, rank = 4;
    const float lora_scale = 0.5f;

    std::vector<float> h_x(batch * d_in), h_W(d_out * d_in), h_A(rank * d_in), h_B(d_out * rank);
    std::vector<float> h_out_gpu(batch * d_out, 0.0f), h_out_cpu(batch * d_out, 0.0f);

    srand(42);
    for (auto& v : h_x) v = ((float)rand() / RAND_MAX - 0.5f) * 2.0f;
    for (auto& v : h_W) v = ((float)rand() / RAND_MAX - 0.5f) * 0.1f;
    for (auto& v : h_A) v = ((float)rand() / RAND_MAX - 0.5f) * 0.1f;
    for (auto& v : h_B) v = ((float)rand() / RAND_MAX - 0.5f) * 0.1f;

    lora_linear_cpu(h_x.data(), h_W.data(), h_A.data(), h_B.data(), h_out_cpu.data(),
                    lora_scale, batch, d_in, d_out, rank);

    float *d_x, *d_W, *d_A, *d_B, *d_output;
    HIP_CHECK(hipMalloc(&d_x, batch * d_in * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_W, d_out * d_in * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_A, rank * d_in * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_B, d_out * rank * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_output, batch * d_out * sizeof(float)));

    HIP_CHECK(hipMemcpy(d_x, h_x.data(), batch * d_in * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_W, h_W.data(), d_out * d_in * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_A, h_A.data(), rank * d_in * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_B, h_B.data(), d_out * rank * sizeof(float), hipMemcpyHostToDevice));

    lora_linear_gpu(d_x, d_W, d_A, d_B, d_output, lora_scale, batch, d_in, d_out, rank);
    HIP_CHECK(hipDeviceSynchronize());

    HIP_CHECK(hipMemcpy(h_out_gpu.data(), d_output, batch * d_out * sizeof(float), hipMemcpyDeviceToHost));

    float max_err = 0.0f;
    for (int i = 0; i < batch * d_out; i++)
        max_err = fmaxf(max_err, fabsf(h_out_gpu[i] - h_out_cpu[i]));

    printf("Max error: %e\n", max_err);
    printf(max_err < 1e-4f ? "PASS\n" : "FAIL\n");

    HIP_CHECK(hipFree(d_x));
    HIP_CHECK(hipFree(d_W));
    HIP_CHECK(hipFree(d_A));
    HIP_CHECK(hipFree(d_B));
    HIP_CHECK(hipFree(d_output));
    return 0;
}
