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

void maxpool2d_gpu(const float* d_input, float* d_output, int N, int C, int H, int W,
                   int kernel_size, int stride, int padding);
void maxpool2d_cpu(const float* input, float* output, int N, int C, int H, int W,
                   int kernel_size, int stride, int padding);

int main() {
    const int N = 2, C = 3, H = 8, W = 8;
    const int kernel_size = 2, stride = 2, padding = 0;
    int out_H = (H + 2 * padding - kernel_size) / stride + 1;
    int out_W = (W + 2 * padding - kernel_size) / stride + 1;

    int in_size = N * C * H * W;
    int out_size = N * C * out_H * out_W;

    std::vector<float> h_input(in_size);
    std::vector<float> h_out_gpu(out_size, 0.0f), h_out_cpu(out_size, 0.0f);

    srand(42);
    for (auto& v : h_input) v = (float)rand() / RAND_MAX * 100.0f;

    maxpool2d_cpu(h_input.data(), h_out_cpu.data(), N, C, H, W, kernel_size, stride, padding);

    float *d_input, *d_output;
    HIP_CHECK(hipMalloc(&d_input, in_size * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_output, out_size * sizeof(float)));

    HIP_CHECK(hipMemcpy(d_input, h_input.data(), in_size * sizeof(float), hipMemcpyHostToDevice));

    maxpool2d_gpu(d_input, d_output, N, C, H, W, kernel_size, stride, padding);
    HIP_CHECK(hipDeviceSynchronize());

    HIP_CHECK(hipMemcpy(h_out_gpu.data(), d_output, out_size * sizeof(float), hipMemcpyDeviceToHost));

    float max_err = 0.0f;
    for (int i = 0; i < out_size; i++)
        max_err = fmaxf(max_err, fabsf(h_out_gpu[i] - h_out_cpu[i]));

    printf("Max error: %e\n", max_err);
    printf(max_err < 1e-5f ? "PASS\n" : "FAIL\n");

    HIP_CHECK(hipFree(d_input));
    HIP_CHECK(hipFree(d_output));
    return 0;
}
