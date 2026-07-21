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

void fft2d_gpu(const float* d_signal, float* d_spectrum, int M, int N);
void fft2d_cpu(const float* signal, float* spectrum, int M, int N);

int main() {
    const int M = 16, N = 16;
    const int total = M * N * 2;  // 复数: 实部+虚部

    std::vector<float> h_signal(total, 0.0f);
    std::vector<float> h_spectrum_gpu(total, 0.0f), h_spectrum_cpu(total, 0.0f);

    srand(42);
    // 创建测试信号（实部随机，虚部为0）
    for (int i = 0; i < M * N; i++) {
        h_signal[i * 2] = ((float)rand() / RAND_MAX - 0.5f) * 2.0f;  // 实部
        h_signal[i * 2 + 1] = 0.0f;  // 虚部
    }

    fft2d_cpu(h_signal.data(), h_spectrum_cpu.data(), M, N);

    float *d_signal, *d_spectrum;
    HIP_CHECK(hipMalloc(&d_signal, total * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_spectrum, total * sizeof(float)));

    HIP_CHECK(hipMemcpy(d_signal, h_signal.data(), total * sizeof(float), hipMemcpyHostToDevice));

    fft2d_gpu(d_signal, d_spectrum, M, N);
    HIP_CHECK(hipDeviceSynchronize());

    HIP_CHECK(hipMemcpy(h_spectrum_gpu.data(), d_spectrum, total * sizeof(float), hipMemcpyDeviceToHost));

    float max_err = 0.0f;
    for (int i = 0; i < total; i++)
        max_err = fmaxf(max_err, fabsf(h_spectrum_gpu[i] - h_spectrum_cpu[i]));

    printf("Max error: %e\n", max_err);
    printf(max_err < 1e-3f ? "PASS\n" : "FAIL\n");

    HIP_CHECK(hipFree(d_signal));
    HIP_CHECK(hipFree(d_spectrum));
    return 0;
}
