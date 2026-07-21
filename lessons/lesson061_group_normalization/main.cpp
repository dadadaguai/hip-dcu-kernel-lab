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

void group_norm_gpu(const float* d_X, float* d_Y, const float* d_gamma, const float* d_beta,
                    int N, int C, int H, int W, int G, float eps);
void group_norm_cpu(const float* X, float* Y, const float* gamma, const float* beta,
                    int N, int C, int H, int W, int G, float eps);

int main() {
    const int N = 2, C = 8, H = 4, W = 4, G = 2;
    const float eps = 1e-5f;
    const int total = N * C * H * W;

    std::vector<float> h_X(total), h_gamma(C), h_beta(C);
    std::vector<float> h_out_gpu(total, 0.0f), h_out_cpu(total, 0.0f);

    srand(42);
    for (auto& v : h_X) v = ((float)rand() / RAND_MAX - 0.5f) * 10.0f;
    for (auto& v : h_gamma) v = 0.5f + (float)rand() / RAND_MAX * 1.5f;
    for (auto& v : h_beta) v = ((float)rand() / RAND_MAX - 0.5f) * 2.0f;

    group_norm_cpu(h_X.data(), h_out_cpu.data(), h_gamma.data(), h_beta.data(),
                   N, C, H, W, G, eps);

    float *d_X, *d_Y, *d_gamma, *d_beta;
    HIP_CHECK(hipMalloc(&d_X, total * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_Y, total * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_gamma, C * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_beta, C * sizeof(float)));

    HIP_CHECK(hipMemcpy(d_X, h_X.data(), total * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_gamma, h_gamma.data(), C * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_beta, h_beta.data(), C * sizeof(float), hipMemcpyHostToDevice));

    group_norm_gpu(d_X, d_Y, d_gamma, d_beta, N, C, H, W, G, eps);
    HIP_CHECK(hipDeviceSynchronize());

    HIP_CHECK(hipMemcpy(h_out_gpu.data(), d_Y, total * sizeof(float), hipMemcpyDeviceToHost));

    float max_err = 0.0f;
    for (int i = 0; i < total; i++)
        max_err = fmaxf(max_err, fabsf(h_out_gpu[i] - h_out_cpu[i]));

    printf("Max error: %e\n", max_err);
    printf(max_err < 1e-4f ? "PASS\n" : "FAIL\n");

    HIP_CHECK(hipFree(d_X));
    HIP_CHECK(hipFree(d_Y));
    HIP_CHECK(hipFree(d_gamma));
    HIP_CHECK(hipFree(d_beta));
    return 0;
}
