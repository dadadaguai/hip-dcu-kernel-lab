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

void logistic_regression_gpu(const float* d_X, const float* d_y, float* d_beta,
                             int n_samples, int n_features);
void logistic_regression_cpu(const float* X, const float* y, float* beta,
                             int n_samples, int n_features);

int main() {
    const int n_samples = 64, n_features = 4;

    std::vector<float> h_X(n_samples * n_features), h_y(n_samples);
    std::vector<float> h_beta_gpu(n_features, 0.0f), h_beta_cpu(n_features, 0.0f);

    srand(42);
    // 生成可线性分离的数据
    for (int i = 0; i < n_samples; i++) {
        float label = (i < n_samples / 2) ? 1.0f : 0.0f;
        h_y[i] = label;
        for (int j = 0; j < n_features; j++) {
            h_X[i * n_features + j] = (label - 0.5f) * 2.0f + ((float)rand() / RAND_MAX - 0.5f);
        }
    }

    logistic_regression_cpu(h_X.data(), h_y.data(), h_beta_cpu.data(), n_samples, n_features);

    float *d_X, *d_y, *d_beta;
    HIP_CHECK(hipMalloc(&d_X, n_samples * n_features * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_y, n_samples * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_beta, n_features * sizeof(float)));

    HIP_CHECK(hipMemcpy(d_X, h_X.data(), n_samples * n_features * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_y, h_y.data(), n_samples * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemset(d_beta, 0, n_features * sizeof(float)));

    logistic_regression_gpu(d_X, d_y, d_beta, n_samples, n_features);
    HIP_CHECK(hipDeviceSynchronize());

    HIP_CHECK(hipMemcpy(h_beta_gpu.data(), d_beta, n_features * sizeof(float), hipMemcpyDeviceToHost));

    printf("CPU beta: [");
    for (int j = 0; j < n_features; j++) printf("%.4f%s", h_beta_cpu[j], j < n_features-1 ? ", " : "");
    printf("]\nGPU beta: [");
    for (int j = 0; j < n_features; j++) printf("%.4f%s", h_beta_gpu[j], j < n_features-1 ? ", " : "");
    printf("]\n");

    float max_err = 0.0f;
    for (int j = 0; j < n_features; j++)
        max_err = fmaxf(max_err, fabsf(h_beta_gpu[j] - h_beta_cpu[j]));

    printf("Max error: %e\n", max_err);
    printf(max_err < 0.1f ? "PASS\n" : "FAIL\n");

    HIP_CHECK(hipFree(d_X));
    HIP_CHECK(hipFree(d_y));
    HIP_CHECK(hipFree(d_beta));
    return 0;
}
