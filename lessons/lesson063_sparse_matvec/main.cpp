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

void sparse_matvec_gpu(const float* d_A, const float* d_x, float* d_y, int M, int N);
void sparse_matvec_cpu(const float* A, const float* x, float* y, int M, int N);

int main() {
    const int M = 256, N = 512;

    std::vector<float> h_A(M * N), h_x(N);
    std::vector<float> h_y_gpu(M, 0.0f), h_y_cpu(M, 0.0f);

    srand(42);
    // 创建约65%稀疏的矩阵
    for (int i = 0; i < M * N; i++) {
        if ((float)rand() / RAND_MAX < 0.35f)
            h_A[i] = ((float)rand() / RAND_MAX - 0.5f) * 4.0f;
        else
            h_A[i] = 0.0f;
    }
    for (auto& v : h_x) v = ((float)rand() / RAND_MAX - 0.5f) * 2.0f;

    sparse_matvec_cpu(h_A.data(), h_x.data(), h_y_cpu.data(), M, N);

    float *d_A, *d_x, *d_y;
    HIP_CHECK(hipMalloc(&d_A, M * N * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_x, N * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_y, M * sizeof(float)));

    HIP_CHECK(hipMemcpy(d_A, h_A.data(), M * N * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_x, h_x.data(), N * sizeof(float), hipMemcpyHostToDevice));

    sparse_matvec_gpu(d_A, d_x, d_y, M, N);
    HIP_CHECK(hipDeviceSynchronize());

    HIP_CHECK(hipMemcpy(h_y_gpu.data(), d_y, M * sizeof(float), hipMemcpyDeviceToHost));

    float max_err = 0.0f;
    for (int i = 0; i < M; i++)
        max_err = fmaxf(max_err, fabsf(h_y_gpu[i] - h_y_cpu[i]));

    printf("Max error: %e\n", max_err);
    printf(max_err < 1e-3f ? "PASS\n" : "FAIL\n");

    HIP_CHECK(hipFree(d_A));
    HIP_CHECK(hipFree(d_x));
    HIP_CHECK(hipFree(d_y));
    return 0;
}
