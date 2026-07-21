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

void ssm_scan_gpu(const float* d_u, const float* d_delta, const float* d_A,
                  const float* d_B, const float* d_C, const float* d_skip, float* d_y,
                  int batch, int seq_len, int d_model, int d_state);
void ssm_scan_cpu(const float* u, const float* delta, const float* A,
                  const float* B, const float* C, const float* skip, float* y,
                  int batch, int seq_len, int d_model, int d_state);

int main() {
    const int batch = 2, seq_len = 64, d_model = 32, d_state = 8;

    std::vector<float> h_u(batch * seq_len * d_model);
    std::vector<float> h_delta(batch * seq_len * d_model);
    std::vector<float> h_A(d_model * d_state);
    std::vector<float> h_B(batch * seq_len * d_state);
    std::vector<float> h_C(batch * seq_len * d_state);
    std::vector<float> h_skip(d_model);
    std::vector<float> h_y_gpu(batch * seq_len * d_model, 0.0f);
    std::vector<float> h_y_cpu(batch * seq_len * d_model, 0.0f);

    srand(42);
    for (auto& v : h_u) v = ((float)rand() / RAND_MAX - 0.5f) * 2.0f;
    for (auto& v : h_delta) v = 0.1f + (float)rand() / RAND_MAX * 0.9f;  // positive
    for (auto& v : h_A) v = -0.1f - (float)rand() / RAND_MAX * 0.9f;      // negative
    for (auto& v : h_B) v = ((float)rand() / RAND_MAX - 0.5f) * 2.0f;
    for (auto& v : h_C) v = ((float)rand() / RAND_MAX - 0.5f) * 2.0f;
    for (auto& v : h_skip) v = ((float)rand() / RAND_MAX - 0.5f) * 0.2f;

    ssm_scan_cpu(h_u.data(), h_delta.data(), h_A.data(), h_B.data(), h_C.data(),
                 h_skip.data(), h_y_cpu.data(), batch, seq_len, d_model, d_state);

    float *d_u, *d_delta, *d_A, *d_B, *d_C, *d_skip, *d_y;
    HIP_CHECK(hipMalloc(&d_u, batch * seq_len * d_model * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_delta, batch * seq_len * d_model * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_A, d_model * d_state * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_B, batch * seq_len * d_state * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_C, batch * seq_len * d_state * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_skip, d_model * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_y, batch * seq_len * d_model * sizeof(float)));

    HIP_CHECK(hipMemcpy(d_u, h_u.data(), batch * seq_len * d_model * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_delta, h_delta.data(), batch * seq_len * d_model * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_A, h_A.data(), d_model * d_state * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_B, h_B.data(), batch * seq_len * d_state * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_C, h_C.data(), batch * seq_len * d_state * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_skip, h_skip.data(), d_model * sizeof(float), hipMemcpyHostToDevice));

    ssm_scan_gpu(d_u, d_delta, d_A, d_B, d_C, d_skip, d_y, batch, seq_len, d_model, d_state);
    HIP_CHECK(hipDeviceSynchronize());

    HIP_CHECK(hipMemcpy(h_y_gpu.data(), d_y, batch * seq_len * d_model * sizeof(float), hipMemcpyDeviceToHost));

    float max_err = 0.0f;
    for (int i = 0; i < batch * seq_len * d_model; i++)
        max_err = fmaxf(max_err, fabsf(h_y_gpu[i] - h_y_cpu[i]));

    printf("Max error: %e\n", max_err);
    printf(max_err < 1e-3f ? "PASS\n" : "FAIL\n");

    HIP_CHECK(hipFree(d_u));
    HIP_CHECK(hipFree(d_delta));
    HIP_CHECK(hipFree(d_A));
    HIP_CHECK(hipFree(d_B));
    HIP_CHECK(hipFree(d_C));
    HIP_CHECK(hipFree(d_skip));
    HIP_CHECK(hipFree(d_y));
    return 0;
}
