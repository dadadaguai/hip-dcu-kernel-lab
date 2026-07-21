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

void rope_gpu(const float* d_Q, const float* d_cos, const float* d_sin,
              float* d_output, int M, int D);
void rope_cpu(const float* Q, const float* cos, const float* sin,
              float* output, int M, int D);

int main() {
    const int M = 1024, D = 64;
    const int total = M * D;

    std::vector<float> h_Q(total), h_cos(total), h_sin(total);
    std::vector<float> h_out_gpu(total, 0.0f), h_out_cpu(total, 0.0f);

    srand(42);
    for (auto& v : h_Q) v = ((float)rand() / RAND_MAX - 0.5f) * 2.0f;
    for (int i = 0; i < total; i++) {
        float angle = (float)(i % D) / D * 3.14159f;
        h_cos[i] = cosf(angle);
        h_sin[i] = sinf(angle);
    }

    rope_cpu(h_Q.data(), h_cos.data(), h_sin.data(), h_out_cpu.data(), M, D);

    float *d_Q, *d_cos, *d_sin, *d_output;
    HIP_CHECK(hipMalloc(&d_Q, total * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_cos, total * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_sin, total * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_output, total * sizeof(float)));

    HIP_CHECK(hipMemcpy(d_Q, h_Q.data(), total * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_cos, h_cos.data(), total * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_sin, h_sin.data(), total * sizeof(float), hipMemcpyHostToDevice));

    rope_gpu(d_Q, d_cos, d_sin, d_output, M, D);
    HIP_CHECK(hipDeviceSynchronize());

    HIP_CHECK(hipMemcpy(h_out_gpu.data(), d_output, total * sizeof(float), hipMemcpyDeviceToHost));

    float max_err = 0.0f;
    for (int i = 0; i < total; i++)
        max_err = fmaxf(max_err, fabsf(h_out_gpu[i] - h_out_cpu[i]));

    printf("Max error: %e\n", max_err);
    printf(max_err < 1e-5f ? "PASS\n" : "FAIL\n");

    HIP_CHECK(hipFree(d_Q));
    HIP_CHECK(hipFree(d_cos));
    HIP_CHECK(hipFree(d_sin));
    HIP_CHECK(hipFree(d_output));
    return 0;
}
