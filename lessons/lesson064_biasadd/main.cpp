#include <iostream>
#include <vector>
#include <cmath>
#include <cstdlib>
#include <hip/hip_runtime.h>

#define HIP_CHECK(call) do { \
    hipError_t err = call; \
    if (err != hipSuccess) { \
        fprintf(stderr, "[HIP ERROR] %s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(err)); \
        exit(EXIT_FAILURE); \
    } \
} while(0)


void biasadd_cpu(const float* input, const float* bias, float* output, int C, int spatial);
void biasadd_gpu(const float* d_input, const float* d_bias, float* d_output, int C, int spatial);

int main() {
    std::cout << "=== Lesson 064: BiasAdd ===\n\n";
    const int C = 64, SPATIAL = 4096, N = C * SPATIAL;
    std::vector<float> h_input(N), h_bias(C), h_out_cpu(N), h_out_gpu(N);
    for (int i = 0; i < N; i++) h_input[i] = (float)(rand()%1000)/100.0f;
    for (int i = 0; i < C; i++) h_bias[i] = (float)(rand()%1000)/100.0f;

    biasadd_cpu(h_input.data(), h_bias.data(), h_out_cpu.data(), C, SPATIAL);

    float *d_in, *d_b, *d_out;
    HIP_CHECK(hipMalloc(&d_in, N*sizeof(float)));
    HIP_CHECK(hipMalloc(&d_b, C*sizeof(float)));
    HIP_CHECK(hipMalloc(&d_out, N*sizeof(float)));
    HIP_CHECK(hipMemcpy(d_in, h_input.data(), N*sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_b, h_bias.data(), C*sizeof(float), hipMemcpyHostToDevice));
    biasadd_gpu(d_in, d_b, d_out, C, SPATIAL);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(h_out_gpu.data(), d_out, N*sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(d_in)); HIP_CHECK(hipFree(d_b)); HIP_CHECK(hipFree(d_out));

    bool pass = true;
    for (int i = 0; i < N; i++) {
        if (std::abs(h_out_cpu[i] - h_out_gpu[i]) > 1e-4f) { pass = false; break; }
    }
    std::cout << "\n=== " << (pass ? "PASS" : "FAIL") << " ===" << std::endl;
    return pass ? 0 : 1;
}
