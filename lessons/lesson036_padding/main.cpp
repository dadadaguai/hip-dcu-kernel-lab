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


void padding_cpu(const float* src, float* dst, int rows, int cols, int pad_top, int pad_left, int out_rows, int out_cols);
void padding_gpu(const float* d_src, float* d_dst, int rows, int cols, int pad_top, int pad_left, int out_rows, int out_cols);

int main() {
    std::cout << "=== Lesson 036: Padding ===\n\n";
    const int R = 256, C = 256;
    const int pad = 2, OR = R + 2*pad, OC = C + 2*pad;
    const int N = R * C, ON = OR * OC;
    std::vector<float> h_src(N), h_dst_cpu(ON), h_dst_gpu(ON);
    for (int i = 0; i < N; i++) h_src[i] = (float)(rand()%1000)/100.0f;

    padding_cpu(h_src.data(), h_dst_cpu.data(), R, C, pad, pad, OR, OC);

    float *d_src, *d_dst;
    HIP_CHECK(hipMalloc(&d_src, N*sizeof(float)));
    HIP_CHECK(hipMalloc(&d_dst, ON*sizeof(float)));
    HIP_CHECK(hipMemcpy(d_src, h_src.data(), N*sizeof(float), hipMemcpyHostToDevice));
    padding_gpu(d_src, d_dst, R, C, pad, pad, OR, OC);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(h_dst_gpu.data(), d_dst, ON*sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(d_src)); HIP_CHECK(hipFree(d_dst));

    bool pass = true;
    for (int i = 0; i < ON; i++) {
        if (std::abs(h_dst_cpu[i] - h_dst_gpu[i]) > 1e-6f) { pass = false; break; }
    }
    std::cout << "\n=== " << (pass ? "PASS" : "FAIL") << " ===" << std::endl;
    return pass ? 0 : 1;
}
