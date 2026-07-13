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


void crop_cpu(const float* src, float* dst, int src_rows, int src_cols, int crop_top, int crop_left, int out_rows, int out_cols);
void crop_gpu(const float* d_src, float* d_dst, int src_rows, int src_cols, int crop_top, int crop_left, int out_rows, int out_cols);

int main() {
    std::cout << "=== Lesson 037: Crop ===\n\n";
    const int SR = 256, SC = 256;
    const int crop = 4, OR = SR - 2*crop, OC = SC - 2*crop;
    const int SN = SR * SC, ON = OR * OC;
    std::vector<float> h_src(SN), h_dst_cpu(ON), h_dst_gpu(ON);
    for (int i = 0; i < SN; i++) h_src[i] = (float)(rand()%1000)/100.0f;

    crop_cpu(h_src.data(), h_dst_cpu.data(), SR, SC, crop, crop, OR, OC);

    float *d_src, *d_dst;
    HIP_CHECK(hipMalloc(&d_src, SN*sizeof(float)));
    HIP_CHECK(hipMalloc(&d_dst, ON*sizeof(float)));
    HIP_CHECK(hipMemcpy(d_src, h_src.data(), SN*sizeof(float), hipMemcpyHostToDevice));
    crop_gpu(d_src, d_dst, SR, SC, crop, crop, OR, OC);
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
