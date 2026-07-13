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


// MaxPool 2D: kernel=2, stride=2
void maxpool_cpu(const float* input, float* output, int C, int H, int W);
void maxpool_gpu(const float* d_input, float* d_output, int C, int H, int W);

int main() {
    std::cout << "=== Lesson 065: MaxPool ===\n\n";
    const int C = 4, H = 8, W = 8;
    const int oH = H/2, oW = W/2;
    const int IN = C*H*W, OUT = C*oH*oW;
    std::vector<float> h_in(IN), h_out_cpu(OUT), h_out_gpu(OUT);
    for (int i = 0; i < IN; i++) h_in[i] = (float)(rand()%1000)/100.0f;

    maxpool_cpu(h_in.data(), h_out_cpu.data(), C, H, W);

    float *d_in, *d_out;
    HIP_CHECK(hipMalloc(&d_in, IN*sizeof(float)));
    HIP_CHECK(hipMalloc(&d_out, OUT*sizeof(float)));
    HIP_CHECK(hipMemcpy(d_in, h_in.data(), IN*sizeof(float), hipMemcpyHostToDevice));
    maxpool_gpu(d_in, d_out, C, H, W);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(h_out_gpu.data(), d_out, OUT*sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(d_in)); HIP_CHECK(hipFree(d_out));

    bool pass = true;
    for (int i = 0; i < OUT; i++) {
        if (std::abs(h_out_cpu[i] - h_out_gpu[i]) > 1e-6f) { pass = false; break; }
    }
    std::cout << "\n=== " << (pass ? "PASS" : "FAIL") << " ===" << std::endl;
    return pass ? 0 : 1;
}
