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


void histogram_cpu(const float* x, int* hist, int n, int num_bins, float lo, float hi);
void histogram_gpu(const float* d_x, int* d_hist, int n, int num_bins, float lo, float hi);

int main() {
    std::cout << "=== Lesson 046: Histogram ===\n\n";
    const int N = 1 << 20;
    const int NUM_BINS = 10;
    const float lo = -10.0f, hi = 10.0f;
    std::vector<float> h_x(N);
    for (int i = 0; i < N; i++) h_x[i] = (float)(rand() % 2000 - 1000) / 100.0f;

    std::vector<int> h_hist_cpu(NUM_BINS), h_hist_gpu(NUM_BINS);
    histogram_cpu(h_x.data(), h_hist_cpu.data(), N, NUM_BINS, lo, hi);

    float *d_x; int *d_hist;
    HIP_CHECK(hipMalloc(&d_x, N * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_hist, NUM_BINS * sizeof(int)));
    HIP_CHECK(hipMemcpy(d_x, h_x.data(), N * sizeof(float), hipMemcpyHostToDevice));
    histogram_gpu(d_x, d_hist, N, NUM_BINS, lo, hi);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(h_hist_gpu.data(), d_hist, NUM_BINS * sizeof(int), hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(d_x)); HIP_CHECK(hipFree(d_hist));

    bool pass = true;
    for (int i = 0; i < NUM_BINS; i++) {
        if (h_hist_cpu[i] != h_hist_gpu[i]) { pass = false; break; }
    }
    std::cout << "\n=== " << (pass ? "PASS" : "FAIL") << " ===" << std::endl;
    return pass ? 0 : 1;
}
