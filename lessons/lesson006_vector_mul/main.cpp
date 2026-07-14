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


void vector_mul_cpu(const float* a, const float* b, float* c, int n);
void vector_mul_gpu(const float* d_a, const float* d_b, float* d_c, int n);

int main() {
    std::cout << "=== Lesson 006: Vector Mul ===\n\n";
    const int N = 1 << 20;
    std::vector<float> h_a(N), h_b(N), h_c_cpu(N), h_c_gpu(N);
    for (int i = 0; i < N; i++) { h_a[i] = (float)(rand()%1000)/100.0f; h_b[i] = (float)(rand()%1000)/100.0f; }

    vector_mul_cpu(h_a.data(), h_b.data(), h_c_cpu.data(), N);

    float *d_a, *d_b, *d_c;
    HIP_CHECK(hipMalloc(&d_a, N*sizeof(float)));
    HIP_CHECK(hipMalloc(&d_b, N*sizeof(float)));
    HIP_CHECK(hipMalloc(&d_c, N*sizeof(float)));
    HIP_CHECK(hipMemcpy(d_a, h_a.data(), N*sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_b, h_b.data(), N*sizeof(float), hipMemcpyHostToDevice));
    vector_mul_gpu(d_a, d_b, d_c, N);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(h_c_gpu.data(), d_c, N*sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(d_a)); HIP_CHECK(hipFree(d_b)); HIP_CHECK(hipFree(d_c));

    bool pass = true;
    for (int i = 0; i < N; i++) {
        if (std::abs(h_c_cpu[i] - h_c_gpu[i]) > 1e-4f) { 
            std::cout << i << ": cpu " << h_c_cpu[i] << " gpu " << h_c_gpu[i] << std::endl;
            pass = false; break; 
        }
    }
    std::cout << "\n=== " << (pass ? "PASS" : "FAIL") << " ===" << std::endl;
    return pass ? 0 : 1;
}
