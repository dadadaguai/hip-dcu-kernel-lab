#include <iostream>
#include <vector>
#include <cmath>
#include <cstdlib>
#include <hip/hip_runtime.h>

#define HIP_CHECK(call) \
do { \
    hipError_t err = (call); \
    if (err != hipSuccess) { \
        std::cerr << "HIP Error: " << hipGetErrorString(err) \
                  << " (" << __FILE__ << ":" << __LINE__ << ")" << std::endl; \
        exit(EXIT_FAILURE); \
    } \
} while (0)

void gqa_cpu(const float* Q, const float* K, const float* V, float* output,
             int num_q_heads, int num_kv_heads, int seq_len, int head_dim);
void gqa_gpu(const float* d_Q, const float* d_K, const float* d_V, float* d_output,
             int num_q_heads, int num_kv_heads, int seq_len, int head_dim);

int main() {
    std::cout << "==============================" << std::endl;
    std::cout << "Lesson 038 : Grouped Query Attention" << std::endl;
    std::cout << "==============================" << std::endl;

    const int NQ = 4, NKV = 2, S = 8, D = 16;
    int q_size = NQ * S * D, kv_size = NKV * S * D;
    std::vector<float> h_Q(q_size), h_K(kv_size), h_V(kv_size);
    std::vector<float> h_cpu(q_size), h_gpu(q_size);

    for (int i = 0; i < q_size; i++) h_Q[i] = (rand() % 200 - 100) / 100.0f;
    for (int i = 0; i < kv_size; i++) { h_K[i] = (rand() % 200 - 100) / 100.0f; h_V[i] = (rand() % 200 - 100) / 100.0f; }

    gqa_cpu(h_Q.data(), h_K.data(), h_V.data(), h_cpu.data(), NQ, NKV, S, D);

    float *d_Q, *d_K, *d_V, *d_out;
    HIP_CHECK(hipMalloc(&d_Q, q_size * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_K, kv_size * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_V, kv_size * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_out, q_size * sizeof(float)));
    HIP_CHECK(hipMemcpy(d_Q, h_Q.data(), q_size * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_K, h_K.data(), kv_size * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_V, h_V.data(), kv_size * sizeof(float), hipMemcpyHostToDevice));

    gqa_gpu(d_Q, d_K, d_V, d_out, NQ, NKV, S, D);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(h_gpu.data(), d_out, q_size * sizeof(float), hipMemcpyDeviceToHost));

    bool pass = true;
    for (int i = 0; i < q_size; i++) {
        if (std::abs(h_cpu[i] - h_gpu[i]) > 1e-3f) {
            std::cout << "Mismatch at index " << i << ": cpu=" << h_cpu[i] << " gpu=" << h_gpu[i] << std::endl;
            pass = false;
            break;
        }
    }

    std::cout << (pass ? "\nPASS!" : "\nFAIL!") << std::endl;
    HIP_CHECK(hipFree(d_Q)); HIP_CHECK(hipFree(d_K));
    HIP_CHECK(hipFree(d_V)); HIP_CHECK(hipFree(d_out));
    return pass ? 0 : 1;
}
