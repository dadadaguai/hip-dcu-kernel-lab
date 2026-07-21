#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstdint>
#include <vector>
#include <algorithm>

#define HIP_CHECK(call) do { \
    hipError_t err = call; \
    if (err != hipSuccess) { \
        printf("HIP Error at %s:%d - %s\n", __FILE__, __LINE__, hipGetErrorString(err)); \
        exit(1); \
    } \
} while(0)

// 声明GPU函数
void int8_kv_attn_gpu(const float* d_Q, const int8_t* d_K, const int8_t* d_V,
                      const float* d_k_scale, const float* d_v_scale, float* d_output,
                      int num_heads, int seq_len, int head_dim);

// CPU参考实现
void int8_kv_attn_cpu(const float* Q, const int8_t* K_int8, const int8_t* V_int8,
                      const float* k_scale, const float* v_scale, float* output,
                      int num_heads, int seq_len, int head_dim);

int main() {
    const int num_heads = 4;
    const int seq_len = 64;
    const int head_dim = 32;

    int Q_size = num_heads * head_dim;
    int KV_size = num_heads * seq_len * head_dim;
    int scale_size = num_heads * seq_len;

    // 主机内存
    std::vector<float> h_Q(Q_size);
    std::vector<int8_t> h_K(KV_size);
    std::vector<int8_t> h_V(KV_size);
    std::vector<float> h_k_scale(scale_size);
    std::vector<float> h_v_scale(scale_size);
    std::vector<float> h_output_gpu(Q_size, 0.0f);
    std::vector<float> h_output_cpu(Q_size, 0.0f);

    srand(42);
    for (int i = 0; i < Q_size; i++) h_Q[i] = ((float)rand() / RAND_MAX - 0.5f) * 2.0f;
    for (int i = 0; i < KV_size; i++) { h_K[i] = (int8_t)(rand() % 256 - 128); h_V[i] = (int8_t)(rand() % 256 - 128); }
    for (int i = 0; i < scale_size; i++) { h_k_scale[i] = 0.01f + (float)rand() / RAND_MAX * 0.1f; h_v_scale[i] = 0.01f + (float)rand() / RAND_MAX * 0.1f; }

    // CPU计算
    int8_kv_attn_cpu(h_Q.data(), h_K.data(), h_V.data(), h_k_scale.data(), h_v_scale.data(),
                     h_output_cpu.data(), num_heads, seq_len, head_dim);

    // 设备内存
    float *d_Q, *d_k_scale, *d_v_scale, *d_output;
    int8_t *d_K, *d_V;
    HIP_CHECK(hipMalloc(&d_Q, Q_size * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_K, KV_size * sizeof(int8_t)));
    HIP_CHECK(hipMalloc(&d_V, KV_size * sizeof(int8_t)));
    HIP_CHECK(hipMalloc(&d_k_scale, scale_size * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_v_scale, scale_size * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_output, Q_size * sizeof(float)));

    HIP_CHECK(hipMemcpy(d_Q, h_Q.data(), Q_size * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_K, h_K.data(), KV_size * sizeof(int8_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_V, h_V.data(), KV_size * sizeof(int8_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_k_scale, h_k_scale.data(), scale_size * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_v_scale, h_v_scale.data(), scale_size * sizeof(float), hipMemcpyHostToDevice));

    // GPU计算
    int8_kv_attn_gpu(d_Q, d_K, d_V, d_k_scale, d_v_scale, d_output, num_heads, seq_len, head_dim);
    HIP_CHECK(hipDeviceSynchronize());

    HIP_CHECK(hipMemcpy(h_output_gpu.data(), d_output, Q_size * sizeof(float), hipMemcpyDeviceToHost));

    // 验证
    float max_err = 0.0f;
    for (int i = 0; i < Q_size; i++) {
        float err = fabsf(h_output_gpu[i] - h_output_cpu[i]);
        max_err = fmaxf(max_err, err);
    }

    printf("Max error: %e\n", max_err);
    if (max_err < 1e-3f) {
        printf("PASS\n");
    } else {
        printf("FAIL\n");
    }

    HIP_CHECK(hipFree(d_Q));
    HIP_CHECK(hipFree(d_K));
    HIP_CHECK(hipFree(d_V));
    HIP_CHECK(hipFree(d_k_scale));
    HIP_CHECK(hipFree(d_v_scale));
    HIP_CHECK(hipFree(d_output));

    return 0;
}
