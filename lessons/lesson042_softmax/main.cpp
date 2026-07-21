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

// 声明GPU函数
void softmax_gpu(const float* d_input, float* d_output, int N);

// CPU参考实现
void softmax_cpu(const float* input, float* output, int N);

int main() {
    const int N = 1024;

    std::vector<float> h_input(N);
    std::vector<float> h_output_gpu(N, 0.0f);
    std::vector<float> h_output_cpu(N, 0.0f);

    srand(42);
    for (int i = 0; i < N; i++) {
        h_input[i] = ((float)rand() / RAND_MAX - 0.5f) * 20.0f;
    }

    // CPU计算
    softmax_cpu(h_input.data(), h_output_cpu.data(), N);

    // 设备内存
    float *d_input, *d_output;
    HIP_CHECK(hipMalloc(&d_input, N * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_output, N * sizeof(float)));

    HIP_CHECK(hipMemcpy(d_input, h_input.data(), N * sizeof(float), hipMemcpyHostToDevice));

    // GPU计算
    softmax_gpu(d_input, d_output, N);
    HIP_CHECK(hipDeviceSynchronize());

    HIP_CHECK(hipMemcpy(h_output_gpu.data(), d_output, N * sizeof(float), hipMemcpyDeviceToHost));

    // 验证
    float max_err = 0.0f;
    for (int i = 0; i < N; i++) {
        float err = fabsf(h_output_gpu[i] - h_output_cpu[i]);
        max_err = fmaxf(max_err, err);
    }

    printf("Max error: %e\n", max_err);
    if (max_err < 1e-5f) {
        printf("PASS\n");
    } else {
        printf("FAIL\n");
    }

    HIP_CHECK(hipFree(d_input));
    HIP_CHECK(hipFree(d_output));

    return 0;
}
