#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>

#define HIP_CHECK(call) do { \
    hipError_t err = call; \
    if (err != hipSuccess) { \
        printf("HIP Error at %s:%d - %s\n", __FILE__, __LINE__, hipGetErrorString(err)); \
        exit(1); \
    } \
} while(0)

void stream_compaction_gpu(const float* d_A, float* d_out, int N);
void stream_compaction_cpu(const float* A, float* out, int N);

int main() {
    const int N = 100000;

    std::vector<float> h_A(N);
    std::vector<float> h_out_gpu(N, 0.0f), h_out_cpu(N, 0.0f);

    srand(42);
    for (auto& v : h_A) v = ((float)rand() / RAND_MAX - 0.5f) * 2000.0f;

    stream_compaction_cpu(h_A.data(), h_out_cpu.data(), N);

    float *d_A, *d_out;
    HIP_CHECK(hipMalloc(&d_A, N * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_out, N * sizeof(float)));

    HIP_CHECK(hipMemcpy(d_A, h_A.data(), N * sizeof(float), hipMemcpyHostToDevice));

    stream_compaction_gpu(d_A, d_out, N);
    HIP_CHECK(hipDeviceSynchronize());

    HIP_CHECK(hipMemcpy(h_out_gpu.data(), d_out, N * sizeof(float), hipMemcpyDeviceToHost));

    // 验证: 找到第一个0的位置，比较之前的所有元素
    int errors = 0;
    for (int i = 0; i < N; i++) {
        if (fabsf(h_out_gpu[i] - h_out_cpu[i]) > 1e-6f) {
            errors++;
            if (errors <= 5)
                printf("Mismatch at %d: GPU=%f, CPU=%f\n", i, h_out_gpu[i], h_out_cpu[i]);
        }
    }

    printf("Errors: %d / %d\n", errors, N);
    printf(errors == 0 ? "PASS\n" : "FAIL\n");

    HIP_CHECK(hipFree(d_A));
    HIP_CHECK(hipFree(d_out));
    return 0;
}
