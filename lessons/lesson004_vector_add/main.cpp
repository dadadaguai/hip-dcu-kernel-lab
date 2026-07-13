#include <iostream>
#include <vector>
#include <cmath>
#include <cstdlib>

#include <hip/hip_runtime.h>

#define HIP_CHECK(call)                                      \
do                                                           \
{                                                            \
    hipError_t err = (call);                                 \
    if (err != hipSuccess)                                   \
    {                                                        \
        std::cerr                                            \
            << "HIP Error: "                                 \
            << hipGetErrorString(err)                        \
            << " (" << __FILE__                              \
            << ":" << __LINE__ << ")"                        \
            << std::endl;                                    \
        exit(EXIT_FAILURE);                                  \
    }                                                        \
} while (0)

// CPU实现
void vector_add_cpu(
    const float* a,
    const float* b,
    float* c,
    int n);

// GPU实现
void vector_add_gpu(
    const float* d_a,
    const float* d_b,
    float* d_c,
    int n);

int main()
{
    std::cout << "==============================" << std::endl;
    std::cout << "Lesson 004 : Vector Add" << std::endl;
    std::cout << "==============================" << std::endl;

    const int N = 1 << 10;

    // Host Memory
    std::vector<float> h_a(N);
    std::vector<float> h_b(N);
    std::vector<float> h_cpu(N);
    std::vector<float> h_gpu(N);

    // 初始化数据
    for (int i = 0; i < N; i++)
    {
        h_a[i] = static_cast<float>(rand() % 1000) / 100.0f;
        h_b[i] = static_cast<float>(rand() % 1000) / 100.0f;
    }

    // CPU计算
    vector_add_cpu(
        h_a.data(),
        h_b.data(),
        h_cpu.data(),
        N);

    // Device Memory
    float* d_a = nullptr;
    float* d_b = nullptr;
    float* d_c = nullptr;

    HIP_CHECK(hipMalloc(&d_a, N * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_b, N * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_c, N * sizeof(float)));

    // Host -> Device
    HIP_CHECK(
        hipMemcpy(
            d_a,
            h_a.data(),
            N * sizeof(float),
            hipMemcpyHostToDevice));

    HIP_CHECK(
        hipMemcpy(
            d_b,
            h_b.data(),
            N * sizeof(float),
            hipMemcpyHostToDevice));

    // GPU计算
    vector_add_gpu(
        d_a,
        d_b,
        d_c,
        N);

    HIP_CHECK(hipDeviceSynchronize());

    // Device -> Host
    HIP_CHECK(
        hipMemcpy(
            h_gpu.data(),
            d_c,
            N * sizeof(float),
            hipMemcpyDeviceToHost));

    // 验证结果
    bool pass = true;

    for (int i = 0; i < N; i++)
    {
        if (std::abs(h_cpu[i] - h_gpu[i]) > 1e-5f)
        {
            std::cout << "Mismatch at index "
                      << i
                      << std::endl;

            std::cout << "CPU : " << h_cpu[i]
                      << "  GPU : " << h_gpu[i]
                      << std::endl;

            pass = false;
            break;
        }
    }

    if (pass)
    {
        std::cout << "\nPASS!" << std::endl;
    }
    else
    {
        std::cout << "\nFAIL!" << std::endl;
    }

    HIP_CHECK(hipFree(d_a));
    HIP_CHECK(hipFree(d_b));
    HIP_CHECK(hipFree(d_c));

    return pass ? 0 : 1;
}