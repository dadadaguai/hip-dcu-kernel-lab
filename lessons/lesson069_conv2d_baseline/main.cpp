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

// TODO: 声明函数
// void conv2d_baseline_cpu(/* ... */);
// void conv2d_baseline_gpu(/* ... */);

int main() {
    std::cout << "=== Lesson 069: Conv2D Baseline ===\n\n";

    // TODO: 实现测试流程
    // 1. 生成测试数据
    // 2. CPU 基准
    // 3. GPU 计算
    // 4. 比较结果

    std::cout << "\n=== Done ===" << std::endl;
    return 0;
}
