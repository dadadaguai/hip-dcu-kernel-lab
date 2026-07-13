#include "common.h"
#include "check.h"
#include "random.h"
#include "compare.h"
#include "timer.h"

void vector_copy_gpu(const float* d_src, float* d_dst, int n, int block_size = 256);
void vector_copy_cpu(const float* src, float* dst, int n);

int main() {
    std::cout << "=== Lesson 003: Vector Copy ===\n\n";

    const int N = 1 << 20; // 1M elements

    // 1. Generate random input data
    std::cout << "Generating " << N << " random floats...\n";
    auto h_src = random_float(N, -1.f, 1.f);
    std::vector<float> h_dst_gpu(N), h_dst_cpu(N);

    // 2. CPU baseline
    std::cout << "Running CPU baseline...\n";
    CpuTimer cpu_timer;
    cpu_timer.start();
    vector_copy_cpu(h_src.data(), h_dst_cpu.data(), N);
    cpu_timer.stop();
    cpu_timer.print("CPU");

    // 3. GPU: allocate device memory
    float *d_src = nullptr, *d_dst = nullptr;
    HIP_CHECK(hipMalloc(&d_src, N * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_dst, N * sizeof(float)));

    // 4. GPU: copy host -> device
    HIP_CHECK(hipMemcpy(d_src, h_src.data(), N * sizeof(float), hipMemcpyHostToDevice));

    // 5. GPU: launch kernel
    GpuTimer gpu_timer;
    gpu_timer.start();
    vector_copy_gpu(d_src, d_dst, N);
    HIP_CHECK_KERNEL();
    gpu_timer.stop();
    gpu_timer.print("GPU");

    // 6. GPU: copy device -> host
    HIP_CHECK(hipMemcpy(h_dst_gpu.data(), d_dst, N * sizeof(float), hipMemcpyDeviceToHost));

    // 7. Free device memory
    HIP_CHECK(hipFree(d_src));
    HIP_CHECK(hipFree(d_dst));

    // 8. Compare
    std::cout << "\nComparing CPU vs GPU...\n";
    bool ok = compare_and_report(h_dst_cpu.data(), h_dst_gpu.data(), N, "VectorCopy");

    std::cout << "\n=== " << (ok ? "PASS" : "FAIL") << " ===" << std::endl;
    return ok ? 0 : 1;
}
