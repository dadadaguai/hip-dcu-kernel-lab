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

void swiglu_mlp_cpu(const float* x, const float* W_gate, const float* W_up,
                    const float* W_down, float* output, int M, int d_model, int d_ffn);
void swiglu_mlp_gpu(const float* d_x, const float* d_W_gate, const float* d_W_up,
                    const float* d_W_down, float* d_output,
                    float* d_gate, float* d_up, int M, int d_model, int d_ffn);

int main() {
    std::cout << "==============================" << std::endl;
    std::cout << "Lesson 039 : SwiGLU MLP Block" << std::endl;
    std::cout << "==============================" << std::endl;

    const int M = 4, D_MODEL = 8, D_FFN = 16;
    std::vector<float> h_x(M * D_MODEL), h_wg(D_MODEL * D_FFN), h_wu(D_MODEL * D_FFN), h_wd(D_FFN * D_MODEL);
    std::vector<float> h_cpu(M * D_MODEL), h_gpu(M * D_MODEL);

    for (int i = 0; i < M * D_MODEL; i++) h_x[i] = (rand() % 200 - 100) / 100.0f;
    for (int i = 0; i < D_MODEL * D_FFN; i++) { h_wg[i] = (rand() % 200 - 100) / 200.0f; h_wu[i] = (rand() % 200 - 100) / 200.0f; }
    for (int i = 0; i < D_FFN * D_MODEL; i++) h_wd[i] = (rand() % 200 - 100) / 200.0f;

    swiglu_mlp_cpu(h_x.data(), h_wg.data(), h_wu.data(), h_wd.data(), h_cpu.data(), M, D_MODEL, D_FFN);

    float *d_x, *d_wg, *d_wu, *d_wd, *d_out, *d_gate, *d_up;
    HIP_CHECK(hipMalloc(&d_x, M * D_MODEL * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_wg, D_MODEL * D_FFN * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_wu, D_MODEL * D_FFN * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_wd, D_FFN * D_MODEL * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_out, M * D_MODEL * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_gate, M * D_FFN * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_up, M * D_FFN * sizeof(float)));
    HIP_CHECK(hipMemcpy(d_x, h_x.data(), M * D_MODEL * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_wg, h_wg.data(), D_MODEL * D_FFN * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_wu, h_wu.data(), D_MODEL * D_FFN * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_wd, h_wd.data(), D_FFN * D_MODEL * sizeof(float), hipMemcpyHostToDevice));

    swiglu_mlp_gpu(d_x, d_wg, d_wu, d_wd, d_out, d_gate, d_up, M, D_MODEL, D_FFN);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(h_gpu.data(), d_out, M * D_MODEL * sizeof(float), hipMemcpyDeviceToHost));

    bool pass = true;
    for (int i = 0; i < M * D_MODEL; i++) {
        if (std::abs(h_cpu[i] - h_gpu[i]) > 1e-3f) {
            std::cout << "Mismatch at index " << i << ": cpu=" << h_cpu[i] << " gpu=" << h_gpu[i] << std::endl;
            pass = false;
            break;
        }
    }

    std::cout << (pass ? "\nPASS!" : "\nFAIL!") << std::endl;
    HIP_CHECK(hipFree(d_x)); HIP_CHECK(hipFree(d_wg)); HIP_CHECK(hipFree(d_wu));
    HIP_CHECK(hipFree(d_wd)); HIP_CHECK(hipFree(d_out));
    HIP_CHECK(hipFree(d_gate)); HIP_CHECK(hipFree(d_up));
    return pass ? 0 : 1;
}
