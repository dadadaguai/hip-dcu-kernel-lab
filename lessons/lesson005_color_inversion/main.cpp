#include <iostream>
#include <vector>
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

void color_inversion_cpu(unsigned char* image, int width, int height);
void color_inversion_gpu(unsigned char* d_image, int width, int height);

int main() {
    std::cout << "==============================" << std::endl;
    std::cout << "Lesson 005 : Color Inversion" << std::endl;
    std::cout << "==============================" << std::endl;

    const int W = 256, H = 256;
    const int total = W * H * 4;
    std::vector<unsigned char> h_img(total), h_cpu(total), h_gpu(total);

    for (int i = 0; i < total; i++) h_img[i] = rand() % 256;
    h_cpu = h_img;
    h_gpu = h_img;

    color_inversion_cpu(h_cpu.data(), W, H);

    unsigned char* d_img;
    HIP_CHECK(hipMalloc(&d_img, total));
    HIP_CHECK(hipMemcpy(d_img, h_gpu.data(), total, hipMemcpyHostToDevice));

    color_inversion_gpu(d_img, W, H);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(h_gpu.data(), d_img, total, hipMemcpyDeviceToHost));

    bool pass = true;
    for (int i = 0; i < total; i++) {
        if (h_cpu[i] != h_gpu[i]) {
            std::cout << "Mismatch at index " << i << std::endl;
            pass = false;
            break;
        }
    }

    std::cout << (pass ? "\nPASS!" : "\nFAIL!") << std::endl;
    HIP_CHECK(hipFree(d_img));
    return pass ? 0 : 1;
}
