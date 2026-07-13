#include <hip/hip_runtime.h>
#include <iostream>

__global__ void hello_kernel() {
    printf("Hello from HIP Kernel! (threadId=%d, blockId=%d)\n",
           threadIdx.x, blockIdx.x);
}

void hello_from_gpu() {
    hello_kernel<<<1, 1>>>();
    hipDeviceSynchronize();
}
