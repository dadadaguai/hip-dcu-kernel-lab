
# 错误问题
## 问题一
[liangjd@login07 lesson005_vector_sub]$ hipcc -O2 cpu_ref.cpp kernel.hip main.cpp -o test
kernel.hip:11:24: error: use of undeclared identifier 'vector'
    hipLaunchKernelGGL(vector, gs, bs, 0, 0, d_a, d_b, d_c);
                       ^
1 error generated when compiling for gfx906.
> 解决办法：函数名写错了，更改即可；同时反映出hip的插件问题，没有提示原有的变量。
# 问题二
[liangjd@login07 lesson005_vector_sub]$ hipcc -O2 cpu_ref.cpp kernel.hip main.cpp -o test
kernel.hip:11:5: error: too few arguments to function call, expected 4, have 3
    hipLaunchKernelGGL(vector_sub_kernel, gs, bs, 0, 0, d_a, d_b, d_c);
    ^~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
/public/software/compiler/rocm/dtk-22.10.1/hip/include/hip/hsa_detail/hip_runtime.h:200:46: note: expanded from macro 'hipLaunchKernelGGL'
#define hipLaunchKernelGGL(kernelName, ...)  hipLaunchKernelGGLInternal((kernelName), __VA_ARGS__)
                                             ^~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
/public/software/compiler/rocm/dtk-22.10.1/hip/include/hip/hsa_detail/hip_runtime.h:197:89: note: expanded from macro 'hipLaunchKernelGGLInternal'
        kernelName<<<(numBlocks), (numThreads), (memPerBlock), (streamId)>>>(__VA_ARGS__);         \
        ~~~~~~~~~~                                                                      ^
kernel.hip:4:17: note: 'vector_sub_kernel' declared here
__global__ void vector_sub_kernel(const float* a, const float* b, float* c, int n) {
                ^
1 error generated when compiling for gfx906.

解决：原有参数里少传了一个n，导致该问题。