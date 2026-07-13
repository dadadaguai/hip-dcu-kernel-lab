# Lesson 001 踩坑笔记

## 为什么 Kernel 不打印？

1. 忘了调用 `hipDeviceSynchronize()` —— Host 线程在 GPU 还没执行完时就退出了，导致 stdout buffer 没来得及 flush。
2. 编译时没有正确链接 HIP runtime —— 确认 CMakeLists.txt 中 `LANGUAGES CXX HIP`。

## 为什么 `<<<...>>>` 语法报错？

确认文件扩展名为 `.hip`（而不是 `.cpp`）。CMake 会根据文件扩展名选择编译器 —— `.hip` 文件由 `hipcc` 编译。

## 为什么 ROCm 环境下编译失败？

确保 `hipcc` 在 PATH 中（`/opt/rocm/bin/hipcc`）。如果找不到 HIP package，CMake 报错 `FindHIP.cmake` not found，需要设置 `-DCMAKE_PREFIX_PATH=/opt/rocm`。
