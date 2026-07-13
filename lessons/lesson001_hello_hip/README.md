# Lesson 001 - Hello HIP

## 1. 这个算子是干什么的

Hello HIP 不是"算子"，而是 GPU 编程的入口程序。它的作用是验证 HIP 开发环境是否正确配置 —— 包括编译器、HIP Runtime、GPU 驱动是否就绪。在 DCU 平台上，这是确认 ROCm 环境可用的第一个检查点。

## 2. 数学定义

无数学定义。这是一个纯流程验证程序。

## 3. CPU Baseline 实现思路

CPU 端输出一段验证文本，用于和 GPU 端输出对比，确认程序走通了完整流程。

## 4. HIP Kernel 实现思路

- 定义 `__global__` 函数（Kernel）
- 使用 `hello_from_gpu<<<1, 1>>>()` 语法启动 Kernel（1 个 Block，1 个 Thread）
- 在 Kernel 中用 `printf` 输出文本（HIP 支持 Kernel 内 printf）
- Host 端调用 `hipDeviceSynchronize()` 等待 GPU 完成

## 5. 线程如何映射数据

本节不涉及数据映射 —— 只有 1 个 Block，1 个 Thread，仅输出一段文本。

## 6. 测试数据与正确性验证

输出内容即为验证依据。GPU 打印 "Hello from HIP Kernel!"，CPU 打印 "Hello from CPU!"，两者都出现则表示程序运行正常。

## 7. 本节涉及的 HIP 知识点

| 知识点 | 说明 |
|--------|------|
| `__global__` | 声明 GPU Kernel 函数，从 Host 调用、在 Device 执行 |
| `<<<blocks, threads>>>` | Kernel 启动语法（Chevron Syntax） |
| `hipDeviceSynchronize()` | 阻塞 Host 直到 GPU 完成所有任务 |
| `hipSetDevice()` | 选择目标 GPU 设备（仅多 GPU 环境需要） |
| `printf` in Kernel | HIP 支持在 Kernel 内使用 printf |

## 8. 下一节会学什么

Lesson 002（Device Info）将查询 GPU 硬件属性 —— CU 数量、Warp Size、共享内存大小、最大线程数等。了解这些参数是设计高效 Kernel 的前提。
