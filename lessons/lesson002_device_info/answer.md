# Lesson 002 踩坑笔记

## 为什么 `hipGetDeviceProperties` 返回的值和文档不一样？

不同型号的 DCU 硬件参数不同。例如 MI100 和 MI250X 的 CU 数量、Warp Size、共享内存大小都可能不同。Kernel 设计应该查询实际值，而非硬编码假设。

## 为什么 `totalGlobalMem` 的单位是字节？

HIP 和 CUDA API 的内存大小单位都是字节（bytes），与系统 API 保持一致。在线程块大小和共享内存分配时尤其要注意单位换算。

## Warp Size 为什么重要？

Warp 是 GPU 硬件调度的最小单元（通常是 64 线程，AMD GPU 的 Wavefront 是 64）。Kernel 的 Block Size 应该是 Warp Size 的整数倍，否则会有线程浪费。

## 共享内存为什么是限制因素？

共享内存 per Block 的大小决定了每个 Block 能容纳多少数据在片上。若共享内存不足，Kernel 会 fallback 到 Global Memory，性能下降一个数量级以上。
