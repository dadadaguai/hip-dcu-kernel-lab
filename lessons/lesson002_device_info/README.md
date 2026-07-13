# Lesson 002 - Device Info

## 1. 这个算子是干什么的

Device Info 不是算子，而是 GPU 硬件属性查询程序。它列出当前 DCU 设备的关键硬件参数：计算单元（CU）数量、Warp Size、共享内存大小、最大线程数等。这些参数决定了一个 Kernel 应该如何组织线程和内存才能达到最高效率。

## 2. 数学定义

无数学定义。

## 3. CPU Baseline 实现思路

无 CPU 对应实现。本节直接通过 HIP Runtime API 查询设备属性并打印。

## 4. HIP Kernel 实现思路

本节不涉及 Kernel。全部使用 HIP Runtime API 完成：

- `hipGetDeviceCount()` —— 获取可用设备数量
- `hipGetDeviceProperties()` —— 获取指定设备的属性结构体
- `hipSetDevice()` —— 选择当前设备
- 解析 `hipDeviceProp_t` 结构体中的各字段

## 5. 线程如何映射数据

本节不涉及线程映射。

## 6. 测试数据与正确性验证

输出设备属性表，确认设备数量 >= 1 且所有字段均可成功读取。若设备数量为 0 则程序报错退出 —— 说明 HIP Runtime 未正确初始化或无可用 GPU。

## 7. 本节涉及的 HIP 知识点

| 知识点 | 说明 |
|--------|------|
| `hipGetDeviceCount()` | 查询可用 GPU 数量 |
| `hipGetDeviceProperties()` | 获取 `hipDeviceProp_t` 结构体 |
| `hipDeviceProp_t` | 设备属性结构体（含几十个字段） |
| `hipSetDevice()` | 选择目标设备 |
| CU / Warp Size / Shared Memory | GPU 硬件核心概念 |

## 8. 下一节会学什么

Lesson 003（Vector Copy）将学习如何分配 Device 内存、启动多线程 Kernel、以及如何将数据从 Host 拷贝到 Device 再拷贝回来。这是 GPU 编程的核心数据流：Host -> Device -> Kernel -> Host。
