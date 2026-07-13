# Lesson 003 踩坑笔记

## 为什么要写 `if (idx < n)`？

当 n 不是 block_size 的整数倍时，最后一个 Block 会有多余的线程没有对应数据。如果不做边界检查，这些线程会访问越界内存，导致程序崩溃或静默错误。

例如：n = 1000, block_size = 256
- Block 0: 线程 0-255 负责元素 0-255 ✓
- Block 1: 线程 0-255 负责元素 256-511 ✓
- Block 2: 线程 0-255 负责元素 512-767 ✓
- Block 3: 线程 0-255 负责元素 768-1023，但只有元素 768-999 存在！
  - 线程 232-255 (idx=1000-1023) 越界，`if (idx < n)` 保护了它们

## 为什么 blockDim 不能太小？

如果 blockDim = 1，整个 Kernel 只有一个线程在工作，完全丧失并行性。如果 blockDim = 32（非 Warp Size 整数倍），会有 Warp 内有空闲线程，资源利用率下降。

AMD GPU 的 Wavefront 是 64，所以 blockDim 应该是 64 的倍数（64, 128, 256, 512）。

## 为什么 Memcpy 方向不能写错？

`hipMemcpy` 的方向决定了数据流向：

- `hipMemcpyHostToDevice`：Host -> Device（输入数据送入 GPU）
- `hipMemcpyDeviceToHost`：Device -> Host（计算结果取回 CPU）

方向写反会导致段错误或 `hipErrorInvalidValue`。HIP Runtime 不会自动推断方向，必须显式指定。

## 为什么 Kernel 以外使用 `hipMemcpy` 而不是在 Kernel 里直接访问 Host 内存？

Device 端不能直接访问 Host 端内存（除非使用 Unified Memory / Managed Memory）。所有 GPU Kernel 操作的对象必须是 Device 内存（通过 `hipMalloc` 分配的指针）。

## 为什么数据量较小时 GPU 反而比 CPU 慢？

Kernel 启动有固定开销（一般几微秒到几十微秒），小数据量时 Kernel 启动开销占比高。n 较小时（如几百个元素），CPU 的简单 for 循环通常比 GPU 快。只有当 n 大到足以让 GPU 并行性发挥优势时，GPU 才有加速效果。

## 为什么 `hipDeviceSynchronize()` 在性能测量中很重要？

Kernel 启动是异步的 —— `<<<...>>>` 语法只是将任务提交到 GPU 的命令队列，不等任务完成就立即返回。如果不调用 `hipDeviceSynchronize()`，计时器会在 Kernel 还没执行完时就停止，得到明显偏低的虚假结果。

本节使用 `GpuTimer`（基于 `hipEvent`）自动处理同步，无需手动调用。
