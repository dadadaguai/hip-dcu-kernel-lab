# Lesson 003 - Vector Copy

## 1. 这个算子是干什么的

Vector Copy（向量拷贝）是最简单的 GPU Kernel，它将一个数组的元素从 Device 内存的源位置复制到目标位置。虽然这个操作可以由 `hipMemcpy` 完成，但在 Kernel 中实现 Vector Copy 是学习 GPU 线程模型最自然的起点 —— 每个线程负责一个元素的拷贝，线程数量就是元素数量。

## 2. 数学定义

$$dst[i] = src[i] \quad \text{for} \quad i = 0, 1, \dots, n-1$$

- 输入：`src` 数组（长度 n）
- 输出：`dst` 数组（长度 n），`dst[i] == src[i]` 对所有 i 成立

## 3. CPU Baseline 实现思路

一个简单的 for 循环：

```cpp
for (int i = 0; i < n; ++i) {
    dst[i] = src[i];
}
```

复杂度 O(n)，内存连续访问，CPU cache 友好。

## 4. HIP Kernel 实现思路

核心思想：让 GPU 的 n 个线程并行执行拷贝，每个线程只负责一个元素。

- 用 `idx = blockIdx.x * blockDim.x + threadIdx.x` 计算全局线程索引
- 用 `if (idx < n)` 做边界保护，防止越界访存
- 每个线程执行 `dst[idx] = src[idx]`

Grid/Block 的组织方式：

- `block_size = 256`（典型值，应为 Warp Size 的整数倍）
- `grid_size = ceil(n / block_size)`

## 5. 线程如何映射数据

```
元素:     [0] [1] [2] [3] ... [255]   [256] [257] ... [511]
线程:  线程0 线程1 线程2 线程3 ... 线程255 线程0  线程1  ... 线程255
Block:  |________ Block 0 _________|  |_______ Block 1 _______|
```

$$
\text{global\_idx} = \text{blockIdx.x} \times \text{blockDim.x} + \text{threadIdx.x}
$$

每个线程处理一个元素。Block 0 的 256 个线程处理前 256 个元素，Block 1 处理接下来的 256 个元素，以此类推。

## 6. 测试数据与正确性验证

- 生成 n = 1,048,576 (1M) 个随机浮点数
- CPU 端拷贝：`std::memcpy`
- GPU 端拷贝：通过 Kernel 执行
- 将 GPU 结果拷回 Host，用 `compare()` 逐元素比较

## 7. 本节涉及的 HIP 知识点

| 知识点 | 说明 |
|--------|------|
| `threadIdx.x` | Block 内线程索引（范围 0 ~ blockDim.x-1） |
| `blockIdx.x` | Grid 内 Block 索引（范围 0 ~ gridDim.x-1） |
| `blockDim.x` | 每个 Block 的线程数 |
| `gridDim.x` | Grid 的 Block 数 |
| `hipMalloc` | 在 Device 上分配线性内存 |
| `hipMemcpy` | Host <-> Device 数据拷贝 |
| `hipFree` | 释放 Device 内存 |
| 边界保护 `if (idx < n)` | 防止线程索引超出数组范围 |
| Grid/Block 维度计算 | `ceil(n / block_size)` |

## 8. 下一节会学什么

Lesson 004（Vector Add）将使用两个输入和一个输出，在 GPU 上实现逐元素加法。这是第一个真正做"计算"（而非拷贝）的 Kernel，也是所有逐元素算子的基础模板。
