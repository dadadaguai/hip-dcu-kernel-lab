# HIP/DCU Kernel Lab

面向 AMD DCU（ROCm/HIP）平台的 GPU 并行编程学习仓库。

**目标：成为会写 DCU Kernel 的人。**

本仓库是一套系统化的 HIP Kernel 学习教材与可运行代码库，覆盖从 Vector 算子到 Transformer 算子的完整路线。每个 Lesson 既是可编译运行的代码，也是一篇自包含的学习材料。

## 项目结构

```
hip-dcu-kernel-lab/
├── CMakeLists.txt                  # 总工程 CMake
├── README.md                       # 本文件
├── docs/                           # 学习文档
├── include/                        # 公共头文件（所有 Lesson 共享）
│   ├── common.h                    # 通用宏 / 函数
│   ├── timer.h                     # CPU Timer + GPU Event Timer
│   ├── check.h                     # HIP 错误检查宏
│   ├── random.h                    # 随机数据生成
│   ├── compare.h                   # CPU/GPU 结果比较
│   └── tensor.h                    # 轻量级 Tensor 结构
├── scripts/
│   ├── build.sh                    # 编译（单 Lesson 或全部）
│   ├── run.sh                      # 运行
│   └── clean.sh                    # 清理
├── data/                           # 测试数据 / benchmark 数据
├── lessons/                        # 所有 Lesson
│   ├── lesson001_hello_hip/
│   ├── lesson002_device_info/
│   ├── lesson003_vector_copy/
│   └── ...
├── benchmark/                      # 性能 benchmark
├── test/                           # 单元测试
└── build/                          # 编译输出（.gitignore）
```

## 快速开始

### 环境要求

- AMD ROCm 5.x+ / HIP SDK
- CMake >= 3.21
- C++17 编译器

### 编译并运行

```bash
# 编译全部 Lesson
./scripts/build.sh

# 编译单个 Lesson
./scripts/build.sh lesson001_hello_hip

# 运行单个 Lesson
./scripts/run.sh lesson001_hello_hip

# 清理编译产物
./scripts/clean.sh
```

## 学习路线

### Level 0：HIP 基础

| Lesson | 算子 | 学习内容 |
|--------|------|---------|
| 001 | Hello HIP | 第一个 HIP 程序，编译、运行、Kernel 启动 |
| 002 | Device Info | 获取 GPU 属性（CU 数量、Warp 大小、共享内存等） |
| 003 | Vector Copy | 线程索引、内存分配与拷贝 |

### Level 1：Vector 算子

| Lesson | 算子 | 描述 |
|--------|------|------|
| 004 | Vector Add | 两个向量逐元素相加 |
| 005 | Vector Sub | 逐元素减法 |
| 006 | Vector Mul | 逐元素乘法 |
| 007 | Vector Div | 逐元素除法 |
| 008 | Scale | 所有元素乘一个常数 |
| 009 | AXPY | BLAS Level1：y = alpha*x + y |
| 010 | Square | 元素平方 |
| 011 | Abs | 绝对值 |
| 012 | Clamp | 限制到指定范围 |
| 013 | Exp | 指数函数 |
| 014 | Log | 对数 |
| 015 | Sqrt | 平方根 |
| 016 | Sin | 正弦 |
| 017 | Cos | 余弦 |

### Level 2：激活函数

| Lesson | 算子 | 描述 |
|--------|------|------|
| 018 | ReLU | 负数置零 |
| 019 | ReLU6 | 限制到 [0,6] |
| 020 | LeakyReLU | 负数保留斜率 |
| 021 | Sigmoid | S 形激活 |
| 022 | Tanh | 双曲正切 |
| 023 | Softplus | 平滑 ReLU |
| 024 | HardSigmoid | 线性近似 Sigmoid |
| 025 | HardSwish | MobileNet 常用激活 |
| 026 | Swish | x * sigmoid(x) |
| 027 | Mish | 现代激活函数 |

### Level 3：二维矩阵

| Lesson | 算子 | 描述 |
|--------|------|------|
| 028 | Matrix Copy | 二维复制 |
| 029 | Matrix Add | 二维加法 |
| 030 | Matrix Sub | 二维减法 |
| 031 | Matrix Mul Elementwise | 逐元素乘法 |
| 032 | Transpose | 矩阵转置 |
| 033 | Rotate90 | 旋转 90 度 |
| 034 | Flip Horizontal | 水平翻转 |
| 035 | Flip Vertical | 垂直翻转 |
| 036 | Padding | 矩阵边界填充 |
| 037 | Crop | 裁剪 |

### Level 4：Reduction

| Lesson | 算子 | 描述 |
|--------|------|------|
| 038 | Sum | 所有元素求和 |
| 039 | Mean | 平均值 |
| 040 | Max | 最大值 |
| 041 | Min | 最小值 |
| 042 | Variance | 方差 |
| 043 | L2Norm | 欧几里得范数 |
| 044 | ArgMax | 最大值索引 |
| 045 | ArgMin | 最小值索引 |
| 046 | Histogram | 统计频次 |
| 047 | Prefix Sum | 前缀和（Scan） |

### Level 5：Tensor 操作

| Lesson | 算子 | 描述 |
|--------|------|------|
| 048 | Reshape | 修改形状，不改数据 |
| 049 | Flatten | 展平 |
| 050 | Broadcast | 广播 |
| 051 | Concat | 拼接 |
| 052 | Split | 拆分 |
| 053 | Slice | 切片 |
| 054 | Gather | 索引读取 |
| 055 | Scatter | 索引写入 |
| 056 | Permute | 维度交换 |
| 057 | Expand | 扩展维度 |

### Level 6：BLAS

| Lesson | 算子 | 描述 |
|--------|------|------|
| 058 | Dot | 点积 |
| 059 | Outer Product | 外积 |
| 060 | GEMV | 矩阵乘向量 |
| 061 | Small GEMM | 16x16 矩阵乘 |
| 062 | General GEMM | 任意大小矩阵乘 |
| 063 | Batched GEMM | 批量矩阵乘 |

### Level 7：CNN 算子

| Lesson | 算子 | 描述 |
|--------|------|------|
| 064 | BiasAdd | 偏置加法 |
| 065 | MaxPool | 最大池化 |
| 066 | AvgPool | 平均池化 |
| 067 | GlobalAvgPool | 全局平均池化 |
| 068 | Conv1D | 一维卷积 |
| 069 | Conv2D Baseline | 二维卷积（最基础版本） |
| 070 | DepthwiseConv | 深度卷积 |
| 071 | GroupConv | 分组卷积 |
| 072 | BatchNorm | 批归一化 |
| 073 | LayerNorm | 层归一化 |
| 074 | GroupNorm | 组归一化 |

### Level 8：Transformer

| Lesson | 算子 | 描述 |
|--------|------|------|
| 075 | Embedding | 查表嵌入 |
| 076 | RoPE | 旋转位置编码 |
| 077 | RMSNorm | RMS 归一化 |
| 078 | Softmax | Softmax |
| 079 | Attention Score | 计算 Q * K^T |
| 080 | Attention Output | 计算 P * V |
| 081 | Self Attention | 完整自注意力 |
| 082 | MLP | Transformer 前馈网络 |

## 每个 Lesson 的结构

```
lessonXXX_name/
├── README.md          # 8 节学习材料
├── CMakeLists.txt     # 编译配置
├── main.cpp           # 主流程（生成数据 -> CPU -> GPU -> 比较 -> PASS）
├── kernel.hip         # HIP Kernel 实现
├── cpu_ref.cpp        # CPU 参考实现
└── answer.md          # 踩坑笔记 / 学习心得
```

每篇 README.md 包含：
1. 这个算子是干什么的（应用场景）
2. 数学定义（公式和输入输出）
3. CPU Baseline 实现思路
4. HIP Kernel 实现思路
5. 线程如何映射数据（哪个线程负责哪个元素）
6. 测试数据与正确性验证
7. 本节涉及的 HIP 知识点
8. 下一节会学什么，以及这个算子和下一节的联系

## 备注

本项目既可当作 HIP/DCU 学习材料，也可作为：
- MIOpen 源码阅读配套仓库
- 算子优化参考实现
- AI 编译器学习素材
- ONNX 算子实现参考
- 面试作品
