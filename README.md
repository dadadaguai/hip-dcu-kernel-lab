# HIP/DCU Kernel 练习

专注 HIP Kernel 编写的练习项目。

## 项目结构

```
lessons/                        # 所有练习
├── _template/                  # 新练习模板
├── lesson001_hello_hip/
├── lesson002_device_info/
├── lesson003_vector_copy/
├── lesson004_vector_add/
├── lesson005_vector_sub/
├── lesson006_vector_mul/
├── lesson007_vector_div/
├── lesson008_scale/
├── lesson009_axpy/
├── lesson010_square/
├── lesson011_abs/
├── lesson012_clamp/
├── lesson013_exp/
├── lesson014_log/
├── lesson015_sqrt/
├── lesson016_sin/
├── lesson017_cos/
├── lesson018_relu/
├── lesson019_relu6/
├── lesson020_leakyrelu/
├── lesson021_sigmoid/
├── lesson022_tanh/
├── lesson023_softplus/
├── lesson024_hardsigmoid/
├── lesson025_hardswish/
├── lesson026_swish/
├── lesson027_mish/
├── lesson028_matrix_copy/
├── lesson029_matrix_add/
├── lesson030_matrix_sub/
├── lesson031_matrix_mul_elementwise/
├── lesson032_transpose/
├── lesson033_rotate90/
├── lesson034_flip_horizontal/
├── lesson035_flip_vertical/
├── lesson036_padding/
├── lesson037_crop/
├── lesson038_sum/
├── lesson039_mean/
├── lesson040_max/
├── lesson041_min/
├── lesson042_variance/
├── lesson043_l2norm/
├── lesson044_argmax/
├── lesson045_argmin/
├── lesson046_histogram/
├── lesson047_prefix_sum/
├── lesson048_reshape/
├── lesson049_flatten/
├── lesson050_broadcast/
├── lesson051_concat/
├── lesson052_split/
├── lesson053_slice/
├── lesson054_gather/
├── lesson055_scatter/
├── lesson056_permute/
├── lesson057_expand/
├── lesson058_dot/
├── lesson059_outer_product/
├── lesson060_gemv/
├── lesson061_small_gemm/
├── lesson062_general_gemm/
├── lesson063_batched_gemm/
├── lesson064_biasadd/
├── lesson065_maxpool/
├── lesson066_avgpool/
├── lesson067_globalavgpool/
├── lesson068_conv1d/
├── lesson069_conv2d_baseline/
├── lesson070_depthwiseconv/
├── lesson071_groupconv/
├── lesson072_batchnorm/
├── lesson073_layernorm/
├── lesson074_groupnorm/
├── lesson075_embedding/
├── lesson076_rope/
├── lesson077_rmsnorm/
├── lesson078_softmax/
├── lesson079_attention_score/
├── lesson080_attention_output/
├── lesson081_self_attention/
└── lesson082_mlp/
```

## 使用方法

1. 复制 `_template` 创建新的练习
2. 编写你的 kernel 代码
3. 使用 hipcc 手动编译和运行

例如：

```bash
# 复制模板
cp -r lessons/_template lessons/lessonXXX_your_kernel_name

# 编写代码后，手动编译
hipcc -o lessonXXX_your_kernel_name main.cpp kernel.hip

# 运行
./lessonXXX_your_kernel_name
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
