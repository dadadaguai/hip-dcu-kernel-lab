# HIP/DCU Kernel 练习

基于 HIP 的 GPU Kernel 编写练习，共 79 题，由浅入深。

## 快速开始

```bash
cd lessons/lesson005_color_inversion
hipcc -o test main.cpp kernel.hip
./test
```

## 每个练习包含

| 文件 | 说明 |
|------|------|
| `answer.md` | 题目描述 |
| `kernel.hip` | GPU kernel 框架（取消注释并实现） |
| `cpu_ref.cpp` | CPU 参考实现 |
| `main.cpp` | 测试程序（自动验证 PASS/FAIL） |

## 难度分布

| 范围 | 难度 | 内容 |
|------|------|------|
| 001–004 | 入门 | HIP 基础（Hello HIP、设备信息、向量拷贝/加法） |
| 005–022 | Easy | 逐元素运算、激活函数、矩阵基础、简单卷积 |
| 023–079 | Medium | 归约、GEMM、注意力机制、量化、SSM、FFT 等 |

## 编译方式

```bash
hipcc -o <可执行文件名> main.cpp kernel.hip
```
