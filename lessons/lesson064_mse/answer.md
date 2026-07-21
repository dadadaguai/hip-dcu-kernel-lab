# Mean Squared Error (均方误差)

## 题目描述
实现GPU程序计算预测值和目标值之间的均方误差(MSE)。给定两个等长数组predictions和targets，计算：

MSE = (1/N) × Σ(i=1..N) (predictions_i - targets_i)²

其中N是每个数组的元素数量。

## 实现要求
- 实现 `solve(predictions, targets, mse, N)` 函数
- 不改变函数签名，不使用外部库
- 最终结果存入mse变量
- 需要使用并行归约

## 示例
```
输入: predictions = [1.0, 2.0, 3.0, 4.0]
      targets = [1.5, 2.5, 3.5, 4.5]
输出: mse = 0.25

输入: predictions = [10.0, 20.0, 30.0]
      targets = [12.0, 18.0, 33.0]
输出: mse = 5.67
```

## 约束条件
- 1 ≤ N ≤ 100,000,000
- -1000.0 ≤ predictions[i], targets[i] ≤ 1000.0
- 性能测试使用 N=50,000,000
