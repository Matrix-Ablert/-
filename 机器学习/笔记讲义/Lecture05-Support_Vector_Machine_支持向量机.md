# Lecture 05：支持向量机 (Support Vector Machines)

> **课程信息**：中山大学《机器学习》（Machine Learning）｜授课教师：苏勤亮（Qinliang Su）｜原课件：[`Lecture5-Support Vector Machine.pdf`](../课件/苏勤亮PPT/Lecture5-Support%20Vector%20Machine.pdf)｜日期：`10/10/24`｜总页数：`48` 页

## 课程大纲 (Outline) `[P.1-2]`

1. 线性分类器的决策边界 (Decision Boundaries of Linear Classifiers)
2. 线性最大间隔分类器 (Linear Maximum-Margin Classifier)
3. 软间隔线性最大间隔分类器 (Soft Linear Maximum-Margin Classifier)
4. 支持向量机 (Support Vector Machine)
5. 与逻辑回归的关系 (Relation to Logistic Regression)

---

## 一、线性分类器的决策边界 (Decision Boundaries of Linear Classifiers) `[P.3]`

### 1.1 线性分类器中的决策边界 (Decision Boundaries in Linear Classifiers) `[P.3]`

- 在线性分类器中，**决策边界 (Decision Boundary)** 始终是一个**超平面 (Hyperplane)**。训练目标是找到能够将不同类别样本分开的超平面。

![线性分类器决策边界超平面示意图](assets/Lecture05/p03_linear_boundary.png)
*图：二维特征空间中分隔两类样本的线性决策边界超平面 `[P.3]`*

- **逻辑回归 (Logistic Regression)**：通过最小化**交叉熵损失 (Cross-Entropy Loss)** 来确定决策边界超平面：

$$
L(\boldsymbol{w}, b) = -y \log\bigl(\sigma(\boldsymbol{w}^T\boldsymbol{x} + b)\bigr) - (1 - y)\log\bigl(1 - \sigma(\boldsymbol{w}^T\boldsymbol{x} + b)\bigr)
$$

### 1.2 超平面的几何性质 `[P.4]`

- 给定最优参数 $\boldsymbol{w}^*$ 和 $b^*$，决策超平面由满足以下条件的点 $\boldsymbol{x}$ 组成：

$$
\left\{\boldsymbol{x} \mid \boldsymbol{w}^{*T}\boldsymbol{x} + b^* = 0\right\}
$$

![超平面法向量与原点到超平面距离示意图](assets/Lecture05/p04_hyperplane_distance.png)
*图：超平面与法向量 $\boldsymbol{w}^*$ 垂直，且原点到超平面的有符号距离为 $-\frac{b^*}{\|\boldsymbol{w}^*\|}$ `[P.4]`*

1. 该超平面与向量 $\boldsymbol{w}^*$ **垂直 (perpendicular)**；
2. 原点到该超平面的距离为 $-\dfrac{b^*}{\|\boldsymbol{w}^*\|}$。

> **原课件注**：严谨而言，沿 $\boldsymbol{w}^*$ 方向的有符号投影距离为 $-\dfrac{b^*}{\|\boldsymbol{w}^*\|}$，欧氏距离为其绝对值 $\dfrac{|b^*|}{\|\boldsymbol{w}^*\|}$；图中情形满足 $b^* < 0$，故 $-\dfrac{b^*}{\|\boldsymbol{w}^*\|} > 0$。

### 1.3 理想分类器 (Ideal Classifier) `[P.5]`

- 理想分类器通过最小化误分类损失来确定超平面：

$$
L(\boldsymbol{w}, b) = \sum_{\ell=1}^{N} e\!\left(y^{(\ell)}\bigl(\boldsymbol{w}^T\boldsymbol{x}^{(\ell)} + b\bigr)\right)
$$

- **核心含义**：$L(\boldsymbol{w}, b)$ 表示**误分类样本的数量**。
  - 标签取值为 $y \in \{-1, 1\}$；
  - 0-1 阶跃误差函数定义为：

$$
e(z) = \begin{cases} 0, & \text{if } z \ge 0 \\ 1, & \text{otherwise} \end{cases}
$$

> **原课件注**：原课件 p.5 正文将 $e(z) = 1$ 误写为 `E[z] = 1`（应为小写误差函数 $e(z) = 1$）。

![0-1阶跃损失函数曲线](assets/Lecture05/p05_step_loss.png)
*图：理想分类器的阶跃损失函数 $e(z)$ 图像 `[P.5]`*

### 1.4 线性可分情形下解的不唯一性 `[P.6]`

- 若训练样本**线性可分 (Linearly Separable)**，则存在**无数个**理想分类器（对应不同的 $\boldsymbol{w}^*$ 与 $b^*$）。
- 每一组 $(\boldsymbol{w}^*, b^*)$ 都对应一条分隔超平面。

![多条均能使零一损失降为零的超平面](assets/Lecture05/p06_multiple_hyperplanes.png)
*图：线性可分数据上存在多条实现零训练误差的分隔超平面 `[P.6]`*

> **核心结论**：上述所有超平面都可以将训练损失降为零。

### 1.5 哪一个超平面是最优的？ (Which Hyperplane is the Best?) `[P.7-8]`

- 从最小化**交叉熵损失**视角得到的最优超平面 `[P.7]`：

![交叉熵损失视角下的最优超平面](assets/Lecture05/p07_ce_hyperplane.png)
*图：最小化交叉熵损失得到的决策超平面 `[P.7]`*

- 从最小化**误分类样本数**视角得到的最优超平面（不唯一） `[P.7]`：

![误分类样本数最小化视角下的多个超平面](assets/Lecture05/p07_zero_loss_hyperplanes.png)
*图：最小化误分类样本数可得到多条超平面 `[P.7]`*

- 上述超平面都是在**训练样本 (training samples)** 上评估的；而我们真正关心的是模型在**（未见过的）测试数据 (unseen test data)** 上的性能 `[P.8]`。
- 直觉上，下图中哪一条超平面（红色 vs. 绿色）更可能在测试数据上取得更好的表现？显然，远离两侧样本、留有更宽安全缓冲带的红色超平面泛化直觉更好 `[P.8]`。

![不同超平面泛化能力直觉对比图](assets/Lecture05/p08_generalization_compare.png)
*图：两条零训练误差超平面（红线与绿线）的泛化直觉对比 `[P.8]`*

---

## 二、线性最大间隔分类器 (Linear Maximum-Margin Classifier) `[P.9]`

### 2.1 最大间隔目标 (The Maximum-Margin Objective) `[P.10]`

- 为了在未见数据上取得良好表现，直观思路是**找到一个尽可能增大间隔 (Margin) 的超平面**。

![最大间隔超平面示意图](assets/Lecture05/p10_max_margin_objective.png)
*图：最大化两类样本到决策超平面之间间隔的示意图 `[P.10]`*

> **核心结论**：当间隔较大时，可以预期一个未见过的测试样本有更高的概率被正确分类。

### 2.2 如何表示间隔？ (How to Represent the Margin?) `[P.11-13]`

#### 样本到超平面的向量分解 `[P.11]`

- 考虑样本 $\boldsymbol{x}$ 到超平面 $\mathcal{H}$ 的距离，记 $h(\boldsymbol{x}) = \boldsymbol{w}^T\boldsymbol{x} + b$。
- 每个样本向量 $\boldsymbol{x}$ 都可以正交分解为：

$$
\boldsymbol{x} = \boldsymbol{m}_1 + \boldsymbol{m}_2
$$

  - $\boldsymbol{m}_1$ 位于超平面 $\mathcal{H}$ 上，即 $\boldsymbol{w}^T\boldsymbol{m}_1 + b = 0$；
  - $\boldsymbol{m}_2 \perp \mathcal{H}$ 且 $\boldsymbol{m}_2 \parallel \boldsymbol{w}$。

![正侧样本到超平面的向量分解示意图](assets/Lecture05/p11_vector_decomposition.png)
*图：样本 $\boldsymbol{x}$ 分解为超平面内向量 $\boldsymbol{m}_1$ 与法向分量 $\boldsymbol{m}_2$ `[P.11]`*

- 因此有：

$$
\boldsymbol{w}^T\boldsymbol{x} + b = \boldsymbol{w}^T(\boldsymbol{m}_1 + \boldsymbol{m}_2) + b = \boldsymbol{w}^T\boldsymbol{m}_2 = h(\boldsymbol{x})
$$

- 由于 $\boldsymbol{m}_2 \parallel \boldsymbol{w}$，可写成：

$$
\boldsymbol{m}_2 = \gamma \cdot \frac{\boldsymbol{w}}{\|\boldsymbol{w}\|}
$$

  其中 $|\gamma|$ 表示向量 $\boldsymbol{m}_2$ 的长度。

#### 几何间隔公式推导 `[P.12]`

- 将 $\boldsymbol{m}_2 = \gamma \cdot \dfrac{\boldsymbol{w}}{\|\boldsymbol{w}\|}$ 代入 $h(\boldsymbol{x}) = \boldsymbol{w}^T\boldsymbol{m}_2$，得：

$$
h(\boldsymbol{x}) = \gamma \cdot \frac{\boldsymbol{w}^T\boldsymbol{w}}{\|\boldsymbol{w}\|} \implies \gamma = \frac{h(\boldsymbol{x})}{\|\boldsymbol{w}\|}
$$

- 位于超平面上侧（$h(\boldsymbol{x}) > 0$）的样本到超平面的距离为 $\dfrac{h(\boldsymbol{x})}{\|\boldsymbol{w}\|}$；
- 位于超平面下侧（$h(\boldsymbol{x}) < 0$）的样本到超平面的距离为 $-\dfrac{h(\boldsymbol{x})}{\|\boldsymbol{w}\|}$。

![下侧样本到超平面的向量分解示意图](assets/Lecture05/p12_lower_side_distance.png)
*图：位于超平面下侧的样本（红框）其法向向量 $\boldsymbol{m}_2$ 与 $\boldsymbol{w}$ 反向 `[P.12]`*

- 统一地，样本 $(\boldsymbol{x}, y)$（其中 $y \in \{-1, 1\}$）到超平面的**几何间隔 (Geometric Margin)** 为：

$$
\frac{y \cdot h(\boldsymbol{x})}{\|\boldsymbol{w}\|} = \frac{y \cdot (\boldsymbol{w}^T\boldsymbol{x} + b)}{\|\boldsymbol{w}\|}
$$

> **补充术语**：$y \cdot (\boldsymbol{w}^T\boldsymbol{x} + b)$ 称为**函数间隔 (Functional Margin)**，除以 $\|\boldsymbol{w}\|$ 归一化后得到**几何间隔 (Geometric Margin)**。

#### 数据集间隔与原始优化目标 `[P.13]`

- 超平面在数据集上的间隔定义为所有样本到超平面距离的最小值：

$$
\text{Margin} = \min_{\ell} \frac{y^{(\ell)} \cdot \bigl(\boldsymbol{w}^T\boldsymbol{x}^{(\ell)} + b\bigr)}{\|\boldsymbol{w}\|}
$$

![数据集最小间隔示意图](assets/Lecture05/p13_dataset_margin.png)
*图：超平面在数据集上的间隔由距离最近的样本决定 `[P.13]`*

- 因此，**最大间隔分类器 (Maximum-Margin Classifier)** 要寻找最大化该间隔的参数 $\boldsymbol{w}^*$ 与 $b^*$：

$$
\boldsymbol{w}^*, b^* = \arg\max_{\boldsymbol{w}, b} \left\{ \frac{1}{\|\boldsymbol{w}\|} \min_{\ell} \left[ y^{(\ell)} \cdot \bigl(\boldsymbol{w}^T\boldsymbol{x}^{(\ell)} + b\bigr) \right] \right\}
$$

- 然而，**这一原始形式如何直接求解尚不明确**。

### 2.3 等价转化后的目标函数 (The Transformed Objective Function) `[P.14-17]`

#### 缩放不变性 `[P.14]`

- **基本思想**：优化一个与原问题共享相同最优解（或其对应同一超平面）的等价目标函数。
- 若 $\boldsymbol{w}^*, b^*$ 是 $\dfrac{1}{\|\boldsymbol{w}\|} \min_{\ell} \bigl[y^{(\ell)} \cdot (\boldsymbol{w}^T\boldsymbol{x}^{(\ell)} + b)\bigr]$ 的最优解，则对任意缩放因子 $\kappa > 0$，$\kappa\boldsymbol{w}^*$ 与 $\kappa b^*$ 也是最优解。
- 此外，总存在某个特定的缩放系数 $\tilde{\kappa} > 0$，使得：

$$
y^{(\ell)} \cdot \bigl(\tilde{\kappa}\boldsymbol{w}^{*T}\boldsymbol{x}^{(\ell)} + \tilde{\kappa}b^*\bigr) \ge 1, \quad \forall\, \ell = 1, 2, \dots, N
$$

  **并且至少有一个等号成立**。

> **原课件注**：原课件 p.14 写作“for all $\kappa \neq 0$”，严谨而言应为 $\kappa > 0$（$\kappa < 0$ 会翻转所有样本的函数间隔符号，导致分类反向）；此外 p.14–16 约束下标上限写作 $n$，与全文样本总数 $N$ 同义；p.14 配图中省略了 $b$ 上的星号 $*$。

![函数间隔缩放至最小值为1的示意图](assets/Lecture05/p14_scaling_transform.png)
*图：通过正标量缩放因子 $\tilde{\kappa}$，将所有样本中最小的函数间隔精确缩放至 $1$ `[P.14]`*

#### 无约束问题与约束问题的等价性 `[P.15]`

- 因此，最大化 $\dfrac{1}{\|\boldsymbol{w}\|} \min_{\ell}\bigl[y^{(\ell)} \cdot (\boldsymbol{w}^T\boldsymbol{x}^{(\ell)} + b)\bigr]$ 既可以通过求解**无约束 (constraint-free)** 优化问题实现：

$$
\max_{\boldsymbol{w}, b} \left[ \frac{1}{\|\boldsymbol{w}\|} \min_{\ell} \left[ y^{(\ell)} \cdot \bigl(\boldsymbol{w}^T\boldsymbol{x}^{(\ell)} + b\bigr) \right] \right]
$$

- 也可以等价地求解以下**带约束 (constrained)** 优化问题：

$$
\begin{aligned}
\max_{\widetilde{\boldsymbol{w}}, \tilde{b}} \quad & \left[ \frac{1}{\|\widetilde{\boldsymbol{w}}\|} \min_{\ell} \left[ y^{(\ell)} \cdot \bigl(\widetilde{\boldsymbol{w}}^T\boldsymbol{x}^{(\ell)} + \tilde{b}\bigr) \right] \right] \\
\text{s.t.} \quad & y^{(\ell)} \cdot \bigl(\widetilde{\boldsymbol{w}}^T\boldsymbol{x}^{(\ell)} + \tilde{b}\bigr) \ge 1, \quad \forall\, \ell = 1, 2, \dots, N \\
& \text{至少存在一个样本使等号成立}
\end{aligned}
$$

- 最优解 $\boldsymbol{w}^*$ 与 $\widetilde{\boldsymbol{w}}^*$ 本身未必完全相同（相差一个正缩放倍数），但它们对应的目标函数最优值必定相等：

$$
\frac{1}{\|\boldsymbol{w}^*\|} \min_{\ell}\bigl[y^{(\ell)} \cdot (\boldsymbol{w}^{*T}\boldsymbol{x}^{(\ell)} + b^*)\bigr] = \frac{1}{\|\widetilde{\boldsymbol{w}}^*\|} \min_{\ell}\bigl[y^{(\ell)} \cdot (\widetilde{\boldsymbol{w}}^{*T}\boldsymbol{x}^{(\ell)} + \tilde{b}^*)\bigr]
$$

#### 化简为二次规划问题 `[P.16-17]`

- 在上述约束问题中，由于对所有样本都有 $y^{(\ell)} \cdot (\widetilde{\boldsymbol{w}}^T\boldsymbol{x}^{(\ell)} + \tilde{b}) \ge 1$ 且至少一个等号成立，立刻得到 `[P.16]`：

$$
\min_{\ell} \left[ y^{(\ell)} \cdot \bigl(\widetilde{\boldsymbol{w}}^T\boldsymbol{x}^{(\ell)} + \tilde{b}\bigr) \right] = 1
$$

- 于是目标函数简化为 $\dfrac{1}{\|\widetilde{\boldsymbol{w}}\|}$。最大化 $\dfrac{1}{\|\widetilde{\boldsymbol{w}}\|}$ 等价于最小化 $\|\widetilde{\boldsymbol{w}}\|^2$，问题改写为 `[P.16]`：

$$
\begin{aligned}
\min_{\widetilde{\boldsymbol{w}}, \tilde{b}} \quad & \|\widetilde{\boldsymbol{w}}\|^2 \\
\text{s.t.} \quad & y^{(\ell)} \cdot \bigl(\widetilde{\boldsymbol{w}}^T\boldsymbol{x}^{(\ell)} + \tilde{b}\bigr) \ge 1, \quad \forall\, \ell = 1, 2, \dots, N \\
& \text{至少存在一个样本使等号成立}
\end{aligned}
$$

- 当最小化 $\|\widetilde{\boldsymbol{w}}\|^2$ 时，“至少存在一个等号成立”这一条件会**自动满足**（*why??* 反证法：若在最优解处所有约束都严格大于 $1$，则可取某常数 $0 < c < 1$ 将参数缩放为 $(c\widetilde{\boldsymbol{w}}, c\tilde{b})$，仍满足所有约束 $\ge 1$，但目标值 $c^2\|\widetilde{\boldsymbol{w}}\|^2 < \|\widetilde{\boldsymbol{w}}\|^2$，与最优性矛盾），因此可以直接去掉该条件而不影响结果 `[P.16]`。

- 最终（添加常数因子 $\frac{1}{2}$ 便于求导），最大间隔超平面（硬间隔 SVM **原问题 / Primal Problem**）可通过如下**二次规划 (Quadratic Optimization / QP)** 问题求解 `[P.17]`：

$$
\begin{aligned}
\min_{\boldsymbol{w}, b} \quad & \frac{1}{2}\|\boldsymbol{w}\|^2 \\
\text{s.t.} \quad & y^{(\ell)} \cdot \bigl(\boldsymbol{w}^T\boldsymbol{x}^{(\ell)} + b\bigr) \ge 1, \quad \text{for } \ell = 1, 2, \dots, N
\end{aligned}
$$

- 这是一个凸二次规划问题，可用数值方法高效求得最优解 $\boldsymbol{w}^*, b^*$。对于未见样本 $\boldsymbol{x}$，分类规则为 `[P.17]`：

$$
\hat{y}(\boldsymbol{x}) = \operatorname{sign}\bigl(\boldsymbol{w}^{*T}\boldsymbol{x} + b^*\bigr)
$$

### 2.4 等价的对偶形式 (The Equivalent Dual Formulation) `[P.18-24]`

- 每个**凸优化 (convex optimization)** 问题都对应一个等价的**对偶问题 (Dual Problem)**（本节内容源自凸优化理论） `[P.18]`。

#### 拉格朗日函数与对偶问题 `[P.19]`

- 原优化问题的**拉格朗日函数 (Lagrangian Function)** 为：

$$
\mathcal{L}(\boldsymbol{w}, b, \boldsymbol{a}) = \frac{1}{2}\|\boldsymbol{w}\|^2 - \sum_{\ell=1}^{N} a_\ell \Bigl(y^{(\ell)}\bigl(\boldsymbol{w}^T\boldsymbol{x}^{(\ell)} + b\bigr) - 1\Bigr)
$$

  其中**拉格朗日乘子 (Lagrange Multiplier)** 需满足 $a_\ell \ge 0$。

- **拉格朗日对偶函数 (Lagrange Dual Function)** 定义为：

$$
g(\boldsymbol{a}) = \min_{\boldsymbol{w}, b} \mathcal{L}(\boldsymbol{w}, b, \boldsymbol{a})
$$

- 原优化问题的**对偶形式 (Dual Formulation)** 为：

$$
\begin{aligned}
\max_{\boldsymbol{a}} \quad & g(\boldsymbol{a}) \\
\text{s.t.} \quad & \boldsymbol{a} \ge \boldsymbol{0}
\end{aligned}
$$

#### 推导 $g(\boldsymbol{a})$ 的闭式解 `[P.20-21]`

- 对 $\boldsymbol{w}$ 和 $b$ 求偏导并令其为零 `[P.20]`：

$$
\frac{\partial \mathcal{L}}{\partial \boldsymbol{w}} = \boldsymbol{0} \implies \boldsymbol{w} = \sum_{\ell=1}^{N} a_\ell y^{(\ell)}\boldsymbol{x}^{(\ell)}
$$

$$
\frac{\partial \mathcal{L}}{\partial b} = 0 \implies \sum_{\ell=1}^{N} a_\ell y^{(\ell)} = 0
$$

- 将上述两式代回 $\mathcal{L}(\boldsymbol{w}, b, \boldsymbol{a})$，即可得 $g(\boldsymbol{a}) = \min_{\boldsymbol{w}, b} \mathcal{L}(\boldsymbol{w}, b, \boldsymbol{a})$ 的闭式表达（注：若 $\sum_{\ell=1}^{N} a_\ell y^{(\ell)} \neq 0$，则对 $b$ 取极小会趋于 $-\infty$，故 $\sum_{\ell=1}^{N} a_\ell y^{(\ell)} = 0$ 作为对偶约束保留） `[P.20]`：

$$
g(\boldsymbol{a}) = \underbrace{\sum_{\ell=1}^{N} a_\ell - \frac{1}{2}\sum_{\ell=1}^{N}\sum_{j=1}^{N} a_\ell a_j y^{(\ell)} y^{(j)} \boldsymbol{x}^{(\ell)T}\boldsymbol{x}^{(j)}}_{=\,\boldsymbol{1}^T\boldsymbol{a} - \frac{1}{2}\boldsymbol{a}^T\boldsymbol{M}\boldsymbol{a}}
$$

  其中矩阵 $\boldsymbol{M}$ 的元素定义为 $[\boldsymbol{M}]_{\ell j} \triangleq y^{(\ell)} y^{(j)} \boldsymbol{x}^{(\ell)T}\boldsymbol{x}^{(j)}$。

- 于是对偶优化问题化为 `[P.21]`：

$$
\begin{aligned}
\max_{\boldsymbol{a}} \quad & g(\boldsymbol{a}) = \sum_{\ell=1}^{N} a_\ell - \frac{1}{2}\sum_{\ell=1}^{N}\sum_{j=1}^{N} a_\ell a_j y^{(\ell)} y^{(j)} \boldsymbol{x}^{(\ell)T}\boldsymbol{x}^{(j)} = \boldsymbol{1}^T\boldsymbol{a} - \frac{1}{2}\boldsymbol{a}^T\boldsymbol{M}\boldsymbol{a} \\
\text{s.t.} \quad & \boldsymbol{a} \ge \boldsymbol{0} \quad \text{and} \quad \sum_{\ell=1}^{N} a_\ell y^{(\ell)} = 0
\end{aligned}
$$

- 该对偶问题同样是一个**二次规划 (QP)** 问题，可以通过数值方法高效求解 `[P.21]`。

#### 最优解 $(\boldsymbol{w}^*, b^*)$ 与 $\boldsymbol{a}^*$ 的关系 `[P.22]`

- 给定对偶最优解 $\boldsymbol{a}^*$，由驻点条件 $\boldsymbol{w} = \sum_{\ell=1}^{N} a_\ell y^{(\ell)}\boldsymbol{x}^{(\ell)}$ 可得：

$$
\boldsymbol{w}^* = \sum_{\ell=1}^{N} a_\ell^* y^{(\ell)}\boldsymbol{x}^{(\ell)}
$$

- 对于所有**落在间隔边界上**的样本 $(\boldsymbol{x}^{(\ell)}, y^{(\ell)})$，都有 $y^{(\ell)}(\boldsymbol{w}^{*T}\boldsymbol{x}^{(\ell)} + b^*) = 1$（即 $b^* = y^{(\ell)} - \boldsymbol{w}^{*T}\boldsymbol{x}^{(\ell)}$）。对这些样本取平均提高数值稳定性，可得：

$$
b^* = \frac{1}{N_{\mathcal{S}}} \sum_{n \in \mathcal{S}} \left( y^{(n)} - \sum_{m} a_m^* y^{(m)} \boldsymbol{x}^{(n)T}\boldsymbol{x}^{(m)} \right)
$$

  其中 $\mathcal{S}$ 表示落在间隔边界上的样本集合，$N_{\mathcal{S}} = |\mathcal{S}|$。

> **原课件注**：原课件 p.22 正文条件式写作 $y^{(\ell)}(\boldsymbol{w}^{*T}\boldsymbol{x}^{(\ell)} + b) = 1$，此处 $b$ 漏写了星号 $*$，应为 $b^*$。

#### 原形式与对偶形式分类器 `[P.23]`

- **原形式 (Primal version)**：

$$
\hat{y}(\boldsymbol{x}) = \operatorname{sign}\bigl(\boldsymbol{w}^{*T}\boldsymbol{x} + b^*\bigr)
$$

- **对偶形式 (Dual version)**：将 $\boldsymbol{w}^* = \sum_{n=1}^{N} a_n^* y^{(n)}\boldsymbol{x}^{(n)}$ 代入原形式得到：

$$
\hat{y}(\boldsymbol{x}) = \operatorname{sign}\!\left(\sum_{n=1}^{N} a_n^* y^{(n)} \boldsymbol{x}^{(n)T}\boldsymbol{x} + b^*\right)
$$

- 两种分类器完全**等价**。

#### 如何理解对偶最大间隔分类器？ `[P.24]`

$$
\hat{y}(\boldsymbol{x}) = \operatorname{sign}\!\left(\sum_{n=1}^{N} a_n^* \cdot \bigl(\boldsymbol{x}^{(n)T}\boldsymbol{x}\bigr) \cdot y^{(n)} + b^*\right)
$$

- 对于测试样本 $\boldsymbol{x}$，通过内积 $\boldsymbol{x}^{(n)T}\boldsymbol{x}$ 计算其与**所有训练样本** $\boldsymbol{x}^{(n)}$（$n = 1, \dots, N$）的相似度；
- 将所有训练样本的标签 $y^{(n)}$ 按照相似度 $\boldsymbol{x}^{(n)T}\boldsymbol{x}$ 和乘子权重 $a_n^*$ 进行加权求和。

![对偶分类器相似度加权投票示意图](assets/Lecture05/p24_dual_similarity.png)
*图：测试样本（绿星）通过与各训练样本计算内积相似度 $\boldsymbol{x}^{(n)T}\boldsymbol{x}$ 并按 $a_i$ 加权判定类别 `[P.24]`*

### 2.5 原问题与对偶问题的对比 (Comparisons on the Primal and Dual Problems) `[P.25-26]`

| 对比维度 | 原问题 (Primal) | 对偶问题 (Dual) |
| :--- | :--- | :--- |
| **优化目标与变量** `[P.25]` | $\min_{\boldsymbol{w}, b} \frac{1}{2}\|\boldsymbol{w}\|^2$，约束 $y^{(\ell)}(\boldsymbol{w}^T\boldsymbol{x}^{(\ell)} + b) \ge 1$ | $\max_{\boldsymbol{a}} g(\boldsymbol{a})$，约束 $\boldsymbol{a} \ge \boldsymbol{0},\ \sum_{\ell=1}^{N} a_\ell y^{(\ell)} = 0$ |
| **待优化参数数量** `[P.25]` | 特征维度（dimension of features） | 训练样本数量 $N$（# of training samples） |
| **测试预测公式** `[P.26]` | $\hat{y}(\boldsymbol{x}) = \operatorname{sign}(\boldsymbol{w}^{*T}\boldsymbol{x} + b^*)$ | $\hat{y}(\boldsymbol{x}) = \operatorname{sign}\bigl(\sum_{n=1}^{N} a_n^* (\boldsymbol{x}^{(n)T}\boldsymbol{x}) y^{(n)} + b^*\bigr)$ |
| **测试计算复杂度** `[P.26]` | 仅需 **1 次**内积运算 $\boldsymbol{w}^{*T}\boldsymbol{x}$ | 乍看之下需要 **$N$ 次**内积运算 $\boldsymbol{x}^{(n)T}\boldsymbol{x}$ |

> **核心结论**：
> - 在**高维特征**情形下，求解对偶问题更加高效 `[P.25]`。
> - 表面上看对偶分类器的测试开销远高于原分类器，但幸运的是，可以证明**绝大多数 $a_n^*$ 都等于 $0$** `[P.26]`。

### 2.6 拉格朗日乘子 $\boldsymbol{a}^*$ 的稀疏性 (Sparsity in the Lagrange Multiplier $\boldsymbol{a}^*$) `[P.27-29]`

- 对于任意凸优化问题，最优解必须满足 **KKT 条件 (Karush–Kuhn–Tucker Conditions)**。对于本问题，相关条件为 `[P.27]`：

$$
\begin{aligned}
a_n^* &\ge 0 \\
y^{(n)}\bigl(\boldsymbol{w}^{*T}\boldsymbol{x}^{(n)} + b^*\bigr) - 1 &\ge 0 \\
a_n^*\Bigl[y^{(n)}\bigl(\boldsymbol{w}^{*T}\boldsymbol{x}^{(n)} + b^*\bigr) - 1\Bigr] &= 0
\end{aligned}
$$

  - 前两条分别来自对偶问题与原问题的可行性约束；第三条称为互补松弛条件。
  - 由第三条可知：**只有当 $y^{(n)}(\boldsymbol{w}^{*T}\boldsymbol{x}^{(n)} + b^*) = 1$ 时，$a_n^*$ 才可能不为 $0$**。
  - 若样本 $\boldsymbol{x}^{(n)}$ 满足 $y^{(n)}(\boldsymbol{w}^{*T}\boldsymbol{x}^{(n)} + b^*) = 1$，意味着它恰好**落在间隔边界上**。

> **定义**：满足 $y^{(n)}(\boldsymbol{w}^{*T}\boldsymbol{x}^{(n)} + b^*) = 1$（位于间隔边界上）的样本称为**支持向量 (Support Vectors)** `[P.27]`。

- 因此，在对未见样本 $\boldsymbol{x}$ 进行分类时 `[P.28]`：

$$
\hat{y}(\boldsymbol{x}) = \operatorname{sign}\!\left(\sum_{n} a_n^* y^{(n)} \boldsymbol{x}^{(n)T}\boldsymbol{x} + b^*\right)
$$

  **只需计算测试样本 $\boldsymbol{x}$ 与支持向量之间的相似度 $\boldsymbol{x}^{(n)T}\boldsymbol{x}$**，非支持向量（$a_n^* = 0$）对决策毫无影响！

![仅保留支持向量的间隔边界示意图](assets/Lecture05/p28_support_vectors.png)
*图：去除非支持向量后，仅由间隔边界上的支持向量即可决定最优超平面 `[P.28]`*

![对偶分类器仅对支持向量计算相似度示意图](assets/Lecture05/p29_dual_sv_only.png)
*图：测试阶段只需对支持向量（$a_1, a_2, a_3, a_4$）计算相似度并加权求和 `[P.29]`*

$$
\hat{y}(\boldsymbol{x}) = \operatorname{sign}\!\left(\sum_{n=1}^{N} \Bigl(a_n^*\bigl(\boldsymbol{x}^{(n)T}\boldsymbol{x}\bigr)\Bigr)\cdot y^{(n)} + b^*\right) \quad \text{[P.29]}
$$

---

## 三、软间隔线性最大间隔分类器 (Soft Linear Maximum-Margin Classifier) `[P.30]`

### 3.1 线性不可分情形 (Non-separable Classes) `[P.31]`

- 前述最大间隔分类器隐含了一个强假设：**训练样本是线性可分的！**

![线性可分与线性不可分数据对比示意图](assets/Lecture05/p31_separable_vs_nonseparable.png)
*图：左为线性可分情形，右为存在异常点/重叠的线性不可分情形 `[P.31]`*

- 当样本线性不可分时，原硬间隔优化问题：

$$
\begin{aligned}
\min_{\boldsymbol{w}, b} \quad & \frac{1}{2}\|\boldsymbol{w}\|^2 \\
\text{s.t.} \quad & y^{(n)} \cdot \bigl(\boldsymbol{w}^T\boldsymbol{x}^{(n)} + b\bigr) \ge 1, \quad \text{for } n = 1, 2, \dots, N
\end{aligned}
$$

  **不存在可行解**，即不存在满足全部硬约束的超平面。

### 3.2 软间隔 (Soft Maximum Margin) `[P.32-34]`

#### 引入松弛变量 `[P.32]`

- 为解决不可分问题，不再要求所有样本都严格满足 $y^{(n)}(\boldsymbol{w}^T\boldsymbol{x}^{(n)} + b) \ge 1$，而是放宽为：

$$
y^{(n)} \cdot \bigl(\boldsymbol{w}^T\boldsymbol{x}^{(n)} + b\bigr) \ge 1 - \xi_n
$$

  其中 $\xi_n$ 称为**松弛变量 (Slack Variable)**，且满足 $\xi_n \ge 0$。

![软间隔超平面与松弛变量示意图](assets/Lecture05/p32_soft_margin_slack.png)
*图：软间隔允许部分样本越过 $h = \pm 1$ 间隔边界甚至被误分类，其偏离程度用松弛变量 $\xi$ 度量 `[P.32]`*

- 优化目标不仅要最小化 $\dfrac{1}{2}\|\boldsymbol{w}\|^2$（最大化间隔），还要同时最小化 $\xi_n$ 的总和（控制违背约束的惩罚），得到：

$$
\frac{1}{2}\|\boldsymbol{w}\|^2 + C \sum_{n=1}^{N} \xi_n
$$

  其中超参数 $C > 0$ 用于控制两项的相对重要性（权衡间隔宽度与错分惩罚）。

#### 软间隔的原问题与对偶问题 `[P.33]`

- **原问题 (Primal Problem)**：

$$
\begin{aligned}
\min_{\boldsymbol{w}, b, \boldsymbol{\xi}} \quad & \frac{1}{2}\|\boldsymbol{w}\|^2 + C \sum_{n=1}^{N} \xi_n \\
\text{s.t.} \quad & y^{(n)} \cdot \bigl(\boldsymbol{w}^T\boldsymbol{x}^{(n)} + b\bigr) \ge 1 - \xi_n \\
& \xi_n \ge 0, \quad \text{for } n = 1, 2, \dots, N
\end{aligned}
$$

- **对偶问题 (Dual Problem)**：采用与硬间隔相同的方法（引入对应 $\xi_n \ge 0$ 的乘子 $\mu_n \ge 0$，由 $\frac{\partial \mathcal{L}}{\partial \xi_n} = C - a_n - \mu_n = 0$ 得 $a_n \le C$），可推导得：

$$
\begin{aligned}
\max_{\boldsymbol{a}} \quad & g(\boldsymbol{a}) = \sum_{n=1}^{N} a_n - \frac{1}{2}\sum_{n=1}^{N}\sum_{m=1}^{N} a_n a_m y^{(n)} y^{(m)} \boldsymbol{x}^{(n)T}\boldsymbol{x}^{(m)} \\
\text{s.t.} \quad & 0 \le a_n \le C \quad (a_n \ge 0,\; a_n \le C) \\
& \sum_{n=1}^{N} a_n y^{(n)} = 0
\end{aligned}
$$

> **重要提示**：当某个 $a_n > C$ 时，可以证明对偶函数 $g(\boldsymbol{a}) = -\infty$，因此对偶可行域中必须加上上界约束 $a_n \le C$ `[P.33]`。

#### 软间隔分类器与稀疏性 `[P.34]`

- 由最优解 $(\boldsymbol{w}^*, b^*)$ 得到的分类器：

$$
\hat{y}(\boldsymbol{x}) = \operatorname{sign}\bigl(\boldsymbol{w}^{*T}\boldsymbol{x} + b^*\bigr)
$$

- 由对偶最优解 $\boldsymbol{a}^*$ 得到的分类器：

$$
\hat{y}(\boldsymbol{x}) = \operatorname{sign}\!\left(\sum_{n=1}^{N} a_n^* y^{(n)} \boldsymbol{x}^{(n)T}\boldsymbol{x} + b^*\right)
$$

- 两者同样完全**等价**。
- 最优解 $\boldsymbol{a}^*$ 依然是**稀疏 (sparse)** 的：只有位于间隔边界上及间隔内部（含被误分类）的样本对应的乘子 $a_n^*$ 非零。

![软间隔SVM中的支持向量示意图](assets/Lecture05/p34_soft_margin_sv.png)
*图：软间隔情形下，支持向量包括间隔边界上的样本以及进入间隔内部或被误分类的样本 `[P.34]`*

---

## 四、支持向量机 (Support Vector Machine) `[P.35]`

### 4.1 非线性化 (Non-linearization) `[P.36-40]`

#### 基于基函数的特征映射 `[P.36-37]`

- 到目前为止的最大间隔分类器仍然都是**线性**的 `[P.36]`。
- 为了使模型**非线性化**，可以通过**基函数 (Basis Function)** 将原始数据 $\boldsymbol{x}$ 映射到高维特征空间：

$$
\boldsymbol{\phi} : \boldsymbol{x} \longrightarrow \boldsymbol{\phi}(\boldsymbol{x})
$$

- 原软间隔优化问题随之变为 `[P.36]`：

$$
\begin{aligned}
\min_{\boldsymbol{w}, b, \boldsymbol{\xi}} \quad & \frac{1}{2}\|\boldsymbol{w}\|^2 + C \sum_{n=1}^{N} \xi_n \\
\text{s.t.} \quad & y^{(n)} \cdot \bigl(\boldsymbol{w}^T\boldsymbol{\phi}(\boldsymbol{x}^{(n)}) + b\bigr) \ge 1 - \xi_n \\
& \xi_n \ge 0, \quad \text{for } n = 1, 2, \dots, N
\end{aligned}
$$

- 相应的分类器为 `[P.37]`：

$$
\hat{y}(\boldsymbol{x}) = \operatorname{sign}\bigl(\boldsymbol{w}^{*T}\boldsymbol{\phi}(\boldsymbol{x}) + b^*\bigr)
$$

> **原课件注**：原课件 p.37 顶部公式误将测试样本 $\boldsymbol{x}$ 写作训练样本 $\boldsymbol{x}^{(n)}$（即 $\hat{y}(\boldsymbol{x}) = \operatorname{sign}(\boldsymbol{w}^{*T}\boldsymbol{\phi}(\boldsymbol{x}^{(n)}) + b^*)$），正确写法应为 $\boldsymbol{\phi}(\boldsymbol{x})$。

![非线性SVM决策边界与等高线图](assets/Lecture05/p37_nonlinear_svm_contour.png)
*图：非线性 SVM 的决策边界等高线示意图，绿色圆圈标出的是支持向量 `[P.37]`*

#### 高维映射的计算困境与对偶求解 `[P.38-40]`

- 直觉上，数据在更高维的空间中更容易线性可分。为了获得更好的性能，应将变换后特征空间 $\boldsymbol{\phi}(\boldsymbol{x}^{(n)})$ 的维度设置得**尽可能高** `[P.38]`。
- 然而，若在**原问题**中直接求解，基函数 $\boldsymbol{\phi}(\boldsymbol{x})$ 的维度过高会导致优化极其昂贵 `[P.38]`：

$$
\begin{aligned}
\min_{\boldsymbol{w}, b, \boldsymbol{\xi}} \quad & \frac{1}{2}\|\boldsymbol{w}\|^2 + C \sum_{n=1}^{N} \xi_n \\
\text{s.t.} \quad & y^{(n)} \cdot \bigl(\boldsymbol{w}^T\boldsymbol{\phi}(\boldsymbol{x}^{(n)}) + b\bigr) \ge 1 - \xi_n, \quad \xi_n \ge 0, \quad \text{for } n = 1, 2, \dots, N
\end{aligned}
$$

- 因此转向求解其**对偶形式** `[P.39]`：

$$
\begin{aligned}
\max_{\boldsymbol{a}} \quad & g(\boldsymbol{a}) = \underbrace{\sum_{n=1}^{N} a_n - \frac{1}{2}\sum_{n=1}^{N}\sum_{m=1}^{N} a_n a_m y^{(n)} y^{(m)} \boldsymbol{\phi}(\boldsymbol{x}^{(n)})^T\boldsymbol{\phi}(\boldsymbol{x}^{(m)})}_{=\,\boldsymbol{1}^T\boldsymbol{a} - \frac{1}{2}\boldsymbol{a}^T\boldsymbol{M}\boldsymbol{a}} \\
\text{s.t.} \quad & a_n \ge 0,\; a_n \le C,\; \sum_{n=1}^{N} a_n y^{(n)} = 0
\end{aligned}
$$

  分类器为：

$$
\hat{y}(\boldsymbol{x}) = \operatorname{sign}\!\left(\sum_{n=1}^{N} a_n^* y^{(n)} \boldsymbol{\phi}(\boldsymbol{x}^{(n)})^T\boldsymbol{\phi}(\boldsymbol{x}) + b^*\right)
$$

- 关键优势：优化变量 $\boldsymbol{a}$ 的维度（等于样本数 $N$）**与 $\boldsymbol{\phi}(\cdot)$ 的特征维度完全无关**，因此对偶形式能够在极大甚至无穷维的特征空间中工作 `[P.39]`。
- 剩余瓶颈：对偶形式仍需计算高维内积 $\boldsymbol{\phi}(\boldsymbol{x}^{(n)})^T\boldsymbol{\phi}(\boldsymbol{x})$，高维情形下计算代价高昂。该问题可通过**核技巧 (Kernel Trick)** 解决 `[P.40]`。

### 4.2 核函数 (Kernel Function) `[P.41-42]`

- **定义**：**核函数 (Kernel Function)** 是一个二元函数 $k(\boldsymbol{x}, \boldsymbol{x}')$，若它可以表示为某个映射函数 $\boldsymbol{\phi}(\cdot)$ 的内积 `[P.41]`：

$$
k(\boldsymbol{x}, \boldsymbol{x}') = \boldsymbol{\phi}(\boldsymbol{x})^T\boldsymbol{\phi}(\boldsymbol{x}')
$$

  显然，线性内积 $\boldsymbol{x}^T\boldsymbol{x}'$ 和显式基函数内积 $\boldsymbol{\phi}(\boldsymbol{x})^T\boldsymbol{\phi}(\boldsymbol{x}')$ 都是核函数。

> **Mercer 定理 (Mercer's Theorem)** `[P.41]`：如果函数 $k(\boldsymbol{x}, \boldsymbol{x}')$ 是对称正定（严格而言满足半正定）的，即
>
> $$
> \iint g(\boldsymbol{x})\, k(\boldsymbol{x}, \boldsymbol{y})\, g(\boldsymbol{y})\, d\boldsymbol{x}\,d\boldsymbol{y} \ge 0, \quad \forall\, g(\cdot) \in L^2
> $$
>
> 则必定存在某个映射函数 $\boldsymbol{\phi}(\cdot)$，使得 $k(\boldsymbol{x}, \boldsymbol{x}') = \boldsymbol{\phi}(\boldsymbol{x})^T\boldsymbol{\phi}(\boldsymbol{x}')$。换言之，**只要函数 $k(\boldsymbol{x}, \boldsymbol{x}')$ 满足对称正（半）定条件，它就一定是一个核函数**。

#### 高斯核函数 (Gaussian Kernel) `[P.42]`

- 最广泛使用的核函数之一是**高斯核 (Gaussian Kernel)**（亦称 RBF 核），形式为：

$$
k(\boldsymbol{x}, \boldsymbol{x}') = \exp\!\left\{-\frac{1}{2\sigma^2}\|\boldsymbol{x} - \boldsymbol{x}'\|^2\right\}
$$

![一维高斯核函数曲线](assets/Lecture05/p42_gaussian_kernel.png)
*图：一维情形下固定 $x = 1$ 时的高斯核函数 $k(1, x')$ 图像 `[P.42]`*

- 高斯核对应的隐式映射函数 $\boldsymbol{\phi}(\cdot)$ 具有**无穷维**（以一维标量 $x$ 为例，利用指数函数泰勒展开可得）：

$$
\boldsymbol{\phi}(x) = e^{-x^2 / (2\sigma^2)} \left[ 1,\; \sqrt{\frac{1}{1!\sigma^2}}\,x,\; \sqrt{\frac{1}{2!\sigma^4}}\,x^2,\; \sqrt{\frac{1}{3!\sigma^6}}\,x^3,\; \cdots \right]^T
$$

### 4.3 核技巧 (Kernel Trick) `[P.43-44]`

- 引入核函数后，软间隔对偶最大间隔分类器等价地改写为 `[P.43]`：

$$
\begin{aligned}
\max_{\boldsymbol{a}} \quad & g(\boldsymbol{a}) = \underbrace{\sum_{n=1}^{N} a_n - \frac{1}{2}\sum_{n=1}^{N}\sum_{m=1}^{N} a_n a_m y^{(n)} y^{(m)} k(\boldsymbol{x}^{(n)}, \boldsymbol{x}^{(m)})}_{=\,\boldsymbol{1}^T\boldsymbol{a} - \frac{1}{2}\boldsymbol{a}^T\boldsymbol{M}\boldsymbol{a}} \\
\text{s.t.} \quad & a_n \ge 0,\; a_n \le C,\; \sum_{n=1}^{N} a_n y^{(n)} = 0
\end{aligned}
$$

- 对应的非线性分类器为 `[P.43]`：

$$
\hat{y}(\boldsymbol{x}) = \operatorname{sign}\!\left(\sum_{n=1}^{N} a_n^* y^{(n)} k(\boldsymbol{x}^{(n)}, \boldsymbol{x}) + b^*\right)
$$

> **核技巧 (Kernel Trick)** `[P.43]`：用核函数 $k(\boldsymbol{x}, \boldsymbol{x}')$ 直接替换高维特征内积 $\boldsymbol{\phi}(\boldsymbol{x})^T\boldsymbol{\phi}(\boldsymbol{x}')$，从而在不显式构造 $\boldsymbol{\phi}(\boldsymbol{x})$ 的情况下完成高维（乃至无穷维）特征空间中的内积运算。

#### 三类核函数总结 `[P.44]`

| 核函数形式 $k(\boldsymbol{x}, \boldsymbol{x}')$ | 对应模型 |
| :--- | :--- |
| $\boldsymbol{x}^T\boldsymbol{x}'$ | 线性最大间隔分类器 |
| $\boldsymbol{\phi}(\boldsymbol{x})^T\boldsymbol{\phi}(\boldsymbol{x}')$ | 基于基函数的**有限维**非线性最大间隔分类器 |
| $\exp\!\left\{-\dfrac{1}{2\sigma^2}\|\boldsymbol{x} - \boldsymbol{x}'\|^2\right\}$ | **无穷维**非线性最大间隔分类器 |

---

## 五、与逻辑回归的关系 (Relation to Logistic Regression) `[P.45]`

### 5.1 统一损失框架下的四种分类器 `[P.46-47]`

记 $h^{(n)} = \boldsymbol{w}^T\boldsymbol{x}^{(n)} + b$，以及标签记号 $\tilde{y} \in \{0, 1\}$、$y \in \{-1, 1\}$（两者满足 $y = 2\tilde{y} - 1$）。

#### 1. 逻辑回归 (Logistic Regression) `[P.46]`

$$
\begin{aligned}
L(\boldsymbol{w}, b) &= -\sum_{n=1}^{N} \Bigl[\tilde{y}^{(n)}\log\sigma(h^{(n)}) + (1 - \tilde{y}^{(n)})\log\bigl(1 - \sigma(h^{(n)})\bigr)\Bigr] + \lambda\|\boldsymbol{w}\|^2 \\
&= \sum_{n=1}^{N} \log\bigl(1 + \exp(-y^{(n)}h^{(n)})\bigr) + \lambda\|\boldsymbol{w}\|^2 \\
&= \sum_{n=1}^{N} E_{LR}\bigl(y^{(n)}h^{(n)}\bigr) + \lambda\|\boldsymbol{w}\|^2
\end{aligned}
$$

其中逻辑回归误差函数为 $E_{LR}(z) = \log\bigl(1 + \exp(-z)\bigr)$。

#### 2. 理想分类器 (Ideal Classifier) `[P.46]`

$$
L(\boldsymbol{w}, b) = \sum_{n=1}^{N} E_{Ideal}\bigl(y^{(n)}h^{(n)}\bigr) + \lambda\|\boldsymbol{w}\|^2
$$

其中 0-1 误差函数为：

$$
E_{Ideal}(z) = \begin{cases} 0, & \text{if } z \ge 0 \\ 1, & \text{otherwise} \end{cases}
$$

#### 3. 线性硬间隔最大间隔分类器 `[P.47]`

$$
L(\boldsymbol{w}, b) = \sum_{n=1}^{N} E_{\infty}\bigl(y^{(n)}h^{(n)} - 1\bigr) + \frac{1}{2}\|\boldsymbol{w}\|^2
$$

其中无穷惩罚误差函数为：

$$
E_{\infty}(z) = \begin{cases} 0, & \text{if } z \ge 0 \\ +\infty, & \text{otherwise} \end{cases}
$$

#### 4. 线性软间隔最大间隔分类器 `[P.47]`

$$
\begin{aligned}
L(\boldsymbol{w}, b) &= C\sum_{n=1}^{N} E_{SV}\bigl(y^{(n)}h^{(n)}\bigr) + \frac{1}{2}\|\boldsymbol{w}\|^2 \\
&\propto \sum_{n=1}^{N} E_{SV}\bigl(y^{(n)}h^{(n)}\bigr) + \lambda\|\boldsymbol{w}\|^2 \quad \left(\lambda = \frac{1}{2C}\right)
\end{aligned}
$$

其中 $E_{SV}(z) = \max(0, 1 - z)$，称为**合页损失 (Hinge Loss)**。

> **原课件注**：原课件 p.47 第二行直接以等号连接，意指两边同除以正数 $C$（令 $\lambda = \frac{1}{2C}$）后得到等价优化目标。

### 5.2 四种误差函数的统一对比 `[P.48]`

- 上述四种分类器完全可以统一在同一个“**经验误差项 + $\ell_2$ 正则化项**”框架下，**唯一的区别在于所选取的误差函数 $E(z)$ 不同**。

![四种分类器误差函数曲线对比图](assets/Lecture05/p48_error_functions.png)
*图：理想分类器 $E_{Ideal}(z)$（黑）、逻辑回归 $E_{LR}(z)$（红）与软间隔 SVM 合页损失 $E_{SV}(z)$（蓝）的曲线对比 `[P.48]`*

> **原课件注**：原课件文字称“四种误差函数 (four error functions)”，配图中实际仅绘出了 $E_{Ideal}(z)$、$E_{LR}(z)$ 与 $E_{SV}(z)$ 三条曲线（$E_{\infty}(z - 1)$ 在 $z \ge 1$ 处为 $0$，而在 $z < 1$ 处突跳至 $+\infty$，无法在有限纵轴内直接画出）。

| 分类器 | 误差函数 $E(z)$ | 正则项 | 特点 |
| :--- | :--- | :--- | :--- |
| **理想分类器** | $E_{Ideal}(z) = \mathbb{I}(z < 0)$ | $\lambda\|\boldsymbol{w}\|^2$ | 直接计数误分类数，但非凸、不可微，难以优化 |
| **逻辑回归** | $E_{LR}(z) = \log(1 + e^{-z})$ | $\lambda\|\boldsymbol{w}\|^2$ | 光滑凸函数；即使 $z$ 很大，损失仍严格为正，受所有样本影响 |
| **硬间隔 SVM** | $E_{\infty}(z - 1) = 0$（$z \ge 1$），$+\infty$（$z < 1$） | $\frac{1}{2}\|\boldsymbol{w}\|^2$ | 严格要求所有样本函数间隔 $\ge 1$，对噪声/不可分数据无可行解 |
| **软间隔 SVM** | $E_{SV}(z) = \max(0, 1 - z)$（合页损失） | $\frac{1}{2}\|\boldsymbol{w}\|^2$ 或 $\lambda\|\boldsymbol{w}\|^2$ | 凸且分段线性；对 $z \ge 1$ 的样本损失恒为 $0$，天然带来**稀疏性** |
