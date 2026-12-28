# Lecture 10：线性降维——主成分分析 (Linear Dimensionality Reduction: PCA)

> **课程信息**：中山大学《机器学习》（Machine Learning）｜授课教师：苏勤亮（Qinliang Su）｜原课件：[`Lecture10-Linear Dimensionality Reduction-PCA.pdf`](../课件/苏勤亮PPT/Lecture10-Linear%20Dimensionality%20Reduction-PCA.pdf)｜日期：`11/14/24`｜总页数：`31` 页 `[P.1]`

## 课程大纲 (Outline) `[P.2]`

1. 研究动机 (Motivation)
2. 视角一：最小化重构误差 (Perspective 1: Minimizing Reconstruction Error)
3. 视角二：最大化方差 (Perspective 2: Maximizing Variance)
4. 视角三：奇异值分解 (Perspective 3: SVD)
5. PCA 的其他应用 (Other Applications of PCA)

---

## 一、研究动机 (Motivation) `[P.3-5]`

### 1.1 高维数据的挑战 `[P.3]`

- 许多类型数据的维度都非常高，例如下图中的人脸图像，其像素维度高达：

$$
256 \times 256 = 65536
$$

![高维人脸图像示例](assets/Lecture10/p03_faces.png)
*图：高维人脸灰度图像示例（单张图像尺寸为 $256 \times 256 = 65536$ 维） `[P.3]`*

- 如果直接在原始高维数据上进行处理，后续任务（例如分类）的计算复杂度可能会极高。例如逻辑回归（Logistic Regression）的复杂度随输入维度 $N$ 呈 $\mathcal{O}(N^2)$ 增长。

![逻辑回归复杂度随维度增长曲线](assets/Lecture10/p03_complexity.png)
*图：逻辑回归计算复杂度随特征维度 $N$ 呈 $\mathcal{O}(N^2)$ 增长的示意图 `[P.3]`*

> **原课件注**：本页横轴用 $N$ 表示特征维度；在后文推导（`[P.9-25]`）中，$N$ 将用于表示样本数量，原始特征维度改记为 $D$。

### 1.2 为什么可以降维？ `[P.4]`

- 高维数据通常近似分布在某个低维的**本征空间 (Intrinsic Space)** 中。

![三维数据近似分布在二维平面上](assets/Lecture10/p04_3d_to_2d.png)
*图：三维数据近似分布在二维平面上（$D = 3,\ d = 2$） `[P.4]`*

![二维数据近似分布在一条直线上](assets/Lecture10/p04_2d_to_1d.png)
*图：二维数据近似分布在一条一维直线上（$D = 2,\ d = 1$） `[P.4]`*

> **核心问题**：关键在于如何找到**主方向 (Principal Directions)**，使得数据样本在这些方向下能够用少得多的维度进行表示。

### 1.3 真实数据的低维表示示例 `[P.5]`

- 对于真实世界的数据，同样有可能找到其低维空间。例如，只要能找到合适的方向，人脸图像仅需**少数几个数值**就能得到很好的表示。

![人脸图像的均值加特征脸线性分解](assets/Lecture10/p05_face_decomp.png)
*图：人脸图像近似分解为平均脸与 7 个主方向基底（特征脸）的线性组合 `[P.5]`*

$$
\boldsymbol{x} \approx \boldsymbol{\mu}_0 + a_1 \boldsymbol{\mu}_1 + \cdots + a_7 \boldsymbol{\mu}_7
$$

- 原本包含 $65536$ 个像素值的原始图像 $\boldsymbol{x}$，仅用 $a_1, \dots, a_7$ 这 $7$ 个数值即可表示（其中 $\boldsymbol{\mu}_0$ 为平均脸，$\boldsymbol{\mu}_1, \dots, \boldsymbol{\mu}_7$ 为基方向）。

---

## 二、视角一：最小化重构误差 (Perspective 1: Minimizing the Reconstruction Error) `[P.6]`

### 2.1 新方向下的重新表示 (Re-representation under New Directions) `[P.7]`

- 如何在高维空间中表示一组正交方向（严格来说是**标准正交方向 (Orthonormal Directions)**）？选取一组向量 $\boldsymbol{u}_i$，使其满足：

$$
\boldsymbol{u}_i^T \boldsymbol{u}_j = \delta_{ij}
$$

其中 $\delta_{ij}$ 为克罗内克 $\delta$ 函数（Kronecker delta）：当 $i = j$ 时 $\delta_{ij} = 1$，否则 $\delta_{ij} = 0$。

> **定理 (Theorem)**：在给定的 $M$ 个标准正交方向 $\{\boldsymbol{u}_i\}_{i=1}^M$ 下，数据样本 $\boldsymbol{x}$ 的**最佳近似 (Best Approximation)** 为：
>
> $$
> \widetilde{\boldsymbol{x}} = \alpha_1 \boldsymbol{u}_1 + \alpha_2 \boldsymbol{u}_2 + \cdots + \alpha_M \boldsymbol{u}_M
> $$
>
> 其中系数 $\alpha_i$ 取值为：
>
> $$
> \alpha_i = \boldsymbol{u}_i^T \boldsymbol{x}
> $$

#### 证明 (Proof) `[P.8]`

计算原始样本 $\boldsymbol{x}$ 与其重构近似 $\widetilde{\boldsymbol{x}}$ 之间的平方**重构误差 (Reconstruction Error)**：

$$
\begin{aligned}
\|\boldsymbol{x} - \widetilde{\boldsymbol{x}}\|^2
&= \left\| \boldsymbol{x} - \sum_{i=1}^M \alpha_i \boldsymbol{u}_i \right\|^2 \\
&= \|\boldsymbol{x}\|^2 - 2 \sum_{i=1}^M \alpha_i \boldsymbol{u}_i^T \boldsymbol{x} + \sum_{i=1}^M \alpha_i^2
\end{aligned}
$$

其中用到了标准正交性质：当 $i \ne j$ 时 $\boldsymbol{u}_i^T \boldsymbol{u}_j = 0$，当 $i = j$ 时 $\boldsymbol{u}_i^T \boldsymbol{u}_i = 1$（从而交叉项 $\sum_{i \ne j} \alpha_i \alpha_j \boldsymbol{u}_i^T \boldsymbol{u}_j$ 全部消去）。

这是一个关于各 $\alpha_i$ 的二次函数（分别配方为 $(\alpha_i - \boldsymbol{u}_i^T \boldsymbol{x})^2$），当且仅当 **$\alpha_i = \boldsymbol{u}_i^T \boldsymbol{x}$** 时取得最小值。

> **核心结论**：给定方向 $\{\boldsymbol{u}_i\}_{i=1}^M$ 后，最优系数为 $\alpha_i = \boldsymbol{u}_i^T \boldsymbol{x}$。但**如何找到最优的方向**目前仍然未知。

### 2.2 寻找最优方向 (Finding the Best Directions) `[P.9-10]`

- **目标 `[P.9]`**：给定来自 $\mathbb{R}^D$ 的数据样本集合 $\{\boldsymbol{x}^{(n)}\}_{n=1}^N$，寻找 $M$ 个正交方向 $\boldsymbol{u}_i$，使得原始数据在这些方向下能够得到最好的表示：

$$
\boldsymbol{x}^{(n)} \approx \sum_{i=1}^M \alpha_i^{(n)} \boldsymbol{u}_i
$$

![三维空间中数据在二维平面上的两个主方向](assets/Lecture10/p09_principal_directions.png)
*图：三维数据（$D = 3$）近似位于二维平面（$d = 2$）上及其两个正交主方向 $\boldsymbol{u}_1, \boldsymbol{u}_2$ `[P.9]`*

- **已知方向时的最优系数 `[P.10]`**：假设最优方向 $\{\boldsymbol{u}_i\}_{i=1}^M$ 已经给定，则由 2.1 节定理可知最优系数 $\alpha_i^{(n)}$ 为：

$$
\alpha_i^{(n)} = \boldsymbol{u}_i^T \boldsymbol{x}^{(n)}
$$

### 2.3 数据中心化与目标函数建立 `[P.11]`

> **中心化 (Centering)**：我们不直接表示原始数据 $\boldsymbol{x}^{(n)}$，而是先将数据**中心化**到原点，即每个数据点 $\boldsymbol{x}^{(n)}$ 减去样本均值：
>
> $$
> \boldsymbol{x}^{(n)} - \overline{\boldsymbol{x}}, \qquad \text{其中 } \overline{\boldsymbol{x}} = \frac{1}{N} \sum_{n=1}^N \boldsymbol{x}^{(n)}
> $$

> **原课件注**：原 PPT 第 11 页均值公式的求和下标印作 $\sum_{i=1}^N \boldsymbol{x}^{(n)}$，此处按严谨写法修正为 $\sum_{n=1}^N \boldsymbol{x}^{(n)}$。

- 此时，优化目标可以表述为：**最小化中心化样本 $\boldsymbol{x}^{(n)} - \overline{\boldsymbol{x}}$ 与其最佳近似 $\widetilde{\boldsymbol{x}}^{(n)} = \sum_{i=1}^M \alpha_i^{(n)} \boldsymbol{u}_i$ 之间的平均误差**：

$$
\min_{\alpha_i^{(n)},\, \boldsymbol{u}_i} E \qquad \text{其中 } E \triangleq \frac{1}{N} \sum_{n=1}^N \left\| (\boldsymbol{x}^{(n)} - \overline{\boldsymbol{x}}) - \sum_{i=1}^M \alpha_i^{(n)} \boldsymbol{u}_i \right\|^2
$$

- 固定方向 $\boldsymbol{u}_i$ 时，最优系数为：

$$
\alpha_i^{(n)} = \boldsymbol{u}_i^T (\boldsymbol{x}^{(n)} - \overline{\boldsymbol{x}})
$$

### 2.4 重构误差的化简与矩阵形式 `[P.12-13]`

对重构误差 $E$ 进行等价改写：

**a) 展开平方项 `[P.12]`**：改写 $E = \frac{1}{N} \sum_{n=1}^N \left\| (\boldsymbol{x}^{(n)} - \overline{\boldsymbol{x}}) - \sum_{i=1}^M \alpha_i^{(n)} \boldsymbol{u}_i \right\|^2$，利用 $\boldsymbol{u}_i^T \boldsymbol{u}_j = \delta_{ij}$ 得：

$$
E = \frac{1}{N} \left( \sum_{n=1}^N \|\boldsymbol{x}^{(n)} - \overline{\boldsymbol{x}}\|^2 - 2 \sum_{n=1}^N \sum_{i=1}^M \alpha_i^{(n)} (\boldsymbol{x}^{(n)} - \overline{\boldsymbol{x}})^T \boldsymbol{u}_i + \sum_{n=1}^N \sum_{i=1}^M \left(\alpha_i^{(n)}\right)^2 \right)
$$

**b) 代入最优系数 `[P.12]`**：将 $\alpha_i^{(n)} = \boldsymbol{u}_i^T (\boldsymbol{x}^{(n)} - \overline{\boldsymbol{x}})$ 代入上式（注意到 $(\alpha_i^{(n)})^2 = \alpha_i^{(n)} (\boldsymbol{x}^{(n)} - \overline{\boldsymbol{x}})^T \boldsymbol{u}_i = \boldsymbol{u}_i^T (\boldsymbol{x}^{(n)} - \overline{\boldsymbol{x}})(\boldsymbol{x}^{(n)} - \overline{\boldsymbol{x}})^T \boldsymbol{u}_i$），得：

$$
E = \frac{1}{N} \sum_{n=1}^N \|\boldsymbol{x}^{(n)} - \overline{\boldsymbol{x}}\|^2 - \sum_{i=1}^M \boldsymbol{u}_i^T \underbrace{\frac{1}{N} \sum_{n=1}^N (\boldsymbol{x}^{(n)} - \overline{\boldsymbol{x}})(\boldsymbol{x}^{(n)} - \overline{\boldsymbol{x}})^T}_{\triangleq\, \boldsymbol{S}} \boldsymbol{u}_i
$$

其中 $\boldsymbol{S}$ 为数据的样本**协方差矩阵 (Covariance Matrix)**（此处分母采用 $N$）。

**c) 矩阵形式 `[P.13]`**：记数据矩阵 $\boldsymbol{X} \triangleq [\boldsymbol{x}^{(1)}, \boldsymbol{x}^{(2)}, \dots, \boldsymbol{x}^{(N)}]$，均值矩阵 $\overline{\boldsymbol{X}} \triangleq [\overline{\boldsymbol{x}}, \overline{\boldsymbol{x}}, \dots, \overline{\boldsymbol{x}}]$，$\|\cdot\|_F$ 表示 **Frobenius 范数**。上式第一项即为 $\frac{1}{N} \|\boldsymbol{X} - \overline{\boldsymbol{X}}\|_F^2$：

$$
E = \frac{1}{N} \|\boldsymbol{X} - \overline{\boldsymbol{X}}\|_F^2 - \sum_{i=1}^M \boldsymbol{u}_i^T \boldsymbol{S} \boldsymbol{u}_i
$$

> **原课件注**：原 PPT 第 13 页将上式第二项写作 $-\frac{1}{N} \sum_{i=1}^M \boldsymbol{u}_i^T \boldsymbol{S} \boldsymbol{u}_i$，多出了一个系数 $\frac{1}{N}$（与第 12 页已包含 $\frac{1}{N}$ 的 $\boldsymbol{S}$ 定义不一致；但该常数因子不影响下面的等价最大化问题）。此外原页未显式写出 $\overline{\boldsymbol{X}} = [\overline{\boldsymbol{x}}, \dots, \overline{\boldsymbol{x}}]$。

- 由于第一项 $\frac{1}{N} \|\boldsymbol{X} - \overline{\boldsymbol{X}}\|_F^2$ 与 $\boldsymbol{u}_i$ 无关，因此在约束 $\boldsymbol{u}_i^T \boldsymbol{u}_j = \delta_{ij}$ 下最小化 $E$，等价于如下优化问题：

> **核心优化问题 `[P.13]`**：
>
> $$
> \begin{aligned}
> \max_{\boldsymbol{u}_1, \dots, \boldsymbol{u}_M} &\quad \sum_{i=1}^M \boldsymbol{u}_i^T \boldsymbol{S} \boldsymbol{u}_i \\
> \text{s.t.:} &\quad \boldsymbol{u}_i^T \boldsymbol{u}_j = \delta_{ij}
> \end{aligned}
> $$

### 2.5 拉格朗日乘子法求解 `[P.14-16]`

#### 情形一：$M = 1$ `[P.14]`

当只求 1 个主方向时，优化问题退化为：

$$
\begin{aligned}
\max_{\boldsymbol{u}_1} &\quad \boldsymbol{u}_1^T \boldsymbol{S} \boldsymbol{u}_1 \\
\text{s.t.:} &\quad \boldsymbol{u}_1^T \boldsymbol{u}_1 = 1
\end{aligned}
$$

- 引入拉格朗日乘子 $\lambda$，这等价于最大化：

$$
\boldsymbol{u}_1^T \boldsymbol{S} \boldsymbol{u}_1 - \lambda (\boldsymbol{u}_1^T \boldsymbol{u}_1 - 1)
$$

- 对 $\boldsymbol{u}_1$ 求导并令其为 $0$（利用 $\boldsymbol{S}$ 的对称性），得到：

$$
\boldsymbol{S} \boldsymbol{u}_1 = \lambda \boldsymbol{u}_1
$$

  由此可见，$\boldsymbol{u}_1$ 必须是**协方差矩阵 $\boldsymbol{S}$ 的特征向量 (Eigenvector)**。

- 进一步代入目标函数可得 $\boldsymbol{u}_1^T \boldsymbol{S} \boldsymbol{u}_1 = \lambda \boldsymbol{u}_1^T \boldsymbol{u}_1 = \lambda$，因此**对应最大特征值 (Largest Eigenvalue) 的特征向量**使 $\boldsymbol{u}_1^T \boldsymbol{S} \boldsymbol{u}_1$ 取得最大值。

#### 情形二：$M = 2$ `[P.15]`

当 $M = 2$ 时，优化问题变为：

$$
\begin{aligned}
\max_{\boldsymbol{u}_1, \boldsymbol{u}_2} &\quad \boldsymbol{u}_1^T \boldsymbol{S} \boldsymbol{u}_1 + \boldsymbol{u}_2^T \boldsymbol{S} \boldsymbol{u}_2 \\
\text{s.t.:} &\quad \boldsymbol{u}_1^T \boldsymbol{u}_1 = 1,\quad \boldsymbol{u}_2^T \boldsymbol{u}_2 = 1,\quad \boldsymbol{u}_1^T \boldsymbol{u}_2 = 0
\end{aligned}
$$

- 这等价于在约束 **$\boldsymbol{u}_1^T \boldsymbol{u}_2 = 0$** 下最大化：

$$
\boldsymbol{u}_1^T \boldsymbol{S} \boldsymbol{u}_1 - \lambda_1 (\boldsymbol{u}_1^T \boldsymbol{u}_1 - 1) + \boldsymbol{u}_2^T \boldsymbol{S} \boldsymbol{u}_2 - \lambda_2 (\boldsymbol{u}_2^T \boldsymbol{u}_2 - 1)
$$

- 对 $\boldsymbol{u}_1$ 和 $\boldsymbol{u}_2$ 求导并令其为 $0$，得：

$$
\boldsymbol{S} \boldsymbol{u}_1 = \lambda_1 \boldsymbol{u}_1, \qquad \boldsymbol{S} \boldsymbol{u}_2 = \lambda_2 \boldsymbol{u}_2
$$

  $\implies$ $\boldsymbol{u}_1$ 与 $\boldsymbol{u}_2$ 必须是 **$\boldsymbol{S}$ 的特征向量**。

  $\implies$ 为使 $\boldsymbol{u}_1^T \boldsymbol{S} \boldsymbol{u}_1 + \boldsymbol{u}_2^T \boldsymbol{S} \boldsymbol{u}_2$ 最大化，$\boldsymbol{u}_1$ 和 $\boldsymbol{u}_2$ 必须是**对应前两大特征值的特征向量**。

> **原课件注**：严谨地写拉格朗日函数时，还应为正交约束 $\boldsymbol{u}_1^T \boldsymbol{u}_2 = 0$ 引入交叉乘子 $-\gamma \boldsymbol{u}_1^T \boldsymbol{u}_2$。事实上，目标函数 $\boldsymbol{u}_1^T \boldsymbol{S} \boldsymbol{u}_1 + \boldsymbol{u}_2^T \boldsymbol{S} \boldsymbol{u}_2$ 在前两大特征向量所张成的子空间内具有正交旋转不变性，因此前两大特征向量确实是该问题的最优解之一（原课件省略了交叉乘子直接得到特征向量条件）。

#### 一般情形：$M > 1$ 与正交性验证 `[P.16]`

> **核心结论**：对于 $M > 1$ 的一般情形，主方向 $\boldsymbol{u}_i$ 是**协方差矩阵 $\boldsymbol{S}$ 的前 $M$ 个最大特征值所对应的特征向量**。

- **疑问**：$\boldsymbol{S}$ 的特征向量 $\boldsymbol{u}_i$ 是否自然满足正交约束 $\boldsymbol{u}_i^T \boldsymbol{u}_j = 0$（$i \ne j$）？
- 对于任意形如 $\boldsymbol{S} \triangleq \boldsymbol{A}\boldsymbol{A}^T$（其中 $\boldsymbol{A} = \boldsymbol{X} - \overline{\boldsymbol{X}}$）的 $D \times D$ **实对称矩阵 (Real Symmetric Matrix)**，它拥有 $D$ 个两两正交的特征向量（重特征值对应子空间内也可正交化选取）。
- 每个形如 $\boldsymbol{S} \triangleq \boldsymbol{A}\boldsymbol{A}^T$ 的矩阵都可以进行特征分解（谱分解）：

$$
\boldsymbol{S} = \boldsymbol{U} \boldsymbol{\Lambda} \boldsymbol{U}^T
$$

  其中 $\boldsymbol{U}$ 由 $\boldsymbol{S}$ 的单位特征向量按列构成，满足 $\boldsymbol{U}\boldsymbol{U}^T = \boldsymbol{I}$（正交矩阵，同时有 $\boldsymbol{U}^T\boldsymbol{U} = \boldsymbol{I}$）；$\boldsymbol{\Lambda}$ 是由 $\boldsymbol{S}$ 的特征值构成的对角矩阵。

> **原课件注**：按第 12 页定义应有 $\boldsymbol{S} = \frac{1}{N} \boldsymbol{A}\boldsymbol{A}^T$（其中 $\boldsymbol{A} = \boldsymbol{X} - \overline{\boldsymbol{X}}$）；本页标注 $\boldsymbol{S} \triangleq \boldsymbol{A}\boldsymbol{A}^T$ 省略了常数缩放因子 $\frac{1}{N}$，这不影响矩阵的实对称性及特征向量的方向与正交性。

### 2.6 应用示例：特征脸 (Eigenfaces) `[P.17]`

- 输入数据：每张人脸图像作为一个高维数据点；通过 PCA 提取前 25 个主方向（即"特征脸"），即可用平均脸 $\overline{\boldsymbol{x}}$ 与前 7 个主方向的线性组合近似重构人脸：

![输入人脸数据集网格](assets/Lecture10/p17_input_faces.png)
*图：输入数据集中所有人脸图像样本（每张人脸图像为一个数据点） `[P.17]`*

![前 25 个主方向对应的特征脸](assets/Lecture10/p17_top25_eigenfaces.png)
*图：PCA 求得的前 25 个主方向可视化（特征脸） `[P.17]`*

![人脸重构为平均脸加前 7 个特征脸的线性组合](assets/Lecture10/p17_face_reconstruction.png)
*图：单张人脸图像用平均脸与前 7 个特征脸的线性组合近似重构 `[P.17]`*

$$
\boldsymbol{x} \approx \overline{\boldsymbol{x}} + \alpha_1 \boldsymbol{u}_1 + \cdots + \alpha_7 \boldsymbol{u}_7
$$

---

## 三、视角二：最大化方差 (Perspective 2: Maximizing Variance) `[P.18]`

### 3.1 问题建模 (Problem Formulation) `[P.19]`

- **目标**：给定数据集 $\{\boldsymbol{x}^{(n)}\}_{n=1}^N$，寻找一组标准正交方向 $\{\boldsymbol{u}_k\}_{k=1}^M$，使得数据**投影到这些方向上后的方差 (Variance)** 最大化。

![二维散点数据及其最大方差投影方向](assets/Lecture10/p19_max_variance.png)
*图：二维散点数据及使投影方差最大的主方向（红色向量） `[P.19]`*

- **最大化方差等价于尽可能多地保留原始数据的信息**。

### 3.2 第一主方向 $\boldsymbol{u}_1$ `[P.20]`

- 对于第一个方向 $\boldsymbol{u}_1$，我们希望数据沿 $\boldsymbol{u}_1$ 方向投影后的数据 $\{\boldsymbol{u}_1^T \boldsymbol{x}^{(n)}\}_{n=1}^N$ 的方差最大（投影均值为 $\boldsymbol{u}_1^T \overline{\boldsymbol{x}}$）。
- 投影方差的表达式为：

$$
\begin{aligned}
\mathrm{var}
&= \frac{1}{N} \sum_{n=1}^N \left( \boldsymbol{u}_1^T (\boldsymbol{x}^{(n)} - \overline{\boldsymbol{x}}) \right)^2 \\
&= \boldsymbol{u}_1^T \left[ \frac{1}{N} \sum_{n=1}^N (\boldsymbol{x}^{(n)} - \overline{\boldsymbol{x}})(\boldsymbol{x}^{(n)} - \overline{\boldsymbol{x}})^T \right] \boldsymbol{u}_1 \\
&= \boldsymbol{u}_1^T \boldsymbol{S} \boldsymbol{u}_1
\end{aligned}
$$

- 在单位长度约束 **$\boldsymbol{u}_1^T \boldsymbol{u}_1 = 1$** 下，正如视角一所证明的，当 $\boldsymbol{u}_1$ 取为**协方差矩阵 $\boldsymbol{S}$ 最大特征值对应的特征向量**时，投影方差取得最大值。

### 3.3 第二主方向及一般情形 `[P.21]`

- 对于第二个方向 $\boldsymbol{u}_2$，同样希望最大化投影方差：

$$
\mathrm{var} = \boldsymbol{u}_2^T \boldsymbol{S} \boldsymbol{u}_2
$$

  但必须满足正交归一化约束 $\boldsymbol{u}_i^T \boldsymbol{u}_j = \delta_{ij}$，即：

$$
\boldsymbol{u}_2^T \boldsymbol{u}_2 = 1, \qquad \boldsymbol{u}_1^T \boldsymbol{u}_2 = 0
$$

- 由于 $\boldsymbol{u}_1$ 是最大特征值对应的特征向量，可以证明 **$\boldsymbol{u}_2$ 是 $\boldsymbol{S}$ 第二大特征值对应的特征向量**。

> **补充验证**（便于期末推导）：构造拉格朗日函数 $L(\boldsymbol{u}_2, \lambda_2, \gamma) = \boldsymbol{u}_2^T \boldsymbol{S} \boldsymbol{u}_2 - \lambda_2(\boldsymbol{u}_2^T \boldsymbol{u}_2 - 1) - \gamma \boldsymbol{u}_1^T \boldsymbol{u}_2$，对 $\boldsymbol{u}_2$ 求导置零得 $2\boldsymbol{S}\boldsymbol{u}_2 - 2\lambda_2 \boldsymbol{u}_2 - \gamma \boldsymbol{u}_1 = \boldsymbol{0}$。左乘 $\boldsymbol{u}_1^T$ 并利用 $\boldsymbol{S}\boldsymbol{u}_1 = \lambda_1 \boldsymbol{u}_1$ 与 $\boldsymbol{u}_1^T \boldsymbol{u}_2 = 0$，得 $\gamma = 2\boldsymbol{u}_1^T \boldsymbol{S} \boldsymbol{u}_2 = 2\lambda_1 \boldsymbol{u}_1^T \boldsymbol{u}_2 = 0$，故 $\boldsymbol{S}\boldsymbol{u}_2 = \lambda_2 \boldsymbol{u}_2$，取与 $\boldsymbol{u}_1$ 正交的特征向量中特征值最大者即第二大特征值对应特征向量。

> **核心结论 `[P.21]`**：第 $i$ 个主方向 $\boldsymbol{u}_i$ 是样本协方差矩阵
>
> $$
> \boldsymbol{S} = \frac{1}{N} \sum_{n=1}^N (\boldsymbol{x}^{(n)} - \overline{\boldsymbol{x}})(\boldsymbol{x}^{(n)} - \overline{\boldsymbol{x}})^T
> $$
>
> 的第 $i$ 大特征值所对应的特征向量。

---

## 四、视角三：奇异值分解 (Perspective 3: SVD) `[P.22]`

### 4.1 奇异值分解定义 (Singular Value Decomposition, SVD) `[P.23]`

- 对于任意 $M \times N$ 矩阵 $\boldsymbol{A}$，总可以分解为：

$$
\boldsymbol{A} = \boldsymbol{U} \boldsymbol{\Sigma} \boldsymbol{V}^T
$$

![SVD 全分解矩阵维度示意图](assets/Lecture10/p23_svd_diagram.png)
*图：矩阵 $\boldsymbol{A}$ 的奇异值分解（SVD）维度示意图：$\boldsymbol{A}_{M \times N} = \boldsymbol{U}_{M \times M} \boldsymbol{\Sigma}_{M \times N} \boldsymbol{V}^T_{N \times N}$ `[P.23]`*

> **原课件注**：本节 `[P.23-24]` 介绍通用 SVD 时用 $M \times N$ 表示矩阵 $\boldsymbol{A}$ 的一般尺寸，与前文用 $M$ 表示降维后维度不同；在 `[P.25]` 应用于 PCA 时，$\boldsymbol{A} = \widetilde{\boldsymbol{X}}$ 的实际尺寸为 $D \times N$。

- $\boldsymbol{U} = [\boldsymbol{u}_1, \dots, \boldsymbol{u}_M]$ 和 $\boldsymbol{V} = [\boldsymbol{v}_1, \dots, \boldsymbol{v}_N]$，其中 $\boldsymbol{u}_i$ 和 $\boldsymbol{v}_i$ 分别是 $\boldsymbol{A}\boldsymbol{A}^T$ 和 $\boldsymbol{A}^T\boldsymbol{A}$ 的第 $i$ 个特征向量，并满足标准正交条件：

$$
\boldsymbol{u}_i^T \boldsymbol{u}_j = \delta_{ij}, \qquad \boldsymbol{v}_i^T \boldsymbol{v}_j = \delta_{ij}
$$

- $\boldsymbol{\Sigma}$ **仅在对角线上有非零元素**，其对角元为 $\boldsymbol{A}\boldsymbol{A}^T$ 或 $\boldsymbol{A}^T\boldsymbol{A}$ 特征值的平方根（**$\boldsymbol{A}\boldsymbol{A}^T$ 与 $\boldsymbol{A}^T\boldsymbol{A}$ 的非零特征值完全相同**）。
- 对角元 $\Sigma_{ii}$ 称为**奇异值 (Singular Values)**，并按**降序**排列。

### 4.2 紧凑型 SVD 与数值示例 `[P.24]`

- 因为 $\boldsymbol{\Sigma}$ 仅在对角线上有非零元素，矩阵 $\boldsymbol{A}$ 可以等价地写为秩-$1$ 矩阵之和或紧凑型 SVD（Compact / Reduced SVD）：

$$
\boldsymbol{A} = \sum_{i=1}^r \Sigma_{ii} \boldsymbol{u}_i \boldsymbol{v}_i^T = \boldsymbol{U}' \boldsymbol{\Sigma}' \boldsymbol{V}'^T
$$

  其中 $\boldsymbol{u}_i$ 和 $\boldsymbol{v}_i$ 分别是 $\boldsymbol{U}$ 和 $\boldsymbol{V}$ 的第 $i$ 列，$r$ 是 $\boldsymbol{\Sigma}$ 中非零对角元素的个数（即矩阵的秩）。

![紧凑型 SVD 矩阵维度示意图](assets/Lecture10/p24_compact_svd.png)
*图：紧凑型 SVD 维度示意图：$\boldsymbol{A}_{M \times N} = \boldsymbol{U}'_{M \times r} \boldsymbol{\Sigma}'_{r \times r} \boldsymbol{V}'^T_{r \times N}$（图示以 $r=2$ 为例） `[P.24]`*

**数值示例（$7 \times 5$ 矩阵，$r = 3$）**：

$$
\begin{bmatrix}
\mathbf{1} & \mathbf{1} & \mathbf{1} & 0 & 0 \\
\mathbf{3} & \mathbf{3} & \mathbf{3} & 0 & 0 \\
\mathbf{4} & \mathbf{4} & \mathbf{4} & 0 & 0 \\
\mathbf{5} & \mathbf{5} & \mathbf{5} & 0 & 0 \\
0 & \mathbf{2} & 0 & \mathbf{4} & \mathbf{4} \\
0 & 0 & 0 & \mathbf{5} & \mathbf{5} \\
0 & \mathbf{1} & 0 & \mathbf{2} & \mathbf{2}
\end{bmatrix}
=
\begin{bmatrix}
\mathbf{0.13} & 0.02 & -0.01 \\
\mathbf{0.41} & 0.07 & -0.03 \\
\mathbf{0.55} & 0.09 & -0.04 \\
\mathbf{0.68} & 0.11 & -0.05 \\
0.15 & \mathbf{-0.59} & \mathbf{0.65} \\
0.07 & \mathbf{-0.73} & \mathbf{-0.67} \\
0.07 & \mathbf{-0.29} & \mathbf{0.32}
\end{bmatrix}
\begin{bmatrix}
\mathbf{12.4} & 0 & 0 \\
0 & \mathbf{9.5} & 0 \\
0 & 0 & \mathbf{1.3}
\end{bmatrix}
\begin{bmatrix}
\mathbf{0.56} & \mathbf{0.59} & \mathbf{0.56} & 0.09 & 0.09 \\
0.12 & -0.02 & 0.12 & \mathbf{-0.69} & \mathbf{-0.69} \\
0.40 & \mathbf{-0.80} & 0.40 & 0.09 & 0.09
\end{bmatrix}
$$

> **原课件注**：该经典数值示例（出自 *MMDS* 教材）存在两处细微印刷误差：(1) 奇异值与矩阵元素有截断/舍入（精确奇异值约为 `12.48, 9.51, 1.35`）；(2) 第 3 列 $\boldsymbol{u}_3$ 与第 3 行 $\boldsymbol{v}_3^T$ 之间相差一个整体负号（若保留 $\boldsymbol{v}_3^T = [0.40, -0.80, 0.40, 0.09, 0.09]$，则 $\boldsymbol{u}_3$ 应取相反符号 $[+0.01, +0.03, +0.04, +0.05, -0.65, +0.68, -0.33]^T$ 才能正确重构 $\boldsymbol{A}$）。

### 4.3 用 SVD 直接求解 PCA `[P.25]`

- 矩阵 $\boldsymbol{A}$ 的 SVD 分解中的左奇异向量 $\boldsymbol{u}_i$ 正是 $\boldsymbol{A}\boldsymbol{A}^T$ 对应其第 $i$ 大特征值的特征向量。
- 令 $\boldsymbol{A} = \widetilde{\boldsymbol{X}}$，其中中心化数据矩阵定义为：

$$
\widetilde{\boldsymbol{X}} \triangleq \left[\boldsymbol{x}^{(1)} - \overline{\boldsymbol{x}},\; \boldsymbol{x}^{(2)} - \overline{\boldsymbol{x}},\; \dots,\; \boldsymbol{x}^{(N)} - \overline{\boldsymbol{x}}\right]
$$

  则有：

$$
\begin{aligned}
\widetilde{\boldsymbol{X}}\widetilde{\boldsymbol{X}}^T
&= \sum_{n=1}^N (\boldsymbol{x}^{(n)} - \overline{\boldsymbol{x}})(\boldsymbol{x}^{(n)} - \overline{\boldsymbol{x}})^T \\
&= N \cdot \boldsymbol{S}
\end{aligned}
$$

  $\implies$ **$\widetilde{\boldsymbol{X}}\widetilde{\boldsymbol{X}}^T$ 的特征向量与协方差矩阵 $\boldsymbol{S}$ 的特征向量完全相同**。

> **核心结论 `[P.25]`**：通过对中心化数据矩阵 $\widetilde{\boldsymbol{X}}$ 执行 SVD，可以直接得到数据 $\{\boldsymbol{x}^{(n)}\}_{n=1}^N$ 的主方向——它们正是左奇异矩阵 $\boldsymbol{U}$ 的各列向量。

> **原课件注**：此处符号 $\widetilde{\boldsymbol{X}}$ 表示**中心化后的原始数据矩阵**（$D \times N$），需注意与第 7、11 页中表示“低维重构近似向量”的 $\widetilde{\boldsymbol{x}}$ / $\widetilde{\boldsymbol{x}}^{(n)}$ 区分。

### 4.4 思考题：从 SVD 读取主方向与投影系数 `[P.26]`

- **问题**：给定如下图所示的中心化数据矩阵 $\widetilde{\boldsymbol{X}}$ 的 SVD 分解：
  1. 主方向以及各样本 $\widetilde{\boldsymbol{x}}^{(n)}$ 的系数 $\alpha_i$ 分别是什么？

![中心化数据矩阵的完整 SVD 分解示意图](assets/Lecture10/p26_svd_full.png)
*图：中心化数据矩阵 $\widetilde{\boldsymbol{X}} = \boldsymbol{U}\boldsymbol{\Sigma}\boldsymbol{V}^T$ 的 SVD 分解示意图 `[P.26]`*

  2. 如果只保留前两个主方向，系数 $\alpha_i$ 又是什么？

![中心化数据矩阵仅保留前两个主方向的截断 SVD 示意图](assets/Lecture10/p26_svd_top2.png)
*图：仅保留前两个主方向时的近似分解 $\widetilde{\boldsymbol{X}} \approx \boldsymbol{U}_2 \boldsymbol{\Sigma}_2 \boldsymbol{V}_2^T$ 示意图 `[P.26]`*

> **思考题解答（补充推导）**：
> 1. **完整分解时**：
>    - 主方向为左奇异矩阵 $\boldsymbol{U}$ 的各列向量 $\boldsymbol{u}_1, \boldsymbol{u}_2, \dots$（按奇异值 $\Sigma_{11} \ge \Sigma_{22} \ge \cdots$ 降序排列）。
>    - 因每个样本的系数满足 $\alpha_i^{(n)} = \boldsymbol{u}_i^T \widetilde{\boldsymbol{x}}^{(n)}$，写成矩阵形式，全部样本的系数矩阵为：
>      $$
>      \boldsymbol{U}^T \widetilde{\boldsymbol{X}} = \boldsymbol{U}^T (\boldsymbol{U}\boldsymbol{\Sigma}\boldsymbol{V}^T) = \boldsymbol{\Sigma}\boldsymbol{V}^T
>      $$
>      故第 $n$ 个样本 $\widetilde{\boldsymbol{x}}^{(n)}$ 的投影系数向量即矩阵 $\boldsymbol{\Sigma}\boldsymbol{V}^T$ 的第 $n$ 列，分量形式为 $\alpha_i^{(n)} = \Sigma_{ii} (\boldsymbol{V}^T)_{in}$。
> 2. **仅保留前两个主方向时**：
>    - 记 $\boldsymbol{U}_2 = [\boldsymbol{u}_1, \boldsymbol{u}_2]$、$\boldsymbol{\Sigma}_2 = \operatorname{diag}(\Sigma_{11}, \Sigma_{22})$、$\boldsymbol{V}_2 = [\boldsymbol{v}_1, \boldsymbol{v}_2]$，截断近似为 $\widetilde{\boldsymbol{X}} \approx \boldsymbol{U}_2 \boldsymbol{\Sigma}_2 \boldsymbol{V}_2^T$。
>    - 系数矩阵为 $\boldsymbol{\Sigma}_2 \boldsymbol{V}_2^T$（$2 \times N$ 矩阵），即第 $n$ 个样本的两个投影系数为 $\alpha_1^{(n)} = \Sigma_{11}(\boldsymbol{V}^T)_{1n}$、$\alpha_2^{(n)} = \Sigma_{22}(\boldsymbol{V}^T)_{2n}$。

---

## 五、PCA 的其他应用 (Other Applications of PCA) `[P.27]`

### 5.1 图像压缩 (Image Compression) `[P.28-30]`

- 将下图尺寸为 $372 \times 492$ 的灰度图像划分为许多 $12 \times 12$ 的图像块（Patch，每块展平后为 $144$ 维向量）`[P.28]`：
  - 将每个图像块视为一个数据样本；
  - 对所有图像块执行 PCA。

![用于图像压缩实验的原始灰度蝴蝶图像](assets/Lecture10/p28_butterfly.png)
*图：尺寸为 $372 \times 492$ 的原始灰度测试图像 `[P.28]`*

- **重构误差曲线与前 6 个主成分可视化 `[P.29]`**：随着保留的 PCA 维度增加（横轴 `PCA dim` 从 $0$ 增至 $150$），相对重构误差（`Relative rec. error`）迅速下降，保留约 25–50 维时误差已非常小；下方展示了前 6 个 $12 \times 12$ 主成分基底，可见其对应从低频到较高频的局部亮暗纹理模式。

![相对重构误差随 PCA 主成分数量的变化曲线](assets/Lecture10/p29_rec_error_curve.png)
*图：相对重构误差随 PCA 保留维度的变化曲线 `[P.29]`*

![前 6 个 PCA 主成分可视化](assets/Lecture10/p29_top6_components.png)
*图：$12 \times 12$ 图像块上提取的前 6 个 PCA 主成分可视化 `[P.29]`*

- **不同主成分数量的压缩重构对比 `[P.30]`**：仅保留前 60 个主成分时图像与原图几乎无视觉差异；即使只保留前 16 个主成分（相比原 $144$ 维大幅压缩），蝴蝶主体轮廓与纹理仍清晰可辨。

![使用前 60 个主成分重构的图像](assets/Lecture10/p30_recon_60.png)
*图：使用前 60 个 PCA 主成分重构的图像 `[P.30]`*

![使用前 16 个主成分重构的图像](assets/Lecture10/p30_recon_16.png)
*图：使用前 16 个 PCA 主成分重构的图像 `[P.30]`*

### 5.2 图像去噪 (Denoising) `[P.31]`

- 将含噪图像同样分块并执行 PCA，仅使用**前 15 个主成分**进行重构，可以有效去除高频随机噪声点（尽管图像会略有平滑模糊）。

![含噪蝴蝶图像](assets/Lecture10/p31_noisy.png)
*图：含随机噪声的原始图像（Noisy Image） `[P.31]`*

![使用前 15 个主成分重构的去噪图像](assets/Lecture10/p31_denoised.png)
*图：使用前 15 个主成分重构后的去噪图像（Denoised Image） `[P.31]`*

---

> **复习总结（补充对照）**：PCA 的三种等价视角
>
> | 视角 | 核心目标 | 关键矩阵 / 约束 | 主方向 $\boldsymbol{u}_i$ 与投影系数 |
> | :--- | :--- | :--- | :--- |
> | 最小化重构误差 | $\min \frac{1}{N}\sum_{n=1}^N \|(\boldsymbol{x}^{(n)} - \overline{\boldsymbol{x}}) - \sum_{i=1}^M \alpha_i^{(n)}\boldsymbol{u}_i\|^2$ | 协方差矩阵 $\boldsymbol{S}$，$\boldsymbol{u}_i^T \boldsymbol{u}_j = \delta_{ij}$ | $\boldsymbol{S}$ 的前 $M$ 大特征值对应的特征向量；$\alpha_i^{(n)} = \boldsymbol{u}_i^T(\boldsymbol{x}^{(n)} - \overline{\boldsymbol{x}})$ |
> | 最大化方差 | $\max \boldsymbol{u}_i^T \boldsymbol{S} \boldsymbol{u}_i$ | 协方差矩阵 $\boldsymbol{S}$，$\boldsymbol{u}_i^T \boldsymbol{u}_j = \delta_{ij}$ | 与视角一同解：$\boldsymbol{S}$ 的前 $M$ 大特征值对应的特征向量 |
> | 奇异值分解 (SVD) | 对中心化数据矩阵 $\widetilde{\boldsymbol{X}} = \boldsymbol{U}\boldsymbol{\Sigma}\boldsymbol{V}^T$ 分解 | $\widetilde{\boldsymbol{X}}\widetilde{\boldsymbol{X}}^T = N \boldsymbol{S}$ | 左奇异矩阵 $\boldsymbol{U}$ 的前 $M$ 列；系数矩阵为 $\boldsymbol{\Sigma}_M \boldsymbol{V}_M^T$ |
