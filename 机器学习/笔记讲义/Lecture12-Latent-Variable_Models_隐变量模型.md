# Lecture 12：隐变量模型 (Latent-Variable Models)

> **课程信息**：中山大学《机器学习》（Machine Learning）｜授课教师：苏勤亮（Qinliang Su）｜原课件：[`Lecture12-Latent-Variable Models.pdf`](../课件/苏勤亮PPT/Lecture12-Latent-Variable%20Models.pdf)｜日期：`11/21/24`｜总页数：`29` 页
>
> **页码说明**：原课件第 23 页后右下角页脚编号由 `23` 直接跳至 `26`–`31`；本文统一使用 PDF 实际页码 `[P.1]`–`[P.29]` 标注，并在相关小节括注原页脚编号。

## 课程大纲 (Outline) `[P.1-2]`

1. 隐变量模型简介 (Introduction of Latent-Variable Models)
2. 高斯隐变量模型 (Gaussian Latent-Variable Model)
3. 高斯混合模型 (Gaussian Mixture Model)
4. 其他隐变量模型示例 (Examples of other LVMs)

---

## 一、隐变量模型简介 (Introduction of Latent-Variable Models) `[P.3]`

### 1.1 无监督概率建模 (Unsupervised Probabilistic Modeling) `[P.3]`

- 在**监督学习 (Supervised Learning)** 中，回归与分类问题都可以理解为学习**条件概率分布 (Conditional Probability Distribution)**：

$$
p(y \mid \boldsymbol{x}; \boldsymbol{w})
$$

  - 在回归任务中，条件概率密度函数（pdf）通常假设为高斯形式：

$$
p(y \mid \boldsymbol{x}; \boldsymbol{w}) = \mathcal{N}(y; \boldsymbol{w}^T \boldsymbol{x}, \sigma^2)
$$

  - 在分类任务中，条件概率分布通常假设为伯努利分布（二分类）或分类分布（多分类）形式：

$$
p(y \mid \boldsymbol{x}) = (\sigma(\boldsymbol{x}\boldsymbol{w}))^y \cdot (1 - \sigma(\boldsymbol{x}\boldsymbol{w}))^{1-y}
$$

$$
p(\boldsymbol{y} \mid \boldsymbol{x}) = \prod_{k=1}^{K} \left[\mathrm{softmax}_k(\boldsymbol{W}\boldsymbol{x})\right]^{y_k}
$$

> **原课件注**：`[P.3]` 分类公式中省略了条件参数 $; \boldsymbol{w}$（或 $; \boldsymbol{W}$），且二分类内积写作 $\boldsymbol{x}\boldsymbol{w}$（若 $\boldsymbol{x}, \boldsymbol{w}$ 均为列向量，严谨写法通常为 $\boldsymbol{w}^T \boldsymbol{x}$）。

#### 无监督学习视角与单高斯模型的局限 `[P.4]`

- **无监督学习 (Unsupervised Learning)** 同样可以从学习概率分布的视角来理解，但它只关注**输入数据 $\boldsymbol{x}$ 的分布**：

$$
p(\boldsymbol{x}; \boldsymbol{w})
$$

- 对高维输入 $\boldsymbol{x}$ 建模比对标签 $y$ 建模困难得多。一种朴素的做法是将 $p(\boldsymbol{x}; \boldsymbol{w})$ 限制为单个高斯分布：

$$
p(\boldsymbol{x}; \boldsymbol{w}) = \mathcal{N}(\boldsymbol{x}; \boldsymbol{\mu}, \boldsymbol{\Sigma})
$$

  - 优化均值向量 $\boldsymbol{\mu}$ 与协方差矩阵 $\boldsymbol{\Sigma}$，以最佳方式描述训练数据点 $\{\boldsymbol{x}^{(n)}\}_{n=1}^{N}$。

![二维合成数据点与单高斯分布拟合的等高线图（1st/2nd/3rd 标准差椭圆 SDE）](assets/Lecture12/p04_2d_gaussian.png)
*图：使用单个二维高斯分布拟合合成样本点及第 1/2/3 倍标准差椭圆（SDE）`[P.4]`*

> **核心结论**：显然，单个高斯分布的表达能力非常有限。

### 1.2 隐变量如何产生？(How do Latent Variables Arise?) `[P.5]`

#### 原因 1：通过组合简单模型构建强表达能力模型 `[P.5]`

- 假设存在一个简单的**分类分布 (Categorical Distribution)** $p(z) = \mathrm{Cat}(K, \boldsymbol{\pi})$ 和一个高斯分布 $p(x) = \mathcal{N}(x \mid \mu, \sigma^2)$。
- 若将它们各自独立使用，只能建模简单的统计关系。
- 但如果将它们组合为联合分布 $p(x, z) = p(x \mid z)p(z)$，则由此诱导出的边缘分布 $p(x)$ 会具有强得多的表达能力：

$$
p(x) = \sum_{z} p(x \mid z)p(z) = \sum_{k=1}^{K} \pi_k \mathcal{N}(x \mid \mu_k, \sigma_k^2)
$$

> **原课件注**：`[P.5]` 求和式 $\sum_{k=1}^{K}$ 内部原课件误将下标 $k$ 写为 $z$（即 $\pi_z \mathcal{N}(x \mid \mu_z, \sigma_z^2)$），本文按求和指标修正为 $k$。

![K=3 的一维高斯混合分布密度曲线](assets/Lecture12/p05_1d_gmm_k3.png)
*图：三个高斯分量（蓝线）加权组合形成多峰边缘分布（红线，$K=3$）`[P.5]`*

- 从理论上讲，只要分量数足够多，此类混合分布能够表示任意复杂的分布。

#### 原因 2：数据中存在的隐含结构 `[P.6]`

1. **具有隐含聚类结构的数据**：先采样所属类别的**隐变量 (Latent Variable)** $z_n$，再从对应高斯分布生成观测样本 $x_n$：

$$
z_n \sim \mathrm{Cat}(K, \boldsymbol{\pi})
$$

$$
x_n \sim \mathcal{N}(x_n \mid \boldsymbol{\mu}_{z_n}, \boldsymbol{\Sigma}_{z_n})
$$

> **原课件注**：`[P.6]` 第二式原课件写作 $x_n \sim \mathcal{N}(x \mid \boldsymbol{\mu}_{z_n}, \boldsymbol{\Sigma}_{z_n})$（括号内随机变量略去了下标 $n$，且 $x$ 未加粗）。

![隐含聚类结构对应的概率图 z->x 与二维四簇散点分布](assets/Lecture12/p06_cluster_lvm.png)
*图：聚类数据的生成有向图 $z \to x$ 及其对应的多簇散点分布 `[P.6]`*

2. **文档主题模型 (Topic Model)**（详见第 4.3 节 LDA）。
3. **图像建模 (Image Modeling)**：人脸图像 $x$ 可视为由种族（Ethnicity）、性别（Gender，$z_1$）、眼睛颜色（Eye color）、发色（Hair color）、姿态（Pose，$z_k$）等高层隐变量共同生成。

![人脸图像建模中的隐变量概率图模型](assets/Lecture12/p06_image_lvm.png)
*图：抽象隐变量模型 $z \to x$ 与人脸图像高层属性生成图 `[P.6]`*

- 在上述例子中，隐变量 $\boldsymbol{z}$ 通常对应数据的**高层特征**。
- **核心观点**：如果尊重并建模数据中的隐含结构，就能获得**更具可解释性**的模型。

### 1.3 隐变量模型的一般形式 (LVMs in General Form) `[P.7]`

- **隐变量模型 (Latent-Variable Model, LVM)**：包含隐变量的概率模型，一般记为：

$$
p(\boldsymbol{x}, \boldsymbol{z})
$$

  - $\boldsymbol{x}$ 是我们**关注的随机变量**（观测变量）；
  - $\boldsymbol{z}$ 是**隐变量**（又称干扰变量，nuisance variable）。

- 有时模型中可能存在多个隐变量 $\boldsymbol{z}_1, \boldsymbol{z}_2, \cdots, \boldsymbol{z}_K$：

$$
p(\boldsymbol{x}, \boldsymbol{z}_1, \boldsymbol{z}_2, \cdots, \boldsymbol{z}_K)
$$

- 关于关注变量 $\boldsymbol{x}$ 的边缘概率模型可通过对隐变量积分得到（离散隐变量则改为求和）：

$$
p(\boldsymbol{x}) = \int_{\boldsymbol{z}} p(\boldsymbol{x}, \boldsymbol{z}) \, d\boldsymbol{z} \qquad \text{或} \qquad p(\boldsymbol{x}) = \int_{\boldsymbol{z}_1 \cdots \boldsymbol{z}_K} p(\boldsymbol{x}, \boldsymbol{z}_1, \cdots, \boldsymbol{z}_K) \, d\boldsymbol{z}_1 \cdots d\boldsymbol{z}_K
$$

---

## 二、高斯隐变量模型 (Gaussian Latent-Variable Model) `[P.8]`

### 2.1 模型定义与生成视图 `[P.9]`

- 假设**先验分布 (Prior Distribution)** 与条件**似然函数 (Likelihood Function)** 均为独立高斯分布：

$$
\text{先验分布：}\quad p(\boldsymbol{z}) = \mathcal{N}(\boldsymbol{z}; \boldsymbol{0}, \boldsymbol{I})
$$

$$
\text{似然函数：}\quad p(\boldsymbol{x} \mid \boldsymbol{z}) = \mathcal{N}(\boldsymbol{x}; \boldsymbol{W}\boldsymbol{z} + \boldsymbol{\mu}, \sigma^2 \boldsymbol{I})
$$

- 实际上，该模型描述了数据样本 $\boldsymbol{x}$ 的**生成过程**：其中 $\boldsymbol{z} = [z_1, \cdots, z_M]$、$\boldsymbol{x} = [x_1, \cdots, x_D]$（在模型中通常视为列向量，即 $\boldsymbol{z} \in \mathbb{R}^M$、$\boldsymbol{x} \in \mathbb{R}^D$、$\boldsymbol{W} \in \mathbb{R}^{D \times M}$）。

![高斯隐变量模型从隐变量 z 到观测变量 x 的生成有向图](assets/Lecture12/p09_gaussian_lvm_graph.png)
*图：高斯隐变量模型有向图表示（上层未着色圆为隐变量 $z_1, \dots, z_M$，下层灰色圆为观测变量 $x_1, \dots, x_D$，连接权重为 $\boldsymbol{W}$）`[P.9]`*

### 2.2 训练目标 (Training Objective) `[P.10]`

- 给定训练样本 $\{\boldsymbol{x}_n\}_{n=1}^{N}$，问题转化为如何训练模型 $p(\boldsymbol{x}, \boldsymbol{z})$，使其能够最好地描述数据。
- 模型参数 $\boldsymbol{W}$（以及 $\boldsymbol{\mu}, \sigma^2$）可通过最大化**对数似然 (Log-likelihood)** 进行学习：

$$
\max_{\boldsymbol{W}} \sum_{n=1}^{N} \log p(\boldsymbol{x}_n)
$$

- 然而在隐变量模型中，我们直接拥有的是**联合概率密度函数**：

$$
p(\boldsymbol{x}_n, \boldsymbol{z}_n) = p(\boldsymbol{x}_n \mid \boldsymbol{z}_n) p(\boldsymbol{z}_n) = \mathcal{N}(\boldsymbol{x}_n; \boldsymbol{W}\boldsymbol{z}_n + \boldsymbol{\mu}, \sigma^2 \boldsymbol{I}) \mathcal{N}(\boldsymbol{z}_n; \boldsymbol{0}, \boldsymbol{I})
$$

> **核心矛盾**：我们手头拥有的是联合分布 $p(\boldsymbol{x}_n, \boldsymbol{z}_n)$，但真正需要优化的是边缘分布 $p(\boldsymbol{x}_n)$。

### 2.3 边缘分布 $p(\boldsymbol{x})$ (Marginal Distribution $p(\boldsymbol{x})$) `[P.11]`

- 最直接的方法是先对隐变量积分计算出边缘 pdf：

$$
p(\boldsymbol{x}_n) = \int_{\boldsymbol{z}_n} p(\boldsymbol{x}_n, \boldsymbol{z}_n) \, d\boldsymbol{z}_n
$$

- 在大多数场景下，由于积分的存在，导出 $p(\boldsymbol{x}_n)$ 的解析表达式是不可能的。
- **但在高斯情形下**，我们可以轻松求出其闭式边缘分布：

$$
p(\boldsymbol{x}_n) = \mathcal{N}(\boldsymbol{x}_n; \boldsymbol{\mu}, \boldsymbol{W}\boldsymbol{W}^T + \sigma^2 \boldsymbol{I})
$$

#### 推导边缘分布的简便方法 `[P.12]`

- 由联合分布 $\mathcal{N}(\boldsymbol{x}_n; \boldsymbol{W}\boldsymbol{z}_n + \boldsymbol{\mu}, \sigma^2 \boldsymbol{I})\mathcal{N}(\boldsymbol{z}_n; \boldsymbol{0}, \boldsymbol{I})$，数据点 $\boldsymbol{x}_n$ 可理解为通过如下线性加噪过程生成：

$$
\boldsymbol{x}_n = \boldsymbol{\mu} + \boldsymbol{W}\boldsymbol{z}_n + \boldsymbol{\epsilon}_n
$$

  其中 $\boldsymbol{z}_n \sim \mathcal{N}(\boldsymbol{0}, \boldsymbol{I})$ 且 $\boldsymbol{\epsilon}_n \sim \mathcal{N}(\boldsymbol{0}, \sigma^2 \boldsymbol{I})$（二者相互独立）。

> **原课件注**：`[P.12]` 原文写作 $\boldsymbol{z}_n \sim \mathcal{N}(\boldsymbol{z}_n; \boldsymbol{0}, \boldsymbol{I})$ 及 $\boldsymbol{\epsilon}_n \sim \mathcal{N}(\boldsymbol{z}_n; \boldsymbol{0}, \sigma^2 \boldsymbol{I})$，其中第二个分布内将 $\boldsymbol{\epsilon}_n$ 误写为 $\boldsymbol{z}_n$，且在波浪号 $\sim$ 右侧混用了密度函数记号。

- 即数据 $\boldsymbol{x}_n$ 可看作由 $\boldsymbol{z}_n$ 与 $\boldsymbol{\epsilon}_n$ 按 $\boldsymbol{x}_n = \boldsymbol{\mu} + \boldsymbol{W}\boldsymbol{z}_n + \boldsymbol{\epsilon}_n$ 生成。

> **定理 (Theorem)**：高斯随机变量的线性组合仍服从高斯分布。

#### 计算均值与协方差 `[P.13]`

- 因此 $\boldsymbol{x}_n$ 也服从高斯分布；高斯分布完全由其**均值**与**协方差**唯一确定：

$$
\begin{aligned}
\text{均值 (Mean)：}\quad & \mathbb{E}[\boldsymbol{x}_n] = \boldsymbol{\mu} + \boldsymbol{W}\mathbb{E}[\boldsymbol{z}_n] + \mathbb{E}[\boldsymbol{\epsilon}_n] = \boldsymbol{\mu} \\
\text{协方差 (Covariance)：}\quad & \mathbb{E}[(\boldsymbol{x}_n - \boldsymbol{\mu})(\boldsymbol{x}_n - \boldsymbol{\mu})^T] = \boldsymbol{W}\mathbb{E}[\boldsymbol{z}_n \boldsymbol{z}_n^T]\boldsymbol{W}^T + \mathbb{E}[\boldsymbol{\epsilon}_n \boldsymbol{\epsilon}_n^T] = \boldsymbol{W}\boldsymbol{W}^T + \sigma^2 \boldsymbol{I}
\end{aligned}
$$

  （由于 $\boldsymbol{z}_n$ 与 $\boldsymbol{\epsilon}_n$ 相互独立且零均值，交叉项 $\mathbb{E}[\boldsymbol{z}_n \boldsymbol{\epsilon}_n^T] = \boldsymbol{0}$。）

- 由此得到 $\boldsymbol{x}_n$ 的边缘分布：

$$
p(\boldsymbol{x}_n) = \mathcal{N}(\boldsymbol{x}_n; \boldsymbol{\mu}, \boldsymbol{W}\boldsymbol{W}^T + \sigma^2 \boldsymbol{I})
$$

### 2.4 通过最大化 $\log p(\boldsymbol{x})$ 训练 (Training by Maximizing $\log p(\boldsymbol{x})$) `[P.14]`

- 给定训练集 $\{\boldsymbol{x}_n\}_{n=1}^{N}$，为了学习 $\boldsymbol{W}$、$\boldsymbol{\mu}$ 和 $\sigma^2$，需要最大化数据集的对数概率 $\log p(\boldsymbol{x}_1, \cdots, \boldsymbol{x}_N)$。
- 由样本独立同分布及 $p(\boldsymbol{x}_n) = \mathcal{N}(\boldsymbol{x}_n; \boldsymbol{\mu}, \boldsymbol{W}\boldsymbol{W}^T + \sigma^2 \boldsymbol{I})$，有：

$$
\log p(\boldsymbol{x}_1, \cdots, \boldsymbol{x}_N) = \sum_{n=1}^{N} \log \mathcal{N}(\boldsymbol{x}_n; \boldsymbol{\mu}, \boldsymbol{W}\boldsymbol{W}^T + \sigma^2 \boldsymbol{I})
$$

- 展开高斯分布密度表达式可得：

$$
\log p(\boldsymbol{x}_1, \cdots, \boldsymbol{x}_N) = -\frac{ND}{2}\log 2\pi - \frac{N}{2}\log \det(\boldsymbol{W}\boldsymbol{W}^T + \sigma^2 \boldsymbol{I}) - \frac{1}{2}\sum_{n=1}^{N} (\boldsymbol{x}_n - \boldsymbol{\mu})^T (\boldsymbol{W}\boldsymbol{W}^T + \sigma^2 \boldsymbol{I})^{-1} (\boldsymbol{x}_n - \boldsymbol{\mu})
$$

#### 求导与闭式解 `[P.15]`

- 令 $\frac{\partial \log p(\boldsymbol{x}_1, \cdots, \boldsymbol{x}_N)}{\partial \boldsymbol{\mu}} = \boldsymbol{0}$，得到均值参数的闭式解：

$$
\boldsymbol{\mu} = \frac{\sum_{n=1}^{N} \boldsymbol{x}_n}{N}
$$

- 常用矩阵微积分求导公式（原课件蓝框参考）：

$$
\frac{\partial \ln \det(\boldsymbol{X})}{\partial \boldsymbol{X}} = (\boldsymbol{X}^{-1})^T, \qquad \frac{\partial \operatorname{trace}(\boldsymbol{X}^{-1}\boldsymbol{B})}{\partial \boldsymbol{X}} = -(\boldsymbol{X}^{-1}\boldsymbol{B}\boldsymbol{X}^{-1})^T
$$

> **原课件注**：`[P.15]` 右侧蓝框内第二式原课件误多写了一个 $\ln$，写作 $\frac{\partial \ln \operatorname{trace}(\boldsymbol{X}^{-1}\boldsymbol{B})}{\partial \boldsymbol{X}} = -(\boldsymbol{X}^{-1}\boldsymbol{B}\boldsymbol{X}^{-1})^T$；实际矩阵求导公式中无 $\ln$。

- 记 $\boldsymbol{\Sigma} = \boldsymbol{W}\boldsymbol{W}^T + \sigma^2 \boldsymbol{I}$，将二次型写成迹 $\operatorname{trace}(\boldsymbol{\Sigma}^{-1}(\boldsymbol{x}_n - \boldsymbol{\mu})(\boldsymbol{x}_n - \boldsymbol{\mu})^T)$ 后对 $\boldsymbol{\Sigma}$ 求导（并利用 $\boldsymbol{\Sigma}$ 对称性）：

$$
\begin{aligned}
\frac{\partial \log p(\boldsymbol{x}_1, \cdots, \boldsymbol{x}_N)}{\partial \boldsymbol{\Sigma}} &= -\frac{N}{2}\boldsymbol{\Sigma}^{-1} + \frac{1}{2}\sum_{n=1}^{N} \boldsymbol{\Sigma}^{-1}(\boldsymbol{x}_n - \boldsymbol{\mu})(\boldsymbol{x}_n - \boldsymbol{\mu})^T \boldsymbol{\Sigma}^{-1} \\
&= -\frac{N}{2}\boldsymbol{\Sigma}^{-1} + \frac{N}{2}\boldsymbol{\Sigma}^{-1}\boldsymbol{S}\boldsymbol{\Sigma}^{-1}
\end{aligned}
$$

  其中 $\boldsymbol{S} = \frac{1}{N}\sum_{n=1}^{N}(\boldsymbol{x}_n - \boldsymbol{\mu})(\boldsymbol{x}_n - \boldsymbol{\mu})^T$ 为样本协方差矩阵。

> **原课件注**：`[P.15]` 求导第一行中原课件误将 $\boldsymbol{\mu}$ 写作 $\boldsymbol{\mu}_n$，本文修正为全局均值 $\boldsymbol{\mu}$。

- 令导数为零，无约束情形下可得 $\boldsymbol{\Sigma} = \boldsymbol{S}$。
- 当 $\boldsymbol{\Sigma}$ 受限于 $\boldsymbol{\Sigma} = \boldsymbol{W}\boldsymbol{W}^T + \sigma^2 \boldsymbol{I}$ 的结构时，可以进一步导出：

$$
\boldsymbol{W} = \boldsymbol{U}(\boldsymbol{\Lambda} - \sigma^2 \boldsymbol{I})^{\frac{1}{2}}
$$

  - $\boldsymbol{U}$ 的各列由样本协方差矩阵 $\boldsymbol{S}$ 的**前 $M$ 个最大特征值对应的特征向量**组成；
  - $\boldsymbol{\Lambda}$ 是包含 $\boldsymbol{S}$ 的**前 $M$ 个最大特征值**的对角矩阵。（注：一般意义上 $\boldsymbol{W}$ 可右乘任意 $M \times M$ 正交旋转矩阵 $\boldsymbol{R}$ 而保持 $\boldsymbol{W}\boldsymbol{W}^T$ 不变。）

### 2.5 与 PCA 的关系 (Relation to PCA) `[P.16]`

- 将所得权重矩阵表达式

$$
\boldsymbol{W} = \boldsymbol{U}(\boldsymbol{\Lambda} - \sigma^2 \boldsymbol{I})^{\frac{1}{2}}
$$

  与主成分分析（PCA）得到的**主成分 (Principal Components)** 矩阵 $\boldsymbol{U}$ 进行比较，可以看到：

  - $\boldsymbol{W}$ 可视为数据 $\boldsymbol{x}_n$ 的**未归一化主成分**，其中第 $i$ 个主成分方向被系数 $\sqrt{\lambda_i - \sigma^2}$ 进行了缩放。

> **核心结论**：高斯隐变量模型即被称为**概率主成分分析 (Probabilistic PCA, PPCA)**。

---

## 三、高斯混合模型 (Gaussian Mixture Model) `[P.17]`

### 3.1 高斯混合分布 (Gaussian Mixture Distributions) `[P.18]`

- **高斯混合模型 (Gaussian Mixture Model, GMM)** 的分布表达式为：

$$
p(\boldsymbol{x}) = \sum_{k=1}^{K} \pi_k \mathcal{N}(\boldsymbol{x}; \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k)
$$

  - $K$ 为高斯分量的个数；
  - $\pi_k$ 为第 $k$ 个高斯分量的权重（混合系数），满足 $\sum_{k=1}^{K} \pi_k = 1$（且 $\pi_k \ge 0$）；
  - $\boldsymbol{\mu}_k$ 和 $\boldsymbol{\Sigma}_k$ 分别为第 $k$ 个高斯分布的均值向量与协方差矩阵。

![高斯混合分布的一维密度曲线、二维等高线（权重 0.5/0.3/0.2）及三维密度曲面](assets/Lecture12/p18_gmm_views.png)
*图：高斯混合分布的三种可视化——一维多峰曲线（左）、二维等高线与各分量权重（中）、三维概率密度曲面（右）`[P.18]`*

#### 单高斯与混合高斯拟合效果对比 `[P.19]`

- 对于具有明显双簇分布特征的绿色样本点，若仅用**单个高斯分布**拟合则效果很差。

![单个高斯分布拟合双簇绿色样本点的等高线图](assets/Lecture12/p19_single_gaussian_fit.png)
*图：单高斯分布无法准确刻画双簇数据结构 `[P.19]`*

- 而若采用**两个高斯分布的混合模型**进行建模，则能够很好地贴合数据的双簇分布形态。

![两个高斯分布混合拟合双簇绿色样本点的等高线图](assets/Lecture12/p19_two_gaussian_fit.png)
*图：双高斯混合模型能够准确捕捉两个数据簇的位置与形状 `[P.19]`*

### 3.2 将高斯混合分布表示为隐变量模型 (Representing Gaussian Mixture Distribution as LVM) `[P.20]`

- 对于隐变量模型 $p(\boldsymbol{x}, \boldsymbol{z})$，若将其条件分布 $p(\boldsymbol{x} \mid \boldsymbol{z})$ 与先验分布 $p(\boldsymbol{z})$ 设定为：

$$
p(\boldsymbol{x} \mid \boldsymbol{z} = \boldsymbol{1}_k) = \mathcal{N}(\boldsymbol{x}; \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k)
$$

$$
p(\boldsymbol{z} = \boldsymbol{1}_k) = \pi_k
$$

  - $\boldsymbol{z}$ 只能取**独热向量 (One-hot Vector)**，其中 $\boldsymbol{1}_k$ 表示第 $k$ 个元素为 $1$、其余元素均为 $0$ 的向量；
  - $p(\boldsymbol{z} = \boldsymbol{1}_k) = \pi_k$ 实际上定义了一个**分类分布 (Categorical Distribution)**：

$$
p(\boldsymbol{z}) = \mathrm{Cat}(\boldsymbol{z}; \boldsymbol{\pi})
$$

  其中 $\mathrm{Cat}(\boldsymbol{z} = \boldsymbol{1}_k; \boldsymbol{\pi}) = \pi_k$，且 $\boldsymbol{\pi} = [\pi_1, \pi_2, \cdots, \pi_K]$。

![离散分类分布示例柱状图（Red/Green/Blue/White）](assets/Lecture12/p20_categorical_dist.png)
*图：分类分布 $p(\boldsymbol{z}) = \mathrm{Cat}(\boldsymbol{z}; \boldsymbol{\pi})$ 示意图 `[P.20]`*

#### 边缘化恢复 GMM 与紧凑联合分布形式 `[P.21]`

- 由于 $p(\boldsymbol{x}) = \sum_{\boldsymbol{z}} p(\boldsymbol{x}, \boldsymbol{z})$，很容易得出：

$$
p(\boldsymbol{x}) = \sum_{k=1}^{K} \pi_k \mathcal{N}(\boldsymbol{x}; \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k)
$$

  这恰恰就是高斯混合分布。

![一维高斯混合分布密度曲线](assets/Lecture12/p21_1d_gmm.png)
*图：对离散隐变量 $\boldsymbol{z}$ 求和后得到的边缘高斯混合分布 `[P.21]`*

> **核心结论**：高斯混合分布可以等价地由如下隐变量联合分布模型表示：
>
> $$
> p(\boldsymbol{x}, \boldsymbol{z}) = \prod_{k=1}^{K} \left[\pi_k \mathcal{N}(\boldsymbol{x}; \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k)\right]^{z_k}
> $$

### 3.3 通过最大化边缘分布训练 (Training by Maximizing the Marginal) `[P.22]`

- 给定训练数据 $\{\boldsymbol{x}^{(n)}\}_{n=1}^{N}$，目标是学习分布参数：

$$
\{\pi_k, \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k\}_{k=1}^{K} \triangleq \boldsymbol{\theta}
$$

- 假设数据点 $\boldsymbol{x}^{(n)}$ **独立同分布 (i.i.d.)**，于是所有样本的联合分布可写为（此处**未使用**隐变量展开形式）：

$$
p(\boldsymbol{x}^{(1)}, \cdots, \boldsymbol{x}^{(N)}) = \prod_{n=1}^{N} \underbrace{\sum_{k=1}^{K} \pi_k \mathcal{N}(\boldsymbol{x}^{(n)}; \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k)}_{p(\boldsymbol{x}^{(n)})}
$$

> **原课件注**：`[P.22]` 花括号下方原课件写作 $p(\boldsymbol{x}^n)$，与上文样本上标记号 $\boldsymbol{x}^{(n)}$ 略不一致，本文统一写作 $p(\boldsymbol{x}^{(n)})$。

- 对于概率模型，训练目标是**最大化对数似然函数 (Log-likelihood Function)**：

$$
\log p(\boldsymbol{x}^{(1)}, \cdots, \boldsymbol{x}^{(N)}) = \sum_{n=1}^{N} \log \sum_{k=1}^{K} \pi_k \mathcal{N}(\boldsymbol{x}^{(n)}; \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k)
$$

#### 展开对数似然与直接求导的困难 `[P.23]`

- 将多元高斯密度函数 $\mathcal{N}(\boldsymbol{x}^{(n)}; \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k)$ 代入可得：

$$
\log p(\boldsymbol{x}^{(1)}, \cdots, \boldsymbol{x}^{(N)}) = \sum_{n=1}^{N} \log \left(\sum_{k=1}^{K} \pi_k \frac{1}{(2\pi)^{D/2} |\boldsymbol{\Sigma}_k|^{1/2}} \exp\left\{-\frac{1}{2}(\boldsymbol{x}^{(n)} - \boldsymbol{\mu}_k)^T \boldsymbol{\Sigma}_k^{-1} (\boldsymbol{x}^{(n)} - \boldsymbol{\mu}_k)\right\}\right)
$$

- 为优化该目标函数，需要计算 $\log p(\boldsymbol{x}^{(1)}, \cdots, \boldsymbol{x}^{(N)})$ 关于模型参数 $\{\pi_k, \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k\}_{k=1}^{K}$ 的导数。
- 注意**对数函数内部存在求和号 $\sum_{k=1}^{K}$**（原课件标红提示），导致各分量参数相互耦合、难以直接获得闭式解（这将引出下一讲的 EM 算法）。

### 3.4 如何使用学到的模型？(How to Use the Learned Model?) `[P.24]`

> 原课件页脚编号：`26`

- 学得参数 $\{\pi_k, \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k\}_{k=1}^{K}$、即已知分布 $p(\boldsymbol{x}) = \sum_{k=1}^{K} \pi_k \mathcal{N}(\boldsymbol{x}; \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k)$ 后，就可以**用它完成许多任务**。
- **示例**：给定一个测试数据点 $\boldsymbol{x}$，能否判断 $\boldsymbol{x}$ 属于第 $k$ 个簇（cluster）的概率？直观上可按各高斯分量的加权密度占比计算：

$$
p(\boldsymbol{x} \in k\text{-th cluster}) = \frac{\pi_k \mathcal{N}(\boldsymbol{x}; \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k)}{\sum_{i=1}^{K} \pi_i \mathcal{N}(\boldsymbol{x}; \boldsymbol{\mu}_i, \boldsymbol{\Sigma}_i)}
$$

#### 从后验概率视角严谨解释 `[P.25]`

> 原课件页脚编号：`27`

- 借助隐变量模型，我们可以用更有原则的方式解释上述概率，即求条件分布 $p(\boldsymbol{z} = \boldsymbol{1}_k \mid \boldsymbol{x})$：

$$
\begin{aligned}
p(\boldsymbol{z} = \boldsymbol{1}_k \mid \boldsymbol{x}) &= \frac{p(\boldsymbol{x}, \boldsymbol{z} = \boldsymbol{1}_k)}{p(\boldsymbol{x})} \\
&= \frac{p(\boldsymbol{x}, \boldsymbol{z} = \boldsymbol{1}_k)}{\sum_{i=1}^{K} p(\boldsymbol{x}, \boldsymbol{1}_i)} \\
&= \frac{\pi_k \mathcal{N}(\boldsymbol{x}; \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k)}{\sum_{i=1}^{K} \pi_i \mathcal{N}(\boldsymbol{x}; \boldsymbol{\mu}_i, \boldsymbol{\Sigma}_i)}
\end{aligned}
$$

> **原课件注**：`[P.25]` 最后一行分母中，原课件误将求和项系数写为 $\pi_k$（即 $\sum_{i=1}^{K} \pi_k \mathcal{N}(\boldsymbol{x}; \boldsymbol{\mu}_i, \boldsymbol{\Sigma}_i)$），本文按求和指标修正为 $\pi_i$。

- 因此，在隐变量模型中，**后验概率 (Posterior)** $p(\boldsymbol{z} \mid \boldsymbol{x})$（即样本对各高斯分量的**响应度 / 后验隶属度 (Responsibility)**）指示了数据实例属于不同簇的概率。

---

## 四、其他隐变量模型示例 (Examples of other LVMs) `[P.26]`

> 原课件页脚编号：`28`

### 4.1 应用：隐马尔可夫模型 (Application: Hidden Markov Model, HMM) `[P.27]`

> 原课件页脚编号：`29`

- **隐马尔可夫模型 (Hidden Markov Model, HMM)** 的概率图结构包含一串未观测的隐状态序列 $Y_1, Y_2, \dots$ 与对应的观测序列 $X_1, X_2, \dots$。

![隐马尔可夫模型（HMM）概率图结构](assets/Lecture12/p27_hmm_graph.png)
*图：隐马尔可夫模型有向图（白圈 $Y_1, \dots, Y_6$ 为隐状态，灰圈 $X_1, \dots, X_6$ 为观测变量）`[P.27]`*

- 广泛应用于语音识别（speech recognition）、词性标注（part-of-speech tagging）、目标定位（localization）等领域。
- **联合分布 (Joint Distribution)**：

$$
p(\boldsymbol{y}, \boldsymbol{x}) = p(y_1) p(x_1 \mid y_1) \prod_{t=2}^{T} p(y_t \mid y_{t-1}) p(x_t \mid y_t)
$$

  - 其中 $p(y_t \mid y_{t-1})$ 称为**转移概率 (Transition Probability)**；
  - $p(x_t \mid y_t)$ 称为**发射概率 (Emission Probability)**。

### 4.2 应用：图像建模——Sigmoid 信念网络 (Application: Image Modeling) `[P.28]`

> 原课件页脚编号：`30`

- **Sigmoid 信念网络 (Sigmoid Belief Network, SBN)** 通过多层二值隐变量 $\boldsymbol{h}^1, \boldsymbol{h}^2$ 自顶向下生成二值观测图像 $\boldsymbol{x}$：

$$
h_i^1 \sim \mathrm{Bernoulli}(0.5)
$$

$$
h_j^2 \sim \mathrm{Bernoulli}\left(\sigma([\boldsymbol{W}_1 \boldsymbol{h}^1 + \boldsymbol{b}_1]_j)\right)
$$

$$
x_k \sim \mathrm{Bernoulli}\left(\sigma([\boldsymbol{W}_2 \boldsymbol{h}^2 + \boldsymbol{b}_2]_k)\right)
$$

- **联合概率密度**：

$$
p(\boldsymbol{x}, \boldsymbol{h}^2, \boldsymbol{h}^1) = p(\boldsymbol{x} \mid \boldsymbol{h}^2) p(\boldsymbol{h}^2 \mid \boldsymbol{h}^1) p(\boldsymbol{h}^1)
$$

![Sigmoid 信念网络（SBN）两层隐变量与观测层有向图](assets/Lecture12/p28_sbn_graph.png)
*图：Sigmoid 信念网络结构图（上两层为隐变量 $\boldsymbol{h}^1, \boldsymbol{h}^2$，底层灰色节点为观测数据 $\boldsymbol{x}$）`[P.28]`*

![SBN 在手写数字上的原始图像、生成结果与图像补全结果对比](assets/Lecture12/p28_sbn_mnist.png)
*图：SBN 在手写数字数据集上的原始样本（Original）、采样生成（Generating）与遮挡补全（In-painting）效果 `[P.28]`*

### 4.3 应用：文本建模——隐狄利克雷分布 (Application: Text Modeling) `[P.29]`

> 原课件页脚编号：`31`

- **主题模型：隐狄利克雷分布 (Latent Dirichlet Allocation, LDA)** 的生成过程定义如下：

$$
\theta \sim \mathrm{Dir}(\alpha) \quad \text{（文档中不同主题的分布）}
$$

$$
\varphi_k \sim \mathrm{Dir}(\beta) \quad \text{（第 } k \text{ 个主题对应的词分布）}
$$

$$
z_n \sim \mathrm{Multinomial}(\theta) \quad \text{（第 } n \text{ 个词所属的主题）}
$$

$$
w_n \sim \mathrm{Multinomial}(\varphi_{z_n}) \quad \text{（第 } n \text{ 个词）}
$$

> **原课件注**：`[P.29]` 第二条英文说明 `the distribution of words for topic` 末尾略去了主题编号 $k$。

![LDA 主题模型的板块记号概率图](assets/Lecture12/p29_lda_plate.png)
*图：LDA 的板块记号（Plate Notation）概率图模型（$M$ 篇文档、每篇 $N$ 个词、共 $K$ 个主题）`[P.29]`*

![LDA 文档主题比例与单词主题归属示意图](assets/Lecture12/p29_lda_topics_diagram.png)
*图：LDA 示例——主题词分布（左）、文档中的高亮关键词（中）以及文档的主题比例与归属（右）`[P.29]`*
