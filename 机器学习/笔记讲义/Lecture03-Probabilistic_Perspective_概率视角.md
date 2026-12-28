# Lecture 03：回归与分类的概率视角 (A Probabilistic Perspective on the Regression and Classification)

> **课程信息**：中山大学《机器学习》（Machine Learning）｜授课教师：苏勤亮（Qinliang Su）｜原课件：[`Lecture3-Probabilistic Perspective.pdf`](../课件/苏勤亮PPT/Lecture3-Probabilistic%20Perspective.pdf)｜日期：`9/26/24`｜总页数：`20` 页 `[P.1]`

## 课程大纲 (Outline) `[P.2]`

1. 引言 (Introduction)
2. 回归的概率视角 (Probabilistic Perspective on Regression)
3. 分类的概率视角 (Probabilistic Perspective on Classification)

---

## 一、引言：条件概率视角 (Introduction: Perspective from Conditional Probability) `[P.3]`

### 1.1 从确定性函数到条件概率建模 `[P.3]`

- 回归与分类的目标是在给定输入数据 $\boldsymbol{x}$ 的条件下预测**可能的输出 (possible output)** $y$：

$$
\boldsymbol{x} \xrightarrow{\text{predict}} y
$$

- 在此前介绍的回归与分类模型中，预测是通过**确定性函数 (deterministic function)** 直接给出的：
  - 回归 (Regression)：$f(\boldsymbol{x}) = \boldsymbol{x}\boldsymbol{w}$
  - 分类 (Classification)：$f(\boldsymbol{x}) = \sigma(\boldsymbol{x}\boldsymbol{w})$

> **核心结论**：从概率视角来看，为了在给定 $\boldsymbol{x}$ 时预测输出 $y$，我们只需要对**条件概率 (conditional probability)** $p(y|\boldsymbol{x})$ 进行建模。

### 1.2 基于条件概率进行预测 `[P.4]`

有了条件概率 $p(y|\boldsymbol{x})$ 之后，输出预测值 $\hat{y}$ 可以采用以下两种方式得到：

- **均值 (Mean)**：

$$
\hat{y} = \int y\,p(y|\boldsymbol{x})\,dy
$$

- 或 **最大后验 (MAP)**：

$$
\hat{y} = \arg\max_y p(y|\boldsymbol{x})
$$

> **原课件注**：严格而言，$\arg\max_y p(y|\boldsymbol{x})$ 对应条件分布的众数（mode）；课件在将给定 $\boldsymbol{x}$ 下的条件概率 $p(y|\boldsymbol{x})$ 视为关于输出 $y$ 的预测分布意义下，将其简称为 MAP。此外，若输出 $y$ 为离散变量，均值预测中的积分应相应替换为求和 $\sum_y y\,p(y|\boldsymbol{x})$。

---

## 二、回归的概率视角 (Probabilistic Perspective on Regression) `[P.5]`

### 2.1 高斯分布 (Gaussian Distribution) `[P.6]`

#### 一元高斯分布 (Univariate Gaussian Distribution) `[P.6]`

一元高斯分布的概率密度函数定义为：

$$
p(z) = \frac{1}{\sqrt{2\pi\sigma^2}}\exp\left[-\frac{1}{2}\frac{(z-\mu)^2}{\sigma^2}\right] \triangleq \mathcal{N}(z; \mu, \sigma^2)
$$

- $\mu$ 是**均值 (mean)**
- $\sigma^2 = E[(z - \mu)^2]$ 是**方差 (variance)**
- $\sigma$ 是**标准差 (standard deviation)**

![一元高斯分布钟形曲线](assets/Lecture03/p06_univariate_gaussian.png)
*图：一元高斯分布的钟形曲线（Bell shape），标出了峰值中心 $\mu$ 与展宽 $2\sigma$ `[P.6]`*

- $\mu$ 是分布的**峰值 (peak)** 和**中心 (center)**
- $\sigma$ 决定分布的**离散程度 / 展宽 (spread)**

#### 多元高斯分布 (Multivariate Gaussian Distribution) `[P.7]`

多元高斯分布的概率密度函数定义为：

$$
p(\boldsymbol{z}) = \frac{1}{(2\pi)^{D/2}|\boldsymbol{\Sigma}|^{1/2}}\exp\left\{-\frac{1}{2}(\boldsymbol{z}-\boldsymbol{\mu})^T\boldsymbol{\Sigma}^{-1}(\boldsymbol{z}-\boldsymbol{\mu})\right\} \triangleq \mathcal{N}(\boldsymbol{z}; \boldsymbol{\mu}, \boldsymbol{\Sigma})
$$

- $D$ 是维度 (dimension)
- $\boldsymbol{\mu} \in \mathbb{R}^D$ 是**均值向量 (mean vector)**
- $\boldsymbol{\Sigma} \in \mathbb{R}^{D \times D}$ 是**协方差矩阵 (covariance matrix)**，$|\boldsymbol{\Sigma}|$ 是其行列式 (determinant)：

$$
\boldsymbol{\Sigma} = \mathbb{E}\left[(\boldsymbol{z}-\boldsymbol{\mu})(\boldsymbol{z}-\boldsymbol{\mu})^T\right]
$$

![二元高斯分布三维曲面图](assets/Lecture03/p07_multivariate_gaussian_3d.png)
*图：二元高斯分布的概率密度三维曲面示意图 `[P.7]`*

- $\boldsymbol{\mu}$ 控制分布的峰值或中心点
- $\boldsymbol{\Sigma}$ 控制分布的形状

#### 不同协方差矩阵 $\boldsymbol{\Sigma}$ 下的分布形状 `[P.8]`

![不同协方差矩阵对应的二元高斯等高线图](assets/Lecture03/p08_covariance_shapes.png)
*图：三种不同形式协方差矩阵 $\boldsymbol{\Sigma}$ 对应的二维高斯分布等高线形状 (a)、(b)、(c) `[P.8]`*

| 子图 | 协方差矩阵 $\boldsymbol{\Sigma}$ | 参数条件 | 等高线几何形状 |
| :---: | :---: | :---: | :--- |
| (a) | $\begin{bmatrix} \sigma_1^2 & 0 \\ 0 & \sigma_2^2 \end{bmatrix}$ | $\sigma_1^2 = \sigma_2^2$ | 同心圆（各向同性，各方向方差相同） |
| (b) | $\begin{bmatrix} \sigma_1^2 & 0 \\ 0 & \sigma_2^2 \end{bmatrix}$ | $\sigma_1^2 > \sigma_2^2$ | 与坐标轴对齐的椭圆（$z_1$ 方向展宽大于 $z_2$ 方向） |
| (c) | $\begin{bmatrix} \sigma_1^2 & \rho \\ \rho & \sigma_2^2 \end{bmatrix}$ | $\rho \neq 0$ | 发生旋转的椭圆（图中 $\rho > 0$，两分量呈正相关） |

- 无论 $\boldsymbol{\Sigma}$ 如何变化，分布的峰值始终位于 $\boldsymbol{\mu}$ 处，即具有**单峰性 (unimodal)**。

#### 协方差矩阵的特征分解与旋转几何 `[P.9]`

对于任意协方差矩阵 $\boldsymbol{\Sigma}$，都可以进行如下分解：

$$
\boldsymbol{\Sigma} = \mathbf{U}\mathbf{\Lambda}\mathbf{U}^T
$$

- $\mathbf{U}$ 是正交矩阵 (orthogonal matrix)，满足 $\mathbf{U}\mathbf{U}^T = \mathbf{I}$
- $\mathbf{\Lambda}$ 是**对角矩阵 (diagonal matrix)**

令 $\boldsymbol{z}' = \boldsymbol{U}^T\boldsymbol{z}$ 且 $\boldsymbol{\mu}' = \boldsymbol{U}^T\boldsymbol{\mu}$，则分布可改写为：

$$
p(\boldsymbol{z}') = \frac{1}{(2\pi)^{D/2}|\mathbf{\Lambda}|^{1/2}}\exp\left\{-\frac{1}{2}(\boldsymbol{z}'-\boldsymbol{\mu}')^T\mathbf{\Lambda}^{-1}(\boldsymbol{z}'-\boldsymbol{\mu}')\right\}
$$

- 因此，$p(\boldsymbol{z}')$ 的等高线形状为与新坐标轴 $z'_1, z'_2$ 对齐的椭圆：

![变换后分布 p(z') 的轴对齐椭圆等高线](assets/Lecture03/p09_pz_prime.png)
*图：$p(\boldsymbol{z}')$ 的等高线形状（由于协方差矩阵 $\mathbf{\Lambda}$ 为对角阵，椭圆主轴与坐标轴对齐） `[P.9]`*

- 而原始分布 $p(\boldsymbol{z})$ 的形状则是由上述椭圆经正交矩阵 $\boldsymbol{U}$ **旋转**得到的：

![原始分布 p(z) 经正交矩阵 U 旋转后的椭圆等高线](assets/Lecture03/p09_pz_rotated.png)
*图：$p(\boldsymbol{z})$ 的等高线形状（主轴由 $\boldsymbol{U}$ 旋转） `[P.9]`*

### 2.2 线性回归的概率视角 (Linear Regression) `[P.10]`

从概率视角看，为了进行预测，只需指定条件概率分布 $p(y|\boldsymbol{x})$。对于回归问题，我们假设该分布为**正态分布 (normal distribution)**（即高斯分布）：

$$
p(y|\boldsymbol{x}; \boldsymbol{w}) = \frac{1}{\sqrt{2\pi\sigma^2}}\exp\left[-\frac{1}{2}\frac{(y-\boldsymbol{x}\boldsymbol{w})^2}{\sigma^2}\right] = \mathcal{N}(y; \boldsymbol{x}\boldsymbol{w}, \sigma^2)
$$

![线性回归中的条件高斯分布 p(y)](assets/Lecture03/p10_linear_regression_gaussian.png)
*图：给定输入 $\boldsymbol{x}$ 时输出 $y$ 的条件高斯分布示意图 `[P.10]`*

我们采用该分布的均值进行预测，即：

$$
\hat{y} = \boldsymbol{x}\boldsymbol{w}
$$

> **思考**：这里得到的 $\boldsymbol{w}$ 与传统回归中得到的 $\boldsymbol{w}$ 是否相同？

#### 单样本对数似然最大化 `[P.11]`

模型训练的目标是寻找参数 $\boldsymbol{w}$，使其**最大化对数概率**，即**对数似然函数 (Log-likelihood function)**（**最大似然估计 (MLE)**）：

$$
\max_{\boldsymbol{w}}\;\log p(y|\boldsymbol{x}; \boldsymbol{w})
$$

将 $p(y|\boldsymbol{x}; \boldsymbol{w})$ 的表达式代入并取对数，得到：

$$
\log p(y|\boldsymbol{x}; \boldsymbol{w}) = -\frac{1}{2}\frac{(y-\boldsymbol{x}\boldsymbol{w})^2}{\sigma^2} + \text{constant}
$$

（其中常数项为 $-\frac{1}{2}\log(2\pi\sigma^2)$，在固定 $\sigma^2$ 时与 $\boldsymbol{w}$ 无关。）

> **核心结论**：最大化对数似然 $\log p(y|\boldsymbol{x}; \boldsymbol{w})$ 等价于
>
> $$
> \min_{\boldsymbol{w}}\;(y-\boldsymbol{x}\boldsymbol{w})^2
> $$
>
> 这与传统线性回归所使用的平方误差损失完全相同。

#### $N$ 个独立同分布样本的联合对数似然 `[P.12]`

对于 $N$ 个训练样本 $(\boldsymbol{x}^{(i)}, y^{(i)})$，假设它们**独立同分布 (i.i.d.)**，其联合条件概率密度函数为：

$$
p\left(y^{(1)}, \cdots, y^{(N)} \mid \boldsymbol{x}^{(1)}, \cdots, \boldsymbol{x}^{(N)}\right) = \prod_{i=1}^{N}\frac{1}{\sqrt{2\pi\sigma^2}}\exp\left[-\frac{1}{2}\frac{(y^{(i)}-\boldsymbol{x}^{(i)}\boldsymbol{w})^2}{\sigma^2}\right]
$$

对应的对数似然函数为：

$$
\log p\left(y^{(1)}, \cdots, y^{(N)} \mid \boldsymbol{x}^{(1)}, \cdots, \boldsymbol{x}^{(N)}\right) = -\frac{1}{2\sigma^2}\sum_{i=1}^{N}(y^{(i)}-\boldsymbol{x}^{(i)}\boldsymbol{w})^2 + \text{constant}
$$

因此，最大化对数似然 $\log p(y^{(1)}, \cdots, y^{(N)} \mid \boldsymbol{x}^{(1)}, \cdots, \boldsymbol{x}^{(N)})$ 等价于最小化：

$$
L(\boldsymbol{w}) = \sum_{i=1}^{N}(y^{(i)}-\boldsymbol{x}^{(i)}\boldsymbol{w})^2
$$

这与传统线性回归中使用的损失函数（均方误差 / 平方误差和）**完全相同**。

> **原课件思考题**：你能想明白这里的求和算子 $\sum$ 为什么会出现吗？
> *（提示：原课件未直接写出答案。在样本独立同分布 (i.i.d.) 的假设下，联合条件概率密度等于各个样本条件密度的**连乘** $\prod_{i=1}^{N}$；对其取**对数**后，乘积运算便转化为**求和** $\sum_{i=1}^{N}$。）*

#### 线性回归的概率等价总结 `[P.13]`

从概率建模的角度看，线性回归实际上等价于：

- **建模 (Modeling)**：假设条件分布为**对角高斯分布 (diagonal Gaussian)**
- **训练 (Training)**：通过**最大化对数似然 (maximizing the log-likelihood)** 训练模型

> **原课件注**：在 `[P.10-12]` 中，单个标量输出 $y$ 服从一元高斯分布 $\mathcal{N}(y; \boldsymbol{x}\boldsymbol{w}, \sigma^2)$。此处表述为“对角高斯分布”，是因为在 $N$ 个 i.i.d. 样本的联合输出向量（或推广至条件独立的多维输出）下，其协方差矩阵为对角矩阵（等方差情况下即 $\sigma^2\mathbf{I}$）。

---

## 三、分类的概率视角 (Probabilistic Perspective on Classification) `[P.14]`

### 3.1 伯努利分布 (Bernoulli Distribution) `[P.15]`

**伯努利分布 (Bernoulli distribution)** 定义为：

$$
p(z) = \begin{cases} \pi, & \text{if } z = 1 \\ 1 - \pi, & \text{if } z = 0 \end{cases}
$$

其中 $\pi \in [0, 1]$ 表示 $z = 1$ 的概率。

$p(z)$ 可以紧凑地表示为：

$$
p(z) = \pi^z \cdot (1 - \pi)^{1 - z}
$$

其中 $z = 0$ 或 $1$。

### 3.2 二分类与逻辑回归 (Binary Classification) `[P.16]`

为了实现二分类，我们假设输出的条件概率服从**伯努利分布**：

$$
p(y|\boldsymbol{x}) = (\sigma(\boldsymbol{x}\boldsymbol{w}))^y \cdot (1 - \sigma(\boldsymbol{x}\boldsymbol{w}))^{1 - y}
$$

其中 $\pi = \sigma(\boldsymbol{x}\boldsymbol{w})$，且 $y = 0$ 或 $1$。

训练目标是**最大化对数似然函数**：

$$
\log p(y|\boldsymbol{x}) = y\log\sigma(\boldsymbol{x}\boldsymbol{w}) + (1 - y)\log(1 - \sigma(\boldsymbol{x}\boldsymbol{w}))
$$

回顾**逻辑回归 (logistic regression)** 所最小化的**交叉熵损失 (cross-entropy loss)**：

$$
\text{cross entropy} \triangleq -y\log\sigma(\boldsymbol{x}\boldsymbol{w}) - (1 - y)\log(1 - \sigma(\boldsymbol{x}\boldsymbol{w}))
$$

> **核心结论**：最大化对数似然 $\log p(y|\boldsymbol{x})$ 等价于最小化交叉熵 (cross entropy)。

#### 逻辑回归的概率等价总结 `[P.17]`

因此，逻辑回归等价于：

- **建模 (Modeling)**：为输出假设**伯努利条件分布 (Bernoulli conditional distribution)**
- **训练 (Training)**：通过**最大化对数似然 (maximizing the log-likelihood)** 训练模型

### 3.3 分类分布 (Categorical Distribution) `[P.18]`

**分类分布 / 类别分布 (Categorical distribution)** 定义为：

$$
p(\boldsymbol{z} = \textit{onehot}_k) = \pi_k
$$

- 其中 $\textit{onehot}_i = [0, \cdots, 0, 1, 0, \cdots, 0]$ 是仅第 $i$ 个元素为非零值 $1$ 的**独热向量 (one-hot vector)**
- $\sum_{k=1}^{K} \pi_k = 1$（且 $\pi_k \in [0, 1]$）

> **原课件注**：原页首行写为 $\textit{onehot}_k$，下方说明改用下标 $i$ 写成 $\textit{onehot}_i$，两者均指代对应类别位置为 $1$、其余位置为 $0$ 的独热向量。

![分类分布概率柱状图示例](assets/Lecture03/p18_categorical_bar.png)
*图：四类别（Red、Green、Blue、White）分类分布的概率柱状图示例 `[P.18]`*

该分布也可等价地写为：

$$
p(\boldsymbol{z}) = \prod_{k=1}^{K} \pi_k^{z_k}
$$

其中 $\boldsymbol{z}$ 为独热向量。

### 3.4 多分类 (Multiclass Classification) `[P.19]`

- **建模 (Modeling)**：将类别概率 $\pi_k$ 参数化为：

$$
\pi_k = \textit{softmax}_k(\boldsymbol{x}\boldsymbol{W})
$$

则条件概率分布假设服从分类分布：

$$
p(\boldsymbol{y}|\boldsymbol{x}) = \prod_{k=1}^{K} \left[\textit{softmax}_k(\boldsymbol{x}\boldsymbol{W})\right]^{y_k}
$$

- **训练 (Training)**：给定训练样本 $(\boldsymbol{x}, \boldsymbol{y})$，通过最大化对数似然函数训练模型：

$$
\begin{aligned}
\log p(\boldsymbol{y}|\boldsymbol{x}) &= \sum_{k=1}^{K} y_k \cdot \log\left(\textit{softmax}_k(\boldsymbol{x}\boldsymbol{W})\right) \\
&= -\,\text{cross entropy}
\end{aligned}
$$

（与二分类同理，若给定 $N$ 个独立同分布训练样本 $\{(\boldsymbol{x}^{(i)}, \boldsymbol{y}^{(i)})\}_{i=1}^{N}$，联合对数似然即为对各样本对数似然的求和。）

---

## 四、总结 (Summary) `[P.20]`

线性回归、逻辑回归与多分类回归都可以统一纳入同一个概率框架之下：

1. **建模 (Modeling)**：为输出 $y$（或多分类中的独热向量 $\boldsymbol{y}$）假设不同的条件概率分布 (conditional pdfs)
   - 回归 (Regression)：**高斯分布 (Gaussian distribution)**
   - 逻辑回归 (Logistic regression)：**伯努利分布 (Bernoulli distribution)**
   - 多分类逻辑回归 (Multiclass logistic regression)：**分类分布 (Categorical distribution)**
2. **训练 (Training)**：**最大化对数似然函数 (maximize the log-likelihood functions)**

| 模型 | 条件分布假设 | 分布参数化 | 最大化对数似然等价损失 |
| :--- | :--- | :--- | :--- |
| 线性回归 | 高斯分布 $\mathcal{N}(y; \boldsymbol{x}\boldsymbol{w}, \sigma^2)$ | $\mu = \boldsymbol{x}\boldsymbol{w}$ | 平方误差损失 $\sum_i (y^{(i)} - \boldsymbol{x}^{(i)}\boldsymbol{w})^2$ |
| 逻辑回归（二分类） | 伯努利分布 $\pi^y(1-\pi)^{1-y}$ | $\pi = \sigma(\boldsymbol{x}\boldsymbol{w})$ | 二元交叉熵损失 $-y\log\sigma(\boldsymbol{x}\boldsymbol{w}) - (1-y)\log(1-\sigma(\boldsymbol{x}\boldsymbol{w}))$ |
| 多分类逻辑回归 | 分类分布 $\prod_{k=1}^K \pi_k^{y_k}$ | $\pi_k = \textit{softmax}_k(\boldsymbol{x}\boldsymbol{W})$ | 多分类交叉熵损失 $-\sum_{k=1}^K y_k \log(\textit{softmax}_k(\boldsymbol{x}\boldsymbol{W}))$ |
