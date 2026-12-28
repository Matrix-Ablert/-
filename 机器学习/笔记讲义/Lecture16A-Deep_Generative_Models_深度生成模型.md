# Lecture 16A：深度生成模型 (Deep Generative Models)

> **课程信息**：中山大学《机器学习》（Machine Learning）｜授课教师：苏勤亮（Qinliang Su）｜原课件：[`Lecture16-Deep Generative Models.pdf`](../课件/苏勤亮PPT/Lecture16-Deep%20Generative%20Models.pdf)｜日期：`12/3/24`｜总页数：`26` 页

> **原课件注**：本 PDF 共 `26` 页，底部深绿色页脚印刷页码从 `10`（PDF 第 `10` 页）直接跳至 `17`（PDF 第 `11` 页），最后页脚印刷为 `32`（PDF 第 `26` 页），表明原 PPT 中第 11–16 页在导出 PDF 时已被隐藏或省略。本文档所有 `[P.x]` 锚点均严格按 PDF 实际页码 `1..26` 标注。

## 课程大纲 (Outline) `[P.1-2]`

1. 深度生成模型 (Deep Generative Model)
2. VB-EM 框架下的学习 (Learning under the VB-EM Framework)
3. 使用重参数化技巧估计梯度 (Estimating the Gradient using Re-parameterization Trick)
4. 摊销推断 (Amortizing the Inference)

---

## 一、深度生成模型 (Deep Generative Model) `[P.3-5]`

### 1.1 生成模型 (Generative Models) `[P.3]`

- 通过联合概率密度函数（Joint PDF）来描述数据的生成过程：

$$
p(\boldsymbol{x}, \boldsymbol{z}) = p(\boldsymbol{x}|\boldsymbol{z}) p(\boldsymbol{z})
$$

  其中 $\boldsymbol{x}$ 表示观测数据，$\boldsymbol{z}$ 表示 **隐变量 (Latent Variable)**。

![隐变量生成模型图模型示意图](assets/Lecture16A/p03_latent_gm.png)
*图：生成模型的有向概率图模型 $\boldsymbol{z} \to \boldsymbol{x}$ `[P.3]`*

> **核心结论**：显然，生成模型是 **隐变量模型 (Latent-Variable Model)** 的一种。

- 在选择先验分布 $p(\boldsymbol{z})$ 和条件分布 $p(\boldsymbol{x}|\boldsymbol{z})$ 时，需要综合考虑以下三个因素：
  1. **数据兼容性 (Data compatibility)**
  2. **建模灵活性 (Modeling flexibilities)**
  3. **训练难易程度 (Training easiness)**

- **典型示例 (Examples)**：
  - **主成分分析 (PCA)**：$p(\boldsymbol{z}) = \mathcal{N}(\boldsymbol{z}; \boldsymbol{0}, \boldsymbol{I})$，且 $p(\boldsymbol{x}|\boldsymbol{z}) = \mathcal{N}(\boldsymbol{x}; \boldsymbol{W}\boldsymbol{z} + \boldsymbol{\mu}, \sigma^2\boldsymbol{I})$。
  - **高斯混合模型 (Gaussian Mixture Model, GMM)**：$p(\boldsymbol{z}) = \mathrm{Cat}(\boldsymbol{z}; \boldsymbol{\pi})$，且 $p(\boldsymbol{x}|\boldsymbol{z}) = \prod_{m=1}^{M} [\mathcal{N}(\boldsymbol{x}; \boldsymbol{\mu}_m, \boldsymbol{\Sigma}_m)]^{z_m}$。

### 1.2 深度生成模型 (Deep Generative Models) `[P.4]`

- 为了增强模型的建模能力，在隐变量 $\boldsymbol{z}$ 和观测数据 $\boldsymbol{x}$ 之间引入一个深度神经网络。此时，联合概率密度函数变为：

$$
p(\boldsymbol{x}, \boldsymbol{z}) = \underbrace{p(\boldsymbol{x}|T(\boldsymbol{z}))}_{p(\boldsymbol{x}|\boldsymbol{z})} p(\boldsymbol{z})
$$

  其中 $T(\cdot)$ 表示一个神经网络。

![传统生成模型与深度生成模型图模型对比](assets/Lecture16A/p04_dgm_architecture.png)
*图：在隐变量 $\boldsymbol{z}$ 与数据 $\boldsymbol{x}$ 之间引入神经网络模块 $T(\cdot)$（虚线框所示）`[P.4]`*

- 与传统生成模型 (GM) 相比，**深度生成模型 (Deep Generative Model, DGM)** 让**条件概率密度函数依赖于经过神经网络变换后的变量 $T(\boldsymbol{z})$**。

### 1.3 深度生成模型示例：图像建模 `[P.5]`

- **示例 (Example)**：为了对图像进行建模，可以将联合概率密度函数设定为：

$$
p(\boldsymbol{x}, \boldsymbol{z}) = \underbrace{\mathcal{N}(\boldsymbol{x}; \boldsymbol{\mu}(\boldsymbol{z}), \boldsymbol{I})}_{p(\boldsymbol{x}|\boldsymbol{z})} \underbrace{\mathcal{N}(\boldsymbol{z}; \boldsymbol{0}, \boldsymbol{I})}_{p(\boldsymbol{z})}
$$

  其中 $\boldsymbol{\mu}(\boldsymbol{z})$ 表示一个神经网络的输出，例如三层前馈神经网络：

$$
\boldsymbol{\mu}(\boldsymbol{z}) = \boldsymbol{W}_3 a(\boldsymbol{W}_2 a(\boldsymbol{W}_1 \boldsymbol{z} + \boldsymbol{b}_1) + \boldsymbol{b}_2) + \boldsymbol{b}_3
$$

  这里 $a(\cdot)$ 为非线性激活函数。若退化为线性映射，则即为 PCA 中的 $\boldsymbol{\mu}(\boldsymbol{z}) = \boldsymbol{W}\boldsymbol{z} + \boldsymbol{b}$。

![深度生成模型中由神经网络参数化均值函数示意图](assets/Lecture16A/p05_dgm_nn_example.png)
*图：将 $\boldsymbol{z}$ 输入神经网络输出均值向量 $\boldsymbol{\mu}(\boldsymbol{z})$，与 PCA 中的线性形式 $\boldsymbol{\mu}(\boldsymbol{z}) = \boldsymbol{W}\boldsymbol{z} + \boldsymbol{b}$ 对照 `[P.5]`*

- 将神经网络中的全部参数记为 $\boldsymbol{\theta}$，即：

$$
\boldsymbol{\theta} \triangleq \{\boldsymbol{W}_\ell, \boldsymbol{b}_\ell\}_{\ell=1}^{3}
$$

---

## 二、VB-EM 框架下的学习 (Learning under the VB-EM Framework) `[P.6]`

### 2.1 为何需要 VB-EM 算法 `[P.7]`

- 深度生成模型 (DGM) 属于隐变量模型，因此原则上可以采用 EM 算法进行训练。

> **EM 算法的关键步骤 (Key steps in EM)**：
> 1. 求解后验分布 (Posterior distribution) $p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)})$；
> 2. 推导期望 $\mathbb{E}_{p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)})}[\log p(\boldsymbol{x}, \boldsymbol{z}; \boldsymbol{\theta})]$；
> 3. 最大化（Maximization）上述期望以更新参数 $\boldsymbol{\theta}$。

- 然而，由于神经网络的引入，**精确的后验分布 $p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)})$** 以及 **期望 $\mathbb{E}[\cdot]$** 都难以解析求得。
- 因此，我们转而采用 **变分贝叶斯 EM 算法 (Variational Bayesian EM, VB-EM)**：**使用一个简单的分布来近似真实后验分布 $p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)})$**。

### 2.2 证据下界 (ELBO) 的分解 `[P.8]`

- VB-EM 的目标是最大化对数似然函数的 **下界 / 证据下界 (Evidence Lower Bound, ELBO)**：

$$
\mathcal{L}(\boldsymbol{x}; \boldsymbol{\theta}, \boldsymbol{\phi}) = \int q_{\boldsymbol{\phi}}(\boldsymbol{z}|\boldsymbol{x}) \log \frac{p(\boldsymbol{x}, \boldsymbol{z}; \boldsymbol{\theta})}{q_{\boldsymbol{\phi}}(\boldsymbol{z}|\boldsymbol{x})} \, d\boldsymbol{z}
$$

  其中 $q(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\phi})$（简记为 $q_{\boldsymbol{\phi}}(\boldsymbol{z}|\boldsymbol{x})$）表示用于近似真实后验的分布，称为 **近似后验 (Approximate Posterior)**。

- 将 $p(\boldsymbol{x}, \boldsymbol{z}; \boldsymbol{\theta}) = p_{\boldsymbol{\theta}}(\boldsymbol{x}|\boldsymbol{z}) p(\boldsymbol{z})$ 代入 $\mathcal{L}(\boldsymbol{x}; \boldsymbol{\theta}, \boldsymbol{\phi})$ 中，可得：

$$
\begin{aligned}
\mathcal{L}(\boldsymbol{x}; \boldsymbol{\theta}, \boldsymbol{\phi})
&= \int_{\boldsymbol{z}} q_{\boldsymbol{\phi}}(\boldsymbol{z}|\boldsymbol{x}) \ln p_{\boldsymbol{\theta}}(\boldsymbol{x}|\boldsymbol{z}) \, d\boldsymbol{z} - \int_{\boldsymbol{z}} q_{\boldsymbol{\phi}}(\boldsymbol{z}|\boldsymbol{x}) \ln \frac{q_{\boldsymbol{\phi}}(\boldsymbol{z}|\boldsymbol{x})}{p(\boldsymbol{z})} \, d\boldsymbol{z} \\
&= \mathbb{E}_{q_{\boldsymbol{\phi}}(\boldsymbol{z}|\boldsymbol{x})}[\ln p_{\boldsymbol{\theta}}(\boldsymbol{x}|\boldsymbol{z})] - KL\bigl(q_{\boldsymbol{\phi}}(\boldsymbol{z}|\boldsymbol{x}) \| p(\boldsymbol{z})\bigr)
\end{aligned}
$$

  其中 $KL(\cdot \| \cdot)$ 表示 **KL 散度 (KL Divergence)**。

> **原课件注**：本页第一式写作 $\log$，第二式写作 $\ln$，两者在课程语境下均指自然对数。

### 2.3 对角高斯示例与优化目标 `[P.9]`

- 接下来考虑一个具体示例：将条件似然 $p_{\boldsymbol{\theta}}(\boldsymbol{x}|\boldsymbol{z})$ 和近似后验 $q_{\boldsymbol{\phi}}(\boldsymbol{z}|\boldsymbol{x})$ 均设定为对角高斯形式（Diagonal Gaussian）：

$$
p_{\boldsymbol{\theta}}(\boldsymbol{x}|\boldsymbol{z}) = \mathcal{N}\bigl(\boldsymbol{x}; \boldsymbol{\mu}_{\boldsymbol{\theta}}(\boldsymbol{z}), \boldsymbol{I}\bigr), \qquad q_{\boldsymbol{\phi}}(\boldsymbol{z}|\boldsymbol{x}) = \mathcal{N}\bigl(\boldsymbol{z}; \boldsymbol{\lambda}, \mathrm{diag}(\boldsymbol{\eta}^2)\bigr)
$$

  其中 $\boldsymbol{\mu}_{\boldsymbol{\theta}}(\cdot)$ 表示参数为 $\boldsymbol{\theta}$ 的神经网络函数；$\boldsymbol{\phi} = \{\boldsymbol{\lambda}, \boldsymbol{\eta}\}$ 表示近似后验分布的参数（均值向量与标准差向量）。

- 为训练该模型，需要关于模型参数 $\boldsymbol{\theta}$ 和后验参数 $\boldsymbol{\phi}$ 最大化下界 $\mathcal{L}(\boldsymbol{x}; \boldsymbol{\theta}, \boldsymbol{\phi})$。为此，必须求得以下梯度：

$$
\frac{\partial \mathcal{L}(\boldsymbol{x}; \boldsymbol{\theta}, \boldsymbol{\phi})}{\partial \boldsymbol{\theta}} \quad \text{和} \quad \frac{\partial \mathcal{L}(\boldsymbol{x}; \boldsymbol{\theta}, \boldsymbol{\phi})}{\partial \boldsymbol{\phi}}
$$

### 2.4 梯度计算的难点 `[P.10]`

回顾目标函数：

$$
\mathcal{L}(\boldsymbol{x}; \boldsymbol{\theta}, \boldsymbol{\phi}) = \mathbb{E}_{q_{\boldsymbol{\phi}}(\boldsymbol{z}|\boldsymbol{x})}[\ln p_{\boldsymbol{\theta}}(\boldsymbol{x}|\boldsymbol{z})] - KL\bigl(q_{\boldsymbol{\phi}}(\boldsymbol{z}|\boldsymbol{x}) \| p(\boldsymbol{z})\bigr)
$$

如何求取 $\mathcal{L}(\boldsymbol{x}; \boldsymbol{\theta}, \boldsymbol{\phi})$ 关于 $\boldsymbol{\theta}$ 和 $\boldsymbol{\phi}$ 的梯度？

1. 由于 $q_{\boldsymbol{\phi}}(\boldsymbol{z}|\boldsymbol{x})$ 和 $p(\boldsymbol{z})$ 均为高斯分布，因此 $KL(q_{\boldsymbol{\phi}} \| p)$ 的 **闭式解 (Closed-form Expression)** 及其梯度都可以很容易地得到。
2. 由于神经网络的存在，$\mathbb{E}_{q_{\boldsymbol{\phi}}(\boldsymbol{z}|\boldsymbol{x})}[\ln p_{\boldsymbol{\theta}}(\boldsymbol{x}|\boldsymbol{z})]$ 无法获得闭式解，因此也无法直接得到其梯度表达式。

- 至此，唯一剩下的问题是如何估计期望项 $\mathbb{E}_{q_{\boldsymbol{\phi}}(\boldsymbol{z}|\boldsymbol{x})}[\ln p_{\boldsymbol{\theta}}(\boldsymbol{x}|\boldsymbol{z})]$ 关于 $\boldsymbol{\theta}$ 和 $\boldsymbol{\phi}$ 的导数，即：

$$
\frac{\partial \mathbb{E}_{q_{\boldsymbol{\phi}}(\boldsymbol{z}|\boldsymbol{x})}[\ln p_{\boldsymbol{\theta}}(\boldsymbol{x}|\boldsymbol{z})]}{\partial \boldsymbol{\theta}} \quad \text{和} \quad \frac{\partial \mathbb{E}_{q_{\boldsymbol{\phi}}(\boldsymbol{z}|\boldsymbol{x})}[\ln p_{\boldsymbol{\theta}}(\boldsymbol{x}|\boldsymbol{z})]}{\partial \boldsymbol{\phi}}
$$

### 2.5 直接采样估计是否可行？ `[P.11]`

- **问题 (Question)**：我们能否先从后验分布 $q_{\boldsymbol{\phi}}(\boldsymbol{z}|\boldsymbol{x}) = \mathcal{N}\bigl(\boldsymbol{z}; \boldsymbol{\lambda}_t, \mathrm{diag}(\boldsymbol{\eta}_t^2)\bigr)$ 中采集样本 $\{\boldsymbol{z}^{(k)}\}_{k=1}^{K}$ 来估计 $\mathbb{E}_{q_{\boldsymbol{\phi}}(\boldsymbol{z}|\boldsymbol{x})}[\ln p_{\boldsymbol{\theta}}(\boldsymbol{x}|\boldsymbol{z})]$，然后再利用该估计表达式求取关于 $\boldsymbol{\theta}$ 和 $\boldsymbol{\phi}$ 的梯度？
- **答案**：
  - 对于参数 $\boldsymbol{\theta}$：**可以 (Yes)**。
  - 对于参数 $\boldsymbol{\phi}$：**不可以 (No)**。

> **原课件注**：本页在原 PDF 中印刷页码为 `17`（上一页为 `10`），中间第 11–16 页关于为何直接采样估计可用于 $\boldsymbol{\theta}$ 而不可直接用于 $\boldsymbol{\phi}$ 的细节推导在导出本 PDF 时被跳过。

---

## 三、使用重参数化技巧估计梯度 (Estimating the Gradient using Re-parameterization Trick) `[P.12]`

### 3.1 重参数化技巧 (Re-parameterization Trick) `[P.13]`

> **重参数化技巧 (Re-parameterization Trick)**：对于从分布 $q_{\boldsymbol{\phi}}(\boldsymbol{z}) = \mathcal{N}\bigl(\boldsymbol{z}; \boldsymbol{\lambda}, \mathrm{diag}(\boldsymbol{\eta}^2)\bigr)$ 中采集的任意样本 $\boldsymbol{z}^{(i)}$，都可以将其表示为：
>
> $$
> \boldsymbol{z}^{(i)} = \boldsymbol{\lambda} + \boldsymbol{\eta} \cdot \boldsymbol{\epsilon}^{(i)}
> $$
>
> 其中 $\boldsymbol{\lambda} = [\lambda_1, \dots, \lambda_M]$，$\boldsymbol{\eta} = [\eta_1, \dots, \eta_M]$，且 $\boldsymbol{\epsilon}^{(i)} \sim \mathcal{N}(\boldsymbol{\epsilon}; \boldsymbol{0}, \boldsymbol{I})$（即标准高斯噪声）。

- 为了验证这一结论，可以证明：若 $\boldsymbol{\epsilon}^{(i)} \sim \mathcal{N}(\boldsymbol{0}, \boldsymbol{I})$，则变换后的样本 $\boldsymbol{z}^{(i)} = \boldsymbol{\lambda} + \boldsymbol{\eta} \cdot \boldsymbol{\epsilon}^{(i)}$ 服从分布 $\mathcal{N}\bigl(\boldsymbol{z}; \boldsymbol{\lambda}, \mathrm{diag}(\boldsymbol{\eta}^2)\bigr)$，即 $\boldsymbol{z}^{(i)} \sim q_{\boldsymbol{\phi}}(\boldsymbol{z})$。

> **原课件注**：上式中的点号 `·` 表示向量间的逐元素乘积（Hadamard 积），且 $\boldsymbol{\lambda}, \boldsymbol{\eta}, \boldsymbol{\epsilon}^{(i)}$ 均为同维（$M$ 维）向量。

### 3.2 与传统采样方法的核心区别 `[P.14]`

- **问题**：重参数化技巧与传统采样方法的关键区别是什么？
- **备注 (Remark)**：我们同样可以使用马尔可夫链蒙特卡洛（MCMC）方法从 $q_{\boldsymbol{\phi}}(\boldsymbol{z}|\boldsymbol{x}) = \mathcal{N}\bigl(\boldsymbol{z}; \boldsymbol{\lambda}, \mathrm{diag}(\boldsymbol{\eta}^2)\bigr)$ 中采样。

> **核心结论**：通过重参数化方法得到的样本**显式地包含了未知参数 $\boldsymbol{\lambda}$ 和 $\boldsymbol{\eta}$**，而传统的采样方法无法做到这一点。

- 可以看出，重参数化样本

$$
\boldsymbol{z}^{(i)} = \boldsymbol{\lambda} + \boldsymbol{\eta} \cdot \boldsymbol{\epsilon}^{(i)}
$$

  能够**将待优化参数与模型的随机性分离开来**（separate the parameters from the model randomness）。

### 3.3 利用重参数化技巧估计导数 `[P.15-16]`

- 利用重参数化技巧，期望项 $\mathbb{E}_{q_{\boldsymbol{\phi}}(\boldsymbol{z}|\boldsymbol{x})}[\ln p_{\boldsymbol{\theta}}(\boldsymbol{x}|\boldsymbol{z})]$ 可以近似估计为 `[P.15]`：

$$
\mathbb{E}_{q_{\boldsymbol{\phi}}(\boldsymbol{z}|\boldsymbol{x})}[\ln p_{\boldsymbol{\theta}}(\boldsymbol{x}|\boldsymbol{z})] \approx \frac{1}{K} \sum_{i=1}^{K} \ln p_{\boldsymbol{\theta}}(\boldsymbol{x}|\boldsymbol{z}^{(i)})
$$

  其中 $\boldsymbol{z}^{(i)} = \boldsymbol{\lambda} + \boldsymbol{\eta} \cdot \boldsymbol{\epsilon}^{(i)}$。

- 将其代入高斯对数似然 $\ln p_{\boldsymbol{\theta}}(\boldsymbol{x}|\boldsymbol{z}) = C - \frac{1}{2} \|\boldsymbol{x} - \boldsymbol{\mu}_{\boldsymbol{\theta}}(\boldsymbol{z})\|^2$（$C$ 为与参数无关的常数），可得：

$$
\mathbb{E}_{q_{\boldsymbol{\phi}}(\boldsymbol{z}|\boldsymbol{x})}[\ln p_{\boldsymbol{\theta}}(\boldsymbol{x}|\boldsymbol{z})] \approx \frac{1}{K} \sum_{i=1}^{K} \left( C - \frac{1}{2} \bigl\|\boldsymbol{x} - \boldsymbol{\mu}_{\boldsymbol{\theta}}(\boldsymbol{\lambda} + \boldsymbol{\eta} \cdot \boldsymbol{\epsilon}^{(i)})\bigr\|^2 \right)
$$

  其中 $\boldsymbol{\epsilon}^{(i)}$ 是来自标准高斯分布 $\mathcal{N}(\boldsymbol{\epsilon}; \boldsymbol{0}, \boldsymbol{I})$ 的随机噪声。

- 因此，偏导数 $\dfrac{\partial \mathbb{E}_{q_{\boldsymbol{\phi}}(\boldsymbol{z}|\boldsymbol{x})}[\ln p_{\boldsymbol{\theta}}(\boldsymbol{x}|\boldsymbol{z})]}{\partial \boldsymbol{\theta}}$ 和 $\dfrac{\partial \mathbb{E}_{q_{\boldsymbol{\phi}}(\boldsymbol{z}|\boldsymbol{x})}[\ln p_{\boldsymbol{\theta}}(\boldsymbol{x}|\boldsymbol{z})]}{\partial \boldsymbol{\phi}}$ 可以由如下近似函数估计 `[P.16]`：

$$
\tilde{\mathcal{L}}(\boldsymbol{\theta}, \boldsymbol{\phi}) = \frac{1}{K} \sum_{i=1}^{K} \left( C - \frac{1}{2} \bigl\|\boldsymbol{x} - \boldsymbol{\mu}_{\boldsymbol{\theta}}(\boldsymbol{\lambda} + \boldsymbol{\eta} \cdot \boldsymbol{\epsilon}^{(i)})\bigr\|^2 \right)
$$

  即：

$$
\frac{\partial \mathbb{E}_{q_{\boldsymbol{\phi}}(\boldsymbol{z}|\boldsymbol{x})}[\ln p_{\boldsymbol{\theta}}(\boldsymbol{x}|\boldsymbol{z})]}{\partial \boldsymbol{\theta}} \approx \frac{\partial \tilde{\mathcal{L}}(\boldsymbol{\theta}, \boldsymbol{\phi})}{\partial \boldsymbol{\theta}}
$$

$$
\frac{\partial \mathbb{E}_{q_{\boldsymbol{\phi}}(\boldsymbol{z}|\boldsymbol{x})}[\ln p_{\boldsymbol{\theta}}(\boldsymbol{x}|\boldsymbol{z})]}{\partial \boldsymbol{\phi}} \approx \frac{\partial \tilde{\mathcal{L}}(\boldsymbol{\theta}, \boldsymbol{\phi})}{\partial \boldsymbol{\phi}}
$$

- $\dfrac{\partial \tilde{\mathcal{L}}(\boldsymbol{\theta}, \boldsymbol{\phi})}{\partial \boldsymbol{\theta}}$ 和 $\dfrac{\partial \tilde{\mathcal{L}}(\boldsymbol{\theta}, \boldsymbol{\phi})}{\partial \boldsymbol{\phi}}$ 均可通过自动化工具利用 **反向传播 (Backpropagation, BP)** 算法直接计算。

> **原课件注**：本页中的 $\tilde{\mathcal{L}}(\boldsymbol{\theta}, \boldsymbol{\phi})$ 仅指期望项 $\mathbb{E}_{q_{\boldsymbol{\phi}}(\boldsymbol{z}|\boldsymbol{x})}[\ln p_{\boldsymbol{\theta}}(\boldsymbol{x}|\boldsymbol{z})]$ 的蒙特卡洛近似（不含已存在闭式解的 $-KL$ 项），注意与完整 ELBO $\mathcal{L}(\boldsymbol{x}; \boldsymbol{\theta}, \boldsymbol{\phi})$ 区分。

---

## 四、摊销推断 (Amortizing the Inference) `[P.17]`

### 4.1 扩展到大规模数据集 `[P.18-19]`

- 到目前为止，我们只考虑了单个训练样本。当给定包含 $N$ 个训练样本的数据集 $\mathcal{X} = \{\boldsymbol{x}_n\}_{n=1}^{N}$ 时，训练目标函数变为 `[P.18]`：

$$
\mathcal{L}(\mathcal{X}; \boldsymbol{\theta}, \boldsymbol{\phi}) = \frac{1}{N} \sum_{n=1}^{N} \Bigl( \mathbb{E}_{q_{\boldsymbol{\phi}}(\boldsymbol{z}|\boldsymbol{x}_n)}[\ln p_{\boldsymbol{\theta}}(\boldsymbol{x}_n|\boldsymbol{z})] - KL\bigl(q_{\boldsymbol{\phi}}(\boldsymbol{z}|\boldsymbol{x}_n) \| p(\boldsymbol{z})\bigr) \Bigr)
$$

- 为了优化该目标函数，更好的做法是让每个样本 $\boldsymbol{x}_n$ 都拥有各自独立的后验参数 $\boldsymbol{\phi}_n = \{\boldsymbol{\lambda}_n, \boldsymbol{\eta}_n\}$，即：

$$
q_{\boldsymbol{\phi}}(\boldsymbol{z}_n|\boldsymbol{x}_n) = \mathcal{N}\bigl(\boldsymbol{z}_n; \boldsymbol{\lambda}_n, \mathrm{diag}(\boldsymbol{\eta}_n^2)\bigr)
$$

- 利用重参数化技巧，从 $q_{\boldsymbol{\phi}}(\boldsymbol{z}_n|\boldsymbol{x}_n)$ 中采样的样本 $\boldsymbol{z}_n^{(k)}$ 可以表示为 `[P.19]`：

$$
\boldsymbol{z}_n^{(k)} = \boldsymbol{\lambda}_n + \boldsymbol{\eta}_n \cdot \boldsymbol{\epsilon}_n^{(k)}
$$

- 于是，目标函数 $\mathcal{L}(\mathcal{X}; \boldsymbol{\theta}, \boldsymbol{\phi})$ 可近似为：

$$
\mathcal{L} \approx \frac{1}{NK} \sum_{n=1}^{N} \sum_{k=1}^{K} \left( C - \frac{1}{2} \bigl\|\boldsymbol{x}_n - \boldsymbol{\mu}_{\boldsymbol{\theta}}(\boldsymbol{\lambda}_n + \boldsymbol{\eta}_n \cdot \boldsymbol{\epsilon}_n^{(k)})\bigr\|^2 \right) - \frac{1}{N} \sum_{n=1}^{N} KL\bigl(q_{\boldsymbol{\phi}}(\boldsymbol{z}_n|\boldsymbol{x}_n) \| p(\boldsymbol{z}_n)\bigr)
$$

- **训练复杂度问题 (Training complexity)**：
  - $\boldsymbol{\phi}_n$ 仅在样本 $\boldsymbol{x}_n$ 上更新，而 $\boldsymbol{\theta}$ 会在所有样本上更新。
  - 由于 $\boldsymbol{\phi}_n$ 的更新频率远低于 $\boldsymbol{\theta}$，为了保证 $q_{\boldsymbol{\phi}}(\boldsymbol{z}_n|\boldsymbol{x}_n)$ 能够良好地近似真实后验 $p_{\boldsymbol{\theta}_t}(\boldsymbol{z}_n|\boldsymbol{x}_n)$，参数 $\boldsymbol{\phi}_n$ 必须比 $\boldsymbol{\theta}$ 更新多得多的次数。

> **原课件注**：本页要点中写为“$\boldsymbol{\phi}_n$ is only updated on the data sample $\boldsymbol{x}^{(n)}$”，其中 $\boldsymbol{x}^{(n)}$ 与同页公式及上下文里的 $\boldsymbol{x}_n$ 指代同一第 $n$ 个数据样本。

### 4.2 摊销推断负担 (Amortizing the Burden of Inference) `[P.20-21]`

- 我们不再直接为每个样本单独学习 $\boldsymbol{\lambda}_n$ 和 $\boldsymbol{\eta}_n$，而是**将 $\boldsymbol{\lambda}_n$ 和 $\boldsymbol{\eta}_n$ 设为神经网络的输出** `[P.20]`：

$$
\boldsymbol{\lambda}_n = g_{\boldsymbol{\phi}_1}(\boldsymbol{x}_n), \qquad \boldsymbol{\eta}_n = g_{\boldsymbol{\phi}_2}(\boldsymbol{x}_n)
$$

  其中 $g_{\boldsymbol{\phi}_\ell}(\cdot)$（$\ell = 1, 2$）表示由参数 $\boldsymbol{\phi}_\ell$ 参数化的神经网络。

- 此时，目标函数 $\mathcal{L}(\mathcal{X}; \boldsymbol{\theta}, \boldsymbol{\phi})$ 可写为：

$$
\begin{aligned}
\mathcal{L} \approx &\; \frac{1}{NK} \sum_{n=1}^{N} \sum_{k=1}^{K} \left( C - \frac{1}{2} \Bigl\|\boldsymbol{x}_n - \boldsymbol{\mu}_{\boldsymbol{\theta}}\bigl(g_{\boldsymbol{\phi}_1}(\boldsymbol{x}_n) + g_{\boldsymbol{\phi}_2}(\boldsymbol{x}_n) \cdot \boldsymbol{\epsilon}_n^{(k)}\bigr)\Bigr\|^2 \right) \\
&- \frac{1}{N} \sum_{n=1}^{N} KL\bigl(q_{\boldsymbol{\phi}}(\boldsymbol{z}_n|\boldsymbol{x}_n) \| p(\boldsymbol{z})\bigr)
\end{aligned}
$$

  其中括号内 $g_{\boldsymbol{\phi}_1}(\boldsymbol{x}_n) + g_{\boldsymbol{\phi}_2}(\boldsymbol{x}_n) \cdot \boldsymbol{\epsilon}_n^{(k)}$ 对应于 $\boldsymbol{\lambda}_n + \boldsymbol{\eta}_n \cdot \boldsymbol{\epsilon}_n^{(k)}$。

- 此时，所有待优化的参数为 $\{\boldsymbol{\theta}, \boldsymbol{\phi}_1, \boldsymbol{\phi}_2\}$。

- **非摊销方法与摊销方法的对比** `[P.21]`：
  - **非摊销方法 (Non-amortized method)**：为每一个数据样本 $\boldsymbol{x}_n$ 各自学习一组独立的参数 $\{\boldsymbol{\lambda}_n, \boldsymbol{\eta}_n\}$。
  - **摊销方法 (Amortized method)**：为所有数据样本 $\{\boldsymbol{x}_n\}_{n=1}^{N}$ 共享学习一套深度神经网络。

> **原课件注**：原课件第 21 页写作 $\{\boldsymbol{x}_n\}_{i=1}^{N}$，显然下标变量笔误，应为 $\{\boldsymbol{x}_n\}_{n=1}^{N}$。

- **问题**：学习一个深度神经网络 (DNN) 的代价比学习单个 $\{\boldsymbol{\lambda}_i, \boldsymbol{\eta}_i\}$ 高得多，为什么我们仍选择学习 DNN 来做推断？
  - 学习 DNN 的计算负担**由所有样本共同分摊（shouldered by all examples）**，而直接学习 $\{\boldsymbol{\lambda}_n, \boldsymbol{\eta}_n\}$ 的复杂度只能由第 $n$ 个样本 $\boldsymbol{x}_n$ 独自承担；
  - 因此，摊销到每一个数据样本上的训练复杂度实际上很低。

### 4.3 审视训练过程：变分自编码器 (VAE) `[P.22-23]`

- 观察如下带有角色标注的训练目标函数 `[P.22]`：

![带有编码器、解码器与噪声标注的 VAE 训练目标函数](assets/Lecture16A/p22_training_objective_annotated.png)
*图：训练目标函数中各组成部分与编码器（encoder）、解码器（decoder）及噪声（noise）的对应关系 `[P.22]`*

$$
\begin{aligned}
\mathcal{L} \approx &\; \frac{1}{NK} \sum_{n=1}^{N} \sum_{k=1}^{K} \left( C - \frac{1}{2} \Bigl\|\boldsymbol{x}_n - \underbrace{\boldsymbol{\mu}_{\boldsymbol{\theta}}}_{\text{decoder}}\bigl(\underbrace{g_{\boldsymbol{\phi}_1}(\boldsymbol{x}_n)}_{\text{encoder}} + \underbrace{g_{\boldsymbol{\phi}_2}(\boldsymbol{x}_n) \cdot \boldsymbol{\epsilon}_n^{(k)}}_{\text{noise}}\bigr)\Bigr\|^2 \right) \\
&- \frac{1}{N} \sum_{n=1}^{N} KL\bigl(q_{\boldsymbol{\phi}}(\boldsymbol{z}|\boldsymbol{x}_n) \| p(\boldsymbol{z})\bigr)
\end{aligned}
$$

- 可以看出，所提出的模型本质上是在学习一个 **编码器 (Encoder)** $g_{\boldsymbol{\phi}_\ell}(\cdot)$ 和一个 **解码器 (Decoder)** $\boldsymbol{\mu}_{\boldsymbol{\theta}}(\cdot)$ 来完成重构，并额外具备以下两个特征：
  1. **额外的 KL 正则项 (An additional KL regularizer)**；
  2. **在隐编码 $g_{\boldsymbol{\phi}_1}(\boldsymbol{x}_n)$ 上施加随机噪声**。

- **与自编码器的对比** `[P.23]`：**自编码器 (Auto-Encoder, AE)** 的目标是构建编码器和解码器以最小化重构损失（Reconstruction Loss）；而上述模型即 **变分自编码器 (Variational Auto-Encoder, VAE)**。

![自编码器 AE 与变分自编码器 VAE 架构对比图](assets/Lecture16A/p23_ae_vs_vae.png)
*图：自编码器 (AE) 与变分自编码器 (VAE) 结构对比。VAE 在推断网络（Inference）与生成网络（Generator）之间引入了高斯随机噪声 $\boldsymbol{\epsilon}_i$，形成重参数化隐编码 $\boldsymbol{\lambda}_i + \boldsymbol{\eta}_i \cdot \boldsymbol{\epsilon}_i$ `[P.23]`*

- 相比于 AE，VAE 的不同之处在于：
  - 包含了一个正则化项 $KL(q \| p)$；
  - 在隐编码中加入了一定的高斯噪声。

| 对比维度 | 自编码器 (AE) | 变分自编码器 (VAE) |
| :--- | :--- | :--- |
| 隐编码传递 | 确定性向量 $\boldsymbol{\lambda}_i$ | 重参数化随机采样 $\boldsymbol{\lambda}_i + \boldsymbol{\eta}_i \cdot \boldsymbol{\epsilon}_i$（$\boldsymbol{\epsilon}_i \sim \mathcal{N}(\boldsymbol{0}, \boldsymbol{I})$） |
| 目标函数 | 仅最小化重构误差 | 最大化重构期望似然并施加 KL 正则项 $KL(q \| p)$ |
| 噪声注入 | 无 | 在隐编码 $g_{\boldsymbol{\phi}_1}(\boldsymbol{x}_n)$ 上施加高斯噪声 |

### 4.4 实验效果与质量提升方向 `[P.24-26]`

- **MNIST 生成效果** `[P.24]`：下图展示了在 MNIST 数据集上训练的 VAE 所生成的样本与真实训练样本的对比。

![VAE 在 MNIST 上生成的样本与训练样本对比](assets/Lecture16A/p24_vae_mnist_samples.png)
*图：MNIST 真实训练集样本（左）与 VAE 生成样本（右）对比 `[P.24]`*

- **提升生成样本质量的方向 (Improving the Quality of Generated Samples)** `[P.25]`：
  - **提升推断精度 (Improve the inference accuracy)**：
    - 重要性加权自编码器 (Importance Weighted Auto-Encoder, IWAE)
    - 归一化流 (Normalizing Flow)
    - 逆自回归流 (Inverse Autoregressive Flow)
    - 隐式模型 (Implicit Model)
  - **对抗训练 (Adversarial training)**：
    - 各类生成对抗网络 (Various GANs...)
  - **基于能量的模型 (Energy-based models)**
  - **扩散模型 (Diffusion models)**

- **更多生成示例 (Generated Examples)** `[P.26]`：原课件本页上半部分重复展示了 `[P.24]` 中的 MNIST 真实样本与模型生成样本对比（右侧图注由 “Samples generated by VAE” 改为 “Samples generated by models”）；下半部分进一步展示了自然图像训练集与模型生成图像的对比：

![自然图像训练样本与生成模型生成样本对比](assets/Lecture16A/p26_natural_image_samples.png)
*图：自然图像真实训练集样本（左）与生成模型生成样本（右）对比 `[P.26]`*
