# Lecture 13：期望最大化算法 (Expectation-Maximization Algorithm)

> **课程信息**：中山大学《机器学习》（Machine Learning）｜授课教师：苏勤亮（Qinliang Su）｜原课件：[`Lecture13-EM Algorithm.pdf`](../课件/苏勤亮PPT/Lecture13-EM%20Algorithm.pdf)｜日期：`11/26/24`｜总页数：`37` 页 `[P.1]`

## 课程大纲 (Outline) `[P.3]`

1. EM 算法 (EM Algorithm)
2. 理论保证 (Theoretical Guarantees)
3. 示例：训练高斯混合模型 (Example: Training Gaussian Mixture Models)
4. EM 变体 (EM Variants)

---

## 一、EM 算法 (EM Algorithm) `[P.2-4]`

### 1.1 问题的一般形式 (General Form of the Problem) `[P.2]`

给定联合分布

$$
p(\boldsymbol{x}, \boldsymbol{z}; \boldsymbol{\theta})
$$

其中 $\boldsymbol{x}$ 为**观测变量 (Observed Variable)**，$\boldsymbol{z}$ 为**隐变量 (Latent Variable)**。我们的目标是最大化关于观测变量 $\boldsymbol{x}$ 的**对数似然 (Log-likelihood)**，即

$$
\boldsymbol{\theta} = \arg\max_{\boldsymbol{\theta}} \log p(\boldsymbol{x}; \boldsymbol{\theta})
$$

其中边缘分布为

$$
p(\boldsymbol{x}; \boldsymbol{\theta}) = \sum_{\boldsymbol{z}} p(\boldsymbol{x}, \boldsymbol{z}; \boldsymbol{\theta})
$$

> **核心难点**：我们拥有的是**联合概率密度** $p(\boldsymbol{x}, \boldsymbol{z}; \boldsymbol{\theta})$，但需要优化的是**边缘概率密度** $p(\boldsymbol{x}; \boldsymbol{\theta})$。

> **注**：本讲中离散隐变量使用求和 $\sum_{\boldsymbol{z}}$，连续隐变量（如后文 `[P.29]`、`[P.34]`–`[P.37]`）对应使用积分 $\int \cdots d\boldsymbol{z}$；且本讲的 $\log$ 与 `[P.36-37]` 的 $\ln$ 均表示自然对数。

### 1.2 EM 算法流程 (EM Algorithm) `[P.4]`

**期望最大化算法 (Expectation-Maximization Algorithm, EM)** 通过交替执行以下两个步骤求解参数：

- **E 步 (E-step)**：计算期望 (Evaluating the expectation)

$$
\mathcal{Q}(\boldsymbol{\theta}; \boldsymbol{\theta}^{(t)}) = \mathbb{E}_{p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)})}\bigl[\log p(\boldsymbol{x}, \boldsymbol{z}; \boldsymbol{\theta})\bigr]
$$

- **M 步 (M-step)**：更新参数 (Updating the parameter)

$$
\boldsymbol{\theta}^{(t+1)} = \arg\max_{\boldsymbol{\theta}} \mathcal{Q}(\boldsymbol{\theta}; \boldsymbol{\theta}^{(t)})
$$

- **EM 算法的关键组成部分**：
  1. **后验分布 (Posterior Distribution)**：$p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)})$；
  2. 联合对数分布 $\log p(\boldsymbol{x}, \boldsymbol{z}; \boldsymbol{\theta})$ 关于该后验分布的期望；
  3. 对参数 $\boldsymbol{\theta}$ 进行最大化。

---

## 二、理论保证 (Theoretical Guarantees) `[P.5]`

### 2.1 对数似然的重新表述与 KL 散度分解 (Re-representing the Log-likelihood) `[P.6]`

对任意分布 $q(\boldsymbol{z})$，对数似然可恒等变形为：

$$
\begin{aligned}
\log p(\boldsymbol{x}; \boldsymbol{\theta}) &= \sum_{\boldsymbol{z}} q(\boldsymbol{z}) \log p(\boldsymbol{x}; \boldsymbol{\theta}) \\
&= \sum_{\boldsymbol{z}} q(\boldsymbol{z}) \log \frac{p(\boldsymbol{x}, \boldsymbol{z}; \boldsymbol{\theta}) q(\boldsymbol{z})}{p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}) q(\boldsymbol{z})} \\
&= \underbrace{\sum_{\boldsymbol{z}} q(\boldsymbol{z}) \log \frac{p(\boldsymbol{x}, \boldsymbol{z}; \boldsymbol{\theta})}{q(\boldsymbol{z})}}_{\mathcal{L}(q, \boldsymbol{\theta})} + \underbrace{\sum_{\boldsymbol{z}} q(\boldsymbol{z}) \log \frac{q(\boldsymbol{z})}{p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta})}}_{KL(q \| p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}))} \\
&= \mathcal{L}(q, \boldsymbol{\theta}) + KL\bigl(q \| p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta})\bigr), \qquad \forall \boldsymbol{\theta},\ q(\boldsymbol{z})
\end{aligned}
$$

其中第二步利用了贝叶斯公式 $p(\boldsymbol{x}; \boldsymbol{\theta}) = \frac{p(\boldsymbol{x}, \boldsymbol{z}; \boldsymbol{\theta})}{p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta})}$ 并在分子分母同乘 $q(\boldsymbol{z})$；第一项 $\mathcal{L}(q, \boldsymbol{\theta})$ 即后续称为**下界 / 证据下界 (Lower Bound / ELBO)** 的泛函。

> **注 (Remark)**：**KL 散度 (KL Divergence)** 用于衡量两个分布 $q$ 与 $p$ 之间的差异（“距离”），定义为
>
> $$
> KL(q \| p) \triangleq \int q(z) \log \frac{q(z)}{p(z)} \, dz \ge 0
> $$
>
> （严格而言，KL 散度不满足对称性与三角不等式，并非数学度量意义上的距离；其非负性可由**琴生不等式 (Jensen's Inequality)** 证明。）

> **原课件注**：`[P.6]` 第一行右侧原图简写为 $\sum_{\boldsymbol{z}} q(\boldsymbol{z}) \log p(\boldsymbol{x})$（省略了条件参数 $;\boldsymbol{\theta}$），此处补全为 $\log p(\boldsymbol{x}; \boldsymbol{\theta})$ 以与左侧一致；底部 Remark 以连续型积分形式定义 KL 散度，离散情形下对应将积分替换为求和 $\sum_z q(z) \log \frac{q(z)}{p(z)}$。

### 2.2 不同分布 $q(\boldsymbol{z})$ 下的分解 `[P.7]`

将第 $t$ 次迭代的模型参数记为 $\boldsymbol{\theta}^{(t)}$，则有

$$
\log p(\boldsymbol{x}; \boldsymbol{\theta}^{(t)}) = \mathcal{L}(q, \boldsymbol{\theta}^{(t)}) + KL\bigl(q \| p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)})\bigr)
$$

该等式对**任意**分布 $q(\boldsymbol{z})$ 均成立。选择不同的 $q(\boldsymbol{z})$ 会导致 $\log p(\boldsymbol{x}; \boldsymbol{\theta}^{(t)})$ 被拆分为不同比例的下界 $\mathcal{L}(q, \boldsymbol{\theta}^{(t)})$ 与 KL 散度 $KL(q \| p)$（两者之和恒等于 $\log p(\boldsymbol{x}; \boldsymbol{\theta}^{(t)})$）。

![不同分布 q(z) 下的对数似然分解示意图](assets/Lecture13/p07_kl_decomposition_q1_q2.png)
*图：固定 $\boldsymbol{\theta}^{(t)}$ 时，选取不同分布 $q_1(\boldsymbol{z})$ 与 $q_2(\boldsymbol{z})$ 得到的下界 $L$ 与 KL 散度分解对比 `[P.7]`*

### 2.3 EM 算法的理论依据 (Theoretical Justification for EM) `[P.8-11]`

从上述恒等分解

$$
\log p(\boldsymbol{x}; \boldsymbol{\theta}^{(t)}) = \sum_{\boldsymbol{z}} q(\boldsymbol{z}) \log \frac{p(\boldsymbol{x}, \boldsymbol{z}; \boldsymbol{\theta}^{(t)})}{q(\boldsymbol{z})} + \sum_{\boldsymbol{z}} q(\boldsymbol{z}) \log \frac{q(\boldsymbol{z})}{p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)})}
$$

出发，逐步推导 EM 算法的单调上升保证：

#### 第一步：令 $q(\boldsymbol{z})$ 等于当前后验分布 `[P.8]`

若取 **$q(\boldsymbol{z}) = p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)})$**，则 KL 散度项为零：

$$
KL\bigl(q \| p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)})\bigr) = 0
$$

因此下界紧贴于当前对数似然值：

$$
\begin{aligned}
\log p(\boldsymbol{x}; \boldsymbol{\theta}^{(t)}) &= \mathcal{L}\bigl(p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)}), \boldsymbol{\theta}^{(t)}\bigr) \\
&= \sum_{\boldsymbol{z}} p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)}) \log \frac{p(\boldsymbol{x}, \boldsymbol{z}; \boldsymbol{\theta}^{(t)})}{p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)})}
\end{aligned}
$$

![E 步令 q(z) 等于当前后验分布使 KL 散度归零](assets/Lecture13/p08_estep_kl_zero.png)
*图：将 $q(\boldsymbol{z})$ 设为当前真实后验 $p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)})$ 后，$KL(q\|p)=0$，下界 $L(q, \boldsymbol{\theta}^{(t)})$ 与 $\log p(\boldsymbol{x}; \boldsymbol{\theta}^{(t)})$ 重合 `[P.8]`*

#### 第二步：固定 $q(\boldsymbol{z})$ 并最大化下界更新 $\boldsymbol{\theta}$ `[P.9]`

已知

$$
\log p(\boldsymbol{x}; \boldsymbol{\theta}^{(t)}) = \mathcal{L}\bigl(p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)}), \boldsymbol{\theta}^{(t)}\bigr) = \sum_{\boldsymbol{z}} p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)}) \log \frac{p(\boldsymbol{x}, \boldsymbol{z}; \boldsymbol{\theta}^{(t)})}{p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)})}
$$

若按如下规则更新 $\boldsymbol{\theta}$：

$$
\boldsymbol{\theta}^{(t+1)} = \arg\max_{\boldsymbol{\theta}} \mathcal{L}\bigl(p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)}), \boldsymbol{\theta}\bigr)
$$

则必然满足：

$$
\mathcal{L}\bigl(p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)}), \boldsymbol{\theta}^{(t+1)}\bigr) \ge \underbrace{\mathcal{L}\bigl(p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)}), \boldsymbol{\theta}^{(t)}\bigr)}_{= \log p(\boldsymbol{x}; \boldsymbol{\theta}^{(t)})}
$$

![M 步最大化下界抬高 L(q, θ^(t+1))](assets/Lecture13/p09_mstep_increase_lb.png)
*图：固定 $q(\boldsymbol{z}) = p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)})$ 并最大化 $\mathcal{L}(q, \boldsymbol{\theta})$，使新下界 $L(q, \boldsymbol{\theta}^{(t+1)})$ 高于原对数似然 $\log p(\boldsymbol{x}; \boldsymbol{\theta}^{(t)})$ `[P.9]`*

#### 第三步：利用 KL 散度非负性推导出对数似然上升 `[P.10]`

对新参数 $\boldsymbol{\theta}^{(t+1)}$ 同样写出恒等分解：

$$
\log p(\boldsymbol{x}; \boldsymbol{\theta}^{(t+1)}) = \sum_{\boldsymbol{z}} q(\boldsymbol{z}) \log \frac{p(\boldsymbol{x}, \boldsymbol{z}; \boldsymbol{\theta}^{(t+1)})}{q(\boldsymbol{z})} + \sum_{\boldsymbol{z}} q(\boldsymbol{z}) \log \frac{q(\boldsymbol{z})}{p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t+1)})}
$$

令 $q(\boldsymbol{z}) = p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)})$，可得：

$$
\log p(\boldsymbol{x}; \boldsymbol{\theta}^{(t+1)}) = \underbrace{\mathcal{L}\bigl(p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)}), \boldsymbol{\theta}^{(t+1)}\bigr)}_{\ge \log p(\boldsymbol{x}; \boldsymbol{\theta}^{(t)})} + \underbrace{KL\bigl(p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)}) \| p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t+1)})\bigr)}_{\ge 0}
$$

因为 KL 散度恒非负，新的对数似然 $\log p(\boldsymbol{x}; \boldsymbol{\theta}^{(t+1)})$ 会进一步高于新下界 $\mathcal{L}(q, \boldsymbol{\theta}^{(t+1)})$。

![新参数下的对数似然进一步高于新下界](assets/Lecture13/p10_likelihood_increase.png)
*图：更新至 $\boldsymbol{\theta}^{(t+1)}$ 后，由于 $KL(q \| p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t+1)})) \ge 0$，新的对数似然 $\log p(\boldsymbol{x}; \boldsymbol{\theta}^{(t+1)})$ 位于 $L(q, \boldsymbol{\theta}^{(t+1)})$ 上方 `[P.10]`*

#### 核心结论 `[P.11]`

综上所述，可得单调不减关系：

$$
\log p(\boldsymbol{x}; \boldsymbol{\theta}^{(t+1)}) \ge \log p(\boldsymbol{x}; \boldsymbol{\theta}^{(t)})
$$

> **核心结论**：最大化下界 $\max_{\boldsymbol{\theta}} \mathcal{L}\bigl(p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)}), \boldsymbol{\theta}\bigr)$ 能够**保证对数似然在每一步迭代中单调不减（持续上升直至收敛）**。

> **原课件注**：`[P.7]`–`[P.10]` 与 `[P.13]` 的示意图中纵轴文字写作常规体 $L(q, \boldsymbol{\theta}^{(t)})$，正文公式写作花体 $\mathcal{L}(q, \boldsymbol{\theta}^{(t)})$，二者指代同一泛函。

### 2.4 $\mathcal{Q}$ 函数与下界 $\mathcal{L}$ 更新的等价性 `[P.12]`

考察第 1.2 节的 EM 更新规则

$$
\arg\max_{\boldsymbol{\theta}} \mathcal{Q}(\boldsymbol{\theta}; \boldsymbol{\theta}^{(t)}), \qquad \mathcal{Q}(\boldsymbol{\theta}; \boldsymbol{\theta}^{(t)}) \triangleq \mathbb{E}_{p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)})}\bigl[\log p(\boldsymbol{x}, \boldsymbol{z}; \boldsymbol{\theta})\bigr]
$$

与最大化下界的更新规则 $\arg\max_{\boldsymbol{\theta}} \mathcal{L}\bigl(p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)}), \boldsymbol{\theta}\bigr)$ 之间的关系：

$$
\mathcal{L}\bigl(p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)}), \boldsymbol{\theta}\bigr) = \underbrace{\sum_{\boldsymbol{z}} p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)}) \log p(\boldsymbol{x}, \boldsymbol{z}; \boldsymbol{\theta})}_{\mathbb{E}_{p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)})}[\log p(\boldsymbol{x}, \boldsymbol{z}; \boldsymbol{\theta})]} - \underbrace{\sum_{\boldsymbol{z}} p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)}) \log p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)})}_{\text{常数（与 }\boldsymbol{\theta}\text{ 无关）}}
$$

由于第二项（即后验分布的负熵）不含优化变量 $\boldsymbol{\theta}$，因此有等价关系：

$$
\arg\max_{\boldsymbol{\theta}} \mathcal{L}\bigl(p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)}), \boldsymbol{\theta}\bigr) \iff \arg\max_{\boldsymbol{\theta}} \mathcal{Q}(\boldsymbol{\theta}; \boldsymbol{\theta}^{(t)})
$$

> **核心结论**：**EM 算法能够保证每一步迭代都使对数似然不下降**（单调上升）。

### 2.5 EM 单步迭代循环总览 `[P.13]`

下图完整串联了 EM 单次迭代的四幅演化过程：左上为初始任意 $q(\boldsymbol{z}) \neq p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)})$ 时的分解 $\rightarrow$ 右上 E 步令 $q(\boldsymbol{z}) = p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)})$ 使 KL 散度归零 $\rightarrow$ 右下 M 步最大化下界得到 $\boldsymbol{\theta}^{(t+1)}$ $\rightarrow$ 左下展现新对数似然 $\log p(\boldsymbol{x}; \boldsymbol{\theta}^{(t+1)})$ 在非负 KL 散度的加持下进一步抬升，并作为下一轮迭代的起点。

![EM 单次迭代的四步循环示意图](assets/Lecture13/p13_em_iteration_cycle.png)
*图：EM 算法单步迭代中下界 $L$、KL 散度与对数似然 $\log p(\boldsymbol{x}; \boldsymbol{\theta})$ 的四阶段演化循环 `[P.13]`*

### 2.6 参数空间视角 (A View in the Parameter Space) `[P.14]`

从参数 $\boldsymbol{\theta}$ 空间的曲线几何来看，EM 迭代过程为：

1. **E 步 ($t$)**：给定当前模型参数 $\boldsymbol{\theta}^{(t)}$，构造下界函数 $\mathcal{L}\bigl(p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)}), \boldsymbol{\theta}\bigr)$（图中蓝线，在 $\boldsymbol{\theta}^{(t)}$ 处与红线 $\log p(\boldsymbol{x}|\boldsymbol{\theta})$ 相切）；
2. **M 步 ($t$)**：最大化该下界得到最优新参数 $\boldsymbol{\theta}^{(t+1)} = \arg\max_{\boldsymbol{\theta}} \mathcal{L}\bigl(p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)}), \boldsymbol{\theta}\bigr)$；
3. **E 步 ($t+1$)**：给定新参数 $\boldsymbol{\theta}^{(t+1)}$，重新构造下界函数 $\mathcal{L}\bigl(p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t+1)}), \boldsymbol{\theta}\bigr)$（图中绿线，在 $\boldsymbol{\theta}^{(t+1)}$ 处与红线相切），其极大值点为 $\boldsymbol{\theta}^{(t+2)}$；
4. 不断重复上述过程直至收敛。

![EM 算法在参数空间中的下界相切与迭代抬升示意图](assets/Lecture13/p14_parameter_space_view.png)
*图：参数空间视角下的 EM 算法——蓝线与绿线分别为 $\boldsymbol{\theta}^{(t)}$ 和 $\boldsymbol{\theta}^{(t+1)}$ 处构造的下界函数，始终位于红线对数似然下方并在对应点相切 `[P.14]`*

> **原课件注**：`[P.14]` 图中红线标为 $\log p(\boldsymbol{x}|\boldsymbol{\theta})$（竖线记号），与前文 $\log p(\boldsymbol{x}; \boldsymbol{\theta})$（分号记号）含义相同，均指参数 $\boldsymbol{\theta}$ 下的观测数据对数似然。

---

## 三、示例：训练高斯混合模型 (Example: Training Gaussian Mixture Models) `[P.15]`

### 3.1 高斯混合模型回顾 (Gaussian Mixture Model Review) `[P.16]`

对于一个包含 $K$ 个分量的**高斯混合模型 (Gaussian Mixture Model, GMM)**，其概率密度为：

$$
p(\boldsymbol{x}) = \sum_{k=1}^{K} \pi_k \mathcal{N}(\boldsymbol{x}; \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k)
$$

它可表示为如下联合分布的边缘分布：

$$
p(\boldsymbol{x}, \boldsymbol{z}) = p(\boldsymbol{x}|\boldsymbol{z}) p(\boldsymbol{z}) = \prod_{k=1}^{K} \bigl[\pi_k \mathcal{N}(\boldsymbol{x}; \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k)\bigr]^{z_k}
$$

- 其中隐变量 $\boldsymbol{z} = [z_1, z_2, \cdots, z_K]$ 服从参数为 $\boldsymbol{\pi}$ 的**类别分布 (Categorical Distribution)**（采用独热向量 one-hot 编码，即 $z_k \in \{0,1\}$ 且 $\sum_{k=1}^{K} z_k = 1$，混合系数满足 $\pi_k \ge 0, \sum_{k=1}^{K} \pi_k = 1$）。

![一维高斯混合分布及其三个高斯分量示意图](assets/Lecture13/p16_gmm_1d_density.png)
*图：三个一维高斯分量密度（蓝线）加权叠加构成的高斯混合分布 $p(x)$（红线） `[P.16]`*

### 3.2 EM 两步法框架 (EM Two Steps) `[P.17]`

GMM 属于隐变量模型，因此可以使用 EM 算法进行参数优化。

> **注 (Remark)**：最大化下界 $\max_{\boldsymbol{\theta}} \mathcal{L}\bigl(p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)}), \boldsymbol{\theta}\bigr)$ 等价于最大化 $\max_{\boldsymbol{\theta}} \mathcal{Q}(\boldsymbol{\theta}; \boldsymbol{\theta}^{(t)})$。

回顾包含 $N$ 个独立同分布样本 $\{\boldsymbol{x}^{(n)}\}_{n=1}^{N}$ 时 EM 算法的关键步骤（对样本求平均以简化缩放）：

- **E 步 (E-step)**：关于后验分布 $p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)})$ 计算期望

$$
\mathcal{Q}(\boldsymbol{\theta}; \boldsymbol{\theta}^{(t)}) = \frac{1}{N} \sum_{n=1}^{N} \mathbb{E}_{p(\boldsymbol{z}^{(n)}|\boldsymbol{x}^{(n)}; \boldsymbol{\theta}^{(t)})}\bigl[\log p(\boldsymbol{x}^{(n)}, \boldsymbol{z}^{(n)}; \boldsymbol{\theta})\bigr]
$$

- **M 步 (M-step)**：最大化 $\mathcal{Q}$ 函数

$$
\boldsymbol{\theta}^{(t+1)} = \arg\max_{\boldsymbol{\theta}} \mathcal{Q}(\boldsymbol{\theta}; \boldsymbol{\theta}^{(t)})
$$

### 3.3 E 步推导 (EM: E-step) `[P.18-20]`

先针对单个观测样本 $\boldsymbol{x}$ 进行推导，再推广至 $N$ 个样本。

#### 后验分布与联合对数似然 `[P.18]`

由贝叶斯公式，隐变量取第 $k$ 个独热向量 $\boldsymbol{1}_k$ 的后验分布为：

$$
\begin{aligned}
p(\boldsymbol{z} = \boldsymbol{1}_k | \boldsymbol{x}; \boldsymbol{\theta}^{(t)}) &= \frac{p(\boldsymbol{x}, \boldsymbol{z} = \boldsymbol{1}_k; \boldsymbol{\theta}^{(t)})}{\sum_{i=1}^{K} p(\boldsymbol{x}, \boldsymbol{z} = \boldsymbol{1}_i; \boldsymbol{\theta}^{(t)})} \\
&= \frac{\mathcal{N}(\boldsymbol{x}; \boldsymbol{\mu}_k^{(t)}, \boldsymbol{\Sigma}_k^{(t)}) \pi_k^{(t)}}{\sum_{i=1}^{K} \mathcal{N}(\boldsymbol{x}; \boldsymbol{\mu}_i^{(t)}, \boldsymbol{\Sigma}_i^{(t)}) \pi_i^{(t)}}
\end{aligned}
$$

- 其中 $\boldsymbol{1}_k$ 表示第 $k$ 个元素为 $1$、其余元素均为 $0$ 的**独热向量 (One-hot Vector)**。

对联合分布取对数（注意 $\boldsymbol{z}$ 只能是独热向量）：

$$
\log p(\boldsymbol{x}, \boldsymbol{z}; \boldsymbol{\theta}) = \sum_{k=1}^{K} z_k \cdot \bigl[\log \mathcal{N}(\boldsymbol{x}; \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k) + \log \pi_k\bigr]
$$

#### 期望与响应度 $\gamma_k^{(t)}$ `[P.19]`

对联合对数似然关于后验分布 $p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)})$ 取期望：

$$
\mathbb{E}_{p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)})}\bigl[\log p(\boldsymbol{x}, \boldsymbol{z}; \boldsymbol{\theta})\bigr] = \sum_{k=1}^{K} \mathbb{E}_{p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)})}[z_k]\bigl[\log \mathcal{N}(\boldsymbol{x}; \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k) + \log \pi_k\bigr]
$$

由于 $z_k \in \{0, 1\}$ 且 $p(\boldsymbol{z} = \boldsymbol{1}_k | \boldsymbol{x}; \boldsymbol{\theta}^{(t)}) = \frac{\mathcal{N}(\boldsymbol{x}; \boldsymbol{\mu}_k^{(t)}, \boldsymbol{\Sigma}_k^{(t)}) \pi_k^{(t)}}{\sum_{i=1}^{K} \mathcal{N}(\boldsymbol{x}; \boldsymbol{\mu}_i^{(t)}, \boldsymbol{\Sigma}_i^{(t)}) \pi_i^{(t)}}$，可得 $z_k$ 的后验期望（即**响应度 / 后验隶属度 (Responsibility)**）：

$$
\mathbb{E}_{p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)})}[z_k] = \frac{\mathcal{N}(\boldsymbol{x}; \boldsymbol{\mu}_k^{(t)}, \boldsymbol{\Sigma}_k^{(t)}) \pi_k^{(t)}}{\sum_{i=1}^{K} \mathcal{N}(\boldsymbol{x}; \boldsymbol{\mu}_i^{(t)}, \boldsymbol{\Sigma}_i^{(t)}) \pi_i^{(t)}} \triangleq \gamma_k^{(t)}
$$

因此单样本下的 $\mathcal{Q}$ 函数为：

$$
\mathcal{Q}(\boldsymbol{\theta}; \boldsymbol{\theta}^{(t)}) = \sum_{k=1}^{K} \gamma_k^{(t)} \bigl[\log \mathcal{N}(\boldsymbol{x}; \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k) + \log \pi_k\bigr]
$$

> **原课件注**：`[P.19]` 第一式右侧原图误写作 $\log \mathcal{N}(\boldsymbol{x}_n; \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k)$，而该页其余公式均针对单个样本 $\boldsymbol{x}$ 推导（多样本时记作 $\boldsymbol{x}^{(n)}$），此处已统一更正为 $\boldsymbol{x}$。

#### 代入高斯密度与多样本情形 `[P.20]`

将 $D$ 维高斯分布密度公式

$$
\mathcal{N}(\boldsymbol{x}; \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k) = \frac{1}{(2\pi)^{D/2} |\boldsymbol{\Sigma}_k|^{1/2}} \exp\left\{-\frac{1}{2}(\boldsymbol{x} - \boldsymbol{\mu}_k)^T \boldsymbol{\Sigma}_k^{-1} (\boldsymbol{x} - \boldsymbol{\mu}_k)\right\}
$$

代入 $\mathcal{Q}(\cdot)$，得：

$$
\mathcal{Q}(\boldsymbol{\theta}; \boldsymbol{\theta}^{(t)}) = \sum_{k=1}^{K} \gamma_k^{(t)} \left[-\frac{1}{2}(\boldsymbol{x} - \boldsymbol{\mu}_k)^T \boldsymbol{\Sigma}_k^{-1} (\boldsymbol{x} - \boldsymbol{\mu}_k) - \frac{1}{2}\log|\boldsymbol{\Sigma}_k| + \log \pi_k\right] + C
$$

- 其中 $C$ 为与待优化参数 $\boldsymbol{\theta}$ 无关的常数（具体等于 $-\frac{D}{2}\log(2\pi)$，因 $\sum_{k=1}^{K}\gamma_k^{(t)} = 1$）。

以上仅考虑了单个数据样本 $\boldsymbol{x}$。当考虑全部样本 $\boldsymbol{x}^{(n)}$（$n = 1, 2, \cdots, N$）时，$\mathcal{Q}(\cdot)$ 变为：

$$
\mathcal{Q}(\boldsymbol{\theta}; \boldsymbol{\theta}^{(t)}) = \frac{1}{N} \sum_{n=1}^{N} \sum_{k=1}^{K} \gamma_{nk}^{(t)} \left[-\frac{1}{2}(\boldsymbol{x}^{(n)} - \boldsymbol{\mu}_k)^T \boldsymbol{\Sigma}_k^{-1} (\boldsymbol{x}^{(n)} - \boldsymbol{\mu}_k) - \frac{1}{2}\log|\boldsymbol{\Sigma}_k| + \log \pi_k\right] + C
$$

> **原课件注**：`[P.20]` 高斯密度归一化常数原图误排版为 $(2\mathrm{Pi})^{D/2}$，规范写法为 $(2\pi)^{D/2}$。

### 3.4 M 步推导 (EM: M-step) `[P.21]`

给定 E 步得到的目标函数：

$$
\mathcal{Q}(\boldsymbol{\theta}; \boldsymbol{\theta}^{(t)}) = \frac{1}{N} \sum_{n=1}^{N} \sum_{k=1}^{K} \gamma_{nk}^{(t)} \left[-\frac{1}{2}(\boldsymbol{x}^{(n)} - \boldsymbol{\mu}_k)^T \boldsymbol{\Sigma}_k^{-1} (\boldsymbol{x}^{(n)} - \boldsymbol{\mu}_k) - \frac{1}{2}\log|\boldsymbol{\Sigma}_k| + \log \pi_k\right] + C
$$

- 分别对 $\boldsymbol{\mu}_k$ 和 $\boldsymbol{\Sigma}_k$ 求导并令导数为零，可得最优参数解析解：

$$
\boldsymbol{\mu}_k^{(t+1)} = \frac{1}{N_k} \sum_{n=1}^{N} \gamma_{nk}^{(t)} \boldsymbol{x}^{(n)}
$$

$$
\boldsymbol{\Sigma}_k^{(t+1)} = \frac{1}{N_k} \sum_{n=1}^{N} \gamma_{nk}^{(t)} \bigl(\boldsymbol{x}^{(n)} - \boldsymbol{\mu}_k^{(t+1)}\bigr)\bigl(\boldsymbol{x}^{(n)} - \boldsymbol{\mu}_k^{(t+1)}\bigr)^T
$$

- 对于混合系数 $\pi_k$，需要在概率单纯形约束 $\sum_{k=1}^{K} \pi_k = 1$ 下求解最大化（可通过拉格朗日乘子法求得），解为：

$$
\pi_k^{(t+1)} = \frac{N_k}{N}
$$

其中

$$
N_k = \sum_{n=1}^{N} \gamma_{nk}^{(t)}
$$

表示被**有效分配（软分配）到第 $k$ 个分量（类别）的样本数量**（Effective Number of Examples）。

### 3.5 GMM 的 EM 算法总结 (Summary of EM Algorithm) `[P.22]`

使用原地更新记号 $\leftarrow$ 总结 GMM 的 EM 迭代步骤：

1. **E 步**：给定当前参数估计 $\{\boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k, \pi_k\}_{k=1}^{K}$，更新响应度 $\gamma_{nk}$：

$$
\gamma_{nk} \leftarrow \frac{\mathcal{N}(\boldsymbol{x}^{(n)}; \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k) \pi_k}{\sum_{i=1}^{K} \mathcal{N}(\boldsymbol{x}^{(n)}; \boldsymbol{\mu}_i, \boldsymbol{\Sigma}_i) \pi_i}
$$

2. **M 步**：给定 $\gamma_{nk}$，依次更新 $N_k$、$\boldsymbol{\mu}_k$、$\boldsymbol{\Sigma}_k$ 与 $\pi_k$（计算 $\boldsymbol{\Sigma}_k$ 时使用刚更新的 $\boldsymbol{\mu}_k$）：

$$
N_k \leftarrow \sum_{n=1}^{N} \gamma_{nk}
$$

$$
\boldsymbol{\mu}_k \leftarrow \frac{1}{N_k} \sum_{n=1}^{N} \gamma_{nk} \boldsymbol{x}^{(n)}
$$

$$
\boldsymbol{\Sigma}_k \leftarrow \frac{1}{N_k} \sum_{n=1}^{N} \gamma_{nk} (\boldsymbol{x}^{(n)} - \boldsymbol{\mu}_k)(\boldsymbol{x}^{(n)} - \boldsymbol{\mu}_k)^T
$$

$$
\pi_k \leftarrow \frac{N_k}{N}
$$

### 3.6 GMM EM 迭代演化可视化 `[P.23]`

下图展示了双分量 GMM 在二维散点数据（来自 P. Smyth, ICML 2001）上运行 EM 算法时的动态演化过程（依次为原始数据、第 1、3、5、10、25 次迭代）：起初两个高斯椭圆（红、绿）几乎重叠，经过若干次 E 步与 M 步迭代后，逐步分离并精准拟合出数据中两个疏密与方向不同的簇。

![GMM 的 EM 算法在第 1、3、5、10、25 次迭代中的椭圆演化图](assets/Lecture13/p23_gmm_em_iterations.png)
*图：双分量 GMM 在二维数据集上的 EM 迭代演化过程（原始数据及第 1、3、5、10、25 轮，图源 P. Smyth, ICML 2001） `[P.23]`*

### 3.7 与软 K 均值聚类的关系 (Relation to Soft K-Means) `[P.24]`

当把 GMM 的协方差矩阵限制为各向同性且共享方差的形式 **$\boldsymbol{\Sigma}_k = \sigma^2 \boldsymbol{I}$** 时，GMM 高斯密度中的公共归一化常数 $(2\pi\sigma^2)^{-D/2}$ 在分子分母中抵消。若进一步**固定混合系数 $\pi_k = \frac{1}{K}$** 并令逆温度参数 **$\beta = \frac{1}{2\sigma^2}$**，GMM 的 EM 更新即退化为**软 K 均值聚类 (Soft $K$-Means)**：

| 迭代步骤 | 协方差受限的 GMM（$\boldsymbol{\Sigma}_k = \sigma^2 \boldsymbol{I}$） | 软 $K$-Means（设 $\pi_k = \frac{1}{K},\ \beta = \frac{1}{2\sigma^2}$） |
| :--- | :--- | :--- |
| **混合系数更新** | $\displaystyle \pi_k \leftarrow \frac{\sum_{n=1}^{N} \gamma_{nk}}{N}$ | 固定为 $\pi_k = \frac{1}{K}$（不再更新） |
| **分配 / 响应度更新** | $\displaystyle \gamma_{nk} \leftarrow \frac{\pi_k e^{-\frac{1}{2\sigma^2}\|\boldsymbol{x}^{(n)} - \boldsymbol{\mu}_k\|^2}}{\sum_{i=1}^{K} \pi_i e^{-\frac{1}{2\sigma^2}\|\boldsymbol{x}^{(n)} - \boldsymbol{\mu}_i\|^2}}$ | $\displaystyle r_{nk} = \frac{e^{-\beta \|\boldsymbol{x}^{(n)} - \boldsymbol{\mu}_k\|^2}}{\sum_{i=1}^{K} e^{-\beta \|\boldsymbol{x}^{(n)} - \boldsymbol{\mu}_i\|^2}}$ |
| **均值 / 质心更新** | $\displaystyle \boldsymbol{\mu}_k \leftarrow \frac{\sum_{n=1}^{N} \gamma_{nk} \boldsymbol{x}^{(n)}}{\sum_{n=1}^{N} \gamma_{nk}}$ | $\displaystyle \boldsymbol{\mu}_k \leftarrow \frac{\sum_{n=1}^{N} r_{nk} \boldsymbol{x}^{(n)}}{\sum_{n=1}^{N} r_{nk}}$ |

> **核心联系**：当 $\pi_k = \frac{1}{K}$ 且 $\beta = \frac{1}{2\sigma^2}$ 时，GMM 的响应度 $\gamma_{nk}$ 直接化为软 $K$-Means 的分配权重 $r_{nk}$，而两者的质心 $\boldsymbol{\mu}_k$ 更新公式**完全相同**。（进一步地，当 $\sigma \to 0$ 即 $\beta \to \infty$ 时，Soft $K$-Means 退化为硬 $K$-Means。）

---

## 四、EM 变体 (EM Variants) `[P.25]`

### 4.1 EM 算法回顾与两大难题 `[P.26-27]`

#### EM 关键步骤回顾 `[P.26]`

应用标准 EM 算法需要完成以下三个关键步骤：

1. 计算后验分布：$p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)})$；
2. 计算 $\log p(\boldsymbol{x}, \boldsymbol{z}; \boldsymbol{\theta})$ 关于后验分布 $p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)})$ 的期望：

$$
\mathcal{Q}(\boldsymbol{\theta}; \boldsymbol{\theta}^{(t)}) = \mathbb{E}_{p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)})}\bigl[\log p(\boldsymbol{x}, \boldsymbol{z}; \boldsymbol{\theta})\bigr]
$$

3. 执行最大化：

$$
\boldsymbol{\theta}^{(t+1)} = \arg\max_{\boldsymbol{\theta}} \mathcal{Q}(\boldsymbol{\theta}; \boldsymbol{\theta}^{(t)})
$$

然而，**并非所有步骤在任意模型中都是可行的**。

#### EM 算法面临的两个问题 (Two Issues in EM Algorithm) `[P.27]`

- **问题一 (Issue One)**：最大化步骤不可行——无法解析地求出

$$
\boldsymbol{\theta}^{(t+1)} = \arg\max_{\boldsymbol{\theta}} \mathcal{Q}(\boldsymbol{\theta}; \boldsymbol{\theta}^{(t)})
$$

- **问题二 (Issue Two)**：E 步不可行，包含两个子问题：
  1. 后验分布 $p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)})$ 无法解析地导出；
  2. 即使能够获得 $p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)})$，仍无法推导出期望

$$
\mathbb{E}_{p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)})}\bigl[\log p(\boldsymbol{x}, \boldsymbol{z}; \boldsymbol{\theta})\bigr]
$$

的**闭式解 (Closed-form Expression)**。

> **原课件注**：`[P.27]` 原文写作 "close-form expression"，规范拼写为 "closed-form expression"。

### 4.2 广义 EM 算法 (Generalized EM, GEM) `[P.28-29]`

针对**问题一**：在训练隐变量模型（LVM）时，优化问题 $\max_{\boldsymbol{\theta}} \mathcal{Q}(\boldsymbol{\theta}; \boldsymbol{\theta}^{(t)})$ 往往无法直接求得全局最优解。

#### 核心思想与更新规则 `[P.28]`

事实上，**完全最大化 $\mathcal{Q}(\boldsymbol{\theta}; \boldsymbol{\theta}^{(t)})$ 并非必需——只要保证 $\mathcal{Q}(\boldsymbol{\theta}; \boldsymbol{\theta}^{(t)})$ 有所增加，就足以保证 EM 算法有效工作**。

若采用基于梯度的迭代方法（步长为 $\gamma > 0$）更新参数：

$$
\boldsymbol{\theta}^{(t+1)} = \boldsymbol{\theta}^{(t)} + \gamma \cdot \left.\frac{\partial \mathcal{Q}(\boldsymbol{\theta}; \boldsymbol{\theta}^{(t)})}{\partial \boldsymbol{\theta}}\right|_{\boldsymbol{\theta} = \boldsymbol{\theta}^{(t)}}
$$

同样可以保证对数似然的单调上升：

$$
\log p(\boldsymbol{x}; \boldsymbol{\theta}^{(t+1)}) \ge \log p(\boldsymbol{x}; \boldsymbol{\theta}^{(t)})
$$

> **原课件注**：`[P.28]` 称上述更新为 SGD（随机梯度下降），但因其带正号用于最大化目标函数，严格而言属于**梯度上升 (Gradient Ascent)**（按小批量估计梯度时为随机梯度上升），且在步长 $\gamma > 0$ 足够小时可确保 $\mathcal{Q}(\boldsymbol{\theta}^{(t+1)}; \boldsymbol{\theta}^{(t)}) \ge \mathcal{Q}(\boldsymbol{\theta}^{(t)}; \boldsymbol{\theta}^{(t)})$。另注意此处的步长 $\gamma$ 与第 3 节 GMM 响应度 $\gamma_{nk}$ 为不同含义的符号。

#### 证明提纲 (Sketch of Proof) `[P.29]`

1. 首先，执行上述梯度上升更新后，易见：

$$
\mathcal{Q}(\boldsymbol{\theta}^{(t+1)}; \boldsymbol{\theta}^{(t)}) \ge \mathcal{Q}(\boldsymbol{\theta}^{(t)}; \boldsymbol{\theta}^{(t)})
$$

2. 由下界表达式（此处以连续隐变量积分形式写出）：

$$
\mathcal{L}\bigl(p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)}), \boldsymbol{\theta}\bigr) = \int p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)}) \log \frac{p(\boldsymbol{x}, \boldsymbol{z}; \boldsymbol{\theta})}{p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)})} \, d\boldsymbol{z} = \mathcal{Q}(\boldsymbol{\theta}; \boldsymbol{\theta}^{(t)}) - \int p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)}) \log p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)}) \, d\boldsymbol{z}
$$

由于第二项与 $\boldsymbol{\theta}$ 无关，进一步得到：

$$
\mathcal{L}\bigl(p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)}), \boldsymbol{\theta}^{(t+1)}\bigr) \ge \underbrace{\mathcal{L}\bigl(p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)}), \boldsymbol{\theta}^{(t)}\bigr)}_{= \log p(\boldsymbol{x}; \boldsymbol{\theta}^{(t)})}
$$

3. 再利用新参数 $\boldsymbol{\theta}^{(t+1)}$ 处的对数似然分解与 KL 散度非负性：

$$
\log p(\boldsymbol{x}; \boldsymbol{\theta}^{(t+1)}) = \underbrace{\mathcal{L}\bigl(p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)}), \boldsymbol{\theta}^{(t+1)}\bigr)}_{\ge \log p(\boldsymbol{x}; \boldsymbol{\theta}^{(t)})} + \underbrace{KL\bigl(p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)}) \| p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t+1)})\bigr)}_{\ge 0}
$$

$$
\Longrightarrow \quad \log p(\boldsymbol{x}; \boldsymbol{\theta}^{(t+1)}) \ge \log p(\boldsymbol{x}; \boldsymbol{\theta}^{(t)})
$$

> **原课件注**：`[P.29]` 第二式中原图将 $\mathcal{L}$ 的两个参数分隔符写作分号 $\mathcal{L}(p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)}); \boldsymbol{\theta}^{(t+1)})$，而前后行写作逗号 $\mathcal{L}(\cdot, \cdot)$；底部下括号中写作 $\log p(\boldsymbol{x}|\boldsymbol{\theta}^{(t)})$（竖线）而左侧写作 $\log p(\boldsymbol{x}; \boldsymbol{\theta}^{(t+1)})$（分号），此处已统一规范。

### 4.3 MCMC EM `[P.30-31]`

针对**问题二**：对于任意复杂的概率分布，总可以通过采样方法（例如**马尔可夫链蒙特卡洛方法 (Markov Chain Monte Carlo, MCMC)**）从中抽取样本。

![双峰概率密度曲线及沿分布采集的 MCMC 样本点](assets/Lecture13/p30_mcmc_samples.png)
*图：双峰分布曲线（蓝线）及其 MCMC 采样点（红点），高密度区域样本更密集 `[P.30]`*

- 即使后验分布 $p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)})$ 的精确解析表达式未知，也可以使用从该分布抽取的样本来近似它 `[P.30]`。

#### 采样近似与优化 `[P.31]`

具体而言，从后验分布 $p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)})$ 中抽取大量样本 $\boldsymbol{z}_s$（$s = 1, \cdots, S$）：

$$
\boldsymbol{z}_s \sim p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)})
$$

然后，期望 $\mathbb{E}_{p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)})}\bigl[\log p(\boldsymbol{x}, \boldsymbol{z}; \boldsymbol{\theta})\bigr]$ 可通过**蒙特卡洛平均 (Monte Carlo Approximation)** 近似为：

$$
\mathcal{Q}(\boldsymbol{\theta}; \boldsymbol{\theta}^{(t)}) \approx \frac{1}{S} \cdot \sum_{s=1}^{S} \log p(\boldsymbol{x}, \boldsymbol{z}_s; \boldsymbol{\theta})
$$

随后即可使用 SGD 等基于梯度的方法优化近似后的 $\mathcal{Q}(\boldsymbol{\theta}; \boldsymbol{\theta}^{(t)})$。

> **核心结论**：问题二中的两个子问题（后验不可解析、期望无闭式解）均得到解决。因此，原则上**任意隐变量模型都可以借助 MCMC EM 进行训练**。

### 4.4 变分贝叶斯 EM 算法 (Variational Bayesian EM, VB-EM) `[P.32-37]`

#### 变分近似思想 `[P.32]`

MCMC 从复杂分布中采样的**计算开销极大 (Computationally Expensive)**。另一种替代方案是引入一个简单的参数化分布 $q(\boldsymbol{z}; \boldsymbol{\phi})$ 来近似真实的后验分布 $p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)})$。

**核心思路**：

1. 为 $q(\boldsymbol{z}; \boldsymbol{\phi})$ 假设一个简单易处理的形式，例如各维独立的对角高斯分布（平均场近似）：

$$
q(\boldsymbol{z}; \boldsymbol{\phi}) = \prod_{i} \mathcal{N}(z_i; \mu_i, \sigma_i^2)
$$

2. 寻找最优变分参数 $\boldsymbol{\phi}$，以最小化近似分布与真实后验之间的 KL 散度：

$$
KL\bigl(q(\boldsymbol{z}; \boldsymbol{\phi}) \| p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)})\bigr)
$$

#### 模型参数更新步骤 `[P.33]`

1. 寻找最佳近似分布 $q(\boldsymbol{z}; \boldsymbol{\phi})$：

$$
\boldsymbol{\phi}^{(t)} = \arg\min_{\boldsymbol{\phi}} KL\bigl(q(\boldsymbol{z}; \boldsymbol{\phi}) \| p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)})\bigr)
$$

2. 利用 $q(\boldsymbol{z}; \boldsymbol{\phi}^{(t)})$ 近似计算期望 $\mathbb{E}_{p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)})}\bigl[\log p(\boldsymbol{x}, \boldsymbol{z}; \boldsymbol{\theta})\bigr]$：

$$
\widetilde{\mathcal{Q}}(\boldsymbol{\theta}; \boldsymbol{\phi}^{(t)}) = \mathbb{E}_{q(\boldsymbol{z}; \boldsymbol{\phi}^{(t)})}\bigl[\log p(\boldsymbol{x}, \boldsymbol{z}; \boldsymbol{\theta})\bigr]
$$

3. 更新模型参数 $\boldsymbol{\theta}^{(t+1)}$：

$$
\boldsymbol{\theta}^{(t+1)} = \arg\max_{\boldsymbol{\theta}} \widetilde{\mathcal{Q}}(\boldsymbol{\theta}; \boldsymbol{\phi}^{(t)})
$$

#### 等价的交替优化目标 $\mathcal{L}(\boldsymbol{x}; \boldsymbol{\theta}, \boldsymbol{\phi})$ `[P.34]`

上述两个优化问题可分别等价改写为：

$$
\begin{aligned}
\min_{\boldsymbol{\phi}} KL\bigl(q(\boldsymbol{z}; \boldsymbol{\phi}) \| p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)})\bigr)
&\iff \max_{\boldsymbol{\phi}} \int q(\boldsymbol{z}; \boldsymbol{\phi}) \log \frac{p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)})}{q(\boldsymbol{z}; \boldsymbol{\phi})} \, d\boldsymbol{z} \\
&\iff \max_{\boldsymbol{\phi}} \int q(\boldsymbol{z}; \boldsymbol{\phi}) \log \frac{p(\boldsymbol{x}, \boldsymbol{z}; \boldsymbol{\theta}^{(t)})}{q(\boldsymbol{z}; \boldsymbol{\phi})} \, d\boldsymbol{z}
\end{aligned}
$$

（第二步利用 $p(\boldsymbol{x}, \boldsymbol{z}; \boldsymbol{\theta}^{(t)}) = p(\boldsymbol{z}|\boldsymbol{x}; \boldsymbol{\theta}^{(t)}) p(\boldsymbol{x}; \boldsymbol{\theta}^{(t)})$，附加项 $\log p(\boldsymbol{x}; \boldsymbol{\theta}^{(t)})$ 与 $\boldsymbol{\phi}$ 无关。）

$$
\max_{\boldsymbol{\theta}} \mathbb{E}_{q(\boldsymbol{z}; \boldsymbol{\phi}^{(t)})}\bigl[\log p(\boldsymbol{x}, \boldsymbol{z}; \boldsymbol{\theta})\bigr] \iff \max_{\boldsymbol{\theta}} \int q(\boldsymbol{z}; \boldsymbol{\phi}^{(t)}) \log \frac{p(\boldsymbol{x}, \boldsymbol{z}; \boldsymbol{\theta})}{q(\boldsymbol{z}; \boldsymbol{\phi}^{(t)})} \, d\boldsymbol{z}
$$

（因分母对应的熵项 $-\int q(\boldsymbol{z}; \boldsymbol{\phi}^{(t)}) \log q(\boldsymbol{z}; \boldsymbol{\phi}^{(t)}) \, d\boldsymbol{z}$ 与 $\boldsymbol{\theta}$ 无关。）

因此，优化 $\boldsymbol{\theta}$ 与 $\boldsymbol{\phi}$ 的算法可理解为以**交替优化 (Alternating Optimization)** 的方式求解如下统一最大化问题：

$$
\max_{\boldsymbol{\phi}, \boldsymbol{\theta}} \mathcal{L}(\boldsymbol{x}; \boldsymbol{\theta}, \boldsymbol{\phi})
$$

其中

$$
\mathcal{L}(\boldsymbol{x}; \boldsymbol{\theta}, \boldsymbol{\phi}) \triangleq \int q(\boldsymbol{z}; \boldsymbol{\phi}) \log \frac{p(\boldsymbol{x}, \boldsymbol{z}; \boldsymbol{\theta})}{q(\boldsymbol{z}; \boldsymbol{\phi})} \, d\boldsymbol{z}
$$

> **原课件注**：`[P.34]` 及 `[P.35]` 原文写作 "alternative way" / "alternatively"，按语义指“交替优化 / 交替更新 (alternating)”。

#### 联合同步更新：VB-EM `[P.35]`

除了交替更新 $\boldsymbol{\theta}$ 和 $\boldsymbol{\phi}$ 之外，还可以利用 SGD（梯度上升）**同时 (Simultaneously)** 更新两组参数：

$$
\boldsymbol{\theta}^{(t+1)} = \boldsymbol{\theta}^{(t)} + \gamma \cdot \left.\frac{\partial \mathcal{L}(\boldsymbol{x}; \boldsymbol{\theta}, \boldsymbol{\phi})}{\partial \boldsymbol{\theta}}\right|_{\boldsymbol{\theta} = \boldsymbol{\theta}^{(t)},\, \boldsymbol{\phi} = \boldsymbol{\phi}^{(t)}}
$$

$$
\boldsymbol{\phi}^{(t+1)} = \boldsymbol{\phi}^{(t)} + \gamma \cdot \left.\frac{\partial \mathcal{L}(\boldsymbol{x}; \boldsymbol{\theta}, \boldsymbol{\phi})}{\partial \boldsymbol{\phi}}\right|_{\boldsymbol{\theta} = \boldsymbol{\theta}^{(t)},\, \boldsymbol{\phi} = \boldsymbol{\phi}^{(t)}}
$$

该方法称为**变分贝叶斯 EM 算法 (Variational Bayesian EM, VB-EM)**。一般而言，我们会对两个参数 $\boldsymbol{\theta}$ 与 $\boldsymbol{\phi}$ **同时**最大化 $\mathcal{L}(\boldsymbol{x}; \boldsymbol{\theta}, \boldsymbol{\phi})$。

> **原课件注**：`[P.35]` 第一式求值下标原图仅写 $\big|_{\boldsymbol{\theta} = \boldsymbol{\theta}^{(t)}}$，第二式仅写 $\big|_{\boldsymbol{\phi} = \boldsymbol{\phi}^{(t)}}$；同步更新时两个偏导均在当前点 $(\boldsymbol{\theta}^{(t)}, \boldsymbol{\phi}^{(t)})$ 处计算。

#### 对数似然的下界 (ELBO) `[P.36]`

事实上可以证明，对任意 $\boldsymbol{\theta}$ 与 $\boldsymbol{\phi}$，$\mathcal{L}(\boldsymbol{x}; \boldsymbol{\theta}, \boldsymbol{\phi})$ 都是对数似然 $\ln p(\boldsymbol{x}; \boldsymbol{\theta})$ 的一个**下界 (Lower Bound)**（即**证据下界 (Evidence Lower Bound, ELBO)**）：

$$
\ln p(\boldsymbol{x}; \boldsymbol{\theta}) \ge \mathcal{L}(\boldsymbol{x}; \boldsymbol{\theta}, \boldsymbol{\phi})
$$

> **核心结论**：当对数似然 $\ln p(\boldsymbol{x}; \boldsymbol{\theta})$ 无法直接最大化时，可以转而优化其下界
>
> $$
> \mathcal{L}(\boldsymbol{x}; \boldsymbol{\theta}, \boldsymbol{\phi}) \triangleq \int q(\boldsymbol{z}; \boldsymbol{\phi}) \log \frac{p(\boldsymbol{x}, \boldsymbol{z}; \boldsymbol{\theta})}{q(\boldsymbol{z}; \boldsymbol{\phi})} \, d\boldsymbol{z}
> $$
>
> 其中 $q(\boldsymbol{z}; \boldsymbol{\phi})$ 可设为任意简单的分布形式，例如 $q(\boldsymbol{z}; \boldsymbol{\phi}) = \prod_{i} \mathcal{N}(z_i; \mu_i, \sigma_i^2)$。

#### 证明：$\ln p(\boldsymbol{x}; \boldsymbol{\theta}) \ge \mathcal{L}(\boldsymbol{x}; \boldsymbol{\theta}, \boldsymbol{\phi})$ `[P.37]`

沿用原页的参数下标简记 $p_{\boldsymbol{\theta}}(\cdot) \equiv p(\cdot; \boldsymbol{\theta})$、$q_{\boldsymbol{\phi}}(\boldsymbol{z}) \equiv q(\boldsymbol{z}; \boldsymbol{\phi})$：

$$
\begin{aligned}
\ln p_{\boldsymbol{\theta}}(\boldsymbol{x}) &= \int_{\boldsymbol{z}} q_{\boldsymbol{\phi}}(\boldsymbol{z}) \ln p_{\boldsymbol{\theta}}(\boldsymbol{x}) \, d\boldsymbol{z} = \int_{\boldsymbol{z}} q_{\boldsymbol{\phi}}(\boldsymbol{z}) \ln \frac{p_{\boldsymbol{\theta}}(\boldsymbol{x}, \boldsymbol{z}) q_{\boldsymbol{\phi}}(\boldsymbol{z})}{q_{\boldsymbol{\phi}}(\boldsymbol{z}) p_{\boldsymbol{\theta}}(\boldsymbol{z}|\boldsymbol{x})} \, d\boldsymbol{z} \\
&= \int_{\boldsymbol{z}} q_{\boldsymbol{\phi}}(\boldsymbol{z}) \ln \frac{p_{\boldsymbol{\theta}}(\boldsymbol{x}, \boldsymbol{z})}{q_{\boldsymbol{\phi}}(\boldsymbol{z})} \, d\boldsymbol{z} + \int_{\boldsymbol{z}} q_{\boldsymbol{\phi}}(\boldsymbol{z}) \ln \frac{q_{\boldsymbol{\phi}}(\boldsymbol{z})}{p_{\boldsymbol{\theta}}(\boldsymbol{z}|\boldsymbol{x})} \, d\boldsymbol{z} \\
&= \int_{\boldsymbol{z}} q_{\boldsymbol{\phi}}(\boldsymbol{z}) \ln \frac{p_{\boldsymbol{\theta}}(\boldsymbol{x}, \boldsymbol{z})}{q_{\boldsymbol{\phi}}(\boldsymbol{z})} \, d\boldsymbol{z} + KL\bigl(q_{\boldsymbol{\phi}}(\boldsymbol{z}) \| p_{\boldsymbol{\theta}}(\boldsymbol{z}|\boldsymbol{x})\bigr) \\
&\ge \int_{\boldsymbol{z}} q_{\boldsymbol{\phi}}(\boldsymbol{z}) \ln \frac{p_{\boldsymbol{\theta}}(\boldsymbol{x}, \boldsymbol{z})}{q_{\boldsymbol{\phi}}(\boldsymbol{z})} \, d\boldsymbol{z} \\
&\triangleq \mathcal{L}(\boldsymbol{x}; \boldsymbol{\theta}, \boldsymbol{\phi})
\end{aligned}
$$

其中不等号由 KL 散度非负性 $KL\bigl(q_{\boldsymbol{\phi}}(\boldsymbol{z}) \| p_{\boldsymbol{\theta}}(\boldsymbol{z}|\boldsymbol{x})\bigr) \ge 0$ 直接得到（当且仅当 $q_{\boldsymbol{\phi}}(\boldsymbol{z}) = p_{\boldsymbol{\theta}}(\boldsymbol{z}|\boldsymbol{x})$ 时取等号）。

---

## 本讲核心公式速查

| 方法 | 核心目标 / 近似方式 | 关键更新式 | 来源 |
| :--- | :--- | :--- | :--- |
| **标准 EM** | 精确后验 + 最大化 $\mathcal{Q}$ | E：$\mathcal{Q}(\boldsymbol{\theta};\boldsymbol{\theta}^{(t)}) = \mathbb{E}_{p(\boldsymbol{z}\mid\boldsymbol{x};\boldsymbol{\theta}^{(t)})}[\log p(\boldsymbol{x},\boldsymbol{z};\boldsymbol{\theta})]$；M：$\boldsymbol{\theta}^{(t+1)} = \arg\max_{\boldsymbol{\theta}} \mathcal{Q}$ | `[P.4, P.12]` |
| **KL 恒等分解** | 引入任意分布 $q(\boldsymbol{z})$ | $\log p(\boldsymbol{x};\boldsymbol{\theta}) = \mathcal{L}(q,\boldsymbol{\theta}) + KL(q \Vert p(\boldsymbol{z}\mid\boldsymbol{x};\boldsymbol{\theta}))$ | `[P.6]` |
| **GMM 的 EM** | 独热隐变量 + 响应度 $\gamma_{nk}$ | $\gamma_{nk} \propto \pi_k \mathcal{N}(\boldsymbol{x}^{(n)};\boldsymbol{\mu}_k,\boldsymbol{\Sigma}_k)$；按 $N_k = \sum_n \gamma_{nk}$ 更新 $\boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k, \pi_k$ | `[P.21-22]` |
| **软 $K$-Means** | $\boldsymbol{\Sigma}_k = \sigma^2 \boldsymbol{I},\ \pi_k = \frac{1}{K},\ \beta = \frac{1}{2\sigma^2}$ | $r_{nk} = \frac{e^{-\beta\Vert\boldsymbol{x}^{(n)}-\boldsymbol{\mu}_k\Vert^2}}{\sum_i e^{-\beta\Vert\boldsymbol{x}^{(n)}-\boldsymbol{\mu}_i\Vert^2}}$，$\boldsymbol{\mu}_k \leftarrow \frac{\sum_n r_{nk}\boldsymbol{x}^{(n)}}{\sum_n r_{nk}}$ | `[P.24]` |
| **广义 EM (GEM)** | M 步无法解析最大化 | $\boldsymbol{\theta}^{(t+1)} = \boldsymbol{\theta}^{(t)} + \gamma \nabla_{\boldsymbol{\theta}} \mathcal{Q}(\boldsymbol{\theta};\boldsymbol{\theta}^{(t)})\big\vert_{\boldsymbol{\theta}^{(t)}}$ | `[P.28-29]` |
| **MCMC EM** | 后验采样近似期望 | $\boldsymbol{z}_s \sim p(\boldsymbol{z}\mid\boldsymbol{x};\boldsymbol{\theta}^{(t)})$，$\mathcal{Q} \approx \frac{1}{S}\sum_{s=1}^S \log p(\boldsymbol{x},\boldsymbol{z}_s;\boldsymbol{\theta})$ | `[P.30-31]` |
| **VB-EM** | 变分分布 $q(\boldsymbol{z};\boldsymbol{\phi})$ 优化下界 | $\max_{\boldsymbol{\phi},\boldsymbol{\theta}} \mathcal{L}(\boldsymbol{x};\boldsymbol{\theta},\boldsymbol{\phi}) = \int q(\boldsymbol{z};\boldsymbol{\phi}) \log \frac{p(\boldsymbol{x},\boldsymbol{z};\boldsymbol{\theta})}{q(\boldsymbol{z};\boldsymbol{\phi})}\,d\boldsymbol{z}$ | `[P.32-37]` |
