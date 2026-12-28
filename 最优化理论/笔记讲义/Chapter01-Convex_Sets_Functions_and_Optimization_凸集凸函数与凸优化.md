# 第一章：凸集、凸函数与凸优化

> 原课件：[`opt_chapter1.pdf`](../课件/opt_chapter1.pdf)｜总页数：`118` 页｜主讲教师：王晓（[https://wangxiao07.github.io/](https://wangxiao07.github.io/)）｜2026 年秋

## 本章大纲 (Outline) `[P.1-2]`

1. 绪论
2. 基础知识
3. 凸集
4. 凸函数
5. 凸优化问题

## 一、绪论 `[P.2-15]`

### 1.1 课程安排 `[P.3]`

| 项目 | 内容 |
| :--- | :--- |
| **上课时间** | 第 01 周至第 09 周：周一，5-6 节，14:20–16:00，B401<br>第 10 周至第 17 周：周一，5-6 节，14:20–16:00，B401；周三，7-8 节，16:30–18:10，B401 |
| **考核方式** | 期末闭卷考试（60%）＋ 平时成绩（40%） |
| **平时成绩说明** | 大/小作业 ＋ 考勤（**非常重要！请按时提交，保证出勤！**）<br>补交作业将根据迟交时间，按原得分的 60%–90% 计分 |
| **助教** | 袁涵（`yuanh76@mail2.sysu.edu.cn`） |
| **参考书目** | [1] Stephen Boyd and Lieven Vandenberghe, *Convex Optimization*, 2004<br>[2] Jorge Nocedal and Stephen Wright, *Numerical Optimization*, Springer, 2006<br>[3] 袁亚湘，《非线性优化计算方法》，科学出版社，2008<br>[4] 刘浩洋，户将，李勇锋，文再文，《最优化：建模、算法与理论》，高教出版社，2021 |

### 1.2 最优化简介 `[P.4-5]`

**最优化（optimization）** 是一门运用数学方法研究各种问题的优化途径和方案，为决策者提供科学决策的学科。

其**研究范式**主要包括以下几个步骤：

1. 收集有关数据和资料，了解问题背景和需求；
2. 建立恰当的最优化问题的数学模型，包括需要确定的**变量**、需要优化的**目标函数**和解需要满足的**约束条件**。模型一般可以描述为：

$$\begin{aligned}
\operatorname{minimize}\ (\min) \quad & f(x) \\
\operatorname{subject\ to}\ (\text{s.t.}) \quad & x \in \Omega.
\end{aligned}$$

> **原课件注**：`[P.4]` 原文将 `minimize` 误拼为 `miminize`。

3. 分析和研究模型的相关理论性质，选择或设计合适的优化算法，分析算法的理论性质，考察算法的计算性能等；
4. 通过编程实现算法，求解所关心的优化问题。

> “For since the fabric of the universe is most perfect and the work of a most wise Creator, **nothing at all takes place in the universe in which some rule of maximum or minimum does not appear.**”
> —— Leonhard Euler

**最优化问题无处不在**：

- 工程设计中，如何选取设计参数才能既满足要求、又降低成本；
- 资源分配中，如何分配有限资源才能既满足要求、又能获得好的经济效益；
- 金融投资中，如何决定投资组合才能在可接受的风险范围内获得最大的收益；
- 产品设计中，如何搭配各种原料的比例才能既降低成本、又提高产品质量；
- 信息科学中，如何高效地处理图像；
- 交通、物流问题中，如何设置物流调度以降低成本、提高效益；
- **机器学习中，如何快速训练大模型以满足应用需求等。**

### 1.3 最优化的应用案例 `[P.6-12]`

#### 案例 1：营养搭配问题 `[P.6]`

> **例**：一个人每天需摄入 $m$ 种营养成分，而市场提供 $n$ 种不同食材，每单位的 $j$ 种食材售价为 $c_j$，且含有 $a_{ij}$ 单位的 $i$ 种营养成分。假设每天对 $i$ 种营养成分的需求量不少于 $b_i$，试设计一份在**满足营养要求下**的**最经济**食谱。

建立数学模型：

1. 根据问题的需要**设置决策变量**：设每人每天需要各种食品的数量分别为 $x_1, x_2, \ldots, x_n$；
2. 利用所设置的决策变量把所追求的目标和所受的约束用数学语言表述出来，建立该问题的数学模型：

$$\begin{aligned}
\min_{x_1, \ldots, x_n} \quad & \sum_{j=1}^n c_j x_j & & \text{（最小化购买费用）} \\
\text{s.t.} \quad & \sum_{j=1}^n a_{ij} x_j \ge b_i, \quad i = 1, 2, \ldots, m, & & \text{（满足营养需求）} \\
& x_j \ge 0, \quad j = 1, 2, \ldots, n. & & \text{（购买量不得小于 0）}
\end{aligned}$$

#### 案例 2：最小二乘回归问题（Least Squares Regression Problem） `[P.7]`

> **例**：经分析，影响本市房价 $y$ 的因素有 $m$ 个。现考察收集了 $n$ 处房源的价格样本 $\{y_i\}_{i=1}^n$ 和相关因素样本 $\{\boldsymbol{x}_i\}_{i=1}^n$，其中 $y_i \in \mathbb{R}$ 以及 $\boldsymbol{x}_i \in \mathbb{R}^m$。问：如何分析房价 $y$ 和不同因素 $\boldsymbol{x}$ 之间的**线性关系**？

假设 $y$ 和 $\boldsymbol{x}$ 之间的线性关系可表示为线性函数 $y = \sum_{j=1}^m \omega_j x_j + b$。为简便，用向量形式 $y = \boldsymbol{\omega}^\top \boldsymbol{x}$ 来表示，其中 $\boldsymbol{\omega} = [\omega_1, \ldots, \omega_m, b]^\top$ 即是需要估计的参数。

> **原课件注**：`[P.7]` 写成 $y = \boldsymbol{\omega}^\top \boldsymbol{x}$ 时，隐含地将特征向量 $\boldsymbol{x}$ 增广为 $[x_1, \ldots, x_m, 1]^\top$（对应下方矩阵 $X$ 的最后一列全为 $1$）。

1. 用矩阵 $X$ 和向量 $\boldsymbol{y}$ 表示所收集的数据：

$$X = \begin{pmatrix}
x_{11} & x_{12} & \cdots & x_{1m} & 1 \\
x_{21} & x_{22} & \cdots & x_{2m} & 1 \\
\vdots & \vdots & \ddots & \vdots & \vdots \\
x_{n1} & x_{n2} & \cdots & x_{nm} & 1
\end{pmatrix} = \begin{pmatrix}
\boldsymbol{x}_1^\top & 1 \\
\boldsymbol{x}_2^\top & 1 \\
\vdots & \vdots \\
\boldsymbol{x}_n^\top & 1
\end{pmatrix}, \qquad \boldsymbol{y} = \begin{pmatrix}
y_1 \\ y_2 \\ \vdots \\ y_n
\end{pmatrix}$$

2. $\boldsymbol{\omega}$ 可根据“**最小二乘**”规则来估计：

$$\min_{\boldsymbol{\omega}} \quad \frac{1}{2} \|X\boldsymbol{\omega} - \boldsymbol{y}\|_2^2$$

3. 进一步，可以根据应用需求增加合适的正则项，如 $\|\boldsymbol{\omega}\|_2^2$、$\|\boldsymbol{\omega}\|_1$ 等。

#### 案例 3：鲁棒主成分分析（Robust Principal Component Analysis） `[P.8-10]`

> **例**：假设一个数据矩阵 $M \in \mathbb{R}^{m \times n}$ 具有如下结构：
>
> $$M = \underbrace{L_0}_{\text{low rank}} + \underbrace{S_0}_{\text{sparse}}$$
>
> **鲁棒主成分分析旨在通过 $M$ 同时恢复低秩矩阵 $L_0$ 和稀疏矩阵 $S_0$。**

在当代许多重要的应用中，数据可以自然地建模为**低秩**加上**稀疏**部分，例如：

- 给定一个监控视频帧序列，将视频帧拉伸成向量作为矩阵 $M$ 的每一列；
- 实际中，经常需要识别那些在视频中移动的物体，或提取视频中的背景；
- 低秩部分 $L_0$ 可用来刻画视频中**变化平稳的背景**；
- 稀疏部分 $S_0$ 可用来刻画视频中**少量移动的物体**。

![视频前景与背景分离示意图](assets/Chapter01/p09_rpca_decomposition.png)
*图：视频前景/背景分离（矩阵向量化分解 $D \approx L + S$，其中 $L$ 为 Low Rank 背景，$S$ 为 Sparse 移动前景） [P.09]*

> **原课件注**：`[P.8]` 与 `[P.10]` 中数据矩阵记为 $M = L_0 + S_0$，而 `[P.9]` 示意图沿用原论文记号写作 $D \approx L + S$。

低秩矩阵 $L_0$ 和稀疏矩阵 $S_0$（在一定的假设条件下）可由以下**凸优化问题**的解恢复：

$$\begin{aligned}
\min_{L,\, S} \quad & \|L\|_* + \lambda \|S\|_1 \\
\text{s.t.} \quad & L + S = M
\end{aligned}$$

- 最小化**核范数（nuclear norm）** $\|L\|_*$ 用于诱导矩阵 $L$ 的**低秩性**
  - $\|L\|_*$ 是 $\operatorname{rank}(L)$ 的“最佳”凸逼近
- 最小化 **$\ell_1$ 范数** $\|S\|_1$ 用于诱导矩阵 $S$ 的**稀疏性**
  - $\|S\|_1$ 是 $\|S\|_0$ 的“最佳”凸逼近，其中 $\|S\|_0$ 表示矩阵 $S$ 中非零元素的个数
- $\lambda$ 用于控制低秩和稀疏部分之间的权衡

#### 案例 4：大语言模型的预训练（Large Language Model Pretraining） `[P.11-12]`

> **例**：给定由大量文本组成的训练数据集，大语言模型根据一段已有文本预测下一个词元（token）。预训练的目标是寻找合适的模型参数，使模型给真实文本序列赋予尽可能高的概率。

设训练数据集包含 $N$ 个文本序列：

$$\mathcal{D} = \left\{ \boldsymbol{w}^{(i)} = \left(w_1^{(i)}, w_2^{(i)}, \ldots, w_{T_i}^{(i)}\right) \right\}_{i=1}^N,$$

其中，$w_t^{(i)}$ 表示第 $i$ 个文本序列中的第 $t$ 个词元。

大语言模型使用参数向量 $\boldsymbol{\theta} \in \mathbb{R}^d$ 描述神经网络中的权重和偏置，并根据已有词元 $w_1^{(i)}, \ldots, w_{t-1}^{(i)}$ 预测下一个词元 $w_t^{(i)}$ 的条件概率：$p_{\boldsymbol{\theta}}(w_t^{(i)} \mid w_1^{(i)}, \ldots, w_{t-1}^{(i)})$。

因此，一个文本序列的生成概率可以表示为：

$$p_{\boldsymbol{\theta}}\left(\boldsymbol{w}^{(i)}\right) = \prod_{t=1}^{T_i} p_{\boldsymbol{\theta}}\left(w_t^{(i)} \mid w_1^{(i)}, \ldots, w_{t-1}^{(i)}\right).$$

**大语言模型预训练的最优化模型**：根据“**最大似然估计**”原则确定训练参数 $\boldsymbol{\theta}$，即选择模型参数使训练文本出现的概率尽可能大。

最大化训练数据的对数似然函数：

$$\max_{\boldsymbol{\theta}} \quad \frac{1}{\sum_{i=1}^N T_i} \sum_{i=1}^N \sum_{t=1}^{T_i} \log p_{\boldsymbol{\theta}}\left(w_t^{(i)} \mid w_1^{(i)}, \ldots, w_{t-1}^{(i)}\right).$$

等价地，最小化负对数似然损失，即**交叉熵损失**：

$$\boxed{\min_{\boldsymbol{\theta} \in \mathbb{R}^d} \quad F(\boldsymbol{\theta}) := -\frac{1}{\sum_{i=1}^N T_i} \sum_{i=1}^N \sum_{t=1}^{T_i} \log p_{\boldsymbol{\theta}}\left(w_t^{(i)} \mid w_1^{(i)}, \ldots, w_{t-1}^{(i)}\right)}$$

还可以加入正则项以控制模型复杂度：

$$\min_{\boldsymbol{\theta}} \quad F(\boldsymbol{\theta}) + \frac{\lambda}{2} \|\boldsymbol{\theta}\|_2^2.$$

### 1.4 最优化的发展简史 `[P.13-14]`

#### 最优化的起源 `[P.13]`

| 年份 | 代表人物 | 里程碑事件 |
| :---: | :--- | :--- |
| **1687 年** | Isaac Newton | 英国数学家 Isaac Newton 发明微积分的时代，就已提出了与力学相关的极值问题 |
| **1740 年** | Leonhard Euler | 出版了研究变分学一般理论的著作 |
| **1788 年** | Joseph-Louis Lagrange | 发明了求解约束优化问题的方法，称为“拉格朗日乘子法” |
| **1847 年** | Augustin Louis Cauchy | 提出最速下降法 |
| **1944 年** | John von Neumann & Oskar Morgenstern | 合著《博弈论与经济行为》 |
| **1947 年** | George Bernard Dantzig & John von Neumann | Dantzig 提出了解决线性规划问题的单纯形方法；von Neumann 建立了线性规划问题的对偶理论 |

![最优化历史先驱人物肖像](assets/Chapter01/p13_optimization_pioneers.png)
*图：最优化起源阶段的代表人物（Newton、Euler、Lagrange、Cauchy、Dantzig、von Neumann） [P.13]*

#### 系统发展始于“运筹学（Operational Research）” `[P.14]`

- 人们一般认为，运筹学起源于第二次世界大战初期；
- 在中国，1956 年中国科学院即组织开展运筹学研究。1964 年，借鉴《史记•汉高祖本纪》中“夫运筹帷幄之中，决胜千里之外”一语，把“Operational Research”译名为“运筹学”；
- 中国数学会运筹学分会成立于 1980 年。随后，1991 年成立中国运筹学会（ORSC）。之后，1994 年成立中国运筹学会**数学规划分会**；
- 中国工业与应用数学学会（CSIAM）成立于 1991 年。之后，2026 年筹建 CSIAM **优化及其应用专业委员会**。

![中国运筹学会与CSIAM标志](assets/Chapter01/p14_orsc_csiam_logos.png)
*图：中国运筹学会（ORSC）与中国工业与应用数学学会（CSIAM）标志 [P.14]*

### 1.5 课程内容 `[P.15]`

- **凸优化**；
- **对偶理论（最优性理论）**；
- **无约束优化**：梯度法、牛顿法等一阶方法、二阶方法，还有零阶方法；
- **有约束优化**：罚方法、增广拉格朗日乘子法、序列二次规划方法、交替方向乘子法；
- **随机优化算法**：随机梯度法、随机牛顿法、随机罚方法、随机原始-对偶方法。

---

## 二、基础知识 `[P.16-34]`

### 2.1 向量和矩阵 `[P.17-20]`

> **定义 1（范数）** `[P.17]`
>
> 称一个从向量空间 $\mathbb{R}^n$ 到实数域 $\mathbb{R}$ 的**非负函数** $\|\cdot\|$ 为**范数**，如果：
> - （正定性）：$\|\boldsymbol{v}\| \ge 0,\ \forall \boldsymbol{v} \in \mathbb{R}^n$ 且 $\|\boldsymbol{v}\| = 0$ 当且仅当 $\boldsymbol{v} = 0$；
> - （齐次性）：$\|\alpha \boldsymbol{v}\| = |\alpha|\|\boldsymbol{v}\|,\ \forall \boldsymbol{v} \in \mathbb{R}^n,\ \alpha \in \mathbb{R}$；
> - （三角不等式）：$\|\boldsymbol{v} + \boldsymbol{w}\| \le \|\boldsymbol{v}\| + \|\boldsymbol{w}\|,\ \forall \boldsymbol{v}, \boldsymbol{w} \in \mathbb{R}^n$。

对于给定向量 $\boldsymbol{x}, \boldsymbol{y} \in \mathbb{R}^n$：`[P.17]`

- $\boldsymbol{x} \le \boldsymbol{y}$ 表示 $x_i \le y_i,\ i = 1, 2, \dots, n$
- 内积：$\langle \boldsymbol{x}, \boldsymbol{y} \rangle = \boldsymbol{x}^\top \boldsymbol{y} = \sum_{i=1}^n x_i y_i$
- $\ell_2$ 范数：$\|\boldsymbol{x}\|_2 = \left(\sum_{i=1}^n |x_i|^2\right)^{\frac{1}{2}}$（为简便，经常省略下角标 $2$）
- $\ell_1$ 范数：$\|\boldsymbol{x}\|_1 = \sum_{i=1}^n |x_i|$
- $\ell_\infty$ 范数：$\|\boldsymbol{x}\|_\infty = \max_{1 \le i \le n} |x_i|$
- $\ell_p$ 范数（$p \ge 1$）：$\|\boldsymbol{x}\|_p = \left(\sum_{i=1}^n |x_i|^p\right)^{\frac{1}{p}}$
- $\ell_0$ “范数” $\|\boldsymbol{x}\|_0$：$\boldsymbol{x}$ 的所有分量中非零元素的个数（注：$\|\boldsymbol{x}\|_0$ 不是真正的范数）

> **命题 1** `[P.18]`
>
> 对任意的 $\boldsymbol{x} \in \mathbb{R}^n$，有：
>
> $$\|\boldsymbol{x}\|_\infty \le \|\boldsymbol{x}\|_2 \le \|\boldsymbol{x}\|_1 \le n\|\boldsymbol{x}\|_\infty.$$

- **Cauchy-Schwarz 不等式**：对任意的 $\boldsymbol{x}, \boldsymbol{y} \in \mathbb{R}^n$，有 `[P.18]`

  $$-\|\boldsymbol{x}\|\|\boldsymbol{y}\| \le \langle \boldsymbol{x}, \boldsymbol{y} \rangle \le \|\boldsymbol{x}\|\|\boldsymbol{y}\|$$

  > **原课件注**：此处 $\|\cdot\|$ 沿用 `[P.17]` 的约定省略下角标 $2$，专指 $\ell_2$（欧氏）范数；一般的 $\ell_p$ 范数对应下方的 Hölder 不等式。

- **Hölder 不等式**：对任意的 $\boldsymbol{x}, \boldsymbol{y} \in \mathbb{R}^n$，有 `[P.18]`

  $$|\boldsymbol{x}^\top \boldsymbol{y}| \le \|\boldsymbol{x}\|_p \|\boldsymbol{y}\|_q = \left(\sum_{i=1}^n |x_i|^p\right)^{1/p} \left(\sum_{i=1}^n |y_i|^q\right)^{1/q},$$

  其中 $p$ 和 $q$ 是大于 $1$ 的实数且满足 $\frac{1}{p} + \frac{1}{q} = 1$。

- **Minkowski 不等式**：对任意的 $\boldsymbol{x}, \boldsymbol{y} \in \mathbb{R}^n,\ p \in [1, \infty)$，有 `[P.18]`

  $$\|\boldsymbol{x} + \boldsymbol{y}\|_p \le \|\boldsymbol{x}\|_p + \|\boldsymbol{y}\|_p = \left(\sum_{i=1}^n |x_i|^p\right)^{1/p} + \left(\sum_{i=1}^n |y_i|^p\right)^{1/p}$$

对任意的矩阵 $A = (a_{ij}) \in \mathbb{R}^{m \times n}$ 和 $B = (b_{ij}) \in \mathbb{R}^{m \times n}$：`[P.19]`

- 内积：$\langle A, B \rangle = \operatorname{tr}(AB^\top) = \sum_{i=1}^m \sum_{j=1}^n a_{ij} b_{ij}$.
- Frobenius 范数：$\|A\|_F = \sqrt{\sum_{i,j} |a_{ij}|^2} = \sqrt{\operatorname{tr}(A^\top A)}$
- 矩阵的诱导（算子）范数，其中 $\|\cdot\|$ 为某一向量范数：

  $$\|A\| \triangleq \sup_{\|x\|=1} \|Ax\| = \sup_{\|x\|\neq 0} \frac{\|Ax\|}{\|x\|}$$

- 诱导 $\ell_2$ 范数：$\|A\|_2 = \sqrt{\lambda_{\max}(A^\top A)}$
- 诱导 $\ell_1$ 范数：$\|A\|_1 = \max_{1 \le j \le n} \sum_{i=1}^n |a_{ij}|$
- 诱导 $\ell_\infty$ 范数：$\|A\|_\infty = \max_{1 \le i \le n} \sum_{j=1}^n |a_{ij}|$
- 核范数：$\|A\|_* = \sum_{i=1}^r \sigma_i$，其中 $\{\sigma_i\}$ 为 $A$ 的非零奇异值，$r = \operatorname{rank}(A)$

> **原课件注**：`[P.19]` 开头设为 $A \in \mathbb{R}^{m \times n}$，但诱导 $\ell_1$ 与 $\ell_\infty$ 范数公式中将行数上限 $m$ 误写为 $n$；一般 $m \times n$ 矩阵下应分别为 $\|A\|_1 = \max_{1 \le j \le n} \sum_{i=1}^m |a_{ij}|$ 与 $\|A\|_\infty = \max_{1 \le i \le m} \sum_{j=1}^n |a_{ij}|$。

> **命题 2** `[P.20]`
>
> 对任意的 $A, B \in \mathbb{R}^{n \times n}$ 和 $\boldsymbol{x} \in \mathbb{R}^n$，有
>
> $$\|AB\| \le \|A\|\|B\|, \qquad \|A\boldsymbol{x}\| \le \|A\|\|\boldsymbol{x}\|.$$

对于 $A \in \mathbb{R}^{n \times n}$：`[P.20]`

- 称 $A$ 是**对称**的，如果 $A^\top = A$.
- 称 $A$ 是**对称正定**的（记为 $A \succ 0$），如果 $A^\top = A$，而且对于任意的 $\boldsymbol{x} \neq 0$，有 $\boldsymbol{x}^\top A \boldsymbol{x} > 0$.
- 称 $A$ 是**对称半正定**的（记为 $A \succeq 0$），如果 $A^\top = A$，而且对于任意的 $\boldsymbol{x} \in \mathbb{R}^n$，有 $\boldsymbol{x}^\top A \boldsymbol{x} \ge 0$.

### 2.2 梯度和海瑟矩阵 `[P.21-24]`

> **定义 2（梯度 (Gradient)）** `[P.21]`
>
> 给定函数 $f : \mathbb{R}^n \to \mathbb{R}$，且 $f$ 在点 $x$ 的一个领域内有意义，若存在向量 $g \in \mathbb{R}^n$ 满足
>
> $$\lim_{d \to 0} \frac{f(x + d) - f(x) - g^\top d}{\|d\|} = 0,$$
>
> 其中 $\|\cdot\|$ 是任意的向量范数，则称 $f$ 在点 $x$ 处**可微**（或 Fréchet 可微）。此时，称 $g$ 为 $f$ 在点 $x$ 处的**梯度 (Gradient)**，记作 $\nabla f(x)$。如果对区域 $D$ 上的每一个点 $x$ 都有 $\nabla f(x)$ 存在，则称 $f$ 在 $D$ 上可微。

> **原课件注**：`[P.21]` 原文“一个领域内”系笔误，应为“一个**邻域**内”。

若 $f$ 在点 $x$ 处可微，在上式中令 $d = \varepsilon e_i$，其中 $e_i$ 是第 $i$ 个分量为 $1$ 的单位向量，可知 $\nabla f(x)$ 的第 $i$ 个分量即为 $\frac{\partial f(x)}{\partial x_i}$。因此，我们有 `[P.21]`

$$\nabla f(x) = \left(\frac{\partial f(x)}{\partial x_1}, \frac{\partial f(x)}{\partial x_2}, \dots, \frac{\partial f(x)}{\partial x_n}\right)^\top.$$

> **定义 3（海瑟 (Hessian) 矩阵）** `[P.22]`
>
> 如果函数 $f : \mathbb{R}^n \to \mathbb{R}$ 在点 $x$ 处的**二阶偏导数** $\frac{\partial^2 f}{\partial x_i \partial x_j}(x),\ i, j = 1, 2, \dots, n$ 都存在，则
>
> $$\nabla^2 f(x) = \begin{bmatrix} \frac{\partial^2 f(x)}{\partial x_1^2} & \frac{\partial^2 f(x)}{\partial x_1 \partial x_2} & \frac{\partial^2 f(x)}{\partial x_1 \partial x_3} & \cdots & \frac{\partial^2 f(x)}{\partial x_1 \partial x_n} \\ \frac{\partial^2 f(x)}{\partial x_2 \partial x_1} & \frac{\partial^2 f(x)}{\partial x_2^2} & \frac{\partial^2 f(x)}{\partial x_2 \partial x_3} & \cdots & \frac{\partial^2 f(x)}{\partial x_2 \partial x_n} \\ \vdots & \vdots & \vdots & & \vdots \\ \frac{\partial^2 f(x)}{\partial x_n \partial x_1} & \frac{\partial^2 f(x)}{\partial x_n \partial x_2} & \frac{\partial^2 f(x)}{\partial x_n \partial x_3} & \cdots & \frac{\partial^2 f(x)}{\partial x_n^2} \end{bmatrix}$$
>
> 称为 $f$ 在点 $x$ 处的海瑟 (Hessian) 矩阵。当 $\nabla^2 f(x)$ 在区域 $D$ 上的每个点 $x$ 处都存在，且 $\nabla^2 f(x)$ 在区域 $D$ 上连续，则称 $f$ 在 $D$ 上**二阶（次）连续可微**[^1]，此时海瑟矩阵是**对称矩阵**。

[^1]: 此时，$\nabla f$ 在 Fréchet 意义下可微。本课程不再讨论向量值函数的可微性，主要考虑连续可微的情况。`[P.22]`

**例** `[P.23]`：给定**对称**矩阵 $Q \in \mathbb{R}^{n \times n}$，向量 $q \in \mathbb{R}^n$，以及标量 $r \in \mathbb{R}$，考虑二次函数 $f(x) = \frac{1}{2} x^\top Q x + q^\top x + r$，则

$$\nabla f(x) = Qx + q, \qquad \nabla^2 f(x) = Q.$$

**例** `[P.23]`：给定矩阵 $A \in \mathbb{R}^{m \times n}$，向量 $b \in \mathbb{R}^m$，考虑函数 $f(x) = \frac{1}{2}\|Ax - b\|^2$，则

$$\nabla f(x) = A^\top(Ax - b), \qquad \nabla^2 f(x) = A^\top A.$$

> **定理 1（Taylor's 展开定理）** `[P.24]`
>
> 若 $f : \mathbb{R}^n \to \mathbb{R}$ **连续可微**，有如下**一阶展开式**
>
> $$f(x + d) = f(x) + \nabla f(x)^\top d + o(\|d\|),$$
>
> 且存在 $t \in (0, 1)$ 使得
>
> $$f(x + d) = f(x) + \nabla f(x + td)^\top d.$$
>
> 进一步地，若 $f$ **二阶（次）连续可微**，有如下**二阶展开式**
>
> $$f(x + d) = f(x) + \nabla f(x)^\top d + \frac{1}{2} d^\top \nabla^2 f(x) d + o(\|d\|^2),$$
>
> 且存在 $\gamma \in (0, 1)$ 使得
>
> $$f(x + d) = f(x) + \nabla f(x)^\top d + \frac{1}{2} d^\top \nabla^2 f(x + \gamma d) d.$$

### 2.3 优化中的基本概念 `[P.25-34]`

#### 2.3.1 最优化问题的基本数学模型 `[P.25]`

$$\begin{aligned} \min \quad & f(x) \\ \text{s.t.} \quad & x \in \Omega \end{aligned}$$

- **决策变量** $x = (x_1, \cdots, x_n)^\top \in \mathbb{R}^n$（为方便，这里只考虑向量空间）
- **目标函数** $f : \Omega \to \mathbb{R}$
- **可行域（决策集）** $\Omega \subseteq \mathbb{R}^n$，$\Omega$ 中的所有点称为**可行点**

若 $\Omega = \mathbb{R}^n$，称为**无约束优化问题**。否则，称为**约束优化问题**。特别地，$\Omega$ 常用一些等式和不等式来定义，即

$$\Omega := \{x \in \mathbb{R}^n : h(x) = 0, \ c(x) \le 0\},$$

其中 $h(x) = (h_1(x), \cdots, h_m(x))^\top$ 和 $c(x) = (c_1(x), \cdots, c_s(x))^\top$。于是，称

- $h_i(x) = 0,\ i = 1, \cdots, m$ 为**等式约束**；
- $c_j(x) \le 0,\ j = 1, \cdots, s$ 为**不等式约束**。

#### 2.3.2 解的类型 `[P.26]`

- 可行域 $\Omega$ 中的点，或满足约束条件的点称为**可行点**；
- 对 $x^* \in \Omega$，若对任意的 $x \in \Omega$，都有 $f(x^*) \le f(x)$，则称 $x^*$ 是问题的**全局最优解**；对应的目标函数值，即 $f(x^*)$ 为**全局最优值**。记为 $x^* \in \arg\min_{x \in \Omega} f(x)$。
- 特别的，若 $x^*$ 还满足对任意的 $x \in \Omega \setminus x^*$，有 $f(x^*) < f(x)$，则称 $x^*$ 为**严格全局最优解**；
- 设 $x^* \in \Omega$，若存在 $x^*$ 点的邻域 $\mathcal{B}(x^*, \delta) = \{x : \|x - x^*\| \le \delta\}$ 使得对任意的 $x \in \Omega \cap \mathcal{B}(x^*, \delta)$，有 $f(x^*) \le f(x)$，则称 $x^*$ 为其**局部最优解**；
- 特别地，若 $x^* \in \Omega$ 还满足对任意的 $x \in \Omega \cap \mathcal{B}(x^*, \delta),\ x \neq \{x^*\}$，有 $f(x^*) < f(x)$，则称 $x^*$ 为**严格局部最优解**。
- **稳定点**、**KKT 点** $\dots$

> **原课件注**：`[P.26]` 中 $\Omega \setminus x^*$ 与 $x \neq \{x^*\}$ 的集合花括号写法略有不统一，规范写法分别为 $\Omega \setminus \{x^*\}$ 与 $x \neq x^*$。

#### 2.3.3 问题类型 `[P.27]`

实际中，最优化问题形形色色，对应的具体模型多种多样，可从不同角度对其分类，以更好地进行分析和求解。

- **约束优化** & 无约束优化
- **连续优化** & 离散优化：
  1. 若 $f, h, c$ 都是**线性**的，则称为**线性规划**
  2. 若 $f, h, c$ 中至少有一个是**非线性**的，则称为**非线性规划**
  3. 若 $f$ 是**二次**函数，$h, c$ 是**线性**函数，则称为**二次规划**
- **凸优化** & 非凸优化：
  - 凸优化：目标函数为**凸函数**，可行域为**凸集**
  - 非凸优化：目标函数或可行域至少有一个**非凸**
- **光滑优化** & 非光滑优化
- **确定优化** & 不确定优化（随机优化，鲁棒优化）$\dots$

#### 2.3.4 算法类型 `[P.28]`

求解方法类型：

- 解析法；
- 图解法；
- 遍历法；
- **迭代算法**：给定初始点 $x^0$，基于某种规则依次产生序列 $x^1, x^2, \cdots$。
- $\dots$

#### 2.3.5 迭代框架 `[P.29]`

以常见无约束优化算法为例：$\min_{x \in \mathbb{R}^n} f(x)$

- **步 1.** 取**初始点** $x^0 \in \mathbb{R}^n$ 及**其他有关参数**，令 $k = 0$。
- **步 2.** 验证**停机准则**。
- **步 3.** 求 $x^k$ 点处的**搜索方向** $d^k \in \mathbb{R}^n$。通常，我们要求 $d^k$ 是 $f$ 在点 $x^k$ 处的**下降方向**（使 $f$ 从点 $x^k$ 处沿着该方向在一定范围内函数值可以下降），满足 $(\nabla f(x^k))^\top d^k < 0$。
- **步 4.** 计算**迭代步长** $\alpha_k > 0$，通常要求 $f(x^k + \alpha_k d^k) < f(x^k)$。
- **步 5.** 产生**下一个迭代点**：令 $x^{k+1} := x^k + \alpha_k d^k$，$k := k + 1$，转步 2。

#### 2.3.6 算法性能评价 `[P.30]`

算法性能评价（优化角度）：**全局收敛、局部收敛、复杂度**

- 若 $\lim_{k \to \infty} \|x^k - x^*\| = 0$，则称 $\{x^k\}$ 收敛于 $x^*$。
- 若存在 $\{x^k\}$ 的一个**子序列**收敛于 $x^*$，则称 $x^*$ 是 $\{x^k\}$ 的一个**聚点**。
- **全局收敛性**：指从**任意的初始点**出发，算法产生的迭代序列 $\{x^k\}$ 都收敛于问题的一个最优点或稳定点[^2]。
- **局部收敛性**：指算法只有在**初始点与最优点比较靠近**时才能保证迭代序列 $\{x^k\}$ 收敛于问题的一个最优点或稳定点。
- **收敛速度**：描述当 $x_k \to x^*$ 时，误差 $\|x^k - x^*\|$ 趋于零的渐近速度，如线性、超线性收敛。
- **复杂度**：描述算法获得一个 $\epsilon$-近似解所需的**计算资源**，如迭代次数、Oracle 调用次数和基本运算次数。若某个误差度量 $\mathcal{E}(x^k)$ 满足 $\mathcal{E}(x^k) \le \epsilon$，则复杂度刻画达到该精度所需的计算代价关于 $\epsilon$、问题维数等参数的依赖关系。

[^2]: 以光滑无约束优化 $\min f(x)$ 为例，稳定点即满足 $\nabla f(x) = 0$ 的点。`[P.30]`

> **原课件注**：`[P.30]` “收敛速度”一条中将 $x^k$ 误写为下标形式 $x_k$。

#### 2.3.7 渐近收敛速度 `[P.31-33]`

设算法产生的迭代序列 $\{x^k\}$ 收敛于 $x^*$（范数意义下）：`[P.31]`

- 若存在 $r \in (0, 1)$ 使得，对充分大的 $k$ 有

  $$\frac{\|x^{k+1} - x^*\|}{\|x^k - x^*\|} \le r,$$

  称 $\{x^k\}$ **$Q$-线性收敛于 $x^*$**。（这里的 “$Q$” 表示单词 “quotient”）

- 如果

  $$\lim_{k \to \infty} \frac{\|x^{k+1} - x^*\|}{\|x^k - x^*\|} = 0,$$

  称 $\{x^k\}$ **$Q$-超线性收敛于 $x^*$**。

- 若存在 $p > 1$ 和一个正数 $\gamma$ 使得，对充分大的 $k$ 有

  $$\frac{\|x^{k+1} - x^*\|}{\|x^k - x^*\|^p} \le \gamma,$$

  称 $\{x^k\}$ **$Q$-$p$ 阶收敛于 $x^*$**，有时简单地称 $\{x^k\}$ $p$-阶收敛于 $x^*$。其中最常见的是 $Q$-2 阶收敛或也称为 $Q$-2 次收敛。

**不同收敛速度的典型例子** `[P.32]`

设第 $k$ 次迭代的误差为

$$e_k := \|x^k - x^*\|.$$

| 收敛类型 | 误差序列 | 判定依据 |
| --- | --- | --- |
| 次线性收敛 | $e_k = \dfrac{1}{k+2}$ | $\dfrac{e_{k+1}}{e_k} \to 1$ |
| $Q$-线性收敛 | $e_k = 2^{-(k+1)}$ | $\dfrac{e_{k+1}}{e_k} = \dfrac{1}{2}$ |
| $Q$-超线性收敛 | $e_k = \dfrac{1}{(k+2)!}$ | $\dfrac{e_{k+1}}{e_k} = \dfrac{1}{k+3} \to 0$ |
| $Q$-二阶收敛 | $e_{k+1} = e_k^2,\quad e_0 = \dfrac{1}{2}$ | $\dfrac{e_{k+1}}{e_k^2} = 1$ |

> **直观理解** `[P.32]`
>
> - 线性收敛：每一步将误差缩小一个固定比例；
> - 超线性收敛：误差缩小的比例趋于零；
> - 二次收敛：下一步误差与当前误差的平方同阶。

**$R$-收敛（另一种弱化一些的收敛速度标准）** `[P.33]`

- 若存在一个 **$Q$-线性收敛于 $0$** 的非负序列 $\{\nu_k\}$，使得

  $$\|x^k - x^*\| \le \nu_k \quad \forall k,$$

  则称 $\{x^k\}$ 是 **$R$-线性收敛**于 $x^*$。（这里的 “$R$” 表示单词 “root”）

- 若存在一个 **$Q$-超线性收敛于 $0$** 的非负序列 $\{\nu_k\}$，使得

  $$\|x^k - x^*\| \le \nu_k \quad \forall k,$$

  则称 $\{x^k\}$ 是 **$R$-超线性收敛**于 $x^*$。

> **课后思考** `[P.33]`
>
> 满足 $R$-收敛性但不满足 $Q$-收敛的点列？

#### 2.3.8 其它算法评价标准 `[P.34]`

- 二次终止性；
- 稳定性；
- 调参复杂度；
- 存储消耗；
- 应用效果；
- $\dots$

---

## 三、凸集 `[P.35-52]`

### 3.1 凸集与凸组合 `[P.36]`

**定义 4（凸集 (convex set)）**

如果过集合 $C$ 中任意两点的**线段**都在 $C$ 内，则称 $C$ 为**凸集**，即：

$$
x_1, x_2 \in C \;\Rightarrow\; \theta_1 x_1 + \theta_2 x_2 \in C, \quad \forall\, \theta_1 + \theta_2 = 1,\; \theta_1, \theta_2 \ge 0.
$$

![包含边界的六边形是凸集](assets/Chapter01/p36_convex_hexagon.png)

*图：包含边界的六边形是凸集，其中任意两点之间的线段仍在该图形中 [P.36]*

- 一个**包含边界**的六边形是凸的，因为该图形中任意两点之间的线段仍在该图形中。
- **思考**：如果某个边去掉一部分呢？如果把边界全部去掉呢？

**定义 5（凸组合 (convex combination)）**

对于 $x_1, \dots, x_m \in \mathbb{R}^n$，$\theta_1, \dots, \theta_m \ge 0$ 满足 $\theta_1 + \dots + \theta_m = 1$，称

$$
\theta_1 x_1 + \theta_2 x_2 + \dots + \theta_m x_m
$$

为 $x_1, \dots, x_m \in \mathbb{R}^n$ 的一个**凸组合**。

---

### 3.2 仿射集与仿射组合 `[P.37]`

**定义 6（仿射集 (affine set)）**

如果过集合 $C$ 中任意两点的**直线**都在 $C$ 内，则称 $C$ 为**仿射集**，即：

$$
x_1, x_2 \in C \;\Rightarrow\; \theta_1 x_1 + \theta_2 x_2 \in C, \quad \forall\, \theta_1 + \theta_2 = 1.
$$

![通过 x1 和 x2 的直线与线段](assets/Chapter01/p37_affine_line.png)

*图：通过 $x_1$ 和 $x_2$ 的直线 $\theta x_1 + (1-\theta)x_2$（$\theta \in \mathbb{R}$），以及 $\theta \in [0, 1]$ 对应的线段 [P.37]*

- 通过 $x_1$ 和 $x_2$ 的**直线**：$\theta x_1 + (1 - \theta)x_2$，其中 $\theta \in \mathbb{R}$。
- 介于 $x_1$ 和 $x_2$ 之间的**线段**由深色所示，对应 $\theta \in [0, 1]$。
- **思考**：仿射集是凸集吗？反之呢？

**定义 7（仿射组合 (affine combination)）**

对于 $x_1, \dots, x_m \in \mathbb{R}^n$，$\theta_1, \dots, \theta_m \in \mathbb{R}$ 满足 $\theta_1 + \dots + \theta_m = 1$，称

$$
\theta_1 x_1 + \theta_2 x_2 + \dots + \theta_m x_m
$$

为 $x_1, \dots, x_m \in \mathbb{R}^n$ 的一个**仿射组合**。

---

### 3.3 凸锥与凸锥组合 `[P.38]`

**定义 8（凸锥 (convex cone)）**

对于集合 $C \subseteq \mathbb{R}^n$，若对任意的 $x \in C$，$\theta \ge 0$，都有 $\theta x \in C$，则称 $C$ 为**锥**。若 $C$ 为**凸集**，则称 $C$ 为**凸锥**，即：

$$
x_1, x_2 \in C \;\Rightarrow\; \theta_1 x_1 + \theta_2 x_2 \in C, \quad \forall\, \theta_1, \theta_2 \ge 0.
$$

若 $C$ 为**闭凸集**，则称 $C$ 为**闭凸锥**。（注：锥包含 $0$ 点）

![凸锥扇形示意图](assets/Chapter01/p38_convex_cone.png)

*图：由 $x_1, x_2$ 张成的凸锥扇形，顶点（$\theta_1 = \theta_2 = 0$）在原点 $0$，边界穿过 $x_1$ 和 $x_2$ [P.38]*

- 扇形显示了所有具有形式 $\theta_1 x_1 + \theta_2 x_2$ 的点，其中 $\theta_1, \theta_2 \ge 0$。扇形的顶点（$\theta_1 = \theta_2 = 0$）在 $0$；其边界（对应于 $\theta_1 = 0$ 或 $\theta_2 = 0$）穿过点 $x_1$ 和 $x_2$。

**定义 9（凸锥组合 (conic combination)）**

对于 $x_1, \dots, x_m \in \mathbb{R}^n$，$\theta_1, \dots, \theta_m \ge 0$，称

$$
\theta_1 x_1 + \theta_2 x_2 + \dots + \theta_m x_m
$$

为 $x_1, \dots, x_m \in \mathbb{R}^n$ 的一个**凸锥组合**。

---

### 3.4 凸包、仿射包、锥包 `[P.39]`

- **凸包 (convex hull)**：集合 $C$ 中**任意元素**的**凸组合**构成的集合称作 $C$ 的**凸包**，记作 $\operatorname{conv} C$。

![凸包示意图](assets/Chapter01/p39_convex_hull.png)

*图：左侧为 15 个散点的凸包；右侧为非凸集合 $C$ 的凸包 [P.39]*

- **仿射包 (affine hull)**：集合 $C$ 中**任意元素**的**仿射组合**构成的集合称作 $C$ 的**仿射包**，记作 $\operatorname{aff} C$。
- **凸锥包 (conic hull)**：集合 $C$ 中**任意元素**的**凸锥组合**构成的集合称作 $C$ 的**凸锥包**，记作 $\operatorname{cone} C$。

![凸锥包示意图](assets/Chapter01/p39_conic_hull.png)

*图：左侧为 15 个散点的凸锥包；右侧为非凸集合 $C$ 的凸锥包 [P.39]*

---

### 3.5 三种组合、集合与包总结 `[P.40-41]`

给定 $m$ 个点 $x_1, x_2, \dots, x_m \in \mathbb{R}^n$，三种组合均为相同的加权组合形式 $\sum_{i=1}^{m} \theta_i x_i$，区别在于对权重 $\theta_i$ 的要求：

| 类型 | 组合定义（权重要求） | 对应集合判定（$\forall\, x_1, x_2 \in C$） | 对应“包”的定义 |
| --- | --- | --- | --- |
| **凸** | $\left\{\sum_{i=1}^{m} \theta_i x_i \;\middle|\; \forall\, \theta_i \in [0, 1],\; \sum_{i=1}^{m} \theta_i = 1\right\}$ | **凸集**：$\theta_1 x_1 + \theta_2 x_2 \in C,\; \forall\, \theta_1 + \theta_2 = 1,\; \theta_1, \theta_2 \ge 0$ | **凸包**：集合 $C$ 中任意元素的凸组合构成的集合 |
| **仿射** | $\left\{\sum_{i=1}^{m} \theta_i x_i \;\middle|\; \forall\, \theta_i \in \mathbb{R},\; \sum_{i=1}^{m} \theta_i = 1\right\}$ | **仿射集**：$\theta_1 x_1 + \theta_2 x_2 \in C,\; \forall\, \theta_1 + \theta_2 = 1,\; \theta_1, \theta_2 \in \mathbb{R}$ | **仿射包**：集合 $C$ 中任意元素的仿射组合构成的集合 |
| **凸锥** | $\left\{\sum_{i=1}^{m} \theta_i x_i \;\middle|\; \forall\, \theta_i \ge 0\right\}$ | **凸锥**：$\theta_1 x_1 + \theta_2 x_2 \in C,\; \forall\, \theta_1, \theta_2 \ge 0$ | **凸锥包**：集合 $C$ 中任意元素的凸锥组合构成的集合 |

---

### 3.6 凸集的常见例子 `[P.42-48]`

#### 3.6.1 常见基本例子 `[P.42]`

- 空集 $\emptyset$；
- 一个点 $C = \{x\}$；
- $\mathbb{R}^n$ 空间及其任意子空间；
- 任意直线、任意射线、任意线段；
- 任意凸包[^1]、仿射包、凸锥包；
- 线性方程组的解集 $\{x \in \mathbb{R}^n \mid Ax = b,\; A \in \mathbb{R}^{m \times n},\; b \in \mathbb{R}^m\}$（该集合也是**仿射集**）；
- 线性等式和不等式约束的交集 $\{x \in \mathbb{R}^n \mid Ax \le b,\; Cx = d,\; A, C \in \mathbb{R}^{m \times n},\; b, d \in \mathbb{R}^m\}$。

[^1]: 集合 $C$ 的凸包是包含 $C$ 的**最小凸集**。

> **原课件注**：最后一个例子中 $A, C$ 的行数一般可以不同（如 $A \in \mathbb{R}^{m \times n}, b \in \mathbb{R}^m$，$C \in \mathbb{R}^{p \times n}, d \in \mathbb{R}^p$），原课件此处统一记为 $m$。

#### 3.6.2 超平面与半空间 `[P.43-44]`

**超平面 `[P.43]`**

- $\mathbb{R}^n$ 空间中的**超平面**是具有下列形式的集合：

$$
\{x \in \mathbb{R}^n \mid a^\top x = b\},
$$

其中 $a \in \mathbb{R}^n$，$a \neq 0$ 且 $b \in \mathbb{R}$。

- 另一种理解：以 $a$ 为法向量，过点 $x_0$ 的 $n - 1$ 维的“面”：

$$
\{x \in \mathbb{R}^n \mid a^\top (x - x_0) = 0\},
$$

其中 $x_0$ 是超平面上的任意一点（即任意满足 $a^\top x_0 = b$ 的点）。

![超平面及其法向量示意图](assets/Chapter01/p43_hyperplane.png)

*图：超平面 $a^\top x = b$、法向量 $a$ 与平面上两点 $x_0, x$ 的几何关系 [P.43]*

- 几何上，超平面 $\{x \in \mathbb{R}^n \mid a^\top x = b\}$ 可以解释为与给定向量 $a$ 的内积为常数的点的集合，是**凸集**，也是**仿射集**；过原点（$b = 0$）时为**凸锥**。

**半空间 `[P.44]`**

- 一个超平面将 $\mathbb{R}^n$ 空间划分为**两个半空间**。（闭的）**半空间**是具有下列形式的集合：

$$
\{x \in \mathbb{R}^n \mid a^\top x \le b\},
$$

其中 $a \in \mathbb{R}^n$，$a \neq 0$ 且 $b \in \mathbb{R}$。

- 半空间是**凸集**，但不是**仿射集**，过原点（$b = 0$）时为**凸锥**。

![超平面划分的两个半空间示意图](assets/Chapter01/p44_halfspaces.png)

*图：$\mathbb{R}^2$ 上由 $a^\top x = b$ 定义的超平面决定了两个半空间 $a^\top x \ge b$ 和 $a^\top x \le b$ [P.44]*

#### 3.6.3 范数球 `[P.45-46]`

- $\mathbb{R}^n$ 空间中的**范数球 (norm ball)** 的数学形式：

$$
\{x \in \mathbb{R}^n \mid \|x - x_c\|_p \le r\},
$$

其中 $r$ 为半径，$x_c$ 为球心，$\|\cdot\|_p$ 是任意 $\ell_p$-范数（$p \ge 1$）。

- 常见的范数球由 $\ell_2$-范数（也叫作 Euclidean 范数）定义：

$$
B(x_c, r) = \{x \in \mathbb{R}^n \mid \|x - x_c\|_2 \le r\}.
$$

![不同 p 值下的 lp 范数球](assets/Chapter01/p45_lp_norm_balls.png)

*图：左 1：$p = \frac{1}{2} < 1$，$\|\cdot\|_p$ 不是范数（非凸）；左 2：$\ell_1$-范数球；右 2：$\ell_2$-范数球；右 1：$\ell_\infty$-范数球 [P.45]*

**命题 3（范数球是凸集）`[P.46]`**

$\ell_p$-范数球（$p \ge 1$）是**凸集**，且当 $r \neq 0$ 时**不可能**为仿射集和凸锥。

**证明**：（以 $\ell_2$-范数球为例）

$$
\forall\, x_1, x_2 \in B(x_c, r) \;\Rightarrow\; \|x_1 - x_c\|_2 \le r,\; \|x_2 - x_c\|_2 \le r,
$$

$\forall\, \theta \in [0, 1]$，需要证明 $\|\theta x_1 + (1 - \theta)x_2 - x_c\|_2 \le r$。为此，我们有：

$$
\begin{aligned}
&\;\|\theta x_1 + (1 - \theta)x_2 - x_c\|_2 \\
=&\;\|\theta (x_1 - x_c) + (1 - \theta)(x_2 - x_c)\|_2 \\
\le&\;\|\theta (x_1 - x_c)\|_2 + \|(1 - \theta)(x_2 - x_c)\|_2 \quad \text{（范数的三角不等式）} \\
=&\;\theta \|x_1 - x_c\|_2 + (1 - \theta)\|x_2 - x_c\|_2 \quad \text{（范数的齐次性）} \\
\le&\;\theta r + (1 - \theta)r \\
=&\;r \quad \text{（得证）}
\end{aligned}
$$

#### 3.6.4 欧氏空间内的椭球 `[P.47]`

- 欧氏空间 $\mathbb{R}^n$ 中的某个**对称正定矩阵** $P$ 可以定义椭球如下：

$$
\mathcal{E} = \left\{x \in \mathbb{R}^n \mid (x - x_c)^\top P (x - x_c) \le 1\right\},
$$

其中 $P$ 是对称正定矩阵，向量 $x_c \in \mathbb{R}^n$ 为椭球的中心。

- 矩阵 $P$ 决定了椭球从 $x_c$ 向各个方向扩展的幅度。$\mathcal{E}$ 的半轴长度为 $1/\sqrt{\lambda_i}$，其中 $\lambda_i$ 是 $P$ 的特征值。当 $P = r^2 I$ 时，$\mathcal{E}$ 即为球。
- **椭球也是凸集**。

> **原课件注**：当 $P = r^2 I$ 时，由 $r^2 \|x - x_c\|_2^2 \le 1$ 得到的是半径为 $1/r$ 的球；若要表示半径为 $r$ 的球，应取 $P = r^{-2} I$（此时半轴长度 $1/\sqrt{r^{-2}} = r$）。

![二维空间中的椭球示意图](assets/Chapter01/p47_ellipsoid.png)

*图：阴影所示为 $\mathbb{R}^2$ 中的一个椭球，中心 $x_c$ 由黑点显示，两个半轴由线段显示 [P.47]*

#### 3.6.5 多面体与单纯形 `[P.48]`

- $\mathbb{R}^n$ 空间中的**多面体**定义为**有限个线性不等式**解集的**交集**：

$$
\mathcal{P} = \left\{x \in \mathbb{R}^n : a_i^\top x \le b_i,\; i = 1, \dots, m\right\}.
$$

多面体也可解释为**有限个半空间**的交集。易分析，**多面体是凸的**。

![由五个半空间交集构成的多面体](assets/Chapter01/p48_polyhedron.png)

*图：由有限个半空间（法向量 $a_1, \dots, a_5$）交集构成的多面体 $\mathcal{P}$ [P.48]*

- 超平面、直线、射线、线段和半空间等都是多面体；
- 一类重要的多面体是**单纯形**：设 $k + 1$ 个点 $v_0, v_1, \dots, v_k \in \mathbb{R}^n$ **仿射独立**，即 $v_1 - v_0, \dots, v_k - v_0$ **线性独立**，那么这些点定义一个单纯形如下：

$$
C = \operatorname{conv}\{v_0, \dots, v_k\} = \left\{\theta_0 v_0 + \dots + \theta_k v_k \;\middle|\; \sum_{i=0}^{k} \theta_i = 1,\; \theta \ge 0\right\}.
$$

![0-单纯形到 3-单纯形示意图](assets/Chapter01/p48_simplices.png)

*图：0-simplex（点）、1-simplex（线段）、2-simplex（三角形）、3-simplex（四面体）[P.48]*

---

### 3.7 更抽象的凸集 `[P.49]`

**命题 4（对称矩阵集合是凸锥）**

**证明**：令 $\mathcal{S}^n = \{A \in \mathbb{R}^{n \times n} \mid A = A^\top\}$，则

$$
\forall\, A_1, A_2 \in \mathcal{S}^n,\; \forall\, \theta_1, \theta_2 \ge 0 \;\Rightarrow\; \theta_1 A_1 + \theta_2 A_2 \in \mathcal{S}^n.
$$

**命题 5（对称半正定矩阵集合是凸锥）**

**证明**：令 $\mathcal{S}_+^n = \{A \in \mathbb{R}^{n \times n} \mid A = A^\top,\; A \succeq 0\}$，则 $\forall\, A_1, A_2 \in \mathcal{S}_+^n$，$\forall\, \theta_1, \theta_2 \ge 0$，有：

$$
\begin{aligned}
\forall\, x \in \mathbb{R}^n, \quad & x^\top (\theta_1 A_1 + \theta_2 A_2) x = \theta_1 x^\top A_1 x + \theta_2 x^\top A_2 x \ge 0. \\
\Rightarrow \quad & \theta_1 A_1 + \theta_2 A_2 \in \mathcal{S}_+^n.
\end{aligned}
$$

**命题 6（对称正定矩阵集合是凸集（但不是凸锥））**

**证明**：令 $\mathcal{S}_{++}^n = \{A \in \mathbb{R}^{n \times n} \mid A = A^\top,\; A \succ 0\}$，

- **反例**：$n = 1$ 时，$\mathcal{S}_{++}^1 = \{x \in \mathbb{R} \mid x > 0\}$ 不过原点，因此 $\mathcal{S}_{++}^1$ 不是凸锥；
- $\forall\, A_1, A_2 \in \mathcal{S}_{++}^n$，$\forall\, \theta_1, \theta_2 \ge 0$，$\forall\, \theta_1 + \theta_2 = 1$，有：

$$
\begin{aligned}
\forall\, x \in \mathbb{R}^n, \quad & x^\top (\theta_1 A_1 + \theta_2 A_2) x = \theta_1 x^\top A_1 x + \theta_2 x^\top A_2 x > 0. \\
\Rightarrow \quad & \theta_1 A_1 + \theta_2 A_2 \in \mathcal{S}_{++}^n.
\end{aligned}
$$

> **原课件注**：命题 6 证明正定性时应限定 $\forall\, x \in \mathbb{R}^n \setminus \{0\}$（当 $x = 0$ 时二次型恒为 $0$，不满足严格大于 $0$）；另外，对一般 $n \ge 1$，由于零矩阵 $0 \notin \mathcal{S}_{++}^n$，故 $\mathcal{S}_{++}^n$ 都不是凸锥。

---

### 3.8 凸集的保凸运算 `[P.50-52]`

**交集与仿射变换 `[P.50]`**

- **交集**：若 $A, B$ 为凸集，则 $A \cap B$ 也为凸集。若 $A_i,\; i = 1, 2, \dots$ 为凸集，则 $\bigcap_{i=1}^{\infty} A_i$ 为凸集。
  - **应用例子**：多面体
  - **思考**：并集是否保持凸性？

![两个凸集的交集示意图](assets/Chapter01/p50_convex_intersection.png)

*图：两个凸集 $A$ 与 $B$ 的交集 $A \cap B$ 仍为凸集 [P.50]*

- **仿射变换**：若 $f(x) = Ax + b$，其中 $A \in \mathbb{R}^{m \times n}$，$b \in \mathbb{R}^m$，称 $f : \mathbb{R}^n \to \mathbb{R}^m$ 是仿射的。
  - 若 $S \subseteq \mathbb{R}^n$ 是凸集，$f : \mathbb{R}^n \to \mathbb{R}^m$ 是仿射的，则 $S$ 在 $f$ 下的**映射** $f(S) = \{f(x) \mid x \in S\}$ 也是**凸集**；
  - 若 $C \subseteq \mathbb{R}^m$ 是凸集，$g : \mathbb{R}^n \to \mathbb{R}^m$ 是仿射的，则 $C$ 在 $g$ 下的**逆映射** $g^{-1}(C) = \{x \mid g(x) \in C\}$ 也是**凸集**。

> **原课件注**：凸性实际上在**任意**（甚至不可数无穷个）凸集的交集下都保持不变，不仅限于有限或可数无穷个。

**缩放、位移、和与直积 `[P.51]`**

- 对凸集 $S$ 的**缩放**与**位移**保持凸性：

$$
\begin{aligned}
\alpha S &= \{\alpha x \mid x \in S\} \\
a + S &= \{a + x \mid x \in S\}
\end{aligned}
$$

- 两个凸集 $S_1, S_2$ 的**和**与**直积**保持凸性：

$$
\begin{aligned}
S_1 + S_2 &= \{x + y \mid x \in S_1,\; y \in S_2\} \\
S_1 \times S_2 &= \{(x, y) \mid x \in S_1,\; y \in S_2\}
\end{aligned}
$$

**例：用保凸运算证明椭球是凸集 `[P.52]`**

**椭球**可由**单位球**通过仿射映射得到，因此是凸的。回顾：给定 $x_c \in \mathbb{R}^n$ 和 $P \in \mathcal{S}_{++}^n$，可定义椭球如下：

$$
\mathcal{E}(x_c, P) = \left\{x \in \mathbb{R}^n \mid (x - x_c)^\top P (x - x_c) \le 1\right\}.
$$

**分析**：考虑将单位球 $\{u \in \mathbb{R}^n \mid \|u\|_2 \le 1\}$ 通过仿射映射 $f(u) = P^{-\frac{1}{2}} u + x_c$ 映射为集合 $\{f(u) \mid \|u\|_2 \le 1\}$，其中 $P^{-\frac{1}{2}}$ 表示 $P^{\frac{1}{2}}$ 的**逆矩阵**，$P^{\frac{1}{2}}$ 表示某一个**正定矩阵**满足 $P^{\frac{1}{2}} \cdot P^{\frac{1}{2}} = P$。具体如下：

$$
\begin{aligned}
&\;\{f(u) \mid \|u\|_2 \le 1\} \\
=&\;\left\{P^{-\frac{1}{2}} u + x_c \;\middle|\; \|u\|_2 \le 1\right\} \quad \text{令 } x := P^{-\frac{1}{2}} u + x_c \;\Leftrightarrow\; u = P^{\frac{1}{2}}(x - x_c) \\
=&\;\left\{x \;\middle|\; \left\|P^{\frac{1}{2}}(x - x_c)\right\|_2 \le 1\right\} \;\Leftrightarrow\; \left\{x \;\middle|\; \left\|P^{\frac{1}{2}}(x - x_c)\right\|_2^2 \le 1\right\} \\
=&\;\left\{x \;\middle|\; (x - x_c)^\top \underbrace{P^{\frac{1}{2}} \cdot P^{\frac{1}{2}}}_{P} (x - x_c) \le 1\right\}
\end{aligned}
$$

> **原课件注**：最后一步利用了对称正定平方根矩阵 $P^{\frac{1}{2}}$ 的对称性，即 $(P^{\frac{1}{2}})^\top = P^{\frac{1}{2}}$，从而 $\left\|P^{\frac{1}{2}}(x - x_c)\right\|_2^2 = (x - x_c)^\top (P^{\frac{1}{2}})^\top P^{\frac{1}{2}}(x - x_c) = (x - x_c)^\top P(x - x_c)$。

---

## 四、凸函数 `[P.53-87]`

### 4.1 凸函数的定义 `[P.54-56]`

> **定义 10（凸函数 (convex function) 的基本定义）** `[P.54]`
> 对于函数 $f : \mathbb{R}^n \to \mathbb{R}$，如果 $\operatorname{dom} f$ 是凸集，且对于 $\forall x, y \in \operatorname{dom} f$ 和 $\forall \theta \in [0, 1]$，有
>
> $$f(\theta x + (1-\theta)y) \le \theta f(x) + (1-\theta)f(y),$$
>
> 则称 $f$ 是**凸函数**。

- 凸集与凸函数的定义中均有**凸组合**的概念。
- 任意两点**凸组合的函数值**小于等于**函数值的凸组合**。

![凸函数定义示意图：两点凸组合的函数值小于等于函数值的凸组合](assets/Chapter01/p54_convex_chord.png)
*图：凸函数定义中的弦与函数图像关系示意图 [P.54]*

- **$\operatorname{dom} f$ 是凸集很重要！** 否则 $\theta x + (1-\theta)y$ 不一定在 $\operatorname{dom} f$ 内。

> **定义 11（凸函数的等价定义）** `[P.55]`
> 对于函数 $f : \mathbb{R}^n \to \mathbb{R}$，如果 $\operatorname{dom} f$ 是凸集，且对 $\forall x \in \operatorname{dom} f$ 和 $\forall v \in \mathbb{R}^n$，（一元）函数 $g(t) := f(x + tv)$ 关于 $t$ 是凸的，其中
>
> $$\operatorname{dom} g = \{t \in \mathbb{R} \mid x + tv \in \operatorname{dom} f\},$$
>
> 则称函数 $f$ 是凸函数。

> **定义 12（严格凸函数）** `[P.55]`
> 对于函数 $f : \mathbb{R}^n \to \mathbb{R}$，如果 $\operatorname{dom} f$ 是凸集，且对 $\forall x \neq y \in \operatorname{dom} f$ 和 $\forall \theta \in (0, 1)$，有
>
> $$f(\theta x + (1-\theta)y) < \theta f(x) + (1-\theta)f(y),$$
>
> 则称函数 $f$ 是**严格凸函数**。

> **定义 13（强凸函数）** `[P.56]`
> 对于函数 $f : \mathbb{R}^n \to \mathbb{R}$，如果 $\operatorname{dom} f$ 是凸集，且对于 $\forall x, y \in \operatorname{dom} f$ 和 $\forall \theta \in [0, 1]$，有
>
> $$f(\theta x + (1-\theta)y) \leqslant \theta f(x) + (1-\theta)f(y) - \frac{\theta(1-\theta)\mu}{2}\|x - y\|^2,$$
>
> 则称函数 $f$ 是 **$\mu$-强凸函数**。

> **定义 14（强凸函数的等价定义）** `[P.56]`
> 对于函数 $f : \mathbb{R}^n \to \mathbb{R}$，其 $\operatorname{dom} f$ 是凸集。若存在 $\mu > 0$ 使得
>
> $$g(x) := f(x) - \frac{\mu}{2}\|x\|^2,$$
>
> 是凸函数，则称函数 $f$ 是 **$\mu$-强凸函数**。

- **“凹”**：若 $-f$ 为（严格、强）凸函数，则 $f$ 为（严格、强）凹函数。`[P.56]`

> **原课件注**：定义 13 中隐含要求 $\mu > 0$（见定义 14 中“若存在 $\mu > 0$”）。此外，定义 13 与定义 14 的范数默认取欧几里得范数 $\|\cdot\|_2$。

### 4.2 函数的扩展 `[P.57-58]`

对于一个**实值函数** $f : \mathbb{R}^n \to \mathbb{R}$，我们可以将 $f$ 扩展为一个**广义实值函数** $\tilde{f} : \mathbb{R}^n \to \mathbb{R} \cup \{+\infty\}$，定义如下：`[P.57]`

$$\tilde{f}(x) := \begin{cases} f(x), & x \in \operatorname{dom} f, \\ +\infty, & x \notin \operatorname{dom} f. \end{cases}$$

于是，$\operatorname{dom} \tilde{f} = \mathbb{R}^n$。验证 $\tilde{f}$ 是否为凸，只需验证

$$\tilde{f}(\theta x + (1-\theta)y) \leqslant \theta \tilde{f}(x) + (1-\theta)\tilde{f}(y), \quad \forall x, y \in \mathbb{R}^n, \quad \forall \theta \in [0, 1].$$

同时，易分析

$$f \text{ 凸} \iff \tilde{f} \text{ 凸}.$$

**重要例子：示性函数 (indicator function)** `[P.58]`

对于一个集合 $C \subseteq \mathbb{R}^n$，定义集合 $C$ 的**示性函数** $\delta_C : \mathbb{R}^n \to \mathbb{R} \cup \{+\infty\}$ 如下：

$$\delta_C(x) = \begin{cases} 0, & x \in C, \\ +\infty, & x \notin C. \end{cases}$$

易分析

$$C \text{ 是凸集} \iff \delta_C \text{ 是凸函数}.$$

- **思考**：若定义
  $$\delta'_C(x) = \begin{cases} 0, & x \in C, \\ 1, & x \notin C, \end{cases}$$
  该函数是否为凸函数？
- **答**：**不是凸函数！**

> **原课件注**：补充说明——当 $C$ 为非空真凸集（$C \neq \emptyset, \mathbb{R}^n$）时，例如取 $C$ 为闭凸集、$x \in C$、$y \notin C$，当 $\theta \in (0,1)$ 足够小时（或靠近边界使 $\theta x + (1-\theta)y \notin C$），有 $\delta'_C(\theta x + (1-\theta)y) = 1 > \theta \cdot 0 + (1-\theta)\cdot 1 = 1-\theta$，违背凸性。（若 $C$ 为空集或 $\mathbb{R}^n$，则 $\delta'_C$ 为常函数，退化为凸。）

### 4.3 凸函数的性质：一阶条件 `[P.59-61]`

> **定理 2（凸函数的一阶条件，一阶连续可微情况下的等价定义）** `[P.59]`
> 若 $f : \mathbb{R}^n \to \mathbb{R}$ 在 $\operatorname{dom} f$ 上是**一阶连续可微的**，则 $f(x)$ 是凸函数 $\iff$
>
> $$f(y) \ge f(x) + \nabla f(x)^\top (y - x), \quad \forall x, y \in \operatorname{dom} f.$$
>
> 上面不等式称作凸函数的**一阶条件**。

![凸函数一阶条件几何示意图：切线位于函数图像下方](assets/Chapter01/p59_first_order_condition.png)
*图：一阶条件几何意义——点 $(x, f(x))$ 处的一阶近似（切线/支撑超平面）$f(x) + \nabla f(x)^T(y-x)$ 位于函数图像下方 [P.59]*

- 一阶条件是凸函数的重要性质，也是凸优化中的重要分析工具。
- **注**：为方便，以后不作其他说明的情况下，定理默认**假设 $\operatorname{dom} f$ 是凸集**！

> **推论 1（一阶连续可微凸函数的极小值点）** `[P.60]`
> 若 $f : \mathbb{R}^n \to \mathbb{R}$ 在 $\operatorname{dom} f$ 上是**一阶连续可微的凸函数**，且 $\exists x^* \in \operatorname{dom} f$ 满足 $\nabla f(x^*) = 0$，则
>
> $$f(y) \ge f(x^*) + \underbrace{\nabla f(x^*)^\top}_{=0}(y - x^*) = f(x^*), \quad \forall y \in \operatorname{dom} f,$$
>
> 即 $x^*$ 是 $\min_x \{f(x)\}$ 的一个解。若 $\operatorname{dom} f = \mathbb{R}^n$，则反之亦然，此时有
>
> $$\underbrace{\nabla f(x^*) = 0}_{\text{无约束光滑凸问题的最优性条件}} \iff x^* \in \arg\min_{x \in \mathbb{R}^n} f(x).$$

> **推论 2（梯度单调性）** `[P.60]`
> 在 $\operatorname{dom} f$ 上连续可微凸函数的梯度映射 $\nabla f : \mathbb{R}^n \to \mathbb{R}^n$ 是**单调的**，即满足
>
> $$(\nabla f(y) - \nabla f(x))^\top (y - x) \ge 0, \quad \forall x, y \in \operatorname{dom} f.$$

> **定理 3（严格凸、凹函数、强凸函数的等价定义）** `[P.61]`
> - $f(x)$ 是**严格凸函数** $\iff$
>   $$f(y) > f(x) + \nabla f(x)^\top (y - x), \quad \forall x \neq y \in \operatorname{dom} f.$$
> - $f(x)$ 是**凹函数** $\iff$
>   $$f(y) \le f(x) + \nabla f(x)^\top (y - x), \quad \forall x, y \in \operatorname{dom} f.$$
> - $f(x)$ 是**强凸函数** $\iff$
>   $$f(y) \ge f(x) + \nabla f(x)^\top (y - x) + \frac{\mu}{2}\|y - x\|_2^2, \quad \forall x, y \in \operatorname{dom} f.$$

> **原课件注**：定理 3 的第三条中隐含“$\exists \mu > 0$”（即 $\mu$-强凸函数的等价定义）。

### 4.4 凸函数的性质：二阶条件 `[P.62-64]`

> **定理 4（凸函数的二阶条件）** `[P.62]`
> 若 $f : \mathbb{R}^n \to \mathbb{R}$ 在 $\operatorname{dom} f$ 上是**二阶连续可微的**，则
>
> $$f(x) \text{ 是凸函数} \iff \nabla^2 f(x) \succeq 0, \quad \forall x \in \operatorname{dom} f.$$
>
> 不等式 $\nabla^2 f(x) \succeq 0$（即 Hessian 矩阵半正定）称作凸函数的**二阶条件**。

> **定理 5（二阶条件的相关推论）** `[P.62]`
> - $f(x)$ 是**严格凸函数** $\Longleftarrow \nabla^2 f(x) \succ 0, \quad \forall x \in \operatorname{dom} f$
> - $f(x)$ 是**凹函数** $\iff \nabla^2 f(x) \preceq 0, \quad \forall x \in \operatorname{dom} f$
> - $f(x)$ 是**强凸函数** $\iff \exists \mu > 0,\ \nabla^2 f(x) \succeq \mu I, \quad \forall x \in \operatorname{dom} f$

- **注**：严格凸函数**不一定**保证 $\nabla^2 f(x) \succ 0,\ \forall x \in \operatorname{dom} f$。例如：$f(x) = x^4$。

**例（二次函数的凸性）** `[P.63-64]`

考虑**二次函数**

$$f(x) = \frac{1}{2} x^\top Q x + q^\top x + r$$

的凸性，其中 $Q \in S^n$ 是对称矩阵，以及 $q \in \mathbb{R}^n, r \in \mathbb{R}$。容易计算可知

$$\nabla f(x) = Qx + q, \qquad \nabla^2 f(x) = Q.$$

由**二阶条件**可以得出以下结论：

- 二次函数 $f(x)$ 是**凸函数** $\iff Q \succeq 0$
- 二次函数 $f(x)$ 是**严格凸函数** $\iff Q \succ 0$
- 二次函数 $f(x)$ 是**凹函数** $\iff Q \preceq 0$
- 二次函数 $f(x)$ 是**强凸函数** $\iff \exists \mu > 0,\ Q \succeq \mu I$

### 4.5 凸函数的性质：总结 `[P.65]`

> **命题 7（连续可微凸函数的等价叙述）** `[P.65]`
> 若 $f : \mathbb{R}^n \to \mathbb{R}$ 在 $\operatorname{dom} f$ 上**连续可微**，则下述条件等价：
> - $f$ 是**凸函数**（基本定义）
> - （**一阶条件**）$f(y) \ge f(x) + \nabla f(x)^\top (y - x), \quad \forall x, y \in \operatorname{dom} f$
> - （**梯度单调**）$(\nabla f(y) - \nabla f(x))^\top (y - x) \geqslant 0, \quad \forall x, y \in \operatorname{dom} f$
>
> 进一步，若 $f$ 在 $\operatorname{dom} f$ 上**二阶连续可微**，则 $f$ 为凸函数等价于
> - （**二阶条件**）$\nabla^2 f(x) \succeq 0, \quad \forall x \in \operatorname{dom} f$

### 4.6 重要的凸函数 `[P.66-70]`

1. **仿射（线性）函数** `[P.66]`：$f(x) = Ax + b$ 既是**凸函数**，也是**凹函数**；
2. **二次函数** `[P.66]`：$f(x) = \frac{1}{2} x^\top Q x + q^\top x + r$，当 $\nabla^2 f(x) = Q \succeq 0$ 时为凸；
3. **指数函数** `[P.66]`：$f(x) = \exp(\alpha x),\ x \in \mathbb{R}$。由 $f''(x) = \alpha^2 \exp(\alpha x) \ge 0$ 可知为凸；
4. **幂函数** `[P.66]`：$f(x) = x^\alpha,\ x \in \mathbb{R}_{++}$。

   $$f'(x) = \alpha x^{\alpha - 1},$$

   $$f''(x) = \alpha(\alpha - 1) x^{\alpha - 2} = \begin{cases} \ge 0, & \alpha \ge 1 \text{ or } \alpha \le 0, \\ \le 0, & 0 \le \alpha \le 1. \end{cases}$$

   > **原课件注**：原课件在 $f''(x) = \alpha(\alpha-1)x^{\alpha-2}$ 后直接以 `=` 连接分段符号条件，意指当 $\alpha \ge 1$ 或 $\alpha \le 0$ 时 $f''(x) \ge 0$（凸函数），当 $0 \le \alpha \le 1$ 时 $f''(x) \le 0$（凹函数）。

   **思考**：将限制 $x \in \mathbb{R}_{++}$ 减弱 `[P.66-67]`：
   - **$f(x) = \frac{1}{x^2},\ x \neq 0$ 是不是凸函数？**
     **不是**。因为它的定义域 $x \in \mathbb{R}\setminus\{0\}$ 不是凸集。
   - **绝对值的幂函数 $f(x) = |x|^p$ 是不是凸函数？在何时是凸函数？**
     容易计算：

     $$f'(x) = \begin{cases} p x^{p-1}, & x > 0, \\ -p (-x)^{p-1}, & x < 0, \end{cases} \qquad f''(x) = \begin{cases} p(p-1) x^{p-2}, & x > 0, \\ p(p-1) (-x)^{p-2}, & x < 0, \end{cases}$$

     - $p \ge 2$ 时，$f$ 二阶连续可微，由**二阶条件**可知为凸；
     - $p \in [1, 2)$ 时，$f$ 不是二阶连续可微，不能直接利用**二阶条件**判定，但可以利用**一阶条件**分情况讨论；
     - $p < 1$ 时，情况复杂，非凸非凹；

     ![绝对值幂函数 f(x) = |x|^p 在不同 p 值下的图像](assets/Chapter01/p67_abs_power_func.png)
     *图：不同参数 $p$ 下的 $|x|^p$ 函数图像对比 [P.67]*

     > **原课件注**：原课件 P.67 右下角配图存在渲染截断/排版瑕疵（横轴最左端 `-2` 缺失负号显示为 `2`，$p=1$ 与 $p=2$ 等曲线在右侧及上方被截断，$p=-1$ 的曲线未画出仅保留标签）。此外，$p=1$ 时 $f(x)=|x|$ 在 $x=0$ 处不可微（需直接由定义或范数性质判定为凸），$p \in (1,2)$ 时才是一阶连续可微；$p < 1$ 时严格区分：对 $p \in (0,1)$ 在 $\mathbb{R}$ 上非凸非凹，$p=0$ 若约定 $0^0=1$ 则为常函数（既凸又凹），$p<0$ 在 $\mathbb{R}\setminus\{0\}$ 上因定义域非凸故非凸。

5. **负对数（log barrier）函数** `[P.68]`：$f(x) = -\log(x),\ \operatorname{dom} f = \mathbb{R}_{++}$：

   $$\begin{aligned} f'(x) &= -\frac{1}{x}, \\ f''(x) &= \frac{1}{x^2} > 0, \end{aligned} \quad \Longrightarrow \quad \text{凸}.$$

6. **熵（entropy）函数** `[P.68]`：$f(x) = x\log(x),\ \operatorname{dom} f = \mathbb{R}_+$，特别注意 $\operatorname{dom} f' = \mathbb{R}_{++}$ 以及 $\operatorname{dom} f'' = \mathbb{R}_{++}$：

   $$\begin{aligned} f'(x) &= \log x + 1, \\ f''(x) &= \frac{1}{x} > 0, \end{aligned} \quad \Longrightarrow \quad \text{凸}.$$

   > **原课件注**：原课件此处英文拼写误作 `entroy`，正确拼写为 `entropy`。另外在边界 $x=0$ 处约定 $0\log 0 = \lim_{x\to 0^+} x\log x = 0$。

7. **范数** `[P.69]`：$\mathbb{R}^n$ 空间中的所有**范数**均为凸。

   > **回顾范数的性质**
   > 若 $p(x)$ 是 $\mathbb{R}^n$ 空间内的范数，则有
   > - $p(ax) = |a|\, p(x)$，　（**正齐次性**）
   > - $p(x + y) \le p(x) + p(y)$，　（**三角不等式**）
   > - $p(x) \ge 0,\ \forall x \in \mathbb{R}^n$，且 $p(x) = 0 \iff x = 0$。　（**正定性**）

   **证明**：根据范数的性质，对于 $\forall x, y \in \mathbb{R}^n,\ \forall \theta \in [0, 1]$，有

   $$p(\theta x + (1-\theta)y) \underbrace{\leqslant p(\theta x) + p((1-\theta)y)}_{\text{三角不等式}} \underbrace{= \theta p(x) + (1-\theta) p(y)}_{\text{正齐次性}}.$$

   - **思考**：$\ell_0$-范数 $\|x\|_0$ 是指 $x$ 中非零元素的个数，它是范数吗？是凸函数吗？
   - **答**：**不是范数，也不是凸函数！**

8. **最大值函数** `[P.70]`：$f(x) = \max\{x_1, \cdots, x_n\},\ \forall x = (x_1, \cdots, x_n)^\top \in \mathbb{R}^n$。

   **证明**：$\forall x, y \in \mathbb{R}^n,\ \forall \theta \in [0, 1]$，有

   $$\begin{aligned} f(\theta x + (1-\theta)y) &= \max_{i=1,\cdots,n} \{\theta x_i + (1-\theta) y_i\} \\ &\le \max_{i=1,\cdots,n} \{\theta x_i\} + \max_{i=1,\cdots,n} \{(1-\theta) y_i\} \\ &= \theta \max_{i=1,\cdots,n} \{x_i\} + (1-\theta) \max_{i=1,\cdots,n} \{y_i\} \\ &= \theta f(x) + (1-\theta) f(y). \end{aligned}$$

9. **log-sum-exp 函数** `[P.70]`：

   $$f(x) = \mu \log\left(e^{x_1/\mu} + e^{x_2/\mu} + \cdots + e^{x_n/\mu}\right), \quad \forall x = (x_1, \cdots, x_n)^\top \in \mathbb{R}^n,$$

   其中 $\mu > 0$ 为任意正数。该函数可以作为最大值函数 $\max_{i=1,\cdots,n}\{x_i\}$ 的**光滑近似**：

   $$\max\{x_1, \cdots, x_n\} \leqslant \mu \log\left(e^{x_1/\mu} + \cdots + e^{x_n/\mu}\right) \leqslant \max\{x_1, \cdots, x_n\} + \mu \log n.$$

### 4.7 log-sum-exp 的凸性 `[P.71-72]`

下面分析 log-sum-exp 的凸性。为方便讨论，以下设 $\mu = 1$。

计算可知 Hessian 矩阵 $\nabla^2 f(x)$ 的第 $i$ 行第 $j$ 列元素为

$$
\frac{\partial f}{\partial x_i} = \frac{e^{x_i}}{e^{x_1} + \cdots + e^{x_n}},
$$

$$
(i \neq j) \quad \frac{\partial^2 f}{\partial x_i \partial x_j} = \frac{-e^{x_i} e^{x_j}}{(e^{x_1} + \cdots + e^{x_n})^2},
$$

$$
(i = j) \quad \frac{\partial^2 f}{\partial x_i^2} = \frac{-e^{x_i} e^{x_i}}{(e^{x_1} + \cdots + e^{x_n})^2} + \frac{e^{x_i} (e^{x_1} + \cdots + e^{x_n})}{(e^{x_1} + \cdots + e^{x_n})^2},
$$

> **原课件注**：[P.71] 中 $i \neq j$ 行的分母原写作 $(e^{x_i} + \cdots + e^{x_n})^2$，系笔误，应为 $(e^{x_1} + \cdots + e^{x_n})^2$。

因此 Hessian 矩阵可写为

$$
\nabla^2 f(x) = \frac{1}{(e^{x_1} + \cdots + e^{x_n})^2} \left\{ \begin{bmatrix} e^{x_1}(e^{x_1} + \cdots + e^{x_n}) & & \\ & \ddots & \\ & & e^{x_n}(e^{x_1} + \cdots + e^{x_n}) \end{bmatrix} - \begin{bmatrix} e^{x_1} \\ \vdots \\ e^{x_n} \end{bmatrix} \begin{bmatrix} e^{x_1}, \cdots, e^{x_n} \end{bmatrix} \right\}.
$$

令 $z = [e^{x_1}, \cdots, e^{x_n}]^\top$，$\operatorname{Diag}(z) = \begin{bmatrix} z_1 & & \\ & \ddots & \\ & & z_n \end{bmatrix}$，$\mathbf{1}_n$ 为 $n$ 维全 $1$ 向量，则 $\nabla^2 f(x)$ 可以改写为：

$$
\nabla^2 f(x) = \frac{1}{(\mathbf{1}_n^\top z)^2} \underbrace{\left( (\mathbf{1}_n^\top z) \operatorname{Diag}(z) - z z^\top \right)}_{K_z}.
$$

下面讨论 $K_z$ 的**半正定性**：对于 $\forall v \in \mathbb{R}^n$，有

$$
\begin{aligned}
v^\top K_z v &= (\mathbf{1}_n^\top z) v^\top \operatorname{Diag}(z) v - v^\top z z^\top v \\
&= \left( \sum_{i=1}^n z_i \right) \left( \sum_{i=1}^n v_i^2 z_i \right) - \left( \sum_{i=1}^n v_i z_i \right)^2.
\end{aligned}
$$

令 $a_i = v_i \sqrt{z_i}$，$b_i = \sqrt{z_i}$，$a = [a_1, \cdots, a_n]^\top$，$b = [b_1, \cdots, b_n]^\top$。由 Cauchy-Schwarz 不等式：$(b^\top b)(a^\top a) - (a^\top b)^2 \ge 0$ 可知，$v^\top K_z v \ge 0$，即证明了 $K_z \succeq 0$，因此 $\nabla^2 f(x) \succeq 0$。于是，由**二阶条件**可知 $f$ 凸。

> **原课件注**：[P.72] 中原文拼写为 `Cauchy-schwartz`，规范拼写为 Cauchy-Schwarz。

---

### 4.8 负行列式对数的凸性 `[P.73-74]`

**负行列式对数**：$f(X) = -\log\det(X)$，$\operatorname{dom} f = \mathcal{S}_{++}^n$，它是否为凸函数？

- 当 $n = 1$ 时，$f(x) = -\log x$，易知在 $\mathbb{R}_{++}$ 为凸；
- 当 $n > 1$ 时，情况较为复杂，需用**定义 11**（凸函数的等价定义）进行如下分析：

事实上，任取 $Z \succ 0$ 以及方向 $V \in \mathcal{S}^n$，将 $f$ 限制在直线 $Z + tV$（$t$ 满足 $Z + tV \in \operatorname{dom} f = \mathcal{S}_{++}^n$）上，考虑函数 $g(t) := f(Z + tV)$：

$$
\begin{aligned}
g(t) &= f(Z + tV) \\
&= -\log\det(Z + tV) \\
&= -\log\det\!\left( Z^{\frac{1}{2}} \left( I + t Z^{-\frac{1}{2}} V Z^{-\frac{1}{2}} \right) Z^{\frac{1}{2}} \right) \qquad \left( Z = Z^{\frac{1}{2}} Z^{\frac{1}{2}}, \ Z^{-\frac{1}{2}} \text{ 是 } Z^{\frac{1}{2}} \text{ 的逆} \right) \\
&= -\log\det\!\left( Z^{\frac{1}{2}} \right) - \log\det\!\left( I + t Z^{-\frac{1}{2}} V Z^{-\frac{1}{2}} \right) - \log\det\!\left( Z^{\frac{1}{2}} \right) \\
&\stackrel{(\star)}{=} -\log\det(Z) - \sum_{i=1}^n \log(1 + t\lambda_i) \qquad \left( \lambda_i \text{ 是 } Z^{-\frac{1}{2}} V Z^{-\frac{1}{2}} \text{ 的第 } i \text{ 个特征值} \right).
\end{aligned}
$$

下面考察函数 $g(t)$ 的**二阶导数**：

$$
g'(t) = -\sum_{i} \frac{\lambda_i}{1 + t\lambda_i}, \qquad g''(t) = \sum_{i} \frac{\lambda_i^2}{(1 + t\lambda_i)^2} \ge 0.
$$

于是，对每个 $Z \succ 0$ 以及方向 $V \in \mathcal{S}^n$，$g$ 关于 $t$ 是凸的，因此 $f$ 是凸的。

**补充：为何式 $(\star)$ 成立？**

因为 $Z^{-\frac{1}{2}} V Z^{-\frac{1}{2}}$ 对称，有特征值分解：$Z^{-\frac{1}{2}} V Z^{-\frac{1}{2}} = Q \Lambda Q^\top$，其中 $Q$ 是特征向量构成的正交矩阵，$\Lambda$ 为特征值构成的对角矩阵：

$$
\begin{aligned}
\det\!\left( I + t Z^{-\frac{1}{2}} V Z^{-\frac{1}{2}} \right) &= \det\!\left( I + t Q \Lambda Q^\top \right) = \det\!\left( Q (I + t\Lambda) Q^\top \right) \\
&= \det(Q) \det(I + t\Lambda) \det(Q^\top) \\
&= \det(Q) \det(Q^\top) \det(I + t\Lambda) \\
&= \det(I + t\Lambda) = \prod_{i=1}^n (1 + t\lambda_i).
\end{aligned}
$$

---

### 4.9 保凸运算 `[P.75-84]`

#### 4.9.1 非负加权和 [P.75]

**非负加权和**：若 $f_1, \cdots, f_m$ 均为定义在 $\mathbb{R}^n$ 上的凸函数，则

$$
f := \sum_{i=1}^m w_i f_i, \qquad w_i \ge 0, \quad \forall i = 1, \cdots, m,
$$

为凸函数。

#### 4.9.2 仿射复合 [P.76-77]

**仿射复合**：给定函数 $f : \mathbb{R}^m \to \mathbb{R}$，$A \in \mathbb{R}^{m \times n}$，$b \in \mathbb{R}^m$，函数 $g$ 由 $f$ 复合仿射映射得到：

$$
g(x) := f(Ax + b), \qquad \operatorname{dom} g = \{ x \in \mathbb{R}^n \mid Ax + b \in \operatorname{dom} f \}.
$$

于是，**若 $f$ 为凸，则 $g$ 为凸**。

**证明**：首先，**易证 $\operatorname{dom} g$ 为凸集**。其次，对 $\forall x, y \in \operatorname{dom} g$，$\forall \theta \in [0, 1]$，有

$$
\begin{aligned}
g(\theta x + (1 - \theta) y) &= f\!\left( A(\theta x + (1 - \theta) y) + b \right) \\
&= f\!\left( \theta(Ax + b) + (1 - \theta)(Ay + b) \right) \\
&\le \theta f(Ax + b) + (1 - \theta) f(Ay + b) \\
&= \theta g(x) + (1 - \theta) g(y).
\end{aligned}
$$

因此，$g$ 为凸函数。

**重要例子**：最小二乘损失函数 $\frac{1}{2}\|Ax - b\|^2$。

#### 4.9.3 逐点最大 [P.78-80]

**逐点最大**：若 $f_1, f_2$ 为凸函数，则

$$
f(x) := \max\{ f_1(x), f_2(x) \}
$$

为凸函数，其中 $\operatorname{dom} f = \operatorname{dom} f_1 \cap \operatorname{dom} f_2$。

**证明**：首先，**由 $f_1, f_2$ 为凸可知 $\operatorname{dom} f = \operatorname{dom} f_1 \cap \operatorname{dom} f_2$ 为凸集**。其次，对 $\forall x, y \in \operatorname{dom} f$，$\forall \theta \in [0, 1]$，有

$$
\begin{aligned}
f(\theta x + (1 - \theta) y) &= \max\{ f_1(\theta x + (1 - \theta) y), f_2(\theta x + (1 - \theta) y) \} \\
&\le \max\{ \theta f_1(x) + (1 - \theta) f_1(y), \theta f_2(x) + (1 - \theta) f_2(y) \} \\
&\le \max\{ \theta f_1(x), \theta f_2(x) \} + \max\{ (1 - \theta) f_1(y), (1 - \theta) f_2(y) \} \\
&= \theta \max\{ f_1(x), f_2(x) \} + (1 - \theta) \max\{ f_1(y), f_2(y) \} \\
&= \theta f(x) + (1 - \theta) f(y).
\end{aligned}
$$

因此，$f$ 为凸函数。

**例**：$f(x) = \max\{ x^2, x \}$。

![f(x) = max{x^2, x} 的函数图像](assets/Chapter01/p80_max_x2_x.png)
*图：$f(x) = \max\{x^2, x\}$ 的逐点最大图像（红色曲线为逐点最大值）[P.80]*

**推广**：**任意有限个凸函数的最大值函数也是凸的**。例如，分段线性函数：

$$
f(x) = \max\{ a_1^\top x + b_1, \cdots, a_n^\top x + b_n \}.
$$

![分段线性函数逐点最大图像](assets/Chapter01/p80_piecewise_linear_max.png)
*图：分段线性函数 $f(x) = \max\{a_1^\top x + b_1, \cdots, a_n^\top x + b_n\}$ 的逐点最大图像（红色折线为逐点最大值）[P.80]*

#### 4.9.4 逐点上确界 [P.81]

**进一步扩展（无限情形）**：若 $f(x, y)$ 对于每一个 $y \in \mathcal{Y}$ 关于 $x$ 都是凸的，则

$$
g(x) := \sup_{y \in \mathcal{Y}} f(x, y)
$$

是凸函数。（注：这里对集合 $\mathcal{Y}$ 的凸性没有要求，$\mathcal{Y}$ 中元素的数量可以是**有限的**，也可以是**无限的**！）

**例**：

- 集合 $C \subseteq \mathbb{R}^n$（这里不要求 $C$ 为闭凸集）的支撑函数：
  $$s_C(x) := \sup_{y \in C} y^\top x,$$
  是凸函数。
- 点 $x$ 到集合 $C \subseteq \mathbb{R}^n$（这里不要求 $C$ 为闭凸集）的最远距离函数：
  $$d_C(x) := \sup_{y \in C} \|y - x\|,$$
  是凸函数。
- 实对称矩阵的最大特征值函数：
  $$\lambda_{\max}(X) = \sup_{\|y\|_2 = 1} \{ y^\top X y \},$$
  是凸函数。

#### 4.9.5 函数的复合 [P.82-84]

设 $h : \mathbb{R}^m \to \mathbb{R}$，$g : \mathbb{R}^n \to \mathbb{R}^m$，则复合函数 $f := h \circ g : \mathbb{R}^n \to \mathbb{R}$ 定义为

$$
f(x) := h(g(x)) = h(g_1(x), \cdots, g_m(x)),
$$

$$
\operatorname{dom} f := \{ x \in \operatorname{dom} g \mid g(x) \in \operatorname{dom} h \}.
$$

**简单一维情况**：（1）一维 $m = n = 1$；（2）$\operatorname{dom} g = \operatorname{dom} h = \operatorname{dom} f = \mathbb{R}$；（3）$h$ 和 $g$ 是二阶连续可微的。考察二阶导数信息：

$$
f'(x) = h'(g(x)) g'(x)
$$

$$
f''(x) = h''(g(x)) (g'(x))^2 + h'(g(x)) g''(x)
$$

| $g''(x)$ | $h''(g(x))$ | $h'(g(x))$ | $f''(x)$ |
| :---: | :---: | :---: | :---: |
| $\ge 0$ | $\ge 0$ | $\ge 0$ | $\ge 0$ |
| $\le 0$ | $\ge 0$ | $\le 0$ | $\ge 0$ |
| $\le 0$ | $\le 0$ | $\ge 0$ | $\le 0$ |
| $\ge 0$ | $\le 0$ | $\le 0$ | $\le 0$ |

**复杂高维情况**：假设 $\operatorname{dom} g = \mathbb{R}^n$ 以及 $\operatorname{dom} h = \mathbb{R}^m$。若以下两个条件之一成立：

- (a) $g_i, h$ 是**凸函数**，且 $h$ 关于其每个分量是**非减的**；
- (b) $g_i$ 是**凹函数**，$h$ 是**凸函数**，且 $h$ 关于其每个分量是**非增的**；

则复合函数 $f := h \circ g$ 是**凸函数**。

**证明**：（只证明情况 (a)，情况 (b) 留作练习）首先，由 $\operatorname{dom} g = \mathbb{R}^n$ 以及 $\operatorname{dom} h = \mathbb{R}^m$ 易知 $\operatorname{dom} f = \mathbb{R}^n$ 为凸。其次，对 $\forall x, y \in \mathbb{R}^n$，$\forall \theta \in [0, 1]$，有

$$
\begin{aligned}
f(\theta x + (1 - \theta) y) &= h(g(\theta x + (1 - \theta) y)) \\
&\le h(\theta g(x) + (1 - \theta) g(y)) \qquad \text{（因为 } g_i \text{ 为凸，且 } h \text{ 关于其每个分量是非减的）} \\
&\le \theta h(g(x)) + (1 - \theta) h(g(y)) \qquad \text{（因为 } h \text{ 为凸）} \\
&= \theta f(x) + (1 - \theta) f(y).
\end{aligned}
$$

因此，$f$ 为凸函数。

**例**：

- $g : \mathbb{R}^n \to \mathbb{R}^m$ 为**凸函数**，$h(y) = \sum_{j=1}^m e^{y_j}$ 为**凸函数**，且 $h$ 关于其每个分量是**非减的**，则 $f(x) = \sum_{j=1}^m e^{g_j(x)}$ 为**凸函数**。
- $g : \mathbb{R}^n \to \mathbb{R}^m$ 为**凹函数**，且 $g > 0$，$h(y) = \sum_{j=1}^m \frac{1}{y_j}$ 在 $y > 0$ 上为**凸函数**，且 $h$ 关于其每个分量是**非增的**，则 $f(x) = \sum_{j=1}^m \frac{1}{g_j(x)}$ 为**凸函数**。

---

### 4.10 共轭函数 `[P.85-86]`

> **定义 15（共轭函数）** [P.85]
>
> 给定函数 $f : \mathbb{R}^n \to \mathbb{R}$，定义函数 $f^* : \mathbb{R}^n \to \mathbb{R}$ 为
>
> $$
> f^*(y) := \sup_{x \in \operatorname{dom} f} \{ y^\top x - f(x) \},
> $$
>
> 此函数称为函数 $f$ 的**共轭函数**。

- 使差值 $y^\top x - f(x)$ 在 $\operatorname{dom} f$ **有限**的所有 $y \in \mathbb{R}^n$ 构成了 $f^*$ 的**有效定义域**。
- 无论 $f$ 是否是凸函数，$f^*$ **恒为凸函数**。

> **原课件注**：[P.85] 原文“在 $\operatorname{dom} f$ 有限”略去了“上有界 / 上确界”，意指 $\sup_{x \in \operatorname{dom} f} \{y^\top x - f(x)\} < +\infty$。

**共轭函数的例子** [P.86]：

- **仿射（线性）函数**：$f(x) = ax + b$，$\operatorname{dom} f = \mathbb{R}$，
  $$
  f^*(y) = \sup_{x \in \operatorname{dom} f} \{ yx - (ax + b) \} = \sup_{x \in \mathbb{R}} \{ (y - a)x - b \},
  $$
  $$
  f^*(y) = \begin{cases} -b, & y = a, \\ +\infty, & y \neq a. \end{cases}
  $$
- **负对数函数**：$f(x) = -\log x$，$\operatorname{dom} f = \mathbb{R}_{++}$，
  $$
  f^*(y) = \sup_{x \in \operatorname{dom} f} \{ yx + \log x \},
  $$
  $$
  f^*(y) = \begin{cases} -1 - \log(-y), & y < 0, \\ +\infty, & y \ge 0. \end{cases}
  $$
- **二次函数**：$f(x) = \frac{1}{2} x^\top Q x$，$Q \in S_{++}^n$，$\operatorname{dom} f = \mathbb{R}^n$，
  $$
  f^*(y) = \sup_{x \in \operatorname{dom} f} \left\{ y^\top x - \frac{1}{2} x^\top Q x \right\},
  $$
  $$
  f^*(y) = \frac{1}{2} y^\top Q^{-1} y.
  $$

---

### 4.11 $\alpha$-次水平集 `[P.87]`

> **定义 16（$\alpha$-次水平集（$\alpha$-sublevel set））** [P.87]
>
> 对于一个函数 $f : \mathbb{R}^n \to \mathbb{R}$，给定一个实数 $\alpha$，称集合
>
> $$
> C_\alpha = \{ x \in \operatorname{dom} f : f(x) \le \alpha \}
> $$
>
> 为 $f$ 的 $\alpha$-次水平集。

- **凸函数**的任意非空 $\alpha$-次水平集为**凸集**：
  $$
  \forall x, y \in C_\alpha \implies f(x) \le \alpha, \quad f(y) \le \alpha;
  $$
  $$
  \forall \theta \in [0, 1], \quad f(\theta x + (1 - \theta) y) \le \theta f(x) + (1 - \theta) f(y) \le \alpha.
  $$
- 反之，若函数 $f$ 的任意非空 $\alpha$-次水平集均为**凸集**，但 $f$ **不一定为凸函数**。

> **原课件注**：[P.87] 末句原文“若……，但 $f$ 不一定为凸函数”在中文语病上略冗，“但”通常省略或改为“则”。

---

## 五、凸优化问题 `[P.88-118]`

### 5.1 凸优化问题的表述与基本概念 `[P.89-93]`

#### 凸优化问题的一般表述 `[P.89]`

目标函数为**凸**，可行集合为**凸**的极小化问题，即

$$
\min_{x} \quad f(x) \qquad \text{s.t.} \qquad x \in \Omega,
$$

其中 $f$ 是**凸函数**，$\Omega$ 是**凸集**。

回顾优化问题的**一种具体表述形式**：

$$
\begin{aligned}
\min_{x} \quad & f_0(x) \\
\text{s.t.} \quad & f_i(x) \leqslant 0, \quad i = 1, \cdots, m, \\
& h_j(x) = 0, \quad j = 1, \cdots, p.
\end{aligned}
$$

- $x \in \mathbb{R}^n$ 为**优化变量**；
- $f_0 : \mathbb{R}^n \to \mathbb{R}$ 为**目标函数**；
- $f_i(x) \leqslant 0$ 为**不等式约束**；$h_j(x) = 0$ 为**等式约束**；
- 如果没有约束（即 $m = p = 0$），称为**无约束优化问题**。

#### 优化问题的描述 `[P.90-91]`

- **定义域 (domain)**：

$$
\mathcal{D} = \bigcap_{i=0}^{m} \operatorname{dom} f_i \cap \bigcap_{j=1}^{p} \operatorname{dom} h_j.
$$

- **可行域 (feasible set)**：

$$
\mathcal{X} = \left\{ x \in \mathcal{D} \;\middle|\; \begin{aligned} f_i(x) &\leqslant 0, \quad i = 1, \ldots, m \\ h_j(x) &= 0, \quad j = 1, \ldots, p \end{aligned} \right\}.
$$

  同时，$\mathcal{X}$ 中的点 $x$（即 $x \in \mathcal{X}$）称作**可行点** (feasible point)。

- **极小值 (infimum value)**：

$$
p^\star := \inf \{ f_0(x) \mid x \in \mathcal{X} \}.
$$

- **（全局）最优解 ((global) optimal solution)**：若存在 $x^* \in \mathcal{X}$，且 $f_0(x^*) = p^*$，则 $x^*$ 称为**（全局）最优解**。此时，称 $p^*$ 为**最优值** (optimal value)。

- **最优解集 (optimal solution set)**：所有最优解构成的集合称为**最优解集**：

$$
\mathcal{X}^* := \{ x^* \in \mathcal{X} \mid f_0(x^*) = p^* \}.
$$

- **$\varepsilon$-次优解集 ($\varepsilon$-suboptimal solution set，基于函数值的定义)**：

$$
\mathcal{X}_\varepsilon := \{ x \in \mathcal{X} \mid f_0(x) \leqslant p^* + \varepsilon \}.
$$

- **局部最优解 (local optimal solution)**：$\bar{x}$ 是**局部最优解**，若 $\exists R > 0$，使得

$$
f_0(\bar{x}) = \min \{ f_0(x) \mid x \in \mathcal{X},\; \|x - \bar{x}\|_2 \leqslant R \}.
$$

  所有**局部**最优解构成的集合称为**局部最优解集**，记为 $\mathcal{X}_{loc}$。

![ε-次优解集示意图](assets/Chapter01/p91_epsilon_suboptimal.png)
*图：$\varepsilon$-次优解集示意图，标出了最优点 $(x^*, p^*)$、阈值范围 $\varepsilon$ 及对应的次优解区间 [P.91]*

![局部最优解点示意图](assets/Chapter01/p91_local_optima_grid.png)
*图：局部最优解示意网格图 [P.91]*

> **原课件注**：`[P.91]` 左图中次优解区间上方记号印作 $\mathcal{X}_\varepsilon^*$，而正文定义记号为 $\mathcal{X}_\varepsilon$；右图仅绘制了坐标网格和三个红点，未绘出对应的目标函数曲线（可能供课堂板书补画）。

#### 集合之间的关系 `[P.92]`

- $\mathcal{D}$：**定义域**；$\mathcal{X}$：**可行域**；$\mathcal{X}^*$：**最优解集**；
- $\mathcal{X}_\varepsilon$：**$\varepsilon$-次优解集**；$\mathcal{X}_{loc}$：**局部最优解集**。

![集合之间的关系维恩图](assets/Chapter01/p92_set_relations.png)
*图：定义域 $\mathcal{D}$、可行域 $\mathcal{X}$、$\varepsilon$-次优解集 $\mathcal{X}_\varepsilon$、局部最优解集 $\mathcal{X}_{loc}$ 与最优解集 $\mathcal{X}^*$ 之间的包含与相交关系 [P.92]*

**扩展思考**：在一般不等式约束中，为何考虑 $f_i(x) \leqslant 0$ 而非 $f_i(x) < 0$？

#### 凸优化问题的具体表述形式与示例 `[P.93]`

**凸优化问题的一种具体表述形式**：

$$
\begin{aligned}
\min_{x} \quad & f_0(x) & \qquad & f_0 : \text{凸函数}； \\
\text{s.t.} \quad & f_i(x) \leqslant 0, \quad i = 1, \cdots, m, & & f_i : \text{凸函数}； \\
& a_j^\top x - b_j = 0, \quad j = 1, \cdots, p, & & a_j^\top x - b_j : \text{仿射函数}.
\end{aligned}
$$

**规定**：上述形式凸优化问题中的**等式约束**要求一定是**仿射（线性）约束**。

- **例 1**：

$$
\begin{aligned}
\min_{x} \quad & f_0(x) := |x_1| + |x_2| & \qquad & f_0 : \text{凸函数}； \\
\text{s.t.} \quad & f_1(x) := \frac{x_1}{1 + x_2^2} \leqslant 0, & & f_1 : \text{非凸函数}； \\
& h_1(x) := x_1^2 + x_2^2 - 1 = 0, & & h_1 : \text{非仿射函数}.
\end{aligned}
$$

- **例 2**：

$$
\begin{aligned}
\min_{x} \quad & f_0(x) := x_1^2 + x_2^2 & \qquad & f_0 : \text{凸函数}； \\
\text{s.t.} \quad & f_1(x) := x_1 \leqslant 0, & & f_1 : \text{凸函数}； \\
& h_1(x) := x_1 + x_2 = 0, & & h_1 : \text{仿射函数}.
\end{aligned}
$$

---

### 5.2 凸优化问题的重要性质 `[P.94-95]`

#### 定理 6 `[P.94-95]`

对于凸优化问题，**局部最优解** $\iff$ **全局最优解**。

**证明**：

“$\Longleftarrow$” 显然成立。

“$\Longrightarrow$”（反证法）假设 $\bar{x}$ 是一个**局部**最优解，但**不是全局**最优解。于是，有以下两点：

- （**局部最优**）存在 $R > 0$，使得

$$
f_0(\bar{x}) \leqslant f_0(x), \quad \forall x \in \mathcal{X} \ \& \ \|x - \bar{x}\|_2 \leqslant R.
$$

- （**非全局最优**）存在 $y \in \mathcal{X}$，使得 $f_0(y) < f_0(\bar{x})$。显然，$\|y - \bar{x}\|_2 > R$。

下面，考虑**凸组合** $z = (1 - \theta)\bar{x} + \theta y$，其中 $\theta = \dfrac{R}{2\|y - \bar{x}\|_2} \in (0, 1)$。

因为可行域 $\mathcal{X}$ 是**凸集**，可知 $z \in \mathcal{X}$ 是**可行解**，且有

$$
\|z - \bar{x}\|_2 = \|(1 - \theta)\bar{x} + \theta y - \bar{x}\|_2 = \theta \|y - \bar{x}\|_2 = \frac{R}{2\|y - \bar{x}\|_2} \cdot \|y - \bar{x}\|_2 = \frac{R}{2} < R.
$$

于是，由 $\bar{x}$ 是**局部最优解**，可知 $f_0(z) \geqslant f_0(\bar{x})$。

然而，根据 $f_0$ 的**凸性**有

$$
f_0(z) = f_0\bigl((1 - \theta)\bar{x} + \theta y\bigr) \leqslant (1 - \theta) f_0(\bar{x}) + \theta f_0(y) < f_0(\bar{x}),
$$

**产生矛盾**，证毕。

故对于凸优化问题而言，**局部最优解** $\iff$ **全局最优解**。

**进一步思考**：若 $f_0$ <u>严格凸</u> 或 <u>强凸</u>，则最优解**唯一**！

---

### 5.3 连续可微问题的最优性理论 `[P.96-102]`

#### 下降方向与一阶必要条件 `[P.96-97]`

对于函数 $f_0$ 和点 $x \in \operatorname{dom} f_0$，若 $f_0$ 从点 $x$ 处**沿着可行方向 $d$ 在一定范围内函数值可下降**，即存在 $T > 0$ 使得，对于任意 $t \in (0, T)$ 有 $x + td \in \operatorname{dom} f_0$，

$$
f_0(x + td) < f_0(x),
$$

则称 $d$ 是 $f_0$ 在点 $x$ 处的一个**下降方向**。特别地，我们有以下结论。

**命题 8（连续可微函数的下降方向）**

对于在定义域上连续可微函数 $f_0$ 和点 $x \in \operatorname{dom} f_0$，若**可行方向** $d$ 满足

$$
(\nabla f_0(x))^\top d < 0,
$$

则 $d$ 是 $f_0$ 在点 $x$ 处的一个**下降方向**。

**证明思路**：若满足 $(\nabla f_0(x))^\top d < 0$，利用<u>一阶泰勒展开式</u>，容易验证，存在 $T > 0$ 使得，对于任意 $t \in (0, T)$ 有 $f_0(x + td) < f_0(x)$。

由上述命题易知，**负梯度方向 $-\nabla f_0(x)$ 就是点 $x$ 处的一个下降方向**。

因此，容易知道，由于在 $f_0$ 的**局部最优点** $x^*$ 处**没有**下降方向，所以有

$$
(\nabla f_0(x^*))^\top d \geqslant 0, \quad \forall \text{可行方向 } d.
$$

进一步，我们有如下一阶必要条件：

**命题 9（一般优化问题的一阶必要条件）**

设 $f_0$ 是定义在**全空间 $\mathbb{R}^n$** 上的连续可微函数，若 $x^*$ 是一个**局部最优点**，则

$$
\nabla f_0(x^*) = 0.
$$

**思考**：反过来是否成立？即，若在点 $x^*$ 处，对于任意可行方向 $d$，都有 $(\nabla f_0(x^*))^\top d \geqslant 0$，是否可以说明点 $x^*$ 是一个局部最优解？

**回答**：**不一定成立！** 考虑 $f_0(x) = x^3$ 在 $0$ 点处的情况。

**但是，对于凸优化问题，是成立的！**

#### 凸优化问题的一阶充要条件 `[P.98-99]`

**回顾凸函数的一阶条件**

若 $f_0$ **凸**且在 $\operatorname{dom} f_0$ 上**连续可微** $\iff$ $\operatorname{dom} f_0$ **凸**

$$
f_0(y) \geqslant f_0(x) + \nabla f_0(x)^\top (y - x), \quad \forall x, y \in \operatorname{dom} f_0.
$$

> **原课件注**：`[P.98]` 此处表述省略了前提主语的拆分，标准陈述为：“设 $f_0$ 在 $\operatorname{dom} f_0$ 上连续可微，则 $f_0$ 是凸函数 $\iff \operatorname{dom} f_0$ 是凸集且对任意 $x, y \in \operatorname{dom} f_0$ 有 $f_0(y) \geqslant f_0(x) + \nabla f_0(x)^\top (y - x)$。”

**命题 10（凸优化问题的一阶充要条件）**

若存在 $x^* \in \operatorname{dom} f_0$，对于 $\forall y \in \operatorname{dom} f_0$ 有 $\nabla f_0(x^*)^\top (y - x^*) \geqslant 0$，则 $x^*$ 是**无约束凸优化问题** $\min_x \{ f_0(x) \}$ 的一个**最优解**。**反之亦然！** 若 $\operatorname{dom} f_0 = \mathbb{R}^n$，则进一步有

$$
x^* \in \arg\min_{x \in \mathbb{R}^n} f_0(x) \iff \nabla f_0(x^*) = 0.
$$

**命题 11（有约束情形）**

设 $\Omega \subseteq \mathbb{R}^n$ 是一个凸集。考虑如下**有约束**凸优化问题

$$
\min_{x} \quad f_0(x) \qquad \text{s.t.} \qquad x \in \Omega,
$$

则 $x^*$ **最优** $\iff$ $x^* \in \Omega$ 且 $\nabla f_0(x^*)^\top (y - x^*) \geqslant 0$，$\forall y \in \Omega \cap \operatorname{dom} f_0$。

**命题 11 的几何解释**：

- 可行域 $\mathcal{X}$ 由阴影表示；
- $f_0$ 的**等值曲线**由虚线表示（**假设越往右越小**）；
- 点 $x$ 是最优解：在 $x$ 处，**任意可行方向 $y - x$ 都不是 $f_0$ 的下降方向，即 $y - x$ 与 $-\nabla f_0(x)$ 的夹角都大于 $90^\circ$**。

![命题11最优性条件几何解释](assets/Chapter01/p99_optimality_geometry.png)
*图：有约束凸优化问题最优性条件的几何解释 [P.99]*

#### 最优性条件应用示例 `[P.100-102]`

**例 1**：考虑如下**线性约束**的凸优化问题：（**假设最优解存在**，$\operatorname{dom} f_0 = \mathbb{R}^n$）

$$
\min_{x} \quad f_0(x) \qquad \text{s.t.} \qquad Ax = b.
$$

由**命题 11** 可知：

- **(a)** 若 $x^*$ 满足 $Ax^* = b$ 且使得 $f_0(x^*)$ 最小
- $\iff$ **(b)** 对 $\forall y$ 满足 $Ay = b$，有 $\nabla f_0(x^*)^\top (y - x^*) \geqslant 0$。

注意到，$x^*$ 可看成 $Ax = b$ 的一个**特解**。这样，对 $\forall y$ 满足 $Ay = b$，可知 $y = x^* + v$，$v \in \mathcal{N}(A)$，其中 $\mathcal{N}(A)$ 表示 $A$ 的**零空间**。

于是，**(b)** 可进一步**等价于**

$$
\nabla f_0(x^*)^\top v \geqslant 0, \quad \forall v \in \mathcal{N}(A) \implies \begin{cases} A \text{ 可逆}, & v = 0, \quad x^* = A^{-1}b \\ A \text{ 不可逆}, & \nabla f_0(x^*) \perp \mathcal{N}(A) \end{cases}
$$

> **原课件注**：`[P.100]` 此处“$A$ 可逆 / 不可逆”隐含了 $A$ 为方阵的情形；对于一般矩形矩阵 $A \in \mathbb{R}^{p \times n}$，更准确的分类是 $A$ 列满秩（$\mathcal{N}(A) = \{0\}$，若存在可行解则唯一）与非列满秩（$\mathcal{N}(A) \neq \{0\}$）。此外，由 $\nabla f_0(x^*)^\top v \geqslant 0,\; \forall v \in \mathcal{N}(A)$ 推得 $\nabla f_0(x^*) \perp \mathcal{N}(A)$ 是因为 $\mathcal{N}(A)$ 为线性子空间，同时包含 $v$ 和 $-v$，故必有 $\nabla f_0(x^*)^\top v = 0$。

**例 2**：考虑如下**非负约束**的凸优化问题：（**假设最优解存在**，$\operatorname{dom} f_0 = \mathbb{R}^n$）

$$
\min_{x} \quad f_0(x) \qquad \text{s.t.} \qquad x \geqslant 0.
$$

由**命题 11** 知：若 $x^*$ 最优 $\iff x^* \geqslant 0$ 且 $\nabla f_0(x^*)^\top (y - x^*) \geqslant 0,\; \forall y \geqslant 0$。

进一步，基于右侧结论，可知如下：

- 首先，任取 $y_i = x^* + e_i$（其中 $e_i$ 为单位向量，即第 $i$ 个元素为 $1$，其余为 $0$）有 $\nabla f_0(x^*)^\top (y_i - x^*) = [\nabla f_0(x^*)]_i \geqslant 0$，故有 $\nabla f_0(x^*) \geqslant 0$。
- 其次，取 $y = 0$ 有 $\nabla f_0(x^*)^\top x^* \leqslant 0$；取 $y = 2x^*$ 有 $\nabla f_0(x^*)^\top x^* \geqslant 0$。由此可知

$$
\nabla f_0(x^*)^\top x^* = 0.
$$

综上，可得该类约束凸优化问题的**最优性条件**：（**充要条件，下一章会讲**）

$$
x^* \geqslant 0, \qquad \nabla f_0(x^*) \geqslant 0, \qquad \underbrace{x_i^* [\nabla f_0(x^*)]_i = 0}_{\text{互补性 (complementarity)}}, \quad i = 1, 2, \cdots, n.
$$

**例（非负约束具体算例）** `[P.102]`：

$$
\min_{x_1 \geqslant 0,\; x_2 \geqslant 0} \quad f(x_1, x_2) = (x_1 - 2)^2 + (x_2 + 1)^2.
$$

易知，最优解为

$$
\begin{bmatrix} x_1^* \\ x_2^* \end{bmatrix} = \begin{bmatrix} 2 \\ 0 \end{bmatrix}, \qquad \text{且} \qquad \nabla f(x_1^*, x_2^*) = \begin{bmatrix} 2(x_1^* - 2) \\ 2(x_2^* + 1) \end{bmatrix} = \begin{bmatrix} 0 \\ 2 \end{bmatrix}.
$$

图中标注了互补性关系：
- $x_1^* > 0,\quad [\nabla f_0(x^*)]_1 = 0$
- $x_2^* = 0,\quad [\nabla f_0(x^*)]_2 > 0$

![非负约束算例几何与梯度图](assets/Chapter01/p102_nonneg_example_geometry.png)
*图：非负约束二次函数最小化算例的等值线、最优点与梯度方向示意图 [P.102]*

> **原课件注**：`[P.102]` 正文将目标函数记为 $f$，而图中沿用 $\nabla f_0(x^*)$ 记号，二者指同一目标函数。

---

### 5.4 典型凸优化问题 `[P.103-112]`

#### 线性规划 (LP) `[P.103]`

**线性规划 (Linear Program, LP)**：目标和约束都是**线性**的凸优化问题

$$
\begin{aligned}
\min_{x} \quad & c^\top x & \qquad & (c \in \mathbb{R}^n) \\
\text{s.t.} \quad & Gx \leqslant h, & & (G \in \mathbb{R}^{m \times n}, \quad h \in \mathbb{R}^m) \\
& Ax = b. & & (A \in \mathbb{R}^{p \times n}, \quad b \in \mathbb{R}^p)
\end{aligned}
$$

**相关历史**：

- Leonid Kantorovich (1912–1986) 给出线性规划的**应用**
- George Dantzig (1914–2005) 提出线性规划的**单纯形算法**
- John von Neumann (1903–1957) 完善线性规划的**对偶理论**

**线性规划示意图**：在**多面体**约束中，寻找**线性目标函数**的最小值。

![线性规划几何示意图](assets/Chapter01/p103_lp_geometry.png)
*图：多面体 $\mathcal{P}$ 上线性目标函数的等值线与最优解 $x^\star$ 示意图 [P.103]*

#### 线性规划案例：营养搭配问题 `[P.104]`

**例：营养搭配问题**

一个人每天需摄入 **$m$ 种营养成分**，而市场提供 **$n$ 种不同食材**，每单位的 $j$ 种食材售价为 **$c_j$**，且含有 **$a_{ij}$** 单位的 $i$ 种营养成分。假设每天对 $i$ 种营养成分的需求量**不少于 $b_i$**，试设计一份在满足营养要求下的**最经济**食谱。

**分析**：设每人每天需要各种食品的数量分别为 $x_1, x_2, \cdots, x_n$，于是可写出以下线性规划问题：

- 求和形式：

$$
\begin{aligned}
\min_{x_1, x_2, \cdots, x_n} \quad & \sum_{j=1}^{n} c_j x_j \\
\text{s.t.} \quad & \sum_{j=1}^{n} a_{ij} x_j \geqslant b_i, \quad i \in [m], \\
& x_j \geqslant 0, \quad j \in [n].
\end{aligned}
$$

- 矩阵向量形式：

$$
\begin{aligned}
\min_{x} \quad & [c_1, c_2, \ldots, c_n] [x_1, x_2, \ldots, x_n]^\top \\
\text{s.t.} \quad & \begin{bmatrix} a_{11} & \cdots & a_{1n} \\ \vdots & \ddots & \vdots \\ a_{m1} & \cdots & a_{mn} \end{bmatrix} \begin{bmatrix} x_1 \\ \vdots \\ x_n \end{bmatrix} \geqslant \begin{bmatrix} b_1 \\ \vdots \\ b_m \end{bmatrix}, \\
& [x_1, x_2, \ldots, x_n]^\top \geqslant 0.
\end{aligned}
$$

#### 线性规划的标准化 `[P.105-106]`

**线性规划问题的标准化**：

$$
\begin{aligned}
\min_{x, s} \quad & c^\top x \\
\Longrightarrow \quad \text{s.t.} \quad & Gx + s = h, \\
& Ax = b, \\
& s \geqslant 0.
\end{aligned}
\qquad \Longrightarrow \qquad
\begin{aligned}
\min_{x', x'', s} \quad & c^\top x' - c^\top x'' \\
\text{s.t.} \quad & Gx' - Gx'' + s = h, \\
& Ax' - Ax'' = b, \\
& x' \geqslant 0, \quad x'' \geqslant 0, \quad s \geqslant 0.
\end{aligned}
$$

> **原课件注**：`[P.105]` 右侧约束行末尾印作 `$x' \geqslant 0,\; x' \geqslant 0,\; s \geqslant 0$`，其中第二个 `$x'$` 为笔误，应为 `$x'' \geqslant 0$`（上方已更正）。

- **（步骤 1）** 引入**松弛变量** $s$，把**不等式约束** $Gx \leqslant h$ 转化为**等式约束** $Gx + s = h$ 和 **简单的不等式约束** $s \geqslant 0$。
- **（步骤 2）** 将 $x$ 分成**两个非负向量的差**，即 $x = x' - x''$ 且 $x', x'' \geqslant 0$，使得所有优化变量都**非负**。

于是，记 $I$ 为单位矩阵，

$$
\boldsymbol{x} = \begin{bmatrix} x' \\ x'' \\ s \end{bmatrix}, \qquad
\boldsymbol{c} = \begin{bmatrix} c \\ -c \\ 0 \end{bmatrix}, \qquad
\boldsymbol{b} = \begin{bmatrix} h \\ b \end{bmatrix}, \qquad
\boldsymbol{A} = \begin{bmatrix} G & -G & I \\ A & -A & 0 \end{bmatrix}.
$$

> **原课件注**：`[P.106]` 上述分块中单位矩阵 $I$ 维度为 $m \times m$，零矩阵 $0$ 维度为 $p \times m$，向量 $\boldsymbol{c}$ 中的 $0$ 为 $m$ 维零向量，$\boldsymbol{x} \in \mathbb{R}^{2n+m}$。

**线性规划问题的标准形式**：

$$
\begin{aligned}
\min_{\boldsymbol{x}} \quad & \boldsymbol{c}^\top \boldsymbol{x} \\
\text{s.t.} \quad & \boldsymbol{A}\boldsymbol{x} = \boldsymbol{b}, \\
& \boldsymbol{x} \geqslant 0.
\end{aligned}
$$

**标准形式可用于一般理论分析和通用算法设计，方便通用求解器的开发。**

#### 二次规划 (QP) `[P.107]`

**二次规划 (Quadratic Program, QP)**：目标是**凸二次型**，约束是**线性**的凸优化问题

$$
\begin{aligned}
\min_{x} \quad & \frac{1}{2} x^\top Q x + q^\top x + r & \qquad & (Q \in S_+^n, \quad q \in \mathbb{R}^n, \quad r \in \mathbb{R}) \\
\text{s.t.} \quad & Gx \leqslant h, & & (G \in \mathbb{R}^{m \times n}, \quad h \in \mathbb{R}^m) \\
& Ax = b. & & (A \in \mathbb{R}^{p \times n}, \quad b \in \mathbb{R}^p)
\end{aligned}
$$

![二次规划几何示意图](assets/Chapter01/p107_qp_geometry.png)
*图：二次规划中多面体 $\mathcal{P}$、二次目标等值线及最优点 $x^\star$ 处负梯度方向示意图 [P.107]*

#### 二次约束二次规划 (QCQP) `[P.108]`

**二次约束二次规划 (Quadratic Constrained Quadratic Program, QCQP)**：目标和**不等式**约束是**凸二次型**的凸优化问题

$$
\begin{aligned}
\min_{x} \quad & \frac{1}{2} x^\top Q_0 x + q_0^\top x + r_0 & \qquad & (Q_0 \in S_+^n, \quad q_0 \in \mathbb{R}^n, \quad r_0 \in \mathbb{R}) \\
\text{s.t.} \quad & \frac{1}{2} x^\top Q_i x + q_i^\top x + r_i \leqslant 0, \quad i \in [m], & & (Q_i \in S_+^n, \quad q_i \in \mathbb{R}^n, \quad r_i \in \mathbb{R}) \\
& Ax = b. & & (A \in \mathbb{R}^{p \times n}, \quad b \in \mathbb{R}^p)
\end{aligned}
$$

![二次约束二次规划几何示意图](assets/Chapter01/p108_qcqp_geometry.png)
*图：二次约束二次规划可行域 $\mathcal{X}$、目标等值线及最优点 $x^*$ 处梯度方向示意图 [P.108]*

#### 投资组合问题 `[P.109-110]`

**投资组合问题 (Portfolio Optimization)**：假设市场上有 $n$ 只股票，用 $c_i$ 表示股票 $i$ 当前的单位价格。由于市场波动，经过时间 $T$ 后，股票 $i$ 的价格将变化为 $(1 + p_i)c_i$：

| | 当前价格 | 价格变化率 | 经过时间 $T$ 后价格 |
| :---: | :---: | :---: | :---: |
| $\#1$ | $c_1$ | $p_1$ | $(1 + p_1)c_1$ |
| $\vdots$ | $\vdots$ | $\vdots$ | $\vdots$ |
| $\#n$ | $c_n$ | $p_n$ | $(1 + p_n)c_n$ |

**问题**：给定**预算 $B$**，找出**最佳投资组合**，使得经过时间 $T$ 后的**收益最大化**。

$$
\text{(Linear Program)} \qquad
\begin{aligned}
\max_{x_1, \cdots, x_n} \quad & p_1 c_1 x_1 + \cdots + p_n c_n x_n \\
\text{s.t.} \quad & c_1 x_1 + \cdots + c_n x_n \leqslant B, \\
& x_1, \cdots, x_n \geqslant 0.
\end{aligned}
$$

**思考**：实际市场中，价格变化率 $p_1, \cdots, p_n$ 是随机的（未知的），上述模型并不一定能反映真实情况，应当作何修改？

**随机情形（风险极小化模型）** `[P.110]`：

考虑价格变化率 $p_1, \cdots, p_n$ 是随机的情况。

记 $p = (p_1, \ldots, p_n)^\top$，设其**均值为 $\bar{p} = (\bar{p}_1, \ldots, \bar{p}_n)^\top$**，**协方差矩阵为 $\Sigma$**。

**注意，这两个统计量一般也是未知的，实际计算时，可基于历史数据计算出样本均值和样本协方差矩阵来近似。**

于是，可以建立如下**风险极小化的投资模型** (Quadratic Program)：

$$
\begin{aligned}
\min_{x_1, \cdots, x_n} \quad & x^\top \Sigma x & \qquad & \text{最小化风险} \\
\text{s.t.} \quad & \bar{p}_1 c_1 x_1 + \cdots + \bar{p}_n c_n x_n \geqslant r_{\min}, & & \text{保证最小期望收益} \\
& c_1 x_1 + \cdots + c_n x_n \leqslant B, & & \text{预算约束} \\
& x_1, \cdots, x_n \geqslant 0. & & \text{投资非负}
\end{aligned}
$$

Harry Markowitz（诺贝尔经济学奖得主）：均值-方差投资组合理论。

> **原课件注**：`[P.110]` 若沿用 `[P.109]` 中 $x_i$ 表示购买股数的设定，则总收益为 $\sum_{i=1}^n p_i c_i x_i = p^\top (c \odot x)$，其方差严格应写作 $(c \odot x)^\top \Sigma (c \odot x)$（其中 $\odot$ 为逐元素乘积）；只有将决策变量重新定义为投入各股票的金额时，方差才写作 $x^\top \Sigma x$。

#### 回归问题 `[P.111]`

- **最小二乘问题**（带噪声测量 $b = Ax + \epsilon$）

$$
x^* = \arg\min_{x} \frac{1}{2} \|Ax - b\|_2^2 = \arg\min_{x} \frac{1}{2} \left( x^\top A^\top A x - 2 b^\top A x + b^\top b \right).
$$

  该问题显然是 QP。

- **$\ell_1$ 范数正则化最小二乘问题（LASSO）** $\to$ **希望解 $x^*$ 稀疏**

$$
x^* = \arg\min_{x} \frac{1}{2} \|Ax - b\|_2^2 + \lambda_1 \|x\|_1.
$$

$$
x^* = \arg\min_{x} \left\{ \frac{1}{2} \|Ax - b\|_2^2 \;\middle|\; \|x\|_1 \leqslant \varepsilon_1 \right\}.
$$

- **$\ell_2$ 范数正则化最小二乘问题（岭回归）** $\to$ **希望解 $x^*$ 中各元素幅度相似**

$$
x^* = \arg\min_{x} \frac{1}{2} \|Ax - b\|_2^2 + \frac{\lambda_2}{2} \|x\|_2^2.
$$

$$
x^* = \arg\min_{x} \left\{ \frac{1}{2} \|Ax - b\|_2^2 \;\middle|\; \|x\|_2^2 \leqslant \varepsilon_2 \right\}.
$$

#### 半定规划 (SDP) `[P.112]`

**半定规划 (Semidefinite Programming, SDP)**：优化变量是**半正定矩阵**的凸优化问题：

$$
\begin{aligned}
\min_{X} \quad & \operatorname{tr}(CX) & \qquad & (C \in \mathbb{R}^{n \times n}) \\
\text{s.t.} \quad & \operatorname{tr}(A_i X) = b_i, \quad i = 1, \cdots, p, & & (A_i \in \mathbb{R}^{n \times n}, \quad b_i \in \mathbb{R}) \\
& X \succeq 0.
\end{aligned}
$$

> **原课件注**：`[P.112]` 标准半定规划中优化变量 $X$ 以及系数矩阵 $C, A_i$ 通常限定在对称矩阵空间 $\mathbb{S}^n$ 内，约束 $X \succeq 0$ 表示 $X \in \mathbb{S}_+^n$。

**考虑特殊情况**：当 $X, C, A_i$ 均为**对角**矩阵时，

$$
\begin{aligned}
\min \quad & (\operatorname{diag}(C))^\top \operatorname{diag}(X) \\
\text{s.t.} \quad & (\operatorname{diag}(A_i))^\top \operatorname{diag}(X) = b_i, \quad i = 1, \cdots, p, \\
& \operatorname{diag}(X) \geqslant 0.
\end{aligned}
$$

此时，半定规划退化为**线性规划**问题。

---

### 5.5 多目标优化问题与帕累托最优解 `[P.113-118]`

#### 多目标优化问题的定义 `[P.113-114]`

之前，我们所学的优化问题都只有**一个目标函数** $f_0 : \mathbb{R}^n \to \mathbb{R}$（左侧案例），即**极小化一个目标函数**：

$$
\begin{aligned}
\min_{x} \quad & f_0(x) \\
\text{s.t.} \quad & f_i(x) \leqslant 0, \quad i = 1, \cdots, m, \\
& h_j(x) = 0, \quad j = 1, \cdots, p.
\end{aligned}
\qquad \Longrightarrow \qquad
\begin{aligned}
\min_{x} \quad & F(x) = \bigl(F_1(x), \cdots, F_q(x)\bigr)^\top \\
\text{s.t.} \quad & f_i(x) \leqslant 0, \quad i = 1, \cdots, m, \\
& h_j(x) = 0, \quad j = 1, \cdots, p.
\end{aligned}
$$

而**多目标优化问题**则有**多个子目标函数** $F_1, \cdots, F_q$，即同时**极小化多个量**，其目标函数实际是一个**向量值函数** $F(x) : \mathbb{R}^n \to \mathbb{R}^q$（右侧案例）。

如果约束条件 $f_1, \cdots, f_m$ 是**凸的**，$h_1, \cdots, h_p$ 是**仿射的**，并且**所有子目标函数 $F_1, \cdots, F_q$ 是凸的**，则称该多目标优化问题是**凸的**。

**例：投资组合问题** `[P.114]`

$$
\begin{aligned}
\min \quad & \text{风险} \\
\text{s.t.} \quad & \text{期望收益} \geqslant r_{\min} \\
& \text{预算约束}
\end{aligned}
\qquad \Longrightarrow \qquad
\begin{aligned}
\min \quad & \begin{bmatrix} \text{风险} \\ \text{负期望收益} \end{bmatrix} \\
\text{s.t.} \quad & \text{预算约束}
\end{aligned}
$$

容易看到，右侧的多目标优化问题不满足于固定的预期收益 $r_{\min}$，而是希望得到尽可能多的收益，模型更符合一些投资者的偏好。

#### 多目标优化问题的最优解 `[P.115-116]`

**定义 17**

对于多目标优化问题

$$
\begin{aligned}
\min_{x} \quad & F(x) = \bigl(F_1(x), \cdots, F_q(x)\bigr)^\top \\
\text{s.t.} \quad & f_i(x) \leqslant 0, \quad i = 1, \cdots, m, \\
& h_j(x) = 0, \quad j = 1, \cdots, p.
\end{aligned}
$$

假设 $x$ 和 $y$ 都是该问题的**可行解**：

- 如果 $F_i(x) \leqslant F_i(y)$，则称在第 $i$ 个目标上 **$x$ 至少与 $y$ 一样好**；
- 如果 $F_i(x) \leqslant F_i(y),\; \forall i = 1, \cdots, q$，并且对于**至少一个 $j$**，有 $F_j(x) < F_j(y)$，则称 **$x$ 比 $y$ 更优**，或 **$x$ 支配 $y$**；
- 如果**存在 $x^*$ 满足可行性**，且对任意可行的 $y$ 有 $F_i(x^*) \leqslant F_i(y),\; \forall i = 1, 2, \cdots, q$，则称 **$x^*$ 是多目标优化问题的一个最优解**。

**思考**：多目标优化问题的最优解 $x^*$ **一定存在吗？**

在多目标优化中，最优解 $x^*$ 应当满足对于任意可行的 $y$，都有

$$
F_i(x^*) \leqslant F_i(y), \quad i = 1, \cdots, q.
$$

等价地，$x^*$ 应当**同时是以下 $q$ 个优化问题的最优解**：$j = 1, 2, \cdots, q$，

$$
\begin{aligned}
\min_{x} \quad & F_j(x), \\
\text{s.t.} \quad & f_i(x) \leqslant 0, \quad i = 1, \cdots, m, \\
& h_i(x) = 0, \quad i = 1, \cdots, p.
\end{aligned}
$$

显然，这样的**最优解 $x^*$ 不一定存在**！

- 当 **$x^*$ 存在**时，每个 $F_j$ 都能在**可行域**上达到最小值；
- 当 **$x^*$ 不存在**时，我们需要在目标函数 $F_j$ 之间**做出权衡**。

#### 帕累托 (Pareto) 最优解 `[P.117]`

**定义 18（帕累托 (Pareto) 最优解）**

对于多目标优化问题

$$
\begin{aligned}
\min_{x} \quad & F(x) = \bigl(F_1(x), \cdots, F_q(x)\bigr)^\top \\
\text{s.t.} \quad & f_i(x) \leqslant 0, \quad i = 1, \cdots, m, \\
& h_j(x) = 0, \quad j = 1, \cdots, p.
\end{aligned}
$$

若对于一个**可行解** $\bar{x}$，**不存在比 $\bar{x}$ 更优**的其它可行解，则称 $\bar{x}$ 为一个**帕累托最优解**。

- **帕累托最优值**：**帕累托最优解**所对应的函数值。
- **帕累托最优面**：**帕累托最优值**所构成的曲面。

#### 多目标优化问题的求解 `[P.118]`

**一个简单的思路**：为每一个子目标赋予合适的权重，然后极小化这些子目标的**加权组合**（$\lambda_j > 0,\; j = 1, \cdots, q$），得到一个**帕累托最优解**：

$$
\begin{aligned}
\min_{x} \quad & \sum_{j=1}^{q} \lambda_j F_j(x) \qquad \text{原目标函数 } \bigl(F(x) = (F_1(x), \cdots, F_q(x))^\top\bigr) \\
\text{s.t.} \quad & f_i(x) \leqslant 0, \quad i = 1, \cdots, m, \\
& h_i(x) = 0, \quad i = 1, \cdots, p.
\end{aligned}
$$

**例**：考虑最小二乘问题，希望拟合效果最好，同时解最稀疏：

$$
\min_{x} \begin{bmatrix} \|Ax - b\|_2^2 \\ \|x\|_1 \end{bmatrix}.
$$

实际中，人们可以通过求解 **$\ell_1$ 范数正则化最小二乘问题**达到近似的目的：

$$
\min_{x} \quad \frac{1}{2} \|Ax - b\|_2^2 + \lambda_1 \|x\|_1.
$$
