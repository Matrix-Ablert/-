# 第六章：随机一阶优化算法

> **课程信息**：中山大学《最优化理论》（2026 秋）｜授课教师：王晓（`https://wangxiao07.github.io/`）｜原课件：[`opt_chapter6.pdf`](../课件/opt_chapter6.pdf)｜总页数：`14` 页（**进行中**：原课件为第 `2–14 / 127` 帧，尚无封面页）

---

## 本章大纲 (Outline) `[P.1]`

1. § 随机梯度下降法 `[P.4-14]`
2. § 动量与自适应随机梯度方法（待后续课件补充）
3. § 随机方差缩减方法（待后续课件补充）
4. § 随机邻近梯度法（待后续课件补充）
5. § 随机嵌套优化算法（待后续课件补充）
6. § 关于光滑性的讨论（待后续课件补充）
7. § 课堂练习与本章小结（待后续课件补充）

---

## 本章导言与统一记号 `[P.2-3]`

### 本章目标：从分析工具到算法 `[P.2]`

随机一阶算法主要依赖：

> 随机梯度、随机次梯度或随机一阶 oracle。

- **基本方法**：随机梯度下降；
- **历史信息**：动量与自适应尺度；
- **噪声控制**：随机方差缩减；
- **结构利用**：邻近算子；
- **假设拓展**：放松光滑性假设。

**贯穿本章的问题**：如何在单步成本、估计误差与总样本复杂度之间取得平衡？

---

### 统一记号与精度标准 `[P.3]`

- $n$：变量维数；
- $N$：有限和分量数；
- $K$：迭代次数；
- $\epsilon$：稳定性范数的目标精度；
- $\vartheta$：稳定性范数平方的目标精度。

**两种常见表述**：

$$
\mathbb{E}\|G(x_R)\|^2 \le \epsilon^2 \implies \mathbb{E}\|G(x_R)\| \le \epsilon.
$$

也可直接使用

$$
\mathbb{E}\|G(x_R)\|^2 \le \vartheta.
$$

> 比较复杂度前，必须先统一精度定义。

---

## 一、随机梯度下降法 `[P.4-14]`

*(第 `4` 页为章节分隔页，仅高亮“§ 随机梯度下降法”。)*

### 1.1 期望最小化与有限和模型 `[P.5]`

**期望最小化**：

$$
\min_{x \in \mathbb{R}^n} f(x) = \mathbb{E}_\xi[F(x; \xi)].
$$

**有限和优化**：

$$
\min_{x \in \mathbb{R}^n} f(x) = \frac{1}{N} \sum_{i=1}^N f_i(x).
$$

- 精确梯度可能不可得，或计算成本较高；
- 每步使用一个样本或一个小批量；
- 低单步成本伴随随机误差。

> 交换微分与期望需要适当条件；分析中将梯度无偏性作为明确假设。

---

### 1.2 从 Robbins–Monro 随机近似到 SGD `[P.6]`

Robbins–Monro 随机近似考虑求解

$$
M(x^\star) = a.
$$

若只能观测 $Y_k$ 满足

$$
\mathbb{E}[Y_k \mid \mathcal{F}_k] = M(x_k),
$$

则采用

$$
x_{k+1} = x_k - \alpha_k (Y_k - a).
$$

**优化问题的对应关系**：

将方程替换为

$$
\nabla f(x^\star) = 0,
$$

并用随机梯度近似真实梯度：

$$
x_{k+1} = x_k - \alpha_k g_k.
$$

---

### 1.3 随机梯度下降法：算法框架 `[P.7]`

**随机梯度下降法 (Stochastic Gradient Descent, SGD)**

- **输入**：初始点 $x_0$，步长 $\{\alpha_k\}_{k=0}^{K-1}$
- **1:** **for** $k = 0, \dots, K-1$ **do**
- **2:** $\quad$ 获取随机梯度 $g_k$
- **3:** $\quad$ 更新

$$
x_{k+1} = x_k - \alpha_k g_k
$$

- **4:** **end for**
- **输出**：按指定规则返回一个迭代点

补充说明：

- **单样本梯度**：$g_k = \nabla F(x_k; \xi_k)$；
- **小批量梯度**：平均多个独立样本梯度 $g_k = \frac{1}{T} \sum_{i=1}^T \nabla F(x_k; \xi_{k,i})$；
- **理论输出**不一定是最后一个迭代点。从 $\{x_0, \dots, x_{K-1}\}$ 中随机选取一个点。

---

### 1.4 SGD 的基本假设 `[P.8]`

**假设 1（光滑性与下界）**

$f$ 为 $L$-光滑函数，且

$$
f(x) \ge f_{\inf} > -\infty.
$$

**假设 2（条件无偏与有界方差）**

令 $\mathcal{F}_k$ 表示第 $k$ 次采样前的信息，则

$$
\mathbb{E}[g_k \mid \mathcal{F}_k] = \nabla f(x_k),
$$

$$
\mathbb{E}[\|g_k - \nabla f(x_k)\|^2 \mid \mathcal{F}_k] \le \sigma^2.
$$

本节取确定的 $x_0$ 与步长序列 $\{\alpha_k\}$，并记

$$
\Delta_f = f(x_0) - f_{\inf}.
$$

---

### 1.5 关键恒等式：随机梯度的二阶矩 `[P.9]`

令

$$
e_k = g_k - \nabla f(x_k).
$$

由条件无偏性，

$$
\mathbb{E}[e_k \mid \mathcal{F}_k] = 0.
$$

因此

$$
\begin{aligned}
\mathbb{E}[\|g_k\|^2 \mid \mathcal{F}_k] &= \|\nabla f(x_k)\|^2 + \mathbb{E}[\|e_k\|^2 \mid \mathcal{F}_k] \\
&\le \|\nabla f(x_k)\|^2 + \sigma^2.
\end{aligned}
$$

**分析上的意义**：随机梯度的二阶矩可分成真实梯度与噪声方差两部分。

---

### 1.6 SGD 的单步下降关系 `[P.10]`

**命题 1（基本递推）**

在假设 1 和假设 2 下，若 $0 < \alpha_k \le 1/L$，则

$$
\mathbb{E}[f(x_{k+1}) \mid \mathcal{F}_k] \le f(x_k) - \frac{\alpha_k}{2}\|\nabla f(x_k)\|^2 + \frac{L \alpha_k^2 \sigma^2}{2}.
$$

- 下降项量级：$\alpha_k \|\nabla f(x_k)\|^2$；
- 噪声项量级：$\alpha_k^2 \sigma^2$；
- 步长控制下降与噪声之间的平衡。

---

### 1.7 从梯度的 Lipschitz 光滑性到下降引理 `[P.11]`

设 $f : \mathbb{R}^d \to \mathbb{R}$ 可微，且梯度满足

$$
\|\nabla f(u) - \nabla f(v)\| \le L \|u - v\|.
$$

令 $d = y - x$，并设 $\phi(t) = f(x + td)$。由链式法则，$\phi'(t) = \langle \nabla f(x + td), d \rangle$。沿 $t \in [0, 1]$ 积分，得到

$$
f(y) - f(x) - \langle \nabla f(x), d \rangle = \int_0^1 \langle \nabla f(x + td) - \nabla f(x), d \rangle \, dt.
$$

由柯西–施瓦茨不等式和梯度的 Lipschitz 条件，

$$
\langle \nabla f(x + td) - \nabla f(x), d \rangle \le \|\nabla f(x + td) - \nabla f(x)\| \, \|d\| \le L t \|d\|^2.
$$

**下降引理（不要求 $f$ 凸）**

对上界积分，利用 $\int_0^1 t \, dt = 1/2$，得到

$$
f(y) \le f(x) + \langle \nabla f(x), y - x \rangle + \frac{L}{2} \|y - x\|^2.
$$

> **原课件注**：本页用 $d$ 同时表示空间维数（$f : \mathbb{R}^d \to \mathbb{R}$）与位移向量（$d = y - x$），且与 `[P.3]`、`[P.5]` 统一记号中的变量维数 $n$（$\mathbb{R}^n$）略有不一致；阅读时请注意区分。

---

### 1.8 单步下降关系的证明 `[P.12]`

由下降引理，

$$
f(x_{k+1}) \le f(x_k) - \alpha_k \langle \nabla f(x_k), g_k \rangle + \frac{L \alpha_k^2}{2} \|g_k\|^2.
$$

取条件期望：

$$
\mathbb{E}[f(x_{k+1}) \mid \mathcal{F}_k] \le f(x_k) - \alpha_k \|\nabla f(x_k)\|^2 + \frac{L \alpha_k^2}{2} \bigl(\|\nabla f(x_k)\|^2 + \sigma^2\bigr).
$$

整理得

$$
\mathbb{E}[f(x_{k+1}) \mid \mathcal{F}_k] \le f(x_k) - \alpha_k \left(1 - \frac{L \alpha_k}{2}\right) \|\nabla f(x_k)\|^2 + \frac{L \alpha_k^2 \sigma^2}{2}.
$$

利用 $1 - L\alpha_k/2 \ge 1/2$，即得结论。

---

### 1.9 从单步递推到加权平均界 `[P.13]`

取全期望、移项并求和：

$$
\frac{1}{2} \sum_{k=0}^{K-1} \alpha_k \mathbb{E}\|\nabla f(x_k)\|^2 \le f(x_0) - \mathbb{E}[f(x_K)] + \frac{L \sigma^2}{2} \sum_{k=0}^{K-1} \alpha_k^2.
$$

利用 $f(x_K) \ge f_{\inf}$：

$$
\frac{\sum_{k=0}^{K-1} \alpha_k \mathbb{E}\|\nabla f(x_k)\|^2}{\sum_{k=0}^{K-1} \alpha_k} \le \frac{2\Delta_f + L \sigma^2 \sum_{k=0}^{K-1} \alpha_k^2}{\sum_{k=0}^{K-1} \alpha_k}.
$$

**证明结构**：

条件期望 $\to$ 全期望 $\to$ 望远镜求和 $\to$ 利用目标下界。

---

### 1.10 随机输出：把平均界变成输出保证 `[P.14]`

独立于算法随机性抽取指标 $R$，使

$$
\mathbb{P}(R = k) = \frac{\alpha_k}{\sum_{j=0}^{K-1} \alpha_j}.
$$

则

$$
\mathbb{E}\|\nabla f(x_R)\|^2 = \frac{\sum_{k=0}^{K-1} \alpha_k \mathbb{E}\|\nabla f(x_k)\|^2}{\sum_{k=0}^{K-1} \alpha_k}.
$$

**输出保证**：

$$
\mathbb{E}\|\nabla f(x_R)\|^2 \le \frac{2\Delta_f + L \sigma^2 \sum_{k=0}^{K-1} \alpha_k^2}{\sum_{k=0}^{K-1} \alpha_k}.
$$

> 平均界不自动给出最后迭代点的同阶保证。

---

*（后续内容待课件更新后继续补充）*
