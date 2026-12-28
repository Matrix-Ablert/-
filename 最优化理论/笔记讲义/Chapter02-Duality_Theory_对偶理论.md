# 第二章：对偶理论

> 原课件：[`opt_chapter2.pdf`](../课件/opt_chapter2.pdf)｜总页数：`60` 页
> 授课教师：王晓（2026 年秋，[课程主页](https://wangxiao07.github.io/)）

## 本章大纲 (Outline) `[P.1-2]`

1. Lagrange 函数与对偶函数
2. Lagrange 对偶问题
3. Lagrange 对偶的几种解释
4. 最优性条件

---

## 一、Lagrange 函数与对偶函数 `[P.2-13]`

### 1.1 一般优化问题 `[P.3]`

考虑一般优化问题（**可能非凸**）：

$$
\begin{aligned}
\min \quad & f_0(x) \\
\text{s.t.} \quad & f_i(x) \leqslant 0, \quad i = 1, \cdots, m, \\
& h_j(x) = 0, \quad j = 1, \cdots, p.
\end{aligned}
$$

对于上面这个一般形式的优化问题，假设：

- 问题的**定义域** $\mathcal{D} := \bigcap_{i=0}^{m} \operatorname{dom} f_i \cap \bigcap_{j=1}^{p} \operatorname{dom} h_j$ **非空**；
- 问题的**最优解** $x^*$ 和**最优值** $p^*$ **存在**。

**问题**：如何研究上述形式优化问题的最优性条件？

**一个思路**：利用拉格朗日（Lagrange）对偶！粗略地说，其基本思想：**将原约束优化问题的目标和约束放在同一个函数（即拉格朗日函数）中来研究。**

### 1.2 拉格朗日 (Lagrange) 函数 `[P.4]`

#### 定义（Lagrange 函数）

为此，我们先引入拉格朗日（Lagrange）函数的概念。具体来说，对于上一页的一般优化问题，它的 **Lagrange 函数** $L : \mathbb{R}^n \times \mathbb{R}_+^m \times \mathbb{R}^p \to \mathbb{R}$ 定义为

$$
L(x, \lambda, \nu) := f_0(x) + \sum_{i=1}^{m} \lambda_i f_i(x) + \sum_{j=1}^{p} \nu_j h_j(x), \quad \lambda \geqslant 0,
$$

其中：

- $L(x, \lambda, \nu)$ 的**定义域**为 $\operatorname{dom} L = \mathcal{D} \times \mathbb{R}^m \times \mathbb{R}^p$；
- $\lambda_i$ 称为第 $i$ 个**不等式约束** $f_i(x) \leqslant 0$ 对应的 **Lagrange 乘子**；
- $\nu_j$ 称为第 $j$ 个**等式约束** $h_j(x) = 0$ 对应的 **Lagrange 乘子**；
- 向量 $\lambda$ 和 $\nu$ 是分别由 $\lambda_i$ 和 $\nu_j$ 组成的向量，称作优化问题的**对偶变量 (dual variable)** 或者 **Lagrange 乘子**；
- 此时，将决策变量 $x$ 称作**原变量 (primal variable)**。

> **原课件注**：原课件在函数签名中写为 $L : \mathbb{R}^n \times \mathbb{R}_+^m \times \mathbb{R}^p \to \mathbb{R}$ 并附注 $\lambda \geqslant 0$，但在第一条说明中写作 $\operatorname{dom} L = \mathcal{D} \times \mathbb{R}^m \times \mathbb{R}^p$（未限制 $\lambda \in \mathbb{R}_+^m$）。

### 1.3 拉格朗日对偶函数与弱对偶定理 `[P.5-6]`

#### 定义（Lagrange 对偶函数） `[P.5]`

定义 **Lagrange 对偶函数**（简称**对偶函数**，dual function）如下：

$$
\begin{aligned}
g(\lambda, \nu) &:= \inf_{x \in \mathcal{D}} L(x, \lambda, \nu) \\
&= \inf_{x \in \mathcal{D}} \left\{ f_0(x) + \sum_{i=1}^{m} \lambda_i f_i(x) + \sum_{j=1}^{p} \nu_j h_j(x) \right\}.
\end{aligned}
$$

**性质一**：$g(\lambda, \nu)$ 是**关于 $\lambda$ 和 $\nu$ 的凹函数！**（**思考：为什么？**）

**答**：$g(\lambda, \nu)$ 是一族关于 $(\lambda, \nu)$ 的仿射函数的逐点下确界，因此即使优化问题**非凸**，其对偶函数 $g(\lambda, \nu)$ 也是**凹函数**。

**性质二**：对 $\forall \lambda \geqslant 0$ 和 $\forall \nu$，可推出 $g(\lambda, \nu) \leqslant p^*$（**弱对偶定理**，见下一页），即 $g(\lambda, \nu)$ **给出了原问题最优值的下界**。

**启发**：可通过计算以下优化问题（称作**对偶问题**）得到原约束优化问题最优值 $p^*$ 的**最紧下界**：

$$
\sup_{\lambda, \, \nu} \quad g(\lambda, \nu) \qquad \text{s.t.} \quad \lambda \geqslant 0.
$$

#### 定理 1（弱对偶定理） `[P.6]`

对 $\forall \lambda \geqslant 0$ 和 $\forall \nu$，有 $g(\lambda, \nu) \leqslant p^*$。

#### 证明

设 $x^* \in \mathcal{D}$ 是**原问题的最优解**，则有 $f_i(x^*) \leqslant 0, \ h_j(x^*) = 0$（即满足可行性）。于是，对 $\forall \lambda \geqslant 0$ 和 $\forall \nu$，有

$$
\underbrace{\sum_{i=1}^{m} \lambda_i f_i(x^*)}_{\leqslant \, 0} + \underbrace{\sum_{j=1}^{p} \nu_j h_j(x^*)}_{= \, 0} \leqslant 0.
$$

因此

$$
L(x^*, \lambda, \nu) = f_0(x^*) + \sum_{i=1}^{m} \lambda_i f_i(x^*) + \sum_{j=1}^{p} \nu_j h_j(x^*) \leqslant f_0(x^*) = p^*.
$$

进一步，有

$$
g(\lambda, \nu) = \inf_{x \in \mathcal{D}} L(x, \lambda, \nu) \leqslant L(x^*, \lambda, \nu) \leqslant f_0(x^*) = p^*.
$$

### 1.4 对偶函数计算示例 `[P.7-11]`

#### 例 1：线性规划 `[P.7-8]`

考虑**线性规划问题（标准型）**：

$$
\begin{aligned}
\min_{x} \quad & c^\top x \\
\text{s.t.} \quad & Ax = b \quad \Rightarrow \quad Ax - b = 0 \\
& x \geqslant 0 \quad \Rightarrow \quad -x \leqslant 0
\end{aligned}
$$

假设可行域非空。对**不等式约束** $-x \leqslant 0$ 和**等式约束** $Ax - b = 0$ 分别引入 Lagrange 乘子 $\lambda$ 和 $\nu$，写出 Lagrange 函数：

$$
L(x, \lambda, \nu) = c^\top x + \nu^\top (Ax - b) + \lambda^\top (-x) = -b^\top \nu + (A^\top \nu - \lambda + c)^\top x.
$$

于是，**对偶函数**为

$$
g(\lambda, \nu) = \inf_{x} L(x, \lambda, \nu) = -b^\top \nu + \inf_{x} \left\{ (A^\top \nu - \lambda + c)^\top x \right\}.
$$

容易分析得到 `[P.8]`：

$$
\begin{aligned}
g(\lambda, \nu) &= \inf_{x} L(x, \lambda, \nu) = -b^\top \nu + \inf_{x} \left\{ (A^\top \nu - \lambda + c)^\top x \right\} \\
&= \begin{cases}
-b^\top \nu, & A^\top \nu - \lambda + c = 0, \\
-\infty, & \text{otherwise.}
\end{cases}
\end{aligned}
$$

于是，由**弱对偶定理**可知，$p^*$ 的下界是：

$$
\begin{cases}
-b^\top \nu, & A^\top \nu - \lambda + c = 0, \quad \lambda \geqslant 0, \\
-\infty, & \text{otherwise.} \quad (\text{显然，该下界无意义})
\end{cases}
$$

相应的**对偶问题**如下：

$$
\sup_{\lambda, \, \nu} \quad -b^\top \nu \qquad \text{s.t.} \quad A^\top \nu - \lambda + c = 0, \quad \lambda \geqslant 0.
$$

上述问题进一步等价于

$$
\sup_{\nu} \quad -b^\top \nu \qquad \text{s.t.} \quad A^\top \nu + c \geqslant 0.
$$

#### 例 2：线性约束的最小二乘问题 `[P.9-10]`

考虑**线性约束的最小二乘解问题**：

$$
\begin{aligned}
\min \quad & x^\top x \\
\text{s.t.} \quad & Ax = b \quad \Rightarrow \quad Ax - b = 0
\end{aligned}
$$

为等式约束 $Ax - b = 0$ 引入 Lagrange 乘子 $\nu$，写出 Lagrange 函数：

$$
L(x, \nu) = x^\top x + \nu^\top (Ax - b).
$$

于是，其对偶函数为

$$
g(\nu) = \inf_{x} L(x, \nu).
$$

这是一个**无约束凸优化问题**，且 $L(x, \nu)$ 关于 $x$ 是**连续可微**的，因此关于 $x$ 的**最优解**可通过**一阶最优性条件**得到：

$$
\nabla_x L(x, \nu) = 2x + A^\top \nu = 0 \quad \Rightarrow \quad x_\nu^* = -\frac{1}{2} A^\top \nu.
$$

需注意：这里的最优解 $x_\nu^*$ **依赖于乘子 $\nu$**！

因此，对偶函数为 `[P.10]`：

$$
g(\nu) = \inf_{x} L(x, \nu) = L(x_\nu^*, \nu) = L\!\left(-\frac{1}{2} A^\top \nu, \, \nu\right) = -\frac{1}{4} \nu^\top A A^\top \nu - b^\top \nu.
$$

该对偶函数显然是**凹函数**。

进一步，由**弱对偶定理**可知：

1. $\displaystyle \inf_{x \in \mathbb{R}^n} \{ x^\top x \mid Ax = b \} \geqslant -\frac{1}{4} \nu^\top A A^\top \nu - b^\top \nu, \quad \forall \nu$；
2. $\displaystyle \inf_{x \in \mathbb{R}^n} \{ x^\top x \mid Ax = b \} \geqslant \underbrace{\sup_{\nu} \left\{ -\frac{1}{4} \nu^\top A A^\top \nu - b^\top \nu \right\}}_{\text{对偶问题}}$。

关于第 2 点，我们将在之后说明，**当 $Ax = b$ 解集非空时**，不等式**取等号**（此时，**强对偶性成立**）。

#### 例 3：双向划分问题 `[P.11]`

考虑**双向划分问题**：

$$
\begin{aligned}
\min_{x} \quad & x^\top W x \\
\text{s.t.} \quad & x_i^2 = 1, \quad i = 1, 2, \cdots, n,
\end{aligned}
$$

其中 $W \in S^n$，$x \in \mathbb{R}^n$，且其分量 $x_i$ 取值为 $1$ 或 $-1$。

为等式约束 $x_i^2 - 1 = 0$ 引入拉格朗日乘子 $\nu_i$，写出 Lagrange 函数：

$$
L(x, \nu) = x^\top W x + \sum_{i=1}^{n} \nu_i (x_i^2 - 1) = x^\top \bigl(W + \operatorname{diag}(\nu)\bigr) x - \mathbf{1}^\top \nu,
$$

其中 $\mathbf{1} := (1, 1, \cdots, 1)^\top$，$\operatorname{diag}(\nu)$ 表示以向量 $\nu$ 为对角元素的矩阵。

进一步，对 $L(x, \nu)$ 关于 $x$ 求极小，得到**对偶函数**：

$$
g(\nu) = \inf_{x} \left\{ x^\top \bigl(W + \operatorname{diag}(\nu)\bigr) x \right\} - \mathbf{1}^\top \nu = \begin{cases}
-\mathbf{1}^\top \nu, & W + \operatorname{diag}(\nu) \succeq 0, \\
-\infty, & \text{otherwise.}
\end{cases}
$$

### 1.5 Lagrange 对偶与共轭函数 `[P.12-13]`

#### 仿射约束的优化问题 `[P.12]`

考虑**仿射约束的优化问题**：

$$
\begin{aligned}
\min \quad & f_0(x) \\
\text{s.t.} \quad & Ax \leqslant b \\
& Cx = d
\end{aligned}
$$

回顾凸函数 $f : \mathbb{R}^n \to \mathbb{R}$ 的**共轭函数**：$f^*(y) = \sup_{x \in \operatorname{dom} f} \{ y^\top x - f(x) \}$。

下面，利用函数 $f_0$ 的**共轭函数** $f_0^*$ 表述问题的**对偶函数**：

$$
\begin{aligned}
g(\lambda, \nu) &= \inf_{x \in \operatorname{dom} f_0} L(x, \lambda, \nu) = \inf_{x \in \operatorname{dom} f_0} \left\{ f_0(x) + \lambda^\top (Ax - b) + \nu^\top (Cx - d) \right\} \\
&= \inf_{x \in \operatorname{dom} f_0} \left\{ f_0(x) + (A^\top \lambda + C^\top \nu)^\top x \right\} - \lambda^\top b - \nu^\top d \\
&= -f_0^*(-A^\top \lambda - C^\top \nu) - \lambda^\top b - \nu^\top d.
\end{aligned}
$$

> **原课件注**：共轭函数实际上对任意函数 $f$ 均可定义；原课件此处写作“凸函数 $f : \mathbb{R}^n \to \mathbb{R}$”并同时使用 $\operatorname{dom} f$（应指广义实值函数 $f : \mathbb{R}^n \to \mathbb{R} \cup \{+\infty\}$）。

#### 例 4：最大熵问题 `[P.13]`

考虑**最大熵问题**：

$$
\begin{aligned}
\min \quad & f_0(x) = \sum_{i=1}^{n} x_i \log x_i \\
\text{s.t.} \quad & Ax \leqslant b \\
& \mathbf{1}^\top x = 1
\end{aligned}
$$

对于 $f_0$，其**定义域**为 $\operatorname{dom} f_0 = \mathbb{R}_+^n$；

$f_0$ 的共轭函数为 $f_0^*(y) = \sum_{i=1}^{n} e^{y_i - 1}$，其**定义域**为 $\operatorname{dom} f_0^* = \mathbb{R}^n$。

于是，最大熵问题的**对偶函数**为

$$
\begin{aligned}
g(\lambda, \nu) &= -f_0^*(-A^\top \lambda - \nu \mathbf{1}) - \lambda^\top b - \nu \\
&= -\lambda^\top b - \nu - \sum_{i=1}^{n} e^{-a_i^\top \lambda - \nu - 1} = -\lambda^\top b - \nu - e^{-\nu - 1} \sum_{i=1}^{n} e^{-a_i^\top \lambda},
\end{aligned}
$$

其中 $a_i$ 表示矩阵 $A$ 的第 $i$ 列向量。

---

## 二、Lagrange 对偶问题 `[P.14-30]`

### 2.1 Lagrange 对偶问题的定义 `[P.15]`

**回顾弱对偶定理**：对于 Lagrange 对偶函数 $g(\lambda, \nu)$，对任意 $\forall \lambda \geqslant 0$ 和 $\forall \nu$，$g(\lambda, \nu)$ 给出了原优化问题最优值 $p^*$ 的**一个下界**。

显然，**该下界和乘子 $\lambda$ 和 $\nu$ 的选取相关**。而当我们**极大化**对偶函数 $g(\lambda, \nu)$，试图计算 $p^*$ 的**最紧下界**时，就引出了原问题的 **Lagrange 对偶问题**：

| 原问题 (Primal) | Lagrange 对偶问题 (Dual) |
| :--- | :--- |
| $\begin{aligned} \inf / \min \quad & f_0(x) \\ \text{s.t.} \quad & f_i(x) \leqslant 0, \\ & h_j(x) = 0. \end{aligned}$ | $\begin{aligned} \sup / \max \quad & g(\lambda, \nu) \\ \text{s.t.} \quad & \lambda \geqslant 0 \end{aligned}$ |

- 左侧为**原问题 (Primal)**，右侧为 **Lagrange 对偶问题 (Dual)**
- **原问题 (Primal)** 的最优值为 $p^*$ $\geqslant$ **对偶问题 (Dual)** 的最优值为 $d^*$
- **对偶问题 (Dual)** 的最优解 $(\lambda^*, \nu^*)$ 称为对偶最优解或最优 Lagrange 乘子
- **无论原问题 (Primal) 是否为凸，对偶问题 (Dual) 总是一个凹优化问题**
- 为方便，后面出现的对偶问题无论解是否存在，我们都用符号 $\max$

### 2.2 对偶问题示例 `[P.16-18]`

#### 例：线性规划的对偶问题 `[P.16-17]`

考虑线性规划问题：

$$
\begin{aligned}
\min_{x} \quad & c^\top x \\
\text{s.t.} \quad & Ax = b & \text{(Primal)} \\
& x \geqslant 0
\end{aligned}
$$

已推导其 Lagrange 对偶函数为

$$
g(\lambda, \nu) = \begin{cases}
-b^\top \nu, & A^\top \nu - \lambda + c = 0, \\
-\infty, & \text{otherwise.}
\end{cases}
$$

进一步，写出 Lagrange 对偶问题：

$$
\begin{aligned}
\max_{\lambda, \, \nu} \quad & g(\lambda, \nu) = -b^\top \nu \\
\text{s.t.} \quad & A^\top \nu - \lambda + c = 0 & \text{(Dual)} \\
& \lambda \geqslant 0
\end{aligned}
$$

**解析** `[P.17]`：已推导其 Lagrange 对偶函数为

$$
g(\lambda, \nu) = \begin{cases}
-b^\top \nu, & A^\top \nu - \lambda + c = 0, \\
-\infty, & \text{otherwise.}
\end{cases}
$$

- 当 $g(\lambda, \nu) = -\infty$ 时，极大化它是没有意义的；
- 因此对偶问题事实上**具有隐含的约束条件** $A^\top \nu - \lambda + c = 0$：

$$
\begin{aligned}
\max_{\lambda, \, \nu} \quad & g(\lambda, \nu) = -b^\top \nu \\
\text{s.t.} \quad & A^\top \nu - \lambda + c = 0 & \text{(Dual)} \\
& \lambda \geqslant 0
\end{aligned}
$$

- 进一步地，乘子 $\lambda$ 可以被隐去：

$$
\begin{aligned}
\max_{\nu} \quad & g(\lambda, \nu) = -b^\top \nu \\
\text{s.t.} \quad & A^\top \nu + c \geqslant 0 \quad (A^\top \nu + c = \lambda \geqslant 0) & \text{(Dual)}
\end{aligned}
$$

#### 例：线性约束的最小二乘 `[P.18]`

回顾线性约束的最小二乘问题：

$$
\begin{aligned}
\min \quad & x^\top x \\
\text{s.t.} \quad & Ax = b & \text{(Primal)}
\end{aligned}
$$

已推导其 Lagrange 对偶函数为

$$
g(\nu) = L\!\left(-\frac{1}{2} A^\top \nu, \, \nu\right) = -\frac{1}{4} \nu^\top A A^\top \nu - b^\top \nu.
$$

进一步，写出 Lagrange 对偶问题：

$$
\begin{aligned}
\max_{\nu} \quad & g(\nu) = -\frac{1}{4} \nu^\top A A^\top \nu - b^\top \nu \\
\Longleftrightarrow \quad \min_{\nu} \quad & \frac{1}{4} \nu^\top A A^\top \nu + b^\top \nu & \text{(Dual)}
\end{aligned}
$$

### 2.3 对偶性的强弱 `[P.19-20]`

设**原问题 (Primal)** 的最优值为 $p^* = f_0(x^*)$，**对偶问题 (Dual)** 的最优值为 $d^* = g(\lambda^*, \nu^*)$。于是，

- 不等式 $d^* \leqslant p^*$ **总是成立的**，称为**弱对偶性 (weak duality)**
- 等式 $d^* = p^*$ **不必然成立！** 当**等式成立**时，称为**强对偶性 (strong duality)**
- 差值 $p^* - d^*$ 称为**对偶间隙 (duality gap)**，根据**弱对偶性**可知**对偶间隙总是非负的**

**思考**：什么情况下**强对偶性**成立，即**对偶间隙**为 $0$？

> **原课件注（脚注）**：注意：这里的 $p^*$ 可以为 $-\infty$，此时由弱对偶性可知 $d^* = -\infty$，因此强对偶性成立。为方便，我们后面都假设 $p^*$ 为有限数。

显然，**强对偶性**是很好的性质 `[P.20]`。如果成立，则可以通过求解**对偶问题**来求解**原问题的最优值**。遗憾的是，一般情况下强对偶性并不成立。

但是，对于**凸优化问题**，在一定（不是特别强）的条件下，**强对偶性**是成立的，这也说明了凸优化问题的优势。

#### 一般形式的凸优化问题

$$
\begin{aligned}
\min \quad & f_0(x) \\
\text{s.t.} \quad & f_i(x) \leqslant 0, \quad i = 1, \cdots, m \quad (f_0, \cdots, f_m \ \text{凸}) \\
& Ax = b.
\end{aligned}
$$

针对上述问题，文献中已经给出了很多**强对偶性**成立的条件，这些条件往往被称为**约束规范条件 (Constraint Qualification, CQ)**。其中一个相对简单且被广泛应用的条件是 **Slater's condition**。

### 2.4 集合的相对内点集合 `[P.21-22]`

#### 内点集合与仿射包回顾 `[P.21]`

介绍 Slater's condition 之前，需要介绍集合 $\mathcal{D}$ 的**相对内点集合** $\operatorname{relint} \mathcal{D}$。

首先，回顾其**内点集合**（或**内部**）的定义：（$\mathcal{B}(x, r)$ 表示以 $x$ 为中心，半径为 $r$ 的范数球）

$$
\operatorname{int} \mathcal{D} := \left\{ x \in \mathcal{D} \mid \exists r > 0, \ \text{s.t.} \ \mathcal{B}(x, r) \subseteq \mathcal{D} \right\}.
$$

**思考**：上述定义下的**内点集合**是否总是存在？

**回答**：不一定存在！例：$\{ (x_1, x_2) : 0 \leqslant x_1 \leqslant 1, \ x_2 = 0 \}$。该局限性也启发了**相对内点**的引入！

其次，回顾其**仿射包**的定义：

$$
\operatorname{aff} \mathcal{D} := \left\{ x \;\middle|\; x = \sum_{i=1}^{k} \theta_i x_i, \ \forall x_1, x_2, \cdots, x_k \in \mathcal{D}, \ \sum_{i=1}^{k} \theta_i = 1 \right\}.
$$

#### 定义 1（相对内点 (relative interior) 集合） `[P.22]`

集合 $\mathcal{D}$ 的**相对内点集合**（或**相对内部**）定义为

$$
\operatorname{relint} \mathcal{D} := \left\{ x \in \mathcal{D} \mid \exists r > 0, \ \text{s.t.} \ \mathcal{B}(x, r) \cap \operatorname{aff} \mathcal{D} \subseteq \mathcal{D} \right\}.
$$

**解析**：直观上，**相对内点**可以看作**内点**的推广！

- 当 $\operatorname{aff} \mathcal{D} = \mathbb{R}^n$ 时，相对内点等价于内点；
- 当 $\mathcal{D}$ 本身的“维度”较低（例如，$\mathcal{D}$ 为 $\mathbb{R}^n$ 中的某个超平面）时，$\mathcal{D}$ 中不存在内点，因此需引入“相对”的概念，以适应更复杂的情况。

### 2.5 Slater's condition `[P.23]`

#### Slater's condition

若存在一点 $x \in \operatorname{relint} \mathcal{D}$，使得**凸优化问题的约束满足**：

$$
f_i(x) < 0, \quad i = 1, \cdots, m, \qquad Ax = b.
$$

则称：此问题满足 **Slater's condition**。此时，该问题的**强对偶性成立**。

- 满足上述条件的点也称为**严格可行点**，因为**不等式约束严格成立**
- Slater's condition 要求 $\operatorname{relint} \mathcal{D}$ 中存在使得不等式约束严格成立的可行点

#### 弱化的 Slater's condition

当不等式约束函数中有部分是**仿射的**时，Slater's condition 可**弱化**如下：

不失一般性，设前 $k$ 个不等式约束函数 $f_1, \cdots, f_k$ 是仿射的，若存在一点 $x \in \operatorname{relint} \mathcal{D}$，使得凸优化问题的约束满足：

$$
\underline{f_i(x) \leqslant 0}, \quad i = 1, \cdots, k, \qquad f_i(x) < 0, \quad i = k + 1, \cdots, m, \qquad Ax = b.
$$

于是，此问题的**强对偶性成立**。可以看出，**仿射不等式不需要严格成立**。

### 2.6 Slater's condition 与强对偶性示例 `[P.24-28]`

#### 例：线性约束的最小二乘问题 `[P.24]`

考虑线性约束的最小二乘问题：

$$
\begin{aligned}
\min \quad & x^\top x \\
\text{s.t.} \quad & Ax = b & \text{(Primal)}
\end{aligned}
$$

已推导其 Lagrange 对偶问题为：

$$
\begin{aligned}
\max_{\nu} \quad & g(\nu) = -\frac{1}{4} \nu^\top A A^\top \nu - b^\top \nu \\
\Longleftrightarrow \quad \min_{\nu} \quad & \frac{1}{4} \nu^\top A A^\top \nu + b^\top \nu & \text{(Dual)}
\end{aligned}
$$

于是，对于该问题，**只要原问题可行**，即存在 $x$ 满足 $Ax = b$，则 Slater's condition 成立，于是**强对偶性成立**。

#### 例：线性规划 `[P.25]`

考虑线性规划问题：

$$
\begin{aligned}
\min_{x} \quad & c^\top x \\
\text{s.t.} \quad & Ax = b & \text{(Primal)} \\
& x \geqslant 0
\end{aligned}
$$

已推导其 Lagrange 对偶问题：

$$
\max_{\lambda, \, \nu} \quad -b^\top \nu \qquad \text{s.t.} \quad A^\top \nu - \lambda + c = 0, \quad \lambda \geqslant 0. \qquad \text{(Dual)}
$$

根据弱化的 Slater's condition，对于线性规划问题：

- 只要原问题 (Primal) 可行，则**强对偶性成立**；
- 由于对偶也是线性规划，因此如果对偶 (Dual) 可行，则**强对偶性成立**；
- 只有一种情况下**强对偶性不成立**：(Primal) 和 (Dual) 均不可行。

**★特别强调★**：针对线性规划问题，这里的**强对偶性**（对偶间隙为零，包含 $p^* = d^* = -\infty$ 的情况）与运筹学教材中的**强对偶定理**有所不同！

#### 例：最大熵问题 `[P.26]`

考虑最大熵问题：

$$
\begin{aligned}
\min \quad & f_0(x) = \sum_{i=1}^{n} x_i \log x_i \qquad (\operatorname{dom} f_0 = \mathbb{R}_+^n) \\
\text{s.t.} \quad & Ax \leqslant b \\
& \mathbf{1}^\top x = 1
\end{aligned}
$$

根据之前推导的 Lagrange 对偶函数，直接写出对偶问题：

$$
\begin{aligned}
\max \quad & -b^\top \lambda - \nu - e^{-\nu - 1} \sum_{i=1}^{n} e^{-a_i^\top \lambda} \\
\text{s.t.} \quad & \lambda \geqslant 0
\end{aligned}
$$

于是，由弱化的 Slater's condition，若 $\exists x > 0$ 使得 $Ax \leqslant b, \ \mathbf{1}^\top x = 1$，则**强对偶性成立**。

#### 例：QCQP 问题 `[P.27-28]`

考虑**二次约束二次规划问题 (QCQP)**：

$$
\begin{aligned}
\min_{x} \quad & \frac{1}{2} x^\top P_0 x + q_0^\top x + r_0, \qquad P_0 \in S_{++}^n, \\
\text{s.t.} \quad & \frac{1}{2} x^\top P_i x + q_i^\top x + r_i \leqslant 0, \quad P_i \in S_+^n, \quad i = 1, 2, \cdots, m, & \text{(Primal)}
\end{aligned}
$$

引入 Lagrange 乘子向量 $\lambda$，写出其 Lagrange 函数为

$$
\begin{aligned}
L(x, \lambda) &= \frac{1}{2} x^\top P_0 x + q_0^\top x + r_0 + \sum_{i=1}^{m} \lambda_i \left( \frac{1}{2} x^\top P_i x + q_i^\top x + r_i \right) \\
&= \frac{1}{2} x^\top \underbrace{\left( P_0 + \sum_{i=1}^{m} \lambda_i P_i \right)}_{\triangleq \, P(\lambda)} x + \underbrace{\left( q_0 + \sum_{i=1}^{m} \lambda_i q_i \right)}_{\triangleq \, q(\lambda)}{}^\top x + \underbrace{\left( r_0 + \sum_{i=1}^{m} \lambda_i r_i \right)}_{\triangleq \, r(\lambda)} \\
&= \frac{1}{2} x^\top P(\lambda) x + q(\lambda)^\top x + r(\lambda).
\end{aligned}
$$

不难看到 `[P.28]`，其 Lagrange 对偶函数，即 $\inf_x \{ L(x, \lambda) \}$，的具体形式依赖于 $\lambda$，情况较为复杂。不过注意到，由于 $\lambda$ 是对应不等式约束的乘子，在对偶问题中要满足 $\lambda \geqslant 0$，因此我们可以只考虑 $\lambda \geqslant 0$ 的情况。

具体来说，当 $\lambda \geqslant 0$ 时，有 $P(\lambda) \succ 0$，因此 $P(\lambda)$ **可逆**；其他情况不用考虑。于是，有

$$
g(\lambda) = \inf_{x} \{ L(x, \lambda) \} = \begin{cases}
-(1/2) \, q(\lambda)^\top P(\lambda)^{-1} q(\lambda) + r(\lambda), & \lambda \geqslant 0, \\
\text{不用考虑}, & \text{otherwise.}
\end{cases}
$$

进一步，可写出对偶问题：

$$
\max_{\lambda \geqslant 0} \quad -(1/2) \, q(\lambda)^\top P(\lambda)^{-1} q(\lambda) + r(\lambda). \qquad \text{(Dual)}
$$

最后，由 Slater's condition，若 $\exists x$ 使得所有**二次不等式约束严格成立**，即

$$
(1/2) \, x^\top P_i x + q_i^\top x + r_i < 0, \quad i = 1, 2, \cdots, m,
$$

则 QCQP 的**强对偶性成立**。

### 2.7 Slater's condition 与强对偶性的关系讨论 `[P.29-30]`

#### 反例（凸问题不满足 Slater 条件但强对偶成立） `[P.29]`

Slater's condition 是凸问题**强对偶性**成立的**充分条件**，但**不是必要条件**！

**例如，考虑凸优化问题**：

$$
\begin{aligned}
\min \quad & x^2 \\
\text{s.t.} \quad & x^2 \leqslant 0. & \text{(Primal)}
\end{aligned}
$$

**(i).** 由于 (Primal) 的可行点只有 $x = 0$，显然**不存在严格可行点**，因此原问题**不满足 Slater's condition**。易知，(Primal) 的最优值 $p^* = 0$。

**(ii).** 进一步，考察它的 Lagrange 对偶函数：

$$
\begin{aligned}
&\Rightarrow \quad L(x, \lambda) = x^2 + \lambda x^2 = (1 + \lambda) x^2 \\
&\Rightarrow \quad g(\lambda) = \inf_{x} \{ L(x, \lambda) \} = \begin{cases}
0, & 1 + \lambda \geqslant 0, \\
-\infty, & \text{otherwise.}
\end{cases}
\end{aligned}
$$

得到对偶问题：

$$
\begin{aligned}
\max \quad & 0 \\
\text{s.t.} \quad & 1 + \lambda \geqslant 0, \quad \lambda \geqslant 0. & \text{(Dual)}
\end{aligned}
$$

显然，(Dual) 的最优值 $d^* = p^* = 0$，此时**强对偶性成立**。

#### 扩展知识：置信域问题 (trust region problem) `[P.30]`

**扩展知识**：**非凸**问题仍然可能有**强对偶性**。

**例：置信域问题 (trust region problem)**。在单位球内极小化一个二次函数

$$
\begin{aligned}
\min \quad & x^\top A x + 2b^\top x \quad (A \in \mathcal{S}^n, \ b \in \mathbb{R}^n) \\
\text{s.t.} \quad & x^\top x \leqslant 1.
\end{aligned}
$$

若 $A \not\succeq 0$，则目标函数 $f_0 = x^\top Ax$ 是**非凸的**。但是，**该问题对偶间隙为 $0$**。

> **原课件注**：文中写为“目标函数 $f_0 = x^\top Ax$”，漏写了一次项 $+ 2b^\top x$；完整目标函数为 $f_0(x) = x^\top Ax + 2b^\top x$（一次项不影响凹凸性）。
>
> **原课件注（脚注）**：参见 Section 5, Ronald J. Stern and Henry Wolkowicz. *Indefinite trust region subproblems and nonsymmetric eigenvalue perturbations*. SIAM Journal on Optimization, 5(2): 286–313, 1995.

---

## 三、Lagrange 对偶的几种解释 `[P.31-47]`

### 3.1 几何解释 `[P.32-34]`

我们首先从**函数值集合**的角度去理解 Lagrange 对偶。

> **考虑仅有一个不等式约束的优化问题（假设目标函数值在可行域上有下界）**
>
> $$
> \begin{aligned}
> \inf_{x} \quad & f_0(x) \\
> \text{s.t.} \quad & f_1(x) \le 0.
> \end{aligned}
> $$
>
> 记问题的**定义域**为 $\mathcal{D} := \operatorname{dom} f_0 \cap \operatorname{dom} f_1$。

首先，定义如下符号：

- **集合** $\mathcal{G} := \{(f_1(x), f_0(x)) \mid x \in \mathcal{D}\}$
- **最优值**
  
  $$
  p^* := \inf_{t} \{t \mid (u, t) \in \mathcal{G},\ u \le 0\} \iff \inf_{x \in \mathcal{D}} \{f_0 \mid f_1 \le 0\}
  $$

- **对偶函数**

  $$
  g(\lambda) := \inf_{t, u} \{t + \lambda u \mid (u, t) \in \mathcal{G}\} \iff \inf_{x \in \mathcal{D}} \underbrace{\{f_0(x) + \lambda f_1(x)\}}_{L(x, \lambda)}
  $$

然后，作出变量 $(u, t) \in \mathcal{G}$ 的图像：

- 集合 $\mathcal{G}$ 对应图中的**阴影部分**；
- 最优值 $p^*$ 对应在集合 $\mathcal{G}$ 中，当 $u \le 0$ 时，$t$ 能取到的**最小值**；
- 对偶函数 $g(\lambda)$ 对应一条**以 $u$ 为自变量，$t$ 为因变量，斜率为 $-\lambda$，必过集合 $\mathcal{G}$ 中一点，且在 $t$ 方向上的“截距”最小**的直线。

![集合 G 与直线 λu+t=g(λ) 的几何解释示意图](assets/Chapter02/p33_geom_interp_G.png)

*图：集合 $\mathcal{G}$、原问题最优值 $p^\star$ 与对偶函数 $g(\lambda)$ 对应的支撑直线 $\lambda u + t = g(\lambda)$ [P.33]*

下图展示了 $\lambda$ 分别取值 $\lambda_1$、$\lambda_2$ 和 $\lambda^*$ 时，对偶函数 $g(\lambda)$ 对应的直线：

- 对任意 $\lambda$，$g(\lambda)$ 对应的直线都与集合 $\mathcal{G}$ **相切**（保证至少经过集合 $\mathcal{G}$ 中一点），且使得 $t$ 方向**截距最小**；
- 对偶问题 $\sup\{g(\lambda) \mid \lambda \ge 0\}$：在斜率 $-\lambda \le 0$ 的情况下找到上述“最小截距”中的“最大值”，即原问题最优值的最大下界。易分析，在图中，对偶最优解为 $\lambda^*$，则 $g(\lambda^*)$ 在 $t$ 轴上的截距为 $d^*$；
- 在本例中，易观察到 $d^* < p^*$，即**弱对偶性成立**，但**强对偶性不成立**。

![不同 λ 取值下对应支撑直线与强弱对偶性几何解释](assets/Chapter02/p34_geom_interp_dual.png)

*图：$\lambda$ 取 $\lambda_1, \lambda_2, \lambda^\star$ 时对应直线 $\lambda u + t = g(\lambda)$ 的截距比较，图中 $d^\star < p^\star$（弱对偶成立、强对偶不成立） [P.34]*

> **原课件注**：[P.34] 原文写为“找到上述“最小截距”中的“最大值，即原问题最优值的最大下界””（缺少“最大值”后的右引号），此处已规范标点。另外，图中 $g(\lambda)$ 对应的直线严格来说是集合 $\mathcal{G}$ 的下支撑超平面（supporting hyperplane），不要求边界光滑可微。

---

### 3.2 经济学解释 `[P.35-37]`

Lagrange 对偶也有着有趣的经济学解释。考虑这样一个场景：**给定若干原材料，制定生产方案，卖产品，希望获得最大利润。**

数学上，可以考虑如下含有多个不等式约束的优化问题：

$$
\begin{aligned}
\min \quad & -f_0(x) \\
\text{s.t.} \quad & x_i \le u_i, \quad i = 1, \cdots, m,
\end{aligned}
$$

其中：

- $x$ 表示**产量**；
- $f_0(x)$ 表示**利润**；（注：最小化负利润 $\iff$ 最大化利润）
- $x_i \le u_i$ 表示**对第 $i$ 种原材料用量的限制**。

记求解该问题得到的（只卖产品的）最优生产方案为 $x^*$，最优值为 $p^*$。

**现假设原材料能够自由买卖**，设第 $i$ 种原材料的价格为 $\lambda_i \ge 0$。此时，我们可考虑**更灵活**的生产方案，既可以**卖产品**，也可以**买卖原材料**。

于是，对于一个生产方案 $x$：

- 若 $x_i \le u_i$，表示第 $i$ 种原材料**库存有剩余**，可以**出售**，以便**增加利润** $\lambda_i(u_i - x_i)$。此时，总共的**负利润**可以表示为

  $$
  -\left(f_0(x) + \sum_{i=1}^m \lambda_i(u_i - x_i)\right)
  $$

- 若 $x_i > u_i$，表示第 $i$ 种原材料**要额外购入**，以满足生产需求，但会**产生额外原材料花销** $\lambda_i(x_i - u_i)$。此时，总共的**负利润**可以表示为

  $$
  -\left(f_0(x) - \sum_{i=1}^m \lambda_i(x_i - u_i)\right)
  $$

综上，在**原材料能够自由买卖市场下**，总共的**负利润**为（Lagrange 函数）：

$$
L(x, \lambda) := -f_0(x) + \sum_{i=1}^m \lambda_i(x_i - u_i)
$$

于是，**对偶函数**表示：在原材料能够**自由买卖**市场下，给定原材料价格时，**最优生产方案**产生的**最小负利润**：

$$
g(\lambda) \triangleq \inf_{x \in \mathcal{D}} \left\{ -f_0(x) + \sum_{i=1}^m \lambda_i(x_i - u_i) \right\}.
$$

**注意**：无论原材料价格 $\lambda$ 如何变化，由于可以自由买卖，生产方案更多样化，因此获利只可能更多，负利润只可能更小，即 $g(\lambda) \le p^*$。

进一步，若**强对偶性成立**，即 $d^* = g(\lambda^*) = p^*$，则表明：

当原材料定价为 $\lambda^*$，生产方案设定为 $x^*$ 时，通过**自由买卖**购入额外的原材料扩大生产，或卖出原材料获得利润，**都不能获得更高的收益**，此时资源已调配至最优。

在经济学领域，$\lambda^*$ 也被称为**影子价格**。

---

### 3.3 多目标优化解释 `[P.38]`

Lagrange 对偶也能从**多目标规划**的角度来理解：

> **考虑带有多个不等式约束的优化问题**
>
> $$
> \begin{aligned}
> \min_{x} \quad & f_0(x) \\
> \text{s.t.} \quad & f_i(x) \le 0, \quad i = 1, \cdots, m.
> \end{aligned}
> $$

写出 Lagrange 函数：

$$
L(x, \lambda) = f_0(x) + \sum_{i=1}^m \lambda_i f_i(x).
$$

当 $\lambda \ge 0$ 时，$\displaystyle\inf_{x} L(x, \lambda) = \inf_{x} \left\{ f_0(x) + \sum_{i=1}^m \lambda_i f_i(x) \right\}$ 对应于求解**多目标优化问题**

$$
\min_{x}\ \big[\,f_0(x),\, f_1(x),\, \cdots,\, f_m(x)\,\big]
$$

的一个**帕累托最优解**（对应权重 $\lambda$）。

> **原课件注**：[P.38] 原文写为“写出 Lagrange **对偶函数**：$L(x, \lambda) = f_0(x) + \sum_{i=1}^m \lambda_i f_i(x)$”，此处应为“Lagrange **函数**”。

---

### 3.4 鞍点解释 `[P.39-47]`

Lagrange 对偶也能从**鞍点**角度来理解。首先，我们引入一个直观的不等式。

> **命题 1（max-min 不等式）** `[P.39]`
>
> 对于任意函数 $f(w, z) : S_w \times S_z \to \mathbb{R}$，以下 **max-min 不等式**必然成立：
>
> $$
> \sup_{z \in S_z} \inf_{w \in S_w} f(w, z) \le \inf_{w \in S_w} \sup_{z \in S_z} f(w, z).
> $$

**思考**：max-min 不等式中的等式何时成立？

> **定义 2（鞍点 (saddle point)）** `[P.39]`
>
> 对于函数 $f(w, z) : S_w \times S_z \to \mathbb{R}$，若存在 $(\tilde{w}, \tilde{z}) \in S_w \times S_z$ 使得
>
> $$
> f(\tilde{w}, z) \le f(\tilde{w}, \tilde{z}) \le f(w, \tilde{z}), \qquad \forall w \in S_w,\ \forall z \in S_z,
> $$
>
> 则称 $(\tilde{w}, \tilde{z})$ 为函数 $f(w, z)$ 在 $S_w \times S_z$ 上的一个**鞍点 (saddle point)**。

> **原课件注**：[P.39] 定义 2 原文写为“若存在 $\exists (\tilde{w}, \tilde{z}) \in S_w \times S_z$”，文字“存在”与符号 $\exists$ 语义重复。

由**鞍点**的定义，不难看出，若 $(\tilde{w}, \tilde{z})$ 是一个鞍点，则：

- $\tilde{w}$ 在 $S_w$ 上**极小化** $f(w, \tilde{z})$，即 $f(\tilde{w}, \tilde{z}) = \inf_{w \in S_w} f(w, \tilde{z})$
- $\tilde{z}$ 在 $S_z$ 上**极大化** $f(\tilde{w}, z)$，即 $f(\tilde{w}, \tilde{z}) = \sup_{z \in S_z} f(\tilde{w}, z)$

![鞍点三维曲面示意图](assets/Chapter02/p40_saddle_point_3d.png)

*图：鞍点示意图 [P.40]*

> **命题 2** `[P.41]`
>
> 若 $(\tilde{w}, \tilde{z})$ 是 $f(w, z)$ 在 $S_w \times S_z$ 上的一个**鞍点**，则 max-min 不等式在**该鞍点处等式成立**，且等于 $f(\tilde{w}, \tilde{z})$。

**证明**：因为 $(\tilde{w}, \tilde{z})$ 是 $f(w, z)$ 的一个鞍点，根据定义有

$$
f(\tilde{w}, z) \le f(\tilde{w}, \tilde{z}) \le f(w, \tilde{z}), \qquad \forall w \in S_w,\ \forall z \in S_z.
$$

于是有以下两个结论：

1. $\displaystyle\sup_{z \in S_z} \inf_{w \in S_w} f(w, z) \ge \inf_{w \in S_w} f(w, \tilde{z}) = f(\tilde{w}, \tilde{z})$
2. $\displaystyle\inf_{w \in S_w} \sup_{z \in S_z} f(w, z) \le \sup_{z \in S_z} f(\tilde{w}, z) = f(\tilde{w}, \tilde{z})$

综合 1 和 2，有

$$
\sup_{z \in S_z} \inf_{w \in S_w} f(w, z) \ge \inf_{w \in S_w} \sup_{z \in S_z} f(w, z).
$$

另一方面，由 max-min 不等式，可知

$$
\sup_{z \in S_z} \inf_{w \in S_w} f(w, z) \le \inf_{w \in S_w} \sup_{z \in S_z} f(w, z).
$$

综上，可得

$$
\sup_{z \in S_z} \inf_{w \in S_w} f(w, z) = \inf_{w \in S_w} \sup_{z \in S_z} f(w, z) = f(\tilde{w}, \tilde{z}),
$$

证毕。 $\square$

---

> **考虑带有多个不等式约束的优化问题（假设目标函数值在可行域上有下界）** `[P.42]`
>
> $$
> \begin{aligned}
> \min_{x} \quad & f_0(x) \\
> \text{s.t.} \quad & f_i(x) \le 0, \quad i = 1, \cdots, m.
> \end{aligned}
> \tag{Primal}
> $$

写出其 Lagrange 函数。然后，**关于 $\lambda$ 极大化 $L(x, \lambda)$**，可得：

$$
\begin{aligned}
\sup_{\lambda \ge 0} L(x, \lambda) &= \sup_{\lambda \ge 0} \left\{ f_0(x) + \sum_{i=1}^m \lambda_i f_i(x) \right\} \\
&= \begin{cases}
f_0(x), & f_i(x) \le 0,\quad i = 1, \cdots, m, \\
+\infty, & \text{otherwise.}
\end{cases}
\end{aligned}
\tag{$\star$}
$$

借助上一页的表达式，我们可将 (Primal) 的最优值表述为：

$$
p^* = \inf_{x \in \mathcal{D}} \{ f_0(x) \mid f_i(x) \le 0,\ i = 1, \cdots, m \} \stackrel{(\star)}{=} \inf_{x \in \mathcal{D}} \sup_{\lambda \ge 0} L(x, \lambda).
$$

回忆对偶问题 (Dual) 及对偶最优值：

$$
d^* = \sup_{\lambda \ge 0} \inf_{x \in \mathcal{D}} L(x, \lambda).
$$

于是，根据 max-min 不等式，有

$$
d^* = \sup_{\lambda \ge 0} \inf_{x \in \mathcal{D}} L(x, \lambda) \le \inf_{x \in \mathcal{D}} \sup_{\lambda \ge 0} L(x, \lambda) = p^*.
$$

**重要结论**：

1. 由 max-min 不等式直接可得 $d^* \le p^*$（**弱对偶性**）；
2. 当 $L(x, \lambda)$ 在 $\mathcal{D} \times \mathbb{R}_+^m$ 上存在**鞍点**时，**强对偶性成立**，且鞍点是**原对偶最优解**。（分析见下）

> **定理 2（鞍点定理）** `[P.44]`
>
> $$
> (\tilde{x}, \tilde{\lambda})\ \text{是 Lagrange 函数}\ L(x, \lambda)\ \text{在}\ \mathcal{D} \times \mathbb{R}_+^m\ \text{上的一个鞍点} \iff \text{强对偶性成立且}\ (\tilde{x}, \tilde{\lambda})\ \text{为一对原对偶最优解}
> $$

**证明** `[P.44-47]`：

**先证“$\Rightarrow$”。** 若 $(\tilde{x}, \tilde{\lambda})$ 是 $L(x, \lambda)$ 在 $\mathcal{D} \times \mathbb{R}_+^m$ 上的一个鞍点，则 $\tilde{x} \in \mathcal{D}$，$\tilde{\lambda} \ge 0$，且**强对偶性成立**（命题 2 的结论）。

根据上述结论和鞍点性质，有

- **(a)** $L(\tilde{x}, \lambda) \le L(\tilde{x}, \tilde{\lambda}) \le L(x, \tilde{\lambda}), \qquad \forall \lambda \ge 0,\ \forall x \in \mathcal{D},$
- **(b)** $\displaystyle\sup_{\lambda \ge 0} \inf_{x \in \mathcal{D}} L(x, \lambda) = L(\tilde{x}, \tilde{\lambda}) = \inf_{x \in \mathcal{D}} \sup_{\lambda \ge 0} L(x, \lambda).$

接下来，我们证明 $\tilde{x}$ 和 $\tilde{\lambda}$ 分别是原对偶问题的最优解。

首先，$\tilde{\lambda} \ge 0$。进一步，可分析

$$
g(\tilde{\lambda}) = \inf_{x \in \mathcal{D}} L(x, \tilde{\lambda}) \stackrel{\text{(a)}}{=} L(\tilde{x}, \tilde{\lambda}) \stackrel{\text{(b)}}{=} \sup_{\lambda \ge 0} \inf_{x \in \mathcal{D}} L(x, \lambda) = \sup_{\lambda \ge 0} g(\lambda),
$$

表明 $\tilde{\lambda}$ **是对偶问题的一个最优解**。

另一方面，由

$$
\sup_{\lambda \ge 0} \underbrace{\left\{ f_0(\tilde{x}) + \sum_{i=1}^m \lambda_i f_i(\tilde{x}) \right\}}_{L(\tilde{x}, \lambda)} \stackrel{\text{(a)}}{=} L(\tilde{x}, \tilde{\lambda})
$$

可知 $\sup_{\lambda \ge 0} L(\tilde{x}, \lambda)$ 有意义（注：有限，不为 $+\infty$），于是结合前面式 $(\star)$ 可知 $\tilde{x}$ **必是原问题的一个可行解**，即 $f_i(\tilde{x}) \le 0$，$i = 1, \cdots, m$。进一步，由

$$
\begin{aligned}
f_0(\tilde{x}) \stackrel{(\star)}{\le} \sup_{\lambda \ge 0} L(\tilde{x}, \lambda) &\stackrel{\text{(a)}}{=} L(\tilde{x}, \tilde{\lambda}) \stackrel{\text{(b)}}{=} \inf_{x \in \mathcal{D}} \sup_{\lambda \ge 0} L(x, \lambda) \\
&\stackrel{(\star)}{=} \inf_{x \in \mathcal{D}} \{ f_0(x) \mid f_i(x) \le 0,\ i = 1, \cdots, m \},
\end{aligned}
$$

可知 $\tilde{x}$ **是原问题的一个最优解**。综上，“$\Rightarrow$”得证。

**下面证明“$\Leftarrow$”。**

1. 若已知 $(\tilde{x}, \tilde{\lambda})$ 为一对**原对偶最优解**，则**原对偶必可行**，即

   $$
   f_i(\tilde{x}) \le 0, \quad i = 1, \cdots, m, \qquad \tilde{\lambda} \ge 0.
   $$

2. 又因为**强对偶性成立**，因此

   $$
   f_0(\tilde{x}) = g(\tilde{\lambda}) = \underbrace{\inf_{x \in \mathcal{D}} \left\{ f_0(x) + \sum_{i=1}^m \tilde{\lambda}_i f_i(x) \right\}}_{\text{Lagrange 对偶函数}} \le f_0(\tilde{x}) + \underbrace{\sum_{i=1}^m \tilde{\lambda}_i f_i(\tilde{x})}_{\le 0} \le f_0(\tilde{x}),
   $$

   故上式中的**不等式均在等号处成立**。

由上式等号都成立，有

$$
f_0(\tilde{x}) + \sum_{i=1}^m \tilde{\lambda}_i f_i(\tilde{x}) = \inf_{x \in \mathcal{D}} \left\{ f_0(x) + \sum_{i=1}^m \tilde{\lambda}_i f_i(x) \right\} \iff L(\tilde{x}, \tilde{\lambda}) = \inf_{x \in \mathcal{D}} L(x, \tilde{\lambda}),
$$

即 $L(\tilde{x}, \tilde{\lambda}) \le L(x, \tilde{\lambda}),\ \forall x \in \mathcal{D}$。

另一方面，由前面式 $(\star)$ 的表达式可知

$$
\begin{aligned}
f_0(\tilde{x}) + \sum_{i=1}^m \tilde{\lambda}_i f_i(\tilde{x}) = f_0(\tilde{x}) &= \sup_{\lambda \ge 0} \left\{ f_0(\tilde{x}) + \sum_{i=1}^m \lambda_i f_i(\tilde{x}) \right\} \\
\iff\quad L(\tilde{x}, \tilde{\lambda}) &= \sup_{\lambda \ge 0} L(\tilde{x}, \lambda),
\end{aligned}
$$

即 $L(\tilde{x}, \tilde{\lambda}) \ge L(\tilde{x}, \lambda),\ \forall \lambda \ge 0$。

综上，$(\tilde{x}, \tilde{\lambda})$ 是 Lagrange 函数 $L(x, \lambda)$ 在 $\mathcal{D} \times \mathbb{R}_+^m$ 上的一个鞍点，证毕。 $\square$

---

## 四、最优性条件 `[P.48-60]`

### 4.1 最优性条件与一般约束问题假设 `[P.49]`

**最优性条件**：研究最优解所要满足的条件。

> **考虑一般约束优化问题（可能非凸）**
>
> $$
> \begin{aligned}
> \min \quad & f_0(x) \\
> \text{s.t.} \quad & f_i(x) \le 0, \quad i = 1, \cdots, m, \\
> & h_j(x) = 0, \quad j = 1, \cdots, p.
> \end{aligned}
> \tag{Primal}
> $$
>
> **假设（考虑简单情形）**：
>
> - 问题的**定义域为 $\mathbb{R}^n$**，即 $\left(\bigcap_{i=0}^m \operatorname{dom} f_i\right) \cap \left(\bigcap_{j=1}^p \operatorname{dom} h_j\right) = \mathbb{R}^n$；
> - 函数 $f_i,\ i = 0, 1, \cdots, m$ 和 $h_j,\ j = 1, 2, \cdots, p$ 均**连续可微**；
> - 问题的**最优解 $x^*$** 和 **最优值 $p^*$** 存在，且**强对偶性成立**。

写出其对偶函数

$$
g(\lambda, \nu) = \inf_{x} \left\{ f_0(x) + \sum_{i=1}^m \lambda_i f_i(x) + \sum_{j=1}^p \nu_j h_j(x) \right\}
$$

和对偶问题

$$
\max_{\lambda, \nu} \quad g(\lambda, \nu), \qquad \text{s.t.} \quad \lambda \ge 0.
\tag{Dual}
$$

---

### 4.2 互补松弛条件 `[P.50-51]`

进一步，**假设对偶问题的解也存在**，记为 $(\lambda^*, \nu^*)$。于是，有

$$
\begin{aligned}
\underbrace{f_0(x^*) = g(\lambda^*, \nu^*)}_{\text{根据强对偶性假设}} &= \inf_{x} \left\{ f_0(x) + \sum_{i=1}^m \lambda_i^* f_i(x) + \sum_{j=1}^p \nu_j^* h_j(x) \right\} \\
&\le f_0(x^*) + \sum_{i=1}^m \underbrace{\lambda_i^* f_i(x^*)}_{\le 0} + \sum_{j=1}^p \underbrace{\nu_j^* h_j(x^*)}_{= 0} \\
&\le f_0(x^*),
\end{aligned}
\tag{1}
$$

其中：

- 根据 $f_i(x^*) \le 0$ 和 $\lambda_i^* \ge 0$，$\forall i = 1, 2, \cdots, m$，有 $\lambda_i^* f_i(x^*) \le 0$；
- 根据 $h_j(x^*) = 0$，$\forall j = 1, 2, \cdots, p$，有 $\nu_j^* h_j(x^*) = 0$。

显然，上述式中**不等式均在等号处成立**，即

$$
f_0(x^*) = f_0(x^*) + \sum_{i=1}^m \lambda_i^* f_i(x^*) + \sum_{j=1}^p \nu_j^* h_j(x^*).
$$

于是，可以得到如下重要结论：

$$
\sum_{i=1}^m \lambda_i^* f_i(x^*) = 0.
$$

同时，由**原对偶可行性**可知，**求和项每项都非正**，因此

$$
\begin{aligned}
\lambda_i^* f_i(x^*) &= 0, \qquad \forall i = 1, \cdots, m, \\
\Longrightarrow \quad &\begin{cases}
\lambda_i^* > 0 & \Longrightarrow\quad f_i(x^*) = 0, \\
f_i(x^*) < 0 & \Longrightarrow\quad \lambda_i^* = 0.
\end{cases}
\end{aligned}
$$

上述性质称为：**互补松弛条件 (complementarity)**。

该条件表明：在最优点 $x^*$ 处，若第 $i$ 个约束没起作用（即 $f_i(x^*) < 0$），则相应的最优 Lagrange 乘子 $\lambda_i^* = 0$。

---

### 4.3 稳定性条件 `[P.52]`

进一步，由前面的式 (1) 可知：

$$
\begin{aligned}
\inf_{x} L(x, \lambda^*, \nu^*) &= \inf_{x} \left\{ f_0(x) + \sum_{i=1}^m \lambda_i^* f_i(x) + \sum_{j=1}^p \nu_j^* h_j(x) \right\} \\
&= f_0(x^*) + \sum_{i=1}^m \lambda_i^* f_i(x^*) + \sum_{j=1}^p \nu_j^* h_j(x^*) = L(x^*, \lambda^*, \nu^*).
\end{aligned}
$$

上式表明 $x \mapsto L(x, \lambda^*, \nu^*)$ 在 $x^*$ 处取得极小值。**根据无约束优化问题的最优性条件可知：（非凸时仅为必要条件）**

$$
\left. \frac{\partial L(x, \lambda^*, \nu^*)}{\partial x} \right|_{x = x^*} = 0,
$$

$$
\Longrightarrow \quad \nabla f_0(x^*) + \sum_{i=1}^m \lambda_i^* \nabla f_i(x^*) + \sum_{j=1}^p \nu_j^* \nabla h_j(x^*) = 0.
$$

上述等式称为：**稳定性条件 (stationarity)**。

---

### 4.4 KKT 条件（必要条件） `[P.53]`

> **KKT 条件（最优解的必要条件）**
>
> 对于**连续可微**且**对偶间隙为 0** 的约束优化问题，若原对偶最优解 $(x^*, \lambda^*, \nu^*)$ 存在，则必须满足以下条件：
>
> $$
> \begin{aligned}
> f_i(x^*) &\le 0, & i &= 1, \cdots, m, & &\text{(primal feasibility)} \\
> h_j(x^*) &= 0, & j &= 1, \cdots, p, & &\text{(primal feasibility)} \\
> \lambda_i^* &\ge 0, & i &= 1, \cdots, m, & &\text{(dual feasibility)} \\
> \lambda_i^* f_i(x^*) &= 0, & i &= 1, \cdots, m, & &\text{(complementarity)} \\
> \nabla f_0(x^*) + \sum_{i=1}^m \lambda_i^* \nabla f_i(x^*) + \sum_{j=1}^p \nu_j^* \nabla h_j(x^*) &= 0, & & & &\text{(stationarity)}
> \end{aligned}
> $$
>
> 以上条件合称为 **Karush-Kuhn-Tucker (KKT)** 条件。

**思考**：KKT 条件一般只是**必要条件**，那么对于凸优化问题如何？即如果 $(\tilde{x}, \tilde{\lambda}, \tilde{\nu})$ 满足 KKT 条件，是否能推导它是 (Primal) 和 (Dual) 的最优解？

---

### 4.5 KKT 条件与凸优化问题（充要条件） `[P.54-55]`

> **定理 3（KKT 条件是原对偶最优解的充要条件）**
>
> 对于目标函数和约束函数均**连续可微**，且**强对偶性成立**的**凸优化问题**，有：
>
> $$
> (\tilde{x}, \tilde{\lambda}, \tilde{\nu})\ \text{为原对偶最优解} \iff (\tilde{x}, \tilde{\lambda}, \tilde{\nu})\ \text{满足 KKT 条件}.
> $$

**证明**：

- 对于“$\Rightarrow$”（必要性）我们已经证明了最优解必满足 KKT 条件；
- 对于“$\Leftarrow$”（充分性）显然 $\tilde{x}$ 和 $(\tilde{\lambda}, \tilde{\nu})$ 可行。然后，需证明 $g(\tilde{\lambda}, \tilde{\nu}) = f_0(\tilde{x})$，再进一步推出 $\tilde{x}$ 和 $(\tilde{\lambda}, \tilde{\nu})$ 分别是 (Primal) 和 (Dual) 的最优解。具体如下：

1. 由于目标函数和约束函数均是**连续可微凸函数**，因此 $L(x, \tilde{\lambda}, \tilde{\nu})$ 是关于 $x$ 的**连续可微凸函数**。于是，可知

   $$
   \underbrace{\left. \frac{\partial L(x, \tilde{\lambda}, \tilde{\nu})}{\partial x} \right|_{x = \tilde{x}} = 0}_{\text{stationarity}} \quad \Longrightarrow \quad \tilde{x} = \arg\min_{x} L(x, \tilde{\lambda}, \tilde{\nu})
   $$

2. 根据 Lagrange 对偶函数的定义：

   $$
   \begin{aligned}
   g(\tilde{\lambda}, \tilde{\nu}) &= \inf_{x} L(x, \tilde{\lambda}, \tilde{\nu}) \stackrel{\text{在 } \tilde{x} \text{ 处最优}}{=} L(\tilde{x}, \tilde{\lambda}, \tilde{\nu}) \\
   &= f_0(\tilde{x}) + \underbrace{\sum_{i=1}^m \tilde{\lambda}_i f_i(\tilde{x})}_{= 0,\ \text{由互补松弛}} + \underbrace{\sum_{j=1}^p \tilde{\nu}_j h_j(\tilde{x})}_{= 0,\ \text{由原问题可行性}} = f_0(\tilde{x})
   \end{aligned}
   $$

3. 根据**弱对偶定理**，有 $d^* \le p^*$。另一方面，可以分析

   $$
   d^* = \sup_{\lambda \ge 0,\ \nu} g(\lambda, \nu) \ge g(\tilde{\lambda}, \tilde{\nu}) = f_0(\tilde{x}) \ge p^*.
   $$

   故上式中**等式成立**，于是

   $$
   \begin{aligned}
   d^* &= \sup_{\lambda \ge 0,\ \nu} g(\lambda, \nu) = g(\tilde{\lambda}, \tilde{\nu}), \\
   p^* &= f_0(\tilde{x}).
   \end{aligned}
   $$

因此，$(\tilde{x}, \tilde{\lambda}, \tilde{\nu})$ 为一对**原对偶最优解**，证毕。 $\square$

> **原课件注**：注意定理 3 中**充分性**（$\Leftarrow$）的证明实际上**并不需要预先假设强对偶性成立**——对于连续可微凸优化问题，只要存在满足 KKT 条件的点 $(\tilde{x}, \tilde{\lambda}, \tilde{\nu})$，由第 2、3 步即可直接推得强对偶性成立且其为原对偶最优解；强对偶性仅在**必要性**（$\Rightarrow$）中用到。

---

### 4.6 KKT 条件总结与历史 `[P.56]`

**总结**：

- 对于一般的**连续可微凸优化问题**，如果**强对偶性成立**，则 KKT 条件为原对偶最优解需要满足的**充要条件**
- 对于一般的**连续可微（非凸）优化问题**，即使**强对偶性成立**，KKT 条件也只是原对偶最优解需要满足的**必要条件**
- **绝大部分优化算法都是在寻找满足 KKT 条件及其推广条件的点**

**KKT (Karush-Kuhn-Tucker) 条件的相关历史（非正式叙述）**：

- Lagrange 最早研究了带有**等式约束**的优化问题的最优性条件
- Kuhn 和 Tucker 在 1951 年给出了带有**不等式约束**的优化问题的最优性条件
- 之后，人们发现 Karush 早在 1939 年**未发表的硕士论文**中已提出了同样的最优性条件

> **原课件注**：[P.56] 原文将“Kuhn 和 **Tucker**”拼写为“Kuhn 和 **Turker**”，此处已修正。

---

### 4.7 KKT 的应用：非负约束凸优化问题 `[P.57]`

考虑**非负约束**的连续可微凸优化问题：

$$
\min_{x} \quad f_0(x) \qquad \text{s.t.} \quad x \ge 0.
$$

写出它的 KKT 条件：

$$
\begin{cases}
x^* \ge 0, \\
\lambda^* \ge 0, \\
\lambda_i^* (-x_i^*) = 0, & i = 1, \cdots, n, \\
\nabla f_0(x^*) + (-\lambda^*) = 0.
\end{cases}
\iff
\begin{cases}
x^* \ge 0, \\
\nabla f_0(x^*) \ge 0, \\
x_i^* [\nabla f_0(x^*)]_i = 0, & i = 1, \cdots, n.
\end{cases}
$$

显然，对于该问题，Slater's condition 成立，因此**强对偶性成立**，进而满足 KKT 条件的点即为问题的**最优解**。

请同学们同时回顾第一章课件 P97 **例 2**。

---

### 4.8 KKT 的应用：注水算法 `[P.58-60]`

> **注水 (water filling) 算法与问题背景** `[P.58]`
>
> 将总和为 1 的总功率的信号分配到 $n$ 个信道传输，以获得**最大通信速率**：
>
> $$
> \begin{aligned}
> \min_{x} \quad & -\sum_{i=1}^n \log(\alpha_i + x_i) & &\Leftarrow\ \text{等价于最小化负通信率} \\
> \text{s.t.} \quad & x \ge 0 & &\Leftarrow\ \text{功率非负} \\
> & \mathbf{1}^\top x = 1 & &\Leftarrow\ \text{功率总和为 } 1
> \end{aligned}
> $$
>
> 其中 $\alpha_i > 0$ 是已知的量，它代表第 $i$ 个信道的状况。

该问题的 KKT 条件为：

$$
\begin{aligned}
x^* &\ge 0 \\
\mathbf{1}^\top x^* &= 1 \\
\lambda^* &\ge 0 \\
\lambda_i^* x_i^* &= 0, & i &= 1, \cdots, n \\
-\frac{1}{\alpha_i + x_i^*} - \lambda_i^* + \nu^* &= 0, & i &= 1, \cdots, n
\end{aligned}
$$

> **原课件注**：[P.58] 此处 $\log$ 表示自然对数 $\ln$（因为其导数为 $\frac{1}{\alpha_i + x_i}$）。

根据 $-\dfrac{1}{\alpha_i + x_i^*} - \lambda_i^* + \nu^* = 0$、$\lambda^* \ge 0$ 和 $\lambda_i^* x_i^* = 0$ 有：

$$
\nu^* \ge \frac{1}{\alpha_i + x_i^*}, \qquad x_i^* \left( \nu^* - \frac{1}{\alpha_i + x_i^*} \right) = 0, \qquad i = 1, \cdots, n.
$$

分情况讨论：

1. 若 $\nu^* < \dfrac{1}{\alpha_i}$，根据 $\nu^* \ge \dfrac{1}{\alpha_i + x_i^*}$，可得 $\dfrac{1}{\alpha_i} > \nu^* \ge \dfrac{1}{\alpha_i + x_i^*} \Rightarrow x_i^* > 0$；

   于是，由互补条件可知 $\lambda_i^* = 0$，此时 $x_i^* = \dfrac{1}{\nu^*} - \alpha_i$；

2. 若 $\nu^* > \dfrac{1}{\alpha_i}$，则由 $x_i^* \ge 0$ 可知 $\nu^* > \dfrac{1}{\alpha_i + x_i^*}$。再由 $x_i^*(\nu^* - 1/(\alpha_i + x_i^*)) = 0$，可知 $x_i^* = 0$；

3. 若 $\nu^* = \dfrac{1}{\alpha_i}$，也可根据 $x_i^*(\nu^* - 1/(\alpha_i + x_i^*)) = 0$ 推出 $x_i^* = 0$。

综上，

$$
x_i^* = \max \left\{ 0,\ \frac{1}{\nu^*} - \alpha_i \right\}, \qquad \text{其中 } \nu^* \text{ 满足 } \sum_{i=1}^n \max \left\{ 0,\ \frac{1}{\nu^*} - \alpha_i \right\} = 1;
$$

![注水算法示意图](assets/Chapter02/p60_water_filling.png)

*图：求解该问题 KKT 点的算法有个很“形象”的名称：**注水算法**。假设我们有一口底部不平整的缸，$\alpha_i$ 是缸底第 $i$ 片区域的高度。逐渐向缸中注水，记水位为 $\dfrac{1}{\nu}$。不断注水直至总水量为 $1$。此时，第 $i$ 个区域对应的水位深度即为 $x_i^*$！ [P.60]*
