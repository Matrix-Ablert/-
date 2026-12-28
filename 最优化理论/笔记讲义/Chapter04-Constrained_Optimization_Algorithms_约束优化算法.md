# 第四章：约束优化算法

> 原课件：[`opt_chapter4.pdf`](../课件/opt_chapter4.pdf)｜总页数：`67` 页

> [!NOTE]
> **主讲人**：王晓（https://wangxiao07.github.io/）｜**学期**：2026 年秋

## 本章大纲 (Outline) `[P.1-2]`

1. 罚函数法
2. 增广拉格朗日乘子法
3. 交替方向乘子法
4. 分布式优化简介
5. 扩展：线性规划内点法简介（扩展，不要求掌握）
6. 扩展：对偶算法在最优传输上的应用（扩展，不要求掌握）

---

## 一、罚函数法 `[P.2-8]`

### 1.1 约束优化问题 `[P.3]`

在本章，我们将学习求解约束优化问题的相关算法。

**一般约束优化问题**

$$
\min_{x} \; f_0(x) \quad \text{s.t.} \quad x \in \mathcal{X},
$$

其中 $\mathcal{X} \in \mathbb{R}^n$ 为问题的可行域。

> **原课件注**：原课件此处写作 $\mathcal{X} \in \mathbb{R}^n$，严格写法应为 $\mathcal{X} \subseteq \mathbb{R}^n$。

- **难点**：由于约束的存在，前面学习过的无约束优化算法**无法直接应用**于求解约束优化问题。
- 以**梯度下降法**为例，对于约束优化问题而言：
  - 沿着**负梯度方向**更新所得的点**不一定可行**，即：

    $$
    x^{k+1} = x^k - \alpha_k \nabla f_0(x^k), \quad \text{但是 } x^{k+1} \notin \mathcal{X}.
    $$

  - 目标函数的梯度在最优解处也未必是零向量，即：

    $$
    x^* \in \arg\min_{x \in \mathcal{X}} f_0(x), \quad \text{但是 } \nabla f_0(x^*) \neq 0.
    $$

- **核心问题**：如何处理约束？

### 1.2 等式约束优化问题 `[P.4]`

**考虑等式约束的优化问题（不要求凸）**

$$
\begin{aligned}
\min_{x} \quad & f_0(x) \\
\text{s.t.} \quad & h_i(x) = 0, \quad i = 1, \cdots, p,
\end{aligned} \tag{P}
$$

其中 $f_0, h_i$ 均为连续可微函数。

- **思考**：能否巧妙地处理约束使得 $\underline{\text{约束}}$ 优化问题 $(\mathrm{P}) \to \underline{\text{无约束}}$ 优化问题？
- **思路 1**：对于一些特殊约束，可求解方程组 $h_i(x) = 0$，消去部分变量，代入目标函数，将问题转化为无约束优化问题。但是，一般而言，求解非线性方程组是十分困难的！
- **思路 2**：在目标函数中加入与约束函数相关的惩罚项，通过对可行域外的点施加“惩罚”来替代原可行域约束，进而将原约束问题转化为无约束问题。
- ★ 该方法称作**罚函数法**！

### 1.3 二次罚函数法 `[P.5-6]`

**定义 1（等式约束问题的二次罚函数）**

对于上述的等式约束优化问题 $(\mathrm{P})$，它的**二次罚函数**定义为：

$$
P_E(x, \sigma) = f_0(x) + \frac{\sigma}{2} \sum_{i=1}^{p} |h_i(x)|^2,
$$

其中常数 $\sigma > 0$ 称为**罚因子**或**罚参数**。

罚函数的形式有很多种，二次罚函数是最简单且最常用的一种。

当我们**极小化二次罚函数 $P_E(x, \sigma)$** 时，可以看到：

- 对于可行域**外**的点，惩罚项为**正**，即对该点进行惩罚；
- 对于可行域**内**的点，惩罚项为 **$0$**，即对该点没有任何惩罚；
- **罚因子 $\sigma$** 控制着惩罚项的权重，当 $\sigma$ 变大时，逐步迫使 $P_E(x, \sigma)$ 的极小值点向原问题 $(\mathrm{P})$ 的可行域靠近。

**Algorithm 1：求解问题 $(\mathrm{P})$ 的二次罚函数法** `[P.6]`

1. 给定初始点 $x_0$，初始罚参数 $\sigma_0 > 0$ 和罚因子增长系数 $\rho > 1$。令 $k = 0$。
2. **while** 未达到收敛准则 **do**
3. $\quad$ 以 $x^k$ 为初始点，调用**无约束优化算法**求解

   $$
   x^{k+1} \in \arg\min_{x} \; P_E(x, \sigma_k).
   $$

4. $\quad$ 增大罚参数：$\sigma_{k+1} = \rho \sigma_k$
5. $\quad$ $k \leftarrow k + 1$;
6. **end**

**定理 1（二次罚函数法的收敛性）**

假设对 $\forall \sigma > 0$，罚函数 $P_E(x, \sigma)$ 的全局最优解都存在。设**罚因子 $\sigma_k$ 单调上升趋于无穷**，$x^{k+1}$ 是 $P_E(x, \sigma_k)$ 的一个**全局最优解**，则序列 $\{x^k\}$ 的每一个**聚点 $x^*$** 都是原问题 $(\mathrm{P})$ 的一个**全局最优解**。

### 1.4 二次罚函数法局限性的简要说明 `[P.7-8]`

设 $x^*$ 是原约束问题 $(\mathrm{P})$ 的一个最优解，且 $\nabla f_0(x^*) \neq 0$。

**注意到这样的最优解是存在的！** 否则，约束问题 $(\mathrm{P})$ 将“等价于” $\min_x \{f_0(x)\}$，约束 $h_i(x) = 0$（$i = 1, \cdots, p$）不再需要，故可用无约束优化算法直接求解。

于是，由 KKT 条件可知，**存在 Lagrange 乘子 $\lambda^* \neq 0$** 使得

$$
\begin{aligned}
\nabla f_0(x^*) + \sum_{i=1}^{p} \lambda_i^* \nabla h_i(x^*) &= 0, \\
h_i(x^*) &= 0, \quad \forall i = 1, \cdots, p.
\end{aligned} \tag{KKT-P}
$$

同时，考虑第 $k$ 步迭代时，二次罚函数法$\underline{\text{子问题}}$的最优性条件：

$$
\nabla f_0(x^{k+1}) + \sum_{i=1}^{p} \sigma_k h_i(x^{k+1}) \nabla h_i(x^{k+1}) = 0. \tag{KKT-E}
$$

对比两个 KKT 系统，若想通过**逐步极小化二次罚函数**求解原约束问题 $(\mathrm{P})$，则应要求 $x^k$ 在 $k \to \infty$ 时满足如下条件：

$$
\begin{cases}
\sigma_k h_i(x^{k+1}) \to \lambda_i^*, \\
h_i(x^{k+1}) \to 0,
\end{cases} \quad \forall i = 1, \cdots, p.
$$

由于 $\lambda^* \neq 0$，即存在 $\lambda_i \neq 0$，这样为保证上述条件成立，则需 $\sigma_k \to +\infty$。

> **原课件注**：此处“即存在 $\lambda_i \neq 0$”漏写了上标 `*`，应为 $\lambda_i^* \neq 0$。

然而，**罚因子 $\sigma_k \to +\infty$ 将使得二次罚函数问题的求解出现数值问题！**

- **思考**：如何改进罚方法，减弱对罚因子 $\sigma_k \to +\infty$ 的要求？

---

## 二、增广拉格朗日乘子法 `[P.9-26]`

### 2.1 等式约束问题的 ALM `[P.10]`

- ★ 采用**增广拉格朗日函数法**（Augmented Lagrangian Method, ALM）

回顾等式约束优化问题（**不要求凸**）：

$$
\begin{aligned}
\min_{x} \quad & f_0(x) \\
\text{s.t.} \quad & h_i(x) = 0, \quad i = 1, \cdots, p.
\end{aligned} \tag{P}
$$

问题 $(\mathrm{P})$ 的**增广拉格朗日函数**定义如下：

$$
L_\sigma(x, \lambda) = f_0(x) + \sum_{i=1}^{p} \lambda_i h_i(x) + \frac{\sigma}{2} \sum_{i=1}^{p} |h_i(x)|^2.
$$

它可以看作是 $\underline{\text{Lagrange 函数}}$ 和 $\underline{\text{二次罚函数}}$ 的组合。

于是，我们可以给出**增广拉格朗日函数法**的迭代框架：令 $\rho > 1$，

$$
(\mathrm{ALM}) \quad \begin{cases}
x^{k+1} \in \arg\min\limits_{x} \; L_{\sigma_k}(x, \lambda^k), \\[4pt]
\lambda_i^{k+1} = \lambda_i^k + \sigma_k h_i(x^{k+1}), \quad i = 1, \cdots, p, \\[4pt]
\sigma_{k+1} = \rho \sigma_k,
\end{cases}
$$

### 2.2 ALM 的构造思想 `[P.11-12]`

假设 $(x^*, \lambda^*)$ 是 $(\mathrm{P})$ 的**原对偶最优解**。考虑 $(\mathrm{P})$ 的 KKT 条件：

$$
\begin{aligned}
\nabla f_0(x^*) + \sum_{i=1}^{p} \lambda_i^* \nabla h_i(x^*) &= 0, \\
h_i(x^*) &= 0, \quad \forall i = 1, \cdots, p.
\end{aligned} \tag{KKT-P}
$$

同时，考虑第 $k$ 步迭代时，ALM 子问题的最优性条件：

$$
\begin{aligned}
& x^{k+1} \in \arg\min_{x} \; L_{\sigma_k}(x, \lambda^k) \implies \nabla_x L_{\sigma_k}(x^{k+1}, \lambda^k) = 0, \\
\implies \quad & \nabla f_0(x^{k+1}) + \sum_{i=1}^{p} \bigl(\lambda_i^k + \sigma_k h_i(x^{k+1})\bigr) \nabla h_i(x^{k+1}) = 0.
\end{aligned}
$$

对比两个 KKT 系统，若想通过**逐步极小化增广拉格朗日函数**来求解原约束问题 $(\mathrm{P})$，则应要求 $x^k$ 在 $k \to \infty$ 时满足如下条件：

$$
\begin{cases}
\lambda_i^k + \sigma_k h_i(x^{k+1}) \to \lambda_i^*, \\
h_i(x^{k+1}) \to 0,
\end{cases} \quad \forall i = 1, \cdots, p.
$$

可观察到：相较二次罚函数法，为保证上述条件成立，**增广拉格朗日函数法**的迭代格式对罚因子 $\sigma_k$ 的要求可以减弱，可以**不要求 $\sigma_k \to \infty$**！

**总结**：

- $L_\sigma(x, \lambda)$ 在 Lagrange 函数的基础上，添加了等式约束的二次罚函数；
- $L_\sigma(x, \lambda)$ 在二次罚函数的基础上，引入了 Lagrange 乘子，添加了一次（线性）项，包含了**对偶信息**；
- 因此，$L_\sigma(x, \lambda)$ 是 $\underline{\text{Lagrange 函数}}$ 和 $\underline{\text{二次罚函数}}$ 的组合。
- 通过**合理地更新乘子 $\lambda^k$** 可以减弱二次罚函数法对 $\sigma \to +\infty$ 的要求。
- 事实上，受 $\lambda_i^k + \sigma_k h_i(x^{k+1}) \to \lambda_i^*$ 启发，考虑如下方式更新乘子：

  $$
  \lambda_i^{k+1} = \lambda_i^k + \sigma_k h_i(x^{k+1}).
  $$

### 2.3 罚因子 $\sigma_k$ 的更新 `[P.13]`

更新罚因子 $\sigma_k$ 时，应考虑如下的问题：

- **$\sigma_k$ 不应增长过快**：
  - ★ 与二次罚函数法类似，过大的罚因子 $\sigma_k$ 会导致增广拉格朗日函数法子问题 $\min_x L_{\sigma_k}(x, \lambda^k)$ 变的**病态（ill-conditioned）**，求解更加困难；
  - ★ **热启动（warm-start）**：在第 $k$ 步迭代，可利用第 $k-1$ 步得到的解 $x^{k-1}$ 作为求解第 $k$ 步子问题的初始点，加快实际计算效率；
- **$\sigma_k$ 也不应增长过慢**：过慢的增长可能导致“惩罚”不足，可行性无法得到有效保证，降低算法整体的收敛速度。

在实际应用增广拉格朗日方法时，应该控制 $\sigma_k$ 的增长维持在一个合理的速度区间内。一个经验的方法是取增长因子 $\rho \in [2, 10]$。同时，也可以根据 KKT 残差信息自适应的调节 $\sigma_k$ 的大小。

### 2.4 ALM 的收敛性 `[P.14-15]`

#### ALM 的收敛性 I `[P.14]`

通过假设 **Lagrange 乘子序列的有界性**以及**收敛点处的约束规范条件**，可以证明增广拉格朗日函数法迭代产成的点列 $\{x^k\}$ 若有收敛子列，则该子列将收敛到问题 $(\mathrm{P})$ 的一个 KKT 点 $^{1}$。

**定理 2（增广拉格朗日函数法的收敛性 I（不要求凸））**

假设 Lagrange 乘子序列 $\{\lambda^k\}$ 是**有界的**，罚因子 **$\sigma_k \to +\infty$**，增广拉格朗日函数法产成的点列 $\{x^k\}$ 有一个收敛子列 $\{x^{k_j+1}\}$ 收敛到 $x^*$，且在点 $x^*$ 处**线性独立约束规范条件 LICQ$^{1}$** 成立。那么，存在 $\lambda^*$，满足

$$
\lambda^{k_j+1} \to \lambda^*, \quad j \to \infty,
$$

$$
\nabla f(x^*) + \sum_{i=1}^{p} \lambda_i^* \nabla h_i(x^*) = 0,
$$

$$
h_i(x^*) = 0, \quad i = 1, \cdots, p.
$$

> **脚注（原课件）**：
> - $^{1}$ 关于增广拉格朗日函数法收敛性的详细分析，可参考教材“最优化：建模、算法与理论，刘浩洋，户将，李勇锋，文再文，高教出版社，2021”的第七章第二节。
> - $^{1}$ LICQ 指 $\{\nabla h_1(x^*), \nabla h_2(x^*), \cdots, \nabla h_p(x^*)\}$ 线性无关。

> **原课件注**：原课件定理 2 中两条脚注编号均写作 `1`；且 KKT 方程中写作 $\nabla f(x^*)$（前文记号为 $\nabla f_0(x^*)$），“产成”应为“产生”。

#### ALM 的收敛性 II `[P.15]`

**定理 3（增广拉格朗日函数法的收敛性 II（不要求凸））**

假设 $x^*, \lambda^*$ 分别是问题 $(\mathrm{P})$ 的**严格局部极小解**和**相应的乘子**，且存在**充分大的常数 $\bar{\sigma} > 0$** 和**充分小的常数 $\delta > 0$**，使得对某个 $k$ 有

$$
\sigma_k \geqslant \bar{\sigma}, \quad \sigma_k^{-1} \|\lambda^k - \lambda^*\| < \delta,
$$

则

$$
\lambda^k \to \lambda^*, \quad x^k \to x^*.
$$

同时，有以下结论成立：

- 若 $\limsup\limits_{k \to +\infty} \sigma_k < +\infty$ 且 $\lambda^k \neq \lambda^*, \, \forall k$，则 $\{\lambda^k\}$ 收敛到 $\lambda^*$ 的速度是 **$Q$-线性的**；
- 若 $\limsup\limits_{k \to +\infty} \sigma_k = +\infty$ 且 $\lambda^k \neq \lambda^*, \, \forall k$，则 $\{\lambda^k\}$ 收敛到 $\lambda^*$ 的速度是 **$Q$-超线性的**。

- ★ 由上述结论可见，**增广拉格朗日函数法**不需要 $\sigma_k \to +\infty$ 即可保证收敛性！
- ★ 对于**凸问题**，增广拉格朗日函数法可以在更弱的条件下得到更好的收敛性结果；参见 “R.T. Rockafellar. Augmented Lagrangians and applications of the proximal point algorithm in convex programming. Math. Oper. Res., 1(2): 97–116, 1976.”

### 2.5 案例：基追踪问题 `[P.16]`

基追踪问题来源于压缩感知领域，它的数学形式可以写为

$$
\min_{x \in \mathbb{R}^n} \; \|x\|_1 \quad \text{s.t.} \quad Ax = b, \tag{P}
$$

其中 $A \in \mathbb{R}^{m \times n}$ ($m \leqslant n$)，$b \in \mathbb{R}^m$。

引入乘子 $\lambda$ 和罚因子 $\sigma$，可以写出其增广拉格朗日函数：

$$
L_\sigma(x, \lambda) = \|x\|_1 + \lambda^\top (Ax - b) + \frac{\sigma}{2} \|Ax - b\|_2^2.
$$

这样，求解问题 $(\mathrm{P})$ 的 ALM 如下：令 $\rho > 1$ 和 $\bar{\sigma} \le +\infty$，

$$
\begin{cases}
x^{k+1} = \arg\min\limits_{x} \bigl\{ L_{\sigma_k}(x, \lambda^k) \bigr\} = \arg\min\limits_{x} \left\{ \|x\|_1 + \dfrac{\sigma_k}{2} \bigl\| Ax - b + \sigma_k^{-1} \lambda^k \bigr\|_2^2 \right\}, \\[8pt]
\lambda^{k+1} = \lambda^k + \sigma_k (Ax^{k+1} - b), \\[4pt]
\sigma_{k+1} = \min\{ \rho \sigma_k, \, \bar{\sigma} \}.
\end{cases}
$$

**注意**：ALM 的子问题一般**无显式解**，需调用其它有效算法迭代求解，因此一般**只能得到一个近似解**！

于是，需要构建**非精确 ALM**，以符合实际情形！本课程将不再介绍。

### 2.6 * 一般约束问题的 ALM（不要求掌握） `[P.17-22]`

> [!NOTE]
> **原课件标 `*`**：本小节在原课件标题中标有 `*`，不要求掌握，仅作完整留档与查阅参考。

**考虑带有不等式约束的优化问题（不要求凸）**：

$$
\begin{aligned}
\min_{x} \quad & f_0(x) \\
\text{s.t.} \quad & h_i(x) = 0, \quad i = 1, \cdots, p, \\
& g_j(x) \leqslant 0, \quad j = 1, \cdots, m,
\end{aligned}
$$

其中 $f_0, h_i, g_j$ 均为**连续可微函数**。

对不等式约束 $g_j(x) \leqslant 0$ 引入**松弛变量 $s_j$**，得到如下等价形式：

$$
\begin{aligned}
\min_{x,\, s} \quad & f_0(x) \\
\text{s.t.} \quad & h_i(x) = 0, \quad i = 1, \cdots, p, \\
& g_j(x) + s_j = 0, \quad j = 1, \cdots, m, \\
& s_j \geqslant 0, \quad j = 1, \cdots, m.
\end{aligned} \tag{▲}
$$

然后，**将非负约束改写成示性函数加到目标函数中**，得到原问题的一个等价形式： `[P.18]`

$$
\begin{aligned}
\min_{x,\, s} \quad & f_0(x) + I_{\ge 0}(s) \\
\text{s.t.} \quad & h_i(x) = 0, \quad i = 1, \cdots, p, \\
& g_j(x) + s_j = 0, \quad j = 1, \cdots, m,
\end{aligned}
$$

其中

$$
I_{\ge 0}(s) = \begin{cases}
0, & s_j \geqslant 0, \; j = 1, \cdots, m, \\
+\infty, & \text{otherwise}.
\end{cases}
$$

写出上述等价问题的增广拉格朗日函数：

$$
\begin{aligned}
\widetilde{L}_\sigma(x, s, \lambda, \mu) &= f_0(x) + I_{\ge 0}(s) + \sum_{i=1}^{p} \lambda_i h_i(x) + \sum_{j=1}^{m} \mu_j \bigl(g_j(x) + s_j\bigr) \\
&\quad + \frac{\sigma}{2} \left( \sum_{i=1}^{p} h_i^2(x) + \sum_{j=1}^{m} \bigl(g_j(x) + s_j\bigr)^2 \right).
\end{aligned}
$$

于是，可以得到求解不等式约束优化问题的 ALM： `[P.19]`

$$
\begin{cases}
(x^{k+1}, s^{k+1}) = \arg\min\limits_{x,\, s} \; \widetilde{L}_{\sigma_k}(x, s, \lambda^k, \mu^k), \\[4pt]
\lambda_i^{k+1} = \lambda_i^k + \sigma_k h_i(x^{k+1}), \quad i = 1, \cdots, p, \\[4pt]
\mu_j^{k+1} = \mu_j^k + \sigma_k \bigl(g_j(x^{k+1}) + s_j^{k+1}\bigr), \quad j = 1, \cdots, m, \\[4pt]
\sigma_{k+1} = \rho \sigma_k.
\end{cases}
$$

可观察到，上述 ALM 是**借助引入松弛变量 $s$** 转化为 $\underline{\text{等式约束问题}}$ 得到的！

- **思考**：是否可以进一步**消去松弛变量 $s$** 使迭代格式只与 $x$ 和乘子 $\lambda, \mu$ 有关？
- **回答**：可以的！

观察上述 ALM 中的子问题： `[P.20]`

$$
\min_{x,\, s} \; \widetilde{L}_{\sigma_k}(x, s, \lambda^k, \mu^k) = \min_{x} \left\{ \min_{s} \; \widetilde{L}_{\sigma_k}(x, s, \lambda^k, \mu^k) \right\}. \tag{$\star$}
$$

于是，对任意 $x$，关于 $s$ 的子问题为

$$
\min_{s} \; I_{\ge 0}(s) + \sum_{j=1}^{m} \mu_j^k \bigl(g_j(x) + s_j\bigr) + \frac{\sigma_k}{2} \sum_{j=1}^{m} \bigl(g_j(x) + s_j\bigr)^2.
$$

显然，这是一个关于 $s$ 的二次优化问题，易分析可得最优解为：

$$
s_j^{*, x} = \max\left\{ -\frac{\mu_j^k}{\sigma_k} - g_j(x), \; 0 \right\}, \quad j = 1, \cdots, m.
$$

这样，**最优解 $s^{*, x}$ 可以用 $x$ 显式表达出来！** 再将该表达式代入问题 $(\star)$ 即得到只关于 $x$ 的子问题。

具体来说，将上述 $s^{*, x}$ 的表达式代入问题 $(\star)$，可得 `[P.21]`

$$
\begin{aligned}
& \min_{x,\, s} \; \widetilde{L}_{\sigma_k}(x, s, \lambda^k, \mu^k) \\
={}& \min_{x} \underbrace{\left\{
\begin{aligned}
& f_0(x) + \sum_{i=1}^{p} \lambda_i h_i(x) + \frac{\sigma_k}{2} \sum_{i=1}^{p} h_i^2(x) \\
& \qquad + \frac{\sigma_k}{2} \sum_{j=1}^{m} \left( \max\left\{ \frac{\mu_j^k}{\sigma_k} + g_j(x), \; 0 \right\}^2 - \frac{(\mu_j^k)^2}{\sigma_k^2} \right)
\end{aligned}
\right\}}_{=: \, L_{\sigma_k}(x, \lambda^k, \mu^k)}
\end{aligned}
$$

> **原课件注**：原课件 `[P.21]` 大括号第一行的 $\lambda_i$ 漏写了上标 $k$，应为 $\lambda_i^k$。

这样，我们便消去了松弛变量 $s$，得到只关于 $x$ 的极小化子问题。于是，有

$$
\begin{cases}
x^{k+1} = \arg\min\limits_{x} \; L_{\sigma_k}(x, \lambda^k, \mu^k), \\[8pt]
s_j^{k+1} = \max\left\{ -\dfrac{\mu_j^k}{\sigma_k} - g_j(x^{k+1}), \; 0 \right\}, \quad j = 1, \cdots, m.
\end{cases}
$$

进一步，再将 $s_j^{k+1}$ 的表达式直接代入 $\mu_j^{k+1}$ 中，得到 `[P.22]`

$$
\mu_j^{k+1} = \max\bigl\{ \mu_j^k + \sigma_k g_j(x^{k+1}), \; 0 \bigr\}, \quad j = 1, 2, \cdots, m.
$$

综上，对于一般约束优化问题，其增广拉格朗日函数法的迭代框架如下：

$$
\begin{cases}
x^{k+1} = \arg\min\limits_{x} \; L_{\sigma_k}(x, \lambda^k, \mu^k), \\[4pt]
\lambda_i^{k+1} = \lambda_i^k + \sigma_k h_i(x^{k+1}), \quad i = 1, 2, \cdots, p, \\[4pt]
\mu_j^{k+1} = \max\bigl\{ \mu_j^k + \sigma_k g_j(x^{k+1}), \; 0 \bigr\}, \quad j = 1, 2, \cdots, m, \\[4pt]
\sigma_{k+1} = \rho \sigma_k.
\end{cases}
$$

这里，$L_{\sigma_k}(x, \lambda^k, \mu^k)$ 称作是一般约束优化问题的增广拉格朗日函数！

### 2.7 * 与邻近点算法的联系（不要求掌握） `[P.23-26]`

> [!NOTE]
> **原课件标 `*`**：本小节在原课件标题中标有 `*`，不要求掌握，仅作完整留档与查阅参考。

考虑有线性等式约束的**凸优化**问题：

$$
\min_{x} \; f_0(x) \quad \text{s.t.} \quad Ax = b,
$$

其中 $f_0$ 是适当闭凸函数。求解该问题的**增广拉格朗日函数法**如下：

$$
\begin{aligned}
x^{k+1} &\in \arg\min_{x} \left\{ f_0(x) + \langle \lambda^k, Ax - b \rangle + \frac{\sigma_k}{2} \|Ax - b\|^2 \right\} \\
\lambda^{k+1} &= \lambda^k + \sigma_k (Ax^{k+1} - b)
\end{aligned}
$$

下面，我们将分析：

> **用增广拉格朗日函数法求解$\underline{\text{原问题}}$ $\iff$ 用邻近点算法求解$\underline{\text{对偶问题}}$**

首先，利用**共轭函数**写出原问题的 Lagrange 对偶函数：

$$
\begin{aligned}
g(\lambda) &:= \inf_{x} \{ L(x, \lambda) \} = \inf_{x} \{ f_0(x) + \langle A^\top \lambda, x \rangle \} - b^\top \lambda \\
&= -f_0^*(-A^\top \lambda) - b^\top \lambda
\end{aligned}
$$

于是，得到如下对偶问题： `[P.24]`

$$
\begin{gathered}
\max_{\lambda} \; g(\lambda) := -f_0^*(-A^\top \lambda) - b^\top \lambda \\
\Updownarrow \\
\min_{\lambda} \; \tilde{g}(\lambda) := f_0^*(-A^\top \lambda) + b^\top \lambda
\end{gathered}
$$

这样，求解对偶问题的**邻近点算法**如下：

$$
\begin{aligned}
\lambda^{k+1} &= \arg\min_{\lambda} \left\{ \tilde{g}(\lambda) + \frac{1}{2\sigma_k} \|\lambda - \lambda^k\|^2 \right\} \\
&\Updownarrow \quad \text{根据最优性条件} \\
\lambda^{k+1} &\in \lambda^k - \sigma_k \partial \tilde{g}(\lambda^{k+1}) \\
&= \lambda^k - \sigma_k \bigl( -A \partial f_0^*(-A^\top \lambda^{k+1}) + b \bigr) \\
&= \lambda^k + \sigma_k \bigl( A \partial f_0^*(-A^\top \lambda^{k+1}) - b \bigr)
\end{aligned}
$$

由上述关系可知，求解$\underline{\text{对偶问题}}$的**邻近点算法**等价于在每一迭代步，寻找 $\lambda^{k+1}$ 以及 $x^{k+1} \in \partial f_0^*(-A\lambda^{k+1})$ 满足以下关系： `[P.25]`

> **原课件注**：原课件 `[P.25]` 正文行内写作 $x^{k+1} \in \partial f_0^*(-A\lambda^{k+1})$，漏写了转置符号 $^\top$；下方公式中已正确写作 $x^{k+1} \in \partial f_0^*(-A^\top \lambda^{k+1})$。

$$
\begin{gathered}
\begin{cases}
x^{k+1} \in \partial f_0^*(-A^\top \lambda^{k+1}) \\
\lambda^{k+1} = \lambda^k + \sigma_k (Ax^{k+1} - b)
\end{cases} \\
\Updownarrow \quad \text{根据次微分的性质} \\
\begin{cases}
-A^\top \lambda^{k+1} \in \partial f_0(x^{k+1}) \\
\lambda^{k+1} = \lambda^k + \sigma_k (Ax^{k+1} - b)
\end{cases} \\
\Updownarrow \quad \text{将 } \lambda^{k+1} \text{ 代入第一式} \\
\begin{cases}
-A^\top \bigl( \lambda^k + \sigma_k (Ax^{k+1} - b) \bigr) \in \partial f_0(x^{k+1}) \\
\lambda^{k+1} = \lambda^k + \sigma_k (Ax^{k+1} - b)
\end{cases}
\end{gathered}
$$

进一步，整理关系式 $-A^\top \bigl( \lambda^k + \sigma_k (Ax^{k+1} - b) \bigr) \in \partial f_0(x^{k+1})$，有 `[P.26]`

$$
\begin{gathered}
0 \in \partial f_0(x^{k+1}) + A^\top \lambda^k + \sigma_k A^\top (Ax^{k+1} - b) \\
\Updownarrow \quad \text{根据最优性条件} \\
x^{k+1} \in \arg\min_{x} \left\{ f_0(x) + \langle \lambda^k, Ax - b \rangle + \frac{\sigma_k}{2} \|Ax - b\|^2 \right\}
\end{gathered}
$$

综上，可以看到求解$\underline{\text{对偶问题}}$的**邻近点算法**等价于在每一迭代步，寻找 $\lambda^{k+1}$ 以及 $x^{k+1}$ 满足以下关系：

$$
\begin{cases}
x^{k+1} \in \arg\min\limits_{x} \left\{ f_0(x) + \langle \lambda^k, Ax - b \rangle + \dfrac{\sigma_k}{2} \|Ax - b\|^2 \right\}, \\[6pt]
\lambda^{k+1} = \lambda^k + \sigma_k (Ax^{k+1} - b).
\end{cases}
$$

这便得到了求解$\underline{\text{原问题}}$的**增广拉格朗日函数法**。

---

## 三、交替方向乘子法 `[P.27-43]`

### 3.1 问题背景 `[P.28-29]`

考虑具有**两块可分结构**的线性约束凸优化问题：

$$
\begin{aligned}
\min_{x \in \mathbb{R}^n,\, y \in \mathbb{R}^m} \quad & f(x) + g(y) \\
\text{s.t.} \quad & Ax + By = b,
\end{aligned}
\qquad (\mathrm{P})
$$

其中 $f : \mathbb{R}^n \to \mathbb{R}$ 和 $g : \mathbb{R}^m \to \mathbb{R}$ 均是**凸函数**（**均不要求光滑性**），$A \in \mathbb{R}^{p \times n}$，$B \in \mathbb{R}^{p \times m}$ 和 $b \in \mathbb{R}^p$ 给定。

> **原课件注**：此处课件将 $f, g$ 的值域写作 $\mathbb{R}$，但在后续 `[P.29]`、`[P.41]` 中亦允许它们取 $+\infty$（如集合示性函数 $\delta_{\mathcal{C}}$），即广义实值凸函数 $f : \mathbb{R}^n \to \mathbb{R} \cup \{+\infty\}$、$g : \mathbb{R}^m \to \mathbb{R} \cup \{+\infty\}$。

**问题特点：**

- 具有**两块变量 $x, y$** 和**可分离的两个目标函数 $f, g$**；
- 但是**变量 $x, y$ 被线性约束 $Ax + By = b$ 耦合在一起**；
- 另外 $f$ 和 $g$ **均不要求光滑性**。

★ 常见的无约束和有约束优化问题都可以通过简单变换表示为该问题形式。`[P.28]`

**常见转化示例 `[P.29]`：**

- **复合型无约束优化问题**：（$f, g$ **均不要求光滑性**）

  $$
  \min_{x} \; f(x) + g(x).
  $$

  引入新变量 $y$，令 $y = x$，将问题转化如下：

  $$
  \Longrightarrow \quad \min_{x,\, y} \; f(x) + g(y) \quad \text{s.t.} \quad x - y = 0.
  $$

- **带线性变换的无约束优化问题**：（$f, g$ **均不要求光滑性**）

  $$
  \min_{x} \; f(x) + g(Ax).
  $$

  引入新变量 $y$，令 $y = Ax$，将问题转化如下：

  $$
  \Longrightarrow \quad \min_{x,\, y} \; f(x) + g(y) \quad \text{s.t.} \quad Ax - y = 0.
  $$

- **集合 $\mathcal{C} \subset \mathbb{R}^n$ 上的约束优化问题**：

  $$
  \min_{x} \; f(x) \quad \text{s.t.} \quad x \in \mathcal{C}.
  $$

  引入新变量 $y$ 和集合 $\mathcal{C}$ 的示性函数 $\delta_{\mathcal{C}}$，令 $y = x$，将问题转化如下：

  $$
  \Longrightarrow \quad \min_{x,\, y} \; f(x) + \delta_{\mathcal{C}}(y) \quad \text{s.t.} \quad x - y = 0.
  $$

### 3.2 问题的求解 `[P.30-31]`

下面，讨论如何求解问题 $(\mathrm{P})$？回顾上一节，可以考虑应用**增广拉格朗日函数法（ALM）**！

首先，写出问题 $(\mathrm{P})$ 的增广拉格朗日函数：

$$
L_{\sigma}(x, y, \lambda) = f(x) + g(y) + \lambda^{\top}(Ax + By - b) + \frac{\sigma}{2}\|Ax + By - b\|_2^2.
$$

然后，ALM 的迭代格式如下：（令 $\rho > 1$ 和 $\bar{\sigma} \le +\infty$）

$$
\left\{
\begin{aligned}
(x^{k+1}, y^{k+1}) &= \arg\min_{x,\, y} \; L_{\sigma_k}(x, y, \lambda^k), \\
\lambda^{k+1} &= \lambda^k + \sigma_k (Ax^{k+1} + By^{k+1} - b), \\
\sigma_{k+1} &= \min\{\rho \sigma_k,\, \bar{\sigma}\}.
\end{aligned}
\right.
$$

可以观察到，ALM 的子问题需要对变量 $x$ 和 $y$ **同时**作极小化！

**思考**：如果对变量 $x$ 和 $y$ 同时作极小化的难度过大该怎么办？`[P.30]`

**一种简单策略**：对变量 $x$ 和 $y$ 进行**逐个击破**，即对 $x$ 和 $y$ **依次作极小化**！具体来说，考虑：

$$
(x^{k+1}, y^{k+1}) = \arg\min_{x,\, y} \; L_{\sigma_k}(x, y, \lambda^k)
$$

$$
\Downarrow \quad \text{对 } x \text{ 和 } y \text{ 依次作极小化}
$$

$$
\left\{
\begin{aligned}
x^{k+1} &= \arg\min_{x} \; L_{\sigma_k}(x, y^k, \lambda^k) \\
&= \arg\min_{x} \left\{ f(x) + (\lambda^k)^{\top}(Ax + By^k - b) + \frac{\sigma_k}{2}\|Ax + By^k - b\|_2^2 \right\} \\
y^{k+1} &= \arg\min_{y} \; L_{\sigma_k}(x^{k+1}, y, \lambda^k) \\
&= \arg\min_{y} \left\{ g(y) + (\lambda^k)^{\top}(Ax^{k+1} + By - b) + \frac{\sigma_k}{2}\|Ax^{k+1} + By - b\|_2^2 \right\}
\end{aligned}
\right.
$$

相较 $(x, y)$-子问题，上述 $x$-子问题和 $y$-子问题的**规模更小**，求解一般要**更加容易**，特别是当问题自身还有特殊结构时。`[P.31]`

### 3.3 交替方向乘子法（ADMM）`[P.32]`

回顾 ADMM 所求解的问题类型：

$$
\begin{aligned}
\min_{x \in \mathbb{R}^n,\, y \in \mathbb{R}^m} \quad & f(x) + g(y) \\
\text{s.t.} \quad & Ax + By = b.
\end{aligned}
$$

基于上述“**逐个击破**”的思想，可以给出求解问题 $(\mathrm{P})$ 的**交替方向乘子法（Alternating Direction Method of Multipliers, ADMM）**：

$$
\left\{
\begin{aligned}
x^{k+1} &= \arg\min_{x} \; L_{\sigma}(x, y^k, \lambda^k), \\
y^{k+1} &= \arg\min_{y} \; L_{\sigma}(x^{k+1}, y, \lambda^k), \\
\lambda^{k+1} &= \lambda^k + \tau \sigma \left(Ax^{k+1} + By^{k+1} - b\right),
\end{aligned}
\right.
$$

其中 $\sigma > 0$ 为罚因子，$\tau \in \left(0, \frac{1+\sqrt{5}}{2}\right)$ 为对偶步长。

### 3.4 ADMM 的收敛性 `[P.33]`

> **定理 4（ADMM 的收敛性）**
>
> 假设：
> 1. $f$ 和 $g$ 均为凸函数，问题 $(\mathrm{P})$ 的 KKT 系统解集非空；
> 2. ADMM 迭代的**每个子问题强凸**。
>
> 那么，对任意 $\sigma > 0$ 和 $\tau \in \left(0, \frac{1+\sqrt{5}}{2}\right)$，由 ADMM 迭代产生的序列 $\{(x^k, y^k, \lambda^k)\}$ 收敛到问题 $(\mathrm{P})$ 的一个 KKT 点。

**扩展思考**：ADMM 是否可以进一步推广，用于求解如下**三块（或更多块）**可分结构的问题？

$$
\begin{aligned}
\min_{x,\, y,\, z} \quad & f(x) + g(y) + h(z) \\
\text{s.t.} \quad & Ax + By + Cz = d.
\end{aligned}
$$

**回答**：**形式上可以，但不一定保证收敛！** 事实上，已有文献[^1]给出了三块 ADMM 不收敛的反例！于是，很多 ADMM 的变种算法被相继提出，基本思路都是对 ADMM 作适当的修正。

[^1]: 参见 “C. Chen, B. He, Y. Ye, and X. Yuan. The direct extension of ADMM for multi-block convex minimization problems is not necessarily convergent. *Mathematical Programming*, 155(1): 57–79, 2016.”

### 3.5 案例：LASSO 问题 `[P.34]`

下面，讨论如何应用 ADMM 求解 LASSO 问题：

$$
\min_{x \in \mathbb{R}^n} \quad \frac{1}{2}\|Ax - b\|^2 + \lambda \|x\|_1,
$$

其中 $A \in \mathbb{R}^{p \times n}$，$b \in \mathbb{R}^p$ 以及 $\lambda > 0$。

- **思路一**：从**原问题**入手求解。
  - 需将<u>原问题</u>等价变换为 <u>ADMM 可求解的问题形式</u>。
- **思路二**：从**对偶问题**入手求解。
  - 需先求出<u>对偶问题</u>，再将其等价变换为 <u>ADMM 可求解的问题形式</u>。

### 3.6 求解 LASSO 原问题 `[P.35-38]`

**思路一**：从**原问题**入手求解。

#### 方法 I：引入辅助变量 $y = Ax - b$ `[P.35-36]`

将原问题等价变换为：

$$
\begin{aligned}
\min_{x,\, y} \quad & \underbrace{\lambda \|x\|_1}_{f(x)} + \underbrace{\frac{1}{2}\|y\|^2}_{g(y)}, \\
\text{s.t.} \quad & Ax - b = y.
\end{aligned}
$$

为约束 $Ax - b = y$ 引入拉格朗日乘子 $z$，并写出增广拉格朗日函数：

$$
L_{\sigma}(x, y, z) = \lambda \|x\|_1 + \frac{1}{2}\|y\|^2 + \langle z, Ax - y - b \rangle + \frac{\sigma}{2}\|Ax - y - b\|^2.
$$

`[P.35]`

这样，可以写出 ADMM 的迭代格式如下：

$$
\left\{
\begin{aligned}
x^{k+1} &= \arg\min_{x} \; L_{\sigma}(x, y^k, z^k) \\
&= \arg\min_{x} \left\{ \lambda \|x\|_1 + \frac{\sigma}{2}\left\|Ax - y^k - b + \sigma^{-1} z^k\right\|^2 \right\} \\
y^{k+1} &= \arg\min_{y} \; L_{\sigma}(x^{k+1}, y, z^k) \\
&= \arg\min_{y} \left\{ \frac{1}{2}\|y\|^2 + \frac{\sigma}{2}\left\|Ax^{k+1} - y - b + \sigma^{-1} z^k\right\|^2 \right\} \\
z^{k+1} &= z^k + \tau \sigma \left(Ax^{k+1} - y^{k+1} - b\right)
\end{aligned}
\right.
$$

可以观察到，基于该变换方法得到的 ADMM，$x$-子问题本质上还是一个 **LASSO 问题**，这样将问题求解又**绕回了起点**，因此该方法显然**无法适用**！

- **思考**：是否还能应用 ADMM 求解 LASSO 原问题？
- **回答**：还是可以的，需要考虑其他“等价变换形式”！`[P.36]`

#### 方法 II：引入辅助变量 $y = x$ `[P.37-38]`

将原问题等价变换为：

$$
\begin{aligned}
\min_{x,\, y} \quad & \underbrace{\frac{1}{2}\|Ax - b\|^2}_{f(x)} + \underbrace{\lambda \|y\|_1}_{g(y)}, \\
\text{s.t.} \quad & x = y.
\end{aligned}
$$

为约束 $x = y$ 引入拉格朗日乘子 $z$，并写出增广拉格朗日函数：

$$
L_{\sigma}(x, y, z) = \frac{1}{2}\|Ax - b\|^2 + \lambda \|y\|_1 + \langle z, x - y \rangle + \frac{\sigma}{2}\|x - y\|^2.
$$

`[P.37]`

这样，可以写出 ADMM 的迭代格式如下：

$$
\left\{
\begin{aligned}
x^{k+1} &= \arg\min_{x} \; L_{\sigma}(x, y^k, z^k) \\
&= \arg\min_{x} \left\{ \frac{1}{2}\|Ax - b\|^2 + \frac{\sigma}{2}\left\|x - y^k + \sigma^{-1} z^k\right\|^2 \right\} \\
&= \left(A^{\top} A + \sigma I\right)^{-1} \left(A^{\top} b + \sigma y^k - z^k\right) \qquad \leftarrow \text{具有显式解！} \\
y^{k+1} &= \arg\min_{y} \; L_{\sigma}(x^{k+1}, y, z^k) \\
&= \arg\min_{y} \left\{ \lambda \|y\|_1 + \frac{\sigma}{2}\left\|x^{k+1} - y + \sigma^{-1} z^k\right\|^2 \right\} \\
&= \operatorname{prox}_{\sigma^{-1}\lambda \|\cdot\|_1}\left(x^{k+1} + \sigma^{-1} z^k\right) \qquad \leftarrow \text{具有显式解！} \\
z^{k+1} &= z^k + \tau \sigma \left(x^{k+1} - y^{k+1}\right)
\end{aligned}
\right.
$$

观察到，基于该变换方法得到的 ADMM，**所有子问题都可以有效求解**，因此该方法可以在实际中使用！

**数值技巧**：运行迭代前，先**缓存矩阵 $A^{\top} A + \sigma I$ 的分解以及 $A^{\top} b$**，以减小后续迭代的计算量。`[P.38]`

### 3.7 求解 LASSO 对偶问题 `[P.39-42]`

**思路二**：从**对偶问题**入手求解。

为此，需先导出 LASSO 的对偶问题。引入辅助变量 $y = Ax - b$，将原问题等价变换为：

$$
\min_{x,\, y} \quad \lambda \|x\|_1 + \frac{1}{2}\|y\|^2 \qquad \text{s.t.} \qquad Ax - b = y.
$$

下面，推导该问题的对偶：

**Step 1.** 为约束 $Ax - b = y$ 引入 Lagrange 乘子 $z$，并写出 Lagrange 函数：

$$
L(x, y, z) = \lambda \|x\|_1 + \frac{1}{2}\|y\|^2 + \langle z, Ax - y - b \rangle.
$$

`[P.39]`

**Step 2.** 推导 Lagrange 对偶函数：

$$
\begin{aligned}
\theta(z) &= \inf_{x,\, y} \; L(x, y, z) = \inf_{x,\, y} \left\{ \lambda \|x\|_1 + \frac{1}{2}\|y\|^2 + \langle z, Ax - y - b \rangle \right\} \\
&= \inf_{x} \left\{ \lambda \|x\|_1 + \langle A^{\top} z, x \rangle \right\} + \inf_{y} \left\{ \frac{1}{2}\|y\|^2 - \langle z, y \rangle \right\} - \langle z, b \rangle.
\end{aligned}
$$

容易分析，得到

$$
\inf_{x} \left\{ \lambda \|x\|_1 + \langle A^{\top} z, x \rangle \right\} =
\begin{cases}
0, & \|A^{\top} z\|_{\infty} \leqslant \lambda, \\
-\infty, & \text{otherwise}.
\end{cases}
$$

$$
\inf_{y} \left\{ \frac{1}{2}\|y\|^2 - \langle z, y \rangle \right\} = -\frac{1}{2}\|z\|^2.
$$

综上，可以得到 Lagrange 对偶函数：

$$
\theta(z) =
\begin{cases}
-\frac{1}{2}\|z\|^2 - \langle z, b \rangle, & \|A^{\top} z\|_{\infty} \leqslant \lambda, \\
-\infty, & \text{otherwise}.
\end{cases}
$$

`[P.40]`

**Step 3.** 写出 LASSO 的对偶问题：

$$
\begin{aligned}
\max_{z} \quad & -\frac{1}{2}\|z\|^2 - \langle z, b \rangle \\
\text{s.t.} \quad & \|A^{\top} z\|_{\infty} \leqslant \lambda
\end{aligned}
\qquad \Longleftrightarrow \qquad
\begin{aligned}
\min_{z} \quad & \frac{1}{2}\|z\|^2 + \langle z, b \rangle \\
\text{s.t.} \quad & \|A^{\top} z\|_{\infty} \leqslant \lambda.
\end{aligned}
$$

接下来，为应用 ADMM，将约束 $\|A^{\top} z\|_{\infty} \leqslant \lambda$ 用**示性函数**加入目标函数中，并**引入辅助变量 $s = A^{\top} z$**。于是，可将上述对偶问题等价变换为：

$$
\begin{aligned}
\min_{z,\, s} \quad & \underbrace{\frac{1}{2}\|z\|^2 + \langle z, b \rangle}_{f(z)} + \underbrace{\delta_{\|\cdot\|_{\infty} \leqslant \lambda}(s)}_{g(s)} \\
\text{s.t.} \quad & A^{\top} z - s = 0.
\end{aligned}
$$

为约束 $A^{\top} z - s = 0$ 引入拉格朗日乘子 $\mu$，并写出增广拉格朗日函数：

$$
L_{\sigma}(z, s, \mu) = \frac{1}{2}\|z\|^2 + \langle z, b \rangle + \delta_{\|\cdot\|_{\infty} \leqslant \lambda}(s) + \langle \mu, A^{\top} z - s \rangle + \frac{\sigma}{2}\|A^{\top} z - s\|^2.
$$

`[P.41]`

这样，可以写出 ADMM 的迭代格式如下：

$$
\left\{
\begin{aligned}
z^{k+1} &= \arg\min_{z} \; L_{\sigma}(z, s^k, \mu^k) \\
&= \arg\min_{z} \left\{ \frac{1}{2}\|z\|^2 + \langle z, b \rangle + \frac{\sigma}{2}\left\|A^{\top} z - s^k + \sigma^{-1} \mu^k\right\|^2 \right\} \\
&= \left(I + \sigma AA^{\top}\right)^{-1} \left(A(\sigma s^k - \mu^k) - b\right) \qquad \leftarrow \text{具有显式解！} \\
s^{k+1} &= \arg\min_{s} \; L_{\sigma}(z^{k+1}, s, \mu^k) \\
&= \arg\min_{s} \left\{ \delta_{\|\cdot\|_{\infty} \leqslant \lambda}(s) + \frac{\sigma}{2}\left\|A^{\top} z^{k+1} - s + \sigma^{-1} \mu^k\right\|^2 \right\} \\
&= \operatorname{prox}_{\|\cdot\|_{\infty} \leqslant \lambda}\left(A^{\top} z^{k+1} + \sigma^{-1} \mu^k\right) \qquad \leftarrow \text{具有显式解！} \\
\mu^{k+1} &= \mu^k + \tau \sigma \left(A^{\top} z^{k+1} - s^{k+1}\right)
\end{aligned}
\right.
$$

> **原课件注**：此处 $\operatorname{prox}_{\|\cdot\|_{\infty} \leqslant \lambda}(\cdot)$ 是 $\operatorname{prox}_{\delta_{\|\cdot\|_{\infty} \leqslant \lambda}}(\cdot)$ 的简写，即到 $\ell_{\infty}$ 球 $\{s \in \mathbb{R}^n : \|s\|_{\infty} \leqslant \lambda\}$ 上的欧氏投影（逐分量截断到 $[-\lambda, \lambda]$）。

可观察到，基于该变换方法得到的 ADMM，**所有子问题也都可以有效求解**，因此该方法也可以在实际中使用！

**数值技巧**：运行迭代前，先**缓存矩阵 $I + \sigma AA^{\top}$ 的分解**，以减小后续迭代的计算量。`[P.42]`

### 3.8 原始 LASSO vs 对偶 LASSO `[P.43]`

| 对比项 | LASSO 原问题（$A \in \mathbb{R}^{p \times n}$） | LASSO 对偶问题（$A \in \mathbb{R}^{p \times n}$） |
| :--- | :--- | :--- |
| **原/对偶形式** | $\min_{x \in \mathbb{R}^n} \; \frac{1}{2}\lVert Ax - b \rVert^2 + \lambda \lVert x \rVert_1$ | $\min_{z \in \mathbb{R}^p} \; \frac{1}{2}\lVert z \rVert^2 + \langle z, b \rangle \quad \text{s.t.} \quad \lVert A^{\top} z \rVert_{\infty} \leqslant \lambda$ |
| **ADMM 等价形式** | $\min_{x,\, y \in \mathbb{R}^n} \; \frac{1}{2}\lVert Ax - b \rVert^2 + \lambda \lVert y \rVert_1 \quad \text{s.t.} \quad x = y.$ | $\min_{z,\, s \in \mathbb{R}^p} \; \frac{1}{2}\lVert z \rVert^2 + \langle z, b \rangle + \delta_{\lVert \cdot \rVert_{\infty} \leqslant \lambda}(s) \quad \text{s.t.} \quad A^{\top} z - s = 0.$ |
| **ADMM 迭代格式** | **ADMM for Primal**<br>$x^{k+1} = (A^{\top} A + \sigma I)^{-1}(A^{\top} b + \sigma y^k - z^k)$<br>$y^{k+1} = \operatorname{prox}_{\sigma^{-1}\lambda \lVert \cdot \rVert_1}(x^{k+1} + \sigma^{-1} z^k)$<br>$z^{k+1} = z^k + \tau \sigma (x^{k+1} - y^{k+1})$ | **ADMM for Dual**<br>$z^{k+1} = (I + \sigma AA^{\top})^{-1}(A(\sigma s^k - \mu^k) - b)$<br>$s^{k+1} = \operatorname{prox}_{\lVert \cdot \rVert_{\infty} \leqslant \lambda}(A^{\top} z^{k+1} + \sigma^{-1} \mu^k)$<br>$\mu^{k+1} = \mu^k + \tau \sigma (A^{\top} z^{k+1} - s^{k+1})$ |
| **适用场景** | **当 $p \gg n$ 时，应用原始 ADMM** | **当 $p \ll n$ 时，应用对偶 ADMM** |

> **原课件注**：`[P.43]`（课件帧号 44/65）右侧“LASSO 对偶问题”等价形式中将变量维度写作 $z, s \in \mathbb{R}^p$，存在笔误。由于 $A \in \mathbb{R}^{p \times n}$ 且 $z \in \mathbb{R}^p$，约束为 $A^{\top} z - s = 0$，其中 $A^{\top} z \in \mathbb{R}^n$，因此正确维度应为 $z \in \mathbb{R}^p,\, s \in \mathbb{R}^n$（相应乘子 $\mu \in \mathbb{R}^n$）。

---

## 四、分布式优化简介 `[P.44-49]`

### 4.1 问题建模与网络结构 `[P.45]`

![有中心分布式网络拓扑图](assets/Chapter04/p45_centralized_network_topology.png)
*图：有中心分布式网络（中心节点持有 $g(x)$，$N$ 个本地节点持有 $f_1(x), \dots, f_N(x)$） [P.45]*

考虑一个**有中心分布式网络**上的凸优化问题：

$$
\min_{x} \quad f_0(x) := \sum_{i=1}^{N} f_i(x) + g(x),
$$

- $g$ 表示中心服务器持有的正则函数；
- $f_i$ 表示第 $i$ 个本地节点或客户端持有的损失函数。

**难点**：目标函数的各部分分散在不同节点，但是被变量 $x$ 耦合在一起；

**思考**：如何利用问题和网络的结构设计有效求解算法？（不考虑异步、时延等通信因素）

### 4.2 梯度下降法与邻近梯度法 `[P.46]`

**梯度下降法**：（若 $f_i, g$ 均**连续可微、凸**）

$$
x^{k+1} = x^k - \alpha \nabla f_0(x) = x^k - \alpha \left( \sum_{i=1}^{N} \nabla f_i(x^k) + \nabla g(x^k) \right)
$$

> **原课件注**：此处中间项 $\nabla f_0(x)$ 应为 $\nabla f_0(x^k)$。

1. 中心将 $x^k$ 发送给本地节点；
2. 本地节点计算 $\nabla f_i(x^k)$，并返回给中心；
3. 中心计算 $\sum_{i=1}^{N} \nabla f_i(x^k)$ 和 $\nabla g(x^k)$，再执行梯度下降步；

**邻近梯度法**：（若 $f_i$ **凸且连续可微**，$g$ **凸且邻近算子易计算**）

$$
x^{k+1} = \operatorname{prox}_{\alpha g}\left( x^k - \alpha \sum_{i=1}^{N} \nabla f_i(x^k) \right)
$$

1. 中心将 $x^k$ 发送给本地节点；
2. 本地节点计算 $\nabla f_i(x^k)$，并返回给中心；
3. 中心计算 $x^k - \alpha \sum_{i=1}^{N} \nabla f_i(x^k)$，再执行邻近梯度步；

### 4.3 变量分离与增广拉格朗日函数法 `[P.47-48]`

![引入本地复制与辅助中心变量的分布式网络拓扑图](assets/Chapter04/p47_consensus_network_topology.png)
*图：引入“本地复制” $x_i$ 与辅助中心变量 $z$ 实现目标函数分离与一致性约束 [P.47]*

- 引入“本地复制” $x_i,\ i = 1, 2, \dots, N$。
- 通过辅助变量 $z$ 和约束 $x_i = z,\ i = 1, 2, \dots, N$，实现一致性约束！

引入 $x$ 的“**本地复制**” $x_i$ 和“**辅助中心变量**” $z$，使目标函数实现**分离**：

$$
\begin{aligned}
\min_{x_i,\, z} \quad & \sum_{i=1}^{N} f_i(x_i) + g(z), \\
\text{s.t.} \quad & x_i = z, \quad i = 1, 2, \cdots, N.
\end{aligned}
$$

为约束 $x_i = z$ 引入 Lagrange 乘子 $\lambda_i$，并写出增广拉格朗日函数 `[P.48]`：

$$
L_{\sigma}(x_1, x_2, \cdots, x_N, z, \lambda_1, \lambda_2, \cdots, \lambda_N) = \sum_{i=1}^{N} f_i(x_i) + g(z) + \sum_{i=1}^{N} \langle \lambda_i, x_i - z \rangle + \sum_{i=1}^{N} \frac{\sigma}{2} \|x_i - z\|^2.
$$

考虑应用**增广拉格朗日函数法**：

$$
\begin{aligned}
(x_1^{k+1}, x_2^{k+1}, \cdots, x_N^{k+1}, z^{k+1}) &= \arg\min_{\{x_i\}_{i=1}^N,\, z} L_{\sigma_k}(x_1, x_2, \cdots, x_N, z, \lambda_1^k, \lambda_2^k, \cdots, \lambda_N^k) \\
\lambda_i^{k+1} &= \lambda_i^k + \sigma_k (x_i^{k+1} - z^{k+1}), \quad i = 1, 2, \cdots, N.
\end{aligned}
$$

- $\star$ 子问题求解、及分布式实现难度较大

### 4.4 交替方向乘子法（ADMM）及分布式实现 `[P.49]`

考虑应用**交替方向乘子法**（ADMM）：

$$
\begin{aligned}
x_i^{k+1} &= \arg\min_{x_i} L_{\sigma}(x_i, z^k, \lambda_i^k) \qquad \leftarrow \text{子问题只与 } x_i \text{ 有关！} \\
&= \arg\min_{x_i} \left\{ f_i(x_i) + \frac{\sigma}{2} \left\| x_i - z^k + \sigma^{-1}\lambda_i^k \right\|^2 \right\}, \quad i = 1, 2, \cdots, N, \\[6pt]
z^{k+1} &= \arg\min_{z} L_{\sigma}(x_1^{k+1}, \cdots, x_N^{k+1}, z, \lambda_1^k, \cdots, \lambda_N^k) \\
&= \arg\min_{z} \left\{ g(z) + \frac{\sigma}{2} \sum_{i=1}^{N} \left\| z - x_i^{k+1} - \sigma^{-1}\lambda_i^k \right\|^2 \right\}, \\[6pt]
\lambda_i^{k+1} &= \lambda_i^k + \tau \sigma (x_i^{k+1} - z^{k+1}), \quad i = 1, 2, \cdots, N.
\end{aligned}
$$

**ADMM 在分布式网络中的不同实现方式**：

| 方式一：本地节点维护乘子 $\lambda_i$ | 方式二：中心节点维护乘子 $\lambda_i$ |
| :--- | :--- |
| 1. 本地节点计算 $x_i^{k+1}$ 返回给中心 | 1. 本地节点计算 $x_i^{k+1}$ 返回给中心 |
| 2. 中心计算 $z^{k+1}$ 发送给本地节点 | 2. 中心计算 $z^{k+1}$ 发送给本地节点 |
| 3. **本地节点**计算 $\lambda_i^{k+1}$ 返回给中心 | 3. **中心**计算 $\lambda_i^{k+1}$ 发送给本地节点 |

---

## 五、扩展：线性规划内点法简介（不要求掌握） `[P.50-59]`

> [!NOTE]
> 本节为扩展内容（原课件第 51–59 页标题均标有 `*`），**不要求掌握**。以下完整保留原始问题、对偶问题、KKT 系统、扰动 KKT 线性化推导及原始-对偶内点法流程供拓展参考。

### 5.1 * 问题背景（不要求掌握） `[P.51]`

> [!NOTE]
> 原课件标记为 `*`（扩展内容，不要求掌握）。

**考虑线性规划（Linear Programming, LP）问题**

$$
\begin{aligned}
\min_{x \in \mathbb{R}^n} \quad & c^\top x \\
\text{s.t.} \quad & Ax = b, \\
& x \ge 0,
\end{aligned}
\tag{P}
$$

其中 $A \in \mathbb{R}^{m \times n},\ b \in \mathbb{R}^m,\ c \in \mathbb{R}^n$ 是给定的矩阵和向量。

- 目标函数和约束函数都是线性函数，形式简单；
- 由于 LP 问题的特殊结构，必然存在可行域的某一个顶点（或某一边界点）是它的解；
- 在现实中有众多的应用，求解 LP 问题的算法也非常多，经典算法有**单纯形法**（Dantzig, 1947）和**内点法**（Karmarkar, 1984）

### 5.2 * 单纯形法与内点法（不要求掌握） `[P.52]`

> [!NOTE]
> 原课件标记为 `*`（扩展内容，不要求掌握）。

| 单纯形法 | 内点法 |
| :--- | :--- |
| 通过某种方式不断找出可行域的**顶点**，判断其是否为最优解（在可行域边界移动） | 在可行域**内部**寻找一条路径最终抵达其边界（与单纯形法的设计思想截然不同） |
| LP 问题可行域的顶点可能多达 $\mathcal{O}(2^n)$ 个（$n$ 为自变量的维数），因此单纯形法在最坏的情况下具有**指数级迭代复杂度** | 内点法每个迭代步计算代价都远高于仅仅在可行域边界移动的单纯形法 |
| 对于某些大规模问题和病态问题，单纯形法效果可能很差 | 但每一步迭代对问题解的改善是显著的，可以证明内点法实际上具有**多项式级迭代复杂度** |
| — | **原始-对偶算法**是一种比较实用的内点法，在 LP 问题的求解上是单纯形法的有力竞争者 |

### 5.3 * 原始-对偶算法：思想（不要求掌握） `[P.53-55]`

> [!NOTE]
> 原课件标记为 `*`（扩展内容，不要求掌握）。

**考虑线性规划的原始问题和对偶问题** `[P.53]`：

$$
\begin{aligned}
\text{(P)} \quad \min \quad & c^\top x \\
\text{s.t.} \quad & Ax = b, \\
& x \ge 0.
\end{aligned}
\qquad\qquad
\begin{aligned}
\text{(D)} \quad \max \quad & b^\top y \\
\text{s.t.} \quad & A^\top y + s = c, \\
& s \ge 0.
\end{aligned}
$$

原始问题与对偶问题的 **KKT 条件**：

$$
\begin{aligned}
Ax &= b, & (1) \\
A^\top y + s &= c, & (2) \\
x_i s_i &= 0, \quad i = 1, 2, \cdots, n, & (3) \\
x \ge 0, &\quad s \ge 0. & (4)
\end{aligned}
$$

**原始-对偶算法的思想** `[P.54]`：

- 通过**近似**求解 KKT 系统不断地在可行域的**相对内部**产生迭代点列
- 要求每步迭代产生的解满足 $(1)$、$(2)$、$(4)$ 式，而**近似满足 $(3)$ 式**
- 当 $(4)$ 式满足且 $(3)$ 式对任意的 $i$ 不满足时，我们有 $x_i s_i > 0,\ \forall i$，这意味着 $(x, s)$ 为可行域的相对内点 $\leftarrow$ **内点法得名的原因**

基于以上思想，**互补松弛条件 $x_i s_i = 0$** 在算法迭代过程中不要求严格满足。然而，若想要算法最终收敛到 LP 问题的解，我们仍然希望 $x_i s_i \to 0,\ \forall i$。因此，这个条件可以作为内点法的终止条件 `[P.55]`。

为此，我们可以定义该条件的违反度，如下：

> **定义 2（互补违反度）**
>
> $$
> \mu := \frac{1}{n} \sum_{i=1}^{n} x_i s_i = \frac{x^\top s}{n}, \quad \forall x > 0,\ s > 0.
> $$

- 当 $\mu \to 0$ 时，有 $x_i s_i \to 0,\ \forall i$。此时，$(x, s)$ 将越来越接近可行域的边界
- 算法构造的点列将逐渐满足 KKT 条件，从而逼近最优解

### 5.4 * 原始-对偶算法：推导（不要求掌握） `[P.56-58]`

> [!NOTE]
> 原课件标记为 `*`（扩展内容，不要求掌握）。

**目标**：给定当前可行点 $(x, y, s)$，寻找下一个点 `[P.56]`

$$
(\tilde{x}, \tilde{y}, \tilde{s}) = (x, y, s) + (\Delta x, \Delta y, \Delta s),
$$

使得如下条件成立：

$$
\begin{cases}
A^\top \tilde{y} + \tilde{s} = c, & \tilde{s} > 0, \\
A\tilde{x} = b, & \tilde{x} > 0, \\
\tilde{x}_i \tilde{s}_i = \sigma \mu, & i = 1, 2, \dots, n,
\end{cases}
$$

其中 $0 < \sigma < 1$ 是取定的一个常数，$\mu$ 是当前点 $(x, y, s)$ 的互补违反度。该条件也被称为**扰动 KKT 条件**。

**最后一个条件**：

- 可进一步使用分量乘积简化为 $\tilde{x} \odot \tilde{s} = \sigma \mu \mathbf{1}$
- 可以理解为迭代到下一步时，要求互补违反度进一步缩小一个比例 $\sigma$

接下来，考虑**近似**求解上述方程组 `[P.57]`：

首先，**不考虑非负约束**，展开方程组可以得到

$$
\begin{cases}
A(x + \Delta x) = b, \\
A^\top (y + \Delta y) + (s + \Delta s) = c, \\
(s + \Delta s) \odot (x + \Delta x) = \sigma \mu \mathbf{1}.
\end{cases}
$$

然后，**去除高阶非线性项 $\Delta x \odot \Delta s$** 后得到新的近似**线性**方程组：

$$
\begin{cases}
A\Delta x = r_p \stackrel{\text{def}}{=} b - Ax, \\
A^\top \Delta y + \Delta s = r_d \stackrel{\text{def}}{=} c - s - A^\top y, \\
x \odot \Delta s + s \odot \Delta x = r_c \stackrel{\text{def}}{=} \sigma \mu \mathbf{1} - x \odot s,
\end{cases}
$$

其中 $r = (r_p, r_d, r_c)^\top$ 刻画了 KKT 条件的**残量**。

记 $L_x = \operatorname{Diag}(x),\ L_s = \operatorname{Diag}(s)$，我们可将方程组化为矩阵形式 `[P.58]`：

$$
\begin{bmatrix}
A & 0 & 0 \\
0 & A^\top & I \\
L_s & 0 & L_x
\end{bmatrix}
\begin{bmatrix}
\Delta x \\ \Delta y \\ \Delta s
\end{bmatrix}
=
\begin{bmatrix}
r_p \\ r_d \\ r_c
\end{bmatrix},
$$

利用矩阵分块消元，可以直接求解上述方程，得到

$$
\begin{cases}
\Delta y = \left( A L_s^{-1} L_x A^\top \right)^{-1} \left( r_p + A L_s^{-1}(L_x r_d - r_c) \right), \\
\Delta s = r_d - A^\top \Delta y, \\
\Delta x = -L_s^{-1}(L_x \Delta s - r_c),
\end{cases}
$$

其中 $A L_s^{-1} L_x A^\top$ 是对称矩阵，当 $A$ **满秩**时，$A L_s^{-1} L_x A^\top$ 正定。

**注意**：即使当前点 $(x, y, z)$ 是可行的，按上述方式近似求解得到的新迭代点 $(\tilde{x}, \tilde{y}, \tilde{s})$ 也不一定是可行点！因为，$\tilde{x} > 0,\ \tilde{s} > 0$ 不一定能保证成立！

> **原课件注**：此处“当前点 $(x, y, z)$”应为 $(x, y, s)$；此外，确保 $A L_s^{-1} L_x A^\top$ 正定中的“满秩”指 $A$ **行满秩**（$\operatorname{rank}(A) = m$），且需满足 $x > 0,\ s > 0$。

### 5.5 * 原始-对偶算法：总结（不要求掌握） `[P.59]`

> [!NOTE]
> 原课件标记为 `*`（扩展内容，不要求掌握）。

因此，进一步采取线搜索中的**回溯法**来确定一个合适的更新：

$$
(\tilde{x}, \tilde{y}, \tilde{s}) = (x, y, s) + \alpha_t (\Delta x, \Delta y, \Delta s),
$$

其中 $\alpha_t = \alpha_0 \rho^t$，并选取最小的整数 $t$ 使得 $\tilde{x} > 0,\ \tilde{s} > 0$，这里 $0 < \rho < 1$ 是收缩因子，$\alpha_0$ 是初始步长。

**适用于求解线性规划的原始对偶算法可总结为如下过程**：

- **Step 1.** 选定初始可行点 $(x^0, y^0, s^0)$，令 $k = 0$
- **Step 2.** 根据原始对偶算法构造方程组，求解搜索方向 $(\Delta x, \Delta y, \Delta s)$
- **Step 3.** 利用**回溯法**选取合适的步长 $\alpha_k$，更新下一个迭代点

$$
(x^{k+1}, y^{k+1}, s^{k+1}) = (x^k, y^k, s^k) + \alpha_k (\Delta x, \Delta y, \Delta s)
$$

- **Step 4.** 若满足停机条件，终止；否则令 $k = k + 1$，转 **Step 2**.

---

## 六、扩展：对偶算法在最优传输上的应用（不要求掌握） `[P.60-67]`

> [!NOTE]
> 本节为扩展内容（原课件第 61–67 页标题均标有 `*`），**不要求掌握**。以下完整保留最优传输（OT）、熵正则化最优传输（EROT）、Sinkhorn 算法（KKT 视角与对偶分块坐标下降视角）及核心启示供拓展参考。

### 6.1 * 最优传输问题（不要求掌握） `[P.61]`

> [!NOTE]
> 原课件标记为 `*`（扩展内容，不要求掌握）。

**考虑最优传输（Optimal Transport, OT）问题**

$$
\min_{\Pi \in \mathbb{R}^{m \times n}} \quad \langle C, \Pi \rangle \qquad \text{s.t.} \quad \Pi \mathbf{1}_n = \boldsymbol{a}, \quad \Pi^\top \mathbf{1}_m = \boldsymbol{b}, \quad \Pi \ge 0. \tag{OT}
$$

其中 $C = [c_{ij}] \in \mathbb{R}^{m \times n}$ 是给定的系数矩阵，$\boldsymbol{a} := (a_1, \cdots, a_m)^\top \in \mathbb{R}_+^m$ 和 $\boldsymbol{b} := (b_1, \cdots, b_n)^\top \in \mathbb{R}_+^n$ 是给定的概率向量满足 $\sum_{i=1}^m a_i = 1$ 和 $\sum_{j=1}^n b_j = 1$，$\mathbf{1}_m$ 和 $\mathbf{1}_n$ 表示维度分别为 $m$ 和 $n$ 的元素全为 $1$ 的列向量。

- 该问题本质上是**线性规划问题**，可用求解线性规划的经典算法来求解：**单纯形法**；**对偶单纯形法**；**内点法**等。
- **维数灾难**：OT 问题的决策变量为矩阵 $\Pi \in \mathbb{R}^{m \times n}$，当维数 $m$ 和 $n$ 增大时，问题的规模将急速变大，传统优化算法将难以应对！
  - **例**：当 $m = n = 10^4$ 时，OT 问题的变量个数：$mn = 10^8$。

### 6.2 * 熵正则化最优传输问题（不要求掌握） `[P.62]`

> [!NOTE]
> 原课件标记为 `*`（扩展内容，不要求掌握）。

为了快速求解大规模 OT 问题，熵正则化方法是近年来的主流方法，其基本思路是求解如下的**熵正则化最优传输问题**（Entropic Regularized Optimal Transport, EROT）(Cuturi, NeurIPS 2013)：

$$
\begin{aligned}
\min_{\Pi \in \mathbb{R}^{m \times n}} \quad & \langle C, \Pi \rangle + \varepsilon \sum_{i=1}^{m} \sum_{j=1}^{n} \pi_{ij}\big(\log(\pi_{ij}) - 1\big) \\
\text{s.t.} \quad & \Pi \mathbf{1}_n = \boldsymbol{a}, \quad \Pi^\top \mathbf{1}_m = \boldsymbol{b}, \quad \text{（}\Pi \ge 0\text{ 已省略）}
\end{aligned}
\tag{EROT}
$$

> **原课件注**：原课件在约束处将 $\Pi \ge 0$ 用红叉划去，因熵正则项中的 $\log(\pi_{ij})$ 隐式要求 $\pi_{ij} > 0$，无需显式保留非负约束。

其中 $\varepsilon \sum_{i=1}^{m} \sum_{j=1}^{n} \pi_{ij}(\log(\pi_{ij}) - 1)$ 是熵正则项，$\varepsilon$ 是正则系数。

显然，(EROT) 可以看作是 (OT) 的一个**近似问题**。正则系数 $\varepsilon$ 越小，近似效果越好！

- **熵正则化目的**：快速计算大规模 OT 问题的一个**近似解**，满足实际应用需求
- **思考**：为何**熵正则化 OT 问题** 相较 **原 OT 问题** 更容易求解？
- **回答**：得益于熵正则项带来的良好性质。

### 6.3 * 求解熵正则化 OT 问题：思路一（KKT 条件与 Sinkhorn 算法）（不要求掌握） `[P.63-64]`

> [!NOTE]
> 原课件标记为 `*`（扩展内容，不要求掌握）。

**思路一**：从 **KKT 条件**入手求解 `[P.63]`。为等式约束分别引入乘子 $\boldsymbol{f}$ 和 $\boldsymbol{g}$，于是由 KKT 条件可知，熵正则化 OT 问题的最优解及对应的乘子须满足以下方程：

$$
\begin{aligned}
C + \varepsilon \log(\Pi) - \boldsymbol{f}\mathbf{1}_n^\top - \mathbf{1}_m \boldsymbol{g}^\top &= 0 \\
\Pi \mathbf{1}_n - \boldsymbol{a} &= 0 \\
\Pi^\top \mathbf{1}_m - \boldsymbol{b} &= 0
\end{aligned}
\quad \Longleftrightarrow \quad
\begin{aligned}
\Pi &= \operatorname{Diag}(e^{\boldsymbol{f}/\varepsilon})\, e^{-C/\varepsilon}\, \operatorname{Diag}(e^{\boldsymbol{g}/\varepsilon}) \\
\Pi \mathbf{1}_n &= \boldsymbol{a} \\
\Pi^\top \mathbf{1}_m &= \boldsymbol{b}
\end{aligned}
$$

上述式中的 $\log$ 和 $e$ 都是作用于矩阵/向量的每个元素，$\operatorname{Diag}(e^{\boldsymbol{f}/\varepsilon})$ 和 $\operatorname{Diag}(e^{\boldsymbol{g}/\varepsilon})$ 表示分别以向量 $e^{\boldsymbol{f}/\varepsilon}$ 和 $e^{\boldsymbol{g}/\varepsilon}$ 为对角线的对角矩阵。

令 $\boldsymbol{u} := e^{\boldsymbol{f}/\varepsilon}$，$\boldsymbol{v} := e^{\boldsymbol{g}/\varepsilon}$ 和 $K := e^{-C/\varepsilon}$，以上 KKT 条件可等价地写为

$$
\begin{aligned}
\big(\operatorname{Diag}(\boldsymbol{u}) K \operatorname{Diag}(\boldsymbol{v})\big) \mathbf{1}_n &= \boldsymbol{a} \\
\big(\operatorname{Diag}(\boldsymbol{v}) K^\top \operatorname{Diag}(\boldsymbol{u})\big) \mathbf{1}_m &= \boldsymbol{b}
\end{aligned}
\quad \Longleftrightarrow \quad
\begin{aligned}
\boldsymbol{u} \odot K\boldsymbol{v} &= \boldsymbol{a} \\
\boldsymbol{v} \odot K^\top \boldsymbol{u} &= \boldsymbol{b}
\end{aligned}
$$

其中 $\odot$ 表示向量间对应元素的乘法。至此，(EROT) 的求解转化为**寻找满足 KKT 条件的向量对 $(\boldsymbol{u}, \boldsymbol{v})$**。

**一个简单的想法**：**交替地**求解上述 KKT 条件中的两个方程 `[P.64]`！

于是，可以得到一个十分简单的迭代算法：给定一个初始向量 $\boldsymbol{v}^0$（比如 $\boldsymbol{v}^0 = \mathbf{1}_n$），在 $k$ 步，依次计算

$$
\begin{aligned}
\boldsymbol{u}^{k+1} &= \boldsymbol{a} ./ K\boldsymbol{v}^k, \\
\boldsymbol{v}^{k+1} &= \boldsymbol{b} ./ K^\top \boldsymbol{u}^{k+1},
\end{aligned}
$$

其中 $./$ 表示向量间对应元素的除法。当 $(\boldsymbol{u}^{k+1}, \boldsymbol{v}^{k+1})$ 满足某种终止准则后，再**根据 KKT 条件还原得到原问题的一个近似最优解**：

$$
\Pi^{k+1} = \operatorname{Diag}(\boldsymbol{u}^{k+1}) K \operatorname{Diag}(\boldsymbol{v}^{k+1}).
$$

上述算法便是著名的 Sinkhorn's Algorithm [Sinkhorn, 1967]，由 Marco Cuturi 在 2013 年首次应用于求解熵正则化 OT 问题 [Cuturi, NeurIPS '13]，取得了巨大成功，引发了 OT 研究的新一轮浪潮。

### 6.4 * 求解熵正则化 OT 问题：思路二（对偶问题与分块坐标下降）（不要求掌握） `[P.65-66]`

> [!NOTE]
> 原课件标记为 `*`（扩展内容，不要求掌握）。

**思路二**：从**对偶问题**入手求解 `[P.65]`。

首先，分别为约束 $\Pi \mathbf{1}_n = \boldsymbol{a}$ 和 $\Pi^\top \mathbf{1}_m = \boldsymbol{b}$ 引入 Lagrange 乘子 $\boldsymbol{f}$ 和 $\boldsymbol{g}$，写出 Lagrange 函数：

$$
L(\Pi, \boldsymbol{f}, \boldsymbol{g}) = \langle C, \Pi \rangle + \varepsilon \sum_{i=1}^{m} \sum_{j=1}^{n} \pi_{ij}\big(\log(\pi_{ij}) - 1\big) + \langle \boldsymbol{f}, \boldsymbol{a} - \Pi \mathbf{1}_n \rangle + \langle \boldsymbol{g}, \boldsymbol{b} - \Pi^\top \mathbf{1}_m \rangle.
$$

进一步，可以写出**对偶问题**：

$$
\min_{\boldsymbol{f} \in \mathbb{R}^m,\ \boldsymbol{g} \in \mathbb{R}^n} \quad Q(\boldsymbol{f}, \boldsymbol{g}) := \varepsilon \langle e^{\boldsymbol{f}/\varepsilon},\, K e^{\boldsymbol{g}/\varepsilon} \rangle - \langle \boldsymbol{f}, \boldsymbol{a} \rangle - \langle \boldsymbol{g}, \boldsymbol{b} \rangle.
$$

可以观察到，虽然熵正则化 OT 问题本身是**约束优化问题**，但**其对偶问题是可微无约束优化问题**，故可利用上一章学习的无约束优化算法进行求解！

特别地，基于**对偶目标函数 $Q(\boldsymbol{f}, \boldsymbol{g})$ 具有两块变量这一结构**，一个简单的想法就是交替地极小化 $Q(\boldsymbol{f}, \boldsymbol{g})$，得到求解对偶问题的**分块坐标下降法** `[P.66]`：

$$
\begin{cases}
\boldsymbol{f}^{k+1} = \arg\min_{\boldsymbol{f}} Q(\boldsymbol{f}, \boldsymbol{g}^k), \\[4pt]
\boldsymbol{g}^{k+1} = \arg\min_{\boldsymbol{g}} Q(\boldsymbol{f}^{k+1}, \boldsymbol{g}).
\end{cases}
$$

根据子问题的一阶最优性条件，有

$$
\begin{aligned}
\nabla_{\boldsymbol{f}} Q(\boldsymbol{f}^{k+1}, \boldsymbol{g}^k) &= e^{\boldsymbol{f}^{k+1}/\varepsilon} \odot K e^{\boldsymbol{g}^k/\varepsilon} - \boldsymbol{a} = 0 \\
\nabla_{\boldsymbol{g}} Q(\boldsymbol{f}^{k+1}, \boldsymbol{g}^{k+1}) &= e^{\boldsymbol{g}^{k+1}/\varepsilon} \odot K^\top e^{\boldsymbol{f}^{k+1}/\varepsilon} - \boldsymbol{b} = 0
\end{aligned}
$$

$$
\Longleftrightarrow \quad
\begin{aligned}
e^{\boldsymbol{f}^{k+1}/\varepsilon} &= \boldsymbol{a} ./ (K e^{\boldsymbol{g}^k/\varepsilon}) \\
e^{\boldsymbol{g}^{k+1}/\varepsilon} &= \boldsymbol{b} ./ (K^\top e^{\boldsymbol{f}^{k+1}/\varepsilon})
\end{aligned}
\quad \stackrel{\boldsymbol{u}^k := e^{\boldsymbol{f}^k},\ \boldsymbol{v}^k := e^{\boldsymbol{g}^k}}{\Longleftrightarrow} \quad
\begin{aligned}
\boldsymbol{u}^{k+1} &= \boldsymbol{a} ./ K\boldsymbol{v}^k \\
\boldsymbol{v}^{k+1} &= \boldsymbol{b} ./ K^\top \boldsymbol{u}^{k+1}
\end{aligned}
$$

> **原课件注**：此处等价箭头上方原课件写为 $\boldsymbol{u}^k := e^{\boldsymbol{f}^k},\ \boldsymbol{v}^k := e^{\boldsymbol{g}^k}$，结合上下文（及 `[P.63]`）应为 $\boldsymbol{u}^k := e^{\boldsymbol{f}^k/\varepsilon},\ \boldsymbol{v}^k := e^{\boldsymbol{g}^k/\varepsilon}$。

其中 $K := e^{-C/\varepsilon}$，符号 $\odot$ 表示向量间对应元素的乘法，符号 $./$ 表示向量间对应元素的除法。

### 6.5 * 求解熵正则化 OT 问题的启示（不要求掌握） `[P.67]`

> [!NOTE]
> 原课件标记为 `*`（扩展内容，不要求掌握）。

不难看出，求解对偶问题的**块坐标下降法**等价于 Sinkhorn's Algorithm

从上述求解熵正则化 OT 问题的两个思路可以看出，对于一些具有特殊结构的约束优化问题，我们可以考虑

- 从 **KKT 条件**入手：求解原约束问题 $\longrightarrow$ 求解方程
- 从**对偶问题**入手：求解原约束问题 $\longrightarrow$ 求解无约束问题

但同时也需要注意的是，这些方法实施的重要前提是**待求解的问题是凸优化问题**！这也进一步说明**凸优化**的重要性！
