# 第五章：随机优化算法

> 原课件：[`opt_chapter5.pdf`](../课件/opt_chapter5.pdf)｜总页数：`109` 页
> 授课教师：王晓（https://wangxiao07.github.io/）｜2026 年秋

## 本章大纲 (Outline) `[P.1-2]`

1. 典型应用场景
2. 基本概念与问题分类
3. 随机性来源及其算法影响
4. 发展脉络与研究方向
5. 随机变量、集中不等式与鞅
6. 随机近似估计

> **原课件注**：原课件 PDF 共 `109` 页，但右下角 Beamer 帧编号显示为 `x / 100`（如封面 `1 / 100`、第 34 页 `32 / 100`）；本文统一采用**实际 PDF 页码** `[P.x]`。

## 本章导言 `[P.3-4]`

### 为什么需要随机优化？ `[P.3]`

确定性优化通常假设目标函数、约束条件与环境参数已知：

$$
\min_{x \in X} f(x).
$$

但在实际问题中，我们可能只能获得：

- 从未知分布中抽取的有限数据；
- 带有噪声的函数值或梯度观测；
- 昂贵的仿真结果与实验反馈；
- 随时间变化的环境信息。

> **核心问题**：当信息不精确、不完整或获取成本较高时，如何设计可靠且高效的优化算法？

### 随机优化的三类额外困难 `[P.4]`

1. **优化对象难以精确计算**
   - 目标可能是期望、概率或风险函数；
   - 通常需要通过有限样本进行估计。
2. **算法使用的信息带有噪声**
   - 随机梯度不一定是真实下降方向；
   - 函数值估计可能影响接受准则与停止判断。
3. **随机性影响的不只是目标函数**
   - 还会影响可行性、约束满足与收敛速度；
   - 需要同时考虑统计误差和计算代价。

> **本章主线**：应用场景 $\longrightarrow$ 数学模型 $\longrightarrow$ 随机信息 $\longrightarrow$ 算法与复杂度。

## 一、典型应用场景 `[P.5-16]`

### 1.1 机器学习：总体风险、经验风险与随机梯度 `[P.6-7]`

设 $z = (x, y)$ 为样本，$w \in \mathbb{R}^n$ 为模型参数，$\ell(w; z)$ 为损失函数。

**总体风险最小化**

$$
\min_{w \in \mathbb{R}^n} f(w) := \mathbb{E}_{z \sim \mathcal{D}}[\ell(w; z)].
$$

数据分布 $\mathcal{D}$ 通常未知，实际使用有限训练集 $z_1, \dots, z_N$。

**经验风险最小化**

$$
\min_{w \in \mathbb{R}^n} f_N(w) := \frac{1}{N} \sum_{i=1}^N \ell(w; z_i).
$$

需要区分：**总体目标、有限样本目标与算法输出**。

完整经验梯度为

$$
\nabla f_N(w) = \frac{1}{N} \sum_{i=1}^N \nabla_w \ell(w; z_i).
$$

当 $N$ 很大时，可以使用小批量估计：

$$
g_k = \frac{1}{|\mathcal{B}_k|} \sum_{i \in \mathcal{B}_k} \nabla_w \ell(w_k; z_i), \qquad w_{k+1} = w_k - \alpha_k g_k.
$$

| 误差类型 | 含义 |
| --- | --- |
| **统计误差** | 有限样本目标 $f_N$ 与总体目标 $f$ 之间的差异。 |
| **优化误差** | 当前参数在经验风险上距离最优值的差异。 |

优化精度应与样本规模、统计精度和应用需求匹配。

### 1.2 在线学习：序贯决策与遗憾 `[P.8]`

第 $t$ 轮：

$$
\text{选择 } w_t \longrightarrow \text{观察反馈} \longrightarrow \text{承受损失 } f_t(w_t).
$$

**静态遗憾值**

$$
\mathrm{Regret}_T = \sum_{t=1}^T f_t(w_t) - \min_{w \in X} \sum_{t=1}^T f_t(w).
$$

- 比较对象是事后最好的一个固定决策；
- 数据可能来自随机环境，也可能具有对抗性；
- 算法需要在有限时间和存储下持续更新。

> **与经典随机优化的联系与区别**：两者都利用不完全反馈，但在线学习更强调序贯决策和累计表现。

### 1.3 强化学习：长期回报优化 `[P.9]`

给定策略参数 $\theta$，$\pi_\theta(\cdot \mid s)$ 为由 $\theta$ 确定的决策。在时刻 $t$，智能体根据当前状态 $s_t$，按照 $a_t \sim \pi_\theta(\cdot \mid s_t)$ 选择动作，环境随后给出奖励并转移到下一状态 $s_{t+1}$。考虑

$$
\max_{\theta} J(\theta) = \mathbb{E}_{\tau \sim p_\theta}\left[\sum_{t=0}^T \gamma^t r(s_t, a_t)\right].
$$

- $\tau = (s_0, a_0, s_1, a_1, \dots, s_T, a_T, s_{T+1})$：交互轨迹；
- $\gamma$：折扣因子；
- $p_\theta$：策略与环境共同决定的轨迹分布。

**主要困难**

- 参数改变时，采样分布也随之改变；
- 轨迹存在时间相关性；
- 梯度估计可能具有较大方差或偏差；
- 环境交互成本高，还可能存在安全约束。

### 1.4 控制系统：扰动、反馈与稳定性 `[P.10]`

考虑随机动态系统

$$
x_{t+1} = Ax_t + Bu_t + \varepsilon_t, \qquad u_t = Kx_t.
$$

**长期平均代价**

$$
\min_{K} \limsup_{T \to \infty} \frac{1}{T} \mathbb{E}\left[\sum_{t=0}^{T-1} (x_t^\top Q x_t + u_t^\top R u_t)\right].
$$

- 随机性来自过程扰动、观测噪声和模型误差；
- 性能与梯度可能需要通过实验或仿真估计；
- 决策变量通常是控制律或控制参数。

### 1.5 机会约束优化 `[P.11]`

给定允许违约概率 $\delta \in (0, 1)$，要求

$$
\mathbb{P}\{g(x; \xi) \le 0\} \ge 1 - \delta.
$$

相应模型为

$$
\begin{aligned}
\min_{x \in X} \quad & f(x) \\
\text{s.t.} \quad & \mathbb{P}\{g(x; \xi) \le 0\} \ge 1 - \delta.
\end{aligned}
$$

- 不要求所有随机情形下都满足约束；
- 直接控制违约概率；
- 应用于工程可靠性、电力调度和安全控制等场景。

> **求解困难**：概率函数难以计算，且机会约束可行域不一定是凸集。

### 1.6 投资组合：均值–方差模型 `[P.12]`

设 $x \in \mathbb{R}^n$ 为投资权重，随机收益向量为 $r$，记

$$
\mu = \mathbb{E}[r], \qquad \Sigma = \mathbb{E}[(r - \mu)(r - \mu)^\top].
$$

**均值–方差优化**

$$
\begin{aligned}
\max_{x} \quad & \mu^\top x - \lambda x^\top \Sigma x, \\
\text{s.t.} \quad & \sum_{i=1}^n x_i = 1, \qquad x_i \ge 0.
\end{aligned}
$$

- $\mu^\top x$：期望收益；
- $x^\top \Sigma x$：收益方差；
- $\lambda > 0$：风险厌恶系数。

随机优化在这里体现为**收益与风险之间的权衡**。

> **原课件注**：原课件 P.12 底部红字与左下角页脚“典型应用场景”略有重叠，正文内容为“随机优化在这里体现为收益与风险之间的权衡。”

### 1.7 低秩矩阵估计与核范数正则化 `[P.13-14]`

未知矩阵 $M^\star \in \mathbb{R}^{d_1 \times d_2}$ 满足

$$
\mathrm{rank}(M^\star) \le r, \qquad r \ll \min\{d_1, d_2\}.
$$

观测模型：

$$
y_i = \langle A_i, M^\star \rangle + \varepsilon_i, \qquad i = 1, \dots, N.
$$

**秩约束最小二乘模型**

$$
\begin{aligned}
\min_{M} \quad & \frac{1}{2N} \sum_{i=1}^N \left(y_i - \langle A_i, M \rangle\right)^2, \\
\text{s.t.} \quad & \mathrm{rank}(M) \le r.
\end{aligned}
$$

- 随机性来自测量矩阵、采样位置和观测噪声；
- 秩约束利用低维结构，但通常导致非凸问题。

> **原课件注**：原课件 P.13 底部条目与左下角页脚“典型应用场景”略有重叠，正文为“秩约束利用低维结构，但通常导致非凸问题。”

**凸替代模型（核范数正则化）** `[P.14]`

$$
\min_{M} \frac{1}{2N} \sum_{i=1}^N \left(y_i - \langle A_i, M \rangle\right)^2 + \lambda \|M\|_*,
$$

其中

$$
\|M\|_* = \sum_j \sigma_j(M)
$$

为矩阵的核范数。

| 组成部分 | 作用 |
| --- | --- |
| **数据拟合** | 平方损失衡量模型与观测之间的差异。 |
| **结构利用** | 核范数正则项促进低秩结构。 |

典型应用：推荐系统、矩阵补全、信号恢复与系统辨识。

### 1.8 循环神经网络：序列建模、困惑度与训练 `[P.15-16]`

以 Elman RNN 为例 `[P.15]`：

$$
h_t^n = \sigma(W h_{t-1}^n + U x_t^n + b), \qquad h_0^n = 0,
$$

$$
r_t^n = \mathrm{softmax}(V h_t^n + c).
$$

- $x_t^n$：第 $n$ 条序列在第 $t$ 步的输入；
- $h_t^n$：隐藏状态；
- $r_t^n$：输出概率向量；
- $\theta = (W, U, V, b, c)$：待学习参数。

**平均交叉熵**：对 one-hot 标签 $y_t^n$，定义

$$
\mathcal{L}_N(\theta) = -\frac{1}{NT} \sum_{n=1}^N \sum_{t=1}^T \langle y_t^n, \log r_t^n \rangle.
$$

**困惑度（Perplexity）** `[P.16]`

$$
\mathrm{PPL}(\theta) = \exp(\mathcal{L}_N(\theta)).
$$

可以考虑下列训练目标：

$$
\min_{\theta} \exp(\mathcal{L}_N(\theta)) + \Lambda(\theta), \quad \text{或} \quad \min_{\theta} \mathcal{L}_N(\theta) + \Lambda(\theta).
$$

- 不加正则项时，两者的最优解集合相同；
- 加入相同正则项后，一般不再等价；
- 随机性来自训练序列采样与小批量梯度估计。

非线性递归结构使训练问题通常具有**非凸性**。

## 二、基本概念与问题分类 `[P.17-34]`

### 2.1 期望最小化、样本平均近似与随机近似 `[P.18-20]`

**定义 1（期望最小化）** `[P.18]`

$$
\min_{x \in X} f(x) := \mathbb{E}_\xi[F(x; \xi)].
$$

- $x \in \mathbb{R}^n$：决策变量；
- $X \subseteq \mathbb{R}^n$：可行集合；
- $\xi$：随机样本或环境；
- $F(x; \xi)$：样本函数；
- $f(x)$：期望目标函数。

> **基本前提与重要区别**：需要适当的可测性和可积性以保证期望有意义。在分布固定时，$f$ 是确定函数；算法迭代点 $x_k$ 则可能因采样而随机。

**样本平均近似** `[P.19]`

抽取样本 $\xi_1, \dots, \xi_N$，构造

$$
f_N(x) = \frac{1}{N} \sum_{i=1}^N F(x; \xi_i).
$$

**定义 2（样本平均近似：SAA）**：用有限样本问题

$$
\min_{x \in X} f_N(x)
$$

近似原始期望最小化问题。

- **统计问题**：最优值与最优解是否随样本量增加而收敛？
- **计算问题**：如何高效优化 $f_N$，以及应求解到多高精度？

固定样本后问题是确定的，但求解方法仍然可以是随机的。

**随机近似** `[P.20]`

**基本迭代**

$$
x_{k+1} = x_k - \alpha_k g(x_k; \xi_k), \qquad \alpha_k > 0.
$$

令 $\mathcal{F}_k$ 表示第 $k$ 次采样前的历史信息，且 $x_k$ 对 $\mathcal{F}_k$ 可测。

**条件无偏随机梯度**

$$
\mathbb{E}[g(x_k; \xi_k) \mid \mathcal{F}_k] = \nabla f(x_k).
$$

- **SAA**：先构造有限样本问题，再求解；
- **随机近似**：利用逐步获得的随机信息直接更新；
- 两者可以结合，例如用 SGD 求解经验风险问题。

### 2.2 随机 oracle 与随机梯度的基本假设 `[P.21-22]`

**定义 3（随机 oracle）** `[P.21]`：给定查询点 $x$，返回目标或约束函数的随机近似信息。

| 类型 | 典型信息 | 主要用途 |
| --- | --- | --- |
| 零阶 | $F(x; \xi)$ | 黑盒与仿真优化 |
| 一阶 | $g(x; \xi)$ | 随机梯度方法 |
| 二阶 | $H(x; \xi)$、$H(x; \xi)v$ | 曲率利用 |

**分析算法前需要明确**

- 能获得什么信息？
- 信息具有何种偏差、方差与相关性？
- 每次调用的计算或采样成本是多少？

**随机梯度的基本假设** `[P.22]`

记 $g_k$ 为 $x_k$ 点的随机梯度，例如 $g_k = \nabla F(x_k; \xi_k)$。

**假设 1（条件无偏性）**

$$
\mathbb{E}[g_k \mid \mathcal{F}_k] = \nabla f(x_k).
$$

其中，$\mathcal{F}_k$ 包含初始点及第 $t$ 步抽样之前的全部随机历史。

> **原课件注**：原课件 P.22 此处写作“第 $t$ 步”，与 $\mathcal{F}_k$ 的下标不统一，应指“第 $k$ 步”。

**假设 2（条件方差有界）**

$$
\mathbb{E}\left[\|g_k - \nabla f(x_k)\|^2 \mid \mathcal{F}_k\right] \le \sigma^2.
$$

- 上述性质并不自动成立；
- 截断、压缩、有限差分和相关采样可能引入偏差；
- 方差界也可能依赖维数、位置或迭代次数。

### 2.3 复杂度：如何衡量算法成本？ `[P.23-24]`

- **迭代复杂度**：达到给定精度所需的迭代次数。多层算法需要明确统计哪一层迭代。
- **样本复杂度**：达到给定精度所需的随机样本总数。若每轮使用 $B_k$ 个新样本，则为

$$
\sum_{k=0}^{T-1} B_k.
$$

- **Oracle 复杂度**：达到给定精度所需的信息接口调用次数，例如样本梯度或随机函数值评估次数。

比较复杂度之前，必须统一**精度标准、概率保证和计数单位**。

**例 1（样本复杂度与 oracle 复杂度）** `[P.24]`

算法运行 $T$ 轮，每轮使用 $B$ 个新样本，每个样本对应计算一次样本梯度，则

$$
\text{样本总数} = TB, \qquad \text{样本梯度计算次数} = TB.
$$

若同一个样本用于计算两个点处的梯度：

$$
\nabla F(x_k; \xi) - \nabla F(x_{k-1}; \xi),
$$

则一个样本对应两次样本梯度评估。

> **结论**：样本数、迭代次数与 oracle 调用次数并不总是相同。样本复用方式和 oracle 定义会影响复杂度计数。

### 2.4 随机无约束优化 `[P.25]`

**期望形式**

$$
\min_{x \in \mathbb{R}^n} f(x) = \mathbb{E}[F(x; \xi)].
$$

**有限和形式**

$$
\min_{x \in \mathbb{R}^n} f_N(x) = \frac{1}{N} \sum_{i=1}^N f_i(x).
$$

- 期望形式常通过不断获取新样本进行优化；
- 有限和形式可以随机选择分量，也可以计算完整梯度；
- 有限和结构为方差缩减提供额外信息。

**问题本身的随机性与求解算法的随机性需要区分。**

### 2.5 非凸、凸与强凸问题的误差指标 `[P.26-27]`

**非凸问题：近似稳定性** `[P.26]`

**定义 4（一阶近似稳定点）**

$$
\|\nabla f(x)\| \le \epsilon.
$$

随机算法中常研究

$$
\mathbb{E}\left[\|\nabla f(x_R)\|^2\right] \le \epsilon^2.
$$

**定义 5（二阶近似稳定点）**

$$
\|\nabla f(x)\| \le \epsilon, \qquad \lambda_{\min}(\nabla^2 f(x)) \ge -\gamma.
$$

> **注意**：一阶稳定性不保证局部或全局最优；二阶近似稳定性也不是一般非凸问题的最优性充分条件。

**凸与强凸问题：误差指标** `[P.27]`

记

$$
f^\star = \inf_{x} f(x).
$$

- **凸问题**：常研究函数值误差

$$
f(x) - f^\star \quad \text{或} \quad \mathbb{E}[f(x_R) - f^\star].
$$

- **强凸问题**：若 $f$ 是 $\mu$-强凸函数且最优解 $x^\star$ 存在，则

$$
f(x) - f^\star \ge \frac{\mu}{2} \|x - x^\star\|^2.
$$

因此，控制函数值误差可以进一步控制变量误差：

> **原课件注**：原课件 P.27 底部此句与左下角页脚“基本概念与问题分类”重叠，且后续不等式被页面底边裁切（按上式可直接推出 $\|x - x^\star\|^2 \le \frac{2}{\mu}(f(x) - f^\star)$）。

### 2.6 随机约束优化：基本模型、约束含义与半/全随机情形 `[P.28-30]`

**期望目标与期望约束** `[P.28]`

$$
\begin{aligned}
\min_{x \in X} \quad & f(x) = \mathbb{E}[F(x; \xi)], \\
\text{s.t.} \quad & c_i(x) = \mathbb{E}[C_i(x; \xi)] = 0, \quad i \in \mathcal{E}, \\
& c_i(x) = \mathbb{E}[C_i(x; \xi)] \le 0, \quad i \in \mathcal{I}.
\end{aligned}
$$

- $X$：通常为简单闭凸集合；
- $\mathcal{E}$：等式约束指标集；
- $\mathcal{I}$：不等式约束指标集；
- 目标与约束信息都可能需要通过样本估计。

算法需要**同时处理目标下降与约束满足**。

**不同的随机约束含义** `[P.29]`

- **期望约束**：控制平均意义下的约束量

$$
\mathbb{E}[C(x; \xi)] \le 0.
$$

- **机会约束**：控制违背约束的概率

$$
\mathbb{P}\{C(x; \xi) \le 0\} \ge 1 - \delta.
$$

- **几乎处处约束**：要求约束以概率 $1$ 成立

$$
C(x; \xi) \le 0 \qquad \text{a.s.}
$$

**期望约束与机会约束一般不能相互推出。**

**半随机与全随机约束优化** `[P.30]`

| 情形 | 特征 |
| --- | --- |
| **半随机情形** | - 目标信息由随机估计获得；<br>- 约束为确定函数；<br>- 假设可以精确获取约束信息。 |
| **全随机情形** | - 目标需要随机估计；<br>- 约束值与约束梯度也需要估计；<br>- 真实可行性难以直接判定。 |

> **两点区别**：确定性约束不一定容易处理；随机约束则还需要控制采样导致的可行性判断误差。

### 2.7 KKT 条件、近似 KKT 点与概率保证 `[P.31-34]`

**KKT 条件** `[P.31]`

采用约束约定 $c_i(x) \le 0$，定义拉格朗日函数：

$$
\mathcal{L}(x, \lambda) = f(x) + \sum_{i \in \mathcal{E} \cup \mathcal{I}} \lambda_i c_i(x).
$$

**KKT 系统**

$$
\begin{aligned}
0 &\in \nabla_x \mathcal{L}(x^\star, \lambda^\star) + \mathcal{N}_X(x^\star), \\
c_i(x^\star) &= 0, \quad i \in \mathcal{E}, \\
c_i(x^\star) &\le 0, \quad i \in \mathcal{I}, \\
\lambda_i^\star &\ge 0, \quad i \in \mathcal{I}, \\
\lambda_i^\star c_i(x^\star) &= 0, \quad i \in \mathcal{I}.
\end{aligned}
$$

**不等式方向、乘子符号与拉格朗日函数的符号必须一致。**

**KKT 条件的含义** `[P.32]`

对闭凸集合 $X$ 和 $x \in X$，法锥定义为

$$
\mathcal{N}_X(x) = \{v \in \mathbb{R}^n : \langle v, y - x \rangle \le 0,\ \forall y \in X\}.
$$

- **稳定性**：目标梯度、约束梯度与集合几何达到平衡；
- **原始可行性**：满足等式与不等式约束；
- **对偶可行性**：不等式约束乘子非负；
- **互补松弛性**：非活跃不等式的乘子为零。

> **约束规格条件**：在适当条件下，局部极小点满足 KKT 条件。在非凸问题中，KKT 点一般仅表示一阶稳定性。

**近似 KKT 点** `[P.33]`

对 $x \in X$、$\lambda_{\mathcal{I}} \ge 0$，定义

$$
\begin{aligned}
r_{\mathrm{stat}} &:= \mathrm{dist}\left(0, \nabla_x \mathcal{L}(x, \lambda) + \mathcal{N}_X(x)\right), \\
r_{\mathrm{eq}} &:= \|c_{\mathcal{E}}(x)\|, \\
r_{\mathrm{ineq}} &:= \|[c_{\mathcal{I}}(x)]_+\|, \\
r_{\mathrm{comp}} &:= \|\lambda_{\mathcal{I}} \circ c_{\mathcal{I}}(x)\|.
\end{aligned}
$$

**定义 6（一种近似 KKT 标准）**：若存在 $\lambda_{\mathcal{I}} \ge 0$，使

$$
R_{\mathrm{KKT}}(x, \lambda) := \max\{r_{\mathrm{stat}}, r_{\mathrm{eq}}, r_{\mathrm{ineq}}, r_{\mathrm{comp}}\} \le \epsilon,
$$

则称 $x$ 满足相应的 $\epsilon$-近似 KKT 条件。

其中 $[z]_+$ 表示逐分量取正部，$\circ$ 表示 Hadamard 乘积。

**期望保证与高概率保证** `[P.34]`

**期望意义下的保证**

$$
\mathbb{E}\left[R_{\mathrm{KKT}}(x_R, \lambda_R)\right] \le \epsilon.
$$

**高概率意义下的保证**

$$
\mathbb{P}\left\{R_{\mathrm{KKT}}(x_R, \lambda_R) \le \epsilon\right\} \ge 1 - \delta.
$$

- $\epsilon$：精度要求；
- $\delta$：允许的算法失败概率；
- 两种保证不同，对应的复杂度也可能不同。

**算法成功概率与机会约束中的环境概率需要区分。**

---

## 三、随机性来源及其算法影响 `[P.35-46]`

### 3.1 随机性来源概览 `[P.36]`

| 随机性来源 | 典型表现 |
| --- | --- |
| 数据采样 | 有限训练集、小批量梯度 |
| 观测噪声 | 同一点的函数值观测不同 |
| 梯度估计 | 随机波动、截断偏差、近似误差 |
| 仿真过程 | 随机种子、场景采样、数值误差 |
| 模型不确定性 | 分布与系统参数估计不准 |
| 环境非平稳性 | 目标变化、分布漂移、相关采样 |
| 随机约束 | 约束值与梯度都需要估计 |

**基本原则**：先识别随机性如何进入问题，再确定信息模型和算法假设。

### 3.2 数据采样：小批量与方差 `[P.37]`

设给定历史信息 $\mathcal{F}_k$ 后，$G_{k,1}, \dots, G_{k,B}$ 条件独立，且

$$
\mathbb{E}[G_{k,j} \mid \mathcal{F}_k] = \nabla f(x_k),
$$

$$
\mathbb{E}[\|G_{k,j} - \nabla f(x_k)\|^2 \mid \mathcal{F}_k] \le \sigma^2.
$$

**命题 1（小批量平均的方差界）**：对

$$
g_k = \frac{1}{B} \sum_{j=1}^B G_{k,j},
$$

有

$$
\mathbb{E}[\|g_k - \nabla f(x_k)\|^2 \mid \mathcal{F}_k] \le \frac{\sigma^2}{B}.
$$

> **核心提示**：降低方差的同时，每轮梯度计算量也随批量增加。

### 3.3 观测噪声与有限差分 `[P.38]`

设函数值观测为

$$
Y(x) = f(x) + \varepsilon, \qquad \mathbb{E}[\varepsilon \mid x] = 0.
$$

有限差分包含

$$
\frac{Y(x + \mu u) - Y(x)}{\mu} = \frac{f(x + \mu u) - f(x)}{\mu} + \frac{\varepsilon_+ - \varepsilon_0}{\mu}.
$$

- $\mu$ 较小，可以减小差分近似偏差；
- 但独立观测噪声会被 $1/\mu$ 放大；
- 重复观测可以降低方差，但增加评估成本。

**零阶方法的基本权衡**：差分偏差、观测噪声与函数评估预算之间的平衡。

### 3.4 梯度估计：波动与偏差 `[P.39]`

**误差分解**

$$
g_k = \nabla f(x_k) + b_k + \zeta_k,
$$

其中

$$
b_k = \mathbb{E}[g_k \mid \mathcal{F}_k] - \nabla f(x_k), \qquad \mathbb{E}[\zeta_k \mid \mathcal{F}_k] = 0.
$$

| 随机波动 | 系统偏差 |
| --- | --- |
| 小批量采样 | 截断与有限差分 |
| 观测噪声 | 内层问题近似求解 |
| 随机方向 | 延迟、压缩与未充分混合 |

> **核心提示**：增加平均样本数不一定能够消除系统偏差。

### 3.5 仿真与黑盒评估 `[P.40]`

目标函数可能只能由仿真程序、实验平台或黑盒系统给出。

算法除了更新决策变量，还需要决定：

1. 在哪些点进行评估？
2. 每个点重复评估多少次？
3. 使用低精度还是高精度仿真？
4. 如何分配探索与精确估计的预算？

**常见方法**：零阶方法、随机方向方法、样本平均近似、多保真方法和代理模型方法。

> **核心提示**：评估昂贵时，函数评估次数往往比迭代次数更重要。

### 3.6 模型不确定性与分布鲁棒优化 `[P.41]`

普通期望模型基于一个给定分布：$\min_{x \in X} \mathbb{E}_{\xi \sim P}[F(x;\xi)]$。

**分布鲁棒模型**：若真实分布仅知属于集合 $\mathcal{P}$，考虑

$$
\min_{x \in X} \sup_{P \in \mathcal{P}} \mathbb{E}_{\xi \sim P}[F(x;\xi)].
$$

- 从单个分布下的平均表现转向分布集合中的最坏表现；
- 集合 $\mathcal{P}$ 决定稳健性与保守性；
- 模型与计算可能更加复杂。

**区别**：采样噪声关注如何估计一个给定模型；模型不确定性还关注所用模型是否准确。

### 3.7 非平稳环境与相关采样 `[P.42]`

环境变化时，目标可能随时间变化：

$$
f_t(x) = \mathbb{E}[F_t(x;\xi_t)].
$$

| 非平稳性 | 相关性 |
| --- | --- |
| 最优决策可能变化 | 马尔可夫轨迹 |
| 更关注跟踪和动态遗憾 | 时间序列观测 |
| 步长过小会削弱适应能力 | 异步与延迟反馈 |

**理论影响**：不能直接套用独立同分布采样和条件无偏假设，需要研究混合性、延迟或漂移等额外因素。

### 3.8 随机性如何影响约束处理 `[P.43]`

考虑期望约束

$$
c(x) = \mathbb{E}[C(x;\xi)] \le 0.
$$

**样本可行不等于真实可行**

$$
C(x;\xi) \le 0 \quad \nRightarrow \quad c(x) \le 0.
$$

- 随机估计可能使算法误判可行性；
- 约束噪声与乘子更新可能相互影响；
- 机会约束需要估计尾部违约概率；
- 稀有事件可能需要大量样本才能准确评估。

> **核心提示**：算法分析必须同时控制目标误差与可行性误差。

### 3.9 收敛分析：光滑性下降关系与有限时间界 `[P.44-46]`

#### 光滑性下降关系 `[P.44]`

假设 $f$ 是 $L$-光滑函数：

$$
\|\nabla f(x) - \nabla f(y)\| \le L\|x - y\|.
$$

**引理 1（下降引理）**

$$
f(y) \le f(x) + \langle \nabla f(x), y - x \rangle + \frac{L}{2}\|y - x\|^2.
$$

代入

$$
x_{k+1} = x_k - \alpha_k g_k,
$$

得到

$$
f(x_{k+1}) \le f(x_k) - \alpha_k \langle \nabla f(x_k), g_k \rangle + \frac{L\alpha_k^2}{2}\|g_k\|^2.
$$

#### 下降项与噪声项 `[P.45]`

条件无偏性与方差界给出

$$
\mathbb{E}[\|g_k\|^2 \mid \mathcal{F}_k] \le \|\nabla f(x_k)\|^2 + \sigma^2.
$$

因此

$$
\mathbb{E}[f(x_{k+1}) \mid \mathcal{F}_k] \le f(x_k) - \alpha_k\left(1 - \frac{L\alpha_k}{2}\right)\|\nabla f(x_k)\|^2 + \frac{L\alpha_k^2}{2}\sigma^2.
$$

**两类作用**

- 负的梯度范数项提供下降；
- 方差项反映随机噪声带来的代价。

> **核心提示**：步长需要在有效下降与噪声控制之间折中。

#### 一个基本的有限时间界 `[P.46]`

设 $f$ 有下界 $f_{\inf}$，并使用常步长

$$
0 < \alpha \le \frac{1}{L}, \qquad \Delta = f(x_0) - f_{\inf}.
$$

对下降关系取期望并累加求平均，可得：

**平均梯度范数平方界**

$$
\frac{1}{K} \sum_{k=0}^{K-1} \mathbb{E}\|\nabla f(x_k)\|^2 \le \frac{2\Delta}{\alpha K} + L\alpha\sigma^2
$$

第一项随迭代减少，第二项体现固定步长下的噪声影响。

> **推导补充**：由 $0 < \alpha \le 1/L$ 可知 $1 - L\alpha/2 \ge 1/2$，故对 `[P.45]` 不等式取全期望后有 $\frac{\alpha}{2}\mathbb{E}\|\nabla f(x_k)\|^2 \le \mathbb{E}[f(x_k)] - \mathbb{E}[f(x_{k+1})] + \frac{L\alpha^2}{2}\sigma^2$，从 $k=0$ 到 $K-1$ 累加并利用 $f(x_K) \ge f_{\inf}$、两端同除 $K\alpha/2$ 即得上式。

---

## 四、发展脉络与研究方向 `[P.47-58]`

### 4.1 从随机近似到结构化方法 `[P.48]`

![从随机近似到结构化方法的演进关系图](assets/Chapter05/p48_stochastic_evolution.png)
*图：随机优化方法从经典随机近似、大规模学习向结构化方法与复杂问题结构演进的关系 [P.48]*

- 经典随机近似（随机梯度）→ 大规模学习（小批量、近端、动量）→ 结构化方法（方差缩减、自适应）；
- 大规模学习与结构化方法共同指向复杂问题结构（非凸、约束、黑盒）。

**理论关注点的扩展**：从渐近收敛，扩展到有限时间复杂度、样本效率和高概率保证。

> **核心提示**：各方向相互交织，并非严格的线性替代关系。

### 4.2 经典随机近似与 SGD `[P.49]`

**随机梯度下降**

$$
x_{k+1} = x_k - \alpha_k g_k.
$$

- 单步成本低，适合大规模与流式数据；
- 随机噪声导致迭代波动；
- 步长决定累计更新与噪声影响之间的平衡。

**经典步长条件**：在适当的模型与正则性假设下，常考虑

$$
\sum_{k=0}^\infty \alpha_k = \infty, \qquad \sum_{k=0}^\infty \alpha_k^2 < \infty.
$$

> **核心提示**：步长条件本身不足以单独保证算法收敛。

### 4.3 复合优化：随机近端梯度 `[P.50]`

考虑

$$
\min_x \Phi(x) = f(x) + r(x),
$$

其中 $f$ 光滑，$r$ 可以非光滑。

**定义 7（近端映射）**

$$
\operatorname{prox}_{\alpha r}(v) = \arg\min_y \left\{ r(y) + \frac{1}{2\alpha}\|y - v\|^2 \right\}.
$$

**随机近端梯度更新**

$$
x_{k+1} = \operatorname{prox}_{\alpha_k r}(x_k - \alpha_k g_k).
$$

当 $r$ 为闭凸集合 $X$ 的指示函数时：$x_{k+1} = \Pi_X(x_k - \alpha_k g_k)$。

### 4.4 动量与自适应方法 `[P.51]`

**重球型动量**

$$
v_{k+1} = \beta v_k + g_k, \qquad x_{k+1} = x_k - \alpha_k v_{k+1}.
$$

- 利用历史梯度；
- 累积持续更新方向；
- 改变迭代与噪声的动态行为。

**自适应缩放**

$$
x_{k+1} = x_k - \alpha D_k^{-1/2} g_k.
$$

其中 $D_k$ 根据历史梯度构造并正则化。

- 调整坐标有效步长；
- 适应尺度与稀疏结构；
- 如 AdaGrad、Adam 等。

> **核心提示**：经验有效性与严格复杂度优势需要分别讨论。

### 4.5 方差缩减：利用有限和结构 `[P.52]`

考虑

$$
f_N(x) = \frac{1}{N} \sum_{i=1}^N f_i(x).
$$

即使 $\nabla f_N(x^\star) = 0$，也可能有 $\nabla f_i(x^\star) \ne 0$，因此普通随机梯度的方差不一定在最优点消失。

**参考点修正**：对均匀抽取的 $i_k$，构造

$$
v_k = \nabla f_{i_k}(x_k) - \nabla f_{i_k}(\widetilde{x}) + \nabla f_N(\widetilde{x}).
$$

条件于当前点与参考点，

$$
\mathbb{E}[v_k \mid x_k, \widetilde{x}] = \nabla f_N(x_k).
$$

### 4.6 有限时间复杂度：统一精度标准 `[P.53]`

在前述假设下，适当选择步长可得到

$$
\frac{1}{K} \sum_{k=0}^{K-1} \mathbb{E}\|\nabla f(x_k)\|^2 = O(K^{-1/2}).
$$

若 $R$ 独立均匀取自 $\{0, \dots, K-1\}$，则

$$
\mathbb{E}\|\nabla f(x_R)\|^2 = \frac{1}{K} \sum_{k=0}^{K-1} \mathbb{E}\|\nabla f(x_k)\|^2.
$$

| 平方精度 | 范数精度 |
| --- | --- |
| $\mathbb{E}\|\nabla f(x_R)\|^2 \le \varepsilon$ 对应 $K = O(\varepsilon^{-2})$. | $\mathbb{E}\|\nabla f(x_R)\|^2 \le \epsilon^2$ 对应 $K = O(\epsilon^{-4})$. |

上述阶数省略了光滑常数、初始差距与噪声参数等依赖。

> **原课件注**：本页左栏使用 $\varepsilon$、右栏使用 $\epsilon$ 表示精度阈值（符号样式略不统一）；右栏条件 $\mathbb{E}\|\nabla f(x_R)\|^2 \le \epsilon^2$ 由 Jensen 不等式可推出 $\mathbb{E}\|\nabla f(x_R)\| \le \epsilon$，故称为“范数精度”。

### 4.7 随机高阶方法 `[P.54]`

**利用曲率信息**

$$
\nabla^2 f(x) \qquad \text{或} \qquad \nabla^2 f(x)v.
$$

- 随机牛顿与拟牛顿方法；
- 随机信赖域方法；
- 随机立方正则化方法；
- 子采样 Hessian 与 Hessian–向量乘积。

**一种二阶精度目标**

$$
\|\nabla f(x)\| \le \epsilon, \qquad \lambda_{\min}(\nabla^2 f(x)) \ge -\sqrt{\epsilon}.
$$

> **核心提示**：不能只比较迭代次数，还应计入曲率估计与子问题求解成本。

### 4.8 随机零阶优化 `[P.55]`

当梯度不可得时，可以用函数值差分构造估计。

**高斯方向双点估计**：令 $u \sim \mathcal{N}(0, I_n)$，且与样本 $\xi$ 独立：

$$
g_\mu(x; u, \xi) = \frac{F(x + \mu u; \xi) - F(x; \xi)}{\mu} u.
$$

在适当条件下，其期望对应高斯光滑化目标 $f_\mu(x) = \mathbb{E}_u[f(x + \mu u)]$ 的梯度。

- 适用于黑盒系统、仿真与实验优化；
- 需要处理方向随机性、样本噪声和光滑化偏差；
- 查询复杂度通常依赖变量维数；
- 上式假设同一样本可在两个查询点使用。

> **核心提示**：方向分布不同，估计公式中的缩放也可能不同。

### 4.9 随机约束优化：基本算法机制 `[P.56]`

| 方法 | 基本思想 |
| --- | --- |
| 投影与近端方法 | 通过简单集合投影或近端子问题处理约束 |
| 原始–对偶方法 | 同时更新决策变量与约束乘子 |
| 罚函数方法 | 将约束违反加入目标函数 |
| 增广拉格朗日方法 | 结合乘子更新和约束惩罚 |
| 序列二次规划 | 利用目标二次模型与约束线性化 |

**理论分析重点**：目标下降、可行性、乘子行为与随机估计误差的共同控制。

### 4.10 统一方法论：四个基本问题 `[P.57]`

1. 能够获得什么信息？
   - 函数值、梯度、Hessian 或间接反馈。
2. 随机性具有怎样的结构？
   - 独立采样、有限和、相关采样、有偏或重尾噪声。
3. 问题具有怎样的几何性质？
   - 凸、强凸、非凸、非光滑或带约束。
4. 如何衡量算法表现？
   - 函数值误差、梯度范数、KKT 残差或累计遗憾。

**研究主线**：在明确的信息与结构假设下设计算法，刻画达到给定精度所需的计算与采样成本。

### 4.11 随机优化分析的三个层次 `[P.58]`

![随机优化分析的三个层次流程图](assets/Chapter05/p58_analysis_levels.png)
*图：随机优化理论分析的递进层次——单步层次、迭代层次与非渐近层次 [P.58]*

- 单步层次（一次更新的误差）→ 迭代层次（误差传播与累积）→ 非渐近层次（精度与计算成本）。

- **单步**：随机梯度是否无偏？方差有多大？
- **多步**：历史相关的误差如何消去、平均或累积？
- **有限时间**：给定样本数或迭代次数，可以得到什么精度？

**两类典型保证**：期望意义下的误差界，以及给定失败概率下的高概率界。

---

## 五、随机变量、集中不等式与鞅 `[P.59-84]`

### 5.1 随机对象、概率空间与矩 `[P.60-62]`

#### 随机优化中的随机对象 `[P.60]`

| 层次 | 典型对象 | 分析用途 |
| :--- | :--- | :--- |
| 标量 | 损失、噪声、约束残差 | 函数值误差与事件概率 |
| 向量 | 随机梯度、随机方向 | 搜索方向与梯度误差 |
| 矩阵 | Hessian 估计 | 曲率 |

**基本认识**：随机性附着在具体的算法对象上；不同对象需要采用相应的误差度量。

#### 随机变量与概率空间 `[P.61]`

> **定义 8（随机变量）**：设 $(\Omega, \mathcal{F}, \mathbb{P})$ 为概率空间，其中 $\Omega$ 为样本空间，$\mathcal{F}$ 为事件的 $\sigma$-代数，$\mathbb{P}$ 为概率测度。若映射 $X : \Omega \to \mathbb{R}$ 满足：对任意 $B \in \mathcal{B}(\mathbb{R})$，
>
> $$
> X^{-1}(B) = \{\omega \in \Omega : X(\omega) \in B\} \in \mathcal{F},
> $$
>
> 则称 $X$ 为实值随机变量。

- 随机变量是定义在概率空间上的实值可测函数；
- 取值于 $\mathbb{R}^n$ 的可测映射称为随机向量；
- 取值于 $\mathbb{R}^{m \times n}$ 的可测映射称为随机矩阵。

可测性保证诸如“误差超过阈值”的事件具有确定的概率。

#### 期望、二阶矩与方差 `[P.62]`

> **定义 9（期望与可积性）**：若
>
> $$
> \mathbb{E}[|X|] = \int_{\Omega} |X(\omega)|\, d\mathbb{P}(\omega) < \infty,
> $$
>
> 则称 $X$ 可积，并定义
>
> $$
> \mathbb{E}[X] = \int_{\Omega} X(\omega)\, d\mathbb{P}(\omega).
> $$

> **定义 10（二阶矩与方差）**：二阶矩为 $\mathbb{E}[X^2]$。若其有限，则
>
> $$
> \operatorname{Var}(X) = \mathbb{E}\bigl[(X - \mathbb{E}[X])^2\bigr] = \mathbb{E}[X^2] - (\mathbb{E}[X])^2.
> $$

---

### 5.2 条件期望与条件无偏性 `[P.63-66]`

#### 为什么算法分析需要条件期望？ `[P.63]`

考虑随机梯度迭代

$$
x_{k+1} = x_k - \alpha_k g_k, \qquad g_k = g(x_k; \xi_k).
$$

**采样前的历史信息**：

$$
\mathcal{F}_k = \sigma(x_0, \xi_0, \dots, \xi_{k-1}).
$$

- $x_k$ 由过去的随机样本决定；
- $x_k$ 是 $\mathcal{F}_k$-可测的；
- 给定历史后，只对本步新引入的随机性取平均。

单步分析应以“给定已有历史”为起点。

#### 条件期望的定义 `[P.64]`

> **定义 11（条件期望）**：设 $X$ 可积，$\mathcal{G} \subseteq \mathcal{F}$ 为子 $\sigma$-代数。若随机变量 $Y$ 满足：
>
> 1. $Y$ 可积且 $\mathcal{G}$-可测；
> 2. 对任意 $A \in \mathcal{G}$，
>
> $$
> \int_A Y\, d\mathbb{P} = \int_A X\, d\mathbb{P},
> $$
>
> 则称 $Y$ 为 $X$ 关于 $\mathcal{G}$ 的条件期望，记作
>
> $$
> Y = \mathbb{E}[X \mid \mathcal{G}].
> $$

- 条件期望在几乎处处意义下唯一；
- $\mathbb{E}[X \mid Z]$ 是 $\mathbb{E}[X \mid \sigma(Z)]$ 的简写。

#### 条件期望的基本性质 `[P.65]`

**塔式性质**：若 $\mathcal{H} \subseteq \mathcal{G}$，则

$$
\mathbb{E}\bigl[\mathbb{E}[X \mid \mathcal{G}] \mid \mathcal{H}\bigr] = \mathbb{E}[X \mid \mathcal{H}].
$$

特别地，

$$
\mathbb{E}\bigl[\mathbb{E}[X \mid \mathcal{G}]\bigr] = \mathbb{E}[X].
$$

**提出已知量**：若 $Z$ 为 $\mathcal{G}$-可测，且相关随机量可积，则

$$
\mathbb{E}[ZX \mid \mathcal{G}] = Z\,\mathbb{E}[X \mid \mathcal{G}].
$$

**算法中的作用**：消去噪声交叉项，并把条件单步界转化为无条件递推界。

#### 条件无偏性与误差消去 `[P.66]`

> **假设 3（条件无偏随机梯度）**：
>
> $$
> \mathbb{E}[g_k \mid \mathcal{F}_k] = \nabla f(x_k).
> $$

定义随机梯度误差

$$
e_k = g_k - \nabla f(x_k).
$$

则

$$
\mathbb{E}[e_k \mid \mathcal{F}_k] = 0.
$$

由于 $\nabla f(x_k)$ 为 $\mathcal{F}_k$-可测，在适当可积性下，

$$
\mathbb{E}\bigl[\langle \nabla f(x_k), e_k \rangle \mid \mathcal{F}_k\bigr] = \bigl\langle \nabla f(x_k), \mathbb{E}[e_k \mid \mathcal{F}_k] \bigr\rangle = 0.
$$

这是随机梯度分析中消去交叉项的基本步骤。

---

### 5.3 集中不等式与尾概率界 `[P.67-76]`

#### 从平均表现到尾概率 `[P.67]`

随机优化不仅关心误差的期望，还关心：

$$
\mathbb{P}\{X \ge t\}, \qquad \mathbb{P}\{|X - \mathbb{E}[X]| \ge t\}.
$$

- 随机梯度是否足够准确？
- 样本均值是否接近真实期望？
- 约束违反是否小于给定阈值？
- 算法是否以至少 $1 - \delta$ 的概率达到精度？

**四类基本工具**：马尔可夫、切比雪夫、霍夫丁与伯恩施坦不等式。

#### 马尔可夫不等式 `[P.68-69]`

> **命题 2（马尔可夫不等式）** `[P.68]`：若 $X \ge 0$，且 $\mathbb{E}[X] < \infty$，则对任意 $t > 0$，
>
> $$
> \mathbb{P}(X \ge t) \le \frac{\mathbb{E}[X]}{t}.
> $$

- 只依赖非负性与一阶矩；
- 适用范围广，但概率界通常较粗。

**应用示例：梯度误差** `[P.69]`

假设随机梯度误差满足

$$
\mathbb{E}\|g_k - \nabla f(x_k)\|^2 \le \sigma^2.
$$

对任意 $\epsilon > 0$，

$$
\mathbb{P}\{\|g_k - \nabla f(x_k)\| \ge \epsilon\} = \mathbb{P}\{\|g_k - \nabla f(x_k)\|^2 \ge \epsilon^2\} \le \frac{\sigma^2}{\epsilon^2}.
$$

**一般转换方式**：若非负误差 $R$ 满足 $\mathbb{E}[R] \le a$，则

$$
\mathbb{P}\{R > \epsilon\} \le \frac{a}{\epsilon}.
$$

期望界可以转化为概率界，但置信参数依赖可能较差。

#### 切比雪夫不等式 `[P.70-71]`

> **命题 3（切比雪夫不等式）** `[P.70]`：若 $\mathbb{E}[X] = \mu$、$\operatorname{Var}(X) < \infty$，则
>
> $$
> \mathbb{P}\{|X - \mu| \ge t\} \le \frac{\operatorname{Var}(X)}{t^2}, \qquad t > 0.
> $$

**与马尔可夫不等式的关系**：对非负随机变量 $(X - \mu)^2$ 使用马尔可夫不等式。

- 用方差控制偏离均值的事件；
- 不要求随机变量有界；
- 提供多项式型尾界。

**应用示例：样本均值** `[P.71]`

设 $X_1, \dots, X_m$ 独立同分布，满足

$$
\mathbb{E}[X_i] = \mu, \qquad \operatorname{Var}(X_i) = \sigma^2.
$$

定义 $\bar{X}_m = \frac{1}{m}\sum_{i=1}^m X_i$。由独立性，

$$
\operatorname{Var}(\bar{X}_m) = \frac{\sigma^2}{m}.
$$

**样本均值误差界**：

$$
\mathbb{P}\{|\bar{X}_m - \mu| \ge \epsilon\} \le \frac{\sigma^2}{m\epsilon^2}.
$$

要使失败概率不超过 $\delta$，充分条件为 $m \ge \dfrac{\sigma^2}{\delta\epsilon^2}$。

#### 霍夫丁不等式 `[P.72-73]`

> **命题 4（霍夫丁不等式）** `[P.72]`：设 $X_1, \dots, X_m$ 相互独立，且几乎处处
>
> $$
> a_i \le X_i \le b_i.
> $$
>
> 令 $\bar{X}_m = m^{-1}\sum_{i=1}^m X_i$，则
>
> $$
> \mathbb{P}\{|\bar{X}_m - \mathbb{E}[\bar{X}_m]| \ge \epsilon\} \le 2\exp\left(-\frac{2m^2\epsilon^2}{\sum_{i=1}^m (b_i - a_i)^2}\right).
> $$

- 利用独立性与有界性；
- 不需要知道精确方差；
- 得到指数型尾界。

**样本复杂度** `[P.73]`

若所有样本都满足 $a \le X_i \le b$，则

$$
\mathbb{P}\{|\bar{X}_m - \mathbb{E}[\bar{X}_m]| \ge \epsilon\} \le 2\exp\left(-\frac{2m\epsilon^2}{(b - a)^2}\right).
$$

**达到置信水平 $1 - \delta$**：充分条件为

$$
m \ge \frac{(b - a)^2}{2\epsilon^2}\log\frac{2}{\delta}.
$$

- 对失败概率的依赖由 $1/\delta$ 改为 $\log(1/\delta)$；
- 适用于有界损失、有界约束样本等；
- 只有有限方差时，不能直接使用该结论。

#### 伯恩施坦不等式 `[P.74-75]`

> **命题 5（伯恩施坦不等式）** `[P.74]`：设 $X_1, \dots, X_m$ 相互独立，
>
> $$
> \mathbb{E}[X_i] = 0, \qquad |X_i| \le M \quad \text{a.s.}
> $$
>
> 记
>
> $$
> v = \sum_{i=1}^m \operatorname{Var}(X_i).
> $$
>
> 则对任意 $t > 0$，
>
> $$
> \mathbb{P}\left\{\sum_{i=1}^m X_i \ge t\right\} \le \exp\left(-\frac{t^2}{2(v + Mt/3)}\right).
> $$
>
> 进一步，
>
> $$
> \mathbb{P}\left\{\left|\sum_{i=1}^m X_i\right| \ge t\right\} \le 2\exp\left(-\frac{t^2}{2(v + Mt/3)}\right).
> $$

**方差敏感性** `[P.75]`

设 $X_i$ 独立同分布，满足

$$
\mathbb{E}[X_i] = \mu, \qquad \operatorname{Var}(X_i) = \sigma^2, \qquad |X_i - \mu| \le M.
$$

则

$$
\mathbb{P}\{|\bar{X}_m - \mu| \ge \epsilon\} \le 2\exp\left(-\frac{m\epsilon^2}{2(\sigma^2 + M\epsilon/3)}\right).
$$

**达到失败概率 $\delta$ 的充分条件**：

$$
m \ge \frac{2(\sigma^2 + M\epsilon/3)}{\epsilon^2}\log\frac{2}{\delta}.
$$

当实际方差较小时，可以比仅使用幅度界更精细。

#### 如何选择概率不等式？ `[P.76]`

| 工具 | 主要条件 | 尾界特点 |
| :--- | :--- | :--- |
| 马尔可夫 | 非负、一阶矩有限 | 通用但较粗 |
| 切比雪夫 | 有限方差 | 多项式型 |
| 霍夫丁 | 独立、有界 | 指数型 |
| 伯恩施坦 | 独立、有界、利用方差 | 方差敏感的指数型 |

**使用原则**：先检查信息条件，再选择工具；不能仅因为希望得到指数尾界就直接套用指数型不等式。

---

### 5.4 滤过、鞅与鞅差序列 `[P.77-80]`

#### 为什么需要鞅工具？ `[P.77]`

随机梯度误差为

$$
e_k = g(x_k; \xi_k) - \nabla f(x_k).
$$

即使 $\xi_k$ 与历史独立，$e_k$ 也通常不是相互独立的：

- $x_k$ 依赖此前全部样本；
- 误差分布可能随 $x_k$ 改变；
- 误差具有历史依赖，但仍可能条件零均值。

**适合算法的误差结构**：

$$
\mathbb{E}[e_k \mid \mathcal{F}_k] = 0.
$$

允许历史依赖，同时排除当前条件下的系统偏差。

鞅差序列正是刻画这一结构的自然工具。

#### 滤过与适应性 `[P.78]`

> **定义 12（滤过）**：若一族子 $\sigma$-代数满足
>
> $$
> \mathcal{F}_0 \subseteq \mathcal{F}_1 \subseteq \cdots \subseteq \mathcal{F},
> $$
>
> 则称 $\{\mathcal{F}_k\}_{k \ge 0}$ 为一个滤过。

> **定义 13（适应过程）**：若对每个 $k$，随机变量 $X_k$ 都是 $\mathcal{F}_k$-可测的，则称 $\{X_k\}$ 适应于 $\{\mathcal{F}_k\}$。

- 滤过表示随时间增加的信息；
- 适应性表示当前随机量可由当前信息确定；
- 算法不能利用尚未观察到的未来样本。

#### 鞅与鞅差序列 `[P.79]`

> **定义 14（鞅）**：可积过程 $\{M_k\}_{k \ge 0}$ 适应于 $\{\mathcal{F}_k\}$，且
>
> $$
> \mathbb{E}[M_{k+1} \mid \mathcal{F}_k] = M_k \quad \text{a.s.},
> $$
>
> 则称其为鞅。

> **定义 15（鞅差序列）**：可积过程 $\{D_k\}_{k \ge 1}$ 适应于 $\{\mathcal{F}_k\}$，且
>
> $$
> \mathbb{E}[D_k \mid \mathcal{F}_{k-1}] = 0 \quad \text{a.s.},
> $$
>
> 则称其为鞅差序列。

**直观理解**：给定当前信息后，鞅的下一步没有可预测的平均增量。

#### 鞅差的累积与算法噪声 `[P.80]`

若 $\{D_k\}$ 是鞅差序列，定义

$$
M_0 = 0, \qquad M_n = \sum_{k=1}^n D_k.
$$

则

$$
\mathbb{E}[M_{n+1} \mid \mathcal{F}_n] = M_n + \mathbb{E}[D_{n+1} \mid \mathcal{F}_n] = M_n.
$$

**随机梯度误差的索引**：对采样前历史

$$
\mathcal{F}_k = \sigma(x_0, \xi_0, \dots, \xi_{k-1}),
$$

定义

$$
D_{k+1} = g(x_k; \xi_k) - \nabla f(x_k).
$$

条件无偏性给出

$$
\mathbb{E}[D_{k+1} \mid \mathcal{F}_k] = 0.
$$

---

### 5.5 鞅收敛与集中工具 `[P.81-84]`

#### Robbins–Siegmund 定理 `[P.81-82]`

> **定理 1（Robbins–Siegmund 定理）** `[P.81]`：设非负随机过程 $\{X_k\}, \{Y_k\}, \{Z_k\}, \{W_k\}$ 适应于滤过 $\{\mathcal{F}_k\}$，且各 $X_k$ 可积。若几乎必然有
>
> $$
> \mathbb{E}[X_{k+1} \mid \mathcal{F}_k] \le (1 + Y_k)X_k - Z_k + W_k,
> $$
>
> 并且
>
> $$
> \sum_{k=0}^{\infty} Y_k < \infty, \qquad \sum_{k=0}^{\infty} W_k < \infty \quad \text{a.s.},
> $$
>
> 则：
>
> 1. $X_k$ 几乎必然收敛到有限随机变量；
> 2. $\sum_{k=0}^{\infty} Z_k < \infty \quad \text{a.s.}$

**如何使用？** `[P.82]`

典型递推关系为

$$
\mathbb{E}[X_{k+1} \mid \mathcal{F}_k] \le X_k - a_k V_k + b_k,
$$

其中各项非负，且

$$
\sum_{k=0}^{\infty} b_k < \infty.
$$

**Robbins–Siegmund 定理给出的结论**：

$$
X_k \text{ 几乎必然收敛}, \qquad \sum_{k=0}^{\infty} a_k V_k < \infty \quad \text{a.s.}
$$

若进一步 $\sum_k a_k = \infty$，则

$$
\liminf_{k \to \infty} V_k = 0 \quad \text{a.s.}
$$

> **原课件注**：上述使用方式对应定理 1 中取 $Y_k = 0$、$Z_k = a_k V_k$、$W_k = b_k$ 的情形；若 $a_k, b_k$ 为随机量，还需适应于 $\{\mathcal{F}_k\}$，且 $\sum_{k=0}^{\infty} b_k < \infty$、$\sum_k a_k = \infty$ 应在几乎必然意义下理解。

#### 阿祖玛–霍夫丁不等式 `[P.83]`

> **命题 6（阿祖玛–霍夫丁不等式）**：设 $\{D_k\}_{k=1}^N$ 为实值鞅差序列，且存在确定常数 $c_k \ge 0$，使
>
> $$
> |D_k| \le c_k \quad \text{a.s.}
> $$
>
> 则对任意 $t > 0$，
>
> $$
> \mathbb{P}\left\{\left|\sum_{k=1}^N D_k\right| \ge t\right\} \le 2\exp\left(-\frac{t^2}{2\sum_{k=1}^N c_k^2}\right).
> $$

- 不要求增量相互独立；
- 要求条件零均值与有界增量；
- 适用于历史相关误差的累积控制。

#### 鞅工具：两个不同的任务 `[P.84]`

| 渐近收敛（Robbins–Siegmund 定理） | 有限时间集中（阿祖玛–霍夫丁不等式） |
| :--- | :--- |
| 控制近似下降递推 | 控制鞅差和 |
| 证明势函数收敛 | 给出显式失败概率 |
| 证明下降量可求和 | 支持高概率误差分析 |

**共同特点**：利用条件期望结构，而不是要求算法误差彼此独立。

---

## 六、随机近似估计 `[P.85-109]`

### 6.1 估计对象、无偏性与偏差–方差分解 `[P.86-89]`

#### 算法依赖什么样的估计？ `[P.86]`

随机优化通常只能获得以下对象的近似：

- 目标函数值；
- 梯度、次梯度或 Hessian；
- 约束残差与约束梯度；
- 风险值、长期回报或其他期望量。

| 概念 | 含义 |
| :--- | :--- |
| **偏差** | 平均估计与真实对象之间的系统性差异。 |
| **方差** | 随机估计围绕自身均值的波动。 |

> 估计质量直接影响算法方向、稳定性与样本效率。

#### 无偏估计与有偏估计 `[P.87]`

**定义 16（无偏估计）**：若估计量 $\widehat{\theta}$ 满足

$$
\mathbb{E}[\widehat{\theta}] = \theta,
$$

则称其为 $\theta$ 的无偏估计。

**定义 17（偏差）**：记

$$
\mathrm{Bias}(\widehat{\theta}) := \mathbb{E}[\widehat{\theta}] - \theta.
$$

若该量非零，则称估计有偏。

**随机梯度的例子**：

$$
\mathbb{E}[g(x; \xi)] = \nabla f(x)
$$

表示固定查询点 $x$ 处的无偏性。

#### 均方误差的偏差–方差分解 `[P.88]`

**命题 7（标量情形）**：若 $\widehat{\theta}$ 具有有限二阶矩，则

$$
\mathbb{E}[(\widehat{\theta} - \theta)^2] = \mathrm{Var}(\widehat{\theta}) + \mathrm{Bias}(\widehat{\theta})^2.
$$

**命题 8（向量情形）**：对确定向量 $g$，

$$
\mathbb{E}\|\widehat{g} - g\|^2 = \mathbb{E}\|\widehat{g} - \mathbb{E}[\widehat{g}]\|^2 + \|\mathbb{E}[\widehat{g}] - g\|^2.
$$

**关键**：将误差分成零均值波动和确定偏移，展开平方后交叉项为零。

#### 偏差与方差对算法的影响 `[P.89]`

考虑

$$
x_{k+1} = x_k - \alpha_k \widehat{g}_k,
$$

以及条件分解

$$
\widehat{g}_k = \nabla f(x_k) + b_k + \zeta_k,
$$

其中

$$
b_k = \mathbb{E}[\widehat{g}_k \mid \mathcal{F}_k] - \nabla f(x_k), \qquad \mathbb{E}[\zeta_k \mid \mathcal{F}_k] = 0.
$$

- **方差大**：迭代波动更强，可能需要更小步长或更多样本；
- **偏差不消失**：算法可能稳定在偏离原问题解的位置；
- **偏差可控**：可以与计算成本、方差降低进行权衡。

---

### 6.2 例：偏差与稳态误差及其推导 `[P.90-92]`

#### 问题描述与主要结论 `[P.90]`

考虑一维二次函数

$$
f(x) = \frac{1}{2} x^2, \qquad x^\star = 0.
$$

使用估计

$$
\widehat{g}_k = x_k + b + \zeta_k,
$$

其中 $\zeta_k$ 独立于历史、均值为零、方差为 $\sigma^2$。

若 $0 < \alpha < 2$，则 $x_{k+1} = (1 - \alpha) x_k - \alpha b - \alpha \zeta_k$。

**长期均值与方差**：对具有有限二阶矩的初始点，

$$
\lim_{k \to \infty} \mathbb{E}[x_k] = -b,
$$

$$
\lim_{k \to \infty} \mathrm{Var}(x_k) = \frac{\alpha \sigma^2}{2 - \alpha}.
$$

> 减小步长可降低方差影响，但不能消除固定偏差 $b$。

#### 推导：长期均值与稳态方差 `[P.91]`

令 $y_k = x_k + b$。将原递推式两边加上 $b$，得到

$$
y_{k+1} = (1 - \alpha) y_k - \alpha \zeta_k.
$$

**长期均值**：由于 $\mathbb{E}[\zeta_k] = 0$，取期望并迭代可得

$$
\mathbb{E}[y_k] = (1 - \alpha)^k \mathbb{E}[y_0].
$$

当 $0 < \alpha < 2$ 时，$|1 - \alpha| < 1$，因此 $\mathbb{E}[y_k] \to 0$，即 $\mathbb{E}[x_k] \to -b$。

**稳态方差**：记 $v_k = \mathrm{Var}(x_k) = \mathrm{Var}(y_k)$。由于 $\zeta_k$ 独立于 $y_k$，取方差得到

$$
v_{k+1} = (1 - \alpha)^2 v_k + \alpha^2 \sigma^2.
$$

因为 $(1 - \alpha)^2 < 1$，该递推收敛到固定点

$$
v_\infty = \frac{\alpha^2 \sigma^2}{1 - (1 - \alpha)^2} = \frac{\alpha \sigma^2}{2 - \alpha}.
$$

#### 推导：稳态均方误差 `[P.92]`

由于 $x^\star = 0$，均方误差可分解为

$$
\mathbb{E}[(x_k - x^\star)^2] = (\mathbb{E}[x_k])^2 + \mathrm{Var}(x_k).
$$

代入长期均值与稳态方差，得到

$$
\lim_{k \to \infty} \mathbb{E}[(x_k - x^\star)^2] = \underbrace{b^2}_{\text{偏差平方}} + \underbrace{\frac{\alpha \sigma^2}{2 - \alpha}}_{\text{稳态方差}}
$$

**结论**：减小步长 $\alpha$ 可以降低稳态方差，但不能消除固定偏差 $b$ 带来的误差项 $b^2$。

---

### 6.3 小批量平均 `[P.93-94]`

#### 小批量均方误差 `[P.93]`

设 $\widehat{g}^{(1)}, \dots, \widehat{g}^{(m)}$ 是对 $g$ 的独立同分布无偏估计，且

$$
\mathbb{E}\|\widehat{g}^{(i)} - g\|^2 \le \sigma^2.
$$

定义

$$
\bar{g}_m = \frac{1}{m} \sum_{i=1}^m \widehat{g}^{(i)}.
$$

**命题 9（小批量的均方误差）**：

$$
\mathbb{E}[\bar{g}_m] = g, \qquad \mathbb{E}\|\bar{g}_m - g\|^2 \le \frac{\sigma^2}{m}.
$$

> 用更多样本换取更稳定的方向，但单步成本随之增加。

#### 小批量方差为什么按 $1/m$ 下降？ `[P.94]`

令

$$
e_i = \widehat{g}^{(i)} - g, \qquad \mathbb{E}[e_i] = 0.
$$

展开平方：

$$
\begin{aligned}
\mathbb{E}\|\bar{g}_m - g\|^2 &= \frac{1}{m^2} \mathbb{E}\left\|\sum_{i=1}^m e_i\right\|^2 \\
&= \frac{1}{m^2} \sum_{i=1}^m \mathbb{E}\|e_i\|^2 + \frac{2}{m^2} \sum_{i<j} \mathbb{E}\langle e_i, e_j \rangle.
\end{aligned}
$$

独立性与零均值给出 $\mathbb{E}\langle e_i, e_j \rangle = 0$，$i \ne j$。因此

$$
\mathbb{E}\|\bar{g}_m - g\|^2 \le \frac{\sigma^2}{m}.
$$

---

### 6.4 控制变量 `[P.95-96]`

#### 控制变量：利用相关信息 `[P.95]`

设需要估计 $\mathbb{E}[Y]$，另有随机变量 $C$，其均值 $\mathbb{E}[C]$ 已知。

**控制变量估计**：

$$
\widetilde{Y} = Y - \lambda (C - \mathbb{E}[C]).
$$

对确定系数 $\lambda$，

$$
\mathbb{E}[\widetilde{Y}] = \mathbb{E}[Y].
$$

若二阶矩有限，则

$$
\mathrm{Var}(\widetilde{Y}) = \mathrm{Var}(Y) + \lambda^2 \mathrm{Var}(C) - 2\lambda \mathrm{Cov}(Y, C).
$$

其中，$\mathrm{Cov}(\cdot, \cdot)$ 表示协方差矩阵。

> **原课件注**：此处讨论的 $Y, C, \lambda$ 均为标量（结合下一页 $\lambda^\star = \mathrm{Cov}(Y,C)/\mathrm{Var}(C)$ 与相关系数 $\rho_{Y,C}$），$\mathrm{Cov}(Y, C)$ 应为标量**协方差**而非“协方差矩阵”。

> 方差降低不一定依赖更多样本，也可以依赖结构利用。

#### 控制变量：最优系数 `[P.96]`

若 $\mathrm{Var}(C) > 0$，最小化方差的系数为

$$
\lambda^\star = \frac{\mathrm{Cov}(Y, C)}{\mathrm{Var}(C)}.
$$

于是

$$
\mathrm{Var}(\widetilde{Y}) = \mathrm{Var}(Y) - \frac{\mathrm{Cov}(Y, C)^2}{\mathrm{Var}(C)}.
$$

当两者方差都非零时，还可写为 $\mathrm{Var}(\widetilde{Y}) = \mathrm{Var}(Y)(1 - \rho_{Y, C}^2)$。

**启示**：

- 相关性越强，潜在方差降低越明显；
- 关键是找到均值已知且易于计算的相关随机量；
- 有限和优化中的参考梯度修正体现了这一思想。

---

### 6.5 递归估计与指数加权平均 `[P.97-100]`

#### 递归估计与指数加权平均 `[P.97]`

**递归更新**：

$$
v_{k+1} = (1 - \beta_k) v_k + \beta_k Y_k.
$$

- 不需要保存全部历史样本；
- 单次更新成本低，适合在线环境；
- 可用于均值、动量和梯度二阶统计量的估计。

**固定权重的特点**：当 $\beta_k \equiv \beta \in (0, 1)$ 时，近期观测具有更高权重，但估计通常保留随机波动。

> 需要区分初始化偏差、随机波动与跟踪变化目标的滞后。

#### 递归估计：初始化与方差 `[P.98]`

设 $Y_k$ 独立同分布，

$$
\mathbb{E}[Y_k] = \theta, \qquad \mathrm{Var}(Y_k) = \sigma^2,
$$

$v_0$ 为确定值，且 $\beta_k \equiv \beta \in (0, 1)$。

展开递推：

$$
v_k = (1 - \beta)^k v_0 + \beta \sum_{j=0}^{k-1} (1 - \beta)^{k-1-j} Y_j.
$$

**均值与长期方差**：

$$
\mathbb{E}[v_k] - \theta = (1 - \beta)^k (v_0 - \theta), \qquad \lim_{k \to \infty} \mathrm{Var}(v_k) = \frac{\beta}{2 - \beta} \sigma^2.
$$

**结论**：初始化偏差可以消失，但固定权重下的方差不一定趋于零。

#### 递归估计：初始化偏差为何消失？ `[P.99]`

设 $Y_k$ 独立同分布，$\mathbb{E}[Y_k] = \theta$，$\mathrm{Var}(Y_k) = \sigma^2$。从确定值 $v_0$ 出发，以固定权重 $\beta \in (0, 1)$ 更新：

$$
v_{k+1} = (1 - \beta) v_k + \beta Y_k.
$$

**初始化偏差的递推**：两边取期望并减去 $\theta$，得到

$$
\mathbb{E}[v_{k+1}] - \theta = (1 - \beta)(\mathbb{E}[v_k] - \theta).
$$

迭代 $k$ 次，并利用 $\mathbb{E}[v_0] = v_0$，可得

$$
\mathbb{E}[v_k] - \theta = (1 - \beta)^k (v_0 - \theta).
$$

因为 $0 < 1 - \beta < 1$，初始化偏差按几何速度趋于零。

#### 递归估计：长期方差如何计算？ `[P.100]`

展开递推可得

$$
v_k = (1 - \beta)^k v_0 + \beta \sum_{j=0}^{k-1} (1 - \beta)^{k-1-j} Y_j.
$$

由于 $v_0$ 是常数，第一项不贡献方差。各 $Y_j$ 相互独立，因此求和项的方差等于各项方差之和：

$$
\begin{aligned}
\mathrm{Var}(v_k) &= \beta^2 \sigma^2 \sum_{j=0}^{k-1} (1 - \beta)^{2(k-1-j)} \\
&= \beta^2 \sigma^2 \frac{1 - (1 - \beta)^{2k}}{1 - (1 - \beta)^2} \\
&= \frac{\beta}{2 - \beta} \sigma^2 \bigl[1 - (1 - \beta)^{2k}\bigr].
\end{aligned}
$$

**长期方差**：因为 $(1 - \beta)^{2k} \to 0$，所以

$$
\lim_{k \to \infty} \mathrm{Var}(v_k) = \frac{\beta}{2 - \beta} \sigma^2.
$$

---

### 6.6 有限和结构与方差缩减 `[P.101-103]`

#### 有限和结构与方差缩减 `[P.101]`

考虑有限和目标

$$
f(x) = \frac{1}{N} \sum_{i=1}^N f_i(x).
$$

均匀抽取 $i$ 时，

$$
\mathbb{E}_i[\nabla f_i(x)] = \nabla f(x).
$$

但即使 $\nabla f(x^\star) = 0$，仍可能有 $\nabla f_i(x^\star) \ne 0$。

**普通随机梯度的局限**：接近最优解并不自动意味着单样本梯度的方差趋于零。

> 方差缩减利用有限和结构、参考点或历史信息改进估计。

#### 参考点修正估计 `[P.102]`

给定参考点 $\widetilde{x}$，并精确计算

$$
\nabla f(\widetilde{x}) = \frac{1}{N} \sum_{i=1}^N \nabla f_i(\widetilde{x}).
$$

均匀抽取 $i$，构造

$$
v = \nabla f_i(x) - \nabla f_i(\widetilde{x}) + \nabla f(\widetilde{x}).
$$

**无偏性**：条件于给定的 $x, \widetilde{x}$，

$$
\mathbb{E}_i[v] = \nabla f(x).
$$

- $x$ 接近 $\widetilde{x}$ 时，梯度差的波动可能较小；
- $x = \widetilde{x}$ 时，该估计恰为完整梯度。

#### 方差缩减的条件与代价 `[P.103]`

**潜在收益**：在适当结构与假设下，估计误差可随算法推进而降低，从而改善收敛速度或样本效率。

- 可能需要周期性计算完整梯度；
- 可能需要保存历史梯度信息；
- 递归估计不一定具有逐步条件无偏性；
- 流式数据或非平稳环境下，参考信息可能过时。

> 若参考梯度只是近似值，无偏性需要重新检查。

**比较标准**：同时比较迭代次数、梯度评估次数、存储与通信成本。

---

### 6.7 课堂思考与参考答案 `[P.104-107]`

#### 概念判断（题目 `[P.104]` / 答案 `[P.105]`）

判断下列说法是否正确，并说明理由。

1. 目标写成 $f(x) = \mathbb{E}[F(x; \xi)]$，因此 $f(x)$ 本身一定是随机变量。
   - **答：错。** 分布固定且期望存在时，$f$ 是确定函数；随机性可以体现在迭代点中。
2. 训练样本固定后，经验风险是确定函数，所以不能再使用随机算法求解。
   - **答：错。** 确定的有限和目标仍可通过随机选择分量进行优化。
3. 增大小批量，一定能消除随机梯度的系统偏差。
   - **答：错。** 平均通常降低随机波动，不自动消除系统偏差。
4. 对非凸问题，梯度范数很小意味着接近全局最优解。
   - **答：错。** 小梯度只表示一阶近似稳定性。
5. 样本平均约束满足，不一定意味着真实期望约束满足。
   - **答：对。** 样本估计存在统计误差，需要进一步控制真实可行性。

#### 复杂度与约束（题目 `[P.106]` / 答案 `[P.107]`）

1. 算法运行 $T$ 轮，每轮使用 $B$ 个新样本，每个样本计算一次梯度。样本总数和梯度评估总数分别是多少？
   - **答**：在题设计数方式下：

   $$
   \text{样本总数} = TB, \qquad \text{梯度评估总数} = TB.
   $$

2. 若

   $$
   \mathbb{E}\|\nabla f(x_R)\|^2 \le \frac{C}{\sqrt{K}},
   $$

   为使左侧不超过 $\epsilon^2$，需要怎样选择 $K$？
   - **答**：由

   $$
   \frac{C}{\sqrt{K}} \le \epsilon^2
   $$

   得

   $$
   K \ge C^2 \epsilon^{-4}.
   $$

3. 随机约束量 $C$ 以相同概率取值 $-2$ 和 $1$。判断下列条件是否成立：

   $$
   \mathbb{E}[C] \le 0, \qquad \mathbb{P}(C \le 0) \ge 0.95.
   $$

   - **答**：

   $$
   \mathbb{E}[C] = \frac{1}{2}(-2) + \frac{1}{2}(1) = -\frac{1}{2} \le 0,
   $$

   但

   $$
   \mathbb{P}(C \le 0) = \frac{1}{2} < 0.95.
   $$

   > 期望约束成立不代表高概率可行。

---

### 6.8 本章小结 `[P.108-109]`

#### 本章小结：基本概念 `[P.108]`

| 维度 | 内容 |
| :--- | :--- |
| **基本模型** | $\displaystyle \min_{x \in X} f(x) = \mathbb{E}[F(x; \xi)]$ |
| **基本思路** | 样本平均近似 与 随机近似 |
| **信息接口** | 随机零阶、一阶与二阶 oracle |
| **精度指标** | 函数值误差、梯度范数、KKT 残差 |
| **成本指标** | 迭代复杂度、样本复杂度、oracle 复杂度 |

#### 本章小结：算法设计视角 `[P.109]`

**随机性影响的不只是目标估计**：它还影响搜索方向、可行性判断、停止准则与收敛分析。

**结构决定方法**：

- 大规模数据：随机梯度、小批量与方差缩减；
- 非光滑结构：随机邻近梯度方法；
- 梯度不可得：随机零阶方法；
- 曲率可利用：随机高阶方法；
- 存在约束：增广拉格朗日方法、原始–对偶与罚函数等方法。

$$
\text{信息模型} \longrightarrow \text{算法设计} \longrightarrow \text{误差控制} \longrightarrow \text{收敛与复杂度}
$$
