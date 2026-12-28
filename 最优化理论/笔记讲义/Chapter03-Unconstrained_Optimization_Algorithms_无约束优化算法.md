# 第三章：无约束优化算法

> 原课件：[`opt_chapter3.pdf`](../课件/opt_chapter3.pdf)｜总页数：`76` 页  
> 课程：最优化理论｜主讲：王晓（https://wangxiao07.github.io/）｜2026 年秋

## 本章大纲 (Outline) `[P.1-2]`

1. 线搜索
2. 梯度类算法
3. 梯度下降法的扩展
4. 牛顿类算法

---

## 一、线搜索 `[P.2-20]`

### 1.1 引言 `[P.3-4]`

在本章，我们将从**连续可微无约束**优化问题出发，认识并学习优化算法。`[P.3]`

> **考虑连续可微无约束优化问题**
>
> $$
> \min_{x} \ f_0(x),
> $$
>
> 其中 $f_0(x) : \mathbb{R}^n \to \mathbb{R}$ 在 $\operatorname{dom} f_0 = \mathbb{R}^n$ 上**连续可微**，且 $f_0(x)$ 的**极小值 $p^*$ 和最优解 $x^*$ 存在**。

我们将求解 $f_0(x)$ 的最小值点 $x^*$ 的过程想象为“旅者下山”问题：

- 假设旅者当前处于某点 $x$ 处，$f_0(x)$ 表示此地的高度；
- 为了到达山底，旅者在当前点 $x$ 处需**思考两件事**：
  1. 下一步该向**哪个方向**走可以下山？（**搜索方向**）
  2. 沿该方向**走多远**后停下，以便选取下一个下山方向？（**迭代步长**）
- 沿上述确定方向行走，并重复以上思考，直至到达 $f(x)$ 的最小值点。

> **原课件注**：本页最后一句写作 $f(x)$，依上下文应为 $f_0(x)$。

**回顾（下降）迭代算法的基本框架** `[P.4]`：

- **步 1.** 取**初始点** $x^0 \in \mathbb{R}^n$ 及**其他有关参数**，令 $k = 0$。
- **步 2.** 验证**停机准则**。
- **步 3.** 求 $x^k$ 点处的**搜索方向** $d^k \in \mathbb{R}^n$。通常，我们**要求 $d^k$ 是下降方向**，即 $(\nabla f_0(x^k))^\top d^k < 0$。
- **步 4.** 计算**迭代步长** $\alpha_k \ge 0$，通常要求 $f_0(x^k + \alpha_k d^k) < f_0(x^k)$。
- **步 5.** 产生**下一个迭代点**：令 $x^{k+1} := x^k + \alpha_k d^k$，$k := k + 1$，转**步 2**。

上述基本框架的思想：**先确定搜索方向** $\longrightarrow$ **后搜寻迭代步长**

- 搜索方向 $d^k$ 有着不同选取方法：**梯度类方向、牛顿类方向**等。
- 迭代步长 $\alpha_k$ 的计算本质上归结为一个**一维问题**，因此其寻找过程往往称作**线搜索**（line search）。具体如下：

### 1.2 精确线搜索 `[P.5]`

为方便，考虑辅助函数

$$
\phi(\alpha) := f_0(x^k + \alpha d^k).
$$

容易观察到，**寻找合适的迭代步长使目标函数值下降**实际就是**将目标函数 $f_0(x)$ 限制在射线 $\{x^k + \alpha d^k \mid \alpha > 0\}$ 上**，以寻找 $\alpha_k$ 使 $\phi(\alpha_k) < \phi(0)$。

**线搜索的目标**：选取合适的 $\alpha_k$，使得 $\phi(\alpha)$ 尽可能小！

一个自然的想法是考虑“**最优**”策略：

$$
\alpha_k = \arg\min_{\alpha \ge 0} \ \phi(\alpha) \quad \longleftarrow \quad \begin{pmatrix} \text{含有非负约束} \\ \text{若 } f_0 \text{ 凸，则该问题为凸} \end{pmatrix}
$$

此时 $\alpha_k$ 为最优步长，该策略也被称作**精确线搜索**（exact line search）。

注意到：

- 当 $\phi(\alpha)$ 较**简单**时，可有效地计算最优步长 $\alpha_k$；
- 但实际中，$\phi(\alpha)$ 往往较复杂，导致精确线搜索的**计算代价高**。

### 1.3 * 精确线搜索：二分法（不要求掌握） `[P.6]`

> [!NOTE]
> **原课件标 `*`**：本小节在原课件标题中标有 `*`，不要求掌握，仅作完整留档与查阅参考。

假设 $\phi(\alpha)$ 在区间 $[0, \infty)$ 上是<u>下单峰函数</u>，即在 $(0, \infty)$ 内有<u>唯一极小点</u> $\alpha^*$，在 $\alpha^*$ 的<u>左侧 $\phi(\alpha)$ 严格下降</u>，在 $\alpha^*$ 的<u>右侧 $\phi(\alpha)$ 严格上升</u>。

当 $\phi(\alpha)$ **连续可微**时，可通过**二分法**求解方程 $\phi'(\alpha) = 0$，得到最优步长 $\alpha^k$：

**初始化**：令 $a = 0$，并任取 $b > 0$ 得到区间 $[a, b]$，使得 $\phi'(a)$ 和 $\phi'(b)$ **正负符号相异**；重复以下步骤：

- **步 1.** 取区间 $[a, b]$ 的**中点**，计算 $\phi'\!\left(\frac{a+b}{2}\right)$。若 $\left|\phi'\!\left(\frac{a+b}{2}\right)\right|$ 满足精度要求，则 $\alpha^* = \frac{a+b}{2}$，终止迭代；否则，转**步 2**；
- **步 2.** 考虑如下情形：
  - 若 $\phi'\!\left(\frac{a+b}{2}\right)$ 和 $\phi'(a)$ **同号**，令 $a := \frac{a+b}{2}$（左端点右移）；
  - 若 $\phi'\!\left(\frac{a+b}{2}\right)$ 和 $\phi'(b)$ **同号**，令 $b := \frac{a+b}{2}$（右端点左移）；

  得到新的区间 $[a, b]$，转**步 1**；

> **原课件注**：本页将最优步长写作上标 $\alpha^k$，按本章其余页记号习惯通常写作下标 $\alpha_k$。

### 1.4 * 精确线搜索：黄金分割法（不要求掌握） `[P.7]`

> [!NOTE]
> **原课件标 `*`**：本小节在原课件标题中标有 `*`，不要求掌握，仅作完整留档与查阅参考。

假设 $\phi(\alpha)$ 在区间 $[0, \infty)$ 上是<u>下单峰函数</u>，即在 $(0, \infty)$ 内有<u>唯一极小点</u> $\alpha^*$，在 $\alpha^*$ 的<u>左侧 $\phi(\alpha)$ 严格下降</u>，在 $\alpha^*$ 的<u>右侧 $\phi(\alpha)$ 严格上升</u>。

当 $\phi(\alpha)$ **不易求导**时，可采用**黄金分割法（或 0.618 法）**搜索最优步长 $\alpha^k$：

**初始化**：令 $a = 0$，并任取 $b > 0$ 得到区间 $[a, b]$，使得最优解包含于其中；重复以下步骤：

- **步 1.** 令 $x_2 = a + 0.618(b - a)$，$\phi_2 = \phi(x_2)$；
- **步 2.** 令 $x_1 = a + 0.382(b - a)$，$\phi_1 = \phi(x_1)$；
- **步 3.** 若 $|b - a|$ 满足精度要求，则 $\alpha^* = \frac{a+b}{2}$，终止迭代；否则，转**步 4**；
- **步 4.** 考虑如下情形：
  - 若 $\phi_1 < \phi_2$，则令 $b = x_2$，$x_2 = x_1$，$\phi_2 = \phi_1$，转**步 2**；（右端点左移）
  - 若 $\phi_1 = \phi_2$，则令 $a = x_1$，$b = x_2$，转**步 1**；
  - 若 $\phi_1 > \phi_2$，则令 $a = x_1$，$x_1 = x_2$，$\phi_1 = \phi_2$，转**步 5**；（左端点右移）
- **步 5.** 令 $x_2 = a + 0.618(b - a)$，$\phi_2 = \phi(x_2)$，转**步 3**；

> **原课件注**：本页同样将最优步长写作上标 $\alpha^k$（通常记为 $\alpha_k$）；另外 $0.618$ 与 $0.382$ 分别为 $\frac{\sqrt{5}-1}{2}$ 与 $\frac{3-\sqrt{5}}{2}$ 的近似值。

### 1.5 非精确线搜索与 Armijo 准则 `[P.8-11]`

实际中，精确线搜索一般**计算代价高**，且**每步最优往往也不一定能达到全局最优效果**，因此人们往往考虑**非精确地求解** $\min_{\alpha \ge 0} \{f_0(x^k + \alpha d^k)\}$ 来寻找**一个迭代步长 $\alpha_k$，使之<u>满足某些准则</u>即可**，这一过程称为**非精确线搜索**。`[P.8]`

下面介绍一些常用的线搜索准则。

> **Armijo 准则 (Armijo rule)**
>
> Armijo rule 是最常用的线搜索准则之一，它要求 $\alpha_k$ 满足：
>
> $$
> f_0(x^k + \alpha_k d^k) \leqslant f_0(x^k) + c_1 \alpha_k (\nabla f_0(x^k))^\top d^k,
> $$
>
> 其中 $d^k$ 是点 $x^k$ 处的**下降方向**，$c_1 \in (0, 1)$ 是一个常数（通常取值较小，如 $c_1 = 10^{-3}$）。

由于 $d^k$ 是**下降方向**，因此 $(\nabla f_0(x^k))^\top d^k < 0$。于是，**目标函数值在新的迭代点 $x^k + \alpha_k d^k$ 处减小，即 $f_0(x^k + \alpha_k d^k) < f_0(x^k)$。**

**几何解释** `[P.9]`：要求在直线 $l(\alpha) = \phi(0) + c_1 \alpha (\nabla f_0(x^k))^\top d^k$ 的**下方**寻找一个合适的迭代步长 $\alpha_k > 0$。

![Armijo 准则几何解释](assets/Chapter03/p09_armijo_rule.png)
*图：Armijo 准则的几何解释，可行步长区间为 $(0, \alpha']$ [P.09]*

> **原课件注**：原图直线标签写作 $l(\alpha) = \phi(0) + c_1 \alpha \nabla^\top f(x^k) d^k$（省略了 $f$ 的下标 $0$，且将 $(\nabla f_0(x^k))^\top$ 简写为 $\nabla^\top f(x^k)$），并在 $d^k$ 项下方标注了 $< 0$。

**思考** `[P.10]`：在第 $k$ 步，给定点 $x^k$ 和该点处的一个下降方向 $d^k$，**如何寻找满足 Armijo rule 的迭代步长？**

一个常用的寻找方法是**回退法**（back tracking）。

**Algorithm 1: Back tracking with Armijo rule**

- **输入**：初始步长 $\alpha_{\max}$，缩减比例 $\gamma \in (0, 1)$，参数 $c_1 \in (0, 1)$。
- **输出**：$\alpha_k = \alpha$。

1. 初始化 $\alpha \leftarrow \alpha_{\max}$（可选取一个较大的初始步长）；
2. **while** $f_0(x^k + \alpha d^k) > f_0(x^k) + c_1 \alpha \nabla f_0(x^k)^\top d^k$ **do**
3. $\quad$ 令 $\alpha \leftarrow \gamma \alpha$；
4. **end**

`/* 若当前步长 α 使得 f_0(x^k + α d^k) 有足够的下降，则停止；否则继续减小 α */`

**讨论** `[P.11]`：

1. **Armijo rule 的设计思路**：希望 $f_0(x)$ 在每步迭代相较于前一步都能得到“**充分下降**”（sufficient descent）；
2. 参数 $c_1$ 控制着 Armijo rule 的“**充分下降**”程度：
   - 若 $c_1$ 过大，则 Armijo rule 不易满足；
   - 反之，若 $c_1$ 过小，则 Armijo rule 较容易满足，但 $f_0(x)$ 的下降程度也随之减弱；
3. **当 $d^k$ 是下降方向时，回退法不会无限迭代**，即总存在充分小的 $\alpha$ 使得 Armijo rule 成立，说明这一线搜索准则是**良好定义的**（well-defined）。实际使用时也可以考虑给 $\alpha$ 设置一个下界，防止步长过小；
4. 值得注意的是，**当 $\alpha = 0$ 时，Armijo rule 显然也满足，但此时迭代序列中的点固定不变。** 因此 Armijo rule 需要结合其它线搜索准则或加强问题自身的性质以保证线搜索算法的收敛性！

### 1.6 Goldstein 准则 `[P.12]`

> **Goldstein 准则 (Goldstein rule)**
>
> Goldstein rule 用于克服 Armoji rule 的一些缺陷，它要求 $\alpha_k$ 满足：
>
> $$
> f_0(x^k + \alpha_k d^k) \leqslant f_0(x^k) + c \alpha_k (\nabla f_0(x^k))^\top d^k,
> $$
>
> $$
> f_0(x^k + \alpha_k d^k) \geqslant f_0(x^k) + (1 - c) \alpha_k (\nabla f_0(x^k))^\top d^k,
> $$
>
> 其中 $d^k$ 是点 $x^k$ 处的下降方向，$c \in \left(0, \frac{1}{2}\right)$。

**几何解释**：要求在直线 $l_1(\alpha) = \phi(0) + c \alpha (\nabla f_0(x^k))^\top d^k$ 和 $l_2(\alpha) = \phi(0) + (1 - c) \alpha (\nabla f_0(x^k))^\top d^k$ **之间**寻找合适的迭代步长。

![Goldstein 准则几何解释](assets/Chapter03/p12_goldstein_rule.png)
*图：Goldstein 准则的几何解释，区间 $[\alpha'', \alpha']$ 之间的点均满足该准则 [P.12]*

区间 $[\alpha'', \alpha']$ 之间的点均满足 Goldstein rule。该准则可以避免了过小的 $\alpha$。

> **原课件注**：本页第一句将 Armijo 拼写为 `Armoji`；图中 $l_1(\alpha)$、$l_2(\alpha)$ 标签写作 $\nabla^\top f(x^k) d^k$（省略了 $f$ 的下标 $0$）；右下方“可以避免了过小的 $\alpha$”多一“了”字。

### 1.7 Wolfe 准则 `[P.13]`

> **Wolfe 准则 (Wolfe rule)**
>
> **Goldstein rule 可能避开函数 $\phi(\alpha)$ 的最优点**，为此引入 Wolfe rule，它要求 $\alpha_k$ 满足：
>
> $$
> f_0(x^k + \alpha_k d^k) \leqslant f_0(x^k) + c_1 \alpha_k (\nabla f_0(x^k))^\top d^k,
> $$
>
> $$
> (\nabla f(x^k + \alpha_k d^k))^\top d^k \geqslant c_2 (\nabla f_0(x^k))^\top d^k,
> $$
>
> 其中 $d^k$ 是点 $x^k$ 处的下降方向，$c_1, c_2 \in (0, 1)$，且 $c_1 < c_2$。

**几何解释**：$(\nabla f(x^k + \alpha d^k))^\top d^k$ 是 $\phi(\alpha)$ 的导数，因此 Wolfe rule 实际要求 $\phi(\alpha)$ 在点 $\alpha_k$ 处的**切线斜率**不能小于 $\phi'(0)$ 的 $c_2$ 倍。

![Wolfe 准则几何解释](assets/Chapter03/p13_wolfe_rule.png)
*图：Wolfe 准则的几何解释，可行步长区间为 $[\alpha'', \alpha']$ [P.13]*

> **原课件注**：第二个不等式左端 $\nabla f(x^k + \alpha_k d^k)$、几何解释中的 $\nabla f(x^k + \alpha d^k)$ 以及图中直线/斜率标签均省略了 $f$ 的下标 $0$，按定义应为 $f_0$。

### 1.8 Grippo 准则 `[P.14]`

以上所介绍的均为<u>单调</u>线搜索准则，即要求目标函数在每一步都有充分下降。实际中，人们也会采用<u>非单调</u>线搜索准则，以达到更好的计算效果。

> **Grippo 准则**
>
> 设 $d^k$ 是点 $x^k$ 处的下降方向。以下线搜索准则要求 $\alpha_k$ 满足：
>
> $$
> f_0(x^k + \alpha_k d^k) \leqslant \max_{0 \leqslant j \leqslant \min\{k, M\}} f_0(x^{k-j}) + c_1 \alpha_k (\nabla f_0(x^k))^\top d^k,
> $$
>
> 其中 $M > 0$ 为给定的正整数，$c_1 \in (0, 1)$ 为给定的常数。

相比于 Armijo rule：

$$
f_0(x^k + \alpha_k d^k) \leqslant f_0(x^k) + c_1 \alpha_k \nabla f_0(x^k)^\top d^k,
$$

Grippo rule 只需 $f_0(x^k + \alpha_k d^k)$ 相比前面至多 $M$ 步的最大迭代函数值有下降即可。显然，该准则比 Armijo rule 更宽泛，**不要求 $f_0(x^k)$ 的单调性**。

### 1.9 基于线搜索的算法收敛性 `[P.15-20]`

下面，我们给出基于线搜索的算法框架的一般收敛性结果，虽然结论较弱，但可以帮助我们理解线搜索类算法收敛的一些要求。`[P.15]`

> **定理 1 (Zoutendijk 定理)**
>
> 考虑利用迭代格式 $x^{k+1} = x^k + \alpha_k d^k$ 求解连续可微无约束优化问题
>
> $$
> \min_{x} \ f_0(x),
> $$
>
> 其中 $d^k$ 是下降方向，$\alpha_k$ 是满足 Wolfe rule 的步长。假设**目标函数 $f_0$ 有下界**，且 **$f_0$ 是梯度 $L$-利普希茨连续**（$L$-Lipschitz continuous）的，即 $\exists L > 0$ 使得
>
> $$
> \|\nabla f_0(x) - \nabla f_0(y)\| \leqslant L \|x - y\|, \quad \forall x, y \in \mathbb{R}^n.
> $$
>
> 那么，我们有：
>
> $$
> \sum_{k=0}^{\infty} \cos^2 \theta_k \|\nabla f_0(x^k)\|^2 < +\infty,
> $$
>
> 其中 $\cos \theta_k$ 为**负梯度 $-\nabla f_0(x^k)$** 和**下降方向 $d^k$** 夹角的余弦，即
>
> $$
> \cos \theta_k = \frac{-\nabla f_0(x^k)^\top d^k}{\|\nabla f_0(x^k)\| \, \|d^k\|}.
> $$

**证明** `[P.16-18]`：回顾 Wolfe rule：

$$
f_0(x^k + \alpha_k d^k) \leqslant f_0(x^k) + c_1 \alpha_k \nabla f_0(x^k)^\top d^k, \tag{1}
$$

$$
\nabla f_0(x^k + \alpha_k d^k)^\top d^k \geqslant c_2 \nabla f_0(x^k)^\top d^k. \tag{2}
$$

1. 根据迭代格式可知 $\nabla f_0(x^k + \alpha_k d^k)^\top d^k = \nabla f_0(x^{k+1})^\top d^k$。根据式 (2)，在不等式两侧同时减去 $\nabla f_0(x^k)^\top d^k$，可得

   $$
   \left(\nabla f_0(x^{k+1}) - \nabla f_0(x^k)\right)^\top d^k \geqslant (c_2 - 1) \nabla f_0(x^k)^\top d^k.
   $$

2. 根据**柯西不等式**、$f_0$ 的**梯度 $L$-利普希茨连续性**和迭代格式，可得

   $$
   \begin{aligned}
   \left(\nabla f_0(x^{k+1}) - \nabla f_0(x^k)\right)^\top d^k &\leqslant \|\nabla f_0(x^{k+1}) - \nabla f_0(x^k)\| \, \|d^k\| \\
   &\leqslant L \|x^{k+1} - x^k\| \, \|d^k\| = \alpha_k L \|d^k\|^2.
   \end{aligned}
   $$

结合上述两式，可得到步长 $\alpha_k$ 的一个**下界**：

$$
\alpha_k \geqslant \frac{c_2 - 1}{L} \frac{\nabla f_0(x^k)^\top d^k}{\|d^k\|^2}.
$$

3. 由于 **$d^k$ 是下降方向**，即 $\nabla f_0(x^k)^\top d^k < 0$，于是将上式代入式 (1)，可得 `[P.17]`

   $$
   f_0(x^{k+1}) \leqslant f_0(x^k) + c_1 \frac{c_2 - 1}{L} \frac{(\nabla f_0(x^k)^\top d^k)^2}{\|d^k\|^2}.
   $$

根据夹角 $\theta_k$ 的定义，上述不等式可等价表述为：

$$
\begin{aligned}
f_0(x^{k+1}) &\leqslant f_0(x^k) + c_1 \frac{c_2 - 1}{L} \frac{(\nabla f_0(x^k)^\top d^k)^2}{\|d^k\|^2} \\
&= f_0(x^k) + c_1 \frac{c_2 - 1}{L} \frac{(\nabla f_0(x^k)^\top d^k)^2 \|\nabla f_0(x^k)\|^2}{\|\nabla f_0(x^k)\|^2 \|d^k\|^2} \\
&= f_0(x^k) + c_1 \frac{c_2 - 1}{L} \cos^2 \theta_k \|\nabla f_0(x^k)\|^2 \\
&= f_0(x^k) - c_1 \frac{1 - c_2}{L} \cos^2 \theta_k \|\nabla f_0(x^k)\|^2.
\end{aligned}
$$

将上述不等式关于 $k$ 求和，可得 `[P.18]`

$$
f_0(x^{k+1}) \leqslant f_0(x^0) - c_1 \frac{1 - c_2}{L} \sum_{j=0}^{k} \cos^2 \theta_j \|\nabla f_0(x^j)\|^2.
$$

又因为函数 **$f_0$ 是下有界的**，且由 $0 < c_1 < c_2 < 1$ 可知 $c_1(1 - c_2) > 0$，因此当 $k \to \infty$ 时，

$$
\sum_{j=0}^{\infty} \cos^2 \theta_j \|\nabla f_0(x^j)\|^2 < +\infty.
$$

**证毕！**

Zoutendijk 定理表明：采用合适的线搜索准则，配合下降方向 $d^k$ 的选取方式，我们可以得到最基本的收敛性结果。`[P.19]`

> **推论 1（基于线搜索的算法收敛性）**
>
> 记 $\theta_k$ 为每一步**负梯度 $-\nabla f_0(x^k)$** 与**下降方向 $d^k$** 的夹角，并假设
>
> 1. **定理 1** 中的条件成立；
> 2. 存在常数 $\gamma > 0$，使得对任意的 $k$ 有
>
> $$
> \theta_k < \frac{\pi}{2} - \gamma.
> $$
>
> 于是，我们有
>
> $$
> \lim_{k \to \infty} \nabla f_0(x^k) = 0.
> $$

**证明** `[P.20]`：（反证）假设结论不成立，即存在子列 $\{k_l\}$ 和正常数 $\delta > 0$，使得

$$
\|\nabla f_0(x^{k_l})\| \geqslant \delta, \quad l = 1, 2, \cdots.
$$

根据 $\theta_k$ 的假设可知，对任意的 $k$，

$$
\cos \theta_k > \sin \gamma > 0.
$$

于是，我们有

$$
\sum_{k=0}^{\infty} \cos^2 \theta_k \|\nabla f_0(x^k)\|^2 \geqslant \sum_{l=1}^{\infty} \underbrace{\cos^2 \theta_{k_l}}_{> \sin^2 \gamma} \underbrace{\|\nabla f_0(x^{k_l})\|^2}_{\geqslant \delta^2} \to +\infty.
$$

显然，这和 Zoutendijk 定理矛盾，因此必有

$$
\lim_{k \to \infty} \nabla f_0(x^k) = 0.
$$

证毕。

> **原课件注**：本页公式中 $\|\nabla f_0(x^{k_l})\|^2$ 下方的下括号标注写作 `≥ δ`，按前文 $\|\nabla f_0(x^{k_l})\| \geqslant \delta$ 平方后应为 `≥ δ^2`（不影响发散结论）。

---

## 二、梯度类算法 `[P.21-38]`

### 2.1 梯度类算法与梯度下降法 `[P.21-22]`

考虑连续可微无约束优化问题：

$$
\min_x \; f_0(x),
$$

其中 $f_0(x) : \mathbb{R}^n \to \mathbb{R}$ 在 $\operatorname{dom} f_0 = \mathbb{R}^n$ 上连续可微，且 $f_0(x)$ 的极小值 $p^*$ 和最优解 $x^*$ 存在。

- **求解方法**：$x^{k+1} = x^k + \alpha_k d^k$，配合下降方向 $d^k$ 和迭代步长 $\alpha_k$ 的选取。
- **梯度类算法**：仅仅使用函数的“梯度”（一阶）信息选取下降方向 $d^k$。

**梯度下降法**：在 $x^k$ 处选择**负梯度** $-\nabla f_0(x^k)$ 作为下降方向 $d^k$：

- $d^k = -\nabla f_0(x^k)$；
- $x^{k+1} = x^k + \alpha_k d^k$；
- 步长 $\alpha_k$ 的选取有多种策略：（非）精确线搜索、**固定步长** $\alpha$、递减步长（如 $\alpha_k = \frac{1}{k+1}, \frac{1}{\sqrt{k+1}}$）、自适应步长等……

### 2.2 梯度下降法的理论分析框架 `[P.23]`

梯度下降法以及大多数优化算法的**理论分析**主要关注如下几点：

- 能否收敛？ $\longrightarrow$ **稳**
- 收敛到哪？ $\longrightarrow$ **准**
- 收敛速度如何？ $\longrightarrow$ **快**

接下来介绍当 $f_0$ 是**梯度利普希茨连续**的**凸函数**（以及进一步为**强凸函数**）时，**固定步长的梯度下降法**的收敛性质。

### 2.3 梯度利普希茨连续 `[P.24]`

> **假设 1（梯度利普希茨连续，Lipschitz continuous gradient）**
>
> 存在常数 $L > 0$，使得
>
> $$
> \|\nabla f_0(x) - \nabla f_0(y)\| \le L\|x - y\|, \quad \forall x, y \in \mathbb{R}^n.
> $$
>
> 其中 $L$ 称为利普希茨常数。以后简记为，$\nabla f_0$ 是 **$L$-利普希茨连续的**。

**例**：$f_0(x) = \mathbf{1}^\top x$，$f_0(x) = \frac{1}{2}\|x\|^2$。

**等价定义**：

1. 若 $f_0$ 二阶连续可微，则 $\nabla^2 f_0(x) \preceq LI, \; \forall x \in \mathbb{R}^n$；
2. $\langle \nabla f_0(x) - \nabla f_0(y), x - y\rangle \le L\|x - y\|^2, \quad \forall x, y \in \mathbb{R}^n$；
3. $f_0(y) \le f_0(x) + \langle \nabla f_0(x), y - x\rangle + \frac{L}{2}\|x - y\|^2, \quad \forall x, y \in \mathbb{R}^n$；
4. $\frac{L}{2}\|x\|^2 - f_0(x)$ 是凸函数。

若 $f_0$ 凸，则上述命题也等价于（余强制性 / co-coercivity）：

$$
\langle \nabla f_0(x) - \nabla f_0(y), x - y\rangle \ge \frac{1}{L}\|\nabla f_0(x) - \nabla f_0(y)\|^2, \quad \forall x, y \in \mathbb{R}^n.
$$

> **原课件注**：等价定义 1–4 实际刻画的是单侧曲率上界（$\frac{L}{2}\|x\|^2 - f_0(x)$ 为凸函数）；对于一般非凸函数，完整定义 $\|\nabla f_0(x) - \nabla f_0(y)\| \le L\|x - y\|$ 需同时满足上下界（即 $-LI \preceq \nabla^2 f_0(x) \preceq LI$）。当 $f_0$ 为凸函数时，下界 $\nabla^2 f_0(x) \succeq 0$ 自动成立，故上述 1–4 与 $L$-利普希茨连续完全等价。

### 2.4 凸函数上固定步长梯度下降法的收敛性 `[P.25-30]`

> **定理 2（固定步长的梯度下降法的收敛性）** `[P.25]`
>
> 设 $f_0$ 是定义在 $\mathbb{R}^n$ 上的**连续可微凸函数**，$x^* \in \arg\min\limits_{x \in \mathbb{R}^n} f_0(x)$ 存在，且 $\nabla f_0$ 是 **$L$-利普希茨连续的**，取**常数**迭代步长 $\alpha_k \equiv \alpha$ 满足 $0 < \alpha < \frac{2}{L}$。于是，**梯度下降法**产生的点列 $\{x^k\}$ 的函数值序列 $\{f_0(x^k)\}$ **收敛到最优值** $f_0(x^*)$，且
>
> $$
> f_0(x^k) - f_0(x^*) \le \frac{2\bigl(f_0(x^0) - f_0(x^*)\bigr)\|x^0 - x^*\|^2}{2\|x^0 - x^*\|^2 + k\alpha(2 - L\alpha)\bigl(f_0(x^0) - f_0(x^*)\bigr)}, \quad \forall x^*.
> $$

> **原课件注**：p.25 定理正文中写作“收敛到最优值 $f(x^*)$”，漏写了下标 $0$，应为 $f_0(x^*)$。

可以观察到：

- 当 $k \to \infty$ 时，$f_0(x^k)$ 收敛到最优值 $f_0(x^*)$，且**收敛速率为 $\mathcal{O}\left(\frac{1}{k}\right)$**；
- 在此结论中，“最优”固定步长为 $\alpha = \frac{1}{L} \longrightarrow$ 极大化分母中的 $\alpha(2 - L\alpha)$；
- 收敛速率 $\mathcal{O}\left(\frac{1}{k}\right)$ 称为**次线性收敛速率**。

**证明**：

- **Step 1. 点列的单调性（与任意最优解的距离在不断缩小）** `[P.26]`

  事实上，

  $$
  \begin{aligned}
  \|x^{k+1} - x^*\|^2
  &= \|x^k - \alpha \nabla f_0(x^k) - x^*\|^2 \\
  &= \|x^k - x^*\|^2 - 2\alpha\langle x^k - x^*, \nabla f_0(x^k)\rangle + \alpha^2\|\nabla f_0(x^k)\|^2 \\
  &= \|x^k - x^*\|^2 - 2\alpha\langle x^k - x^*, \nabla f_0(x^k) - \nabla f_0(x^*)\rangle + \alpha^2\|\nabla f_0(x^k)\|^2,
  \end{aligned}
  $$

  最后等式由最优性条件 $\nabla f_0(x^*) = 0$ 得到。由 $f_0$ 凸且 $\nabla f_0$ 是 $L$-利普希茨连续的，故

  $$
  \langle x^k - x^*, \nabla f_0(x^k) - \nabla f_0(x^*)\rangle \ge \frac{1}{L}\|\nabla f_0(x^k) - \nabla f_0(x^*)\|^2 = \frac{1}{L}\|\nabla f_0(x^k)\|^2.
  $$

  回代后，结合 $\alpha \in \left(0, \frac{2}{L}\right)$，可得：

  $$
  \begin{aligned}
  \|x^{k+1} - x^*\|^2
  &\le \|x^k - x^*\|^2 - \frac{2\alpha}{L}\|\nabla f_0(x^k)\|^2 + \alpha^2\|\nabla f_0(x^k)\|^2 \\
  &\le \|x^k - x^*\|^2 + \alpha\left(\alpha - \frac{2}{L}\right)\|\nabla f_0(x^k)\|^2 \le \|x^k - x^*\|^2.
  \end{aligned}
  $$

  故对 $\forall x^*$ 均有 $\|x^{k+1} - x^*\|^2 \le \|x^k - x^*\|^2$，进而 $\|x^k - x^*\|^2 \le \|x^0 - x^*\|^2$ 对任意的 $k$ 成立。

  > **原课件注**：上述第二行中第二个“$\le$”实质为等号“$=$”；另原课件 p.26 左下角正文“对任意的 $k$ 成立。”与页脚“梯度类算法”存在轻微排版重叠。

- **Step 2. 目标函数值 $\{f_0(x^k)\}_{k=0}^{\infty}$ 的单调性** `[P.27]`

  $$
  \begin{aligned}
  f_0(x^{k+1}) &= f_0(x^k - \alpha \nabla f_0(x^k)) \\
  &\le \underbrace{f_0(x^k) + \langle \nabla f_0(x^k), -\alpha \nabla f_0(x^k)\rangle + \frac{L}{2}\alpha^2\|\nabla f_0(x^k)\|^2}_{\text{根据 } \nabla f_0 \text{ 的 } L\text{-利普希茨连续性}} \\
  &= f_0(x^k) - \alpha\|\nabla f_0(x^k)\|^2 + \frac{L}{2}\alpha^2\|\nabla f_0(x^k)\|^2 \\
  &= f_0(x^k) - \underbrace{\alpha\left(1 - \frac{L\alpha}{2}\right)}_{> 0,\; \text{因为 } \alpha \in (0, \frac{2}{L})} \|\nabla f_0(x^k)\|^2 \\
  &\le f_0(x^k).
  \end{aligned}
  $$

  故对 $\forall k$ 均有 $f_0(x^{k+1}) \le f_0(x^k)$。

- **Step 3. 目标函数值的充分下降** `[P.28]`

  事实上，在 Step 2 中，已得

  $$
  f_0(x^{k+1}) \le f_0(x^k) - w\|\nabla f_0(x^k)\|^2, \quad \text{其中 } w := \alpha\left(1 - \frac{L\alpha}{2}\right).
  $$

  将上式两侧同时减去 $f_0(x^*)$：

  $$
  f_0(x^{k+1}) - f_0(x^*) \le f_0(x^k) - f_0(x^*) - w\|\nabla f_0(x^k)\|^2. \tag{$\star$}
  $$

  进一步，根据 $f_0$ 的**凸性**，对 $\forall k$ 有：$f_0(x^*) \ge f_0(x^k) + \langle \nabla f_0(x^k), x^* - x^k\rangle$，

  $$
  \begin{aligned}
  \implies \quad f_0(x^k) - f_0(x^*)
  &\le \underbrace{\langle \nabla f_0(x^k), x^k - x^*\rangle \le \|\nabla f_0(x^k)\|\|x^k - x^*\|}_{\text{根据柯西-施瓦茨不等式}} \\
  &\le \|\nabla f_0(x^k)\|\|x^0 - x^*\| \quad \text{（根据点列的单调性）} \\
  \implies \quad \|\nabla f_0(x^k)\|
  &\ge \frac{f_0(x^k) - f_0(x^*)}{\|x^0 - x^*\|} \ge 0.
  \end{aligned}
  $$

- **递推整理与求和** `[P.29-30]`

  将上式代入式 $(\star)$ 可得：

  $$
  \underbrace{f_0(x^{k+1}) - f_0(x^*)}_{\triangleq \Delta_{k+1}} \le \underbrace{f_0(x^k) - f_0(x^*)}_{\triangleq \Delta_k} - \frac{w}{\|x^0 - x^*\|^2} \underbrace{\bigl(f_0(x^k) - f_0(x^*)\bigr)^2}_{\triangleq \Delta_k^2}.
  $$

  于是，

  $$
  \begin{aligned}
  \implies \quad \Delta_{k+1} &\le \Delta_k - \frac{w}{\|x^0 - x^*\|^2}\Delta_k^2 \\
  \implies \quad \frac{1}{\Delta_k} &\le \frac{1}{\Delta_{k+1}} - \frac{w}{\|x^0 - x^*\|^2}\frac{\Delta_k}{\Delta_{k+1}} \quad \text{（两侧同时除以 } \Delta_k \Delta_{k+1}\text{）} \\
  \implies \quad \frac{1}{\Delta_{k+1}} &\ge \frac{1}{\Delta_k} + \frac{w}{\|x^0 - x^*\|^2}\frac{\Delta_k}{\Delta_{k+1}} \ge \frac{1}{\Delta_k} + \frac{w}{\|x^0 - x^*\|^2} \quad \left(\text{根据 } \frac{\Delta_k}{\Delta_{k+1}} \ge 1\right).
  \end{aligned}
  $$

  > **原课件注**：同除 $\Delta_k \Delta_{k+1}$ 隐含假设 $\Delta_{k+1} > 0$（同时由 Step 2 知 $\Delta_k \ge \Delta_{k+1} > 0$）。若某步已出现 $\Delta_{k+1} = 0$，则后续函数值恒等于 $f_0(x^*)$，定理不等式显然平凡成立。

  对不等式 $\frac{1}{\Delta_{k+1}} \ge \frac{1}{\Delta_k} + \frac{w}{\|x^0 - x^*\|^2}$ 关于 $k$ 求和，可得：

  $$
  \frac{1}{\Delta_k} \ge \frac{1}{\Delta_0} + \frac{kw}{\|x^0 - x^*\|^2}.
  $$

  重新整理不等式，可得：

  $$
  \frac{1}{\Delta_k} \ge \frac{1}{\Delta_0} + \frac{kw}{\|x^0 - x^*\|^2} \iff \Delta_k \le \underbrace{\frac{\Delta_0 \|x^0 - x^*\|^2}{\|x^0 - x^*\|^2 + kw\Delta_0}}_{\text{注意 } w = \alpha\left(1 - \frac{L\alpha}{2}\right)}
  $$

  $$
  \implies \quad f_0(x^k) - f_0(x^*) \le \frac{2\bigl(f_0(x^0) - f_0(x^*)\bigr)\|x^0 - x^*\|^2}{2\|x^0 - x^*\|^2 + k\alpha(2 - L\alpha)\bigl(f_0(x^0) - f_0(x^*)\bigr)}.
  $$

  **证毕！**

### 2.5 强凸性 `[P.31]`

为得到更强收敛性结果，需要对 $f_0$ 作进一步假设。

> **假设 2（强凸性，strongly convexity）**
>
> 存在常数 $\mu > 0$，使得
>
> $$
> f_0(y) \ge f_0(x) + \langle \nabla f_0(x), y - x\rangle + \frac{\mu}{2}\|x - y\|^2, \quad \forall x, y \in \mathbb{R}^n,
> $$
>
> 其中 $\mu$ 称为强凸系数。简记为，$f_0$ 是 **$\mu$-强凸的**。

> **原课件注**：原课件英文括注写作 `strongly convexity`，标准名词写法为 `strong convexity`。

**例**：$f_0(x) = \frac{1}{2}\|x\|^2$。

**等价定义**：

1. 若 $f_0$ 二阶连续可微，则 $\nabla^2 f_0(x) \succeq \mu I, \; \forall x \in \mathbb{R}^n$；
2. $\langle \nabla f_0(x) - \nabla f_0(y), x - y\rangle \ge \mu\|x - y\|^2$；
3. $f_0(y) \ge f_0(x) + \langle \nabla f_0(x), y - x\rangle + \frac{\mu}{2}\|x - y\|^2$；
4. $f_0(x) - \frac{\mu}{2}\|x\|^2$ 是凸函数。

**重要性质**：强凸 $\implies$ 严格凸 $\implies$ $f_0$ 的最优解 $x^*$ 是**唯一的**。

### 2.6 强凸函数上固定步长梯度下降法的线性收敛性 `[P.32-35]`

> **定理 3（固定步长的梯度下降法的收敛性）** `[P.32]`
>
> 设 $f_0$ 是定义在 $\mathbb{R}^n$ 上的**连续可微 $\mu$-强凸函数**，$x^* = \arg\min\limits_{x \in \mathbb{R}^n} f_0(x)$ 存在，且 $\nabla f_0$ 是 **$L$-利普希茨连续的**，取**常数**迭代步长 $\alpha_k \equiv \alpha$ 满足 $0 < \alpha < \frac{2}{\mu + L}$。于是，**梯度下降法**产生的点列 $\{x^k\}$ **收敛到最优解** $x^*$，且
>
> $$
> \|x^{k+1} - x^*\|^2 \le \left(1 - \frac{2\alpha\mu L}{\mu + L}\right)\|x^k - x^*\|^2 \le \left(1 - \frac{2\alpha\mu L}{\mu + L}\right)^{k+1}\|x^0 - x^*\|^2.
> $$

- 易知 $\frac{2\alpha\mu L}{\mu + L} \in (0, 1)$，故 $1 - \frac{2\alpha\mu L}{\mu + L} \in (0, 1)$；
- 当 $k \to \infty$ 时，$x^k$ 收敛到最优解 $x^*$，且收敛速率为 $\mathcal{O}\left(\left(1 - \frac{2\alpha\mu L}{\mu + L}\right)^k\right)$；
- 记收敛因子 $c := 1 - \frac{2\alpha\mu L}{\mu + L}$，收敛速率 $\mathcal{O}(c^k)$ 称为**线性收敛速率**。

> **原课件注**：此处 $\mathcal{O}(c^k)$ 描述的是距离平方 $\|x^k - x^*\|^2$ 的衰减速率（对应距离 $\|x^k - x^*\|$ 为 $\mathcal{O}\bigl((\sqrt{c})^k\bigr)$）。另由均值不等式 $\frac{4\mu L}{(\mu+L)^2} \le 1$ 与 $\alpha < \frac{2}{\mu+L}$ 严格不等，可得 $\frac{2\alpha\mu L}{\mu+L} < 1$ 恒成立。

**证明**：

- **Step 1. 点列的单调性（误差展开）** `[P.33]`

  $$
  \|x^{k+1} - x^*\|^2 = \|x^k - x^*\|^2 - 2\alpha\langle x^k - x^*, \nabla f_0(x^k) - \nabla f_0(x^*)\rangle + \alpha^2\|\nabla f_0(x^k)\|^2.
  $$

- **Step 2. 在强凸假设下，可得 $2\alpha\langle x^k - x^*, \nabla f_0(x^k) - \nabla f_0(x^*)\rangle$ 更紧的下界** `[P.33-34]`

  事实上，根据 $f_0$ 的 $\mu$-强凸性和 $\nabla f_0$ 的 $L$-利普希茨连续性，有：

  - $g(x) = f_0(x) - \frac{\mu}{2}\|x\|^2$ 为凸函数（由 $f_0$ 的 $\mu$-强凸性）；
  - $\frac{L - \mu}{2}\|x\|^2 - g(x) = \frac{L}{2}\|x\|^2 - f_0(x)$ 为凸函数（由 $\nabla f_0$ 的 $L$-利普希茨连续性）。

  因此，$\nabla g(x)$ 是 $(L - \mu)$-利普希茨连续的，故对 $\forall x, y$ 有：

  $$
  \langle \nabla g(x) - \nabla g(y), x - y\rangle \ge \frac{1}{L - \mu}\|\nabla g(x) - \nabla g(y)\|^2.
  $$

  > **原课件注**：上述除数 $L - \mu$ 隐含 $L > \mu$；若 $L = \mu$，则 $g(x)$ 为仿射函数，即 $\nabla f_0(x) - \nabla f_0(y) = \mu(x - y)$，代入下页最终不等式两端相等，结论同样成立。

  将 $g(x) = f_0(x) - \frac{\mu}{2}\|x\|^2$ 代入上述不等式，有：

  $$
  \langle \nabla f_0(x) - \nabla f_0(y) - \mu(x - y), x - y\rangle \ge \frac{1}{L - \mu}\|\nabla f_0(x) - \nabla f_0(y) - \mu(x - y)\|^2. \tag{$\star$}
  $$

  将不等式 $(\star)$ 左侧展开：

  $$
  \langle \nabla f_0(x) - \nabla f_0(y), x - y\rangle - \mu\|x - y\|^2.
  $$

  将不等式 $(\star)$ 右侧展开：

  $$
  \frac{1}{L - \mu}\Bigl(\|\nabla f_0(x) - \nabla f_0(y)\|^2 + \mu^2\|x - y\|^2 - 2\mu\langle \nabla f_0(x) - \nabla f_0(y), x - y\rangle\Bigr).
  $$

  然后，整理不等式可得：

  $$
  \langle \nabla f_0(x) - \nabla f_0(y), x - y\rangle \ge \frac{\mu L}{\mu + L}\|x - y\|^2 + \frac{1}{\mu + L}\|\nabla f_0(x) - \nabla f_0(y)\|^2.
  $$

- **Step 3. 回代得到线性收敛** `[P.35]`

  由 $x, y$ 的任意性，用 $x^k$ 替换 $x$，用 $x^*$ 替换 $y$，可得：

  $$
  \langle x^k - x^*, \nabla f_0(x^k) - \nabla f_0(x^*)\rangle \ge \frac{\mu L}{\mu + L}\|x^k - x^*\|^2 + \frac{1}{\mu + L}\|\nabla f_0(x^k) - \nabla f_0(x^*)\|^2.
  $$

  于是，结合 Step 1 和 $\nabla f_0(x^*) = 0$，有：

  $$
  \begin{aligned}
  \|x^{k+1} - x^*\|^2
  &= \|x^k - x^*\|^2 - 2\alpha\langle x^k - x^*, \nabla f_0(x^k) - \nabla f_0(x^*)\rangle + \alpha^2\|\nabla f_0(x^k)\|^2 \\
  &\le \|x^k - x^*\|^2 - \frac{2\alpha\mu L}{\mu + L}\|x^k - x^*\|^2 - \frac{2\alpha}{\mu + L}\|\nabla f_0(x^k)\|^2 + \alpha^2\|\nabla f_0(x^k)\|^2 \\
  &= \left(1 - \frac{2\alpha\mu L}{\mu + L}\right)\|x^k - x^*\|^2 + \left(\alpha^2 - \frac{2\alpha}{\mu + L}\right)\|\nabla f_0(x^k)\|^2 \\
  &\le \left(1 - \frac{2\alpha\mu L}{\mu + L}\right)\|x^k - x^*\|^2. \quad \left(\text{根据 } \alpha^2 - \frac{2\alpha}{\mu + L} < 0\right)
  \end{aligned}
  $$

  由此可得想要的结论。**证毕！**

### 2.7 对步长与条件数的思考 `[P.36-37]`

最优步长 $\alpha$ 应使收敛因子 $c := 1 - \frac{2\alpha\mu L}{\mu + L}$ 尽可能小，故 $\alpha$ 应尽可能大。由于 $\alpha \in \left(0, \frac{2}{\mu + L}\right)$，易知 $\left(\frac{L - \mu}{L + \mu}\right)^2$ 是 $c$ 的**下确界**，故 $\frac{L - \mu}{L + \mu}$ 的大小决定 $c$ 可能达到多小。

注意到 $\frac{L - \mu}{L + \mu} = \frac{\frac{L}{\mu} - 1}{\frac{L}{\mu} + 1}$，记 $\kappa := \frac{L}{\mu} \ge 1$，其大小可由 $\nabla^2 f_0(x)$ 的**条件数**[^cond]反映！易分析，$\kappa$ 越小时，$\frac{L - \mu}{L + \mu}$ 越小。

- 若 $\kappa = 1$，可选择合适的方向与步长实现 **1 步收敛**！例如，$f_0(x) = \frac{1}{2}x^2$，$L = \mu = 1$，选择下降方向 $d^k = -f_0'(x^k) = -x^k$ 和迭代步长 $\alpha = 1$，可知从任意初始点 $x^0 \ne 0$ 出发，有 $x^1 = x^0 + d^0 = 0$。
- 若 $\kappa \gg 1$，则收敛速度慢！

[^cond]: 对称正定矩阵 $A$ 的条件数是最大特征值与最小特征值的比值 $\left|\frac{\lambda_{\max}(A)}{\lambda_{\min}(A)}\right|$。

![条件数 κ 对梯度下降法的影响](assets/Chapter03/p37_condition_number_gd.png)
*图：条件数 $\kappa$ 对梯度下降法的影响（左：$\kappa = 5$，出现明显“锯齿”振荡；右：$\kappa = 1.5$，迅速收敛），其中步长固定为 $\alpha = 0.99 \times \frac{2}{\mu + L}$ [P.37]*

### 2.8 梯度下降法的另一种设计思路：二次近似（Quadratic Majorization） `[P.38]`

**梯度下降法的另一种设计思路**：**近似**。

对连续可微的凸函数 $f_0$ 在 $x^k$ 附近作**二阶近似**：

$$
f_0(x) \approx f_0(x^k) + \langle \nabla f_0(x^k), x - x^k\rangle + \frac{1}{2\alpha}\|x - x^k\|^2. \tag{$\triangle$}
$$

通过求解一系列**二阶近似**函数 $(\triangle)$ 达到求解原问题的目的，迭代格式如下：

$$
\begin{aligned}
x^{k+1} &= \arg\min_x \left\{ f_0(x^k) + \langle \nabla f_0(x^k), x - x^k\rangle + \frac{1}{2\alpha}\|x - x^k\|^2 \right\} \\
&= x^k - \alpha \nabla f_0(x^k) \quad \Longleftarrow \quad \text{梯度下降法的迭代格式！}
\end{aligned}
$$

- **注意**：**二阶近似**的好坏影响着收敛的速度，进而依赖于 $\alpha$ 的选取！
- **思考**：若 $f_0(x)$ **不**连续可微，该如何选择搜索方向？$\star$ 采用**负次梯度**方向！

> **原课件注**：此处用各向同性的二次项 $\frac{1}{2\alpha}\|x - x^k\|^2$ 替代真实二阶项 $\frac{1}{2}(x - x^k)^\top \nabla^2 f_0(x^k)(x - x^k)$；结合 p.24 的 $L$-光滑等价定义 3 可知，当 $0 < \alpha \le \frac{1}{L}$ 时，$(\triangle)$ 实际上是 $f_0(x)$ 的一个全局二次上界（quadratic majorizer）。

---

## 三、梯度下降法的扩展 `[P.39-70]`

### 3.1 次梯度和次微分 `[P.40-44]`

类比连续可微凸函数的一阶条件，可以为不连续可微的凸函数引入**次梯度**和**次微分**的概念。 `[P.40]`

> **定义 1（次梯度 (subgradient) 和次微分 (subdifferential)）** `[P.40]`
>
> 设 $f : \mathbb{R}^n \to (-\infty, +\infty]$ 为**凸函数**，以及 $x \in \operatorname{dom} f$。若向量 $g \in \mathbb{R}^n$ 满足
>
> $$
> f(y) \geqslant f(x) + \langle g, y - x \rangle, \quad \forall y \in \operatorname{dom} f,
> $$
>
> 则称 $g$ 为函数 $f$ 在点 $x$ 处的一个**次梯度**。进一步地，称集合
>
> $$
> \partial f(x) = \left\{ g \in \mathbb{R}^n \;\middle|\; f(y) \geqslant f(x) + \langle g, y - x \rangle, \; \forall y \in \operatorname{dom} f \right\}
> $$
>
> 为 $f$ 在点 $x$ 处的**次微分**。

次梯度和次微分有如下性质 `[P.40]`：

- 若 $f$ 在点 $x$ 处可微，则 $\partial f(x) = \{\nabla f(x)\}$（次微分中仅有一个元素）；
- 点 $x^*$ 是 $\min_x \{f(x)\}$ 的最优点 $\iff 0 \in \partial f(x^*)$。

![次梯度与次微分的几何意义](assets/Chapter03/p41_subgradient_geometry.png)
*图：凸函数 $f(x)$ 在可微点 $x_1$ 处存在唯一切线（次梯度 $g_1$），在不可微点 $x_2$ 处存在多条支撑直线（如次梯度 $g_2, g_3$）[P.41]*

> **定理 4（次梯度存在性）** `[P.41]`
>
> 设 $f : \mathbb{R}^n \to \mathbb{R}$ 为**凸函数**，$\operatorname{dom} f$ 为其定义域。若 $x \in \operatorname{int} \operatorname{dom} f$，则 $\partial f(x)$ 是**非空的**，其中 $\operatorname{int} \operatorname{dom} f$ 表示定义域 $\operatorname{dom} f$ 的**所有内点**的集合。

> **原课件注**：定理 4 中将函数值域写作 $\mathbb{R}$（此时 $\operatorname{dom} f = \mathbb{R}^n$，所有点均为内点）；更一般地，该结论对广义实值凸函数 $f : \mathbb{R}^n \to (-\infty, +\infty]$ 同样成立。

#### 例 1：$\ell_2$ 范数的次微分 `[P.42-43]`

计算 $\ell_2$ 范数 $f(x) := \|x\|_2$ 的次微分。

**解**：首先，注意到 $\operatorname{dom} f = \mathbb{R}^n$，且 $f$ 在任意 $x \neq 0$ 处连续可微，易计算有

$$
\nabla f(x) = \frac{x}{\|x\|_2}, \quad \forall x \neq 0.
$$

下面考虑 $x = 0$ 的情况，计算 $f$ 在该点处的次微分 $\partial f(0)$。注意到，对任意的 $g$ 满足 $\|g\|_2 \leqslant 1$，根据柯西不等式，有

$$
g^\top (x - 0) \leqslant \|g\|_2 \|x\|_2 \leqslant \|x\|_2 - 0.
$$

由此，我们有 $\{g \mid \|g\|_2 \leqslant 1\} \subseteq \partial f(0)$。

接下来说明，若 $\|g\|_2 > 1$，则 $g \notin \partial f(0)$。

（**反证**）假设存在 $g \in \partial f(0)$ 满足 $\|g\|_2 > 1$，则由次微分的定义可知

$$
f(y) \geqslant f(0) + g^\top (y - 0), \quad \forall y \in \mathbb{R}^n.
$$

于是，取 $y = g$ 代入上式，可得

$$
\|g\|_2 \geqslant g^\top g = \|g\|_2^2 > \|g\|_2.
$$

这显然是矛盾的。因此，我们有 $\{g \mid \|g\|_2 \leqslant 1\} = \partial f(0)$。

综上，可知

$$
\partial f(x) = \begin{cases}
\left\{ \dfrac{x}{\|x\|_2} \right\}, & x \neq 0, \\[10pt]
\left\{ g \;\middle|\; \|g\|_2 \leqslant 1 \right\}, & x = 0.
\end{cases}
$$

#### 例 2：绝对值函数的次微分 `[P.44]`

计算绝对值函数 $f(x) := |x|$ 的次微分。

![绝对值函数及其次微分](assets/Chapter03/p44_abs_subdifferential.png)
*图：左图为绝对值函数 $f(x) = |x|$，右图为其对应的次微分 $\partial f(x)$ 图像 [P.44]*

- 当 $x > 0$ 时，$f(x) = x$，$\partial f(x) = \{1\}$；
- 当 $x < 0$ 时，$f(x) = -x$，$\partial f(x) = \{-1\}$；
- 当 $x = 0$ 时，$f(0) = 0$，$\partial f(0) = [-1, 1]$。

---

### 3.2 次梯度方法 `[P.45-46]`

考虑连续**不可微**无约束优化问题 `[P.45]`：

$$
\min_x \; f_0(x).
$$

**次梯度方法**：在 $x^k$ 处选择一个**负的次梯度** $g^k \in \partial f_0(x^k)$ 作为“下降”方向：

- $d^k = -g^k, \quad g^k \in \partial f_0(x^k)$；
- $x^{k+1} = x^k + \alpha_k d^k$。

> **定理 5（次梯度方法的收敛性）** `[P.45]`
>
> 假设 (i) $f_0$ 是定义在 $\mathbb{R}^n$ 上的**凸函数**；(ii) $f_0$ 至少存在一个有限且可达的极小值点 $x^*$，即 $f_0(x^*) > -\infty$；(iii) $f_0$ <u>自身</u>是 $G$-利普希茨连续的。设次梯度方法经过了 $k$ 轮迭代，记 $\hat{f}_0^k = \min_{0 \leqslant t \leqslant k} \{f_0(x^t)\}$ 为 $k$ 轮迭代的<u>最优值</u>，则 $\hat{f}_0^k$ 满足不等式：
>
> $$
> \hat{f}_0^k - f_0(x^*) \leqslant \frac{\|x^0 - x^*\|^2 + G^2 \sum_{i=0}^k \alpha_i^2}{2 \sum_{i=0}^k \alpha_i}.
> $$

> **原课件注**：上述不等式通常还隐含要求迭代步长 $\alpha_i > 0$。

由上述结论可知，**不同的步长选取会带来不同的收敛性效果** `[P.46]`：

- 取**固定步长**（即 $\alpha_k \equiv \alpha$），则

  $$
  \lim_{k \to \infty} \hat{f}_0^k - f_0(x^*) \leqslant \frac{G^2 \alpha}{2};
  $$

- 取 $\alpha_k$ 满足 $\sum_{k=0}^{\infty} \alpha_k = +\infty$ 但 $\sum_{k=0}^{\infty} \alpha_k^2 < +\infty$，则 $\lim_{k \to \infty} \hat{f}_0^k - f_0(x^*) = 0$；

  **例**：当 $\alpha_k = \frac{1}{k+1}$ 时，$\hat{f}_0^k - f_0(x^*)$ 的收敛速率为 $\mathcal{O}\left(\frac{1}{\ln k}\right)$。

- 取 $\alpha_k$ 为**递减步长**，如 $\alpha_k = \frac{1}{\sqrt{k+1}}$，其满足 $\sum_{k=0}^{\infty} \alpha_k = +\infty$，$\sum_{k=0}^{\infty} \alpha_k^2 = +\infty$，且前者的增长速度大于后者，则 $\lim_{k \to \infty} \hat{f}_0^k - f_0(x^*) = 0$，且收敛速率为 $\mathcal{O}\left(\frac{\ln k}{\sqrt{k}}\right)$。

**总结**：次梯度方法能够处理一般的不可微凸优化问题，但收敛速率**往往很缓慢**，且步长的选取需要特别小心谨慎，对实际计算效果影响很大！

---

### 3.3 坐标下降法 `[P.47-50]`

**思考**：当自变量 $x$ 的维度较高或 $f_0$ 较复杂时，（次）梯度往往难以计算，能否不借助梯度信息求解问题 $\min_x f_0(x)$？ `[P.47]`

考虑一种“**分而治之**”的策略：**坐标下降法**（Coordinate Descent Method）：

- 在每次迭代中，选择第 $i$ 个坐标轴方向；
- 在当前点处沿第 $i$ 个坐标轴方向进行极小化：

  $$
  x_i^{k+1} \leftarrow \arg\min_{x_i} \; f_0\!\left(x_1^{k+1}, \cdots, x_{i-1}^{k+1}, x_i, x_{i+1}^k, \cdots, x_n^k\right);
  $$

- 整个算法流程中循环遍历所有的坐标方向。

> **Algorithm 2：坐标下降法** `[P.48]`
>
> **输入**：初始点 $x^0$；
> **输出**：$x^k$；
>
> 1. 初始化：$k \leftarrow 0$；
> 2. **repeat**
> 3. $\quad x_1^{k+1} \leftarrow \arg\min_{x_1} f_0(x_1, x_2^k, x_3^k, \cdots, x_n^k)$;
> 4. $\quad x_2^{k+1} \leftarrow \arg\min_{x_2} f_0(x_1^{k+1}, x_2, x_3^k, \cdots, x_n^k)$;
> 5. $\quad \vdots$
> 6. $\quad x_n^{k+1} \leftarrow \arg\min_{x_n} f_0(x_1^{k+1}, x_2^{k+1}, x_3^{k+1}, \cdots, x_n)$;
> 7. $\quad k \leftarrow k + 1$
> 8. **until** 满足收敛准则；

- **思考 1**：坐标下降法是否一定**收敛**？答：**不一定**！ `[P.48]`
- **思考 2**：如果坐标下降法**收敛**[^1]，那么极限点 $\bar{x}$ 是否为 $f_0$ 的一个最优点？答：**不一定**！ `[P.49]`
- **思考 3**：如果坐标下降法**收敛**，那么极限点 $\bar{x}$ 应该是原问题的什么点？ `[P.49]`

> **定义 2（Coordinate-wise Minimizer）** `[P.49]`
>
> 对任意 $f_0 : \mathbb{R}^n \to (-\infty, +\infty]$，如果存在 $\bar{x} \in \operatorname{dom} f_0$ 满足：
>
> $$
> f_0(\bar{x} + \alpha e_i) \geqslant f_0(\bar{x}), \quad \forall i \in [n], \; \forall \alpha \in (-\infty, +\infty),
> $$
>
> 则称 $\bar{x}$ 为 $f_0$ 的一个 coordinate-wise minimizer，其中 $e_i = [0, \cdots, 1, \cdots, 0]^\top \in \mathbb{R}^n$ 表示第 $i$ 个坐标轴的标准基向量。

**含义**：在 $\bar{x}$ 处沿任意坐标轴极小化，都无法使 $f_0$ 进一步减小！

> **结论** `[P.50]`
>
> - 若 $f_0$ 是**连续可微的凸函数**，则 $\bar{x}$ 是 $f_0$ 的一个最优点！
> - 若 $f_0$ 是凸函数，但**不连续可微**，则 $\bar{x}$ **不一定是** $f_0$ 的最优点！

![坐标下降法在连续可微凸函数与不可微且不可分凸函数上的表现](assets/Chapter03/p50_coordinate_descent_comparison.png)
*图：左图为连续可微凸函数 $f(x, y) = 5x^2 - 6xy + 5y^2$（坐标下降收敛到最优点）；右图为不可微且不可分凸函数 $f(x, y) = |x + y| + 3|y - x|$（坐标下降可能卡在非最优的 coordinate-wise minimizer 处）[P.50]*

[^1]: 原课件注：坐标下降法的收敛有较强的要求，本课程不再讨论。

---

### 3.4 复合型优化问题与设计思路 `[P.51-52]`

若优化问题不连续可微，但具有一些<u>特殊结构</u>，我们仍有可能为其设计有效的**梯度类求解算法**！ `[P.51]`

考虑如下具有结构但不可微的**复合型优化问题**：

$$
\min_x \; f_0(x) := g(x) + r(x),
$$

其中：

- $g(x)$ 表示**损失函数**，一般为**光滑函数**，如 $\frac{1}{2}\|Ax - b\|_2^2$；
- $r(x)$ 表示**正则函数**，一般为**非光滑函数**，用来诱导/限制解的特殊结构，如稀疏性、低秩性等。

**例**：LASSO 问题

$$
\min_x \; f_0(x) = \underbrace{\frac{1}{2}\|Ax - b\|_2^2}_{g(x)} + \underbrace{\lambda \|x\|_1}_{r(x)}.
$$

**求解方法**：次梯度方法？**局限性**：
1. 收敛速度缓慢；
2. 不能充分利用 $g(x)$ 的光滑性；
3. 难以在迭代中保证 $r(x)$ 想要诱导的解的结构。

#### 设计思路：近似 `[P.52]`

对 $f_0$ 的**光滑部分** $g$ 进行**二阶近似**，保留**非光滑部分** $r$，然后极小化该近似问题，得到最优点 $x^{k+1}$ 作为每轮迭代的更新：

$$
\begin{aligned}
x^{k+1} &= \arg\min_u \left\{ r(u) + g(x^k) + \nabla g(x^k)^\top (u - x^k) + \frac{1}{2\alpha_k} \|u - x^k\|^2 \right\} \\
&= \arg\min_u \left\{ r(u) + \frac{1}{2\alpha_k} \|u - x^k + \alpha_k \nabla g(x^k)\|^2 + g(x^k) - \frac{\alpha_k}{2} \|\nabla g(x^k)\|^2 \right\} \\
&= \underbrace{\arg\min_u \left\{ r(u) + \frac{1}{2\alpha_k} \|u - (x^k - \alpha_k \nabla g(x^k))\|^2 \right\}}_{\text{记为 } \operatorname{prox}_{\alpha_k r}\left(x^k - \alpha_k \nabla g(x^k)\right)}.
\end{aligned}
$$

> **原课件注**：此处“二阶近似”指的是对 $g$ 在 $x^k$ 处做一阶泰勒展开后，以各向同性二次项 $\frac{1}{2\alpha_k}\|u - x^k\|^2$ 近似二阶项（即将海森矩阵近似为 $\frac{1}{\alpha_k} I$）。

可以看到，如果 $\operatorname{prox}_{\alpha_k r}\left(x^k - \alpha_k \nabla g(x^k)\right)$ 容易计算，则上述迭代可以进行下去！特别地，当**非光滑项** $r(x) \equiv 0$ 时，得到**梯度下降法**：

$$
x^{k+1} = x^k - \alpha_k \nabla g(x^k).
$$

---

### 3.5 邻近算子及其案例 `[P.53-54]`

上述设计思路核心：将<u>光滑项</u>和<u>非光滑项</u>分开处理 `[P.53]`：

- 利用**梯度下降（二次近似）**处理光滑项 $g(x)$；
- 利用**邻近算子** $\operatorname{prox}_{\alpha r}(\cdot)$ 来处理非光滑项 $r(x)$。

> **定义 3（邻近算子 (proximal operator/mapping)）** `[P.53]`
>
> 对于一个适当闭凸函数 $r$，以及任意常数 $\alpha > 0$，其邻近算子定义为：
>
> $$
> \operatorname{prox}_{\alpha r}(x) := \arg\min_u \left\{ r(u) + \frac{1}{2\alpha} \|u - x\|_2^2 \right\}, \quad \forall x.
> $$

**邻近算子的重要性质** `[P.53]`：

- **良定义性**：若 $r$ 是适当闭凸函数，则 $\forall x \in \mathbb{R}^n$，$\operatorname{prox}_{\alpha r}(x)$ **存在且唯一**；
- 对于很多常用的非光滑函数，其邻近算子都是容易计算的！

#### 邻近算子的案例 `[P.54]`

- **示性函数**：

  $$
  \delta_C(x) = \begin{cases}
  0, & x \in C, \\
  +\infty, & x \notin C,
  \end{cases}
  \quad C = \{ x \in \mathbb{R}^n \mid x_i \in [a_i, b_i], \; \forall i \}
  $$

  $$
  u = \operatorname{prox}_{\delta_C}(x) \;\to\; u_i = \begin{cases}
  a_i, & x_i < a_i, \\
  x_i, & x_i \in [a_i, b_i], \\
  b_i, & x_i > b_i,
  \end{cases}
  \;=\; \min\{\max\{x_i, a_i\}, b_i\}.
  $$

- **$\ell_1$-范数**：$\|x\|_1$，对任意 $\alpha > 0$，有（软阈值算子）

  $$
  u = \operatorname{prox}_{\alpha \|\cdot\|_1}(x) \;\to\; u_i = \begin{cases}
  x_i - \alpha, & x_i > \alpha, \\
  0, & x_i \in [-\alpha, \alpha], \\
  x_i + \alpha, & x_i < -\alpha,
  \end{cases}
  \;=\; \operatorname{sign}(x_i) \cdot \max\{|x_i| - \alpha, 0\}.
  $$

---

### 3.6 邻近梯度法及其收敛性 `[P.55-56]`

对于复合型凸优化问题（convex composite optimization problem）`[P.55]`：

$$
\min_x \; f_0(x) := g(x) + r(x),
$$

其中：

- $g(x) : \mathbb{R}^n \to \mathbb{R}$ 凸、连续可微；
- $r(x) : \mathbb{R}^n \to \mathbb{R}$ 凸、**邻近算子<u>容易计算</u>**。

> **原课件注**：此页（及 P.57）将 $r(x)$ 的值域简写为 $\mathbb{R}$；与定义 3 及定理 6 一致，更一般地允许 $r$ 为广义实值适当闭凸函数 $r : \mathbb{R}^n \to (-\infty, +\infty]$（例如示性函数 $\delta_C$）。

**邻近梯度法**（Proximal Gradient Method，PGM）：

- $x^{k+\frac{1}{2}} = x^k - \alpha_k \nabla g(x^k)$ $\longleftarrow$ 对光滑部分 $g$ 做梯度下降（二次近似）
- $x^{k+1} = \operatorname{prox}_{\alpha_k r}(x^{k+\frac{1}{2}})$ $\longleftarrow$ 对非光滑部分 $r$ 使用邻近算子
- 结合起来得到简洁迭代格式：$x^{k+1} = \operatorname{prox}_{\alpha_k r}\!\left(x^k - \alpha_k \nabla g(x^k)\right)$

其中步长 $\alpha_k > 0$ 可以固定，也可通过线搜索寻找以提高实际收敛速度。

> **定理 6（固定步长的邻近梯度法的收敛性）** `[P.56]`
>
> 设 $g(x)$ 是定义在 $\mathbb{R}^n$ 上的**连续可微凸函数**，且 $\nabla g(x)$ 是 $L$-**利普希茨连续的**；$r(x)$ 是适当闭凸函数，且 $\operatorname{prox}_{\alpha r}$ 容易计算；$f_0(x) := g(x) + r(x)$ 的最优解 $x^*$ 存在；取常数迭代步长 $\alpha_k \equiv \alpha$ 满足 $0 < \alpha \leqslant \frac{1}{L}$。于是，**邻近梯度法**产生的点列 $\{x^k\}$ 的函数值序列 $\{f_0(x^k)\}$ 收敛到最优值 $f_0(x^*)$，且
>
> $$
> f_0(x^k) - f_0(x^*) \leqslant \frac{1}{2\alpha k} \|x^0 - x^*\|^2, \quad \forall x^*.
> $$

可以观察到 `[P.56]`：

- 当 $k \to \infty$ 时，$f_0(x^k)$ 收敛到最优值 $f_0(x^*)$，且收敛速率为 $\mathcal{O}\left(\frac{1}{k}\right)$；
- 在此结论中，“最优”固定步长：$\alpha = \frac{1}{L}$；
- **与次梯度法相比，邻近梯度法可采用固定步长，选取更便利，且收敛速率更优，与光滑情况下的梯度法速率一致！**
- 实际计算中，**全局利普希茨常数** $L$ 往往难以估计，或者值很大，故可在**局部**通过线搜索来确定，进而确定步长的选取。

---

### 3.7 加速邻近梯度法 `[P.57]`

**回顾**：

- 邻近梯度法适用于求解如下不可微复合型凸优化问题：

  $$
  \min_x \; f_0(x) := g(x) + r(x)
  $$

  - $g(x) : \mathbb{R}^n \to \mathbb{R}$ 凸、连续可微
  - $r(x) : \mathbb{R}^n \to \mathbb{R}$ 凸、邻近算子容易计算（不要求光滑）

- 产生的函数值序列 $\{f_0(x^k)\}$ 单调非增
- 算法实现简单，但 $\mathcal{O}\left(\frac{1}{k}\right)$ 的收敛速率仍然不够令人满意！

**思考**：如果仅利用问题的<u>一阶信息</u>，能否得到收敛速度**更快**的算法？

- **Nesterov 加速方法**！

### 3.8 加速邻近梯度法（Nesterov 加速） `[P.58-64]`

#### Nesterov 加速方法简介 `[P.58]`

- Nesterov 分别在 1983 年、1988 年和 2005 年提出了三种类型的加速梯度算法，它们的收敛速度能达到 $\mathcal{O}\left(\frac{1}{k^2}\right)$。这三种加速技术都可以应用于加速邻近梯度法。
- **加速思想**：利用迭代历史信息！简单来说，我们认为点从 $x^{k-1}$ 移动到 $x^k$ 时会有“惯性”（momentum），从而“外推”出一个新的点 $y^k$，然后在 $y^k$ 处执行一步（邻近）梯度下降：

$$
x^{k+1} = \operatorname{prox}_{\alpha_k r}\bigl(y^k - \alpha_k \nabla g(y^k)\bigr)
$$

![Nesterov 加速外推与邻近梯度下降示意图](assets/Chapter03/p58_nesterov_momentum_diagram.png)
*图：Nesterov 加速思想示意图：利用惯性由 $x^{k-1}$ 与 $x^k$ 外推出 $y^k$，再执行一步邻近梯度下降得到 $x^{k+1}$ [P.58]*

- 随着机器学习、数据科学、人工智能等应用领域的发展，Nesterov 加速技术作为简单有效的加速方法被重新挖掘并迅速流行起来。

#### Nesterov 第一加速方法（FISTA） `[P.59-62]`

考虑复合型凸优化问题 `[P.59]`：

$$
\min_x \quad f_0(x) := g(x) + r(x),
$$

其中 $r(x)$ 是适当闭凸函数；$g(x)$ 是凸且连续可微的函数，且 $\nabla g$ 是 $L$-利普希茨连续的。

**Nesterov's 1st acceleration**：

$$
y^k = x^k + \theta_k\bigl(\theta_{k-1}^{-1} - 1\bigr)(x^k - x^{k-1}),
$$

$$
x^{k+1} = \underbrace{\arg\min_u \left\{ r(u) + g(y^k) + \langle \nabla g(y^k), u - y^k \rangle + \frac{1}{2\alpha_k}\|u - y^k\|^2 \right\}}_{\operatorname{prox}_{\alpha_k r}(y^k - \alpha_k \nabla g(y^k))},
$$

$$
\theta_{k+1} = \frac{\sqrt{\theta_k^4 + 4\theta_k^2} - \theta_k^2}{2}.
$$

> **原课件注**：该页未显式写出初始值 $\theta_0, \theta_{-1}$ 与 $x^{-1}$（通常取 $\theta_0 = \theta_{-1} = 1$、$x^{-1} = x^0$，此时 $y^0 = x^0$）。此外，该递推式 $\theta_{k+1}$ 等价于满足 $\theta_{k+1}^2 = (1 - \theta_{k+1})\theta_k^2$ 的正根。

`[P.60]`

- Nesterov 在 1983 年首次发表了加速梯度算法（即上式中 $r \triangleq 0$ 的情形）。
- Beck 和 Teboulle 在 2007 年基于 Nesterov 第一加速技术给出了一种**加速邻近梯度法**，称作 **FISTA**（Fast Iterative Shrinkage-Thresholding Algorithm）¹。
- FISTA 的迭代格式可简化为：给定初始点 $x^0$，记 $x^{-1} = x^0$，对 $k \ge 0$，

$$
y^k = x^k + \frac{k - 1}{k + 2}(x^k - x^{k-1}),
$$

$$
x^{k+1} = \operatorname{prox}_{\alpha_k r}\bigl(y^k - \alpha_k \nabla g(y^k)\bigr).
$$

- 可选择固定步长 $\alpha_k = \alpha$，或通过线搜索方法寻找步长。
- FISTA 生成的点列使得 $f_0(x^k) - f_0(x^*)$ 的收敛速度为 $\mathcal{O}\left(\frac{1}{k^2}\right)$！

¹ *Beck Amir and Marc Teboulle. "A fast iterative shrinkage-thresholding algorithm for linear inverse problems." SIAM Journal on Imaging Sciences, 2(1): 183–202, 2009.*

> **原课件注**：脚注 1 中第一作者姓名顺序应为 **Amir Beck**（原文误写为 `Beck Amir`）。另外，当 $k = 0$ 时由于 $x^{-1} = x^0$，系数 $\frac{k-1}{k+2} = -\frac{1}{2}$ 乘以 $0$ 仍得 $y^0 = x^0$。

**例（LASSO 问题）** `[P.61]`：求解 LASSO 问题

$$
\min_x \quad f(x) := \frac{1}{2}\|Ax - b\|_2^2 + \lambda\|x\|_1.
$$

令 $m = 100$，$n = 500$，随机生成数据 $A \in \mathbb{R}^{m \times n}$，$b \in \mathbb{R}^m$，设置 $\lambda = 1$，选取固定步长（由梯度利普希茨常数决定）。

![FISTA 与邻近梯度法求解 LASSO 问题的收敛曲线](assets/Chapter03/p61_fista_lasso_convergence.png)
*图：LASSO 问题中 FISTA（绿线）与邻近梯度法（蓝线）的相对误差 $\frac{|f(x^k) - f(x^*)|}{f(x^*)}$ 随迭代步数 $k$ 的变化曲线 [P.61]*

请留意 FISTA 产生的函数值序列 $\{f(x^k)\}$ 的**非单调性**！

> **原课件注**：该页图中图例写作“临近梯度法”，系“邻近梯度法”的笔误。

**例（log-sum-exp 函数）** `[P.62]`：最小化 log-sum-exp 函数

$$
\min_x \quad \log \sum_{i=1}^{m} \exp(a_i^\top x + b_i)
$$

令 $m = 2000$，$n = 1000$，随机生成数据 $a_i \in \mathbb{R}^n$，$b_i \in \mathbb{R}$，$i = 1, 2, \cdots, m$，选取固定步长（由梯度利普希茨常数决定），并记 $f^* := f(x^*)$。

![梯度下降法与 FISTA 求解 log-sum-exp 问题的收敛曲线](assets/Chapter03/p62_fista_logsumexp_convergence.png)
*图：log-sum-exp 问题中梯度下降法（蓝实线）与 FISTA（绿虚线）的相对误差 $\frac{f(x^{(k)}) - f^\star}{|f^\star|}$ 随迭代步数 $k$ 的变化曲线 [P.62]*

> **原课件注**：正文记最优值为 $f^* := f(x^*)$，图中纵轴记作 $f^\star$，两者含义相同。

#### *Nesterov 第二加速方法（不要求掌握） `[P.63]`

> [!NOTE]
> **原课件标 `*`**：本小节在原课件标题中标有 `*`，不要求掌握，仅作完整留档与查阅参考。

**Nesterov's 2nd acceleration**（只作简单了解）：

$$
y^k = (1 - \theta_k)x^k + \theta_k z^k,
$$

$$
z^{k+1} = \arg\min_x \left\{ r(u) + g(y^k) + \langle \nabla g(y^k), u - y^k \rangle + \theta_k L \mathcal{D}_\phi(x, z^k) \right\},
$$

$$
x^{k+1} = (1 - \theta_k)x^k + \theta_k z^{k+1}, \qquad \leftarrow \text{更灵活！}
$$

$$
\theta_{k+1} = \bigl(\sqrt{\theta_k^4 + 4\theta_k^2} - \theta_k^2\bigr) / 2.
$$

> **原课件注**：原课件 $z^{k+1}$ 的更新式中混用了变量 $x$ 与 $u$（$\arg\min_x$ 和 $\mathcal{D}_\phi(x, z^k)$ 使用 $x$，而 $r(u)$ 和 $u - y^k$ 误保留了 `[P.59]` 中的 $u$）。应统一写为 $r(x) + g(y^k) + \langle \nabla g(y^k), x - y^k \rangle + \theta_k L \mathcal{D}_\phi(x, z^k)$。

- Nesterov 在 1988 年提出第二类加速梯度方法（即上式中 $r \triangleq 0$ 的情形）¹。
- Auslender 和 Teboulle 在 2006 年将 Nesterov 第二加速技术推广，用于求解**带有约束**的凸优化问题。
- 许多学者针对 $x^{k+1}$ 的更新提出了改进。
- 该框架能使用 **Bregman 散度**来刻画两点之间的“距离”：

$$
\mathcal{D}_\phi(x, z^k) := \phi(x) - \phi(z^k) - \nabla\phi(z^k)^\top(x - z^k)
$$

  **例**：当 $\phi(x) = \|x\|^2$ 时，$\mathcal{D}_\phi(x, z^k) = \|x - z^k\|^2$。

¹ *See Section 2 in "Nesterov, Y.: Introductory Lectures on Convex Optimization, 2004" for more details.*

#### *Nesterov 第三加速方法（不要求掌握） `[P.64]`

> [!NOTE]
> **原课件标 `*`**：本小节在原课件标题中标有 `*`，不要求掌握，仅作完整留档与查阅参考。

**Nesterov's 3rd acceleration**（只作简单了解）：

$$
y^k = (1 - \theta_k)x^k + \theta_k z^k,
$$

$$
z^{k+1} = \arg\min_x \left\{ \sum_{i=0}^{k} \frac{\ell_{f_0}(x; y^i)}{\theta_i} + L\phi(x) \right\},
$$

$$
x^{k+1} = (1 - \theta_k)x^k + \theta_k z^{k+1}, \qquad \leftarrow \text{可选择其他更新形式！}
$$

$$
\theta_{k+1} = \frac{\sqrt{\theta_k^4 + 4\theta_k^2} - \theta_k^2}{2}.
$$

其中 $\ell_{f_0}(x; y^i) := r(x) + g(y^i) + \langle \nabla g(y^i), x - y^i \rangle$。

- Nesterov 在 2005 年提出第三类加速梯度方法。
- 在此基础上，Nesterov 又在 2007 年提出了算法的改进版本。
- Paul Tseng 于 2008 年扩展并统一了几种 Nesterov 加速梯度方法。

### 3.9 邻近点算法（PPA） `[P.65-67]`

#### 算法定义 `[P.65]`

> **考虑一般形式的凸优化问题**
>
> $$
> \min_x \quad f_0(x),
> $$
>
> 其中 $f_0 : \mathbb{R}^n \to \mathbb{R} \cup \{+\infty\}$ 是适当闭凸函数，且极小值 $p^*$ 和最优解 $x^*$ 存在。注意：这里并不要求 $f_0$ 是连续可微的。

- **邻近点算法**（proximal point algorithm, PPA）：

$$
x^{k+1} = \operatorname{prox}_{\alpha_k f_0}(x^k) = \arg\min_u \left\{ f_0(u) + \frac{1}{2\alpha_k}\|u - x^k\|^2 \right\},
$$

其中步长 $\alpha_k > 0$ 可以固定，也可以自适应调整以提高实际收敛速度。

- 但值得注意的是，实际中 $f_0$ 的邻近算子 $\operatorname{prox}_{\alpha_k f_0}(x^k)$ 往往没有<u>显式解</u>，因此需调用其它迭代算法对子问题进行（不精确地）求解！

#### 收敛性分析 `[P.66]`

> **定理 7（邻近点算法的收敛性）**
>
> 设 $f_0$ 是适当闭凸函数，它的极小值 $p^*$ 和最优解 $x^*$ 存在。则由邻近点算法得到的点列 $\{x^k\}$ 的函数值序列 $\{f_0(x^k)\}$ 收敛到最优值 $f_0(x^*)$，且
>
> $$
> f_0(x^k) - f_0(x^*) \leqslant \frac{\|x^0 - x^*\|_2^2}{2\sum_{t=1}^{k} \alpha_t}, \qquad \forall k \geqslant 1.
> $$

> **原课件注**：`[P.65]` 中更新格式为 $x^{k+1} = \operatorname{prox}_{\alpha_k f_0}(x^k)$（从 $\alpha_0$ 开始），严格按该下标从 $x^0$ 到 $x^k$ 累积的步长和为 $\sum_{t=0}^{k-1} \alpha_t$；定理 7 中写成 $\sum_{t=1}^{k} \alpha_t$ 对应将第 $t$ 步步长记作 $\alpha_t$（即 $x^t = \operatorname{prox}_{\alpha_t f_0}(x^{t-1})$），仅下标起始约定略有差异。

可以观察到：

- 若 $\lim_{k\to\infty} \sum_{t=1}^{k} \alpha_t = +\infty$，则邻近点算法收敛。
- 显然，不同的步长会带来不同的收敛速度：
  - 若选取固定步长 $\alpha_k = \alpha$，则 $\sum_{t=1}^{k} \alpha_t \sim \mathcal{O}(k)$，此时算法具有次线性收敛速率 $f_0(x^k) - f_0(x^*) \sim \mathcal{O}\left(\frac{1}{k}\right)$
  - 若 $\alpha_k = k + 1$，则 $f_0(x^k) - f_0(x^*) \sim \mathcal{O}\left(\frac{1}{k^2}\right)$
  - 若 $\alpha_k = \alpha_0 c^k$，其中 $c > 1$，则 $f_0(x^k) - f_0(x^*) \sim \mathcal{O}(c^{-k})$

#### 思考与讨论 `[P.67]`

**思考**：根据上述结论，是否可以令 $\alpha_k$ 极快地增长，从而使邻近点算法可以极快地收敛？

**答**：**理论上可行，但实际中并不可行！**

- 过大的 $\alpha_k$ 往往会导致子问题变地很病态，使之难以求解；
- 而当 $\alpha_k$ 非常大时，子问题与原问题几乎相当了。

> **原课件注**：原文“变地很病态”中“地”应为“得”（即“变得很病态”）。

### 3.10 课堂练习：常见函数的邻近算子 `[P.68-70]`

#### 题目 `[P.68]`

- $\ell_2$ 范数：$r(x) = \|x\|_2$.
- 非负正交象限的示性函数：

$$
r(x) = \delta_{\mathbb{R}_+^n}(x) = \begin{cases} 0, & x \in \mathbb{R}_+^n, \\ +\infty, & x \notin \mathbb{R}_+^n, \end{cases} \qquad \mathbb{R}_+^n = \{x \in \mathbb{R}^n : x_i \ge 0,\ \forall i\}.
$$

#### 解答 1：$\ell_2$ 范数 `[P.69]`

**推导**：由最优性条件，

$$
0 \in \partial\|u^*\|_2 + \frac{1}{\alpha}(u^* - x).
$$

- 当 $u^* = 0$ 时，由 $\partial\|\cdot\|_2(0) = \{g : \|g\|_2 \le 1\}$，得

$$
\frac{x}{\alpha} \in \partial\|\cdot\|_2(0) \iff \|x\|_2 \le \alpha.
$$

- 当 $u^* \neq 0$ 时，

$$
x = u^* + \alpha \frac{u^*}{\|u^*\|_2} \implies u^* = \left(1 - \frac{\alpha}{\|x\|_2}\right) x, \qquad \|x\|_2 > \alpha.
$$

故

$$
\operatorname{prox}_{\alpha\|\cdot\|_2}(x) = \begin{cases} \left(1 - \dfrac{\alpha}{\|x\|_2}\right) x, & \|x\|_2 > \alpha, \\ 0, & \|x\|_2 \le \alpha. \end{cases}
$$

#### 解答 2：非负正交象限的示性函数 `[P.70]`

$$
r(x) = \delta_{\mathbb{R}_+^n}(x) = \begin{cases} 0, & x \in \mathbb{R}_+^n, \\ +\infty, & x \notin \mathbb{R}_+^n, \end{cases} \qquad \mathbb{R}_+^n = \{x \in \mathbb{R}^n : x_i \ge 0,\ \forall i\}.
$$

**推导**：对任意 $\alpha > 0$，

$$
\begin{aligned}
u^* &= \operatorname{prox}_{\alpha \delta_{\mathbb{R}_+^n}}(x) \\
&= \arg\min_u \left\{ \delta_{\mathbb{R}_+^n}(u) + \frac{1}{2\alpha}\|u - x\|_2^2 \right\} \\
&= \arg\min_{u_i \ge 0,\ \forall i} \frac{1}{2\alpha}\sum_{i=1}^{n}(u_i - x_i)^2.
\end{aligned}
$$

由于目标函数与约束均**逐分量可分**，可分别求解：

$$
u_i^* = \arg\min_{u_i \ge 0}(u_i - x_i)^2 = \begin{cases} x_i, & x_i \ge 0, \\ 0, & x_i < 0. \end{cases}
$$

---

## 四、牛顿类算法 `[P.71-76]`

### 4.1 牛顿法 `[P.72-75]`

#### 首先，回顾梯度下降法 `[P.72]`

对**连续可微**的凸函数 $f_0$，在 $x^k$ 附近作二阶近似：

$$
f_0(x) \approx f_0(x^k) + \langle \nabla f_0(x^k), x - x^k \rangle + \frac{1}{2\alpha_k}\|x - x^k\|^2. \qquad (\triangle)
$$

然后，极小化二阶近似函数 $(\triangle)$，将其极小值点 $x^{k+1}$ 作为每轮迭代的更新：

$$
\begin{aligned}
x^{k+1} &= \arg\min_x \left\{ f_0(x^k) + \langle \nabla f_0(x^k), x - x^k \rangle + \frac{1}{2\alpha_k}\|x - x^k\|^2 \right\} \\
&= x^k - \alpha_k \nabla f_0(x^k) \qquad \Leftarrow \text{梯度下降的迭代格式！}
\end{aligned}
$$

- **次线性**收敛率（$f_0$ 凸 + $\nabla f_0$ 利普希茨连续）；
- **线性**收敛率（$f_0$ 强凸 + $\nabla f_0$ 利普希茨连续）；

**思考**：若函数 $f_0$ 充分光滑，能否利用 $f_0$ 的<u>**海瑟（二阶）信息**</u>实现对 $f_0$ 更精确的近似，从而获得收敛速率更佳的算法？

#### 牛顿方程与牛顿方向 `[P.73]`

> **考虑二次连续可微的无约束凸优化问题**
>
> $$
> \min_x \quad f_0(x),
> $$
>
> 其中 $f_0 : \mathbb{R}^n \to \mathbb{R}$ 在 $\operatorname{dom} f_0 = \mathbb{R}^n$ 上二次连续可微、凸，且极小值 $p^*$ 和最优解 $x^*$ 存在。

基于 Hessian 信息，对 $f_0$ 在 $x^k$ 附近作如下**二阶近似**：

$$
f_0(x^k + d) \approx f_0(x^k) + \nabla f_0(x^k)^\top d + \frac{1}{2} d^\top \nabla^2 f_0(x^k) d. \qquad (\blacktriangle)
$$

然后，极小化该二次近似函数得到的**极小值点 $d^k$** 作为新的迭代方向。

事实上，由最优性条件可知，极小值点 $d^k$ 满足

$$
\nabla f_0(x^k) + \nabla^2 f_0(x^k) d^k = 0. \qquad \text{（牛顿方程）}
$$

当 $\nabla^2 f_0(x^k) \succ 0$ 时，计算可得 $d^k = -\nabla^2 f_0(x^k)^{-1} \nabla f_0(x^k)$，这一方向称为**牛顿方向**！易分析，牛顿方向是<u>下降方向</u>。

#### 经典牛顿法与局部收敛性 `[P.74]`

- **牛顿法**：在 $x^k$ 处选择牛顿方向 $-\nabla^2 f_0(x^k)^{-1} \nabla f_0(x^k)$ 作为下降方向 $d^k$
  - $x^{k+1} = x^k - \nabla^2 f_0(x^k)^{-1} \nabla f_0(x^k)$；
  - **注意**：迭代格式隐含了 $\alpha_k = 1$；称 $\alpha_k = 1$ 的牛顿法为**经典牛顿法**。

> **定理 8（经典牛顿法的局部收敛性）**
>
> 设 $f_0$ 是定义在 $\mathbb{R}^n$ 上的二阶连续可微的凸函数，$x^* \in \arg\min_x f_0(x)$ 存在，且 Hessian 矩阵在最优点 $x^*$ 的一个邻域 $N_\delta(x^*)$ 内是 $L_H$-利普希茨连续的，即存在常数 $L_H > 0$ 使得
>
> $$
> \|\nabla^2 f_0(x) - \nabla^2 f_0(y)\| \leqslant L_H \|x - y\|, \qquad \forall x, y \in N_\delta(x^*).
> $$
>
> 若 $f_0$ 在 $x^*$ 处满足 $\nabla f_0(x^*) = 0$，$\nabla^2 f_0(x^*) \succ 0$，则
>
> 1. （**局部收敛性**）若初始点 $x^0$ 距离 $x^*$ 足够近，则**牛顿法**产生的点列 $\{x^k\}$ 收敛至 $x^*$；
> 2. （**局部二次收敛率**）序列 $\{x^k\}$ 收敛到 $x^*$ 的速度是 $Q$-二次的；
> 3. （**局部二次收敛率**）序列 $\{\|\nabla f(x^k)\|\}$ 收敛到 $0$ 的速度是 $Q$-二次的。

> **原课件注**：第 3 条中原文写作 $\nabla f(x^k)$，与全文记号一致应为 $\nabla f_0(x^k)$。

#### 经典牛顿法的局限性与改进 `[P.75]`

**经典牛顿法的局限性**：

- 只有**局部**收敛性，故对初始点 $x^0$ 的选取要求很高，要求**足够近**；
- 要求 $\nabla^2 f_0(x^*) \succ 0$，否则无法保证局部二次收敛率，甚至无法保证在 $x^*$ 的附近满足牛顿方程的方向是下降方向；
- 计算代价高，每轮迭代需计算 $\nabla f_0(x^k)$ 和 $\nabla^2 f_0(x^k)$，并且须要<u>高精度地</u>求解牛顿方程。

**针对上述缺陷，学者们提出了很多改进方法**：

- 因为牛顿方向是下降方向，故可**引入线搜索准则**寻找步长 $\alpha_k$ 以实现全局收敛，得到**阻尼牛顿法**（Damped Newton method）；
- 当满足“奇异”牛顿方程的方向不是下降方向时，可**改用负梯度方向**，保证搜索方向的下降性，得到梯度法与牛顿法相结合的一种“混合算法”；
- 为减少计算量，可考虑**近似计算牛顿方向**，基于该思路设计的方法称为**拟牛顿法**（Quasi-Newton method）。

### 4.2 拟牛顿法 `[P.76]`

**拟牛顿法的思想**：构造 $\nabla^2 f_0(x^k)$ 的近似矩阵 $B_k$ 或 $\nabla^2 f_0(x^k)^{-1}$ 的近似矩阵 $H_k$，使得方程更易求解以减少计算量。

- **拟牛顿法的通用迭代格式**：
  - 求解如下模型得到**拟牛顿方向** $d^k$：

$$
\min_d \quad f_0(x^k) + \nabla f_0(x^k)^\top d + \frac{1}{2} d^\top B_k d,
$$

  其中 $B_k$ 是 $\nabla^2 f_0(x^k)$ 的一个近似矩阵。当 $B_k \succ 0$ 时，可直接计算得到拟牛顿方向 $d^k = -B_k^{-1}\nabla f_0(x^k)$；
  - 由线搜索寻找合适的步长 $\alpha_k$；
  - 更新 $x^{k+1} = x^k + \alpha_k d^k = x^k - \alpha_k B_k^{-1}\nabla f_0(x^k)$；
  - 更新近似矩阵 $B_{k+1}$；

**拟牛顿法的核心问题**：如何找到一个简单方法构建矩阵 $B_k$ 以近似 $\nabla^2 f_0(x^k)$，并能保证拟牛顿方向 $d^k$ 容易计算？

由此衍生出了 DFP，BFGS 等著名的拟牛顿法。本课程将不再介绍。
