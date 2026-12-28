# 《最优化理论》（2026 秋）全章习题详细参考解答

> 与 [exercises.md](./exercises.md)、`最优化理论2026_历次作业题目汇总_打印版.pdf` 及 `最优化理论2026_历次作业答案汇总.pdf` 题号（`1.1`–`5.4`，共 29 题）严格一一对应。

---

## 第一章：凸集、凸函数与凸优化

### 习题 1.1（Cauchy-Schwarz 与 Hölder 不等式）

1. **Cauchy-Schwarz 不等式**：$|x^\top y| \le \|x\|_2 \|y\|_2 = \left(\sum_{i=1}^n x_i^2\right)^{1/2}\left(\sum_{i=1}^n y_i^2\right)^{1/2}$，当且仅当 $x, y$ 线性相关时取等。
2. **特例情形**：Hölder 不等式取 $p = q = 2$（满足 $1/2 + 1/2 = 1$）时的特例。
3. **Hölder 不等式**：对 $p, q > 1$ 且 $1/p + 1/q = 1$，有 $|x^\top y| \le \sum_{i=1}^n |x_i y_i| \le \|x\|_p \|y\|_q$。
4. **证明 $|x^\top y| \le \|x\|_\infty \|y\|_1$**：对 $p > 1$ 取 $q = \frac{p}{p-1} > 1$，由 Hölder 不等式得 $|x^\top y| \le \|x\|_p\|y\|_q$。由 $\|x\|_\infty \le \|x\|_p \le n^{1/p}\|x\|_\infty$ 及夹逼定理得 $\lim_{p\to\infty}\|x\|_p = \|x\|_\infty$；由连续性得 $\lim_{q\to 1^+}\|y\|_q = \|y\|_1$。两端令 $p \to +\infty$ 即证。

### 习题 1.2（常用函数的梯度与 Hessian 计算）

1. $\nabla f(x) = Qx + q$，$\nabla^2 f(x) = Q$（$Q \in \mathbb{S}^n$）。
2. $\nabla f(x) = A^\top(Ax - b)$，$\nabla^2 f(x) = A^\top A$。
3. 令 $z_i = e^{x_i}$，$z = (z_1,\dots,z_n)^\top$：$\nabla f(x) = \frac{1}{\mathbf{1}^\top z} z$，$\nabla^2 f(x) = \frac{1}{(\mathbf{1}^\top z)^2}[(\mathbf{1}^\top z)\operatorname{diag}(z) - zz^\top]$。
4. $\nabla f(x) = 2x$，$\nabla^2 f(x) = 2I$。

### 习题 1.3（Taylor 展开与下降方向）

1. 一阶：$f(x+d) = f(x) + \nabla f(x)^\top d + o(\|d\|)$。
2. 二阶：$f(x+d) = f(x) + \nabla f(x)^\top d + \frac{1}{2}d^\top\nabla^2 f(x)d + o(\|d\|^2)$。
3. 由 $f(x+td) - f(x) = t(\nabla f(x)^\top d + o(t)/t)$ 及极限保号性，存在 $T > 0$ 使 $\forall t \in (0,T)$ 有 $f(x+td) < f(x)$，故 $d$ 为下降方向。
4. 取 $d = -\nabla f(x)$，当 $\nabla f(x) \neq 0$ 时 $\nabla f(x)^\top d = -\|\nabla f(x)\|_2^2 < 0$，由 (3) 即得。

### 习题 1.4（锥、凸锥与闭凸锥的判别）

课程中锥定义要求 $\forall x \in C,\; \forall \theta \ge 0 \implies \theta x \in C$（非空锥必含原点 $0$）。

1. $C_1 = \mathbb{R}_+^n$：**是锥、凸锥、闭凸锥**（非负线性组合保持非负；有限个闭半空间之交为闭集）。
2. $C_2 = \{x \in \mathbb{R}^2 : x_2 \ge |x_1|\}$：**是锥、凸锥、闭凸锥**（由三角不等式 $|\theta_1 x_1 + \theta_2 y_1| \le \theta_1|x_1|+\theta_2|y_1| \le \theta_1 x_2 + \theta_2 y_2$；连续函数次水平集为闭集）。
3. $C_3 = \{x \in \mathbb{R}^2 : x_1^2 + x_2^2 \le 1\}$：**不是锥、非凸锥、非闭凸锥**（仅闭凸集；反例 $x=(1,0), \theta=2 \implies (2,0) \notin C_3$）。
4. $C_4 = \{x \in \mathbb{R}^2 : x_1 > 0, x_2 > 0\}$：**按 $\theta \ge 0$ 定义不是锥、非凸锥、非闭凸锥**（取 $\theta=0$ 得原点 $(0,0) \notin C_4$，且为开集非闭集；若按 $\theta > 0$ 的弱锥定义则为开凸锥，仍非闭凸锥）。
5. $C_5 = \{0\}$：**是锥、凸锥、闭凸锥**（非负组合恒为 $0$，单点集为闭集）。

### 习题 1.5（椭球的凸性、退化形式与半轴长度）

1. **凸性证明**：$P \in \mathbb{S}_{++}^n$ 有正定平方根 $P^{1/2}$ 及其逆 $P^{-1/2}$。令 $u = P^{1/2}(x - x_c)$，即 $x = x_c + P^{-1/2}u$，则 $(x-x_c)^\top P(x-x_c) = \|u\|_2^2$，故 $E = \{x_c + P^{-1/2}u : \|u\|_2 \le 1\}$ 是欧氏单位球（凸集）的仿射像，从而是凸集。
2. **$P = r^{-2}I$**：约束化为 $\|x - x_c\|_2 \le r$，即以 $x_c$ 为球心、$r$ 为半径的**闭欧氏球（$\ell_2$-范数球）**。
3. **特征值与半轴长度**：作谱分解 $P = Q\Lambda Q^\top$（$\lambda_i > 0$）及正交变换 $y = Q^\top(x - x_c)$，方程化为 $\sum_{i=1}^n \frac{y_i^2}{(1/\sqrt{\lambda_i})^2} \le 1$。沿第 $i$ 个特征向量主轴的**半轴长度为 $1/\sqrt{\lambda_i}$**：特征值越大半轴越短（越扁），特征值越小半轴越长（越拉长）。

### 习题 1.6（对称矩阵锥、半正定锥、正定矩阵集与谱面体）

1. **$\mathbb{S}^n$ 是凸锥**：$\forall X,Y\in\mathbb{S}^n,\; \theta_1,\theta_2\ge 0$，$(\theta_1 X + \theta_2 Y)^\top = \theta_1 X + \theta_2 Y \in \mathbb{S}^n$。
2. **$\mathbb{S}_+^n$ 是凸锥**：对称且 $\forall v\in\mathbb{R}^n,\; v^\top(\theta_1 X + \theta_2 Y)v = \theta_1(v^\top X v) + \theta_2(v^\top Y v) \ge 0$。
3. **$\mathbb{S}_{++}^n$ 是凸集**：对 $\theta\in[0,1]$ 与 $v\neq 0$，$\theta(v^\top Xv) + (1-\theta)(v^\top Yv) > 0$（$\theta, 1-\theta$ 不全为 $0$）。
4. **$\mathbb{S}_{++}^n$ 不是凸锥**：取 $X = I \in \mathbb{S}_{++}^n,\; \theta = 0$，得 $0\cdot I = 0 \notin \mathbb{S}_{++}^n$（零矩阵非正定），不含原点故非锥。
5. **$\{X \in \mathbb{S}^n : \operatorname{tr}(X)=1, X\succeq 0\}$ 是凸集**：它是半正定凸锥 $\mathbb{S}_+^n$ 与仿射超平面 $\{\operatorname{tr}(X)=1\}$ 的交集（亦易直接验证凸组合保迹为 $1$ 且半正定）。

### 习题 1.7（凸集的保凸运算与并集反例）

1. 任取 $x,y\in C_1\cap C_2, \theta\in[0,1]$，由 $C_1, C_2$ 凸分别得 $\theta x+(1-\theta)y\in C_1, C_2$，故在其交中。
2. 任取 $x,y\in \bigcap_{i\in I} C_i, \theta\in[0,1]$，对每个 $i\in I$ 均有 $\theta x+(1-\theta)y\in C_i$，故属于任意交。
3. 任取 $y_1=Ax_1+b, y_2=Ax_2+b\in f(C)$（$x_1,x_2\in C$），$\theta y_1+(1-\theta)y_2 = A(\theta x_1+(1-\theta)x_2)+b \in f(C)$。
4. 任取 $x_1,x_2\in g^{-1}(D)$，有 $g(\theta x_1+(1-\theta)x_2) = \theta g(x_1)+(1-\theta)g(x_2)\in D$，故 $\theta x_1+(1-\theta)x_2\in g^{-1}(D)$。
5. 反例：$C_1 = [0,1],\; C_2 = [2,3] \subseteq \mathbb{R}$ 均为凸集，但 $1, 2 \in C_1\cup C_2$ 的中点 $1.5 \notin C_1\cup C_2$。

### 习题 1.8（凸函数的一阶条件与梯度单调性）

1. $\forall x, y \in \operatorname{dom} f,\; f(y) \ge f(x) + \nabla f(x)^\top(y - x)$。
2. 令 $x = x^*$，得 $f(y) \ge f(x^*) + 0 = f(x^*)\ (\forall y)$，故为全局最优解。
3. 不能。反例：$f(x)=-x^2$（极大值点）、$f(x)=x^3$（拐点）、$f(x_1,x_2)=x_1^2-x_2^2$（鞍点）。
4. 将 $(x, y)$ 与 $(y, x)$ 的一阶条件相加移项即得 $(\nabla f(y)-\nabla f(x))^\top(y-x)\ge 0$。

### 习题 1.9（log-sum-exp 函数的凸性证明）

1. $\nabla f(x) = \frac{1}{\mathbf{1}^\top z}z$（$z_i = e^{x_i}$）。
2. & 3. 逐分量求偏导得 $\nabla^2 f(x) = \frac{1}{(\mathbf{1}^\top z)^2}[(\mathbf{1}^\top z)\operatorname{diag}(z) - zz^\top]$。
4. 对任意 $v\in\mathbb{R}^n$，取 $a_i = \sqrt{z_i}, b_i = \sqrt{z_i}v_i$，由 Cauchy-Schwarz 得 $(\sum_i z_i v_i)^2 \le (\sum_i z_i)(\sum_i z_i v_i^2)$，故 $v^\top \nabla^2 f(x) v \ge 0$，即 $\nabla^2 f(x) \succeq 0$。
5. 定义域 $\mathbb{R}^n$ 凸且二阶可微、Hessian 处处半正定，故 $f$ 是凸函数。

### 习题 1.10（集合的示性函数与凸性）

1. ($\Rightarrow$) $C$ 凸则对 $x, y\in C$ 有 $\theta x+(1-\theta)y\in C$ 两端为 $0$，否则右端 $+\infty$ 自动成立；($\Leftarrow$) $\delta_C$ 凸则 $x,y\in C \implies \delta_C(\theta x+(1-\theta)y) \le 0 < +\infty \implies \theta x+(1-\theta)y\in C$。
2. **不一定**（仅 $C=\emptyset$ 或 $C=\mathbb{R}^n$ 时为凸函数）。
3. $C=[0,1]$，取 $x=1\in C, y=2\notin C, \theta=1/2$：$\delta'_C(1.5) = 1 > \frac{1}{2} = \frac{1}{2}\delta'_C(1) + \frac{1}{2}\delta'_C(2)$。

### 习题 1.11（凸优化问题的判别）

1. **是**（目标凸，仿射等式与线性不等式约束）。
2. **不是**（等式约束 $x_1^2+x_2^2=1$ 非仿射，可行域单位圆周非凸）。
3. **是**（目标为凸函数非负加权和，半空间可行域凸）。
4. **是**（$-\log x$ 在 $\mathbb{R}_{++}$ 严格凸，可行域 $[1,+\infty)$ 凸）。

### 习题 1.12（凸优化局部最优即全局最优及唯一性）

1. 反证：若 $\bar{x}$ 局部最优（半径 $R$）且存在 $y\in X$ 使 $f_0(y)<f_0(\bar{x})$，取 $\theta\in(0,\min\{1, R/\|y-\bar{x}\|\})$，令 $z=(1-\theta)\bar{x}+\theta y\in X$，有 $\|z-\bar{x}\|<R$ 且 $f_0(z) \le (1-\theta)f_0(\bar{x})+\theta f_0(y) < f_0(\bar{x})$，矛盾。
2. 严格凸：若 $x_1^*\neq x_2^*$ 同为最优解，中点 $\hat{x}\in X$ 满足 $f_0(\hat{x}) < p^*$，矛盾。
3. 强凸：$\mu$-强凸蕴含严格凸，由 (2) 立得最优解至多一个。

### 习题 1.13（非负约束凸优化的一阶最优性条件）

1. $X=\mathbb{R}_+^n$ 上一阶充要条件为 $\nabla f_0(x^*)^\top(y-x^*)\ge 0\ (\forall y\ge 0)$。($\Rightarrow$) 取 $y=x^*+e_i$ 得 $\nabla f_0(x^*)\ge 0$；取 $y=0$ 得 $\sum_i x_i^*[\nabla f_0(x^*)]_i \le 0$，结合非负性必各项为 $0$。($\Leftarrow$) 展开直接非负。
2. $\nabla f(x) = (2(x_1-2), 2(x_2+1))^\top$，写出一阶条件系统。
3. 唯一最优解 $x^* = (2, 0)^\top$，最优值 $1$。
4. $\nabla f(2,0)=(0,2)^\top$，$2\times 0 = 0,\; 0\times 2 = 0$，互补性成立。

---

## 第二章：对偶理论

### 习题 2.1（不等式约束二次问题的对偶分析）

1. $L(x,\lambda) = x^2 + \lambda(x-1)\ (\lambda\ge 0)$。
2. 驻点 $x=-\lambda/2$，得 $g(\lambda) = -\frac{\lambda^2}{4}-\lambda\ (\lambda\ge 0)$。
3. $\max_{\lambda\ge 0} (-\frac{\lambda^2}{4}-\lambda)$。
4. 原最优 $x^*=0, p^*=0$；对偶最优 $\lambda^*=0, d^*=0$；对偶间隙 $0$（强对偶成立）。

### 习题 2.2（等式约束二次问题的对偶分析）

1. $L(x,\nu) = x^2 + \nu(x-1)\ (\nu\in\mathbb{R})$。
2. $g(\nu) = -\frac{\nu^2}{4}-\nu\ (\nu\in\mathbb{R})$。
3. $\max_{\nu\in\mathbb{R}}(-\frac{\nu^2}{4}-\nu)$。
4. $p^*=1$（$x^*=1$），$d^*=1$（$\nu^*=-2$）。
5. $p^*=d^*=1$，**强对偶性成立**。

### 习题 2.3（最大熵问题的定义域与 Slater 条件）

1. 定义域（按课程约定 $0\log 0=0$）$\mathcal{D}=\mathbb{R}_+^n$，相对内点 $\operatorname{relint}\mathcal{D}=\mathbb{R}_{++}^n$。
2. Slater 条件：$\exists x>0\ \text{s.t.}\ Ax < b,\; \mathbf{1}^\top x = 1$。
3. 弱化 Slater 条件（因 $Ax\le b$ 仿射）：$\exists x>0\ \text{s.t.}\ Ax \le b,\; \mathbf{1}^\top x = 1$。
4. **强对偶性成立**：凸优化问题且满足弱化 Slater 条件。

### 习题 2.4（非负约束二次问题的 KKT 求解）

1. KKT：$x_1,x_2\ge 0$；$\lambda_1,\lambda_2\ge 0$；$\lambda_1 x_1=0, \lambda_2 x_2=0$；$2(x_1-1)-\lambda_1=0,\; 2(x_2+2)-\lambda_2=0$。
2. 唯一最优解 $x^*=(1,0)^\top$（最优值 $4$）。
3. 最优乘子 $\lambda^*=(0,4)^\top$。
4. 验证：$\lambda_1^*(-x_1^*)=0\times(-1)=0,\; \lambda_2^*(-x_2^*)=4\times 0=0$，成立。

---

## 第三章：无约束优化算法

### 习题 3.1（正定二次函数的精确线搜索）

1. $\phi(\alpha) = f(x^k) + \alpha\nabla f(x^k)^\top d^k + \frac{1}{2}\alpha^2(d^k)^\top Q d^k$。
2. $\phi'(\alpha) = \nabla f(x^k)^\top d^k + \alpha(d^k)^\top Q d^k$。
3. 因 $Q\succ 0$，$\phi''(\alpha) = (d^k)^\top Q d^k > 0$，令 $\phi'(\alpha_k)=0$ 得 $\alpha_k = -\frac{\nabla f(x^k)^\top d^k}{(d^k)^\top Q d^k}$。
4. $d^k = -\nabla f(x^k)$ 时，$\alpha_k = \frac{\|\nabla f(x^k)\|_2^2}{\nabla f(x^k)^\top Q \nabla f(x^k)}$。
5. 非最优点时 $\nabla f(x^k)\neq 0$，分子 $>0$ 且因 $Q\succ 0$ 分母 $>0$，故 $\alpha_k > 0$。

### 习题 3.2（Armijo 回退法及其收敛性质）

1. 伪代码：初始化 $\alpha \leftarrow \alpha_{\max}$；`while` $f_0(x^k+\alpha d^k) > f_0(x^k) + c_1\alpha\nabla f_0(x^k)^\top d^k$ `do` $\alpha \leftarrow \gamma\alpha$ `end while`；返回 $\alpha_k=\alpha$。
2. 步长过大易越过谷底，按比例 $\gamma\in(0,1)$ 几何缩减兼顾快速进入满足区与步长不过小。
3. 由一阶 Taylor 展开 $f_0(x^k+\alpha d^k)-f_0(x^k)-c_1\alpha\nabla f_0(x^k)^\top d^k = \alpha[(1-c_1)\nabla f_0(x^k)^\top d^k + o(\alpha)/\alpha]$，存在 $\bar{\alpha}>0$ 使 $(0,\bar{\alpha}]$ 全满足，由 $\gamma^j\alpha_{\max}\to 0^+$ 知有限步 $m$ 内必终止。
4. $\alpha=0$ 时 $x^{k+1}=x^k$ 迭代停滞、函数值不下降。
5. 防止浮点舍入误差、方向噪声或病态问题导致死循环或下溢为 $0$。

### 习题 3.3（梯度下降法的二次近似解释）

1. & 2. $m_k(x)$ 强凸（$\nabla^2 m_k = \frac{1}{\alpha}I \succ 0$），令 $\nabla m_k(x)=0$ 得唯一极小点 $x^{k+1} = x^k - \alpha\nabla f_0(x^k)$，极小值 $f_0(x^k) - \frac{\alpha}{2}\|\nabla f_0(x^k)\|_2^2$。
3. 曲率为 $1/\alpha$：$\alpha$ 越小越陡峭保守，$\alpha$ 越大越平缓步幅大。
4. $\alpha$ 过大（如 $>1/L$，尤其 $\ge 2/L$）使模型不再是全局上界，导致越过最优点、震荡甚至发散。
5. 不可微点梯度不存在且无光滑二次上界，需改用次梯度法、邻近梯度法（PGM）或邻近点算法（PPA）。

### 习题 3.4（$L$-光滑单侧上界的四个等价条件）

令 $g(x) = \frac{L}{2}\|x\|_2^2 - f_0(x)$，利用恒等式 $g(y) - g(x) - \langle\nabla g(x), y-x\rangle = \frac{L}{2}\|y-x\|_2^2 - (f_0(y)-f_0(x)-\langle\nabla f_0(x), y-x\rangle)$：
- **(4) $\Rightarrow$ (3)**：$g$ 凸的一阶条件即 (3)；
- **(3) $\Rightarrow$ (2)**：交换 $x, y$ 相加即得 (2)；
- **(2) $\Rightarrow$ (3)**：沿线段 $x+t(y-x)$ 用微积分基本定理积分 $\int_0^1 \frac{1}{t}\langle\nabla f_0(x+t(y-x))-\nabla f_0(x), t(y-x)\rangle dt \le \frac{L}{2}\|x-y\|_2^2$；
- **(3) $\Rightarrow$ (4)**：一阶条件加权组合得 $g$ 凸；
- **(4) $\iff$ (1)**（$f_0\in C^2$）：$g$ 凸 $\iff \nabla^2 g = LI - \nabla^2 f_0 \succeq 0 \iff \nabla^2 f_0 \preceq LI$。全程无需假设 $f_0$ 凸。$\square$

---

## 第四章：约束优化算法

### 习题 4.1（约束优化与无约束算法的本质差异）

1. 无约束算法不感知可行域 $\mathcal{X}$，易越界产生不可行解，且 $\nabla f_0=0$ 准则与边界最优不匹配。
2. $-\nabla f_0(x^k)$ 指向 $\mathcal{X}$ 外部时，任意 $\alpha_k > 0$ 都会使 $x^{k+1} \notin \mathcal{X}$。
3. 约束最优只要求对可行方向 $d$ 满足 $\nabla f_0(x^*)^\top d \ge 0$，边界处负梯度指向不可行区时梯度可非零。
4. 一维例 $\min (x-2)^2\;\text{s.t.}\; x\in[0,1]$，最优点 $x^*=1$ 在边界，$f_0'(1)=-2\neq 0$；二维例 $\min (x_1-2)^2+(x_2+1)^2\;\text{s.t.}\; x_1,x_2\ge 0$，最优点 $(2,0)^\top$。
5. 算法须在“降目标”与“满足多样复杂约束”间权衡，约束处理机制决定收敛性、稳定性与复杂度。

### 习题 4.2（等式约束的变量消去法与罚函数法）

1. 线性等式 $Ax=b$（行满秩）及少数可全局显式解析解出的简单非线性等式约束（隐函数定理雅可比子矩阵非奇异）。
2. 例：$\min x_1^2+2x_2^2\;\text{s.t.}\; x_1+x_2=1 \implies \min_{x_1} 3x_1^2-4x_1+2$，解得 $(2/3, 1/3)$。
3. 一般非线性方程无闭式解、多分支局部性、破坏凸性与稀疏性、高维消元数值不稳定。
4. 二次罚函数法：构造 $P_E(x,\sigma)=f_0(x)+\frac{\sigma}{2}\sum_i h_i(x)^2$；迭代求解无约束子问题 $x^{k+1}=\arg\min_x P_E(x,\sigma_k)$ 并按 $\sigma_{k+1}=\rho\sigma_k$（$\rho>1$）增大罚因子直至收敛。
5. 变量消去法适用线性/简单显式等式、全程严格可行但易破坏稀疏性；罚函数法通用性强（支持非线性与不等式）、外点逼近但 $\sigma_k\to\infty$ 时易病态。

### 习题 4.3（增广拉格朗日函数的构造与对比）

1. Lagrange 函数：$L(x,\lambda) = f_0(x) + \sum_{i=1}^p \lambda_i h_i(x)$。
2. 二次罚函数：$P_E(x,\sigma) = f_0(x) + \frac{\sigma}{2}\sum_{i=1}^p |h_i(x)|^2$。
3. 增广拉格朗日函数：$L_\sigma(x,\lambda) = f_0(x) + \sum_{i=1}^p \lambda_i h_i(x) + \frac{\sigma}{2}\sum_{i=1}^p |h_i(x)|^2$。
4. 组合意义：表达式上 $L_\sigma = L + \text{二次罚项} = P_E + \text{乘子线性项}$；本质上是等价问题 $\min \{f_0(x)+\frac{\sigma}{2}\sum |h_i(x)|^2\}\;\text{s.t.}\; h_i(x)=0$ 的普通 Lagrange 函数，不改最优解而改善局部凸性。
5. 与 $P_E(x,\sigma)$ 的差别：$L_\sigma$ 引入了对偶乘子 $\lambda$，驻点条件中乘子项承担主要对偶平衡，无需 $\sigma_k\to+\infty$ 即可精确收敛，避免了二次罚函数法的严重病态问题。

### 习题 4.4（增广拉格朗日函数法 ALM 的原理分析）

1. $x$-子问题含义：固定当前乘子估计 $\lambda^k$ 与罚因子 $\sigma_k$，通过求解无约束子问题 $\min_x L_{\sigma_k}(x,\lambda^k)$ 更新原变量，兼顾目标下降、对偶平衡与约束惩罚。
2. 乘子更新来源：由子问题一阶条件 $\nabla f_0(x^{k+1}) + \sum_i (\lambda_i^k + \sigma_k h_i(x^{k+1}))\nabla h_i(x^{k+1}) = 0$ 对比原问题 KKT 稳定性条件自然得到（亦等价于对增广对偶函数做步长 $\sigma_k$ 的对偶梯度上升）。
3. 近似 $\lambda_i^*$ 原因：当 $x^{k+1} \to x^*$ 且满足 LICQ 约束规范时，KKT 稳定性方程的乘子唯一，故 $\nabla h_i(x^{k+1})$ 的系数 $\lambda_i^k + \sigma_k h_i(x^{k+1})$ 必逼近 $\lambda_i^*$。
4. 减弱对 $\sigma_k\to+\infty$ 依赖原因：二次罚函数法须靠 $\sigma_k h_i(x^{k+1}) \to \lambda_i^* \neq 0$，故必推 $\sigma_k \to +\infty$；ALM 中因 $\lambda_i^k \to \lambda_i^*$，即使 $\sigma_k$ 保持有限常数，仍可同时实现 $h_i(x^{k+1})\to 0$ 与总系数收敛到 $\lambda_i^*$。
5. 当 $\lambda^k = 0$ 时：$L_{\sigma_k}(x, 0) = P_E(x, \sigma_k)$，ALM 子问题完全退化为二次罚函数法子问题。

---

## 第五章：随机优化算法

### 习题 5.1（随机优化应用建模与随机性来源）

以机器学习带 $\ell_2$ 正则逻辑回归的总体风险最小化为例：

$$
\min_{x \in \mathbb{R}^d} \; f(x) := \mathbb{E}_{(a,b)\sim\mathcal{P}}\left[\log(1 + e^{-b\,a^\top x})\right] + \frac{\lambda}{2}\|x\|_2^2.
$$

随机性来源：(1) 总体数据分布 $\mathcal{P}$ 未知、只能观测有限随机样本；(2) 大规模优化中算法每步随机抽取小批量样本估计梯度引入抽样方差；(3) 特征采集与标签中的观测噪声。

### 习题 5.2（样本平均近似 SAA 与随机近似 SA 的比较）

- **SAA（优化前 / 建模阶段一次性使用样本）**：先抽取固定样本集 $\xi_1,\dots,\xi_N$ 构造确定性替代问题 $\min_x \frac{1}{N}\sum_{i=1}^N F(x;\xi_i)$，再用确定性优化算法求解。适合离线样本、高精度或复杂约束问题，但 $N$ 极大时单步代价高。
- **SA（优化中 / 每步迭代动态使用样本）**：每步在线抽样 $\xi_k$ 构造随机梯度直接更新 $x_{k+1} = x_k - \alpha_k g(x_k;\xi_k)$。内存与单步开销极低，适合大规模流式/深度学习/黑盒仿真场景，收敛受步长与梯度方差控制。

### 习题 5.3（具体算法的 Oracle 类型、精度标准与复杂度计数）

以求解 $L$-光滑非凸问题的 **Mini-batch SGD**（$K$ 轮、每轮 $B$ 个独立样本）为例：
1. **Oracle 类型**：随机一阶 Oracle（SFO），给定 $(x_k, \xi_{k,j})$ 返回条件无偏且方差有界（$\le \sigma^2$）的单样本梯度 $\nabla F(x_k;\xi_{k,j})$，小批量均值方差为 $\sigma^2/B$。
2. **精度标准**：非凸一阶期望近似稳定点 $\mathbb{E}\|\nabla f(x_R)\|^2 \le \varepsilon^2$（$x_R$ 从 $\{x_0,\dots,x_{K-1}\}$ 均匀随机抽取；凸/强凸情形改用 $\mathbb{E}[f(x_R)-f^*]\le\varepsilon$）。
3. **复杂度计数**：迭代复杂度为 $K$；总样本复杂度与总 SFO 调用次数均为 $KB$（对 $L$-光滑非凸目标，取适当步长达到 $\varepsilon$-近似稳定点的总 SFO 复杂度为 $\mathcal{O}\left(\frac{BL\Delta}{\varepsilon^2} + \frac{L\Delta\sigma^2}{\varepsilon^4}\right)$）。

### 习题 5.4（SGD 光滑性平均梯度范数平方界推导）

设 $f$ 为 $L$-光滑函数且有下界 $f_{\inf}$，$\Delta = f(x_0) - f_{\inf}$，迭代 $x_{k+1} = x_k - \alpha g_k$（$0 < \alpha \le 1/L$），随机梯度满足 $\mathbb{E}[g_k \mid \mathcal{F}_k] = \nabla f(x_k)$ 与 $\mathbb{E}[\|g_k - \nabla f(x_k)\|^2 \mid \mathcal{F}_k] \le \sigma^2$：

1. 由下降引理：$f(x_{k+1}) \le f(x_k) - \alpha\langle\nabla f(x_k), g_k\rangle + \frac{L\alpha^2}{2}\|g_k\|^2$。
2. 由条件无偏与方差界：$\mathbb{E}[\|g_k\|^2 \mid \mathcal{F}_k] = \|\nabla f(x_k)\|^2 + \mathbb{E}[\|g_k - \nabla f(x_k)\|^2 \mid \mathcal{F}_k] \le \|\nabla f(x_k)\|^2 + \sigma^2$。
3. 取条件期望并利用 $0 < \alpha \le 1/L \implies 1 - \frac{L\alpha}{2} \ge \frac{1}{2}$：

$$
\mathbb{E}[f(x_{k+1}) \mid \mathcal{F}_k]
\le f(x_k) - \alpha\left(1 - \frac{L\alpha}{2}\right)\|\nabla f(x_k)\|^2 + \frac{L\alpha^2}{2}\sigma^2
\le f(x_k) - \frac{\alpha}{2}\|\nabla f(x_k)\|^2 + \frac{L\alpha^2}{2}\sigma^2.
$$

4. 取全期望、移项并对 $k=0,\dots,K-1$ 望远镜求和，结合 $\mathbb{E}[f(x_K)] \ge f_{\inf}$：

$$
\frac{\alpha}{2}\sum_{k=0}^{K-1}\mathbb{E}\|\nabla f(x_k)\|^2
\le f(x_0) - \mathbb{E}[f(x_K)] + \frac{KL\alpha^2}{2}\sigma^2
\le \Delta + \frac{KL\alpha^2}{2}\sigma^2.
$$

5. 两端同乘 $\frac{2}{\alpha K}$ 得 $\dfrac{1}{K}\sum_{k=0}^{K-1}\mathbb{E}\|\nabla f(x_k)\|^2 \le \dfrac{2\Delta}{\alpha K} + L\alpha\sigma^2$。$\square$
