# Lecture 04：模型非线性化、过拟合与正则化 (Model Non-linearization, Overfitting & Regularization)

> **课程信息**：中山大学《机器学习》（Machine Learning）｜授课教师：苏勤亮（Qinliang Su）｜原课件：[`Lecture4-Model Non-linearization, Overfitting & Regularization.pdf`](../课件/苏勤亮PPT/Lecture4-Model%20Non-linearization,%20Overfitting%20%26%20Regularization.pdf)｜日期：`9/26/24`｜总页数：`24` 页

## 课程大纲 (Outline) `[P.1-2]`

1. 模型非线性化 (Model Non-linearization)
2. 过拟合 (Overfitting)
3. 模型选择 (Model Selection)
4. 正则化 (Regularization)

---

## 一、模型非线性化 (Model Non-linearization)

### 1.1 引言 (Introduction) `[P.3-4]`

- **线性回归 (Linear regression)** 只能建模输入 $\boldsymbol{x}$ 与输出 $y$ 之间的线性关系 `[P.3]`：

![一阶多项式（线性回归）拟合散点](assets/Lecture04/p03_order1_poly.png)
*图：一阶多项式（Order 1 polynomial）仅能拟合线性关系 `[P.3]`*

- 对于**线性分类器 (Linear classifiers)**，其**决策边界 (Decision boundary)** 也只能是线性的 `[P.3]`：

![线性分类器的直线决策边界](assets/Lecture04/p03_linear_boundary.png)
*图：线性分类器在二维特征空间 $(x_1, x_2)$ 中的直线决策边界 `[P.3]`*

- 对于更复杂的任务，模型应当具备捕获以下特征的能力 `[P.4]`：
  - **非线性输入-输出关系 (Nonlinear input-output relation)**：

![三阶多项式拟合非线性关系](assets/Lecture04/p04_order3_poly.png)
*图：三阶多项式（Order 3 polynomial）拟合非线性输入-输出关系 `[P.4]`*

  - **非线性决策边界 (Nonlinear decision boundaries)**：

![圆形非线性决策边界示意](assets/Lecture04/p04_nonlinear_boundary.png)
*图：二维特征空间中的圆形非线性决策边界 `[P.4]`*

> **原课件注**：第 4 页下方圆形决策边界图中，纵轴底部误重复标注了 $x_2$（与顶部箭头标注的是同一条纵轴 $x_2$）。

### 1.2 核心思路：通过基函数实现非线性化 (Non-linearization via Basis Functions) `[P.5-7]`

- **核心问题**：如何构建具备非线性建模能力的模型？ `[P.5]`
- **基本思想**：利用**基函数 (Basis functions)** 对线性模型进行非线性化，例如： `[P.5]`

$$
[x] \longrightarrow [x, x^2, x^3]
$$

- **多项式特征变换** `[P.6]`：通过多项式将单个特征扩展为 3 个特征：

$$
[x] \longrightarrow [x, x^2, x^3]
$$

  - 使用**原始特征**的模型：

$$
f(x) = w_0 + w_1 x = [1, x]\boldsymbol{w}
$$

  - 使用**扩展特征**的模型（其中 $\boldsymbol{\phi}(x)$ 为包含常数项 $1$ 的行向量 $[1, x, x^2, x^3]$）：

$$
f(x) = w_0 + w_1 x + w_2 x^2 + w_3 x^3 = \boldsymbol{\phi}(x)\boldsymbol{w}
$$

![一阶多项式与三阶多项式拟合对比](assets/Lecture04/p06_poly_compare.png)
*图：原始特征（一阶多项式，左）与多项式扩展特征（三阶多项式，右）的拟合效果对比 `[P.6]`*

- **一般形式的基函数变换** `[P.7]`：

$$
[x_1, x_2, \cdots, x_m] \longrightarrow [\phi_1(\boldsymbol{x}), \phi_2(\boldsymbol{x}), \cdots, \phi_n(\boldsymbol{x})] \triangleq \boldsymbol{\phi}(\boldsymbol{x})
$$

  其中每个分量 $\phi_k(\boldsymbol{x})$ 称为**基函数 (Basis function)**，它可以是任意能够构造有意义特征的函数，例如：

$$
\sqrt{x}, \quad \log x, \quad \frac{1}{x}, \quad x_1 + x_2, \quad x_1 - x_2, \quad x_1 x_2
$$

- 非线性化后的模型写为：

$$
f(\boldsymbol{x}) = \boldsymbol{\phi}(\boldsymbol{x})\boldsymbol{w}
$$

  该模型称为**基函数模型 (Basis function model)**。

> **核心结论** `[P.7]`：基函数模型关于输入 $\boldsymbol{x}$ 是**非线性**的，但关于模型参数 $\boldsymbol{w}$ **仍然是线性**的。

### 1.3 基函数回归与分类的求解 `[P.8-9]`

#### 回归任务 `[P.8]`

使用非线性变换后的特征 $\boldsymbol{\phi}(\boldsymbol{x})$ 时，回归任务的最优模型参数 $\boldsymbol{w}^*$ 通过最小化如下损失函数获得：

$$
L(\boldsymbol{w}) = \frac{1}{N} \left\|\boldsymbol{\Phi}(\boldsymbol{X})\boldsymbol{w} - \boldsymbol{y}\right\|^2
$$

其中设计矩阵 $\boldsymbol{\Phi}(\boldsymbol{X})$ 定义为：

$$
\boldsymbol{\Phi}(\boldsymbol{X}) \triangleq \begin{bmatrix} \boldsymbol{\phi}(\boldsymbol{x}^{(1)}) \\ \vdots \\ \boldsymbol{\phi}(\boldsymbol{x}^{(N)}) \end{bmatrix}
$$

简记 $\boldsymbol{\Phi} = \boldsymbol{\Phi}(\boldsymbol{X})$，最优模型参数 $\boldsymbol{w}^*$ 的闭式解 (Closed-form solution) 为：

$$
\boldsymbol{w}^* = (\boldsymbol{\Phi}^T \boldsymbol{\Phi})^{-1} \boldsymbol{\Phi}^T \boldsymbol{y}
$$

> **核心结论** `[P.8]`：求解形式与线性回归完全相同，**只是将 $\boldsymbol{X}$ 替换为 $\boldsymbol{\Phi}$**。

此外，也可以采用数值方法（例如**梯度下降 (Gradient descent)**）来求取最优解。

#### 分类任务 `[P.9]`

使用基函数进行多分类时，**交叉熵损失 (Cross-entropy loss)** 变为：

$$
L(\boldsymbol{W}) = -\frac{1}{N} \sum_{\ell=1}^N \sum_{k=1}^K y_k^{(\ell)} \log\left[\operatorname{softmax}_k\left(\boldsymbol{\phi}(\boldsymbol{x}^{(\ell)})\boldsymbol{W}\right)\right]
$$

最优参数矩阵 $\boldsymbol{W}^*$ 无法写出闭式解，只能通过数值方法求得。将 $\boldsymbol{\phi}(\boldsymbol{x}^{(\ell)})$ 简记为 $\boldsymbol{\phi}^{(\ell)}$，可推导出损失函数关于第 $j$ 类权重向量 $\boldsymbol{w}_j$ 的梯度为：

$$
\frac{\partial L(\boldsymbol{W})}{\partial \boldsymbol{w}_j} = \frac{1}{N} \sum_{\ell=1}^N \left(\operatorname{softmax}_j\left(\boldsymbol{\phi}^{(\ell)}\boldsymbol{W}\right) - y_j^{(\ell)}\right) \boldsymbol{\phi}^{(\ell)T}
$$

> **核心结论** `[P.9]`：形式与多分类逻辑回归 (Multi-class logistic regression) 完全相同，**只是将 $\boldsymbol{x}^{(\ell)}$ 替换为 $\boldsymbol{\phi}^{(\ell)}$**。

---

## 二、过拟合 (Overfitting) `[P.10]`

### 2.1 高阶模型与泛化能力 `[P.11-12]`

- 更高维的特征 $\boldsymbol{\phi}(\boldsymbol{x})$ 往往能够**更好地拟合训练数据** `[P.11]`：

![1阶、3阶与5阶多项式拟合训练数据对比](assets/Lecture04/p11_poly_orders.png)
*图：不同阶数多项式（1 阶、3 阶、5 阶）对同一组训练样本（红点）的拟合情况 `[P.11]`*

- **思考**：哪一个模型更好？
- **从拟合训练数据的角度看**，模型阶数越高，拟合效果显然看起来越好 `[P.11]`。
- **但是**，高阶模型在**测试数据上可能表现很差** `[P.12]`：

![高阶模型在测试数据上表现较差](assets/Lecture04/p12_overfitting_test.png)
*图：高阶多项式虽然几乎精确穿过全部训练点（红点），但剧烈振荡使其偏离未见过的测试点（绿点） `[P.12]`*

![训练误差与测试误差随多项式阶数的变化](assets/Lecture04/p12_train_vs_test_error.png)
*图：训练误差（红线）与测试误差（绿线）随多项式阶数变化的均方误差 (Mean squared error) 曲线 `[P.12]`*

> **核心定义** `[P.12]`：模型在未见过的数据上表现良好的能力，称为模型的**泛化能力 (Generalization ability)**。

> **原课件注**：第 12 页右图横轴阶数 0~5 上，1 阶处的测试误差最低（约 7），随后随阶数上升而单调增大；该图仅作“训练误差持续下降而测试误差先降后升”这一现象的示意，与左图具体样本点的拟合曲线数值并非一一对应计算。

### 2.2 模型复杂度 (Model Complexity) `[P.13]`

- 每个模型都对应着一定程度的**模型复杂度 (Model complexity)**。
- 目前很难给出一个精确的数学表达式来刻画模型复杂度。
- 一般而言，模型复杂度取决于参数数量：**参数越多，模型越复杂**。
- 为了使模型表现良好，我们应当在**模型复杂度**与**表征能力 (Representational ability)** 之间取得**平衡**。

---

## 三、模型选择 (Model Selection) `[P.14]`

### 3.1 模型选择问题定义 `[P.15]`

- **模型选择 (Model selection)**：给定一组候选模型 $\{\mathcal{M}_1, \cdots, \mathcal{M}_m\}$，选出在**未见过的测试数据上表现最好**的那个模型。
- 候选模型既可以是同一类型的（例如不同阶数的多项式），也可以是不同类型的。

> **核心准则** `[P.15]`：**不能依据模型在训练数据上的表现来选择模型。**

![1阶、3阶与5阶候选模型对比](assets/Lecture04/p11_poly_orders.png)
*图：不同阶数多项式构成的候选模型集合示意图（与第 11 页同图） `[P.15]`*

### 3.2 验证集与留出法 (Validation Set / Hold-out Method) `[P.16-17]`

- 从训练数据中预留一部分（通常为 $20\% \sim 30\%$）作为**验证集 (Validation set)**，剩余部分作为实际用于训练的数据 `[P.16]`：

![训练集与留出验证集划分示意图](assets/Lecture04/p16_validation_split.png)
*图：将全部可用训练样本（`all the examples`）划分为训练集（黄色）与留出/验证集（绿色） `[P.16]`*

> **核心准则** `[P.16]`：训练集和验证集**都不能包含测试样本 (testing examples)**。

- **思考**：验证集不能太小，为什么？
  - *提示*：验证集样本过少会导致性能评估结果的随机波动（方差）过大，无法可靠反映模型在未见数据上的真实泛化性能。
- **操作流程** `[P.16]`：
  1. 在训练集上训练各候选模型，同时在留出的验证集上评估模型性能。
  2. 选择在验证集上表现最佳的模型。

- 训练集与验证集上的**预测误差 (Predictive Error)** 随模型复杂度的典型变化曲线如下 `[P.17]`：

![预测误差随模型复杂度变化的欠拟合与过拟合区间](assets/Lecture04/p17_complexity_curve.png)
*图：训练误差（橙线）与验证误差（绿线）随模型复杂度的变化及欠拟合、理想区间与过拟合划分 `[P.17]`*

- **诊断判据** `[P.17]`：
  - 若随着模型复杂度增加，验证误差**下降**，说明模型处于**欠拟合 (Underfitting)** 状态。
  - 否则（验证误差开始上升），说明模型处于**过拟合 (Overfitting)** 状态。

### 3.3 交叉验证 (Cross-Validation) `[P.18]`

- **普通验证法（留出法）的问题**：训练数据往往十分稀缺；如果预留较大比例用于验证，就会导致用于训练的样本数量不足。
- **折中方案——$K$ 折交叉验证 ($K$-fold cross-validation)**：
  1. 将整个训练数据集**均等划分**为 $K$ 个子集。
  2. 在其中 $(K - 1)$ 个子集上训练模型，在剩余的 1 个子集上进行评估。
  3. 将上述步骤重复 $K$ 次，每次选用不同的子集作为验证集（实践中通常取 $K$ 次验证误差的平均值作为最终评估分数）。

![4折交叉验证示意图](assets/Lecture04/p18_kfold_cv.png)
*图：$K=4$ 时的 $K$ 折交叉验证流程（`run 1`～`run 4`），红色块代表该轮的验证子集，白色块代表训练子集 `[P.18]`*

### 3.4 信息准则 (Information Criteria) `[P.19]`

- **赤池信息准则 (Akaike Information Criterion, AIC)**：

$$
\mathrm{AIC} = 2M - 2\log(\mathcal{L})
$$

  - $M$：模型参数的数量。
  - $\mathcal{L}$：似然函数值（原课件注释将其称作对数似然 `log-likelihood`，详见下方注记）。

- **贝叶斯信息准则 (Bayesian Information Criterion, BIC)**：

$$
\mathrm{BIC} = M\log N - 2\log(\mathcal{L})
$$

  - $N$：训练数据样本的数量。

> **原课件注**：第 19 页存在三处细微笔误/记号不一致：
> 1. 英文名称拼写为复数 `Criteria`（标准术语为单数 `Criterion`）；
> 2. BIC 公式左侧误写为 $\mathrm{AIC} = M\log N - 2\log(\mathcal{L})$，本文已更正为 $\mathrm{BIC}$；
> 3. 正文文字将 $\mathcal{L}$ 解释为“对数似然 (`log-likelihood`)”，但公式中又写作 $-2\log(\mathcal{L})$；严格而言，标准定义下 $\mathcal{L}$ 为最大似然值，而 $\log(\mathcal{L})$ 才是最大对数似然。

> **适用范围限制** `[P.19]`：由于需要计算对数似然，信息准则**只能用于概率模型 (probabilistic models)**。

---

## 四、正则化 (Regularization) `[P.20]`

### 4.1 $L_2$ 正则化 ($L_2$ Regularization) `[P.21-22]`

- 除了拟合训练数据之外，还可以在目标函数中对参数施加一定的**先验偏好 (prior preferences)**，例如 `[P.21]`：

$$
\tilde{L}(\boldsymbol{w}) = L(\boldsymbol{w}) + \lambda \|\boldsymbol{w}\|_2^2
$$

  - $L(\boldsymbol{w})$：原始的回归或分类损失函数；
  - $\|\boldsymbol{w}\|_2 = \left(\sum_{k=1}^K w_k^2\right)^{\frac{1}{2}}$：**$L_2$ 范数 ($L_2$ norm)**；
  - $\lambda$：控制 $\|\boldsymbol{w}\|^2$ 影响程度的**超参数 (hyper-parameter)**。

  上述方法称为 **$L_2$ 正则化 ($L_2$ regularization)**。

- **$L_2$ 正则化的性质** `[P.21]`：
  - 倾向于将模型参数向零**收缩 (shrink)**。
  - $\lambda$ 越大，对参数 $\boldsymbol{w}$ 取小值的偏好越强。

- **正则化效果可视化** `[P.22]`：

  - 无正则化 (`No regularization`)：

![无正则化时1阶、3阶与5阶多项式拟合表现](assets/Lecture04/p22_no_reg.png)
*图：无正则化时 1 阶、3 阶与 5 阶多项式在训练点（红）与测试点（绿）上的拟合情况 `[P.22]`*

  - 施加 $L_2$ 正则化（$\lambda = 1$）：

![L2正则化lambda=1时多项式拟合表现](assets/Lecture04/p22_l2_reg.png)
*图：施加 $L_2$ 正则化（$\lambda = 1$）后，对应 1 阶、3 阶与 5 阶模型的拟合曲线显著平滑，有效抑制了过拟合 `[P.22]`*

> **原课件注**：第 22 页“无正则化”一行中图（标注 `3-order`）的曲线形态与第 11、15 页中图（同样标注 `3-order`）存在差异，且下方 $\lambda = 1$ 一行的三个子图省略了底部阶数文字（自左向右分别对应 1 阶、3 阶、5 阶）。

### 4.2 $L_1$ 正则化 ($L_1$ Regularization) 与几何解释 `[P.23-24]`

- 另一种广泛使用的正则化方法是 **$L_1$ 正则化 ($L_1$ regularization)** `[P.23]`：

$$
\tilde{L}(\boldsymbol{w}) = L(\boldsymbol{w}) + \lambda \|\boldsymbol{w}\|_1
$$

  其中 **$L_1$ 范数 ($L_1$ norm)** 定义为：

$$
\|\boldsymbol{w}\|_1 \triangleq \sum_{k=1}^K |w_k|
$$

- **$L_2$ 范数与 $L_1$ 范数的等高线** `[P.23]`：

![二维平面上L2范数圆形与L1范数菱形等高线](assets/Lecture04/p23_l1_l2_contours.png)
*图：二维参数空间中 $L_2$ 范数（圆形，左）与 $L_1$ 范数（菱形，右）的等高线对比 `[P.23]`*

- **$L_1$ 正则化的稀疏性** `[P.24]`：
  - 与 $L_2$ 正则化相似，$L_1$ 正则化同样偏好较小的模型参数值。
  - 但 $L_1$ 正则化往往会产生 $\boldsymbol{w}$ 的**稀疏解 (sparse solutions)**，即 $\boldsymbol{w}$ 中许多元素恰好为零。

![L2与L1正则化约束优化的几何对比图](assets/Lecture04/p24_l2_l1_geometry.png)
*图：二维参数空间中 $L_2$（左）与 $L_1$（右）正则化最小化问题的几何解释 `[P.24]`*

  - **图解说明** `[P.24]`：
    - 蓝色椭圆族表示原始数据项（损失函数）的等高线，其中心点对应无约束极小解（通常所有参数分量非零）。
    - 红色阴影区域分别表示 $L_2$（圆形）和 $L_1$（菱形）正则化约束域，原点处正则项最小。
    - 综合目标的最优估计 $\hat{\underline{\theta}}$ 出现在蓝色等高线扩大后与红色约束区域的首次相切/相交处：
      - 左图（$L_2$ 范数）：圆形边界光滑，切点一般不落在坐标轴上，参数变小但通常仍非零；
      - 右图（$L_1$ 范数）：菱形具有位于坐标轴上的尖角顶点，等高线更容易先在顶点处与之相交，使部分参数分量（如图中 $\theta_1$）恰好为零，从而得到稀疏解。

> **原课件注**：第 24 页插图引自其他教材，参数记号由正文的 $\boldsymbol{w}$ 变为 $\underline{\theta}$（正则化最优估计记为 $\hat{\underline{\theta}}$，坐标轴分量记为 $\theta_0, \theta_1$）。

---

## 本讲知识速查表（整理自 `[P.3-24]`）

| 主题 | 核心公式 / 判据 | 关键结论 / 适用条件 |
| :--- | :--- | :--- |
| **基函数模型** `[P.7-9]` | $f(\boldsymbol{x}) = \boldsymbol{\phi}(\boldsymbol{x})\boldsymbol{w}$；回归 $\boldsymbol{w}^* = (\boldsymbol{\Phi}^T\boldsymbol{\Phi})^{-1}\boldsymbol{\Phi}^T\boldsymbol{y}$ | 对输入 $\boldsymbol{x}$ 非线性，对参数 $\boldsymbol{w}$ 仍线性；分类仅需将 $\boldsymbol{x}^{(\ell)}$ 替换为 $\boldsymbol{\phi}^{(\ell)}$ |
| **过拟合与泛化** `[P.11-13]` | 比较训练误差与测试误差 | 模型复杂度过高时训练误差持续下降但测试误差上升，需平衡复杂度与表征能力 |
| **留出法 / 验证集** `[P.16-17]` | 预留 $20\% \sim 30\%$ 作为验证集 | 训练集与验证集均不能含测试样本；验证误差下降为欠拟合，上升为过拟合 |
| **$K$ 折交叉验证** `[P.18]` | 均分 $K$ 份，每次 $K-1$ 份训练、$1$ 份验证 | 缓解数据稀缺时验证集占用训练样本的问题 |
| **信息准则 (AIC / BIC)** `[P.19]` | $\mathrm{AIC} = 2M - 2\log(\mathcal{L})$；$\mathrm{BIC} = M\log N - 2\log(\mathcal{L})$ | 仅适用于可计算对数似然的概率模型 |
| **$L_2$ 正则化** `[P.21-22]` | $\tilde{L}(\boldsymbol{w}) = L(\boldsymbol{w}) + \lambda\|\boldsymbol{w}\|_2^2$ | 圆形约束域，倾向于将参数收缩至零附近，一般不产生稀疏解 |
| **$L_1$ 正则化** `[P.23-24]` | $\tilde{L}(\boldsymbol{w}) = L(\boldsymbol{w}) + \lambda\|\boldsymbol{w}\|_1$ | 菱形约束域，尖角位于坐标轴上，倾向于产生许多分量为零的稀疏解 |
