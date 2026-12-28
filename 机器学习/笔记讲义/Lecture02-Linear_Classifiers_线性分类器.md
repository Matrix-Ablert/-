# Lecture 02：线性分类器 (Linear Classifiers)

> **课程信息**：中山大学《机器学习》（Machine Learning）｜授课教师：苏勤亮（Qinliang Su）｜原课件：[`Lecture2-Linear Classifiers.pdf`](../课件/苏勤亮PPT/Lecture2-Linear%20Classifiers.pdf)｜日期：`9/19/24`｜总页数：`22` 页

## 课程大纲 (Outline) `[P.1-2]`

1. 二分类情形 (Two-class Case)
2. 多分类情形 (Multi-class Case)

---

## 一、二分类情形 (Two-class Case) `[P.2]`

### 1.1 典型应用示例 (Examples) `[P.3]`

分类问题在现实生活中十分常见，以下是四个典型应用场景：

- **图像类别分类 (Image category classification)**：例如区分图片中的对象是猫还是狗。

![图像类别分类示例：猫与狗](assets/Lecture02/p03_image_cls.png)
*图：图像类别分类示例（猫与狗） `[P.3]`*

- **垃圾邮件检测 (Spam e-mails detection)**：通过分类器将邮件自动分拣至收件箱（INBOX）或垃圾邮件箱（SPAM FOLDER）。

![垃圾邮件检测流程图](assets/Lecture02/p03_spam_detect.png)
*图：垃圾邮件检测流程示意图 `[P.3]`*

- **文档自动分类 (Document automatic categorization)**：将各类扫描文档自动归类为名片（Business Cards）、发票（Invoices）、收据（Receipts）等。

![文档自动分类流程图](assets/Lecture02/p03_doc_cat.png)
*图：文档自动分类流程示意图 `[P.3]`*

- **交易欺诈检测 (Transaction fraud detection)**：综合超额、高频交易、盗卡等风险规则或特征判断一笔银行卡交易是否通过（APPROVE）或拒绝（DENY）。

![交易欺诈检测流程图](assets/Lecture02/p03_fraud_detect.png)
*图：交易欺诈检测流程示意图 `[P.3]`*

### 1.2 逻辑回归 (Logistic Regression) `[P.4]`

- 在二分类任务中，目标变量（标签）的取值是离散的：**$y \in \{0, 1\}$**。
- 在线性回归中，模型输出 $f(\boldsymbol{x}) = \boldsymbol{x}\boldsymbol{w}$ 的取值范围为 **$[-\infty, +\infty]$**（严格开区间为 $(-\infty, +\infty)$）。

![线性回归拟合房价散点图](assets/Lecture02/p04_linear_reg_issue.png)
*图：线性回归示例——房屋面积（$\text{feet}^2$）与价格（千美元，Price \$ in 1000s）的连续拟合输出 `[P.4]`*

- 因此，线性回归的输出值与分类任务的目标取值**不兼容**。

### 1.3 Sigmoid / Logistic 函数 `[P.5]`

- 引入 **Sigmoid 函数（又称 Logistic 函数，Sigmoid / Logistic Function）**：

$$
\sigma(z) = \frac{1}{1 + e^{-z}}
$$

![Sigmoid 函数曲线](assets/Lecture02/p05_sigmoid_curve.png)
*图：Sigmoid / Logistic 函数曲线，当 $z=0$ 时 $\sigma(0)=0.5$ `[P.5]`*

- 对比线性回归与**逻辑回归 (Logistic Regression)** 的模型形式：

| 模型 | 表达式 | 输出值域 |
| :--- | :--- | :--- |
| 线性回归 (Linear Regression) | $f(\boldsymbol{x}) = \boldsymbol{x}\boldsymbol{w}$ | $[-\infty, +\infty]$ |
| 逻辑回归 (Logistic Regression) | $f(\boldsymbol{x}) = \sigma(\boldsymbol{x}\boldsymbol{w})$ | $[0, 1]$ |

- 通过套用 Sigmoid 函数，模型输出范围由 **$[-\infty, +\infty]$** 变换至 **$[0, 1]$**。

> **原课件注**：原课件将值域写作闭区间 $[-\infty, +\infty]$ 与 $[0, 1]$；严格数学意义上，由于 $e^{-z} > 0$，实数域上 $\sigma(z)$ 的准确值域为开区间 $(0, 1)$（仅在极限 $z \to \mp\infty$ 时趋近 $0$ 与 $1$）。

### 1.4 代价函数 (Cost Function) `[P.6]`

- **优化目标**：
  - 若真实标签（真实值）$y = 1$，希望 $f(\boldsymbol{x}) = \sigma(\boldsymbol{x}\boldsymbol{w})$ 尽量接近 $1$；
  - 若真实标签 $y = 0$，希望 $f(\boldsymbol{x}) = \sigma(\boldsymbol{x}\boldsymbol{w})$ 尽量接近 $0$。
- 为实现该目标，可仿照回归问题定义如下平方误差形式的**代价函数 (Cost function)**：

$$
L(\boldsymbol{w}) = (\sigma(\boldsymbol{x}\boldsymbol{w}) - y)^2
$$

### 1.5 交叉熵损失 (Cross-Entropy Loss) `[P.7]`

- 另一种做法是最小化如下分段损失函数：

$$
L(\boldsymbol{w}) = \begin{cases}
-\log(\sigma(\boldsymbol{x}\boldsymbol{w})), & \text{if } y = 1 \\
-\log(1 - \sigma(\boldsymbol{x}\boldsymbol{w})), & \text{if } y = 0
\end{cases}
$$

- 上述目标函数可等价合并写作：

$$
L(\boldsymbol{w}) = -y\log(\sigma(\boldsymbol{x}\boldsymbol{w})) - (1 - y)\log(1 - \sigma(\boldsymbol{x}\boldsymbol{w}))
$$

  - 若 $y = 1$，$L(\boldsymbol{w})$ 退化为 $L(\boldsymbol{w}) = -\log(\sigma(\boldsymbol{x}\boldsymbol{w}))$；
  - 否则，若 $y = 0$，$L(\boldsymbol{w})$ 退化为 $L(\boldsymbol{w}) = -\log(1 - \sigma(\boldsymbol{x}\boldsymbol{w}))$。

- 上述损失称为**交叉熵损失 (Cross-entropy loss)**。

### 1.6 代价函数对比：平方误差 vs 交叉熵 `[P.8]`

哪一种代价函数更好？对比二者表达式：

- **平方误差 (Squared error)**：$L(\boldsymbol{w}) = (\sigma(\boldsymbol{x}\boldsymbol{w}) - y)^2$
- **交叉熵 (Cross entropy)**：$L(\boldsymbol{w}) = -\big[y\log(\sigma(\boldsymbol{x}\boldsymbol{w})) + (1 - y)\log(1 - \sigma(\boldsymbol{x}\boldsymbol{w}))\big]$

> **原课件思考提示**：函数 $f(z) = \log(\sigma(z))$ 的形状是什么样的？
> *补充说明*：由 $f'(z) = 1 - \sigma(z)$ 及 $f''(z) = -\sigma(z)(1 - \sigma(z)) < 0$ 可知，$f(z) = \log(\sigma(z))$ 在 $\mathbb{R}$ 上单调递增且严格凹（形状类似负对数反射、向右逐渐平缓贴近 $0$）；因此 $-\log(\sigma(z))$ 严格凸，同理 $-\log(1 - \sigma(z))$ 也严格凸。

- 凸性对比：
  - **平方误差损失是非凸的 (non-convex)**（存在多个局部极小值）；
  - **交叉熵损失是凸的 (convex)**（具备良好凸性）。

![平方误差非凸损失曲线与交叉熵凸损失曲线对比](assets/Lecture02/p08_loss_convexity_compare.png)
*图：左为平方误差损失的非凸形状示意图，右为交叉熵损失的凸形状示意图 `[P.8]`*

> **核心结论**：**凸函数更容易优化**。

- 在下一讲中，还将从**精确建模 (accurate modeling)** 的角度进一步展现交叉熵损失的另一大优势。

### 1.7 梯度下降 (Gradient Descent) `[P.9]`

在包含 $N$ 个训练样本 $\{(\boldsymbol{x}^{(\ell)}, y^{(\ell)})\}_{\ell=1}^{N}$ 的数据集上取平均交叉熵损失后，交叉熵损失关于 $\boldsymbol{w}$ 的梯度为：

$$
\frac{\partial L(\boldsymbol{w})}{\partial \boldsymbol{w}} = \frac{1}{N}\sum_{\ell=1}^{N}\big[\sigma(\boldsymbol{x}^{(\ell)}\boldsymbol{w}) - y^{(\ell)}\big]\boldsymbol{x}^{(\ell)T}
$$

- （注：本讲中将样本特征 $\boldsymbol{x}^{(\ell)}$ 视为行向量、权重 $\boldsymbol{w}$ 视为列向量，故 $\boldsymbol{x}^{(\ell)}\boldsymbol{w}$ 为标量，$\boldsymbol{x}^{(\ell)T}$ 为列向量，与梯度 $\frac{\partial L(\boldsymbol{w})}{\partial \boldsymbol{w}}$ 维度一致。）
- 最优参数 $\boldsymbol{w}^*$ 理论上可通过求解 $\frac{\partial L(\boldsymbol{w})}{\partial \boldsymbol{w}} = 0$ 得到。但在此处，**解析解（闭式解）不存在**。
- 因此，只能求助于**数值方法 (numerical methods)**：
  - **梯度下降 (Gradient descent)**
  - **牛顿法 (Newton methods)**
  - **坐标下降法 (Coordinate descent)**
  - ……

> **原课件注**：原第 6–8 页以单个样本定义损失 $L(\boldsymbol{w})$，第 9 页起直接给出 $N$ 个样本平均损失对应的梯度；此外原第 9 页将 Coordinate descent 拼写为 `Coordinated descent`。

### 1.8 梯度下降的收敛性与误差驱动解释 `[P.10]`

- 由于交叉熵损失是凸函数，**梯度下降 (Gradient descent)** 迭代公式（其中 $r$ 为**学习率 / 步长 (Learning rate / Step size)**）：

$$
\boldsymbol{w}_{t+1} = \boldsymbol{w}_t - r \cdot \frac{\partial L(\boldsymbol{w})}{\partial \boldsymbol{w}}
$$

  **保证收敛至最优值 $\boldsymbol{w}^*$**。

> **原课件注**：严格书写时应标注梯度在当前参数点 $\boldsymbol{w}_t$ 处取值，即 $\left.\frac{\partial L(\boldsymbol{w})}{\partial \boldsymbol{w}}\right|_{\boldsymbol{w}=\boldsymbol{w}_t}$（正如本讲第 22 页多分类更新式所示）；原第 10 页简写为 $\frac{\partial L(\boldsymbol{w})}{\partial \boldsymbol{w}}$。

- 审视梯度表达式：

$$
\frac{\partial L(\boldsymbol{w})}{\partial \boldsymbol{w}} = \frac{1}{N}\sum_{\ell=1}^{N}\Big[\underbrace{\sigma(\boldsymbol{x}^{(\ell)}\boldsymbol{w}) - y^{(\ell)}}_{\text{预测误差 (prediction error)}}\Big]\boldsymbol{x}^{(\ell)T}
$$

- 可以看出，梯度下降始终致力于减小**预测误差 (prediction error)**：
  - 若 $y^{(\ell)} = 1$，算法驱动 $\sigma(\boldsymbol{x}^{(\ell)}\boldsymbol{w})$ 趋向于 $1$；
  - 若 $y^{(\ell)} = 0$，算法驱动 $\sigma(\boldsymbol{x}^{(\ell)}\boldsymbol{w})$ 趋向于 $0$。

### 1.9 决策边界 (Decision Boundary) `[P.11]`

- 样本被划分为类别 $1$ 和类别 $0$ 的判定规则如下：

$$
\hat{y} = \begin{cases}
1, & \text{if } \sigma(\boldsymbol{x}\boldsymbol{w}) \ge 0.5 \\
0, & \text{if } \sigma(\boldsymbol{x}\boldsymbol{w}) < 0.5
\end{cases}
$$

![Sigmoid 函数与 0.5 分类阈值示意图](assets/Lecture02/p11_sigmoid_threshold.png)
*图：Sigmoid 函数在 $z = 0$ 处取值为 $0.5$，构成二分类阈值 `[P.11]`*

- 上述规则等价于按线性得分 $\boldsymbol{x}\boldsymbol{w}$ 的符号进行分类：

$$
\hat{y} = \begin{cases}
1, & \text{if } \boldsymbol{x}\boldsymbol{w} \ge 0 \\
0, & \text{if } \boldsymbol{x}\boldsymbol{w} < 0
\end{cases}
$$

- **决策边界 (Decision boundary)** 由所有满足 **$\boldsymbol{x}\boldsymbol{w} = 0$** 的点 $\boldsymbol{x}$ 组成。

### 1.10 决策边界的几何意义 `[P.12]`

- 由于 $\boldsymbol{w}$ 是一个向量，所有满足 $\boldsymbol{x}\boldsymbol{w} = 0$ 的 $\boldsymbol{x}$ 构成**一个与 $\boldsymbol{w}$ 正交的空间**。

![二维特征空间中与权重向量 w 正交的直线决策边界](assets/Lecture02/p12_2d_boundary.png)
*图：二维情形下决策边界为与权重向量 $\boldsymbol{w}$ 正交的直线 `[P.12]`*

- 在**二维情形**下，该空间是一条**直线**；
- 在**三维情形**下，该空间是一个**平面**。

![三维特征空间中的两个平面决策边界示例](assets/Lecture02/p12_3d_planes.png)
*图：三维情形下决策边界为分离两类样本的平面示意图 `[P.12]`*

### 1.11 超平面与线性分类器的本质 `[P.13]`

- 对于固定的向量 $\boldsymbol{w} \in \mathbb{R}^K$，点集

$$
\boldsymbol{x} \in \{\boldsymbol{x} \mid \boldsymbol{x}\boldsymbol{w} = 0\}
$$

  构成一个 $(K-1)$ 维**超平面 (Hyperplane)**。（注：若特征 $\boldsymbol{x}$ 中增广了常数偏置项 $1$，则可表示一般仿射超平面；否则为过原点的线性子空间。）

- **超平面永远无法表示非线性决策边界 (nonlinear decision boundary)**，例如下图中的圆形分类边界：

![非线性圆形决策边界示例](assets/Lecture02/p13_nonlinear_boundary.png)
*图：线性超平面无法刻画的非线性（圆形）决策边界示例 `[P.13]`*

> **原课件注**：原图第 13 页纵轴正方向与负方向两端均标注为 $x_2$，下端按常规应为 $-x_2$ 或省略标注。

> **核心结论**：这正是逻辑回归被称为**线性分类器 (Linear Classifier)** 的原因。

---

## 二、多分类情形 (Multi-class Case) `[P.14]`

### 2.1 多分类任务与两类常用方法 `[P.15]`

- 许多实际应用包含超过 2 个类别，例如 10 类自然物体图像分类与 10 类手写数字识别（即经典的 CIFAR-10 与 MNIST 数据集示例）：

![10 类自然图像分类示例（CIFAR-10）](assets/Lecture02/p15_cifar10.png)
*图：多分类示例——10 类物体图像（airplane、automobile、bird、cat、deer、dog、frog、horse、ship、truck） `[P.15]`*

![10 类手写数字识别示例（MNIST）](assets/Lecture02/p15_mnist.png)
*图：多分类示例——10 类手写数字（Num: 0–9） `[P.15]`*

- 处理多分类问题的**两种常见方法**：
  1. **一对多 (One-vs-All)**：将多分类问题转化为多个二分类问题。
  2. **Softmax 函数 (Softmax function)**：直接将样本划分到各个类别之一。

### 2.2 一对多方法 (One-vs-All) `[P.16]`

下图对比了二分类任务与多分类任务在二维特征空间中的分布示意：

![二分类与多分类散点示意图对比](assets/Lecture02/p16_binary_vs_multiclass.png)
*图：左为二分类（Binary classification），右为三分类（Multiclass classification） `[P.16]`*

#### 为每个类别训练一个分类器 `[P.17]`

在 One-vs-All 策略中，针对每一个类别 $i$，将该类样本视作正类，把其余所有类别的样本合并视作负类（图中统一用圆圈表示），从而分别训练一个二分类器 $f_i(\boldsymbol{x})$（图中得到 $f_1(\boldsymbol{x}), f_2(\boldsymbol{x}), f_3(\boldsymbol{x})$）：

![One-vs-All 训练三个二分类器示意图](assets/Lecture02/p17_ova_training.png)
*图：One-vs-All 将三分类任务分解为三个独立的二分类器 $f_1(\boldsymbol{x})$、$f_2(\boldsymbol{x})$、$f_3(\boldsymbol{x})$ `[P.17]`*

#### 预测新样本类别 `[P.18]`

- 对新样本 $\boldsymbol{x}$ 进行类别预测时，选择输出得分（或概率）最大的分类器所对应的类别：

$$
k = \arg\max_i f_i(\boldsymbol{x})
$$

![One-vs-All 使用三个二分类器对新样本预测示意图](assets/Lecture02/p18_ova_prediction.png)
*图：预测阶段分别计算 $f_1(\boldsymbol{x})$、$f_2(\boldsymbol{x})$、$f_3(\boldsymbol{x})$ 并取最大者对应类别 `[P.18]`*

### 2.3 Softmax 函数 (Softmax Function) `[P.19]`

- **Softmax 函数**定义如下：

$$
\mathrm{softmax}_i(\boldsymbol{z}) = \frac{e^{z_i}}{\sum_{k=1}^{K} e^{z_k}}
$$

- 可以看出，各分量之和恒为 $1$：

$$
\sum_{i=1}^{K} \mathrm{softmax}_i(\boldsymbol{z}) = 1
$$

- 样本 $\boldsymbol{x}$ 被分类为第 $i$ 类的概率为：

$$
f_i(\boldsymbol{x}) = \mathrm{softmax}_i(\boldsymbol{x}\boldsymbol{W}) = \frac{e^{\boldsymbol{x}\boldsymbol{w}_i}}{\sum_{k=1}^{K} e^{\boldsymbol{x}\boldsymbol{w}_k}}
$$

  其中参数矩阵为 $\boldsymbol{W} = [\boldsymbol{w}_1, \boldsymbol{w}_2, \cdots, \boldsymbol{w}_K]$。

- 若 $\boldsymbol{x}$ 属于第 $i$ 类，模型应当促使 $f_i(\boldsymbol{x})$ 尽可能大。

### 2.4 $K=2$ 时 Softmax 与 Logistic 函数的等价性 `[P.20]`

- 当 $K = 2$ 时，Softmax 函数与 Logistic（Sigmoid）函数等价。
- 在二分类情形下，分子分母同除以 $e^{\boldsymbol{x}\boldsymbol{w}_1}$ 可得：

$$
\begin{aligned}
\mathrm{softmax}_1(\boldsymbol{x}\boldsymbol{W}) &= \frac{e^{\boldsymbol{x}\boldsymbol{w}_1}}{e^{\boldsymbol{x}\boldsymbol{w}_1} + e^{\boldsymbol{x}\boldsymbol{w}_2}} = \frac{1}{1 + e^{-\boldsymbol{x}(\boldsymbol{w}_1 - \boldsymbol{w}_2)}} \\[8pt]
\mathrm{softmax}_2(\boldsymbol{x}\boldsymbol{W}) &= \frac{e^{\boldsymbol{x}\boldsymbol{w}_2}}{e^{\boldsymbol{x}\boldsymbol{w}_1} + e^{\boldsymbol{x}\boldsymbol{w}_2}} = \frac{e^{-\boldsymbol{x}(\boldsymbol{w}_1 - \boldsymbol{w}_2)}}{1 + e^{-\boldsymbol{x}(\boldsymbol{w}_1 - \boldsymbol{w}_2)}}
\end{aligned}
$$

- 由此可见：

$$
\begin{aligned}
\mathrm{softmax}_1(\boldsymbol{x}\boldsymbol{W}) &= \sigma\big(\boldsymbol{x}(\boldsymbol{w}_1 - \boldsymbol{w}_2)\big) \\
\mathrm{softmax}_2(\boldsymbol{x}\boldsymbol{W}) &= 1 - \sigma\big(\boldsymbol{x}(\boldsymbol{w}_1 - \boldsymbol{w}_2)\big)
\end{aligned}
$$

> **核心结论**：二分类 Softmax 分类等价于**逻辑回归 (Logistic Regression)**，其等效模型参数为 $\boldsymbol{w}_1 - \boldsymbol{w}_2$。

### 2.5 多分类代价函数 (Cost Function) `[P.21]`

- 对于具有 $K$ 个类别的训练数据集，样本标签 $\boldsymbol{y}$ 采用**独热向量 (one-hot vector)** 表示，如下所示：

$$
\begin{gathered}
[1, 0, 0, \cdots, 0], \\
[0, 1, 0, \cdots, 0], \\
\vdots \\
[0, 0, 0, \cdots, 1]
\end{gathered}
$$

- 优化目标是最大化真实类别对应的预测概率 $f_i(\boldsymbol{x})$。因此，代价函数（多分类**交叉熵损失 (Cross-entropy loss)**）可写作：

$$
L(\boldsymbol{w}_1, \boldsymbol{w}_2, \cdots, \boldsymbol{w}_K) = -\frac{1}{N}\sum_{\ell=1}^{N}\sum_{k=1}^{K} y_k^{(\ell)} \log\big[\mathrm{softmax}_k(\boldsymbol{x}^{(\ell)}\boldsymbol{W})\big]
$$

- 其中：
  - $y_k^{(\ell)}$ 为第 $\ell$ 个样本独热标签向量 $\boldsymbol{y}^{(\ell)}$ 的第 $k$ 个元素；
  - 表达式中的 $-\sum_{k=1}^{K} y_k^{(\ell)}\log[\mathrm{softmax}_k(\boldsymbol{x}^{(\ell)}\boldsymbol{W})]$ 即为第 $\ell$ 个样本对应的**交叉熵损失 (Cross-entropy loss)**。

### 2.6 多分类梯度下降 (Gradient Descent) `[P.22]`

- 代价函数关于第 $j$ 类参数向量 $\boldsymbol{w}_j$ 的梯度为：

$$
\frac{\partial L(\boldsymbol{w}_1, \boldsymbol{w}_2, \cdots, \boldsymbol{w}_K)}{\partial \boldsymbol{w}_j} = \frac{1}{N}\sum_{\ell=1}^{N}\Bigg(\underbrace{\mathrm{softmax}_j(\boldsymbol{x}^{(\ell)}\boldsymbol{W}) - y_j^{(\ell)}}_{\text{预测误差 (prediction error)}}\Bigg)\boldsymbol{x}^{(\ell)T}
$$

  > **注意**：所有参数向量 $\boldsymbol{w}_j$（$j = 1, \cdots, K$）必须**同步更新 (updated simultaneously)**。

- 将参数写为矩阵形式 $\boldsymbol{W} = [\boldsymbol{w}_1, \boldsymbol{w}_2, \cdots, \boldsymbol{w}_K]$，则整体矩阵梯度为：

$$
\frac{\partial L(\boldsymbol{W})}{\partial \boldsymbol{W}} = \frac{1}{N}\sum_{\ell=1}^{N} \boldsymbol{x}^{(\ell)T}\big(\mathrm{softmax}(\boldsymbol{x}^{(\ell)}\boldsymbol{W}) - \boldsymbol{y}^{(\ell)}\big)
$$

  - 其中 $\mathrm{softmax}(\boldsymbol{x}^{(\ell)}\boldsymbol{W}) = [\mathrm{softmax}_1(\boldsymbol{x}^{(\ell)}\boldsymbol{W}), \cdots, \mathrm{softmax}_K(\boldsymbol{x}^{(\ell)}\boldsymbol{W})]$ 为一个**行向量 (row vector)**（与独热标签行向量 $\boldsymbol{y}^{(\ell)}$ 维度一致，左乘列向量 $\boldsymbol{x}^{(\ell)T}$ 后得到与 $\boldsymbol{W}$ 同维度的梯度矩阵）。

- 参数矩阵更新规则：

$$
\boldsymbol{W}_{t+1} = \boldsymbol{W}_t - r \cdot \left.\frac{\partial L(\boldsymbol{W})}{\partial \boldsymbol{W}}\right|_{\boldsymbol{W}=\boldsymbol{W}_t}
$$
