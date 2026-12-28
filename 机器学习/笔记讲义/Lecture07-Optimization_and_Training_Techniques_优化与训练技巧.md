# Lecture 07：优化与训练技巧 (Optimization and Training Techniques)

> **课程信息**：中山大学《机器学习》（Machine Learning）｜授课教师：苏勤亮（Qinliang Su）｜原课件：[`Lecture7-Optimization & Training Techniques.pdf`](../课件/苏勤亮PPT/Lecture7-Optimization%20%26%20Training%20Techniques.pdf)｜日期：`11/7/24`｜总页数：`24` 页

## 课程大纲 (Outline) `[P.1-2]`

1. 优化算法 (Optimization Algorithms)
2. 训练技巧 (Training Techniques)

---

## 一、优化算法 (Optimization Algorithms) `[P.3]`

### 1.1 随机梯度下降 (Stochastic Gradient Descent, SGD) `[P.3]`

设 $\boldsymbol{w}$ 为待优化的模型参数，**随机梯度下降 (SGD)** 的更新公式为：

$$
\boldsymbol{w}_{t+1} = \boldsymbol{w}_t - lr \cdot \nabla f(\boldsymbol{w}_t)
$$

其中：
- $\nabla f(\boldsymbol{w})$ 是损失函数 $\mathcal{L}$ 的**随机梯度 (Stochastic Gradient)**，仅使用**部分训练数据**（如小批量样本）估计得到；
- $lr$ 为**学习率 (Learning Rate)**（原课件更新式写作 $\boldsymbol{w}_{t+1} = \boldsymbol{w}_t - lr * \nabla f(\boldsymbol{w}_t)$）。

### 1.2 SGD 存在的问题 (Problems with SGD) `[P.4]`

- **非常容易陷入局部最优 (Local Optima)**：当目标函数非凸时，纯梯度下降沿当前局部下降方向移动，可能停留在较差的局部极小点而无法跳出。

![SGD 容易陷入局部最优示意图](assets/Lecture07/p04_local_optima.png)
*图：一维非凸损失函数上，SGD 沿红箭头方向易停留在左侧局部极小值 `[P.4]`*

- **由于神经网络中的病态曲率 (Pathological Curvature) 导致收敛缓慢**：在不同参数方向上损失函数的曲率差异悬殊（呈狭长峡谷状），SGD 会在峭壁两侧反复“之字形”震荡，沿着谷底向最优解推进得非常慢。

![三维病态曲率损失曲面](assets/Lecture07/p04_pathological_surface.png)
*图：三维损失曲面中的狭长峡谷（病态曲率，纵轴 $\log(E)$，横轴 $x_1, x_2$）及其等高线投影 `[P.4]`*

![梯度下降的之字形震荡路径与理想路径对比](assets/Lecture07/p04_zigzag_contour.png)
*图：在参数平面 $(w_1, w_2)$ 上，梯度下降实际路径（红线，Path taken by Gradient Descent）剧烈震荡，而理想路径（蓝线，Ideal Path）直指谷底 `[P.4]`*

### 1.3 动量随机梯度下降 (SGD + Momentum) `[P.5]`

**更新公式**：

$$
\begin{aligned}
\boldsymbol{v}_t &= \rho \boldsymbol{v}_{t-1} + \nabla f(\boldsymbol{w}_t) \\
\boldsymbol{w}_{t+1} &= \boldsymbol{w}_t - lr \cdot \boldsymbol{v}_t
\end{aligned}
$$

其中，$\rho \in (0, 1)$ 为**衰减率 (Decay Rate)**（亦称动量系数），通常取值为 `0.9`、`0.95` 或 `0.99`。

![动量法速度与梯度矢量合成示意图](assets/Lecture07/p05_momentum_vectors.png)
*图：动量更新将历史速度方向（Velocity，绿）与当前梯度方向（Gradient，红）合成为实际更新步长（actual step，蓝） `[P.5]`*

> **物理直觉**：整个更新过程可以**理解为小球从崎岖的山坡上滚落 (understood as a ball falling down from a rugged hillside)**，凭借惯性有机会冲过浅的局部极小值。

![小球借助惯性越过局部最优示意图](assets/Lecture07/p05_momentum_ball.png)
*图：动量法帮助优化过程越过局部低谷并继续向更低处滚动 `[P.5]`*

> **原课件注**：原页框内英文表述为 *“with the friction strength proportional to $\rho$”*（摩擦力强度与 $\rho$ 成正比）。严格从更新式 $\boldsymbol{v}_t = \rho \boldsymbol{v}_{t-1} + \nabla f(\boldsymbol{w}_t)$ 来看，$\rho$ 越大表示历史速度保留得越多、衰减得越慢，因此**摩擦力强度实际上与 $1 - \rho$ 成正比**（即 $\rho$ 越大，摩擦力越小）。

### 1.4 RMSProp 算法 `[P.6]`

**更新公式**：

$$
\begin{aligned}
\boldsymbol{s}_t &= \rho \cdot \boldsymbol{s}_{t-1} + (1 - \rho)\left(\nabla f(\boldsymbol{w}_t)\right)^2 \\
\boldsymbol{w}_{t+1} &= \boldsymbol{w}_t - lr \cdot \nabla f(\boldsymbol{w}_t) \oslash \sqrt{\boldsymbol{s}_t}
\end{aligned}
$$

其中：
- 第一式为梯度平方的**指数移动平均 (Moving Average)**；
- $\boldsymbol{s}_t$ 表示截至当前时间步的**梯度平方的加权平均值**；
- $\oslash$ 表示**逐元素除法 (Elementwise Division)**（开根号与平方亦均为逐元素运算）。

> **核心结论**：RMSProp **将不同维度上的梯度重新缩放到同一量级 (rescales the gradients of different dimensions to the same level)**，从而有效缓解**病态曲率 (Pathological Curvature)** 问题。

![病态曲率区域梯度下降震荡轨迹示意图](assets/Lecture07/p06_rmsprop_curvature.png)
*图：梯度下降轨迹（Trajectory of Gradient Descent）在病态曲率（Pathological Curvature）处沿峡谷壁震荡并最终趋向极小点（Minima） `[P.6]`*

> **原课件注**：为便于教学理解，原公式分母写作 $\sqrt{\boldsymbol{s}_t}$，未显式写出防止除零的数值稳定常数 $\epsilon$（工程实现中通常写作 $\sqrt{\boldsymbol{s}_t} + \epsilon$ 或 $\sqrt{\boldsymbol{s}_t + \epsilon}$）。

### 1.5 补充：移动平均 (Supplement: Moving Average) `[P.7]`

将递推式逐步展开可得：

$$
\begin{aligned}
\boldsymbol{s}_1 &= \rho \cdot \boldsymbol{s}_0 + (1 - \rho)\left(\nabla f(\boldsymbol{w}_1)\right)^2 \\
\boldsymbol{s}_2 &= \rho^2 \cdot \boldsymbol{s}_0 + \rho(1 - \rho)\left(\nabla f(\boldsymbol{w}_1)\right)^2 + (1 - \rho)\left(\nabla f(\boldsymbol{w}_2)\right)^2 \\
\boldsymbol{s}_3 &= \rho^3 \cdot \boldsymbol{s}_0 + \rho^2(1 - \rho)\left(\nabla f(\boldsymbol{w}_1)\right)^2 + \rho(1 - \rho)\left(\nabla f(\boldsymbol{w}_2)\right)^2 + (1 - \rho)\left(\nabla f(\boldsymbol{w}_3)\right)^2 \\
&\;\;\vdots
\end{aligned}
$$

- 各历史项的**权重 (Weighting)** 分别为 $\rho^3$、$\rho^2(1-\rho)$、$\rho(1-\rho)$、$(1-\rho)$ 等，可见**越早的历史记录所占权重越小（按 $\rho$ 的幂次衰减）**（因为 $0 < \rho < 1$）。
- 可以验证所有权重之和趋近于 1：

$$
(1 - \rho) + \rho(1 - \rho) + \rho^2(1 - \rho) + \rho^3(1 - \rho) + \cdots = \frac{1 - \rho^n}{1 - \rho}(1 - \rho) \longrightarrow 1
$$

> **原课件注**：严格计入有限 $n$ 步的初始项 $\rho^n \cdot \boldsymbol{s}_0$ 时，系数总和为 $\rho^n + (1 - \rho^n) = 1$；仅对过去 $n$ 步梯度平方项的系数求和则为 $1 - \rho^n$，当 $n \to \infty$（因 $0 < \rho < 1$）时极限为 1。

### 1.6 Adam 算法 `[P.8]`

**更新公式**：

$$
\begin{aligned}
\boldsymbol{m}_t &= \beta_1 \cdot \boldsymbol{m}_{t-1} + (1 - \beta_1)\nabla f(\boldsymbol{w}_t) \\
\boldsymbol{s}_t &= \beta_2 \cdot \boldsymbol{s}_{t-1} + (1 - \beta_2)\left(\nabla f(\boldsymbol{w}_t)\right)^2 \\
\boldsymbol{w}_{t+1} &= \boldsymbol{w}_t - lr \cdot \boldsymbol{m}_t \oslash \sqrt{\boldsymbol{s}_t}
\end{aligned}
$$

其中，后两式与 RMSProp 完全相同，仅是将当前梯度 $\nabla f(\boldsymbol{w}_t)$ 替换为 $\boldsymbol{m}_t$；$\boldsymbol{m}_t$ 是**过去梯度的移动平均值**。

> **核心结论**：Adam 可以看作 RMSProp 的改进版本——**将当前梯度 $\nabla f(\boldsymbol{w}_t)$ 替换为它的移动平均值 $\boldsymbol{m}_t$**（即同时结合了一阶动量与二阶自适应缩放）。

- **默认超参数设置**：$\beta_1 = 0.9$，$\beta_2 = 0.999$，$lr = 10^{-3}$。
- **退化关系**：令 $\beta_1 = 0$ 时，Adam 退化为 **RMSProp**（此时 $\boldsymbol{m}_t = \nabla f(\boldsymbol{w}_t)$，$\beta_2$ 即对应 RMSProp 中的 $\rho$）。

> **原课件注**：
> 1. 原页总结框内存在轻微英文重复拼写 *“the the exact gradient”*。
> 2. 为简化讲授，本页未列出标准 Adam 算法中的**偏差修正 (Bias Correction)**（即 $\hat{\boldsymbol{m}}_t = \boldsymbol{m}_t / (1 - \beta_1^t)$、$\hat{\boldsymbol{s}}_t = \boldsymbol{s}_t / (1 - \beta_2^t)$）以及分母上的数值稳定项 $\epsilon$。

---

## 二、训练技巧 (Training Techniques) `[P.9]`

### 2.1 数据预处理 (Preprocessing) `[P.10-12]`

#### 常用预处理方法 `[P.10]`

1. **中心化 (Centering)**：减去数据的均值；
2. **方差归一化 (Normalizing the Variance)**：对每个维度缩放至相同方差量级；
3. **白化 (Whitening)**：去除特征间的相关性并归一化各主方向方差。

![四种数据预处理效果对比图](assets/Lecture07/p10_preprocessing.png)
*图：原始数据（Original）、中心化（Centered）、方差归一化（Variance Normalized）与白化（Whitened）后的二维数据分布对比 `[P.10]`*

- 可根据数据本身的特性，选择上述方法中的**一种或多种**组合进行预处理。

#### 为什么中心化和归一化有帮助？——线性回归示例 `[P.11]`

在原始数据中，不同特征的量纲和数值尺度往往相差悬殊。例如下图房价预测数据（原课件用红框重点标出了尺度差异极大的 $x_1$ 与 $x_2$ 两列）：

| 面积（英尺） Size (feet) $x_1$ | 卧室数 # bedrooms $x_2$ | 楼层数 # floors $x_3$ | 房龄（年） # years (Ages) $x_4$ | 价格（\$1000） Price (\$1000) $y$ |
| :---: | :---: | :---: | :---: | :---: |
| 2104 | 5 | 1 | 45 | 460 |
| 1416 | 3 | 2 | 40 | 232 |
| 1534 | 3 | 2 | 30 | 315 |
| 852 | 2 | 1 | 36 | 178 |

在该情形下，线性回归的损失函数为：

$$
L(\boldsymbol{w}) = \frac{1}{n}\|\boldsymbol{X}\boldsymbol{w} - \boldsymbol{y}\|^2
$$

#### 尺度差异对损失等高线与收敛速度的影响 `[P.12]`

- 显然，当特征尺度悬殊时，代价函数 $L(\boldsymbol{w})$ 在不同参数维度上的下降速率差异极大，等高线呈**狭长椭圆**状：

![特征未归一化时的狭长椭圆等高线](assets/Lecture07/p12_unscaled_contours.png)
*图：不同特征尺度差异较大时，损失函数 $L(\boldsymbol{w})$ 的等高线沿 $w_2$ 被显著拉长 `[P.12]`*

> **核心结论**：这会导致梯度下降**收敛缓慢**（*Why??* — 思考：梯度始终垂直于等高线，在狭长椭圆谷中必须使用较小的学习率以防发散，从而在较平缓方向上走“之字形”并缓慢逼近极小值）。

- 如果将各个特征预处理到相近的尺度，损失函数的等高线则趋近于**同心圆**，各方向下降速率均匀，梯度下降即可更直接、快速地收敛：

![特征预处理后的近似圆形等高线](assets/Lecture07/p12_scaled_contours.png)
*图：特征经过尺度预处理后，损失函数 $L(\boldsymbol{w})$ 的等高线趋于圆形 `[P.12]`*

### 2.2 参数初始化 (Initialization) `[P.13]`

1. **固定方差的高斯随机初始化**：从固定的高斯分布中随机采样初始化所有层的权重，例如：

$$
\boldsymbol{W} \sim \mathcal{N}(0, 0.01^2)
$$

   - 对于**不太深**的神经网络（如层数 $< 8$），这种方法表现良好。
   - 若使用 **ReLU** 作为激活函数，也有人建议使用**截断高斯分布 (Truncated Gaussian Distribution)**：

$$
\boldsymbol{W} \sim \mathcal{N}_T(0, 0.01^2)
$$

2. **按前一层神经元数量自适应缩放方差**：当网络变得更深时，可采用高斯分布 $\boldsymbol{W} \sim \mathcal{N}(0, \sigma_i^2)$ 初始化，其中第 $i$ 层的方差与**前一层神经元数量的倒数成正比**（即标准差与前一层神经元数的平方根成反比）：

$$
\sigma_i = \frac{1}{\sqrt{\text{\# neurons in }(i - 1)\text{th layer}}}
$$

### 2.3 Dropout `[P.14-15]`

#### 训练阶段 `[P.14]`

- 在每次**前向传播 (Forward Pass)** 中，**随机将部分神经元的输出置零**。
- 丢弃神经元的概率是一个**超参数 (Hyperparameter)**，**`0.5`** 是常用取值。

![Dropout 随机丢弃神经元示意图](assets/Lecture07/p14_dropout_network.png)
*图：训练时以概率 $p$ 随机丢弃部分神经元（左侧为完整网络，右侧为丢弃后的子网络） `[P.14]`*

![带 ReLU 激活网络中的 Dropout 示例](assets/Lecture07/p14_dropout_example.png)
*图：两层隐藏层网络中 Dropout 的具体示例（灰化节点与连线表示该次前向传播被置零屏蔽） `[P.14]`*

- **作用**：Dropout 能够有效缓解深度神经网络中常见的**过拟合 (Overfitting)** 问题。

#### 测试阶段 (Dropout at testing time) `[P.15]`

- 在测试阶段，通常希望模型对同一个输入给出**确定、固定**的输出值。
- 因此，测试时应**移除神经元上的随机性**，开启（保留）所有神经元。

![测试时开启全部神经元的网络](assets/Lecture07/p15_dropout_test.png)
*图：测试阶段不丢弃任何神经元，所有神经元均参与计算 `[P.15]`*

- 为使每个神经元的输入期望与训练阶段保持一致，需要使用概率 $p$ 对输出值进行**重缩放 (Rescale)**：

$$
\underbrace{\boldsymbol{h}_{\ell+1} = \sigma(\boldsymbol{W}_\ell \boldsymbol{h}_{\ell-1})}_{\text{不使用 Dropout (w/o dropout)}} \quad \Longrightarrow \quad \underbrace{\boldsymbol{h}_{\ell+1} = \sigma\!\left(p \cdot \boldsymbol{W}_\ell \boldsymbol{h}_{\ell-1}\right)}_{\text{使用 Dropout (w/ dropout)}}
$$

> **原课件注**：
> 1. 第 14 页将 $p$ 定义为**丢弃概率**（*“Dropout neurons by a probability $p$”*），而本页在测试阶段将输入乘以 $p$。严格而言，若 $p$ 表示**丢弃概率**，训练时期望保留的比例是 $1 - p$，因此测试时应乘以 $(1 - p)$；只有在 $p = 0.5$ 时两者数值相等，或者将 $p$ 重新定义为**保留概率 (Keep Probability)** 时才乘以 $p$（现代框架通常改用 *Inverted Dropout*，即在训练期除以保留概率，测试期无需缩放）。
> 2. 原式下标写作 $\boldsymbol{h}_{\ell+1} = \sigma(\boldsymbol{W}_\ell \boldsymbol{h}_{\ell-1})$，跳过了下标 $\ell$（常见规范写法为 $\boldsymbol{h}_\ell = \sigma(\boldsymbol{W}_\ell \boldsymbol{h}_{\ell-1})$ 或 $\boldsymbol{h}_{\ell+1} = \sigma(\boldsymbol{W}_\ell \boldsymbol{h}_\ell)$）。

### 2.4 批归一化 (Batch Normalization) `[P.16-19]`

#### 动机与标准化公式 `[P.16]`

- 尽管良好的初始化能让网络在**训练开始时**处于正常状态，但随着训练不断推进，初始化的影响会逐渐减弱。
- 更有效的做法是在**训练过程中**主动将隐藏状态 $\left\{\widetilde{\boldsymbol{h}}_\ell^{(i)}\right\}_{i=1}^N$ **归一化**为标准正态分布（零均值、单位方差）：

$$
\widehat{\boldsymbol{h}}_\ell^{(i)} = \left(\widetilde{\boldsymbol{h}}_\ell^{(i)} - \boldsymbol{\mu}_\ell\right) \oslash \boldsymbol{\sigma}_\ell
$$

其中均值与方差为：

$$
\boldsymbol{\mu}_\ell = \frac{1}{N}\sum_{i=1}^N \widetilde{\boldsymbol{h}}_\ell^{(i)}, \qquad \boldsymbol{\sigma}_\ell^2 = \frac{1}{N}\sum_{i=1}^N \left(\widetilde{\boldsymbol{h}}_\ell^{(i)} - \boldsymbol{\mu}_\ell\right)^2
$$

> **原课件注**：原第 16 页标题存在拼写错误 *“Batch Normaliztion”*（漏写了字母 `a`）。此外，实际实现中分母通常写作 $\sqrt{\boldsymbol{\sigma}_\ell^2 + \epsilon}$ 以避免方差为零时发生除零错误。

#### 仿射变换与小批量估计 `[P.17]`

- 随后，归一化后的 $\widehat{\boldsymbol{h}}_\ell^{(i)}$ 还要经过**缩放系数 (Scaling Coefficient)** $\boldsymbol{\gamma}_\ell$ 和**偏移系数 (Offset Coefficient)** $\boldsymbol{\beta}_\ell$ 的线性变换（$\odot$ 表示逐元素乘法）：

$$
\boldsymbol{z}_\ell^{(i)} = \boldsymbol{\gamma}_\ell \odot \widehat{\boldsymbol{h}}_\ell^{(i)} + \boldsymbol{\beta}_\ell
$$

  - 容易验证：当 $\boldsymbol{\gamma}_\ell = \boldsymbol{\sigma}_\ell$ 且 $\boldsymbol{\beta}_\ell = \boldsymbol{\mu}_\ell$ 时，$\boldsymbol{z}_\ell^{(i)}$ 可以**精确恢复**原始输入状态 $\widetilde{\boldsymbol{h}}_\ell^{(i)}$（从而保留网络原有的表达能力）。
  - 参数 $\boldsymbol{\gamma}_\ell$ 和 $\boldsymbol{\beta}_\ell$ 与模型权重**一同通过梯度下降学习**。

- 在全训练集上计算精确均值 $\boldsymbol{\mu}_\ell$ 与方差 $\boldsymbol{\sigma}_\ell^2$ 代价高昂。实践中通常用当前**小批量 (Mini-batch)** $\mathcal{B}$ 进行估计：

$$
\boldsymbol{\mu}_\ell = \frac{1}{|\mathcal{B}|}\sum_{i \in \mathcal{B}} \widetilde{\boldsymbol{h}}_\ell^{(i)}, \qquad \boldsymbol{\sigma}_\ell^2 = \frac{1}{|\mathcal{B}|}\sum_{i \in \mathcal{B}} \left(\widetilde{\boldsymbol{h}}_\ell^{(i)} - \boldsymbol{\mu}_\ell\right)^2
$$

#### 测试阶段处理与网络层表示 `[P.18]`

- 在测试阶段，不希望某个样本的输出结果依赖于它被分配到了哪一个小批量中。
- **两种解决办法**：
  1. 在整个训练集上计算一次精确均值 $\boldsymbol{\mu}_\ell = \frac{1}{N}\sum_{i=1}^N \widetilde{\boldsymbol{h}}_\ell^{(i)}$ 和精确方差 $\boldsymbol{\sigma}_\ell^2 = \frac{1}{N}\sum_{i=1}^N \left(\widetilde{\boldsymbol{h}}_\ell^{(i)} - \boldsymbol{\mu}_\ell\right)^2$（只需计算一次）；
  2. 训练过程中利用**移动平均 (Moving Average)** 根据小批量均值和方差不断估计全局均值和方差。

- 批归一化可以视为一个独立的网络层，记作 $BN(\cdot)$：

$$
\boldsymbol{\gamma}_\ell \odot \left(\widetilde{\boldsymbol{h}}_\ell^{(i)} - \boldsymbol{\mu}_\ell\right) \oslash \boldsymbol{\sigma}_\ell + \boldsymbol{\beta}_\ell = BN\!\left(\widetilde{\boldsymbol{h}}_\ell^{(i)}\right)
$$

![BN 层在网络中的典型位置](assets/Lecture07/p18_bn_layer.png)
*图：批归一化层（BN）常置于全连接层（FC）与非线性激活函数（tanh）之间 `[P.18]`*

#### 全连接网络 (MLP) 与卷积神经网络 (CNN) 中的批归一化 `[P.19]`

![MLP 与 CNN 中的批归一化对比](assets/Lecture07/p19_bn_mlp_vs_cnn.png)
*图：全连接网络（左）与卷积神经网络（右，Spatial BatchNorm / BatchNorm2D）中批归一化的统计维度对比 `[P.19]`*

| 对比维度 | 全连接网络 Batch Normalization | 卷积网络 Batch Normalization（Spatial BatchNorm / `BatchNorm2D`） |
| :--- | :--- | :--- |
| 输入张量 $\boldsymbol{x}$ 形状 | $N \times D$ | $N \times C \times H \times W$ |
| 归一化归约维度 | 沿 $N$ 归一化（逐特征维） | 沿 $N, H, W$ 归一化（逐通道维） |
| $\boldsymbol{\mu}, \boldsymbol{\sigma}$ 形状 | $1 \times D$ | $1 \times C \times 1 \times 1$ |
| $\boldsymbol{\gamma}, \boldsymbol{\beta}$ 形状 | $1 \times D$ | $1 \times C \times 1 \times 1$ |
| 变换公式 | $\boldsymbol{y} = \boldsymbol{\gamma}(\boldsymbol{x} - \boldsymbol{\mu}) / \boldsymbol{\sigma} + \boldsymbol{\beta}$ | $\boldsymbol{y} = \boldsymbol{\gamma}(\boldsymbol{x} - \boldsymbol{\mu}) / \boldsymbol{\sigma} + \boldsymbol{\beta}$ |

### 2.5 层归一化与实例归一化 (Layer & Instance Normalization) `[P.20-21]`

#### 层归一化 (Layer Normalization) `[P.20]`

![批归一化与层归一化对比](assets/Lecture07/p20_layer_norm.png)
*图：全连接网络中 Batch Normalization（左）与 Layer Normalization（右）的归一化维度对比 `[P.20]`*

- 对于形状为 $N \times D$ 的全连接网络输入：
  - **Batch Normalization**：沿批大小维度 $N$ 归一化，$\boldsymbol{\mu}, \boldsymbol{\sigma}$ 形状为 $1 \times D$；
  - **Layer Normalization**：沿特征维度 $D$ 归一化，$\boldsymbol{\mu}, \boldsymbol{\sigma}$ 形状为 $N \times 1$（可学习参数 $\boldsymbol{\gamma}, \boldsymbol{\beta}$ 仍为 $1 \times D$）。
- **特点**：**训练和测试阶段行为完全一致**，不依赖小批量统计量，**可用于循环神经网络 (Recurrent Networks)**。

#### 实例归一化 (Instance Normalization) `[P.21]`

![批归一化与实例归一化对比](assets/Lecture07/p21_instance_norm.png)
*图：卷积网络中 Batch Normalization（左）与 Instance Normalization（右）的归一化维度对比 `[P.21]`*

- 对于形状为 $N \times C \times H \times W$ 的卷积网络特征图：
  - **Batch Normalization**：沿 $N, H, W$ 归一化，$\boldsymbol{\mu}, \boldsymbol{\sigma}$ 形状为 $1 \times C \times 1 \times 1$；
  - **Instance Normalization**：仅沿空间维度 $H, W$ 归一化，$\boldsymbol{\mu}, \boldsymbol{\sigma}$ 形状为 $N \times C \times 1 \times 1$（可学习参数 $\boldsymbol{\gamma}, \boldsymbol{\beta}$ 仍为 $1 \times C \times 1 \times 1$）。
- **特点**：**训练和测试阶段行为完全一致**，每个样本的每个通道独立归一化。

### 2.6 超参数调优 (Hyper-parameter Tuning) `[P.22-24]`

#### 数据集划分 `[P.22]`

- 在开始训练前，有大量超参数需要预先设定，例如**学习率**、RMSProp 和 Adam 中的**衰减参数**、**Dropout 比率**等。
- 为了为这些超参数选出合适的值，需要将完整数据集划分为三部分：**训练集 (Training Set)**、**验证集 (Validation Set)** 和**测试集 (Test Set)**。

![训练集、验证集与测试集划分示意图](assets/Lecture07/p22_dataset_split.png)
*图：将整个数据集划分为训练集、验证集与测试集三部分 `[P.22]`*

> **原课件注**：原第 22 页将 *Adam* 误拼为 *“Aadm”*。

#### 训练、调参与测试流程 `[P.23]`

1. 在**训练集 (Training Set)** 上**训练 (Train)** 模型；
2. 根据模型在**验证集 (Validation Set)** 上的表现来**调整 (Tune)** 超参数；
3. 在**测试集 (Test Set)** 上**测试 (Test)** 最终性能，并将其作为模型的最终评估结果进行报告。

#### 超参数选择指导原则 `[P.24]`

超参数并非盲目尝试，而应遵循以下原则：

1. 首先尝试在许多任务上均表现良好的**默认值 (Default Values)**；
2. 根据**训练过程中观察到的现象**有针对性地调整取值。

![不同学习率下的训练损失曲线](assets/Lecture07/p24_learning_rate_curves.png)
*图：训练损失曲线（loss vs. epoch）可提示合理学习率的取值范围：过高学习率（黄）发散上升、偏高学习率（绿）前期陡降但平台较高、过低学习率（蓝）下降缓慢、良好学习率（红）稳定快速收敛至较低损失 `[P.24]`*

![训练集与验证集损失曲线对比](assets/Lecture07/p24_train_val_curves.png)
*图：训练集（train，蓝）与验证集（validation，橙）损失随迭代次数（iterations）的变化关系；红虚线右侧验证损失回升表明模型过于灵活（过拟合） `[P.24]`*
