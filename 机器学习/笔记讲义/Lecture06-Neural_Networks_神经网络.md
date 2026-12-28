# Lecture 06：神经网络 (Neural Networks)

> **课程信息**：中山大学《机器学习》（Machine Learning）｜授课教师：苏勤亮（Qinliang Su）｜原课件：[`Lecture6-Neural Networks.pdf`](../课件/苏勤亮PPT/Lecture6-Neural%20Networks.pdf)｜日期：`10/24/24`｜总页数：`46` 页

## 课程大纲 (Outline) `[P.1-2]`

1. 神经网络 (Neural Networks)
2. 反向传播 (Backpropagation)
3. 典型神经网络 (Typical Neural Networks)
   - 卷积神经网络 (CNN)
   - 循环神经网络 (RNN)
   - 基于 Transformer 的神经网络 (BERT, GPT)
   - 图神经网络 (GNN)

---

## 一、神经网络 (Neural Networks) `[P.3-8]`

### 1.1 动机 (Motivation) `[P.3]`

- 许多实际应用需要具有强大表达能力的非线性模型。
- 现有的非线性化方法：
  1. **基于基函数 (Basis Function) $\boldsymbol{\phi}(\cdot)$ 的特征变换**：

$$
\boldsymbol{\phi}: \boldsymbol{x} \longrightarrow \boldsymbol{\phi}(\boldsymbol{x})
$$

  2. **核方法 (Kernel Method)**：可理解为由无穷维基函数 $\boldsymbol{\phi}(\cdot)$ 所表示的特征变换。

> **核心结论**：在上述两种方法中，基函数都是固定的，**无法根据数据特性自适应地调整**。

### 1.2 神经网络结构 (Neural Networks) `[P.4-6]`

#### 从固定非线性变换到可学习变换 `[P.4]`

- 先前的非线性化过程可图示如下：左侧为线性模型 $y = \sum_{i=1}^m w_i x_i$，经非线性化后输入变为 $\phi_1(\boldsymbol{x}), \phi_2(\boldsymbol{x}), \dots, \phi_m(\boldsymbol{x})$。

![线性模型与固定非线性变换对比示意图](assets/Lecture06/p04_nonlin_compare.png)
*图：线性模型与基于基函数 $\phi_i(\boldsymbol{x})$ 的非线性化对比 `[P.4]`*

- 为了增强模型灵活性，我们让函数 $\phi_i(\boldsymbol{x})$ 变得**可学习 (learnable)**（如下图所示，以第 2 个隐层节点为例，其参数为 $w'_{21}, w'_{22}, \dots, w'_{2m}$）。

![将基函数设为可学习的一层隐含层结构](assets/Lecture06/p04_learnable_phi.png)
*图：将基函数 $\phi_i(\boldsymbol{x})$ 参数化为可学习神经元 `[P.4]`*

> **原课件注**：`[P.4]` 下图中红色文字 $\phi_2(\boldsymbol{x})$ 与隐层第 2 个神经元圆圈及连线略微重叠；该节点接收来自 $x_1, x_2, \dots, x_m$ 且权重为 $w'_{21}, w'_{22}, \dots, w'_{2m}$ 的输入。

#### 激活函数与多层堆叠 `[P.5]`

- 函数 $\phi_i(\boldsymbol{x})$ 可设为：

$$
\phi_i(\boldsymbol{x}) = a\!\left(\sum_{\ell=1}^m w'_{i\ell} x_\ell\right)
$$

其中 $a(\cdot)$ 称为**激活函数 (Activation Function)**。

> **核心结论**：激活函数 **$a(\cdot)$ 不能省略**，否则输出 $y$ 与输入 $\boldsymbol{x}$ 之间将退化为纯线性关系。

- 此时网络输出 $y$ 可简洁地写作向量与矩阵形式：

$$
\hat{y}(\boldsymbol{x}) = \boldsymbol{w}_2^T \underbrace{a(\boldsymbol{W}_1 \boldsymbol{x})}_{\boldsymbol{\phi}(\boldsymbol{x})}
$$

- 进一步增加隐藏层数量，即可得到更深的神经网络（下图示意在输入层与输出层之间加入多个隐藏层）。

![进一步增加隐藏层数的神经网络结构](assets/Lecture06/p05_deeper_nn.png)
*图：增加隐藏层数后的多层神经网络示意 `[P.5]`*

> **原课件注**：`[P.5]` 与 `[P.6]` 的公式省略了各层的偏置项（bias，可认为已吸收到输入向量及权重矩阵中）。

#### 一般 $L$ 层神经网络 `[P.6]`

- 一般而言，一个 **$L$ 层神经网络**（又称**多层感知机**）的输出可表示为：
  - **回归 (Regression)**：

$$
\hat{y}(\boldsymbol{x}) = \boldsymbol{W}_L a\!\left(\cdots a\!\left(\boldsymbol{W}_2 a\!\left(\boldsymbol{W}_1 \boldsymbol{x}\right)\right)\right)
$$

  - **分类 (Classification)**：

$$
\hat{y}(\boldsymbol{x}) = \operatorname{softmax}\!\left(\boldsymbol{W}_L a\!\left(\cdots a\!\left(\boldsymbol{W}_2 a\!\left(\boldsymbol{W}_1 \boldsymbol{x}\right)\right)\right)\right)
$$

其中 $\boldsymbol{W}_\ell$ 为第 $\ell$ 层的参数矩阵。

![包含 3 个隐藏层的 4 层全连接神经网络示意图](assets/Lecture06/p06_mlp_l_layer.png)
*图：4 层神经网络示意图（输入层、3 个隐藏层、输出层及权重矩阵 $\boldsymbol{W}_1, \boldsymbol{W}_2, \boldsymbol{W}_3, \boldsymbol{W}_4$）`[P.6]`*

### 1.3 激活函数 (Activation Functions) `[P.7]`

课件介绍了四种常用激活函数及其性质：

| 激活函数 | 数学表达式 | 曲线特点与优缺点 |
| :--- | :--- | :--- |
| **Sigmoid** | $a(x) = \dfrac{1}{1+e^{-x}}$ | 1) 饱和区导致**梯度消失 (Vanishing Gradient)**；2) 仅输出正值（$(0,1)$）；3) $\exp(\cdot)$ 计算开销大 |
| **Tanh** | $a(x) = \dfrac{1-e^{-2x}}{1+e^{-2x}}$ | 1) 饱和区导致梯度消失；2) $\exp(\cdot)$ 计算开销大；3) 可同时输出正值和负值（$(-1,1)$） |
| **ReLU** | $a(x) = \max(0, x)$ | 1) 在 $x>0$ 区域无梯度消失问题；2) 在 $x<0$ 区域梯度为 $0$；3) 计算高效；4) 仅输出非负值（原课件写“仅正值”） |
| **Leaky ReLU** | $a(x) = \max(0.1x, x)$ | 1) 对所有 $x$ 均无梯度消失问题；2) 计算高效 |

![Sigmoid 激活函数曲线](assets/Lecture06/p07_sigmoid.png)
*图：Sigmoid 激活函数曲线（$x \in [-10, 10]$）`[P.7]`*

![Tanh 激活函数曲线](assets/Lecture06/p07_tanh.png)
*图：Tanh 激活函数曲线（$x \in [-10, 10]$）`[P.7]`*

![ReLU 激活函数曲线](assets/Lecture06/p07_relu.png)
*图：ReLU 激活函数曲线（$x \in [-10, 10]$）`[P.7]`*

![Leaky ReLU 激活函数曲线](assets/Lecture06/p07_leaky_relu.png)
*图：Leaky ReLU 激活函数曲线（$x \in [-10, 10]$，负半轴斜率为 $0.1$）`[P.7]`*

### 1.4 损失函数 (Loss Functions) `[P.8]`

给定训练数据集 $\mathcal{D} = \{(\boldsymbol{x}_i, y_i)\}_{i=1}^N$（原课件记为 $\{\boldsymbol{x}_i, y_i\}_{i=1}^N$），回归与分类任务的训练目标函数（**损失函数 (Loss Function)**）分别为：

1. **回归损失 (Regression Loss)**：

$$
\mathcal{L}_r(\boldsymbol{\theta}) = \frac{1}{N} \sum_{(\boldsymbol{x}, y) \in \mathcal{D}} \left|y - \hat{y}(\boldsymbol{x})\right|^2
$$

2. **多分类损失 (Multi-class Classification Loss)**（**交叉熵损失 (Cross-entropy Loss)**）：

$$
\mathcal{L}_c(\boldsymbol{\theta}) = -\frac{1}{N} \sum_{(\boldsymbol{x}, y) \in \mathcal{D}} \sum_{k=1}^K y_k \log \hat{y}_k(\boldsymbol{x})
$$

---

## 二、反向传播 (Backpropagation) `[P.9]`

> 本节为课件第二章主题过渡页 `[P.9]`，系统推导神经网络训练所需的**反向传播 (Backpropagation, BP)** 梯度计算方法。

### 2.1 递推形式与梯度定义 (Gradient & Recursive Formulation) `[P.10]`

- 为了训练神经网络，需要计算损失函数 $\mathcal{L}$ 关于第 $\ell$ 层参数矩阵 $\boldsymbol{W}_\ell$ 的**梯度 (Gradient)**，即 $\dfrac{\partial \mathcal{L}}{\partial \boldsymbol{W}_\ell}$。
- 为此，将神经网络的前向计算写作**递推形式**：

![神经网络层间递推前向计算示意图](assets/Lecture06/p10_recursive_neuron.png)
*图：单层神经元的线性组合 $\widetilde{\boldsymbol{h}}_\ell$ 与激活输出 $\boldsymbol{h}_\ell$ 示意 `[P.10]`*

$$
\widetilde{\boldsymbol{h}}_\ell = \boldsymbol{W}_\ell \boldsymbol{h}_{\ell-1}, \qquad \boldsymbol{h}_\ell = a(\widetilde{\boldsymbol{h}}_\ell), \qquad \boldsymbol{h}_\ell = a(\boldsymbol{W}_\ell \boldsymbol{h}_{\ell-1})
$$

- **输出层 (Output Layer)**：

$$
\hat{y} = \tilde{h}_L \quad \text{或} \quad \operatorname{softmax}(\tilde{h}_L)
$$

> **原课件注**：`[P.10]` 输出层写法中 $\tilde{h}_L$ 未加粗；对于多分类或向量输出场景，相应地为向量 $\widetilde{\boldsymbol{h}}_L$。

### 2.2 对权重矩阵元素的偏导 $\dfrac{\partial \mathcal{L}}{\partial \boldsymbol{W}_\ell[i,j]}$ `[P.11-12]`

#### 推导 (Derivation) `[P.11]`

考察损失 $\mathcal{L}$ 关于第 $\ell$ 层权重矩阵第 $(i,j)$ 个元素 $\boldsymbol{W}_\ell[i,j]$ 的偏导数（该权重连接上一层节点 $h_{\ell-1,j}$ 与当前层节点 $\tilde{h}_{\ell,i}$）：

![权重元素 W_l(i,j) 到损失 L 的前向路径](assets/Lecture06/p11_bp_weight_path.png)
*图：权重 $\boldsymbol{W}_\ell[i,j]$ 经 $\tilde{h}_{\ell,i}$ 与 $h_{\ell,i}$ 影响损失 $\mathcal{L}$ 的路径 `[P.11]`*

由链式法则可得：

$$
\begin{aligned}
\frac{\partial \mathcal{L}}{\partial \boldsymbol{W}_\ell[i,j]}
&= \frac{\partial \mathcal{L}}{\partial h_{\ell,i}} \cdot \frac{\partial h_{\ell,i}}{\partial \boldsymbol{W}_\ell[i,j]} \\
&= \frac{\partial \mathcal{L}}{\partial h_{\ell,i}} \cdot \frac{\partial h_{\ell,i}}{\partial \tilde{h}_{\ell,i}} \cdot \frac{\partial \tilde{h}_{\ell,i}}{\partial \boldsymbol{W}_\ell[i,j]} \\
&= \frac{\partial \mathcal{L}}{\partial h_{\ell,i}} \cdot a'(\tilde{h}_{\ell,i}) \cdot h_{\ell-1,j}
\end{aligned}
$$

#### 导数结构示意图 `[P.12]`

$$
\frac{\partial \mathcal{L}}{\partial \boldsymbol{W}_\ell[i,j]} = \frac{\partial \mathcal{L}}{\partial h_{\ell,i}} \cdot a'(\tilde{h}_{\ell,i}) \cdot h_{\ell-1,j}
$$

![权重偏导数的反向传播结构示意图](assets/Lecture06/p12_bp_weight_schematic.png)
*图：$\dfrac{\partial \mathcal{L}}{\partial \boldsymbol{W}_\ell[i,j]}$ 的反向传播局部计算结构 `[P.12]`*

> **核心结论**：要计算 $\dfrac{\partial \mathcal{L}}{\partial \boldsymbol{W}_\ell[i,j]}$，**关键在于计算偏导数 $\dfrac{\partial \mathcal{L}}{\partial h_{\ell,i}}$**。

### 2.3 对隐藏层输出的偏导 $\dfrac{\partial \mathcal{L}}{\partial h_{\ell,i}}$ `[P.13-14]`

#### 推导 (Derivation) `[P.13]`

由于第 $\ell$ 层节点 $h_{\ell,i}$ 会通过权重矩阵 $\boldsymbol{W}_{\ell+1}$ 影响第 $\ell+1$ 层的所有节点 $h_{\ell+1,1}, h_{\ell+1,2}, \dots, h_{\ell+1,m}$，进而影响损失 $\mathcal{L}$：

![隐层节点 h_{l,i} 发散连接至下一层节点的示意图](assets/Lecture06/p13_bp_hidden_path.png)
*图：$h_{\ell,i}$ 经 $\boldsymbol{W}_{\ell+1}$ 影响下一层所有神经元 $h_{\ell+1,1}, \dots, h_{\ell+1,m}$ `[P.13]`*

由多元链式法则可得：

$$
\begin{aligned}
\frac{\partial \mathcal{L}}{\partial h_{\ell,i}}
&= \sum_{j=1}^m \left[\frac{\partial \mathcal{L}}{\partial h_{\ell+1,j}} \cdot \frac{\partial h_{\ell+1,j}}{\partial h_{\ell,i}}\right] \\
&= \sum_{j=1}^m \left[\frac{\partial \mathcal{L}}{\partial h_{\ell+1,j}} \cdot \frac{\partial h_{\ell+1,j}}{\partial \tilde{h}_{\ell+1,j}} \cdot \frac{\partial \tilde{h}_{\ell+1,j}}{\partial h_{\ell,i}}\right] \\
&= \sum_{j=1}^m \left[\frac{\partial \mathcal{L}}{\partial h_{\ell+1,j}} \cdot a'(\tilde{h}_{\ell+1,j}) \cdot \boldsymbol{W}_{\ell+1}[j,i]\right]
\end{aligned}
$$

#### 表达式中的递推结构 `[P.14]`

$$
\frac{\partial \mathcal{L}}{\partial h_{\ell,i}} = \sum_{j=1}^m \left[\frac{\partial \mathcal{L}}{\partial h_{\ell+1,j}} \cdot a'(\tilde{h}_{\ell+1,j}) \cdot \boldsymbol{W}_{\ell+1}[j,i]\right]
$$

![隐层偏导数反向递推求和结构示意图](assets/Lecture06/p14_bp_hidden_recursive.png)
*图：$\dfrac{\partial \mathcal{L}}{\partial h_{\ell,i}}$ 由下一层各节点梯度乘以局部激活导数与连接权重后求和得到 `[P.14]`*

### 2.4 输出层初始梯度 (Initial Derivative of the Loss) `[P.15]`

反向递推需要从最后一层输出 $h_L$ 对损失函数 $\mathcal{L}$ 的初始偏导数开始：

1. **回归损失**：$\mathcal{L} = \dfrac{1}{2} |y - h_L|^2$

$$
\frac{\partial \mathcal{L}}{\partial h_L} = h_L - y
$$

2. **二分类交叉熵损失**：$\mathcal{L} = -y \log h_L - (1-y) \log(1-h_L)$

$$
\frac{\partial \mathcal{L}}{\partial h_L} = -\frac{y}{h_L} + \frac{1-y}{1-h_L} = \frac{h_L - y}{h_L(1-h_L)}
$$

> **原课件注**：`[P.15]` 原文写作 $\dfrac{\partial \mathcal{L}}{\partial h_L} = \dfrac{h_L - y}{h_L}$，漏写了分母中的因子 $(1 - h_L)$。严谨结果应为 $\dfrac{h_L - y}{h_L(1 - h_L)}$。（注：若输出层采用 Sigmoid 激活 $h_L = \sigma(\tilde{h}_L)$，由于 $\sigma'(\tilde{h}_L) = h_L(1-h_L)$，则对激活前变量的导数 $\dfrac{\partial \mathcal{L}}{\partial \tilde{h}_L} = h_L - y$。）

### 2.5 梯度的完整计算图 (The Whole Computation Graph of Gradient) `[P.16-17]`

反向传播的整体计算分为以下**两个步骤**：

#### 步骤 1：反向递推计算 $\dfrac{\partial \mathcal{L}}{\partial \boldsymbol{h}_\ell}$ `[P.16]`

![梯度的反向传播计算图示意](assets/Lecture06/p16_bp_computation_graph.png)
*图：从输出端 $\mathcal{L}$ 出发逐层反向传播计算 $\dfrac{\partial \mathcal{L}}{\partial \boldsymbol{h}_\ell}$ `[P.16]`*

写成矩阵与向量形式：

$$
\frac{\partial \mathcal{L}}{\partial \boldsymbol{h}_\ell} = \boldsymbol{W}_{\ell+1}^T \left(\widetilde{\boldsymbol{g}}_{\ell+1} \odot \frac{\partial \mathcal{L}}{\partial \boldsymbol{h}_{\ell+1}}\right)
$$

其中 $\odot$ 表示逐元素乘积（Hadamard 积），且：

$$
\widetilde{\boldsymbol{g}}_{\ell+1} = \left[\frac{\partial h_{\ell+1,1}}{\partial \tilde{h}_{\ell+1,1}}, \cdots, \frac{\partial h_{\ell+1,m}}{\partial \tilde{h}_{\ell+1,m}}\right]^T
$$

#### 步骤 2：计算权重梯度 $\dfrac{\partial \mathcal{L}}{\partial \boldsymbol{W}_\ell}$ `[P.17]`

![步骤 2 计算权重元素偏导数的示意图](assets/Lecture06/p17_bp_step2_schematic.png)
*图：利用已求得的 $\dfrac{\partial \mathcal{L}}{\partial h_{\ell,i}}$ 乘以局部导数 $a'(\tilde{h}_{\ell,i})$ 与前一层激活值 $h_{\ell-1,j}$ 得到权重梯度 `[P.17]`*

标量形式：

$$
\frac{\partial \mathcal{L}}{\partial \boldsymbol{W}_\ell[i,j]} = \frac{\partial \mathcal{L}}{\partial h_{\ell,i}} \times a'(\tilde{h}_{\ell,i}) \times h_{\ell-1,j}
$$

写成矩阵形式：

$$
\frac{\partial \mathcal{L}}{\partial \boldsymbol{W}_\ell} = \left(\widetilde{\boldsymbol{g}}_\ell \odot \frac{\partial \mathcal{L}}{\partial \boldsymbol{h}_\ell}\right) \boldsymbol{h}_{\ell-1}^T
$$

---

## 三、典型神经网络 (Typical Neural Networks) `[P.18]`

> 本节为课件第三章主题过渡页 `[P.18]`，涵盖 CNN、RNN（含 LSTM）、基于 Transformer 的网络（BERT、GPT）以及 GNN。

### 3.1 卷积神经网络 (Convolutional Neural Networks, CNN) `[P.19]`

- 全连接神经网络（又称**多层感知机 (Multilayer Perceptron, MLP)**）的局限性：
  1. 参数量极其庞大，容易导致**过拟合 (Overfitting)**；
  2. 完全没有考虑或利用数据的结构信息。
- **卷积神经网络 (CNN)** 旨在利用图像/视觉数据中的空间结构特性（例如**平移不变性 (Translational Invariance)**）。

![CNN 典型层级结构示意图（卷积、下采样与全连接）](assets/Lecture06/p19_cnn_overview.png)
*图：CNN 整体架构示意（输入、卷积特征图、下采样、全连接层与输出）`[P.19]`*

> **原课件注**：`[P.19]` 英文将 *Multilayer Perceptron* 误拼为 *multilayer perception*。

#### 3.1.1 卷积操作 (Convolution Operations) `[P.20-21]`

##### 一维卷积操作示意 `[P.20]`

![一维卷积操作及滤波器示意图](assets/Lecture06/p20_conv1d.png)
*图：一维卷积示意——输入序列 $[0, 1, 2, -1, 1, -3, 0]$ 与滤波器 $[1, 0, -1]$ 滑窗运算得到 $[-2, 2, 1, 2, 1]$ `[P.20]`*

- **与 MLP 的核心区别**：
  - **局部连接 (Local Connectivity)**：每个神经元仅与上一层中的一部分神经元相连；
  - **参数共享 (Parameter Sharing)**：不同位置神经元使用相同的权重参数（绑定在一起）。

##### 二维卷积操作示意 `[P.21]`

![二维图像与三维滤波器卷积示意](assets/Lecture06/p21_conv2d.png)
*图：尺寸为 $32 \times 32 \times 3$（高 $\times$ 宽 $\times$ 深度/通道）的图像与 $5 \times 5 \times 3$ 滤波器进行局部连接卷积运算 `[P.21]`*

#### 3.1.2 特征图与步幅 (Feature Maps & Stride) `[P.22-25]`

##### 特征图 (Feature Maps) `[P.22]`

- 将 $5 \times 5 \times 3$ 滤波器在 $32 \times 32 \times 3$ 图像的两个空间维度上滑动（步幅为 1、无填充），生成尺寸为 **$28 \times 28 \times 1$** 的**激活图 (Activation Map)**（即**特征图 (Feature Map)**）。

![滤波器滑动生成 28×28×1 激活图示意](assets/Lecture06/p22_feature_map.png)
*图：单个 $5 \times 5 \times 3$ 滤波器在所有空间位置滑动卷积生成 $28 \times 28 \times 1$ 激活图 `[P.22]`*

##### 步幅 (Stride) 对卷积过程的影响 `[P.23]`

- 以 $7 \times 7$ 输入特征图和 $3 \times 3$ 卷积核为例：
  - **$\text{Stride} = 1$**（每次移动 1 格）：单行/单列共产生 $5$ 个输出位置（图中展示了其中前 3 个与最末位置，或按示意展示 4 个窗口）；
  - **$\text{Stride} = 2$**（每次移动 2 格）：单行/单列恰好产生 $3$ 个输出位置。

![Stride=1 与 Stride=2 滑动窗口对比示意图](assets/Lecture06/p23_stride.png)
*图：$7 \times 7$ 输入上 $3 \times 3$ 卷积核在 $\text{Stride}=1$ 与 $\text{Stride}=2$ 下的滑动方式 `[P.23]`*

##### 多滤波器卷积 (Multiple Filters) `[P.24]`

- 使用另一个 $5 \times 5 \times 3$ 滤波器对同一输入图像卷积，会生成另一张尺寸相同的激活图（$28 \times 28 \times 1$）。

![第二个滤波器生成另一张激活图示意](assets/Lecture06/p24_two_filters.png)
*图：使用第二个 $5 \times 5 \times 3$ 滤波器生成另一张 $28 \times 28 \times 1$ 激活图 `[P.24]`*

- 使用多个滤波器（例如 6 个 $5 \times 5 \times 3$ 滤波器）进行卷积，可将所有激活图沿通道维堆叠，得到 $28 \times 28 \times 6$ 的输出特征张量。

![卷积层使用 6 个滤波器输出 28×28×6 激活图示意](assets/Lecture06/p24_multi_filters.png)
*图：多个滤波器构成卷积层，将 $32 \times 32 \times 3$ 输入映射为 $28 \times 28 \times 6$ 激活图 `[P.24]`*

##### 为什么需要多个滤波器？ `[P.25]`

- 不同的滤波器负责识别图像中的不同模式（例如锐化、边缘检测、强边缘检测等）。

![不同 3×3 卷积核对图像滤波的效果对比](assets/Lecture06/p25_filter_examples.png)
*图：原图（Original）与三种典型 $3 \times 3$ 滤波器效果对比——锐化（Sharpen）、边缘检测（Edge Detect）、强边缘检测（Strong Edge Detect）`[P.25]`*

图中展示的三种滤波器矩阵为：

- **锐化 (Sharpen)**：$\begin{bmatrix} 0 & -1 & 0 \\ -1 & 5 & -1 \\ 0 & -1 & 0 \end{bmatrix}$
- **边缘检测 (Edge Detect)**：$\begin{bmatrix} 0 & 1 & 0 \\ 1 & -4 & 1 \\ 0 & 1 & 0 \end{bmatrix}$
- **强边缘检测 (Strong Edge Detect)**：$\begin{bmatrix} -1 & -2 & -1 \\ 0 & 0 & 0 \\ 1 & 2 & 1 \end{bmatrix}$

#### 3.1.3 池化层与 CNN 图像分类示例 (Pooling & CNN Illustration) `[P.26-27]`

##### 池化 (Pooling) `[P.26]`

![最大池化（2×2 窗口、步幅 2）操作示意图](assets/Lecture06/p26_max_pooling.png)
*图：单通道切片上的 $2 \times 2$ 最大池化（$\text{stride}=2$）示例 `[P.26]`*

- **池化的作用与特点**：
  1. 降低空间维度（减少参数与计算量）；
  2. 引入非线性；
  3. 保持一定程度的空间不变性；
  4. 并非每一层都必须使用池化。
- **CNN 基本组成单元**：由 **卷积 (Convolution) + ReLU + 最大池化 (Max-pooling)** 构成。

![卷积 + ReLU + 最大池化基本模块示意](assets/Lecture06/p26_conv_relu_pool.png)
*图：CNN 基本单元（$32 \times 32 \times 3 \xrightarrow{\text{CONV, ReLU (6 个 } 5\times 5\times 3\text{)}} 28 \times 28 \times 6 \xrightarrow{\text{Max-Pooling}} 14 \times 14 \times 6$）`[P.26]`*

##### CNN 图像分类流程示意 `[P.27]`

![CNN 图像分类逐层特征可视化及输出概率示意](assets/Lecture06/p27_cnn_classification.png)
*图：以汽车图像为例的 CNN 图像分类过程（多组 CONV–RELU–POOL 层提取层级特征，最后经 FC 层输出 `car / truck / airplane / ship / horse` 类别得分）`[P.27]`*

#### 3.1.4 典型 CNN 架构 (Several Typical CNNs) `[P.28-31]`

##### 1) LeNet `[P.28]`

- 经典结构：`CONV - POOL - CONV - POOL - FC - FC`

![LeNet 网络结构示意图](assets/Lecture06/p28_lenet.png)
*图：LeNet 网络结构示意 `[P.28]`*

##### 2) AlexNet `[P.29]`

![AlexNet 网络结构示意图](assets/Lecture06/p29_alexnet.png)
*图：AlexNet 双路 GPU 分支架构示意图 `[P.29]`*

各层特征图尺寸汇总表：

| Input | Conv1 | MaxPool1 | Conv2 | MaxPool2 | Conv3 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| $227 \times 227 \times 3$ | $55 \times 55 \times 96$ | $27 \times 27 \times 96$ | $27 \times 27 \times 256$ | $13 \times 13 \times 256$ | $13 \times 13 \times 384$ |

| Conv4 | Conv5 | MaxPool3 | FC6 | FC7 | FC8 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| $13 \times 13 \times 384$ | $13 \times 13 \times 256$ | $6 \times 6 \times 256$ | $4096$ | $4096$ | $1000$ |

> **原课件注**：`[P.29]` 上方 AlexNet 原论文示意图将输入标为 `224`，而下方表格按实际卷积尺寸匹配写作 $227 \times 227 \times 3$（因为 $(227 - 11)/4 + 1 = 55$）。

##### 3) ResNet `[P.30-31]`

- 单纯堆叠网络层数并不一定带来性能提升，反而可能**损害性能**（即退化现象：更深的 56 层网络在训练集和测试集上的误差均高于 20 层网络）。`[P.30]`

![20 层与 56 层普通网络的训练误差与测试误差对比曲线](assets/Lecture06/p30_resnet_degradation.png)
*图：20 层与 56 层普通网络在迭代过程中的训练误差（左）与测试误差（右）对比 `[P.30]`*

- 原因之一是**更深的模型更难训练**。`[P.30]`
- **ResNet** 通过在层间引入 **“快捷连接” (shortcut connection)**（恒等映射）来缓解深层网络的训练困难。`[P.30]`

- **残差块 (Residual Block)** 与深层堆叠结构 `[P.31]`：
  - 将学习目标改为残差函数 $\mathcal{F}(\boldsymbol{x})$，输出为 $\mathcal{F}(\boldsymbol{x}) + \boldsymbol{x}$ 后再经 ReLU 激活。
  - 在 ILSVRC 2015 分类任务中夺冠的 ResNet 模型层数高达 **152 层**！

![ResNet 残差块结构示意图](assets/Lecture06/p31_residual_block.png)
*图：ResNet 残差块（包含两层卷积及恒等映射快捷连接 $\mathcal{F}(x) + x$）`[P.31]`*

![ResNet 多层残差块堆叠架构示意图](assets/Lecture06/p31_resnet_stack.png)
*图：ResNet 典型残差块堆叠示意（`7x7 conv, 64/2`、`Pool`、多组 `3x3 conv` 残差块、`Pool`、`FC 1000`、`Softmax`）`[P.31]`*

> **原课件注**：`[P.31]` 英文将 *winning* 误拼为 *wining*。

#### 3.1.5 分类之外的典型视觉应用 (Typical Applications beyond Classification) `[P.32]`

CNN 还广泛用于语义分割（Semantic Segmentation）、分类+定位（Classification + Localization）、目标检测（Object Detection）和实例分割（Instance Segmentation）等任务。

![CNN 在语义分割、分类定位、目标检测与实例分割中的典型应用](assets/Lecture06/p32_cv_tasks.png)
*图：视觉任务对比——语义分割、分类+定位、目标检测、实例分割 `[P.32]`*

---

### 3.2 循环神经网络 (Recurrent Neural Networks, RNN) `[P.33-39]`

#### 3.2.1 基础 RNN (Vanilla RNNs) `[P.33-34]`

##### 折叠形式与更新方程 `[P.33]`

- 基础（Vanilla）RNN 可由两个方程描述：
  1. **隐藏状态更新方程 (Hidden State Updating Equation)**：

$$
h_t = f_h(h_{t-1}, x_t)
$$

  2. **输出方程 (Output)**：

$$
y_t = f_o(h_t)
$$

![基础 RNN 折叠单元结构图](assets/Lecture06/p33_rnn_cell.png)
*图：基础 RNN 单元（输入 $x_t$、带自循环的隐藏状态 $h_t$ 及输出 $y_t$）`[P.33]`*

- 例如，$f_h(\cdot)$ 和 $f_o(\cdot)$ 可具体取为：

$$
h_t = \tanh(W_{hh} h_{t-1} + W_{xh} x_t)
$$

$$
y_t = W_{hy} h_t \quad \text{或} \quad y_t = \operatorname{softmax}(W_{hy} h_t)
$$

##### 按时间展开 (Unfolding the RNN over Time) `[P.34]`

![RNN 按时间步展开的结构示意图](assets/Lecture06/p34_rnn_unfolded.png)
*图：将 RNN 按时间展开（各时间步共享同一个参数化转移函数 $f_W$，从 $h_0$ 逐步更新至 $h_T$）`[P.34]`*

#### 3.2.2 输出类型 (Output Types) `[P.35-38]`

##### 1) 多对多 (Many to Many) `[P.35]`

![多对多 RNN 结构示例](assets/Lecture06/p35_rnn_many_to_many.png)
*图：多对多 RNN——如输入 `START, 'how', 'are'`，每步输出 `'how', 'are', ..., 'you'` `[P.35]`*

- **典型应用**：语言模型（Language Model）、视频逐帧分类（Frame Classification in Video）等。

##### 2) 多对一 (Many to One) `[P.36]`

![多对一 RNN 结构示例](assets/Lecture06/p36_rnn_many_to_one.png)
*图：多对一 RNN——输入 `'I', 'feel', 'comfortable'`，仅在末尾输出 `'positive' or 'negative'` `[P.36]`*

- **典型应用**：序列分类（Sequence Classification）、情感分析（Sentiment Analysis）等。

##### 3) 一对多 (One to Many) `[P.37]`

![一对多 RNN 用于图像描述生成示例](assets/Lecture06/p37_rnn_one_to_many.png)
*图：一对多 RNN——CNN 提取图像特征 $x_1$ 作为初始输入，逐步自回归生成描述 “Two people walking on the beach with surfboards” `[P.37]`*

- **典型应用**：图像描述生成（Image Captioning）等。

##### 4) 多对一 + 一对多（编码器-解码器） `[P.38]`

![编码器-解码器 RNN 架构示例](assets/Lecture06/p38_rnn_enc_dec.png)
*图：多对一（Encoder）+ 一对多（Decoder）结构——将英文 `'the', 'weather', 'is'` 编码为 $h_T$ 后解码生成中文 `'天', '气'` `[P.38]`*

- **典型应用**：机器翻译（Machine Translation）、句子特征提取（Sentence Feature Extraction）等。

> **原课件注**：`[P.38]` 右侧 Decoder 的两个输出框标签均误标为 $y_1$，第二个输出框按时间步应为 $y_2$。

#### 3.2.3 长短期记忆网络 (LSTM) `[P.39]`

- 为了增强记忆远距离上下文信息的能力，**长短期记忆网络 (Long Short-Term Memory, LSTM)** 不再直接使用 $h_t = \tanh(W_{hh} h_{t-1} + W_{xh} x_t)$ 更新隐藏状态。
- 相反，它引入了一个额外的**细胞状态 (Cell State)** $C_t$ 来记忆时间步 $t$ 的 RNN 状态，并按以下方程更新隐藏状态：

**门控 (Gates)**：

1. 输入门：$i_t = \sigma\!\left(W_i [x_t, h_{t-1}]\right)$
2. 遗忘门：$f_t = \sigma\!\left(W_f [x_t, h_{t-1}]\right)$
3. 输出门：$o_t = \sigma\!\left(W_o [x_t, h_{t-1}]\right)$

**候选状态**：

4. $\tilde{C}_t = \tanh\!\left(W_g [x_t, h_{t-1}]\right)$

**细胞状态与隐藏状态输出 (Outputs)**：

5. $C_t = f_t \odot C_{t-1} + i_t \odot \tilde{C}_t$（或写作 $f_t * C_{t-1} + i_t * \tilde{C}_t$，其中 $*$ / $\odot$ 表示逐元素相乘）
6. $h_t = \tanh(C_t) \odot o_t$

![LSTM 单元内部门控与细胞状态传递结构图](assets/Lecture06/p39_lstm_cell.png)
*图：LSTM 单元结构（含遗忘门 $f_t$、输入门 $i_t$、候选细胞状态 $\tilde{C}_t$、输出门 $o_t$ 及顶部的细胞状态线性传送带 $C_{t-1} \to C_t$）`[P.39]`*

> **原课件注**：`[P.39]` 第 5 式原课件误写为 $C_t = \sigma(f_t * C_{t-1} + i_t * \tilde{C}_t)$，多套了一层外侧 $\sigma(\cdot)$。标准 LSTM 公式（以及右侧单元结构图）中，细胞状态更新路径是纯线性的加法更新，**没有**外层 $\sigma(\cdot)$，即 $C_t = f_t * C_{t-1} + i_t * \tilde{C}_t$。此外，各门控表达式省略了偏置项 $b_i, b_f, b_o, b_g$。

---

### 3.3 基于 Transformer 的神经网络 (Transformer-based Neural Networks) `[P.40-45]`

#### 3.3.1 RNN 的局限性与 Transformer 概览 `[P.40-42]`

- **RNN 存在的问题** `[P.40]`：
  1. 难以捕获文档中的**长距离依赖 (long-term dependencies)**；
  2. 仅允许顺序串行执行，无法充分利用 GPU 中的**并行计算资源 (parallel computation resources)**。
- **BERT**（Bidirectional Encoder Representations from Transformers）和 **GPT** 等模型均采用了基于 Transformer 的“全连接”注意力结构。`[P.40]`

![BERT 的双向 Transformer 编码器结构示意图](assets/Lecture06/p40_bert_transformer.png)
*图：基于 Transformer 编码器的 BERT 结构示意（输入词元 $w_1 \dots w_5$ 经 Embedding 后送入多层全连接 Trm 编码器，输出表征 $O_i \in \mathbb{R}^H$）`[P.40]`*

- **Transformer 完整编码器-解码器架构** `[P.41]`：左侧为堆叠 $N\times$ 的 **Encoder**（含多头自注意力与前馈网络），右侧为堆叠 $N\times$ 的 **Decoder**（含掩码多头注意力、编码器-解码器交叉多头注意力与前馈网络），配合位置编码（Positional Encoding）、残差连接与层归一化（Add & Norm）以及线性层与 Softmax 输出概率。

![Transformer 经典 Encoder-Decoder 整体架构图](assets/Lecture06/p41_transformer_arch.png)
*图：Transformer 编码器-解码器完整架构（红框标出三个多头注意力模块）`[P.41]`*

- **编码器内部结构展开** `[P.42]`：左侧展示两层堆叠的 Encoder（`Thinking`、`Machines` 经位置编码后依次通过 `Self-Attention`、`Add & Normalize`、`Feed Forward`、`Add & Normalize`）；右侧放大展示单个 Encoder 内部——输入 $\boldsymbol{x}_1, \boldsymbol{x}_2$ 先经 **Self-Attention** 得到上下文表征 $\boldsymbol{z}_1, \boldsymbol{z}_2$，再分别送入共享参数的 **Feed Forward Neural Network** 输出 $\boldsymbol{r}_1, \boldsymbol{r}_2$。

![Transformer 编码器堆叠结构与单层内部细节](assets/Lecture06/p42_transformer_encoder.png)
*图：左：堆叠编码器结构（含虚线残差连接）；右：单个编码器内部的自注意力与前馈神经网络数据流 `[P.42]`*

#### 3.3.2 自注意力机制 (Self-Attention Mechanism) `[P.43-44]`

##### 步骤 (1) Query / Key / Value 与步骤 (2) Query-Key 相似度 `[P.43]`

- **(1) 生成查询 (query)、键 (key)、值 (value)**：对每个输入词元向量 $\boldsymbol{x}^{(t)}$（$t = 1, \dots, T$），分别乘以可学习投影矩阵 $\boldsymbol{W}_q, \boldsymbol{W}_k, \boldsymbol{W}_v$：

$$
\boldsymbol{q}^{(t)} = \boldsymbol{W}_q \boldsymbol{x}^{(t)}, \qquad \boldsymbol{k}^{(t)} = \boldsymbol{W}_k \boldsymbol{x}^{(t)}, \qquad \boldsymbol{v}^{(t)} = \boldsymbol{W}_v \boldsymbol{x}^{(t)}
$$

- **(2) 计算 Query-Key 相似度**：以当前输入词元 $\boldsymbol{x}^{(2)}$ 为例，计算其查询向量 $\boldsymbol{q}^{(2)}$ 与序列中所有键向量 $\boldsymbol{k}^{(i)}$ 的点积相似度：

$$
\omega_{2,i} = \left(\boldsymbol{q}^{(2)}\right)^T \boldsymbol{k}^{(i)}, \qquad i = 1, 2, \dots, T
$$

![自注意力机制步骤 1（Q/K/V 生成）与步骤 2（Query-Key 相似度计算）](assets/Lecture06/p43_self_attn_qkv_sim.png)
*图：自注意力机制前两步——（1）生成 $\boldsymbol{q}, \boldsymbol{k}, \boldsymbol{v}$；（2）计算 $\boldsymbol{q}^{(2)}$ 与各 $\boldsymbol{k}^{(i)}$ 的内积相似度 $\omega_{2,i}$ `[P.43]`*

##### 步骤 (3) 注意力权重与步骤 (4) 加权输出 `[P.44]`

- **(3) 计算注意力权重 (Attention Weight)**：对缩放后的相似度分数进行 Softmax 归一化：

$$
\alpha_{2,i} = \operatorname{softmax}\!\left(\frac{\omega_{2,i}}{\sqrt{d_k}}\right) = \frac{\exp\!\left(\omega_{2,i}/\sqrt{d_k}\right)}{\sum_{j=1}^T \exp\!\left(\omega_{2,j}/\sqrt{d_k}\right)}
$$

![自注意力机制步骤 3（注意力权重计算）](assets/Lecture06/p44_step3_weight.png)
*图：自注意力步骤（3）——通过缩放 Softmax 将相似度 $\omega_{2,i}$ 归一化为注意力权重 $\alpha_{2,i}$ `[P.44]`*

- **(4) 生成输出 (Output)**：注意这些注意力分数是**特定于当前输入词元的**，最终输出 $\boldsymbol{z}^{(2)}$ 为所有值向量 $\boldsymbol{v}^{(j)}$ 的加权和：

$$
\boldsymbol{z}^{(2)} = \sum_{j=1}^T \alpha_{2,j} \boldsymbol{v}^{(j)}
$$

![自注意力机制步骤 4（加权求和输出）](assets/Lecture06/p44_step4_output.png)
*图：自注意力步骤（4）——利用注意力权重 $\alpha_{2,j}$ 对值向量 $\boldsymbol{v}^{(j)}$ 加权求和得到输出 $\boldsymbol{z}^{(2)}$ `[P.44]`*

> **原课件注**：`[P.44]` 存在三处小笔误/绘图瑕疵：(a) 左侧蓝框将 *attention weight* 误写为 *attention weigh*；(b) 右上角 $\alpha_{2,i} = \operatorname{softmax}(\omega_{2,i}/\sqrt{d_k})$ 省略了对所有 $j=1,\dots,T$ 的归一化分母说明（上文已补全）；(c) 上下两张示意图中来自各输入左侧的水平连线误接到了 $\boldsymbol{k}^{(i)}$ 方框，在步骤（4）加权输出中逻辑上应连接至值向量 $\boldsymbol{v}^{(i)}$（右侧公式已正确写为 $\boldsymbol{v}^{(j)}$）。

#### 3.3.3 多头注意力机制 (Multi-Head Attention) `[P.45]`

- 通过 $h$ 组独立的线性投影与**缩放点积注意力 (Scaled Dot-Product Attention)** 并行计算，将各头输出拼接（Concat）后再经线性变换（Linear）得到最终输出。
- **每个注意力头负责捕获不同的语义关系/含义**（如下图所示，一个头将代词 `it` 关联至 `animal`（因 *tired*），另一个头将 `it` 关联至 `street`（因 *wide*））。

![多头注意力机制结构图](assets/Lecture06/p45_multihead_attn.png)
*图：多头注意力（Multi-Head Attention）结构图（$h$ 个并行缩放点积注意力头拼接后经线性投影输出）`[P.45]`*

![两个不同注意力头对代词 it 的语义关注可视化](assets/Lecture06/p45_attn_vis.png)
*图：多头注意力可视化示例——左侧头（`... because it was too tired`）重点关注 `animal`，右侧头（`... because it was too wide`）重点关注 `street` `[P.45]`*

---

### 3.4 图神经网络 (Graph Neural Networks, GNN) `[P.46]`

![图卷积神经网络（GCN）层级消息传递与 ReLU 激活示意图](assets/Lecture06/p46_gcn.png)
*图：图卷积神经网络（GCN）信息聚合与多层演化示意 `[P.46]`*

- 第 $i$ 个节点在第 $(\ell + 1)$ 层的隐藏表征（Hidden Representation）可表示为：

$$
\boldsymbol{h}_i^{\ell+1} = \sigma\!\left(\boldsymbol{W}_1^\ell \boldsymbol{h}_i^\ell + \sum_{j \in \mathcal{N}_i} \boldsymbol{W}_2^\ell \boldsymbol{h}_j^\ell\right)
$$

其中 $\mathcal{N}_i$ 表示节点 $i$ 的邻居集合，$\boldsymbol{W}_1^\ell$ 作用于节点自身特征，$\boldsymbol{W}_2^\ell$ 作用于邻居节点聚合特征，$\sigma(\cdot)$ 为激活函数。

> **原课件注**：`[P.46]` 插图顶部标题将 *Networks* 误拼为 *Nettworks*。
