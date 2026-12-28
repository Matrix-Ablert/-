# Lecture 08：决策树 (Decision Trees)

> **课程信息**：中山大学《机器学习》（Machine Learning）｜授课教师：苏勤亮（Qinliang Su）｜原课件：[`Lecture8-Decision Trees.pdf`](../课件/苏勤亮PPT/Lecture8-Decision%20Trees.pdf)｜日期：`11/7/24`｜总页数：`24` 页

## 课程大纲 (Outline) `[P.1-2]`

1. 引言 (Introduction)
2. 选择扩展属性的标准 (Criteria to Choose Expanding Attributes)
3. 决策树学习 (Decision Tree Learning)

---

## 一、引言 (Introduction) `[P.3]`

### 1.1 什么是决策树？ (What is Decision Tree?) `[P.3]`

给定如下数据集，我们希望根据样本的**属性 (Attributes)** 来预测其**结果 (Outcome)**（即是否喜欢该电影 `Liked?`）：

| 编号 | 类型 (`Type`) | 时长 (`Length`) | 导演 (`Director`) | 知名演员 (`Famous actors`) | 喜欢？(`Liked?`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | Comedy | Short | Adamson | No | Yes |
| 2 | Animated | Short | Lasseter | No | No |
| 3 | Drama | Medium | Adamson | No | Yes |
| 4 | Animated | Long | Lasseter | Yes | No |
| 5 | Comedy | Long | Lasseter | Yes | No |
| 6 | Drama | Medium | Singer | Yes | Yes |
| 7 | Animated | Short | Singer | No | Yes |
| 8 | Comedy | Long | Adamson | Yes | Yes |
| 9 | Drama | Medium | Lasseter | No | Yes |

> 表中前四列（`Type`、`Length`、`Director`、`Famous actors`）为输入**属性**，最后一列（`Liked?`）为待预测的**结果 / 标签**。

### 1.2 决策树的结构与学习问题 `[P.4]`

- 与此前学习的线性分类器、支持向量机、神经网络等分类器不同，**决策树 (Decision Tree, DT)** 通过构建一棵由属性构成的树来将数据划分到不同类别中。
- **决策树的结构**：
  - **内部节点 (Internal nodes)**：对应各个**属性**；
  - **叶节点 (Leaf nodes)**：对应最终的**结果（类别）**；
  - **边 (Edges)**：对应**属性的取值（或取值区间）**。

![决策树基本结构示意图](assets/Lecture08/p04_dt_structure.png)
*图：决策树基本结构示意——内部节点为属性（`Att1`–`Att4`），边为属性取值或条件（如 `0`、`1`、`2`、`≥ 3`、`< 3`），叶节点为预测结果（`yes` / `no`） `[P.4]`*

- **学习一棵决策树需要解决的三个核心问题**：
  1. 在每个节点上选择**哪个属性**进行划分？（Which attribute to use at each node?）
  2. 如何**划分属性的取值**？（How to partition the attribute values?）
  3. **何时停止**继续扩展这棵树？（When to stop expanding the tree?）

### 1.3 决策树学习示例 1：二维连续属性 (Decision Tree Learning: Example 1) `[P.5]`

- 给定包含两个连续属性 $x_1$ 和 $x_2$ 的二维二分类数据集（蓝点 `Blue` 与红点 `Red`），如下图所示，我们希望构建一棵决策树来对样本进行分类。
- 通过先按 $x_1 \le 3$ 与 $x_1 > 3$ 划分，再分别在两侧按 $x_2 \le 1$ / $x_2 > 1$ 与 $x_2 \le 3.5$ / $x_2 > 3.5$ 划分，决策树将特征空间切割为若干平行于坐标轴的矩形区域，实现了对该数据集的完美分类。

![二维连续属性数据集、对应决策树与空间划分结果](assets/Lecture08/p05_example1_dt.png)
*图：示例 1——原始二维样本分布（左上）、学习得到的决策树（中下）及对应的轴对齐空间划分（右上） `[P.5]`*

#### 预测新样本 `[P.6]`

- 从该示例可以看出，构建决策树需要决定：
  - 每一步使用**哪个属性**；
  - 如何**划分该属性的取值**。
- 对于一个新到来的样本（如左下图中绿色五角星），根据其属性取值从**根节点**出发沿着对应分支一路走向**叶节点**，即可读出其预测类别（路径 $x_1 \le 3 \to x_2 > 1 \to \text{Red}$）。

![新样本在划分空间中的位置与决策树推理路径](assets/Lecture08/p06_predict_example.png)
*图：示例 1 预测示意——新样本（绿色五角星，左图）沿着红色高亮路径到达叶节点，被判定为 `Red`（右图） `[P.6]`*

### 1.4 决策树学习示例 2：打球天气数据集 (Decision Tree Learning: Example 2) `[P.7]`

给定如下经典“是否打球”数据集（14 天），构建一棵决策树，根据四个属性取值决定是否外出打球（`play`）：

| 天 (`day`) | 天气 (`outlook`) | 温度 (`temperature`) | 湿度 (`humidity`) | 风力 (`wind`) | 打球 (`play`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | sunny | hot | high | weak | no |
| 2 | sunny | hot | high | strong | no |
| 3 | overcast | hot | high | weak | yes |
| 4 | rain | mild | high | weak | yes |
| 5 | rain | cool | normal | weak | yes |
| 6 | rain | cool | normal | strong | no |
| 7 | overcast | cool | normal | strong | yes |
| 8 | sunny | mild | high | weak | no |
| 9 | sunny | cool | normal | weak | yes |
| 10 | rain | mild | normal | weak | yes |
| 11 | sunny | mild | normal | strong | yes |
| 12 | overcast | mild | high | strong | yes |
| 13 | overcast | hot | normal | weak | yes |
| 14 | rain | mild | high | strong | no |

![天气打球数据集对应的决策树](assets/Lecture08/p07_tennis_tree.png)
*图：根据打球天气数据集构建的决策树（根节点为 `Outlook`，下接 `Humidity` 与 `Wind`） `[P.7]`*

- **思考题 (Questions)**：
  - a) 为什么首先选择 `outlook`，然后再选择 `humidity` 和 `wind`？
  - b) 为什么在 `humidity` 和 `wind` 之后不再继续扩展？
  - c) 为什么 `temperature` 属性没有出现在树中？

---

## 二、选择扩展属性的标准 (Criteria to Choose Expanding Attributes) `[P.8]`

### 2.1 熵 (Entropy) `[P.9]`

- 在所有候选属性中，应选择**包含信息最多 (contains most information)** 的属性来进行扩展。
- 如何衡量一个属性所包含的信息量？

> **核心思路**：我们需要先衡量一个随机变量的**不确定性程度 (the amount of uncertainties)**。

![三种离散概率分布对比直方图](assets/Lecture08/p09_entropy_distributions.png)
*图：三种不同的四取值离散概率分布——(a) 均匀分布 $(0.25, 0.25, 0.25, 0.25)$；(b) 偏斜分布 $(0.75, 0.25, 0, 0)$；(c) 确定性分布 $(1, 0, 0, 0)$ `[P.9]`*

#### 熵的数学定义 `[P.10]`

- 在数学（信息论）中，随机变量的不确定性程度用**熵 (Entropy)** 来度量。
- **定义 (Definition)**：给定一个服从概率分布 $p(z)$ 的随机变量 $Z$，其熵定义为：

$$
H(Z) = -\sum_{z \in \mathcal{C}} p(z) \log_2 p(z)
$$

  - 其中 $\mathcal{C}$ 是随机变量 $Z$ 所有可能取值的集合（约定 $0 \log_2 0 = 0$）。

#### 熵的计算示例 `[P.11]`

比较上面三种分布（图见 `2.1` 节），哪种分布的熵最大？

- a) $H(Z) = -4 \times 0.25 \log_2 0.25 = 2\text{ bits}$
- b) $H(Z) = -0.75 \log_2 0.75 - 0.25 \log_2 0.25 \approx 0.8133\text{ bits}$
- c) $H(Z) = -1 \log_2 1 = 0\text{ bits}$

> **结论**：分布 **(a)** 的熵最大，而分布 **(c)** 的熵最小。

> **原课件注**：原课件 `[P.11]` 第 b) 项写为 `≈ 0.8133 bits`，实际精确计算值为 $-0.75\log_2 0.75 - 0.25\log_2 0.25 \approx 0.81128 \approx 0.8113\text{ bits}$；不影响分布 (a) 最大、(c) 最小的结论。

#### 伯努利分布的熵与直观理解 `[P.12]`

- 二值（伯努利）随机变量 $Z \in \{0, 1\}$ 的熵随概率 $P(Z = 1)$ 的变化曲线如下所示：

![伯努利随机变量的熵曲线](assets/Lecture08/p12_bernoulli_entropy.png)
*图：伯努利随机变量的熵 $H(Z)$ 关于 $P(Z = 1)$ 的函数图像，在 $P(Z = 1) = 0.5$ 处取得最大值 $1.0$，在 $0$ 和 $1.0$ 处为 $0$ `[P.12]`*

- 熵的度量与我们的直觉完全一致：

> **核心结论**：概率分布越**平坦（均匀）**，随机变量的**不确定性就越大**。

### 2.2 条件熵 (Conditional Entropy) `[P.13]`

- **条件熵 (Conditional Entropy)** $H(Z \mid Y)$：在**已知**随机变量 $Y$ 的取值后，随机变量 $Z$ 的（期望）熵。

$$
H(Z \mid Y = y) = -\sum_{z \in \mathcal{C}} p(z \mid y) \log p(z \mid y)
$$

$$
H(Z \mid Y) = \sum_{y \in \mathcal{T}} P(Y = y) H(Z \mid Y = y)
$$

> **原课件注**：原课件 `[P.13]` 的 $H(Z \mid Y = y)$ 公式中省略了对数底数 `2`，与 `[P.10]` 及 `[P.14]` 一致，此处 $\log$ 均指以 $2$ 为底的对数 $\log_2$。

- **示例 (Example)**：给定如下 $Y$ 与 $Z$ 的联合观测样本（共 6 条记录）：

| $Y$ | $Z$ |
| :---: | :---: |
| t | t |
| t | t |
| t | t |
| t | t |
| f | t |
| f | f |

  - 当 $Y = t$ 时（4 条）：$p(Z = t \mid Y = t) = 1$，$p(Z = f \mid Y = t) = 0 \implies H(Z \mid Y = t) = 0$
  - 当 $Y = f$ 时（2 条）：$p(Z = t \mid Y = f) = 0.5$，$p(Z = f \mid Y = f) = 0.5 \implies H(Z \mid Y = f) = 1$
  - 边缘概率为 $p(Y = t) = 4/6$，$p(Y = f) = 2/6$，因此：

$$
H(Z \mid Y) = \frac{4}{6} \times 0 + \frac{2}{6} \times 1 = \frac{2}{6}
$$

#### 条件熵与熵的比较 `[P.14]`

- 条件熵 $H(Z \mid Y)$ 与原始熵 $H(Z)$ 是不同的。对于上述示例，可以算出 $Z$ 的熵为：

$$
\begin{aligned}
H(Z) &= -p(z = t) \log p(z = t) - p(z = f) \log p(z = f) \\
&= -\frac{5}{6} \log_2 \frac{5}{6} - \frac{1}{6} \log_2 \frac{1}{6} \\
&\approx 0.65
\end{aligned}
$$

> **原课件注**：原课件 `[P.14]` 在推导中重复排版了一行相同的 `= -5/6 log_2 5/6 - 1/6 log_2 1/6`，此处已合并为一行（精确值为 $0.65002 \approx 0.65$）。

- 显然，$H(Z) \approx 0.65$ 大于条件熵 $H(Z \mid Y) = 2/6 \approx 0.33$。

> **核心结论**：不等式 **$H(Z) \ge H(Z \mid Y)$** 恒成立（条件熵不会超过原始熵，即获取额外信息不会增加平均不确定性）。

### 2.3 信息增益 (Information Gain) `[P.15]`

- 随机变量 $Y$ 的**信息增益 (Information Gain, IG)** 定义为：在得知 $Y$ 的取值后，随机变量 $Z$ 的**熵的减少量**：

$$
IG(Y) = H(Z) - H(Z \mid Y)
$$

![信息熵、条件熵与信息增益（互信息）韦恩图](assets/Lecture08/p15_ig_venn.png)
*图：信息熵 $H(Y)$、$H(Z)$、条件熵 $H(Y \mid Z)$、$H(Z \mid Y)$ 与互信息 $I(Y, Z)$ 的关系，信息增益 $IG(Y) = I(Y, Z)$ `[P.15]`*

- 对于上一节的示例，随机变量 $Y$ 的信息增益为：

$$
IG(Y) = 0.65 - 0.33 = 0.32
$$

- **物理意义**：$Y$ 的信息增益表示在已知 $Y$ 取值的条件下，随机变量 $Z$ 的**平均不确定性减少量**（也即 $Y$ 与 $Z$ 的互信息 $I(Y, Z)$）。

---

## 三、决策树学习 (Decision Tree Learning) `[P.16]`

下面以第一节的电影喜好数据集（9 条样本）为例，演示如何利用信息增益自顶向下地构建决策树。

### 3.1 选择根节点 (Choosing the Root Node) `[P.17]`

首先复习该数据集：

| 编号 | 类型 (`Type`) | 时长 (`Length`) | 导演 (`Director`) | 知名演员 (`Famous actors`) | 喜欢？(`Liked?`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | Comedy | Short | Adamson | No | Yes |
| 2 | Animated | Short | Lasseter | No | No |
| 3 | Drama | Medium | Adamson | No | Yes |
| 4 | Animated | Long | Lasseter | Yes | No |
| 5 | Comedy | Long | Lasseter | Yes | No |
| 6 | Drama | Medium | Singer | Yes | Yes |
| 7 | Animated | Short | Singer | No | Yes |
| 8 | Comedy | Long | Adamson | Yes | Yes |
| 9 | Drama | Medium | Lasseter | No | Yes |

- **计算目标变量 `Like`（`Liked?`）的熵**：
  - 由于 9 条记录中有 6 条 `Yes`、3 条 `No`，故 $P(\text{Like} = \text{yes}) = 2/3$，$P(\text{Like} = \text{no}) = 1/3$，从而：

$$
H(\text{Like}) = 0.91
$$

- **计算给定各属性后目标变量的条件熵**：

$$
\begin{aligned}
H(\text{Like} \mid \text{Type}) &= 0.61 \\
H(\text{Like} \mid \text{Length}) &= 0.61 \\
H(\text{Like} \mid \text{Director}) &= 0.36 \\
H(\text{Like} \mid \text{Actor}) &= 0.85
\end{aligned}
$$

#### 计算各属性的信息增益并确定根节点 `[P.18]`

$$
\begin{aligned}
IG(\text{Type}) &= H(\text{Like}) - H(\text{Like} \mid \text{Type}) = 0.3 \\
IG(\text{Length}) &= H(\text{Like}) - H(\text{Like} \mid \text{Length}) = 0.3 \\
IG(\text{Actor}) &= H(\text{Like}) - H(\text{Like} \mid \text{Actor}) = 0.06 \\
IG(\text{Director}) &= H(\text{Like}) - H(\text{Like} \mid \text{Director}) = 0.55
\end{aligned}
$$

- 由于 `Director` 的信息增益最大（$0.55$），因此**应选择 `Director` 作为根节点**。

> **原课件注**：原课件 `[P.17]`–`[P.18]` 采用了两位小数截断/四舍五入值进行演示。若保留四位小数精确计算：$H(\text{Like}) \approx 0.9183$，$H(\text{Like} \mid \text{Type}) = H(\text{Like} \mid \text{Length}) \approx 0.6122$（$IG \approx 0.3061$），$H(\text{Like} \mid \text{Director}) \approx 0.3606$（$IG \approx 0.5577$），$H(\text{Like} \mid \text{Actor}) \approx 0.8455$（$IG \approx 0.0728$）。排序与选择 `Director` 作为根节点的结论完全一致。

### 3.2 构建树：第一步分裂 `[P.19]`

按 `Director`（图中简记为 `D`）的三个取值划分数据后，各分支对应的数据子集如下：

- **`Adamson` 分支**（编号 1、3、8）：结果全为 `Yes`；
- **`Singer` 分支**（编号 6、7）：结果全为 `Yes`；
- **`Lasseter` 分支**（编号 2、4、5、9）：结果既有 `No`（3 条）又有 `Yes`（1 条），仍需继续划分。

![以 Director 为根节点分裂后的部分决策树](assets/Lecture08/p19_movie_tree_step1.png)
*图：第一步分裂后的决策树——`Adamson` 与 `Singer` 分支直接成为叶节点 `Yes`，`Lasseter` 分支待选择下一个属性（`?`） `[P.19]`*

- 由于 `Adamson` 和 `Singer` 两个分支下的所有样本结果均为 `Yes`，**无需再扩展这两个分支**。
- 接下来的问题是：如何在 `Lasseter` 分支下继续选择划分属性？

### 3.3 继续扩展 (Continue to Expand) `[P.20]`

选取 `Director = Lasseter` 后，剩余的数据子集为（4 条记录）：

| 编号 | 类型 (`Type`) | 时长 (`Length`) | 导演 (`Director`) | 知名演员 (`Famous actors`) | 喜欢？(`Liked?`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 2 | Animated | Short | Lasseter | No | No |
| 4 | Animated | Long | Lasseter | Yes | No |
| 5 | Comedy | Long | Lasseter | Yes | No |
| 9 | Drama | Medium | Lasseter | No | Yes |

- **重新计算该子集上的熵与各剩余属性的条件熵**：

$$
H(\text{Like}) = 0.81, \quad H(\text{Like} \mid \text{Type}) = 0, \quad H(\text{Like} \mid \text{Length}) = 0, \quad H(\text{Like} \mid \text{Actor}) = 0.5
$$

- **由此得到信息增益**：

$$
IG(\text{Type}) = 0.81, \quad IG(\text{Length}) = 0.81, \quad IG(\text{Actor}) = 0.31
$$

- 因此，我们应当选择 **`Type`** 或 **`Length`** 属性继续扩展。

> **原课件注**：该子集含 3 条 `No`、1 条 `Yes`，精确熵为 $H(\text{Like}) \approx 0.8113$（原课件截断为 `0.81`）；对应 $IG(\text{Type}) = IG(\text{Length}) \approx 0.8113$，$IG(\text{Actor}) \approx 0.3113$。

#### 得到最终决策树 `[P.21]`

课件在此处选择了属性 **`Type`**（图中简记为 `T`）进行扩展：

- `Animated`（编号 2、4）$\to$ `No`
- `Drama`（编号 9）$\to$ `Yes`
- `Comedy`（编号 5）$\to$ `No`

![电影数据集最终生成的决策树](assets/Lecture08/p21_movie_tree_final.png)
*图：电影数据集最终决策树（根节点 `D` 为 `Director`，`Lasseter` 分支子节点 `T` 为 `Type`） `[P.21]`*

- **这就是最终的决策树！**
- 此时我们停止继续扩展，因为在训练数据中，**每条从根到叶的路径上都只对应唯一的一种输出结果**。

### 3.4 停止扩展的条件 (Stop Expanding Criteria) `[P.22]`

决策树不能无限制地扩展下去，必须在某个时刻停止。常见的停止准则包括：

- 剩余所有样本都具有**相同的标签**（节点已纯）；
- **所有属性**都已使用完毕；
- 树的深度达到了预设的**最大深度限制**；
- 信息增益小于某个**阈值**；
- ……

### 3.5 过拟合问题 (Overfitting Issue) `[P.23]`

- 如果决策树过大或过于复杂，它在**训练数据**上会表现得非常好，但在**测试数据**上可能表现很差——即出现**过拟合 (Overfitting)**。

![决策树节点数与训练集/测试集准确率曲线](assets/Lecture08/p23_overfitting_curve.png)
*图：决策树规模（节点数量）对准确率的影响——随着节点数增加，训练集准确率（实线）持续上升，而测试集准确率（虚线）在约 10–20 个节点达到峰值后开始下降并停滞 `[P.23]`*

### 3.6 树剪枝 (Tree Pruning) `[P.24]`

- 为了控制决策树的复杂度、缓解过拟合，可以采用**剪枝 (Pruning)** 策略：
  - **预剪枝 (Pre-pruning)**：在学习决策树的过程**中**同步剪枝（prune the branches as we learn the trees）；
  - **后剪枝 (Post-pruning)**：在学习完决策树之**后**再进行剪枝（prune the branches after learning the trees）。
- 基于一个独立的**验证集 (validation dataset)** 进行剪枝：
  - 剪掉那些**不会损害验证集准确率**的节点；
  - 贪心地移除**对验证集准确率影响最小（或提升最多）**的节点；
  - 当**验证集准确率开始恶化（下降）**时停止剪枝。

> **原课件注**：原课件 `[P.24]` 第二条要点原文为 *"Greedily remove the node that improves the validation accuracy least"*（字面意为“移除使验证集准确率提升最少的节点”）。在标准的错误率降低剪枝（Reduced-Error Pruning）中，通常应表述为贪心移除**使验证集准确率提升最多**（或**损害最小**）的节点，这里可能是原课件表述笔误。
