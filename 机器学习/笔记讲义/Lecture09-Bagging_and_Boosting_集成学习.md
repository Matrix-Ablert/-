# Lecture 09：Bagging 与 Boosting（集成学习） (Bagging & Boosting)

> **课程信息**：中山大学《机器学习》（Machine Learning）｜授课教师：苏勤亮（Qinliang Su）｜原课件：[`Lecture9-Bagging & Boosting.pdf`](../课件/苏勤亮PPT/Lecture9-Bagging%20%26%20Boosting.pdf)｜日期：`2024-11-07`（原页脚 `11/7/24`）｜总页数：`20` 页 `[P.1]`

## 课程大纲 (Outline) `[P.4]` `[P.10]`

1. 集成学习概览 (Ensemble Methods Overview)
2. **Bagging**（多数投票 / Majority Vote）与随机森林 (Random Forest)
3. **Boosting**（加权平均 / Weighted Average）与 AdaBoost

---

## 一、集成学习概览 (Ensemble Methods Overview) `[P.2]`

### 1.1 弱分类器与强分类器 `[P.2]`

- 直接学习一个能够始终正确分类所有样本的**强分类器 (Strong Classifier / Strong Learner)** 往往十分困难。
- 相反，学习大量 **“弱”分类器 (Weak Classifier / Weak Learner)** 却非常容易：
  - 单个弱分类器在整个数据集上的表现可能并不理想，但在**一部分样本**上可能表现良好（例如，某些弱分类器擅长识别“猫”，而另一些则擅长识别“狗”）。
- 如果各个弱分类器能够在**不同的样本子集**上各自表现良好，那么就有可能通过某种合适的方式将这些弱分类器组合起来，从而得到一个**强分类器**。

**集成学习 (Ensemble Learning)** 的两个核心问题：

1. **如何生成这些弱分类器？**（How to produce these weak classifiers?）
2. **如何组合这些弱分类器？**（How to combine the weak classifiers?）

### 1.2 两种组合方法 (Two Types of Combining Methods) `[P.3]`

1. **无权平均 (Unweighted Average)**
   - **多数投票 (Majority Vote)**：每个弱分类器权重相同，以投票最多的类别作为最终预测结果。
2. **加权平均 (Weighted Average)**
   - 为表现更好的分类器赋予**更大的权重**。

以标签取值为 $\{-1, 1\}$ 的二分类问题为例，设有两个基分类器：

$$
\hat{y}_1 = \operatorname{sign}(f_1(\boldsymbol{x})), \qquad \hat{y}_2 = \operatorname{sign}(f_2(\boldsymbol{x}))
$$

则加权组合后的最终分类器为：

$$
\hat{y}_e = \operatorname{sign}(\alpha_1 f_1(\boldsymbol{x}) + \alpha_2 f_2(\boldsymbol{x}))
$$

> **备注 (Remark)**：弱分类器可以是**任意类型**的模型，例如决策树 (Decision Trees)、支持向量机 (SVM)、神经网络 (Neural Networks)、逻辑回归 (Logistic Regression) 等。

> **原课件注**：第 3 页原文小标题写作复数 `Final classifiers:`（实指单个最终集成判别式）；公式中组合的是两个基分类器的打分函数 $f_1(\boldsymbol{x}), f_2(\boldsymbol{x})$ 而非符号化预测 $\hat{y}_1, \hat{y}_2$。

---

## 二、Bagging 与随机森林 (Bagging & Random Forest) `[P.4]`

### 2.1 生成弱分类器与 Bagging 流程 (Deriving Weak Classifiers) `[P.5]` `[P.6]`

- 实践中，我们通常**并不知道**如何直接构造出“各自擅长不同样本子集”的分类器。
- 替代思路是：尽量让不同分类器产生**相互独立的预测误差**，即鼓励它们的预测结果**互不相关 (uncorrelated)**。具体做法（**Bagging**，即 **Bootstrap Aggregating**）如下： `[P.5]`

1. **通过自助法 (Bootstrap / Bootstrapping) 构造训练子集** `[P.5]`
   - 从包含 $N$ 个样本的训练集中，**有放回地 (with replacement)** 随机抽取 $N'$ 个样本。
   - 重复上述过程 $K$ 次，生成 $K$ 个训练子集 $S_1, S_2, \cdots, S_K$。
2. **在每个子集 $S_k$ 上分别训练一棵决策树** `[P.5]`
3. **通过多数投票将 $K$ 棵决策树合并为一个分类器** `[P.6]`
   - 在测试阶段，将测试样本输入全部 $K$ 个分类器，取**多数投票 (majority voting)** 的结果作为最终预测。

![Bagging 流程图：Bootstrap 有放回采样、并行训练多棵决策树以及通过多数投票聚合预测结果](assets/Lecture09/p06_bagging_pipeline.png)
*图：Bagging（Bootstrap Aggregating）完整流程示意（自助采样 → 构建基模型 → 聚合预测） `[P.6]`*

### 2.2 示例：Bagged 决策树 (Example: Bagged Decision Trees) `[P.7]`

下图展示了三分类二维特征空间中，随着集成决策树数量从 1 棵逐步增加到 5 棵、25 棵、100 棵时决策边界 (Decision Boundary) 的变化情况：随着树数量增多，单个决策树尖锐、碎片化的过拟合条带明显减少，决策区域变得更加平滑、稳健。

![1 棵、5 棵、25 棵和 100 棵决策树 Bagging 平均后的决策边界对比](assets/Lecture09/p07_bagged_trees_comparison.png)
*图：Bagged 决策树决策边界对比（左上：1 棵树；右上：5 棵树平均；左下：25 棵树平均；右下：100 棵树平均） `[P.7]`*

### 2.3 随机森林 (Random Forest) `[P.8]` `[P.9]`

- **问题**：如果上述仅靠自助采样得到的各棵树，其预测误差**仍然高度相关 (still strongly correlated)**，会发生什么？ `[P.8]`
  - $\Rightarrow$ 此时再通过多数投票进行组合，可能**无法明显提升**最终性能。
- **改进方法 (Remedy)**：在决策树的学习过程中引入**额外的随机性**，构成**随机森林 (Random Forest)**： `[P.8]`

> **核心结论**：在构建决策树时，每次仅使用**随机选取的属性（特征）子集 (a subset of randomly selected attributes)** 进行分裂。 `[P.8]`

随机森林在预测阶段同样将输入 $\boldsymbol{X}$ 送入所有树 $\text{Tree}_1, \text{Tree}_2, \dots, \text{Tree}_n$ 得到各自输出 $k_1, k_2, \dots, k_n$，再按任务类型汇总： `[P.9]`
- **分类任务**：采用**多数投票 (majority voting)** 得到最终预测 $k$；
- **回归任务**：采用**求平均 (averaging)** 得到最终预测 $k$。

![随机森林示意图：输入 X 分别通过 n 棵决策树得到预测结果 k1 至 kn，再经多数投票或平均输出最终预测 k](assets/Lecture09/p09_random_forest.png)
*图：随机森林 (Random Forest) 推理过程示意 `[P.9]`*

---

## 三、Boosting 与 AdaBoost (Boosting & AdaBoost) `[P.10]`

### 3.1 Boosting 方法概览 (Overview of Boosting Methods) `[P.11]`

- **弱分类器的生成 (Weak classifiers derivation)**：重复以下两步若干次：
  1. 找出当前被**错误分类**的样本；
  2. 通过**赋予误分类样本更高权重**来重新训练分类器。
- **组合方式 (Combining)**：使用**加权平均 (weighted average)** 组合各个分类器的预测结果。

> **核心结论**：如何**为样本加权**以及如何**为各分类器的预测结果加权**，是 Boosting 方法的关键。

> **原课件注**：第 11 页原文拼写 `Combing the prediction results` 为笔误，应为 `Combining the prediction results`。

### 3.2 AdaBoost 二维示例演练 `[P.12]` `[P.13]` `[P.14]` `[P.15]` `[P.16]` `[P.17]`

考虑一个包含 **10 个训练样本**（5 个蓝色正例 `+`、5 个红色负例 `-`）的二分类问题，初始样本分布记为 $D_1$。为简化起见，仅考虑决策边界**平行于坐标轴**的弱分类器（即决策树桩），形式为： `[P.12]`

$$
\hat{y} = \operatorname{sign}(x_1 + b) \quad \text{或} \quad \hat{y} = \operatorname{sign}(x_2 + b)
$$

![AdaBoost 示例初始训练样本分布 D1（5 个蓝色正例和 5 个红色负例）](assets/Lecture09/p12_adaboost_d1.png)
*图：初始样本分布 $D_1$（共 10 个等权二分类样本） `[P.12]`*

#### 3.2.1 第一轮迭代 (First iteration) `[P.13]` `[P.14]`

在 $D_1$ 上训练第一个弱分类器 $h_1$（竖直分界线，左侧判为 `+` 蓝色区域，右侧判为 `-` 粉色区域），右侧有 3 个正例 `+`（图中圈出）被误分类： `[P.13]`

![AdaBoost 第一轮弱分类器 h1 划分结果，右侧 3 个正例被误分类并圈出](assets/Lecture09/p13_adaboost_iter1_h1.png)
*图：第一轮弱分类器 $h_1$ 的分类结果（蓝色区域判正，粉色区域判负，圆圈标出误分类样本） `[P.13]`*

- 第一个分类器 $h_1$ 的**错误率 (Error rate)**：$\epsilon_1 = 0.3$
- 分类器 $h_1$ 的**投票权重 (Weighting)**：

$$
\alpha_1 = \frac{1}{2}\ln\left(\frac{1-\epsilon_1}{\epsilon_1}\right) = 0.42
$$

其中比值满足：

$$
\frac{1-\epsilon_1}{\epsilon_1} = \frac{\text{正确率 (correct rate)}}{\text{错误率 (error rate)}}
$$

- $\Rightarrow$ 分类器权重**与分类器性能正相关**（准确率越高、错误率越低，赋予的投票权重越大）。

> **原课件注**：第 13 页原文写作 `positively proportional to performance of the classifier`；严格来说，$\alpha_1 = \frac{1}{2}\ln\!\left(\frac{1-\epsilon_1}{\epsilon_1}\right)$ 随正确率**单调递增**（而非线性正比）。

随后更新样本权重，得到新一轮样本分布 $D_2$（图中符号越大代表权重越高）： `[P.14]`

![更新样本权重后的分布 D2，第一轮被误分类的 3 个正例被显著放大](assets/Lecture09/p14_adaboost_d2.png)
*图：第一轮权重更新后的样本分布 $D_2$（被误分类的 3 个 `+` 权重放大，其余 7 个样本权重缩小） `[P.14]`*

- **误分类样本**的权重被**放大** $e^{\alpha_1}$ 倍：

$$
e^{\alpha_1} = \sqrt{\frac{1-\epsilon_1}{\epsilon_1}} = \sqrt{\frac{\text{正确率 (correct rate)}}{\text{错误率 (error rate)}}}
$$

- **正确分类样本**的权重被**缩小** $e^{-\alpha_1}$ 倍。

#### 3.2.2 第二轮迭代 (Second iteration) `[P.15]`

在加权分布 $D_2$ 上训练第二个弱分类器 $h_2$（靠右侧的竖直分界线，左侧判为 `+`，右侧判为 `-`），左侧有 3 个负例 `-`（圈出）被误分类；更新权重后得到 $D_3$：

![AdaBoost 第二轮迭代过程：依次展示 h1、在 D2 上训练的 h2（3 个负例误分类）以及更新后的分布 D3](assets/Lecture09/p15_adaboost_iter2_h2_d3.png)
*图：第二轮迭代：$h_1$（左）、在 $D_2$ 上训练的 $h_2$（中，圈出 3 个误分类 `-`）与更新后的 $D_3$（右） `[P.15]`*

- 第二个分类器 $h_2$ 的错误率：$\epsilon_2 = 0.21$
- 分类器 $h_2$ 的权重：

$$
\alpha_2 = \frac{1}{2}\ln\left(\frac{1-\epsilon_2}{\epsilon_2}\right) = 0.65
$$

- 误分类样本的权重被放大 $e^{\alpha_2} = \sqrt{\frac{1-\epsilon_2}{\epsilon_2}}$ 倍；
- 正确分类样本的权重被缩小 $e^{-\alpha_2} = \sqrt{\frac{\epsilon_2}{1-\epsilon_2}}$ 倍。

> **原课件注**：若直接代入四舍五入值 $\epsilon_2 = 0.21$，则 $\frac{1}{2}\ln\frac{0.79}{0.21} \approx 0.66$；按未舍入的精确权重和 $\epsilon_2 = \frac{3}{14} \approx 0.2143$ 计算，得 $\frac{1}{2}\ln\frac{11}{3} \approx 0.650$，与课件给出的 `0.65` 一致。

#### 3.2.3 第三轮迭代 (Third iteration) `[P.16]`

在 $D_3$ 上训练第三个弱分类器 $h_3$（水平分界线，上方判为 `+`，下方判为 `-`），下方 2 个正例 `+` 与上方 1 个负例 `-`（圈出）被误分类：

![AdaBoost 第三轮迭代过程：依次展示 h1、h2 与在 D3 上训练的水平分类器 h3](assets/Lecture09/p16_adaboost_iter3_h3.png)
*图：第三轮迭代：$h_1$（左）、$h_2$（中）以及在 $D_3$ 上训练的第三个弱分类器 $h_3$（右，圈出 3 个误分类样本） `[P.16]`*

- 第三个分类器 $h_3$ 的错误率：$\epsilon_3 = 0.14$
- 分类器 $h_3$ 的权重：

$$
\alpha_3 = \frac{1}{2}\ln\left(\frac{1-\epsilon_3}{\epsilon_3}\right) = 0.92
$$

- 停止迭代。

> **原课件注**：第 16 页原文写作 `Error rate of the second classifier h_3: \epsilon_3 = 0.14`，其中 `second` 为明显笔误，应为 `third`（第三个分类器 $h_3$）。按未舍入权重和核算，精确值为 $\epsilon_3 = \frac{3}{22} \approx 0.1364$，$\alpha_3 = \frac{1}{2}\ln\frac{19}{3} \approx 0.923 \approx 0.92$。

#### 3.2.4 最终分类器 (Final classifier) `[P.17]`

将三个弱分类器按各自权重做线性组合并取符号函数，得到最终强分类器 $H_{\text{final}}$：

![最终分类器 H_final = sign(0.42 h1 + 0.65 h2 + 0.92 h3) 的可视化组合结果，全部 10 个样本均分类正确](assets/Lecture09/p17_adaboost_final_classifier.png)
*图：最终分类器 $H_{\text{final}} = \operatorname{sign}(0.42\,h_1 + 0.65\,h_2 + 0.92\,h_3)$ 的决策区域组合效果 `[P.17]`*

| 迭代轮次 | 弱分类器 | 分类错误率 $\epsilon_k$ | 投票权重 $\alpha_k$ | 误分类样本说明 |
| :---: | :---: | :---: | :---: | :--- |
| 第 1 轮 | $h_1$（竖直） | $0.3$ | $0.42$ | 右侧 3 个 `+` |
| 第 2 轮 | $h_2$（竖直） | $0.21$（精确 $\frac{3}{14}$） | $0.65$ | 左侧 3 个 `-` |
| 第 3 轮 | $h_3$（水平） | $0.14$（精确 $\frac{3}{22}$） | $0.92$ | 下方 2 个 `+`、上方 1 个 `-` |

经过线性加权组合后，两条竖线与一条横线划分出的 6 个子区域符号分别为：左上 $+1.99(+)$、中上 $+1.15(+)$、右上 $-0.15(-)$、左下 $+0.15(+)$、中下 $-0.69(-)$、右下 $-1.99(-)$，**10 个训练样本全部被正确分类**。

### 3.3 AdaBoost 算法流程 (AdaBoost Algorithm) `[P.18]`

1. **初始化样本权重**：对 $n = 1, \cdots, N$，令

$$
\omega_0^{(n)} = \frac{1}{N}
$$

2. **训练弱分类器**：在第 $k$ 轮迭代中，使用权重为 $\omega_{k-1}^{(n)}$ 的训练样本训练弱分类器 $h_k(\boldsymbol{x})$。
3. **计算加权分类错误率**：

$$
\epsilon_k = \frac{\sum_{n=1}^{N} \omega_{k-1}^{(n)}\, I(y_n \neq h_k(\boldsymbol{x}_n))}{\sum_{n=1}^{N} \omega_{k-1}^{(n)}}
$$

4. **确定第 $k$ 个分类器的投票权重 (vote stake)**：

$$
\alpha_k = \frac{1}{2}\ln\left(\frac{1-\epsilon_k}{\epsilon_k}\right)
$$

5. **更新样本权重**：

$$
\omega_k^{(n)} = \omega_{k-1}^{(n)} \exp\{-y_n h_k(\boldsymbol{x}_n)\alpha_k\}
$$

> **原课件注**：第 18 页存在若干符号笔误与不统一之处：
> 1. 权重符号混用：第 1、3、5 步写作 $\omega_0^{(n)}, \omega_{k-1}^{(n)}, \omega_k^{(n)}$，第 2 步写作 $w_{k-1}^{(n)}$。
> 2. 第 3 步原文指标函数写作 $I(y_i \neq h_k(\boldsymbol{x}_n))$，其中 $y_i$ 应为 $y_n$。
> 3. 第 5 步原文写作 $\omega_k^{(n)} = \omega_{k-1}^{(n)} \exp\{-y_i h_k(\boldsymbol{x}_i)\alpha_k\}$，其中下标 $i$ 应为 $n$。
> 4. 样本索引写法跨页不统一：第 18 页使用下标 $y_n, \boldsymbol{x}_n$，第 20 页使用上标 $y^{(n)}, \boldsymbol{x}^{(n)}$。
> 5. 第 5 步未显式除以归一化因子，但由于第 3 步计算 $\epsilon_k$ 时已除以 $\sum_{n=1}^N \omega_{k-1}^{(n)}$，两者在算法上是等价的；此外，第 18 页未重复写出最终输出公式 $H(\boldsymbol{x}) = \operatorname{sign}\!\left(\sum_{k=1}^K \alpha_k h_k(\boldsymbol{x})\right)$（见第 17、20 页）。

### 3.4 典型误差率曲线与常用弱分类器 `[P.19]`

下图给出了一组典型的错误率随弱分类器数量变化的曲线：弱分类器数量较少时（约 1–7 个）错误率在约 $0.33$ 到 $0.09$ 之间剧烈波动；随着数量继续增加，错误率迅速下降并在约 20–40 个弱分类器时稳定在 $0.05$ 左右。

![错误率随弱分类器数量变化的典型曲线](assets/Lecture09/p19_adaboost_error_curve.png)
*图：典型错误率随弱分类器数量（0–40）的变化曲线 `[P.19]`*

**常用的弱分类器 (Typical weak classifiers)**：
- 决策树 (Decision trees)
- 逻辑回归 (Logistic regressions)
- 神经网络 (Neural networks)

### 3.5 AdaBoost 背后的理论解释 (Theories behind the AdaBoost) `[P.20]`

定义如下**指数损失 (Exponential Loss)**：

$$
\mathcal{L} = \sum_{n=1}^{N} \exp\{-y^{(n)} h_{\text{combine}}(\boldsymbol{x}^{(n)})\}
$$

其中 $\boldsymbol{x}^{(n)}$ 为输入，$y^{(n)} \in \{-1, 1\}$ 为标签，$h_{\text{combine}}(\cdot)$ 为组合后的分类器：

$$
h_{\text{combine}}(\boldsymbol{x}) = \alpha_1 h_1(\boldsymbol{x}) + \cdots + \alpha_K h_K(\boldsymbol{x})
$$

这里 $h_k(\boldsymbol{x})$ 表示第 $k$ 个基分类器（component classifier），例如 $h_k(\boldsymbol{x}) = \operatorname{sign}(\boldsymbol{w}_k^T \boldsymbol{x} + b_k)$。

> **核心结论**：可以证明，**AdaBoost 算法等价于以序列化（逐轮贪心）的方式最小化上述指数损失函数**。
