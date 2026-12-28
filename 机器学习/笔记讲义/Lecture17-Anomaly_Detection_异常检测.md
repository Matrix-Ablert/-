# Lecture 17：异常检测 (Anomaly Detection)

> **课程信息**：中山大学《机器学习》（Machine Learning）｜授课教师：苏勤亮（Qinliang Su）｜原课件：[`Lecture17-Anomaly Detection.pdf`](../课件/苏勤亮PPT/Lecture17-Anomaly%20Detection.pdf)｜日期：`12/24/24`｜总页数：`43` 页

## 课程大纲 (Outline) `[P.1-2]`

1. 引言 (Introduction)
2. 基于距离的方法 (Distance-Based Approach)
3. 基于密度的检测方法 (Density-Based Detection Approach)
4. 基于重构的检测方法 (Reconstruction-Based Detection Approach)
5. 单分类器方法 (One-Class Classifier Approach)
6. 评估指标 (Evaluation Metrics)

---

## 一、引言 (Introduction) `[P.3]`

### 1.1 什么是异常检测 (What is Anomaly Detection?) `[P.3]`

- **目标**：检测或发现那些**与大多数数据样本存在显著偏离**的数据样本。
- **异常检测 (Anomaly Detection)** 有时也被称为**离群点检测 (Outlier Detection)** 或**新颖性检测 (Novelty Detection)**。

![正常数据簇与噪声离群点分布示意图及羊群中的黑羊](assets/Lecture17/p03_anomaly_concept.png)
*图：异常检测概念示意——左图为正常数据簇（clusters / normal data，蓝点）与离群噪声（noise，橙点），右图为白羊群中显著不同的黑羊 `[P.3]`*

### 1.2 异常检测任务的特殊性 (What's Special in Anomaly Detection Tasks) `[P.4-5]`

- **正常数据 (Normal data)** `[P.4]`：
  - 正常数据通常可以**容易且低成本地**收集。
  - 因此，通常假设正常样本非常**丰富 (abundant)**。

![大量正常白羊样本示意](assets/Lecture17/p04_normal_abundance.png)
*图：正常数据样本通常数量庞大、容易获取 `[P.4]`*

- **异常数据 (Anomalous data)** `[P.5]`：
  - 异常情况非常**多样 (diverse)**，通常无法显式地刻画。
  - 对所有可能的异常进行**穷举 (exhaustive enumeration)** 是不可能的。
  - 非正式地说，任何与正常样本**看起来显著不同**的样本都可以被视为异常。

![羊群中的红羊与狼示意异常的多样性](assets/Lecture17/p05_anomaly_diversity.png)
*图：异常样本形态多样，既可能是不同颜色的红羊，也可能是完全不同的物种（狼），难以事先穷举 `[P.5]`*

### 1.3 异常检测的典型应用 (Typical Applications of Anomaly Detection) `[P.6-10]`

1. **网络入侵检测 (Network intrusion detection)** `[P.6-7]`
   - 通过监控计算机或网络中发生的事件，检测未经授权的入侵行为 `[P.6]`。
   - **传统方法（基于已知攻击特征签名）的挑战** `[P.7]`：
     - 只能用于检测**已知攻击**。
     - 然而，新的攻击手段每天都在不断涌现。
   - **异常检测视角的优势** `[P.7]`：
     - 将其视为异常检测问题后，任何与正常情况表现不同的事件都会被检测出来，从而克服了传统方法的局限性。

2. **欺诈检测 (Fraud detection)** `[P.8]`
   - 检测商业组织中发生的犯罪/欺诈活动。
   - **常见欺诈类型**：
     - 信用卡欺诈 (Credit card fraud)
     - 保险理赔欺诈 (Insurance claim fraud)
     - 移动电话/手机欺诈 (Mobile/cell phone fraud)
     - 股市内部交易 (Insider trading in stock market)
   - **挑战**：**新型欺诈手段**会不时出现，传统欺诈检测方法无法识别新出现的欺诈行为。

> **原课件注**：`[P.8]` 原文写作 `Mobil/cell Phone fraud`（拼写笔误，应为 `Mobile/cell Phone fraud`）。

3. **罕见病检测 (Rare disease detection)** `[P.9]`
   - **罕见病**：极少发生的疾病，例如某些类型的癌症。
   - **任务特点**：
     - 正常医疗记录非常丰富。
     - 罕见病的种类难以穷举，某些类型的病例数据非常稀缺甚至完全不存在。
   - 若仅通过比对患者的 CT 或 X 光片与**已有疾病**的相似度来诊断，罕见病可能无法被及时识别。

4. **工业缺陷/损伤检测 (Industrial damage detection)** `[P.10]`
   - **制造缺陷 (Flawed manufacturing)**：
     - 纹理受损 (Texture is damaged)
     - 物体表面破损 (Object surface is broken)
     - 物体内部断裂 (Object inside is fractured)
   - **任务特点**：
     - 缺陷类型差异极大。
     - 无法对每一种缺陷进行准确描述。
     - 正常样本非常丰富。

![工业缺陷检测纹理与物体样本示例](assets/Lecture17/p10_industrial_damage.png)
*图：工业缺陷检测典型示例——上排为纹理类（Carpet、Wood、Tile、Leather、Grid），下两排为物体类（Zipper、Transistor、Pill、Capsule、Bottle、Toothbrush、Screw、Metal Nut、Hazelnut、Cable） `[P.10]`*

### 1.4 异常检测视角 (Anomaly Detection Perspective) `[P.11]`

- 上述所有应用均具备以下共同特征：
  - “感兴趣的数据”（目标异常）形态变化极大，无法给出精确描述。
  - 普通/正常数据数量非常丰富。
- 通过将“感兴趣的数据”视为**异常 (anomalies)**、将普通数据视为**正常 (normal)**，这些任务都可以统一建模为异常检测问题。

![黑羊、红蛋与红鱼三类异常检测隐喻](assets/Lecture17/p11_ad_perspective.png)
*图：从大量普通样本中识别显著不同的少数“感兴趣样本”——羊群中的黑羊、蛋阵中的红蛋、鱼群中的红鱼 `[P.11]`*

### 1.5 异常的类型 (Types of Anomaly) `[P.12-14]`

1. **点异常 (Point anomaly)** `[P.12]`
   - **单个数据点本身**即可被判定是否为异常。

![点异常示意图](assets/Lecture17/p12_point_anomaly.png)
*图：点异常示意——$N_1$ 与 $N_2$ 为正常数据区域，孤立点 $O_1, O_2$ 以及远离正常区域的小簇 $O_3$ 为离群点/异常 `[P.12]`*

> **核心结论**：**点异常检测 (Point anomaly detection) 是本讲的重点。**

2. **上下文异常 / 条件异常 (Contextual anomaly)** `[P.13]`
   - 单个实例单独看似乎是正常的，但在特定**上下文 (context)**（如时间、季节等）中考察时可能表现为异常。

![上下文异常示意图：月度气温时间序列](assets/Lecture17/p13_contextual_anomaly.png)
*图：上下文异常示意——月度气温序列中，低温点 $t_1$ 出现在 12 月–3 月（冬季）属于正常 (Normal)，而同样较低的温度点 $t_2$ 出现在 6 月（夏季）则属于异常 (Anomaly) `[P.13]`*

3. **集体异常 / 群体异常 (Collective anomaly)** `[P.14]`
   - 单个实例单独看似乎正常，但当**一组实例作为一个整体**考察时，可能被判定为异常。

![集体异常示意图：心电图异常平直子序列](assets/Lecture17/p14_collective_anomaly.png)
*图：集体异常示意——心电信号中虚线圆圈标出的平直段为异常子序列 (Anomalous Subsequence)，单个采样点本身值并不异常，但连续保持不变构成集体异常 `[P.14]`*

---

## 二、基于距离的方法 (Distance-Based Approach) `[P.15]`

### 2.1 核心思想与常用方法 `[P.16]`

> **核心思想**：**异常是那些远离大多数样本的实例。**

- **常用方法**：
  - 将样本到其**第 $k$ 近邻 ($k$-th nearest neighbor)** 的距离计算为离群分数 (outlier score)。
  - 利用该分数判定某个实例是否为异常（分数越高越可能是异常）。

### 2.2 对参数 $k$ 与局部密度的敏感性 `[P.17-18]`

- 显然，该方法对近邻参数 $k$ 的取值非常敏感 `[P.17]`。

![第5近邻与第1近邻离群分数对比](assets/Lecture17/p17_knn_sensitivity.png)
*图：距离分数对 $k$ 的敏感性——左图使用第 5 近邻距离时，孤立点 $C$ 的离群分数最高（接近 2，最黑）；右图改用第 1 近邻距离时，因为 $C$ 附近恰好有另一个相近的异常点，其离群分数大幅下降（约 0.5），反而不如左下方某边缘点明显 `[P.17]`*

> **原课件注**：`[P.17]` 右图下方英文原文写作 `the 1-th neighbor`（序数词笔误，应为 `1st neighbor`）。

- 当存在不同规模或不同密度的簇时，第 $k$ 近邻距离也会受到明显影响 `[P.18]`。

![第5近邻在异常小簇与多密度簇上的表现](assets/Lecture17/p18_knn_cluster_density.png)
*图：均以第 5 近邻距离作为离群分数。左图：远离主簇的小簇 $C$ 共含 5 个点，因簇内点数不足 6 个，每点的第 5 近邻都位于主簇中，故全部获得极高异常分（约 1.6–2.0）。右图：存在稀疏簇（含 $A, B$）、孤立点 $C$ 及高密度簇外侧稍偏离点 $D$；$C$ 分数最高，但稀疏簇边缘点 $A$ 与 $B$ 的距离分数高于或接近明显脱离高密度簇的 $D$ `[P.18]`*

### 2.3 优缺点分析 (Pros & Cons) `[P.19]`

- **优点 (Pros)**：
  - 直观且易于理解。
  - 具有良好的可解释性 (Interpretable)。
- **缺点 (Cons)**：
  - 计算复杂度高，为 $O(n^2)$。
  - 对参数 $k$ 的取值敏感。
  - 难以找到合适的距离度量，尤其是对于**高维数据**（如图像）。

---

## 三、基于密度的检测方法 (Density-Based Detection Approach) `[P.20]`

### 3.1 核心思想与基本流程 `[P.21]`

> **核心思想**：**异常是那些落在低密度区域的实例。**

- **方法步骤**：
  1. 根据给定的正常数据样本集，估计正常数据的概率密度分布，记为 $\hat{p}(\boldsymbol{x})$。
  2. 对于新实例 $\boldsymbol{x}_{\text{new}}$，如果其密度 $\hat{p}(\boldsymbol{x}_{\text{new}})$ **小于某个阈值**，则将 $\boldsymbol{x}_{\text{new}}$ 判定为异常。

![从正常样本散点估计概率密度等高线流程](assets/Lecture17/p21_density_estimation_flow.png)
*图：基于密度的方法示意——从大量正常样本（左图，$A, B$ 为边缘低密度异常点）估计出概率密度分布 $\hat{p}(\boldsymbol{x})$（右图等高线图），低密度处判为异常 `[P.21]`*

### 3.2 如何估计密度：核密度估计 (KDE) `[P.22-24]`

1. **核密度估计 (Kernel Density Estimation, KDE)** `[P.22]`：
   - 给定正常数据样本集 $\{x_i\}_{i=1}^{N}$，概率密度函数 $p(x)$ 可估计为：

$$
p(x) = \frac{1}{Nh} \sum_{i=1}^{N} K\!\left(\frac{x - x_i}{h}\right)
$$

   - $K(\cdot)$ 为**核函数 (kernel function)**，例如高斯核 (Gaussian kernel)、均匀核 (uniform kernel)、三角核 (triangle kernel) 等。
   - $h$ 为控制平滑程度的参数，即**带宽 (bandwidth)**。

![常见核函数曲线对比](assets/Lecture17/p22_kernel_functions.png)
*图：常见核函数形状对比，包括 Uniform、Triangle、Epanechnikov、Quartic、Triweight、Gaussian 与 Cosine 核 `[P.22]`*

- **KDE 示例** `[P.23]`：
  - 一维情形：将每个样本点处的核函数（红色虚线）叠加平均，得到平滑的概率密度曲线（蓝色实线）。

![一维核密度估计示例](assets/Lecture17/p23_kde_1d.png)
*图：一维 KDE 示例——6 个样本点上放置的高斯核（红虚线）叠加形成总密度估计曲线（蓝实线） `[P.23]`*

  - 二维情形：生成二维空间上的概率密度热力图。

![二维核密度估计热力图](assets/Lecture17/p23_kde_2d.png)
*图：二维 KDE 示例——双簇样本点估计出的二维概率密度分布热力图（颜色越暖密度越高） `[P.23]`*

  - 低密度孤立核示例：当远离主分布的单个样本位置只有微弱核贡献（经 $1/(Nh)$ 归一化后总密度极低）时，该处密度接近 0。

![核叠加后孤立位置的低密度示意](assets/Lecture17/p23_kde_low_density.png)
*图：孤立位置处单个未归一化高斯核（灰线）与按总样本数归一化求和后的实际密度贡献（红线）对比，在低密度区域概率密度接近于 0 `[P.23]`*

- **KDE 的局限性 (Limitations of KDE)** `[P.24]`：
  - **对带宽参数 $h$ 极其敏感**：$h$ 过小会导致估计曲线剧烈震荡（过拟合），$h$ 过大会导致曲线过度平滑（欠拟合）。
  - **在高维场景下表现困难**，例如图像数据。

![不同带宽参数 h 下的 KDE 密度曲线对比](assets/Lecture17/p24_kde_bandwidth.png)
*图：不同带宽 $h \in \{0.3, 0.1, 0.05\}$ 下的 KDE 结果与参考真实分布（灰色粗线）对比，可见 $h=0.05$ 出现剧烈毛刺，曲线形态对 $h$ 高度敏感 `[P.24]`*

### 3.3 使用已知概率密度函数拟合数据 `[P.25]`

2. **参数化密度拟合 (Fitting the data with a known density function)** `[P.25]`：
   - 给定正常样本集合 $\{\boldsymbol{x}_i\}_{i=1}^{N}$，使用已知分布（如高斯分布或**高斯混合模型 (Gaussian Mixture Model, GMM)**）通过**最大似然估计 (MLE)** 进行拟合：

$$
\boldsymbol{\theta} = \arg\max_{\boldsymbol{\theta}} \frac{1}{N} \sum_{i=1}^{N} \ln p(\boldsymbol{x}_i; \boldsymbol{\theta})
$$

   - 其中 $p(\boldsymbol{x}; \boldsymbol{\theta}) = \mathcal{N}(\boldsymbol{x}; \boldsymbol{\mu}, \boldsymbol{\Sigma})$ 或 $p(\boldsymbol{x}; \boldsymbol{\theta}) = \sum_{k=1}^{K} \pi_k\,\mathcal{N}(\boldsymbol{x}; \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k)$。

> **原课件注**：`[P.25]` 原式混合高斯项写作 `p(\boldsymbol{x}; \boldsymbol{\theta}) = \sum_{k=1}^{K} \pi_k \mathcal{N}(\boldsymbol{x}; \boldsymbol{\mu}, \boldsymbol{\Sigma})`，遗漏了各分量的均值与协方差下标 $k$，严谨写法应为 $\boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k$。

![三成分高斯混合模型拟合二维数据等高线](assets/Lecture17/p25_gmm_fit.png)
*图：使用 3 成分高斯混合模型（GMM）拟合二维正常数据点的概率密度等高线 `[P.25]`*

- **局限性 (Limitations)**：
  - 已知参数分布的**表征能力有限**。
  - 难以对**高维数据**（例如图像）进行建模。

### 3.4 两阶段方法：降维 + 密度学习 `[P.26]`

3. **两阶段方案 (Two-stage: dimension reduction + density learning)** `[P.26]`：
   - 前两种密度估计方法在高维数据上均表现不佳。
   - **解决思路**：
     - 一种直接的方法是先为每个数据实例学习一个**低维表征**。
     - *说明*：可以借助 **PCA**、**自编码器 (auto-encoder)** 或其他**降维 (dimensionality reduction)** / **表征学习 (representation learning)** 方法来提取低维表征。
     - 然后，在低维表征空间上应用 **KDE** 或参数化密度拟合方法。

### 3.5 深度生成模型 (Deep Generative Models) `[P.27]`

4. **深度生成模型 (Deep Generative Models)** `[P.27]`：
   - 对于复杂数据，可以在正常数据样本上训练一个深度生成模型，从而近似学习正常数据的概率分布 $p(\boldsymbol{x})$。

![深度生成网络架构与生成的服装图像示例](assets/Lecture17/p27_deep_generative_model.png)
*图：典型深度生成网络架构（DCGAN 生成器结构：从 100 维隐向量 $z$ 经多层转置卷积生成 $64\times 64\times 3$ 图像）及生成的 Fashion-MNIST 类服装正常样本示意 `[P.27]`*

- 常见的深度生成模型包括：
  - **变分自编码器 (Variational Auto-Encoders, VAE)**
  - **生成对抗网络 (Generative Adversarial Networks, GAN)**
  - **基于能量的模型 (Energy-Based Models)**

---

## 四、基于重构的检测方法 (Reconstruction-Based Detection Approach) `[P.28]`

### 4.1 在正常数据上训练自编码器 `[P.29]`

- **仅在正常数据实例上**训练一个**自编码器 (Auto-encoder)**：
  - 首先通过**编码器 (Encoder)** 将高维数据压缩为低维表征。
  - 然后通过**解码器 (Decoder)** 尝试从压缩后的低维表征中重构/恢复原始数据。

![卷积自编码器编码器与解码器结构图](assets/Lecture17/p29_autoencoder_arch.png)
*图：卷积自编码器结构示意——输入 $28\times 28\times 1$ 图像，经 Conv1–Conv3（stride=2）与 Flatten 压缩为低维表征 $h$（Encoder），再经 FC、Reshape 与 DeConv3–DeConv1 恢复为原尺寸图像（Decoder） `[P.29]`*

### 4.2 基于重构误差的异常判定 `[P.30]`

- 由于自编码器仅在正常样本上训练，当测试数据输入模型时，预期会观察到以下现象：

![正常训练样本网格：Fashion-MNIST 服装图像](assets/Lecture17/p30_normal_samples.png)
*图：用于训练自编码器的正常数据实例（Fashion-MNIST 服装图像） `[P.30]`*

- 如果**输入数据是正常的**，它能够被**很好地重构**（重构误差小）：

![正常样本输入与重构结果对比](assets/Lecture17/p30_recon_normal.png)
*图：正常样本（服装）测试结果——上排为输入 (Input)，下排为重构输出 (Reconstructed)，细节和轮廓均得到较好恢复 `[P.30]`*

- 如果**输入数据是异常的**，它**无法被很好地重构**（重构误差大）：

![异常样本输入与重构结果对比](assets/Lecture17/p30_recon_anomaly.png)
*图：异常样本（MNIST 手写数字）测试结果——上排为输入 (Input)，下排为重构输出 (Reconstructed)，模型倾向于将未知数字强行重构为模糊的衣物轮廓，导致重构误差显著增大 `[P.30]`*

---

## 五、单分类器方法 (One-Class Classifier Approach) `[P.31]`

### 5.1 支持向量数据描述 (SVDD) `[P.32-33]`

- **支持向量数据描述 (Support Vector Data Description, SVDD)** `[P.32]`：
  - **核心思想**：寻找一个**最小的超球体 (smallest hypersphere)**（半径为 $r$，球心为 $c$），使其能够包裹住所有数据实例。

$$
\begin{aligned}
\min_{r,\,c} \quad & r^2 \\
\text{s.t.} \quad & \|\Phi(x_i) - c\|^2 \le r^2, \quad \forall\, i = 1, 2, \dots, N
\end{aligned}
$$

  - 其中 $\Phi(\cdot)$ 可以是任意非线性映射。

![SVDD 硬边界最小超球体示意图](assets/Lecture17/p32_svdd_hard.png)
*图：硬边界 SVDD——球心为 $c$、半径为 $r$ 的最小超球体包裹所有正常点，黄色圆点位于球面上（起支持向量作用） `[P.32]`*

  - **局限**：上述硬边界形式对**离群点 (outliers)** 的存在非常敏感。

- **软边界 SVDD (Soft-boundary SVDD)** `[P.33]`：
  - 为了使模型更加灵活，引入**松弛变量 (slack variables)** $\zeta_i$，将优化问题修改为：

$$
\begin{aligned}
\min_{r,\,c,\,\zeta_i} \quad & r^2 + \frac{1}{\nu n} \sum_{i=1}^{n} \zeta_i \\
\text{s.t.} \quad & \|\Phi(x_i) - c\|^2 \le r^2 + \zeta_i \\
& \zeta_i \ge 0, \quad \forall\, i = 1, 2, \dots, N
\end{aligned}
$$

> **原课件注**：`[P.33]` 原公式目标函数中使用小写 $n$（$\frac{1}{\nu n}\sum_{i=1}^{n}\zeta_i$），而约束条件中使用大写 $N$（$\forall i = 1, 2, \dots, N$），二者均表示样本总数，实际应统一记号。此外原课件松弛变量写作 $\zeta_i$。

![SVDD 软边界超球体与松弛变量示意图](assets/Lecture17/p33_svdd_soft.png)
*图：软边界 SVDD——允许少数样本落在超球体外部（红点），由松弛变量 $\zeta_i, \zeta_j$ 度量其超出球面的平方距离惩罚 `[P.33]`*

  - **松弛变量** $\zeta_i$ 允许形成**软边界 (soft-boundary)**。
  - 超参数 $\nu \in (0, 1]$ 近似控制落在超球体外部的样本比例。
  - 求得最优球心 $c^*$ 和最优半径 $r^*$ 后，对测试实例判定其是否为异常，只需**检查该样本是否位于超球体内部**（即判断 $\|\Phi(x) - c^*\|^2 \le (r^*)^2$ 是否成立）。

### 5.2 非线性映射 $\Phi(\cdot)$ 的两种实现方式 `[P.34]`

特征函数 $\Phi(\cdot)$ 可以是任意非线性映射：

1. **核函数映射 (Kernel function)**：$\Phi(\cdot)$ 可由**核函数 (kernel function)** $k(\cdot, \cdot) = \Phi^{\mathrm{T}}(\cdot)\Phi(\cdot)$ 导出。
   - 该优化问题可以在其**对偶问题 (dual form)** 形式下求解。
   - 从而得到类似于支持向量机 (SVM) 的解，由**支持向量 (support vectors)** 线性表示。
2. **深度神经网络 (Deep neural network)**：$\Phi(\cdot)$ 可以是一个深度神经网络。
   - 此时可通过**随机梯度下降 (SGD)** 算法最小化以下**无约束损失函数 (unconstrained loss function)** 来求解（即 Deep SVDD 思路）：

$$
\mathcal{L} = r^2 + \frac{1}{\nu n} \sum_{i=1}^{n} \max\!\left(\|\Phi(x_i) - c\|^2 - r^2,\, 0\right)
$$

---

## 六、评估指标 (Evaluation Metrics) `[P.35]`

### 6.1 混淆矩阵与准确率 (Accuracy) 的局限 `[P.36-37]`

- **可能的检测结果与混淆矩阵 (Confusion Matrix)** `[P.36]`：
  - 每个样本对应一个异常分数 (Anomaly score)，通过设定**决策边界 (Decision boundary)** 阈值划分预测类别。

![异常分数数轴与决策边界示意图](assets/Lecture17/p36_anomaly_score_axis.png)
*图：异常分数一维分布与决策边界——绿圆代表正常样本 (Normal)，红星代表异常样本 (Anomaly) `[P.36]`*

| | 真实：正例 (Actual Positive) | 真实：负例 (Actual Negative) |
| :--- | :---: | :---: |
| **预测：正例 (Predicted Positive)** | 真正例 (True Positive, TP) | 假正例 (False Positive, FP) |
| **预测：负例 (Predicted Negative)** | 假负例 (False Negative, FN) | 真负例 (True Negative, TN) |

- **准确率 (Accuracy) 不足以反映检测器的真实性能** `[P.37]`：
  - 例如，当正常样本数量远大于异常样本数量（`# normal >> # anomalies`）时，只需将所有测试样本全部判定为正常，就很容易获得极高的检测准确率，但实际上它是一个非常糟糕的异常检测器。

![决策边界放在最右侧导致所有样本判为正常的示意](assets/Lecture17/p37_accuracy_pitfall.png)
*图：极端类别不平衡下的准确率陷阱——将决策边界移至所有样本最右侧、把所有点都判为正常，准确率依然很高，却漏掉了全部异常（红星） `[P.37]`*

### 6.2 ROC 曲线与 AUROC `[P.38-40]`

- **受试者工作特征曲线 (Receiver Operating Characteristic, ROC curve)** `[P.38]`：
  - 描述**假正例率 (FPR)** 与**真正例率 (TPR)** 之间的关系曲线：

$$
\text{横轴：}\frac{FP}{\#\,\text{Total Negative}} \quad \text{vs} \quad \text{纵轴：}\frac{TP}{\#\,\text{Total Positive}}
$$

- **ROC 曲线示例 1** `[P.38]`：

![ROC 曲线示例 1：分别将绿点或红星视为正例](assets/Lecture17/p38_roc_example1.png)
*图：ROC 曲线示例 1——当阈值沿横轴移动时，每次跨过一个正例曲线向上走一步，跨过一个负例曲线向右走一步；左图将绿圆视为正例（曲线略在蓝对角线上方），右图将红星视为正例（曲线略在蓝对角线下方，两者关于对角线对称） `[P.38]`*

> **原课件注**：`[P.38]` 右上方数轴图中，蓝框与红色 `FP` 箭头沿用了左侧“绿点为 TP、红星为 FP”的标注方式，用于示意阈值右移过程中累计计数的变化；而右下方 ROC 曲线标题明确为“将红星视为正例”，对应的则是相反的计数定义（因此与左图曲线关于蓝色随机猜测对角线对称）。

- **ROC 曲线示例 2 与示例 3** `[P.39]`：

![ROC 曲线示例 2：异常点大多集中在右侧](assets/Lecture17/p39_roc_example2.png)
*图：ROC 曲线示例 2——红星主要聚集在正常绿点右侧，大部分绿点被正确排在前面，ROC 曲线明显远离随机猜测对角线，向左上角凸起 `[P.39]`*

![ROC 曲线示例 3：正常点与异常点完全分离](assets/Lecture17/p39_roc_example3.png)
*图：ROC 曲线示例 3——所有绿圆严格位于所有红星左侧（完全可分），原课件留白提问 `???` 此时 ROC 曲线的形状 `[P.39]`*

> **思考题提示**：在示例 3 中，正常样本（绿圆）与异常样本（红星）完全分离。按左图“绿圆为正例、从左向右扫描阈值”的规则，阈值会先依次覆盖全部绿圆（`TPR` 从 0 直升至 1，而 `FPR` 始终保持为 0），随后再覆盖红星（`FPR` 从 0 增至 1，`TPR` 保持为 1），形成过左上角 $(0, 1)$ 的理想直角折线，此时 `AUROC = 1`。

- **ROC 曲线下面积 (Area Under ROC, AUROC)** `[P.40]`：
  - **AUROC** 是衡量检测器将正常点与异常点区分得有多好的良好指标。
  - 原课件提问：**AUROC 的取值范围是什么？**

![两个不同 ROC 曲线的 AUROC 阴影面积对比](assets/Lecture17/p40_auroc_comparison.png)
*图：不同检测器对应 ROC 曲线下的阴影面积（AUROC）对比，右图分离度更高，面积更大 `[P.40]`*

> **思考题提示**：AUROC 的取值范围为 $[0, 1]$。其中 `AUROC = 1` 表示完美分离，`AUROC = 0.5` 对应随机猜测（对角线），`AUROC < 0.5` 表示模型排序反向（若将预测分数取反即可得到 $1 - \text{AUROC} > 0.5$）。

### 6.3 精确率-召回率曲线 (PR Curve)、AUPR 与 $F_1$ 分数 `[P.41-43]`

- **精确率-召回率曲线 (Precision-Recall Curve, PR Curve)** `[P.41]`：
  - 另一种衡量异常检测器性能的常用指标。若将绿圆（正常点）视为正例、且检索阈值左侧的样本为预测正例：
    - **横轴：召回率 (recall)**：

$$
\text{recall} = \frac{TP}{\#\,\text{Total Positive}} \quad \left(=\frac{TP}{\text{all green}}\right)
$$

    - **纵轴：精确率 (precision)**：

$$
\text{precision} = \frac{TP}{\#\,\text{Total Retrieved}} \quad \left(=\frac{TP}{TP + FP}\right)
$$

![PR 曲线的 TP 与 FP 检索示意图](assets/Lecture17/p41_pr_axis.png)
*图：PR 曲线中随决策边界移动的检索区间（蓝框），框内绿圆为 $TP$，红星为 $FP$ `[P.41]`*

- **PR 曲线示例：正例定义的影响** `[P.42]`：
  - **将绿圆（多数类 / 正常）视为正例**：

![将绿圆视为正例时的 PR 曲线及随机猜测基线](assets/Lecture17/p42_pr_green_positive.png)
*图：将占多数的绿圆视为正例时，PR 曲线整体贴近顶部，且随机猜测 (Random guess) 基线本身就很高（等于正例占比） `[P.42]`*

  - **将红星（少数类 / 异常）视为正例**：

![将红星视为正例时的 PR 曲线](assets/Lecture17/p42_pr_red_positive.png)
*图：在相同排序下改为将占少数的红星视为正例时，PR 曲线贴近底部且形状截然不同 `[P.42]`*

> **核心结论**：**选择哪一类样本作为正例 (positive) 对 PR 曲线至关重要！**

- **PR 曲线下面积 (Area Under PR Curve, AUPR)** `[P.43]`：
  - 类似 AUROC，可以用 PR 曲线下的面积 **AUPR** 来衡量检测性能。
  - 与 AUROC 不同，随机猜测检测器的 AUROC 恒为 **0.5**，而随机猜测检测器的 **AUPR** 在正例占主导时可能很大（即随正例比例在很大范围内变化）。
  - 因此，**不能仅凭 AUPR 的绝对数值来评判一个检测器的好坏**，必须将其与**随机猜测检测器的 AUPR**（即正例在全体样本中的占比）进行对比。

- **$F_1$ 分数 ($F_1$ score)** `[P.43]`：
  - $F_1$ 分数也是一种广泛使用的评估指标，计算公式为：

$$
F_1 = \frac{\text{precision} \cdot \text{recall}}{0.5 \cdot (\text{precision} + \text{recall})}
$$

  - **粗略解释 (Rough interpretation)**：如果召回了 $F_1 \times 100\%$ 的正例，那么精确率大约可以达到 $F_1$（即 $F_1$ 是精确率与召回率的调和平均数）。
