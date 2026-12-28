# Lecture 11：K 均值聚类 (Clustering: K-Means)

> **课程信息**：中山大学《机器学习》（Machine Learning）｜授课教师：苏勤亮（Qinliang Su）｜原课件：[`Lecture11-Clustering-K-Means.pdf`](../课件/苏勤亮PPT/Lecture11-Clustering-K-Means.pdf)｜日期：`11/19/24`｜总页数：`18` 页 `[P.1]`

## 课程大纲 (Outline) `[P.2]`

1. 聚类简介 (Introduction to Clustering)
2. $K$ 均值算法 ($K$-Means)

---

## 一、聚类简介 (Introduction to Clustering) `[P.3]`

### 1.1 什么是聚类 (What is Clustering?) `[P.3]`

- 给定一组无标签数据实例 $\{\boldsymbol{x}^{(i)}\}_{i=1}^{N}$，**聚类 (Clustering)** 研究的是如何将它们划分为不同的簇（cluster）。

![聚类示例：左侧为三个近似圆形/椭圆形的簇，右侧为两个弯曲月牙形的簇](assets/Lecture11/p03_clustering_examples.png)
*图：不同形状的数据簇划分示例（左：三个紧凑椭圆簇；右：两个不规则弯曲簇） `[P.3]`*

- **聚类目标 (The objective)**：
  - **类内实例相似度高**（High similarity for intra-class instances）
  - **类间实例相似度低**（Low similarity for inter-class instances）

### 1.2 相似度准则至关重要 (Similarity Criteria Matters) `[P.4]`

- 不同的**相似度准则 (Similarity Criteria)** 可能导致截然不同的聚类结果。

![女性肖像与可卡犬对比图：不同相似度准则下可能被判定为相似或不相似](assets/Lecture11/p04_similarity_woman_dog.png)
*图：相似还是不相似？（Similar or not?）— 若按发色与卷曲纹理衡量则二者相似，若按语义类别衡量则完全不同 `[P.4]`*

#### 多准则聚类示例：身份 vs. 是否戴眼镜 `[P.5]`

- 同一组人脸图像（两位不同人物，每人各有戴眼镜与不戴眼镜的照片）中，绿框与蓝框分别标出人物 1 戴眼镜与不戴眼镜的照片，黄框与品红框分别标出人物 2 不戴眼镜与戴眼镜的照片：
  - **准则 1：身份 (Identity)** — 将（绿框 + 蓝框）归为一类，（黄框 + 品红框）归为一类；
  - **准则 2：是否戴眼镜 (Glasses)** — 将（绿框 + 品红框）归为一类，（蓝框 + 黄框）归为一类。

![同一组人脸按身份与是否戴眼镜呈现不同聚类划分](assets/Lecture11/p05_faces_clustering_criteria.png)
*图：不同相似度准则下的人脸图像聚类示例（准则 1：身份；准则 2：是否戴眼镜） `[P.5]`*

### 1.3 现实世界中的应用 (Real-world Applications) `[P.6]`

- **图像分组 (Image grouping)**：将视觉或语义相近的图像自动归为同一组。

![图像分组示例：(a)、(b)、(c) 三组聚类缩略图](assets/Lecture11/p06_image_grouping.png)
*图：图像分组示例（a、b、c 展示不同的图像簇分组结果） `[P.6]`*

- **图像分割 (Image segmentation)**：依据像素颜色/特征相似度将图像划分为若干语义或视觉区域。

![海滩棕榈树原图与对应的区域分割结果](assets/Lecture11/p06_image_segmentation.png)
*图：图像分割示例（左：原图；右：分割后的不同区域） `[P.6]`*

- **语义相似文档自动归类 (Automatically group semantic-similar documents together)**：将未分类文档自动组织到若干主题类别中。

![未分类文档经 Taxonomy Proposer 自动归为 Category 1、2、3](assets/Lecture11/p06_document_clustering.png)
*图：语义相似文档自动聚类流程（未分类文档经分类体系生成器归入类别 1、2、3） `[P.6]`*

#### 更多应用场景 `[P.7]`

- **网页搜索结果聚类 (Web-search result clustering)**：将搜索引擎返回的海量网页按主题簇组织，方便用户浏览筛选。

![Clusty 搜索引擎对搜索结果按主题簇聚类的界面截图](assets/Lecture11/p07_web_search_clustering.png)
*图：网页搜索结果聚类示例（Clusty 搜索引擎按主题簇归类 “simpsons” 搜索结果） `[P.7]`*

- **社交网络分析 (Social network analysis)**：根据用户之间的连接与交互关系识别社区结构与人群分组。

![社交网络图中基于连接关系划分的三个群体（蓝、灰、红）](assets/Lecture11/p07_social_network.png)
*图：社交网络社区聚类示例 `[P.7]`*

- **基因表达数据聚类 (Gene expression data clustering)**：根据基因随时间变化的表达谱将相似功能的基因聚在一起。

![基因表达热图与层次聚类树状图，底部标出 A–E 簇](assets/Lecture11/p07_gene_expression.png)
*图：基因表达数据聚类热图与树状图（纵轴为时间 Time，底部色条标识簇 A、B、C、D、E） `[P.7]`*

- **市场细分 (Market segmentation)**：将消费群体划分为特征相似的若干细分市场。

![市场细分饼图示例](assets/Lecture11/p07_market_segmentation.png)
*图：市场细分示例 `[P.7]`*

---

## 二、K 均值算法 ($K$-Means) `[P.8]`

### 2.1 $K$-Means 算法步骤 ($K$-Means Algorithm) `[P.9]`

1. **分配步 (Assignment step)**：指定 $K$ 个簇中心（**质心 (Centroid)**）$\boldsymbol{\mu}_k$（$k = 1, \dots, K$），然后计算每个数据实例 $\boldsymbol{x}^{(n)}$ 与所有中心 $\boldsymbol{\mu}_k$ 之间的距离。

![三个簇及对应初始质心 μ1、μ2、μ3 的分配示意图](assets/Lecture11/p09_kmeans_assign.png)
*图：$K$-Means 分配步骤示意图（红叉表示各簇中心 $\boldsymbol{\mu}_1, \boldsymbol{\mu}_2, \boldsymbol{\mu}_3$，绿点为数据实例） `[P.9]`*

- 将数据实例 $\boldsymbol{x}^{(n)}$ 分配给与其距离最小的簇 $k$（用指示变量 $r_{nk} \in \{0, 1\}$ 表示隶属关系）：

$$
r_{nk} = \begin{cases}
1, & \text{if } k = \arg\min_{j} \|\boldsymbol{x}^{(n)} - \boldsymbol{\mu}_j\|^2 \\
0, & \text{otherwise}
\end{cases}
$$

2. **中心更新步 (Center updating step)** `[P.10]`：使用每个簇内所有样本的均值来更新该簇的中心：

$$
\boldsymbol{\mu}_k \leftarrow \frac{\sum_{n=1}^{N} r_{nk} \boldsymbol{x}^{(n)}}{\sum_{n=1}^{N} r_{nk}}
$$

> **原课件注**：原课件本页（及第 17 页 Soft $K$-means 更新公式）中将第 $n$ 个样本写作 $\boldsymbol{x}_n$，而第 9、11、17 页正文与目标函数中均记为 $\boldsymbol{x}^{(n)}$，二者指代同一数据向量。

![质心更新示意图：红叉为旧中心，黑色箭头指向蓝叉新中心](assets/Lecture11/p10_kmeans_update.png)
*图：$K$-Means 中心更新示意图（红叉为更新前的 $\boldsymbol{\mu}_k$，蓝叉为按簇内均值更新后的新中心） `[P.10]`*

3. **迭代重复**：反复执行上述**分配步**与**中心更新步**（直至收敛）。

> **两个核心问题 (Two questions)** `[P.10]`：
> 1. 该算法究竟在做什么？（What does the algorithm really do?）
> 2. 该算法是否保证收敛？（Is the algorithm guaranteed to converge?）

### 2.2 收敛性保证 (Convergence Guarantee) `[P.11]`

- 定义**目标函数 (Objective function)** $J$ 为所有数据实例与其对应簇中心之间平方欧氏距离的总和：

$$
J = \sum_{n=1}^{N} \sum_{k=1}^{K} r_{nk} \|\boldsymbol{x}^{(n)} - \boldsymbol{\mu}_k\|^2
$$

> **原课件注**：原课件英文表述为“每个数据实例与其对应中心的所有距离之和（summation of all distances）”，实际公式中采用的是**平方欧氏距离** $\|\boldsymbol{x}^{(n)} - \boldsymbol{\mu}_k\|^2$ 之和。

- $K$-means 算法可以通过**交替更新 (alternatingly updating)** $\boldsymbol{r}_n$ 和 $\boldsymbol{\mu}_k$ 来求解如下优化问题而自然导出：

$$
\begin{aligned}
\min_{\boldsymbol{r}_n, \boldsymbol{\mu}_k} \quad & J \\
\text{s.t.} \quad & \boldsymbol{r}_n \in \text{onehot vector}, \quad \forall n
\end{aligned}
$$

其中 $\boldsymbol{r}_n \triangleq [r_{n1}, r_{n2}, \cdots, r_{nK}]$ 被要求为一个**独热向量 (one-hot vector)**（即 $r_{nk} \in \{0, 1\}$ 且 $\sum_{k=1}^{K} r_{nk} = 1$）。

> **原课件注**：原课件约束行写作 $\boldsymbol{r}_n \in \text{onehot vector}\ \forall n\ \&\ k$，且英文表述为 “in an alternative way”（应指 *alternating way*，即交替方式）。由于 $\boldsymbol{r}_n$ 已由全部 $K$ 个分量组成，严格写法应为 $\forall n$（若写到分量层级则为 $r_{nk} \in \{0, 1\}\ \forall n, k$ 且 $\sum_{k=1}^{K} r_{nk} = 1$）。

> **核心结论**：总距离（平方误差和）$J$ 在迭代过程中**单调递减**（严格来说单调不增），因此 $K$-means 算法**保证收敛**。

*（补充推导说明：固定 $\boldsymbol{\mu}_k$ 优化 $\boldsymbol{r}_n$ 时，对每个样本选择使 $\|\boldsymbol{x}^{(n)} - \boldsymbol{\mu}_k\|^2$ 最小的唯一簇令 $r_{nk}=1$ 即可最小化 $J$；固定 $\boldsymbol{r}_n$ 优化 $\boldsymbol{\mu}_k$ 时，令 $\frac{\partial J}{\partial \boldsymbol{\mu}_k} = -2\sum_{n=1}^{N} r_{nk}(\boldsymbol{x}^{(n)} - \boldsymbol{\mu}_k) = \boldsymbol{0}$ 即得均值更新式。因每步均不增大 $J$ 且 $J \ge 0$ 有下界，同时有限数据集上的划分组合数有限，故算法必然在有限步内收敛至局部最优解。）*

#### 迭代演进过程可视化 `[P.12]`

![K-Means 在二维数据集上的迭代演进过程 (a)-(i)](assets/Lecture11/p12_kmeans_iterations.png)
*图：$K$-Means（$K=2$）在二维双簇数据集上的交替迭代过程 `(a)`–`(i)`（品红直线为两中心连线的中垂线即决策边界，蓝/红叉号为两簇中心） `[P.12]`*

- `(a)` 初始状态：未分配的绿色数据点与两个随机初始化中心（蓝叉、红叉）；
- `(b)` 分配步：依据中垂线（品红线）将每个样本分配至最近的中心（蓝/红簇）；
- `(c)` 更新步：将蓝/红中心移动至各自簇内样本均值；
- `(d)`–`(i)` 继续交替执行分配步（`(d)`、`(f)`、`(h)`）与中心更新步（`(e)`、`(g)`、`(i)`），直至决策边界与质心稳定不变。

### 2.3 问题一：簇数 $K$ 的选择 (Issue: Number of Clusters) `[P.13]`

- 如何设定簇数 $K$ 的值对最终聚类结果**极为关键**。

![同一数据集在 K=3、K=5 和 K=10 下的 K-Means 聚类结果对比](assets/Lecture11/p13_effect_of_k.png)
*图：不同簇数 $K$（左：$K=3$；中：$K=5$；右：$K=10$）对聚类结果的影响（红框为各簇质心） `[P.13]`*

#### 如何确定 $K$？ `[P.14]`

- 目标函数（总距离）$J$ 必然随着簇数 $K$ 的增大而单调减小（当 $K=N$ 时甚至可降至 $0$）。因此，**不能**通过直接最小化 $J$ 来确定 $K$。

![总距离 J 随簇数 K 变化的肘部法则曲线](assets/Lecture11/p14_elbow_method.png)
*图：目标函数 $J$ 随簇数 $K$ 变化的曲线（此处肘部点位于 $K=2$） `[P.14]`*

> **原课件注**：原课件插图纵轴顶部刻度 `1000` 最左侧数字 `1` 被裁切（仅显示 `000`）；且横轴刻度标为 `1, 2, 3, 4`，同时在 `0.5, 1.5, 2.5, 3.5` 处也绘有蓝圈数据点（疑为引用图片时横轴标签缩放错位）。原课件正文明确指出此处肘部点对应 $K = 2$。

确定 $K$ 值的两种常用方法：

1. **肘部法则 (Elbow method)**：选择曲线下降速率由陡变缓的**肘部点 (elbow point)**（本例中为 $K = 2$）。
2. **下游任务驱动**：根据**下游应用 (downstream applications)** 的实际性能来确定最佳的 $K$ 值。

### 2.4 问题二：初始化敏感性 (Issue: Initialization) `[P.15]`

- $K$-means 的性能同样高度依赖于**初始中心 (initial centers)** 的选择（不同初始化可能收敛到质量差异很大的局部最优解）。

![同一数据集在三次不同初始化下的 K=5 聚类结果及代价 C=223.3、212.6、167.0](assets/Lecture11/p15_effect_of_initialization.png)
*图：不同初始中心导致不同的局部最优聚类结果（黑框为质心；从左至右总代价分别为 $C = 223.3$、$C = 212.6$、$C = 167.0$） `[P.15]`*

#### 常见初始化方法 `[P.16]`

1. **随机法 (Random method)**
   - 随机选取 $K$ 个数据实例作为初始中心。
   - **问题**：可能选到彼此距离很近的样本点（may choose nearby instances）。

2. **基于距离的方法 (Distance-based method)**
   - 先随机选取一个数据实例作为第一个中心；
   - 后续每次选择距离现有中心**最远 (furthest)** 的样本点作为下一个中心。
   - **问题**：容易选到**离群点 (outliers)**。

3. **随机 + 距离法 (Random + Distance method)**
   - 先随机选取一个数据实例作为第一个中心；
   - 从距离现有中心较远的剩余实例中**随机**选取下一个中心（避免过近的同时降低选中离群点的风险，对应 $K$-means++ 思想）。

### 2.5 问题三：硬分配 (Issue: Hard Assignment) `[P.17]`

- **硬分配 (Hard assignment)**：每个数据实例以确定性方式属于某个簇或完全不属于该簇，即指示向量 $\boldsymbol{r}_n$ 被严格限制为独热向量。
- **软 $K$-means (Soft $K$-means)**：不再确定性地将 $\boldsymbol{x}^{(n)}$ 指派给单一簇，而是采用“软”方式进行分配：

$$
r_{nk} = \frac{e^{-\beta \|\boldsymbol{x}^{(n)} - \boldsymbol{\mu}_k\|^2}}{\sum_{i=1}^{K} e^{-\beta \|\boldsymbol{x}^{(n)} - \boldsymbol{\mu}_i\|^2}}
$$

其中，超参数 **$\beta$ 控制分布的尖锐程度 (sharpness of the distribution)**（原课件蓝色批注框说明；当 $\beta \to +\infty$ 时分布趋近独热向量即退化为硬分配，当 $\beta \to 0$ 时趋近均匀分布）。

- 中心更新公式仍为加权平均形式：

$$
\boldsymbol{\mu}_k \leftarrow \frac{\sum_{n=1}^{N} r_{nk} \boldsymbol{x}^{(n)}}{\sum_{n=1}^{N} r_{nk}}
$$

> **原课件注**：同第 10 页，原课件本公式中写作 $\boldsymbol{x}_n$，与上式中的 $\boldsymbol{x}^{(n)}$ 指代同一数据样本。

- 此时 $r_{nk}$ 可以解释为数据实例 $\boldsymbol{x}^{(n)}$ 属于簇 $k$ 的**概率**（后验隶属度）。

### 2.6 其他问题 (Issues: Others) `[P.18]`

- **对离群点敏感 (Sensitive to outliers)**：由于采用均值更新质心并最小化平方欧氏距离，少量远离主体簇的离群点会显著拉偏簇中心、扭曲簇边界，甚至单独形成小簇。

![离群点对聚类的干扰示意图：左为紧凑双簇加三个粉色离群点，右为被离群点拉长扭曲的簇划分](assets/Lecture11/p18_outliers_sensitive.png)
*图：对离群点敏感示例（左：两个正常簇与三个粉色离群点；右：离群点拉偏簇边界并导致离群点单独成簇） `[P.18]`*

- **球形簇假设 (Round shape)**：欧氏距离意味着决策边界只能划分出**球形/凸形 (globular)** 的簇。当数据簇呈现不规则形状（如双月形）时，$K$-means 的聚类性能很差。

![K-Means 在双月形数据集上的失败分割结果](assets/Lecture11/p18_round_shape_moons.png)
*图：欧氏距离的球形簇局限性（$K$-means 无法正确分离双月形不规则簇） `[P.18]`*

---

## 本讲要点速查表（整理总结） `[P.13-18]`

| $K$-Means 主要问题 | 核心表现 / 原因 | 常见应对思路 |
| :--- | :--- | :--- |
| 簇数 $K$ 难以确定 | 目标函数 $J$ 随 $K$ 增大单调减小，不能直接最小化 $J$ | 肘部法则（Elbow point）；依据下游应用性能选择 |
| 对初始化敏感 | 非凸优化，不同初始质心收敛到不同局部最优解 | 随机 + 距离法（避免过近与离群点）；多次初始化取最优 |
| 硬分配 (Hard Assignment) | $\boldsymbol{r}_n$ 限制为独热向量，无法刻画边界样本不确定性 | Soft $K$-means（引入 $\beta$ 控制软分配分布尖锐程度） |
| 对离群点敏感 | 均值与平方欧氏距离易被极端值拉偏 | 需注意离群点对质心与簇边界的影响 |
| 仅适于球形簇 | 欧氏距离诱导线性中垂面边界与球形/凸形簇 | 不规则形状簇（如双月形）下性能较差 |
