# Lecture 16B：推荐系统：基于内容的系统与协同过滤 (Recommender Systems: Content-based Systems & Collaborative Filtering)

> **课程信息**：中山大学《机器学习》（Machine Learning）｜原课件模板与来源：J. Leskovec, A. Rajaraman, J. Ullman, *Mining of Massive Datasets*（[mmds.org](http://www.mmds.org)，黑底黄字模板；其中矩阵分解部分为课程补充幻灯片）｜原课件：[`Lecture16-Recommender Systems.pdf`](../课件/苏勤亮PPT/Lecture16-Recommender%20Systems.pdf)｜总页数：42 页

> **原课件封面说明 `[P.1]`**：本课件改编自 *Mining of Massive Datasets*（MMDS）开源教学幻灯片，封面注明欢迎教师与学习者按需使用并保留来源链接 `http://www.mmds.org`。

## 课程结构 (Structure) `[P.1-42]`

*(注：原课件无单独的大纲/目录页，以下一级章节依据原课件的实际黑底黄字章节分隔页划分。)*

1. 推荐系统概论与形式化模型 (Introduction & Formal Model) `[P.1-9]`
2. 基于内容的推荐系统 (Content-based Recommender Systems) `[P.10-17]`
3. 协同过滤 (Collaborative Filtering) `[P.18-33]`
4. 基于矩阵分解的推荐系统 (Matrix-Factorization-Based Recommender Systems) `[P.34-37]`
5. 推荐系统评估 (Evaluation) `[P.38-42]`

---

## 一、推荐系统概论与形式化模型 (Introduction & Formal Model) `[P.1-9]`

### 1.1 什么是推荐系统 (Recommendations) `[P.2]`

在用户与海量**物品 (Items)**（如商品、网站、博客、新闻条目等）之间存在两种核心交互方式：

- **搜索 (Search)**：用户主动表达需求并向物品库查询。
- **推荐 (Recommendations)**：系统主动从物品库中挑选用户可能感兴趣的内容呈现给用户。

**典型应用示例**：amazon.com、Pandora、StumbleUpon、Netflix、del.icio.us、MovieLens、Last.fm、Google News、YouTube、Xbox Live 等。

![搜索与推荐交互示意图及典型推荐系统应用示例](assets/Lecture16B/p02_recommendations_overview.png)
*图：用户与物品库之间的搜索/推荐双向交互（左）及典型推荐系统实例（右） `[P.2]`*

### 1.2 推荐的类型 (Types of Recommendations) `[P.3]`

- **编辑与人工策展 (Editorial and hand curated)**：
  - 精选喜爱清单（List of favorites）。
  - “必备/经典”物品清单（Lists of “essential” items）。
- **简单聚合统计 (Simple aggregates)**：
  - 如 Top 10 榜单、最受欢迎（Most Popular）、最近上传（Recent Uploads）。
- **面向个体用户的个性化推荐 (Tailored to individual users)**：
  - 如 Amazon、Netflix 等根据每个用户的偏好定制推荐结果。

### 1.3 形式化模型 (Formal Model) `[P.4]`

推荐问题可以形式化定义如下：

- $X$：**用户 (Customers)** 集合。
- $S$：**物品 (Items)** 集合。
- **效用函数 (Utility function)** $u: X \times S \to R$：
  - $R$ 为**评分 (Ratings)** 集合。
  - $R$ 是一个**全序集合 (Totally ordered set)**。
  - 例如：0–5 星评分，或 $[0, 1]$ 区间内的实数。

### 1.4 效用矩阵 (Utility Matrix) `[P.5]`

效用矩阵的每一行表示一位用户，每一列表示一个物品，矩阵元素表示该用户对相应物品的已知评分（空白表示未知评分）：

| 用户 \ 物品 | Avatar | LOTR | Matrix | Pirates |
| :--- | :---: | :---: | :---: | :---: |
| **Alice** | 1 | | 0.2 | |
| **Bob** | | 0.5 | | 0.3 |
| **Carol** | 0.2 | | 1 | |
| **David** | | | | 0.4 |

### 1.5 核心问题 (Key Problems) `[P.6]`

推荐系统需要解决以下三个核心问题：

1. **收集矩阵中的“已知”评分 (Gathering “known” ratings for matrix)**：如何获取效用矩阵中的数据。
2. **由已知评分外推未知评分 (Extrapolate unknown ratings from the known ones)**：
   - 主要关注**高未知评分**。
   - 我们并不关心用户“不喜欢什么”，而关心用户**“喜欢什么”**。
3. **评估外推方法 (Evaluating extrapolation methods)**：如何衡量推荐方法的成功与否及预测性能。

### 1.6 问题 (1)：收集评分 (Gathering Ratings) `[P.7]`

- **显式反馈 (Explicit)**：
  - 主动请用户为物品打分。
  - 在实践中效果往往不佳——用户通常懒得主动打分。
- **隐式反馈 (Implicit)**：
  - 从用户的行为中学习评分偏好。
  - 例如：购买行为隐含了较高的评分。

### 1.7 问题 (2)：外推效用值 (Extrapolating Utilities) `[P.8]`

外推效用矩阵时面临的核心挑战包括：

- **稀疏性 (Sparsity)**：大多数用户并未对大多数物品打分，即效用矩阵 $\boldsymbol{U}$ 是**稀疏的 (sparse)**。
- **冷启动 (Cold start)**：用户数量或购买/交互记录非常有限。
- **新物品或新用户 (New item or user)**：
  - 新物品没有任何评分。
  - 新用户没有任何历史记录。

### 1.8 推荐系统的主要方法 (Approaches for Recommender Systems) `[P.9]`

- 为克服上述问题，首先介绍一种**不依赖于效用矩阵**的方法：
  - **基于内容的推荐 (Content-based method)**。
- 随后介绍两种**依赖于效用矩阵**的方法：
  - **协同过滤 (Collaborative filtering)**。
  - **矩阵分解方法 (Matrix factorization method)**。

---

## 二、基于内容的推荐系统 (Content-based Recommender Systems) `[P.10]`

### 2.1 核心思想 (Content-based Recommendations) `[P.11]`

> **核心思想**：向用户 $x$ 推荐与其**过去给予高评分的物品相似**的物品。

**示例**：

- **电影推荐 (Movie recommendations)**：推荐具有相同演员、导演、类型（genre）等的电影。
- **网站、博客、新闻推荐 (Websites, blogs, news)**：推荐内容“相似”的其他网站或文章。

### 2.2 行动流程 (Plan of Action) `[P.12]`

基于内容推荐的完整闭环流程为：

1. 根据用户喜爱的物品（图中红色圆形与红色三角形）构建**物品画像 (Item profiles)**。
2. 汇总用户喜爱物品的特征，构建**用户画像 (User profile)**（如“红色、圆形、三角形”）。
3. 将用户画像与候选物品（图中红色六边形、绿色圆形、蓝色正方形、绿色正方形）进行**匹配 (match)**。
4. 将最匹配的物品**推荐 (recommend)** 给用户。

![基于内容推荐的行动流程图](assets/Lecture16B/p12_content_based_flow.png)
*图：基于内容推荐的闭环流程：likes → Item profiles → build → User profile → match → recommend `[P.12]`*

### 2.3 物品画像 (Item Profiles) `[P.13]`

- 为每个物品构建一个**物品画像 (item profile)**。
- 画像是一个**特征集合（向量）(set/vector of features)**：
  - **电影**：作者/编剧、片名、演员、导演等。
  - **文本**：文档中“重要”词的集合。
- **如何挑选重要特征？**
  - 文本挖掘中常用的启发式方法是 **TF-IDF**（词频 $\times$ 逆文档频率，Term Frequency $\times$ Inverse Document Frequency）：
    - **词项 (Term)** $\leftrightarrow$ **特征 (Feature)**。
    - **文档 (Document)** $\leftrightarrow$ **物品 (Item)**。

### 2.4 补充：TF-IDF (Sidenote: TF-IDF) `[P.14]`

设 $f_{ij}$ 为词项（特征）$i$ 在文档（物品）$j$ 中出现的频率，则归一化的**词频 (Term Frequency, TF)** 定义为：

$$
TF_{ij} = \frac{f_{ij}}{\max_k f_{kj}}
$$

*(注：对 TF 进行归一化是为了降低“较长”文档的词频偏差。)*

设 $n_i$ 为包含词项 $i$ 的文档数，$N$ 为文档总数，则**逆文档频率 (Inverse Document Frequency, IDF)** 定义为：

$$
IDF_i = \log \frac{N}{n_i}
$$

**TF-IDF 得分**：

$$
w_{ij} = TF_{ij} \times IDF_i
$$

- **文档画像 (Doc profile)**：TF-IDF 得分最高的一组词及其对应的得分。

### 2.5 用户画像与评分预测 (User Profiles and Prediction) `[P.15]`

- **用户画像的常见构建方式**：
  - 对用户已评分物品的画像取**加权平均**。
  - **变体 (Variation)**：以用户评分与**该物品平均评分之差**作为权重。
  - 其他组合方式……
- **预测启发式规则 (Prediction heuristic)**：
  - 给定用户画像 $\boldsymbol{x}$ 与物品画像 $\boldsymbol{i}$，使用余弦相似度估计效用值：

$$
u(\boldsymbol{x}, \boldsymbol{i}) = \cos(\boldsymbol{x}, \boldsymbol{i}) = \frac{\boldsymbol{x} \cdot \boldsymbol{i}}{\|\boldsymbol{x}\| \cdot \|\boldsymbol{i}\|}
$$

### 2.6 基于内容推荐的优点 (Pros: Content-based Approach) `[P.16]`

- **+ 无需其他用户的数据**：不存在（因缺少他人数据导致的）冷启动或稀疏性问题。
- **+ 能够服务品味独特的用户**：即使某用户的偏好与众不同，也能进行推荐。
- **+ 能够推荐新物品与冷门物品**：不存在**首位评分者问题 (first-rater problem)**。
- **+ 可提供推荐解释**：可以通过列出促成推荐的内容特征来向用户解释为何推荐该物品。

### 2.7 基于内容推荐的缺点 (Cons: Content-based Approach) `[P.17]`

- **− 难以提取合适的特征**：例如对于图像、电影、音乐等非结构化内容，特征设计非常困难。
- **− 对新用户的推荐问题**：没有历史交互记录时，**如何构建用户画像？**
- **− 过度专业化 (Overspecialization)**：
  - 永远不会推荐超出用户现有内容画像范围的物品。
  - 现实中用户往往拥有多种兴趣。
  - **无法利用其他用户的质量评价 (Unable to exploit quality judgments of other users)**。

---

## 三、协同过滤 (Collaborative Filtering) `[P.18]`

本章主题为**利用其他用户的质量评价 (Harnessing quality judgments of other users)**，涵盖两种主要形式：

- **基于用户的协同过滤 (User-User Collaborative Filtering)**。
- **基于物品的协同过滤 (Item-Item Collaborative Filtering)**。

### 3.1 基于用户的协同过滤 (User-User Collaborative Filtering) `[P.19]`

1. 考虑目标用户 $x$。
2. 在数据库中查找评分模式与 $x$ **“相似”**的其他用户集合 $N$。
3. 根据集合 $N$ 中用户的评分来估计用户 $x$ 对未评分物品的评分，并生成推荐。

![基于用户的协同过滤示意图](assets/Lecture16B/p19_user_user_cf.png)
*图：User-User 协同过滤流程：查找与用户 $x$ 偏好相似的邻近用户集合 $N$，将 $N$ 偏好的物品推荐给 $x$ `[P.19]`*

### 3.2 寻找“相似”用户 (Finding “Similar” Users) `[P.20]`

设 $\boldsymbol{r}_x$ 为用户 $x$ 的评分向量。

- **余弦相似度 (Cosine similarity measure)**：

$$
\mathrm{sim}(x, y) = \cos(\boldsymbol{r}_x, \boldsymbol{r}_y) = \frac{\boldsymbol{r}_x \cdot \boldsymbol{r}_y}{\|\boldsymbol{r}_x\| \cdot \|\boldsymbol{r}_y\|}
$$

示例（将 $\boldsymbol{r}_x, \boldsymbol{r}_y$ 视为向量/点）：$\boldsymbol{r}_x = \{1, 0, 0, 1, 3\}$，$\boldsymbol{r}_y = \{1, 0, 2, 2, 0\}$。

- **皮尔逊相关系数 (Pearson correlation coefficient)**：
  - 设 $S_{xy}$ 为**用户 $x$ 和用户 $y$ 共同评分过的物品集合**。
  - 设 $\overline{r_x}, \overline{r_y}$ 分别为用户 $x, y$ 的平均评分。

$$
\mathrm{sim}(x, y) = \frac{\sum_{s \in S_{xy}} (r_{xs} - \overline{r_x})(r_{ys} - \overline{r_y})}{\sqrt{\sum_{s \in S_{xy}} (r_{xs} - \overline{r_x})^2} \sqrt{\sum_{s \in S_{xy}} (r_{ys} - \overline{r_y})^2}}
$$

### 3.3 相似度度量对比示例 (Similarity Metric) `[P.21]`

给定以下效用矩阵（电影系列：HP = *Harry Potter*，TW = *Twilight*，SW = *Star Wars*）：

| 用户 \ 电影 | HP1 | HP2 | HP3 | TW | SW1 | SW2 | SW3 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$A$** | 4 | | | 5 | 1 | | |
| **$B$** | 5 | 5 | 4 | | | | |
| **$C$** | | | | 2 | 4 | 5 | |
| **$D$** | | 3 | | | | | 3 |

- **直觉期望**：$\mathrm{sim}(A, B) > \mathrm{sim}(A, C)$（$A$ 与 $B$ 都喜欢 HP 系列；$A$ 与 $C$ 对 TW 和 SW1 的评价恰好相反）。
- **直接计算余弦相似度**（将缺失项视为 0）：$0.386 > 0.322$。
  - **问题**：把所有缺失评分都视为最“负面”的最低分（0）是不合理的。
- **解决方案**：**减去各行均值（中心化，subtract the row mean）**（各用户均值：$\overline{r_A} = \frac{10}{3}$，$\overline{r_B} = \frac{14}{3}$，$\overline{r_C} = \frac{11}{3}$，$\overline{r_D} = 3$）：

| 用户 \ 电影 | HP1 | HP2 | HP3 | TW | SW1 | SW2 | SW3 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$A$** | $2/3$ | | | $5/3$ | $-7/3$ | | |
| **$B$** | $1/3$ | $1/3$ | $-2/3$ | | | | |
| **$C$** | | | | $-5/3$ | $1/3$ | $4/3$ | |
| **$D$** | | $0$ | | | | | $0$ |

- **中心化后的余弦相似度**（$\mathrm{sim}(A, B)$ 与 $\mathrm{sim}(A, C)$）：$0.092 > -0.559$，成功区分出 $A$ 与 $B$ 正相关、与 $C$ 强负相关。

> **原课件注**：本页直接计算余弦相似度处原课件写为 `0.386 > 0.322`。按表内数值精确计算（缺失项填 0）：$\mathrm{sim}(A, B) = \frac{4 \times 5}{\sqrt{4^2+5^2+1^2}\sqrt{5^2+5^2+4^2}} = \frac{20}{\sqrt{42 \times 66}} \approx 0.3799$（约 `0.380`），$\mathrm{sim}(A, C) = \frac{5 \times 2 + 1 \times 4}{\sqrt{42}\sqrt{2^2+4^2+5^2}} = \frac{14}{\sqrt{42 \times 45}} \approx 0.3220$；中心化后 $\mathrm{sim}(A, B) = \frac{2/9}{\sqrt{78/9}\sqrt{6/9}} \approx 0.0925$（原课件截断写作 `0.092`），$\mathrm{sim}(A, C) = \frac{-32/9}{\sqrt{78/9}\sqrt{42/9}} \approx -0.5591$。

### 3.4 评分预测 (Rating Predictions) `[P.22]`

从相似度度量过渡到推荐预测：

- 设 $\boldsymbol{r}_x$ 为用户 $x$ 的评分向量。
- 设 $N$ 为**最相似于 $x$ 且已对物品 $i$ 评分的 $k$ 个用户**的集合。
- 预测用户 $x$ 对物品 $i$ 的评分（简单平均与相似度加权平均）：

$$
r_{xi} = \frac{1}{k} \sum_{y \in N} r_{yi}
$$

$$
r_{xi} = \frac{\sum_{y \in N} s_{xy} \cdot r_{yi}}{\sum_{y \in N} s_{xy}}, \quad \text{其中 } s_{xy} = \mathrm{sim}(x, y)
$$

- 此外还有许多其他的聚合预测方式……

> **原课件注**：本页小标题写为 “Prediction for item $s$ of user $x$”，而下方两个公式实际使用的物品下标均为 $i$（$r_{xi}$ 与 $r_{yi}$），本文已统一为物品 $i$。

### 3.5 基于物品的协同过滤 (Item-Item Collaborative Filtering) `[P.23]`

- **此前**：基于用户的协同过滤（User-User CF）。
- **另一视角**：**基于物品的协同过滤（Item-Item CF）**：
  - 对于目标物品 $i$，依据用户给出的评分评估它与其他物品 $j$ 的相似度，找出相似物品。
  - 根据用户 $x$ 对相似物品的评分来估计其对物品 $i$ 的评分。
  - 可以沿用与 User-User 模型相同的相似度度量与预测函数：

$$
r_{xi} = \frac{\sum_{j \in N(i; x)} s_{ij} \cdot r_{xj}}{\sum_{j \in N(i; x)} s_{ij}}
$$

其中：
- $s_{ij}$：物品 $i$ 与物品 $j$ 之间的相似度。
- $r_{xj}$：用户 $x$ 对物品 $j$ 的评分。
- $N(i; x)$：用户 $x$ 已评分且与物品 $i$ 最相似的物品集合。

### 3.6 Item-Item CF 完整数值算例（$|N| = 2$）`[P.24-28]`

#### (1) 原始效用矩阵 `[P.24]`

以下矩阵包含 6 部电影（行，movies）和 12 位用户（列，users）；空白单元格表示**未知评分**，有数字的单元格（原课件黄色高亮）表示 **1 到 5 之间的已知评分**：

| 电影 \ 用户 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 1 | | 3 | | | 5 | | | 5 | | 4 | |
| **2** | | | 5 | 4 | | | 4 | | | 2 | 1 | 3 |
| **3** | 2 | 4 | | 1 | 2 | | 3 | | 4 | 3 | 5 | |
| **4** | | 2 | 4 | | 5 | | | 4 | | | 2 | |
| **5** | | | 4 | 3 | 4 | 2 | | | | | 2 | 5 |
| **6** | 1 | | 3 | | 3 | | | 2 | | | 4 | |

#### (2) 预测目标 `[P.25]`

需要估计**用户 5 对电影 1 的评分**（矩阵第 1 行、第 5 列标记为 `?` 的位置，原课件红色高亮）。

#### (3) 邻居选择与相似度计算 `[P.26]`

此处采用**皮尔逊相关系数**作为相似度度量（原课件按如下两步执行）：

1. 从每部电影 $i$ 的已评分项中减去其平均评分 $m_i$（未评分项仍保持为 0）。以电影 1 为例：
   - 均值 $m_1 = (1 + 3 + 5 + 5 + 4) / 5 = 3.6$。
   - 中心化后的第 1 行向量：`[-2.6, 0, -0.6, 0, 0, 1.4, 0, 0, 1.4, 0, 0.4, 0]`。
2. 计算中心化后各行向量之间的**余弦相似度** $\mathrm{sim}(1, m)$。

![Item-Item CF 邻居选择与行相似度](assets/Lecture16B/p26_item_cf_neighbors.png)
*图：Item-Item CF 中找出用户 5 已评分且与电影 1 最相似的 2 部电影（红色标出的电影 3 和电影 6） `[P.26]`*

各电影与电影 1 的相似度汇总如下：

| 电影 $m$ | 1 | 2 | **3** | 4 | 5 | **6** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $\mathrm{sim}(1, m)$ | $1.00$ | $-0.18$ | **$\underline{0.41}$** | $-0.10$ | $-0.31$ | **$\underline{0.59}$** |

因此，在用户 5 已评分的电影（3、4、5、6）中，选取与电影 1 最相似的 $|N| = 2$ 个邻居：**电影 3** 与 **电影 6**。

#### (4) 相似度权重 `[P.27]`

取出所选邻居对应的相似度权重：

$$
s_{1,3} = 0.41, \qquad s_{1,6} = 0.59
$$

#### (5) 加权平均预测 `[P.28]`

利用加权平均公式预测用户 5 对电影 1 的评分（其中用户 5 对电影 3、6 的已知评分分别为 2 和 3）：

$$
r_{1,5} = \frac{0.41 \times 2 + 0.59 \times 3}{0.41 + 0.59} = \frac{2.59}{1.00} \approx 2.6
$$

![Item-Item CF 预测结果图](assets/Lecture16B/p28_item_cf_predict.png)
*图：将预测值 $2.6$ 回填至效用矩阵第 1 行、第 5 列 `[P.28]`*

> **原课件注**：`[P.28]` 右下角公式将下标顺序写反为 $r_{ix} = \frac{\sum_{j \in N(i; x)} s_{ij} \cdot r_{jx}}{\sum s_{ij}}$（并将电影 1、用户 5 记作 `r_{1.5}`），即此处第一下标为物品、第二下标为用户，与 `[P.22]`、`[P.23]`、`[P.29]` 中的 $r_{xi}$ 记号相反；另精确使用未截断相似度（$s_{1,3} \approx 0.4140, s_{1,6} \approx 0.5870$）计算得 $2.5864 \approx 2.6$。

### 3.7 协同过滤的常见实践：引入基线估计 (CF: Common Practice) `[P.29]`

与此前直接加权平均 $r_{xi} = \frac{\sum_{j \in N(i; x)} s_{ij} r_{xj}}{\sum_{j \in N(i; x)} s_{ij}}$ 相比，工程实践中常引入**基线估计 (baseline estimate)** 来消除用户打分宽松度和物品整体口碑的固有偏差：

1. 定义物品 $i$ 与 $j$ 之间的相似度 $s_{ij}$。
2. 选取 $k$ 个近邻 $N(i; x)$：与物品 $i$ 最相似且已被用户 $x$ 评分的物品。
3. 使用带基线偏置的加权平均公式估计评分 $r_{xi}$：

$$
r_{xi} = b_{xi} + \frac{\sum_{j \in N(i; x)} s_{ij} \cdot (r_{xj} - b_{xj})}{\sum_{j \in N(i; x)} s_{ij}}
$$

其中 $r_{xi}$ 的**基线估计**为：

$$
b_{xi} = \mu + b_x + b_i
$$

- $\mu$：所有电影评分的**全局均值 (overall mean movie rating)**。
- $b_x$：**用户 $x$ 的评分偏差**（rating deviation of user $x$），即（用户 $x$ 的平均评分）$- \mu$。
- $b_i$：**电影 $i$ 的评分偏差**（rating deviation of movie $i$）。

### 3.8 Item-Item 与 User-User 对比 (Item-Item vs. User-User) `[P.30]`

对比如下效用矩阵示例：

| 用户 \ 物品 | Avatar | LOTR | Matrix | Pirates |
| :--- | :---: | :---: | :---: | :---: |
| **Alice** | 1 | | 0.8 | |
| **Bob** | | 0.5 | | 0.3 |
| **Carol** | 0.9 | | 1 | 0.8 |
| **David** | | | 1 | 0.4 |

> **核心结论**：在实践中，**Item-Item 协同过滤往往比 User-User 协同过滤效果更好**。
> **原因**：物品之间的相似度更容易准确估计，而用户往往拥有**多种兴趣品味 (multiple tastes)**。

### 3.9 协同过滤的优点与思考题 (Pros of Collaborative Filtering) `[P.31]`

- **+ 适用于任何类型的物品**：无需进行特征选择（No feature selection needed）。
- **思考题 (Question)**：
  - Item-Item 协同过滤方法看起来与基于内容的推荐方法很相似——二者都会先评估物品之间的相似度，再推荐相似物品。
  - **为什么协同过滤方法不存在物品特征选择的问题？**（思考提示：CF 直接用群体用户行为/评分向量隐式刻画物品，而不依赖人工设计的显式内容属性。）

### 3.10 协同过滤的缺点 (Cons of Collaborative Filtering) `[P.32]`

- **− 冷启动 (Cold Start)**：系统中需要足够多的用户才能找到有效匹配。
- **− 稀疏性 (Sparsity)**：用户-评分矩阵高度稀疏，很难找到对相同物品打过分的用户。
- **− 首位评分者问题 (First rater)**：无法推荐此前从未被评分过的物品（例如新上线物品）。
- **− 流行度偏差 (Popularity bias)**：
  - 倾向于推荐热门物品。
  - 无法向品味独特的用户推荐合适的冷门物品。
- **− 可扩展性 (Scalability)**：用户数与物品数庞大，给计算带来挑战。
  - **解决方案**：并行计算框架、高效算法。

### 3.11 混合推荐方法 (Hybrid Methods) `[P.33]`

- **实现两个或多个不同的推荐器并融合预测结果**：
  - 例如使用线性模型组合多个推荐器的预测。
- **将基于内容的方法加入协同过滤**：
  - 当用户数量很少或效用矩阵过于稀疏时，纯协同过滤可能无法给出准确推荐。
  - 此时可退回到基于内容的方法进行推荐，或结合两种方法的推荐结果。

---

## 四、基于矩阵分解的推荐系统 (Matrix-Factorization-Based Recommender Systems) `[P.34]`

### 4.1 效用矩阵表示 (Matrix Factorization Based Method) `[P.35]`

**矩阵分解 (Matrix Factorization)** 是推荐系统中一种非常有效的方法。将效用矩阵记为 $m \times n$ 矩阵 $\boldsymbol{R}$：

![矩阵分解中的效用矩阵示意图](assets/Lecture16B/p35_mf_utility_matrix.png)
*图：$m \times n$ 效用矩阵及其下标定义 `[P.35]`*

符号定义：
- $m, n$：用户总数与物品总数。
- $u, v$：第 $u$ 个用户与第 $v$ 个物品的索引。
- $r_{u,v}$：第 $u$ 个用户给第 $v$ 个物品的评分。

### 4.2 低秩分解与正则化目标函数 (Cont'd) `[P.36]`

将效用矩阵 $\boldsymbol{R} \in \mathbb{R}^{m \times n}$ 近似分解为两个低秩矩阵的乘积 $\boldsymbol{P}^T \boldsymbol{Q}$，其中 $\boldsymbol{P}^T \in \mathbb{R}^{m \times k}$ 的第 $u$ 行为用户隐向量 $\boldsymbol{p}_u^T$，$\boldsymbol{Q} \in \mathbb{R}^{k \times n}$ 的第 $v$ 列为物品隐向量 $\boldsymbol{q}_v$（$k$ 为隐特征维度）：

![矩阵分解 R 近似等于 P^T 乘以 Q 示意图](assets/Lecture16B/p36_mf_decomposition.png)
*图：将 $m \times n$ 效用矩阵 $\boldsymbol{R}$ 分解为 $\boldsymbol{P}^T (m \times k)$ 与 $\boldsymbol{Q} (k \times n)$，其中 $r_{u,v} \approx \boldsymbol{p}_u^T \boldsymbol{q}_v$ `[P.36]`*

优化目标函数为（最小化已知评分上的平方误差并加入 $L_2$ 正则化项）：

$$
\min_{\boldsymbol{P}, \boldsymbol{Q}} \sum_{(u, v \in R)} \left(r_{u,v} - \boldsymbol{p}_u^T \boldsymbol{q}_v\right)^2 + \lambda_P \|\boldsymbol{p}_u\|^2 + \lambda_Q \|\boldsymbol{q}_v\|^2
$$

> **原课件注**：`[P.36]` 求和下标写作 $(u, v \in R)$，`[P.37]` 写作 $u, v \in R$（均指已知评分集合中的观测对 $(u, v)$）。严格记法中，正则化项若置于求和号之外应写为 $\lambda_P \sum_u \|\boldsymbol{p}_u\|^2 + \lambda_Q \sum_v \|\boldsymbol{q}_v\|^2$；置于求和号之内（即按观测样本累加）则是随机梯度下降（SGD）逐样本更新时的常见简写。

### 4.3 随机梯度下降优化与预测 (Cont'd) `[P.37]`

可以使用**随机梯度下降 (SGD)** 来优化上述目标函数：

$$
L = \sum_{u, v \in R} \left(r_{u,v} - \boldsymbol{p}_u^T \boldsymbol{q}_v\right)^2 + \lambda_P \|\boldsymbol{p}_u\|^2 + \lambda_Q \|\boldsymbol{q}_v\|^2
$$

- 对所有已观测评分 $u, v \in R$，计算目标函数关于 $\boldsymbol{p}_u$ 和 $\boldsymbol{q}_v$ 的梯度并迭代更新。
- **训练完成后**，使用内积 **$\boldsymbol{p}_u^T \boldsymbol{q}_v$** 来预测用户 $u$ 对物品 $v$ 的评分。

---

## 五、推荐系统评估 (Evaluation) `[P.38]`

### 5.1 完整评分矩阵示例 (Evaluation) `[P.39]`

以一个包含 10 位用户（行，users）和 6 部电影（列，movies）的评分矩阵为例（原课件橙色底纹）：

| 用户 \ 电影 | 1 | 2 | 3 | 4 | 5 | 6 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 1 | 3 | 4 | | | |
| **2** | | 3 | 5 | | | 5 |
| **3** | | | 4 | 5 | | 5 |
| **4** | | | 3 | | | |
| **5** | | | 3 | | | |
| **6** | 2 | | | 2 | | 2 |
| **7** | | | | | 5 | |
| **8** | | 2 | 1 | | | 1 |
| **9** | | 3 | | | 3 | |
| **10** | 1 | | | | | |

### 5.2 划分测试集 (Test Data Set) `[P.40]`

留出评分矩阵右下角（用户 6–10、电影 4–6）的已知评分作为**测试集 (Test Data Set)**，在测试阶段将其遮盖为 `?`，用于检验推荐系统对未知评分的预测准确度：

![评分矩阵划分测试集示意图](assets/Lecture16B/p40_eval_test_split.png)
*图：保留已知评分（橙色）用于训练，留出右下角部分评分（灰色 `?` 区域）作为测试集 `[P.40]`*

| 用户 \ 电影 | 1 | 2 | 3 | 4（测试区） | 5（测试区） | 6（测试区） |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 1 | 3 | 4 | | | |
| **2** | | 3 | 5 | | | 5 |
| **3** | | | 4 | 5 | | 5 |
| **4** | | | 3 | | | |
| **5** | | | 3 | | | |
| **6** | 2 | | | **`?`** | | **`?`** |
| **7** | | | | | **`?`** | |
| **8** | | 2 | 1 | | | **`?`** |
| **9** | | 3 | | | **`?`** | |
| **10** | 1 | | | | | |

### 5.3 预测评估指标 (Evaluating Predictions) `[P.41]`

- **将预测评分与已知真实评分比较 (Compare predictions with known ratings)**：
  - **均方根误差 (Root-mean-square error, RMSE)**：

$$
\sqrt{\sum_{xi} \left(r_{xi} - r_{xi}^*\right)^2}
$$

其中 $r_{xi}$ 为预测评分，$r_{xi}^*$ 为用户 $x$ 对物品 $i$ 的真实评分。

  > **原课件注**：原课件 RMSE 公式漏写了根号内的样本均值归一化因子 $\frac{1}{N}$（或 $\frac{1}{|T|}$，$T$ 为测试集评分集合）。标准 RMSE 定义应为 $\mathrm{RMSE} = \sqrt{\frac{1}{|T|} \sum_{(x,i) \in T} \left(r_{xi} - r_{xi}^*\right)^2}$。

  - **Top-10 准确率 (Precision at top 10)**：预测结果落在真实前 10 名中的百分比。
  - **秩相关系数 (Rank Correlation)**：系统完整排序与用户真实完整排序之间的**斯皮尔曼秩相关系数 (Spearman's rank correlation)**。
- **另一种方法：0/1 模型 (0/1 model)**：
  - **覆盖率 (Coverage)**：系统能够做出预测的物品/用户数量。
  - **精确率 (Precision)**：预测结果的准确度。
  - **受试者工作特征曲线 (Receiver Operating Characteristic, ROC)**：刻画假阳性 (false positives) 与假阴性 (false negatives) 之间的权衡曲线。

### 5.4 误差度量的局限性 (Problems with Error Measures) `[P.42]`

- **狭隘关注预测精度有时会偏离推荐系统的真正目标**：
  - **预测多样性 (Prediction Diversity)**。
  - **预测上下文/情境 (Prediction Context)**。
  - **预测结果的排序 (Order of predictions)**。
- **实践中我们只关心预测高评分物品**：
  - RMSE 可能会惩罚那些在**高评分物品上表现很好、但在其余（低评分）物品上表现较差**的方法。
