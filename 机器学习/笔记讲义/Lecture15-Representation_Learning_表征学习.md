# Lecture 15：图像与文本表征学习 (Representation Learning for Images and Texts)

> **课程信息**：中山大学《机器学习》（Machine Learning）｜授课教师：苏勤亮（Qinliang Su）｜原课件：[`Lecture15-Representation Learning.pdf`](../课件/苏勤亮PPT/Lecture15-Representation%20Learning.pdf)｜日期：`12/12/24`｜总页数：`68` 页 `[P.1]`

---

## 课程大纲 (Outline) `[P.1]`

1. 表征学习概述 (Introduction to Representation Learning) `[P.2-4]`
2. 图像表征学习 (Image Representation) `[P.5-26]`
3. 文本表征学习：独热、词袋与 TF-IDF (One-Hot, BOW & TF-IDF) `[P.27-34]`
4. Word2Vec 表征 (Word2Vec Representation) `[P.35-48]`
5. 基于 BERT 的表征 (BERT-Based Representation) `[P.49-59]`
6. 针对下游任务微调 BERT (Fine-tuning BERT for Downstream Tasks) `[P.60-68]`

---

## 一、表征学习概述 (Introduction to Representation Learning) `[P.2-4]`

### 1.1 什么是表征学习？ (What is representation learning?) `[P.2]`

- **表征学习 (Representation Learning)** 旨在将每一个数据实例 $x_i$ 映射为空间 $\mathbb{R}^d$ 中的一个**向量**。
- 数据 $x_i$ 可以是任意格式，例如图像、词语、句子、视频、语音等。

![语义空间中的向量映射示意](assets/Lecture15/p02_semantic_space.png)
*图：数据实例在三维向量空间中的映射示意（语义相近的 `dolphin`、`porpoise`、`SeaWorld` 彼此接近，而 `Camera`、`Paris` 位于不同区域）`[P.2]`*

> **核心结论**：显然，这种映射并非唯一，数据可以通过无数种方式映射到向量空间中。

### 1.2 什么是好的表征？ (What makes up a good representation?) `[P.3]`

> **核心结论**：好的表征应当**尽可能多地保留原始数据的语义信息 (semantic information)**，而不是保留全部原始信息。

- **示例**：用 $\mathbb{R}^2$ 中的向量表示手写数字时，好的表征应使属于同一数字类别的图像表征彼此靠近。

![手写数字二维隐空间与采样快照](assets/Lecture15/p03_latent_space_digits.png)
*图：手写数字在二维隐空间 (2D latent space) 中的分布及局部轨迹采样快照（a–f 展示了不同区域及相邻轨迹对应的数字图像）`[P.3]`*

### 1.3 为什么需要表征学习？ (Why is representation learning needed?) `[P.4]`

- 与原始数据相比，表征通常对**下游应用更加友好 (more friendly to downstream applications)**，原因在于表征：
  - **更加紧凑 (much more compact)**；
  - **丢弃了无关信息**，同时保留了最重要的**语义信息 (semantic information)**。
- 表征可应用于各类下游任务，例如：
  - **分类 (Classification)**
  - **聚类 (Clustering)**
  - **相似性检索 (Similarity search)**
  - **异常检测 (Anomaly detection)**

---

## 二、图像表征学习 (Image Representation) `[P.5-26]`

### 2.1 有监督场景 (Supervised Case) `[P.6-7]`

- 给定一组**图像-标签对** $\{x_i, y_i\}_{i=1}^N$，在其上训练一个分类器 `[P.6]`。
- 最后一层卷积层输出的特征图 (feature map) 可视为输入图像的表征 `[P.6]`（思考：为什么？——因为经多层卷积与池化逐级抽象后，该层输出已作为“特征提取器”丢弃了低层像素噪声、保留了与类别判别最相关的语义信息）。

![有监督 CNN 特征提取与分类示意](assets/Lecture15/p06_supervised_cnn.png)
*图：有监督 CNN 架构示意，红框标出了最后一层卷积特征图（特征提取器输出），其后接入全连接分类器与 Softmax 损失 `[P.6]`*

> **原课件注**：`[P.6]` 原文写作 “Feature maps output the last convolutional layer”，缺少介词 `from`，意指“最后一层卷积层输出的特征图”。

- 除卷积特征图外，有时也使用**全连接倒数第二层 (fully-connected penultimate layer) 的输出**作为图像表征 `[P.7]`。

![CNN 各层结构与提取表征位置](assets/Lecture15/p07_cnn_representation.png)
*图：CNN 特征提取、分类与预测完整流程，红框标注了用于提取表征的隐藏层输出 `[P.7]`*

### 2.2 无标签场景：迁移学习 (Without Labels: Transfer Learning) `[P.8]`

- 当给定数据集不包含标签时：
  1. 先在一个**带标签的辅助数据集**（如 ImageNet）上训练 CNN（**预训练, Pre-Training**）；
  2. 将新数据集的图像输入该预训练 CNN，即可获得图像表征；也可以在目标任务上进行**微调 (Fine-Tuning)**。
- 此时，预训练 CNN 可被视为一个**特征提取器 (feature extractor)**。

![基于预训练 CNN 的迁移学习示意](assets/Lecture15/p08_transfer_learning.png)
*图：在 ImageNet 上预训练 CNN 后通过迁移学习 (Transfer Learning) 提取新数据集（细胞图像）特征并微调的示意 `[P.8]`*

### 2.3 无标签且无辅助数据：自编码器与生成模型 (Without Labels & Auxiliary Data) `[P.9-10]`

- 在既无标签又无辅助数据的情况下，需要借助**无监督学习 (unsupervised learning)** `[P.9]`。
- 一种直接方法是在给定无标签数据 $\{x_i\}_{i=1}^N$ 上训练一个**自编码器 (Auto-encoder)**，随后使用其中的**编码器 (Encoder)** $g_\phi$ 来提取表征 $\boldsymbol{z}$；解码器 (Decoder) $f_\theta$ 负责重构输入，使 $\boldsymbol{x} \approx \boldsymbol{x}'$ `[P.9]`。

![自编码器结构示意](assets/Lecture15/p09_autoencoder.png)
*图：自编码器结构示意图，中间瓶颈层 (Bottleneck) 输出的低维压缩向量 $\boldsymbol{z}$ 即为输入 $\boldsymbol{x}$ 的表征 `[P.9]`*

> **核心结论**：**PCA 可以被看作一种线性自编码器 (linear auto-encoder)** `[P.9]`。

- 也可以在无标签数据 $\{x_i\}_{i=1}^N$ 上训练**生成模型 (generative models)**（如变分自编码器 VAE），并利用概率编码器 $q_\phi(\boldsymbol{z}|\boldsymbol{x})$ 提取表征 `[P.10]`。
- 概率编码器输出隐变量分布的均值 $\boldsymbol{\mu}$ 与标准差 $\boldsymbol{\sigma}$，通过**重参数化技巧 (Re-parameterization trick)** 采样得到隐向量 $\boldsymbol{z}$：

$$
\boldsymbol{z} = \boldsymbol{\mu} + \boldsymbol{\sigma} \odot \boldsymbol{\epsilon}, \qquad \boldsymbol{\epsilon} \sim \mathcal{N}(0, \boldsymbol{I})
$$

![生成模型（变分自编码器）结构示意](assets/Lecture15/p10_vae_generative.png)
*图：概率编码器 $q_\phi(\boldsymbol{z}|\boldsymbol{x})$ 与概率解码器 $p_\theta(\boldsymbol{x}|\boldsymbol{z})$ 构成的生成模型结构示意 `[P.10]`*

> **核心结论**：采用生成式方法，可以**方便地将各种先验知识 (prior knowledge) 施加到学习过程中** `[P.10]`。

### 2.4 对比学习：SimCLR (Contrastive Learning: SimCLR [Chen et al., 2020]) `[P.11-13]`

#### 数据增强 (Data augmentation) `[P.11]`

- 对原始图像 $\boldsymbol{x}_i$ 应用以下一种或多种增强操作的组合，生成其正样本增强视图：

$$
\boldsymbol{x}_i^+ = \mathrm{aug}(\boldsymbol{x}_i)
$$

![SimCLR 十种数据增强方法示例](assets/Lecture15/p11_simclr_augmentations.png)
*图：SimCLR 中的数据增强操作示例：(a) 原图；(b) 裁剪与缩放；(c) 裁剪、缩放与翻转；(d) 颜色失真（去色）；(e) 颜色失真（抖动）；(f) 旋转 $\{90^\circ, 180^\circ, 270^\circ\}$；(g) 随机遮挡 (Cutout)；(h) 高斯噪声；(i) 高斯模糊；(j) Sobel 滤波 `[P.11]`*

- **SimCLR 的基本思想**：**拉近** $\boldsymbol{x}_i$ 与其正样本 $\boldsymbol{x}_i^+$ 的表征，同时**推远** $\boldsymbol{x}_i$ 与其他样本 $\boldsymbol{x}_j$ 和 $\boldsymbol{x}_j^+$（$j \neq i$）的表征。

#### SimCLR 框架与 InfoNCE 损失 `[P.12-13]`

![SimCLR 对比学习框架](assets/Lecture15/p12_simclr_framework.png)
*图：SimCLR 对比学习框架：从同一增强操作族中独立采样两个增强算子 $t \sim \mathcal{T}$ 与 $t' \sim \mathcal{T}$，得到相关视图 $\tilde{\boldsymbol{x}}_i, \tilde{\boldsymbol{x}}_j$；经基础编码器 $f(\cdot)$ 得到表征 $\boldsymbol{h}_i, \boldsymbol{h}_j$，再经投影头 $g(\cdot)$ 得到 $\boldsymbol{z}_i, \boldsymbol{z}_j$ 并最大化其一致性 `[P.12]`*

![SimCLR 批内正样本对编码流程](assets/Lecture15/p12_simclr_batch_pairs.png)
*图：批内 $N$ 个正样本对经过共享编码器得到 $\boldsymbol{z} \in \mathbb{R}^{2N \times D}$，其中每对第 $2k$ 和 $2k+1$ 个元素构成一个正样本对 `[P.12]`*

- 所有 $\boldsymbol{z}_i$ 均来自**同一个神经网络**，训练目标是最小化 **InfoNCE 损失**（与互信息密切相关）`[P.12]`：

$$
\mathrm{Loss} = -\log \frac{e^{\mathrm{sim}(\boldsymbol{z}_i, \boldsymbol{z}_i^+)/\tau}}{e^{\mathrm{sim}(\boldsymbol{z}_i, \boldsymbol{z}_i^+)/\tau} + \sum_{j \neq i} e^{\mathrm{sim}(\boldsymbol{z}_i, \boldsymbol{z}_j)/\tau} + \sum_{j \neq i} e^{\mathrm{sim}(\boldsymbol{z}_i, \boldsymbol{z}_j^+)/\tau}}
$$

- 其中 $\boldsymbol{z} = g(f(\boldsymbol{x}))$，$\tau$ 为温度参数 (temperature)，相似度定义为**余弦相似度 (cosine similarity)**：

$$
\mathrm{sim}(\boldsymbol{z}_i, \boldsymbol{z}_j) = \frac{\boldsymbol{z}_i^T \boldsymbol{z}_j}{\|\boldsymbol{z}_i\|\|\boldsymbol{z}_j\|}
$$

> **原课件注**：`[P.12]` 图注源自 SimCLR 原论文 Figure 2，末尾截断于 `After`；另正文 “All $z_i$'s comes from...” 为主谓一致笔误。

- 训练完成后，将编码器 $f(\cdot)$ 的输出作为输入图像 $\boldsymbol{x}$ 的最终表征 `[P.13]`：

$$
\boldsymbol{h} = f(\boldsymbol{x})
$$

- $g(\cdot)$ 称为**投影头 (projection head)**，通常由一个浅层多层感知机 (shallow MLP) 实现 `[P.13]`。

### 2.5 表征质量评估 (Assessing the Quality of Representation) `[P.14-15]`

#### 线性探测 (Linear probing) `[P.14]`

- 在 ImageNet 训练集上使用 SimCLR 训练特征编码器；
- **冻结特征编码器**，仅在输出特征之上训练一个**线性分类器 (linear classifier)** 来评估表征质量。

![ImageNet 线性探测 Top-1 准确率对比](assets/Lecture15/p14_simclr_linear_probing.png)
*图：不同自监督方法与有监督基线在 ImageNet 上的线性探测 Top-1 准确率随参数量变化对比（ResNet-50 及其 $2\times$、$4\times$ 宽度版本）`[P.14]`*

#### 半监督学习微调 (Semi-supervised learning on SimCLR features) `[P.15]`

- 在 ImageNet 训练集上使用 SimCLR 训练特征编码器；
- 仅使用 ImageNet 上 **1% / 10% 的有标签数据**对编码器进行微调 (finetune)。

*Table 7：少量标签训练下的 ImageNet Top-5 准确率对比 `[P.15]`*

| Method | Architecture | Label fraction: 1% (Top 5) | Label fraction: 10% (Top 5) |
| :--- | :--- | :---: | :---: |
| Supervised baseline | ResNet-50 | 48.4 | 80.4 |
| *Methods using other label-propagation:* | | | |
| Pseudo-label | ResNet-50 | 51.6 | 82.4 |
| VAT+Entropy Min. | ResNet-50 | 47.0 | 83.4 |
| UDA (w. RandAug) | ResNet-50 | - | 88.5 |
| FixMatch (w. RandAug) | ResNet-50 | - | 89.1 |
| S4L (Rot+VAT+En. M.) | ResNet-50 ($4\times$) | - | 91.2 |
| *Methods using representation learning only:* | | | |
| InstDisc | ResNet-50 | 39.2 | 77.4 |
| BigBiGAN | RevNet-50 ($4\times$) | 55.2 | 78.8 |
| PIRL | ResNet-50 | 57.2 | 83.8 |
| CPC v2 | ResNet-161($*$) | 77.9 | 91.2 |
| **SimCLR (ours)** | ResNet-50 | 75.5 | 87.8 |
| **SimCLR (ours)** | ResNet-50 ($2\times$) | 83.0 | 91.2 |
| **SimCLR (ours)** | ResNet-50 ($4\times$) | **85.8** | **92.6** |

> 注：原表蓝色方框重点高亮了最后三行 `SimCLR (ours)` 结果。

### 2.6 SimCLR 的设计选择 (SimCLR Design Choices) `[P.16-17]`

#### 投影头 (Projection head) `[P.16]`

![不同投影头与输出维度的 Top-1 准确率对比](assets/Lecture15/p16_projection_head_ablation.png)
*图：线性投影 (Linear)、非线性投影 (Non-linear) 与无投影头 (None) 在不同输出维度下的 Top-1 准确率对比 `[P.16]`*

![SimCLR 框架中投影头高亮位置](assets/Lecture15/p16_projection_head_diagram.png)
*图：SimCLR 框架中蓝框标出的投影头 $g(\cdot)$ 及空间 $\boldsymbol{z}$ 一致性最大化部分 `[P.16]`*

- 引入线性或**非线性投影头**能大幅提升表征质量（非线性投影头在各个输出维度 32–2048 上均最优且对维度不敏感）。可能的原因有两点：
  1. 空间 $\boldsymbol{z}$ 更像是一个专门为 SimCLR 代理任务 (proxy task) 优化的空间；
  2. 通过引入投影头 $g(\cdot)$，可以在**表征空间 $\boldsymbol{h}$ 中保留更多信息**（避免对比损失直接丢弃对下游有用的信息，如颜色或方向等增强不变性之外的信息）。

> **原课件注**：`[P.16]` 幻灯片包含三处英文拼写笔误：`qualtity`（quality）、`reaons`（reasons）、`leaveraging`（leveraging）。

#### 使用大批量 (Using large batch size) `[P.17]`

- **大训练批量 (large training batch size)** 对 SimCLR 至关重要（因为批内其他样本充当负样本，更大的批量意味着更多的负样本）。
- 但大批量也会带来巨大的显存占用 (large memory footprint)，对硬件提出更高要求。

![不同批量大小与训练轮数下的 Top-1 准确率](assets/Lecture15/p17_batch_size_ablation.png)
*图：不同 Batch size（256 至 8192）与训练轮数（100 至 1000 epochs）下 SimCLR 的 Top-1 准确率对比 `[P.17]`*

> **原课件注**：`[P.17]` 原文写作 `crutial`（应为 `crucial`）与 `hardwares`（硬件不可数）。

### 2.7 与互信息的联系 (Connection to the Mutual Information) `[P.18-21]`

#### 互信息的定义 `[P.18]`

- 对于服从联合分布 $p(x, y)$ 的两个随机变量 $X$ 和 $Y$，它们之间的**互信息 (Mutual Information, MI)** 定义为：

$$
\begin{aligned}
I(X; Y) &\triangleq \int p(x, y) \log \frac{p(x, y)}{p(x)p(y)} \, dxdy &&\iff \mathrm{KL}\bigl(p(x, y) \| p(x)p(y)\bigr) \\
&= \int p(x, y) \log \frac{p(y|x)}{p(y)} \, dxdy &&\iff H(Y) - H(Y|X) \\
&= \int p(x, y) \log \frac{p(x|y)}{p(x)} \, dxdy &&\iff H(X) - H(X|Y)
\end{aligned}
$$

![互信息与条件熵韦恩图](assets/Lecture15/p18_mi_venn.png)
*图：熵 $H(X), H(Y)$、条件熵 $H(X|Y), H(Y|X)$ 与互信息 $I(X; Y)$ 之间的关系韦恩图 `[P.18]`*

#### 互信息的变分下界 `[P.19]`

- 可以证明，互信息存在如下**下界 (lower bound)**：

$$
I(X; Y) \ge \log K + \mathbb{E}_{p(x, y) \prod_{k=1}^{K-1} p(y_k)} \left[ \log \frac{e^{s(x, y)}}{e^{s(x, y)} + \sum_{k=1}^{K-1} e^{s(x, y_k)}} \right] \triangleq L
$$

- 其中 $p(y) = \int p(x, y)\,dx$ 为 $p(x, y)$ 的边缘分布；打分函数 $s(x, y)$ 可以是任意形式。

> **核心结论**：在实践中，通过训练 $s(x, y)$ 来最大化该下界。

- 从联合分布采样一个正样本对 $(x, y) \sim p(x, y)$，并从边缘分布 $p(y)$ 独立采样 $K-1$ 个负样本 $\{y_k\}_{k=1}^{K-1}$，可将该下界估计为：

$$
L \approx \log K + \log \frac{e^{s(x, y)}}{e^{s(x, y)} + \sum_{k=1}^{K-1} e^{s(x, y_k)}}
$$

- 参考文献：
  - Poole, Ben, Sherjil Ozair, Aaron Van Den Oord, Alex Alemi, and George Tucker. "On variational bounds of mutual information." *ICML*, pp. 5171–5180, 2019.
  - Oord, Aaron van den, Yazhe Li, and Oriol Vinyals. "Representation learning with contrastive predictive coding." *arXiv:1807.03748*, 2018.

#### 与 InfoNCE 损失的联系 `[P.20-21]`

- 定义两个随机变量 $Z$ 与 $Z^+$ `[P.20]`：

$$
(\boldsymbol{z}, \boldsymbol{z}^+) = \bigl(g(f(t(\boldsymbol{x}))),\; g(f(t'(\boldsymbol{x})))\bigr)
$$

  其中 $\boldsymbol{x} \sim p(\boldsymbol{x})$ 表示训练样本分布，$t, t' \sim \mathcal{T}$ 为从随机增强操作族 $\mathcal{T}$ 中独立采样的两个增强算子。记 $(\boldsymbol{z}, \boldsymbol{z}^+)$ 的联合分布为 $p(\boldsymbol{z}, \boldsymbol{z}^+)$。

> **原课件注**：`[P.20]` 原文将 `variables` 拼写为 `varaibles`；公式中写作 $\bigl(g(f(\mathcal{T}(x))), g(f(\mathcal{T}(x)))\bigr)$ 而未显式区分两次独立采样（其右上角配图正确标注了 $t \sim \mathcal{T}$ 与 $t' \sim \mathcal{T}$）；同时 `[P.20-21]` 的下界公式省略了 `[P.12]` 中的温度参数 $\tau$（等价于将 $1/\tau$ 吸收进打分函数 $s(\boldsymbol{z}, \boldsymbol{z}^+) = \mathrm{sim}(\boldsymbol{z}, \boldsymbol{z}^+)/\tau$）。

- 由此，随机变量 $Z$ 与 $Z^+$ 之间的互信息下界可写为（取 $K = N$，$(\boldsymbol{z}, \boldsymbol{z}^+) \sim p(\boldsymbol{z}, \boldsymbol{z}^+)$ 且 $\boldsymbol{z}_k^+ \sim p(\boldsymbol{z}^+)$）`[P.20]`：

$$
I(Z; Z^+) \ge \log N + \log \frac{e^{\mathrm{sim}(\boldsymbol{z}, \boldsymbol{z}^+)}}{e^{\mathrm{sim}(\boldsymbol{z}, \boldsymbol{z}^+)} + \sum_{k=1}^{N-1} e^{\mathrm{sim}(\boldsymbol{z}, \boldsymbol{z}_k^+)}}
$$

- 由于边缘分布 $p(\boldsymbol{z})$ 与 $p(\boldsymbol{z}^+)$ 相同，我们可以 `[P.21]`：
  - 将 $(\boldsymbol{z}_i, \boldsymbol{z}_i^+)$ 视为从联合分布 $p(\boldsymbol{z}, \boldsymbol{z}^+)$ 采样的样本对；
  - 将所有其他样本 $\{\boldsymbol{z}_j, \boldsymbol{z}_j^+\}_{j \neq i}$ 视为从边缘分布 $p(\boldsymbol{z}^+)$ 独立采样的负样本（共 $2(N-1)$ 个负样本，加上 $1$ 个正样本共计 $K = 2N - 1$ 项）。

> **原课件注**：严谨地说，同一张图像 $j$ 经两次增强得到的 $\boldsymbol{z}_j$ 与 $\boldsymbol{z}_j^+$ 之间存在相关性，并非彼此完全独立，但它们整体上与当前正样本对 $(\boldsymbol{z}_i, \boldsymbol{z}_i^+)$ 独立。`[P.21]` 原文将其近似表述为 “independently drawn from $p(z^+)$”。

- 于是下界可改写为 `[P.21]`：

$$
I(Z; Z^+) \ge \log(2N - 1) + \underbrace{\log \frac{e^{\mathrm{sim}(\boldsymbol{z}_i, \boldsymbol{z}_i^+)}}{e^{\mathrm{sim}(\boldsymbol{z}_i, \boldsymbol{z}_i^+)} + \sum_{j \neq i} e^{\mathrm{sim}(\boldsymbol{z}_i, \boldsymbol{z}_j)} + \sum_{j \neq i} e^{\mathrm{sim}(\boldsymbol{z}_i, \boldsymbol{z}_j^+)}}}_{\text{InfoNCE 损失的相反数}}
$$

> **核心结论**：**最小化 InfoNCE 损失，可以被理解为在最大化 $Z$ 与 $Z^+$ 之间的互信息** `[P.21]`。

### 2.8 动量对比学习：MoCo 与 MoCo V2 (Momentum Contrastive Learning) `[P.22-26]`

#### MoCo [He et al., 2019] `[P.22-23]`

- 负样本的数量在对比学习中至关重要；如何解决 SimCLR 中受限于显存/批量大小的问题？思路是引入 **Memory Bank（记忆库）**，并在 MoCo 中实现为由动量编码器维护的**动态队列 (queue)** `[P.22]`。
- MoCo 同样优化对比学习目标 `[P.22]`：

$$
\mathcal{L}_{q, k^+, \{k^-\}} = -\log \frac{\exp(q \cdot k^+ / \tau)}{\exp(q \cdot k^+ / \tau) + \sum_{k^-} \exp(q \cdot k^- / \tau)}
$$

![MoCo 动量对比学习架构图](assets/Lecture15/p22_moco_architecture.png)
*图：MoCo 架构示意：随机增强后的样本分别送入查询编码器 (encoder) 与动量编码器 (momentum encoder)，动量编码器输出与队列 (queue) 中的历史负样本拼接后计算相似度 (affinity) 与对比损失 `[P.22]`*

- 在**查询编码器 (encoder)** 更新之后 `[P.22]`：
  - **动量编码器 (momentum encoder)** 按指数移动平均更新：

$$
\theta_{\text{momentum}} \leftarrow m\theta_{\text{momentum}} + (1 - m)\theta
$$

  - 将当前批量的正样本键 $k^+$ **入队 (enqueue)** 至队列中（同时移除队列中最旧的键以维持固定队列长度）。

> **原课件注**：`[P.22]` 原文将 `crucial` 拼写为 `crutial`；最后一条写作 “Add the current positive keys $k^+$ into the queue”，工程实现中为先计算当前 mini-batch 的对比损失，再将当前批量的键 $k^+$ 入队并弹出最旧的键。

![MoCo 与 SimCLR 对比结构图](assets/Lecture15/p23_moco_queue_nograd.png)
*图：MoCo 的梯度截断 (`no_grad`) 与队列机制示意图 `[P.23]`*

- **与 SimCLR 的核心区别** `[P.23]`：
  - 维护一个滚动的键队列 (running queue of keys) 作为负样本；
  - **仅通过查询分支 (queries)** 计算梯度并更新编码器（键分支标注 `no_grad`）；
  - 将 **mini-batch 大小与键（负样本）数量解耦**：能够以较小批量支持海量负样本；
  - 键编码器通过动量更新规则缓慢演进：

$$
\theta_{\mathrm{k}} \leftarrow m\theta_{\mathrm{k}} + (1 - m)\theta_{\mathrm{q}}
$$

> **原课件注**：`[P.23]` 原文写作 `min-batch size`（应为 `mini-batch size`），且引用标注为 `He et al., 2020`（MoCo v1 预印本发布于 2019 年底 `[P.22]`，正式发表于 CVPR 2020）。

#### MoCo V2 [Chen et al., 2020] `[P.24]`

- *Improved Baselines with Momentum Contrastive Learning*（Xinlei Chen, Haoqi Fan, Ross Girshick, Kaiming He，Facebook AI Research）
- **融合了 SimCLR 与 MoCo 的思想**：
  - **来自 SimCLR**：非线性投影头 (non-linear projection head) 与更强的数据增强 (strong data augmentation)；
  - **来自 MoCo**：基于动量更新的队列，支持大量负样本训练（**无需 TPU！**）。

#### 消融实验与对比：MoCo vs. SimCLR vs. MoCo V2 `[P.25-26]`

- 针对非线性投影头、强数据增强与训练轮数的消融研究 `[P.25]`：

*Table 1：MoCo 基线消融实验（ResNet-50，ImageNet 线性分类准确率与 VOC 目标检测 5 次试验均值）`[P.25]`*

| case | MLP | aug+ | cos | epochs | ImageNet acc. | VOC $\mathrm{AP}_{50}$ | VOC AP | VOC $\mathrm{AP}_{75}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *supervised* | | | | | 76.5 | 81.3 | 53.5 | 58.8 |
| MoCo v1 | | | | 200 | 60.6 | 81.5 | 55.9 | 62.6 |
| (a) | ✓ | | | 200 | 66.2 | 82.0 | 56.4 | 62.6 |
| (b) | | ✓ | | 200 | 63.4 | 82.2 | 56.8 | 63.2 |
| (c) | ✓ | ✓ | | 200 | 67.3 | **82.5** | 57.2 | 63.9 |
| (d) | ✓ | ✓ | ✓ | 200 | 67.5 | 82.4 | 57.0 | 63.6 |
| (e) | ✓ | ✓ | ✓ | **800** | **71.1** | **82.5** | **57.4** | **64.0** |

> 注：表中 `MLP` 表示使用 MLP 投影头；`aug+` 表示加入额外的模糊 (blur) 增强；`cos` 表示余弦学习率调度。原课件用蓝框高亮了 `MoCo v1` 与 `(a)`–`(c)` 四行。

- **关键结论** `[P.25]`：非线性投影头与强数据增强对对比学习至关重要。

*Table 2：MoCo 与 SimCLR 对比（ResNet-50，1-crop $224 \times 224$，ImageNet 线性分类准确率）`[P.26]`*

| case | MLP | aug+ | cos | epochs | batch | ImageNet acc. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| MoCo v1 `[6]` | | | | 200 | 256 | 60.6 |
| SimCLR `[2]` | ✓ | ✓ | ✓ | 200 | 256 | 61.9 |
| SimCLR `[2]` | ✓ | ✓ | ✓ | 200 | 8192 | 66.6 |
| **MoCo v2** | ✓ | ✓ | ✓ | 200 | 256 | **67.5** |
| *results of longer unsupervised training follow:* | | | | | | |
| SimCLR `[2]` | ✓ | ✓ | ✓ | 1000 | 4096 | 69.3 |
| **MoCo v2** | ✓ | ✓ | ✓ | 800 | 256 | **71.1** |

> 注：SimCLR 中的 `aug+` 包含模糊与更强的颜色失真；SimCLR 消融数值取自其论文 Fig. 9。

*Table 3：显存与时间开销对比（8 张 V100 16G GPU，PyTorch 实现；`end-to-end` 指 SimCLR）`[P.26]`*

| mechanism | batch | memory / GPU | time / 200-ep. |
| :--- | :---: | :---: | :---: |
| MoCo | 256 | **5.0G** | **53 hrs** |
| end-to-end | 256 | 7.4G | 65 hrs |
| end-to-end | 4096 | 93.0G$^\dagger$ | n/a |

> 注：$\dagger$ 表示基于作者估算的显存占用。

- **核心结论** `[P.26]`：
  - 非线性投影头与强数据增强对对比学习至关重要；
  - 将 mini-batch 大小与负样本数量解耦，使 MoCo-V2 能以远小于 SimCLR 的批量（256 vs. 8192）取得更优性能；
  - 同时显存占用与训练耗时大幅降低。

---

## 三、文本表征学习：独热、词袋与 TF-IDF (Text Representation: One-Hot, BOW & TF-IDF) `[P.27-34]`

### 3.1 什么是文本表征与本节大纲 (What is Text Representation & Outline) `[P.28-29]`

- 与图像不同，自然语言（文本数据）**天然不以数值格式出现** `[P.28]`，例如：
  > “Today is a good day”
- 要处理文本数据，首要任务是将其转换为**便于计算机处理的形式** `[P.28]`。

**文本表征部分大纲** `[P.29]`（当前章节为高亮项，其余三项将在后续页展开）：
1. **独热表征 (One-Hot Representation)**（当前）
2. 词向量表征 (Word2Vec Representation)
3. 基于 BERT 的表征 (BERT-Based Representation)
4. 面向下游任务微调 BERT (Fine-tuning BERT for Downstream Tasks)

### 3.2 独热表征 (One-Hot Representation) `[P.30]`

- 最简单的文本表征方法是用一个**独热向量 (one-hot vector)** 对词表 (vocabulary) 中的每个词进行编码。
- 例如，给定词典 $D = \{\text{I};\;\text{cat};\;\text{dog};\;\text{have};\;\text{a}\}$：

| 词表索引 | 单词 | 独热向量 |
| :---: | :---: | :---: |
| 1 | `I` | $[1, 0, 0, 0, 0]^T$ |
| 2 | `cat` | $[0, 1, 0, 0, 0]^T$ |
| 3 | `dog` | $[0, 0, 1, 0, 0]^T$ |
| 4 | `have` | $[0, 0, 0, 1, 0]^T$ |
| 5 | `a` | $[0, 0, 0, 0, 1]^T$ |

- 在此基础上，句子通过将其各词的独热向量**拼接 (concatenation)** 为矩阵来表示。例如，句子 **“I have a dog”** 可表示为右侧的 $5 \times 4$ 矩阵：

$$
\begin{bmatrix}
1 & 0 & 0 & 0 \\
0 & 0 & 0 & 0 \\
0 & 0 & 0 & 1 \\
0 & 1 & 0 & 0 \\
0 & 0 & 1 & 0
\end{bmatrix}
$$

- **缺点**：将句子表示为矩阵十分**笨重 (cumbersome)**，尤其是当句子很长时。

### 3.3 词袋模型 (Bag-of-Words, BOW) `[P.31]`

- **词袋模型 (Bag-of-Words, BOW)** 丢弃词序信息，仅记录文档中**每个词出现的次数**。

![词袋模型文本转化为词频向量示意](assets/Lecture15/p31_bow_diagram.png)
*图：词袋模型示意：原始影评文本被视作装满单词的袋子（忽略顺序），最终统计为词频表（如 `it: 6`, `I: 5`, `the: 4` 等）`[P.31]`*

> **原课件注**：`[P.31]` 正文首行写作 `Bag-of-Word (BOW)`，标题为标准的 `Bag-of-Words (BOW)`。

- **缺点 (Cons)**：每个词被赋予**同等的重要性**；然而**不同词所传递的信息量并不相同**。例如，`the`、`a` 等词的信息量远低于 `classroom`、`football` 等词。

### 3.4 TF-IDF 特征 (TFIDF) `[P.32-33]`

- **词频-逆文档频率 (Term Frequency–Inverse Document Frequency, TF-IDF)** 旨在刻画不同词语重要性不相等的特性 `[P.32]`。
- 具体地，它由两个统计量的乘积计算得出 `[P.32]`：

$$
tfidf(w, d, \mathcal{D}) = tf(w, d) \times idf(w, \mathcal{D})
$$

  其中 $w$ 表示词，$d$ 表示第 $d$ 篇文档，$\mathcal{D}$ 表示语料库（文档集合）。

- **词频 (Term Frequency)** $tf(w, d)$ 表示词 $w$ 在文档 $d$ 中出现的频率 `[P.32]`：

$$
tf(w, d) = \frac{\text{文档 } d \text{ 中词 } w \text{ 的出现次数}}{\text{文档 } d \text{ 中的总词数}}
$$

- **逆文档频率 (Inverse Document Frequency)** $idf(w, \mathcal{D})$ 表示语料库 $\mathcal{D}$ 中包含词 $w$ 的文档占比之倒数的对数 `[P.32]`：

$$
idf(w, \mathcal{D}) = \log \frac{\text{语料库 } \mathcal{D} \text{ 中的文档总数}}{\text{语料库 } \mathcal{D} \text{ 中包含词 } w \text{ 的文档数}}
$$

- $idf(w, \mathcal{D})$ 度量了词 $w$ 所包含的信息量：**$idf(w, \mathcal{D})$ 越大，说明词 $w$ 越具信息量** `[P.33]`。
- 因此，TF-IDF 特征 $tfidf(w, d, \mathcal{D}) = tf(w, d) \times idf(w, \mathcal{D})$ 同时考虑了词的**文档内频率**及其在**语料库中的信息量** `[P.33]`。

**示例：文档-词项 TF-IDF 特征矩阵**（表头记为 $\mathrm{tfidf}(t, d, D) = \mathrm{tf}(t, d) \cdot \mathrm{idf}(t, D)$，每一行代表一篇文档的 TF-IDF 特征向量）`[P.33]`：

| 文档 | blue | bright | can | see | shining | sky | sun | today |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Document 1 (`1`) | **0.301** | 0 | 0 | 0 | 0 | 0.151 | 0 | 0 |
| Document 2 (`2`) | 0 | 0.0417 | 0 | 0 | 0 | 0 | 0.0417 | **0.201** |
| Document 3 (`3`) | 0 | 0.0417 | 0 | 0 | 0 | **0.100** | 0.0417 | 0 |
| Document 4 (`4`) | 0 | 0.0209 | **0.100** | **0.100** | **0.100** | 0 | 0.0417 | 0 |

> **原课件注**：`[P.32]` 使用 $w$（词）和 $\mathcal{D}$（语料库），而 `[P.33]` 表格上方公式切换为 $t$（词项）和 $D$，二者含义相同；此外 `[P.32]` 未指明 $\log$ 的底数，经对 `[P.33]` 数值验算（如 4 篇文档中仅在 Document 1 出现的 `blue` 得分为 $\frac{1}{2}\log_{10}(4/1) \approx 0.301$，在 2 篇文档中出现的 `sky` 得分为 $\frac{1}{2}\log_{10}(4/2) \approx 0.151$），确认该表采用以 10 为底的对数 $\log_{10}$。

### 3.5 局限性总结 (Limitations) `[P.34]`

- **独热词表征 (One-hot word representations)** 的局限：
  - 无法反映词语之间的**语义相似性**，例如 `football` 和 `soccer`；
  - 表示整篇文档时过于**笨重 (cumbersome)**；
  - 维度极**高**，可达 20000；
  - 向量极度**稀疏 (sparse)**。
- **BOW 与 TF-IDF 文档表征** 的局限：
  - 无法反映词语之间的**语义相似性**；
  - 不包含任何**词序信息 (word-order information)**；
  - 维度依然很**高**；
  - 向量依然很**稀疏**。（不过这两点相比独热矩阵表征已经好了很多。）

> **原课件注**：`[P.34]` 原文右下角将 `representations` 拼写为 `representatons`。

---

## 四、Word2Vec 表征 (Word2Vec Representation) `[P.35]`

### 4.1 Word2Vec 词嵌入 (Word2Vec Word Embedding) `[P.36]`

- **目标**：用实值向量来表示词，使其具备以下两个特征：
  1. **稠密（dense）**（低维向量，区别于高维稀疏的独热编码）；
  2. 能够反映词与词之间的**语义相似度（semantic similarities）**。

![Word2Vec 词向量语义空间示意图](assets/Lecture15/p36_word_embedding_space.png)
*图：Word2Vec 词向量语义空间示意图（相近语义与类比关系如 Chicken→Beef、lunch→dinner、having→eats、Prime Minister→President、Jakarta→Sydney 在向量空间中呈现几何规律） `[P.36]`*

- 在获得词嵌入（word embedding）后，可以进一步在其基础上构造**句子嵌入（sentence embedding）**。

### 4.2 如何学习 Word2Vec 词嵌入 (How to Learn Word2Vec Embedding?) `[P.37]`

- **观察**：词之间的语义相似度隐含在海量既有句子之中。
- **举例**：若两个词经常在相似的上下文中出现，它们往往具有相近的语义：
  - A cup of **tea**
  - A cup of **coffee**
  - **Tea** or **coffee**?
  - **Coffee** and **tea** have caffeine
  - Let's go for a **coffee**
  - Let's get a **tea**
  - **Coffee** vs **Tea**: Which is Best?
  - I avoid adding sugar to my **tea**
  - I drink **coffee** with two spoons of sugar

![咖啡与茶语境共现漫画示意图](assets/Lecture15/p37_coffee_tea_comic.png)
*图：咖啡与茶在相似语境中共现的趣味示意 `[P.37]`*

- 因此，可以从现实世界中存在的**海量句子（语料库）**中学习到**保持语义（semantics-preserving）**的词嵌入。

### 4.3 Skip-gram 模型 (Skip-gram) `[P.38]`

学习 Word2Vec 词嵌入有两种基本方法：

1. **Skip-grams**（跳字模型）
2. **连续词袋模型（Continuous Bag-of-Words, CBOW）**

- **Skip-gram**：利用**中心词（center word）**去预测其**上下文词（context）**。

![Skip-gram 网络结构示意图](assets/Lecture15/p38_skipgram_arch.png)
*图：Skip-gram 网络结构示意图（以中心词 `tea` 即 $w(t)$ 预测上下文词 `coffee`、`and`、`have`、`caffeine`） `[P.38]`*

> **原课件注**：原图 `[P.38]` 中箭头方向为从左向右（由中心词 $w(t)$ 经隐藏层预测四个上下文词 $w(t-2), w(t-1), w(t+1), w(t+2)$），符合 Skip-gram 定义；但图上方文字标签误保留了 CBOW 图（见 `[P.42]`）的排版，将左侧误标为 `OUTPUT`、右侧误标为 `INPUT`，且隐藏层仍保留 `SUM` 字样。正确理解应为：左侧中心词 `tea` 为 **INPUT**，右侧上下文词为 **OUTPUT**。

#### 目标函数与滑动窗口 `[P.39]`

- 为词表中的每个词初始化一个随机向量 $u \in \mathbb{R}^m$。
- 使用第 $t$ 个词 $w_t$ 去预测其左侧和右侧窗口内的上下文词，优化目标函数为：

$$
J(\theta) = -\frac{1}{T} \sum_{t=1}^{T} \sum_{\substack{-m \le j \le m \\ j \neq 0}} \log P(w_{t+j} \mid w_t; \theta)
$$

> **原课件注**：原页 `[P.39]` 同一符号 $m$ 同时用于表示词嵌入向量维度 $u \in \mathbb{R}^m$ 与上下文窗口半径 $-m \le j \le m$，阅读时需按上下文区分（两者在一般实现中可取不同值，如下图中窗口半径为 $2$）。

![Skip-gram 滑动窗口采样训练样本 pairs 示意图](assets/Lecture15/p39_skipgram_window.png)
*图：在句子 `The quick brown fox jumps over the lazy dog.` 上以窗口半径为 2 滑动构建（中心词，上下文词）训练样本对 `[P.39]`*

#### 预测概率与余弦相似度 `[P.40]`

- 条件预测概率 $P(w_{t+j} \mid w_t; \theta)$ 采用 Softmax 形式建模：

$$
P(w_{t+j} \mid w_t; \theta) = \frac{\exp\!\left(u_{w_t}^T u_{w_{t+j}}\right)}{\sum_{w \in \mathcal{V}} \exp\!\left(u_{w_t}^T u_w\right)}
$$

  - 其中 $\mathcal{V}$ 表示词表（vocabulary）中所有词的集合；
  - $u_w$ 表示待优化的词 $w$ 的嵌入向量（参数集合为 $\theta$）。

> **原课件注**：原课件此处采用每个词共享单个嵌入向量 $u_w$ 的简化记法；经典 Skip-gram 实现中通常为每个词分别维护中心词向量与上下文词向量两套参数。

- 在大规模语料上完成训练后，词之间的语义相似度会反映在它们词嵌入之间的**余弦相似度（cosine similarity）**上：

$$
\mathrm{sim}(A, B) = \cos(\theta) = \frac{A \cdot B}{\|A\|\|B\|}
$$

![余弦相似度向量夹角示意图](assets/Lecture15/p40_cosine_similarity.png)
*图：语义相近词（`Coffee` 与 `Tea`）向量夹角 $\theta$ 较小、余弦相似度高；语义无关词（`Ball` 与 `Crocodile`）夹角 $\theta$ 较大、余弦相似度低 `[P.40]`*

#### 余弦相似度热力图示例 `[P.41]`

- 在大规模语料上训练所得词嵌入的余弦相似度可视化示例：

![词嵌入余弦相似度矩阵热力图](assets/Lecture15/p41_cosine_heatmap.png)
*图：19 个单词（饮品、动物、王室、交通工具、运动等类别）词嵌入之间的余弦相似度热力图 `[P.41]`*

> **观察**：同类别词之间余弦相似度显著偏高（呈深红色），例如 `tea`–`coffee`（$0.7$）、`coffee`–`espresso`（$0.8$）、`cat`–`dog`（$0.8$）、`king`–`queen`（$0.7$）、`bicycle`–`cycling`（$0.7$）、`taxi`–`bus`（$0.7$）、`yoga`–`pilates`（$0.7$），而跨类别词（如 `cappuccino` 与 `dog`、`running`）相似度接近 $0$ 甚至略为负值。

### 4.4 连续词袋模型 (Continuous Bag-of-Words, CBOW) `[P.42]`

- 与 Skip-gram 相反，**CBOW** 利用**左右上下文词**来预测**中心词**。

![CBOW 网络结构示意图](assets/Lecture15/p42_cbow_arch.png)
*图：CBOW 网络结构示意图（以 `coffee`、`and`、`have`、`caffeine` 为输入，经隐藏层求和后预测中心词 `tea`） `[P.42]`*

### 4.5 句子嵌入 (Sentence Embedding) `[P.43]`

基于词嵌入（word embeddings），可以通过多种方式构造句子嵌入：

#### 1) 平均法 (Average) `[P.43]`

- 将句子中所有词的词嵌入按维度逐元素取平均，得到固定长度的句子向量（如图中 `coffee or tea ?` 的四个词向量平均后得到 `[0.42, 0.51, 0.45, 0.64, ..., 0.54, 0.17, 0.4, 0.68]`）。

![平均法构造句子嵌入示意图](assets/Lecture15/p43_sentence_emb_avg.png)
*图：通过词嵌入逐维平均得到句子嵌入（原课件正文将 embeddings 拼写为 `emebddings`） `[P.43]`*

#### 2) 拼接法 (Concatenation) `[P.44]`

- 将句子中各词元（token）的词嵌入直接堆叠/拼接成矩阵（尺寸为 `#Tokens × Dimension of word embeddings`），保留词序信息但长度随句长变化。

![拼接法构造句子嵌入示意图](assets/Lecture15/p44_sentence_emb_concat.png)
*图：将各词元词嵌入拼接为二维矩阵 `[P.44]`*

- 下图展示了两篇措辞不同但语义高度相近的文档（`document 1`: *Obama speaks to the media in Illinois* 与 `document 2`: *The President greets the press in Chicago*）在 Word2Vec 嵌入空间中的对应词迁移关系：

![两篇语义相近文档的 Word2Vec 词嵌入对齐示意图](assets/Lecture15/p44_doc_word2vec_space.png)
*图：两篇语义相近文档中对应词汇（`Obama`↔`President`、`speaks`↔`greets`、`media`↔`press`、`Illinois`↔`Chicago`）在 Word2Vec 空间中的临近关系 `[P.44]`*

#### 3) 使用卷积神经网络提取句子嵌入 (Text CNN) `[P.45]`

- 利用多种尺寸的卷积核在词嵌入矩阵上滑动提取局部 $n$-gram 特征，再经最大池化（Max pooling）与带 Softmax 的全连接层得到句子表示并完成分类；
- **CNN 的参数通过下游任务（downstream task）进行优化**。

![Text CNN 提取句子嵌入架构图](assets/Lecture15/p45_text_cnn.png)
*图：Text CNN 结构（Embedding layer → Convolution layer → Max pooling → Fully-connected layer with softmax） `[P.45]`*

#### 4) 使用循环神经网络提取句子嵌入 (RNN / LSTM) `[P.46]`

- 将句中词的词嵌入按顺序输入 LSTM 等循环神经网络（RNN），取最后时刻的隐藏状态作为整个句子的特征向量（如情感向量 sentiment vector）；
- **RNN 的参数同样通过下游任务进行优化**。

![RNN/LSTM 提取句子嵌入架构图](assets/Lecture15/p46_rnn_lstm.png)
*图：利用 LSTM 依次处理词嵌入（$d=4$）并提取句子级情感特征向量 `[P.46]`*

### 4.6 上下文化词嵌入 (Contextualized Word Embedding) `[P.47]`

- **Word2Vec 词嵌入的局限性**：
  - Word2Vec 为每个词分配**固定的静态词嵌入（a fixed embedding）**；
  - 然而，同一个词在不同语境下往往具有截然不同的含义，例如：
    1. open a **bank** account（开立银行账户）
    2. on the river **bank**（在河岸上）
- **核心思想**：一个词的嵌入向量应当**随其所处的上下文（vary w.r.t. the context）而变化**。

![cold 一词的静态词嵌入与上下文化词嵌入对比散点图](assets/Lecture15/p47_contextual_cold.png)
*图：`cold` 的三种语境（温度 temperature、感冒症状 symptom、冷漠 unfriendly）对应不同的上下文化词嵌入簇，而静态 Word2Vec 嵌入只能用单个橙色三角点表示 `[P.47]`*

#### ELMo `[P.48]`

ELMo（Embeddings from Language Models）通过双向语言模型生成上下文化词嵌入，具体步骤为：

1. 首先，在大规模语料库上训练一个**双向 RNN（LSTM）**（包含从左到右与从右到左两个方向）；
2. 接着，将目标句子输入预训练好的双向 RNN；

![ELMo 双向 LSTM 预训练示意图](assets/Lecture15/p48_elmo_bilstm.png)
*图：ELMo 的从左到右（Left-to-right）与从右到左（Right-to-left）语言模型预训练结构 `[P.48]`*

3. 最终的词嵌入由预训练 RNN 在该位置处两个方向的**隐藏状态拼接（concatenation of hidden states）**得到。

![ELMo 双向隐藏状态拼接示意图](assets/Lecture15/p48_elmo_concat.png)
*图：将前向（绿色）与后向（蓝色）LSTM 隐藏状态拼接作为 `open a bank` 各词的最终词嵌入 `[P.48]`*

---

## 五、基于 BERT 的表征 (BERT-Based Representation) `[P.49]`

### 5.1 ELMo 的不足与 BERT 架构 (Issues of ELMo & BERT Architecture) `[P.50]`

- **ELMo 词嵌入存在的两个主要问题**：
  1. RNN 难以捕捉文档中词之间的**长程依赖（long-term dependencies）**；
  2. RNN 只能顺序执行，难以充分利用 GPU 的**并行计算资源（parallel computation resources）**。
- **BERT 的解决方案**：**BERT（Bidirectional Encoder Representations from Transformers）** 不再使用从左到右或从右到左的顺序循环结构，而是采用基于 **Transformer 的"全连接"双向编码器结构**（输出表征 $\boldsymbol{O}_i \in \mathbb{R}^H$）。

![BERT 基于 Transformer 编码器的双向结构示意图](assets/Lecture15/p50_bert_arch.png)
*图：BERT 采用多层 Transformer encoder 实现所有输入词元（$\boldsymbol{w}_1, \dots, \boldsymbol{w}_5$）之间的双向交互，输出上下文化向量 $\boldsymbol{O}_i \in \mathbb{R}^H$ `[P.50]`*

### 5.2 Transformer 自注意力模块 (Transformer Self-Attention) `[P.51]`

- 与多层感知机（MLP）中的全连接不同，这里的"全连接"结构建立在名为 **Transformer**（核心为多头自注意力机制 Multi-Head Attention）的模块之上：
  - 将输入分别线性映射为查询（Query, $Q$）、键（Keys, $K$）和值（Values, $V$），经 $h$ 个头的缩放点积注意力（Scaled Dot-Product Attention）计算权重 $\alpha_1, \dots, \alpha_5$ 后对 Value 加权求和，再拼接并经线性层输出特征。

![Multi-Head Attention 与 Query-Key-Value 注意力计算示意图](assets/Lecture15/p51_transformer_attention.png)
*图：多头注意力结构（左）以及以句子 `I am eating an apple` 为例的 Query–Keys–Values 加权求和示意（右） `[P.51]`*

- **示例**：观察代词 `it` 在不同语境下所关注的相关词（注意力权重）的变化（已顺时针旋转 90° 以便横向阅读）：

![句子因为太累时 it 的注意力权重可视化](assets/Lecture15/p51_attention_it_tired.png)
*图：`... because it was too tired .` 中 `it` 主要关注 `animal` `[P.51]`*

![句子因为太宽时 it 的注意力权重可视化](assets/Lecture15/p51_attention_it_wide.png)
*图：`... because it was too wide .` 中 `it` 主要关注 `street` `[P.51]`*

### 5.3 预训练任务 (Pre-Training Tasks) `[P.52]`

BERT 模型在极大规模的语料库上进行预训练，包含两个自监督预训练任务：

#### 预训练任务 1：掩码语言模型 (Masked Language Model, MLM) `[P.52]`

- 对每条输入序列，随机选取 **15%** 的词元（tokens）：
  - 将其中 **80%** 替换为特殊词元 `[MASK]`：`went to the store` → `went to the [MASK]`；
  - 将其中 **10%** 替换为随机词：`went to the store` → `went to the running`；
  - 其余 **10%** 保持不变：`went to the store` → `went to the store`。

#### MLM 目标与预训练任务 2：下一句预测 (Next Sentence Prediction, NSP) `[P.53]`

- **MLM 训练目标**：训练 BERT 模型在**被掩码词元的位置预测真实的原词元**：
  - 示例：`the man went to [MASK] to buy a [MASK] of milk` → 分别预测 `store`、`gallon`。
- **预训练任务 2：下一句预测（Next Sentence Prediction, NSP）**：预测句子 B 是否是句子 A 的真实下一句。
  - 输入格式：`[CLS]` `the man went to [MASK] store`（Sentence A）`[SEP]` `he bought a gallon [MASK] milk`（Sentence B）`[SEP]`。
  - 构造训练样本时，有 **50%** 的概率令句子 B 为句子 A 的真实下一句（另外 50% 从语料中随机采样）。

#### 联合预训练框架 `[P.54]`

- 将 MLM 与 NSP 两个预训练任务联合起来训练 BERT：输入未标注的（经掩码处理的）句子对 A 与 B，`[CLS]` 对应的输出 `C` 经分类器完成 NSP 二分类（0 或 1），被掩码位置对应的输出则预测被掩码的词。

![BERT 联合预训练任务 MLM 与 NSP 框架图](assets/Lecture15/p54_bert_pretraining.png)
*图：BERT 联合预训练框架（同时优化 NSP 二分类损失与 MLM 掩码词预测损失） `[P.54]`*

### 5.4 BERT 模型输入表示 (Input to the BERT Model) `[P.55]`

- 将以下三种嵌入逐元素**相加（summing）**，作为输入 BERT 模型的最终词元嵌入：
  1. **词元嵌入（Token Embeddings）**：如 $E_{\text{[CLS]}}, E_{\text{my}}, \dots, E_{\text{play}}, E_{\text{\#\#ing}}, E_{\text{[SEP]}}$（WordPiece 子词分词）；
  2. **片段嵌入（Segment Embeddings）**：区分句子 A（$E_A$）与句子 B（$E_B$）；
  3. **位置嵌入（Position Embeddings）**：编码每个词元在序列中的位置（$E_0, E_1, \dots, E_{10}$）。

![BERT 三种输入嵌入相加示意图](assets/Lecture15/p55_bert_input_emb.png)
*图：BERT 输入表示由 Token Embeddings、Segment Embeddings 与 Position Embeddings 逐元素相加构成 `[P.55]`*

### 5.5 位置嵌入 (Position Embedding) `[P.56]`

- 课件以正弦位置编码（Sinusoidal Positional Encoding）说明如何用连续周期函数刻画词元位置：

$$
PE(pos, i) = \sin\!\left(\frac{pos}{10000^{\frac{2i}{d}}}\right)
$$

> **原课件注**：原页 `[P.56]` 仅给出了正弦项并写作 $PE(pos, i)$。在经典 Transformer（Vaswani et al., 2017）正弦位置编码公式中，偶数维与奇数维分别采用正弦与余弦交替编码：
> $PE(pos, 2i) = \sin\!\left(\frac{pos}{10000^{2i/d}}\right)$，$PE(pos, 2i+1) = \cos\!\left(\frac{pos}{10000^{2i/d}}\right)$（下方热力图右侧高维处的深蓝/白色交替条纹实际上正是 $\cos$ 与 $\sin$ 交替的结果）；此外，BERT 原论文实际采用的是**可学习（learned）的位置嵌入**。

![正弦位置编码不同维度波形曲线图](assets/Lecture15/p56_pos_emb_curves.png)
*图：不同维度索引（$i=0, 2, 4$）的位置编码波形随词在句子中位置的变化（维度越低频率越高，维度越高频率越低） `[P.56]`*

![位置编码热力图](assets/Lecture15/p56_pos_emb_heatmap.png)
*图：位置（纵轴 Position：0–50）与编码维度（横轴 Depth：0–127，箭头方向表示维度索引 $i$ 增大）对应的正弦/余弦位置编码热力图 `[P.56]`*

### 5.6 训练细节 (Training Details) `[P.57]`

- **训练语料库**：Wikipedia（2.5B 词）+ BooksCorpus（0.8B 词）
- **训练序列长度**：512 个 WordPiece 词元
- **批大小（Batch size）**：128K tokens
- **训练步数**：1M 步

### 5.7 BERT 模型规模对比 (Size of BERT Models) `[P.58]`

- **BERT-base**：12 层，隐藏层维度 768，12 个注意力头，**110M** 参数
- **BERT-large**：24 层，隐藏层维度 1024，16 个注意力头，**340M** 参数

![Transformer 编码器堆叠模块结构图](assets/Lecture15/p58_transformer_block.png)
*图：BERT 堆叠的 Transformer 编码器基本块（原课件中该图底部 `Inputs` 字样略被下方表格上边缘遮挡） `[P.58]`*

下表对比了 BERT 与若干代表性 Transformer/预训练语言模型的规模与训练配置（原课件用红框重点标注了 BERT-Base、BERT-Large、XLNet-Large 与 RoBERTa 四行）：

| Model | Layers | Width | Heads | Params | Data | Training |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Transformer-Base | 12 | 512 | 8 | 65M | | 8x P100 (12 hours) |
| Transformer-Large | 12 | 1024 | 16 | 213M | | 8x P100 (3.5 days) |
| **BERT-Base** | **12** | **768** | **12** | **110M** | **13 GB** | |
| **BERT-Large** | **24** | **1024** | **16** | **340M** | **13 GB** | |
| **XLNet-Large** | **24** | **1024** | **16** | **~340M** | **126 GB** | **512x TPU-v3 (2.5 days)** |
| **RoBERTa** | **24** | **1024** | **16** | **355M** | **160 GB** | **1024x V100 GPU (1 day)** |
| GPT-2 | 48 | 1600 | ? | 1.5B | 40 GB | |
| Megatron-LM | 72 | 3072 | 32 | 8.3B | 174 GB | 512x V100 GPU (9 days) |
| Turing-NLG | 78 | 4256 | 28 | 17B | ? | 256x V100 GPU |
| GPT-3 | 96 | 12,288 | 96 | 175B | 694GB | ? |
| Gopher | 80 | 16,384 | 128 | 280B | 10.55 TB | 4096x TPUv3 (38 days) |

### 5.8 使用预训练 BERT 提取词与句子嵌入 `[P.59]`

- 为了获取词与句子的嵌入表示，只需将目标句子输入预训练好的 BERT 模型；
- BERT 的输出即为对应词和句子的**上下文化嵌入（contextualized embeddings）**（如 `C` 对应句子级 `[CLS]` 表示，$T_1, \dots, T_N, T'_1, \dots, T'_M$ 对应各个词元的表示）。

![通过预训练 BERT 提取词与句子嵌入示意图](assets/Lecture15/p59_bert_extract_emb.png)
*图：将句子输入预训练 BERT 模型以提取 `[CLS]` 句子表示 `C` 与各词元上下文化表示 `[P.59]`*

---

## 六、针对下游任务微调 BERT (Fine-tuning BERT for Downstream Tasks) `[P.60]`

### 6.1 下游任务：句子级任务与 GLUE 基准 (Sentence-Level Tasks: GLUE) `[P.61]`

**GLUE（General Language Understanding Evaluation）**：通用语言理解评估基准，包含 **6 个句子对任务**与 **2 个单句任务**。以下为典型句子级任务示例：

- **MNLI**（自然语言推理，句子对）：
  - Premise: *A soccer game with multiple males playing*
  - Hypothesis: *Some men are playing a sport*
  - 标签集合：`entailment`, `contradiction`, `neutral`
- **QQP**（问题语义重复判定，句子对）：
  - Q1: *Where can I learn to invest in stocks?*
  - Q2: *How can I learn more about stocks?*
  - 标签集合：`duplicate`, `not duplicate`
- **SST2**（情感分析，单句；`[P.65]` 写作 `SST-2`）：
  - 文本：*Rich veins of funny stuff in this movie*
  - 标签集合：`positive`, `negative`

### 6.2 下游任务：词元级任务 (Token-Level Tasks) `[P.62]`

- **抽取式问答（Question answering, SQuAD）**：根据给定问题从段落中找出连续答案跨度（示例为训练样本 29,883）：
  > **Question**: The New York Giants and the New York Jets play at which stadium in NYC ?
  > **Context**: The city is represented in the National Football League by the New York Giants and the New York Jets , although both teams play their home games at **MetLife Stadium** in nearby East Rutherford , New Jersey , which hosted Super Bowl XLVIII in 2014 .
- **命名实体识别（Named entity recognition, NER）**：为句子中的每个词元预测实体类别标签（BIO 标注）：

| 词元 (Token) | John | Smith | lives | in | New | York |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **实体标签** | `B-PER` | `I-PER` | `O` | `O` | `B-LOC` | `I-LOC` |

### 6.3 微调 BERT：句子对分类任务 `[P.63]`

- 对于句子对任务，使用 `[SEP]` 分隔两个片段，并搭配片段嵌入（segment embeddings）区分句子 1 与句子 2；
- 在 `[CLS]` 的输出表示 `C` 上添加一个**线性分类器**即可输出类别标签，并在下游任务上端到端微调 BERT 参数（结构同 `[P.59]` 所示）。

![句子对分类任务微调 BERT 示意图](assets/Lecture15/p59_bert_extract_emb.png)
*图：句子对任务微调 BERT（使用 `[SEP]` 分隔两句并在 `[CLS]` 输出 `C` 上接线性分类器预测 Class Label，与 `[P.59]` 同图） `[P.63]`*

### 6.4 微调 BERT：词元级预测任务 `[P.64]`

- 对于词元级预测任务，在各词元对应的顶层隐藏表示上添加**线性分类器**：
  - **问答任务（SQuAD，左）**：将 `Question` 与 `Paragraph` 用 `[SEP]` 拼接输入，在段落词元表示上预测答案的**起始/结束位置（Start/End Span）**；
  - **命名实体识别（NER，右）**：将单句（`Single Sentence`）输入 BERT，在每个词元输出表示上接分类器预测 `O`、`B-PER` 等标签。

![SQuAD 问答任务微调 BERT 结构图](assets/Lecture15/p64_bert_finetune_qa.png)
*图：SQuAD 问答任务微调结构（在段落词元顶层表示上预测 Start/End Span） `[P.64]`*

![NER 命名实体识别任务微调 BERT 结构图](assets/Lecture15/p64_bert_finetune_ner.png)
*图：命名实体识别微调结构（在单句每个词元顶层表示上预测实体标签） `[P.64]`*

### 6.5 实验结果：GLUE 基准 (Experimental Results: GLUE) `[P.65]`

下表展示了各模型在 GLUE 八个任务上的测试结果（括号/第二行为训练集样本规模；原课件用红框标注了 Pre-OpenAI SOTA、OpenAI GPT 与 $\text{BERT}_{\text{BASE}}$ 三行对比）：

| System | MNLI-(m/mm) (392k) | QQP (363k) | QNLI (108k) | SST-2 (67k) | CoLA (8.5k) | STS-B (5.7k) | MRPC (3.5k) | RTE (2.5k) | **Average** (-) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Pre-OpenAI SOTA | 80.6/80.1 | 66.1 | 82.3 | 93.2 | 35.0 | 81.0 | 86.0 | 61.7 | 74.0 |
| BiLSTM+ELMo+Attn | 76.4/76.1 | 64.8 | 79.8 | 90.4 | 36.0 | 73.3 | 84.9 | 56.8 | 71.0 |
| OpenAI GPT | 82.1/81.4 | 70.3 | 87.4 | 91.3 | 45.4 | 80.0 | 82.3 | 56.0 | 75.1 |
| $\text{BERT}_{\text{BASE}}$ | 84.6/83.4 | 71.2 | 90.5 | 93.5 | 52.1 | 85.8 | 88.9 | 66.4 | 79.6 |
| $\text{BERT}_{\text{LARGE}}$ | **86.7/85.9** | **72.1** | **92.7** | **94.9** | **60.5** | **86.5** | **89.3** | **70.1** | **82.1** |

### 6.6 消融实验 (Ablation Study) `[P.66]`

不同超参数规模（`#L`：层数 `# layers`，`#H`：隐藏层维度 `hidden size`，`#A`：注意力头数 `# of heads`）对语言模型困惑度 `LM (ppl)` 与验证集准确率（Dev Set Accuracy）的影响：

| `#L` (层数) | `#H` (隐藏层维度) | `#A` (注意力头数) | LM (ppl) | MNLI-m | MRPC | SST-2 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 3 | 768 | 12 | 5.84 | 77.9 | 79.8 | 88.4 |
| 6 | 768 | 3 | 5.24 | 80.6 | 82.2 | 90.7 |
| 6 | 768 | 12 | 4.68 | 81.9 | 84.8 | 91.3 |
| 12 | 768 | 12 | 3.99 | 84.4 | 86.7 | 92.9 |
| 12 | 1024 | 16 | 3.54 | 85.7 | 86.9 | 93.3 |
| 24 | 1024 | 16 | 3.23 | 86.6 | 87.8 | 93.7 |

> **核心结论**：**更大的模型规模始终带来更好的性能表现**（Larger model always leads to better performance）。

### 6.7 BERT 变体 (BERT Variants) `[P.67]`

- **RoBERTa (Liu et al. 2019)**：
  - 使用 **10 倍**训练数据与更长训练时间，并**去掉了 NSP 预训练任务**（原课件写作 `no the NSP pretraining task`）；
  - 取得优于原始 BERT 的性能。
- **ALBERT (Lan et al. 2019)**：
  - 通过**跨层共享模型参数（sharing model parameters across layers）**来扩大有效模型规模；
  - 占用更少存储空间、性能更强，但运行速度更慢。

#### 多语言、领域与轻量化扩展 `[P.68]`

- **多语言 BERT（Multilingual BERT）**：
  - 在来自维基百科（Wikipedia）的 **104 种语言**上训练单个模型，共享 **110k** 大小的 WordPiece 词表。
- **面向不同垂直领域的 BERT**：
  - `SciBERT`、`BioBERT`、`FinBERT`、`ClinicalBERT` 等。
- **轻量化、更易部署的 BERT**：
  - `DistilBERT`、`TinyBERT`（注：原课件拼写为 `DistillBERT`）。
