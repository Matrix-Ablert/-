# Lecture 18：多模态学习与理解 (Multi-Modal Learning & Understanding)

> **课程信息**：中山大学《机器学习》（Machine Learning）｜授课教师：苏勤亮（Qinliang Su，计算机学院）｜原课件：[`Lecture18-Multi-Modal Learning & Understanding.pdf`](../课件/苏勤亮PPT/Lecture18-Multi-Modal%20Learning%20&%20Understanding.pdf)｜日期：`2024/12/31`（原页脚 `12/31/24`）｜总页数：`53` 页

## 课程大纲 (Outline) `[P.1-2]`

1. **视觉 Transformer (Vision Transformer, ViT)**（含 **掩码自编码器 (Masked Autoencoder, MAE)** 自监督预训练）
2. **CLIP**（对比语言-图像预训练，Contrastive Language-Image Pre-training）
3. **BLIP**（自举语言-图像预训练，Bootstrapping Language-Image Pre-training）
4. **BLIP-2**（基于冻结图像编码器与大语言模型的自举语言-图像预训练）

---

## 一、视觉 Transformer (Vision Transformer, ViT) `[P.3]`

> **参考文献**：Alexey Dosovitskiy et al., *An Image is Worth 16 × 16 Words: Transformers for Image Recognition at Scale*, ICLR 2021.
>
> **原课件注**：第 3 页底部文献标题写作 `Transformers for Image Reconstruction at Scale`，实际发表标题应为 `Transformers for Image Recognition at Scale`（用于大规模图像**识别**而非重建）。

### 1.1 图像分块与线性投影 `[P.3]`

- **核心思想**：借鉴 BERT 等编码器架构进行**图像表征学习 (Image Representation Learning)**。
- 通过将一张图像切分为包含 $N$ 个 **图像块 (Patch)** 的序列，构造类似 NLP 中“词”（word）的概念。

![图像切分为 3×3 图像块并展平为序列](assets/Lecture18/p03_vit_patch_split.png)
*图：将输入图像切分为图像块并按顺序展平为 patch 序列（以 $3 \times 3$ 共 9 个块为例） `[P.3]`*

- **展平图像块的线性投影**：对第 $i$ 个展平后的图像块 $\boldsymbol{x}_p^i \in \mathbb{R}^{16^2 \cdot 3}$（$i = 1, 2, \dots, N$，此处默认图像块大小为 $16 \times 16$、RGB 3 通道），通过线性嵌入矩阵 $\boldsymbol{E} \in \mathbb{R}^{16^2 \cdot 3 \times D}$ 映射为 $D$ 维向量：

$$
\boldsymbol{z}_0^i = \boldsymbol{x}_p^i \boldsymbol{E}
$$

其中 $\boldsymbol{E} \in \mathbb{R}^{16^2 \cdot 3 \times D}$ 为可学习的线性嵌入矩阵（Linear Embedding Matrix）。

> **原课件注**：原页将 $i = 1, 2, \dots, N$ 写作 $i = 1, 2, \cdots N$（省略了最后一个逗号），且“word”的引号写作 `` `word' ``。

### 1.2 分类标记、位置编码与 ViT 架构 `[P.4]`

- 引入一个可学习的 `[class]` 标记（token），记为 $\boldsymbol{z}_0^0$，类似于 BERT 中的 `[CLS]` 标记，用于聚合全局图像表征并送入分类头。
- 为位置 $0, 1, 2, \dots, N$ 引入可学习的 **一维位置编码 (1D Position Embedding)**，记为 $\boldsymbol{E}_{pos} \in \mathbb{R}^{(N+1) \times D}$。

![Vision Transformer 整体架构与 Transformer Encoder 内部结构](assets/Lecture18/p04_vit_architecture.png)
*图：ViT 整体架构（左，红框标出可学习 `[Class]` token）及 $L$ 层 Transformer Encoder 内部结构（右，Pre-Norm + 残差连接） `[P.4]`*

### 1.3 前向更新规则 `[P.5]`

ViT 的输入构造与第 $\ell$ 层（$\ell = 1, \dots, L$）编码器的更新规则如下：

$$
\begin{aligned}
\boldsymbol{z}_0 &= [\boldsymbol{x}_{class};\, \boldsymbol{x}_p^1 \boldsymbol{E};\, \boldsymbol{x}_p^2 \boldsymbol{E};\, \cdots;\, \boldsymbol{x}_p^N \boldsymbol{E}] + \boldsymbol{E}_{pos} \\
\boldsymbol{z}'_\ell &= MSA(LN(\boldsymbol{z}_{\ell-1})) + \boldsymbol{z}_{\ell-1} \\
\boldsymbol{z}_\ell &= MLP(LN(\boldsymbol{z}'_\ell)) + \boldsymbol{z}'_\ell
\end{aligned}
$$

其中：
- $MSA(\cdot)$ 表示 **多头自注意力 (Multi-Head Self-Attention)**；
- $LN(\cdot)$ 表示 **层归一化 (Layer Normalization)**（采用 Pre-Norm 结构，位于 $MSA$ 与 $MLP$ 之前）；
- $MLP(\cdot)$ 表示多层感知机前馈网络；
- 输出端将 $\boldsymbol{z}_L^0$（即 `[class]` token 的最终表示）送入 MLP Head 完成分类任务。

### 1.4 ViT 模型变体规格 `[P.6]`

| 模型 (Model) | 层数 (Layers) | 隐藏层维度 $D$ (Hidden size $D$) | MLP 维度 (MLP size) | 注意力头数 (Heads) | 参数量 (Params) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| ViT-Base | 12 | 768 | 3072 | 12 | 86M |
| ViT-Large | 24 | 1024 | 4096 | 16 | 307M |
| ViT-Huge | 32 | 1280 | 5120 | 16 | 632M |

### 1.5 预训练与微调流程及规模效应 `[P.7-9]`

**典型训练与迁移范式 `[P.7]`**：
- 通常先在**大规模数据集**（如 JFT-300M）上进行**预训练 (Pre-training)**；
- 再在规模较小的**下游任务数据集**（如 ImageNet-1K）上进行**微调 (Fine-tuning)**。

**实验现象一：预训练数据集规模对微调性能的影响 `[P.8]`**

![不同预训练数据集规模下的 ImageNet Top-1 准确率对比](assets/Lecture18/p08_vit_pretrain_finetune.png)
*图：对比 ResNet 基线（BiT，灰色阴影范围）与多种 ViT 变体（ViT-B/32、ViT-B/16、ViT-L/32、ViT-L/16、ViT-H/14）在 ImageNet、ImageNet-21k 与 JFT-300M 上预训练后微调至 ImageNet 的准确率（红框标出在小/大数据集上的鲜明对比） `[P.8]`*

- **核心观察**：
  - 在小数据集（如 **ImageNet**）上预训练时，**BiT (ResNet) 显著优于 ViT**；
  - 在大数据集（如 **JFT-300M**）上预训练时，**大规模 ViT（如 ViT-H/14、ViT-L/16）反超 BiT**。
  - 这表明缺乏 CNN 强归纳偏置（如局部性、平移等变性）的 ViT 需要更大规模的数据才能充分发挥容量优势。

**实验现象二：线性探测（Linear 5-shot）与预训练样本量的关系 `[P.9]`**

![线性探测 5-shot ImageNet Top-1 准确率随 JFT 预训练样本量的变化](assets/Lecture18/p09_vit_linear_probe_jft.png)
*图：在 JFT 预训练样本量从 10M 增长至 300M 时，不同规模 ViT 与 BiT 的 ImageNet 5-shot 线性探测准确率变化（红框标出 100M–300M 样本量区间 ViT 全面超越 ResNet50x1 与 ResNet152x2） `[P.9]`*

> **核心结论**：随着预训练数据量增大（例如达到约 100M–300M），ViT 的表现明显超越同级别甚至更大的 ResNet（如 ResNet152x2）；但在数据量较小（如 10M）时，较大的 ViT 反而容易受限于归纳偏置缺失而表现不如 ResNet。

> **原课件注**：第 9 页图例中黄色曲线写作 `ViT-b/32`（小写 `b`），而蓝色曲线写作 `ViT-B/32`，原图存在大小写印刷差异。

### 1.6 ViT 学到了什么表征特征 `[P.10]`

1. **一维位置编码自动学出二维空间结构**：尽管模型只被赋予了 1D 可学习位置编码，训练后各图像块位置编码间的余弦相似度热力图呈现出清晰的**二维行列近邻结构**——与自身及同行/同列相邻块相似度高，远离块相似度低。
2. **浅层即可同时具备局部与全局感受野**：注意力距离（Mean attention distance）随网络深度增大而整体上升；但即便在最浅层，部分注意力头已经覆盖了整张图像的大范围区域（与 CNN 浅层严格受限于局部卷积核形成鲜明对比），而在深层几乎所有头都具有全局注意力。

![ViT-L/32 位置编码余弦相似度可视化](assets/Lecture18/p10_vit_pos_emb_similarity.png)
*图：ViT-L/32 学到的位置编码相似度（7×7 网格，显示每个位置编码与其余所有位置编码的余弦相似度） `[P.10]`*

![ViT-L/16 不同注意力头在不同网络深度的平均注意力距离](assets/Lecture18/p10_vit_attention_distance.png)
*图：ViT-L/16 中各注意力头在图像空间上的平均注意力距离随网络深度的变化 `[P.10]`*

### 1.7 掩码自编码器 (Masked Autoencoder, MAE) `[P.11-18]`

> **核心问题 `[P.11]`**：如果只有少量带标注图像，如何训练出高性能的 ViT 模型？
>
> **参考工作**：Kaiming He et al., *Masked Autoencoders Are Scalable Vision Learners*, CVPR 2022（利用**自监督学习 (Self-supervised Learning)** 预训练 ViT）。

![MAE 非对称编码器-解码器架构](assets/Lecture18/p11_mae_architecture.png)
*图：MAE 非对称编码器-解码器架构——仅将未掩码图像块送入编码器，再与掩码标记拼接后由轻量级解码器重建像素 `[P.11]`*

#### (1) MAE 预训练机制 `[P.11-12]`

- **极高比例随机掩码 `[P.11]`**：对输入图像块执行极高比例的随机掩码（例如 **75%**，如上图绝大多数 patch 被遮挡）。
- **编码器跳过掩码块**：编码器（Encoder）**仅处理可见的未掩码图像块**，大幅降低预训练计算开销与显存占用，同时防止信息退化。
- **轻量级解码器重建像素**：将编码器输出的可见块潜表示与可学习的掩码标记 `[M]` 拼接并加上位置编码后，送入轻量级解码器（Decoder）重建被遮挡图像块的原始像素。
- **预训练完成后**：丢弃解码器，仅保留编码器用于下游识别/微调任务。

![MAE 重建可视化示例](assets/Lecture18/p12_mae_reconstruction.png)
*图：MAE 掩码重建示例（左列：含掩码的输入块；中列：模型预测重建图像；右列：真实原图 `[P.12]`）*

> **核心观察 `[P.12]`**：尽管高达 75% 的图像块被遮挡，MAE 仍能推断出合理的全局语义与物体结构（如钟表轮廓、约克夏犬毛发与五官），说明模型确实学到了高层视觉语义而非简单的局部纹理插值。

#### (2) 设计选择消融实验 (Design Choices) `[P.13-15]`

以下消融实验（均来自 MAE 原论文，在 ImageNet-1K 上报告微调准确率 `ft` 与线性探测准确率 `lin`，灰底/加粗标出默认设置与最优值）：

**① 轻量级解码器即足够 `[P.13]`**

- **表 (a) 解码器深度 (Decoder depth)**：深层解码器有助于提升线性探测准确率。

| 解码器块数 (blocks) | 微调准确率 (ft) | 线性探测 (lin) |
| :---: | :---: | :---: |
| 1 | 84.8 | 65.5 |
| 2 | **84.9** | 70.0 |
| 4 | **84.9** | 71.9 |
| 8（默认） | **84.9** | **73.5** |
| 12 | 84.4 | 73.3 |

- **表 (b) 解码器宽度 (Decoder width)**：解码器可以远窄于编码器（1024 维）。

| 维度 (dim) | 微调准确率 (ft) | 线性探测 (lin) |
| :---: | :---: | :---: |
| 128 | **84.9** | 69.1 |
| 256 | 84.8 | 71.3 |
| 512（默认） | **84.9** | **73.5** |
| 768 | 84.4 | 73.1 |
| 1024 | 84.3 | 73.1 |

- **要点**：
  - 解码器的深度与宽度对**微调 (Fine-tuning)** 性能影响很小；
  - 哪怕仅含 **1 个 Transformer 块**的解码器，在微调任务中也能取得极强表现（84.8%）。

> **原课件注**：第 13 页正文写作 `The decoder depth & wideth`，其中 `wideth` 为拼写笔误，应为 `width`。

**② 编码器跳过掩码标记、像素归一化重建目标与极简数据增强 `[P.14]`**

- **表 (c) 掩码标记 (Mask token)**：在编码器中跳过 `[M]` 并在解码器中再引入，既**更准确**又**快 3.3 倍**（表注引用原论文 Table 2）。

| 配置 (case) | 微调 (ft) | 线性探测 (lin) | 计算量 (FLOPs) |
| :--- | :---: | :---: | :---: |
| encoder w/ `[M]` | 84.2 | 59.6 | 3.3× |
| encoder w/o `[M]`（默认） | **84.9** | **73.5** | **1×** |

- **表 (d) 重建目标 (Reconstruction target)**：以**逐块归一化 (Per-patch normalization)** 的原始像素作为重建目标效果最佳，优于 PCA 与 dVAE token。

| 目标 (case) | 微调 (ft) | 线性探测 (lin) |
| :--- | :---: | :---: |
| pixel (w/o norm)（默认） | 84.9 | 73.5 |
| pixel (w/ norm) | **85.4** | **73.9** |
| PCA | 84.6 | 72.3 |
| dVAE token | 85.3 | 71.6 |

- **表 (e) 数据增强 (Data augmentation)**：MAE 仅需极少甚至无需数据增强即可工作良好；仅使用随机尺寸裁剪（`crop, rand size`）优于叠加颜色抖动（`color jit`）。

| 增强策略 (case) | 微调 (ft) | 线性探测 (lin) |
| :--- | :---: | :---: |
| none | 84.0 | 65.7 |
| crop, fixed size | 84.7 | 73.1 |
| crop, rand size（默认） | **84.9** | **73.5** |
| crop + color jit | 84.3 | 71.9 |

**③ 掩码采样策略 (Mask sampling) `[P.15]`**

- **随机块掩码 (Random patch masking)** 优于按块连续掩码（block-wise）与网格规则掩码（grid-wise）。

| 策略 (case) | 掩码比例 (ratio, %) | 微调 (ft) | 线性探测 (lin) |
| :--- | :---: | :---: | :---: |
| random（默认） | 75 | **84.9** | **73.5** |
| block | 50 | 83.9 | 72.3 |
| block | 75 | 82.8 | 63.9 |
| grid | 75 | 84.0 | 66.0 |

![三种掩码采样策略的重构效果对比](assets/Lecture18/p15_mae_mask_sampling.png)
*图：随机掩码（random 75%）、块掩码（block 50%）与网格掩码（grid 75%）下的救护车与狐狸重构效果对比（对应原论文 Figure 6） `[P.15]`*

#### (3) MAE 与有监督预训练及 MoCo-v3 的对比 `[P.16-18]`

**① 与有监督预训练对比 `[P.16]`**

![MAE 自监督预训练与有监督预训练的性能对比](assets/Lecture18/p16_mae_vs_supervised.png)
*图：在不同参数量（Params, M）下，ImageNet-1K 上的 MAE 自监督预训练（红线）与 IN1K（灰线）/ JFT-300M（虚线）有监督预训练的 ImageNet-1K 微调准确率对比（红框突出 MAE 随模型变大持续显著提升） `[P.16]`*

- **核心结论**：
  - 随着模型规模增大，MAE（IN1K）显著优于 IN1K 上的有监督预训练（例如从 ViT-B/16 约 83.6% 提升至 ViT-L/16 85.9%、ViT-H/14 约 86.9%，而有监督 IN1K 反而趋于饱和甚至过拟合下降）。
  - 在 **IN1K** 上使用有监督预训练时，增大模型容易产生严重**过拟合**（注：图中 ViT-L/16 标注的蓝色曲线及右侧文字说明针对的是 IN1K 有监督预训练）。

> **原课件注**：第 16 页右侧文字将 `IN1K`（字母 `I`）误拼作 `1N1K`（数字 `1`）。

**② MAE 的优势与局限 `[P.17]`**

- **核心优势**：相比直接采用大规模有监督预训练，MAE 在 **ImageNet-1K** 上的预训练仅比在 **JFT-300M** 上的有监督预训练滞后约 4%（原页表述），**完全不需要海量的类别标签标注**即可扩展到更大容量的 ViT。

> **原课件注**：第 17 页正文写作 `lags 4% behind the supervised pre-training on JFT-300M dataset`；对照第 16 页曲线中 ViT-L/16（约 85.9% vs. 87.8%）和 ViT-H/14（约 86.9% vs. 88.5%），实际差距约为 1.6%–2%，此处应为课件的概略表述。

- **为什么仍值得继续探索多模态预训练？** 尽管 MAE 表现出色，它仍停留在纯视觉像素级重建范式下，缺乏语言层面的语义对齐监督。

**③ 与对比自监督方法 MoCo-v3 对比 `[P.18]`**

- 此前学过 **MoCo**（Momentum Contrast）这一类基于**对比学习 (Contrastive Learning)** 的自监督方法。
- 在 **ViT-B / ViT-L / ViT-H / ViT-H-448** 等不同规模视觉主干上，**MAE** 的微调准确率整体优于从头训练（Scratch）及 **MoCo-v3**，且模型越大增益越明显。

![MAE 与 Scratch、MoCo-v3 在不同规模 ViT 上的微调准确率对比](assets/Lecture18/p18_mae_vs_moco.png)
*图：Scratch、MoCo-v3 与 MAE 在 ViT-B、ViT-L、ViT-H 及 ViT-H-448 上的微调准确率对比（详见图中各柱高度） `[P.18]`*

---

## 二、CLIP（对比语言-图像预训练） `[P.19]`

### 2.1 传统视觉预训练范式的局限 `[P.20]`

- **现有方法主要依赖带标注的图像数据**：例如在 ImageNet 上进行**有监督预训练**。
- **核心问题**：
  1. 人工标注数据**获取成本高、耗时费力**；
  2. **单个类别标签往往既不准确也不完整**——例如下面这张阶梯教室照片，难以用一个简单标签完整概括其中的“老师、学生、讲台、桌椅、屏幕、课堂教学”等丰富语义！

![阶梯教室多语义场景示例](assets/Lecture18/p20_lecture_hall_example.png)
*图：复杂的阶梯教室场景难以用单一离散类别标签准确完整地描述 `[P.20]`*

> **原课件注**：第 20 页原文写作 `is neither inaccurate nor incomplete`，按上下文逻辑显然存在否定词笔误，本意应为 `is either inaccurate or incomplete`（既可能不准确，也可能不完整）。

### 2.2 核心动机：利用互联网图文对与对比学习 `[P.21]`

> **参考文献**：Alec Radford et al., *Learning Transferable Visual Models From Natural Language Supervision*, ICML 2021（即 **CLIP**）。

- **数据来源**：互联网上天然存在海量的 **(图像, 文本) 配对数据**，无需昂贵的人工类别标注（OpenAI 收集了约 4 亿对图文数据）。
- **核心方法**：利用**对比学习 (Contrastive Learning)** 训练**图像编码器 (Image Encoder)** 与**文本编码器 (Text Encoder)**，将两种模态映射至同一个共享语义表征空间。

### 2.3 双编码器架构 `[P.22]`

- **文本编码器 (Text Encoder)**：接收文本序列（如 `"Pepper the aussie pup"`），通常采用类似 **BERT / Transformer** 的结构，输出文本特征向量 $\boldsymbol{T}_i$。
- **图像编码器 (Image Encoder)**：接收输入图像，通常采用 **ViT** 或 **ResNet** 结构，输出图像特征向量 $\boldsymbol{I}_i$。

![CLIP 双编码器对比预训练架构](assets/Lecture18/p22_clip_encoders.png)
*图：CLIP 双编码器结构——左侧文本编码器（BERT/Transformer）与右侧图像编码器（ViT 或 ResNet）分别提取 $N$ 条文本和 $N$ 张图像的表征向量 `[P.22]`*

### 2.4 对称对比学习目标 `[P.23]`

给定一个包含 $N$ 对配对样本的批次 $\{(I_i, T_i)\}_{i=1}^N$，计算所有图像特征 $\boldsymbol{I}_1, \dots, \boldsymbol{I}_N$ 与所有文本特征 $\boldsymbol{T}_1, \dots, \boldsymbol{T}_N$ 两两之间的**余弦相似度 / 点积**，构成一个 $N \times N$ 相似度矩阵（图中用点积 $\boldsymbol{I}_i \cdot \boldsymbol{T}_j$ 示意）：

- **正样本对（对角线，$i = j$）**：匹配的图文对（共 $N$ 个，蓝色格），目标是**最大化**其相似度；
- **负样本对（非对角线，$i \neq j$）**：不匹配的图文对（共 $N^2 - N$ 个，灰色格），目标是**最小化**其相似度。

![CLIP 对比相似度矩阵与行列对称交叉熵示意图](assets/Lecture18/p23_clip_contrastive_matrix.png)
*图：CLIP $N \times N$ 相似度矩阵——红框分别示意按行（给定图像预测匹配文本）与按列（给定文本预测匹配图像）计算对称交叉熵损失 `[P.23]`*

> **原课件注**：第 23 页矩阵中红框线条略微遮挡了左上角单元格的 `I_1 · T_1`（与 `I_2 · T_2` 等对角线项一致，均表示归一化后的图文特征内积/余弦相似度）。

- 设温度参数（可学习缩放因子）为 $\tau$，则 CLIP 的**对称 InfoNCE / 对比损失**可写为图像到文本（按行）与文本到图像（按列）两方向交叉熵损失的平均：

$$
\mathcal{L}_{\text{CLIP}} = \frac{1}{2}\left[ -\frac{1}{N}\sum_{i=1}^{N} \log \frac{\exp(\boldsymbol{I}_i^\top \boldsymbol{T}_i / \tau)}{\sum_{j=1}^{N}\exp(\boldsymbol{I}_i^\top \boldsymbol{T}_j / \tau)} - \frac{1}{N}\sum_{j=1}^{N} \log \frac{\exp(\boldsymbol{I}_j^\top \boldsymbol{T}_j / \tau)}{\sum_{i=1}^{N}\exp(\boldsymbol{I}_i^\top \boldsymbol{T}_j / \tau)} \right]
$$

（注：上式为标准对称对比损失的显式数学表达，对应原图红框所示的行列双方向 softmax 分类目标；原课件本页以矩阵示意图呈现而未单列公式。）

### 2.5 从文本预测到对比学习的效率与优势 `[P.24]`

> **关键问题**：为什么采用**对比学习目标**，而不直接训练模型去预测图像对应的整段文字（文本生成 / 词预测）？

- 同一张图像可能对应多种合理的文字描述，或者文本包含许多与视觉内容无关的表达细节；逐词预测完整文本会迫使模型浪费容量去拟合**文字本身的表述变化与无关细节**，训练难度大、效率低。
- 相比之下，对比学习只需判断“哪段文字与哪张图像匹配”，是一个判别式任务，能够高效提取跨模态共享的高层语义。

### 2.6 零样本迁移推断 (Zero-Shot Inference) `[P.25]`

训练完成后，CLIP 无需在下游分类数据集上微调即可实现**零样本分类 (Zero-Shot Classification)**：

1. 将目标数据集的所有类别名称（如 `plane`, `car`, `dog`, …, `bird`）嵌入自然语言提示模板（Prompt），例如：`"A photo of a {object}."`；
2. 用冻结的**文本编码器**将全部类别文本编码为特征向量 $\boldsymbol{T}_1, \boldsymbol{T}_2, \dots, \boldsymbol{T}_K$（可预先缓存）；
3. 用冻结的**图像编码器**将待测图像编码为特征向量 $\boldsymbol{I}_1$；
4. 计算 $\boldsymbol{I}_1$ 与所有类别文本向量 $\boldsymbol{T}_k$ 的相似度，选取**相似度最高**的类别作为预测结果（图中示例匹配到 `"A photo of a dog."`）。

![CLIP 零样本分类推断流程图](assets/Lecture18/p25_clip_zeroshot.png)
*图：CLIP 从预训练到零样本图像分类推断的完整流程 `[P.25]`*

### 2.7 实验评估：效率、零样本、线性探测与分布偏移鲁棒性 `[P.26-29]`

#### (1) 三种预训练方法的样本效率对比 `[P.26]`

![三种预训练方法在 ImageNet 零样本准确率上的效率对比](assets/Lecture18/p26_clip_efficiency.png)
*图：对比 Bag of Words Contrastive (CLIP，绿线)、Bag of Words Prediction（橙线）与 Transformer Language Model（蓝线）在不同已处理图像数量（2M–400M）下的 ImageNet 零样本准确率 `[P.26]`*

- **核心结论**：在达到相同的零样本 ImageNet 准确率时，词袋预测（Bag of Words Prediction）比自回归 Transformer 语言模型快约 **3×**，而 **CLIP 的对比目标**又比词袋预测再快约 **4×**（累计效率提升约 12×）。

#### (2) 零样本 CLIP vs. 全监督 ResNet-50 线性探测 `[P.27]`

![Zero-Shot CLIP 与 ResNet-50 线性探测在 27 个数据集上的准确率差值对比](assets/Lecture18/p27_clip_zeroshot_vs_rn50.png)
*图：Zero-Shot CLIP 相对于有监督 ResNet-50 特征上线性探测在 27 个基准数据集上的准确率差值 $\Delta$ Score (%) `[P.27]`*

- **优势数据集**：在 StanfordCars（+28.9%）、Country211（+23.2%）、Food101（+22.5%）、Kinetics700（+14.5%）、SST2（+12.4%）、ImageNet（+1.9%）等多数通用或细粒度自然场景数据集上，零样本 CLIP 胜过全监督 ResNet-50 线性探测。
- **薄弱数据集**：在**高度专业化/特定领域 (specialized)** 的数据集上表现较弱，例如：
  - 卫星图像分类（EuroSAT：**-37.1%**）；
  - 距离估计（KITTI Distance：**-34.0%**）；
  - 淋巴结肿瘤病理检测（PatchCamelyon：**-19.5%**）；
  - 德国交通标志识别（GTSRB：**-18.4%**）；
  - 合成场景目标计数（CLEVRCounts：**-18.2%**）。

> **原课件注**：第 27 页原文写作 `speciliazed`，系拼写笔误，应为 `specialized`。

#### (3) CLIP 视觉表征的线性探测性能 `[P.28]`

![CLIP 视觉表征在 12 个与 27 个数据集上的线性探测平均得分](assets/Lecture18/p28_clip_linear_probe.png)
*图：在 Kornblith 等人的 12 个数据集（左）与全部 27 个数据集（右）上，各视觉表征模型的线性探测平均得分随前向计算量（GFLOPs/image）的变化曲线 `[P.28]`*

- **核心观察**：无论是在 12 个还是 27 个数据集上，**CLIP-ViT**（尤其 `L/14` 和 `L/14@336px`）与 **CLIP-ResNet** 在计算效率—精度帕累托前沿上均全面领先于 EfficientNet-NoisyStudent、SimCLRv2、BYOL、MoCo、ViT (ImageNet-21k)、BiT-M/S 等竞争方法。

#### (4) 自然分布偏移 (Natural Distribution Shift) 鲁棒性 `[P.29]`

![自然分布偏移下 ImageNet ResNet101 与 Zero-Shot CLIP 的对比可视化与得分](assets/Lecture18/p29_clip_distribution_shift.png)
*图：6 个基准数据集上的“香蕉”样本示例及 ImageNet 有监督 ResNet101 与 Zero-Shot CLIP 的准确率对比 `[P.29]`*

| 数据集 (Dataset) | ImageNet ResNet101 (%) | Zero-Shot CLIP (%) | 提升幅度 ($\Delta$ Score) |
| :--- | :---: | :---: | :---: |
| ImageNet | 76.2 | 76.2 | 0% |
| ImageNetV2 | 64.3 | 70.1 | +5.8% |
| ImageNet-R | 37.7 | **88.9** | **+51.2%** |
| ObjectNet | 32.6 | **72.3** | **+39.7%** |
| ImageNet Sketch | 25.2 | **60.2** | **+35.0%** |
| ImageNet-A | 2.7 | **77.1** | **+74.4%** |

> **核心结论**：虽然两者在原始 ImageNet 上的得分同为 76.2%，但在发生自然分布偏移（如艺术化渲染、素描、对抗自然样本、非常规视角）时，有监督 ResNet101 性能急剧崩溃，而零样本 CLIP 展现出极强的**分布外泛化与鲁棒性**。

---

## 三、BLIP（自举语言-图像预训练） `[P.30]`

> **参考文献**：Junnan Li et al., *BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation*, ICML 2022.

### 3.1 类 CLIP 模型的两大局限 `[P.31]`

1. **模型视角 (Model perspective)**：仅采用**纯编码器 (Encoder-based)** 结构，难以直接应用于涉及**文本生成**的任务（如图像描述生成 Image Captioning）。
2. **数据视角 (Data perspective)**：从互联网抓取的 `(image, text)` 配对数据**噪声极大 (noisy)**，对学习到的跨模态表征造成负面影响。

![互联网爬取的典型含噪声图文对示例](assets/Lecture18/p31_noisy_web_pairs.png)
*图：互联网抓取的噪声图文对——左侧日落湖鸟图配文“from bridge near my house”，右侧巧克力奶油蛋糕图配文“blue sky bakery in sunset park”，均未能准确描述图像内容 `[P.31]`*

> **原课件注**：第 31 页原文写作 `making it hard to be appied`，其中 `appied` 应为 `applied`。

### 3.2 多组件统一架构（MED 思想） `[P.32-33]`

针对**模型视角**的局限，BLIP 提出了由四个共享部分参数的组件构成的多模态编码器-解码器结构 `[P.32]`：

1. **图像编码器 (Image encoder)**：基于 ViT 提取图像特征；
2. **文本编码器 (Text encoder)**：采用双向自注意力（Bi Self-Att），输入 `"[CLS] + text"`（Cross Attention 模块被跳过/置灰）；
3. **图像条件文本编码器 (Image-grounded text encoder)**：在双向自注意力后插入 **交叉注意力 (Cross Attention)** 融合图像特征，输入 `"[Encode] + text"`，用于 ITM 任务；
4. **图像条件文本生成器 / 解码器 (Image-grounded text generator / decoder)**：将双向自注意力替换为 **因果自注意力 (Causal Self-Att)** 并保留 Cross Attention，输入 `"[Decode] + text"`，用于自回归文本生成（LM）。

![BLIP 多组件统一模型架构](assets/Lecture18/p32_blip_architecture.png)
*图：BLIP 四个组件的结构与参数交互（自左向右分别为图像编码器、文本编码器、图像条件文本编码器与图像条件文本生成器） `[P.32]`*

**模型规格与训练数据集 `[P.33]`**：
- **默认主干**：
  - 图像编码器：默认 **ViT-B**（后续大型变体亦使用 ViT-L）；
  - 文本编码器：默认 **$\text{BERT}_{\text{base}}$**。
- **训练数据集**：
  - **主数据集（共 14M 张图像）**：
    - 2 个**人工标注**数据集：COCO、Visual Genome；
    - 2 个**网络抓取**数据集：Conceptual 12M、SBU captions。
  - **可选扩展网络数据集**：额外 **115M** 张网络图像（对应 LAION，合计 **129M** 张图像，见第 38–41 页实验表）。
- **轻量优势**：BLIP 的训练数据集规模、训练批大小（batch size）和模型规模均**远小于 CLIP**。

### 3.3 预训练目标函数 (Pre-training Objectives) `[P.35-36]`

（注：课件第 34 页先总览 CapFilt 机制，第 35–36 页详述三大损失，第 37 页回到 CapFilt 数据与微调定义。此处为保持阅读连贯，将模型目标与 CapFilt 各自成节并严格标注真实页码。）

BLIP 在预训练期间联合优化三个目标：

1. **图文对比损失 (Image-Text Contrastive Loss, ITC) `[P.35]`**：
   - 通过类似 CLIP 的对比学习对齐视觉 Transformer 与文本 Transformer 的特征空间（作用于 Image Encoder 与 Text Encoder 输出）。
2. **图文匹配损失 (Image-Text Matching Loss, ITM) `[P.35]`**：
   - 一个**二分类器**，用于预测输入的图文对是否真正匹配；借助交叉注意力学习同时融合图像与文本信息的**图像条件文本表征 (image-grounded text representation)**。
3. **语言建模损失 (Language Modeling Loss, LM) `[P.36]`**：
   - 根据给定图像生成文本描述；以**自回归 (autoregressive)** 方式**最大化文本的对数似然**进行训练（作用于 Image-grounded Text Decoder）。

### 3.4 描述生成与过滤机制 (Captioning & Filtering, CapFilt) `[P.34, 37]`

针对**数据视角**的网络噪声问题，BLIP 提出了 **CapFilt（Captioning & Filtering）** 自举清洗机制 `[P.34]`：

- **过滤 (Filtering)**：剔除互联网原始描述中与图像不匹配的错误文本；
- **生成替换 (Captioning)**：用模型自动生成的高质量合成描述 $T_s$ 补充/替换噪声网络描述 $T_w$。

![CapFilt 工作流程图](assets/Lecture18/p34_blip_capfilt_diagram.png)
*图：CapFilt 机制——Filter 模块过滤错误网络文本“blue sky bakery in sunset park”，保留 Captioner 生成且通过验证的“chocolate cake with cream frosting and chocolate sprinkles on top” `[P.34]`*

![CapFilt 生成文本 Ts 与原始网络文本 Tw 对比示例](assets/Lecture18/p34_blip_capfilt_examples.png)
*图：两组网络噪声文本 $T_w$（红字）与 BLIP 合成描述 $T_s$（绿字）的对比——如日落湖面飞鸟、碎石堆上的盆栽 `[P.34]`*

**CapFilt 的数据集与模块微调方式 `[P.37]`**：
- 存在两类图文对数据集：
  1. 少量高质量**人工标注**图文对：$\{(I_h, T_h)\}$；
  2. 海量**网络抓取**图文对：$\{(I_w, T_w)\}$。
- **描述生成器 (Captioner)**：由预训练好的**图像条件文本生成器**在高质量人工标注集 $\{(I_h, T_h)\}$ 上进一步微调得到（用于对 $I_w$ 生成合成文本 $T_s$）。
- **过滤器 (Filter)**：由预训练好的**图像条件文本分类器（即 ITM 分支）**在高质量人工标注集 $\{(I_h, T_h)\}$ 上进一步微调得到（用于过滤 $T_w$ 和 $T_s$ 中的噪声描述）。

### 3.5 BLIP 实验结果 `[P.38-41]`

#### (1) CapFilt 消融实验（零样本检索与描述生成） `[P.38]`

> 原论文 *Table 1*：评估 Captioner (C) 与 Filter (F) 在数据集自举中的作用。`TR@1 / IR@1` 分别为文本检索 / 图像检索的 Recall@1；$\checkmark_{B/L}$ 表示 C 或 F 使用 ViT-B / ViT-L 作为视觉主干。课件红框重点标注了 **Retrieval-ZS (Flickr)** 与 **Caption-ZS (NoCaps)** 两个零样本评估指标。

| 预训练数据集 (Pre-train dataset) | C | F | 视觉主干 | Retrieval-FT (COCO) TR@1 | IR@1 | Retrieval-ZS (Flickr) TR@1 | IR@1 | Caption-FT (COCO) B@4 | CIDEr | Caption-ZS (NoCaps) CIDEr | SPICE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| COCO+VG+CC+SBU (14M imgs) | ✗ | ✗ | ViT-B/16 | 78.4 | 60.7 | 93.9 | 82.1 | 38.0 | 127.8 | 102.2 | 13.9 |
| COCO+VG+CC+SBU (14M imgs) | ✗ | $\checkmark_B$ | ViT-B/16 | 79.1 | 61.5 | 94.1 | 82.8 | 38.1 | 128.2 | 102.7 | 14.0 |
| COCO+VG+CC+SBU (14M imgs) | $\checkmark_B$ | ✗ | ViT-B/16 | 79.7 | 62.0 | 94.4 | 83.6 | 38.4 | 128.9 | 103.4 | 14.2 |
| COCO+VG+CC+SBU (14M imgs) | $\checkmark_B$ | $\checkmark_B$ | ViT-B/16 | 80.6 | 63.1 | 94.8 | 84.9 | 38.6 | 129.7 | 105.1 | 14.4 |
| COCO+VG+CC+SBU+LAION (129M imgs) | ✗ | ✗ | ViT-B/16 | 79.6 | 62.0 | 94.3 | 83.6 | 38.8 | 130.1 | 105.4 | 14.2 |
| COCO+VG+CC+SBU+LAION (129M imgs) | $\checkmark_B$ | $\checkmark_B$ | ViT-B/16 | 81.9 | 64.3 | 96.0 | 85.0 | 39.4 | 131.4 | 106.3 | 14.3 |
| COCO+VG+CC+SBU+LAION (129M imgs) | $\checkmark_L$ | $\checkmark_L$ | ViT-B/16 | 81.2 | 64.1 | 96.0 | 85.5 | 39.7 | 133.3 | 109.6 | 14.7 |
| COCO+VG+CC+SBU+LAION (129M imgs) | ✗ | ✗ | ViT-L/16 | 80.6 | 64.1 | 95.1 | 85.5 | 40.3 | 135.5 | 112.5 | 14.7 |
| COCO+VG+CC+SBU+LAION (129M imgs) | $\checkmark_L$ | $\checkmark_L$ | ViT-L/16 | 82.4 | 65.1 | 96.7 | 86.7 | 40.4 | 136.7 | 113.2 | 14.8 |

> **核心结论**：Captioner 与 Filter **各自独立**都能带来明显增益，二者结合（CapFilt）效果最好；且使用更强的 ViT-L 做自举（`CapFilt-L`）可进一步提升数据质量与下游零样本性能。

#### (2) 图文检索结果（COCO 与 Flickr30K 微调） `[P.39]`

> 原论文 *Table 5*：在 COCO (5K 测试集) 与 Flickr30K (1K 测试集) 上微调图文编码器。$\text{BLIP}_{\text{CapFilt-L}}$ 使用 ViT-L 自举的数据集预训练 ViT-B 主干模型。

| 方法 (Method) | 预训练图像数 | COCO TR R@1 | R@5 | R@10 | COCO IR R@1 | R@5 | R@10 | Flickr30K TR R@1 | R@5 | R@10 | Flickr30K IR R@1 | R@5 | R@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| UNITER (Chen et al., 2020) | 4M | 65.7 | 88.6 | 93.8 | 52.9 | 79.9 | 88.0 | 87.3 | 98.0 | 99.2 | 75.6 | 94.1 | 96.8 |
| VILLA (Gan et al., 2020) | 4M | - | - | - | - | - | - | 87.9 | 97.5 | 98.8 | 76.3 | 94.2 | 96.8 |
| OSCAR (Li et al., 2020) | 4M | 70.0 | 91.1 | 95.5 | 54.0 | 80.8 | 88.5 | - | - | - | - | - | - |
| UNIMO (Li et al., 2021b) | 5.7M | - | - | - | - | - | - | 89.4 | 98.9 | 99.8 | 78.0 | 94.2 | 97.1 |
| ALIGN (Jia et al., 2021) | 1.8B | 77.0 | 93.5 | 96.9 | 59.9 | 83.3 | 89.8 | 95.3 | 99.8 | 100.0 | 84.9 | 97.4 | 98.6 |
| ALBEF (Li et al., 2021a) | 14M | 77.6 | 94.3 | 97.2 | 60.7 | 84.3 | 90.5 | 95.9 | 99.8 | 100.0 | 85.6 | 97.5 | 98.9 |
| BLIP | 14M | 80.6 | 95.2 | 97.6 | 63.1 | 85.3 | 91.1 | 96.6 | 99.8 | **100.0** | 87.2 | 97.5 | 98.8 |
| BLIP | 129M | **81.9** | 95.4 | 97.8 | **64.3** | 85.7 | 91.5 | **97.3** | **99.9** | **100.0** | 87.3 | 97.6 | **98.9** |
| $\text{BLIP}_{\text{CapFilt-L}}$ | 129M | 81.2 | **95.7** | **97.9** | 64.1 | **85.8** | **91.6** | 97.2 | **99.9** | **100.0** | **87.5** | **97.7** | **98.9** |
| $\text{BLIP}_{\text{ViT-L}}$ | 129M | 82.4 | 95.4 | 97.9 | 65.1 | 86.3 | 91.8 | 97.4 | 99.8 | 99.9 | 87.6 | 97.7 | 99.0 |

#### (3) 图像描述生成结果 (NoCaps 与 COCO Caption) `[P.40]`

> 原论文 *Table 7*：C = CIDEr，S = SPICE，B@4 = BLEU@4。标 `†` 的 VinVL 与 LEMON 需要依赖在 2.5M 人工标注框图像上预训练的目标检测器以及高分辨率（800×1333）输入；$\text{SimVLM}_{\text{huge}}$（原表灰显）使用了多达 **13×** 的训练数据及更大的视觉主干。

| 方法 (Method) | 预训练图像数 | NoCaps in-domain C | S | near-domain C | S | out-domain C | S | overall C | S | COCO Karpathy test B@4 | C |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Enc-Dec (Changpinyo et al., 2021) | 15M | 92.6 | 12.5 | 88.3 | 12.1 | 94.5 | 11.9 | 90.2 | 12.1 | - | 110.9 |
| VinVL† (Zhang et al., 2021) | 5.7M | 103.1 | 14.2 | 96.1 | 13.8 | 88.3 | 12.1 | 95.5 | 13.5 | 38.2 | 129.3 |
| $\text{LEMON}_{\text{base}}\dagger$ (Hu et al., 2021) | 12M | 104.5 | 14.6 | 100.7 | 14.0 | 96.7 | 12.4 | 100.4 | 13.8 | - | - |
| $\text{LEMON}_{\text{base}}\dagger$ (Hu et al., 2021) | 200M | 107.7 | 14.7 | 106.2 | 14.3 | 107.9 | 13.1 | 106.8 | 14.1 | **40.3** | **133.3** |
| BLIP | 14M | 111.3 | 15.1 | 104.5 | 14.4 | 102.4 | 13.7 | 105.1 | 14.4 | 38.6 | 129.7 |
| BLIP | 129M | 109.1 | 14.8 | 105.8 | 14.4 | 105.7 | 13.7 | 106.3 | 14.3 | 39.4 | 131.4 |
| $\text{BLIP}_{\text{CapFilt-L}}$ | 129M | **111.8** | **14.9** | **108.6** | **14.8** | **111.5** | **14.2** | **109.6** | **14.7** | 39.7 | **133.3** |
| $\text{LEMON}_{\text{large}}\dagger$ (Hu et al., 2021) | 200M | 116.9 | 15.8 | 113.3 | 15.1 | 111.3 | 14.0 | 113.4 | 15.0 | 40.6 | 135.7 |
| $\text{SimVLM}_{\text{huge}}$ (Wang et al., 2021) | 1.8B | 113.7 | - | 110.9 | - | 115.2 | - | 112.2 | - | 40.6 | 143.3 |
| $\text{BLIP}_{\text{ViT-L}}$ | 129M | 114.9 | 15.2 | 112.1 | 14.9 | 115.3 | 14.4 | 113.2 | 14.8 | 40.4 | 136.7 |

> **原课件注**：原论文表格中 `in-domain S` 列 `BLIP (14M)` 为 15.1，而 `BLIP_CapFilt-L (129M)` 被加粗为 **14.9**（对比同级基线 LEMON/VinVL），此处忠实保留原表加粗；另 `SimVLM_huge` 一行在原表中以浅灰色弱化显示以标示其数据规模不可直接公平对比。

#### (4) 视觉问答 (VQA) 与自然语言视觉推理 ($\text{NLVR}^2$) 结果 `[P.41]`

> 原论文 *Table 8*：ALBEF 对 $\text{NLVR}^2$ 额外执行了一步预训练（原表灰显）；$\text{SimVLM}\dagger$ 使用了 13× 的训练数据与更大的视觉主干（ResNet+ViT）。

| 方法 (Method) | 预训练图像数 | VQA test-dev | VQA test-std | $\text{NLVR}^2$ dev | $\text{NLVR}^2$ test-P |
| :--- | :---: | :---: | :---: | :---: | :---: |
| LXMERT | 180K | 72.42 | 72.54 | 74.90 | 74.50 |
| UNITER | 4M | 72.70 | 72.91 | 77.18 | 77.85 |
| VL-T5/BART | 180K | - | 71.3 | - | 73.6 |
| OSCAR | 4M | 73.16 | 73.44 | 78.07 | 78.36 |
| SOHO | 219K | 73.25 | 73.47 | 76.37 | 77.32 |
| VILLA | 4M | 73.59 | 73.67 | 78.39 | 79.30 |
| UNIMO | 5.6M | 75.06 | 75.27 | - | - |
| ALBEF | 14M | 75.84 | 76.04 | 82.55\* | 83.14\* |
| $\text{SimVLM}_{\text{base}}\dagger$ | 1.8B | 77.87 | 78.14 | 81.72 | 81.77 |
| BLIP | 14M | 77.54 | 77.62 | **82.67** | 82.30 |
| BLIP | 129M | 78.24 | 78.17 | 82.48 | **83.08** |
| $\text{BLIP}_{\text{CapFilt-L}}$ | 129M | **78.25** | **78.32** | 82.15 | 82.24 |

\* 表示原表中因额外 $\text{NLVR}^2$ 预训练步骤而浅灰显示的数值。

---

## 四、BLIP-2 `[P.42]`

> **参考文献**：Junnan Li et al., *BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models*, ICML 2023.

### 4.1 研究背景与核心思想 `[P.43]`

- 许多现有多模态模型都**从头训练**图像编码器、文本编码器和文本解码器，**计算开销极其昂贵**。
- 然而，社区已经拥有非常成功的**单模态 (uni-modal)** 预训练编码器与解码器，例如 CLIP 中的图像编码器以及 **大语言模型 (LLMs)**。
- **核心想法**：直接**冻结 (freeze)** 现成的单模态图像编码器与 LLM 的参数，利用它们高效构建**多模态 (multi-modal)** 模型！

> **核心挑战**：如何有效桥接这两个原本在**不同模态上分别独立训练**的冻结模型？

> **原课件注**：第 43 页原文写作 `we froze the parameters`，按句意一般时态应为 `freeze`。

### 4.2 查询 Transformer (Q-Former) 与整体连接流水线 `[P.44-45]`

- **基本方案 `[P.44]`**：设计一个轻量的**可训练模块——Q-Former (Querying Transformer)**，作为连接冻结图像编码器与冻结 LLM 的桥梁。

> **核心结论 (Q-Former 目标)**：从冻结图像编码器中提取一组**蕴含文本信息且与文本空间对齐 (text-informative & text-aligned)** 的视觉 token，随后将这些视觉 token 视作词 token 与 LLM 一同使用。

![Q-Former 从冻结图像编码器提取视觉查询 token 示意图](assets/Lecture18/p44_blip2_qformer_concept.png)
*图：输入图像经过冻结的图像编码器（雪花图标），由 Q-Former 利用一组可学习查询向量（Learned Queries）提取精简的视觉 token `[P.44]`*

- **连接 LLM 的完整流水线 `[P.45]`**：通过一个**全连接线性投影层 (Fully-Connected linear projection)**，将 Q-Former 输出的视觉 token 映射至 LLM 词嵌入维度并输入冻结的 LLM 解码器，用于视觉问答（VQA）等下游任务。
- 该线性投影的目标是**将 Q-Former 输出的 token 与文本 token 对齐，使 LLM 能够直接“理解”它们**。

![BLIP-2 完整推理与生成流水线](assets/Lecture18/p45_blip2_pipeline.png)
*图：Input Image → 冻结 Image Encoder → Q-Former → Fully Connected → 冻结 LLM Decoder → Output Text（示例输出 “a cat wearing sunglasses”） `[P.45]`*

### 4.3 Q-Former 详细架构 `[P.46]`

![Q-Former 详细内部架构与三种训练目标](assets/Lecture18/p46_blip2_qformer_arch.png)
*图：Q-Former 由共享自注意力层的图像 Transformer 子模块（输入 Learned Queries，每隔一层通过 Cross Attention 与冻结图像编码器交互）和文本 Transformer 子模块（输入文本）组成，顶部连接 ITM、ITC 与 ITG 三个目标 `[P.46]`*

**Q-Former 的关键结构特点**：
- **禁止冻结图像编码器与文本 token 直接交互**；
- 生成/匹配文本所需的视觉信息必须**首先被 Learned Queries 通过交叉注意力提取出来**，再通过**自注意力层 (Self-Attention)** 传递给文本 token；
- 这种**信息瓶颈 (information bottleneck)** 迫使提取出的少量视觉查询 token 必须尽可能完整地捕获与文本相关的视觉信息。

> **原课件注**：第 46 与 48 页所嵌原论文架构图中将 `multimodal causal` 误拼作 `mutlimodal causal`。

### 4.4 两阶段预训练策略 `[P.47-49]`

![BLIP-2 第一阶段预训练模块高亮示意图](assets/Lecture18/p47_blip2_stage1_highlight.png)
*图：BLIP-2 两阶段预训练中的第一阶段（红框标出仅训练与冻结图像编码器相连的 Q-Former，此时尚未接入 LLM） `[P.47]`*

- **第一阶段 (First stage)**：强迫 Q-Former 学习既包含丰富文本相关信息、又在很大程度上与文本语义空间对齐的视觉 token。
- **第二阶段 (Second stage)**：将 Q-Former 输出的 token 接入冻结的 LLM 并继续训练（连接层与 Q-Former），使这些视觉 token 能被 LLM 直接理解。

#### (1) 第一阶段：视觉-语言表征学习 `[P.48]`

在冻结图像编码器之上，联合优化三个目标：
1. **图文对比损失 (Image-text contrastive loss, ITC)**；
2. **图文匹配损失 (Image-text matching loss, ITM)**；
3. **图像条件文本生成损失 (Image-grounded text generation loss, ITG)**。

通过控制查询 token（$Q$）与文本 token（$T$）之间的**三种不同自注意力掩码策略 (self-attention masking strategies)**，实现上述三个目标下不同的跨模态信息交互方式：

![Q-Former 三种自注意力掩码矩阵](assets/Lecture18/p48_blip2_attention_masks.png)
*图：灰格表示被掩码（不可见），白格表示未掩码（可见）；从左至右分别为双向掩码（用于 ITM）、多模态因果掩码（用于 ITG）与单模态掩码（用于 ITC） `[P.48]`*

- **双向自注意力掩码 (Bi-directional)** → 用于 **ITM**：所有 $Q$ 与 $T$ 可相互关注，充分融合图文特征判断匹配度。
- **多模态因果自注意力掩码 (Multi-modal Causal)** → 用于 **ITG**：$Q$ 之间互看但不能看到 $T$；$T$ 可以看到全部 $Q$ 及当前位置之前的 $T$（防止信息泄漏，迫使模型仅依靠 $Q$ 作为视觉信息源生成文本）。
- **单模态自注意力掩码 (Uni-modal)** → 用于 **ITC**：$Q$ 只能看 $Q$，$T$ 只能看 $T$，彼此隔离以独立计算对比相似度。

> **原课件注**：第 48 页右下角原文写作 `how the visual and textual tokens interacts`，语法上应为复数主语配动词原形 `interact`。

#### (2) 第二阶段：视觉到语言的生成学习 `[P.49]`

- 使用一个**全连接线性层 (fully-connected linear layer)** 将 Q-Former 输出的查询 token 投影到与文本 token **相同的维度**；
- 将投影后的查询 token **前置拼接 (prepend)** 到输入文本 token 序列之前；
- 这些视觉 token 充当**软视觉提示 (soft visual prompts)**，使冻结的 LLM 得以在这些视觉表征的条件下执行生成；
- **训练目标**：采用**语言建模损失 (Language Modeling loss)**，要求冻结的 LLM 在给定软视觉提示条件下生成对应的文本描述。

### 4.5 定性对话示例 `[P.50]`

![BLIP-2 多轮视觉对话与知识问答示例](assets/Lecture18/p50_blip2_examples.png)
*图：BLIP-2（连接冻结 LLM 后）展现出的指令遵循、世界知识调用与多轮视觉推理示例（如 Audi e-tron 参数、长城历史、兰花科普、新加坡鱼尾狮推理、泰坦尼克号剧情与猫咪披萨细节识别） `[P.50]`*

### 4.6 定量实验结果 `[P.51-52]`

#### (1) 零样本视觉问答 (Zero-Shot VQA) 性能 `[P.51]`

> 原论文 *Table 2*：比较各方法在 VQAv2、OK-VQA 与 GQA 上的零样本问答表现（粗体为最优，下划线为次优）。课件黄底高亮了 `ViT-g OPT_6.7B` 与 `ViT-g FlanT5_XXL` 两种代表性配置。

| 模型 (Models) | 可训练参数 (#Trainable) | 总参数量 (#Total) | VQAv2 val | VQAv2 test-dev | OK-VQA test | GQA test-dev |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| $\text{VL-T5}_{\text{no-vqa}}$ | 224M | 269M | 13.5 | - | 5.8 | 6.3 |
| FewVLM (Jin et al., 2022) | 740M | 785M | 47.7 | - | 16.5 | 29.3 |
| Frozen (Tsimpoukelli et al., 2021) | 40M | 7.1B | 29.6 | - | 5.9 | - |
| VLKD (Dai et al., 2022) | 406M | 832M | 42.6 | 44.5 | 13.3 | - |
| Flamingo3B (Alayrac et al., 2022) | 1.4B | 3.2B | - | 49.2 | 41.2 | - |
| Flamingo9B (Alayrac et al., 2022) | 1.8B | 9.3B | - | 51.8 | 44.7 | - |
| Flamingo80B (Alayrac et al., 2022) | 10.2B | 80B | - | 56.3 | **50.6** | - |
| BLIP-2 ViT-L $\text{OPT}_{2.7\text{B}}$ | 104M | 3.1B | 50.1 | 49.7 | 30.2 | 33.9 |
| BLIP-2 ViT-g $\text{OPT}_{2.7\text{B}}$ | 107M | 3.8B | 53.5 | 52.3 | 31.7 | 34.6 |
| BLIP-2 **ViT-g $\text{OPT}_{6.7\text{B}}$** | 108M | 7.8B | 54.3 | 52.6 | 36.4 | 36.4 |
| BLIP-2 ViT-L $\text{FlanT5}_{\text{XL}}$ | 103M | 3.4B | 62.6 | 62.3 | 39.4 | <u>44.4</u> |
| BLIP-2 ViT-g $\text{FlanT5}_{\text{XL}}$ | 107M | 4.1B | <u>63.1</u> | <u>63.0</u> | 40.7 | 44.2 |
| BLIP-2 **ViT-g $\text{FlanT5}_{\text{XXL}}$** | 108M | 12.1B | **65.2** | **65.0** | <u>45.9</u> | **44.7** |

> **核心亮点**：BLIP-2 $\text{ViT-g FlanT5}_{\text{XXL}}$ 的可训练参数仅 **108M**（不到 Flamingo80B 的 **1/94**），却在 VQAv2 test-dev 上达到 **65.0**，大幅超越 Flamingo80B 的 **56.3**！

#### (2) 三大零样本视觉-语言任务总览 `[P.52]`

> 原论文 *Table 1*：对比以往最先进的多模态模型，BLIP-2 以**最少的视觉-语言预训练可训练参数**在三大零样本任务上全面取得最优性能。

| 模型 (Models) | 可训练参数 (#Trainable Params) | 开源 (Open-sourced?) | 视觉问答 VQAv2 (test-dev) VQA acc. | 图像描述生成 NoCaps (val) CIDEr | SPICE | 图文检索 Flickr (test) TR@1 | IR@1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| BLIP (Li et al., 2022) | 583M | ✓ | - | 113.2 | 14.8 | 96.7 | 86.7 |
| SimVLM (Wang et al., 2021b) | 1.4B | ✗ | - | 112.2 | - | - | - |
| BEIT-3 (Wang et al., 2022b) | 1.9B | ✗ | - | - | - | 94.9 | 81.5 |
| Flamingo (Alayrac et al., 2022) | 10.2B | ✗ | 56.3 | - | - | - | - |
| **BLIP-2** | **188M** | ✓ | **65.0** | **121.6** | **15.8** | **97.6** | **89.7** |

> **原课件注**：第 52 页标题写作 `Performance on threee zero-shot visual-language tasks`，其中 `threee` 多了一个 `e`，应为 `three`。

---

## 本讲结束 `[P.53]`

> **Thanks!**（感谢观看）
