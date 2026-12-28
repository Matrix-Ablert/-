# 《机器学习》（苏勤亮）英文课程 PPT 中文 Markdown 总索引

本目录由原课件目录 [`../课件/苏勤亮PPT/`](../课件/苏勤亮PPT) 中除 `Lecture0-Introduction.pdf`（课程导论，31 页）外的全部 **18 份英文 PDF 课件（共 616 页）**，经 **纯多模态逐页视觉精读 + 坐标网格辅助高清插图裁剪** 完整翻译、结构化导出生成。

- **原始 PDF 目录**：[`../课件/苏勤亮PPT/`](../课件/苏勤亮PPT)（完整保留、只读未改动）
- **配套考点清单**：[`../复习提纲/01_考点_往届期末考点与题型汇总.md`](../复习提纲/01_考点_往届期末考点与题型汇总.md)
- **导出规模**：`18` 份 Markdown（共 `8,488` 行 / `354,559` 字符）｜`616 / 616` 页全覆盖｜`351` 张唯一高清裁剪插图（`353` 处引用，`assets/LectureXX/`）
- **排版约定**：流畅中文 + 专业术语首次出现括注英文｜按原课件 `Outline` 组织 `##` / `###` 层级并保留 `[P.x]` 页码锚点｜原课件数据表转为原生 Markdown 表格｜原页笔误/舍入差异以 `> **原课件注**` 显式标出

> [!NOTE]
> 原目录中**不存在 `Lecture14`**，且存在**两份 `Lecture16`**，故分别命名为 `Lecture16A-Deep_Generative_Models_深度生成模型.md` 与 `Lecture16B-Recommender_Systems_推荐系统.md`。其中 `Lecture16B` 原课件采用 J. Leskovec 等 *Mining of Massive Datasets* (MMDS) 黑底黄字模板，已在文档头部如实注明。

---

## 全量课件导航表

| 讲次 | 中文 Markdown 文档 | 源 PDF 课件 | 页数 | 插图引用 | 期末考频参考 | 主要内容速览 |
| :---: | :--- | :--- | :---: | :---: | :---: | :--- |
| **L01** | [Lecture01-Linear_Regression_线性回归.md](Lecture01-Linear_Regression_线性回归.md) | [Lecture1-Linear Regression.pdf](../课件/苏勤亮PPT/Lecture1-Linear%20Regression.pdf) | 41 | 20 | ★★★ 必考核心 | 单/多特征线性回归、MSE、闭式解、梯度下降/SGD、学习率与等高线 |
| **L02** | [Lecture02-Linear_Classifiers_线性分类器.md](Lecture02-Linear_Classifiers_线性分类器.md) | [Lecture2-Linear Classifiers.pdf](../课件/苏勤亮PPT/Lecture2-Linear%20Classifiers.pdf) | 22 | 16 | ★★★ 必考核心 | Sigmoid、逻辑回归、交叉熵损失与梯度、决策边界、OvA 与 Softmax 多分类 |
| **L03** | [Lecture03-Probabilistic_Perspective_概率视角.md](Lecture03-Probabilistic_Perspective_概率视角.md) | [Lecture3-Probabilistic Perspective.pdf](../课件/苏勤亮PPT/Lecture3-Probabilistic%20Perspective.pdf) | 20 | 7 | ★★ 重点 | 一元/多元高斯、协方差矩阵、MLE 推导 MSE 与二元/多元交叉熵 |
| **L04** | [Lecture04-Non-linearization_Overfitting_Regularization_非线性化与过拟合正则化.md](Lecture04-Non-linearization_Overfitting_Regularization_非线性化与过拟合正则化.md) | [Lecture4-Model Non-linearization, Overfitting & Regularization.pdf](../课件/苏勤亮PPT/Lecture4-Model%20Non-linearization,%20Overfitting%20&%20Regularization.pdf) | 24 | 16 | ★★★ 必考核心 | 基函数非线性化、过拟合、留出法与 K 折交叉验证、AIC/BIC、L1/L2 正则化 |
| **L05** | [Lecture05-Support_Vector_Machine_支持向量机.md](Lecture05-Support_Vector_Machine_支持向量机.md) | [Lecture5-Support Vector Machine.pdf](../课件/苏勤亮PPT/Lecture5-Support%20Vector%20Machine.pdf) | 48 | 21 | ★★★ 必考核心 | 最大间隔分类器、拉格朗日对偶与 KKT、软间隔与松弛变量、核函数、合页损失对比 |
| **L06** | [Lecture06-Neural_Networks_神经网络.md](Lecture06-Neural_Networks_神经网络.md) | [Lecture6-Neural Networks.pdf](../课件/苏勤亮PPT/Lecture6-Neural%20Networks.pdf) | 46 | 48 | ★★ 重点 | 激活函数、前向/反向传播 (BP)、CNN/AlexNet、RNN/LSTM、Self-Attention |
| **L07** | [Lecture07-Optimization_and_Training_Techniques_优化与训练技巧.md](Lecture07-Optimization_and_Training_Techniques_优化与训练技巧.md) | [Lecture7-Optimization & Training Techniques.pdf](../课件/苏勤亮PPT/Lecture7-Optimization%20&%20Training%20Techniques.pdf) | 24 | 19 | ★★ 重点 | Momentum、RMSProp、Adam、初始化、Dropout、BatchNorm、超参数调优 |
| **L08** | [Lecture08-Decision_Trees_决策树.md](Lecture08-Decision_Trees_决策树.md) | [Lecture8-Decision Trees.pdf](../课件/苏勤亮PPT/Lecture8-Decision%20Trees.pdf) | 24 | 10 | ★★★ 必考核心 | 熵、条件熵、信息增益、ID3 建树例题（天气/电影数据集）、过拟合与剪枝 |
| **L09** | [Lecture09-Bagging_and_Boosting_集成学习.md](Lecture09-Bagging_and_Boosting_集成学习.md) | [Lecture9-Bagging & Boosting.pdf](../课件/苏勤亮PPT/Lecture9-Bagging%20&%20Boosting.pdf) | 20 | 10 | ★★★ 必考核心 | 集成学习思想、Bagging、随机森林、Boosting 与 AdaBoost 二维演练及指数损失 |
| **L10** | [Lecture10-Linear_Dimensionality_Reduction_PCA_主成分分析.md](Lecture10-Linear_Dimensionality_Reduction_PCA_主成分分析.md) | [Lecture10-Linear Dimensionality Reduction-PCA.pdf](../课件/苏勤亮PPT/Lecture10-Linear%20Dimensionality%20Reduction-PCA.pdf) | 31 | 21 | ★★★ 必考核心 | 最小化重构误差、最大化方差、SVD 三视角推导与证明、特征脸与图像压缩去噪 |
| **L11** | [Lecture11-Clustering_K-Means_K均值聚类.md](Lecture11-Clustering_K-Means_K均值聚类.md) | [Lecture11-Clustering-K-Means.pdf](../课件/苏勤亮PPT/Lecture11-Clustering-K-Means.pdf) | 18 | 18 | ★★★ 必考核心 | K-Means 目标函数、交替步骤、收敛性、K 选择（肘部法则）、初始化敏感与局限 |
| **L12** | [Lecture12-Latent-Variable_Models_隐变量模型.md](Lecture12-Latent-Variable_Models_隐变量模型.md) | [Lecture12-Latent-Variable Models.pdf](../课件/苏勤亮PPT/Lecture12-Latent-Variable%20Models.pdf) | 29 | 15 | ★★★ 必考核心 | 隐变量建模、GMM、因子分析/概率 PCA、SBN、LDA 盘符号与矩阵求导 |
| **L13** | [Lecture13-EM_Algorithm_EM算法.md](Lecture13-EM_Algorithm_EM算法.md) | [Lecture13-EM Algorithm.pdf](../课件/苏勤亮PPT/Lecture13-EM%20Algorithm.pdf) | 37 | 9 | ★★★ 必考核心 | KL 分解与下界 ELBO、E 步/M 步单调上升证明、GMM-EM 全推导、GEM/MCMC-EM/VB-EM |
| **L15** | [Lecture15-Representation_Learning_表征学习.md](Lecture15-Representation_Learning_表征学习.md) | [Lecture15-Representation Learning.pdf](../课件/苏勤亮PPT/Lecture15-Representation%20Learning.pdf) | 68 | 46 | ★ 拓展了解 | 自编码器、SimCLR/MoCo 对比学习与互信息、BOW/TF-IDF、Word2Vec、BERT 与微调 |
| **L16A** | [Lecture16A-Deep_Generative_Models_深度生成模型.md](Lecture16A-Deep_Generative_Models_深度生成模型.md) | [Lecture16-Deep Generative Models.pdf](../课件/苏勤亮PPT/Lecture16-Deep%20Generative%20Models.pdf) | 26 | 7 | ★ 拓展了解 | 深度生成模型、VB-EM、重参数化技巧、摊销推断、AE 与 VAE 架构对比 |
| **L16B** | [Lecture16B-Recommender_Systems_推荐系统.md](Lecture16B-Recommender_Systems_推荐系统.md) | [Lecture16-Recommender Systems.pdf](../课件/苏勤亮PPT/Lecture16-Recommender%20Systems.pdf) | 42 | 8 | ★★★ 必考核心 | 基于内容推荐、User-User / Item-Item 协同过滤、余弦/皮尔逊相似度、冷启动与矩阵分解 |
| **L17** | [Lecture17-Anomaly_Detection_异常检测.md](Lecture17-Anomaly_Detection_异常检测.md) | [Lecture17-Anomaly Detection.pdf](../课件/苏勤亮PPT/Lecture17-Anomaly%20Detection.pdf) | 43 | 33 | ★ 拓展了解 | KNN 距离法、KDE/高斯/GMM 密度法、自编码器重构、SVDD/Deep SVDD、ROC/PR/F1 |
| **L18** | [Lecture18-Multi-Modal_Learning_多模态学习与理解.md](Lecture18-Multi-Modal_Learning_多模态学习与理解.md) | [Lecture18-Multi-Modal Learning & Understanding.pdf](../课件/苏勤亮PPT/Lecture18-Multi-Modal%20Learning%20&%20Understanding.pdf) | 53 | 29 | ★ 拓展了解 | ViT、MAE 消融实验、CLIP 图文对比预训练、BLIP、BLIP-2 与 Q-Former |

> 注：`Lecture04` 与 `Lecture15` 各有 1 张图片在原课件不同页码被合理复用（`p11_poly_orders.png` 与 `p59_bert_sentence_pair`/`p59_bert_extract_emb.png`），因此总引用数为 `353`、磁盘唯一 PNG 数为 `351`。

---

## 推荐阅读与查看工具

- **Obsidian / Typora / VS Code Markdown Preview**：均可直接离线渲染 LaTeX 公式（KaTeX / MathJax）、原生表格与 `assets/` 相对路径插图。
- **期末冲刺顺序建议**：结合 [`../复习提纲/01_考点_往届期末考点与题型汇总.md`](../复习提纲/01_考点_往届期末考点与题型汇总.md)，优先精读 `L01` → `L02` → `L03` → `L04` → `L05 (SVM)` → `L08` → `L09` → `L10 (PCA)` → `L11 (K-Means)` → `L12` → `L13 (EM)` → `L16B (推荐系统)`，再快速过一遍 `L06`–`L07` 概念与优化器。
