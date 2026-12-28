# 《最优化理论》（2026 秋）课程 PPT Markdown 总索引

本目录由原课件目录 [`../课件/`](../课件) 中的全部 **6 份章节 PDF 课件（`opt_chapter1.pdf`–`opt_chapter6.pdf`，共 444 页）**，经 **逐页多模态视觉精读 + 高分辨率（250 DPI）插图裁剪** 完整结构化导出生成。整体排版约定参照 [`../../机器学习/笔记讲义/`](../../机器学习/笔记讲义/)。

- **原始 PDF 目录**：[`../课件/`](../课件)（完整保留、只读未改动）
- **配套复习资料**：[`../思维导图/00_考点映射与复习索引.md`](../思维导图/00_考点映射与复习索引.md)｜[`../作业与练习/2026秋作业/exercises.md`](../作业与练习/2026秋作业/exercises.md)｜[`../作业与练习/2026秋作业/solutions.md`](../作业与练习/2026秋作业/solutions.md)
- **导出规模**：`6` 份章节 Markdown（共 `8,626` 行 / `244,557` 字符）｜`444 / 444` 页全覆盖｜`46` 张唯一高清裁剪插图（`46` 处引用，`assets/ChapterXX/`）
- **层级与排版约定**：
  - 严格对齐原课件结构：`#` 章 → `##` 原课件 `§` 节 → `###` 帧主题（连续同主题页合并）→ `####` 定义 / 命题 / 引理 / 定理 / 证明 / 例题；
  - 统一使用 **PDF 实际页码** `[P.x]` 作为锚点（而非右下角 Beamer 帧号）；
  - 原课件数据/对比表转为原生 Markdown 表格；
  - 原课件笔误、排版截断或符号隐含条件统一以 `> **原课件注**` 显式标出；
  - 标题带 `*` 的非要求掌握内容**完整留档**，并在标题附加 `（不要求掌握）` 及 `> [!NOTE]` 提示块，便于复习时快速跳过或按需查阅。

> [!NOTE]
> `opt_chapter6.pdf` 当前仅包含第 6 章的 **第 2–14 / 127 帧**（无封面页，涵盖 `§ 随机梯度下降法` 前半部分），已在文档顶部显式标注 `[进行中]`，后续新课件发布后可继续增量补充。

---

## 全量章节导航表

| 章号 | Markdown 文档 | 源 PDF | 页数 | 插图数 | 节数 | `*` 页数 | 主要内容速览 |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **第 1 章** | [Chapter01-Convex_Sets_Functions_and_Optimization_凸集凸函数与凸优化.md](Chapter01-Convex_Sets_Functions_and_Optimization_凸集凸函数与凸优化.md) | [`opt_chapter1.pdf`](../课件/opt_chapter1.pdf) | 118 | 28 | 5 | 0 | 绪论、范数/梯度/Hessian/收敛速度、凸集与保凸运算、凸函数一/二阶条件与共轭函数、标准凸优化与 LP/QP/QCQP/SDP/多目标 |
| **第 2 章** | [Chapter02-Duality_Theory_对偶理论.md](Chapter02-Duality_Theory_对偶理论.md) | [`opt_chapter2.pdf`](../课件/opt_chapter2.pdf) | 60 | 4 | 4 | 0 | Lagrange 函数与对偶函数、弱/强对偶与 Slater 条件、几何/经济/多目标/鞍点解释、KKT 充要条件与注水算法 |
| **第 3 章** | [Chapter03-Unconstrained_Optimization_Algorithms_无约束优化算法.md](Chapter03-Unconstrained_Optimization_Algorithms_无约束优化算法.md) | [`opt_chapter3.pdf`](../课件/opt_chapter3.pdf) | 76 | 10 | 4 | **4** | 精确与非精确线搜索（Armijo/Goldstein/Wolfe/Grippo）、L-光滑与 GD 线性收敛、次梯度/坐标下降/PGM/Nesterov/PPA、Newton 与拟牛顿法 |
| **第 4 章** | [Chapter04-Constrained_Optimization_Algorithms_约束优化算法.md](Chapter04-Constrained_Optimization_Algorithms_约束优化算法.md) | [`opt_chapter4.pdf`](../课件/opt_chapter4.pdf) | 67 | 2 | 6 | **26** | 二次罚函数法、增广拉格朗日乘子法（ALM/基追踪）、ADMM（原/对偶 LASSO）、分布式优化、*内点法*、*熵正则化最优传输/Sinkhorn* |
| **第 5 章** | [Chapter05-Stochastic_Optimization_Algorithms_随机优化算法.md](Chapter05-Stochastic_Optimization_Algorithms_随机优化算法.md) | [`opt_chapter5.pdf`](../课件/opt_chapter5.pdf) | 109 | 2 | 6 | 0 | 典型应用场景、SAA/SA 与 oracle 复杂度、随机性来源、发展脉络、条件期望/四大集中不等式/鞅/Robbins–Siegmund、偏差–方差与方差缩减 |
| **第 6 章** | [Chapter06-Stochastic_First_Order_Algorithms_随机一阶优化算法.md](Chapter06-Stochastic_First_Order_Algorithms_随机一阶优化算法.md) | [`opt_chapter6.pdf`](../课件/opt_chapter6.pdf) | 14 | 0 | 1（进行中） | 0 | 统一记号、SGD 框架与基本假设、二阶矩恒等式、光滑性下降引理、单步递推与随机输出保证 |

> 插图磁盘分布：`assets/Chapter01/`（28 张）、`assets/Chapter02/`（4 张）、`assets/Chapter03/`（10 张）、`assets/Chapter04/`（2 张）、`assets/Chapter05/`（2 张）；第 6 章原课件无非文本示意图，故无 `assets/Chapter06/`。

---

## 原课件标 `*`（不要求掌握）内容一览

期末复习时可优先跳过以下 **30 页** 带 `*` 内容：

| 章节 | 小节 / 标题 | 原 PDF 页码 | 所在文档 |
| :---: | :--- | :---: | :--- |
| 第 3 章 | `* 精确线搜索：二分法` | `[P.6]` | [Chapter03](Chapter03-Unconstrained_Optimization_Algorithms_无约束优化算法.md) |
| 第 3 章 | `* 精确线搜索：黄金分割法` | `[P.7]` | [Chapter03](Chapter03-Unconstrained_Optimization_Algorithms_无约束优化算法.md) |
| 第 3 章 | `*Nesterov 第二加速方法`（课件另注“只作简单了解”） | `[P.63]` | [Chapter03](Chapter03-Unconstrained_Optimization_Algorithms_无约束优化算法.md) |
| 第 3 章 | `*Nesterov 第三加速方法`（课件另注“只作简单了解”） | `[P.64]` | [Chapter03](Chapter03-Unconstrained_Optimization_Algorithms_无约束优化算法.md) |
| 第 4 章 | `* 一般约束问题的 ALM` | `[P.17-22]` | [Chapter04](Chapter04-Constrained_Optimization_Algorithms_约束优化算法.md) |
| 第 4 章 | `* 与邻近点算法的联系` | `[P.23-26]` | [Chapter04](Chapter04-Constrained_Optimization_Algorithms_约束优化算法.md) |
| 第 4 章 | `五、扩展：线性规划内点法简介`（全部内容页 `*`） | `[P.50-59]` | [Chapter04](Chapter04-Constrained_Optimization_Algorithms_约束优化算法.md) |
| 第 4 章 | `六、扩展：对偶算法在最优传输上的应用`（全部内容页 `*`） | `[P.60-67]` | [Chapter04](Chapter04-Constrained_Optimization_Algorithms_约束优化算法.md) |

---

## 推荐阅读与查看工具

- **Obsidian / Typora / VS Code Markdown Preview**：均可直接离线渲染 LaTeX 公式（KaTeX / MathJax）、原生表格、`> [!NOTE]` 提示块与 `assets/` 相对路径插图。
- **高效复习闭环**：配合 [`../思维导图/00_考点映射与复习索引.md`](../思维导图/00_考点映射与复习索引.md) 定位五大高频真题模块与 `[习题1.1–5.4]`，回查本目录对应章节的完整推导与证明，并用 `[P.x]` 快速跳转回原始 PDF。
