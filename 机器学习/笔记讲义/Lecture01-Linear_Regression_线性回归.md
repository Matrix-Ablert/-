# Lecture 01：线性回归 (Linear Regression)

> **课程信息**：中山大学《机器学习》（Machine Learning）｜授课教师：苏勤亮（Qinliang Su）｜原课件：[`Lecture1-Linear Regression.pdf`](../课件/苏勤亮PPT/Lecture1-Linear%20Regression.pdf)｜日期：`2024-09-12`（原课件：`9/12/24`）｜总页数：`41` 页

## 课程大纲 (Outline) `[P.1-2]`

1. 引言 (Introduction)
2. 单特征情形 (Single Feature Case)
3. 多特征情形 (Multiple Features Case)
4. 数值优化 (Numerical Optimization)

---

## 一、引言 (Introduction) `[P.3]`

### 1.1 什么是回归与线性回归 `[P.3-5]`

- **回归 (Regression)**：根据给定的**特征 (Feature)**，预测所关注变量（目标变量）的连续取值。`[P.3]`
- **示例：房价预测 (House Price Prediction)** `[P.3]`

下表列出了四个输入特征——1）面积（size）；2）卧室数（# bedrooms）；3）楼层数（# floors）；4）房龄（# years）——以及待预测的目标变量 **Price (\$1000)**（标注为关注变量 *Interest variable*）：

| Size (feet) ($x_1$) | # bedrooms ($x_2$) | # floors ($x_3$) | # years (Ages) ($x_4$) | Price (\$1000) ($y$) |
| :---: | :---: | :---: | :---: | :---: |
| 2104 | 5 | 1 | 45 | 460 |
| 1416 | 3 | 2 | 40 | 232 |
| 1534 | 3 | 2 | 30 | 315 |
| 852 | 2 | 1 | 36 | 178 |
| $\dots$ | $\dots$ | $\dots$ | $\dots$ | $\dots$ |

> **原课件注**：[P.3]、[P.5]、[P.7]、[P.14]、[P.16] 与 [P.17] 表格表头均写作 `Size (feet)`，后续 [P.28-36] 拟合图横轴标注为 `Size (feet²)`，实际物理单位应为平方英尺。

- 从数学角度看，回归旨在学习一个函数 $f(\cdot)$，用来刻画输入数据 $x$ 与输出值 $y$ 之间的关系：`[P.4]`

$$
\hat{y} = f(x_1, x_2, x_3, x_4)
$$

- **线性回归 (Linear Regression)**：将函数族 $f(\cdot)$ 限制为**线性形式 (linear-form)**，即：`[P.4]`

$$
f(x_1, x_2, \dots, x_m) = w_0 + w_1 x_1 + w_2 x_2 + \dots + w_m x_m
$$

  - $w_k$：模型参数（其中 $w_0$ 为截距项/偏置项，原课件以红色标出强调）
  - $m$：特征数量

- **优化目标 (Objective)**：寻找一组参数 $\{w_k\}_{k=0}^m$，使得模型预测值 `[P.5]`

$$
\hat{y} = f(x_1, x_2, \dots, x_m)
$$

  对于训练集中的**所有数据样本**，都**尽可能接近**其**真实值 (Ground-truth)** $y$。

> **原课件注**：[P.5] 原文写作 $\{w_k\}_{k=1}^m$，漏写了截距参数 $w_0$；结合 [P.4] 的模型定义，完整参数集合应为 $\{w_k\}_{k=0}^m$。

下表展示训练数据集的样本组织方式（原课件以红框高亮了 `Sample 1` 一整行）：`[P.5]`

| 样本编号 | Size (feet) ($x_1$) | # bedrooms ($x_2$) | # floors ($x_3$) | # years (Ages) ($x_4$) | Price (\$1000) ($y$) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **Sample 1（高亮）** | **2104** | **5** | **1** | **45** | **460** |
| Sample 2 | 1416 | 3 | 2 | 40 | 232 |
| Sample 3 | 1534 | 3 | 2 | 30 | 315 |
| Sample 4 | 852 | 2 | 1 | 36 | 178 |
| $\dots$ | $\dots$ | $\dots$ | $\dots$ | $\dots$ | $\dots$ |

---

## 二、单特征情形 (Single Feature Case) `[P.6]`

### 2.1 模型 (Model) `[P.7-8]`

- 为简化起见，首先只考虑**一个特征**，例如**房屋面积 (house size)**。`[P.7]`

| Size (feet) ($x$) | Price (\$1000) ($y$) |
| :---: | :---: |
| 2104 | 460 |
| 1416 | 232 |
| 852 | 178 |
| $\dots$ | $\dots$ |

- 将 $(x, y)$ 数据对绘制在二维平面上：`[P.7]`

![房屋面积与房价的散点图](assets/Lecture01/p07_scatter.png)
*图：单特征房价预测数据集散点图，横轴为房屋面积 $x$，纵轴为价格 $y$（单位：千美元） `[P.7]`*

- 此时预测函数退化为：`[P.8]`

$$
f(x) = w_0 + w_1 x
$$

- 对于不同的 $w_0$ 和 $w_1$，函数 $f(x)$ 代表平面上不同的直线。目标是找到合适的 $w_0$ 和 $w_1$，使**该直线尽可能贴合**所有给定 $x$ 对应的真实值 $y$。`[P.8]`

![不同参数对应的拟合直线](assets/Lecture01/p08_fitted_lines.png)
*图：不同 $(w_0, w_1)$ 取值下 $f(x)=w_0+w_1 x$ 对应的三条候选拟合直线（紫线、绿线与红线） `[P.8]`*

### 2.2 代价函数 / 损失函数 (Cost / Loss Function) `[P.9-12]`

- 从数学上看，拟合目标可以表述为最小化**代价函数 / 损失函数 (Cost / Loss function)**（即均方误差形式）：`[P.9]`

$$
L(w_0, w_1) = \frac{1}{n} \sum_{i=1}^{n} \bigl(f(x^{(i)}) - y^{(i)}\bigr)^2
$$

  其中 $x^{(i)}$ 和 $y^{(i)}$ 分别表示第 $i$ 个训练样本的特征值与目标值，$n$ 为训练样本总数。

![预测值与真实值间的误差示意图](assets/Lecture01/p09_error_illustration.png)
*图：预测直线与真实样本点（橙色叉号）之间的纵向误差（红色线段，右侧大括号标注为 error） `[P.9]`*

- 将 $f(x^{(i)}) = w_0 + w_1 x^{(i)}$ 代入 $L(w_0, w_1)$ 得：`[P.10]`

$$
L(w_0, w_1) = \frac{1}{n} \sum_{i=1}^{n} \bigl(w_0 + w_1 x^{(i)} - y^{(i)}\bigr)^2
$$

- **备注 (Remark)**：为了更直观地理解该代价函数，先**令 $w_0 = 0$** 进行简化（即直线强制经过原点）。`[P.10]`

![令截距为0时不同斜率的过原点直线](assets/Lecture01/p10_lines_through_origin.png)
*图：固定 $w_0 = 0$ 时，不同斜率 $w_1$ 对应的过原点直线与样本点 $(1,1), (2,2), (3,3)$ 的拟合情况 `[P.10]`*

- 此时代价函数变为：`[P.10]`

$$
L(w_1) = \overline{x^2}\,w_1^2 - 2\overline{xy}\,w_1 + \overline{y^2}
$$

  其中：

$$
\overline{x^2} = \frac{\sum_{i=1}^{n} (x^{(i)})^2}{n}, \qquad \overline{xy} = \frac{\sum_{i=1}^{n} x^{(i)} y^{(i)}}{n}, \qquad \overline{y^2} = \frac{\sum_{i=1}^{n} (y^{(i)})^2}{n}
$$

- 该代价函数关于 $w_1$ 是一个**二次函数 (quadratic function)**，在 $w_1 = \dfrac{\overline{xy}}{\overline{x^2}}$ 处取得最小值。`[P.11]`

![一维代价函数抛物线图](assets/Lecture01/p11_loss_1d.png)
*图：简化情形（$w_0 = 0$）下的二次代价函数 $L(w_1)$ 曲线，蓝色竖线标示极小值点 $w_1 = \overline{xy}/\overline{x^2}$ `[P.11]`*

- 若同时考虑 $w_0$，代价函数 $L(w_0, w_1)$ 依然是二次函数，但变为**二维**（呈现碗状凸曲面）。`[P.11]`

![二维代价函数三维曲面图](assets/Lecture01/p11_loss_3d.png)
*图：同时考虑 $w_0$ 与 $w_1$ 时，代价函数 $L(w_0, w_1)$ 的三维抛物面形态 `[P.11]`*

#### 单特征闭式解推导 `[P.12]`

对 $L(w_0, w_1) = \dfrac{1}{n} \sum_{i=1}^{n} \bigl(w_0 + w_1 x^{(i)} - y^{(i)}\bigr)^2$ 分别求偏导并令其为零，即可求得最优的 $w_0$ 与 $w_1$：

$$
\frac{\partial L}{\partial w_0} = \frac{2}{n} \sum_{i=1}^{n} \bigl(w_0 + w_1 x^{(i)} - y^{(i)}\bigr) = 0
$$

$$
\frac{\partial L}{\partial w_1} = \frac{2}{n} \sum_{i=1}^{n} \bigl(w_0 + w_1 x^{(i)} - y^{(i)}\bigr) x^{(i)} = 0
$$

求解上述线性方程组，可得到最优参数（**闭式解 / 解析解, Closed-form solution**）：

$$
w_0 = \frac{\overline{xy}\,\bar{x} - \overline{x^2}\,\bar{y}}{\bar{x}^2 - \overline{x^2}}, \qquad w_1 = \frac{\bar{x}\bar{y} - \overline{xy}}{\bar{x}^2 - \overline{x^2}}
$$

> **提示**：务必区分 $\overline{x^2} = \frac{1}{n}\sum_{i=1}^{n} (x^{(i)})^2$（**平方的均值**）与 $\bar{x}^2 = \bigl(\frac{1}{n}\sum_{i=1}^{n} x^{(i)}\bigr)^2$（**均值的平方**）。上述分式在分母非零（即样本特征取值不全相同）时唯一确定；分子分母同乘 $-1$ 等价于 $w_1 = \frac{\overline{xy} - \bar{x}\bar{y}}{\overline{x^2} - \bar{x}^2}$、$w_0 = \bar{y} - w_1 \bar{x}$。

---

## 三、多特征情形 (Multiple Features Case) `[P.13]`

### 3.1 从单特征到多特征与矩阵形式 `[P.14-15]`

- 训练数据从单特征扩展至多特征（原课件以箭头示意第 2 个样本从 `(1416) → 232` 扩展为 `(1416, 3, 2, 40) → 232`）：`[P.14]`

**单特征训练表：**

| Size (feet) ($x$) | Price (\$1000) ($y$) |
| :---: | :---: |
| 2104 | 460 |
| **1416** | **232** |
| 1534 | 315 |
| 852 | 178 |
| $\dots$ | $\dots$ |

**多特征训练表：**

| Size (feet) ($x_1$) | # bedrooms ($x_2$) | # floors ($x_3$) | # years (Ages) ($x_4$) | Price (\$1000) ($y$) |
| :---: | :---: | :---: | :---: | :---: |
| 2104 | 5 | 1 | 45 | 460 |
| **1416** | **3** | **2** | **40** | **232** |
| 1534 | 3 | 2 | 30 | 315 |
| 852 | 2 | 1 | 36 | 178 |
| $\dots$ | $\dots$ | $\dots$ | $\dots$ | $\dots$ |

- 一般线性回归的标量形式为：`[P.15]`

$$
f(x_1, x_2, \dots, x_m) = w_0 + w_1 x_1 + w_2 x_2 + \dots + w_m x_m
$$

  其中 $x_i$ 表示第 $i$ 个特征。

- 标量形式书写繁琐，改写为**矩阵形式**可得：`[P.15]`

$$
f(\boldsymbol{x}) = \boldsymbol{x}\boldsymbol{w}
$$

  - $\boldsymbol{x} = [1, x_1, x_2, \dots, x_m]$ 为特征**行向量**；
  - $\boldsymbol{w} = [w_0, w_1, w_2, \dots, w_m]^T$ 为参数**列向量**。

> **核心结论**：通过将 $\boldsymbol{x}$ 的第一个元素固定设为 $1$，偏置项 $w_0$ 即可与其他参数 $w_k$ 以**完全相同的方式**统一处理。`[P.15]`

### 3.2 代价函数 (Cost Function) 与正规方程闭式解 `[P.16-18]`

- 优化目标依然是寻找 $\boldsymbol{w}$，使预测值 $f(\boldsymbol{x}^{(i)}) = \boldsymbol{x}^{(i)}\boldsymbol{w}$ 接近真实值 $y^{(i)}$（其中 $\boldsymbol{x}^{(i)}$ 和 $y^{(i)}$ 为第 $i$ 个特征向量与目标值；原课件再次以红框高亮第 2 个样本 `1416, 3, 2, 40 → 232`）。由此代价函数可表示为：`[P.16]`

$$
L(\boldsymbol{w}) = \frac{1}{n} \sum_{i=1}^{n} \bigl(\boldsymbol{x}^{(i)}\boldsymbol{w} - y^{(i)}\bigr)^2
$$

- 将所有样本堆叠起来，代价函数可进一步写成矩阵范数形式：`[P.17]`

$$
L(\boldsymbol{w}) = \frac{1}{n} \|\boldsymbol{X}\boldsymbol{w} - \boldsymbol{y}\|^2
$$

  其中特征矩阵 $\boldsymbol{X}$ 定义为：

$$
\boldsymbol{X} \triangleq \begin{bmatrix} \boldsymbol{x}^{(1)} \\ \vdots \\ \boldsymbol{x}^{(n)} \end{bmatrix}
$$

  下表直观展示了左侧新增恒为 $1$ 的列 $x_0$ 后组成的矩阵 $\boldsymbol{X}$（前 5 列），以及右侧构成的目标列向量 $\boldsymbol{y}$（第 6 列）：`[P.17]`

| $x_0$（$\boldsymbol{X}$ 第 1 列） | Size (feet) ($x_1$) | # bedrooms ($x_2$) | # floors ($x_3$) | # years (Ages) ($x_4$) | Price (\$1000) ($y$，向量 $\boldsymbol{y}$) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 2104 | 5 | 1 | 45 | 460 |
| 1 | 1416 | 3 | 2 | 40 | 232 |
| 1 | 1534 | 3 | 2 | 30 | 315 |
| 1 | 852 | 2 | 1 | 36 | 178 |
| 1 | $\dots$ | $\dots$ | $\dots$ | $\dots$ | $\dots$ |

- 代价函数关于 $\boldsymbol{w}$ 的梯度为：`[P.18]`

$$
\frac{\partial L(\boldsymbol{w})}{\partial \boldsymbol{w}} = \frac{2}{n} \boldsymbol{X}^T (\boldsymbol{X}\boldsymbol{w} - \boldsymbol{y})
$$

- 由于 $L(\boldsymbol{w})$ 是**凸函数 (convex function)**，可通过令梯度为零求得全局最优点：`[P.18]`

$$
\frac{\partial L(\boldsymbol{w})}{\partial \boldsymbol{w}} = \frac{2}{n} \boldsymbol{X}^T (\boldsymbol{X}\boldsymbol{w} - \boldsymbol{y}) = \boldsymbol{0}
$$

- 解此方程（假设 $\boldsymbol{X}^T \boldsymbol{X}$ 可逆）即得闭式解：`[P.18]`

$$
\boldsymbol{w}^* = (\boldsymbol{X}^T \boldsymbol{X})^{-1} \boldsymbol{X}^T \boldsymbol{y}
$$

- 可以验证，当特征数量为 $1$ 时，上述结果精确退化为单特征情形的解析解：`[P.18]`

$$
w_0 = \frac{\overline{xy}\,\bar{x} - \overline{x^2}\,\bar{y}}{\bar{x}^2 - \overline{x^2}}, \qquad w_1 = \frac{\bar{x}\bar{y} - \overline{xy}}{\bar{x}^2 - \overline{x^2}}
$$

### 3.3 补充：函数对向量或矩阵的梯度 `[P.19-20]`

- **标量函数 $L(\cdot)$ 对向量或矩阵求导的定义** `[P.19]`

$$
\frac{\partial L(\boldsymbol{w})}{\partial \boldsymbol{w}} \triangleq \begin{bmatrix} \dfrac{\partial L(\boldsymbol{w})}{\partial w_1} \\ \vdots \\ \dfrac{\partial L(\boldsymbol{w})}{\partial w_m} \end{bmatrix}, \qquad \frac{\partial L(\boldsymbol{X})}{\partial \boldsymbol{X}} \triangleq \begin{bmatrix} \dfrac{\partial L(\boldsymbol{X})}{\partial x_{11}} & \cdots & \dfrac{\partial L(\boldsymbol{X})}{\partial x_{1m}} \\ \vdots & \ddots & \vdots \\ \dfrac{\partial L(\boldsymbol{X})}{\partial x_{m1}} & \cdots & \dfrac{\partial L(\boldsymbol{X})}{\partial x_{mm}} \end{bmatrix}
$$

> **核心结论**：对向量或矩阵求梯度，本质上只是**函数关于每一个元素偏导数的紧凑记号**。`[P.19]`

- 此处 $L(\cdot)$ 可以是任意标量函数，例如范数平方 $\|\cdot\|^2$、元素求和 $\sum_{i=1}^m w_i$、矩阵迹 $\operatorname{trace}(\cdot)$、矩阵行列式 $\det(\cdot)$ 等。两个常用结果：`[P.19]`

$$
\frac{\partial \|\boldsymbol{w}\|^2}{\partial \boldsymbol{w}} = 2\boldsymbol{w}, \qquad \frac{\partial \|\boldsymbol{X}\boldsymbol{w} - \boldsymbol{y}\|^2}{\partial (\boldsymbol{X}\boldsymbol{w} - \boldsymbol{y})} = 2(\boldsymbol{X}\boldsymbol{w} - \boldsymbol{y})
$$

> **原课件注**：[P.19] 以一般 $m$ 维向量 $\boldsymbol{w} = [w_1, \dots, w_m]^T$ 与 $m \times m$ 方阵 $\boldsymbol{X}$ 为例演示记号规则；在包含截距项的线性回归中，$\boldsymbol{w}$ 实际维度为 $m+1$（下标从 $0$ 到 $m$）。

- **行向量值函数 $\boldsymbol{L}(\cdot) = [L_1(\boldsymbol{w}), \dots, L_p(\boldsymbol{w})]$ 对向量求导** `[P.20]`

$$
\frac{\partial \boldsymbol{L}(\boldsymbol{w})}{\partial \boldsymbol{w}} \triangleq \begin{bmatrix} \dfrac{\partial L_1(\boldsymbol{w})}{\partial \boldsymbol{w}} & \cdots & \dfrac{\partial L_p(\boldsymbol{w})}{\partial \boldsymbol{w}} \end{bmatrix} = \begin{bmatrix} \dfrac{\partial L_1(\boldsymbol{w})}{\partial w_1} & \cdots & \dfrac{\partial L_p(\boldsymbol{w})}{\partial w_1} \\ \vdots & \ddots & \vdots \\ \dfrac{\partial L_1(\boldsymbol{w})}{\partial w_m} & \cdots & \dfrac{\partial L_p(\boldsymbol{w})}{\partial w_m} \end{bmatrix}
$$

> **核心结论**：这同样只是紧凑记号（对应矩阵微积分中的分母布局）。`[P.20]`

- 结合**链式法则 (chain rule)**，即可推导出损失函数对 $\boldsymbol{w}$ 的梯度：`[P.20]`

$$
\frac{\partial \|\boldsymbol{X}\boldsymbol{w} - \boldsymbol{y}\|^2}{\partial \boldsymbol{w}} = \frac{\partial (\boldsymbol{X}\boldsymbol{w} - \boldsymbol{y})^T}{\partial \boldsymbol{w}} \frac{\partial \|\boldsymbol{X}\boldsymbol{w} - \boldsymbol{y}\|^2}{\partial (\boldsymbol{X}\boldsymbol{w} - \boldsymbol{y})} = 2\boldsymbol{X}^T (\boldsymbol{X}\boldsymbol{w} - \boldsymbol{y})
$$

### 3.4 几何解释 (Geometric Interpretation) `[P.21]`

- 由最优性条件 $\boldsymbol{X}^T (\boldsymbol{X}\boldsymbol{w}^* - \boldsymbol{y}) = \boldsymbol{0}$ 可知，残差向量正交于 $\boldsymbol{X}$ 的所有列向量，即：`[P.21]`

$$
\boldsymbol{y} - \boldsymbol{X}\boldsymbol{w}^* \perp \operatorname{span}(\boldsymbol{X})
$$

- 该结果表明：$\boldsymbol{X}\boldsymbol{w}^*$ 可以理解为 **$\boldsymbol{y}$ 在由 $\boldsymbol{X}$ 的列张成的子空间 $\operatorname{span}(\boldsymbol{X})$ 上的正交投影 (projection)**。`[P.21]`

![线性回归最小二乘解的几何投影解释](assets/Lecture01/p21_geometric_projection.png)
*图：最小二乘解的几何解释，其中 $\boldsymbol{X}[:,1]$ 与 $\boldsymbol{X}[:,2]$ 表示 $\boldsymbol{X}$ 的两列，蓝色残差向量 $\boldsymbol{y} - \boldsymbol{X}\boldsymbol{w}^*$ 垂直于平面 $\operatorname{span}(\boldsymbol{X})$ `[P.21]`*

---

## 四、数值优化 (Numerical Optimization) `[P.22]`

### 4.1 梯度下降 (Gradient Descent) `[P.23-27]`

- 闭式解**并不总是存在**，或者直接计算闭式表达式的**代价过高**（如大规模高维矩阵求逆）。此时可以转向数值优化方法，例如**梯度下降 (Gradient Descent)**：`[P.23]`

$$
\boldsymbol{w}^{(t+1)} = \boldsymbol{w}^{(t)} - r \cdot \left.\frac{\partial L(\boldsymbol{w})}{\partial \boldsymbol{w}}\right|_{\boldsymbol{w}=\boldsymbol{w}^{(t)}}
$$

  - $r$：**学习率 / 步长 (Learning rate / Step size)**

> **原课件注**：[P.23] 英文原文拼作 "Close-form solutions"，规范写法为 "Closed-form solutions"；下方配图采用一般的非凸多峰三维曲面来直观演示梯度下降的下降路径（不同于线性回归自身的二次凸碗状曲面）。

![一般三维损失曲面上的梯度下降路径示意](assets/Lecture01/p23_gd_surface_3d.png)
*图：梯度下降在三维曲面 $L(w_0, w_1)$ 上的迭代轨迹示意（黑色星标为各步位置） `[P.23]`*

- **以单特征且令 $w_0 = 0$ 为例**，损失函数为：`[P.24]`

$$
L(w_1) = \frac{1}{n} \sum_{i=1}^{n} \bigl(w_1 x^{(i)} - y^{(i)}\bigr)^2
$$

  参数 $w_1$ 的迭代更新式为：

$$
w_1^{(t+1)} = w_1^{(t)} - r \cdot \left.\frac{\partial L(w_1)}{\partial w_1}\right|_{w_1 = w_1^{(t)}}
$$

![导数为正时梯度下降向左移动](assets/Lecture01/p24_gd_step_pos_slope.png)
*图：当 $w_1^{(t)}$ 位于最优点右侧时，切线斜率（导数）为正，减去正数后参数向左移向极小值 `[P.24]`*

![导数为负时梯度下降向右移动](assets/Lecture01/p24_gd_step_neg_slope.png)
*图：当 $w_1^{(t)}$ 位于最优点左侧时，切线斜率（导数）为负，减去负数后参数向右移向极小值 `[P.24]`*

- **适当的学习率**：采用合适的学习率时，模型参数逐步迭代并最终收敛到最优点。随着不断逼近最优点，梯度会越来越小，因此**即使学习率固定不变**，只要其取值设置合理，每步更新间隔也会随迭代进行而**趋近于 $0$**。`[P.25]`

![适当学习率下的梯度下降收敛轨迹](assets/Lecture01/p25_gd_converge.png)
*图：学习率合适时，红点从右侧出发沿曲线步长逐渐缩小并稳定收敛至极小值 `[P.25]`*

- **学习率选择不当的影响**：选择恰当的学习率非常重要。`[P.26]`
  - 若学习率**过小**，收敛速度会**非常缓慢**。
  - 若学习率**过大**，迭代过程可能越过极小值反复震荡，甚至**发散 (diverge)**。

![学习率过小时收敛缓慢](assets/Lecture01/p26_gd_lr_small.png)
*图：学习率过小，参数点密集堆积，需要大量迭代才能逼近极小值 `[P.26]`*

![学习率过大时震荡发散](assets/Lecture01/p26_gd_lr_large.png)
*图：学习率过大，参数在抛物线两侧大幅来回跳跃并逐步远离极小值 `[P.26]`*

- **双参数 $(w_0, w_1)$ 同时更新**：考虑同时含有 $w_0$ 与 $w_1$ 的情形，二者在每一步基于当前点 $(w_0^{(t)}, w_1^{(t)})$ 处计算的偏导数同步更新：`[P.27]`

$$
w_0^{(t+1)} = w_0^{(t)} - r \cdot \left.\frac{\partial L(w_0, w_1)}{\partial w_0}\right|_{w_0 = w_0^{(t)},\, w_1 = w_1^{(t)}}
$$

$$
w_1^{(t+1)} = w_1^{(t)} - r \cdot \left.\frac{\partial L(w_0, w_1)}{\partial w_1}\right|_{w_0 = w_0^{(t)},\, w_1 = w_1^{(t)}}
$$

![二维二次损失曲面上的梯度下降轨迹](assets/Lecture01/p27_gd_quadratic_3d.png)
*图：同时更新 $(w_0, w_1)$ 时，梯度下降沿二次碗状损失曲面逐级下降至谷底 `[P.27]`*

### 4.2 拟合直线与等高线轨迹动态演示 `[P.28-36]`

原课件第 28–36 页通过连续 9 步迭代动画，左侧同步展示当前假设直线 $f(x) = w_0^{(t)} + w_1^{(t)} x$ 对房价训练数据的拟合效果，右侧展示损失函数 $L(w_0, w_1)$ 的等高线以及参数轨迹 $\bigl((w_0^{(t)}, w_1^{(t)})\bigr)$。下表梳理了全部 9 步的演变过程：

| 页码 | 轨迹点数 | 拟合直线形态（左图） | 等高线轨迹位置（右图） |
| :---: | :---: | :--- | :--- |
| `[P.28]` | 1（初始） | 斜率为负，远高于左侧低价样本、穿过右侧部分高价样本 | 位于外围椭圆形等高线处（图中纵轴约 $-0.1$，横轴约 $900$） |
| `[P.29]` | 2 | 直线整体小幅下移，仍为负斜率 | 参数向左下方略微移动进入更内层等高线 |
| `[P.30]` | 3 | 直线继续下移并逆时针旋转，穿过散点团中部 | 继续沿等高线谷地向左移动 |
| `[P.31]` | 4 | 负斜率明显变缓，靠近散点云中心区域 | 轨迹出现明显转折，开始向内层中心折返推进 |
| `[P.32]` | 5 | 负斜率进一步减小，左侧抬升、右侧继续抬高 | 沿椭圆形等高线法向稳步向中心靠拢 |
| `[P.33]` | 6 | 直线几乎转为**水平**（斜率接近 $0$，高度约 $360$） | 轨迹点穿越图中纵轴 $0$ 附近（横轴约 $360$） |
| `[P.34]` | 7 | 直线首次转为**正斜率**，开始吻合面积越大价格越高的趋势 | 越过纵轴 $0$ 线进入正值区域，继续逼近椭圆中心 |
| `[P.35]` | 8 | 正斜率增大，拟合直线穿过大部分样本点核心区域 | 进入靠内层的蓝色椭圆等高线 |
| `[P.36]` | 9 | 正斜率与整体散点走势高度一致，拟合效果显著提升 | 非常接近椭圆形等高线中心（全局最优解附近） |

> **原课件注**：[P.28-36] 右侧等高线图存在**坐标轴标签对调**：纵轴标注为 $w_0$（范围 $[-0.5, 0.5]$），横轴标注为 $w_1$（范围 $[-1000, 2000]$）。对照左侧房价直线 $f(x) = w_0 + w_1 x$ 可直接核验——例如 [P.28] 直线斜率约 $-0.1$、截距约 $900$，[P.33] 水平直线斜率约 $0$、截距约 $360$，[P.36] 直线斜率约 $+0.13$、截距约 $90$。因此，右侧等高线图的**纵轴实际对应斜率 $w_1$，横轴实际对应截距 $w_0$**。

以下展示第 1、4、6、9 步四个关键帧：

![梯度下降演示第1步](assets/Lecture01/p28_gd_contour_step1.png)
*图：迭代第 1 步（初始点）的当前假设直线与等高线位置 `[P.28]`*

![梯度下降演示第4步](assets/Lecture01/p31_gd_contour_step4.png)
*图：迭代第 4 步，轨迹转折并开始沿等高线谷地向中心推进 `[P.31]`*

![梯度下降演示第6步](assets/Lecture01/p33_gd_contour_step6.png)
*图：迭代第 6 步，拟合直线过渡至几乎水平（斜率接近 0） `[P.33]`*

![梯度下降演示第9步](assets/Lecture01/p36_gd_contour_step9.png)
*图：迭代第 9 步，拟合直线已较好贴合训练数据，轨迹逼近等高线中心 `[P.36]`*

### 4.3 随机梯度下降 (Stochastic Gradient Descent, SGD) `[P.37-39]`

- 全量梯度下降（GD）算法需要在**每一次迭代**计算损失函数关于参数 $\boldsymbol{w}$ 的梯度。一般而言，该梯度具有如下求和形式：`[P.37]`

$$
\frac{\partial L(\boldsymbol{w})}{\partial \boldsymbol{w}} = \frac{1}{n} \sum_{i=1}^{n} \frac{\partial \ell(\boldsymbol{w}, \boldsymbol{x}^{(i)}, y^{(i)})}{\partial \boldsymbol{w}}
$$

  即每次迭代都必须在训练集的**全部数据样本**上计算梯度。

> **核心结论**：对于大规模数据集，全量计算梯度的复杂度极高。因此可仅使用数据集的一小部分（即**小批量, mini-batch**）来估计真实梯度 $\dfrac{\partial L(\boldsymbol{w})}{\partial \boldsymbol{w}}$。`[P.37]`

- **如何获取小批量 (mini-batch)？** `[P.38]`
  - **重新洗牌 (Reshuffling)**
  - **分段切分 (Segmenting)**

![mini-batch重排与切分示意图](assets/Lecture01/p38_minibatch_segment.png)
*图：将长度为 $10$ 的洗牌后序列按 `batchSize = 4` 切分为第 1 批（索引 `[0]..[3]`）、第 2 批（索引 `[4]..[7]`）与剩余样本 `leftovers`（索引 `[8]..[9]`） `[P.38]`*

- **参数更新公式**：其中 $\mathcal{B}_t$ 表示第 $t$ 次迭代选取的 mini-batch，小批量平均梯度是真实梯度的一个**带噪估计 (noisy estimate)**：`[P.38]`

$$
\boldsymbol{w}^{(t+1)} = \boldsymbol{w}^{(t)} - r \cdot \left.\frac{1}{|\mathcal{B}_t|} \sum_{i \in \mathcal{B}_t} \frac{\partial \ell(\boldsymbol{w}, \boldsymbol{x}^{(i)}, y^{(i)})}{\partial \boldsymbol{w}}\right|_{\boldsymbol{w}=\boldsymbol{w}^{(t)}}
$$

> **原课件注**：[P.38] 原课件更新公式中误将**减号**写成了**加号**（原文作 $\boldsymbol{w}^{(t+1)} = \boldsymbol{w}^{(t)} + r \cdot \frac{1}{|\mathcal{B}_t|} \sum_{i \in \mathcal{B}_t} \frac{\partial \ell(\boldsymbol{w}, \boldsymbol{x}^{(i)}, y^{(i)})}{\partial \boldsymbol{w}}$），且省略了在 $\boldsymbol{w}=\boldsymbol{w}^{(t)}$ 处求值的记号。梯度**下降**最小化损失时必须使用**减号**。

- **无偏估计性质**：随机梯度 $\dfrac{1}{|\mathcal{B}_t|} \sum_{i \in \mathcal{B}_t} \dfrac{\partial \ell(\boldsymbol{w}, \boldsymbol{x}^{(i)}, y^{(i)})}{\partial \boldsymbol{w}}$ 与真实全量梯度 $\dfrac{\partial L(\boldsymbol{w})}{\partial \boldsymbol{w}} = \dfrac{1}{n} \sum_{i=1}^{n} \dfrac{\partial \ell(\boldsymbol{w}, \boldsymbol{x}^{(i)}, y^{(i)})}{\partial \boldsymbol{w}}$ 之间有何关系？`[P.39]`
  - 在随机采样/均匀洗牌下，小批量随机梯度是真实梯度的**无偏估计 (unbiased estimate)**，即：

$$
\mathbb{E}_{\mathcal{B}_t}\!\left[\frac{1}{|\mathcal{B}_t|} \sum_{i \in \mathcal{B}_t} \frac{\partial \ell(\boldsymbol{w}, \boldsymbol{x}^{(i)}, y^{(i)})}{\partial \boldsymbol{w}}\right] = \frac{\partial L(\boldsymbol{w})}{\partial \boldsymbol{w}}
$$

### 4.4 其他优化方法 (Other Optimization Methods) `[P.40-41]`

除梯度下降外，还存在多种数值优化方法：`[P.40]`

1. **牛顿法 (Newton method)** `[P.40]`
   - 利用目标函数的**二阶导数**进行局部二次逼近并直接跳至二次近似极小点（对比梯度下降仅使用**一阶导数**）。
   - **优点 (Advantages)**：无需手动选择学习率；收敛速率更快。
   - **缺点 (Disadvantages)**：计算开销更高。

![牛顿法与梯度下降对比示意图](assets/Lecture01/p40_newton_vs_gd.png)
*图：左图为牛顿法（需二阶导数构造红色局部抛物线并跳至其顶点对应的横坐标）；右图为梯度下降（仅需一阶导数沿切线方向下降） `[P.40]`*

2. **拟牛顿法 (Quasi-Newton methods)** `[P.41]`
3. **共轭梯度法 (Conjugate gradient method)** `[P.41]`
4. **坐标下降法 (Coordinate descent method)** `[P.41]`
5. $\vdots$

> **核心结论**：这些优化方法通常比梯度下降法收敛更快，但单次迭代的计算开销也更高。`[P.41]`

> **原课件注**：[P.41] 原文写作 "Coordinated descent method"，标准学术术语为 "Coordinate descent method"。
