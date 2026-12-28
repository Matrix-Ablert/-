# 第 6 章：基于 E-R 模型的数据库设计（Chapter 6: Database Design Using the E-R Model）

> 来源：*Database System Concepts*（第 7 版，Silberschatz, Korth & Sudarshan）原版英文 PPT `ch6.pptx`。
> 本章共 80 页可见幻灯片（跳过 4 页隐藏页：S2、S3、S9、S11），已全部保留并按原书脉络重组层级；全部 E-R / UML / 模式图已对照原 PPT 渲染图核验，修复了损坏的导出图并补全了多对一箭头标注图。

> [!TIP] 复习重点关联
> 根据 [复习重点.md](../复习提纲/复习重点.md)，第 6 章 **E-R 模型设计**是本课程核心重点，期末**设计题**直接考察 E-R 图设计与向关系模式的转换。请重点掌握：实体/属性/联系建模、基数约束与参与约束、弱实体集、ISA 特化/泛化、聚集，以及 E-R 图到关系模式的完整转换规则。

## 本章脉络

1. [数据库设计阶段与方法](#61-数据库设计阶段与方法design-phases-and-approaches)
2. [E-R 模型概述：实体集与联系集](#62-实体集与联系集entity-sets-and-relationship-sets)
3. [复杂属性与映射基数约束](#63-复杂属性与映射基数约束complex-attributes-and-mapping-cardinalities)
4. [码与弱实体集](#64-码与弱实体集primary-keys-and-weak-entity-sets)
5. [大学数据库 E-R 图总览](#65-大学数据库-e-r-图总览e-r-diagram-for-a-university-enterprise)
6. [转换为关系模式](#66-转换为关系模式reduction-to-relation-schemas)
7. [扩展 E-R 特性：特化、泛化与聚集](#67-扩展-e-r-特性extended-e-r-features)
8. [E-R 设计问题与常见错误](#68-e-r-设计问题与常见错误design-issues)
9. [E-R 表示法汇总与替代记号](#69-e-r-表示法汇总与替代记号e-r-notation-summary)
10. [UML 类图对比](#610-uml-类图对比uml-class-diagrams)
11. [数据库设计的其他方面](#611-数据库设计的其他方面other-aspects-of-database-design)

---

## 6.1 数据库设计阶段与方法（Design Phases and Approaches）

<sub>[P1, P4–P7]</sub>

### 6.1.1 设计阶段（Design Phases）

<sub>[P4–P5]</sub>

1. **初始阶段（Initial phase）**：全面刻画未来数据库用户的数据需求。
2. **第二阶段（Second phase）——选择数据模型**：
   - 应用所选数据模型的概念；
   - 将上述需求转化为数据库的**概念模式（conceptual schema）**；
   - 完善的概念模式还会体现企业的功能需求（functional requirements），描述将在数据上执行的各类操作（或事务）。
3. **最终阶段（Final phase）——从抽象数据模型走向数据库实现**：
   - **逻辑设计（Logical Design）**：确定数据库模式。
     - 数据库设计要求找到一组“良好”的关系模式集合。
     - **业务决策（Business decision）**：数据库中应该记录哪些属性？
     - **计算机科学决策（Computer Science decision）**：应该有哪些关系模式，以及如何将属性分配到各关系模式中？
   - **物理设计（Physical Design）**：确定数据库的物理布局（physical layout）。

### 6.1.2 设计缺陷与权衡（Design Alternatives）

<sub>[P6]</sub>

在设计数据库模式时，必须避免两个主要陷阱：

- **冗余（Redundancy）**：不良设计可能导致信息重复存储，进而引发不同副本之间的**数据不一致（data inconsistency）**。
- **不完整性（Incompleteness）**：不良设计可能使企业的某些方面难以建模甚至无法建模。

仅仅避免坏设计还不够，往往存在大量“好设计”可供选择与权衡。

### 6.1.3 两种核心设计方法（Design Approaches）

<sub>[P7]</sub>

- **实体-联系模型（Entity-Relationship Model，E-R 模型，本章内容）**：
  - 将企业建模为**实体（entities）**与**联系（relationships）**的集合。
  - **实体**：企业中可与其他对象区分开的“事物”或“对象”，由一组属性描述。
  - **联系**：若干实体之间的关联（association）。
  - 使用**实体-联系图（E-R diagram）**以图形方式表示。
- **规范化理论（Normalization Theory，第 7 章）**：
  - 形式化定义什么样的设计是不好的，并提供检验方法。

---

## 6.2 实体集与联系集（Entity Sets and Relationship Sets）

<sub>[P8, P10, P12–P20]</sub>

### 6.2.1 实体集（Entity Sets）

<sub>[P10, P12]</sub>

- **实体（Entity）**：存在且可与其他对象区分开的对象。示例：特定的人、公司、事件、植物。
- **实体集（Entity set）**：具有相同性质（属性）的同类型实体的集合。示例：所有人、公司、树木、假日的集合。
- 实体由一组**属性（attributes）**表示，即该实体集所有成员共有的描述性特征。示例：
  - `instructor = (ID, name, salary)`
  - `course = (course_id, title, credits)`
- 属性的一个子集构成实体集的**主码（primary key）**，用于唯一标识集合中的每个成员。

**E-R 图表示规则**：
- 用**矩形（rectangle）**表示实体集；
- 属性列在实体矩形内部；
- **下划线（underline）**标示主码属性。

![在 E-R 图中表示实体集 instructor 和 student](./assets/ch06/s12_fig1.png)

> **图 6-1（E-R 图中的实体集表示，P12）**：`instructor` 与 `student` 两个实体集均以矩形表示，主码 `ID` 加下划线标识。

### 6.2.2 联系集（Relationship Sets）

<sub>[P13–P17]</sub>

- **联系（Relationship）**：若干实体之间的关联。示例：`44553 (Peltier)` — `advisor` — `22222 (Einstein)`（学生实体、联系集、教师实体）。
- **联系集（Relationship set）**：在 $n \ge 2$ 个实体上的数学关系，每个实体取自对应的实体集：

$$\{(e_1, e_2, \dots, e_n) \mid e_1 \in E_1,\; e_2 \in E_2,\; \dots,\; e_n \in E_n\}$$

其中 $(e_1, e_2, \dots, e_n)$ 是一个联系实例。示例：`(44553, 22222) ∈ advisor`。

![advisor 联系集的实体连线示意图](./assets/ch06/s14_fig1.png)

> **图 6-2（联系集 `advisor` 实例映射，P14）**：用连线表示教师（`instructor`）与其指导学生（`student`）之间的关联。

在 E-R 图中，用**菱形（diamond）**表示联系集。

![用菱形表示联系集 advisor 的 E-R 图](./assets/ch06/s15_fig1.png)

> **图 6-3（E-R 图中的联系集表示，P15）**：菱形 `advisor` 连接 `instructor` 和 `student` 实体集。

联系集也可以拥有自身的**描述性属性（descriptive attributes）**。例如，联系集 `advisor` 可拥有属性 `date`，用于记录学生开始接受该导师指导的日期。

![带日期属性值的 advisor 联系集映射示意图](./assets/ch06/s16_fig1.png)

> **图 6-4（带属性 `date` 的 `advisor` 联系映射，P16）**：每条师生指导关系都关联一个指导起始日期。

![E-R 图中带属性 date 的联系集 advisor](./assets/ch06/s17_fig1.png)

> **图 6-5（带属性的联系集，P17）**：联系属性 `date` 置于矩形框内，并用虚线连接到联系菱形 `advisor`。

### 6.2.3 角色（Roles）

<sub>[P18]</sub>

- 参与联系的实体集不必彼此不同（允许递归联系/自联系）。
- 实体集在联系中的每次出现都扮演一个**角色（role）**。
- 在下图的课程先修联系 `prereq` 中，标签 `course_id` 和 `prereq_id` 称为角色名。

![带角色标签 course_id 和 prereq_id 的自联系 prereq](./assets/ch06/s18_fig1.png)

> **图 6-6（角色标注示例，P18）**：`course` 实体集在 `prereq` 联系中分别扮演课程（`course_id`）和先修课（`prereq_id`）两个角色。

### 6.2.4 联系集的度（Degree of a Relationship Set）

<sub>[P19–P20]</sub>

- **二元联系（Binary relationship）**：涉及两个实体集（度为 2）。数据库系统中绝大多数联系集都是二元的。
- **非二元联系（Non-binary relationship）**：涉及多于两个实体集，相对少见；但在某些场景下使用多元联系更方便直观。
  - 示例：学生在教师指导下从事研究项目，联系集 `proj_guide` 是 `instructor`、`student` 和 `project` 之间的**三元联系（ternary relationship）**。

![三元联系集 proj_guide 的 E-R 图](./assets/ch06/s20_fig1.png)

> **图 6-7（三元联系集示例，P20）**：`proj_guide` 同时关联 `instructor`、`project` 与 `student`。

---

## 6.3 复杂属性与映射基数约束（Complex Attributes and Mapping Cardinalities）

<sub>[P21–P33]</sub>

### 6.3.1 复杂属性类型（Complex Attributes）

<sub>[P21–P23]</sub>

- **简单属性（Simple）**与**复合属性（Composite）**：复合属性可进一步划分为子属性（分量属性）。
- **单值属性（Single-valued）**与**多值属性（Multivalued）**：如电话号码 `{phone_number}` 可有多个取值，用花括号 `{ }` 表示。
- **派生属性（Derived）**：可由其他属性计算得到，如由 `date_of_birth` 计算出 `age()`，在表格型 E-R 图中以括号 `()` 标示。
- **域（Domain）**：每个属性允许取值的集合。

![复合属性 name 与 address 的树状分解](./assets/ch06/s22_fig1.png)

> **图 6-8（复合属性及其分量属性，P22）**：`name` 可拆分为 `first_name`、`middle_initial`、`last_name`；`address` 可递归拆分为 `street`（含 `street_number`、`street_name`、`apartment_number`）、`city`、`state`、`postal_code`。

![包含复合、多值、派生属性的 instructor 实体集 E-R 图](./assets/ch06/s23_fig1.png)

> **图 6-9（E-R 图中的复杂属性表示，P23）**：缩进表示复合属性子分量，`{phone_number}` 表示多值属性，`age()` 表示派生属性。

### 6.3.2 映射基数约束（Mapping Cardinality Constraints）

<sub>[P24–P26]</sub>

**映射基数（Mapping cardinality）**表达一个实体通过某个联系集能够关联的另一类实体的数量，最常用于描述二元联系集。二元联系集的映射基数必属以下四类之一：

- **一对一（One-to-one，1:1）**
- **一对多（One-to-many，1:N）**
- **多对一（Many-to-one，N:1）**
- **多对多（Many-to-many，N:M）**

> 注意：集合 $A$ 或 $B$ 中的部分元素可能不映射到另一集合中的任何元素。

![一对一与一对多映射基数集合图](./assets/ch06/s25_fig1.jpg)

> **图 6-10（映射基数集合示意：1:1 与 1:N，P25）**：(a) 一对一；(b) 一对多。

![多对一与多对多映射基数集合图](./assets/ch06/s26_fig1.jpg)

> **图 6-11（映射基数集合示意：N:1 与 N:M，P26）**：(a) 多对一；(b) 多对多。

### 6.3.3 在 E-R 图中表示基数约束

<sub>[P27–P30]</sub>

通过在联系集与实体集之间绘制**有向线段（$\to$）表示“一（one）”**，或绘制**无向线段（—）表示“多（many）”**来表达基数约束。

- **一对一（One-to-one）**：`student` 通过 `advisor` 至多关联一名 `instructor`，且 `instructor` 也至多关联一名 `student`（图 6-12a）。（注：原 PPT S27 正文第二条举例还提及学生通过 `stud_dept` 至多关联一个 `department`。）
- **一对多（One-to-many）**：一名 `instructor` 可通过 `advisor` 关联多名（含 0 名）`student`；一名 `student` 至多关联一名 `instructor`（图 6-12b）。
- **多对多（Many-to-many）**：一名 `instructor` 可关联多名（含 0 名）`student`，一名 `student` 也可关联多名（含 0 名）`instructor`（图 6-12c；同图 6-3）。

![E-R 图中一对一、一对多、多对多基数约束表示](./assets/ch06/s27_fig1.png)

> **图 6-12（基数约束的 E-R 图表示，P27–P28、P30）**：(a) 一对一（双向箭头）；(b) 一对多（指向“一”端 `instructor`）；(c) 多对多（两侧均为无向线）。

- **多对一（Many-to-one）**：一名 `instructor` 至多关联一名 `student`；一名 `student` 可关联多名（含 0 名）`instructor`。

![E-R 图中多对一关系 advisor（箭头指向 student）](./assets/ch06/s29_fig1.png)

> **图 6-13（多对一联系 `advisor`，P29）**：箭头指向 `student`，表示一名教师至多指导一名学生，而一名学生可有多名导师。（原 PPT 第 29 页在底图上叠加原生箭头生成，已精修补全。）

### 6.3.4 全部参与与部分参与（Total and Partial Participation）

<sub>[P31]</sub>

- **全部参与（Total participation，双线表示）**：实体集中的**每一个**实体都至少参与联系集中的一个联系。
  - 示例：`student` 全部参与 `advisor` 联系（每个学生必须有一位导师）。
- **部分参与（Partial participation，单线表示）**：实体集中的某些实体可以不参与联系集中的任何联系。
  - 示例：`instructor` 部分参与 `advisor` 联系（并非每位教师都指导学生）。

![E-R 图中双线表示的全部参与约束](./assets/ch06/s31_fig1.png)

> **图 6-14（全部参与与部分参与，P31）**：`student` 与 `advisor` 之间为双线（全部参与），`instructor` 侧为单线（部分参与）。

### 6.3.5 更复杂的基数限制记号（`l..h`）

<sub>[P32]</sub>

连线可标注最小和最大基数 `l..h`，其中 `l` 为最小基数，`h` 为最大基数：
- `l = 1` 表示**全部参与**；
- `h = 1` 表示实体**至多参与一个**联系；
- `h = *` 表示**无上限**。

![用 l..h 范围表示基数约束的 E-R 图](./assets/ch06/s32_fig1.png)

> **图 6-15（`l..h` 基数约束记号，P32）**：一位教师可指导 `0..*` 名学生；一名学生必须且只能有 `1..1` 位导师。

### 6.3.6 三元（及多元）联系上的基数约束

<sub>[P33]</sub>

- 从三元或更高元联系向外引出的箭头**至多允许一条**，以避免语义歧义。
  - 示例：从 `proj_guide` 指向 `instructor` 的一条箭头，表示每位学生在某个项目上至多有一位指导教师。
- 若存在**多于一条**箭头（如三元联系 $R(A,B,C)$ 同时指向 $B$ 和 $C$），则存在两种截然不同的解释：
  1. 每个 $A$ 实体只与唯一的一对 $(B, C)$ 实体关联；
  2. 每对 $(A, B)$ 关联唯一的 $C$ 实体，且每对 $(A, C)$ 关联唯一的 $B$ 实体。
- 不同文献采用不同约定；为避免混淆，本教材规范禁止在多元联系上使用多于一条箭头。

---

## 6.4 码与弱实体集（Primary Keys and Weak Entity Sets）

<sub>[P34–P42]</sub>

### 6.4.1 实体集与联系集的主码（Primary Keys）

<sub>[P34–P37]</sub>

主码用于区分各实体或各联系实例，需分别考虑实体集、联系集和弱实体集：

1. **实体集的主码（P35）**：实体集内不允许任意两个实体在所有属性上取值完全相同；主码是足以唯一区分实体的属性集合。
2. **联系集的主码（P36）**：设 $R$ 是涉及实体集 $E_1, E_2, \dots, E_n$ 且带自身属性 $a_1, \dots, a_m$ 的联系集。一般而言，$R$ 的超码可由各参与实体集主码的并集（以及必要的联系属性）构成；如 `advisor` 可取 `(instructor.ID, student.ID)`。
3. **二元联系集主码的选择（P37）**（取决于映射基数）：

| 映射基数 | 主码选择（极小超码） |
| :--- | :--- |
| **多对多（N:M）** | 两个参与实体集主码的**并集** |
| **一对多（1:N）** | **“多”端**实体集的主码 |
| **多对一（N:1）** | **“多”端**实体集的主码 |
| **一对一（1:1）** | 任一参与实体集的主码均可 |

### 6.4.2 弱实体集（Weak Entity Sets）

<sub>[P38–P41]</sub>

考虑 `section`（教学班）实体，它由 `(course_id, sec_id, semester, year)` 唯一标识，且与 `course`（课程）通过联系集 `sec_course` 关联：
- 若在 `section` 中保留 `course_id`，则 `sec_course` 所含信息**冗余**；若删除 `sec_course`，课程与教学班的联系又退化为隐含属性，不利于清晰建模。
- 更好的方案是：**不**在 `section` 实体中存储 `course_id`，仅保留 `sec_id`、`semester`、`year`；但此时 `section` 自身不足以唯一标识每个实例。
- 因此将 `section` 建模为**弱实体集（weak entity set）**：
  - 其存在依赖于另一个实体集，即**标识性实体集（identifying entity set / owner）**（此处为 `course`），称弱实体集**存在依赖（existence dependent）**于它；
  - 相对地，非弱实体集称为**强实体集（strong entity set）**；
  - 连接弱实体集与标识性强实体集的联系称为**标识性联系（identifying relationship）**（此处为 `sec_course`）；
  - 弱实体集没有自身的主码，而是使用**分辨符（discriminator / partial key）**与标识实体集的主码共同组成主码（如 `section` 的主码为 `(course_id, sec_id, semester, year)`）。
  - 注意：后续转换为关系模式时，`section` 表**仍会**重新包含 `course_id` 列。

**E-R 图表示规则**：
- **双线矩形（double rectangle）**：弱实体集；
- **虚下划线（dashed underline）**：分辨符属性；
- **双线菱形（double diamond）**：标识性联系集。

![弱实体集 section 与标识性联系 sec_course](./assets/ch06/s41_fig1.png)

> **图 6-16（弱实体集表示，P41）**：双线矩形 `section` 为弱实体集，`sec_id`、`semester`、`year` 以虚下划线标注为分辨符；双线菱形 `sec_course` 为标识性联系。

### 6.4.3 冗余属性（Redundant Attributes）

<sub>[P42]</sub>

若同时拥有实体集 `student(ID, name, tot_cred, dept_name)` 和 `department(dept_name, building, budget)`，且已通过联系集 `stud_dept` 建模学生所属院系，则 `student` 中的属性 `dept_name` 与联系集信息重复，属于**冗余属性**，在 E-R 图中应当移除。（在后续转换为关系模式时，部分情况下该属性会因合并表而重新引入。）

![student 中冗余属性 dept_name 的错误示例](./assets/ch06/s42_fig1.png)

> **图 6-17（冗余属性示例，P42）**：`student` 中的 `dept_name` 重复了联系集 `stud_dept` 已表达的信息，在 E-R 图中应删去。

---

## 6.5 大学数据库 E-R 图总览（E-R Diagram for a University Enterprise）

<sub>[P43]</sub>

![大学企业完整 E-R 图](./assets/ch06/s43_fig1.png)

> **图 6-18（大学数据库完整 E-R 图，P43）**：综合展示了强实体集（`department`、`instructor`、`student`、`course`、`classroom`、`time_slot`）、弱实体集（`section`）、递归联系（`prereq`）、带属性联系（`takes`–`grade`）、多值复合属性（`time_slot` 中 `{day, start_time, end_time}`）以及全部参与和基数约束。

---

## 6.6 转换为关系模式（Reduction to Relation Schemas）

<sub>[P44–P52]</sub>

E-R 图中的实体集与联系集可以统一表示为一组**关系模式（relation schemas）**集合：每个实体集或联系集对应一个同名模式，每列对应一个唯一命名的属性。

### 6.6.1 实体集的转换

<sub>[P46–P48]</sub>

1. **强实体集**：直接转换为包含相同属性的关系模式。
   - 示例：`student(ID, name, tot_cred)`
2. **弱实体集**：转换为包含自身全部属性以及**标识性强实体集主码**的关系模式（主码 = 标识性强实体主码 + 分辨符）。
   - 示例：`section(course_id, sec_id, sem, year)`

![弱实体集 section 转换示例图](./assets/ch06/s46_fig1.png)

> **图 6-19（弱实体集转换为关系模式示例，P46）**：`section` 模式需并入标识实体 `course` 的主码 `course_id`。（原 PPT 导出的 PNG 文字损坏，已用清晰同源图 `s41_fig1.png` 替换。）

3. **包含复合属性的实体集（P47）**：将复合属性**展平（flatten）**，为每个分量属性建立独立列。若无歧义可省略前缀（如 `name_first_name` 可简写为 `first_name`）。忽略多值属性后，扩展后的 `instructor` 模式为：

```text
instructor(ID, first_name, middle_initial, last_name,
           street_number, street_name, apt_number, city, state, zip_code,
           date_of_birth)
```

> 对应的复合/多值/派生属性 E-R 图见前文 [图 6-9](#631-复杂属性类型complex-attributes)（原 PPT 第 47 页复用同一配图）。

4. **包含多值属性的实体集（P48）**：实体集 $E$ 的多值属性 $M$ 需单独建立关系模式 $EM$，其属性为 **$E$ 的主码 + $M$**。每个多值属性取值对应 $EM$ 中的一条独立元组。
   - 示例：`instructor` 的多值属性 `phone_number` 转换为 `inst_phone(ID, phone_number)`；若教师 `22222` 有两个电话 `456-7890` 与 `123-4567`，则存储为两条元组 `(22222, 456-7890)` 与 `(22222, 123-4567)`。

### 6.6.2 联系集的转换与模式冗余消除

<sub>[P49–P52]</sub>

- **多对多联系集（P49）**：转换为独立模式，属性包含两个参与实体集的主码以及联系集自身的描述性属性。
  - 示例：`advisor(s_id, i_id)`（见前文 [图 6-3](#622-联系集relationship-sets)，原 PPT 第 49 页复用该图）。
- **多对一 / 一对多联系集（P50）**：如果“多”端为**全部参与（total）**，则无需为联系集单独建表，只需将“一”端主码作为额外属性添加到“多”端实体对应的关系模式中。
  - 示例：不为 `inst_dept` 建表，而是直接向 `instructor` 表添加 `dept_name` 属性。

![inst_dept、stud_dept 与 advisor 关系模式冗余示例](./assets/ch06/s50_fig1.png)

> **图 6-20（模式冗余消除示例，P50）**：`instructor` 全部参与多对一联系 `inst_dept`、`student` 全部参与 `stud_dept`，因此可将 `dept_name` 并入 `instructor` 与 `student` 表中，避免单独创建联系表。

- **一对一联系集（P51）**：可任选一端作为“多”端，在对应表中添加另一端的主码作为额外属性。
- **“多”端为部分参与时的代价（P51）**：若仍将联系并入“多”端表中，会导致未参与联系的元组在该外键列上出现 `null` 值。
- **弱实体集的标识性联系（P52）**：连接弱实体集与其标识性强实体集的联系集对应的模式是**冗余的**，无需单独建表。示例：`section` 模式已包含 `sec_course` 的全部属性（图见 [图 6-19](#661-实体集的转换)，原 PPT 第 52 页复用该图）。

---

## 6.7 扩展 E-R 特性（Extended E-R Features）

<sub>[P53–P64]</sub>

### 6.7.1 特化（Specialization）与泛化（Generalization）

<sub>[P54–P60]</sub>

- **特化（Specialization，自顶向下设计，P54）**：在实体集中识别出与其他实体有显著差异的子分组，使其成为低层实体集（拥有独有属性或独有联系）。
  - 在 E-R 图中以标有 `ISA` 的空心三角形箭头表示（如 `instructor` “is a” `person`）。
  - **属性继承（Attribute inheritance）**：低层实体集继承高层实体集的全部属性和联系参与关系。
- **重叠与不相交（P55）**：
  - **重叠（Overlapping）**：同一实体可同时属于多个低层实体集（如 `employee` 和 `student`）。
  - **不相交（Disjoint）**：同一实体至多属于一个低层实体集（如 `instructor` 和 `secretary`）。

![person 的特化示例：重叠与不相交层次结构](./assets/ch06/s55_fig1.png)

> **图 6-21（特化层次示例，P55）**：`person` 特化为可重叠的 `employee` 与 `student`；`employee` 进一步特化为不相交的 `instructor` 与 `secretary`。

- **泛化（Generalization，自底向上设计，P58）**：将具有共同特征的多个实体集合并为一个更高层的实体集。特化与泛化互为逆过程，E-R 图表示完全相同，术语常互换使用。
- **完备性约束（Completeness constraint，P59–P60）**：规定高层实体集中的实体是否必须属于至少一个低层实体集。
  - **全部（Total）**：每个高层实体必须属于某个低层实体集。在 E-R 图中标注关键字 `total` 并用虚线连至对应的空心箭头（泛化通常为 total，如所有 `student` 必为 `graduate` 或 `undergraduate`）。
  - **部分（Partial，默认）**：高层实体不必属于任何低层实体集。

### 6.7.2 特化/泛化的关系模式转换

<sub>[P56–P57]</sub>

- **方法 1（父表 + 子表，P56）**：
  - 为高层实体集建一个模式；
  - 为每个低层实体集建一个模式，包含高层主码与本地属性。
  - **缺点**：查询一个子实体（如 `employee`）的完整信息需要访问两张表并做连接。

![特化转模式方法 1 示意图](./assets/ch06/s56_fig1.png)

> **图 6-22（特化转模式方法 1，P56）**：`person(ID, name, street, city)`、`student(ID, tot_cred)`、`employee(ID, salary)`。

- **方法 2（仅各实体集独立全属性表，P57）**：
  - 为每个实体集建一个模式，包含全部本地属性和继承属性。
  - **缺点**：若低层实体集可重叠（如既是学生又是员工），`name`、`street`、`city` 等信息会**冗余存储**。

![特化转模式方法 2 示意图](./assets/ch06/s57_fig1.png)

> **图 6-23（特化转模式方法 2，P57）**：`student` 与 `employee` 表重复包含 `name, street, city`；若人员同时具有双重身份则会产生冗余。

### 6.7.3 聚集（Aggregation）

<sub>[P61–P64]</sub>

考虑三元联系 `proj_guide(instructor, student, project)`，现需记录导师在项目上对学生的评价（`evaluation`）。如果直接另建一个四元联系 `eval_for`，会产生严重的重叠信息：
- 每个 `eval_for` 联系必定对应一个 `proj_guide` 联系；
- 但有些 `proj_guide` 联系可能尚未产生任何 `eval_for` 评价，因此不能丢弃 `proj_guide`。

![不使用聚集时 proj_guide 与 eval_for 的重叠联系](./assets/ch06/s61_fig1.png)

> **图 6-24（重叠联系问题，P61）**：`eval_for` 与 `proj_guide` 重复关联 `instructor`、`project` 和 `student`。

**解决方法——聚集（Aggregation）**：将联系集 `proj_guide` 抽象为一个**抽象实体**（用外框矩形包围），允许联系与联系之间建立关联。

![使用聚集抽象 proj_guide 后与 evaluation 建立联系](./assets/ch06/s63_fig1.png)

> **图 6-25（聚集消除冗余，P63）**：将 `(instructor, project, student)` 与 `proj_guide` 视为整体抽象实体，再通过 `eval_for` 与 `evaluation` 关联。

**聚集转换为关系模式（P64）**：创建包含以下属性的模式：
- 被聚集联系的主码；
- 关联实体集的主码；
- 任何描述性属性。

示例：`eval_for(s_ID, project_id, i_ID, evaluation_id)`；此时独立模式 `proj_guide` 成为冗余（注：仅当所有 `proj_guide` 均存在评价或按本页原 PPT 简化语义时可省去；若需保留尚无评价的指导关系，实践中仍需保留 `proj_guide`）。

---

## 6.8 E-R 设计问题与常见错误（Design Issues）

<sub>[P65–P73]</sub>

### 6.8.1 E-R 图中的常见错误

<sub>[P66–P67]</sub>

1. **(a) 错误使用属性**：在 `student` 中保留 `dept_name` 属性，同时又建立了 `stud_dept` 联系集（冗余）。
2. **(b) 错误使用联系属性**：在 `stud_section` 上直接附加 `assignment` 和 `marks` 属性，但单值属性无法表达同一门课中的多次作业成绩。

![E-R 图常见错误 (a) 与 (b)](./assets/ch06/s66_fig1.png)

> **图 6-26（常见错误 E-R 图 (a) 与 (b)，P66）**：(a) 属性冗余；(b) 联系属性无法表达多条作业记录。

![E-R 图常见错误 (b)：在 stud_section 上错用作业成绩属性](./assets/ch06/s67_fig1.png)

> **图 6-27（错误图 (b) 独立对照，P67）**：直接将 `assignment`、`marks` 挂在 `stud_section` 联系上会丢失多次作业的区分度。（原 PPT 导出的 PNG 文字损坏，已从清晰同源图 `s66_fig1.png` 裁切替换。）

两种**正确替代方案**：
- **(c)** 将 `assignment` 建模为弱实体集（通过标识性联系 `sec_assign` 依附于 `section`），再通过联系集 `marks_in` 记录学生在某次作业上的 `marks`；
- **(d)** 使用多值复合属性 `{assignment_marks(assignment, marks)}` 挂在 `stud_section` 上。

![错误图 (b) 的两种正确替代方案 (c) 和 (d)](./assets/ch06/s67_fig3.png)

> **图 6-28（正确替代设计方案，P67）**：(c) 引入弱实体集 `assignment`（推荐，便于扩展）；(d) 多值复合属性。

### 6.8.2 实体与属性、实体与联系的权衡

<sub>[P68–P69]</sub>

- **实体集 vs. 属性（P68）**：将 `phone` 建模为实体集（图 6-29b），不仅支持多个电话号码，还可为电话本身添加附加信息（如 `location`）。

![phone 作为属性 (a) 与作为实体集 (b) 的对比](./assets/ch06/s68_fig1.png)

> **图 6-29（实体集 vs. 属性，P68）**：(a) `phone_number` 作为 `instructor` 的属性；(b) `phone` 作为独立实体集，支持扩展属性 `location`。

- **实体集 vs. 联系集（P69）**：一般原则是用**联系集**描述实体之间发生的**动作/事件**。此外还需合理放置联系属性（例如指导起始日期 `date` 应放在 `advisor` 联系上而非 `student` 实体上）。下图展示将选课行为建模为实体 `registration` 的写法。

![将选课建模为实体 registration 的 E-R 图](./assets/ch06/s69_fig1.png)

> **图 6-30（实体集 vs. 联系集，P69）**：用实体 `registration` 与两个联系 `section_reg`、`student_reg` 代替单一联系 `takes`。

### 6.8.3 二元联系与非二元联系及转换

<sub>[P70–P72]</sub>

- 虽然任何非二元联系（$n > 2$）都可以替换为若干二元联系，但多元联系能更清晰地表达“多个实体共同参与同一次联系”。
- 某些看似非二元的联系其实更适合拆为二元联系（如三元联系 `parents(child, father, mother)` 拆成 `father` 与 `mother`，允许仅知道母亲等部分信息）；另一些则天然是多元联系（如 `proj_guide`）。
- **通用转换方法（P71）**：引入人工实体集 $E$ 替代实体集 $A, B, C$ 之间的联系 $R$，并创建三个二元联系集 $R_A, R_B, R_C$（分别关联 $E$ 与 $A, B, C$）；为 $E$ 创建标识属性并将 $R$ 的属性移至 $E$。对 $R$ 中每个元组 $(a_i, b_i, c_i)$，在 $E$ 中新建 $e_i$，并在 $R_A, R_B, R_C$ 中分别加入 $(e_i, a_i)$、$(e_i, b_i)$、$(e_i, c_i)$。

![将三元联系 R 转换为人工实体 E 与三个二元联系](./assets/ch06/s71_fig1.png)

> **图 6-31（多元联系二元化转换，P71）**：(a) 原三元联系 $R$；(b) 转换后引入实体 $E$ 及三个全部参与的多对一联系 $R_A, R_B, R_C$。

- **约束转换局限（P72）**：并非所有多元联系约束都能在转换后的二元模式中完全等价表达，可能出现无法对应原 $R$ 实例的状态；也可通过将 $E$ 设为由 $R_A, R_B, R_C$ 共同标识的弱实体集来避免人工主码。

### 6.8.4 E-R 核心设计决策汇总

<sub>[P73]</sub>

1. 用属性还是实体集表示某个对象；
2. 现实概念最适合表达为实体集还是联系集；
3. 使用三元联系还是多个二元联系；
4. 使用强实体集还是弱实体集；
5. 是否使用特化/泛化（有助于设计模块化）；
6. 是否使用聚集（可将复杂联系作为单一整体处理而隐藏内部细节）。

---

## 6.9 E-R 表示法汇总与替代记号（E-R Notation Summary）

<sub>[P74–P77]</sub>

![本教材 E-R 图全部符号汇总](./assets/ch06/s74_fig1.png)

> **图 6-32（E-R 表示法符号总表，P74–P75）**：涵盖实体集、联系集、标识性联系集、全部参与、简单/复合/多值/派生属性、主码、弱实体分辨符、各类基数箭头、`l..h` 基数限制、角色名、ISA 特化/泛化以及 `total` / `disjoint` 泛化。

其他常见 E-R 记号包括 **Chen 记号** 和 **IDE1FX（Crow's Feet，鸦爪记号）**：

![Chen 记号与 IDE1FX 鸦爪记号对照图](./assets/ch06/s76_fig1.png)

> **图 6-33（替代 E-R 记号对照，P76–P77）**：包含 Chen 椭圆属性/弱实体/ISA 记号，以及多对多、一对一、多对一、全部/部分参与在 Chen 与 IDE1FX 鸦爪记号中的对应表示。

---

## 6.10 UML 类图对比（UML Class Diagrams）

<sub>[P78–P82]</sub>

**统一建模语言（UML, Unified Modeling Language）**用于从多个视角图形化建模整个软件系统。其中 **UML 类图（Class Diagrams）**与 E-R 图高度对应，但存在若干表示差异：

- 二元联系直接用连接两个类的实线表示，联系名写在连线旁；角色名写在靠近对应类的连线旁。
- 联系的属性可以放在一个独立方框中，并用虚线连接到该联系线（关联类）。
- **注意基数约束位置反转（`* Note reversal of position in cardinality constraint depiction`）**：E-R 图中 `l..h` 写在靠近某实体的一端表示该实体参与联系的次数限制；而 UML 中写在靠近 `E2` 的 `0..*` 表示每个 `E1` 实例对应多少个 `E2` 实例（两侧位置互换）。
- **泛化箭头**：在 UML 中，合并箭头与分开箭头独立于 `disjoint` / `overlapping` 约束（需通过文字标注说明）。
- **属性可见性前缀**：`+` public、`-` private、`#` protected。

![E-R 图与 UML 类图对照表](./assets/ch06/s79_fig1.png)

> **图 6-34（E-R 与 UML 类图表示对照，P79–P80）**：对比实体/类、二元联系、联系属性、基数约束（注意左右反转！）、多元联系以及重叠/不相交泛化。

![含弱实体组合关系的 E-R 图与 UML 类图完整对照](./assets/ch06/s82_fig1.png)

> **图 6-35（E-R 与 UML 含弱实体组合对照，P82）**：最底部新增弱实体标识组合（weak-entity composition），UML 用实心菱形指向强实体（整体端） `E1` 表示。（注：图中 UML 基数 `0_1` / `0_*` 为原图印刷排版样式，标准写法为 `0..1` / `0..*`。）

---

## 6.11 数据库设计的其他方面（Other Aspects of Database Design）

<sub>[P83–P84]</sub>

除数据模式本身外，完整的数据库设计还涉及：
- **功能需求（Functional Requirements）**；
- **数据流与工作流（Data Flow, Workflow）**；
- **模式演化（Schema Evolution）**。
