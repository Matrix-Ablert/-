# 第 3 章：SQL 导论（Chapter 3: Introduction to SQL）

> 来源：*Database System Concepts*（第 7 版，Silberschatz, Korth & Sudarshan）原版英文 PPT `ch3.pptx`。
> 本章共 62 页（无隐藏页），已全部保留并按原书脉络重组层级；SQL 语句与代码均保持英文标识符并规范排版，图表与集合比较公式已对照原 PPT 渲染图逐一核验。

> [!TIP] 复习重点关联
> 第 3–5 章的 **SQL 语言**是本课程期末核心考点（见 [复习重点.md](../复习提纲/复习重点.md)）。本章涵盖 DDL 建表与约束、`select-from-where` 查询、集合运算、空值三值逻辑、聚合与 `group by`/`having`、嵌套子查询（`in`、`some`、`all`、`exists`、`unique`、`with`、标量子查询）及增删改（`insert`/`delete`/`update`/`case`）。

## 本章脉络

1. [SQL 查询语言概述](#31-sql-查询语言概述overview-of-the-sql-query-language)
2. [SQL 数据定义](#32-sql-数据定义sql-data-definition)
3. [SQL 查询的基本结构](#33-sql-查询的基本结构basic-query-structure-of-sql-queries)
4. [附加基本运算](#34-附加基本运算additional-basic-operations)
5. [集合运算](#35-集合运算set-operations)
6. [空值](#36-空值null-values)
7. [聚集函数](#37-聚集函数aggregate-functions)
8. [嵌套子查询](#38-嵌套子查询nested-subqueries)
9. [数据库的修改](#39-数据库的修改modification-of-the-database)

---

## 3.1 SQL 查询语言概述（Overview of The SQL Query Language）

<sub>[P3–P4]</sub>

### 3.1.1 发展历史（History）

<sub>[P3]</sub>

- IBM Sequel 语言最初作为 IBM 圣何塞研究实验室（IBM San Jose Research Laboratory）System R 项目的一部分开发。
- 后更名为**结构化查询语言（Structured Query Language，SQL）**。
- ANSI 与 ISO 标准 SQL 演进：
  - `SQL-86`
  - `SQL-89`
  - `SQL-92`
  - `SQL:1999`（标准命名实现千年虫合规 / Y2K compliant）
  - `SQL:2003`
- 商业数据库系统通常提供大部分（乃至全部）SQL-92 特性，并附加后续标准中的部分特性以及专有扩展特性。
  - 本章中的并非所有示例都能在某一个特定数据库系统上直接运行。

### 3.1.2 SQL 的组成部分（SQL Parts）

<sub>[P4]</sub>

- **数据操纵语言（DML，Data Manipulation Language）**：提供从数据库查询信息，以及向数据库插入、删除和修改元组的能力。
- **完整性（Integrity）**：DDL 中包含用于指定完整性约束（integrity constraints）的命令。
- **视图定义（View definition）**：DDL 中包含用于定义视图（views）的命令。
- **事务控制（Transaction control）**：包含用于指定事务（transaction）开始和结束的命令。
- **嵌入式 SQL 与动态 SQL（Embedded SQL and dynamic SQL）**：定义如何将 SQL 语句嵌入到通用编程语言（general-purpose programming languages）中。
- **授权（Authorization）**：包含用于指定对关系和视图的访问权限（access rights）的命令。

---

## 3.2 SQL 数据定义（SQL Data Definition）

<sub>[P5–P11]</sub>

### 3.2.1 数据定义语言（Data Definition Language，DDL）

<sub>[P5]</sub>

SQL **数据定义语言（DDL）**允许指定关于关系的以下信息：

- 每个关系的**模式（schema）**。
- 每个属性关联的**取值类型（type of values）**。
- **完整性约束（integrity constraints）**。
- 每个关系要维护的**索引集合（set of indices）**。
- 每个关系的**安全与授权信息（security and authorization information）**。
- 每个关系在磁盘上的**物理存储结构（physical storage structure）**。

### 3.2.2 SQL 中的域类型（Domain Types in SQL）

<sub>[P6]</sub>

| 类型 | 说明 |
| --- | --- |
| `char(n)` | 定长字符串（fixed length character string），由用户指定长度 `n` |
| `varchar(n)` | 变长字符串（variable length character string），由用户指定最大长度 `n` |
| `int` | 整数（integer），其取值范围是与机器相关的有限整数子集 |
| `smallint` | 小整数（small integer），与机器相关的 `int` 子集 |
| `numeric(p, d)` | 定点数（fixed point number），总精度为 `p` 位数字，其中小数点右侧有 `d` 位。例如 `numeric(3, 1)` 可精确存储 `44.5`，但不能存储 `444.5` 或 `0.32` |
| `real`, `double precision` | 单精度浮点数与双精度浮点数，精度取决于机器 |
| `float(n)` | 浮点数，用户指定至少 `n` 位数字的精度 |

> 更多内置数据类型（如 `date`、`time`、`timestamp`、`interval`、`blob`、`clob`）与用户定义类型将在第 4 章介绍。

### 3.2.3 `create table` 结构（Create Table Construct）

<sub>[P7]</sub>

SQL 关系使用 `create table` 命令定义：

```sql
create table r
    (A1 D1, A2 D2, ..., An Dn,
     (integrity-constraint1),
     ...,
     (integrity-constraintk));
```

- `r` 是关系名；
- 每个 `Ai` 是关系 `r` 模式中的属性名；
- `Di` 是属性 `Ai` 域的数据类型。

示例：

```sql
create table instructor (
    ID         char(5),
    name       varchar(20),
    dept_name  varchar(20),
    salary     numeric(8, 2)
);
```

### 3.2.4 `create table` 中的完整性约束（Integrity Constraints in Create Table）

<sub>[P8–P10]</sub>

常见的完整性约束类型：

- `primary key (A1, ..., An)`：**主码约束**
- `foreign key (Am, ..., An) references r`：**外码约束**
- `not null`：**非空约束**

SQL 会阻止任何违反完整性约束的数据库更新操作。

示例（`instructor`、`student`、`takes`、`course` 表定义）：

```sql
create table instructor (
    ID         char(5),
    name       varchar(20) not null,
    dept_name  varchar(20),
    salary     numeric(8, 2),
    primary key (ID),
    foreign key (dept_name) references department
);

create table student (
    ID         varchar(5),
    name       varchar(20) not null,
    dept_name  varchar(20),
    tot_cred   numeric(3, 0),
    primary key (ID),
    foreign key (dept_name) references department
);

create table takes (
    ID         varchar(5),
    course_id  varchar(8),
    sec_id     varchar(8),
    semester   varchar(6),
    year       numeric(4, 0),
    grade      varchar(2),
    primary key (ID, course_id, sec_id, semester, year),
    foreign key (ID) references student,
    foreign key (course_id, sec_id, semester, year) references section
);

create table course (
    course_id  varchar(8),
    title      varchar(50),
    dept_name  varchar(20),
    credits    numeric(2, 0),
    primary key (course_id),
    foreign key (dept_name) references department
);
```

### 3.2.5 对表的更新与模式修改（Updates to Tables）

<sub>[P11]</sub>

- **插入（Insert）**：

```sql
insert into instructor values ('10211', 'Smith', 'Biology', 66000);
```

- **删除（Delete）**：删除 `student` 关系中的所有元组：

```sql
delete from student;
```

- **删除表（Drop Table）**：

```sql
drop table r;
```

- **修改表结构（Alter）**：

```sql
alter table r add A D;
alter table r drop A;
```

  - `add A D`：向关系 `r` 添加域为 `D` 的属性 `A`；关系中所有**已存在元组**（原 PPT 拼写作 *exiting tuples*）的新属性值均被赋为 `null`。
  - `drop A`：从关系 `r` 中删除属性 `A`；许多数据库系统不支持删除属性。

---

## 3.3 SQL 查询的基本结构（Basic Query Structure of SQL Queries）

<sub>[P12–P19]</sub>

典型的 SQL 查询具有如下形式：

```sql
select A1, A2, ..., An
from   r1, r2, ..., rm
where  P
```

- `Ai` 表示属性（attribute）；
- `ri` 表示关系（relation，原 PPT 误作大写 `Ri`）；
- `P` 表示谓词（predicate）。
- SQL 查询的结果也是一个关系。

### 3.3.1 `select` 子句（The `select` Clause）

<sub>[P13–P16]</sub>

- `select` 子句列出查询结果中所需的属性，对应关系代数中的**投影（projection）**运算。
- 示例：找出所有教师的姓名：

```sql
select name
from   instructor;
```

- **注意**：SQL 名称不区分大小写（case insensitive），例如 `Name ≡ NAME ≡ name`。部分文献使用全大写表示关键字（本笔记沿用原版 PPT 风格，使用小写加粗或等宽代码展示）。

#### 去重与保留重复（`distinct` 与 `all`）

<sub>[P14]</sub>

- SQL 允许关系以及查询结果中存在重复元组（duplicates）。
- 若要强制去除重复，在 `select` 后添加关键字 `distinct`：

```sql
select distinct dept_name
from   instructor;
```

- 若要显式指定不去除重复（默认行为），使用关键字 `all`：

```sql
select all dept_name
from   instructor;
```

![select all dept_name from instructor 查询结果](./assets/ch03/s14_fig1.png)

> **图 3-1（`select all dept_name from instructor` 查询结果，P14）**：保留所有重复系名（如 `Comp. Sci.` 出现 3 次，`Physics` 和 `History` 各 2 次）。

#### 通配符与字面量（`*` 与 literal）

<sub>[P15]</sub>

- `select` 子句中的星号 `*` 表示“所有属性”：

```sql
select *
from   instructor;
```

- 没有 `from` 子句时，属性可以是字面量（literal）：

```sql
select '437';
-- 结果为单列单行，值为 "437"

select '437' as FOO;
-- 使用 as 为该列命名
```

- 带有 `from` 子句时，属性也可以是字面量：

```sql
select 'A'
from   instructor;
-- 结果为单列、N 行（N 为 instructor 表中的元组数），每行的值均为 "A"
```

#### 算术表达式与列重命名

<sub>[P16]</sub>

- `select` 子句可以包含涉及 `+`、`-`、`*`、`/` 的算术表达式，运算对象可以是常量或元组属性：

```sql
select ID, name, salary / 12
from   instructor;
```

  该查询返回的关系与 `instructor` 相同，只是 `salary` 属性值被除以 12。

- 使用 `as` 子句可将 `salary/12` 重命名：

```sql
select ID, name, salary / 12 as monthly_salary
from   instructor;
```

### 3.3.2 `where` 子句（The `where` Clause）

<sub>[P17]</sub>

- `where` 子句指定结果必须满足的条件，对应关系代数中的**选择谓词（selection predicate）**。
- 找出 `Comp. Sci.` 系的所有教师：

```sql
select name
from   instructor
where  dept_name = 'Comp. Sci.';
```

- SQL 允许使用逻辑连接词 `and`、`or`、`not`。
- 逻辑连接词的操作数可以是涉及比较运算符 `<`、`<=`、`>`、`>=`、`=`、`<>` 的表达式。
- 比较运算也可以作用于算术表达式的结果。
- 找出 `Comp. Sci.` 系中工资大于 `70000` 的所有教师：

```sql
select name
from   instructor
where  dept_name = 'Comp. Sci.' and salary > 70000;
```

![Comp. Sci. 系工资大于 70000 的教师查询结果](./assets/ch03/s17_fig1.png)

> **图 3-2（P17 查询结果）**：仅返回 `Katz` 和 `Brandt`。

### 3.3.3 `from` 子句与多表连接示例（The `from` Clause）

<sub>[P18–P19]</sub>

- `from` 子句列出查询涉及的关系，对应关系代数中的**笛卡尔积（Cartesian product）**运算。
- 计算 `instructor × teaches`：

```sql
select *
from   instructor, teaches;
```

  - 生成所有可能的 `instructor–teaches` 元组对，包含两个关系的全部属性。
  - 对于同名公共属性（如 `ID`），结果表中的属性会加上关系名前缀区分（如 `instructor.ID`）。
- 单纯的笛卡尔积通常用处不大，但与 `where` 子句条件结合（即关系代数中的选择运算）后非常有用。

**示例**（P19）：

1. 找出所有讲授过课程的教师姓名及其所授 `course_id`：

```sql
select name, course_id
from   instructor, teaches
where  instructor.ID = teaches.ID;
```

2. 找出 `Art` 系所有讲授过课程的教师姓名及其 `course_id`：

```sql
select name, course_id
from   instructor, teaches
where  instructor.ID = teaches.ID
  and  instructor.dept_name = 'Art';
```

![instructor 与 teaches 连接查询结果](./assets/ch03/s19_fig1.png)

> **图 3-3（P19 第一个查询的结果）**：共 15 条 `(name, course_id)` 记录（注意 `Brandt` 与 `CS-190` 出现了 2 次）。

---

## 3.4 附加基本运算（Additional Basic Operations）

<sub>[P20–P25]</sub>

### 3.4.1 更名运算（The Rename Operation）

<sub>[P20–P21]</sub>

- SQL 允许使用 `as` 子句对关系和属性进行重命名：`old-name as new-name`。
- 示例：找出工资高于 `Comp. Sci.` 系中**某位**教师的所有教师姓名：

```sql
select distinct T.name
from   instructor as T, instructor as S
where  T.salary > S.salary and S.dept_name = 'Comp. Sci.';
```

- 关键字 `as` 是可选的，可以省略：`instructor as T ≡ instructor T`。

#### 自连接示例（Self Join Example）

<sub>[P21]</sub>

![emp-super 关系示例](./assets/ch03/s21_fig1.jpg)

> **图 3-4（`emp-super` 关系，P21）**：记录员工及其直接上级（supervisor）的关系：`Bob→Alice`、`Mary→Susan`、`Alice→David`、`David→Mary`。

基于 `emp-super` 思考以下查询：

- 查找 `"Bob"` 的直接上级（一次查询即可）；
- 查找 `"Bob"` 的上级的上级（需一次自连接）；
- **能否找出 `"Bob"` 的全部上级（包括直接与间接上级）？**（仅用非递归的 `select-from-where` 无法处理任意层数的传递闭包，需借助第 5 章的递归查询 `with recursive`。）

### 3.4.2 字符串运算（String Operations）

<sub>[P22–P23]</sub>

SQL 提供了字符串模式匹配运算符 `like`，模式中使用两个特殊通配符：

- **百分号 `%`**：匹配任意子串（0 个或多个字符）；
- **下划线 `_`**：匹配任意单个字符。

示例：

- 找出姓名中包含子串 `"dar"` 的所有教师：

```sql
select name
from   instructor
where  name like '%dar%';
```

- 匹配包含字面量 `"100%"` 的字符串（使用 `escape` 指定转义字符 `\`）：

```sql
like '100\%' escape '\'
```

- **模式区分大小写（case sensitive）**。
- 模式匹配示例：
  - `'Intro%'`：匹配以 `"Intro"` 开头的任意字符串；
  - `'%Comp%'`：匹配包含 `"Comp"` 子串的任意字符串；
  - `'___'`：匹配恰好 3 个字符的任意字符串；
  - `'___%'`：匹配至少 3 个字符的任意字符串。
- SQL 还支持多种字符串运算，如：
  - 拼接（concatenation，使用 `||`）；
  - 大小写转换（upper/lower）；
  - 求字符串长度、提取子串等。

### 3.4.3 元组的显示次序（Ordering the Display of Tuples）

<sub>[P24]</sub>

- 按字母顺序列出所有教师姓名：

```sql
select distinct name
from   instructor
order by name;
```

- 可为每个属性指定 `desc`（降序）或 `asc`（升序）；默认升序（`asc`）：

```sql
order by name desc
```

- 支持按多个属性排序：

```sql
order by dept_name, name
```

### 3.4.4 `where` 子句谓词扩展（Where Clause Predicates）

<sub>[P25]</sub>

- **`between` 比较运算符**：包含边界值（`≥` 且 `≤`）。示例：找出工资在 \$90,000 至 \$100,000 之间的所有教师姓名：

```sql
select name
from   instructor
where  salary between 90000 and 100000;
```

- **元组比较（Tuple comparison）**：

```sql
select name, course_id
from   instructor, teaches
where  (instructor.ID, dept_name) = (teaches.ID, 'Biology');
```

---

## 3.5 集合运算（Set Operations）

<sub>[P26–P27]</sub>

SQL 提供三种集合运算：`union`（并）、`intersect`（交）、`except`（差）。

> 注：原 PPT P26 示例中简写了属性名 `sem`，与前文 `section` 表的 `semester` 属性对应，下方代码已统一为 `semester`。

- 找出在 2017 年秋季 **或** 2018 年春季开设的课程：

```sql
(select course_id from section where semester = 'Fall' and year = 2017)
union
(select course_id from section where semester = 'Spring' and year = 2018);
```

- 找出在 2017 年秋季 **且** 2018 年春季开设的课程：

```sql
(select course_id from section where semester = 'Fall' and year = 2017)
intersect
(select course_id from section where semester = 'Spring' and year = 2018);
```

- 找出在 2017 年秋季开设 **但不在** 2018 年春季开设的课程：

```sql
(select course_id from section where semester = 'Fall' and year = 2017)
except
(select course_id from section where semester = 'Spring' and year = 2018);
```

- **去重规则**（P27）：
  - `union`、`intersect`、`except` 均**自动去除重复元组**；
  - 若需保留所有重复元组，应分别使用：`union all`、`intersect all`、`except all`。

---

## 3.6 空值（Null Values）

<sub>[P28–P29]</sub>

- 元组的某些属性可能取空值，记作 `null`，表示**值未知（unknown）**或**值不存在（does not exist）**。
- **任何涉及 `null` 的算术表达式结果均为 `null`**，例如 `5 + null` 返回 `null`。
- 可使用谓词 `is null` 检查空值：

```sql
select name
from   instructor
where  salary is null;
```

- 当被检查值非空时，谓词 `is not null` 为真。
- **三值逻辑（Three-valued logic）**（P29）：
  - 除 `is null` 和 `is not null` 外，SQL 将**任何涉及 `null` 的比较运算结果视为 `unknown`**（如 `5 < null`、`null <> null`、`null = null` 均为 `unknown`）。
  - 布尔运算符需扩展至处理 `unknown`：
    - `and`：`(true and unknown) = unknown`，`(false and unknown) = false`，`(unknown and unknown) = unknown`
    - `or`：`(unknown or true) = true`，`(unknown or false) = unknown`，`(unknown or unknown) = unknown`
    - `not`：`(not unknown) = unknown`（按标准 SQL 三值逻辑补充）
  - 若 `where` 子句谓词求值结果为 `unknown`，则按 `false` 处理（该元组不入选结果）。

---

## 3.7 聚集函数（Aggregate Functions）

<sub>[P30–P34]</sub>

聚集函数作用于关系中某一列的**多重集（multiset）**取值，并返回单个值：

- `avg`：平均值
- `min`：最小值
- `max`：最大值
- `sum`：总和
- `count`：计数

### 3.7.1 基本示例（Aggregate Functions Examples）

<sub>[P31]</sub>

- 求计算机科学系教师的平均工资：

```sql
select avg(salary)
from   instructor
where  dept_name = 'Comp. Sci.';
```

- 求 2018 年春季学期授课的（去重）教师总数：

```sql
select count(distinct ID)
from   teaches
where  semester = 'Spring' and year = 2018;
```

- 求 `course` 关系中的元组总数：

```sql
select count(*)
from   course;
```

### 3.7.2 分组聚集：`group by` 子句

<sub>[P32–P33]</sub>

求每个系教师的平均工资：

```sql
select dept_name, avg(salary) as avg_salary
from   instructor
group by dept_name;
```

![按 dept_name 分组后的 instructor 关系](./assets/ch03/s32_fig1.png)

> **图 3-5（原书 Figure 3.13，P32）**：按 `dept_name` 分组后的 `instructor` 关系元组。

![每个系平均工资查询结果](./assets/ch03/s32_fig3.png)

> **图 3-6（原书 Figure 3.14，P32）**：上述 `group by` 查询的结果关系。

- **重要规则**（P33）：出现在 `select` 子句中但**未包含在聚集函数内**的属性，必须出现在 `group by` 列表中。

```sql
/* 错误查询（erroneous query）：ID 不在 group by 列表中 */
select dept_name, ID, avg(salary)
from   instructor
group by dept_name;
```

### 3.7.3 分组过滤：`having` 子句

<sub>[P34]</sub>

找出教师平均工资大于 `42000` 的所有系名及其平均工资：

```sql
select dept_name, avg(salary) as avg_salary
from   instructor
group by dept_name
having avg(salary) > 42000;
```

> **注意**：`having` 子句中的谓词在**分组形成之后**应用，而 `where` 子句中的谓词在**分组形成之前**应用。

---

## 3.8 嵌套子查询（Nested Subqueries）

<sub>[P35–P52]</sub>

SQL 提供子查询嵌套机制：**子查询（subquery）**是嵌套在另一个查询内部的 `select-from-where` 表达式。在基本查询结构中可在以下位置嵌套：

- **`from` 子句**：`ri` 可替换为任意合法子查询；
- **`where` 子句**：`P` 可替换为形如 `B <operation> (subquery)` 的表达式（`B` 为属性）；
- **`select` 子句**：`Ai` 可替换为生成**单个值**的子查询（标量子查询）。

### 3.8.1 集合成员资格（Set Membership：`in` / `not in`）

<sub>[P36–P38]</sub>

- 找出 2017 年秋季 **和** 2018 年春季都开设的课程：

```sql
select distinct course_id
from   section
where  semester = 'Fall' and year = 2017
  and  course_id in (select course_id
                     from   section
                     where  semester = 'Spring' and year = 2018);
```

- 找出 2017 年秋季开设 **但不在** 2018 年春季开设的课程：

```sql
select distinct course_id
from   section
where  semester = 'Fall' and year = 2017
  and  course_id not in (select course_id
                         from   section
                         where  semester = 'Spring' and year = 2018);
```

- 列出姓名既不是 `"Mozart"` 也不是 `"Einstein"` 的所有教师：

```sql
select distinct name
from   instructor
where  name not in ('Mozart', 'Einstein');
```

- 找出选修了 `ID` 为 `10101` 的教师所授课程段（section）的（去重）学生总数（注：该查询有更简洁的写法，此处仅用于演示 SQL 元组 `in` 特性）：

```sql
select count(distinct ID)
from   takes
where  (course_id, sec_id, semester, year) in
       (select course_id, sec_id, semester, year
        from   teaches
        where  teaches.ID = 10101);
```

### 3.8.2 集合比较（Set Comparison：`some` / `all`）

<sub>[P39–P43]</sub>

#### `some` 子句

<sub>[P40–P41]</sub>

找出工资高于 `Biology` 系**某位（至少一位）**教师的所有教师姓名：

```sql
/* 使用 > some */
select name
from   instructor
where  salary > some (select salary
                      from   instructor
                      where  dept_name = 'Biology');

/* 等价的自连接写法 */
select distinct T.name
from   instructor as T, instructor as S
where  T.salary > S.salary and S.dept_name = 'Biology';
```

> 注：原 PPT P40/P42 将 `dept_name` 漏写了下划线（`dept name`），此处已修正。

**`some` 子句的形式化定义**（对照 P41 原图核验）：

$$F \;\langle\text{comp}\rangle\; \mathbf{some}\; r \iff \exists t \in r \text{ such that } (F \;\langle\text{comp}\rangle\; t)$$

其中 $\langle\text{comp}\rangle$ 可为 $<, \le, >, =, \ne$（原 PPT 文本导出时将 `t` 误转为 `τ`，已对照渲染图修正）。

- $(5 < \mathbf{some}\ \{0, 5, 6\}) = \text{true}$（读作：5 小于关系中的某个元组）
- $(5 < \mathbf{some}\ \{0, 5\}) = \text{false}$
- $(5 = \mathbf{some}\ \{0, 5\}) = \text{true}$
- $(5 \ne \mathbf{some}\ \{0, 5\}) = \text{true}$（因为 $0 \ne 5$）
- $(= \mathbf{some}) \equiv \mathbf{in}$
- **但是**，$(\ne \mathbf{some}) \not\equiv \mathbf{not\ in}$！（易错点，原 PPT 渲染图在 `≡` 上有否定斜线）

#### `all` 子句

<sub>[P42–P43]</sub>

找出工资高于 `Biology` 系**所有**教师的所有教师姓名：

```sql
select name
from   instructor
where  salary > all (select salary
                     from   instructor
                     where  dept_name = 'Biology');
```

**`all` 子句的形式化定义**（对照 P43 原图核验）：

$$F \;\langle\text{comp}\rangle\; \mathbf{all}\; r \iff \forall t \in r \; (F \;\langle\text{comp}\rangle\; t)$$

- $(5 < \mathbf{all}\ \{0, 5, 6\}) = \text{false}$
- $(5 < \mathbf{all}\ \{6, 10\}) = \text{true}$
- $(5 = \mathbf{all}\ \{4, 5\}) = \text{false}$
- $(5 \ne \mathbf{all}\ \{4, 6\}) = \text{true}$（因为 $5 \ne 4$ 且 $5 \ne 6$）
- $(\ne \mathbf{all}) \equiv \mathbf{not\ in}$
- **但是**，$(= \mathbf{all}) \not\equiv \mathbf{in}$！（易错点，原 PPT 渲染图在 `≡` 上有否定斜线）

### 3.8.3 空关系测试（Test for Empty Relations：`exists` / `not exists`）

<sub>[P44–P46]</sub>

如果参数子查询非空，则 `exists` 结构返回 `true`（对照 P44 原图修正 Symbol 字体 `ρ` → `r`）：

- $\mathbf{exists}\; r \iff r \ne \emptyset$
- $\mathbf{not\ exists}\; r \iff r = \emptyset$

#### `exists` 与相关子查询示例

<sub>[P45]</sub>

找出同时在 2017 年秋季和 2018 年春季开设的所有课程：

```sql
select course_id
from   section as S
where  semester = 'Fall' and year = 2017
  and  exists (select *
               from   section as T
               where  semester = 'Spring' and year = 2018
                 and  S.course_id = T.course_id);
```

- **相关名称（Correlation name）**：外层查询中的变量 `S`；
- **相关子查询（Correlated subquery）**：引用了外层查询变量的内层查询。

#### `not exists` 示例（全称量词/除法语义）

<sub>[P46]</sub>

找出选修了 `Biology` 系开设的**所有**课程的学生：

- 利用集合性质：$X - Y = \emptyset \iff X \subseteq Y$。
- **注意**：无法使用 `= all` 及其变体表达此查询。

```sql
select distinct S.ID, S.name
from   student as S
where  not exists ((select course_id
                    from   course
                    where  dept_name = 'Biology')
                   except
                   (select T.course_id
                    from   takes as T
                    where  S.ID = T.ID));
```

- 第一个嵌套查询列出 `Biology` 系开设的全部课程；
- 第二个嵌套查询列出某位特定学生 `S` 选修的全部课程。

### 3.8.4 重复元组存在性测试（Test for Absence of Duplicate Tuples：`unique`）

<sub>[P47]</sub>

如果子查询结果中**不包含重复元组**，则 `unique` 结构求值为 `true`。

示例：找出 2017 年**至多开设一次**的所有课程：

```sql
select T.course_id
from   course as T
where  unique (select R.course_id
               from   section as R
               where  T.course_id = R.course_id
                 and  R.year = 2017);
```

### 3.8.5 `from` 子句中的子查询（Subqueries in the `from` Clause）

<sub>[P48–P49]</sub>

> 注：原 PPT P49 标题误拼为 *Subqueries in the Form Clause*，应为 `from` 子句。

SQL 允许在 `from` 子句中使用子查询表达式。示例：找出平均工资大于 \$42,000 的系及其教师平均工资（无需使用 `having` 子句）：

```sql
select dept_name, avg_salary
from   (select dept_name, avg(salary) as avg_salary
        from   instructor
        group by dept_name)
where  avg_salary > 42000;
```

另一种等价写法（为子查询结果关系及其属性显式命名）：

```sql
select dept_name, avg_salary
from   (select dept_name, avg(salary)
        from   instructor
        group by dept_name) as dept_avg(dept_name, avg_salary)
where  avg_salary > 42000;
```

### 3.8.6 `with` 子句（With Clause）

<sub>[P50–P51]</sub>

`with` 子句提供一种定义**临时关系（temporary relation）**的方式，其定义仅对包含该 `with` 子句的查询有效。

示例 1（P50）：找出具有最大预算（budget）的所有系：

> 注：原 PPT 写作 `department.name`，按大学数据库模式应为 `department.dept_name`（下文保留原意并作标注）。

```sql
with max_budget(value) as
    (select max(budget)
     from   department)
select department.dept_name
from   department, max_budget
where  department.budget = max_budget.value;
```

示例 2（P51）：使用 `with` 子句表达复杂查询——找出工资总额大于所有系工资总额平均值的所有系：

```sql
with dept_total(dept_name, value) as
    (select dept_name, sum(salary)
     from   instructor
     group by dept_name),
dept_total_avg(value) as
    (select avg(value)
     from   dept_total)
select dept_name
from   dept_total, dept_total_avg
where  dept_total.value > dept_total_avg.value;
```

### 3.8.7 标量子查询（Scalar Subquery）

<sub>[P52]</sub>

**标量子查询（scalar subquery）**是指用于期望出现**单个值**的位置的子查询。

示例：列出所有系及每个系的教师人数：

```sql
select dept_name,
       (select count(*)
        from   instructor
        where  department.dept_name = instructor.dept_name)
       as num_instructors
from   department;
```

- 如果标量子查询返回**超过一个**结果元组，将在**运行时报错（runtime error）**。

---

## 3.9 数据库的修改（Modification of the Database）

<sub>[P53–P61]</sub>

数据库的修改包含三类操作：从给定关系删除元组、向给定关系插入新元组、更新给定关系中部分元组的属性值。

### 3.9.1 删除（Deletion）

<sub>[P54–P55]</sub>

- 删除所有教师：

```sql
delete from instructor;
```

- 删除 `Finance` 系的所有教师：

```sql
delete from instructor
where  dept_name = 'Finance';
```

- 删除位于 `Watson` 大楼的系所关联的所有教师元组：

```sql
delete from instructor
where  dept_name in (select dept_name
                     from   department
                     where  building = 'Watson');
```

- **删除时的自引用问题**（P55）：删除工资低于平均工资的所有教师。
  - 问题：随着元组从 `instructor` 中不断删除，平均工资会随之变化。
  - SQL 采用的解决方案：**先**计算 `avg(salary)` 并找出所有待删除元组；**然后**删除上述元组（不再重新计算平均值或重新测试元组）。

```sql
delete from instructor
where  salary < (select avg(salary)
                 from   instructor);
```

### 3.9.2 插入（Insertion）

<sub>[P56–P57]</sub>

- 向 `course` 添加一个新元组（两种等价写法）：

```sql
insert into course
    values ('CS-437', 'Database Systems', 'Comp. Sci.', 4);

insert into course (course_id, title, dept_name, credits)
    values ('CS-437', 'Database Systems', 'Comp. Sci.', 4);
```

- 向 `student` 添加一个 `tot_cred` 为 `null` 的新元组（原 PPT 正文误拼为 `tot_creds`）：

```sql
insert into student
    values ('3003', 'Green', 'Finance', null);
```

- **用查询结果插入**（P57）：让音乐系中已修满超过 144 学分的每位学生成为音乐系教师，工资为 \$18,000（原 PPT 误作 `total_cred`，已统一为模式中的 `tot_cred`）：

```sql
insert into instructor
    select ID, name, dept_name, 18000
    from   student
    where  dept_name = 'Music' and tot_cred > 144;
```

- **先求值后插入规则**：`select-from-where` 语句会在其任何结果被插入关系之前**完全求值**；否则像 `insert into table1 select * from table1` 这样的查询就会引发问题（无限插入）。

### 3.9.3 更新（Updates）

<sub>[P58–P61]</sub>

- 给所有教师涨薪 5%：

```sql
update instructor
set    salary = salary * 1.05;
```

- 给工资低于 `70000` 的教师涨薪 5%：

```sql
update instructor
set    salary = salary * 1.05
where  salary < 70000;
```

- 给工资低于平均工资的教师涨薪 5%：

```sql
update instructor
set    salary = salary * 1.05
where  salary < (select avg(salary)
                 from   instructor);
```

#### 多条件更新与 `case` 语句

<sub>[P59–P60]</sub>

给工资超过 \$100,000 的教师涨薪 3%，其余教师涨薪 5%：

- 写法一：两条 `update` 语句（**执行顺序至关重要**）：

```sql
update instructor
set    salary = salary * 1.03
where  salary > 100000;

update instructor
set    salary = salary * 1.05
where  salary <= 100000;
```

- 写法二（推荐）：使用 `case` 语句一次完成：

```sql
update instructor
set    salary = case
                    when salary <= 100000 then salary * 1.05
                    else salary * 1.03
                end;
```

#### 带标量子查询的更新（Updates with Scalar Subqueries）

<sub>[P61]</sub>

重新计算并更新所有学生的 `tot_cred` 值（原 PPT 正文误写为 `tot_creds` 且 SQL 中误写 `takes.ID.and`，已修正）：

```sql
update student S
set    tot_cred = (select sum(credits)
                   from   takes, course
                   where  takes.course_id = course.course_id
                     and  S.ID = takes.ID
                     and  takes.grade <> 'F'
                     and  takes.grade is not null);
```

- 对于尚未修过任何课程的学生，上述查询会将 `tot_cred` 设为 `null`。
- 若希望设为 `0`，可用以下 `case` 表达式替代 `sum(credits)`：

```sql
case
    when sum(credits) is not null then sum(credits)
    else 0
end
```
