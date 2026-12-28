# 第 4 章：中级 SQL（Chapter 4: Intermediate SQL）

> 来源：*Database System Concepts*（第 7 版，Silberschatz, Korth & Sudarshan）原版英文 PPT `ch4.pptx`。
> 本章共 58 页可见幻灯片（已跳过原 PPT 中的隐藏页 **P10、P11、P12**，共 3 页），已全部保留并按原书脉络重组层级；部分图片编号差异（如 P19 抽取时 fig1/fig2 对调）与 P21 重复页（与 P19 相同，图片已去重）均已对照原 PPT 渲染图核验。

> [!TIP] 复习重点关联
> 第 3–5 章的 **SQL 语言**是本课程期末核心考点（见 [复习重点.md](../复习提纲/复习重点.md)）。本章重点包括连接表达式（自然连接、内连接、外连接及 `on`/`using`）、视图定义/展开/物化/更新限制、事务基础、完整性约束、SQL 扩展数据类型、索引创建与授权（`grant`/`revoke`/角色）。

## 本章脉络

1. [连接表达式](#41-连接表达式join-expressions)
2. [视图](#42-视图views)
3. [事务](#43-事务transactions)
4. [完整性约束](#44-完整性约束integrity-constraints)
5. [SQL 数据类型与模式](#45-sql-数据类型与模式sql-data-types-and-schemas)
6. [SQL 中的索引定义](#46-sql-中的索引定义index-definition-in-sql)
7. [授权](#47-授权authorization)

---

## 4.1 连接表达式（Join Expressions）

<sub>[P3–P21]</sub>

- **连接运算（Join operations）**以两个关系为输入，并返回另一个关系作为结果。
- 连接运算本质上是一种笛卡尔积，它要求两个关系中的元组在某种条件下相匹配，同时还指定结果关系中应包含哪些属性。
- 连接运算通常作为子查询表达式出现在 `from` 子句中。
- 三种连接类型：**自然连接（Natural join）**、**内连接（Inner join）**、**外连接（Outer join）**。

### 4.1.1 自然连接（Natural Join in SQL）

<sub>[P4–P8]</sub>

- 自然连接将两个关系中在**所有公共属性**上取值相同的元组进行匹配，且每个公共列只保留一份副本。
- 示例：列出学生姓名及其所修课程的课程号（注：原 PPT P4 题干误写为 *instructors ... taught* 且 `from students`，实际 SQL 查询的是 `student` 与 `takes`）：

```sql
/* 传统写法 */
select name, course_id
from   student, takes
where  student.ID = takes.ID;

/* 使用 natural join 的等价写法 */
select name, course_id
from   student natural join takes;
```

- `from` 子句中可以通过多个 `natural join` 组合多个关系：

```sql
select A1, A2, ..., An
from   r1 natural join r2 natural join ... natural join rn
where  P;
```

![student 关系示例](./assets/ch04/s06_fig1.jpg)

> **图 4-1（`student` 关系，P6）**

![takes 关系示例](./assets/ch04/s07_fig1.jpg)

> **图 4-2（`takes` 关系，P7）**

![student natural join takes 结果](./assets/ch04/s08_fig1.jpg)

> **图 4-3（`student natural join takes` 结果，P8）**：公共属性 `ID` 只保留一列。

### 4.1.2 自然连接的陷阱（Dangerous in Natural Join）

<sub>[P9]</sub>

- 务必警惕**同名但语义无关的属性**被错误地做等值匹配。
- 示例：列出学生姓名及其所选课程的课程名称（原 PPT 误作 *students instructors*）：

```sql
/* 正确写法：仅在 course_id 上匹配 */
select name, title
from   student natural join takes, course
where  takes.course_id = course.course_id;

/* 错误写法：会同时错误地要求 student.dept_name = course.dept_name */
select name, title
from   student natural join takes natural join course;
```

- 错误写法会漏掉所有“学生选修了非本系开设课程”的 `(name, title)` 元组对；正确写法则能完整输出这些元组对。

### 4.1.3 外连接（Outer Join）

<sub>[P13–P17]</sub>

> 注：原 PPT 的 P10–P12 为隐藏页，已跳过。

- 外连接是对连接运算的扩展，用于**避免信息丢失（loss of information）**。
- 它先计算连接，再将一个关系中未与另一个关系匹配的元组也加入结果中，缺失的属性值以 `null` 填充。
- 外连接的三种形式：
  - **左外连接（left outer join）**：`⟕`
  - **右外连接（right outer join）**：`⟖`
  - **全外连接（full outer join）**：`⟗`

#### 示例关系（P14）

![course 关系](./assets/ch04/s14_fig1.jpg)

> **图 4-4（`course` 关系，P14）**：缺少 `CS-347` 的课程信息。

![prereq 关系](./assets/ch04/s14_fig2.jpg)

> **图 4-5（`prereq` 关系，P14）**：缺少 `CS-315` 的先修课信息。

#### 三种外连接结果（P15–P17）

- **左外连接**：`course natural left outer join prereq`（关系代数：`course ⟕ prereq`）

![course natural left outer join prereq 结果](./assets/ch04/s15_fig1.jpg)

> **图 4-6（左外连接结果，P15）**：保留 `course` 中未匹配的 `CS-315`，其 `prereq_id` 填为 `null`。

- **右外连接**：`course natural right outer join prereq`（关系代数：`course ⟖ prereq`）

![course natural right outer join prereq 结果](./assets/ch04/s16_fig1.jpg)

> **图 4-7（右外连接结果，P16）**：保留 `prereq` 中未匹配的 `CS-347`，其 `title`、`dept_name`、`credits` 填为 `null`。

- **全外连接**：`course natural full outer join prereq`（关系代数：`course ⟗ prereq`）

![course natural full outer join prereq 结果](./assets/ch04/s17_fig1.jpg)

> **图 4-8（全外连接结果，P17）**：同时保留 `CS-315` 和 `CS-347`。

### 4.1.4 连接类型与连接条件（Join Types and Conditions）

<sub>[P18–P21]</sub>

- **连接条件（Join condition）**：定义两个关系中的哪些元组相互匹配。
- **连接类型（Join type）**：定义如何处理每个关系中未与另一关系匹配（根据连接条件判定）的元组。

![Join types 与 Join conditions 汇总表](./assets/ch04/s18_fig1.jpg)

> **图 4-9（连接类型与连接条件，P18）**：连接类型包括 `inner join`、`left outer join`、`right outer join`、`full outer join`；连接条件包括 `natural`、`on <predicate>`、`using (A1, A2, ..., An)`。

#### 连接条件示例（P19–P21）

> 注：原 PPT P21 内容与 P19 完全重复，已合并并去重图片；此外抽取脚本将 P19 的 `fig1`/`fig2` 顺序对调，下方已按渲染图正确对应。

1. `course natural right outer join prereq`（P19 / P21）：

![course natural right outer join prereq 结果（P19/P21）](./assets/ch04/s19_fig2.jpg)

> **图 4-10（自然右外连接结果，P19 & P21）**：共 3 行（`BIO-301`、`CS-190`、`CS-347`）。

2. `course full outer join prereq using (course_id)`（P19 / P21）：

![course full outer join prereq using (course_id) 结果（P19/P21）](./assets/ch04/s19_fig1.jpg)

> **图 4-11（使用 `using (course_id)` 的全外连接结果，P19 & P21）**：共 4 行，`course_id` 合并为一列。

3. `course inner join prereq on course.course_id = prereq.course_id`（P20）：

![course inner join prereq on course.course_id = prereq.course_id 结果](./assets/ch04/s20_fig1.jpg)

> **图 4-12（带 `on` 条件的内连接结果，P20）**：思考：它与自然连接的区别在于——`on` 条件**会保留两份 `course_id` 列**，而 `natural join` 只保留一份。

4. `course left outer join prereq on course.course_id = prereq.course_id`（P20）：

![course left outer join prereq on course.course_id = prereq.course_id 结果](./assets/ch04/s20_fig2.jpg)

> **图 4-13（带 `on` 条件的左外连接结果，P20）**：未匹配的 `CS-315` 行中，右侧关系的 `prereq_id` 与第二个 `course_id` 均填为 `null`。

---

## 4.2 视图（Views）

<sub>[P22–P33]</sub>

### 4.2.1 视图的概念与定义（View Definition）

<sub>[P22–P24]</sub>

- 某些情况下，不希望所有用户看到完整的逻辑模型（即数据库中实际存储的所有关系）。
  - 例如：某人员只需查看教师姓名和系名，而不能查看工资，则其应看到的关系为：
    `select ID, name, dept_name from instructor`
- **视图（view）**提供一种对特定用户隐藏部分数据的机制。任何不属于概念模型、而是作为“**虚关系（virtual relation）**”呈现给用户的关系都称为视图。
- 视图定义语法：

```sql
create view v as <query expression>;
```

  其中 `<query expression>` 是任意合法的 SQL 表达式，`v` 为视图名。一旦定义，即可像普通关系一样使用 `v`。

- **重要区别**：定义视图并**不是**立即执行查询并创建新关系，而是**保存该查询表达式**；后续使用该视图的查询中会将其表达式代入替换。

**示例**（P24）：

```sql
/* 不包含工资的教师视图 */
create view faculty as
    select ID, name, dept_name
    from   instructor;

/* 使用视图查询生物系教师 */
select name
from   faculty
where  dept_name = 'Biology';

/* 各系工资总额视图 */
create view departments_total_salary(dept_name, total_salary) as
    select dept_name, sum(salary)
    from   instructor
    group by dept_name;
```

### 4.2.2 基于其他视图定义的视图与视图展开（View Expansion）

<sub>[P25–P28]</sub>

- 一个视图可用于定义另一个视图：
  - **直接依赖（directly depends on）**：若 `v2` 出现在定义 `v1` 的表达式中，则称 `v1` 直接依赖于 `v2`。
  - **依赖（depends on）**：若 `v1` 直接依赖于 `v2`，或存在从 `v1` 到 `v2` 的依赖路径，则称 `v1` 依赖于 `v2`。
  - **递归视图（recursive）**：若视图 `v` 依赖于其自身，则称其为递归视图。

示例（P26）：

```sql
create view physics_fall_2017 as
    select course.course_id, sec_id, building, room_number
    from   course, section
    where  course.course_id = section.course_id
      and  course.dept_name = 'Physics'
      and  section.semester = 'Fall'
      and  section.year = '2017';

create view physics_fall_2017_watson as
    select course_id, room_number
    from   physics_fall_2017
    where  building = 'Watson';
```

**视图展开（View Expansion）**（P27–P28）：

将 `physics_fall_2017_watson` 展开后等价于：

```sql
create view physics_fall_2017_watson as
    select course_id, room_number
    from   (select course.course_id, building, room_number
            from   course, section
            where  course.course_id = section.course_id
              and  course.dept_name = 'Physics'
              and  section.semester = 'Fall'
              and  section.year = '2017')
    where  building = 'Watson';
```

一般性地，设视图 `v1` 由表达式 `e1` 定义，视图展开反复执行以下替换步骤：

```text
repeat
    在 e1 中查找任意视图关系 vi
    用定义 vi 的表达式替换 vi
until e1 中不再包含视图关系
```

只要视图定义不是递归的，该循环就一定会终止。

### 4.2.3 物化视图（Materialized Views）

<sub>[P29]</sub>

- 某些数据库系统允许将视图关系**物理存储**下来，在定义视图时创建其物理副本，这类视图称为**物化视图（materialized view）**。
- 当定义物化视图所依赖的底层关系发生更新时，物化视图结果会过期，因此需要**视图维护（view maintenance）**——每当底层关系更新时同步更新物化视图。

### 4.2.4 视图的更新（Update of a View）

<sub>[P30–P33]</sub>

**示例 1：向单表视图插入缺失属性**（P30）：

```sql
insert into faculty values ('30765', 'Green', 'Music');
```

该插入必须转换为对 `instructor` 关系的插入，而 `instructor` 需要 `salary` 属性值。通常有两种处理方法：

- 拒绝该插入；
- 将 `('30765', 'Green', 'Music', null)` 插入 `instructor` 关系。

**示例 2：某些更新无法唯一转换**（P31）：

```sql
create view instructor_info as
    select ID, name, building
    from   instructor, department
    where  instructor.dept_name = department.dept_name;

insert into instructor_info values ('69987', 'White', 'Taylor');
```

存在的问题：

- 若 `Taylor` 大楼有多个系，应插入哪个系？
- 若 `Taylor` 大楼没有任何系，如何处理？

**示例 3：某些更新根本无法转换**（P32）：

```sql
create view history_instructors as
    select *
    from   instructor
    where  dept_name = 'History';
```

若向 `history_instructors` 插入 `('25566', 'Brown', 'Biology', 100000)`，会发生什么？（该元组不满足视图定义条件 `dept_name = 'History'`。）

**SQL 中的视图更新条件**（P33）：绝大多数 SQL 实现仅允许对**简单视图（simple views）**进行更新，需同时满足：

1. `from` 子句中**只有**一个数据库关系；
2. `select` 子句仅包含该关系的属性名，**不含**任何表达式、聚集或 `distinct` 声明；
3. 未在 `select` 子句中列出的任何属性都可以被设为 `null`；
4. 查询不包含 `group by` 或 `having` 子句。

---

## 4.3 事务（Transactions）

<sub>[P34]</sub>

- **事务（transaction）**由一系列查询和/或更新语句组成，是工作的逻辑“单元（unit）”。
- SQL 标准规定，当某条 SQL 语句开始执行时，事务即**隐式开始**。
- 事务必须以下列语句之一结束：
  - `commit work`：将事务执行的更新**永久写入**数据库；
  - `rollback work`：将事务中所有 SQL 语句执行的更新**全部撤销**。
- **原子事务（Atomic transaction）**：要么全部执行成功，要么完全回滚（仿佛从未发生过）。
- 并发事务之间需保持**隔离（Isolation）**。

---

## 4.4 完整性约束（Integrity Constraints）

<sub>[P35–P45]</sub>

完整性约束用于防止数据库受到意外破坏，确保经授权的修改不会导致数据一致性丧失。例如：

- 支票账户余额必须大于 \$10,000.00；
- 银行员工时薪必须至少为 \$4.00；
- 客户必须拥有（非空）电话号码。

### 4.4.1 单个关系上的约束（Constraints on a Single Relation）

<sub>[P36–P39]</sub>

- `not null`
- `primary key`
- `unique`
- `check (P)`（`P` 为谓词）

#### `not null` 约束（P37）

```sql
name   varchar(20) not null
budget numeric(12, 2) not null
```

#### `unique` 约束（P38）

```sql
unique (A1, A2, ..., Am)
```

- 声明属性 `(A1, A2, ..., Am)` 构成一个**候选码（candidate key）**。
- 与主码（primary key）不同，候选码**允许取 `null` 值**。

#### `check` 子句（P39）

`check (P)` 指定关系中每个元组都必须满足的谓词 `P`。示例：确保 `semester` 只能是 `'Fall'`、`'Winter'`、`'Spring'` 或 `'Summer'`（原 PPT `time slot id` 已修正为 `time_slot_id`）：

```sql
create table section (
    course_id     varchar(8),
    sec_id        varchar(8),
    semester      varchar(6),
    year          numeric(4, 0),
    building      varchar(15),
    room_number   varchar(7),
    time_slot_id  varchar(4),
    primary key (course_id, sec_id, semester, year),
    check (semester in ('Fall', 'Winter', 'Spring', 'Summer'))
);
```

### 4.4.2 参照完整性（Referential Integrity）

<sub>[P40–P43]</sub>

- 参照完整性确保：在一个关系的某组属性上出现的值，也一定出现在另一个关系的某组属性上。
  - 例如：若 `instructor` 的某个元组中系名为 `"Biology"`，则 `department` 关系中必然存在 `"Biology"` 对应的元组。
- 设属性集 $A$ 同时出现在关系 $R$ 和 $S$ 中，且 $A$ 是 $S$ 的主码；如果 $R$ 中出现的任何 $A$ 取值也都出现在 $S$ 中，则称 $A$ 是 $R$ 的**外码（foreign key）**。

```sql
/* 默认引用被参照表的主码属性 */
foreign key (dept_name) references department

/* 也可显式列出被参照表的属性 */
foreign key (dept_name) references department (dept_name)
```

#### 参照完整性中的级联操作（Cascading Actions）

<sub>[P42]</sub>

当违反参照完整性约束时，常规做法是拒绝导致违约的操作。对于删除或更新操作，也可指定级联等替代动作：

```sql
create table course (
    ...
    dept_name varchar(20),
    foreign key (dept_name) references department
        on delete cascade
        on update cascade,
    ...
);
```

除 `cascade` 外，还可以使用：

- `set null`
- `set default`

#### 事务期间的完整性约束违约（P43）

考虑自引用表 `person`（原 PPT 省略了主外码括号，已按标准 SQL 补全）：

```sql
create table person (
    ID      char(10),
    name    char(40),
    mother  char(10),
    father  char(10),
    primary key (ID),
    foreign key (father) references person,
    foreign key (mother) references person
);
```

如何在不违反约束的前提下插入元组？

- 先插入某人的父母记录，再插入该人记录；
- 或者先将 `father` 和 `mother` 置为 `null`，待插入所有人员后再更新（若这两个属性声明了 `not null` 则不可行）；
- 或者**延迟约束检查（defer constraint checking）**。

### 4.4.3 复杂 `check` 条件与断言（Assertions）

<sub>[P44–P45]</sub>

- **`check` 子句中的子查询**（P44）：谓词可以是包含子查询的任意谓词：

```sql
check (time_slot_id in (select time_slot_id from time_slot))
```

  该条件表明 `section` 中每个元组的 `time_slot_id` 必须是 `time_slot` 关系中真实存在的时间段标识。不仅在向 `section` 插入或修改元组时需检查，当 `time_slot` 关系发生变化时也必须检查。

- **断言（Assertions）**（P45）：断言是一个表达“希望数据库始终满足的某种条件”的谓词。例如：
  - `student` 关系中每个元组的 `tot_cred` 必须等于该学生成功修完课程的学分总和；
  - 同一位教师在同一学期的同一时间段内不能在两间不同教室授课。

```sql
create assertion <assertion-name> check (<predicate>);
```

---

## 4.5 SQL 数据类型与模式（SQL Data Types and Schemas）

<sub>[P46–P49]</sub>

### 4.5.1 内置日期时间类型（Built-in Data Types in SQL）

<sub>[P46]</sub>

- **`date`**：日期，包含 4 位年、月、日。示例：`date '2005-7-27'`
- **`time`**：一天中的时刻（时、分、秒）。示例：`time '09:00:30'`、`time '09:00:30.75'`
- **`timestamp`**：日期加上一天中的时刻。示例：`timestamp '2005-7-27 09:00:30.75'`
- **`interval`**：时间段。示例：`interval '1' day`
  - 两个 `date`/`time`/`timestamp` 值相减得到一个 `interval` 值；
  - `interval` 值可以加到 `date`/`time`/`timestamp` 值上。

### 4.5.2 大对象类型（Large-Object Types）

<sub>[P47]</sub>

大对象（照片、视频、CAD 文件等）使用以下类型存储：

- **`blob`（binary large object）**：二进制大对象——一大段未经解释的二进制数据（其解释工作交由数据库系统之外的应用程序完成）。
- **`clob`（character large object）**：字符大对象——一大段字符数据。
- 当查询返回大对象时，返回的是一个**指针（pointer）**，而非大对象数据本身。

### 4.5.3 用户定义类型与域（User-Defined Types & Domains）

<sub>[P48–P49]</sub>

- **用户定义类型（`create type`）**（P48）：

```sql
create type Dollars as numeric(12, 2) final;

create table department (
    dept_name  varchar(20),
    building   varchar(15),
    budget     Dollars
);
```

- **用户定义域（`create domain`，SQL-92）**（P49）：类型与域非常相似，区别在于**域上可以指定约束**（如 `not null`、`check`）：

```sql
create domain person_name char(20) not null;

create domain degree_level varchar(10)
    constraint degree_level_test
        check (value in ('Bachelors', 'Masters', 'Doctorate'));
```

---

## 4.6 SQL 中的索引定义（Index Definition in SQL）

<sub>[P50–P51]</sub>

- 许多查询只引用表中很小一部分记录；若每次都扫描全表寻找特定值的记录，效率非常低。
- **索引（index）**是建立在关系某属性上的一种数据结构，使数据库系统能高效定位该属性取指定值的元组，而无需扫描全表。
- 创建索引语法：

```sql
create index <name> on <relation-name> (attribute);
```

示例（P51）：

```sql
create table student (
    ID         varchar(5),
    name       varchar(20) not null,
    dept_name  varchar(20),
    tot_cred   numeric(3, 0) default 0,
    primary key (ID)
);

create index studentID_index on student(ID);
```

于是以下查询可直接利用索引定位记录，而无需扫描 `student` 的全部元组：

```sql
select *
from   student
where  ID = '12345';
```

---

## 4.7 授权（Authorization）

<sub>[P52–P60]</sub>

### 4.7.1 权限类型（Privileges）

<sub>[P52–P53]</sub>

可针对数据库的不同部分为用户授予多种形式的授权，每种授权称为一种**权限（privilege）**：

**数据操作权限**（P52）：

- **Read**：允许读取，不允许修改数据；
- **Insert**：允许插入新数据，不允许修改已有数据；
- **Update**：允许修改数据，不允许删除数据；
- **Delete**：允许删除数据。

**模式修改权限**（P53）：

- **Index**：允许创建和删除索引；
- **Resources**：允许创建新关系；
- **Alteration**：允许在关系中添加或删除属性；
- **Drop**：允许删除关系。

### 4.7.2 SQL 中的授权语句（`grant`）

<sub>[P54–P55]</sub>

```sql
grant <privilege list> on <relation or view> to <user list>;
```

`<user list>` 可以是：

- 用户 ID（user-id）；
- `public`（允许所有合法用户获得该权限）；
- 角色（role）。

示例：

```sql
grant select on department to Amit, Satoshi;
```

- 在**视图**上授予权限，并**不意味着**在底层关系上授予任何权限。
- 授权者（grantor）本身必须已持有相应对象上的该权限（或者是数据库管理员 DBA）。

SQL 中的具体权限关键字（P55）：

- `select`：允许读关系，或使用视图查询；例如：`grant select on instructor to U1, U2, U3;`
- `insert`：允许插入元组；
- `update`：允许使用 SQL `update` 语句修改；
- `delete`：允许删除元组；
- `all privileges`：所有允许权限的简写形式。

### 4.7.3 权限回收（`revoke`）

<sub>[P56]</sub>

```sql
revoke <privilege list> on <relation or view> from <user list>;
```

示例：

```sql
revoke select on student from U1, U2, U3;
```

- `<privilege list>` 可用 `all` 表示回收被回收者持有的全部权限。
- 若 `<user list>` 包含 `public`，则除被显式单独授权的用户外，所有用户都将失去该权限。
- 若同一用户的同一权限曾由**不同授权者**多次授予，则回收其中一次后该用户可能仍保留该权限。
- 所有**依赖于**被回收权限的权限也会一并被回收（级联回收）。

### 4.7.4 角色（Roles）

<sub>[P57–P58]</sub>

角色用于根据访问/更新数据库权限的不同来区分各类用户：

```sql
/* 创建角色（原 PPT 误作 create a role） */
create role <name>;

/* 将角色授予用户 */
grant <role> to <users>;
```

示例（P58）：

```sql
create role instructor;
grant instructor to Amit;

/* 向角色授予权限 */
grant select on takes to instructor;

/* 角色可授予用户，也可授予其他角色 */
create role teaching_assistant;
grant teaching_assistant to instructor;  -- instructor 继承 teaching_assistant 的所有权限

/* 角色链 */
create role dean;
grant instructor to dean;
grant dean to Satoshi;
```

### 4.7.5 视图授权与其他授权特性

<sub>[P59–P60]</sub>

**视图上的授权**（P59）：

```sql
create view geo_instructor as
    (select *
     from   instructor
     where  dept_name = 'Geology');

grant select on geo_instructor to geo_staff;
```

假设 `geo_staff` 成员执行 `select * from geo_instructor;`，需要思考两个问题：

- 如果 `geo_staff` 没有 `instructor` 表的权限会怎样？（仍可查询，权限基于视图创建者而非查询者检查。）
- 如果**视图创建者**本身没有 `instructor` 表的某些权限会怎样？（不能越权授予其自身未拥有的权限。）

**其他授权特性**（P60）：

- **`references` 权限**（用于创建外码；原 PPT 误写为单数 `reference`）：

```sql
grant references (dept_name) on department to Mariano;
```

  （思考：为什么需要此权限？因为外码约束会限制对被参照表元组的删除/更新操作。）

- **权限的转授与回收方式**：

```sql
grant select on department to Amit with grant option;

revoke select on department from Amit, Satoshi cascade;
revoke select on department from Amit, Satoshi restrict;
```
