# 第 5 章：高级 SQL（Chapter 5: Advanced SQL）

> 来源：*Database System Concepts*（第 7 版，Silberschatz, Korth & Sudarshan）原版英文 PPT `ch5.pptx`。
> 本章共 71 页可见幻灯片（已跳过原 PPT 中的隐藏页 **P34、P35、P36、P38、P39、P41、P45、P53、P69**，共 9 页），已全部保留并按原书脉络重组层级；Java/JDBC、嵌入式 SQL 及高级聚合代码均保持英文标识符并修正了原 PPT 中的若干语法/拼写小错（已标注）。

> [!TIP] 复习重点关联
> **JDBC、ODBC** 以及 **SQL 高级特性**是本课程期末重点考察内容（见 [复习重点.md](../复习提纲/复习重点.md)）。请重点掌握 JDBC 连接与执行流程、`PreparedStatement` 防 SQL 注入、元数据、事务控制、ODBC、嵌入式 SQL 游标（`declare`/`open`/`fetch`/`close`/`SQLSTATE`）、函数与过程、触发器、递归查询及排名/窗口/OLAP 运算。

## 本章脉络

1. [从编程语言访问 SQL](#51-从编程语言访问-sqlaccessing-sql-from-a-programming-language)
   - [JDBC](#511-jdbc)
   - [SQLJ](#512-sqlj)
   - [ODBC](#513-odbc)
   - [嵌入式 SQL](#514-嵌入式-sql)
2. [函数与过程](#52-函数与过程functions-and-procedures)
3. [触发器](#53-触发器triggers)
4. [递归查询](#54-递归查询recursive-queries)
5. [高级聚集特性](#55-高级聚集特性advanced-aggregation-features)
   - [排名](#551-排名ranking)
   - [窗口](#552-窗口windowing)
   - [OLAP 与扩展聚集](#553-数据立方体与-olapdata-analysis-and-olap)

---

## 5.1 从编程语言访问 SQL（Accessing SQL from a Programming Language）

<sub>[P3–P29]</sub>

数据库程序员必须借助通用编程语言访问 SQL，至少出于两个原因（P3）：

1. SQL 不具备通用编程语言的全部表达能力，并非所有查询都能用 SQL 表达；
2. 非声明式动作（如打印报表、与用户交互、将查询结果发送到图形用户界面 GUI）无法在 SQL 内部完成。

从通用编程语言访问 SQL 的**两种途径**（P4）：

- **动态 SQL / 函数库 API**：通用程序通过一组函数连接并与数据库服务器通信（如 JDBC、ODBC）。
- **嵌入式 SQL（Embedded SQL）**：SQL 语句在**编译时**被翻译为函数调用；在运行时，这些函数调用通过提供动态 SQL 能力的 API 连接数据库。

### 5.1.1 JDBC

<sub>[P5–P20]</sub>

- **JDBC** 是用于与支持 SQL 的数据库系统通信的 Java API。
- JDBC 支持数据查询、更新、获取查询结果，以及**元数据（metadata）检索**（例如查询数据库中有哪些关系，以及各关系属性的名称和类型）。
- 与数据库通信的基本模型（P6）：
  1. 打开连接（Open a connection）；
  2. 创建 `"statement"` 对象；
  3. 使用 statement 对象发送查询/更新并获取结果；
  4. 使用异常机制（exception mechanism）处理错误。

#### 连接数据库与资源管理（P7–P8）

Java 7 及 JDBC 4 起推荐的 `try-with-resources` 语法（`try (...)` 中打开的资源在 `try` 块结束时自动关闭）：

```java
public static void JDBCexample(String dbid, String userid, String passwd) {
    try (Connection conn = DriverManager.getConnection(
             "jdbc:oracle:thin:@db.yale.edu:2000:univdb", userid, passwd);
         Statement stmt = conn.createStatement();
    ) {
        // ... Do Actual Work ...
    } catch (SQLException sqle) {
        System.out.println("SQLException : " + sqle);
    }
}
```

较老版本 Java / JDBC 的写法（JDBC 4 起不再需要显式调用 `Class.forName`）：

```java
public static void JDBCexample(String dbid, String userid, String passwd) {
    try {
        Class.forName("oracle.jdbc.driver.OracleDriver");
        Connection conn = DriverManager.getConnection(
            "jdbc:oracle:thin:@db.yale.edu:2000:univdb", userid, passwd);
        Statement stmt = conn.createStatement();
        // ... Do Actual Work ...
        stmt.close();
        conn.close();
    } catch (SQLException sqle) {
        System.out.println("SQLException : " + sqle);
    }
}
```

#### 执行更新与查询（P9–P11）

```java
// 更新数据库
try {
    stmt.executeUpdate(
        "insert into instructor values('77987', 'Kim', 'Physics', 98000)");
} catch (SQLException sqle) {
    System.out.println("Could not insert tuple. " + sqle);
}

// 执行查询并遍历打印结果
ResultSet rset = stmt.executeQuery(
    "select dept_name, avg(salary) " +
    "from instructor " +
    "group by dept_name");
while (rset.next()) {
    System.out.println(rset.getString("dept_name") + " " +
                       rset.getFloat(2));
}
```

JDBC 子主题概览（P10）：连接数据库、发送 SQL 语句、异常与资源管理、获取查询结果、预编译语句（Prepared Statements）、可调用语句（Callable Statements）、元数据特性、其他特性、从 Python 访问数据库。

结果字段读取与空值处理（P11）：

- 如果 `dept_name` 是 `select` 结果的第 1 列，则 `rs.getString("dept_name")` 与 `rs.getString(1)` 等价。
- 处理空值（原 PPT 误拼为 `Systems.out.println`，已修正）：

```java
int a = rs.getInt("a");
if (rs.wasNull()) System.out.println("Got null value");
```

#### 预编译语句与防 SQL 注入（Prepared Statement & SQL Injection，P12–P13）

```java
PreparedStatement pStmt = conn.prepareStatement(
    "insert into instructor values(?,?,?,?)");
pStmt.setString(1, "88877");
pStmt.setString(2, "Perry");
pStmt.setString(3, "Finance");
pStmt.setInt(4, 125000);
pStmt.executeUpdate();

pStmt.setString(1, "88878");
pStmt.executeUpdate();
```

> [!WARNING] 切勿通过字符串拼接构造包含用户输入的 SQL！
> 例如：`"insert into instructor values('" + ID + "', '" + name + "', '" + dept_name + "', " + balance + ")"`。如果 `name` 为 `"D'Souza"` 就会破坏 SQL 语法，更严重的是会引发 **SQL 注入（SQL Injection）**攻击。

**SQL 注入示例**（P13）：

假设查询通过字符串拼接构造：

```java
"select * from instructor where name = '" + name + "'"
```

如果用户输入 `X' or 'Y' = 'Y`，拼接后的 SQL 将变为：

```sql
select * from instructor where name = 'X' or 'Y' = 'Y'
```

攻击者甚至可以输入：`X'; update instructor set salary = salary + 10000; --`。

而 `PreparedStatement` 内部会自动转义特殊字符（等效于）：

```sql
select * from instructor where name = 'X\' or \'Y\' = \'Y'
```

因此**必须始终使用 `PreparedStatement` 并将用户输入作为参数传入**。

#### 元数据特性（Metadata Features，P14–P17）

1. **结果集元数据 `ResultSetMetaData`**（P14）：

```java
ResultSetMetaData rsmd = rs.getMetaData();
for (int i = 1; i <= rsmd.getColumnCount(); i++) {
    System.out.println(rsmd.getColumnName(i));
    System.out.println(rsmd.getColumnTypeName(i));
}
```

2. **数据库元数据 `DatabaseMetaData.getColumns`**（P15）：
   - 参数：`(Catalog, Schema-pattern, Table-pattern, Column-pattern)`；
   - `null` 表示所有 catalog/schema，`""` 表示当前 catalog/schema，`%` 与 SQL `like` 通配符含义相同；
   - 返回每列一行，含 `COLUMN_NAME`、`TYPE_NAME` 等属性。

```java
DatabaseMetaData dbmd = conn.getMetaData();
ResultSet rs = dbmd.getColumns(null, "univdb", "department", "%");
while (rs.next()) {
    System.out.println(rs.getString("COLUMN_NAME") + " " +
                       rs.getString("TYPE_NAME"));
}
```

3. **获取表列表 `DatabaseMetaData.getTables`**（P16）：
   - 参数：`(Catalog, Schema-pattern, Table-pattern, Table-Type[])`；`"TABLE"` 表示仅返回常规表（原 PPT 示例代码误写为 `{"TABLES"}`，与上方注释说明不符，已修正）。

```java
DatabaseMetaData dbmd = conn.getMetaData();
ResultSet rs = dbmd.getTables("", "", "%", new String[] {"TABLE"});
while (rs.next()) {
    System.out.println(rs.getString("TABLE_NAME"));
}
```

4. **查找主码 `DatabaseMetaData.getPrimaryKeys`**（P17）：
   - 参数：`(Catalog, Schema, Table)`；`KEY_SEQ` 指示属性在复合主码中的位置。

```java
DatabaseMetaData dmd = connection.getMetaData();
ResultSet rs = dmd.getPrimaryKeys("", "", tableName);
while (rs.next()) {
    System.out.println(rs.getString("KEY_SEQ") + " " +
                       rs.getString("COLUMN_NAME"));
}
```

#### JDBC 事务控制与其他特性（P18–P20）

- **事务控制**（P18）：
  - 默认情况下，每条 SQL 语句都被当作一个独立事务自动提交（对包含多条更新的事务很糟糕）。
  - 关闭自动提交：`conn.setAutoCommit(false);`
  - 显式提交或回滚：`conn.commit();` 或 `conn.rollback();`
  - 重新开启自动提交：`conn.setAutoCommit(true);`
- **调用函数与存储过程**（P19）：

```java
CallableStatement cStmt1 = conn.prepareCall("{? = call some_function(?)}");
CallableStatement cStmt2 = conn.prepareCall("{call some_procedure(?,?)}");
```

- **处理大对象类型（`Blob` / `Clob`）**（P19）：
  - 通过 `getBlob()`、`getClob()` 返回 `Blob` 和 `Clob` 对象；
  - 通过 `getBytes()` 读取对象数据；
  - 将打开的输入流与 `Blob`/`Clob` 对象关联以更新大对象（原 PPT 简写为 `blob.setBlob(int parameterIndex, InputStream inputStream)`；标准 JDBC API 中是在 `PreparedStatement` 上调用 `setBlob(int parameterIndex, InputStream inputStream)`）。
- **参考资料**（P20）：JDBC Basics Tutorial — <https://docs.oracle.com/javase/tutorial/jdbc/index.html>

### 5.1.2 SQLJ

<sub>[P21]</sub>

JDBC 过于动态，编译器无法在编译期捕获 SQL 错误。**SQLJ** 是 Java 中的嵌入式 SQL：

```java
#sql iterator deptInfoIter (String dept_name, int avgSal);
deptInfoIter iter = null;
#sql iter = { select dept_name, avg(salary) from instructor
              group by dept_name };
while (iter.next()) {
    String deptName = iter.dept_name();
    int avgSal = iter.avgSal();
    System.out.println(deptName + " " + avgSal);
}
iter.close();
```

### 5.1.3 ODBC

<sub>[P22–P23]</sub>

- **开放数据库连接（Open DataBase Connectivity，ODBC）**标准是应用程序与数据库服务器通信的标准接口。
- 提供一组 API，用于：
  - 打开与数据库的连接；
  - 发送查询和更新；
  - 获取返回结果。
- GUI、电子表格（spreadsheets）等应用程序均可使用 ODBC 访问数据库。

### 5.1.4 嵌入式 SQL

<sub>[P24–P29]</sub>

- SQL 标准定义了将 SQL 嵌入 C、C++、Java、Fortran、PL/1 等语言的方式。
- 嵌入 SQL 查询的语言称为**宿主语言（host language）**；宿主语言中允许的 SQL 结构统称为**嵌入式 SQL（embedded SQL）**。
- 基本形式沿袭 System R 将 SQL 嵌入 PL/1 的设计，使用 `EXEC SQL` 语句向预处理器标识嵌入式 SQL 请求：

```sql
EXEC SQL <embedded SQL statement>;
```

  - 在某些语言（如 COBOL）中，分号被替换为 `END-EXEC`；
  - 在 Java 嵌入（SQLJ）中使用 `#sql { ... };`。

#### 连接与宿主变量声明（P25）

```sql
EXEC SQL connect to server user user-name using password;
```

- 宿主语言变量可在嵌入式 SQL 语句中使用，前面需加冒号 `:` 以区别于 SQL 变量（如 `:credit_amount`）。
- 这些变量必须在 `DECLARE SECTION` 内声明（原 PPT `BEGIN DECLARE SECTION}` 及 `EXEC-SQL` / `credit-amount` 拼写已修正）：

```sql
EXEC SQL BEGIN DECLARE SECTION;
    int credit_amount;
EXEC SQL END DECLARE SECTION;
```

#### 游标（Cursor）的使用（P26–P28）

从宿主语言中查找已修学分超过 `credit_amount` 的学生 `ID` 与 `name`：

1. **声明游标（`declare`）**：

```sql
EXEC SQL
    declare c cursor for
    select ID, name
    from   student
    where  tot_cred > :credit_amount
END-EXEC
```

2. **打开游标（`open`）**：执行查询并将结果保存在临时关系中（使用执行 `open` 时刻的宿主变量值）：

```sql
EXEC SQL open c;
```

3. **提取元组（`fetch`）**：重复调用 `fetch` 逐条读取查询结果元组并存入宿主变量：

```sql
EXEC SQL fetch c into :si, :sn END-EXEC
```

4. **结束判断与关闭游标（`close`）**：
   - SQL 通信区（SQLCA）中的变量 `SQLSTATE` 被置为 `'02000'` 表示已无更多数据；
   - `close` 删除保存查询结果的临时关系：

```sql
EXEC SQL close c;
```

  - 注：具体细节随宿主语言不同而变化（例如 Java 嵌入使用迭代器逐条遍历结果元组）。

#### 通过嵌入式 SQL 更新（P29）

声明游标为 `for update` 后，即可通过 `fetch` 逐条定位并更新当前元组：

```sql
EXEC SQL
    declare c cursor for
    select *
    from   instructor
    where  dept_name = 'Music'
    for update;

/* 对 fetch 出的每条元组执行： */
update instructor
set    salary = salary + 1000
where  current of c;
```

---

## 5.2 函数与过程（Functions and Procedures）

<sub>[P30–P42]</sub>

> 注：原 PPT 的 P34–P36、P38–P39、P41 为隐藏页，已跳过。

- 函数与过程允许将**“业务逻辑（business logic）”**存储在数据库内部，并从 SQL 语句中直接调用执行。
- 可用 SQL 的过程化组件定义，也可用外部编程语言（Java、C、C++ 等）定义。
- 以下使用 SQL 标准语法，多数数据库系统实现的是各自的扩展/非标准版本。

### 5.2.1 声明 SQL 函数（Declaring SQL Functions）

<sub>[P32]</sub>

定义一个给定系名、返回该系教师人数的函数 `dept_count`（注：标准 SQL 中为避免同名歧义，通常使用 `dept_count.dept_name`）：

```sql
create function dept_count (dept_name varchar(20))
    returns integer
begin
    declare d_count integer;
    select count(*) into d_count
    from   instructor
    where  instructor.dept_name = dept_name;
    return d_count;
end
```

调用示例：找出教师人数超过 12 人的系名与预算：

```sql
select dept_name, budget
from   department
where  dept_count(dept_name) > 12;
```

### 5.2.2 表函数（Table Functions）

<sub>[P33]</sub>

SQL 标准支持返回**表**的函数，称为**表函数（table functions）**：

```sql
create function instructor_of (dept_name char(20))
    returns table (
        ID         varchar(5),
        name       varchar(20),
        dept_name  varchar(20),
        salary     numeric(8, 2)
    )
    return table (
        select ID, name, dept_name, salary
        from   instructor
        where  instructor.dept_name = instructor_of.dept_name
    );

/* 使用示例 */
select *
from   table (instructor_of('Music'));
```

### 5.2.3 过程化语言结构：`for` 循环（Language Constructs）

<sub>[P37]</sub>

`for` 循环允许遍历查询的所有结果元组（注：原 PPT 题干写作“所有系的预算”，而示例代码限定了 `where dept_name = 'Music'`）：

```sql
declare n integer default 0;
for r as
    select budget from department
    where  dept_name = 'Music'
do
    set n = n + r.budget;
end for;
```

### 5.2.4 外部语言例程及其安全性（External Language Routines）

<sub>[P40, P42]</sub>

SQL 允许使用 Java、C#、C 或 C++ 等外部编程语言定义函数和过程：它们往往比 SQL 函数更高效，且能执行 SQL 无法完成的计算。

```sql
create procedure dept_count_proc(in dept_name varchar(20),
                                 out count integer)
    language C
    external name '/usr/avi/bin/dept_count_proc';

create function dept_count(dept_name varchar(20))
    returns integer
    language C
    external name '/usr/avi/bin/dept_count';
```

**安全问题及应对方案**（P42）：

1. **沙箱技术（Sandbox techniques）**：使用 Java 等安全语言，使其无法访问或破坏数据库代码的其他部分；
2. **独立进程执行**：在与数据库进程内存隔离的单独进程中运行外部语言函数/过程，参数与结果通过进程间通信（IPC）传递。

两种方案均存在一定性能开销；许多数据库系统同时支持上述两种方式以及直接在数据库地址空间内执行。

---

## 5.3 触发器（Triggers）

<sub>[P43–P49]</sub>

> 注：原 PPT 的 P45 为隐藏页，已跳过。

- **触发器（trigger）**是在数据库发生修改时，由系统作为**副作用（side effect）**自动执行的语句。
- 设计触发器机制必须指定：
  1. 触发器执行的**条件**；
  2. 触发器执行时采取的**动作**。
- 触发器于 `SQL:1999` 引入 SQL 标准，但此前多数数据库已以非标准语法支持；请以所用数据库系统手册为准。

### 5.3.1 行级触发器示例：维护 `tot_cred`（P46）

```sql
create trigger credits_earned after update of takes on (grade)
referencing new row as nrow
referencing old row as orow
for each row
when nrow.grade <> 'F' and nrow.grade is not null
     and (orow.grade = 'F' or orow.grade is null)
begin atomic
    update student
    set    tot_cred = tot_cred +
           (select credits
            from   course
            where  course.course_id = nrow.course_id)
    where  student.ID = nrow.ID;
end;
```

### 5.3.2 语句级触发器（Statement Level Triggers，P47）

- 不对每个受影响的行分别执行动作，而是对事务/语句影响的所有行执行**一次**动作：
  - 使用 `for each statement` 代替 `for each row`；
  - 使用 `referencing old table` 或 `referencing new table` 引用包含受影响行的临时表（称为**过渡表 / transition tables**）。
- 当 SQL 语句更新大量行时，语句级触发器通常更高效。

### 5.3.3 何时不应使用触发器（When Not To Use Triggers，P48–P49）

- 早期曾用触发器完成以下任务，但现在已有更好的替代方案：
  - 维护汇总数据（如各系总工资）→ 使用数据库内置的**物化视图（materialized view）**；
  - 通过记录变更表（change/delta relations）实现数据库复制 → 使用数据库内置的**复制（replication）**功能；
  - 许多场景可用**封装（encapsulation）**机制替代触发器：定义更新方法，将联动动作作为更新方法的一部分执行。
- **使用触发器的风险**（P49）：
  - 在不希望触发时意外执行，例如从备份加载数据、向远程站点复制更新时（执行此类操作前可临时禁用触发器）；
  - 触发器出错会导致引发它的关键事务失败；
  - 级联执行（cascading execution）。

---

## 5.4 递归查询（Recursive Queries）

<sub>[P50–P54]</sub>

> 注：原 PPT 的 P53 为隐藏页，已跳过。

### 5.4.1 SQL 中的递归视图（Recursion in SQL，P51）

`SQL:1999` 允许递归视图定义。示例：找出某门课程的所有直接和间接先修课程（即计算 `prereq` 关系的**传递闭包 / transitive closure**）：

> 注：原 PPT P51 存在一处多余逗号（`prereq.prereq_id,`）和拼写错误（`from rec_rereq, prereq`），下方已修正为 `rec_prereq`。

```sql
with recursive rec_prereq(course_id, prereq_id) as (
        select course_id, prereq_id
        from   prereq
    union
        select rec_prereq.course_id, prereq.prereq_id
        from   rec_prereq, prereq
        where  rec_prereq.prereq_id = prereq.course_id
)
select *
from   rec_prereq;
```

### 5.4.2 递归的表达能力（The Power of Recursion，P52）

- 递归视图能够表达**不借助递归或迭代就无法表达的查询**（如传递闭包查询）。
- 直观理解：非递归、非迭代的查询只能对 `prereq` 执行**固定次数**的自连接，因此只能追溯固定层数的先修课程（原 PPT 误留旧版示例词 *managers*）；对于任意给定的非递归查询，总能构造一个先修链更深的数据库使之失效。
- 替代方案：编写过程化代码按需循环迭代（参见原书过程 `findAllPrereqs`）。

### 5.4.3 不动点计算示例（Example of Fixed-Point Computation，P54）

![prereq 关系（不动点计算输入）](./assets/ch05/s54_fig2.jpg)

> **图 5-1（`prereq` 关系，P54）**：不动点计算示例的输入表（注：抽取时 `fig1`/`fig2` 顺序对调，已按 P54 渲染图还原）。

![c1 不动点迭代过程表](./assets/ch05/s54_fig1.jpg)

> **图 5-2（不动点迭代过程，P54）**：展示从第 0 轮到第 5 轮集合 `c1` 的逐步扩张：`(CS-319)` → `(CS-319), (CS-315), (CS-101)` → `(CS-319), (CS-315), (CS-101), (CS-190)`，第 4 轮不再新增元组，第 5 轮终止（`done`）。

---

## 5.5 高级聚集特性（Advanced Aggregation Features）

<sub>[P55–P79]</sub>

> 注：原 PPT 的 P69 为隐藏页，已跳过。

### 5.5.1 排名（Ranking）

<sub>[P56–P60]</sub>

给定关系 `student_grades(ID, GPA)`：

- **基本排名**（排名总是配合 `order by` 使用）：

```sql
select ID, rank() over (order by GPA desc) as s_rank
from   student_grades;

/* 若希望输出也按名次排序，需额外加外层 order by */
select ID, rank() over (order by GPA desc) as s_rank
from   student_grades
order by s_rank;
```

- **`rank()` 与 `dense_rank()`**：`rank()` 可能产生间隔（如两名学生并列第 1 名，下一名为第 3 名）；`dense_rank()` 不产生间隔（下一名为第 2 名）。
- 用基本 SQL 聚集实现排名效率极低（P57）：

```sql
select ID, (1 + (select count(*)
                 from   student_grades B
                 where  B.GPA > A.GPA)) as s_rank
from   student_grades A
order by s_rank;
```

- **分区内排名（`partition by`）**（P58）：找出每个系内部的学生排名：

```sql
select ID, dept_name,
       rank() over (partition by dept_name order by GPA desc) as dept_rank
from   dept_grades
order by dept_name, dept_rank;
```

  - 单个 `select` 子句中可以出现多个 `rank` 子句；
  - 排名在 `group by` / 聚集**之后**执行；
  - 可用于获取 top-$n$ 结果（比 `limit n` 更通用，支持**每个分区内**取 top-$n$）。

- **其他排名函数与空值排序**（P59–P60）：
  - `percent_rank`（若有分区则在分区内计算）；
  - `cume_dist`（累积分布 / cumulative distribution）：取值排在前面的元组所占比例；
  - `row_number`（存在重复值时结果不确定）；
  - `SQL:1999` 允许指定 `nulls first` 或 `nulls last`：

```sql
select ID,
       rank() over (order by GPA desc nulls last) as s_rank
from   student_grades;
```

  - **`ntile(n)`**：将每个分区按指定顺序排序后划分为 $n$ 个元组数量相等的桶（bucket）：

```sql
select ID, ntile(4) over (order by GPA desc) as quartile
from   student_grades;
```

### 5.5.2 窗口（Windowing）

<sub>[P61–P63]</sub>

窗口（windowing）常用于平滑随机波动（如移动平均）。给定关系 `sales(date, value)`（注：原 PPT 题干表述为移动**平均**而 SQL 示例写为 `sum(value)`，且标准 SQL 写法为 `rows between ...`）：

```sql
select date, sum(value) over
       (order by date rows between 1 preceding and 1 following)
from   sales;
```

其他窗口规范示例（P62）：

- `rows between unbounded preceding and current row`（原 PPT 简写为 `between rows unbounded preceding and current`）
- `rows unbounded preceding`
- `range between 10 preceding and current row`（取值在当前行值 $-10$ 到当前行值之间的所有行）
- `range interval 10 day preceding`（不含当前行）

**分区内窗口计算**（P63）：给定 `transaction(account_number, date_time, value)`（存款为正、取款为负），求每笔交易后各账户余额：

```sql
select account_number, date_time,
       sum(value) over
           (partition by account_number
            order by date_time
            rows unbounded preceding) as balance
from   transaction
order by account_number, date_time;
```

### 5.5.3 数据立方体与 OLAP（Data Analysis and OLAP）

<sub>[P64–P79]</sub>

#### 多维数据模型（P65–P71）

- **联机分析处理（Online Analytical Processing，OLAP）**：数据的交互式分析，允许在线（延迟可忽略）以不同方式汇总和查看数据。
- 可建模为**维度属性（dimension attributes）**和**度量属性（measure attributes）**的数据称为**多维数据（multidimensional data）**：
  - **度量属性**：衡量某种数值，可被聚集（例如 `sales` 中的 `quantity` / `number`）；
  - **维度属性**：定义观察度量属性（或其聚集结果）的维度（例如 `sales` 中的 `item_name`、`color`、`clothes_size`）。

![sales 示例关系](./assets/ch05/s66_fig1.jpg)

> **图 5-3（`sales` 示例关系，P66）**：包含 36 条服装销售明细记录，属性为 `item_name`、`color`、`clothes_size`、`quantity`。

![sales 按 item_name 和 color 的交叉表](./assets/ch05/s67_fig1.png)

> **图 5-4（交叉表 / 透视表，P67）**：**交叉表（cross-tabulation / cross-tab）**又称**透视表（pivot-table）**。一个维度作行标题、另一个维度作列标题，其余维度列在上方（此处 `clothes_size = all`），单元格内为对应维度组合的度量聚集值。

![三维数据立方体示例](./assets/ch05/s68_fig1.jpg)

> **图 5-5（数据立方体 / Data Cube，P68）**：数据立方体是交叉表的多维推广，可有 $n$ 个维度（此处展示 3 维）；交叉表可视为数据立方体上的视图。（*核验注：原 PPT 该图中 `dress`–`white`–`all` 标为 `8`、`dress`–`all`–`all` 标为 `38`，与图 5-3/5-4 中的 `5` 和 `35` 不一致，系原版 PPT 制图笔误。*）

![带层次结构的交叉表](./assets/ch05/s70_fig1.jpg)

> **图 5-6（带层次结构的交叉表，P70）**：交叉表可扩展到层次结构（`category` → `item_name`），支持**下钻（drill down）**与**上卷（roll up）**。（*核验注：原 PPT 该图中 `pastel` 列数值误重复了 `dark` 列，且 `pants`/`shirt` 行标签与其总计 `49`/`27` 对调。*）

![交叉表的关系表示](./assets/ch05/s71_fig1.jpg)

> **图 5-7（交叉表的关系表示，P71）**：用特殊值 `all` 表示聚集维度；但 SQL 标准实际使用 `null` 代替 `all`（尽管会与常规 `null` 值混淆）。（*核验注：原图中 `shirt / White` 首字母大写，且 `pant` 使用单数。*）

#### 支持 OLAP 的扩展聚集（`cube` / `rollup` / `grouping()`，P72–P76）

> 注：原 PPT P72 模式写为 `sales(item_name, color, clothes_size, quantity)`，而后续查询示例中使用了 `size` 和 `sum(number)`。下方代码保留原查询风格，阅读时请注意字段对应关系。

- **`cube` 运算**（P72）：计算指定属性**所有子集**上的 `group by` 并集（共 $2^k$ 种分组）：

```sql
select item_name, color, size, sum(number)
from   sales
group by cube(item_name, color, size);
```

  生成 8 种分组的并集：`{(item_name, color, size), (item_name, color), (item_name, size), (color, size), (item_name), (color), (size), ()}`，其中 `()` 表示空分组列表；每个分组中未出现的属性在结果中取 `null`。

- **二维 `cube` 与 `grouping()` 函数**（P73–P74）：
  - `grouping(attr)` 返回 `1` 表示该 `null` 代表聚集（`all`），否则返回 `0`（已移除原 PPT 中 `size_flag` 后的多余逗号）：

```sql
select item_name, color, size, sum(number),
       grouping(item_name) as item_name_flag,
       grouping(color) as color_flag,
       grouping(size) as size_flag
from   sales
group by cube(item_name, color, size);
```

  - 可结合 Oracle 的 `decode()`（或标准 SQL 的 `case`）将代表 `all` 的 `null` 替换为字符串 `'all'`：

```sql
decode(grouping(item_name), 1, 'all', item_name)
```

- **`rollup` 运算**（P75）：计算指定属性列表**所有前缀**上的 `group by` 并集：

```sql
select item_name, color, size, sum(number)
from   sales
group by rollup(item_name, color, size);
```

  生成 4 种分组：`{(item_name, color, size), (item_name, color), (item_name), ()}`。

  用于层次结构汇总（假设 `itemcategory(item_name, category)` 给出每件商品所属类别）：

```sql
select category, item_name, sum(number)
from   sales, itemcategory
where  sales.item_name = itemcategory.item_name
group by rollup(category, item_name);
```

- **组合多个 `rollup` / `cube`**（P76）：每个子句产生一组分组列表，整体结果为各组的**笛卡尔积**：

```sql
select item_name, color, size, sum(number)
from   sales
group by rollup(item_name), rollup(color, size);
```

  生成 `{item_name, ()} × {(color, size), (color), ()}` = `{(item_name, color, size), (item_name, color), (item_name), (color, size), (color), ()}`。

#### OLAP 基本操作与实现（P77–P79）

**OLAP 常见操作**（P77）：

- **旋转（Pivoting）**：改变交叉表使用的维度。
- **切片/切块（Slicing / Dicing）**：仅针对固定维度值创建交叉表（当固定多个维度的值时常称为 dicing）。
- **上卷（Rollup）**：从较细粒度的数据移动到较粗粒度的汇总数据。
- **下钻（Drill down）**：与上卷相反，从较粗粒度的数据移动到较细粒度的数据。

**OLAP 系统架构分类**（P78）：

- **MOLAP（Multidimensional OLAP）**：最早的 OLAP 系统，在内存中使用多维数组存储数据立方体。
- **ROLAP（Relational OLAP）**：仅使用关系数据库特性实现 OLAP。
- **HOLAP（Hybrid OLAP）**：混合系统，在内存中存储部分汇总数据，将基础数据及其他汇总存储在关系数据库中。

**OLAP 实现优化**（P79）：

- 早期系统预计算全部可能的聚集以实现在线响应，但时空开销极大（$2^n$ 种 `group by` 组合）。
- 实际只需预计算**部分**聚集，其余可按需从已预计算的聚集推导（除中位数 median 等少量“不可分解”聚集外，例如可从 `(item_name, color, size)` 推导出 `(item_name, color)`，代价远低于从头计算）。
- 一次基础数据排序即可同时计算 `(item_name, color, size)`、`(item_name, color)` 和 `(item_name)` 等多个前缀聚集。
