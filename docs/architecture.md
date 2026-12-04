# 执行架构与设计取舍

RetailFlow 关注模型提出的操作如何安全地落到模拟业务上。入口是 CLI，但交互与批量任务均使用同一个 `RetailRuntime.run_turn`；模型选择下一步工具，应用决定是否允许执行。

## 一次取消订单经过什么

1. `cli.py` 把用户消息交给 `runtime.py`，按 thread 恢复消息、预算和业务快照。
2. LangGraph 节点调用本地 ChatOllama，绑定原生工具 schema。
3. 模型定位用户并读取订单，工具结果作为 ToolMessage 回到循环。
4. 取消工具先校验政策并创建提案，原订单暂不改变。
5. 应用展示提案，等待用户确认具体订单和参数。
6. 确认后在 SQLite 事务中提交业务变化和执行回执，再把实际结果交给模型说明。

主要入口：[cli.py](../src/retailflow/cli.py)、[runtime.py](../src/retailflow/runtime.py)、[graph.py](../src/react_agent/graph.py)。

## 为什么确认不交给模型

提示词中的“请先征得同意”不是授权机制。模型可能把普通答复当成确认，也可能在参数变化后沿用先前同意。

`confirm_action` 不在模型可见工具表中。应用把确认绑定到 thread、当前 `proposal_id`、工具名和原参数。换订单、商品或原因会使旧确认失效。具体实现见 [environment.py](../src/retailflow/environment.py)，可运行案例见 [confirmation_change.py](../examples/confirmation_change.py)。

预检在可丢弃的业务副本中执行；只有通过确认后的提交才改变正式会话快照。

## 已经提交，但回复失败了怎么办

业务 JSON 与执行回执在同一个 SQLite 事务中保存。恢复时先查回执；如果同一操作已经提交，就返回原结果，而不是因为模型回复超时再执行一次。

提交只合并业务方法前后的实际差异，避免 Pydantic 补入的默认字段污染无关订单。完整消息、业务状态和模型调用并不处于一个全局事务中，这个方案不等于跨系统 exactly-once。

实现见 [storage.py](../src/retailflow/storage.py) 和 [environment.py](../src/retailflow/environment.py)。

## 完整历史不等于模型上下文

完整用户消息、工具调用与结果落盘，便于恢复和问题回查；模型每次只接收受控视图。

- 有界会话中的用户要求与更正按顺序保留，避免多轮执行后忘记原目标。
- 工具请求和对应结果成组处理，不留下孤立 ToolMessage。
- 工具返回按必要业务字段裁剪，已提交结果由应用提供事实摘要。
- 必需信息超出预算时停止，不静默丢掉当前目标。

预算使用字符估算，不是精确 tokenizer 计数。SQLite 使用自定义表，不是 LangGraph 原生 SqliteSaver。实现见 [context.py](../src/retailflow/context.py) 与 [storage.py](../src/retailflow/storage.py)。

## 原生工具调用与交互恢复

Function Calling 返回的是工具名称与参数，真正执行 Python 方法的是应用。普通文字“已经取消”不会改变订单；文字追问也不会自动伪造成工具调用。

`ask_user` 只接受已定义的缺失字段。模型用文字追问而没有发出原生调用时，运行时可以提供有界协议反馈，仍要求模型重新生成实际调用；反馈计入调用预算，不作为用户身份或执行证据。身份参数需来自实际用户消息。

只对明确发生在执行前的只读临时故障有限重试。权限拒绝、政策拒绝和结果未知的写入不走盲目重试。小模型仍可能在这些约束下提前结束或选错工具。

实现见 [runtime.py](../src/retailflow/runtime.py)、[tools.py](../src/retailflow/tools.py)、[工具图](../src/react_agent/graph.py)。

## 怎样检查一次执行

沿实际轨迹依次核对用户要求、工具参数、工具返回、确认事件、执行回执和最终业务状态。自然语言答复、参数格式正确、业务状态正确是不同检查项，不能互相替代。

`evaluation.py` 将业务末态、必要沟通和禁止副作用分开处理，用户脚本与评分标签不进入模型的规划上下文。确定性测试用于验证代码约束，不代替真实模型业务验证。

相关代码：[dataset.py](../src/retailflow/dataset.py)、[user_script.py](../src/retailflow/user_script.py)、[evaluation.py](../src/retailflow/evaluation.py)。

## 条件方案预演

`chat --team` 和开发评测变体 `M1` 启用三角色流程。当用户需要在取消、退货、换货之间按条件做取舍，或明确提出跨订单退款备选时，模型提出操作或在读取订单后准备转人工，可以进入预演。单类业务操作里的规格偏好走原生工具循环。同参数调用已有提交回执时，由业务工具复用回执。

```mermaid
flowchart LR
    A[执行 Agent 收集订单事实] --> B[规划 Agent 生成候选]
    B --> C[首选方案副本]
    B --> D[备用方案副本]
    C --> E[验证 Agent 核对条件与结果]
    D --> E
    E --> F[执行 Agent 发起当前提案]
    F --> G[用户确认]
    G --> H[写入业务状态与回执]
    H -->|有剩余步骤| F
```

1. **执行 Agent** 完成身份认证和业务读取。条件触发后，草案停在 LangGraph 审核节点，尚未调用正式写工具。
2. **规划 Agent** 从读到的订单和商品、用户原话及已有回执生成最多两条候选，每条最多四步。应用在各自的内存副本上依次调用固定零售业务方法，记录政策拒绝、目标状态和价差。用户明确点名换货商品且已读订单能唯一定位商品目录时，应用可在规划前补一次只读目录查询。
3. **验证 Agent** 对照客户条件选择可行方案或弃权。应用拒绝选择模拟失败的方案。
4. **执行 Agent** 调用无参数的原生 `stage_reviewed_action`。应用从持久化计划中取出当前步骤的精确参数，模型无需再次转写商品和付款 ID。每步有独立提案。重启可从已确认回执推进剩余步骤，同一 thread 的运行跨本机进程串行。新的用户请求结束对旧审核计划的复用，由应用让旧提案失效。

预演检验业务事实和状态迁移。客户意图仍依赖两个模型角色判断，最终授权来自用户。规划器的原生参数有格式错误时，可以在为验证和执行留出调用预算的前提下修复一次。验证 Agent 的弃权或对不可行方案的选择会阻止创建提案。轨迹保留角色输入、输出、模拟失败原因和选择结果，正式回执只出现在真实确认后。

在开发集运行 `B2` 和 `M1` 时，使用相同配置、相同题目范围及不同输出目录，再核对业务终态、沟通、确认和调用成本。

```bash
.venv/bin/python -m retailflow.cli evaluate --split dev --variant M1 \
  --config configs/address-evaluation.json --limit 2 --output artifacts/team-dev
```

已冻结的历史成绩对应历史版本。新留出集实验需要重新冻结环境和代码。运行时使用 macOS/Linux 的文件锁。
