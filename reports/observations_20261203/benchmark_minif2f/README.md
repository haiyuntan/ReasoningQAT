# P0–P6 miniF2F-test benchmark 截止结果

固定244题，每题最多64次尝试；成功以完整Lean验证标记为准。这里是正式benchmark，与观察实验的候选PairAcc/RobustAcc不同。

|实验|完成题数|成功题数|已完成题成功率|成功数÷244|状态|
|---|---:|---:|---:|---:|---|
|P0_BF16|244/244|126|51.64%|51.64%|COMPLETE|
|P1|244/244|18|7.38%|7.38%|COMPLETE|
|P2|244/244|0|0.00%|0.00%|COMPLETE|
|P3|184/244|91|49.46%|37.30%|STOPPED_PARTIAL|
|P4|140/244|69|49.29%|28.28%|STOPPED_PARTIAL|
|P5|64/244|32|50.00%|13.11%|STOPPED_PARTIAL|
|P6|79/244|32|40.51%|13.11%|STOPPED_PARTIAL|

**仅P0、P1、P2为完整244题结果。** P3–P6的完成子集不同；成功数÷244只是截至停止的已验证累计下界，已完成子集成功率不是最终全量正确率，不能据此排名。

P0采用独立原始BF16任务最终结果126/244，完成于2026-11-27；旧progress.json的239题中途快照不代表最终状态。P1–P6来自2026-11-13停止时计算节点已生成的统计。停止任务未重启。

## 可审查文件

- [机器可读汇总](results.json) · [CSV](results.csv)
- [P0最终评估记录](P0_final_evaluation.json)：保留逐题结果，省略冗长raw_evidence。
- [P1–P6停止时原始汇总](source_summaries/final-stopped-20261113.json) · [原始报告](source_summaries/FINAL-STOPPED-20261113.md)
- [P0最终状态](source_summaries/P0_baseline-status.json) · [模型身份](source_summaries/P0_model-identity.json)

## 比较限制

各运行的共享检索位置、vLLM显存利用率（同卡0.70、客户端0.85）及断点继承情况不同，不能把所有差异简单归因于量化算法。P3/P4/P5到达时限，P6续评因基础设施/日志解析异常退出；来源详见停止报告。检索异常保留为诊断，正常完成的失败尝试不被删除。

[返回观察实验总览](../README.md)
