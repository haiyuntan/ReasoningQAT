# REAL-Prover停止时结果汇总（2026-11-13）

本实验全部停止，模型、原始尝试、检查点和日志保留。P0正式实验未运行。

| 实验 | 完成题数 | 成功题数 | 已完成题成功率 | 成功数÷244 | 状态 |
|---|---:|---:|---:|---:|---|
| P1 | 244/244 | 18 | 7.38% | 7.38% | COMPLETED |
| P2 | 244/244 | 0 | 0.00% | 0.00% | COMPLETED |
| P3 | 184/244 | 91 | 49.46% | 37.30% | TIMEOUT |
| P4 | 140/244 | 69 | 49.29% | 28.28% | TIMEOUT |
| P5 | 64/244 | 32 | 50.00% | 13.11% | TIMEOUT |
| P6 | 79/244 | 32 | 40.51% | 13.11% | FAILED |

只有P1/P2为完整244题结果。P3–P6两种比例都是部分结果；已完成子集的难度不同，不能据此给出最终排名。成功以完整Lean验证标记为准。按用户要求，正常失败尝试保留，检索异常只作诊断。

## 最后断点

| 实验 | 最后题目（从1计数） | 完整尝试数 |
|---|---:|---:|
| P3 | 185 | 51 |
| P4 | 141 | 34 |
| P5 | 65 | 50 |
| P6 | 80 | 14 |

## 输出目录
- P1: `/public_hw/home/ias_qling/tanhy/ResoningQAT/runs/formal_20261031_083503_dynamic/shared-evaluations/formal/P1/eval/native`
- P2: `/public_hw/home/ias_qling/tanhy/ResoningQAT/runs/formal_20261031_083503_dynamic/shared-evaluations/formal/P2/eval/native`
- P3: `/public_hw/home/ias_qling/tanhy/ResoningQAT/runs/20261105-105039-675017_optimize_and_resume/evaluation/formal/P3/eval/native`
- P4: `/public_hw/home/ias_qling/tanhy/ResoningQAT/runs/20261105-105039-675017_optimize_and_resume/evaluation/formal/P4/eval/native`
- P5: `/public_hw/home/ias_qling/tanhy/ResoningQAT/runs/20261105-105039-675017_optimize_and_resume/evaluation/formal/P5/eval/native`
- P6: `/public_hw/home/ias_qling/tanhy/ResoningQAT/runs/formal_20261031_083503_dynamic/p6-resume-20261112-102533/formal/P6/eval/native`

原始尝试: `generated/<题目ID>/<题目ID>_<从0开始的尝试编号>.json`。题目ID244对应第1题，487对应第244题。
- 训练及检查点: `/public_hw/home/ias_qling/tanhy/ResoningQAT/runs/formal_20261031_083503_dynamic/formal`
- 机器可读汇总: `/public_hw/home/ias_qling/tanhy/ResoningQAT/runs/formal_20261031_083503_dynamic/control/final-stopped-20261113.json`
- CSV: `/public_hw/home/ias_qling/tanhy/ResoningQAT/runs/formal_20261031_083503_dynamic/control/FINAL-STOPPED-20261113.csv`

## 停止及异常记录

P3/P4/P5达到七天Slurm时限退出；P6最初因Lean交互异常退出，续评306688又因基础设施/日志JSON解析异常失败。共享检索296416于2026-11-12达到时限退出。续接任务提交30次均失败，Slurm返回Unspecified error；不是已成功续接。旧READY/EVALUATING状态文件已过期，不能视为当前服务存活。CPU控制器295877已由用户要求取消。

## 统计来源

P1–P4来自停止后已在计算节点完成的统计。P5完整64题沿用此前计算节点核对结果，其完整尝试不覆盖；停止目录确认仍在第65题且只有50次完整尝试。P6使用最新续评目录中的evaluation.json，已含续跑新增题目。生成本报告只读取已有汇总和停止元数据，没有在登录节点重新评估或批量哈希。
