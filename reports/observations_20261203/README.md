# REAL-Prover × ReasoningQAT 观察实验审查快照

截止：2026-12-03T10:30:24.716646+08:00。用户已要求停止进一步审核；未经用户恢复指令，不续审、不追加计算。

本分支是独立审查快照，保留原实验分支。入口为本页，结果JSON、方案和代码均使用相对链接。

## miniF2F-test 正式benchmark

[P0–P6 benchmark结果、完成状态和比较限制](benchmark_minif2f/README.md)。P0/P1/P2完整，P3–P6仅为停止时部分结果。

## 核心结论与限制

- O0：真实state–tactic参考NLL已完成确认及复核。P4相对P0的平均NLL增量分别约+0.1056和+0.0961。
- O1：自然绑定探针的稳健候选正确率在确认与复核均下降；这是受控候选探针，不是miniF2F定理证明成功率。
- 能力特异性：55组引理选择对照仅匹配出10对，不足以支持“绑定能力特异性受损”；不放宽标签或匹配来凑样本。
- O2：真实误差分解、开发集冻结正缩放及等能量分析已完成。等能量对照仅展示数学可能性，不证明真实模型误差机制。
- O3：P4检索响应差的确认和复核CI均跨零，既不能确认减弱，也不能证明等效。name-only是信息移除敏感性，输入变短构成混杂。
- O4：自然深度缺乏共同支持；合取树合成实验不能推广到一般数学推理，且P0/P4候选准确率饱和。缩放诊断为事后分析。
- O3扩样2204组只完成部分AI审阅，未做扩样模型评分，不能纳入已完成结果。O5/O6未授权、未执行。

## O1：全部checkpoint对比

PairAcc是呈现平均候选正确率；RobustAcc要求四种绑定/展示条件全部选对。

|模型|确认PairAcc|确认RobustAcc（231组）|复核PairAcc|复核RobustAcc（108组）|
|---|---:|---:|---:|---:|
|P0|94.05%|83.55%|96.06%|87.04%|
|P1|52.49%|5.19%|50.93%|2.78%|
|P2|50.65%|2.60%|50.23%|4.63%|
|P3|87.55%|61.47%|90.97%|71.30%|
|P4|86.58%|60.61%|90.51%|71.30%|
|P5|87.23%|64.07%|90.51%|72.22%|
|P6|85.50%|57.58%|89.12%|65.74%|

P4−P0 RobustAcc：确认约−22.94个百分点，复核约−15.74个百分点。所有效应、组级CI和误差分解见原始JSON。

## O3：P4相对P0的检索响应差

|分析|独立组数|差值（序列nats）|95% CI|
|---|---:|---:|---|
|R+−Rctrl 确认|165|0.2455|[-0.4881044803966175, 0.9106406422817342]|
|R+−Rctrl 复核|104|-0.4931|[-1.2423126718172661, 0.1919989941211843]|
|R+−name-only 开发探索|85|-0.3091|[-0.9064066269818474, 0.2781739103092866]|
|R+−name-only 次要复核|85|-0.2674|[-0.8471758195987115, 0.27420384883880605]|

## 可直接审查的结果

- **o1_confirm**：[confirm_results.json](results/o1_confirm/confirm_results.json) · [confirm_report.md](results/o1_confirm/confirm_report.md)
- **o1_replicate**：[replicate_results.json](results/o1_replicate/replicate_results.json) · [replicate_report.md](results/o1_replicate/replicate_report.md)
- **o2_equal_energy**：[o2_equal_energy_results.json](results/o2_equal_energy/o2_equal_energy_results.json) · [o2_equal_energy_report.md](results/o2_equal_energy/o2_equal_energy_report.md)
- **o3_dev**：[o3_results.json](results/o3_dev/o3_results.json) · [o3_report.md](results/o3_dev/o3_report.md)
- **o3_confirm**：[o3_results.json](results/o3_confirm/o3_results.json) · [o3_report.md](results/o3_confirm/o3_report.md) · [protocol.json](results/o3_confirm/protocol.json) · [status.json](results/o3_confirm/status.json)
- **o3_replicate**：[o3_results.json](results/o3_replicate/o3_results.json) · [o3_report.md](results/o3_replicate/o3_report.md) · [protocol.json](results/o3_replicate/protocol.json) · [status.json](results/o3_replicate/status.json)
- **o3_nameonly_dev**：[nameonly_results.json](results/o3_nameonly_dev/nameonly_results.json) · [nameonly_report.md](results/o3_nameonly_dev/nameonly_report.md) · [nameonly_protocol.json](results/o3_nameonly_dev/nameonly_protocol.json) · [status.json](results/o3_nameonly_dev/status.json)
- **o3_nameonly_replicate**：[nameonly_results.json](results/o3_nameonly_replicate/nameonly_results.json) · [nameonly_report.md](results/o3_nameonly_replicate/nameonly_report.md) · [nameonly_protocol.json](results/o3_nameonly_replicate/nameonly_protocol.json) · [status.json](results/o3_nameonly_replicate/status.json)
- **o4_synthetic**：[composition_results.json](results/o4_synthetic/composition_results.json) · [composition_protocol.json](results/o4_synthetic/composition_protocol.json) · [matched_span_results.json](results/o4_synthetic/matched_span_results.json)
- **o4_scale_posthoc**：[results.json](results/o4_scale_posthoc/results.json)
- **capability_comparator**：[common_support_results.json](results/capability_comparator/common_support_results.json) · [common_support_report.md](results/capability_comparator/common_support_report.md)
- **capacity**：[capacity_report.json](results/capacity/capacity_report.json) · [status.json](results/capacity/status.json)
- **extension_preparation**：[status.json](results/extension_preparation/status.json)
- **O0 confirm**：[报告](results/o0_confirm/observation_report.md) · [结果](results/o0_confirm/results.json)
- **O0 replicate**：[报告](results/o0_replicate/observation_report.md) · [结果](results/o0_replicate/results.json)

## 未完成审核与停止点

|池|Luna已审|Sol已审|池总数|
|---|---:|---:|---:|
|expanded_confirm_sealed|208|560|1646|
|expanded_replicate_sealed|0|0|558|

[用户暂停记录](REVIEW_PAUSED.json)。AI审核不是人工双审或Lean/kernel认证；程序门禁单独执行。

## 审查与复现边界

- [原始SOP](protocols/original_observation_sop.md)为方向，后续版本变更以[protocols](protocols/)中计划和结果内limits为准；不把事后调整称为预注册确认。
- [代码快照](code/)来自外部实验工作区，含绝对集群路径；不是下载即运行的一键包。须按AGENTS规则由计算节点提交Slurm任务。
- [资产/代码来源与SHA256清单](ARTIFACT_MANIFEST.json)记录本地原始位置和本次复制内容。模型及官方语料须自行按固定revision配置；未上传权重、原始语料、逐token大文件、缓存或密钥。
- 确认/复核是同一官方SFT来源的分组留出，不是外部来源泛化，也不证明P0从未见过原始样本。
- 没有独立训练seed时，结论仅条件于已有checkpoint。所有P值/CI须按原计划区分主检验与探索，跨专项总体校正尚需最终统计审计；本快照不宣称所有专项均通过。
- 旧P1–P6正式miniF2F批次保持用户停止状态。本页展示观察实验结果，不能与miniF2F成功率混为一谈。

## 下一步（当前未执行）

用户恢复后完成扩样双审及程序核验，再分别评分两个新池；O4先改善可识别性，不盲目加卡。整理多重检验/功效/覆盖率总审计。O5/O6需另行授权。
