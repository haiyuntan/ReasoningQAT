# REAL-Prover v1 × W2 Quantization：P0–P6 观察实验执行手册

> 版本 v2.0（2026-11-27），拟议协议，非实验报告。接续 `REALProver_ReasoningQAT.md` 及 `REALProver_SemanticQAT_Experiment_SOP.md`。本版只授权观察和诊断，不授权方法设计或训练。原历史实验及资产保持不变。

## 0. 执行边界（最高优先级）

唯一目标：利用已有 P0–P6 checkpoints，描述 REAL-Prover 在 W2 量化及已有 QAT 后的单步形式化预测能力变化，寻找真实、可复验的退化机制。研究主体为 REAL-Prover 公开 SFT 训练来源中的 state–tactic pairs，既不是通用推理数据，也不是 miniF2F/ProofNet/FATE-M。

- **不做**新 QAT、SFT、loss 设计、方法消融、训练超参搜索、模型选择或正式 theorem benchmark；不调用 Lean verifier、Jixia、在线检索、proof search，不读取测试证明轨迹。模型只 forward；可选诊断性临时权重替换/扰动不更新参数、不保存部署模型。E6/E7 在主观察报告完成并审核后才允许执行，不自动进入。
- **不做**W3/W4 重新量化作为第一轮任务：P1–P6 已有 W2 足够比较；只有 P0 与 W2 对照，不能声称得到 bit-width 剂量响应关系。
- 不把先前 Semantic-QAT SOP 的 H6/E8、任何 SRP/SMP 等 loss 或 GENERAL_FULL/FORMAL_FULL 训练配置列为本轮任务。旧 SOP 是背景，不是执行新训练的授权。
- 本轮新增的人工评分规则、阈值、样本预算均为预注册建议；通过 pilot 后冻结，不根据 confirm 结果选择有利任务或 checkpoint。假设可被否定或无法判定。

## 1. 资产与环境审计 G0

沿用原手册实际服务器路径（由 realpath 核验），不修改旧文件。

| ID | 原手册定义 | 用途 |
|---|---|---|
| P0 | REAL-Prover BF16 | 同样本全精度参照 |
| P1 | GPTQ W2A16 g128 | PTQ 对照 |
| P2 | AWQ W2A16 g128 | PTQ 对照 |
| P3 | ReasoningQAT block-wise Stage 1 W2 | 重构后中间点 |
| P4 | ReasoningQAT Stage 2 W2 | 主要 QAT 参照 |
| P5 | EfficientQAT W2 | 独立 QAT 对照 |
| P6 | CE-QAT W2 | 普通 CE 对照 |

```bash
set -euo pipefail
export ROOT=/HOME/sysu_qling/sysu_qling_3/HDD_POOL/tan/Reasoning
source "$ROOT/research/scripts/env.sh"
export OBSROOT="$ROOT/observation_p0_p6"
mkdir -p "$OBSROOT"/{scripts,tests,configs,manifests,data/{raw,pilot,dev,confirm,replicate,reserve},cache,runs,results/{raw,summary},reports}
realpath "$ROOT" "$OBSROOT"
nvidia-smi
conda env list
find "$ROOT/checkpoints" -maxdepth 4 -type f \( -name config.json -o -name quantize_config.json -o -name trainer_state.json -o -name run.json \) -print
```

核验七个模型的真实路径、来源、hash、tokenizer、目标量化层、group size、真实 bit width、packed/fake/dequant 状态及训练日志。原 SOP §10–11 规定 P4/P5/P6 的 E2E 阶段主要优化量化参数；用户未来希望全参 QAT，但不要为此重新训练已有模型。实际 trainables 以日志和源码为准；P3/P4/P6 只有在初始化、数据、训练预算、trainables 一致时才可对 loss 作有限因果归因，否则仅描述 checkpoint 之间的关联。缺失元数据标记 `UNKNOWN`，AWQ 不可用标记 `BLOCKED`，不得替换为 W4。保留 PROVER、REQAT_PROVER 环境，必要时克隆隔离，不升级原环境。

统一 scorer 使用 `model.eval()` 与 `torch.inference_mode()`，顺序加载模型、分批评分，不同时加载 7 份权重。若使用 BF16 反量化导出，先比较真实量化前向与导出前向：32 个 pilot prompts，两种长度，候选 log-prob/token 绝对差 p95 ≤0.02 nats、pair margin 符号一致率≥99%（近零 margin 单独报告；先以重复 P0 估计数值噪声，必要时在 dev 冻结容差）。token IDs、mask、模板、位置编码必须一致。反量化前向只代表量化数值质量，不能测真实 INT2 部署速度。

输出 `manifests/checkpoints.yaml`、`parity.jsonl`、`model_trainables.csv`。资产/数值校验失败停止对应模型。

## 2. G1 数据审计：真实 state–tactic 为主，合成为补充

### 2.1 官方来源及限制

- 数据集：https://huggingface.co/datasets/FrenzyMath/state_tactic_pairs 。官方数据卡说明 56,407 条 Expert Iteration state–tactic pairs，只有 train split。这不是论文所述完整 SFT 数据集。论文：https://arxiv.org/abs/2505.20613 。
- 数据卡目前报告 Viewer CastError：实际 parquet 字段出现 `input,tactic`，声明 schema 为 `state,tactic`。不得假定 `state` 是完整 prompt，不得自动把 `input` 当纯 proof state。固定 Hub revision，检查实际文件列表、原始字段、样例、格式、长度与异常，再制定 adapter。
- 优先复用本地已验证数据，校验 revision/hash；否则获取官方原始文件，不依赖 Viewer 的 streaming。以下只为命令骨架：

```bash
# REV 必须先查明并记录真实 revision；不存在时停止，不用 main 作为可复现版本
: "${REV:?set audited dataset revision}"
hf download FrenzyMath/state_tactic_pairs --repo-type dataset --revision "$REV" --local-dir "$OBSROOT/data/raw"
find "$OBSROOT/data/raw" -type f -printf '%P %s\n' > "$OBSROOT/manifests/source_files.txt"
```

先检查 parquet/JSON schema（pyarrow/json），抽查 100 条并记录：是否有完整 theorem declaration、此前 tactics、局部 state、retrieval entries、目标 tactic、theorem/trace ID、来源、序列结束标志。保留原始行号和 `sha256(revision,file,row_index,raw_record)`，禁止覆盖源文件。若完整 prompt 已提供，直接保留，只在受控干预时替换明确分区；若缺失必要上下文，不能凭空补全。缺失字段对应实验 `BLOCKED_FIELD`，不影响其他可做任务。

标注来源：`natural-original`（原始样本）、`natural-derived`（可审查的真实样本变换）、`synthetic-fixture`（独立类型规则合成）。三者分表，不混合平均后声称自然数据发现。原始训练数据是既有正确参考 tactic 来源，不等于唯一正确 tactic；本轮不执行 Lean，不能生成任意负例的正确性标签。

### 2.2 分割和隔离

先分组，再分割，再生成变体。优先按 theorem ID/trace ID；没有时用可可靠提取的定理声明、来源、alpha-normalized 结构和近重复簇，同 theorem 的多 state 保持同组。若只能行级分割，标记 `GROUP_ID_UNAVAILABLE`，不声称定理级独立，另报保守簇统计。未来训练 reserve 也按组隔离。

| 分区 | 建议独立组数 | 用途 |
|---|---:|---|
| pilot | 64 | schema、scorer、模板与标注 QA |
| dev | 300–500 | 诊断难度、标签覆盖、效应估计、阈值冻结 |
| confirm | 1500–2000 | 原始样本主观察；各模型同样本 |
| replicate | 500–1000 | 独立来源/结构复核；确认后一次评估 |
| reserve | 其余组 | 封存，未来才决定是否用于新 QAT |

数量为目标非硬造，按实际组数及 eligibility 冻结。稀有类别单独预定义分层抽样；同时保留代表性随机自然子集，不只看适合反事实改写的简单样本。pilot/dev/confirm/replicate 及其变体永久不得进入未来新训练；reserve 不用于当前模型 forward 或方法选择。未来另建独立方法确认集（可在当前 split 时额外封存），正式 benchmark 一直封存，不读取用于选择规则、生成样本、调参。P0 的历史 SFT 很可能已经接触这些原始样本；此处 holdout 仅针对未来研究/QAT，不是 P0 的未见定理测试。nonce 新名字/新结构只提供受控反事实泛化证据，不证明无预训练污染。

记录 `split_manifest.jsonl`（group_id、sample_id、source、split、raw hash、normalized hash、eligibility、reason），随机种子 data=1701、split=1702、bootstrap=1703、intervention=1704。禁止依据 P1–P6 confirm 结果丢弃样本。所有任务公布从原始数据到可用子集的逐步数量、排除原因和覆盖率。

## 3. G2 统一评分与基础观察 O0（首要任务）

输入 x 为原始 REAL-Prover prompt，目标 a 为记录的参考 tactic。沿用 P0 tokenizer 和原生聊天模板，确认 assistant target boundary，按真实 tokenizer 对联合 prompt+target 编码，核验 prompt prefix/边界；不得简单相加独立 tokenize 的长度。按 token shift 正确 gather，仅目标 token 计分；EOS/stop 是否包含统一冻结。超长样本按事前共同规则排除或分层，不截断目标、不按模型变化截断上下文。float32 logsumexp/gather，模型计算 dtype 记录。

\[\ell_\theta(x,a)=\sum_{j=1}^{|a|}\log p_\theta(a_j\mid x,a_{<j}),\qquad \operatorname{NLL}_\theta=-\ell_\theta/|a|.\]

输出每样本 sum logprob、token count、token NLL、参考 token rank/top-k（可选）、target spans；token KL 若计算则明确 full-vocab 或 top-k+other 合并近似、方向与 mask。主指标为同样本 `NLL_Pi-NLL_P0` 的 macro mean、median、p90、p95 和组级 CI；另报 token-micro NLL。可做有限确定性 greedy tactic/reference exact match，但它是字符串一致率，不是 Lean 正确率。没有 verifier 时禁止将不同生成 tactic 标记为失败。候选集合中的 pair accuracy 仅用于有构造标签的 probes。

预先按目标 tactic 家族（exact/apply/rw/simp/intro/constructor/automation/其他）、长度、proof-state token 数、局部假设数量、目标数量、外部 lemma 名、引用局部标识符数量分层。用 parser/保守规则并抽检；`rw` 之类可同时涉及 lemma 和绑定，不将 tactic 家族直接等价为认知能力。按 P0 难度、长度、家族、来源做匹配或分层；报告 common support，避免用简单短 tactic vs 困难长 tactic 解释机制。P3→P4/P6 与 P0→P1–P6 分别报告。

**额外重要观察**：比较同一 tactic 中局部变量/假设引用、全局 lemma 名、关键词/标点/语法 token 的 NLL delta；严格记录 token span 分类（多 token identifier 作为 span，重叠类别处理），匹配 P0 token NLL、token 数、位置、词频。teacher forcing 测的是条件预测，不是自由生成推理。token 不独立，按 theorem/组聚类。

本项是后续所有专项实验的现实基础。先看真实 state–tactic 数据，不能先构造一个 binding benchmark 再把该 benchmark 的退化当整个 prover 的退化。

## 4. O1：Semantic Binding / Selectivity

### 4.1 自然样本优先

从 O0 的真实样本中提取显式局部引用（如 `exact h`、`exact f h`、`exact And.intro hp hq`、`exact Eq.trans h1 h2`）。先做 eligibility 和语义人工双审：独立局部假设、作用域可追踪、参考 tactic 可同步变换、foil 明确类型不兼容。拒绝 shadowing、依赖 reorder、匿名 binder、宏、复杂 elaboration、引用不明。只改显示次序须注明 formatting intervention，不假定实际内核 state 被重新排序。若原始 prompt 多处引用名字，所有相关声明、proof state、此前 proof、tactic 及与局部名有关的文本必须同步且可核验，否则排除。已知正确样本的合法重命名通过构造保证预期语义，不宣称 Lean 认证。

每组两个因素 s=±1（角色与名字的绑定）、n=±1（独立假设展示顺序）；固定候选 a+ 与 a−，正确候选随 s 翻转，不随 n 翻转。参考 fixture：`h1:a≤b, h2:b≤c, ⊢ a≤c`，a+=`exact le_trans h1 h2`；a−交换 h1/h2；交换名字对应关系改变正确候选，仅换显示顺序不变。候选长度、共同前缀、标识符 token 切分、候选顺序匹配。四种变体全部同一 split。合成类型 DSL fixtures 仅用于自然样本无法覆盖的独立控制（如 Prop、合取、传递性）；可另报 500 组开发外 nonce/未见结构样本，不能替代自然结果。

### 4.2 数学分解与指标

\[d_\theta(s,n)=\ell_\theta(x_{s,n},a_+)-\ell_\theta(x_{s,n},a_-)=B_\theta+sS_\theta+nN_\theta+snI_\theta.\]

B=mean(d), S=mean(sd), N=mean(nd), I=mean(snd)，均为精确 Walsh–Hadamard 分解。最坏 signed margin：

\[M_\theta=\min_{s,n}sd_\theta(s,n)=\min_{n=\pm1}[S_\theta+nI_\theta-|B_\theta+nN_\theta|].\]

`RobustAcc = mean(M>0)`；`PairAcc = mean(s*d>0)`；平局单列。另报四分量、reference NLL、P0-correct retention 与未条件化总体结果。对于误差 e=dQ−d0：

\[\operatorname{mean}(e^2)=\Delta B^2+\Delta S^2+\Delta N^2+\Delta I^2.\]

指标区分有符号 S 损伤与绝对 N/I 增大；`N,I` 含展示位置与名字偏好，不能直接等价为某内部 attention circuit。H1：控制 P0 难度、token 长度和原始家族后，binding 诊断的退化是否超出其他可比结构识别/lemma 选择/形式表达 probes。若其他任务难度无共同支持，只报告各项变化、不声称特异性。P0 自身无法完成任务的家族标 `PROBE_LOW_IDENTIFIABILITY`，完整报告、不根据 W2 删除。以 O0 自然 span 结果和 O1 自然反事实交叉印证。

## 5. O2：量化误差的语义方向与置信度控制

基于 O1 真实四元组误差，比较各 checkpoint 的 ΔB、ΔS、ΔN、ΔI、MSE、robust accuracy，先看 P4 对 P0，再完整报告 P1–P6。检验是否只是正的全局 logit/margin 缩放：dev 拟合无截距正比例，confirm 同时报 raw/rescaled MSE 与各分量；正缩放不改变 pair 排序。

可做纯数学/score-space 对照：对每组同一 d0，取 `e_k=mu+r*z_k`，z 分别为 `s,-s,n,-n,s*n,-s*n`；每组 mean=mu、MSE=mu²+r² 严格相等。mu/r 从 dev 固定或用真实误差的组级能量（分析性对照，不是新 checkpoint）。对各方向比较 robust margin、pair/robust accuracy。所有符号与方向都报告，不仅选最差方向。该实验只展示数学可能性，不能证明真实 W2 误差具有该结构；O1/O0 的实际变化及独立复核才是实证。禁止用 M 的精确构成项回归同一 M 的正确率并把必然相关当作科学发现。真实模型的 matched MSE、P0 margin、family 分层比较为观察关联，不冒充随机因果；优先在独立 probe 或 replicate 检验可迁移性。

## 6. O3：Retrieval Dependency

仅在原始 input 明确包含可解析 retrieval section、参考 tactic 引用可识别全局 lemma 时执行。记录参考 lemma 是否真的存在于原始检索 entries 中、命中名次数、输入长度、原始检索排名。固定 state、context、候选；原始 R+、去掉目标 evidence R−、相同数量/长度/格式的无关条目 Rctrl、原 entries 顺序置换 Rperm；不得伪造错误 theorem 声明，不在线 retrieval。若原始样本未含正确证据则作为独立自然分层，不把它当可控删除实验。

对原始目标 tactic：`Gθ = ℓθ(x,R+)−ℓθ(x,Rctrl)`，同时报告 R+/Rctrl 各自绝对 NLL、长度和名称暴露。另设 name-only 对照（仅在格式可匹配且明确为信息移除时），区分名称复制与类型信息。如果有类型可确定的两个候选，再使用 signed pair margin gain。比较 `ΔG=GQ−G0`；高 gain 可能来自无 evidence 条件变差，不等于正确 evidence 使用变强。H3：量化对相关 evidence 的响应是否下降，或者对无关排列/干扰是否更敏感；同时报告两个方向、绝对性能及 P0 可识别性。字段缺失 `BLOCKED_FIELD`，不构造虚假真实检索。

## 7. O4：Compositional Depth（单 tactic，不是 search）

从自然目标中提取可解析的 term/application AST，记录 depth、node count、叶节点数、目标 token 长度、局部引用数量、tactic 家族和 P0 NLL。不能解析的样本保留 O0，不强行用括号字符计数替代 AST。主观察是同家族、同长度、同 node count、同 P0 难度 strata 中，NLL/margin 退化与深度的关联。common support 不足则标不可识别。深度与长度高度共线时，不宣称 depth-specific 效应。

独立合成控制：同一组任意命题/假设，构造相同 K 个叶节点、K−1 个 `And.intro` 的 balanced/comb 树；goal 与 term 同步，匹配真实 token length、foil 叶交换位置及 LCA（可行时）。例如 `(P∧Q)∧(R∧S)` 对 `P∧(Q∧(R∧S))`。比较同实例 `(mQ_deep−mQ_shallow)−(m0_deep−m0_shallow)`。新树形只说明受控组合泛化；不能从单一逻辑家族推断全部数学证明能力。H4：深度是否存在额外退化？

## 8. 主观察完成后的可选诊断 O5/O6（默认暂停）

此节不属于方法设计；不生成新部署量化方法、不更新任何参数。仅当 O0–O4 发现有独立证据的效应，经人工审核后才可执行，否则 `DEFERRED`。

O5：在同一 P0 构造临时单 block RTN W2 干预（统一量化器、g128、target module），在 dev 测语义敏感度与 generic NLL 敏感度。事先冻结预测与层集合，confirm 对统一全 RTN W2 背景做临时恢复：语义敏感 top-k vs generic NLL top-k vs ≥10 matched random groups vs 权重误差 top-k，匹配恢复参数量、层位置和模块类型；报告误差能量与 generic NLL 恢复。只使用 RTN 控制，不把它当 P1 或 P4。P4/P5 的权重直接替换为 P0 会同时撤销 QAT 更新，不能归因于纯量化；有其 latent weights 时可另做自身 fake-quant on/off，否则跳过。恢复只用于诊断，不称为混合精度方法。

O6：小模块沿实际量化残差 ε 插值，t=0,.1,.25,.5,1；有限差分预测 `ΔS(t)≈t∇S·ε`，在独立组验证 MAE/相关性；比较等范数随机/语义方向扰动，方向由 dev 冻结。t<1 不是 W2 格点模型，线性近似只在实验支持区域成立。默认不做梯度；必要时仅计算诊断梯度不 optimizer.step，不训练。禁止参数坐标变换或量化分组优化作为本阶段方法实验。

## 9. 统计规范与实验顺序

G0 资产 → G1 数据 → G2 P0 pilot、scorer QA → O0 dev（含少量 W2 pilot 若用于功效估计）→ 冻结 `protocol.yaml`、分组、代码 hash、主效应、阈值 → O0–O4 confirm → replicate → 观察报告 → 停止。O5/O6 只有另行批准。可以先 O0 全部模型，再决定是否有足够可用数据做专项，但不得以 confirm 结果临时改动 confirm 检验；新探索必须登记并用另一留出集确认。

- 每种假设只指定一个主效应：O0 P4 vs P0 的 paired macro reference NLL；O1 P4 vs P0 的 robust binding drop 与预设能力差中差；O2 实际语义谱变化及独立复核；O3 evidence gain 差；O4 depth 差中差。其他 checkpoint 均透明报告为对照。若 O1 无可靠对照能力，特异性主张不成立。建议 5pp robust drop 或 0.2 nats margin/gain 为实用阈值（按 dev 事前冻结）。O0 不预设结果方向以外的硬性幅度。
- 按 theorem/cluster 做 paired bootstrap 10000 次，95% CI；二元结果可用 exact McNemar；按家族分层、leave-one-family-out，多个主检验 Holm 校正。CI 与实用阈值分别解释。无显著性不等于无效应。重复 forward 是数值检查而非独立训练种子。若 checkpoint 无多个训练 seed，仅对现有 checkpoint 与样本总体作条件化结论。
- 样本量用 dev 不一致率 q 规划 paired accuracy 差 δ：`N≈(z_(1−α/2)+z_(1−β))²(q−δ²)/δ²`；组内相关与多重检验会增大需求。不因 confirm p 值提前停止。记录所有未匹配样本、缺失原因、coverage、置信区间及限制。
- 观察实验不能证明完整定理证明成功率、不能证明量化导致的所有能力损失。最终正式 benchmark 需未来独立协议；本阶段不执行。

## 10. 实现契约、交付与停止条件

建议新增脚本（是待实现接口，不是已存在文件或已跑命令）：`audit_checkpoints.py`、`audit_state_tactic.py`、`split_data.py`、`score_reference.py`、`build_binding_probes.py`、`score_probes.py`、`analyze_spectrum.py`、`retrieval_probe.py`、`composition_probe.py`、`summarize.py`。scorer 和公式可复用上一版 SOP §4；不得复用其训练脚本/训练配置。首要输出 `data_audit.md`，之后才冻结自然样本主协议。

每条评分记录：`model_id, checkpoint_hash, sample_id, group_id, split, family, source_kind, probe, variant, target_hash, prompt_hash, input_tokens, target_tokens, seq_logprob, nll, span_scores, eligibility, status, failure_type`。保存完整候选分数、实际 mask、实际运行配置、设备/后端、版本、时间、OOM 和排除原因。遇 OOM 降 batch/按长度分桶，不改变单模型 prompt 或选择不同样本。不得将 NA 当 0。

结果表 A（每个 P0–P6 一行）：原始 NLL、ΔNLL、各 span 类别 ΔNLL、参考 exact match（如运行）、Binding PairAcc/RobustAcc、B/S/N/I、retrieval gain、depth penalty、有效组数、覆盖率、状态。每项 natural-original / natural-derived / synthetic-fixture 分表，附置信区间。

结果表 B（每个观察假设一行）：主效应、CI、校正 p、实用阈值、复核结果、混杂控制、支持/反对/不确定/不可识别、限制。E2 理论反例单独标 `MATHEMATICAL_CONTROL`。

报告 `reports/observation_report.md` 必须回答：① 哪些真实样本/目标 span 退化最明显？② 是否在控制 P0 难度、长度与类别后仍成立？③ P3/P4/P5/P6 的变化是恢复还是额外损伤？④ 语义绑定、检索和组合深度是否有一致独立证据？⑤ 哪些数据缺失或 probes 不可识别？⑥ 哪些解释被排除、哪些仍未排除？只列值得后续讨论的机制问题，不写新 loss 或新 QAT 算法。

**强制停止：** 交付原始逐样本结果、汇总表、图（自然数据分布、各类别退化、margin 谱、检索和深度效应）、所有 gate/失败记录及报告后停止。等待研究人员基于实际观察结果决定下一轮研究问题；即使某假设得到支持，也不自动生成或启动方法训练。无支持结果同样是有效交付。
