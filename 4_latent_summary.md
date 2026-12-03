# 4_latent：跨模态对齐、局部几何与未知聚合物泛化

> 截至 `4_latent_5_co2_local_geometry_alignment_audit`。研究对象：Polymer structure（冻结的预训练 Transformer）与 FTIR；预测目标：log₁₀(CO₂ permeability)。核心任务：严格 Group Split 下的未知聚合物性质预测。

## 1. 整体研究逻辑

### 1.1 如何发现 4_latent 这个研究分支？

- **前期实验现象（2_spec 系列）：** Structure 与 FTIR 可以建立一定的跨模态对应关系，但对齐、直接拼接及融合 encoder 并未稳定超越最强单模态，尤其在 unseen-polymer 条件下。这引出了一个问题：对齐是否抑制了原本有用的模态差异？
- **文献启发：** [Multimodal cell foundation models require synergistic integration beyond alignment](https://doi.org/10.1038/s42256-026-01328-3), *Nature Machine Intelligence* (2026)。作者借助 PID（Partial Information Decomposition）区分冗余、独有及协同信息，以 SIS（Synergistic Information Score）诊断融合相对最强单模态的任务收益。十种融合方法的比较表明：多模态不一定优于单模态；任务对跨模态上下文的依赖增强时，协同整合更重要；冻结 encoder 下的线性、受约束对齐存在 spectral ceiling，难以充分利用非线性交互信息。
- **转化为我们的科学问题：** 区分平凡坍缩（表征趋于常量）与选择性信息退化（仍有方差，但有效方向及模态特异性差异被削弱）。Structure 与 FTIR 的信息维度和几何分布不同，是否应该强制它们共享同一个 latent space？什么样的对齐才能改善 Group Split 泛化？

> 文献提供的是研究动机；聚合物中的协同信息尚未通过严格 PID 估计证实。本文的融合 ΔR² 也不是原论文 SIS 的正式计算值。

### 1.2 如何设计检测？

遵循固定 encoder、逐步控制变量的思路，而不是直接更换复杂融合网络。

| 阶段 | 检测设计 |
|---|---|
| `4_latent_1` | 信息审计：比较有效秩、组内方差、结构到光谱的可预测性及单模态/联合预测。 |
| `4_latent_2` | 对齐强度扫描：固定结构 anchor，改变 λ，对比 sample-level / centroid-level alignment，检测有效秩、方差保留、重建与预测。 |
| `4_latent_2b–2c` | 数据治理及控制实验：排查 PSMILES 碰撞，依据化学名称恢复候选结构，比较修复前后，排除结构质量这一混杂因素。 |
| `4_latent_3` | Shared–Private：利用训练折跨模态协方差 SVD 分离共享方向与正交补，仅对齐共享子空间。 |
| `4_latent_3b–4` | 几何审计：比较正交旋转、随机配对及不同白化程度；分别校准模态距离并使用 KRR 检验预测价值。 |
| `4_latent_4b` | 公平 benchmark：相同评价总体下比较 Random / Group Split、CatBoost / KRR，并审计 PCA、metadata 和 Williams filtering。 |
| `4_latent_5` | 局部几何审计：比较测试聚合物到训练集的近邻一致性、性质平滑性、property cliffs 和学习曲线。 |

**发展主线：** 信息差异 → 对齐压缩 → 选择性保留 → 模态特异性几何 → 严格泛化 → 局部共享与互补关系。

### 1.3 目前整体结论

1. **跨模态对齐存在信息压缩风险。** Structure 与 FTIR 的 Item centroid 有效秩约为 7 和 18；增强全空间对齐会降低 FTIR latent 的有效秩和组内差异。这不等于全部性质相关信息被丢失。
2. **保留信息不等于利用信息。** Shared–Private 能显著减轻压缩，但线性融合仍未稳定超越单模态；修复 PSMILES 也未消除负向融合增益。
3. **不同模态需要不同的几何度量。** Structure 偏好保留原始方差结构，FTIR 偏好逐维尺度重平衡；正交旋转本身不改变 isotropic RBF，旋转后标准化才可能改变距离。真实配对对齐尚无稳定独立预测收益。
4. **Group Split 才是当前泛化问题的关键检验。** 论文式随机光谱划分的高分存在聚合物身份重叠；严格分组下 Mixed KRR 达 R²≈0.380，Concat KRR≈0.353，Structure KRR≈0.347，但 Mixed 的 MAE 并非最优。学习曲线尚未明显饱和，不能将 0.38 视为性能上限。
5. **局部共享与互补信息值得选择性利用。** 共享近邻通常性质更接近；另一模态可事后消除约一半的最近邻 property cliffs。应强化有预测意义的共享关系，同时保留可能纠正错误近邻的独有关系，而非消除所有模态差异。

## 2. 六个最重要的 Panels（建议汇报顺序）

以下仅选 6 个独立 panel，每个对应一个主要科学问题；其余实验作为控制证据，不单独展示。

### Panel 1 — 强对齐是否导致 latent space 压缩？

- **测试目的 →** 检验跨模态对齐是否削弱有效信息维度。
- **测试设计 →** 冻结 Structure anchor，逐步增加 λ（0–10），对比 sample / centroid alignment 及修复前的全量 / 排除冲突样本条件；测量 held-out FTIR centroid effective rank。
- **对应 PNG →** `4_latent_2_co2_alignment_strength_sweep.png`，**Panel b — Effective information dimension**。
- **结论 →** 强 sample alignment 使有效秩约 7.08→4.05；删除冲突样本后趋势仍存在。说明在当前架构下，强对齐会造成有效维度压缩，而不只是结构碰撞所致。

### Panel 2 — 选择性对齐能否保留模态特异性差异？

- **测试目的 →** 验证 Shared–Private 是否能够缓解全空间对齐造成的压缩。
- **测试设计 →** 训练折 SVD 提取 4 个共享方向，仅对齐共享光谱子空间，其余方向保持不变；与全空间 16D、24D 及相同 SVD 基底的全空间对齐比较组内方差保留率。
- **对应 PNG →** `4_latent_3_co2_shared_private_decomposition.png`，**Panel e — Within-Item variance retention**。
- **结论 →** λ=10、centroid 条件下，Selective 保留约 96.2% 组内方差，Full PCA 24D 仅约 32.8%，相同 SVD 基底的 Full alignment 约 39.8%。选择性对齐显著缓解信息压缩；但相同名义 λ 不等于相同实际对齐程度。

### Panel 3 — 不同模态是否需要不同的 latent geometry？

- **测试目的 →** 检验限制预测性能的是信息量，还是信息在距离度量中的权重。
- **测试设计 →** 保持 PCA 维度及 KRR 预测器不变，扫描 partial-whitening exponent τ=0、0.25、0.5、0.75、1；各条件通过 nested grouped CV 调参。
- **对应 PNG →** `4_latent_4_co2_modality_specific_metric_learning.png`，**Panel b — Partial-whitening response**。
- **结论 →** 随 τ 从 0 增至 1，Structure R² 从 0.330 降至 0.239，而 FTIR 从 0.233 升至 0.287。相反趋势支持模态特异性几何校准；不应默认两种 latent space 采用相同的标准化与距离度量。

### Panel 4 — 为什么 Group Split 下的预测性能远低于论文式复现？

- **测试目的 →** 确认当前低 R² 的主要评价因素，并建立未知聚合物泛化的公平 benchmark。
- **测试设计 →** 固定 118 个 A+B 测试 Items、相同特征及 CatBoost 参数，对比 spectrum-row Random KFold、Item GroupKFold、Structure GroupKFold，统一采用 Item-level OOF R² 评价。
- **对应 PNG →** `4_latent_4b_co2_paper_benchmark_reassessment.png`，**Panel b — Split sensitivity (matched)**。
- **结论 →** FTIR-only R² 从随机划分的 0.739 降至严格结构分组的 0.283；联合 + metadata 从 0.846 降至 0.320。随机划分包含大量训练/测试聚合物重叠，因此复现高分不能代表 unseen-polymer 泛化。该结果不能反推论文最终实际采用的划分流程。

### Panel 5 — 哪些共享几何关系值得对齐？

- **测试目的 →** 判断 Structure 与 FTIR 共同认可的近邻是否具有更高的性质相关性。
- **测试设计 →** 严格结构分组下，分别在两种模态中检索测试 Item 的训练集 Top-k 近邻（k=1、3、5、10、20），分为 shared、Structure-only、FTIR-only 三组，比较绝对 log₁₀ permeability 差异。
- **对应 PNG →** `4_latent_5_co2_local_geometry_alignment_audit.png`，**Panel e — Shared vs exclusive neighbours**。
- **结论 →** k=5 时，shared 的平均性质差异为 0.621，Structure-only 为 1.107，FTIR-only 为 1.026；所有 k 下 shared 均更低。共享局部几何具有较高性质一致性，但仍需距离/排名匹配对照，排除双重近邻筛选效应。

### Panel 6 — 为什么不能只保留共享信息？

- **测试目的 →** 验证模态特异性几何能否提供互补价值，纠正另一模态的错误近邻。
- **测试设计 →** 将最近邻性质差异 ≥1 log₁₀ unit（渗透率相差至少 10 倍）定义为 property cliff；比较另一模态是否排除该近邻、是否找到非 cliff 最近邻，以及固定 β=0.75 的 Mixed geometry 是否消除 cliff。
- **对应 PNG →** `4_latent_5_co2_local_geometry_alignment_audit.png`，**Panel f — Nearest-neighbour property cliffs**。
- **结论 →** 两单模态最近邻 cliff rate 均约 32%；在各自 cliff 案例中，另一模态分别可事后消除 52.4% 和 52.6%，固定 Mixed 仅消除约 38.0% 和 49.4%。不同局部区域可能需要不同的模态权重；尚不能用未知测试标签提前识别应信任哪个模态。

## 3. 下一阶段的核心假设

**Property-aware selective relational alignment：** 不再强制样本坐标一致，而是学习性质相关的局部几何、强化可靠的共享近邻关系，同时保留能够纠正错误近邻的模态特异性关系。

先进行 `4_latent_5b_property_aware_metric_learning`：只利用训练折标签学习正则化的单模态距离权重，再与随机权重、打乱标签、原始度量及 Mixed KRR 进行比较。之后检验选择性关系对齐能否在监督度量学习之外提供独立收益，以 Group Split R²、MAE、局部性质差异及 cliff rate 为主要指标。

> 证据边界：当前仅针对 Bath 数据集 CO₂ 任务；数值为实验汇总的近似值，各阶段的 cohort 和划分协议不完全一致，五个 CV seeds 非独立实验。有效秩和方差是几何诊断，并非严格的信息论分解；局部互补性属于事后观察，尚未证明可学习的协同整合。
