# Polymer structure–FTIR latent space 研究记忆档案

**更新日期：2026-12-01｜版本：20261201｜覆盖：2_spec_0–17（含2b、两个11版本）、1112光谱分支、4_latent_1–21c2。保留1129版全部101项历史记录，新增14项已实测记录（含同号20d独立分支，总115个编号记录）。16b仍未完成；20e独立编号未核实；21c3–21c5为待执行方案。**

> 本文件为跨会话研究记录与下一步设计，不是论文或正式统计结论。原始证据为已找回的 Python、PNG、JSON，以及早期 `4_latent_summary.md` 和 2_spec source bundles。每一节提供实际原始文件链接、实验目的、结论和源数据中的训练协议。完整数值、每折、每 seed、属性任务、预测以及中间结果以原 JSON 为准。此次只读取已提交的真实结果，没有重新运行实验。相同名称的多次上传/重画版本不全部保存；使用已找到的无版本后缀文件作为主归档；无法确认这是本地最终版。本次将 4_latent 系列 PNG 改为当前工作目录下 `4_latent_X_outputs/filename.png` 的相对路径；此前2_spec/1112原图继续指向已解压的 `latent_archive_sources/` 以避免猜测实际输出目录。图片与本Markdown应存放于同一级项目根目录。可用配套PowerShell脚本自动核验并修复本机图片路径，未提供原PNG的实验不能保证显示。

> 2026-11-26补充：13e–15c的12份真实JSON均已读取；14c–15c的9份PNG可核验，13e/14a/14b原PNG本次未取得。新增结论以JSON及已提交图为主，事后分析或历史计算明确标注；不包含合成测试结果。本文仅交付Markdown，不打包图片或脚本。

> 2026-11-28补充：本次读取16a、16c、17a–17e、18a及18b两版真实JSON（17e采用修复版），16b仅有脚本；逐波数896–998统计重新计算，未重跑训练。新增图片/脚本链接使用项目本地相对路径，未打包文件。18b与17e上传的 `(1)` 是新版，原名本地输出可能已覆盖旧版；校验表区分两版。

> 2026-11-29补充：新增18c、19a–19h实测记录、最新最佳模型原理、特征与波数解释、过拟合评估和未决问题。此次仅更新Markdown；原图/原JSON/脚本不打包；新增精确数值以历史会话核对记录为基础，未重新逐项解析全部源文件或重跑训练。

> 2026-12-01补充：本次核对19i、Stage20及21a–21c2原始结果JSON，保存主要数值、数据清理、负面结果与证据边界；21系列PNG/脚本已取回。Stage19i/20的PNG与部分脚本未重新取回，所列相对链接为历史项目命名约定，不保证本地文件存在。仅交付Markdown，不重跑训练或打包图片。

**最新实验入口：** [截至21c2的当前研究判断](#current20261201) · [21a–21c2 精细光谱及受控化学差谱](#stage21) · [Stage20 精细光谱特征](#stage20) · [19i Chain可恢复与残差](#stage19i) · [19a–19h 性质优化与可靠性审计](#stage19) · [2026-11-29 当前研究判断、模型与方法字典](#current20261129) · [16a–16c 小样本回归](#stage16) · [17a–17e 链段构象与拓扑](#stage17) · [18a–18b 光谱恢复与ORDER](#stage18) · [2026-11-28 当前研究判断](#current20261128) · [13e–14h 光谱、identity与残差诊断](#4_latent-14a14h光谱化学信息与性质泛化残差学习及背景敏感性) · [15a–15c Virtual Latent Space](#4_latent-15a15cco-单性质-virtual-latent-space-与逆向变形) · [2026-11-26 历史研究判断](#410-2026-11-26-当前研究判断截至15c) · [12c–12e 非线性与融合负迁移](#64--4_latent_12c_nonlinear_entanglement_metric_learning--非线性交互与性质感知度量学习已实测) · [13a–13d 身份—性质—光谱信息审计](#4_latent-13a13d-重新确定的主线聚合物身份光谱性质泛化) · [2026-11-22 综合判断](#49-2026-11-22-研究转折与下一步13e计划)

## 0. 项目背景和约定

- 工作目录：`D:\TJU\Automatic experiment\meso_encoder\polybench2026`（历史约定；本地项目未挂载）。Stage1 polymer Transformer 预训练权重历史使用 `weight\1r_a_polymer_encoder.pt`；历史脚本的实际 checkpoint/config/source 见各 JSON。Structure 表示用 S，实验 FTIR 表示用 F，RDKit 35 个显式化学概念用 C 或 FG/G（各脚本含义可能不同）。
- 数据源：Jafari, Salehi & Castro Dominguez, *Journal of Membrane Science* 760, 126184 (2026)，Bath gas-permeability benchmark；上游 FTIR：Al et al., *Infrared-Driven Polymer Intelligence* (2025), DOI `10.1002/aisy.202500427`。来源名称/论文映射来自历史项目记录及 preparation README，不重新联网验证。
- 204 个性质表 Item，860 条 FTIR/131 个谱映射 Item，854 条匹配 129 个 nominal Item；早期 complete case 833 条/128 Item（缺少 SMILES 等），后来恢复候选结构后 D4 127 Item/829 spectra，可信 A+B 118 Item/784 records；后期完整六气体 111 个独立 union-structure groups。不同阶段过滤、聚合粒度、模型和划分不同，不能直接把所有 R² 画成一个进步曲线。843 条/128 Item 是 CH4 的 coverage，不是 833 条结构完整 cohort。
- 性质标签为名义聚合物 Item 的数据库值，不是每一条 SpectraBase FTIR 对应同一实测膜的 permeability。每个 nominal Item 多谱可能来自不同物理样品、分子量、处理方法、测量方式等；本数据无逐谱元数据，不能识别这些来源。重复谱不是独立性质标签。
- 一般预测目标 `log10(CO2 permeability in Barrer)`；多任务包括六气体 CO2/H2/He/O2/N2/CH4、共同 PC1、六 residual、六数据库 log-ratio。Ratio 不保证是同条件实验选择性。早期有随机 row split，用于复现/诊断；研究主任务是未知结构泛化。训练折内拟合 PCA/标准化/分解/核尺度，nested CV 调参；后期常用 seeds 40 42 123 2025 2026、5 outer folds、3 inner folds、2000 bootstrap（具体以 JSON 为准；13a–13c部分诊断不用inner folds）。重复 seeds 非独立；固定 OOF group bootstrap 不含完全重训不确定性，多数 CI 未多重校正。
- CPU 默认命令示例：`python .\4_latent_9c_chemistry_guided_shared_private_descriptor_extraction.py --target CO2 --seeds 40 42 123 2025 2026 --device cpu`。不同早期脚本的 CLI 有差别，不强行套用。每个实验正常输出一张多 panel PNG、一份 JSON（新增实验 JSON 上限 10 MB）；后续目录命名固定 `4_latent_<stage>_outputs/`，PNG 的字体、配色、线宽与 panel 间距应参照 9a–11e 的成熟版式；panel尽量接近1:1，根据图表内容调整，不使用过宽布局；2026-11-26起所有科研PNG固定 `fig.savefig(..., dpi=600)`。


### 本地图片路径与 Markdown 显示说明（2026-11-26 更新）

本文件应直接放在 `D:\TJU\Automatic experiment\meso_encoder\polybench2026` 根目录，示例目录：

```text
polybench2026/
├── 20261201_latent_space_memory_updated.md
├── 4_latent_9c_outputs/
│   └── 4_latent_9c_chemistry_guided_shared_private_descriptor_extraction.png
├── 4_latent_12a_outputs/
│   └── 4_latent_12a_ftir_backprojection_guided_finetuning.png
├── 4_latent_12b_outputs/
│   └── 4_latent_12b_variance_property_relevance_audit.png
├── 4_latent_12c_outputs/
│   └── 4_latent_12c_nonlinear_entanglement_metric_learning.png
├── 4_latent_13a_outputs/
│   └── 4_latent_13a_polymer_identification_audit.png
├── 4_latent_13b_outputs/
│   └── 4_latent_13b_identity_property_gap_audit.png
├── 4_latent_13c_outputs/
│   └── 4_latent_13c_spectral_property_cliffs_audit.png
├── 4_latent_13d_outputs/
│   └── 4_latent_13d_identity_property_spectral_information_audit.png
└── latent_archive_sources/    # 如果已解压历史归档，提供早期2_spec和1112的图
```

图片引用使用**相对于Markdown所在目录**的路径，而非Windows绝对路径，也不依赖Markdown预览器的工作目录。例如：

```markdown
![9c 结果图](4_latent_9c_outputs/4_latent_9c_chemistry_guided_shared_private_descriptor_extraction.png)
```

**若某张图不显示：** 首先确认该 PNG 是否确实在指定位置。对历史文件或输出文件重命名的情况，可在项目根目录执行随文附带的 `repair_latent_md_images.ps1`，脚本会检查实际存在的PNG并在目录树中寻找同名文件；找不到时报告缺失，绝不假定文件存在。VS Code 推荐使用 Markdown Preview（`Ctrl+Shift+V`）或支持本地相对图片路径的渲染器。**12c–13d** 的真实 PNG/JSON 已在本次更新中根据当前会话附件核验；文内路径是本地项目约定输出目录的相对路径，不代表这些输出文件随本 Markdown 一并打包。


## 1. 整体科学主线（不是只追求 R²）

```mermaid
flowchart TD
  A[2_spec: 复现 FTIR 基线与严格泛化] --> B[结构预训练 / 融合 / 对齐]
  B --> C[4_latent 1-3: 信息容量、对齐压缩、选择性保留]
  C --> D[4_latent 3b-5: 模态几何与邻域]
  D --> E[5a-5b: RDKit 探针、完整 shared/private 消融]
  E --> F[6a-6c: 化学语义、几何归因、光谱验证]
  F --> G[7a-7a_3: 六气体、共同和特异任务]
  G --> H[8a-8d: 实验谱残差、FG、局部环境、异质性]
  H --> I[9a-9c: 统计分解、化学归因、具名描述符]
  I --> J[10: 回到完整 residual 定位性质相关化学/物理信息]
  J --> K[11: 匹配结构变化与任务微调]
  K --> L[12a–12c: 光谱方向微调、方差及非线性]
  L --> M[12d–12e: 多模态负迁移与准入失败]
  M --> N[13a: Random split 与 Polymer ID 识别]
  N --> O[13b–13c: 未知聚合物偏差、近邻与性质悬崖]
  O --> P[13d: Identity / Recovery / Property 波数功能分离]
  P --> Q[13e–15c: 可恢复与残差、虚拟空间]
  Q --> R[16–18b: 小样本、Chain、ORDER]
  R --> S[18c: 波数恢复与CO2窗口]
  S --> T[19a–19f: 全谱、加权、独立多核]
  T --> U[19g: 条件消融与核空间]
  U --> V[19h: 泛化、过拟合与光谱信息图]
```

研究动机：普通的跨模态融合假定对齐后表示更好；但 S 与 F 不仅分布不同，也具有不同的信息来源。历史的 multi-modal cell foundation models beyond alignment 文献（见 `4_latent_summary.md`）提供 redundancy/unique/synergy 思路，当前实验的 CCA/JIVE/残差并非严格 PID，不能声称测量了信息论独有或协同信息。

**三层评估**：intrinsic（effective rank、CKA/RSA、重建、稳定性）；chemical/physical grounding（独立化学 probe、波数反投影、条件响应、外部/实验验证）；extrinsic（R²、MAE、grouped OOD、conditional gain）。R² 是特定预测器/数据/目标下的效用，不定义所有表示质量。CKA 比较中心化样本相似性结构；RSA 比较样本对距离/相异性矩阵的关联。

## 2. 逐阶段实验记录

每项的完整图尽量通过同级相对路径内嵌；Panel字母只在有可靠历史记录或原始脚本可核验时使用，未存档者按图组功能描述，不臆造字母。每张图之后立即附有重点图解，区分方法、观察与解释边界。`原始协议` 是从该阶段 JSON 直接抄录的机器记录，方便追溯不同 cohort、训练策略和限制。数字汇总使用原始记录的 mean；不必然是同粒度的 R²。源文件内可能保留历史规划、旧版 config 和警告。


### 2_spec：复现、光谱–结构融合和跨模态初探


#### 01 | `2_spec_0_audit` — 数据准备与配对审计

- **脚本：** [`2_spec_0_audit.py`](latent_archive_sources/2_spec_0_audit.py)
- **结果：** [`2_spec_0_audit.json`](latent_archive_sources/2_spec_0_audit.json)
- **实验：** 审计 Dataset.csv、graphs.csv、先前 FTIR 数据和公开 notebook；检查 ID、缺失 SMILES、目标覆盖、映射差异和 CV 泄漏。
- **结论：** 来源映射 860 条、131 个名义 Item；854 条对应 129 个有 CO2 等标签的 Item；CH4 有 843 条/128 Item。谱图编号的重叠不证明实验样品一致。
- **图/关键 panel：** 该阶段没有独立 PNG；审计 JSON、README 和 preparation ZIP。


没有可核实的独立图文件。




#### 02 | `2_spec_1_reproduce` — 论文式基线复现

- **脚本：** [`2_spec_1_reproduce.py`](latent_archive_sources/2_spec_1_reproduce.py)
- **结果：** [`2_spec_1_co2_reproduction.json`](latent_archive_sources/2_spec_1_co2_reproduction.json)
- **实验：** FTIR PCA + family/metadata + CatBoost；比较全局 PCA + random KFold 与训练折 PCA + polymer GroupKFold；报告 log10 和 Barrer。
- **结论：** 归档的 summary：paper-style log10 R² 0.9057、MAE 0.2917；strict R² 0.0725、MAE 0.9166；随机划分训练/测试聚合物身份重叠，而严格分组为零。此为公开 notebook 核心流程近似，不是完整论文协议的证明。
- **图/关键 panel：** 随机/严格预测散点与指标对照。


![2_spec_1_reproduce 原始结果图](latent_archive_sources/2_spec_1_co2_reproduction.png)


**重点图解：** 本次重点发现对应 **随机划分预测散点（原图字母未存档）**、**严格分组预测及指标对照（原图字母未存档）**。**随机划分预测散点（原图字母未存档）** 通过使用全数据PCA与随机KFold复现论文式流程，可以看出高分主要反映行级/聚合物身份重叠的预测任务；**严格分组预测及指标对照（原图字母未存档）** 通过采用聚合物分组且仅在训练折拟合PCA，可以看出R²由0.9057降至0.0725，不能用随机划分证明未知聚合物泛化。（本阶段历史记录没有保存原图 panel 字母，图组名称为内容定位，不对应未经核实的字母。）

[打开原始 PNG](latent_archive_sources/2_spec_1_co2_reproduction.png)


**原始数值摘录（JSON 字段 `summary`；原字段含义，不同阶段不可直比）**

| Model/condition | R² | MAE | Skill |
|---|---:|---:|---:|
| paper_style | 0.9057 | 0.2917 | — |
| strict_grouped | 0.0725 | 0.9166 | — |


<details>
<summary>原始协议（JSON，展开查看）</summary>

```json
{
  "paper_style": "Full-data PCA + shuffled KFold; reconstructs notebook's leakage-prone evaluation design, not its applicability-domain filtering.",
  "strict_grouped": "Training-fold-only PCA + shuffled GroupKFold; no test polymer in training fold.",
  "data_mapping": "Official Bath 1709 graphs.csv is authoritative; older study mapping differs for 52 records.",
  "scores": "Pooled out-of-fold predictions; may differ from mean-of-fold scores in paper."
}
```

</details>


#### 03 | `2_spec_2_generalization_diagnosis` — 未知聚合物泛化诊断

- **脚本：** [`2_spec_2_generalization_diagnosis.py`](latent_archive_sources/2_spec_2_generalization_diagnosis.py)
- **结果：** [`2_spec_2_co2_generalization_diagnosis.json`](latent_archive_sources/2_spec_2_co2_generalization_diagnosis.json)
- **实验：** 严格 Item grouped CV、训练折内 PCA（95% 方差）、dummy/family/Ridge/CatBoost/融合，分析样本分布和特征/划分敏感性。
- **结论：** R²：dummy −0.071、family −0.249、spectra Ridge 0.053、spectra CatBoost 0.095、fusion 0.096。仅 family/光谱尚不足以稳定外推。
- **图/关键 panel：** 完整多 panel 图；具体面板标签以原 PNG 为准。


![2_spec_2_generalization_diagnosis 原始结果图](latent_archive_sources/2_spec_2_co2_generalization_diagnosis.png)


**重点图解：** 本次重点发现对应 **分组基线比较（原图字母未存档）**、**折内特征处理/分布诊断（原图字母未存档）**。**分组基线比较（原图字母未存档）** 通过对dummy、family、FTIR Ridge/CatBoost与融合采用同一Item分组，可以看出融合R²约0.096，仍缺乏稳定的外推能力；**折内特征处理/分布诊断（原图字母未存档）** 通过在训练组中进行95%方差PCA并检查划分敏感性，可以看出随机谱行和聚合物身份不能当作独立样本。（本阶段历史记录没有保存原图 panel 字母，图组名称为内容定位，不对应未经核实的字母。）

[打开原始 PNG](latent_archive_sources/2_spec_2_co2_generalization_diagnosis.png)


**原始数值摘录（JSON 字段 `summary`；原字段含义，不同阶段不可直比）**

| Model/condition | R² | MAE | Skill |
|---|---:|---:|---:|
| dummy | -0.0711 | 1.0785 | — |
| family_catboost | -0.2489 | 1.1737 | — |
| spectra_ridge | 0.0533 | 1.0270 | — |
| spectra_catboost | 0.0948 | 0.9562 | — |
| fusion_catboost | 0.0959 | 0.9252 | — |


> 原始协议：5-fold GroupKFold by polymer identity, fold-local PCA, 95% variance


#### 04 | `2_spec_2b_paper_reproduction_audit` — 论文细节与 Williams filtering 审计

- **脚本：** [`2_spec_2b_paper_reproduction_audit.py`](latent_archive_sources/2_spec_2b_paper_reproduction_audit.py)
- **结果：** [`2_spec_2b_co2_paper_reproduction_audit.json`](latent_archive_sources/2_spec_2b_co2_paper_reproduction_audit.json)
- **实验：** 对照论文公开流程的固定 32 PC、全局 PCA、随机行划分，以及全样本 Williams 过滤/严格训练折过滤；区分 pooled OOF 与 mean-fold。
- **结论：** seed 40 的 pooled log10 R²：paper-before 0.8996、paper-after 0.9178、strict-before 0.1111；Williams 去除 41 条、剩余 813 条。全数据目标参与过滤仅作历史复现，不是无偏泛化性能。
- **图/关键 panel：** 完整多 panel 图；具体面板标签以原 PNG 为准。


![2_spec_2b_paper_reproduction_audit 原始结果图](latent_archive_sources/2_spec_2b_co2_paper_reproduction_audit.png)


**重点图解：** 本次重点发现对应 **paper-style 前后过滤对照（原图字母未存档）**、**strict-before 对照（原图字母未存档）**。**paper-style 前后过滤对照（原图字母未存档）** 通过比较固定PC、全局PCA、随机KFold和Williams过滤，可以看出pooled R²约0.900→0.918；**strict-before 对照（原图字母未存档）** 通过将PCA和所有筛选限定于训练折并分组留出聚合物，可以看出R²约0.111；全数据参与的过滤不属于无偏估计。（本阶段历史记录没有保存原图 panel 字母，图组名称为内容定位，不对应未经核实的字母。）

[打开原始 PNG](latent_archive_sources/2_spec_2b_co2_paper_reproduction_audit.png)




#### 05 | `2_spec_3_polymer_rep_fusion` — 预训练结构表示与 FTIR 初步融合

- **脚本：** [`2_spec_3_polymer_rep_fusion.py`](latent_archive_sources/2_spec_3_polymer_rep_fusion.py)
- **结果：** [`2_spec_3_co2_polymer_rep_fusion.json`](latent_archive_sources/2_spec_3_co2_polymer_rep_fusion.json)
- **实验：** 冻结 Stage1 polymer encoder；同一 128 Item/833 spectra complete-case 总体下对照 FTIR+family、polymer、联合、Morgan、随机表示；按 Item 分组。
- **结论：** R²：FTIR+family 0.091、polymer 0.191、FTIR+polymer 0.209、full 0.197、FTIR+Morgan 0.190、随机融合 0.041。存在初步融合收益，但不足以认定预训练特有增益。
- **图/关键 panel：** 完整多 panel 图；具体面板标签以原 PNG 为准。


![2_spec_3_polymer_rep_fusion 原始结果图](latent_archive_sources/2_spec_3_co2_polymer_rep_fusion.png)


**重点图解：** 本次重点发现对应 **冻结结构与谱融合对照（原图字母未存档）**、**Morgan/随机结构控制（原图字母未存档）**。**冻结结构与谱融合对照（原图字母未存档）** 通过对比FTIR+family、Stage1和FTIR+Stage1，可以看出组合R²约0.209，优于单一Stage1 0.191但幅度有限；**Morgan/随机结构控制（原图字母未存档）** 通过将普通指纹与随机表征纳入同一Item组划分，可以看出初步融合收益不能归因于预训练独有贡献。（本阶段历史记录没有保存原图 panel 字母，图组名称为内容定位，不对应未经核实的字母。）

[打开原始 PNG](latent_archive_sources/2_spec_3_co2_polymer_rep_fusion.png)


**原始数值摘录（JSON 字段 `summary`；原字段含义，不同阶段不可直比）**

| Model/condition | R² | MAE | Skill |
|---|---:|---:|---:|
| M0_FTIR_FAMILY | 0.0910 | 0.9262 | — |
| M1_POLYMER | 0.1910 | 0.9189 | — |
| M2_FTIR_POLYMER | 0.2094 | 0.8954 | — |
| M3_FULL | 0.1966 | 0.8791 | — |
| M4_FTIR_MORGAN | 0.1898 | 0.8371 | — |
| M5_FTIR_RANDOM | 0.0407 | 0.9588 | — |


> 原始协议：5-fold grouped by Item; fold-local PCA; frozen Stage1 encoder; identical splits per seed


#### 06 | `2_spec_4_representation_contribution_audit` — 结构表征贡献消融

- **脚本：** [`2_spec_4_representation_contribution_audit.py`](latent_archive_sources/2_spec_4_representation_contribution_audit.py)
- **结果：** [`2_spec_4_co2_representation_contribution_audit.json`](latent_archive_sources/2_spec_4_co2_representation_contribution_audit.json)
- **实验：** 对比冻结 trained/untrained Transformer、raw token、Morgan 与随机向量；相同折、CatBoost 参数、cluster bootstrap。
- **结论：** R²：FTIR+trained 0.178、untrained 0.092、Morgan 0.183、trained+Morgan 0.228、raw token 0.184。预训练相对未训练有价值线索，但并不稳定优于普通结构特征。
- **图/关键 panel：** 完整多 panel 图；具体面板标签以原 PNG 为准。


![2_spec_4_representation_contribution_audit 原始结果图](latent_archive_sources/2_spec_4_co2_representation_contribution_audit.png)


**重点图解：** 本次重点发现对应 **Trained/untrained对照（原图字母未存档）**、**Morgan、token和组合对照（原图字母未存档）**。**Trained/untrained对照（原图字母未存档）** 通过固定下游CatBoost和分组划分，仅替换结构encoder是否预训练，可以看出FTIR+trained R²0.178 vs untrained 0.092；**Morgan、token和组合对照（原图字母未存档）** 通过比较显式fingerprint、raw token和训练表示，可以看出trained+Morgan 0.228，但单独预训练表示未稳定超越普通结构特征。（本阶段历史记录没有保存原图 panel 字母，图组名称为内容定位，不对应未经核实的字母。）

[打开原始 PNG](latent_archive_sources/2_spec_4_co2_representation_contribution_audit.png)


**原始数值摘录（JSON 字段 `summary`；原字段含义，不同阶段不可直比）**

| Model/condition | R² | MAE | Skill |
|---|---:|---:|---:|
| S_FTIR_FAMILY | 0.0910 | 0.9262 | — |
| T_FTIR_TRAINED | 0.1781 | 0.9125 | — |
| U_FTIR_UNTRAINED | 0.0919 | 0.9517 | — |
| G_FTIR_MORGAN | 0.1835 | 0.8460 | — |
| F_FTIR_TRAINED_MORGAN | 0.2282 | 0.8596 | — |
| P_TRAINED_ONLY | 0.1732 | 0.9207 | — |
| R_FTIR_RANDOM_VECTOR | 0.0523 | 0.9521 | — |
| H_FTIR_RAW_TOKENS | 0.1844 | 0.9088 | — |


> 原始协议：5-fold shuffled polymer-group holdout per seed; identical rows/folds for every model; spectra and representation PCA fitted on training fold only; frozen encoders; CatBoost fixed hyperparameters


#### 07 | `2_spec_5_spectral_information_audit` — 光谱信息及残差增益

- **脚本：** [`2_spec_5_spectral_information_audit.py`](latent_archive_sources/2_spec_5_spectral_information_audit.py)
- **结果：** [`2_spec_5_co2_spectral_information_audit.json`](latent_archive_sources/2_spec_5_co2_spectral_information_audit.json)
- **实验：** 比较 S/F/Morgan 单独与联合；随机打乱 FTIR 配对、误差残差相关性、配对组 bootstrap；检查光谱信息是否独立贡献性质预测。
- **结论：** R²：Morgan 0.101、S 0.173、F 0.091、F+Morgan 0.183、F+S 0.178、full 0.240；打乱 FTIR 后 Morgan 0.099、S 0.171。光谱相对不同结构基线的价值不相同。
- **图/关键 panel：** 完整多 panel 图；具体面板标签以原 PNG 为准。


![2_spec_5_spectral_information_audit 原始结果图](latent_archive_sources/2_spec_5_co2_spectral_information_audit.png)


**重点图解：** 本次重点发现对应 **跨模态性质预测（原图字母未存档）**、**光谱置乱对照（原图字母未存档）**。**跨模态性质预测（原图字母未存档）** 通过比较FTIR、Transformer、Morgan及融合，可以看出完整融合R²0.240，模态贡献依赖参考基线；**光谱置乱对照（原图字母未存档）** 通过打乱配对FTIR观察性能变化，可以看出不能将谱的增量直接解释为独立膜微结构信息。（本阶段历史记录没有保存原图 panel 字母，图组名称为内容定位，不对应未经核实的字母。）

[打开原始 PNG](latent_archive_sources/2_spec_5_co2_spectral_information_audit.png)


**原始数值摘录（JSON 字段 `summary`；原字段含义，不同阶段不可直比）**

| Model/condition | R² | MAE | Skill |
|---|---:|---:|---:|
| M0_MEAN | -0.0558 | 1.0767 | — |
| M1_MORGAN | 0.1005 | 0.9332 | — |
| M2_TRANSFORMER | 0.1732 | 0.9207 | — |
| M3_FTIR | 0.0908 | 0.9632 | — |
| M4_FTIR_MORGAN | 0.1835 | 0.8460 | — |
| M5_FTIR_TRANSFORMER | 0.1781 | 0.9125 | — |
| M6_FULL | 0.2401 | 0.8567 | — |
| M7_PERM_FTIR_MORGAN | 0.0994 | 0.9086 | — |
| M8_PERM_FTIR_TRANSFORMER | 0.1709 | 0.9238 | — |


> 原始协议：GroupKFold/seed shuffling by polymer Item; equal complete-case population; 95% spectral PCA per train fold; 16d feature PCA per train fold; frozen Transformer; paired cluster bootstrap by polymer


#### 08 | `2_spec_6_polymer_translator_audit` — PSMILES 结构转换必要性

- **脚本：** [`2_spec_6_polymer_translator_audit.py`](latent_archive_sources/2_spec_6_polymer_translator_audit.py)
- **结果：** [`2_spec_6_co2_polymer_translator_audit.json`](latent_archive_sources/2_spec_6_co2_polymer_translator_audit.json)
- **实验：** 对比当前 indexed SMILES、语法修复、graph canonical、raw wildcard；检查 token/embedding 漂移、无效结构及融合表现。
- **结论：** FTIR+current 0.178、syntax repaired 0.207、canonical 0.138、raw wildcard 0.184；JSON 的严格推荐标志为 false。语法修复值得审计，但不能宣称 translator 已实现可靠性质增益。
- **图/关键 panel：** 完整多 panel 图；具体面板标签以原 PNG 为准。


![2_spec_6_polymer_translator_audit 原始结果图](latent_archive_sources/2_spec_6_co2_polymer_translator_audit.png)


**重点图解：** 本次重点发现对应 **结构预处理条件对照（原图字母未存档）**、**token/embedding漂移（原图字母未存档）**。**结构预处理条件对照（原图字母未存档）** 通过比较indexed SMILES、语法修复、graph canonical和raw wildcard，可以看出修复R²0.207，canonical降至0.138；**token/embedding漂移（原图字母未存档）** 通过检查不同结构语法映射后的表示差异，可以看出候选转换尚不足构成经过验证的translator。（本阶段历史记录没有保存原图 panel 字母，图组名称为内容定位，不对应未经核实的字母。）

[打开原始 PNG](latent_archive_sources/2_spec_6_co2_polymer_translator_audit.png)


**原始数值摘录（JSON 字段 `summary`；原字段含义，不同阶段不可直比）**

| Model/condition | R² | MAE | Skill |
|---|---:|---:|---:|
| FTIR_ONLY | 0.0908 | 0.9632 | — |
| CURRENT_INDEXED | 0.1781 | 0.9125 | — |
| SYNTAX_REPAIRED | 0.2070 | 0.8896 | — |
| GRAPH_CANONICAL | 0.1384 | 0.9091 | — |
| RAW_WILDCARD | 0.1844 | 0.9088 | — |
| FTIR_MORGAN | 0.1835 | 0.8460 | — |
| CURRENT_POLYMER_ONLY | 0.1732 | 0.9207 | — |
| CANONICAL_POLYMER_ONLY | 0.1130 | 0.9305 | — |



#### 09 | `2_spec_7_spectral_encoder_baseline` — 光谱 encoder 基线

- **脚本：** [`2_spec_7_spectral_encoder_baseline.py`](latent_archive_sources/2_spec_7_spectral_encoder_baseline.py)
- **结果：** [`2_spec_7_co2_spectral_encoder_baseline.json`](latent_archive_sources/2_spec_7_co2_spectral_encoder_baseline.json)
- **实验：** 比较 PCA-CatBoost、PLS-Ridge、MLP、CNN 及与冻结 polymer 融合；inner-group early stop。
- **结论：** R²：PCA 0.091、PLS 0.137、MLP 0.044、CNN 0.026；MLP+polymer 0.036、CNN+polymer 0.046。小数据下训练新谱 encoder 未可靠改善。
- **图/关键 panel：** 完整多 panel 图；具体面板标签以原 PNG 为准。


![2_spec_7_spectral_encoder_baseline 原始结果图](latent_archive_sources/2_spec_7_co2_spectral_encoder_baseline.png)


**重点图解：** 本次重点发现对应 **光谱模型比较（原图字母未存档）**、**融合与early stopping（原图字母未存档）**。**光谱模型比较（原图字母未存档）** 通过在严格grouped CV下对比PCA、PLS、MLP与CNN，可以看出PLS-Ridge R²0.137高于MLP 0.044和CNN 0.026；**融合与early stopping（原图字母未存档）** 通过在内层group中早停并与冻结聚合物融合，可以看出新建神经谱encoder未取得可靠泛化增益。（本阶段历史记录没有保存原图 panel 字母，图组名称为内容定位，不对应未经核实的字母。）

[打开原始 PNG](latent_archive_sources/2_spec_7_co2_spectral_encoder_baseline.png)


**原始数值摘录（JSON 字段 `summary`；原字段含义，不同阶段不可直比）**

| Model/condition | R² | MAE | Skill |
|---|---:|---:|---:|
| B0_PCA_CATBOOST | 0.0908 | 0.9632 | — |
| B1_PLS_RIDGE | 0.1375 | 1.0121 | — |
| B2_FTIR_MORGAN | 0.1835 | 0.8460 | — |
| B3_FTIR_POLYMER | 0.1781 | 0.9125 | — |
| N0_MLP | 0.0437 | 1.0149 | — |
| N1_CNN | 0.0260 | 1.0008 | — |
| N2_MLP_POLYMER | 0.0358 | 1.0672 | — |
| N3_CNN_POLYMER | 0.0457 | 1.0240 | — |


> 原始协议：5-fold held-out-polymer outer CV per seed; inner train-only group validation for neural early stopping; no outer-test labels used in fitting/scaling/stopping; all preprocessing fitted on outer train only; frozen Stage1 embedding


#### 10 | `2_spec_8_cross_modal_alignment` — 结构到光谱映射

- **脚本：** [`2_spec_8_cross_modal_alignment.py`](latent_archive_sources/2_spec_8_cross_modal_alignment.py)
- **结果：** [`2_spec_8_co2_cross_modal_alignment.json`](latent_archive_sources/2_spec_8_co2_cross_modal_alignment.json)
- **实验：** 用 Ridge/PLS/MLP 从结构 teacher 到 FTIR PCA；inner cross-fit 生成下游训练特征；随机配对控制。
- **结论：** 映射多输出 variance-weighted R²：Ridge 0.423、PLS 0.394、MLP 0.412；Ridge 映射单独性质 R² 0.028，FTIR+Ridge mapped 0.089（FTIR 0.091），表明映射可行并不等于性质增益。
- **图/关键 panel：** 完整多 panel 图；具体面板标签以原 PNG 为准。


![2_spec_8_cross_modal_alignment 原始结果图](latent_archive_sources/2_spec_8_co2_cross_modal_alignment.png)


**重点图解：** 本次重点发现对应 **结构→FTIR预测映射（原图字母未存档）**、**映射对CO₂的预测效用（原图字母未存档）**。**结构→FTIR预测映射（原图字母未存档）** 通过采用Ridge、PLS、MLP并以内层cross-fit生成下游训练特征，可以看出Ridge多输出光谱映射R²0.423，映射本身可行；**映射对CO₂的预测效用（原图字母未存档）** 通过加入预测FTIR并与实测FTIR基线比较，可以看出映射alone R²0.028，不能把可恢复光谱等同于可预测性质。（本阶段历史记录没有保存原图 panel 字母，图组名称为内容定位，不对应未经核实的字母。）

[打开原始 PNG](latent_archive_sources/2_spec_8_co2_cross_modal_alignment.png)


**原始数值摘录（JSON 字段 `summary`；原字段含义，不同阶段不可直比）**

| Model/condition | R² | MAE | Skill |
|---|---:|---:|---:|
| B0_FTIR | 0.0908 | 0.9632 | — |
| B1_POLYMER | 0.1732 | 0.9207 | — |
| B2_FTIR_POLYMER | 0.1781 | 0.9125 | — |
| B3_FTIR_MORGAN | 0.1835 | 0.8460 | — |
| A0_RIDGE_ONLY | 0.0276 | 0.9738 | — |
| A1_PLS_ONLY | 0.0266 | 1.0148 | — |
| A2_MLP_ONLY | 0.0078 | 0.9891 | — |
| A3_FTIR_RIDGE | 0.0891 | 0.9540 | — |
| A4_FTIR_MLP | 0.1030 | 0.9462 | — |
| C0_FTIR_SHUFFLED | 0.0754 | 0.9658 | — |


> 原始协议：Outer 5-fold grouped by polymer; fold-local spectral/teacher PCA. Inner grouped cross-fitting generates train mapping features. Full outer-train mapper predicts held-out polymers. Downstream CatBoost sees no held-out targets or fitted test embedding teacher.


#### 11 | `2_spec_9_shared_residual_audit` — 谱空间 shared/residual 初试

- **脚本：** [`2_spec_9_shared_residual_audit.py`](latent_archive_sources/2_spec_9_shared_residual_audit.py)
- **结果：** [`2_spec_9_co2_shared_residual_audit.json`](latent_archive_sources/2_spec_9_co2_shared_residual_audit.json)
- **实验：** 结构–光谱训练组 centroid 协方差分解，shared axes 与 residual PCA；随机子空间、打乱 teacher、cross-fit 映射。
- **结论：** R²：shared 0.059、residual 0.090、shared+residual 0.100、再加 polymer 0.194；此方法未建立相对强结构融合基线的稳健增益。
- **图/关键 panel：** 完整多 panel 图；具体面板标签以原 PNG 为准。


![2_spec_9_shared_residual_audit 原始结果图](latent_archive_sources/2_spec_9_co2_shared_residual_audit.png)


**重点图解：** 本次重点发现对应 **shared/residual分解（原图字母未存档）**、**随机子空间与打乱teacher（原图字母未存档）**。**shared/residual分解（原图字母未存档）** 通过在结构/光谱训练centroid上提取shared axes与残余PCA，可以看出shared alone R²0.059，residual alone 0.090；**随机子空间与打乱teacher（原图字母未存档）** 通过比较联合及阴性对照，可以看出shared+residual 0.100，未证明优于强基线。（本阶段历史记录没有保存原图 panel 字母，图组名称为内容定位，不对应未经核实的字母。）

[打开原始 PNG](latent_archive_sources/2_spec_9_co2_shared_residual_audit.png)


**原始数值摘录（JSON 字段 `summary`；原字段含义，不同阶段不可直比）**

| Model/condition | R² | MAE | Skill |
|---|---:|---:|---:|
| B0_FTIR | 0.0908 | 0.9632 | — |
| B1_FTIR_MORGAN | 0.1835 | 0.8460 | — |
| B2_FTIR_POLYMER | 0.1781 | 0.9125 | — |
| S0_SHARED_ONLY | 0.0594 | 1.0146 | — |
| R0_RESIDUAL_ONLY | 0.0897 | 1.0011 | — |
| S1_SHARED_RESIDUAL | 0.0996 | 0.9790 | — |
| S2_SHARED_RESIDUAL_POLY | 0.1938 | 0.9055 | — |
| S3_SHARED_RESIDUAL_MORGAN | 0.1916 | 0.8435 | — |
| S4_SHARED_RESIDUAL_MAP | 0.0907 | 0.9682 | — |
| C0_RANDOM_SUBSPACE | 0.0875 | 0.9671 | — |
| C1_SHUFFLED_TEACHER | 0.0815 | 0.9757 | — |


> 原始协议：Outer 5-fold by polymer per seed; spectral PCA, teacher PCA, covariance-aligned shared axes and residual PCA train-only; group-centroid cross-covariance; shuffled-teacher and random-subspace controls; inner group-crossfit ridge mapping for downstream train features


#### 12 | `2_spec_10_spectral_pretraining_identifiability` — 光谱预训练可识别性

- **脚本：** [`2_spec_10_spectral_pretraining_identifiability.py`](latent_archive_sources/2_spec_10_spectral_pretraining_identifiability.py)
- **结果：** [`2_spec_10_co2_spectral_pretraining_identifiability.json`](latent_archive_sources/2_spec_10_co2_spectral_pretraining_identifiability.json)
- **实验：** 真实 teacher/Morgan/随机/打乱 teacher 映射；标注量扫描与学习曲线；训练内 paired spectra 可用于预训练，测试完全隔离。
- **结论：** R²：FTIR 0.086、FTIR+polymer 0.186、FTIR+real-map 0.095、shuffled-map 0.041、Morgan-map 0.147。真实映射优于打乱的迹象不足以支持其优于常规结构融合。
- **图/关键 panel：** 完整多 panel 图；具体面板标签以原 PNG 为准。


![2_spec_10_spectral_pretraining_identifiability 原始结果图](latent_archive_sources/2_spec_10_co2_spectral_pretraining_identifiability.png)


**重点图解：** 本次重点发现对应 **real/shuffled mapper（原图字母未存档）**、**label scarcity学习曲线（原图字母未存档）**。**real/shuffled mapper（原图字母未存档）** 通过冻结encoder并比较真实、打乱及Morgan teacher映射，可以看出真实映射有可学习信号但不稳定优于常规结构融合；**label scarcity学习曲线（原图字母未存档）** 通过仅训练侧使用paired spectra并改变标注数量，可以看出结构映射收益不能等同于可迁移的性质监督信息。（本阶段历史记录没有保存原图 panel 字母，图组名称为内容定位，不对应未经核实的字母。）

[打开原始 PNG](latent_archive_sources/2_spec_10_co2_spectral_pretraining_identifiability.png)


**原始数值摘录（JSON 字段 `full_label_summary`；原字段含义，不同阶段不可直比）**

| Model/condition | R² | MAE | Skill |
|---|---:|---:|---:|
| M0_FTIR | 0.0857 | 0.9729 | — |
| M1_FTIR_MORGAN | 0.1724 | 0.8492 | — |
| M2_FTIR_POLY | 0.1856 | 0.9035 | — |
| M3_FTIR_REAL_MAP | 0.0951 | 0.9578 | — |
| M4_FTIR_SHUFFLED_MAP | 0.0406 | 0.9739 | — |
| M5_FTIR_MORGAN_MAP | 0.1467 | 0.8611 | — |
| M6_MAP_ONLY | 0.0896 | 0.9781 | — |
| M7_FTIR_RANDOM_MAP | -0.0004 | 0.9867 | — |


> 原始协议：Outer grouped 5-fold; all spectral PCA/teacher PCA/scalers/structure-to-spectrum Ridge fitted only on outer-train. Inner group OOF projections for downstream train features. Label-scarcity subsets nested by polymer; unlabeled paired train spectra remain available for pretraining.


#### 13 | `2_spec_11_matmcl_inspired_spectral_alignment` — MatMCL 启发：contrastive alignment

- **脚本：** [`2_spec_11_matmcl_inspired_spectral_alignment.py`](latent_archive_sources/2_spec_11_matmcl_inspired_spectral_alignment.py)
- **结果：** [`2_spec_11_co2_matmcl_spectral_alignment.json`](latent_archive_sources/2_spec_11_co2_matmcl_spectral_alignment.json)
- **实验：** 冻结 Stage1，聚合物 centroid 为 identity；spectral encoder、adapter/fusion 和对比训练仅用外层训练数据；测试阶段该版本不使用实测 FTIR。
- **结论：** R²：Stage1 −0.312、Stage1+Morgan 0.119、adapter −0.199、fusion −0.197、shuffled −0.260。当前设置下对齐未带来可依赖的泛化收益；不能同实测 FTIR 推断版本直接比较。
- **图/关键 panel：** 完整多 panel 图；具体面板标签以原 PNG 为准。


![2_spec_11_matmcl_inspired_spectral_alignment 原始结果图](latent_archive_sources/2_spec_11_co2_matmcl_spectral_alignment.png)


**重点图解：** 本次重点发现对应 **contrastive identity任务（原图字母未存档）**、**下游无FTIR推断（原图字母未存档）**。**contrastive identity任务（原图字母未存档）** 通过使用同一聚合物谱为正样本，在外层训练数据中学习对齐，可以看出当前alignment和adapter未提高未知聚合物泛化；**下游无FTIR推断（原图字母未存档）** 通过对照Stage1、Stage1+Morgan和对齐输出，可以看出Stage1+Morgan R²0.119，高于adapter −0.199；推断信息可用性不同。（本阶段历史记录没有保存原图 panel 字母，图组名称为内容定位，不对应未经核实的字母。）

[打开原始 PNG](latent_archive_sources/2_spec_11_co2_matmcl_spectral_alignment.png)


**原始数值摘录（JSON 字段 `full_label_summary`；原字段含义，不同阶段不可直比）**

| Model/condition | R² | MAE | Skill |
|---|---:|---:|---:|
| M0_STAGE1 | -0.3122 | 1.3380 | — |
| M1_STAGE1_MORGAN | 0.1189 | 1.0567 | — |
| M2_ADAPTER | -0.1994 | 1.1878 | — |
| M3_DIRECT | -0.2227 | 1.2271 | — |
| M4_FUSION | -0.1975 | 1.3013 | — |
| M5_TRIPLE | -0.2577 | 1.2920 | — |
| M6_SHUFFLED | -0.2597 | 1.3296 | — |


> 原始协议：Strict outer polymer-group 5-fold CV; Stage1 embeddings frozen; every fold's spectral PCA, spectral contrastive encoder, fusion encoder and normalization fit only outer TRAIN polymers. No test FTIR in training or prediction. One polymer centroid = one contrastive identity. CO2 labels only in downstream regressor.


#### 14 | `2_spec_11_matmcl_inspired_fusion_encoder` — MatMCL 启发：三 encoder 融合

- **脚本：** [`2_spec_11_matmcl_inspired_fusion_encoder.py`](latent_archive_sources/2_spec_11_matmcl_inspired_fusion_encoder.py)
- **结果：** [`2_spec_11_co2_matmcl_fusion_encoder.json`](latent_archive_sources/2_spec_11_co2_matmcl_fusion_encoder.json)
- **实验：** 多条同一聚合物 FTIR 作为 multi-positive InfoNCE；polymer encoder、spectral encoder、fusion encoder，冻结输出给 CatBoost；shuffled negative control。
- **结论：** R²：FTIR 0.083、Stage1 0.115、CL fusion 0.127、CL fusion+Morgan 0.175、FTIR+Morgan 0.173、shuffled 0.110。没有确定的 fusion 增益。
- **图/关键 panel：** 完整多 panel 图；具体面板标签以原 PNG 为准。


![2_spec_11_matmcl_inspired_fusion_encoder 原始结果图](latent_archive_sources/2_spec_11_co2_matmcl_fusion_encoder.png)


**重点图解：** 本次重点发现对应 **multi-positive contrastive对照（原图字母未存档）**、**Morgan及shuffle对照（原图字母未存档）**。**multi-positive contrastive对照（原图字母未存档）** 通过使用同聚合物多FTIR进行InfoNCE训练，融合后交给CatBoost，可以看出CL fusion R²0.127，未取得确定优势；**Morgan及shuffle对照（原图字母未存档）** 通过比较CL fusion+Morgan、FTIR+Morgan及shuffle，可以看出两者约0.175/0.173；不能称对比训练显著提升。（本阶段历史记录没有保存原图 panel 字母，图组名称为内容定位，不对应未经核实的字母。）

[打开原始 PNG](latent_archive_sources/2_spec_11_co2_matmcl_fusion_encoder.png)


**原始数值摘录（JSON 字段 `full_summary`；原字段含义，不同阶段不可直比）**

| Model/condition | R² | MAE | Skill |
|---|---:|---:|---:|
| M0_FTIR | 0.0827 | 0.9736 | — |
| M1_MORGAN | 0.0906 | 0.9442 | — |
| M2_STAGE1 | 0.1147 | 0.9685 | — |
| M3_FTIR_MORGAN | 0.1732 | 0.8503 | — |
| M4_FTIR_STAGE1 | 0.1333 | 0.9256 | — |
| M5_CL_POLY | 0.1062 | 0.9367 | — |
| M6_CL_SPEC | 0.0663 | 1.0078 | — |
| M7_CL_FUSION | 0.1268 | 0.9534 | — |
| M8_CL_FUSION_MORGAN | 0.1748 | 0.8682 | — |
| M9_SHUFFLED_FUSION | 0.1104 | 0.9525 | — |


> 原始协议：5-fold group-CV by polymer; train-fold-only PCA/scalers; group-balanced multi-positive InfoNCE uses multiple measured FTIR per polymer; fused latent shared by three heads. CatBoost on frozen learned representations; repeated CV predictions only outer-test.


#### 15 | `2_spec_12_hierarchical_baseline_benchmark` — 分层基线公平比较

- **脚本：** [`2_spec_12_hierarchical_baseline_benchmark.py`](latent_archive_sources/2_spec_12_hierarchical_baseline_benchmark.py)
- **结果：** [`2_spec_12_co2_hierarchical_baseline_benchmark.json`](latent_archive_sources/2_spec_12_co2_hierarchical_baseline_benchmark.json)
- **实验：** 从 Morgan、Stage1、FTIR 到两两及三者联合，再比较 contrastive fusion 与 shuffled；同总体、同 folds。
- **结论：** R²：Stage1 0.237、Stage1+Morgan 0.250、FTIR 0.080、FTIR+Stage1 0.243、FTIR+ALL 0.249、CL fusion 0.118。传统结构组合仍具竞争力。
- **图/关键 panel：** 完整多 panel 图；具体面板标签以原 PNG 为准。


![2_spec_12_hierarchical_baseline_benchmark 原始结果图](latent_archive_sources/2_spec_12_co2_hierarchical_baseline_benchmark.png)


**重点图解：** 本次重点发现对应 **分层基线比较（原图字母未存档）**、**contrastive/shuffled控制（原图字母未存档）**。**分层基线比较（原图字母未存档）** 通过在同一样本与folds下比较单视图、双视图与三视图，可以看出Stage1 0.237、Stage1+Morgan 0.250、FTIR+ALL 0.249；**contrastive/shuffled控制（原图字母未存档）** 通过与较复杂融合encoder进行公平比较，可以看出CL fusion仅约0.118，传统结构组合更有竞争力。（本阶段历史记录没有保存原图 panel 字母，图组名称为内容定位，不对应未经核实的字母。）

[打开原始 PNG](latent_archive_sources/2_spec_12_co2_hierarchical_baseline_benchmark.png)


**原始数值摘录（JSON 字段 `full_summary`；原字段含义，不同阶段不可直比）**

| Model/condition | R² | MAE | Skill |
|---|---:|---:|---:|
| M0_MORGAN | 0.0550 | 0.9211 | — |
| M10_CL_SHUFFLED | 0.0208 | 1.0061 | — |
| M1_STAGE1 | 0.2372 | 0.8893 | — |
| M2_STAGE1_MORGAN | 0.2495 | 0.8643 | — |
| M3_FTIR | 0.0805 | 0.9798 | — |
| M4_FTIR_MORGAN | 0.1565 | 0.8711 | — |
| M5_FTIR_STAGE1 | 0.2432 | 0.8749 | — |
| M6_FTIR_ALL | 0.2487 | 0.8556 | — |
| M7_CL_POLY | 0.0271 | 0.9776 | — |
| M8_CL_FUSION | 0.1175 | 0.9554 | — |
| M9_CL_FUSION_MORGAN | 0.1661 | 0.8734 | — |


> 原始协议：Fixed seeds and polymer-group 5fold outer CV, fold-local PCA/pretraining, pretrained Stage1 Transformer frozen; CatBoost fixed hyperparameters for ALL feature sets, no outer-test labels in fitting.


#### 16 | `2_spec_13_split_protocol_comparison` — 随机划分 vs 严格分组

- **脚本：** [`2_spec_13_split_protocol_comparison.py`](latent_archive_sources/2_spec_13_split_protocol_comparison.py)
- **结果：** [`2_spec_13_co2_split_protocol_comparison.json`](latent_archive_sources/2_spec_13_co2_split_protocol_comparison.json)
- **实验：** 同一总体和模型比较 random vs strict；OneHot-FTIR、FTIR-Transformer、fusion、FTIR-Morgan，审计重叠和对比训练。
- **结论：** 随机 R²：0.923/0.978/0.940/0.967；严格 R²：0.105/0.243/0.118/0.156（按上述顺序）。区别来自任务定义与身份重叠风险；不能以随机高分证明新聚合物泛化。
- **图/关键 panel：** 完整多 panel 图；具体面板标签以原 PNG 为准。


![2_spec_13_split_protocol_comparison 原始结果图](latent_archive_sources/2_spec_13_co2_split_protocol_comparison.png)


**重点图解：** 本次重点发现对应 **random vs strict对照（原图字母未存档）**、**重叠审计（原图字母未存档）**。**random vs strict对照（原图字母未存档）** 通过相同模型分别执行随机行划分和按polymer identity分组，可以看出随机R²约0.923–0.978，严格只有0.105–0.243；**重叠审计（原图字母未存档）** 通过检查训练测试是否含同一polymer identity，可以看出随机高分不能解释为对新聚合物的外推能力。（本阶段历史记录没有保存原图 panel 字母，图组名称为内容定位，不对应未经核实的字母。）

[打开原始 PNG](latent_archive_sources/2_spec_13_co2_split_protocol_comparison.png)


**原始数值摘录（JSON 字段 `full_summary`；原字段含义，不同阶段不可直比）**

| Model/condition | R² | MAE | Skill |
|---|---:|---:|---:|
| M0_ONEHOT_FTIR/random | 0.9230 | 0.3026 | — |
| M1_FTIR_TRANSFORMER/random | 0.9783 | 0.0989 | — |
| M2_FUSION/random | 0.9405 | 0.2167 | — |
| M3_FTIR_MORGAN/random | 0.9667 | 0.1834 | — |
| M0_ONEHOT_FTIR/strict | 0.1054 | 0.9607 | — |
| M1_FTIR_TRANSFORMER/strict | 0.2432 | 0.8749 | — |
| M2_FUSION/strict | 0.1175 | 0.9554 | — |
| M3_FTIR_MORGAN/strict | 0.1565 | 0.8711 | — |



#### 17 | `2_spec_14_low_co2_failure_audit` — 低渗透率失效归因

- **脚本：** [`2_spec_14_low_co2_failure_audit.py`](latent_archive_sources/2_spec_14_low_co2_failure_audit.py)
- **结果：** [`2_spec_14_co2_low_permeability_audit.json`](latent_archive_sources/2_spec_14_co2_low_permeability_audit.json)
- **实验：** 63 低值组/65 高值组；自然与均衡抽样、原始 vs log10 回归、学习曲线和分组线性探测。
- **结论：** balanced low MAE 1.080 vs natural 1.060，未改善；log10 fit 的 log10 MAE 0.858 vs raw fit 1.627。低值异常与尺度/覆盖有关，不能简单归因为样本类别不平衡。
- **图/关键 panel：** 完整多 panel 图；具体面板标签以原 PNG 为准。


![2_spec_14_low_co2_failure_audit 原始结果图](latent_archive_sources/2_spec_14_co2_low_permeability_audit.png)


**重点图解：** 本次重点发现对应 **低渗透率误差对照（原图字母未存档）**、**raw/log训练目标（原图字母未存档）**。**低渗透率误差对照（原图字母未存档）** 通过比较自然分布与低值均衡抽样，可以看出低值MAE 1.060→1.080，没有改善；**raw/log训练目标（原图字母未存档）** 通过比较log10空间与原始物理量空间拟合，可以看出log10 MAE0.858 vs raw拟合1.627，尺度影响明显。（本阶段历史记录没有保存原图 panel 字母，图组名称为内容定位，不对应未经核实的字母。）

[打开原始 PNG](latent_archive_sources/2_spec_14_co2_low_permeability_audit.png)




#### 18 | `2_spec_15_extreme_low_co2_ablation` — 极低 CO2 样本消融

- **脚本：** [`2_spec_15_extreme_low_co2_ablation.py`](latent_archive_sources/2_spec_15_extreme_low_co2_ablation.py)
- **结果：** [`2_spec_15_co2_extreme_low_ablation.json`](latent_archive_sources/2_spec_15_co2_extreme_low_ablation.json)
- **实验：** 将 Item193（*CC(O)*，2e−6 Barrer，38 条谱）作为整组删除，再运行相同分组与随机协议。
- **结论：** 128→127 Item，833→795 spectra；strict FTIR+Transformer 0.263、fusion 0.184、Morgan 0.221、OneHot 0.062。极端值能影响分数，但不是全部失败原因；不应因为预测困难默认删除。
- **图/关键 panel：** 完整多 panel 图；具体面板标签以原 PNG 为准。


![2_spec_15_extreme_low_co2_ablation 原始结果图](latent_archive_sources/2_spec_15_co2_extreme_low_ablation.png)


**重点图解：** 本次重点发现对应 **整组极端样本消融（原图字母未存档）**、**严格分组模型对照（原图字母未存档）**。**整组极端样本消融（原图字母未存档）** 通过完整删除Item193的38条谱及其标签，重新拟合所有步骤，可以看出cohort从128 Item/833 spectra变为127/795；**严格分组模型对照（原图字母未存档）** 通过重跑FTIR+Transformer、fusion和Morgan，可以看出极值可影响指标，但不应据此默认排除真实低值材料。（本阶段历史记录没有保存原图 panel 字母，图组名称为内容定位，不对应未经核实的字母。）

[打开原始 PNG](latent_archive_sources/2_spec_15_co2_extreme_low_ablation.png)


**原始数值摘录（JSON 字段 `full_summary`；原字段含义，不同阶段不可直比）**

| Model/condition | R² | MAE | Skill |
|---|---:|---:|---:|
| M0_ONEHOT_FTIR/random | 0.8117 | 0.2892 | — |
| M1_FTIR_TRANSFORMER/random | 0.9412 | 0.1019 | — |
| M2_FUSION/random | 0.8782 | 0.1926 | — |
| M3_FTIR_MORGAN/random | 0.9114 | 0.1820 | — |
| M0_ONEHOT_FTIR/strict | 0.0620 | 0.7272 | — |
| M1_FTIR_TRANSFORMER/strict | 0.2627 | 0.6640 | — |
| M2_FUSION/strict | 0.1842 | 0.6974 | — |
| M3_FTIR_MORGAN/strict | 0.2213 | 0.6482 | — |



#### 19 | `2_spec_16_cross_modal_alignment_evidence` — 跨模态对齐证据审计

- **脚本：** [`2_spec_16_cross_modal_alignment_evidence.py`](latent_archive_sources/2_spec_16_cross_modal_alignment_evidence.py)
- **结果：** [`2_spec_16_co2_alignment_evidence.json`](latent_archive_sources/2_spec_16_co2_alignment_evidence.json)
- **实验：** held-out retrieval、cosine gap、effective rank、shuffled control、性质预测；分别检验身份一致性、非坍缩及任务对齐。
- **结论：** 原始 JSON verdict：identity_alignment supported；property_alignment_gain not_established；physical_alignment not_assessable_without_independent_physical_labels。训练 loss 或同维度不能证明有科学意义的对齐。
- **图/关键 panel：** 完整多 panel 图；具体面板标签以原 PNG 为准。


![2_spec_16_cross_modal_alignment_evidence 原始结果图](latent_archive_sources/2_spec_16_co2_alignment_evidence.png)


**重点图解：** 本次重点发现对应 **身份对齐证据（原图字母未存档）**、**性质和物理对齐证据（原图字母未存档）**。**身份对齐证据（原图字母未存档）** 通过held-out跨模态retrieval、cosine gap与shuffle比较，可以看出identity alignment受到支持；**性质和物理对齐证据（原图字母未存档）** 通过分别审计noncollapse、property gains及独立物理标签，可以看出property gain未建立，缺少独立物理状态标签无法判定physical alignment。（本阶段历史记录没有保存原图 panel 字母，图组名称为内容定位，不对应未经核实的字母。）

[打开原始 PNG](latent_archive_sources/2_spec_16_co2_alignment_evidence.png)


**原始数值摘录（JSON 字段 `full_property_summary`；原字段含义，不同阶段不可直比）**

| Model/condition | R² | MAE | Skill |
|---|---:|---:|---:|
| P | 0.0885 | 0.9744 | — |
| S | 0.0805 | 0.9798 | — |
| C | 0.1228 | 0.9371 | — |
| F | 0.1248 | 0.9523 | — |
| X | -0.0137 | 1.0250 | — |


<details>
<summary>原始协议（JSON，展开查看）</summary>

```json
{
  "split": "Strict unseen-polymer 5-fold CV",
  "fit_on_train_only": [
    "FTIR PCA",
    "Transformer PCA",
    "scalers",
    "contrastive encoders",
    "CatBoost"
  ],
  "external_stage1_checkpoint": "D:\\TJU\\Automatic experiment\\meso_encoder\\polybench2026\\weight\\1r_a_polymer_encoder.pt",
  "identity_eval": "Among held-out polymer FTIR means; one query per polymer",
  "shuffled_control": "Contrastive training with permuted polymer-to-FTIR pairing; downstream original test inputs",
  "target_feature_exploration": "Descriptive full-data polymer-level Spearman; not used for training",
  "physical_limit": "No free-volume, crystallinity, morphology labels in this dataset; no independent physical alignment conclusion"
}
```

</details>


#### 20 | `2_spec_17_shared_trend` — 六气体共享性质趋势

- **脚本：** [`2_spec_17_shared_trend.py`](latent_archive_sources/2_spec_17_shared_trend.py)
- **结果：** [`2_spec_17_shared_trend.json`](latent_archive_sources/2_spec_17_shared_trend.json)
- **实验：** 按聚合物对 FTIR、Morgan、Stage1 等特征汇总；训练折内对六气体 log10 标签 PCA，比较直接回归、共同 factor 与 gas residual 重建；无测试标签泄漏。
- **结论：** 全数据描述性 PC1 EVR 0.9526，六气体 loading 约 0.399–0.416。共同趋势很强，但不代表剩余物理机制已确定；直接/分解预测结果均保存在 evaluation_summary。为 7a 系列提供任务分解动机。
- **图/关键 panel：** 完整多 panel 图；具体面板标签以原 PNG 为准。


![2_spec_17_shared_trend 原始结果图](latent_archive_sources/2_spec_17_shared_trend.png)


**重点图解：** 本次重点发现对应 **六气体共同PC（原图字母未存档）**、**共同factor及残差预测（原图字母未存档）**。**六气体共同PC（原图字母未存档）** 通过对训练内六气体log10标签做PCA，可以看出描述性全体PC1解释方差约95.26%；**共同factor及残差预测（原图字母未存档）** 通过比较直接六任务与common/residual重构，可以看出共同趋势强，但不能据此定义剩余部分的具体物理机制。（本阶段历史记录没有保存原图 panel 字母，图组名称为内容定位，不对应未经核实的字母。）

[打开原始 PNG](latent_archive_sources/2_spec_17_shared_trend.png)



> 原始协议：Outer shuffled KFold of unique polymer Item IDs (equivalent to polymer-level GroupKFold); all features first averaged within polymer; all PCA and scalers train-fold-only; six gas PCA fit train labels only; no test-target PCA leakage; independent same-split regressors; all errors in log10 Barrer.


### 辅助分支：1112 光谱数据与谱峰


#### 21 | `1112_spec_dataset_audit_v2` — 额外分支：数据集与谱信息审计

- **脚本：** [`1112_spec_dataset_audit_v2.py`](latent_archive_sources/1112_spec_dataset_audit_v2.py)
- **结果：** [`1112_spec_dataset_branch.json`](latent_archive_sources/1112_spec_dataset_branch.json)
- **实验：** 统计 204 名义聚合物、860 graph rows，审计物性、谱相似性、CatBoost/Transformer 及特征相关；另有初版脚本。
- **结论：** 6 条谱无法匹配 Item（85、187），854 条谱与性质表匹配；同一名义聚合物不必对应同一实物。
- **图/关键 panel：** 完整多 panel 图；具体面板标签以原 PNG 为准。


![1112_spec_dataset_audit_v2 原始结果图](latent_archive_sources/1112_spec_dataset_branch.png)


**重点图解：** 本次重点发现对应 **数据ID映射（原图字母未存档）**、**组内谱变异审计（原图字母未存档）**。**数据ID映射（原图字母未存档）** 通过对204个名义Item及860条谱映射进行检查，可以看出854条可与性质表匹配，6条谱无法匹配；**组内谱变异审计（原图字母未存档）** 通过检查同名Item的谱相似性和特征相关，可以看出同一名义材料不意味着实验谱和气体渗透率来自同一实物样品。（本阶段历史记录没有保存原图 panel 字母，图组名称为内容定位，不对应未经核实的字母。）

[打开原始 PNG](latent_archive_sources/1112_spec_dataset_branch.png)



<details>
<summary>原始协议（JSON，展开查看）</summary>

```json
{
  "outer_split": "GroupKFold by Dataset Item",
  "metrics_unit": "unique polymer; mean prediction over spectra per polymer",
  "gas_targets": "log10(Barrer), all gas MAE/RMSE reported in log10 units",
  "thermal_targets": "Kelvin",
  "representation_fit": "training polymers only per outer fold",
  "CNN_AE": "training-polymer unlabeled FTIR only",
  "transformer": "FTIR-only from scratch; jointly predicts all eight targets with masked loss",
  "feature_correlations": "pooled out-of-fold representations versus target, exploratory; latent axes sign/basis may vary by fold"
}
```

</details>


#### 22 | `1112_spec_peak_pos_trend` — 额外分支：谱峰保真及性质趋势

- **脚本：** [`1112_spec_peak_pos_trend.py`](latent_archive_sources/1112_spec_peak_pos_trend.py)
- **结果：** [`1112_spec_peak_pos_trend.json`](latent_archive_sources/1112_spec_peak_pos_trend.json)
- **实验：** 读原始 860 条谱，检测 native peaks、比较 fine/old grid 的位置与峰召回、相关六气体及 Tg/Tm。
- **结论：** 11227 个被检测 native peaks；weighted recall fine 0.9636、old 0.9545；native spacing median 5.01 cm⁻¹。峰检测为算法定义，不能直接等同于真实官能团峰。
- **图/关键 panel：** 完整多 panel 图；具体面板标签以原 PNG 为准。


![1112_spec_peak_pos_trend 原始结果图](latent_archive_sources/1112_spec_peak_pos_trend.png)


**重点图解：** 本次重点发现对应 **波数重采样保真（原图字母未存档）**、**峰位与属性关联（原图字母未存档）**。**波数重采样保真（原图字母未存档）** 通过对比native peaks在fine与old grid中的召回，可以看出weighted recall 0.9636 vs 0.9545；**峰位与属性关联（原图字母未存档）** 通过读取860条谱并检测11227个算法定义的峰，可以看出检测峰不能等同于具有实验认证的真实官能团吸收峰。（本阶段历史记录没有保存原图 panel 字母，图组名称为内容定位，不对应未经核实的字母。）

[打开原始 PNG](latent_archive_sources/1112_spec_peak_pos_trend.png)




### 4_latent：信息审计、语义归因与描述符构建


#### 23 | `4_latent_1_information_audit` — 信息容量与组内差异审计

- **脚本：** [`4_latent_1_information_audit.py`](latent_archive_sources/4_latent_1_information_audit.py)
- **结果：** [`4_latent_1_co2_information_audit.json`](latent_archive_sources/4_latent_1_co2_information_audit.json)
- **实验：** 固定表示，对比有效秩、within/between-item variance、结构到 FTIR 的 crossfit 映射、谱残余和性质预测。
- **结论：** 结构同 Item 固定而 FTIR 有多条测量；centroid effective rank 约 S 7、F 18；R² S 0.085、F 0.306、joint 0.209、spectral residual −0.141。对齐不可忽略粒度差异。
- **图/关键 panel：** 完整多 panel 图；具体面板标签以原 PNG 为准。


![4_latent_1_information_audit 原始结果图](4_latent_1_outputs/4_latent_1_co2_information_audit.png)


**重点图解：** 本次重点发现对应 **有效秩/组内波动（原图字母未存档）**、**结构↔光谱预测（原图字母未存档）**。**有效秩/组内波动（原图字母未存档）** 通过按聚合物组估计structure与FTIR centroid有效秩及重复谱变化，可以看出S有效秩约7而F约18，模态粒度不同；**结构↔光谱预测（原图字母未存档）** 通过cross-fit结构→FTIR并预测性质，可以看出S R²0.085、F0.306、joint0.209，直接融合并不必然优于单视图。（本阶段历史记录没有保存原图 panel 字母，图组名称为内容定位，不对应未经核实的字母。）

[打开原始 PNG](latent_archive_sources/4_latent_1_co2_information_audit.png)


**原始数值摘录（JSON 字段 `summary`；原字段含义，不同阶段不可直比）**

| Model/condition | R² | MAE | Skill |
|---|---:|---:|---:|
| structure | 0.0848 | 0.8232 | — |
| ftir | 0.3057 | 0.6968 | — |
| joint | 0.2086 | 0.7201 | — |
| predicted_ftir | 0.1562 | 0.7988 | — |
| spectral_residual | -0.1414 | 0.8815 | — |
| residual_corrected | 0.1273 | 0.7574 | — |


> 原始协议：Equal-weight Item-level prediction from all FTIR replicates per Item. Repeated randomized group folds. All prediction-side resampling grids, PCA, scaling and fits use outer training only; inner group cross-fitting constructs training mapping and property residuals. Descriptive plots separately fit full data and never enter CV. Fixed hyperparameters; no model tuning.


#### 24 | `4_latent_2_alignment_strength_sweep` — 对齐强度扫描

- **脚本：** [`4_latent_2_alignment_strength_sweep.py`](latent_archive_sources/4_latent_2_alignment_strength_sweep.py)
- **结果：** [`4_latent_2_co2_alignment_strength_sweep.json`](latent_archive_sources/4_latent_2_co2_alignment_strength_sweep.json)
- **实验：** 固定结构 anchor，扫描 λ 0–10；sample/centroid alignment、排除冲突样本对照、组内方差/重建/有效秩/性质。
- **结论：** 强 sample alignment effective rank 约 7.08→4.05；排除冲突后仍有压缩趋势；不能将有效秩下降直接等同于性质信息丢失。
- **图/关键 panel：** Panel b：effective information dimension。


![4_latent_2_alignment_strength_sweep 原始结果图](4_latent_2_outputs/4_latent_2_co2_alignment_strength_sweep.png)


**重点图解：** 本次重点发现对应 **Panel b**、**性质/保真对照（字母未核验）**。**Panel b** 通过扫描对齐强度并监测effective information dimension，可以看出强对齐令effective rank约7.08→4.05，存在几何压缩；**性质/保真对照（字母未核验）** 通过同步比较多种对齐权重下的下游/谱表示，可以看出秩下降不能单独证明性质信息流失。（本阶段历史记录没有保存原图 panel 字母，图组名称为内容定位，不对应未经核实的字母。）

[打开原始 PNG](latent_archive_sources/4_latent_2_co2_alignment_strength_sweep.png)




#### 25 | `4_latent_2b_structure_annotation_audit` — 结构注释与碰撞审计

- **脚本：** [`4_latent_2b_structure_annotation_audit.py`](latent_archive_sources/4_latent_2b_structure_annotation_audit.py)
- **结果：** [`4_latent_2b_co2_structure_annotation_audit.json`](latent_archive_sources/4_latent_2b_co2_structure_annotation_audit.json)
- **实验：** 解析结构字符串、周期重复单元、literal/token/周期碰撞、名称推导候选和人工审核标志。
- **结论：** 129 Item/854 spectra，原始 RDKit-valid 125 Item/813 spectra，候选后 129/854；11 个 proposed changes，0 个已人工批准。59 个名称未解决；候选结构不等同于实验样品身份。
- **图/关键 panel：** 完整多 panel 图；具体面板标签以原 PNG 为准。


![4_latent_2b_structure_annotation_audit 原始结果图](4_latent_2b_outputs/4_latent_2b_co2_structure_annotation_audit.png)


**重点图解：** 本次重点发现对应 **结构有效性图组（字母未核验）**、**名称歧义图组（字母未核验）**。**结构有效性图组（字母未核验）** 通过用RDKit检查原始与候选SMILES合法性，可以看出原始125有效Item，候选覆盖129；拟改11项无人工作证实；**名称歧义图组（字母未核验）** 通过审计结构别名和谱映射冲突，可以看出59个名称未解决，不能将候选结构直接视为ground truth。（本阶段历史记录没有保存原图 panel 字母，图组名称为内容定位，不对应未经核实的字母。）

[打开原始 PNG](latent_archive_sources/4_latent_2b_co2_structure_annotation_audit.png)




#### 26 | `4_latent_2b_1_extended_annotation_recovery` — 扩展结构恢复与可信度分级

- **脚本：** [`4_latent_2b_1_extended_annotation_recovery.py`](latent_archive_sources/4_latent_2b_1_extended_annotation_recovery.py)
- **结果：** [`4_latent_2b_1_co2_extended_annotation_recovery.json`](latent_archive_sources/4_latent_2b_1_co2_extended_annotation_recovery.json)
- **实验：** 扩展名称解析、候选 PSMILES、A/B/C/D 分级、碰撞及 union groups；形成后续 D4 cohort。
- **结论：** A106、B12、C9、D2；14 个 selected changes、10 个 review_required；结构对齐可用 127 Item/829 spectra；可信 A+B 共 118 Item/784 spectra。
- **图/关键 panel：** 完整多 panel 图；具体面板标签以原 PNG 为准。


![4_latent_2b_1_extended_annotation_recovery 原始结果图](4_latent_2b_1_outputs/4_latent_2b_1_co2_extended_annotation_recovery.png)


**重点图解：** 本次重点发现对应 **候选等级图组（字母未核验）**、**可用谱覆盖图组（字母未核验）**。**候选等级图组（字母未核验）** 通过按证据强度划分A/B/C/D结构恢复等级，可以看出A106/B12/C9/D2；可信A+B 118 Item；**可用谱覆盖图组（字母未核验）** 通过统计不同恢复等级下可匹配的谱与结构，可以看出结构可用127 Item/829 spectra，可信A+B为784条谱。（本阶段历史记录没有保存原图 panel 字母，图组名称为内容定位，不对应未经核实的字母。）

[打开原始 PNG](latent_archive_sources/4_latent_2b_1_co2_extended_annotation_recovery.png)




#### 27 | `4_latent_2c_corrected_structure_ablation` — 结构修复与对齐失败因果混杂控制

- **脚本：** [`4_latent_2c_corrected_structure_ablation.py`](latent_archive_sources/4_latent_2c_corrected_structure_ablation.py)
- **结果：** [`4_latent_2c_co2_corrected_structure_ablation.json`](latent_archive_sources/4_latent_2c_co2_corrected_structure_ablation.json)
- **实验：** D0 original，D1 删除 10 指定 Item，D2 B replacement，D3 加 polyethylene recovery，D4 mask D，D5 mask C+D；同 common118/128、随机删除及负对照。
- **结论：** 修复、mask 和对齐强度组合未消除融合负增益；后续采用 D4 作为主要结构可用总体。不能把名称候选当人工证实的 ground truth。
- **图/关键 panel：** 完整多 panel 图；具体面板标签以原 PNG 为准。


![4_latent_2c_corrected_structure_ablation 原始结果图](4_latent_2c_outputs/4_latent_2c_co2_corrected_structure_ablation.png)


**重点图解：** 本次重点发现对应 **结构修复消融图组（字母未核验）**、**数据可信度控制图组（字母未核验）**。**结构修复消融图组（字母未核验）** 通过交叉比较修复、mask和对齐强度，可以看出融合负增益未被结构修复完全消除；**数据可信度控制图组（字母未核验）** 通过对人工未确认的注释进行分级控制，可以看出选择D4为结构可用总体但不能将其解释为实验认证结构。（本阶段历史记录没有保存原图 panel 字母，图组名称为内容定位，不对应未经核实的字母。）

[打开原始 PNG](latent_archive_sources/4_latent_2c_co2_corrected_structure_ablation.png)



<details>
<summary>原始协议（JSON，展开查看）</summary>

```json
{
  "D0": "legacy original incl invalid but tokenizable strings",
  "D1": "same original minus 10 prespecified Items",
  "D2": "same 128 as D0, B replacements only; D original retained",
  "D3": "D2 plus polyethylene recovery",
  "D4": "D3 population, D excluded from structural PCA, structure regression, joint training and alignment; FTIR fallback at test",
  "D5": "D4 plus C masked",
  "geometry": "all geometry evaluated only on identical A+B subset of common118; fold-averaged then seed-averaged",
  "random_control": "baseline probes only; fold-local random training removal matched to D1 removed count; common118 test",
  "limits": [
    "Name-derived repair candidates are not verified experimental identities. D3 retains untrusted original structure specifically as mask comparator.",
    "Grouping is union of known periodic/literal/token/exact embedding collisions; unresolved graph equivalences remain possible.",
    "Repeated CV seeds are dependent. Selection of lambda by OOF scores requires independent confirmation.",
    "All spectra in held-out Item used as centroid; property labels are Item-level.",
    "No residual correction probe in this stage: focus on controlled structure repair and mask/fallback.",
    "No canonical re-serialization control; raw strings retained except actual B replacements. Thus representation changes combine topology and string format.",
    "Optional full PCA-dimension projection is not an unrestricted nonlinear encoder.",
    "Only mapped spectra read/validated for numeric content; no independent sample identity verification."
  ]
}
```

</details>


#### 28 | `4_latent_3_shared_private_decomposition` — 选择性 shared/private 对齐

- **脚本：** [`4_latent_3_shared_private_decomposition.py`](latent_archive_sources/4_latent_3_shared_private_decomposition.py)
- **结果：** [`4_latent_3_co2_shared_private_decomposition.json`](latent_archive_sources/4_latent_3_co2_shared_private_decomposition.json)
- **实验：** 训练组 centroid cross-cov SVD，前 k shared axes 进行线性 AE 对齐，完整 orthogonal complement 保持不动；对比全空间和同 SVD 基全对齐。
- **结论：** λ=10 centroid 选择性保留组内方差 96.2%，全 PCA24 32.8%，同 SVD full 39.8%；保留方差未稳定转化为性质预测增益。
- **图/关键 panel：** Panel e：within-Item variance retention。


![4_latent_3_shared_private_decomposition 原始结果图](4_latent_3_outputs/4_latent_3_co2_shared_private_decomposition.png)


**重点图解：** 本次重点发现对应 **Panel e**、**性质对照图组（字母未核验）**。**Panel e** 通过比较选择性centroid对齐与full PCA的within-Item方差保留，可以看出λ=10时选择性约96.2%，PCA24约32.8%；**性质对照图组（字母未核验）** 通过在相同划分下检验保留方差的预测效用，可以看出保留组内谱变化未稳定带来CO₂预测增益。（本阶段历史记录没有保存原图 panel 字母，图组名称为内容定位，不对应未经核实的字母。）

[打开原始 PNG](latent_archive_sources/4_latent_3_co2_shared_private_decomposition.png)



<details>
<summary>原始协议（JSON，展开查看）</summary>

```json
{
  "decomposition": "Training paired centroid cross covariance SVD, complete orthogonal basis; no whitening. Shared k highest covariance directions; private orthogonal complement retained exactly. Full spectral 24 and structure 32 PCA dimensions retained for selective method.",
  "alignment": "Train square tied linear AE on shared spectral coordinates only; private untouched. Full PCA alignment historical control plus rotated full alignment in the identical SVD basis (directions outside shared block are aligned only for this control). Equal Item weights. Lambda scale differs across subspace sizes; compare matched lambda and achieved reconstruction/rank.",
  "probes": "Ridge standardization per coordinate; orthogonal rotation may change regularization. Isotropic ridge control uses scalar-scaled blocks and proves rotation-only invariance. RBF fixed alpha and gamma=1/d. Interaction adds k paired products of train-standardized shared coordinates; not proof of information-theoretic synergy.",
  "reliability": "D3 B-only correction + PE, retains original D strings; D4 masks D, D5 masks C+D; all spectra used for FTIR, masked test falls back to corresponding FTIR-only predictor.",
  "primary": "Prespecified k/lambda/mode; sweeps exploratory; no best-condition selection reported as independent test.",
  "limits": [
    "Shared/private are operational covariance subspaces, not identifiable redundant/unique information.",
    "No sample-level property labels; cannot test within-Item target relevance.",
    "No independent confirmation of name-derived PSMILES.",
    "Repeated CV seeds are dependent; SD is descriptive, not independent confidence interval.",
    "Nonlinear interactions may improve generalization without proving synergy.",
    "Fixed regularization and covariance direction selection are model-dependent."
  ]
}
```

</details>


#### 29 | `4_latent_3b_kernel_geometry_audit` — 核几何和正交旋转控制

- **脚本：** [`4_latent_3b_kernel_geometry_audit.py`](latent_archive_sources/4_latent_3b_kernel_geometry_audit.py)
- **结果：** [`4_latent_3b_co2_kernel_geometry_audit.json`](latent_archive_sources/4_latent_3b_co2_kernel_geometry_audit.json)
- **实验：** 对比 isotropic / coordinate scaling、真实/打乱配对旋转、concat/sum/product/MKL；每内外训练折重拟合 PCA 和核尺度。
- **结论：** isotropic 旋转预测最大误差 1.61e−13，验证旋转本身不改变该距离；实际几何变化来自尺度与度量，而非仅坐标对齐。
- **图/关键 panel：** 完整多 panel 图；具体面板标签以原 PNG 为准。


![4_latent_3b_kernel_geometry_audit 原始结果图](4_latent_3b_outputs/4_latent_3b_co2_kernel_geometry_audit.png)


**重点图解：** 本次重点发现对应 **正交旋转对照图组（字母未核验）**、**几何尺度对照图组（字母未核验）**。**正交旋转对照图组（字母未核验）** 通过对各表示实施isotropic kernel下的正交旋转，可以看出预测最大偏差1.61×10⁻¹³，证明旋转不改变各向同性距离；**几何尺度对照图组（字母未核验）** 通过区分旋转、缩放与度量变化，可以看出性能变化应归于尺度/核距离而非仅仅轴方向改变。（本阶段历史记录没有保存原图 panel 字母，图组名称为内容定位，不对应未经核实的字母。）

[打开原始 PNG](latent_archive_sources/4_latent_3b_co2_kernel_geometry_audit.png)


**原始数值摘录（JSON 字段 `metrics`；原字段含义，不同阶段不可直比）**

| Model/condition | R² | MAE | Skill |
|---|---:|---:|---:|
| raw/iso/s | 0.3296 | 0.7189 | — |
| fixed/raw/iso/s | 0.3505 | 0.7139 | — |
| raw/iso/f | 0.2333 | 0.7189 | — |
| fixed/raw/iso/f | 0.2497 | 0.7042 | — |
| raw/iso/joint | 0.3141 | 0.6904 | — |
| fixed/raw/iso/joint | 0.3548 | 0.6609 | — |
| raw/coordinate/s | 0.2388 | 0.7397 | — |
| fixed/raw/coordinate/s | 0.2706 | 0.7268 | — |
| raw/coordinate/f | 0.2871 | 0.6923 | — |
| fixed/raw/coordinate/f | 0.2964 | 0.6840 | — |
| raw/coordinate/joint | 0.3595 | 0.6374 | — |
| fixed/raw/coordinate/joint | 0.3429 | 0.6503 | — |
| paired/iso/s | 0.3296 | 0.7189 | — |
| fixed/paired/iso/s | 0.3505 | 0.7139 | — |
| paired/iso/f | 0.2333 | 0.7189 | — |
| fixed/paired/iso/f | 0.2497 | 0.7042 | — |
| paired/iso/joint | 0.3141 | 0.6904 | — |
| fixed/paired/iso/joint | 0.3548 | 0.6609 | — |
| paired/coordinate/s | 0.1936 | 0.7475 | — |
| fixed/paired/coordinate/s | 0.2563 | 0.7368 | — |
| paired/coordinate/f | 0.2432 | 0.7166 | — |
| fixed/paired/coordinate/f | 0.2670 | 0.6948 | — |
| paired/coordinate/joint | 0.3419 | 0.6380 | — |
| fixed/paired/coordinate/joint | 0.3475 | 0.6421 | — |
| shuffled/iso/s | 0.3296 | 0.7189 | — |
| fixed/shuffled/iso/s | 0.3505 | 0.7139 | — |
| shuffled/iso/f | 0.2333 | 0.7189 | — |
| fixed/shuffled/iso/f | 0.2497 | 0.7042 | — |
| shuffled/iso/joint | 0.3141 | 0.6904 | — |
| fixed/shuffled/iso/joint | 0.3548 | 0.6609 | — |
| shuffled/coordinate/s | 0.2453 | 0.7211 | — |
| fixed/shuffled/coordinate/s | 0.2963 | 0.7068 | — |
| shuffled/coordinate/f | 0.2483 | 0.7007 | — |
| fixed/shuffled/coordinate/f | 0.2715 | 0.6900 | — |
| shuffled/coordinate/joint | 0.3408 | 0.6357 | — |
| fixed/shuffled/coordinate/joint | 0.3612 | 0.6278 | — |
| random1/iso/s | 0.3296 | 0.7189 | — |
| fixed/random1/iso/s | 0.3505 | 0.7139 | — |
| random1/iso/f | 0.2333 | 0.7189 | — |
| fixed/random1/iso/f | 0.2497 | 0.7042 | — |
| random1/iso/joint | 0.3141 | 0.6904 | — |
| fixed/random1/iso/joint | 0.3548 | 0.6609 | — |
| random1/coordinate/s | 0.3172 | 0.7069 | — |
| fixed/random1/coordinate/s | 0.3529 | 0.6965 | — |
| random1/coordinate/f | 0.2406 | 0.7131 | — |
| fixed/random1/coordinate/f | 0.2515 | 0.7030 | — |
| random1/coordinate/joint | 0.3194 | 0.6812 | — |
| fixed/random1/coordinate/joint | 0.3620 | 0.6455 | — |
| random2/iso/s | 0.3296 | 0.7189 | — |
| fixed/random2/iso/s | 0.3505 | 0.7139 | — |
| random2/iso/f | 0.2333 | 0.7189 | — |
| fixed/random2/iso/f | 0.2497 | 0.7042 | — |
| random2/iso/joint | 0.3141 | 0.6904 | — |
| fixed/random2/iso/joint | 0.3548 | 0.6609 | — |
| random2/coordinate/s | 0.3279 | 0.7042 | — |
| fixed/random2/coordinate/s | 0.3633 | 0.6988 | — |
| random2/coordinate/f | 0.2266 | 0.7200 | — |
| fixed/random2/coordinate/f | 0.2480 | 0.7026 | — |
| random2/coordinate/joint | 0.3223 | 0.6803 | — |
| fixed/random2/coordinate/joint | 0.3640 | 0.6505 | — |
| random3/iso/s | 0.3296 | 0.7189 | — |
| fixed/random3/iso/s | 0.3505 | 0.7139 | — |
| random3/iso/f | 0.2333 | 0.7189 | — |
| fixed/random3/iso/f | 0.2497 | 0.7042 | — |
| random3/iso/joint | 0.3141 | 0.6904 | — |
| fixed/random3/iso/joint | 0.3548 | 0.6609 | — |
| random3/coordinate/s | 0.3201 | 0.7108 | — |
| fixed/random3/coordinate/s | 0.3548 | 0.6970 | — |
| random3/coordinate/f | 0.2288 | 0.7191 | — |
| fixed/random3/coordinate/f | 0.2594 | 0.6968 | — |
| random3/coordinate/joint | 0.3234 | 0.6775 | — |
| fixed/random3/coordinate/joint | 0.3628 | 0.6490 | — |
| paired_aligned/iso/s | 0.3296 | 0.7189 | — |
| fixed/paired_aligned/iso/s | 0.3505 | 0.7139 | — |
| paired_aligned/iso/f | 0.2358 | 0.7197 | — |
| fixed/paired_aligned/iso/f | 0.2519 | 0.7035 | — |
| paired_aligned/iso/joint | 0.3189 | 0.6883 | — |
| fixed/paired_aligned/iso/joint | 0.3548 | 0.6614 | — |
| paired_aligned/coordinate/s | 0.1936 | 0.7475 | — |
| fixed/paired_aligned/coordinate/s | 0.2563 | 0.7368 | — |
| paired_aligned/coordinate/f | 0.2438 | 0.7169 | — |
| fixed/paired_aligned/coordinate/f | 0.2675 | 0.6950 | — |
| paired_aligned/coordinate/joint | 0.3401 | 0.6398 | — |
| fixed/paired_aligned/coordinate/joint | 0.3469 | 0.6430 | — |
| shuffled_aligned/iso/s | 0.3296 | 0.7189 | — |
| fixed/shuffled_aligned/iso/s | 0.3505 | 0.7139 | — |
| shuffled_aligned/iso/f | 0.2328 | 0.7205 | — |
| fixed/shuffled_aligned/iso/f | 0.2512 | 0.7029 | — |
| shuffled_aligned/iso/joint | 0.3147 | 0.6901 | — |
| fixed/shuffled_aligned/iso/joint | 0.3553 | 0.6589 | — |
| shuffled_aligned/coordinate/s | 0.2453 | 0.7211 | — |
| fixed/shuffled_aligned/coordinate/s | 0.2963 | 0.7068 | — |
| shuffled_aligned/coordinate/f | 0.2425 | 0.7048 | — |
| fixed/shuffled_aligned/coordinate/f | 0.2715 | 0.6904 | — |
| shuffled_aligned/coordinate/joint | 0.3408 | 0.6359 | — |
| fixed/shuffled_aligned/coordinate/joint | 0.3608 | 0.6282 | — |
| raw/iso/additive | 0.3334 | 0.6850 | — |
| raw/iso/product | 0.3109 | 0.6858 | — |
| raw/iso/mkl_add | 0.3206 | 0.7057 | — |
| raw/iso/mkl_interaction | 0.3253 | 0.6979 | — |
| raw/coordinate/additive | 0.2991 | 0.6648 | — |
| raw/coordinate/product | 0.3507 | 0.6389 | — |
| raw/coordinate/mkl_add | 0.2659 | 0.6994 | — |
| raw/coordinate/mkl_interaction | 0.2869 | 0.6767 | — |


<details>
<summary>原始协议（JSON，展开查看）</summary>

```json
{
  "scope": "All tuned and fixed predictors trained and scored on identical structure-allowed Items within each fold. A+B primary evaluation, allowed cohort secondary. Masked D (or C+D) spectra can contribute to FTIR preprocessing and alignment reconstruction, not supervised probes. No fallback in matched audit.",
  "preprocessing": "Recompute spectrum grid, PCA, SVD, rotations, scaling and bandwidth in EVERY inner and outer training fold. Outer and inner union group isolation.",
  "kernels": "Squared distances normalized by training median positive pair distance, one joint bandwidth for concatenation; separate block bandwidths for additive/product/MKL. Product = RBF of summed separately normalized block distances, not independent proof of synergy. Isotropic scalar per block, coordinate scaling per feature.",
  "tuning": "Inner grouped CV minimizes pooled validation MSE; outer OOF only evaluation. Fixed controls reproduce previous alpha=1 gamma=1/d uncentered kernel model convention on matched cohort. Tuned models center y. MKL weights nonnegative simplex grid incl unimodal endpoints. One shared gamma multiplier for normalized block distances.",
  "rotations": "Paired/shuffled cross covariance SVD and independently sampled orthogonal bases. Random controls separate, no ensembling. Optional k-dimensional aligned variants isolate training intervention from rotation.",
  "limitations": [
    "Repeated CV seeds dependent; SD descriptive.",
    "Name-derived structures provisional; single dataset and target.",
    "Best unimodal comparison uses per-seed max of matching tuned baselines; not information-theoretic synergy.",
    "Kernel weights not physical information fractions.",
    "No OOF predictions or large arrays saved; paired deltas computed in memory."
  ]
}
```

</details>


#### 30 | `4_latent_4_modality_specific_metric_learning` — 模态特异性度量

- **脚本：** [`4_latent_4_modality_specific_metric_learning.py`](latent_archive_sources/4_latent_4_modality_specific_metric_learning.py)
- **结果：** [`4_latent_4_co2_modality_specific_metric_learning.json`](latent_archive_sources/4_latent_4_co2_modality_specific_metric_learning.json)
- **实验：** partial whitening z_j/s_j^τ，τ=0–1；独立 vs tied 模态度量、nested KRR、不同 β 距离权重。
- **结论：** S R² 0.330→0.239，F 0.233→0.287；不同模态的方差排序与性质相关性不同。β 不是物理信息比例。
- **图/关键 panel：** Panel b：partial-whitening response。


![4_latent_4_modality_specific_metric_learning 原始结果图](4_latent_4_outputs/4_latent_4_co2_modality_specific_metric_learning.png)


**重点图解：** 本次重点发现对应 **Panel b**、**模态特异度量图组（字母未核验）**。**Panel b** 通过部分whitening强度扫描并在grouped CV中测试性质，可以看出S R²0.330→0.239而F 0.233→0.287；**模态特异度量图组（字母未核验）** 通过对结构和实验谱分别调整几何尺度，可以看出两模态方差排序与性质关联不同，β不等于物理信息占比。（本阶段历史记录没有保存原图 panel 字母，图组名称为内容定位，不对应未经核实的字母。）

[打开原始 PNG](latent_archive_sources/4_latent_4_co2_modality_specific_metric_learning.png)


**原始数值摘录（JSON 字段 `metrics`；原字段含义，不同阶段不可直比）**

| Model/condition | R² | MAE | Skill |
|---|---:|---:|---:|
| S_iso | 0.3296 | 0.7189 | — |
| S_coord | 0.2388 | 0.7397 | — |
| F_iso | 0.2333 | 0.7189 | — |
| F_coord | 0.2871 | 0.6923 | — |
| S_tuned | 0.3124 | 0.7198 | — |
| F_tuned | 0.2829 | 0.6996 | — |
| Best_unimodal_inner | 0.2952 | 0.7185 | — |
| Concat_iso | 0.3141 | 0.6904 | — |
| Concat_coord | 0.3595 | 0.6374 | — |
| Balanced_iso | 0.3160 | 0.6877 | — |
| Balanced_coord | 0.3571 | 0.6369 | — |
| Mixed_fixed | 0.3471 | 0.6666 | — |
| Mixed_reverse | 0.3259 | 0.6523 | — |
| Mixed_beta | 0.3692 | 0.6565 | — |
| Tied_tau | 0.3383 | 0.6650 | — |
| Independent_equal_beta | 0.3344 | 0.6716 | — |
| Independent_metric | 0.3422 | 0.6697 | — |
| S_tau_0 | 0.3296 | 0.7189 | — |
| F_tau_0 | 0.2333 | 0.7189 | — |
| S_tau_0.25 | 0.3217 | 0.7088 | — |
| F_tau_0.25 | 0.2465 | 0.7124 | — |
| S_tau_0.5 | 0.3051 | 0.7031 | — |
| F_tau_0.5 | 0.2489 | 0.7092 | — |
| S_tau_0.75 | 0.2642 | 0.7237 | — |
| F_tau_0.75 | 0.2688 | 0.6993 | — |
| S_tau_1 | 0.2388 | 0.7397 | — |
| F_tau_1 | 0.2871 | 0.6923 | — |


<details>
<summary>原始协议（JSON，展开查看）</summary>

```json
{
  "scope": "Matched structure-allowed train/test Items; A+B primary evaluation. All training spectra including masked structures can enter fold-local FTIR PCA only. Same split construction as 3b; no alignment.",
  "metric": "z_j / train_sd_j**tau in fold-local PCA coordinates; per-block squared distances divided by training median positive pair distance. Joint beta*Ds+(1-beta)*Df. Beta is a relative normalized distance weight, not physical information fraction. Concat controls reproduce 3b scaling and pooled median.",
  "selection": "Inner pooled Item MSE selects alpha/gamma and geometry; Best_unimodal_inner selects modality and tau jointly without outer labels. All joint beta values strictly interior; pure unimodal controls tuned separately. Tied and independent tau families use same candidate beta/gamma/alpha grids. Outer grid descriptive only; never selects primary model.",
  "limitations": [
    "Single target/data set, name-derived structures provisional. Repeated CV seeds dependent; SD descriptive. Nested CV controls tuning leakage but does not eliminate selection instability or repeated research use of the dataset.",
    "Metric calibration is low-dimensional grid search, not learned full Mahalanobis metric. Positive fusion gain is predictive complementarity, not information-theoretic synergy.",
    "No OOF vectors or matrices saved; rerun for sample-level diagnostics."
  ]
}
```

</details>


#### 31 | `4_latent_4b_paper_benchmark_reassessment` — 严格公平 benchmark

- **脚本：** [`4_latent_4b_paper_benchmark_reassessment.py`](latent_archive_sources/4_latent_4b_paper_benchmark_reassessment.py)
- **结果：** [`4_latent_4b_co2_paper_benchmark_reassessment.json`](latent_archive_sources/4_latent_4b_co2_paper_benchmark_reassessment.json)
- **实验：** 相同 A+B 118 Item；比较 row Random、Item grouped、union-structure grouped，PCA95/fixed24、global/fold-local、metadata、CatBoost/KRR、历史 Williams。
- **结论：** FTIR-only 随机 0.739→严格 0.283，联合+metadata 0.846→0.320；严格 Mixed KRR 约 0.380，concat 0.353、S 0.347，Mixed MAE 非最优。
- **图/关键 panel：** Panel b：split sensitivity matched。


![4_latent_4b_paper_benchmark_reassessment 原始结果图](4_latent_4b_outputs/4_latent_4b_co2_paper_benchmark_reassessment.png)


**重点图解：** 本次重点发现对应 **Panel b**、**方法公平比较图组（字母未核验）**。**Panel b** 通过在同一数据和模型中匹配random与strict split，可以看出FTIR-only 0.739→0.283，metadata联合0.846→0.320；**方法公平比较图组（字母未核验）** 通过严格分组下比较mixed kernel与concat及单模态，可以看出Mixed KRR约0.380，但MAE并非最优。（本阶段历史记录没有保存原图 panel 字母，图组名称为内容定位，不对应未经核实的字母。）

[打开原始 PNG](latent_archive_sources/4_latent_4b_co2_paper_benchmark_reassessment.png)



<details>
<summary>原始协议（JSON，展开查看）</summary>

```json
{
  "historical": "Reconstructed 2_spec_2b public-style diagnostic; all-spectrum global PCA (random_state=42 for deterministic solver), random row folds and full-label Williams filtering. Not proof of exact published training procedure or unbiased prediction.",
  "matched": "D4 structure-enabled Items only for all matched models; common A+B test; union groups from 2c. Random spectrum split intentionally permits identity overlap.",
  "PCA": "Fold-local interpolation grid for all matched models; global PCA diagnostic uses same grid but fits all matched rows. PCA95 vs fixed 24; structure PCA fit on unique train Items. Item-grain FTIR PCA fit on centroids.",
  "metadata": "18 fixed one-hot fields from 2_spec_2b (morphology and family); unknown categories encoded as all zero within block; no Tg/Tm.",
  "CatBoost": "Fixed historical hyperparameters; no tuning. Row fits unweighted, Item fits one row per Item.",
  "KRR": "Nested matching CV; independently tuned alpha/gamma/beta for fixed mixed geometry; inner Item-aggregated squared errors. Not a nested CatBoost comparison.",
  "Williams": "Train-only filter never excludes test rows; full-data filter is separate historical diagnostic.",
  "limits": "Repeated seeds dependent; no data ceiling claim. Matched cohorts omit D from both fits and preprocessing, unlike Stage4; exact R2 may differ. Row-level identity overlap remains even with Item-aggregated scoring. PCA and aggregation change together in Item-vs-row training."
}
```

</details>


#### 32 | `4_latent_5_local_geometry_alignment_audit` — 局部邻域和 property cliffs

- **脚本：** [`4_latent_5_local_geometry_alignment_audit.py`](latent_archive_sources/4_latent_5_local_geometry_alignment_audit.py)
- **结果：** [`4_latent_5_co2_local_geometry_alignment_audit.json`](latent_archive_sources/4_latent_5_co2_local_geometry_alignment_audit.json)
- **实验：** S/F Top-k shared vs exclusive neighbours；近邻性质 gap、cliff≥1 log10、适用域和学习曲线。
- **结论：** k=5 shared gap 0.621、S-only 1.107、F-only 1.026；另一模态可事后纠正约 52% 最近邻 cliffs；固定 mixed 纠正率较低。此为事后观察，尚无可部署 gate。
- **图/关键 panel：** Panel e：shared/exclusive neighbours；f：property cliffs。


![4_latent_5_local_geometry_alignment_audit 原始结果图](4_latent_5_outputs/4_latent_5_co2_local_geometry_alignment_audit.png)


**重点图解：** 本次重点发现对应 **Panel e**、**Panel f**。**Panel e** 通过统计shared与模态独有近邻集合及距离，可以看出k=5 shared gap0.621，S-only1.107、F-only1.026；**Panel f** 通过分析最近邻property cliffs及另一模态事后替代，可以看出约52%的cliff可能被其他模态纠正，但尚未构成部署时可用的选择器。

[打开原始 PNG](latent_archive_sources/4_latent_5_co2_local_geometry_alignment_audit.png)


**原始数值摘录（JSON 字段 `metrics`；原字段含义，不同阶段不可直比）**

| Model/condition | R² | MAE | Skill |
|---|---:|---:|---:|
| Structure | 0.3473 | 0.7041 | — |
| FTIR | 0.3163 | 0.6758 | — |
| Concat | 0.3530 | 0.6294 | — |
| Mixed | 0.3799 | 0.6570 | — |


<details>
<summary>原始协议（JSON，展开查看）</summary>

```json
{
  "split": "Same row-index structure-grouped splits as 4b, item-centroid training, D4 matched structure-enabled population; A+B only for scoring, all allowed training items.",
  "geometry": "No learned alignment. S tau=0, F tau=1, Concat both tau=1 with direct concatenation; Mixed uses fixed audit-beta in geometry diagnostics, inner-selected beta in prediction and AD. Squared Euclidean distances divided by positive training median. All PCA and scaling train-fold-local.",
  "global": "Spearman over unique held-out test pairs, biased empirical distance correlation on Euclidean distances, centered RBF kernel alignment gamma=1; fold means within each seed. Permutation null shuffles F test identities within each fold; descriptive null, not a p-value or independent test.",
  "local": "Held-out A+B query to training Item neighbours only; overlap=intersection/k, random expected overlap=k/n_train; Jaccard=intersection/union. Random property gap is expectation over all training neighbours. Shared/exclusive gap is edge-weighted, counts reported. Ties broken by fixed Item order.",
  "cliff": "Absolute log10 gap >= cliff-gap for nearest neighbour. Other rejects means original neighbour not in other modality top cliff-k; resolves means alternative nearest gap below threshold (retrospective, not a deployable rule). Last three rates conditional on cliffs; repeated query appearances not independent.",
  "AD": "Test nearest-distance percentile relative to leave-own-union-group-out nearest distances among training Items; percentile bins use fixed thresholds. Error correlations and label-gap diagnostics use held-out labels only after predictions; no test filtering. Mixed uses nested selected metric.",
  "learning": "Nested whole-group subsets of the SAME outer training groups, all outer test items fixed; min inner-folds+1 or 4 groups, ceil requested fraction. Independent nested tuning for each replicate/size. Seed statistics average replicate OOF scores, not ensemble predictions. 100% predictions exactly equal baseline. Actual mean groups/items recorded.",
  "limitations": "Descriptive geometry/label associations, not causal or proof of synergy. Pairwise distances and repeated seeds are dependent; no significance inferred. No data ceiling claim. D4 candidates not independently chemically verified. Compact output omits full predictions/matrices; top cliff cases only."
}
```

</details>


#### 33 | `4_latent_5a_chemical_latent_probing` — 化学概念探针与显式结构基线

- **脚本：** [`4_latent_5a_chemical_latent_probing.py`](latent_archive_sources/4_latent_5a_chemical_latent_probing.py)
- **结果：** [`4_latent_5a_co2_chemical_latent_probing.json`](latent_archive_sources/4_latent_5a_co2_chemical_latent_probing.json)
- **实验：** 35 RDKit 概念（SMARTS/元素/拓扑等），训练折 probe、PC 与化学概念关联、FG 及联合 KRR、不同 PCA 压缩维度。
- **结论：** R²：FG 0.369、S 0.347、F 0.316、FG+S 0.417、FG+Mixed 0.388、PCA full 0.390；显式结构信息是重要基线。
- **图/关键 panel：** 完整多 panel 图；具体面板标签以原 PNG 为准。


![4_latent_5a_chemical_latent_probing 原始结果图](4_latent_5a_outputs/4_latent_5a_co2_chemical_latent_probing.png)


**重点图解：** 本次重点发现对应 **化学概念probe图组（字母未核验）**、**性质对照图组（字母未核验）**。**化学概念probe图组（字母未核验）** 通过以RDKit官能团作为监督，检测结构与谱潜空间可解码性，可以看出显示显式化学基线的重要性；**性质对照图组（字母未核验）** 通过比较FG、S、F及其联合，可以看出FG 0.369、S 0.347、FG+S 0.417，未支持简单融合总能改善。（本阶段历史记录没有保存原图 panel 字母，图组名称为内容定位，不对应未经核实的字母。）

[打开原始 PNG](latent_archive_sources/4_latent_5a_co2_chemical_latent_probing.png)


**原始数值摘录（JSON 字段 `metrics`；原字段含义，不同阶段不可直比）**

| Model/condition | R² | MAE | Skill |
|---|---:|---:|---:|
| Concat | 0.3530 | 0.6294 | — |
| F | 0.3163 | 0.6758 | — |
| FG | 0.3688 | 0.6114 | — |
| FG+F | 0.3434 | 0.6389 | — |
| FG+Mixed | 0.3877 | 0.6371 | — |
| FG+S | 0.4167 | 0.6260 | — |
| Mixed | 0.3799 | 0.6570 | — |
| PCA16 | 0.3307 | 0.6895 | — |
| PCA2 | 0.1729 | 0.8153 | — |
| PCA24 | 0.3487 | 0.6750 | — |
| PCA32 | 0.3736 | 0.6672 | — |
| PCA4 | 0.2901 | 0.7359 | — |
| PCA8 | 0.3769 | 0.7002 | — |
| PCA_full_fixed | 0.3902 | 0.6508 | — |
| S | 0.3473 | 0.7041 | — |


<details>
<summary>原始协议（JSON，展开查看）</summary>

```json
{
  "cohort": "Same D4 corrected PSMILES as frozen structure encoder: B overrides only, D excluded, C in training, A+B scored. No descriptor failures silently dropped.",
  "descriptor": "Linear periodic 5/7 (9 if needed) oligomer, two attachment points; normalized unique SMARTS matches assigned to lowest repeat index, divided by repeat heavy atoms. Atom-additive central-repeat TPSA/MR and HBA/HBD counts; backbone shortest path including outgoing bond, Lipinski rotatable SMARTS proxy. Motifs overlap. Not stereochemical, bulk, or mesoscale measurements.",
  "probe": "Ridge fixed alpha, fit fold-local standardized latent coordinates and training descriptor labels only. Per-descriptor held-out pooled R2; rare/constant training targets excluded per fold and mask shared across probes. Heatmaps absolute Spearman per held-out fold, mean across folds/seeds, PC rank not identical axis across folds; descriptive only. Shared/private defined by training cross-covariance SVD, not PID; dimensions differ so decoding performance not information fraction.",
  "prediction": "Nested group-local PCA/scale/descriptor variance mask and KRR hyperparameters. S,F,Concat,Mixed as 4b. FG block standardized and median-normalized, extra weight selected inside inner CV. No inference beyond predictive complementarity. Joint PCA sweep fixed beta=.75, outer curves descriptive; full fixed comparator same coordinate normalization.",
  "smoothness": "Fixed beta=.75 and descriptor weight=.25, nearest training Item property gaps evaluated on held-out A+B; test labels not used to choose geometry. Missing fixed weight from custom grid skips corresponding diagnostic.",
  "limits": "No physical meaning inferred from target or chemical decoding alone; descriptors share source PSMILES with structure. Shortest-path proxy can be ambiguous for cyclic backbones; name-derived structures provisional. Five repeat/seed results dependent; continued research on same dataset. No large arrays saved."
}
```

</details>


#### 34 | `4_latent_5a_1_chemically_anchored_alignment` — 化学锚定对齐与预测谱残差

- **脚本：** [`4_latent_5a_1_chemically_anchored_alignment.py`](latent_archive_sources/4_latent_5a_1_chemically_anchored_alignment.py)
- **结果：** [`4_latent_5a_1_co2_chemically_anchored_alignment.json`](latent_archive_sources/4_latent_5a_1_co2_chemically_anchored_alignment.json)
- **实验：** 训练折 S+FG→F crossfit；对化学锚定方向施加强度控制，random/shuffled anchors，optional gate；比较 explained/residual 与 compact fusion。
- **结论：** tuned chemical 0.395、random 0.397、FG+S 0.417；探索性 compact full24 0.431、residual24 0.428，尚不能确认独立化学对齐收益。
- **图/关键 panel：** 完整多 panel 图；具体面板标签以原 PNG 为准。


![4_latent_5a_1_chemically_anchored_alignment 原始结果图](4_latent_5a_1_outputs/4_latent_5a_1_co2_chemically_anchored_alignment.png)


**重点图解：** 本次重点发现对应 **化学锚定对齐图组（字母未核验）**、**预测谱残差图组（字母未核验）**。**化学锚定对齐图组（字母未核验）** 通过以真实RDKit概念和随机化anchor进行等复杂度约束，可以看出tuned chemical R²0.395与random0.397相近；**预测谱残差图组（字母未核验）** 通过构造并测试compact/residual24，可以看出探索性0.431/0.428，不能作为经过独立验证的化学对齐收益。（本阶段历史记录没有保存原图 panel 字母，图组名称为内容定位，不对应未经核实的字母。）

[打开原始 PNG](latent_archive_sources/4_latent_5a_1_co2_chemically_anchored_alignment.png)


**原始数值摘录（JSON 字段 `metrics`；原字段含义，不同阶段不可直比）**

| Model/condition | R² | MAE | Skill |
|---|---:|---:|---:|
| Anchor_chemical_0 | 0.3950 | 0.6310 | — |
| Anchor_chemical_0.25 | 0.3964 | 0.6306 | — |
| Anchor_chemical_0.25_optional | 0.3935 | 0.6339 | — |
| Anchor_chemical_0.5 | 0.3932 | 0.6315 | — |
| Anchor_chemical_0.5_optional | 0.3908 | 0.6340 | — |
| Anchor_chemical_0_optional | 0.3937 | 0.6330 | — |
| Anchor_chemical_1 | 0.3961 | 0.6301 | — |
| Anchor_chemical_1_optional | 0.3940 | 0.6323 | — |
| Anchor_chemical_tuned | 0.3951 | 0.6310 | — |
| Anchor_random_0 | 0.3950 | 0.6310 | — |
| Anchor_random_0.25 | 0.3989 | 0.6285 | — |
| Anchor_random_0.25_optional | 0.3977 | 0.6294 | — |
| Anchor_random_0.5 | 0.3975 | 0.6300 | — |
| Anchor_random_0.5_optional | 0.3944 | 0.6319 | — |
| Anchor_random_0_optional | 0.3937 | 0.6330 | — |
| Anchor_random_1 | 0.3941 | 0.6330 | — |
| Anchor_random_1_optional | 0.3914 | 0.6347 | — |
| Anchor_random_tuned | 0.3973 | 0.6290 | — |
| Anchor_shuffled_0 | 0.3950 | 0.6310 | — |
| Anchor_shuffled_0.25 | 0.3962 | 0.6298 | — |
| Anchor_shuffled_0.25_optional | 0.3934 | 0.6321 | — |
| Anchor_shuffled_0.5 | 0.3962 | 0.6298 | — |
| Anchor_shuffled_0.5_optional | 0.3943 | 0.6316 | — |
| Anchor_shuffled_0_optional | 0.3937 | 0.6330 | — |
| Anchor_shuffled_1 | 0.4031 | 0.6252 | — |
| Anchor_shuffled_1_optional | 0.4010 | 0.6274 | — |
| Anchor_shuffled_tuned | 0.3925 | 0.6329 | — |
| Backbone | 0.2083 | 0.7605 | — |
| Compact_Full_16 | 0.3791 | 0.6604 | — |
| Compact_Full_2 | 0.1563 | 0.8145 | — |
| Compact_Full_24 | 0.4314 | 0.6261 | — |
| Compact_Full_32 | 0.3908 | 0.6417 | — |
| Compact_Full_4 | 0.2960 | 0.7329 | — |
| Compact_Full_8 | 0.3860 | 0.6856 | — |
| Compact_Full_full | 0.3984 | 0.6306 | — |
| Compact_Residual_16 | 0.3697 | 0.6727 | — |
| Compact_Residual_2 | 0.1547 | 0.8157 | — |
| Compact_Residual_24 | 0.4282 | 0.6334 | — |
| Compact_Residual_32 | 0.3930 | 0.6510 | — |
| Compact_Residual_4 | 0.2916 | 0.7339 | — |
| Compact_Residual_8 | 0.4083 | 0.6801 | — |
| Compact_Residual_full | 0.3864 | 0.6396 | — |
| Elements | 0.2599 | 0.7296 | — |
| Explained_rbf | 0.4116 | 0.6214 | — |
| Explained_rbf_only | 0.2183 | 0.7025 | — |
| Explained_rbf_optional | 0.4003 | 0.6271 | — |
| Explained_ridge | 0.3743 | 0.6454 | — |
| Explained_ridge_only | 0.2421 | 0.7029 | — |
| Explained_ridge_optional | 0.3817 | 0.6395 | — |
| F | 0.3163 | 0.6758 | — |
| FG | 0.3688 | 0.6114 | — |
| FG+Mixed_5a | 0.3877 | 0.6371 | — |
| FG+S | 0.4167 | 0.6260 | — |
| Full | 0.3950 | 0.6310 | — |
| Full_only | 0.3163 | 0.6758 | — |
| Full_optional | 0.3937 | 0.6330 | — |
| Mixed | 0.3799 | 0.6570 | — |
| Motifs | 0.2923 | 0.6682 | — |
| Proxies | 0.3193 | 0.6512 | — |
| Random | 0.3645 | 0.6552 | — |
| Random_optional | 0.4137 | 0.6324 | — |
| Residual_rbf | 0.3970 | 0.6338 | — |
| Residual_rbf_only | 0.0272 | 0.8559 | — |
| Residual_rbf_optional | 0.3949 | 0.6328 | — |
| Residual_ridge | 0.3872 | 0.6341 | — |
| Residual_ridge_only | 0.1410 | 0.7636 | — |
| Residual_ridge_optional | 0.3894 | 0.6349 | — |
| S | 0.3473 | 0.7041 | — |
| S+Backbone | 0.3849 | 0.6798 | — |
| S+Elements | 0.2841 | 0.7244 | — |
| S+Motifs | 0.3596 | 0.6513 | — |
| S+Proxies | 0.2516 | 0.7099 | — |
| S+Topology | 0.3318 | 0.7001 | — |
| Shuffled | 0.3990 | 0.6506 | — |
| Shuffled_optional | 0.4147 | 0.6290 | — |
| Topology | -0.0775 | 0.8888 | — |


<details>
<summary>原始协议（JSON，展开查看）</summary>

```json
{
  "selection": "Same 4b/5a strict union-group row splits, item centroids, A+B scored, nested KRR MSE selection. D excluded, C may train. Exact 5a FG+S and FG+Mixed candidate grids. Optional model weight zero is exact FG+S candidate. Mandatory positive controls separately reported. All folds see same cohort; never select using outer labels.",
  "mapping": "Cross-fit structure+FG -> FTIR PCA scores within each parent train fold with group isolation. PCA frame fixed within parent (unsupervised parent train fit), input scaling refit within mapping subfolds. Outer/inner held-out mapped using full parent train. Fixed mapper hyperparameters; not selected on outer labels. Q2 uses fold-training standardized error and fold-training mean reference. Crossfit vs full-parent fit may cause distribution differences. Residual is model-dependent, not unique information/PID.",
  "anchors": "Four fixed candidate chemistry anchors inspired by exploratory 5a; remove zero variance training anchors only. Ridge decoders trained on parent train; F correction towards S-decoded scores via damped inverse in F decoder row-space; no held-out anchor labels used in transformation. Orthogonal private component unchanged in pre-distance coordinates. Controls use random projections of standardized FG or shuffled paired anchor targets in train. Not evidence of new information or causal chemistry. Anchor Q2 uses train-mean reference.",
  "controls": "Random iid same raw FTIR dimensions; shuffle training rows with independently sampled training-reference rows for test; both use same positive weights and KRR grid. No test-test permutation or target use. One random realization per fold; seed-dependent descriptive controls, not permutation p-values.",
  "geometry": "Anchor strength audit uses fixed .75*(.75 S+.25 FG)+.25 transformed F distance, separately shows FG+S smoothness in JSON. Prediction uses S+FG+F and nested weights. Effective rank on training F; private identity measured before later distance normalization. Top1/top5 labels only for evaluation.",
  "compact": "Fixed .45 S/.30 FG/.25 F calibrated coordinates; raw or ridge residual FTIR. PCA fit on parent training features; dimensions compared to same fixed full representation. Outer sweep exploratory, not a selected unbiased best dimension.",
  "limits": "Repeated folds/seeds dependent; same CO2 dataset used for exploratory anchor selection in preceding stage. No guarantee of physical/mesoscale semantics. No encoder optimization or nonlinear residual mapper tuning; no claims of information-theoretic synergy. Compact JSON omits sample arrays."
}
```

</details>


#### 35 | `4_latent_5a_2_compact_latent_geometry_audit` — 紧凑几何对照

- **脚本：** [`4_latent_5a_2_compact_latent_geometry_audit.py`](latent_archive_sources/4_latent_5a_2_compact_latent_geometry_audit.py)
- **结果：** [`4_latent_5a_2_co2_compact_latent_geometry_audit.json`](latent_archive_sources/4_latent_5a_2_co2_compact_latent_geometry_audit.json)
- **实验：** SG/SGF/SGR 的 PCA、PLS、随机投影及块权；全维和等维对照、学习曲线；内层选 rank，外层固定 rank 曲线为探索。
- **结论：** baseline 0.417；SGF/PCA24 0.431、SGR/PCA24 0.428、SGF/PCA6 0.420。压缩可能改善局部性能，但不能按外层分数事后选优后称可靠提升。
- **图/关键 panel：** 完整多 panel 图；具体面板标签以原 PNG 为准。


![4_latent_5a_2_compact_latent_geometry_audit 原始结果图](4_latent_5a_2_outputs/4_latent_5a_2_co2_compact_latent_geometry_audit.png)


**重点图解：** 本次重点发现对应 **紧凑维度扫描图组（字母未核验）**、**公平几何基线图组（字母未核验）**。**紧凑维度扫描图组（字母未核验）** 通过固定训练折在PCA6/PCA24等不同压缩维度比较，可以看出SGF/PCA24约0.431，PCA6约0.420；**公平几何基线图组（字母未核验）** 通过对比full和residual的相同维数表示，可以看出小幅压缩改善不能依据外层分数事后选优后宣称稳健。（本阶段历史记录没有保存原图 panel 字母，图组名称为内容定位，不对应未经核实的字母。）

[打开原始 PNG](latent_archive_sources/4_latent_5a_2_co2_compact_latent_geometry_audit.png)


**原始数值摘录（JSON 字段 `metrics`；原字段含义，不同阶段不可直比）**

| Model/condition | R² | MAE | Skill |
|---|---:|---:|---:|
| F/PCA/12 | 0.2062 | 0.7331 | — |
| F/PCA/16 | 0.2794 | 0.6968 | — |
| F/PCA/2 | 0.0228 | 0.8542 | — |
| F/PCA/20 | 0.2945 | 0.6862 | — |
| F/PCA/24 | 0.3163 | 0.6758 | — |
| F/PCA/4 | 0.0651 | 0.8091 | — |
| F/PCA/6 | 0.0576 | 0.8029 | — |
| F/PCA/8 | 0.0750 | 0.7924 | — |
| F/PCA_tuned | 0.3182 | 0.6781 | — |
| F/full | 0.3163 | 0.6758 | — |
| FG/PCA/12 | 0.3480 | 0.6290 | — |
| FG/PCA/16 | 0.3406 | 0.6430 | — |
| FG/PCA/2 | 0.1229 | 0.8093 | — |
| FG/PCA/20 | 0.3545 | 0.6336 | — |
| FG/PCA/4 | 0.2385 | 0.7100 | — |
| FG/PCA/6 | 0.2917 | 0.6729 | — |
| FG/PCA/8 | 0.3389 | 0.6468 | — |
| FG/PCA_tuned | 0.3538 | 0.6246 | — |
| FG/full | 0.3688 | 0.6114 | — |
| S/PCA/12 | 0.3394 | 0.7119 | — |
| S/PCA/16 | 0.3444 | 0.7060 | — |
| S/PCA/2 | 0.1791 | 0.8128 | — |
| S/PCA/20 | 0.3393 | 0.7112 | — |
| S/PCA/24 | 0.3370 | 0.7105 | — |
| S/PCA/28 | 0.3352 | 0.7112 | — |
| S/PCA/32 | 0.3473 | 0.7041 | — |
| S/PCA/4 | 0.2711 | 0.7485 | — |
| S/PCA/6 | 0.3144 | 0.7362 | — |
| S/PCA/8 | 0.3445 | 0.7129 | — |
| S/PCA_tuned | 0.3516 | 0.7107 | — |
| S/full | 0.3473 | 0.7041 | — |
| SF/PCA/12 | 0.3565 | 0.6925 | — |
| SF/PCA/16 | 0.3307 | 0.6895 | — |
| SF/PCA/2 | 0.1729 | 0.8153 | — |
| SF/PCA/20 | 0.3320 | 0.6892 | — |
| SF/PCA/24 | 0.3487 | 0.6750 | — |
| SF/PCA/28 | 0.3763 | 0.6655 | — |
| SF/PCA/32 | 0.3736 | 0.6672 | — |
| SF/PCA/36 | 0.3764 | 0.6684 | — |
| SF/PCA/4 | 0.2901 | 0.7359 | — |
| SF/PCA/40 | 0.3904 | 0.6559 | — |
| SF/PCA/6 | 0.3588 | 0.7064 | — |
| SF/PCA/8 | 0.3769 | 0.7002 | — |
| SF/PCA_tuned | 0.3652 | 0.6793 | — |
| SF/full | 0.3902 | 0.6508 | — |
| SG/PCA/12 | 0.3090 | 0.6921 | — |
| SG/PCA/16 | 0.3503 | 0.6740 | — |
| SG/PCA/2 | 0.1765 | 0.8089 | — |
| SG/PCA/20 | 0.3573 | 0.6544 | — |
| SG/PCA/24 | 0.3994 | 0.6366 | — |
| SG/PCA/28 | 0.3987 | 0.6388 | — |
| SG/PCA/32 | 0.4004 | 0.6360 | — |
| SG/PCA/36 | 0.4038 | 0.6332 | — |
| SG/PCA/4 | 0.2800 | 0.7425 | — |
| SG/PCA/40 | 0.4079 | 0.6296 | — |
| SG/PCA/6 | 0.4002 | 0.6869 | — |
| SG/PCA/8 | 0.3719 | 0.6995 | — |
| SG/PCA_control_tuned | 0.3590 | 0.6711 | — |
| SG/PCA_tuned | 0.3536 | 0.6728 | — |
| SG/PLS/16 | 0.4024 | 0.6460 | — |
| SG/PLS/24 | 0.4033 | 0.6421 | — |
| SG/PLS/8 | 0.3931 | 0.6555 | — |
| SG/PLS_tuned | 0.3625 | 0.6579 | — |
| SG/RP/16 | 0.3223 | 0.7041 | — |
| SG/RP/24 | 0.3581 | 0.6718 | — |
| SG/RP/8 | 0.2285 | 0.7365 | — |
| SG/RP_tuned | 0.3531 | 0.6775 | — |
| SG/block/high | 0.3719 | 0.6995 | — |
| SG/block/low | -0.0187 | 0.8731 | — |
| SG/block/middle | -0.0290 | 0.8707 | — |
| SG/full | 0.4152 | 0.6273 | — |
| SGF/PCA/12 | 0.3709 | 0.6752 | — |
| SGF/PCA/16 | 0.3791 | 0.6604 | — |
| SGF/PCA/2 | 0.1563 | 0.8145 | — |
| SGF/PCA/20 | 0.4203 | 0.6373 | — |
| SGF/PCA/24 | 0.4314 | 0.6261 | — |
| SGF/PCA/28 | 0.4061 | 0.6355 | — |
| SGF/PCA/32 | 0.3908 | 0.6417 | — |
| SGF/PCA/36 | 0.3793 | 0.6500 | — |
| SGF/PCA/4 | 0.2960 | 0.7329 | — |
| SGF/PCA/40 | 0.3814 | 0.6417 | — |
| SGF/PCA/6 | 0.4196 | 0.6744 | — |
| SGF/PCA/8 | 0.3860 | 0.6856 | — |
| SGF/PCA_control_tuned | 0.3939 | 0.6588 | — |
| SGF/PCA_tuned | 0.3660 | 0.6637 | — |
| SGF/PLS/16 | 0.3752 | 0.6469 | — |
| SGF/PLS/24 | 0.3504 | 0.6508 | — |
| SGF/PLS/8 | 0.3901 | 0.6588 | — |
| SGF/PLS_tuned | 0.3515 | 0.6697 | — |
| SGF/RP/16 | 0.2838 | 0.7084 | — |
| SGF/RP/24 | 0.3204 | 0.6908 | — |
| SGF/RP/8 | 0.2124 | 0.7624 | — |
| SGF/RP_tuned | 0.3012 | 0.6974 | — |
| SGF/block/high | 0.3860 | 0.6856 | — |
| SGF/block/low | -0.0899 | 0.9098 | — |
| SGF/block/middle | -0.0341 | 0.8829 | — |
| SGF/full | 0.3984 | 0.6306 | — |
| SGR/PCA/12 | 0.3769 | 0.6765 | — |
| SGR/PCA/16 | 0.3697 | 0.6727 | — |
| SGR/PCA/2 | 0.1547 | 0.8157 | — |
| SGR/PCA/20 | 0.4058 | 0.6410 | — |
| SGR/PCA/24 | 0.4282 | 0.6334 | — |
| SGR/PCA/28 | 0.4083 | 0.6450 | — |
| SGR/PCA/32 | 0.3930 | 0.6510 | — |
| SGR/PCA/36 | 0.3766 | 0.6605 | — |
| SGR/PCA/4 | 0.2916 | 0.7339 | — |
| SGR/PCA/40 | 0.3674 | 0.6570 | — |
| SGR/PCA/6 | 0.4054 | 0.6834 | — |
| SGR/PCA/8 | 0.4083 | 0.6801 | — |
| SGR/PCA_control_tuned | 0.3979 | 0.6607 | — |
| SGR/PCA_tuned | 0.3779 | 0.6682 | — |
| SGR/PLS/16 | 0.3531 | 0.6625 | — |
| SGR/PLS/24 | 0.3457 | 0.6576 | — |
| SGR/PLS/8 | 0.3755 | 0.6665 | — |
| SGR/PLS_tuned | 0.3202 | 0.6813 | — |
| SGR/RP/16 | 0.3052 | 0.6953 | — |
| SGR/RP/24 | 0.3160 | 0.6832 | — |
| SGR/RP/8 | 0.2230 | 0.7393 | — |
| SGR/RP_tuned | 0.3119 | 0.6847 | — |
| SGR/block/high | 0.4083 | 0.6801 | — |
| SGR/block/low | -0.0678 | 0.8953 | — |
| SGR/block/middle | -0.0270 | 0.8806 | — |
| SGR/full | 0.3864 | 0.6396 | — |
| baseline | 0.4167 | 0.6260 | — |


<details>
<summary>原始协议（JSON，展开查看）</summary>

```json
{
  "geometry": "S tau0; F tau1; FG standardized; median distance normalize each block. SG .6/.4, SGF and SGR .45/.30/.25. SG relative S:FG same as triple. Baseline exact existing FG+S nested weight grid. PCA/rank choices inner only for tuned; fixed outer dimension curves exploratory. PLS supervised training y; random orthogonal projection one realization per fold; panel f uses common control-dims for PCA, PLS and RP (rank availability may differ). Fixed matched dimensions in JSON. Full PCA sweep uses separate broader grid.",
  "residual": "Previous ridge crossfit in parent training PCA frame; no outer y usage. Limited mapping model, not PID.",
  "probes": "Ridge fixed alpha, rare/constant training descriptor masks, pooled OOF on A+B. Diagnostic only; no probe-based feature selection.",
  "encoder": "Raw embeddings loaded before task; checksum before/after KRR; reload same checkpoint and identical structures. Common PCA visualization descriptive only. Geometry after fold PCA/fusion compared on held-out to train distances. No encoder optimization or source task forgetting test.",
  "limits": "Repeated seeds dependent; fixed historical cohort, not external test. C may train; source chemistry repairs provisional. Different dimension eligibility based on numerical train rank; only full OOF metrics retained. PCA not physical descriptor proof."
}
```

</details>


#### 36 | `4_latent_5b_1_chemical_direction_alignment_audit` — 化学方向与 canonical alignment

- **脚本：** [`4_latent_5b_1_chemical_direction_alignment_audit.py`](latent_archive_sources/4_latent_5b_1_chemical_direction_alignment_audit.py)
- **结果：** [`4_latent_5b_1_co2_chemical_direction_alignment_audit.json`](latent_archive_sources/4_latent_5b_1_co2_chemical_direction_alignment_audit.json)
- **实验：** 训练折标准化 Ridge concept directions、rCCA canonical pairs、配对/打乱方向、化学方向恢复与 PCA/random 对照。
- **结论：** SG_tuned 0.417、SF 0.390、SGF 0.398；paired 对齐与 shuffled 的预测接近，真实化学配对的独立性质收益未建立。
- **图/关键 panel：** 完整多 panel 图；具体面板标签以原 PNG 为准。


![4_latent_5b_1_chemical_direction_alignment_audit 原始结果图](4_latent_5b_1_outputs/4_latent_5b_1_co2_chemical_direction_alignment_audit.png)


**重点图解：** 本次重点发现对应 **化学canonical方向图组（字母未核验）**、**下游任务图组（字母未核验）**。**化学canonical方向图组（字母未核验）** 通过以真实或shuffle化学配对拟合canonical alignment，可以看出真实配对与打乱性能接近；**下游任务图组（字母未核验）** 通过相同划分比较SG_tuned、SF、SGF，可以看出R²分别0.417、0.390、0.398，未证明化学对齐独立收益。（本阶段历史记录没有保存原图 panel 字母，图组名称为内容定位，不对应未经核实的字母。）

[打开原始 PNG](latent_archive_sources/4_latent_5b_1_co2_chemical_direction_alignment_audit.png)


**原始数值摘录（JSON 字段 `metrics`；原字段含义，不同阶段不可直比）**

| Model/condition | R² | MAE | Skill |
|---|---:|---:|---:|
| Concept/12 | 0.3223 | 0.7037 | — |
| Concept/4 | 0.1347 | 0.8248 | — |
| Concept/8 | 0.2235 | 0.7392 | — |
| Concept_tuned | 0.3062 | 0.7125 | — |
| F | 0.3163 | 0.6758 | — |
| FG | 0.3688 | 0.6114 | — |
| PCA/12 | 0.3565 | 0.6925 | — |
| PCA/4 | 0.2901 | 0.7359 | — |
| PCA/8 | 0.3769 | 0.7002 | — |
| PCA_tuned | 0.3480 | 0.7060 | — |
| PCAwhite/12 | 0.3657 | 0.6510 | — |
| PCAwhite/4 | 0.2794 | 0.7259 | — |
| PCAwhite/8 | 0.3619 | 0.6891 | — |
| PCAwhite_tuned | 0.3207 | 0.7008 | — |
| S | 0.3473 | 0.7041 | — |
| SF | 0.3902 | 0.6508 | — |
| SGF | 0.3984 | 0.6306 | — |
| SG_tuned | 0.4167 | 0.6260 | — |
| ShuffledConcept/12 | 0.2461 | 0.7484 | — |
| ShuffledConcept/4 | 0.1172 | 0.8256 | — |
| ShuffledConcept/8 | 0.2153 | 0.7701 | — |
| ShuffledConcept_tuned | 0.2420 | 0.7497 | — |
| locked/paired/0 | 0.3902 | 0.6508 | — |
| locked/paired/0.1 | 0.3909 | 0.6511 | — |
| locked/paired/0.25 | 0.3914 | 0.6518 | — |
| locked/paired/0.5 | 0.3911 | 0.6531 | — |
| locked/paired/0.75 | 0.3898 | 0.6556 | — |
| locked/paired/1 | 0.3882 | 0.6586 | — |
| locked/remove/concept | 0.3875 | 0.6553 | — |
| locked/remove/random0 | 0.3837 | 0.6555 | — |
| locked/remove/random1 | 0.3848 | 0.6547 | — |
| locked/remove/random2 | 0.3869 | 0.6531 | — |
| locked/restore/concept | 0.3898 | 0.6561 | — |
| locked/restore/random0 | 0.3910 | 0.6561 | — |
| locked/restore/random1 | 0.3905 | 0.6558 | — |
| locked/restore/random2 | 0.3865 | 0.6586 | — |
| locked/shuffled/0 | 0.3902 | 0.6508 | — |
| locked/shuffled/0.1 | 0.3916 | 0.6496 | — |
| locked/shuffled/0.25 | 0.3932 | 0.6484 | — |
| locked/shuffled/0.5 | 0.3942 | 0.6473 | — |
| locked/shuffled/0.75 | 0.3939 | 0.6476 | — |
| locked/shuffled/1 | 0.3938 | 0.6477 | — |
| paired/0 | 0.3902 | 0.6508 | — |
| paired/0.1 | 0.3909 | 0.6511 | — |
| paired/0.25 | 0.3914 | 0.6518 | — |
| paired/0.5 | 0.3902 | 0.6521 | — |
| paired/0.75 | 0.3893 | 0.6539 | — |
| paired/1 | 0.3879 | 0.6564 | — |
| paired_tuned | 0.3887 | 0.6497 | — |
| remove/concept | 0.3875 | 0.6553 | — |
| remove/random0 | 0.3819 | 0.6561 | — |
| remove/random1 | 0.3794 | 0.6601 | — |
| remove/random2 | 0.3849 | 0.6538 | — |
| restore/concept | 0.3897 | 0.6539 | — |
| restore/random0 | 0.3906 | 0.6540 | — |
| restore/random1 | 0.3903 | 0.6536 | — |
| restore/random2 | 0.3859 | 0.6584 | — |
| shuffled/0 | 0.3902 | 0.6508 | — |
| shuffled/0.1 | 0.3916 | 0.6496 | — |
| shuffled/0.25 | 0.3932 | 0.6484 | — |
| shuffled/0.5 | 0.3942 | 0.6473 | — |
| shuffled/0.75 | 0.3894 | 0.6526 | — |
| shuffled/1 | 0.3865 | 0.6551 | — |
| shuffled_tuned | 0.3913 | 0.6522 | — |
| restore/random_mean | 0.3889 | 0.6554 | — |
| remove/random_mean | 0.3821 | 0.6567 | — |


<details>
<summary>原始协议（JSON，展开查看）</summary>

```json
{
  "cohort": "4b D4 matched union structure groups, A+B scoring, C eligible for training; same row partitions and item centroid features.",
  "concepts": "Ridge decoders in train standardized fold-local PCA coordinates, fixed regularization. Valid train coverage required; correlated concepts not unique axes. Full RDKit correlation is descriptive only, not used for selection.",
  "cca": "Regularized covariance whitening then cross-covariance SVD; paired and train row-permuted controls. Signs oriented by strongest S train chemical association. Report fold-local correlations averaged first across folds then seeds, ranks may exchange; not global direction IDs. No test labels fit directions.",
  "conditional": "Train ridge residualization, canonical score agreement controlling strongest shared train-selected concept; concept-specific score agreement and descriptor correlations controlling other eligible descriptors. Partial associations are regularized linear diagnostics, not causal attribution.",
  "alignment": "Frozen standardized S and F; F updated only in canonical decoder span toward S scores. λ=1 score equality by construction, not evidence of prediction value. All λ values independently nested KRR tuned; tuned family selects λ inside inner CV. Locked controls reuse unaligned SF hyperparameters selected in inner CV. Fixed structural-to-spectral weight beta, spectral median distance rescaled on train after intervention.",
  "stability": "80% training group subsamples, outer train PCA coordinate system fixed. Probe coefficient cosine and CCA subspace-angle cosine; conditional stability, not across independently fitted PCA bases.",
  "restoration": "Train-only choose eligible concept with largest normalized fixed-probe error increase under strong alignment. Restore original F component along its decoder direction; removal from original F. Same-rank random direction controls chosen by approximate train projected variance/update energy matching; log match discrepancy recorded. Does not use target label to choose direction; not a physical causal claim.",
  "compression": "Concept score projection from identical calibrated joint S/F features; fixed candidate ordering with train rank screening. Compare equal k PCA, whitened PCA and shuffled-label concept space; all KRR hyperparameters and tuned dimension selected in inner CV. FG+S full baseline separately tuned, no structure descriptors directly added to concept/PCA comparison.",
  "spectral": "Top 3 absolute coefficients per fold after backprojecting standardized FTIR probe to training interpolation grid. JSON aggregates locations into 100 cm^-1 bins; diagnostic, not verified vibrational peak assignment. Nearby locations may represent one band.",
  "limits": "Repeated seeds and folds correlated. Rare concepts excluded from decoding; no PID, no fine-tuning, no information-theoretic or mesoscale identification. No claim that an optimum is internal or that high alignment proves useful chemical information."
}
```

</details>


#### 37 | `4_latent_5b_2_property_relevant_shared_private_audit` — 完整 shared/private 性质相关性与 FTIR 反投影

- **脚本：** [`4_latent_5b_2_property_relevant_shared_private_audit.py`](latent_archive_sources/4_latent_5b_2_property_relevant_shared_private_audit.py)
- **结果：** [`4_latent_5b_2_co2_property_relevant_shared_private_audit.json`](latent_archive_sources/4_latent_5b_2_co2_property_relevant_shared_private_audit.json)
- **实验：** rCCA 共享方向与完整正交补；保留父模态距离校准，nested KRR；rank-matched PCA/random 对照；FTIR Ridge probe→PCA coefficient backprojection，条件融合 SG+PrivateF。
- **结论：** R²：S_shared 0.1401、S_private 0.3363；F_shared 0.1554、F_private 0.2584；Shared 0.2039、Both_private 0.3616、SF 0.3902；Shared+PS 0.3790、Shared+PF 0.3388。SG 0.4167→SG+PrivateF 0.4001，无条件增益。Carbonyl top3×25：1700 bin 69/75；25/25 基底验证。完整正交补不等于严格独有信息，且维数较大。
- **图/关键 panel：** Panel b：shared/residual property；i：官能团波数反投影。10a 直接复现锚点。


![4_latent_5b_2_property_relevant_shared_private_audit 原始结果图](4_latent_5b_2_outputs/4_latent_5b_2_co2_property_relevant_shared_private_audit.png)


**重点图解：** 本次重点发现对应 **Panel b**、**Panel i**、**完整补空间比较（字母未核验）**。**Panel b** 通过测试shared与完整正交private残差空间的CO₂效用，可以看出S_private 0.3363明显高于S_shared0.1401；**Panel i** 通过通过线性化学probe的系数反投影回FTIR波数网格，可以看出Carbonyl top3的75次位置中69次落在1700 cm⁻¹区间；反投影为模型敏感性而非因果谱峰；**完整补空间比较（字母未核验）** 通过检验SG加入private F的条件增益，可以看出0.4167→0.4001，无稳定条件收益。（本阶段历史记录没有保存原图 panel 字母，图组名称为内容定位，不对应未经核实的字母。）

[打开原始 PNG](latent_archive_sources/4_latent_5b_2_co2_property_relevant_shared_private_audit.png)


**原始数值摘录（JSON 字段 `metrics`；原字段含义，不同阶段不可直比）**

| Model/condition | R² | MAE | Skill |
|---|---:|---:|---:|
| Both_private | 0.3616 | 0.6648 | — |
| F | 0.3163 | 0.6758 | — |
| FG | 0.3688 | 0.6114 | — |
| F_private | 0.2584 | 0.7120 | — |
| F_shared | 0.1554 | 0.7735 | — |
| PCA_private | 0.3024 | 0.6699 | — |
| PCA_shared | 0.2932 | 0.7269 | — |
| Random1_private | 0.3704 | 0.6648 | — |
| Random1_shared | 0.1872 | 0.7836 | — |
| Random2_private | 0.3806 | 0.6517 | — |
| Random2_shared | 0.1906 | 0.7741 | — |
| Random3_private | 0.3755 | 0.6550 | — |
| Random3_shared | 0.1646 | 0.7876 | — |
| Random_private_mean | 0.3755 | 0.6572 | — |
| Random_shared_mean | 0.1808 | 0.7818 | — |
| ReconstructedSF | 0.3902 | 0.6508 | — |
| S | 0.3473 | 0.7041 | — |
| SF | 0.3902 | 0.6508 | — |
| SG+FullF | 0.3950 | 0.6310 | — |
| SG+PCAprivateF | 0.3981 | 0.6317 | — |
| SG+PrivateF | 0.4001 | 0.6271 | — |
| SG+Random1privateF | 0.3948 | 0.6333 | — |
| SG+Random2privateF | 0.4007 | 0.6252 | — |
| SG+Random3privateF | 0.3907 | 0.6342 | — |
| SG+RandomprivateF_mean | 0.3954 | 0.6309 | — |
| SG+SharedF | 0.3917 | 0.6412 | — |
| SGF_fixed | 0.3984 | 0.6306 | — |
| SG_gate | 0.3986 | 0.6294 | — |
| SG_tuned | 0.4167 | 0.6260 | — |
| S_private | 0.3363 | 0.7137 | — |
| S_shared | 0.1401 | 0.8210 | — |
| Shared | 0.2039 | 0.7582 | — |
| Shared_plus_Fprivate | 0.3388 | 0.6758 | — |
| Shared_plus_Sprivate | 0.3790 | 0.6744 | — |


<details>
<summary>原始协议（JSON，展开查看）</summary>

```json
{
  "cohort": "Same 4b D4 matched union groups and trusted A+B evaluation as 5b_1; C eligible for training; identical item centroids, outer and inner split seeds.",
  "baseline": "Exact 5b_1 S0/F0/G0 median-distance calibration; beta fixed for SF. SG tuned with original FG weight grid. SGF_fixed reproduces original fixed 0.45/0.30/0.25 weights. Reference hashes and baseline scores checked against 5b_1 when provided.",
  "decomposition": "Regularized CCA on standardized calibrated S/F blocks. Map linear functionals into calibrated coordinates before orthonormal QR; orthogonal complementary coordinates; Raw squared distances reconstruct each block and full SF. Detect the upstream distance metric and its train-fitted scalar separately for each parent S/F/SF, verify on both train and held-out coordinates, then apply the parent convention to projected distances. Do not independently renormalize decomposed blocks. Full reconstructed SF uses locked original SF hyperparameters. Shared contains both modality projections (not consensus average). Residual is operational linear complement, not independent information.",
  "controls": "Separate train-only PCA leading subspaces and random orthonormal spans with same rank in each modality; complements match residual dimension. Random replicates separately nested tuned then average metrics per seed, never choose best outer-test replicate. Not variance-matched controls.",
  "conditional": "Nested tune FG weight, strictly positive F weight, gamma and alpha for SG+each F variant. F variants: full, shared, residual, PCA complement, random complement. SG_gate selects between no FTIR and CCA residual FTIR in inner CV. Baseline SG is independently nested tuned. SG retains the upstream weighted-distance convention; conditional fusion uses a weighted sum of SG and parent-calibrated F distances. F blocks inherit parent calibration; realized distance contribution may differ by variance.",
  "prediction": "Outer trusted item OOF R2/MAE/RMSE for each seed; paired deltas and positive counts. Reconstructed SF predictions asserted with locked original SF hyperparameters. No outer test label drives model selection.",
  "geometry": "Nearest training item in selected fold-local calibrated distance, absolute log10 property gap, cliff threshold >=1. Aggregated per trusted test item per seed (not equal-fold averaging). Target used for reporting only.",
  "chemistry": "Same Ridge probe alpha and eligible concept masks as 5b_1; standardize each subspace within training fold; report OOF descriptor decoding R2. Orthogonal coordinate basis is not necessarily unique. Residual cross-modal CCA refitted on train residual, evaluated held out; residual association does not imply independence.",
  "spectral": "Refit FTIR PCA on training aggregate spectra and verify standardized transformed train coordinates agree up to component signs with features used by chemical probes. Only verified folds backproject standardized probe coefficients; count top three absolute grid coefficients into 100 cm-1 bins, normalize by three times eligible verified fold count per concept. No peak identification, sign or causal attribution.",
  "limits": "Repeated seed splits share samples. No IID significance claims, strict PID, physical mesoscale identification, fine-tuning, or causal effects. Positive conditional gain measures model/protocol-specific predictive utility; a null result does not establish absence of information."
}
```

</details>


#### 38 | `4_latent_6a_dual_modal_semantic_probe` — 双模态化学语义探测

- **脚本：** [`4_latent_6a_dual_modal_semantic_probe.py`](latent_archive_sources/4_latent_6a_dual_modal_semantic_probe.py)
- **结果：** [`4_latent_6a_co2_dual_modal_semantic_probe.json`](latent_archive_sources/4_latent_6a_co2_dual_modal_semantic_probe.json)
- **实验：** 相同 35 个 RDKit 概念监督两独立冻结表示 Ridge probe；Gaussian/随机投影对照，组 bootstrap 比较同概念优势。
- **结论：** macro chemical R²：S 0.600、F 0.468；S 偏 aromatic/ring/topology，F 偏 C=O/ester/amide/HBD。两空间含共同及差异语义；可解码不代表因果或独有。
- **图/关键 panel：** Panel a：chemical decoding；e：paired concept advantage。


![4_latent_6a_dual_modal_semantic_probe 原始结果图](4_latent_6a_outputs/4_latent_6a_co2_dual_modal_semantic_probe.png)


**重点图解：** 本次重点发现对应 **Panel a**、**Panel e**。**Panel a** 通过分化学概念对S和F执行分组探针，可以看出macro chemical R²：S0.600、F0.468；**Panel e** 通过比较同一化学概念在两模态的held-out优势，可以看出S偏环/芳香/拓扑，F偏C=O/ester/amide/HBD，不能推出独有因果来源。

[打开原始 PNG](latent_archive_sources/4_latent_6a_co2_dual_modal_semantic_probe.png)


**原始数值摘录（JSON 字段 `macro_metrics`；原字段含义，不同阶段不可直比）**

| Model/condition | R² | MAE | Skill |
|---|---:|---:|---:|
| S | 0.6000 | — | — |
| F | 0.4683 | — | — |
| S_noise | -0.3735 | — | — |
| F_noise | -0.2525 | — | — |
| F_rp | 0.3541 | — | — |
| Mean | -0.0227 | — | — |


<details>
<summary>原始协议（JSON，展开查看）</summary>

```json
{
  "cohort": "Reuse 4b D4 item features, union grouping, same outer splits; all eligible training items, trusted A+B test items. CO2 is cohort designation only, not a probe target. Frozen upstream structure features S and PCA FTIR F.",
  "probe": "Fixed Ridge alpha 10 by default, common standardization fit on outer train. Predict original counts/descriptors; separate Ridge scores trained on SMARTS presence (count > EPS). First len(SMARTS) descriptor ordering follows 5b_2. No outer tuning. Binary scores not calibrated probabilities.",
  "eligibility": "Train mask follows 5b_2: variation, sufficient positives, sufficient negatives for SMARTS. OOF metrics require support and variance in pooled trusted items. Same concept-specific mask across models. R2 is unbounded below; heatmap clips to [-1,1], JSON retains raw values. Macro averages eligible concepts equally and seed SD is descriptive.",
  "controls": "Independent Gaussian item features of matched dimensions, raw FTIR random orthonormal projections of matched rank, plus fold train mean / prevalence. Random controls averaged at metric level across replicates, not ensembling or choosing the best. Optional random Transformer and Morgan arrays require external provenance; train-only PCA if dimension exceeds S. A Gaussian control is not a randomly initialized encoder.",
  "geometry": "Linear CKA and Spearman RSA on standardized held-out union-group centroids, no pooling across inconsistent fold coordinate bases. Same test groups and per-fold shuffled pairing null; summary equal-fold then equal-seed mean. Chemical geometry uses train-standardized eligible descriptors; no probe is used for CKA/RSA. Shuffle 95% is averaged foldwise null quantile, not an inferential threshold for aggregate. CKA finite-sample bias not eliminated.",
  "bootstrap": "Paired union-group resampling of fixed OOF residuals, common group draws across seeds and models. Per-concept R2 and macro delta percentile interval; skips draws with insufficient variation/support. Conditional on fitted models/partitions, not full retraining or independent trials; no multiple-comparison adjusted significance. Random controls have per-replicate bootstrap contrasts.",
  "spectral": "Train raw grid, aggregate item spectra; verify both train and test FTIR PCA scores up to component sign/scale/offset before constructing random projection control. Failure stops rather than mixing representations.",
  "limits": "Decoding establishes accessible information, not causal chemical explanation. Shared decoding and CKA/RSA do not establish identical concepts. No structure-to-spectrum mapping or CO2 property optimization in 6a. Without random encoder matched control, no attribution to pretraining specifically. RDKit semantics depend on upstream structure annotation fidelity."
}
```

</details>


#### 39 | `4_latent_6b_chemical_semantic_alignment` — 潜空间几何的化学归因

- **脚本：** [`4_latent_6b_chemical_semantic_alignment.py`](latent_archive_sources/4_latent_6b_chemical_semantic_alignment.py)
- **结果：** [`4_latent_6b_co2_chemical_semantic_alignment.json`](latent_archive_sources/4_latent_6b_co2_chemical_semantic_alignment.json)
- **实验：** 训练折 C→S/F；比较原始与 residual CKA/RSA excess；打乱/Gaussian 对照；控制其余 RDKit 概念后分析六类概念族的几何贡献。
- **结论：** RSA excess 0.3254→0.3854；Carbonyl conditional ΔCKA 0.0134、ΔRSA 0.0226。显式概念无法完全解释几何关联；Aromatic 解码优势不等于对几何的强贡献。
- **图/关键 panel：** Panel g：残余几何；j：conditional family ablation。


![4_latent_6b_chemical_semantic_alignment 原始结果图](4_latent_6b_outputs/4_latent_6b_co2_chemical_semantic_alignment.png)


**重点图解：** 本次重点发现对应 **Panel g**、**Panel j**。**Panel g** 通过在控制显式化学概念后重新估算几何关联，可以看出几何关联仍有剩余，语义解码不足以完整解释潜空间；**Panel j** 通过按概念族执行条件删减消融，可以看出carbonyl conditional ΔCKA约0.0134、ΔRSA约0.0226。

[打开原始 PNG](latent_archive_sources/4_latent_6b_co2_chemical_semantic_alignment.png)



<details>
<summary>原始协议（JSON，展开查看）</summary>

```json
{
  "cohort": "Identical 6a data and fold-local features, item Ridge probes and masks; A+B trusted test items, all eligible train items. No property labels for fitting.",
  "concept_alignment": "Pool held-out predictions in original descriptor units within each seed; aggregate by union group, using common 6a concept eligibility and score support across S/F. Pearson pairwise complete correlations; full matrices and counts in JSON. True C uses same mask. Error S_F correlates prediction minus true descriptor, not conditional independence. Shuffle whole held-out group rows across pooled OOF; mean signed and absolute null correlation. Shared targets naturally induce diagonal agreement; not evidence of spontaneous alignment.",
  "bootstrap": "Same global union-group draws across seeds, resample fixed OOF group predictions; percentile intervals for same-concept Pearson r. Conditional on fitted models, no retraining or multiplicity correction. Geometry and family panels show descriptive seed SD only.",
  "decomposition": "Fold-train item standardization as 6a, then equal-weight union-group centroids; fit Ridge C→S/F on TRAIN group centroids using train-eligible descriptors. Test predictions + residual exactly reconstruct test Z. True held-out C is used for diagnostic residualization only, not deployable prediction. Skill = 1 - held-out SSE / SSE of training latent mean. No residual rescaling, no orthogonality or independence assumed.",
  "geometry": "Within-fold CKA and Spearman RSA on trusted group centroids with common test permutations for all blocks; calculate null mean, 95th percentile, and excess (observed minus own null mean). Raw geometry matches 6a; null draws differ. Excess is descriptive bias calibration, not unbiased CKA. Equal fold then seed means; per-fold permutation p values are descriptive, unadjusted and non-independent. Paired drops computed before aggregation. Cross terms included in JSON only.",
  "controls": "Permute train and held-out C jointly across group rows separately, same permuted C for both modalities; preserves covariate distribution and destroys pairing. Independent Gaussian covariates with same column count, train-standardized, shared between modalities. Average metrics over independent control replicates, not best replicate. These control shared-input and dimensional artifacts but are not effective-rank matched. Explained-block alignment can be high even for null C because both maps use same covariates.",
  "families": "Prespecified disjoint descriptor families, eligibility train-local. Marginal = raw alignment minus residual after removing family alone. Conditional = residual after other families minus residual after all families. Same folds, ridge penalty, and null calibration. Drops not additive or causal; correlated concepts and regularization affect attribution. No family selected based on test outcome.",
  "retrieval": "Within held-out fold, compare paired S/F decoded concepts in training descriptor standardized units with equal weights; group-centroid squared Euclidean, fractional tie-aware R@1/R@5, mean rank. True-C self-match is a chemistry reference, not deployable upper bound. Shuffle candidate pairing; retrieval only within fold, not full-dataset identity or prospective performance.",
  "limits": "No proof of causality, strict information decomposition, pretraining-specific contribution or physical spectral grounding. Correlations may reflect polymer-family composition. No translator or wavenumber claims; intended for 6c design after results."
}
```

</details>


#### 40 | `4_latent_6c_cross_modal_spectral_grounding` — 跨模态光谱语义验证

- **脚本：** [`4_latent_6c_cross_modal_spectral_grounding.py`](latent_archive_sources/4_latent_6c_cross_modal_spectral_grounding.py)
- **结果：** [`4_latent_6c_co2_cross_modal_spectral_grounding.json`](latent_archive_sources/4_latent_6c_co2_cross_modal_spectral_grounding.json)
- **实验：** 训练折独立 S32→F24 Ridge translator（无 RDKit/CO2）；计算 RDKit 关联方向 d_S，乘 translator 和实际 inverse-PCA Jacobian；A 直接谱 probe、B 跨模态预测响应、C held-out 实测谱关联，随机方向/窗口/配对控制。
- **结论：** processed-spectrum skill C 0.3582、S 0.1387、C+Sres 0.2492；B 目标能量富集 C=O 13.26×、amide 11.46×、aromatic 0.35×。局部语义证据不等于全局重建好；响应斜率不是因果干预，富集不是吸收强度倍数。
- **图/关键 panel：** Panel c：global spectrum skill；e–h 三路径；j：band enrichment；k：条件一致性。


![4_latent_6c_cross_modal_spectral_grounding 原始结果图](4_latent_6c_outputs/4_latent_6c_co2_cross_modal_spectral_grounding.png)


**重点图解：** 本次重点发现对应 **Panel c**、**Panel j**、**Panel k**。**Panel c** 通过cross-fit预测原始处理光谱并计算全谱skill，可以看出C 0.3582，S 0.1387，C+Sres 0.2492；**Panel j** 通过将预测谱方向映射至官能团特征波段并估算能量富集，可以看出C=O约13.26×、amide约11.46×，富集不是吸光度倍数；**Panel k** 通过比较独立统计路径的光谱关联一致性，可以看出概念相关的局部谱带得到一定印证，但不是物理干预证据。

[打开原始 PNG](latent_archive_sources/4_latent_6c_co2_cross_modal_spectral_grounding.png)



<details>
<summary>原始协议（JSON，展开查看）</summary>

```json
{
  "cohort": "Same 4b D4 union groups and outer seeds as 6a/6b; all eligible training items, trusted A+B test items only. Exact item-level S/F probes reproduced for reference. Translator and contrast fit on group centroids to avoid disproportionate replicate weight. Frozen upstream S; no CO2 labels used.",
  "PCA_contract": "Use upstream grid/resample/agg/PCA, verify both train and test coordinates against F used by 6a up to per-component sign/scale/offset. Actual inverse_transform and transform Jacobian account for affine transforms and whitening. Grid sorted for quadrature/plot only. Raw spectra means upstream processed/resampled spectra, not guaranteed original absorbance.",
  "translator": "Fixed alpha ridge on train-standardized S/F, paired train groups only. S never uses RDKit or CO2. C and SC use eligible standardized RDKit descriptors, SC concatenates standardized blocks without dimension balancing. C+Sres fits C-to-F baseline and adds prediction from S residualized against C, trained on F residual to same C baseline. ShuffleS / C+ShuffleRes permute training group rows only; metrics average replicate losses (not predictions). No outer-test hyperparameter selection.",
  "metrics": "Group OOF skill = 1 - pooled squared loss / pooled train-group-mean baseline loss; standardized PCA coordinates, native inverse-coordinate norm weighting, and quadrature-weighted processed-spectrum MSE (actual train-group raw spectrum mean for spectrum baseline, train-group PCA mean for latent baselines); per-seed ratios, equal seed mean/SD. PCA oracle uses held-out measured scores, not deployable. It is a reconstruction reference, not an absolute upper bound for quadrature-weighted error. Conditional group bootstrap reuses fixed fitted predictions and same group draws across seeds; not independent repetitions or retraining CI. Reconstruction example picked by S proximity to train centroid, not model error.",
  "paths": "A marginal = direct item-level spectral Ridge probe raw-input derivative; conditional = train-group Ridge probe of residualized standardized concept on nuisance-residualized F, then original F-to-spectrum derivative. A is a sensitivity covector, not predicted intensity. B = standardized concept-associated train-group S displacement (centered slope) times independent S-to-F ridge matrix and actual PCA inverse derivative. C = held-out group spectrum slope on same concept, with nuisance regressions fit only on train groups. B_test = slope of independently predicted spectra after train nuisance removal on held-out concept; diagnostic only. B/C compare signed cosine; A/B and A/C compare absolute envelope cosine, not causal equivalence. No label-based selection of test samples other than fixed support criteria.",
  "conditional": "For each concept nuisance columns are all other train-eligible descriptors; marginal uses none. Ridge residualization may not fully remove correlated concepts. Check train residual variance ratio; skip near-degenerate concepts; require held-out support for C and B_test. B and C are not causal contrasts, especially nested carbonyl/ester/amide labels. Report valid fold counts and effect magnitude. Marginal/conditional summary curves may have differing valid fold sets; panel k and paired_BC_cosine use only folds valid in both modes.",
  "windows": "Prespecified illustrative band windows, not fitted to spectra; no distinct bands assigned to HBD/rotatable fraction. Fractional grid-cell quadrature inside union of windows, report domain coverage. Enrichment = squared attribution energy fraction / band width fraction. Randomly shift the entire clipped band union within observed range, preserving widths and relative separations. Random direction control matches Euclidean norm in standardized S space, not covariance; shuffled translator uses random training pairing. Fold-wise tails and exceedances descriptive, not pooled significance tests; no multiple-comparison correction. Narrow/overlapping or uncovered windows cannot establish unique group identity.",
  "curves": "Plot signed fold RMS-normalized curves and mean absolute magnitude, interpolated to common grid intersection for visualization only; no use in fitting or fold metrics. Path A and B/C have different units and meanings; signs not compared for A. Mean may cancel variable sign; JSON includes absolute envelopes and seed SD. Curves are associations in processed spectral coordinates, not measured interventions.",
  "limits": "Exploratory anchors selected using same cohort 6a/6b results. No independent external cohort validation. Group labels and RDKit fidelity depend on upstream annotation; no pretraining-specific advantage without architecture-matched random encoder/Morgan control. No claim of causal effects, full chemical equivalence, unique spectral band attribution, or physical microstructure."
}
```

</details>


#### 41 | `4_latent_7a_task_specific_latent_sensitivity` — 多气体任务特异性 latent sensitivity

- **脚本：** [`4_latent_7a_task_specific_latent_sensitivity.py`](latent_archive_sources/4_latent_7a_task_specific_latent_sensitivity.py)
- **结果：** [`4_latent_7a_multi_gas_task_specific_latent_sensitivity.json`](latent_archive_sources/4_latent_7a_multi_gas_task_specific_latent_sensitivity.json)
- **实验：** 按 union group 取等权 centroid；六气体完整 A+B cohort；固定 alpha 独立线性回归、跨任务方向迁移/打乱/随机控制及 FTIR 回投。
- **结论：** full fixed Ridge skill（CO2/H2/He/O2/N2/CH4）：S 0.219/0.228/0.093/0.243/0.150/0.222；F 0.406/0.399/0.320/0.428/0.371/0.381；C 0.388/0.427/0.303/0.418/0.381/0.406。不同气体的方向与可利用信息需分开看。
- **图/关键 panel：** 完整多 panel 图；具体面板标签以原 PNG 为准。


![4_latent_7a_task_specific_latent_sensitivity 原始结果图](4_latent_7a_outputs/4_latent_7a_multi_gas_task_specific_latent_sensitivity.png)


**重点图解：** 本次重点发现对应 **多气体任务敏感性图组（字母未核验）**、**气体相关方向图组（字母未核验）**。**多气体任务敏感性图组（字母未核验）** 通过以同一S/F/C冻结表示分别预测六气体，可以看出S对He skill仅0.093而F对He0.320，任务信息读取差异明显；**气体相关方向图组（字母未核验）** 通过比较不同气体在潜空间中对应的敏感性，可以看出不能把某一气体方向的预测效用外推至所有气体。（本阶段历史记录没有保存原图 panel 字母，图组名称为内容定位，不对应未经核实的字母。）

[打开原始 PNG](latent_archive_sources/4_latent_7a_multi_gas_task_specific_latent_sensitivity.png)



<details>
<summary>原始协议（JSON，展开查看）</summary>

```json
{
  "cohort": "4b D4 CO2 annotation cohort subset; all requested gases positive finite in original Dataset.csv, trusted A+B only for both train/test. No imputation. Group split uses union structure IDs. Fold-local PCA on common items only. Equal-weight group centroid inputs and mean log10 targets; group means are synthetic aggregates of any multiple matched items, not new experimental measurements. Overall scope conditional on CO2-audited cohort and complete cases.",
  "model": "Independent single-target Ridge (multioutput implementation is algebraically independent), fixed alpha shared across gases and representations; group train coordinate and target z-scaling; alternatives 1/100 fixed sensitivity checks, not selected. R2-like OOF skill against fold train group mean, pooled per seed. No joint neural multitask training or alignment. Fixed alpha is diagnostic, not a tuned performance ceiling.",
  "directions": "Signed cosine on train-standardized axes within same outer fold, no cross-fold PCA axis averaging. Split-half fits use disjoint halves of train groups in same outer-train coordinate basis and target scaling, compare same vs other gas; descriptive stability, not independent replication. Direction coefficient is a model sensitivity covector. Magnitude depends on scaling/regularization, and direction comparison does not imply causal transport mechanism.",
  "cross_task": "Each source gas Ridge coefficient normalized to unit length defines rank-1 projection. Standardize each projected score using outer-train mean/SD, then fit independent target Ridge readout from projected outer training features; test using same groups. Native-minus-cross skill (positive means native better), full skill and random matched rank/source-label shuffled controls. All source and target task fits use training labels only. No test target used as feature.",
  "controls": "Shared joint permutation of gas label rows preserves inter-gas covariance; shuffled full fit and shuffled-source direction (target readout still fit with real outer-training target). Random rank-1 direction controls averaged at loss level; no best-replicate selection. Bootstrap common group counts across seeds on fixed OOF losses, conditional interval, not retraining or multiple-testing-adjusted inference.",
  "chemistry": "RDKit eligible columns chosen on train items and train group variance only. Marginal concept-associated direction through standardized S/F/C (slope) dotted with gas coefficient, result in SD target per SD concept. Not conditionally isolated or causal. RDKit direct coefficient uses standardized groups; unavailable descriptors are recorded as null, not zero. Sensitivity energies in fold-local coordinates only. PC rank energy plots aggregate variance-order indices, not common aligned PCA axes; they are descriptive, not fixed latent feature identities.",
  "FTIR": "6c validated train-only PCA derivative, plus group-scale derivative correction, checked numerically against predictions. Signed sensitivity per processed spectral coordinate, fold RMS normalized for plot; not predicted spectra nor peak intensities. Mean signed curve may cancel; absolute envelope and raw derivatives in JSON. No supervised axis selected using test labels.",
  "limits": "No inference about pretraining-specific advantage without random encoder/Morgan controls. Gas condition comparability not independently established; no diffusion/solubility mechanism or causal claim. Distinct task direction estimates may reflect label noise, correlated labels or weak predictions. Do not interpret direction differences as strong evidence without held-out skill, stability and functional cross-task gaps. No selectivity targets by default."
}
```

</details>


#### 42 | `4_latent_7a_2_common_specific_property_decomposition` — 共同与特异性质任务分解

- **脚本：** [`4_latent_7a_2_common_specific_property_decomposition.py`](latent_archive_sources/4_latent_7a_2_common_specific_property_decomposition.py)
- **结果：** [`4_latent_7a_2_common_specific_property_decomposition.json`](latent_archive_sources/4_latent_7a_2_common_specific_property_decomposition.json)
- **实验：** 六个 log10 gas 在训练折标准化、PCA PC1 公共趋势、六 residual target 和六 log-ratio 共 19 任务；严格验证分解重建及光谱链式法则。
- **结论：** 固定 full Ridge：Common skill S/F/C 0.214/0.402/0.423；res CO2 −0.228/0.067/−0.146；res CH4 0.295/0.338/0.293。共同与残差任务可预测性不同；数据库 log-ratio 并非同条件实测 selectivity。
- **图/关键 panel：** 完整多 panel 图；具体面板标签以原 PNG 为准。


![4_latent_7a_2_common_specific_property_decomposition 原始结果图](4_latent_7a_2_outputs/4_latent_7a_2_common_specific_property_decomposition.png)


**重点图解：** 本次重点发现对应 **共同性质PC图组（字母未核验）**、**残差性质图组（字母未核验）**。**共同性质PC图组（字母未核验）** 通过对六气体标签在训练折中提取共同主成分，可以看出common skill S/F/C约0.214/0.402/0.423；**残差性质图组（字母未核验）** 通过对CO₂与CH₄的任务特异residual分别回归，可以看出resCO₂ S仅−0.228而resCH₄ S约0.295；数据库log-ratio不等于同条件selectivity。（本阶段历史记录没有保存原图 panel 字母，图组名称为内容定位，不对应未经核实的字母。）

[打开原始 PNG](latent_archive_sources/4_latent_7a_2_common_specific_property_decomposition.png)



<details>
<summary>原始协议（JSON，展开查看）</summary>

```json
{
  "cohort": "Same 7a complete trusted A+B items, union group split, equal-weight group centroids. Group targets are means of log10 permeability (log geometric mean).",
  "targets": "Train-group z-score gas labels; train-only PCA PC1 positive sum loading sign; common score q=Z v; residual in log10 units = (Z-q v^T)*train gas SD. Test targets use frozen transform on true test labels for scoring ONLY. q is fold-specific, not a universal measured property. Residual targets have linear dependency and are not independent gas mechanisms.",
  "ratios": "Predeclared log10 P_A-log10 P_B, from group means. Database permeability-ratio contrasts only; measurement condition/material state comparability unverified. Not a claim of measured mixed-gas selectivity.",
  "models": "Fixed Ridge alpha=10, standardized train-group features and each target, raw gas baseline matched to 7a when present. Robust alpha alternatives fixed, not selected on test. Linear fits with same alpha must reconstruct raw gas predictions from common+residual, and ratios equal differences in raw predictions (verified); decomposition alone cannot improve these models.",
  "controls": "Joint row shuffle of all targets retains inter-task covariance; common1 is rank-1 direction learned from PC1, target-specific scalar readout; orthogonal projects out common coefficient direction in train-standardized feature coordinates before fitting full residual model (not a statistical independence guarantee); random1 is averaged random rank-1 matched control. Residual cross transfer uses residual source ridge direction and target readout; native rank-1 is not evidence of dimensionality.",
  "scoring": "OOF skill=1-SSE/SSE against fold train target mean, per seed pooled over groups. Residual skill denominators are much smaller than raw; do not compare as absolute errors. Residual targets are fold-dependent, same folds and targets across modalities. Paired group bootstrap conditional on fixed OOF, not retraining; seeds reused; exploratory multiple comparisons not corrected.",
  "direction": "Compare within same fold standardized axes. Split-half fits use shared outer-train feature/target basis and outer-train property definition; conditional stability and not independent replication. Chemical response is marginal linear association with standardized RDKit concept, not causal. RDKit ineligible columns null. FTIR coefficients use validated chain-rule Jacobian, RMS normalization for visualization; not spectral intensity or mechanism. Raw and residual direction cosines not independent; residuals have algebraic constraints. No claim of pretraining-specific benefit.",
  "compact_json": "Six-decimal aggregate summaries; no raw OOF, per-fold full direction vectors or spectral curves; 400 point mean spectral curves, aggregate matrices and minimal fold audit. Per-seed summaries retained for key metrics; JSON not sufficient to recompute all bootstrap CIs."
}
```

</details>


#### 43 | `4_latent_7a_3_information_accessibility_audit` — 信息可访问性诊断

- **脚本：** [`4_latent_7a_3_information_accessibility_audit.py`](latent_archive_sources/4_latent_7a_3_information_accessibility_audit.py)
- **结果：** [`4_latent_7a_3_information_accessibility_audit.json`](latent_archive_sources/4_latent_7a_3_information_accessibility_audit.json)
- **实验：** 针对上述 19 任务，比较 nested Ridge、二次核、RBF/非线性、CatBoost 等，rank sweep、样本量学习曲线和 task-signal；匹配组。
- **结论：** 例如 nested Ridge skill（CO2）S/F/C 0.237/0.399/0.313，res CO2 −0.032/0.077/−0.193；低线性分数与“没有信息”不能画等号，非线性和样本效率需单独比较。
- **图/关键 panel：** 完整多 panel 图；具体面板标签以原 PNG 为准。


![4_latent_7a_3_information_accessibility_audit 原始结果图](4_latent_7a_3_outputs/4_latent_7a_3_information_accessibility_audit.png)


**重点图解：** 本次重点发现对应 **嵌套信息可访问性图组（字母未核验）**、**弱线性表现解释图组（字母未核验）**。**嵌套信息可访问性图组（字母未核验）** 通过针对原始、共同与残差任务执行nested Ridge，可以看出CO₂ S/F/C skill约0.237/0.399/0.313；**弱线性表现解释图组（字母未核验）** 通过比较resCO₂在不同视图中的可访问性，可以看出S仅−0.032，不能由低线性分数证明潜空间完全没有信息。（本阶段历史记录没有保存原图 panel 字母，图组名称为内容定位，不对应未经核实的字母。）

[打开原始 PNG](latent_archive_sources/4_latent_7a_3_information_accessibility_audit.png)



<details>
<summary>原始协议（JSON，展开查看）</summary>

```json
{
  "cohort": "Same 7a_2 complete trusted A+B cohort, union groups and group means of log10 permeability. Same splits across all models / tasks.",
  "targets": "Six raw, fold-local common PC1, six fold-local residual gas tasks, six database log-ratio contrasts by default. No test labels as features. Ratios not verified experimental selectivities.",
  "models": "Nested CV separately selects each model/representation/task hyperparameter on inner validation. Input and target transforms are fit again inside every inner split. Ridge alpha grid .1 to 1000, quadratic centered kernel (1+xz/d)^2, RBF centered exp(-gamma*distance^2/d). CatBoost optional, same 4 focal targets only; different grids/model families are not a mathematical hierarchy. Fixed Ridge alpha10 and joint-label permutation fixed Ridge controls.",
  "learning": "One shared group subsample per size per outer fold, nested tuning + train-only feature preprocessing. Six raw heads then property transform defined by outer train for evaluation only (no actual outer test gas as input); same construction at full size. Subset rank capped by group/item support and may change, so curve is end-to-end pipeline sample efficiency not fixed-dimensional estimation. Missing sizes not extrapolated. Inner fold count differs from full when configured. No outer test-based threshold selection.",
  "task_signal": "Train standardized feature SVD; signal = squared projection onto left singular vectors / total centered target energy. Includes sampling noise; joint row shuffle diagnostic. Effective rank and k80 describe projected energy conditional on nonzero total, not retained total information; support varies by fold. Near-degenerate eigenvectors can rotate.",
  "rank": "PCA covariance eigenbasis vs PLS1 Krylov basis vs same-rank random orthonormal directions; all trained locally, identical Ridge alpha grid selected within nested CV, random loss averaged not ensemble. k90 is smallest tested rank attaining >=90% of tuned full INNER skill when full inner skill >.05; unavailable marked null, no outer optimization. Plot shows selection frequency among eligible folds, selected held-out skill only when all folds selected. No intrinsic information-volume claim. PLS and PCA rank not comparable to tautological native Ridge rank1.",
  "inference": "OOF skill relative to each fold training target mean; seed averages and SD descriptive. Paired group bootstrap conditional on fitted OOF and partitions; multiple comparisons exploratory. Relative scores of different variance targets do not quantify absolute error. No attribution to pretraining without independent controls.",
  "compact": "No per-fold vectors, embeddings, OOF losses or predictions saved. Aggregate summaries, selected parameter counts, group audit and per-seed prediction metrics only. Not sufficient to reconstruct all bootstrap draws."
}
```

</details>


#### 44 | `4_latent_8a_spectral_residual_property_prediction` — 结构可预测谱与真实谱残差的性质增量

- **脚本：** [`4_latent_8a_spectral_residual_property_prediction.py`](latent_archive_sources/4_latent_8a_spectral_residual_property_prediction.py)
- **结果：** [`4_latent_8a_spectral_residual_property_prediction.json`](latent_archive_sources/4_latent_8a_spectral_residual_property_prediction.json)
- **实验：** C 或 S→F translator，nested parent/child crossfit；预测谱、真实谱–预测谱、原始 F、metadata 与 C/S 条件融合；19 任务。
- **结论：** processed-spectrum skill C 0.3399、S 0.1539、PCA oracle 0.8394；谱 residual 未显示稳定超过结构/实测谱基线的增益。映射误差、缺失物理状态与噪声混合于 residual。
- **图/关键 panel：** 完整多 panel 图；具体面板标签以原 PNG 为准。


![4_latent_8a_spectral_residual_property_prediction 原始结果图](4_latent_8a_outputs/4_latent_8a_spectral_residual_property_prediction.png)


**重点图解：** 本次重点发现对应 **光谱translator与残差图组（字母未核验）**、**残差增量性质图组（字母未核验）**。**光谱translator与残差图组（字母未核验）** 通过交叉拟合结构→FTIR映射并分离可预测谱与残差谱，可以看出C全谱恢复0.3399、S0.1539，仍存在较大未解释部分；**残差增量性质图组（字母未核验）** 通过比较结构、实测谱与预测光谱残差的组合，可以看出残差未稳定增加CO₂预测能力，无法区分样本状态与测量噪声。（本阶段历史记录没有保存原图 panel 字母，图组名称为内容定位，不对应未经核实的字母。）

[打开原始 PNG](latent_archive_sources/4_latent_8a_spectral_residual_property_prediction.png)



<details>
<summary>原始协议（JSON，展开查看）</summary>

```json
{
  "cohort": "Same complete trusted A+B cohort and restricted-row union-group splits as 7a_2/7a_3. Group averages of item log10 labels; test property labels never input. All 19 tasks by default; CO2 primary, remaining exploratory.",
  "spectral": "Fixed alpha=10 default translator on paired group-standardized polymer or RDKit and FTIR PCA scores. Parent train spectral basis only; actual inverse transform verified via 6c. Every parent (inner or outer) training group gets a prediction from a separate grouped crossfit child with its own PCA/descriptor mask/grid; outer/inner validation gets prediction from whole parent training fit. Child spectra interpolated onto parent train grid, endpoint clipping <=5% and tracked. Parent feature transformation fits on parent train only, not fully leave-one-out for train preprocessing. Residual = processed measured minus C-predicted; training residuals cross-fitted, not in-sample. No target-property label in spectral translator.",
  "features": "Cpred/Spred are predicted spectra projected into parent train FTIR basis; Resid uses PCA of crossfit spectral residuals. Bands = mean local positive area, centroid and RMS width after endpoint baseline subtraction; missing indicators/median imputation train only. Not unique assignments, absolute absorbance, actual fitted peaks or direct morphology. Structure-only C,S,C+S,Cpred,Spred,C+Spred require no measured test FTIR as input; code audits measured test spectra but prediction features for these variants only use structure and fitted training transforms. Other models require measured FTIR; meta variants additionally require known category/family. No local environment/Morgan/DFT yet.",
  "prediction": "All variants independently select model family and hyperparameters in grouped inner CV, scored by pooled validation SSE in target units. Ridge/Quadratic/RBF common grid; concatenations block-balanced, not raw concat; MultiKernel nonnegative predeclared normalized mixture of C/Bands/Resid RBF kernels, tuned internally. PaperCat fixed original-style PCA95 + metadata CatBoost adapted to group grain/cohort, not exact paper reproduction. Fixed alpha10 S/F/C archived for reference. No outer model winner selected as final deployable model.",
  "metrics": "Skill relative to fold train mean; R2 relative to pooled per-seed held-out mean; MAE/RMSE target units. Common/residual targets fold-defined; cross-fold R2 there is descriptive. Group bootstrap paired fixed OOF, same group draws across seeds, no retraining or multiplicity correction. Wavenumber curve interpolated for diagnostics, not fitted, clipped display only. Ratio labels not verified same experimental conditions. Spectral oracle uses measured FTIR, not deployable. Example selected by S proximity instead of error.",
  "limits": "Residual is unexplained by chosen C translator, not automatically physical non-additivity, morphology or independent information. RBF mixing and spectral parameterization are inductive biases, not evidence of new inputs. No external test or chemical-family holdout in 8a. No attribution to pretraining absent random encoder/Morgan controls. Compact aggregate JSON; no full OOF except small illustration."
}
```

</details>


#### 45 | `4_latent_8b_functional_group_additivity_audit` — 官能团加和性、非线性与频段价值

- **脚本：** [`4_latent_8b_functional_group_additivity_audit.py`](latent_archive_sources/4_latent_8b_functional_group_additivity_audit.py)
- **结果：** [`4_latent_8b_functional_group_additivity_audit.json`](latent_archive_sources/4_latent_8b_functional_group_additivity_audit.json)
- **实验：** G SMARTS 线性加和，G+square/pair、C+context、S；全谱及区域 skill、相互作用响应、band-only/drop-band、性质条件增益。
- **结论：** 全谱 G 0.261、C 0.338；Carbonyl band G 0.509，非线性某设置约 0.569。局部交互可能改善谱预测，未获得稳健全谱性质收益。G+pair 是统计产品项，不是实际振动耦合证明。
- **图/关键 panel：** 完整多 panel 图；具体面板标签以原 PNG 为准。


![4_latent_8b_functional_group_additivity_audit 原始结果图](4_latent_8b_outputs/4_latent_8b_functional_group_additivity_audit.png)


**重点图解：** 本次重点发现对应 **官能团加和对照图组（字母未核验）**、**Carbonyl局部谱带图组（字母未核验）**。**官能团加和对照图组（字母未核验）** 通过用FG线性加和、平方和成对交互拟合FTIR，可以看出全谱G skill0.261，显式C 0.338；**Carbonyl局部谱带图组（字母未核验）** 通过对羰基区比较纯加和与G+pair，可以看出局部skill约0.509→0.569，但统计交互不直接证明振动耦合。（本阶段历史记录没有保存原图 panel 字母，图组名称为内容定位，不对应未经核实的字母。）

[打开原始 PNG](latent_archive_sources/4_latent_8b_functional_group_additivity_audit.png)



<details>
<summary>原始协议（JSON，展开查看）</summary>

```json
{
  "cohort": "Same complete trusted union groups as 8a; group averaging. All transforms fitted within each train split. No missing label imputation.",
  "spectral": "Direct multi-output Ridge on processed spectra, intercept fitted; no target-property labels. Train-standardized descriptors. G is supported SMARTS only; C exact 8a mask; S frozen polymer. G+square adds squares; G+pair adds squares and group-pair products; C+context adds SMARTS x other eligible global RDKit descriptor products, not local graph environments. Products of standardized variables with raw co-occurrence and variation; block penalty dimension-adjusted; alpha and block scale selected by nested pooled integrated spectral SSE. C fixed PCA replicates historical alpha10. PCA oracle uses measured test FTIR. Direct models bypass 24D bottleneck.",
  "responses": "Signed G/C coefficient per train SD. Overlapping SMARTS and correlations imply nonunique associative coefficients. Shift-window control preserves index mask approximately; not a p-value. Test contrasts use train-only nuisance Ridge alpha10, independent test covariance, min group support and partial variance ratio >=.05. Signed cosine diagnostic, not a causal estimand. Top 50 square/pair/context terms by mean RMS effective coefficient reported with supported folds and band-energy fractions; ranking exploratory, not significance. No missing concepts zero-filled.",
  "property": "19 targets by default. C,S,F,C+F baselines. Fgroup uses group-level PCA; Band uses at most 6 train PCs per measured band; C+Band block-balanced; Drop removes window then refits matched Fgroup PCA. Same nested grid as 8a. Conditional gain C+Band minus C; removal gain Fgroup minus Drop. Neither is causal; windows overlap. Band models require measured test FTIR.",
  "metrics": "Spectral skill integrated SSE relative to fold train mean, window-specific denominator. Property skill fold train mean; R2 pooled test mean per seed. Ratios conditions unverified. Paired fixed-OOF bootstrap same groups across seeds, no retraining or multiplicity correction. Wavenumber plot interpolated pooled diagnostic. Example selected by S norm in first fold.",
  "limits": "Predictive gains from products may reflect nonlinear conditional means, preprocessing, collinearity or composition proxies, not physical non-additivity. No explicit local environment, family holdout, or external test; no absolute concentration or unique peak assignments. Exploratory reused cohort."
}
```

</details>


#### 46 | `4_latent_8c_local_chemical_environment_audit` — 官能团局部环境与谱带响应

- **脚本：** [`4_latent_8c_local_chemical_environment_audit.py`](latent_archive_sources/4_latent_8c_local_chemical_environment_audit.py)
- **结果：** [`4_latent_8c_local_chemical_environment_audit.json`](latent_archive_sources/4_latent_8c_local_chemical_environment_audit.json)
- **实验：** 11/13 周期寡聚体中央 repeat，官能团 shell1–4 邻域元素/芳香性，谱带中心/宽度等 observables；C+Lk、Morgan、跨折 predicted observables 及性质。
- **结论：** R²：C 0.335、C+L4 0.413、C+L4+predObs 0.424（差值 CI 包零）；C=O 芳香邻域 +10pp 关联中心 −3.31 cm⁻¹、N 邻域 −8.89。是关联，不是控制实验或真实 3D 环境。
- **图/关键 panel：** 完整多 panel 图；具体面板标签以原 PNG 为准。


![4_latent_8c_local_chemical_environment_audit 原始结果图](4_latent_8c_outputs/4_latent_8c_local_chemical_environment_audit.png)


**重点图解：** 本次重点发现对应 **化学局部环境图组（字母未核验）**、**羰基波数位移图组（字母未核验）**。**化学局部环境图组（字母未核验）** 通过构建邻接层级L1–L4描述符并预测FTIR局部响应，可以看出C R²0.335→C+L4 0.413；**羰基波数位移图组（字母未核验）** 通过条件拟合芳香或N邻接与C=O峰位变化，可以看出每+10pp芳香邻接约−3.31 cm⁻¹、N邻接−8.89 cm⁻¹，为关联非因果。（本阶段历史记录没有保存原图 panel 字母，图组名称为内容定位，不对应未经核实的字母。）

[打开原始 PNG](latent_archive_sources/4_latent_8c_local_chemical_environment_audit.png)



<details>
<summary>原始协议（JSON，展开查看）</summary>

```json
{
  "local": "Central repeat sites in 11/13 head-to-tail oligomers; exact shell r=1..4, exclude anchor O for carbonyl. Each feature is fraction of sites with >=1 atom of given type in shell. Site means then item group means. Missing anchor represented as zero with abundance channel. Morgan count radius2 from central sites, 512 bins. No 3D geometry. Invariance checked against doubled repeats.",
  "spectral": "Direct processed spectra, nested pooled integral SSE chooses alpha and block strength. Shell blocks cumulative, not a nested physical causal law. G,C,S,C+context reuse 8b features; alpha grid is narrower than 8b. Carbonyl 1600–1800 overlaps other modes.",
  "observables": "Local linear endpoint baseline, positive area / window span, centroid and RMS width (cm^-1), low-half area fraction. Conditional evaluation anchor present and nonzero area, same support across models. Direct fit using spectral-selected hyperparameters, not individually tuned. Not individual peak assignments.",
  "effects": "Fixed Ridge10 crossfit residual-on-residual through origin, controlling C and anchor density, slopes per 0.1 local fraction. Descriptive conditional regression, regularization can leave confounding; partial rms and n support. Fixed OOF group bootstrap across seeds, not retrained, unadjusted. Pair contrast: same anchor, density difference <=.05, local fraction difference >=.2; train-derived nearest-neighbor caliper <=1 RMS z units, disjoint greedily within held-out fold; no label selection, finite observed outcome required. Pairs may recur across seeds and are not causal.",
  "property": "Same nested Ridge/Quadratic/RBF grid as 8a. Obs measured moments require test FTIR; C+predObs uses fixed C+L4 translator alpha100 factor.25 and train-only deeper cross-fitting inside inner/outer training. Predicted moments use no test spectra; absent structural anchor masked for predicted moments. C+predObs+resObs adds measured-minus-predicted observable discrepancies (requires measured FTIR). C+Obs:FG uses one region. Missing measured/pred moments median filled train only with indicators when present. No target property supervision in translator.",
  "limits": "Reused cohort; no independent family holdout, external validation, microscopic force constant, true H-bond distance, or causal mechanism inferred; shell effects confounded by descriptor count and local chemical coverage. No pretraining-specific attribution without random encoder. Ratios conditions unverified."
}
```

</details>


#### 47 | `4_latent_8d_spectral_provenance_heterogeneity_audit` — 光谱 provenance 与同名 Item 异质性

- **脚本：** [`4_latent_8d_spectral_provenance_heterogeneity_audit.py`](latent_archive_sources/4_latent_8d_spectral_provenance_heterogeneity_audit.py)
- **结果：** [`4_latent_8d_spectral_provenance_heterogeneity_audit.json`](latent_archive_sources/4_latent_8d_spectral_provenance_heterogeneity_audit.json)
- **实验：** 784 records、118 A+B Item、111 groups；原始/归一化谱的 within/between variance，重复/近重复、谱矩、mean/median/trim/medoid/dispersion，核对 metadata。
- **结论：** 没有 metadata CSV；全谱组内方差比 raw 0.249、norm 0.207；R² C 0.480、Fraw 0.411、Fnorm 0.300、Fmedoid 0.174、Fnorm+disp 0.131；归一化和 dispersion 未改善。52 个编号映射变化不是物理样品不匹配证明；3 对 near duplicate。
- **图/关键 panel：** 完整多 panel 图；具体面板标签以原 PNG 为准。


![4_latent_8d_spectral_provenance_heterogeneity_audit 原始结果图](4_latent_8d_outputs/4_latent_8d_spectral_provenance_heterogeneity_audit.png)


**重点图解：** 本次重点发现对应 **组内谱来源变异图组（字母未核验）**、**medoid/dispersion性质对照图组（字母未核验）**。**组内谱来源变异图组（字母未核验）** 通过比较raw/norm光谱在同一Item中的方差，可以看出组内方差比约0.249/0.207；**medoid/dispersion性质对照图组（字母未核验）** 通过将聚合物谱聚合为平均、medoid或附加离散度，可以看出Fraw R²0.411高于Fnorm0.300和Fmedoid0.174，不支持简单去除组内差异。（本阶段历史记录没有保存原图 panel 字母，图组名称为内容定位，不对应未经核实的字母。）

[打开原始 PNG](latent_archive_sources/4_latent_8d_spectral_provenance_heterogeneity_audit.png)


**原始数值摘录（JSON 字段 `property`；原字段含义，不同阶段不可直比）**

| Model/condition | R² | MAE | Skill |
|---|---:|---:|---:|
| C | 0.4800 | 0.6254 | 0.4938 |
| S | 0.2296 | 0.7623 | 0.2502 |
| F_raw | 0.4113 | 0.6381 | 0.4272 |
| F_norm | 0.2996 | 0.7040 | 0.3183 |
| F_median | 0.2390 | 0.7377 | 0.2594 |
| F_trim | 0.2898 | 0.7080 | 0.3088 |
| F_medoid | 0.1741 | 0.7686 | 0.1961 |
| F_norm+disp | 0.1308 | 0.7821 | 0.1537 |
| F_norm+count | 0.2958 | 0.7114 | 0.3145 |
| C+F_norm | 0.4075 | 0.6465 | 0.4228 |
| C+F_trim | 0.4467 | 0.6424 | 0.4612 |
| C+F_norm+disp | 0.2572 | 0.7167 | 0.2770 |


<details>
<summary>原始协议（JSON，展开查看）</summary>

```json
{
  "grid": "Fixed 600–3600 cm^-1 linear interpolation; unobserved outside support NaN, no extrapolation. Normalize each spectrum by observed P05/P95. Units not independently verified.",
  "variance": "Mean within-item sample variances (>=2 records) vs variance of group centroids, equal item and group weighting. Ratio is descriptive; not a causal or exact law-of-total-variance decomposition. Single-record items have undefined within variance.",
  "moments": "8c endpoint baseline, nonnegative regional signal, full band coverage; centroid/RMS width in cm^-1, no chemically verified anchor here.",
  "pairs": "Within-item different-minus-same metadata pair RMS; only items with both classes; average within item then group; fixed group bootstrap, confounding and missingness remain. MW/MN log ratio Spearman within item, exploratory.",
  "prediction": "Matched groups; equal-weight items; nested Ridge alpha; imputer/PCA/scaler fit training only; medoid/trim use unlabeled measured spectra within item, including held-out bags. Not structure-only predictions. Count-only addition is a diagnostic of coverage confounding. Dispersion includes missingness. ATR-only uses a new matched subset split; compare within subset only. No 8c estimator equivalence claimed.",
  "limits": "No sample-level permeability; no causal effects or separation of physical sample state versus acquisition without crossed repeated measurements. Metadata is optional curated local crosswalk, no automatic online retrieval or verification. No ID conversion by numeric index. No multiplicity correction, fixed OOF bootstrap not retraining. Local spectral arrays and entire upstream real pipeline must be checked on user machine."
}
```

</details>


#### 48 | `4_latent_9a_shared_private_descriptor_extraction` — 统计 shared/private 描述符提取

- **脚本：** [`4_latent_9a_shared_private_descriptor_extraction.py`](latent_archive_sources/4_latent_9a_shared_private_descriptor_extraction.py)
- **结果：** [`4_latent_9a_shared_private_descriptor_extraction.json`](latent_archive_sources/4_latent_9a_shared_private_descriptor_extraction.json)
- **实验：** rCCA、JIVE、AJIVE-style inductive adaptation；S32/F24，固定 H/PS/PF=4/4/4；held-out 重建、cross predictability、CKA/重拟合、RDKit probe、等维 PCA 和 Ridge。
- **结论：** Shared CKA 约 0.58–0.63，private 0.20–0.26；重建 S≈0.89/F≈0.76–0.81。R² PCA12 0.288、rCCA12 0.231、JIVE12 0.254、AJIVE12 0.270；C 0.489。统计分离不等于信息独立，低维压缩未提高性质预测；少数稀有 concept 造成极负 macro。
- **图/关键 panel：** b–e 重建/几何；g 化学语义；i/j 性质；k rank。


![4_latent_9a_shared_private_descriptor_extraction 原始结果图](4_latent_9a_outputs/4_latent_9a_shared_private_descriptor_extraction.png)


**重点图解：** 本次重点发现对应 **Panels b–e**、**Panels i/j**、**Panel k**。**Panels b–e** 通过比较shared/private的跨模态重建、CKA及重拟合稳定性，可以看出shared CKA约0.58–0.63，private约0.20–0.26；S/F重建约0.89/0.76–0.81；**Panels i/j** 通过同维PCA、rCCA、JIVE、AJIVE预测CO₂，可以看出PCA12 R²0.288优于JIVE12 0.254，但明显不及显式C 0.489；**Panel k** 通过扫描共同/私有rank并比较任务效用，可以看出低维分离未建立性质优势。

[打开原始 PNG](latent_archive_sources/4_latent_9a_shared_private_descriptor_extraction.png)


**原始数值摘录（JSON 字段 `property`；原字段含义，不同阶段不可直比）**

| Model/condition | R² | MAE | Skill |
|---|---:|---:|---:|
| C | 0.4893 | 0.6225 | 0.5030 |
| S | 0.2296 | 0.7623 | 0.2502 |
| F | 0.3984 | 0.6455 | 0.4147 |
| S+F | 0.4044 | 0.6423 | 0.4203 |
| PCAconcat | 0.2877 | 0.7236 | 0.3069 |
| C+PCAconcat | 0.4437 | 0.6509 | 0.4584 |
| rCCA:H | 0.1256 | 0.8246 | 0.1489 |
| rCCA:PS | 0.0592 | 0.8611 | 0.0850 |
| rCCA:PF | 0.0636 | 0.8359 | 0.0889 |
| rCCA:ALL | 0.2309 | 0.7692 | 0.2519 |
| C+rCCA | 0.4368 | 0.6552 | 0.4519 |
| JIVE:H | 0.2697 | 0.7460 | 0.2894 |
| JIVE:PS | 0.0146 | 0.8870 | 0.0411 |
| JIVE:PF | -0.0365 | 0.8933 | -0.0084 |
| JIVE:ALL | 0.2540 | 0.7560 | 0.2741 |
| C+JIVE | 0.4520 | 0.6475 | 0.4666 |
| AJIVE-style:H | 0.2325 | 0.7685 | 0.2530 |
| AJIVE-style:PS | 0.0490 | 0.8765 | 0.0747 |
| AJIVE-style:PF | -0.0238 | 0.8910 | 0.0042 |
| AJIVE-style:ALL | 0.2704 | 0.7525 | 0.2902 |
| C+AJIVE-style | 0.4573 | 0.6449 | 0.4718 |


<details>
<summary>原始协议（JSON，展开查看）</summary>

```json
{
  "preprocess": "Equal item weight per structure group. 8d grid no extrapolation; training median imputation, PCA 32/24, block energy normalized for extraction. Model score columns standardized and blocks balanced train-only. Raw FTIR includes intensity/offset information. S/F baselines are reduced frozen representations.",
  "decomposition": "rCCA covariance ridge .01; JIVE alternating fixed joint and individual ranks with orthogonal training sample scores; AJIVE-style concatenated leading sample spaces, fixed joint rank. All methods use same modality-local Ridge .01 shared encoders/decoders and residual PCA for private scores; this is an inductive adaptation, not exact reference implementations. H averages two local shared predictions. PS/PF computed from their modality alone. No assertion of statistical independence or exact uniqueness.",
  "reconstruction": "Held-out local H and local H+private reconstruct reduced S/F; PCAconcat reconstructs using both modalities, so comparator has greater access. Skill relative to training mean. Private cross-predictability uses Ridge1 and opposite reduced block; low score does not prove independence.",
  "geometry": "Linear CKA on held-out scores; 20 fixed held-out pairing permutations per fold provide a descriptive finite-sample reference, not a training null or p-value.",
  "stability": "Delete-20% training groups, refit complete pipeline, CKA of held-out descriptor geometry. No claim of fixed axis identity.",
  "chemistry": "Unsupervised extraction (no RDKit or CO2 supervision); fixed Ridge1 probe, continuous/count/binary concepts as regression, common OOF support, fold train mean skill, nonconstant finite train concepts only. Macro equal concepts. Not independent chemistry validation.",
  "property": "Same structure groups all models, nested Ridge .1/1/10/100; paired fixed OOF group bootstrap 2000 default, exploratory unadjusted intervals. No hyperparameter tuning on test. Rank fixed to ensure dimension-matched comparison (12 default). Full S+F uses both entire reduced blocks, not original raw embedding.",
  "limits": "Private scores are operational, model-relative; CKA not proof of chemical identity. No metadata or sample-level labels, independent external validation, pretraining attribution, or nonlinear decomposition. Full-cohort descriptors exported for inspection, not unbiased performance or future independent evaluation."
}
```

</details>


#### 49 | `4_latent_9b_chemical_descriptor_attribution_rank_audit` — 化学归因与 rank 敏感性

- **脚本：** [`4_latent_9b_chemical_descriptor_attribution_rank_audit.py`](latent_archive_sources/4_latent_9b_chemical_descriptor_attribution_rank_audit.py)
- **结果：** [`4_latent_9b_chemical_descriptor_attribution_rank_audit.json`](latent_archive_sources/4_latent_9b_chemical_descriptor_attribution_rank_audit.json)
- **实验：** 训练支持度筛选和 nested probe；逐概念选择单轴，shuffle 对照，Hungarian 重拟合轴匹配；条件 private 化学增益；七种 rank 6–18D、等维 PCA，反投影。
- **结论：** S macro −1.751→0.112→0.540（legacy/filter/tune），JIVE12 0.499、PCA12 0.525；JIVE12 median 0.624、PCA12 0.662。PS 补充 ring/aromatic/conjugation，PF 补充部分官能团；增加 rank 提升化学解码但没有稳健性质增益。axis 是 fold-local，不能任意跨折命名。
- **图/关键 panel：** e/f 单轴；g 条件增益；h 稳定性；i–k rank。


![4_latent_9b_chemical_descriptor_attribution_rank_audit 原始结果图](4_latent_9b_outputs/4_latent_9b_chemical_descriptor_attribution_rank_audit.png)


**重点图解：** 本次重点发现对应 **Panels e/f**、**Panel g**、**Panels i–k**。**Panels e/f** 通过用训练内逐概念最大相关轴选择及shuffle对照衡量单轴解码，可以看出单轴化学解释需谨慎且跨折不可直接命名；**Panel g** 通过测试shared条件下private化学信息的增量，可以看出PS对ring/aromatic/conjugation有补充，PF对部分官能团有补充；**Panels i–k** 通过进行rank6–18D敏感性与等维PCA比较，可以看出增加rank提升概念解码但没有稳健的CO₂增益。

[打开原始 PNG](latent_archive_sources/4_latent_9b_chemical_descriptor_attribution_rank_audit.png)


**原始数值摘录（JSON 字段 `property`；原字段含义，不同阶段不可直比）**

| Model/condition | R² | MAE | Skill |
|---|---:|---:|---:|
| 2:2 / PCAconcat | 0.2647 | 0.7351 | 0.2846 |
| 2:2 / C+PCAconcat | 0.4906 | 0.6231 | 0.5044 |
| 2:2 / rCCA:ALL | 0.2571 | 0.7400 | 0.2772 |
| 2:2 / JIVE:ALL | 0.2514 | 0.7322 | 0.2716 |
| 2:2 / AJIVE-style:ALL | 0.2441 | 0.7424 | 0.2644 |
| 2:2 / C+rCCA | 0.4720 | 0.6320 | 0.4864 |
| 2:2 / C+JIVE | 0.4679 | 0.6307 | 0.4822 |
| 2:2 / C+AJIVE-style | 0.4566 | 0.6353 | 0.4711 |
| 4:2 / PCAconcat | 0.2570 | 0.7422 | 0.2770 |
| 4:2 / C+PCAconcat | 0.4578 | 0.6453 | 0.4724 |
| 4:2 / rCCA:ALL | 0.2141 | 0.7687 | 0.2357 |
| 4:2 / JIVE:ALL | 0.2570 | 0.7351 | 0.2772 |
| 4:2 / AJIVE-style:ALL | 0.2107 | 0.7604 | 0.2320 |
| 4:2 / C+rCCA | 0.4679 | 0.6348 | 0.4823 |
| 4:2 / C+JIVE | 0.4680 | 0.6317 | 0.4824 |
| 4:2 / C+AJIVE-style | 0.4525 | 0.6383 | 0.4670 |
| 2:4 / PCAconcat | 0.2350 | 0.7525 | 0.2556 |
| 2:4 / C+PCAconcat | 0.4456 | 0.6481 | 0.4603 |
| 2:4 / rCCA:ALL | 0.1961 | 0.7830 | 0.2177 |
| 2:4 / JIVE:ALL | 0.2116 | 0.7636 | 0.2326 |
| 2:4 / AJIVE-style:ALL | 0.2089 | 0.7673 | 0.2299 |
| 2:4 / C+rCCA | 0.4459 | 0.6513 | 0.4609 |
| 2:4 / C+JIVE | 0.4583 | 0.6422 | 0.4728 |
| 2:4 / C+AJIVE-style | 0.4444 | 0.6464 | 0.4592 |
| 4:4 / PCAconcat | 0.2877 | 0.7236 | 0.3069 |
| 4:4 / C+PCAconcat | 0.4437 | 0.6509 | 0.4584 |
| 4:4 / rCCA:ALL | 0.2309 | 0.7692 | 0.2519 |
| 4:4 / JIVE:ALL | 0.2540 | 0.7560 | 0.2741 |
| 4:4 / AJIVE-style:ALL | 0.2704 | 0.7525 | 0.2902 |
| 4:4 / C+rCCA | 0.4368 | 0.6552 | 0.4519 |
| 4:4 / C+JIVE | 0.4520 | 0.6475 | 0.4666 |
| 4:4 / C+AJIVE-style | 0.4573 | 0.6449 | 0.4718 |
| 4:4 / C | 0.4893 | 0.6225 | 0.5030 |
| 4:4 / S | 0.2296 | 0.7623 | 0.2502 |
| 4:4 / F | 0.3984 | 0.6455 | 0.4147 |
| 4:4 / S+F | 0.4044 | 0.6423 | 0.4203 |
| 4:4 / rCCA:H | 0.1256 | 0.8246 | 0.1489 |
| 4:4 / rCCA:PS | 0.0592 | 0.8611 | 0.0850 |
| 4:4 / rCCA:PF | 0.0636 | 0.8359 | 0.0889 |
| 4:4 / JIVE:H | 0.2697 | 0.7460 | 0.2894 |
| 4:4 / JIVE:PS | 0.0146 | 0.8870 | 0.0411 |
| 4:4 / JIVE:PF | -0.0365 | 0.8933 | -0.0084 |
| 4:4 / AJIVE-style:H | 0.2325 | 0.7685 | 0.2530 |
| 4:4 / AJIVE-style:PS | 0.0490 | 0.8765 | 0.0747 |
| 4:4 / AJIVE-style:PF | -0.0238 | 0.8910 | 0.0042 |
| 6:3 / PCAconcat | 0.2877 | 0.7236 | 0.3069 |
| 6:3 / C+PCAconcat | 0.4437 | 0.6509 | 0.4584 |
| 6:3 / rCCA:ALL | 0.2397 | 0.7606 | 0.2607 |
| 6:3 / JIVE:ALL | 0.2673 | 0.7384 | 0.2872 |
| 6:3 / AJIVE-style:ALL | 0.2920 | 0.7397 | 0.3112 |
| 6:3 / C+rCCA | 0.4598 | 0.6388 | 0.4745 |
| 6:3 / C+JIVE | 0.4287 | 0.6426 | 0.4439 |
| 6:3 / C+AJIVE-style | 0.4441 | 0.6426 | 0.4589 |
| 4:6 / PCAconcat | 0.2854 | 0.7323 | 0.3047 |
| 4:6 / C+PCAconcat | 0.4228 | 0.6599 | 0.4380 |
| 4:6 / rCCA:ALL | 0.2645 | 0.7408 | 0.2842 |
| 4:6 / JIVE:ALL | 0.2403 | 0.7603 | 0.2607 |
| 4:6 / AJIVE-style:ALL | 0.2488 | 0.7592 | 0.2687 |
| 4:6 / C+rCCA | 0.4479 | 0.6508 | 0.4626 |
| 4:6 / C+JIVE | 0.4329 | 0.6551 | 0.4478 |
| 4:6 / C+AJIVE-style | 0.4364 | 0.6571 | 0.4512 |
| 6:6 / PCAconcat | 0.2506 | 0.7495 | 0.2707 |
| 6:6 / C+PCAconcat | 0.3969 | 0.6709 | 0.4126 |
| 6:6 / rCCA:ALL | 0.2449 | 0.7472 | 0.2654 |
| 6:6 / JIVE:ALL | 0.2269 | 0.7502 | 0.2475 |
| 6:6 / AJIVE-style:ALL | 0.2068 | 0.7754 | 0.2282 |
| 6:6 / C+rCCA | 0.4261 | 0.6546 | 0.4414 |
| 6:6 / C+JIVE | 0.3884 | 0.6689 | 0.4044 |
| 6:6 / C+AJIVE-style | 0.3856 | 0.6746 | 0.4018 |


<details>
<summary>原始协议（JSON，展开查看）</summary>

```json
{
  "extraction": "Exact 9a inductive decomposition via upstream build; ranks fixed before evaluation. H paired consensus; PS/PF modality-local residual PCA, not unique information.",
  "chemistry": "Training-only minimum support filter; zero-rich concepts require adequate nonzero support and variation, dense concepts enough deviations from modal value. Nested Ridge alpha per concept; matched OOF support across ranks; mean and median unclipped. Legacy fixed-alpha diagnostic recomputed, support reported.",
  "axis": "At 4:4, concept selects maximum absolute train Pearson correlation axis; sign oriented on train, univariate Ridge1 tested on unseen groups. Train-label shuffle repeats selection, descriptive null not significance. Fold-local axis labels not assumed global. Hungarian refit matching uses overlap training groups; signed test correlation and CKA on untouched test.",
  "conditional": "H+PS / H+PF versus H, same OOF chemistry; nested tuning. Fixed 4:4 rank focus concepts receive unadjusted fixed OOF group bootstrap CIs. Gain not proof of uniqueness or causality.",
  "property": "Nested Ridge; equal-dimension PCA and full reduced S+F baselines; fixed ranks evaluated separately with paired fixed OOF group bootstrap; no best-rank selection or external claim.",
  "limits": "Reused cohort, no independent dataset or sample-level properties; no multiplicity-adjusted inferential claims. Full-data projection and chemical fingerprint exploratory only."
}
```

</details>


#### 50 | `4_latent_9c_chemistry_guided_shared_private_descriptor_extraction` — 化学引导 shared/private 描述符主动构建

- **脚本：** [`4_latent_9c_chemistry_guided_shared_private_descriptor_extraction.py`](latent_archive_sources/4_latent_9c_chemistry_guided_shared_private_descriptor_extraction.py)
- **结果：** [`4_latent_9c_chemistry_guided_shared_private_descriptor_extraction.json`](latent_archive_sources/4_latent_9c_chemistry_guided_shared_private_descriptor_extraction.json)
- **实验：** H=Carbonyl/Ester/CH2/O fraction 的双模态 Ridge consensus；PS=aromatic/ring/conjugation/branching，PF=carbonyl/ester/amide/HBD 的 local-H 条件残差回归；剩余 PCA RS/RF 各4D；NoAgree/Shuffle/Independent/JIVE/PCA 控制。
- **结论：** H 直接 skill 0.699/0.613/0.757/0.633；PS aromatic 0.871、ring 0.858；PF amide 0.589；shared CKA ~0.647，private ~0.171。性质 R² H 0.147、PS 0.049、PF 0.036、Guided12 0.236、Residual −0.029、NoAgree12 0.279、C 0.489、C+Guided12 0.447。条件化学增益与性质预测不等价。
- **图/关键 panel：** b/c anchor；d/h 稳定性和几何；g 条件增益；i–k 性质及 CI。


![4_latent_9c_chemistry_guided_shared_private_descriptor_extraction 原始结果图](4_latent_9c_outputs/4_latent_9c_chemistry_guided_shared_private_descriptor_extraction.png)


**重点图解：** 本次重点发现对应 **Panels b/c**、**Panels d/h**、**Panels i–k**。**Panels b/c** 通过以Carbonyl/Ester/CH₂/O fraction构造具名shared anchor，并对private anchor做条件回归，可以看出PS aromatic/ring skill约0.871/0.858；**Panels d/h** 通过测量具名shared/private几何的一致性与稳定性，可以看出shared CKA约0.647，private约0.171；**Panels i–k** 通过将Guided12与NoAgree、JIVE、C等比较CO₂预测，可以看出Guided12 R²0.236低于NoAgree12 0.279，语义一致性不等于性质效用。

[打开原始 PNG](latent_archive_sources/4_latent_9c_chemistry_guided_shared_private_descriptor_extraction.png)


**原始数值摘录（JSON 字段 `property`；原字段含义，不同阶段不可直比）**

| Model/condition | R² | MAE | Skill |
|---|---:|---:|---:|
| C | 0.4893 | 0.6225 | 0.5030 |
| S | 0.2296 | 0.7623 | 0.2502 |
| F | 0.3984 | 0.6455 | 0.4147 |
| S+F | 0.4044 | 0.6423 | 0.4203 |
| PCA12 | 0.2877 | 0.7236 | 0.3069 |
| PCA20 | 0.2641 | 0.7374 | 0.2839 |
| H | 0.1468 | 0.7927 | 0.1698 |
| HS | 0.0873 | 0.8328 | 0.1119 |
| HF | 0.0874 | 0.8265 | 0.1119 |
| PS | 0.0490 | 0.8504 | 0.0746 |
| PF | 0.0363 | 0.8821 | 0.0624 |
| RS | -0.0275 | 0.9097 | 0.0001 |
| RF | -0.0413 | 0.8885 | -0.0136 |
| H+PS | 0.1896 | 0.7623 | 0.2115 |
| H+PF | 0.1899 | 0.8026 | 0.2120 |
| Guided12 | 0.2363 | 0.7762 | 0.2573 |
| Residual | -0.0287 | 0.8966 | -0.0014 |
| Guided+R | 0.1890 | 0.7936 | 0.2104 |
| Independent12 | 0.1438 | 0.7920 | 0.1671 |
| JIVE12 | 0.2540 | 0.7560 | 0.2741 |
| Shuffle12 | 0.0853 | 0.8065 | 0.1097 |
| NoAgree12 | 0.2794 | 0.7501 | 0.2990 |
| C+Guided12 | 0.4469 | 0.6561 | 0.4616 |
| C+Guided+R | 0.3857 | 0.6969 | 0.4018 |
| C+Residual | 0.3671 | 0.6921 | 0.3839 |
| C+Independent12 | 0.4369 | 0.6430 | 0.4519 |
| C+NoAgree12 | 0.4606 | 0.6482 | 0.4748 |
| C+JIVE12 | 0.4520 | 0.6475 | 0.4666 |
| C+PCA12 | 0.4437 | 0.6509 | 0.4584 |
| C+PCA20 | 0.3933 | 0.6727 | 0.4092 |
| C+F | 0.4282 | 0.6229 | 0.4427 |
| C+S+F | 0.4894 | 0.6085 | 0.5030 |
| C+Shuffle12 | 0.4232 | 0.6578 | 0.4386 |


<details>
<summary>原始协议（JSON，展开查看）</summary>

```json
{
  "shared": "Fixed named chemical anchors; paired coupled Ridge with agreement penalty. H is paired consensus; HS/HF independently inferred.",
  "private": "Residualize both local view and named chemical targets against own shared scores, then Ridge. Private means conditional, not mathematically unique chemistry.",
  "residual": "PCA of each local view after decoding local H and P. Unexplained by the chosen maps, not proven independent of all chemistry.",
  "controls": "9a JIVE12, equal-rank PCA, independent private targets without conditioning, no-agreement ablation, train-label permuted extraction. All fixed ranks; no test-set method selection.",
  "evaluation": "Nested grouped Ridge for property and chemical probes; direct anchor scores in original units with train-standardized maps; private direct target residual computed using held-out chemistry for evaluation only. All groups isolated. Nonanchor chemistry may correlate with supervised anchors.",
  "limits": "Anchors chosen from previous exploratory analyses of same cohort; not independent confirmation. Fixed OOF bootstrap CIs unadjusted and do not reflect refitting uncertainty. No sample-level properties, no causal or unique chemical interpretation."
}
```

</details>


### 4_latent 10–11e：性质方向、光谱精细结构、局部化学变化与微调


#### 51 | `4_latent_10a_full_private_property_utility_audit` — 完整 private complement 的性质效用

- **脚本：** [`4_latent_10a_full_private_property_utility_audit.py`](latent_archive_sources/4_latent_10a_full_private_property_utility_audit.py)
- **结果：** [`4_latent_10a_full_private_property_utility_audit.json`](latent_archive_sources/4_latent_10a_full_private_property_utility_audit.json)
- **实验：** 恢复 5b_2 的完整补空间思路；保持 9c 的 111 组及划分，S32/F24，rCCA rank=2/4/6/8、reg=0.25。将 canonical functionals 映回父坐标后 QR，分别保留双路 shared 和全部正交补（rank4: S private 28D，F private 20D），不重新归一化。比较原尺度、nativeS、PCA、随机子空间、配对打乱、Guided12、Ridge/KRR及条件增益。
- **结论：** rank4 KRR：H 0.234，P 0.321，PF 0.312；H+PF 0.401。C+S 0.343，加入 PF 后 0.435，ΔSkill +0.090（95% CI [0.034,0.138]）；但 P 相对于随机补空间平均的 ΔSkill −0.034 [−0.077,−0.005]，不能说 rCCA 特异性方向本身优于随机。Ridge C+S+PF 0.457，低于 C+S 0.465。完整补空间确有可用信息，但非信息论独有，且结果依赖模型、尺度与维数。下一步从完整 PF 挖掘性质方向。
- **图/关键 panel：** a 维数；b held-out canonical r（shared 与 residual 仍有相关）；c 完整空间预测；d 条件 private；e/f rank 敏感性；g C 条件增益；h 压缩；i geometry；j CI；k OOF；l 检查。

![4_latent_10a_full_private_property_utility_audit 原始结果图](4_latent_10a_outputs/4_latent_10a_full_private_property_utility_audit.png)


**重点图解：** 本次重点发现对应 **Panel c**、**Panel g**、**Panel j**。**Panel c** 通过测试完整private补空间与shared的Ridge/KRR性质预测，可以看出rank4 KRR H0.234、PF0.312、H+PF0.401；**Panel g** 通过在C+S之上增加PF评价条件增益，可以看出KRR skill0.343→0.435，Δ+0.090且探索性CI不跨零；**Panel j** 通过将完整补空间增益与随机空间作配对bootstrap，可以看出PF未证明优于随机等维补空间，避免赋予信息论独有解释。

[打开原始 PNG](latent_archive_sources/4_latent_10a_full_private_property_utility_audit.png)

**原始 JSON 关键数值摘录（未重跑；定义以各阶段 protocol 为准）**

| Condition | Ridge | KRR |
| --- | ---: | ---: |
| C | 0.4893 | 0.4005 |
| S | 0.2296 | 0.2325 |
| F | 0.3984 | 0.3637 |
| S+F | 0.4044 | 0.3827 |
| C+S | 0.4653 | 0.3426 |
| r4/H | 0.1399 | 0.2338 |
| r4/P | 0.2031 | 0.3207 |
| r4/PS | 0.0644 | 0.1865 |
| r4/PF | 0.1545 | 0.3116 |
| r4/H+PS | 0.2646 | 0.2792 |
| r4/H+PF | 0.3822 | 0.4005 |
| r4/PCA/P | 0.2824 | 0.3312 |
| r4/Cond/PF | 0.4572 | 0.4350 |
| r4/Cond/HF | 0.4760 | 0.3584 |
| r4/P8 | 0.0328 | 0.1119 |
| Guided12 | 0.2363 | 0.3930 |

| Model | Comparison | ΔSkill | 95% CI | Positive seeds |
| --- | ---: | ---: | ---: | ---: |
| Ridge | r4/Cond/PF minus C+S | -0.0082 | [-0.0502, 0.0515] | 2 |
| Ridge | r4/P minus r4/RandomMean/P | -0.1522 | [-0.2089, -0.0753] | 0 |
| Ridge | r4/H+PF minus r4/H | 0.2354 | [0.1359, 0.3546] | 5 |
| KRR | r4/Cond/PF minus C+S | 0.0898 | [0.0339, 0.1384] | 5 |
| KRR | r4/P minus r4/RandomMean/P | -0.0345 | [-0.0766, -0.0050] | 0 |
| KRR | r4/H+PF minus r4/H | 0.1621 | [0.0806, 0.2557] | 5 |

<details>
<summary>原始协议与可靠性检查（JSON，展开查看）</summary>

```json
{
  "protocol": {
    "cohort": "Exact 9c A+B common six-gas structure groups, equal item then group weight; primary CO2 only. Reference mismatch stops by default. Synthetic is not Bath evidence.",
    "preprocess": "9a train-only imputation and PCA; main parent is 9c per-PC standardization and equal nominal block energy. nativeS preserves approximate structure PCA variance geometry while F remains standardized. Not exact historical 5b_2 preprocessing or KRR grid.",
    "decomposition": "rCCA on standardized train parent coordinates, reg .25 by default; map functionals back into parent coordinates then complete QR. All complement dimensions retained, no separate normalization. Parent geometry and full predictions verified. Shared concatenates BOTH modality projections, not 9c consensus. Private is operational linear complement, not independence.",
    "controls": "PCA directions ordered by PRE-standardization variance (diagonal scaling preserves PC coordinate axes), shuffled-pair rCCA and random orthonormal removed spans at same rank per view; separately nested tune each replicate then average losses. Rank sweep exploratory except primary fixed rank; NestedRank selects in inner CV only. Full vs shared dimensions differ. Native-S sensitivity uses same cohort, not exact 5b_2 replication.",
    "conditional": "C+S baseline uses block-balanced C/S. Add F or projected F with fixed parent F scale (append F/sqrt2; preserve C+S coordinates). Cond/fullF differs from C+S+F 9c nested scaling. ConditionalGate includes no F plus all private ranks, selects inner loss. Increment tests predictive utility, not unique information.",
    "compression": "Guided descriptors recomputed from exact 9c extract each inner/outer train fold. JIVE12/rCCA12 from 9a; PCA12/20 use same 9c parent prep; P8 retains private parent scale; P8_rescaled separately standardized equal-dimensional comparison. Full vs compressed not dimension matched.",
    "metrics": "Ridge .1/1/10/100; centered RBF KRR alpha .01/.1/1/10, gamma .25/1/4; nested tuning on pooled validation SSE. OOF metrics per seed then equal seed averaging. Paired gain = SSE difference / fold train-mean SSE, not delta R2. Bootstrap resamples groups jointly across fixed OOF predictions (not refit); exploratory unadjusted CIs. Random mean is loss average, not ensemble.",
    "maps": "Outer fold-local train PCA/scaling/bases exported for 10b; never reuse outer map within inner CV. No fitted property-supervised directions in 10a.",
    "limits": "No causal, independent, PID, or external validation claims. Rank/config based on prior same-cohort experiments; uncertainty does not account for historical selection. FTIR and gas labels nominal polymer matched, not necessarily same sample. No prediction gain does not show absence of information."
  },
  "checks": {
    "all_OOF_finite": true,
    "group_isolation": true,
    "nested_train_only": true,
    "parent_geometry_reconstructed": true,
    "max_full_prediction_error": 1.1235457009206584e-13,
    "max_projection_error": 1.5987211554602254e-14,
    "9c_prediction_reproduced": true
  },
  "config": {
    "root": null,
    "input_dir": null,
    "checkpoint": null,
    "audit_json": "D:\\TJU\\Automatic experiment\\meso_encoder\\polybench2026\\4_latent_2b_1_outputs\\4_latent_2b_1_co2_extended_annotation_recovery.json",
    "output_dir": null,
    "target": "CO2",
    "gases": [
      "CO2",
      "H2",
      "He",
      "O2",
      "N2",
      "CH4"
    ],
    "seeds": [
      40,
      42,
      123,
      2025,
      2026
    ],
    "device": "cpu",
    "attachment_mode": "indexed",
    "folds": 5,
    "threads": 4,
    "batch_size": 64,
    "poly_dim": 32,
    "ftir_dim": 24,
    "min_positive": 5,
    "min_common_groups": 30,
    "random_controls": 20,
    "stability_repeats": 10,
    "bootstrap": 2000,
    "dpi": 600,
    "curve_points": 800,
    "alpha": 10.0,
    "robust_alphas": [
      1.0,
      100.0
    ],
    "self_test": false,
    "skip_historical": true,
    "skip_krr": true,
    "mapping_alpha": 10.0,
    "regressor": "ridge",
    "inner_folds": 4,
    "iterations": 400,
    "strengths": [
      0.0,
      0.1,
      0.25,
      0.5,
      0.75,
      1.0
    ],
    "alphas": [
      0.1,
      1,
      10
    ],
    "gammas": [
      0.25,
      1,
      4
    ],
    "fg_weights": [
      0.1,
      0.25,
      0.5
    ],
    "beta": 0.75,
    "cca_dim": 4,
    "cca_reg": 0.25,
    "control_alpha": 10.0,
    "betas": [
      0.25,
      0.5,
      0.75
    ],
    "f_weights": [
      0.1,
      0.25,
      0.5
    ],
    "dims": [
      4,
      8,
      12
    ],
    "shared_ranks": [
      2,
      4,
      6,
      8
    ],
    "primary_rank": 4,
    "cca_reg10": 0.25,
    "random_subspaces": 3,
    "audit_inner_folds": 3,
    "spectral_view": "raw",
    "grid_step": 5.0,
    "min_concept_support": 5,
    "anchor_alpha": 1.0,
    "agreement": 1.0,
    "residual_rank": 4,
    "reference_9c": null,
    "allow_unmatched_reference": false
  }
}
```

</details>


#### 52 | `4_latent_10b_property_relevant_private_direction_extraction` — 性质引导的 private direction extraction

- **脚本：** [`4_latent_10b_property_relevant_private_direction_extraction.py`](latent_archive_sources/4_latent_10b_property_relevant_private_direction_extraction.py)
- **结果：** [`4_latent_10b_property_relevant_private_direction_extraction.json`](latent_archive_sources/4_latent_10b_property_relevant_private_direction_extraction.json)
- **实验：** 固定10a的 rank4 父几何及 PF；直接 y、控制 C 的 cross-fitted 性质残差 resC、控制 C+S 的 resCS 三路监督。对比 PCA-native、PLS-native、线性 Ridge direction 和 RBF-KRR 梯度二阶矩的 Active subspace；1/2/4/8D，随机、标签置换、完整 F/PF 及等维控制；区分 joint 与 additive readout，删除训练组重拟合 CKA。
- **结论：** Direct PF 4D KRR Active 相对 PCA ΔSkill +0.225 [0.107,0.350]、随机 +0.182 [0.103,0.251]、ShuffleActive +0.193 [0.086,0.266]；但低于完整 PF（−0.064 [−0.150,−0.007]）。控制 C/CS 后增益不稳定；resCS Active4 相对于条件基线 −0.009 [−0.039,0.032]，joint Active4 +0.025 [−0.016,0.058]。Active directions 的 held-out CKA 约0.5–0.56，稳定性有限。性质指导可比 PCA 更集中地读取边际信号，未证明稳定新增性质信息或特殊 PF 优势。RBF 梯度只是估计器敏感性。
- **图/关键 panel：** a full-space；b 累积梯度能量；c/d direct Ridge/KRR；e/f residual；g joint/additive；h 等维控制；i 配对增益；j 重拟合稳定性；k OOF；l 协议。

![4_latent_10b_property_relevant_private_direction_extraction 原始结果图](4_latent_10b_outputs/4_latent_10b_property_relevant_private_direction_extraction.png)


**重点图解：** 本次重点发现对应 **Panels c/d**、**Panels e/f**、**Panel j**。**Panels c/d** 通过比较PCA、PLS、Ridge direction和RBF-KRR active subspace直接预测，可以看出Direct PF4 KRR Active比PCA高+0.225；**Panels e/f** 通过控制C与CS残差目标重学active direction，可以看出resCS Active4条件增益−0.009，CI跨零；**Panel j** 通过删除训练组后重拟合并计算空间CKA，可以看出active方向稳定性仅约0.50–0.56，不能直接视为统一物理轴。

[打开原始 PNG](latent_archive_sources/4_latent_10b_property_relevant_private_direction_extraction.png)

**原始 JSON 关键数值摘录（未重跑；定义以各阶段 protocol 为准）**

| Condition | Ridge | KRR |
| --- | ---: | ---: |
| direct/PF/Full | 0.1545 | 0.3116 |
| direct/PF/PCA4 | 0.0182 | 0.0154 |
| direct/PF/PLS4 | 0.1129 | 0.1797 |
| direct/PF/Active4 | 0.1258 | 0.2453 |
| resC/PF/Active4 | 0.4019 | 0.3986 |
| resCS/PF/Active4 | 0.3339 | 0.3336 |
| jointCS/PF/Full | 0.4572 | 0.4350 |
| jointCS/PF/Active4 | 0.4459 | 0.3683 |

| Model | Comparison | ΔSkill | 95% CI | Positive seeds |
| --- | ---: | ---: | ---: | ---: |
| Ridge | direct/PF/Active4 - PCA | 0.1051 | [-0.0174, 0.2387] | 5 |
| Ridge | direct/PF/Active4 - Full | -0.0279 | [-0.1239, 0.0920] | 1 |
| Ridge | direct/PF/Active4 - Random | 0.1101 | [0.0112, 0.1927] | 5 |
| Ridge | direct/PF/Active4 - ShuffleActive | 0.1227 | [0.0211, 0.1987] | 5 |
| Ridge | resC/PF/Active4 - baseline | 0.0013 | [-0.0160, 0.0149] | 3 |
| Ridge | resCS/PF/Active4 - baseline | -0.0084 | [-0.0334, 0.0220] | 0 |
| Ridge | jointCS/PF/Active4 - baseline | -0.0192 | [-0.0527, 0.0192] | 1 |
| KRR | direct/PF/Active4 - PCA | 0.2247 | [0.1067, 0.3500] | 5 |
| KRR | direct/PF/Active4 - Full | -0.0644 | [-0.1496, -0.0067] | 0 |
| KRR | direct/PF/Active4 - Random | 0.1816 | [0.1034, 0.2506] | 4 |
| KRR | direct/PF/Active4 - ShuffleActive | 0.1933 | [0.0856, 0.2663] | 5 |
| KRR | resC/PF/Active4 - baseline | -0.0020 | [-0.0305, 0.0186] | 3 |
| KRR | resCS/PF/Active4 - baseline | -0.0089 | [-0.0388, 0.0317] | 1 |
| KRR | jointCS/PF/Active4 - baseline | 0.0247 | [-0.0159, 0.0583] | 3 |

<details>
<summary>原始协议与可靠性检查（JSON，展开查看）</summary>

```json
{
  "protocol": {
    "cohort": "Same 10a trusted common six-gas groups, one CO2 log target. Exact 10a PCA/parent geometry and primary rCCA rank. No nativeS sweep in 10b. Reference checked before run, baselines compared after.",
    "extraction": "Full complements, no independent normalization. Fixed teacher Ridge alpha and centered RBF KRR alpha/gamma; not tuned on outer test. PLS1 native-coordinate Krylov spans via reorthogonalized Arnoldi before rank exhaustion; if exhausted, train PCA/orthogonal completion with effective supervised rank recorded (PF diagnostics). Active = eigenvectors of train-point gradient second moment; supervised linear projection of nonlinear teacher. Scores inherit parent scale; no additional whitening. PCA/PLS are fit in the pulled-back pre-standardization PCA variance metric within each fixed parent subspace, then mapped back and orthonormalized; this avoids isotropic parent PCA/PLS degeneracy. Random orthonormal directions, shuffled labels for both PLS and Active. PCA_F and random removed spans assess specificity. Random seeds distinct from 10a controls.",
    "conditional": "KRR baseline C or C+S, nested hyperparameters chosen on train only. Each training residual uses subfold baseline with its own subtraining-only parameter selection/refitted features. Prediction adds residual correction to separately tuned full-training baseline. Both Ridge and KRR residual readouts share same KRR baseline. JointCS uses C+S concatenated with selected PF scores / sqrt(2), fitted on original y; not additive. Conditional increments compare against exact respective baseline. Residual target is model-specific; not independent physical signal.",
    "evaluation": "Outer 5x5, inner3 by default, all extraction and baseline crossfitting rebuilt in inner partitions. Readout grids exactly 10a. Nested PF method/dim selected only on inner SSE; NestedGate can retain the KRR baseline without residual correction; fixed dim4 exploratory primary comparison. OOF R2/MAE per seed; paired skill = baseline-normalized SSE difference, group bootstrap resamples fixed OOF groups jointly across seeds, unadjusted. Random loss average not ensemble. All extracted dimensions separately reported; do not select winners by outer score.",
    "stability": "Delete 20% outer train groups, refit whole extraction, compare held-out score CKA and raw-coordinate coefficient span overlap on common supported coordinates. No axis sign/identity claim. Outer test labels not used for stability.",
    "maps": "Outer train-local coefficients map scores to original processed spectrum and structure embedding. Stored direction basis, eigenvalues and raw linear derivative matrices for 10c/d; not spectrum generation, causal effect or actual vibrational assignment. Coefficients not necessarily comparable between directions; Active eigenvectors sign arbitrary.",
    "limits": "Potential nonlinear accessibility, not proof of unique information. Teacher gradient can be unstable or model-dependent. Performance is dataset/estimator-specific. Gas and spectra nominally matched, not same membrane. No external validation, no multiple-comparison correction. No discovery claim based on selected rank or directions alone."
  },
  "checks": {
    "finite_OOF": true,
    "group_isolation": true,
    "nested_supervised_extraction": true,
    "crossfit_residual_baselines": true,
    "max_projection_error": 6.217248937900877e-15,
    "10a_baseline_reproduced": true
  },
  "config": {
    "root": null,
    "input_dir": null,
    "checkpoint": null,
    "audit_json": "D:\\TJU\\Automatic experiment\\meso_encoder\\polybench2026\\4_latent_2b_1_outputs\\4_latent_2b_1_co2_extended_annotation_recovery.json",
    "output_dir": null,
    "target": "CO2",
    "gases": [
      "CO2",
      "H2",
      "He",
      "O2",
      "N2",
      "CH4"
    ],
    "seeds": [
      40,
      42,
      123,
      2025,
      2026
    ],
    "device": "cpu",
    "attachment_mode": "indexed",
    "folds": 5,
    "threads": 4,
    "batch_size": 64,
    "poly_dim": 32,
    "ftir_dim": 24,
    "min_positive": 5,
    "min_common_groups": 30,
    "random_controls": 20,
    "stability_repeats": 10,
    "bootstrap": 2000,
    "dpi": 600,
    "curve_points": 800,
    "alpha": 10.0,
    "robust_alphas": [
      1.0,
      100.0
    ],
    "self_test": false,
    "skip_historical": true,
    "skip_krr": true,
    "mapping_alpha": 10.0,
    "regressor": "ridge",
    "inner_folds": 4,
    "iterations": 400,
    "strengths": [
      0.0,
      0.1,
      0.25,
      0.5,
      0.75,
      1.0
    ],
    "alphas": [
      0.1,
      1,
      10
    ],
    "gammas": [
      0.25,
      1,
      4
    ],
    "fg_weights": [
      0.1,
      0.25,
      0.5
    ],
    "beta": 0.75,
    "cca_dim": 4,
    "cca_reg": 0.25,
    "control_alpha": 10.0,
    "betas": [
      0.25,
      0.5,
      0.75
    ],
    "f_weights": [
      0.1,
      0.25,
      0.5
    ],
    "dims": [
      4,
      8,
      12
    ],
    "primary_rank": 4,
    "cca_reg10": 0.25,
    "audit_inner_folds": 3,
    "spectral_view": "raw",
    "grid_step": 5.0,
    "reference_10a": null,
    "allow_unmatched_reference": false,
    "direction_dims": [
      1,
      2,
      4,
      8
    ],
    "primary_dim": 4,
    "direction_random": 3,
    "random_subspaces": 3,
    "direction_refits": 2,
    "teacher_ridge_alpha": 1.0,
    "teacher_krr_alpha": 0.1,
    "teacher_gamma": 1.0,
    "upstream_dir": null
  }
}
```

</details>


#### 53 | `4_latent_10c_trimodal_learnability_property_attribution` — 三视图可学习性与性质归因

- **脚本：** [`4_latent_10c_trimodal_learnability_property_attribution.py`](latent_archive_sources/4_latent_10c_trimodal_learnability_property_attribution.py)
- **结果：** [`4_latent_10c_trimodal_learnability_property_attribution.json`](latent_archive_sources/4_latent_10c_trimodal_learnability_property_attribution.json)
- **实验：** RDKit C、Polymer S、FTIR F。MAXVAR GCCA、pairwise rCCA、预测残差，rank 2/4/6/8；外层训练再分 70% discovery/30% screen，按可迁移性与 marginal/conditional property skill 筛选四象限 Q1–Q4（另有 uncertain）。比较完整子空间、方向筛选及随机控制；RDKit↔FTIR 映射反投影。
- **结论：** 三视图 shared 的 held-out matched-axis r 较高（约0.73），C–S 约0.81，C–F 约0.76，S–F 约0.50。KRR 完整 P_C/P_S/P_F 的 R² 约0.41/0.15/0.28，Q1/Q2 条件筛选未出现稳定增益。C→F 可恢复部分和 residual 的性质 R² 分别约0.263/0.001（见图 l）。低可学习性不等于高性质价值；复杂方向筛选在有限样本下不稳定，转向七空间简化、五预测器及波数解释。
- **图/关键 panel：** a 空间维数；b 双向 transfer；c–f 四象限散点；g shared r；h 象限方向比例；i marginal utility；j conditional CI；k C→F 波数；l scope。

![4_latent_10c_trimodal_learnability_property_attribution 原始结果图](4_latent_10c_outputs/4_latent_10c_trimodal_learnability_property_attribution.png)


**重点图解：** 本次重点发现对应 **Panels c–f**、**Panel g**、**Panel j**。**Panels c–f** 通过按方向跨视图可学习性与性质效用分为Q1–Q4，可以看出可学习性高的方向不一定具有高CO₂增益；**Panel g** 通过比较三模态shared和成对matched-axis相关，可以看出三视图shared r约0.73，S–F相关约0.50；**Panel j** 通过在独立screen/outer评价中测试条件性质贡献，可以看出筛选方向未得到稳定增量；不能将private解释为严格独有信息。

[打开原始 PNG](latent_archive_sources/4_latent_10c_trimodal_learnability_property_attribution.png)

**原始 JSON 关键数值摘录（未重跑；定义以各阶段 protocol 为准）**

| Condition | Ridge | KRR |
| --- | ---: | ---: |
| baseline/C | 0.4893 | 0.4005 |
| baseline/C+S | 0.4653 | 0.3426 |
| baseline/F | 0.3984 | 0.3637 |
| P_C/Full | 0.2977 | 0.4082 |
| P_S/Full | 0.0387 | 0.1521 |
| P_F/Full | 0.2126 | 0.2754 |
| H_CS/Full | 0.0901 | 0.2004 |
| H_CF/Full | 0.2363 | 0.2037 |
| H_SF/Full | 0.0650 | 0.1853 |
| H_CSF/Full | 0.2045 | 0.2332 |
| R_F|C/Full | -0.0062 | 0.0009 |
| R_C|F/Full | 0.2016 | 0.2142 |

<details>
<summary>原始协议与可靠性检查（JSON，展开查看）</summary>

```json
{
  "protocol": {
    "views": "C explicit RDKit, S polymer embedding, F raw FTIR PCA. C and S same primary structure source, not independent physical modalities. Parent scale as 10a. Baseline readouts full train; all decomposition readouts discovery-fit only. Compare quadrant vs its own discovery-fit full and base, not solely historical 10a.",
    "decomposition": "MAXVAR regularized GCCA via sample-space sum of ridge projectors; local maps to consensus and mean of scaled local scores. P_C/P_S/P_F = full complement of local GCCA loading span; native covariance ordering within complements (C correlation covariance). Pair rCCA nonexclusive, H_CF|S conditional residual association. R_m = target minus selected fixed-map prediction from others, with discovery crossfit residuals, not strict orthogonality or statistical independence. R_F|C and R_C|F isolate pair-specific unexplained information. Learned_F|C and Learned_C|F are separately scored out-of-sample predictions, not independent measurements. Observed views matched discovery preprocessing controls are included. Residuals require all specified views at inference.",
    "selection": "Independent discovery/screen subsets in each outer or inner fit set. Discovery fits all preprocessors, translators, decompositions, and fixed per-direction readouts. Screen scores classify directions using KRR marginal or conditional skill with fixed alpha/gamma; learnability uses max of Ridge/KRR and available individual/joint source for private, min over shared member targets of best joint estimator, strictly excluding self. Each fold has its own axes; no global axis ID. Shared conditional utility vs omitted view, for H_CF|S vs S; no conditional quadrant for three-view consensus (no omitted view). Unknown region retained; do not infer zero relevance from uncertain or empty. Empty selections use intercept for marginal and exact base features for joint.",
    "evaluation": "Ridge and KRR hyperparameters tuned in inner CV with selectors reconstructed from scratch. Rank sweep full shared readouts at 2/4/6/8; quadrant selection at fixed primary rank only. Random controls sample same number of axes within the same basis; average individual losses, not ensemble. Fixed OOF group bootstrap unadjusted CI, seeds correlated. Screening skill against discovery mean, out-of-fold R2 across groups per seed, conditional gain against equal discovery fit baseline. Quadrant figure colors indicate screening selection, coordinates heldout score; extreme points clipped only for visualization. Conditional direction coordinates and all memberships stored in JSON.",
    "spectral": "C->F heldout reduced-space predicted and residual displacement squared in reconstructed processed spectrum units (not additive orthogonal energy); local F contribution to shared score and residual score derivative holding other views fixed; squared coefficients unit-energy per direction, average nonempty folds only; not causal vibrational assignment. Named F->C Ridge probe normalized squared coefficient maps and heldout skill, valid concepts only. Directions and plots are model-specific.",
    "stability": "One independent discovery/screen re-partition per outer fit by default; held-out score CKA when both selections nonempty, coverage reported. No axis identity.",
    "limits": "Small discovery/screen sets may yield noisy classifications. Low learnability = insufficient recovery by assessed finite estimators; not proof of unique information. Low utility not evidence of no information. Nominal item pairing not same membrane. No external validation. JSON capped at 10,000,000 bytes; no per-fold full projection matrices or all-model OOF arrays."
  },
  "checks": {
    "finite_OOF": true,
    "group_isolation": true,
    "inner_rebuilt_selectors": true,
    "discovery_screen_isolation": true,
    "shared_no_self_target": true,
    "empty_quadrant_fallback": "training mean for marginal; baseline features only for joint",
    "bootstrap": "fixed OOF group resampling; exploratory unadjusted",
    "10a_baseline_reproduced": true
  },
  "config": {
    "root": null,
    "input_dir": null,
    "checkpoint": null,
    "audit_json": "D:\\TJU\\Automatic experiment\\meso_encoder\\polybench2026\\4_latent_2b_1_outputs\\4_latent_2b_1_co2_extended_annotation_recovery.json",
    "output_dir": null,
    "target": "CO2",
    "gases": [
      "CO2",
      "H2",
      "He",
      "O2",
      "N2",
      "CH4"
    ],
    "seeds": [
      40,
      42,
      123,
      2025,
      2026
    ],
    "device": "cpu",
    "attachment_mode": "indexed",
    "folds": 5,
    "threads": 4,
    "batch_size": 64,
    "poly_dim": 32,
    "ftir_dim": 24,
    "min_positive": 5,
    "min_common_groups": 30,
    "random_controls": 20,
    "stability_repeats": 10,
    "bootstrap": 2000,
    "dpi": 600,
    "curve_points": 800,
    "alpha": 10.0,
    "robust_alphas": [
      1.0,
      100.0
    ],
    "self_test": false,
    "skip_historical": true,
    "skip_krr": true,
    "mapping_alpha": 10.0,
    "regressor": "ridge",
    "inner_folds": 4,
    "iterations": 400,
    "strengths": [
      0.0,
      0.1,
      0.25,
      0.5,
      0.75,
      1.0
    ],
    "alphas": [
      0.1,
      1,
      10
    ],
    "gammas": [
      0.25,
      1,
      4
    ],
    "fg_weights": [
      0.1,
      0.25,
      0.5
    ],
    "beta": 0.75,
    "cca_dim": 4,
    "cca_reg": 0.25,
    "control_alpha": 10.0,
    "betas": [
      0.25,
      0.5,
      0.75
    ],
    "f_weights": [
      0.1,
      0.25,
      0.5
    ],
    "dims": [
      4,
      8,
      12
    ],
    "primary_rank": 4,
    "shared_ranks": [
      2,
      4,
      6,
      8
    ],
    "cca_reg10": 0.25,
    "audit_inner_folds": 3,
    "screen_fraction": 0.3,
    "screen_folds": 3,
    "map_alpha": 0.1,
    "map_gamma": 1.0,
    "read_alpha": 0.1,
    "learn_low": 0.1,
    "learn_high": 0.3,
    "marg_low": 0.01,
    "marg_high": 0.05,
    "cond_low": 0.0,
    "cond_high": 0.02,
    "random_quadrants": 2,
    "quadrant_refits": 1,
    "spectral_view": "raw",
    "grid_step": 5.0,
    "reference_10a": null,
    "allow_unmatched_reference": false,
    "upstream_dir": null
  }
}
```

</details>


#### 54 | `4_latent_10d_model_comparison_spectral_mapping` — 五模型比较与三模态七空间光谱映射

- **脚本：** [`4_latent_10d_model_comparison_spectral_mapping.py`](latent_archive_sources/4_latent_10d_model_comparison_spectral_mapping.py)
- **结果：** [`4_latent_10d_model_comparison_spectral_mapping.json`](latent_archive_sources/4_latent_10d_model_comparison_spectral_mapping.json)
- **实验：** 先构建 triple GCCA rank4，再对 triple complement 做两两 rCCA rank4；private 为所有局部 shared spans 的正交补。两两 shared 仍可能重叠，不是严格七个互斥集合。Ridge/KRR/SVR/RF/CatBoost 比较；双向跨模态映射、波数回投、具名 RDKit 化学 anchor 四路径及条件 private gain。
- **结论：** P_C 独立预测最强（KRR R² 0.411），H_CSF 可迁移性最强（KRR skill 0.650），两者不是同一个维度。基于 C+S 的 PF 条件增益：KRR +0.096、SVR +0.060、CatBoost +0.039，探索性 CI 不跨零；KRR 从0.343到0.441，但仍未稳定超越最强 C-only Ridge 0.489。P_S 无可靠条件增益。C↔F 优于 S↔F；四路径 Carbonyl/Ester/Amide/CH2 主要响应近 1730/1735/1640/2920 cm⁻¹。1600–1800 cm⁻¹ 在 PF loading 占13.8%、CO2 系数能量占30.2%，提示羰基谱带同时含可迁移与性质相关的剩余变化。系数归因非因果；需消融。
- **图/关键 panel：** a 七空间维度；b/c R²/MAE；d transfer；e learnability；f 逐方向散点；g 条件增益；h recoverable/residual；i 双向映射；j 四路径 anchor；k loading/CO2 sensitivity；l 协议。

![4_latent_10d_model_comparison_spectral_mapping 原始结果图](4_latent_10d_outputs/4_latent_10d_model_comparison_spectral_mapping.png)


**重点图解：** 本次重点发现对应 **Panels b/c**、**Panel g**、**Panels j/k**。**Panels b/c** 通过用五种下游模型评价七空间的R²与MAE，可以看出KRR下P_C R²约0.411，显式化学private具有预测力；**Panel g** 通过在C+S基础上加入PF检验条件增益，可以看出KRR+0.096、SVR+0.060、CatBoost+0.039，仍未稳定超越最强C-only；**Panels j/k** 通过四条化学anchor路径反投影并观察羰基谱带系数能量，可以看出Carbonyl/Ester/Amide/CH₂响应约1730/1735/1640/2920 cm⁻¹，提示后续做波段消融。

[打开原始 PNG](latent_archive_sources/4_latent_10d_model_comparison_spectral_mapping.png)

**原始 JSON 关键数值摘录（未重跑；定义以各阶段 protocol 为准）**

| Condition | Ridge | KRR | SVR | RF | CatBoost |
| --- | ---: | ---: | ---: | ---: | ---: |
| C | 0.4893 | 0.4005 | 0.4088 | 0.3657 | 0.4376 |
| S | 0.2296 | 0.2325 | 0.2289 | 0.2543 | 0.2907 |
| F | 0.3984 | 0.3637 | 0.3456 | 0.2492 | 0.2725 |
| C+S | 0.4653 | 0.3426 | 0.3389 | 0.3609 | 0.3772 |
| C+S+F | 0.4894 | 0.3996 | 0.3831 | 0.3572 | 0.3990 |
| P_C | 0.2643 | 0.4112 | 0.2749 | 0.3248 | 0.3689 |
| P_S | -0.0513 | 0.0802 | -0.0389 | 0.0481 | 0.0610 |
| P_F | 0.0791 | 0.1181 | 0.1760 | 0.1381 | 0.1598 |
| H_CS | 0.0524 | 0.1008 | 0.0777 | 0.0739 | 0.1136 |
| H_CF | 0.0137 | 0.1571 | 0.1702 | 0.1607 | 0.1856 |
| H_SF | 0.0878 | 0.1821 | 0.2088 | 0.1830 | 0.1663 |
| H_CSF | 0.2048 | 0.2157 | 0.2092 | 0.2136 | 0.2621 |
| base_C+P_C | 0.4871 | 0.4276 | 0.3956 | 0.3243 | 0.3840 |
| base_S+P_S | 0.4346 | 0.4022 | 0.3928 | 0.3413 | 0.3781 |
| base_F+P_F | 0.4990 | 0.4412 | 0.4002 | 0.3749 | 0.4173 |

同一 stage 的 `conditional_gains`、`diagnostics.named`、`diagnostics.property_maps` 保留全部增量、波数和具名锚点曲线。

<details>
<summary>原始协议与可靠性检查（JSON，展开查看）</summary>

```json
{
  "protocol": {
    "seven_spaces": "Train-only regularized MAXVAR GCCA rank r; pairwise rCCA in complement of triple local spans, each rank r. Pair spans may overlap; private orthogonal to union of all local shared spans. Not exclusive information regions or PID. Consensus average of scaled local scores. Raw pair shared controls in JSON.",
    "validation": "Same trusted structure groups and outer splits as 10a; preprocessing and decomposition repeated within each inner fold. No property labels in decomposition. Readout models selected by inner SSE. Shared and private dimensions differ. Tree models depend on coordinate orientation. Modest hyperparameter grids; not exhaustive.",
    "learnability": "Fixed Ridge/KRR translator parameters, held-out total SSE normalized by training-mean baseline SSE. Local shared targets predicted from other member views only; private predicted from both other full views. Third view prediction recorded for pairs. Mean local skills not unique information or entropy. Per-axis scatter uses fixed KRR maps and held-out single-axis property skill; axes are fold-local, plotted descriptively without selection or global identity.",
    "spectral_mapping": "Fold-local PCA/scaling. Forward C/S->F uses Ridge translator and inverse displacement; reverse F->C/S uses Ridge coefficient chain rule. Named anchors: direct C coordinate forward derivative, S chemical slope times independent translator, F->C decoder sensitivity, heldout observed chemical slope. Each squared curve normalized separately then averaged; no causal or vibrational assignment. Space loading energy is the equally weighted mean of squared, unit-normalized raw-coordinate local coefficients; property sensitivity maps only for Ridge with fixed alpha, not CatBoost importance or nonlinear model sensitivity. FTIR shared contribution differentiates consensus with other view scores fixed.",
    "metrics": "Mean per-seed OOF R2, MAE, RMSE; paired fixed OOF group bootstrap unadjusted CI. Conditional base geometry unchanged; extra private coordinates concatenated without rescaling base. Model_vs_catboost positive means other estimator better. No external validation.",
    "data_limits": "Nominal polymer matched experimental spectra and gas permeability; not necessarily same sample. C and S are two representations of same structure source. Low transfer skill does not prove private independence."
  },
  "checks": {
    "max_reconstruction_error": 2.6645352591003757e-15,
    "group_isolation": true,
    "inner_preprocess_refit": true,
    "complete_oof": true
  },
  "config": {
    "root": null,
    "input_dir": null,
    "checkpoint": null,
    "audit_json": "D:\\TJU\\Automatic experiment\\meso_encoder\\polybench2026\\4_latent_2b_1_outputs\\4_latent_2b_1_co2_extended_annotation_recovery.json",
    "output_dir": null,
    "target": "CO2",
    "gases": [
      "CO2",
      "H2",
      "He",
      "O2",
      "N2",
      "CH4"
    ],
    "seeds": [
      40,
      42,
      123,
      2025,
      2026
    ],
    "device": "cpu",
    "attachment_mode": "indexed",
    "folds": 5,
    "threads": 4,
    "batch_size": 64,
    "poly_dim": 32,
    "ftir_dim": 24,
    "min_positive": 5,
    "min_common_groups": 30,
    "random_controls": 20,
    "stability_repeats": 10,
    "bootstrap": 2000,
    "dpi": 600,
    "curve_points": 800,
    "alpha": 10.0,
    "robust_alphas": [
      1.0,
      100.0
    ],
    "self_test": false,
    "skip_historical": true,
    "skip_krr": true,
    "mapping_alpha": 10.0,
    "regressor": "ridge",
    "inner_folds": 4,
    "iterations": 400,
    "strengths": [
      0.0,
      0.1,
      0.25,
      0.5,
      0.75,
      1.0
    ],
    "alphas": [
      0.1,
      1,
      10
    ],
    "gammas": [
      0.25,
      1,
      4
    ],
    "fg_weights": [
      0.1,
      0.25,
      0.5
    ],
    "beta": 0.75,
    "cca_dim": 4,
    "cca_reg": 0.25,
    "control_alpha": 10.0,
    "betas": [
      0.25,
      0.5,
      0.75
    ],
    "f_weights": [
      0.1,
      0.25,
      0.5
    ],
    "dims": [
      4,
      8,
      12
    ],
    "primary_rank": 4,
    "cca_reg10": 0.25,
    "audit_inner_folds": 3,
    "map_alpha": 0.1,
    "map_gamma": 1.0,
    "property_alpha": 1.0,
    "rf_trees": 150,
    "cat_iterations_scale": 1.0,
    "spectral_view": "raw",
    "grid_step": 5.0,
    "reference_10a": null,
    "allow_unmatched_reference": false,
    "upstream_dir": null
  }
}
```

</details>


#### 55 | `4_latent_10e_carbonyl_shared_private_spectral_audit` — 羰基谱带 shared/private 实验验证

- **脚本：** [`4_latent_10e_carbonyl_shared_private_spectral_audit.py`](latent_archive_sources/4_latent_10e_carbonyl_shared_private_spectral_audit.py)
- **结果：** [`4_latent_10e_carbonyl_shared_private_spectral_audit.json`](latent_archive_sources/4_latent_10e_carbonyl_shared_private_spectral_audit.json)
- **实验：** 71 个羰基阳性有效结构组提取1600–1800 cm⁻¹端点基线校正正向谱带的 area（积分除宽度）、centroid、RMS width、skewness。C/S/CS→四特征，训练内交叉拟合残差；Ridge/KRR/CatBoost预测。消融保持全部111组，在原始波数删带后重新拟合 PCA/GCCA/rCCA；四个等宽不重叠随机带和 fingerprint 窗口对照。
- **结论：** RDKit KRR 对 centroid skill 0.778，比 area 0.366、width 0.226、skew 0.291 高，否定初始“中心难学习”的假设。四矩残差无稳定条件收益。全111组 C+S+PF 删除羰基后 Ridge/KRR/CatBoost R² 从0.499/0.441/0.417降至0.456/0.393/0.384；三者删除损失 CI 均不跨零。相对等宽随机带平均损失，Ridge/CatBoost 初步正向，KRR CI 跨零。仅匹配宽度尚不足排除方差混杂。
- **图/关键 panel：** a cohort；b mean band；c moments；d 可学习性；e 与羰基计数关联；f recoverable/residual；g 条件性质；h 单特征增量；i 重新拟合消融；j loss CI；k relative controls；l limits。

![4_latent_10e_carbonyl_shared_private_spectral_audit 原始结果图](4_latent_10e_outputs/4_latent_10e_carbonyl_shared_private_spectral_audit.png)


**重点图解：** 本次重点发现对应 **Panel d**、**Panels i/j**、**Panel k**。**Panel d** 通过由C/S/CS预测羰基area/centroid/width/skew四矩，可以看出RDKit对centroid skill0.778高于area0.366；**Panels i/j** 通过删除1600–1800 cm⁻¹后从头拟合PCA/GCCA/rCCA，可以看出C+S+PF三模型R²均下降，但删除损失的CI仍跨零；**Panel k** 通过与等宽随机带作负对照，可以看出Ridge/CatBoost初步更敏感，KRR证据不确定。

[打开原始 PNG](latent_archive_sources/4_latent_10e_carbonyl_shared_private_spectral_audit.png)

**原始 JSON 关键数值摘录（未重跑；定义以各阶段 protocol 为准）**

| Condition | Ridge | KRR | CatBoost |
| --- | ---: | ---: | ---: |
| C | 0.4104 | 0.5505 | 0.4676 |
| S | 0.1080 | 0.3822 | 0.3548 |
| CS | 0.3512 | 0.4789 | 0.4476 |
| Obs | 0.1206 | 0.2449 | 0.3722 |
| Pred_C | 0.2503 | 0.3358 | 0.2608 |
| Res_C | -0.0334 | -0.1158 | -0.1562 |
| Pred_S | 0.0754 | 0.0703 | 0.0084 |
| Res_S | 0.0004 | 0.1145 | 0.1309 |
| Pred_CS | 0.2323 | 0.2457 | 0.1187 |
| Res_CS | -0.0310 | 0.0745 | 0.1315 |
| CS+Obs | 0.3675 | 0.3966 | 0.4650 |
| CS+Res | 0.3360 | 0.3619 | 0.4378 |

**全111组消融：**

| Condition | Ridge | KRR | CatBoost |
| --- | ---: | ---: | ---: |
| CS+PF/Full | 0.4990 | 0.4412 | 0.4173 |
| CS+PF/Carbonyl | 0.4565 | 0.3928 | 0.3843 |
| CS+PF/Random1 | 0.4990 | 0.4413 | 0.4155 |
| CS+PF/Random2 | 0.4736 | 0.4091 | 0.3914 |
| CS+PF/Random3 | 0.4898 | 0.4251 | 0.4151 |
| CS+PF/Random4 | 0.4963 | 0.4466 | 0.4038 |
| CS+PF/Fingerprint | 0.4910 | 0.4440 | 0.4181 |

| Model | Comparison | ΔSkill | 95% CI | Positive seeds |
| --- | ---: | ---: | ---: | ---: |
| Ridge | CS+PF/Carbonyl | 0.0413 | [0.0080, 0.0842] | 5 |
| KRR | CS+PF/Carbonyl | 0.0471 | [0.0035, 0.0828] | 5 |
| CatBoost | CS+PF/Carbonyl | 0.0320 | [0.0096, 0.0632] | 5 |

<details>
<summary>原始协议与可靠性检查（JSON，展开查看）</summary>

```json
{
  "protocol": {
    "cohort": "Observables only on groups whose every matched item has positive RDKit carbonyl count/density and at least one full-window spectrum with nonzero positive area and defined width/skewness; independent of CO2 labels. Equal item weight per group among valid spectra. Full-cohort ablation preserves 10d splits; positive-subset deletion scores are evaluation slices of full-trained models, not independent positive-only fits.",
    "band": "1600–1800 cm^-1; linear endpoint baseline; clip oriented intensity to nonnegative; trapezoid area divided by width; first moment, RMS width, standardized third central moment. Default positive-up convention follows 8d; source ordinate units and absorbance/transmittance not independently verified. --band-polarity down is a sensitivity option, not automatically chosen. Composite window includes non-carbonyl modes; not fitted individual peaks. Mean band shape uses valid eligible groups only.",
    "transfer": "Fixed Ridge and centered RBF-KRR maps from training-only C, S and C+S to measured moments, same alpha/gamma as 10d. Held-out per-feature skill vs training mean. Property decomposition uses KRR by default, train predicted moments strictly cross-fitted including structure preprocessing; test predicted from full fit train; residual observed minus predicted. No property labels in these translators. Low skill can reflect limited model/measurement quality, not unique information.",
    "property": "Ridge, KRR, CatBoost, identical nested grids as 10d, inner SSE. All feature transforms and residual cross-fitting refit inside inner folds. Predicted features derive from structure, cannot be claimed to add new input information. Fixed OOF group bootstrap unadjusted exploratory confidence intervals. CO2 log10 Barrer.",
    "ablation": "Delete complete input grid columns before spectral imputation, PCA, triple GCCA and pair rCCA; use exact 10d geometry. Refit models and retune individually. Random controls same 200 cm^-1 width and number of bins, sampled greedily without overlap by fixed seed outside carbonyl and fingerprint; not matched in variance, coverage or chemical content. Fingerprint separate control. Positive deletion loss indicates greater prediction error after removing band. Carbonyl vs random contrast positive means carbonyl deletion hurts more than mean control deletion. Cannot isolate direct causal contribution or distinguish correlated neighboring information.",
    "limits": "Nominal polymer matched spectra and permeability rather than same specimens. Sample conditions unavailable. No external validation or multiple testing correction. Single fixed-rank geometric private is not statistical independence. No interpretation as bond-specific causal effect. Nonlinear predictors compared for utility, no nonlinear coefficient backprojection."
  },
  "checks": {
    "group_isolation": true,
    "complete_oof": true,
    "inner_refit": true,
    "max_reconstruction_error": 2.886579864025407e-15,
    "carbonyl_group_count": 71,
    "cohort_count": 111
  },
  "config": {
    "root": null,
    "input_dir": null,
    "checkpoint": null,
    "audit_json": "D:\\TJU\\Automatic experiment\\meso_encoder\\polybench2026\\4_latent_2b_1_outputs\\4_latent_2b_1_co2_extended_annotation_recovery.json",
    "output_dir": null,
    "target": "CO2",
    "gases": [
      "CO2",
      "H2",
      "He",
      "O2",
      "N2",
      "CH4"
    ],
    "seeds": [
      40,
      42,
      123,
      2025,
      2026
    ],
    "device": "cpu",
    "attachment_mode": "indexed",
    "folds": 5,
    "threads": 4,
    "batch_size": 64,
    "poly_dim": 32,
    "ftir_dim": 24,
    "min_positive": 5,
    "min_common_groups": 30,
    "random_controls": 20,
    "stability_repeats": 10,
    "bootstrap": 2000,
    "dpi": 600,
    "curve_points": 800,
    "alpha": 10.0,
    "robust_alphas": [
      1.0,
      100.0
    ],
    "self_test": false,
    "skip_historical": true,
    "skip_krr": true,
    "mapping_alpha": 10.0,
    "regressor": "ridge",
    "inner_folds": 4,
    "iterations": 400,
    "strengths": [
      0.0,
      0.1,
      0.25,
      0.5,
      0.75,
      1.0
    ],
    "alphas": [
      0.1,
      1,
      10
    ],
    "gammas": [
      0.25,
      1,
      4
    ],
    "fg_weights": [
      0.1,
      0.25,
      0.5
    ],
    "beta": 0.75,
    "cca_dim": 4,
    "cca_reg": 0.25,
    "control_alpha": 10.0,
    "betas": [
      0.25,
      0.5,
      0.75
    ],
    "f_weights": [
      0.1,
      0.25,
      0.5
    ],
    "dims": [
      4,
      8,
      12
    ],
    "primary_rank": 4,
    "cca_reg10": 0.25,
    "audit_inner_folds": 3,
    "map_alpha": 0.1,
    "map_gamma": 1.0,
    "cat_iterations_scale": 1.0,
    "grid_step": 5.0,
    "spectral_view": "raw",
    "band_polarity": "up",
    "residual_translator": "KRR",
    "band_controls": 4,
    "window_seed": 190611,
    "reference_10d": null,
    "allow_unmatched_reference": false,
    "upstream_dir": null
  }
}
```

</details>


#### 56 | `4_latent_10f_carbonyl_spectral_fine_structure_audit` — 羰基精细谱形审计

- **脚本：** [`4_latent_10f_carbonyl_spectral_fine_structure_audit.py`](latent_archive_sources/4_latent_10f_carbonyl_spectral_fine_structure_audit.py)
- **结果：** [`4_latent_10f_carbonyl_spectral_fine_structure_audit.json`](latent_archive_sources/4_latent_10f_carbonyl_spectral_fine_structure_audit.json)
- **实验：** 保持10e的71组与全111组消融。Ester 52、Amide 10、Ketone 4、Carbonate 3、Carboxylic acid 2（操作性 RDKit signature）；控制训练类型均值。保留局部41D谱形、一阶二阶 Savitzky–Golay 导数（7 bins/order2/5 cm⁻¹），组合123D；四个50 cm⁻¹子带移除，训练折内每带两个等宽、方差与覆盖匹配对照。
- **结论：** Ester/Amide 平均中心1727.2/1643.7 cm⁻¹；RDKit centroid skill 0.778 改以类型均值为基线变成−0.694，类型差异解释大部分可学习性。Within-type profile KRR：Ester C 0.26、S −0.02、CS 0.10；Amide −0.45/−2.52/−0.94（n=10）。局部 profile KRR R² 0.473，优于四矩最佳0.372；Ridge C+S+profile+D1+D2 0.538，ΔSkill +0.181，但相对 C-only 未稳定超越，残差增益也不稳。1640附近可学习性高但消融损失小；1700–1800对性质较重要，1750–1800在方差匹配对照下 Ridge ΔSkill +0.047 [0.015,0.094]、CatBoost 亦初步正向。未证实具体物理机制。
- **图/关键 panel：** a types；b type profiles；c learnability；d beyond type mean；e within type；f 波数 skill；g 局部性质；h 条件增益；i/j 消融；k 方差匹配；l 协议。

![4_latent_10f_carbonyl_spectral_fine_structure_audit 原始结果图](4_latent_10f_outputs/4_latent_10f_carbonyl_spectral_fine_structure_audit.png)


**重点图解：** 本次重点发现对应 **Panels d/e**、**Panels f/g**、**Panels i–k**。**Panels d/e** 通过分Ester/Amide化学类型后检查centroid超越类型均值的预测力，可以看出整体centroid skill0.778相对类型均值变成−0.694，类型差异占主要部分；**Panels f/g** 通过用41D局部光谱、导数与性质模型比较四矩，可以看出局部profile KRR R²0.473高于四矩0.372；**Panels i–k** 通过逐50 cm⁻¹子带移除并匹配方差/覆盖对照，可以看出1750–1800区间在Ridge中额外损失约+0.047，仍需独立数据验证。

[打开原始 PNG](latent_archive_sources/4_latent_10f_carbonyl_spectral_fine_structure_audit.png)

**原始 JSON 关键数值摘录（未重跑；定义以各阶段 protocol 为准）**

| Condition | Ridge | KRR | CatBoost |
| --- | ---: | ---: | ---: |
| C | 0.4104 | 0.5505 | 0.4676 |
| CS | 0.3512 | 0.4789 | 0.4476 |
| Obs/Moments | 0.1206 | 0.2449 | 0.3722 |
| Obs/Profile | 0.3947 | 0.4731 | 0.4679 |
| Obs/D1 | 0.4449 | 0.4463 | 0.4486 |
| Obs/D2 | 0.1972 | 0.3780 | 0.3285 |
| Obs/Profile+D1+D2 | 0.4617 | 0.4527 | 0.4208 |
| CS+Obs/Profile | 0.5049 | 0.5403 | 0.5072 |
| CS+Obs/D1 | 0.5245 | 0.5409 | 0.5125 |
| CS+Obs/Profile+D1+D2 | 0.5381 | 0.5250 | 0.5027 |
| Res_CS/Profile+D1+D2 | 0.0357 | 0.2757 | 0.1990 |
| CS+Res_CS/Profile+D1+D2 | 0.4745 | 0.4672 | 0.3746 |

**全111组消融：**

| Condition | Ridge | KRR | CatBoost |
| --- | ---: | ---: | ---: |
| CS+PF/Full | 0.4990 | 0.4412 | 0.4173 |
| CS+PF/Carbonyl | 0.4565 | 0.3928 | 0.3843 |
| CS+PF/1600-1650 | 0.5029 | 0.4395 | 0.4095 |
| CS+PF/1650-1700 | 0.4719 | 0.4066 | 0.4060 |
| CS+PF/1700-1750 | 0.4447 | 0.4115 | 0.3909 |
| CS+PF/1750-1800 | 0.4450 | 0.4082 | 0.4039 |

| Model | Comparison | ΔSkill | 95% CI | Positive seeds |
| --- | ---: | ---: | ---: | ---: |
| Ridge | CS+PF/Carbonyl | 0.0413 | [0.0080, 0.0842] | 5 |
| Ridge | CS+PF/1600-1650 | -0.0038 | [-0.0127, 0.0033] | 2 |
| Ridge | CS+PF/1650-1700 | 0.0264 | [0.0053, 0.0430] | 5 |
| Ridge | CS+PF/1700-1750 | 0.0529 | [0.0254, 0.0992] | 5 |
| Ridge | CS+PF/1750-1800 | 0.0525 | [0.0204, 0.1016] | 5 |
| KRR | CS+PF/Carbonyl | 0.0471 | [0.0035, 0.0828] | 5 |
| KRR | CS+PF/1600-1650 | 0.0016 | [-0.0122, 0.0112] | 1 |
| KRR | CS+PF/1650-1700 | 0.0337 | [0.0017, 0.0572] | 5 |
| KRR | CS+PF/1700-1750 | 0.0290 | [-0.0053, 0.0545] | 4 |
| KRR | CS+PF/1750-1800 | 0.0320 | [-0.0002, 0.0725] | 5 |
| CatBoost | CS+PF/Carbonyl | 0.0320 | [0.0096, 0.0632] | 5 |
| CatBoost | CS+PF/1600-1650 | 0.0076 | [-0.0093, 0.0268] | 4 |
| CatBoost | CS+PF/1650-1700 | 0.0109 | [-0.0055, 0.0253] | 3 |
| CatBoost | CS+PF/1700-1750 | 0.0258 | [0.0072, 0.0535] | 5 |
| CatBoost | CS+PF/1750-1800 | 0.0129 | [-0.0061, 0.0390] | 3 |

<details>
<summary>原始协议与可靠性检查（JSON，展开查看）</summary>

```json
{
  "protocol": {
    "cohort": "Identical 10e splits and positive moment eligibility; local spectra are positive baseline-corrected profiles averaged equally across valid spectra per item then items per structure. Moments averaged per spectrum as in 10e. Ablation uses all groups; positive-only losses are evaluation slices.",
    "local": "Positive clipped endpoint-baseline profile, first and second Savitzky-Golay derivatives (7 bins, order 2, 5 cm^-1 spacing). Features scaled train-only per block; no PCA on local profiles; union balances blocks. Derivatives can amplify noise. Raw ordinate units/polarity not independently verified.",
    "types": "Group-mean RDKit positive motif signatures. Overlapping SMARTS: suppress generic amide when imide/urethane present, ester when carbonate present; compound signatures retained; heuristic not atom-level exclusive subtypes. Type means computed on training groups; within-type metrics compare pooled held-out predictions with training type mean on supported groups, not independent type-only model. Small types descriptive only.",
    "transfer": "Fixed Ridge/KRR mapping C/S/CS to moments and local spectra, per-feature or summed SSE skill vs train mean. KRR (default) or Ridge residual features cross-fitted inside each train split and mapped separately to test. Combined derivative/profile skill averages block skills because units differ. Predicted features only inherit structure information.",
    "ablation": "Four disjoint nominal 50 cm^-1 windows [1600,1650), [1650,1700), [1700,1750), [1750,1800]; 10/10/10/11 grid bins. Match each with same number of bins and endpoint span outside carbonyl using training-only mean spectral variance and finite coverage; greedy nearest nonoverlapping windows within each target, ties seeded. Controls are adaptive matched windows, not fixed randomized frequencies. Match quality logged per outer fold. Delete bins before PCA/GCCA/rCCA and tune all models again. Whole-band removal is reference. Subband losses need not sum to total. Bootstrap on fixed OOF errors, unadjusted exploratory CIs.",
    "limits": "No sample-level matched permeability or molecular-weight metadata; no unique attribution to carbonyl vibrations, no causal attribution, no external validation. Type stratification reduces sample size. Geometry-defined private is not independence."
  },
  "checks": {
    "group_isolation": true,
    "complete_oof": true,
    "inner_refit": true,
    "max_reconstruction_error": 4.440892098500626e-15,
    "cohort_count": 111,
    "carbonyl_group_count": 71
  },
  "config": {
    "root": null,
    "input_dir": null,
    "checkpoint": null,
    "audit_json": "D:\\TJU\\Automatic experiment\\meso_encoder\\polybench2026\\4_latent_2b_1_outputs\\4_latent_2b_1_co2_extended_annotation_recovery.json",
    "output_dir": null,
    "target": "CO2",
    "gases": [
      "CO2",
      "H2",
      "He",
      "O2",
      "N2",
      "CH4"
    ],
    "seeds": [
      40,
      42,
      123,
      2025,
      2026
    ],
    "device": "cpu",
    "attachment_mode": "indexed",
    "folds": 5,
    "threads": 4,
    "batch_size": 64,
    "poly_dim": 32,
    "ftir_dim": 24,
    "min_positive": 5,
    "min_common_groups": 30,
    "random_controls": 20,
    "stability_repeats": 10,
    "bootstrap": 2000,
    "dpi": 600,
    "curve_points": 800,
    "alpha": 10.0,
    "robust_alphas": [
      1.0,
      100.0
    ],
    "self_test": false,
    "skip_historical": true,
    "skip_krr": true,
    "mapping_alpha": 10.0,
    "regressor": "ridge",
    "inner_folds": 4,
    "iterations": 400,
    "strengths": [
      0.0,
      0.1,
      0.25,
      0.5,
      0.75,
      1.0
    ],
    "alphas": [
      0.1,
      1,
      10
    ],
    "gammas": [
      0.25,
      1,
      4
    ],
    "fg_weights": [
      0.1,
      0.25,
      0.5
    ],
    "beta": 0.75,
    "cca_dim": 4,
    "cca_reg": 0.25,
    "control_alpha": 10.0,
    "betas": [
      0.25,
      0.5,
      0.75
    ],
    "f_weights": [
      0.1,
      0.25,
      0.5
    ],
    "dims": [
      4,
      8,
      12
    ],
    "primary_rank": 4,
    "cca_reg10": 0.25,
    "audit_inner_folds": 3,
    "map_alpha": 0.1,
    "map_gamma": 1.0,
    "cat_iterations_scale": 1.0,
    "grid_step": 5.0,
    "spectral_view": "raw",
    "band_polarity": "up",
    "residual_translator": "KRR",
    "band_controls": 4,
    "window_seed": 190611,
    "reference_10d": null,
    "allow_unmatched_reference": false,
    "upstream_dir": null,
    "reference_10e": null,
    "matched_controls": 2,
    "min_type_train": 3,
    "min_type_groups": 8
  }
}
```

</details>


#### 57 | `4_latent_11a_polymer_physical_information_audit` — 高分子物理标签数据审计（此路线已暂停）

- **脚本：** [`4_latent_11a_polymer_physical_information_audit.py`](latent_archive_sources/4_latent_11a_polymer_physical_information_audit.py)
- **结果：** [`4_latent_11a_polymer_physical_information_audit.json`](latent_archive_sources/4_latent_11a_polymer_physical_information_audit.json)
- **实验：** 不训练模型。核对 Bath Dataset.csv、上游 Polymer_Dataset.xlsx 与 meta.csv；按 Item+normalized exact name 匹配，审计单位、覆盖、来源冲突、图谱身份、Tg/Tm 编号偏移及 pooled/within-family 相关性；不做标签纠正。
- **结论：** 111组中 Bath Tg 111、prior Tg 107、一致候选35；Tm 31/107/24；Td 52、Tensile/Young 各47（仅上游）；Morphology 86 amorphous/25 semi-crystalline；无 density、FFV、Mn/Mw/DP、定量结晶度。Tg 118个 same-ID 配对仅30精确一致，39个≤10K，差异中位39.5K；44后出现系统性错位迹象，偏移诊断不能当作修复。860个谱编号中52个归属不一致。CO2历史标签全部复核一致不代表源真值。用户明确决定不引入额外物理描述符、不推进11a_1修复；转向 FTIR 本身隐藏组合信息。
- **图/关键 panel：** a cohort；b coverage；c/d 温度差异；e offset diagnostic；f gases；g morphology；h Tg/CO2；i pooled；j within-family；k candidates；l reliability。

![4_latent_11a_polymer_physical_information_audit 原始结果图](4_latent_11a_outputs/4_latent_11a_polymer_physical_information_audit.png)


**重点图解：** 本次重点发现对应 **Panel b**、**Panels c–e**、**Panel l**。**Panel b** 通过审计Bath与prior中Tg/Tm及力学物性的覆盖，可以看出111组Bath Tg111/prior Tg107，可靠一致候选仅35；**Panels c–e** 通过核对同ID Tg数值差与可能的索引偏移，可以看出118配对仅30精确一致，偏移不能视为修复依据；**Panel l** 通过汇总物理标签可靠性和缺失，可以看出无density、FFV、Mn/Mw等关键量，该路线已暂停。

[打开原始 PNG](latent_archive_sources/4_latent_11a_polymer_physical_information_audit.png)

**原始 JSON 关键数值摘录（未重跑；定义以各阶段 protocol 为准）**

| Label | Bath groups | Prior groups | Agreement groups |
| --- | ---: | ---: | ---: |
| Tg_K | 111 | 107 | 35 |
| Tm_K | 31 | 107 | 24 |
| Td_K | 0 | 52 | 0 |
| tensile_MPa | 0 | 47 | 0 |
| young_MPa | 0 | 47 | 0 |
| density_g_cm3 | 0 | 0 | 0 |
| FFV_fraction | 0 | 0 | 0 |
| FFV_pct | 0 | 0 | 0 |
| Mn_g_mol | 0 | 0 | 0 |
| Mw_g_mol | 0 | 0 | 0 |
| DP | 0 | 0 | 0 |
| crystallinity_pct | 0 | 0 | 0 |

| Label | Source | n | Spearman rho | Within-family rank r |
| --- | ---: | ---: | ---: | ---: |
| Tg_K | bath | 111 | -0.1347 | -0.0308 |
| Tg_K | prior | 107 | -0.3072 | -0.6660 |
| Tg_K | agreement | 35 | -0.4555 | -0.6000 |
| Tm_K | bath | 31 | -0.3095 | -0.0210 |
| Tm_K | prior | 107 | -0.2443 | -0.2978 |
| Tm_K | agreement | 24 | -0.3502 | 0.1727 |
| Td_K | prior | 52 | -0.1660 | 0.2299 |
| tensile_MPa | prior | 47 | -0.2583 | -0.1868 |
| young_MPa | prior | 47 | -0.0607 | -0.3355 |

<details>
<summary>原始协议与可靠性检查（JSON，展开查看）</summary>

```json
{
  "protocol": {
    "cohort": "Exact 10f common Item IDs; archived 2c union groups with matching structure audit hash; equal Item weighting of log10 CO2 checked against 10f. No CV/model fitting in audit. Partition hashes carried for provenance only, not regenerated.",
    "labels": "Explicit unit-bearing headers only; positive finite values except percentage/fraction can be zero. Missing/invalid values not imputed. Prior group label accepted only on ID + normalized exact polymer name. No fuzzy matches, label shifting or correction. Thermal agreement is both values within tolerance, with exact prior-meta agreement when available; group candidate additionally needs all members and within-group range <= tolerance. All variants remain separate. For other continuous fields comparison requires exact equality, typically absent. Bath and prior-only values provisional, not verified sample truth.",
    "morphology": "Bath Category normalized; group label only when all members agree. Not quantitative crystallinity. Other or Mixed family excluded from within-family correlations. No assumed Tm for amorphous.",
    "grouping": "Some union groups contain chemically distinct items grouped conservatively by previous collision audit. Group spread is flagged, not interpreted as measurement variation. All-member means descriptive; strict agreement candidate excludes excessive within-group range.",
    "correlation": "Spearman on available group means; fixed group bootstrap percentile CI, descriptive and unadjusted. Within-family coefficient is pooled correlation of separately standardized within-family ranks for families with >= min-family and variable endpoints; not causal or predictive. Different source supports differ.",
    "offset": "Diagnostic comparisons across candidate item offsets; not identity matching or relabeling. Gas comparison also not a replacement for historical CO2.",
    "limitations": "No directly verified sample-level physics; no independent measurements; no FTIR/structure models trained. Missing density, FFV, MW, DP or crystallinity are explicitly unavailable unless recognized headers exist; no proxies claimed. No source repair from correlations. A reconciled label table is needed before 11b."
  },
  "checks": {
    "group_ids_match": true,
    "item_ids_match": true,
    "CO2_group_log_mean_matches_10f": true,
    "no_label_repair": true,
    "bath_hash_matches_10f": true,
    "2c_audit_hash_matches_10f": true,
    "structure_audit_verified": true,
    "bath_graph_verified": true,
    "prior_excel_available": true,
    "prior_meta_available": true
  },
  "config": {
    "root": null,
    "input_dir": null,
    "output_dir": null,
    "reference_10f": null,
    "reference_2c": null,
    "audit_json": null,
    "bath_csv": null,
    "bath_graphs": null,
    "prior_xlsx": null,
    "prior_meta": null,
    "prior_graphs": null,
    "target": "CO2",
    "seeds": [
      40,
      42,
      123,
      2025,
      2026
    ],
    "device": "cpu",
    "bootstrap": 2000,
    "temp_tolerance": 10.0,
    "min_family": 5,
    "dpi": 200
  }
}
```

</details>


#### 58 | `4_latent_11b_spectral_interaction_mapping` — 全光谱双窗口线性与非线性交互地图

- **脚本：** [`4_latent_11b_spectral_interaction_mapping.py`](latent_archive_sources/4_latent_11b_spectral_interaction_mapping.py)
- **结果：** [`4_latent_11b_spectral_interaction_mapping.json`](latent_archive_sources/4_latent_11b_spectral_interaction_mapping.json)
- **实验：** 600–3600 cm⁻¹，30个100 cm⁻¹不重叠窗口，435种配对，保留内部原始谱形。线性核加和、RBF非线性加和、再加中心化及尺度归一化的核 Hadamard product；固定 gamma 与交互权重、nested alpha。每折训练内筛选 DirectGain/DirectBest/ConditionalGain/ConditionalBest，RDKit条件核对照及随机配对、19次全搜索标签置换。
- **结论：** 435对中150对交互增益为正，中位−0.0128；控制C后49对为正，只有2对整体略超 C kernel。最高固定线性/加和/交互 R² 0.329/0.266/0.245 均为事后筛选。严格筛选下 single 0.035、DirectBest additive 0.075、interaction −0.016；条件 additive 0.346、interaction 0.300。Raw FTIR Ridge R² 0.480，PCA24 Ridge 0.402，C Ridge 0.439（本阶段预处理不同）；MAE 未同步改善。未支持稳定双带非加性交互，不能否定所有非线性。1100–1200、1700–1800反复入选；2100–2700需警惕低方差背景。原计划11c全谱性质引导提取取消，改做相似聚合物局部化学变化。
- **图/关键 panel：** a single；b–d pair maps；e interaction−additive；f C条件交互；g total gain；h selection；i nested；j CI；k permutation；l limits。

![4_latent_11b_spectral_interaction_mapping 原始结果图](4_latent_11b_outputs/4_latent_11b_spectral_interaction_mapping.png)


**重点图解：** 本次重点发现对应 **Panels b–e**、**Panels h/i**、**Panel k**。**Panels b–e** 通过30个100 cm⁻¹窗口两两比较线性/RBF加和/中心化核交互，可以看出435对中150对有正交互增益，增益中位−0.0128；**Panels h/i** 通过将最优子带选择放进内层CV，可以看出严格评估中交互R²−0.016，未建立稳定增益；**Panel k** 通过用标签置乱与全搜索负对照评估选择偏差，可以看出不能将事后最佳band pair视为可泛化谱带机制。

[打开原始 PNG](latent_archive_sources/4_latent_11b_spectral_interaction_mapping.png)

**原始 JSON 关键数值摘录（未重跑；定义以各阶段 protocol 为准）**

| Model | R² | MAE | Skill |
| --- | ---: | ---: | ---: |
| C / Ridge | 0.4395 | 0.6310 | 0.4541 |
| C / KRR | 0.4090 | 0.5918 | 0.4249 |
| S / Ridge | 0.2375 | 0.7612 | 0.2576 |
| S / KRR | 0.2493 | 0.7522 | 0.2694 |
| C+S / Ridge | 0.4456 | 0.6531 | 0.4602 |
| C+S / KRR | 0.3456 | 0.6761 | 0.3630 |
| F / Ridge | 0.4019 | 0.6437 | 0.4182 |
| F / KRR | 0.4006 | 0.6447 | 0.4167 |
| RawFTIR / Ridge | 0.4802 | 0.6355 | 0.4943 |
| RawFTIR / KRR | 0.3203 | 0.6907 | 0.3388 |
| C+RawFTIR / Ridge | 0.4401 | 0.6286 | 0.4551 |
| C+RawFTIR / KRR | 0.4047 | 0.6215 | 0.4205 |
| C+PCA24 / Ridge | 0.4510 | 0.6231 | 0.4655 |
| C+PCA24 / KRR | 0.4266 | 0.6148 | 0.4417 |
| C kernel | 0.4363 | 0.5830 | 0.4515 |
| Selected single | 0.0348 | 0.8290 | 0.0612 |
| DirectGain / Linear | 0.0574 | 0.8403 | 0.0834 |
| DirectGain / Additive | 0.1078 | 0.8096 | 0.1319 |
| DirectGain / Interaction | 0.0312 | 0.8435 | 0.0579 |
| DirectBest / Linear | 0.0773 | 0.8285 | 0.1029 |
| DirectBest / Additive | 0.0754 | 0.8211 | 0.1003 |
| DirectBest / Interaction | -0.0162 | 0.8545 | 0.0111 |
| ConditionalGain / C+Additive | 0.3982 | 0.6279 | 0.4142 |
| ConditionalGain / C+Interaction | 0.3225 | 0.6937 | 0.3410 |
| ConditionalBest / C+Additive | 0.3460 | 0.6624 | 0.3634 |
| ConditionalBest / C+Interaction | 0.2997 | 0.6915 | 0.3181 |

| Model | Comparison | ΔSkill | 95% CI | Positive seeds |
| --- | ---: | ---: | ---: | ---: |
| KRR | DirectGain interaction vs additive | -0.0740 | [-0.2429, 0.0185] | 0 |
| KRR | DirectBest interaction vs additive | -0.0892 | [-0.2112, -0.0205] | 1 |
| KRR | ConditionalGain interaction vs additive | -0.0733 | [-0.2044, -0.0035] | 0 |
| KRR | ConditionalBest interaction vs additive | -0.0453 | [-0.1294, 0.0131] | 1 |

<details>
<summary>原始协议与可靠性检查（JSON，展开查看）</summary>

```json
{
  "protocol": {
    "windows": "Fixed disjoint 100 cm^-1 windows by default; last includes 3600 endpoint. Retain group-mean profiles, train-supported bins and training median imputation; each window centered and scaled by total train RMS energy. No individual peak assignments.",
    "kernels": "Centered train-trace normalized linear/RBF kernels; pair linear and additive = mean of two window kernels; interaction = additive + weight × centered normalized elementwise product of centered window RBF kernels. Same main effects, fixed gamma and weight, same alpha search. C+ versions add same centered RDKit RBF kernel; no C-window product.",
    "selection": "Every outer train is split again; each candidate and kernel gets independent alpha by pooled inner SSE. DirectGain/ConditionalGain choose greatest inner additive-to-interaction SSE reduction; DirectBest/ConditionalBest choose lowest inner interaction SSE; Selected single chooses lowest inner RBF SSE. Only selected pipelines estimate adaptive-search generalization. Fixed-pair maps are exploratory, no post-hoc top pair significance claim.",
    "controls": "Global group-label permutations repeat entire pair/alpha search with permuted outcomes held out; empirical p is coarse and requires exchangeability. Global label permutations test a global signal-null, not a conditional null of no interaction given RDKit or the main effects. Random pairs selected independent of labels per outer fold, same two windows and nested tuning, loss averaged; not variance-matched. Fixed CatBoost readout uses inner-selected best pairs, identical untuned settings for full baselines; not evidence for isolated nonlinear interaction.",
    "metrics": "R2 and MAE per seed averaged; paired skill = SSE reduction / outer train-mean prediction SSE. Fixed OOF group bootstrap resamples the same groups across seeds; unadjusted exploratory intervals, not refit or external validation.",
    "limitations": "A product kernel can change regularization and capacity; positive results show predictive nonadditivity relative to these models, not physical interactions or unique information. Trace normalization may amplify weak/noisy bands. Nominal polymer identity pairing, not same-specimen spectroscopy and permeability. Prior research used same cohort; no independent validation. No Tg or other physical labels used."
  },
  "checks": {
    "group_isolation": true,
    "all_oof_filled_once": true,
    "inner_preprocessing_refit": true,
    "window_partition_exact": true,
    "number_pairs": 435,
    "permutations": 19,
    "pair_alpha_tuned_inside_outer_train": true,
    "no_physical_labels": true,
    "groups": 111
  },
  "config": {
    "root": null,
    "input_dir": null,
    "checkpoint": null,
    "audit_json": "D:\\TJU\\Automatic experiment\\meso_encoder\\polybench2026\\4_latent_2b_1_outputs\\4_latent_2b_1_co2_extended_annotation_recovery.json",
    "output_dir": null,
    "target": "CO2",
    "gases": [
      "CO2",
      "H2",
      "He",
      "O2",
      "N2",
      "CH4"
    ],
    "seeds": [
      40,
      42,
      123,
      2025,
      2026
    ],
    "device": "cpu",
    "attachment_mode": "indexed",
    "folds": 5,
    "threads": 4,
    "batch_size": 64,
    "poly_dim": 32,
    "ftir_dim": 24,
    "min_positive": 5,
    "min_common_groups": 30,
    "random_controls": 20,
    "stability_repeats": 10,
    "bootstrap": 2000,
    "dpi": 600,
    "curve_points": 800,
    "alpha": 10.0,
    "robust_alphas": [
      1.0,
      100.0
    ],
    "self_test": false,
    "skip_historical": true,
    "skip_krr": true,
    "mapping_alpha": 10.0,
    "regressor": "ridge",
    "inner_folds": 4,
    "iterations": 400,
    "strengths": [
      0.0,
      0.1,
      0.25,
      0.5,
      0.75,
      1.0
    ],
    "alphas": [
      0.1,
      1,
      10
    ],
    "gammas": [
      0.25,
      1,
      4
    ],
    "fg_weights": [
      0.1,
      0.25,
      0.5
    ],
    "beta": 0.75,
    "cca_dim": 4,
    "cca_reg": 0.25,
    "control_alpha": 10.0,
    "betas": [
      0.25,
      0.5,
      0.75
    ],
    "f_weights": [
      0.1,
      0.25,
      0.5
    ],
    "dims": [
      4,
      8,
      12
    ],
    "upstream_dir": null,
    "reference_10f": null,
    "allow_unmatched_reference": false,
    "audit_inner_folds": 3,
    "window_width": 100,
    "window_gamma": 1.0,
    "interaction_weight": 1.0,
    "permutations": 19,
    "random_pairs": 5,
    "search_seed": 191119,
    "cat_iterations": 180,
    "skip_catboost": false,
    "spectral_view": "raw",
    "grid_step": 5.0
  }
}
```

</details>


#### 59 | `4_latent_11c_matched_polymer_latent_change_audit` — 相似聚合物配对及三潜空间变化热图

- **脚本：** [`4_latent_11c_matched_polymer_latent_change_audit.py`](latent_archive_sources/4_latent_11c_matched_polymer_latent_change_audit.py)
- **结果：** [`4_latent_11c_matched_polymer_latent_change_audit.json`](latent_archive_sources/4_latent_11c_matched_polymer_latent_change_audit.json)
- **实验：** 111组6105个唯一无向配对。独立化学参照为周期 trimer Morgan radius2 sparse count Tanimoto；另用 binary fingerprint 敏感性。同骨架、保留两连接端点、同单位置标记核心、单无环键切割/H 替换；排除结构歧义组、不以性质筛选；按连接环境分组且方向统一。相同化学聚类顺序画 Chemical/C/S/F 距离（各自全局中位数归一）、距离百分位差、|ΔlogP|；比较相同修饰的方向余弦和差谱回投。
- **结论：** 129严格候选涉及59端点，122对双A级；另4同骨架近似、25指纹近似。化学距离相关 C/S/F 0.479/0.537/0.284；严格配对 |Δy| 相关0.457/0.342/0.522，FTIR最高。仅A级且排除PVA后0.410/0.263/0.453（历史对OOF之外描述性补查）。RDKit 同修饰方向较一致、FTIR 较异质。13对同连接环境甲基移除的平均差谱 PCA重构 r=0.954、能量91.4%，最大变化1140 cm⁻¹，11/13性质增加，中位ΔlogP +0.634。全数据描述性 PCA，配对非独立，不作预测结论。
- **图/关键 panel：** a–d 四空间；e–g percentile difference；h |ΔCO2|；i concordance；j 局部位移；k disjoint-pair direction cosine；l 实测/重构差谱。

![4_latent_11c_matched_polymer_latent_change_audit 原始结果图](4_latent_11c_outputs/4_latent_11c_matched_polymer_latent_change_audit.png)


**重点图解：** 本次重点发现对应 **Panels a–d**、**Panel h**、**Panel l**。**Panels a–d** 通过按同一化学聚类顺序绘制Chemical/C/S/F距离矩阵，可以看出全组化学距离关联C/S/F约0.479/0.537/0.284；**Panel h** 通过对129个严格配对比较潜空间距离与|ΔlogP|，可以看出F相关约0.522，S约0.342；仅描述性非预测能力；**Panel l** 通过对同连接环境甲基移除比较实测差谱与PCA回投，可以看出13对平均差谱r约0.954、能量91.4%，局部谱响应可恢复。

[打开原始 PNG](latent_archive_sources/4_latent_11c_matched_polymer_latent_change_audit.png)

**原始 JSON 关键数值摘录（未重跑；定义以各阶段 protocol 为准）**

| Space | Global geometry rho | All |Δy| rho | Strict |Δy| rho | Strict median relative distance |
| --- | ---: | ---: | ---: | ---: |
| C | 0.4789 | 0.1564 | 0.4574 | 0.4931 |
| S | 0.5368 | 0.0746 | 0.3420 | 0.5190 |
| F | 0.2842 | 0.1788 | 0.5219 | 0.6404 |
| chemical | — | 0.1230 | 0.3417 | 0.5851 |

**配对记录：** `matched_pairs`（结构名、PSMILES、edit、environment、距离、性质变化）；`transformation_summary`；完整热图矩阵、原始光谱和 PCA map 均保留。

<details>
<summary>原始协议与可靠性检查（JSON，展开查看）</summary>

```json
{
  "protocol": {
    "scope": "Descriptive all-cohort geometry; PCA/centering/scaling fitted to full cohort, not prediction or holdout. No property labels used to select pairs, transformations or latent coordinates. No supervised prediction in 11c.",
    "chemical": "Morgan radius 2 sparse count Tanimoto distance on audited periodic trimer graph. Binary Morgan 2048-bit sensitivity. Both constitution-only; finite repeat graph is approximate, not a universal polymer canonicalizer. Group cross-item distance averaged; diagonal forced zero, within-group max stored. Chemical reference independent of 35 concept vector but not independent of RDKit toolkit.",
    "matching": "Strict = identical attachment-to-attachment backbone graph (block-cut path retains entire ring blocks), identical single-site marked common core retaining both attachments, one acyclic single bond cut / H replacement, max edit atoms and min retained heavy fraction. Can modify pendant ring substituents. No backbone substitution or multi-site edit in strict. Largest core chosen; ambiguous transformation labels excluded from direction summaries. Repeated transforms grouped by fragment labels and attachment atom/neighbors, not by fragment labels alone. Near = same backbone or different backbone above count Tanimoto threshold; not a controlled chemical modification. Constitution-only; stereochemistry/architecture and provisional identities need review. Groups with multiple distinct canonical repeat graphs excluded from match list.",
    "geometry": "C = active standardized concepts; S32/F24 = native variance PCA, scalar block RMS dispersion normalization; sensitivity includes PC-whitened Euclidean and full native S/F. Matrices aligned in one chemical average-linkage order. Heatmap distances divided by median all off-diagonal distances, capped for display; not common physical units. Percentile differences describe relative expansion/compression, not learning or information content.",
    "delta": "Strict transformation orientation is lexicographic fragment A->B, not reaction direction or causal effect. Signed property delta log10 Barrer. Direction cosine compared within same view and transformation; shared-endpoint comparisons separately from disjoint (still dependent). Raw spectra differ on observed joint bins; PCA map is low-rank reconstruction of same differences, not chemical probe coefficients.",
    "statistics": "Spearman upper triangles descriptive; node-label permutation for global chemistry versus view association (exchangeability assumption; unadjusted). Pair rows share samples and are dependent. No pairwise IID p-values, no inference from selected largest property changes.",
    "limitations": "Nominal identity FTIR/CO2 pairing, not same sample; spectrum differences may reflect measurement/sample state. Raw distances use group-mean spectra with equal Item weighting; missing bins median-imputed only for descriptive PCA. No external validation, no causal chemical effect. No extra physical labels."
  },
  "checks": {
    "n_groups": 111,
    "n_items": 118,
    "n_unique_pairs": 6105,
    "symmetric_matrices": true,
    "order_is_permutation": true,
    "all_strict_same_backbone": true,
    "ambiguous_groups_excluded_from_matches": true,
    "property_not_used_for_structure_matching_or_order": true,
    "descriptive_no_CV_claim": true,
    "synthetic_representations": false
  },
  "config": {
    "root": null,
    "input_dir": null,
    "checkpoint": null,
    "audit_json": "D:\\TJU\\Automatic experiment\\meso_encoder\\polybench2026\\4_latent_2b_1_outputs\\4_latent_2b_1_co2_extended_annotation_recovery.json",
    "output_dir": null,
    "target": "CO2",
    "gases": [
      "CO2",
      "H2",
      "He",
      "O2",
      "N2",
      "CH4"
    ],
    "seeds": [
      40,
      42,
      123,
      2025,
      2026
    ],
    "device": "cpu",
    "attachment_mode": "indexed",
    "folds": 5,
    "threads": 4,
    "batch_size": 64,
    "poly_dim": 32,
    "ftir_dim": 24,
    "min_positive": 5,
    "min_common_groups": 30,
    "random_controls": 20,
    "stability_repeats": 10,
    "bootstrap": 2000,
    "dpi": 600,
    "curve_points": 800,
    "alpha": 10.0,
    "robust_alphas": [
      1.0,
      100.0
    ],
    "self_test": false,
    "skip_historical": true,
    "skip_krr": true,
    "mapping_alpha": 10.0,
    "regressor": "ridge",
    "inner_folds": 4,
    "iterations": 400,
    "strengths": [
      0.0,
      0.1,
      0.25,
      0.5,
      0.75,
      1.0
    ],
    "alphas": [
      0.1,
      1,
      10
    ],
    "gammas": [
      0.25,
      1,
      4
    ],
    "fg_weights": [
      0.1,
      0.25,
      0.5
    ],
    "beta": 0.75,
    "cca_dim": 4,
    "cca_reg": 0.25,
    "control_alpha": 10.0,
    "betas": [
      0.25,
      0.5,
      0.75
    ],
    "f_weights": [
      0.1,
      0.25,
      0.5
    ],
    "dims": [
      4,
      8,
      12
    ],
    "upstream_dir": null,
    "reference_11b": null,
    "allow_unmatched_reference": false,
    "max_edit_atoms": 8,
    "min_core_fraction": 0.6,
    "near_similarity": 0.6,
    "node_permutations": 199,
    "spectral_view": "raw",
    "grid_step": 5.0,
    "self_test_audit": null,
    "self_test_groups": null
  }
}
```

</details>


#### 60 | `4_latent_11d_matched_polymer_property_delta_learning` — 匹配聚合物有符号性质变化预测

- **脚本：** [`4_latent_11d_matched_polymer_property_delta_learning.py`](latent_archive_sources/4_latent_11d_matched_polymer_property_delta_learning.py)
- **结果：** [`4_latent_11d_matched_polymer_property_delta_learning.json`](latent_archive_sources/4_latent_11d_matched_polymer_property_delta_learning.json)
- **实验：** 129对/59端点，5 seeds×五端点块的15个单/双块测试单元（75 cells）；每个 seed 每对测试一次。训练排除两个测试块、内层端点隔离；PCA/scalers train-only。ΔC/ΔS/ΔF 按训练 RMS 尺度平衡后拼接；Ridge/KRR nested、CatBoost固定参数。所有预测反对称。ΔCS→ΔF Ridge，训练边 residual 交叉拟合排除共享端点；比较直接Δ和绝对值模型作差。
- **结论：** Ridge ΔCO2 zero-skill C0.634/S0.096/F0.455，CS0.666最高，CSF0.619，光谱残差−0.477。R² C0.619/S0.057/F0.432；MAE 0.645/1.029/0.783；方向准确率72.8/63.3/74.2%。ΔC→ΔF skill0.229、ΔS0.022、ΔCS0.242。CSF−CS、CSR−CS等所有CI跨零。1100–1140与1700–1750 cm⁻¹系数敏感，不能当因果峰。排除6个 |Δy|>3极端对的事后重评价（未重训）显示CSF0.446 vs CS0.418，待验证。结论：距离关联不等于有符号定量预测；相同修饰响应依赖环境可能值得研究。
- **图/关键 panel：** a edge coverage；b zero-skill；c MAE；d direction；e signed scatter；f transfer；g conditional CI；h absolute vs delta；i/j 光谱系数；k repeated edits；l checks。

![4_latent_11d_matched_polymer_property_delta_learning 原始结果图](4_latent_11d_outputs/4_latent_11d_matched_polymer_property_delta_learning.png)


**重点图解：** 本次重点发现对应 **Panels b–d**、**Panel g**、**Panels i/j**。**Panels b–d** 通过endpoint-disjoint OOF比较Ridge/KRR/CatBoost的有符号ΔCO₂，可以看出Ridge zero-skill C0.634/S0.096/F0.455；**Panel g** 通过比较CS、CSF、结构预测谱残差等条件增益并bootstrap，可以看出CSF不稳定优于CS，CI多跨零；**Panels i/j** 通过将ΔFTIR预测系数反投影至600–3600 cm⁻¹，可以看出1100–1140和1700–1750显著敏感，不构成因果吸收峰证据。

[打开原始 PNG](latent_archive_sources/4_latent_11d_matched_polymer_property_delta_learning.png)

**原始 JSON 关键数值摘录（未重跑；定义以各阶段 protocol 为准）**

| Model/condition | Zero-skill | R² | MAE | Direction accuracy |
| --- | ---: | ---: | ---: | ---: |
| Ridge|C | 0.6341 | 0.6185 | 0.6447 | 0.7281 |
| Ridge|S | 0.0957 | 0.0571 | 1.0288 | 0.6328 |
| Ridge|F | 0.4552 | 0.4319 | 0.7826 | 0.7422 |
| Ridge|CS | 0.6660 | 0.6517 | 0.6527 | 0.7359 |
| Ridge|CF | 0.5648 | 0.5462 | 0.7155 | 0.7422 |
| Ridge|SF | 0.4289 | 0.4045 | 0.7904 | 0.7312 |
| Ridge|CSF | 0.6191 | 0.6028 | 0.6703 | 0.7266 |
| Ridge|R | -0.4769 | -0.5400 | 1.1883 | 0.5656 |
| Ridge|CSR | 0.5899 | 0.5724 | 0.6860 | 0.7406 |
| Ridge|Fraw | 0.4618 | 0.4388 | 0.7750 | 0.7469 |
| KRR|C | 0.2532 | 0.2213 | 0.7617 | 0.7422 |
| KRR|S | 0.0651 | 0.0251 | 1.0276 | 0.6219 |
| KRR|F | 0.3662 | 0.3391 | 0.8128 | 0.7547 |
| KRR|CS | 0.3593 | 0.3319 | 0.7617 | 0.7297 |
| KRR|CF | 0.2683 | 0.2370 | 0.8156 | 0.7344 |
| KRR|SF | 0.3288 | 0.3001 | 0.8175 | 0.7312 |
| KRR|CSF | 0.3433 | 0.3153 | 0.7625 | 0.7531 |
| KRR|R | -0.2211 | -0.2732 | 1.1344 | 0.5391 |
| KRR|CSR | 0.3451 | 0.3171 | 0.7756 | 0.7547 |
| KRR|Fraw | 0.3485 | 0.3207 | 0.8120 | 0.7453 |
| CatBoost|C | 0.4260 | 0.4015 | 0.7105 | 0.7422 |
| CatBoost|S | 0.0880 | 0.0490 | 1.0034 | 0.6219 |
| CatBoost|F | 0.3577 | 0.3303 | 0.7908 | 0.6984 |
| CatBoost|CS | 0.3484 | 0.3205 | 0.7941 | 0.6984 |
| CatBoost|CF | 0.4113 | 0.3861 | 0.7381 | 0.7172 |
| CatBoost|SF | 0.3132 | 0.2839 | 0.8501 | 0.6813 |
| CatBoost|CSF | 0.3675 | 0.3404 | 0.7878 | 0.7094 |
| CatBoost|R | -0.1348 | -0.1832 | 1.0602 | 0.5266 |
| CatBoost|CSR | 0.3361 | 0.3077 | 0.7899 | 0.6953 |
| CatBoost|Fraw | 0.2916 | 0.2613 | 0.8721 | 0.7016 |
| zero | 0.0000 | -0.0427 | 1.0086 | 0.0000 |
| transform_mean | 0.0488 | 0.0082 | 0.9550 | 0.2594 |
| absoluteRidge|C | 0.6525 | 0.6376 | 0.6488 | 0.6406 |
| absoluteRidge|S | 0.1362 | 0.0993 | 0.9626 | 0.6469 |
| absoluteRidge|F | 0.4988 | 0.4774 | 0.7261 | 0.7484 |
| absoluteRidge|CSF | 0.5750 | 0.5568 | 0.6739 | 0.7391 |

| Model | Comparison | ΔSkill | 95% CI | Positive seeds |
| --- | ---: | ---: | ---: | ---: |
| Models | Ridge|CSF-CS | -0.0469 | [-0.1223, 0.1082] | 0 |
| Models | Ridge|CSR-CS | -0.0761 | [-0.1745, 0.0854] | 1 |
| Models | Ridge|CSR-CSF | -0.0292 | [-0.1152, 0.0158] | 2 |
| Models | KRR|CSF-CS | -0.0160 | [-0.1106, 0.0852] | 1 |
| Models | KRR|CSR-CS | -0.0142 | [-0.1719, 0.0715] | 2 |
| Models | KRR|CSR-CSF | 0.0017 | [-0.0988, 0.0510] | 2 |
| Models | CatBoost|CSF-CS | 0.0191 | [-0.0946, 0.0607] | 5 |
| Models | CatBoost|CSR-CS | -0.0123 | [-0.0428, 0.0332] | 1 |
| Models | CatBoost|CSR-CSF | -0.0314 | [-0.0680, 0.0695] | 0 |

<details>
<summary>原始协议与可靠性检查（JSON，展开查看）</summary>

```json
{
  "protocol": {
    "splits": "Five blocks of matched polymer endpoints; all nonempty unordered block pairs evaluated. Within block test uses 80% nodes for training, cross-block test uses 60% before dropping isolated nodes. Each edge once per seed; train excludes both held-out blocks; inner validation repeated endpoint holdouts, topology only. Not historical 5-fold absolute-property partitions.",
    "models": "Ridge/KRR nested SSE alpha/gamma; fixed CatBoost depth3 with plus/minus augmentation. Predictions antisymmetric; zero is no property change. Transformation mean from training only (zero if unseen). AbsoluteRidge fits node logP alpha=1 then differences, not tuned. Fraw retained as full spectrum comparator.",
    "residual": "Ridge delta translator C+S to F, fixed alpha. Each training edge residual removes all training edges touching either endpoint from translator regression, but shares training-only unsupervised PCA/scales; outer test never fits any transform. R is prediction residual, not orthogonal or statistically independent private info.",
    "preprocessing": "Train-endpoint median imputation, active columns, native PCA32/24, C z-score; equal block RMS on train-node and train-pair differences. Cached diagnostic uses train-centered native distance Gram, possible prior full-cohort imputation/column filtering and rounded distances, no global PCA scores used.",
    "metrics": "Zero-skill uses sum squared true oriented delta as denominator; conventional R2 depends on arbitrary orientation. MAE log10 Barrer, sign accuracy excluding observed ties, predicted zero counted incorrect. All 129 edges weighted equally; grade A descriptive sensitivity on same fits.",
    "bootstrap": "Fixed-OOF endpoint multinomial bootstrap, product endpoint multiplicities, shared weights across seeds. Approximate dependent-edge uncertainty, no full refit, no multiplicity correction, not independent evidence.",
    "attribution": "Fold Ridge coefficients mapped to original wavenumbers through local PCA/scales, holding other inputs fixed; squared unit directions pooled by test edge count, signed mean and sign agreement. Model sensitivity, not peak response or causal mechanism.",
    "limits": "Matched graph candidates are observational, not experimental controlled modifications. Spectra and permeability nominally identity paired, not same specimen. Dominant families and shared endpoints; no extrapolation to new chemistry or external validation. Fixed CatBoost is not optimized."
  },
  "checks": {
    "endpoint_disjoint_outer_and_inner": true,
    "each_pair_once_per_seed": true,
    "all_predictions_finite": true,
    "antisymmetry_checked_all_delta_models": true,
    "min_train_pairs": 35,
    "min_test_pairs": 1,
    "min_residual_map_pairs": 24,
    "cached_geometry_diagnostic": false,
    "n_outer_cells": 75
  },
  "config": {
    "root": null,
    "reference_11c": null,
    "output_dir": null,
    "input_dir": null,
    "checkpoint": null,
    "audit_json": null,
    "target": "CO2",
    "device": "cpu",
    "seeds": [
      40,
      42,
      123,
      2025,
      2026
    ],
    "folds": 5,
    "inner_folds": 3,
    "threads": 4,
    "poly_dim": 32,
    "ftir_dim": 24,
    "bootstrap": 2000,
    "dpi": 300,
    "translator_alpha": 1.0,
    "cat_iterations": 150,
    "skip_catboost": false,
    "cached_geometry": false,
    "grade_a_only": false,
    "self_test": false
  }
}
```

</details>


#### 61 | `4_latent_11e_polymer_task_specific_finetuning` — 预训练 Polymer Transformer 下游轻量微调

- **脚本：** [`4_latent_11e_polymer_task_specific_finetuning.py`](latent_archive_sources/4_latent_11e_polymer_task_specific_finetuning.py)
- **结果：** [`4_latent_11e_polymer_task_specific_finetuning.json`](latent_archive_sources/4_latent_11e_polymer_task_specific_finetuning.json)
- **实验：** 复用11d 75 cells。原始 weight/1r_a_polymer_encoder.pt，128D native；E0 native、E1 PCA32、E2 residual adapter bottleneck8、E3最后Attention LoRA rank4 +绝对 CO2、E4再加ΔCO2、E5再加ΔFTIR PCA24线性头。原权重冻结，仅QKV/out低秩参数；adapter2184、LoRA3072表示参数；epoch10/25内层选择、学习率0.003/0.001、anchor weight0.1、其他loss权重1。FTIR仅训练teacher、RDKit不参与微调，训练后再拼接 Ridge。统一 Ridge probe 隔离表示与 head 效果；共同测试端点距离热图不拼接跨折坐标。
- **结论：** Native/PCA32 zero-skill 0.0945/0.0957，Adapter/E3/E4/E5 0.0916/0.0916/0.0914/0.0897；相对PCA32所有CI跨零。PCA压缩不是主要障碍。Adapter 绝对R² 0.1088 vs PCA32 0.0923（59端点）。E5 ΔFTIR Ridge translator skill 0.0289 vs PCA32 0.0216；RDKit 0.2292，直接 spectral head −1.336。微调前后共同测试距离 Spearman 0.9971（历史补算），E5 vs native折内约0.9981，几何基本不变；C+E5 skill0.6726 vs C+native0.6699，差异极小。不能据此否定所有微调，仅当前样本/力度/损失下未建立收益。下一步用性质敏感光谱方向作teacher而非完整24D恢复。
- **图/关键 panel：** a 参数；b/c/d delta；e paired gains；f absolute；g C+S；h transfer；i/j 距离热图；k head/probe；l protocol。

![4_latent_11e_polymer_task_specific_finetuning 原始结果图](4_latent_11e_outputs/4_latent_11e_polymer_task_specific_finetuning.png)


**重点图解：** 本次重点发现对应 **Panels b/e**、**Panel h**、**Panels i/j**。**Panels b/e** 通过在相同75个endpoint-disjoint cells下比较Native、PCA、Adapter及LoRA的ΔCO₂性能与CI，可以看出E5 zero-skill0.0897低于PCA32 0.0957，CI跨零；**Panel h** 通过采用训练折内spectral translator检验ΔFTIR恢复，可以看出E5 skill0.0289 vs PCA0.0216，光谱增益未转化为性质；**Panels i/j** 通过比较相同held-out端点上的距离热图与几何一致性，可以看出微调后距离Spearman接近0.998，潜空间几何基本不变。

[打开原始 PNG](latent_archive_sources/4_latent_11e_polymer_task_specific_finetuning.png)

**原始 JSON 关键数值摘录（未重跑；定义以各阶段 protocol 为准）**

| Method | Δ zero-skill | Δ R² | Δ MAE | Direction accuracy | Absolute R² | Transfer skill | C+S Δ skill |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E0_native | 0.0945 | 0.0559 | 1.0297 | 0.6328 | 0.0906 | 0.0221 | 0.6699 |
| E1_PCA32 | 0.0957 | 0.0571 | 1.0288 | 0.6328 | 0.0923 | 0.0216 | 0.6660 |
| E2_adapter_abs | 0.0916 | 0.0528 | 1.0363 | 0.6203 | 0.1088 | 0.0245 | 0.6660 |
| E3_LoRA_abs | 0.0916 | 0.0528 | 1.0403 | 0.6297 | 0.0849 | 0.0260 | 0.6694 |
| E4_LoRA_abs_delta | 0.0914 | 0.0526 | 1.0400 | 0.6281 | 0.0836 | 0.0247 | 0.6547 |
| E5_LoRA_abs_delta_FTIR | 0.0897 | 0.0508 | 1.0404 | 0.6281 | 0.0910 | 0.0289 | 0.6726 |
| C | 0.6341 | 0.6185 | 0.6447 | 0.7281 | 0.5031 | 0.2292 | — |
| F | 0.4552 | 0.4319 | 0.7826 | 0.7422 | 0.3310 | — | — |

| Model | Comparison | ΔSkill | 95% CI | Positive seeds |
| --- | ---: | ---: | ---: | ---: |
| Ridge | E2_adapter_abs-E1 | -0.0041 | [-0.0874, 0.1157] | 2 |
| Ridge | E3_LoRA_abs-E1 | -0.0040 | [-0.1106, 0.0370] | 2 |
| Ridge | E4_LoRA_abs_delta-E1 | -0.0043 | [-0.1252, 0.0360] | 2 |
| Ridge | E5_LoRA_abs_delta_FTIR-E1 | -0.0060 | [-0.1431, 0.0344] | 2 |

直接 FTIR head skill：-1.3364。

<details>
<summary>原始协议与可靠性检查（JSON，展开查看）</summary>

```json
{
  "protocol": {
    "training": "Last registered torch MultiheadAttention QKV and output weight LoRA only; original encoder weights frozen; eval mode dropout off; adapter residual bottleneck on native embedding; one training trajectory per inner split and strategy. E2/E3 absolute MSE; E4 adds delta MSE; E5 adds FTIR delta reconstruction head. Node property targets standardized within each fit. Equal default loss weights, fixed learning rates and rank; epoch/linear-probe alpha chosen inside inner validation. Baseline E0/E1 nested Ridge; same downstream Ridge for adapted embedding, plus trained-head diagnostic. Absolute probe epoch selected by inner delta performance. No CO2 or FTIR needed at inference.",
    "splits": "Exact 11d matched endpoint cells, unique train endpoints, no unmatched groups used for training. Absolute predictions averaged by test node within seed; not the historical 111-group absolute task. Repeated edges share endpoints.",
    "geometry": "Per-cell held-out distance concordance and edge distances normalized by training edge median; no cross-fold coordinate pooling. Geometry descriptive; different scales/dimensions.",
    "uncertainty": "Fixed OOF endpoint bootstrap inherited from 11d; exploratory, unadjusted.",
    "limits": "Nominal identity not same specimen. LoRA restricted to last attention, not full fine-tuning. CatBoost not included to isolate latent representation under matched linear probes. E4 delta labels reuse absolute labels. E5 transfer evaluated with a new Ridge translator; fixed auxiliary head also recorded. No causal/external validation."
  },
  "checks": {
    "complete_every_pair_once_per_seed": true,
    "endpoint_disjoint": true,
    "inner_subset_outer_train": true,
    "finite_on_evaluated_edges": true,
    "lora_and_adapter_updated": true,
    "antisymmetry_by_linear_delta_or_node_difference": true,
    "11d_baseline_zero_skill_differences": {
      "Ridge|S": 6e-08,
      "Ridge|C": -0.0,
      "Ridge|F": 0.0,
      "Ridge|CS": 9e-08
    }
  },
  "config": {
    "root": null,
    "reference_11c": null,
    "reference_11d": null,
    "output_dir": null,
    "checkpoint": null,
    "target": "CO2",
    "device": "cpu",
    "seeds": [
      40,
      42,
      123,
      2025,
      2026
    ],
    "threads": 4,
    "poly_dim": 32,
    "ftir_dim": 24,
    "rank": 4,
    "adapter_dim": 8,
    "epochs": [
      10,
      25
    ],
    "lr": 0.003,
    "lora_lr": 0.001,
    "weight_decay": 0.01,
    "delta_weight": 1.0,
    "spectral_weight": 1.0,
    "anchor_weight": 0.1,
    "bootstrap": 2000,
    "dpi": 300,
    "self_test": false,
    "max_cells": 0
  }
}
```

</details>



#### 62 | `4_latent_12a_ftir_backprojection_guided_finetuning` — CO₂ 敏感光谱方向反投影指导 LoRA（已实测）

- **脚本：** [`4_latent_12a_ftir_backprojection_guided_finetuning.py`](4_latent_12a_ftir_backprojection_guided_finetuning.py)
- **结果：** [`4_latent_12a_ftir_backprojection_guided_finetuning.json`](4_latent_12a_outputs/4_latent_12a_ftir_backprojection_guided_finetuning.json)
- **实验：** 复用11d endpoint-disjoint 75 cells；训练折内从ΔFTIR学习与ΔCO₂关联的光谱系数并反投影；比较Native、PCA32、LoRA Δy、Full FTIR、Random axis、CO₂ axis；原Transformer冻结主干，仅LoRA更新；FTIR teacher仅用于训练。
- **结论：** CO₂光谱轴的恢复能力确实可提升，但对性质无稳健收益；不能因光谱可恢复即推断CO₂性质可提升。任务的所有对照及实际统计如下。

![4_latent_12a 真实实验总图](4_latent_12a_outputs/4_latent_12a_ftir_backprojection_guided_finetuning.png)

**重点图解：** 本次重点发现为 **Panel a、b、d、e/f、g 和 h**。**Panel a** 通过在训练折内从FTIR方向反投影到原波数，比较CO₂属性轴与随机轴，显示两者权重分布存在差异，但不代表因果谱峰；**Panel b** 通过75个端点隔离验证单元比较各法matched ΔCO₂ zero-skill，发现CO₂ axis与冻结基线近似而RDKit明显更高；**Panel d** 用共享端点bootstrap得到CO₂ axis相对PCA/LoRA/随机方向的配对增益区间，区间均跨0；**Panel e/f** 分别用重新拟合光谱probe与冻结native-axis probe，显示轴信息有所增强但不自动转换为渗透率增益；**Panel g** 比较C+S融合，未证明光谱方向微调可提供RDKit之外的稳健补充；**Panel h** 对比全谱恢复与latent drift，发现有潜空间更新但性质增益不明显。

| 方法 | Matched Δzero-skill | ΔMAE（log₁₀ Barrer） |
|---|---:|---:|
| Native | 0.0945 | 1.0297 |
| PCA32 | 0.0957 | 1.0288 |
| LoRA Δy | 0.0914 | 1.0400 |
| LoRA Full FTIR | 0.0897 | 1.0404 |
| LoRA Random axis | 0.0772 | 1.0477 |
| LoRA CO₂ axis | 0.0949 | 1.0380 |
| RDKit | 0.6341 | 0.6447 |
| FTIR | 0.4552 | 0.7826 |

**协议边界：** 5 seeds、固定75个endpoints-based cells，配对CI为固定OOF bootstrap，不覆盖重新训练不确定性；波数系数为模型敏感性而非谱峰物理归属。

#### 63 | `4_latent_12b_variance_property_relevance_audit` — 方差贡献与性质贡献（已实测）

- **脚本：** [`4_latent_12b_variance_property_relevance_audit.py`](4_latent_12b_variance_property_relevance_audit.py)
- **结果：** [`4_latent_12b_variance_property_relevance_audit.json`](4_latent_12b_outputs/4_latent_12b_variance_property_relevance_audit.json)
- **实验：** Transformer冻结；在每个训练折内拟合完整有效秩PCA并进行逐PC/PC band/条件消融、RDKit概念probe与FTIR方向恢复、PLS及随机投影对照。Absolute使用111组，matched-delta复用11d端点隔离。注意两任务的skill分母不同，禁止直接比较绝对数值大小。
- **结论：** 低方差主成分并未表现出稳定性质富集；高方差子空间提供主要预测价值。绝对任务PLS4在仅4维的情况下接近完整表示，但高维PLS在差值任务中数值失稳，不可作物理归因。

![4_latent_12b 真实实验总图](4_latent_12b_outputs/4_latent_12b_variance_property_relevance_audit.png)

**重点图解：** 本次重点发现为 **Panel a/b、c、g/h、j/k 和 i**。**Panel a/b** 在各训练折内按方差排序，对每个PC开展相同正则化的held-out单轴性质探针，分别观察绝对任务与matched-delta的贡献趋势，未发现系统性的低方差信息富集；**Panel c** 用等维高/中/低方差PC band预测，High在两任务均优于Low；**Panel g/h** 比较累积PCA、PLS、随机投影，绝对任务PLS4接近完整128D，而差值高维PLS出现极端负skill，应视为模型/数值不稳定；**Panel j/k** 逐块增加或剔除PC band并计算固定OOF配对增益，高方差删减的损失比低方差删减更明显；**Panel i** 将各PC与FTIR线性译码系数投回波数网格，只能解释为decoder的波数敏感性，不能直接赋予吸收机制。

| 表示/模型 | Absolute nested OOF skill | Matched Δ nested OOF skill |
|---|---:|---:|
| Native 128D | 0.2490 | 0.0902 |
| High variance band | 0.2240 | 0.1103 |
| Low variance band | -0.0970 | -0.0950 |
| PCA4 | 0.0840 | 0.0907 |
| PLS4 | 0.2456 | 0.0746 |
| Whitening | 0.0011 | -0.1453 |

**数值警告：** Panel h中高维PLS发生极端预测外推，不能将其称为高维子空间的物理负贡献。原始RDKit列名未恢复，Panel f对应的化学概念以索引显示。PC序号为fold-local，不等同跨折固定化学方向。

#### 64 | `4_latent_12c_nonlinear_entanglement_metric_learning` — 非线性可访问性与性质感知度量（已实测）

- **脚本：** [`4_latent_12c_nonlinear_entanglement_metric_learning.py`](4_latent_12c_nonlinear_entanglement_metric_learning.py)
- **结果：** [`4_latent_12c_nonlinear_entanglement_metric_learning.json`](4_latent_12c_outputs/4_latent_12c_nonlinear_entanglement_metric_learning.json)
- **实验：** 冻结 S，区分111个独立组的 absolute CO₂ 与 endpoint-disjoint matched ΔCO₂；比较线性、PC 平方项、两两交互、全二次、Polynomial/RBF kernel 与监督/随机/打乱的性质感知度量。所有监督变换限定训练折；绝对任务与差值任务的 skill 分母不同。
- **结论：** absolute CO₂ 中高方差 PC 的**平方项**给出可重复的下游非线性信号：S_linear R²=0.2287、OOF skill=0.2490；S_square R²=0.3018、skill=0.3204；RBF R²=0.2915、skill=0.3103。S_square 相对 high-linear 的 skill 增益 +0.0964、95% bootstrap CI [0.0071,0.1704]。但全二次并未进一步稳定增益（对 square Δskill=-0.0399，CI跨0）。监督 Nonlinear metric 的绝对 skill=0.2997，低于原生 RBF 的0.3103；matched ΔCO₂ 中 Nonlinear metric skill=-0.0058，明显低于原生 RBF 0.1599。**结论是有限的非线性可利用性，而非已发现可靠的性质感知潜空间微调方式。**

![4_latent_12c 真实实验总图](4_latent_12c_outputs/4_latent_12c_nonlinear_entanglement_metric_learning.png)

**重点图解：** **Panel a/b** 对比绝对/匹配差值任务的线性、平方、交互和核解码，显示 absolute 的 PC-square 正向而 matched 不能推广；**Panel d/e** 查看PC两两交互，不应把单轴平方改善等同于跨PC的协同；**Panel g/h** 对比非线性 metric 与 native/随机/打乱核，对预训练距离的性质适配缺乏稳定优势；**Panel j/k** 配对区间用于防止只看点估计；**Panel f/l** 观察几何及监督来源的敏感性。

| 冻结 S 的 downstream 方法 | Absolute R² | Absolute skill | Matched Δ skill |
|---|---:|---:|---:|
| Linear | 0.2287 | 0.2490 | 0.0902 |
| PC-square | **0.3018** | **0.3204** | 0.0280 |
| Polynomial-2 kernel | 0.2830 | 0.3020 | -0.0891 |
| Native RBF kernel | 0.2915 | 0.3103 | **0.1599** |
| Supervised nonlinear metric + RBF | 0.2808 | 0.2997 | -0.0058 |

**边界：** 高维非线性特征对小样本差值任务不稳；bootstrap只对固定 OOF 重采样，不等于完全重训练；不能称该结果已证明非线性物理相互作用。

#### 65 | `4_latent_12d_mechanistic_negative_transfer_audit` — 为什么加模态会造成负迁移？（已实测）

- **脚本：** [`4_latent_12d_mechanistic_negative_transfer_audit.py`](4_latent_12d_mechanistic_negative_transfer_audit.py)
- **结果：** [`4_latent_12d_mechanistic_negative_transfer_audit.json`](4_latent_12d_outputs/4_latent_12d_mechanistic_negative_transfer_audit.json)
- **实验：** 111个结构组、相同 group-held-out OOF，对比 C（RDKit）/S/F 与联合、shared/private、结构→光谱恢复、残差校正、随机/复制特征容量控制；使用预测修正的误差恒等式定位负迁移。
- **结论：** Ridge 主结果 R²：C=0.4898、S=0.1976、F=0.3864、C+S=0.4486、C+F=0.3477、C+S+F=0.4194；C+S_shared=0.4909，微幅高于C但不应称稳定改进。C→S32恢复R²=0.6222，C→F24=0.4068，C+S→F24=0.4239；**跨模态可恢复性高不推出下游增益**。对 C+S，修正成本 E[δ²]=0.1967，误差校正收益 2E[e_Cδ]=0.1363，ΔMSE=+0.0605；对 C+F 成本=0.2084，收益近0，ΔMSE=+0.2085。新增模态可能造成小样本估计负担与不合适的误差修正；随机 Gaussian 特征的性能恶化提示容量/正则化影响。

![4_latent_12d 真实实验总图](4_latent_12d_outputs/4_latent_12d_mechanistic_negative_transfer_audit.png)

**重点图解：** 预测性能分组、cross-modal recovery、误差修正成本 vs 收益及随机/重复特征对照是重点；尤其低渗透率组的巨大修正误差提示分布异质性，但不应把全部负迁移归因于极端样本。核心公式：`MSE(C+M)−MSE(C)=E[δ²]−2E[(y−ŷ_C)δ]`，该式是恒等分解而非物理机制模型。

#### 66 | `4_latent_12e_multimodal_composability_audit` — 融合前准入能否预测真实收益？（已实测）

- **脚本：** [`4_latent_12e_multimodal_composability_audit.py`](4_latent_12e_multimodal_composability_audit.py)
- **结果：** [`4_latent_12e_multimodal_composability_audit.json`](4_latent_12e_outputs/4_latent_12e_multimodal_composability_audit.json)
- **实验：** 111个 group；train-only preflight 估计C+S、C+F、C+S+F及残差校正收益；不访问外层标签进行候选准入；验证收益符号、排序、预估协同、折内可恢复性，并比较 neutral/cautious/strict/single-view-only policy。
- **结论：** 同次Ridge OOF R²：C=0.4411、C+S=0.4242、C+F=0.3629、C+S+F=0.4193、C+S_shared=0.4509、C+F residual correction=0.4476，后两项只是微弱信号。收益符号检出精度：C+S=42.1%、C+F=38.5%、C+S+F=37.5%；preflight预测收益与外层实际收益的Spearman ρ分别约0.009、-0.425、-0.275。Strict policy R²=0.4263、admit=76%，被准入融合中约63.2%实际有害；保守C-only仍为0.4411。Single-view proxy R²=0.3796。**当前训练内融合可组合性代理无法可靠预测未知聚合物的收益。**

![4_latent_12e 真实实验总图](4_latent_12e_outputs/4_latent_12e_multimodal_composability_audit.png)

**重点图解：** **Panel a** 比较真实OOF，**b/c** 比较preflight收益与外层收益/符号精度，**d/e** 检验条件增益及三模态协同（协同外层均值-0.1525，preflight–outer ρ=-0.039），**f** 检验可恢复性（train-only C→S32 R²=0.5341；C→F24=0.3484），**g–j** 比较误差修正经济性与准入策略，**k** 用配对CI检查政策是否优于never-fuse，**l** 列出协议约束。

**边界：** 25个 outer cells 并非25次独立外部实验；此处C-only R²与12d不同，不能跨不同协议/复合模型直接比较。准入失败是当前估计器和数据规模下的发现，不能证明模态本质上没有协同信息。

### 4_latent 13a–13d：重新确定的主线（聚合物身份、光谱—性质泛化）

> **任务转向（2026-11-22）：** 早先曾使用“13a”作为 P0/P1/P2/P3 的预训练 128D latent 几何审计（46,300 条 PolyBench，effective rank、CKA、Tg probe），并生成过一份未正式执行的“13b预训练→CO₂”代码；该路线因单体/PSMILES映射不确定而暂停。**下列 13a–13d 是重新定义后、基于真实 Bath FTIR–CO₂ 的独立科学主线；不要把两个同名13a的实验样本、结论或文件混写。** 13a–13d均为用户实际运行结果，非脚本合成测试。
>
> **研究目标：** 解释 `Random spectra split succeeds but unseen-polymer group split fails`，并检验 Polymer ID fingerprint、局部性质邻域、结构可恢复 FTIR 和 CO₂ 条件信息之间是否一致。

#### 67 | `4_latent_13a_polymer_identification_audit` — Random 成功是否源于已见聚合物身份？（已实测）

- **脚本：** [`4_latent_13a_polymer_identification_audit.py`](4_latent_13a_polymer_identification_audit.py)
- **结果：** [`4_latent_13a_polymer_identification_audit.json`](4_latent_13a_outputs/4_latent_13a_polymer_identification_audit.json)
- **数据/协议：** 129 polymers、854 FTIR spectra、100个多谱polymer；5 seeds × 5 folds；训练折PCA24D；Random spectrum KFold允许训练/测试共享identity，GroupKFold严格隔离；CatBoost对照1-NN/centroid/已知ID查表诊断（后者不可部署）。
- **结论：** Polymer-macro R²：Random CatBoost=0.711、FTIR 1NN=0.746、FTIR centroid=0.780；Group CatBoost=0.236、1NN=-0.034、centroid=0.117。Random测试谱中95.5%的polymer已出现在训练集；仅在身份已存在条件下1NN识别准确率86.5%、Top3=91.5%。FTIR 同 polymer 距离中位0.431、不同 polymer 1.119、身份可分性AUC=0.963。**光谱有强 closed-set identity 信息，能够帮助复用已见polymer标签，但这不等于学到可迁移性质函数。**

![4_latent_13a 真实实验总图](4_latent_13a_outputs/4_latent_13a_polymer_identification_audit.png)

**重点图解：** **A** Random/Group各模型聚合物层面R²；**B** 已见身份覆盖和光谱检索；**C** 组内/组间指纹距离分布；**D** 真实—预测竖直条带：同一Item多条谱共享一个CO₂标签，预测却不同，不应误认为每条谱都有独立性质测量。Random R²高可能依赖身份shortcut，而不代表没有任何跨结构可迁移信息。

#### 68 | `4_latent_13b_identity_property_gap_audit` — 竖直条带、偏差来源与跨polymer性质邻域（已实测）

- **脚本：** [`4_latent_13b_identity_property_gap_audit.py`](4_latent_13b_identity_property_gap_audit.py)
- **结果：** [`4_latent_13b_identity_property_gap_audit.json`](4_latent_13b_outputs/4_latent_13b_identity_property_gap_audit.json)
- **实验：** 延续129 polymers/854 spectra，对每个Group held-out聚合物的共同预测模型分解MSE：`平均预测偏差² + 同polymer不同谱预测方差`。比较光谱质心间距离和跨Item |Δlog₁₀CO₂|；RDKit Morgan 2048bit有效125组，使用同一cohort配对近邻。
- **结论：** Random polymer-uniform MSE=0.4665（偏差平方0.4008，组内方差0.0656；偏差贡献85.9%）；Group MSE=1.1095（偏差平方1.0597，组内方差0.0498；偏差贡献**95.5%**）。预测失败主要是**未知聚合物整体均值的系统性偏移**，不是谱图重复样本的竖直条带波动加剧。8256个不同polymer pairs的FTIR距离–性质差异Spearman ρ=0.0921，polymer-label permutation p≈0.010；FTIR 1NN性质gap≈0.788、RDKit 1NN≈0.782、随机≈1.249（全FTIR 129组 vs RDKit匹配125组，公平配对以125组表为准）。

![4_latent_13b 真实实验总图](4_latent_13b_outputs/4_latent_13b_identity_property_gap_audit.png)

**重点图解：** **A** 误差分解；**B** 聚合物层面的系统偏差及少数极低CO₂项（不能仅靠删除极端项解释）；**C** 距离–性质仅有弱的全局关联；**D** FTIR/RDKit最近邻都优于随机，但两者性能近似。Random split 不同谱可能由不同折模型预测，组内方差不能当作纯FTIR测量噪声。

#### 69 | `4_latent_13c_spectral_property_cliffs_audit` — FTIR/RDKit局部邻域、性质悬崖和事后波数线索（已实测）

- **脚本：** [`4_latent_13c_spectral_property_cliffs_audit.py`](4_latent_13c_spectral_property_cliffs_audit.py)
- **结果：** [`4_latent_13c_spectral_property_cliffs_audit.json`](4_latent_13c_outputs/4_latent_13c_spectral_property_cliffs_audit.json)
- **实验：** 129名义Item，RDKit有效125个；严格 Group 5-fold×5 seeds，训练内近邻检索，性质悬崖定义 |Δlog₁₀P|≥1（≥10倍）。全polymer pairs检验 FTIR/RDKit 距离与CO₂差异；FTIR与RDKit近邻重叠、kNN回归、两模态事后互相纠正cliffs；对谱相近且性质差异大的pairs与非cliff controls做原始波数空间探索性比较。
- **结论：** 同一125组比较：FTIR 1NN |ΔlogP|=0.7837，RDKit 0.7825，随机约1.2506；1NN cliff率 FTIR=28.3%、RDKit=27.7%、随机=49.9%。两模态近邻完全一致仅17.4%，Top3 overlap=26.2%；全pairs距离相关ρ(FTIR,RDKit)=0.431，距离–性质相关FTIR ρ=0.092（置乱p≈0.008）、RDKit ρ=0.061（p≈0.094）。两模态都近cliff率38.4%；仅FTIR近40.5%；仅RDKit近51.3%；都不近52.8%。k=3的FTIR/RDKit group-held-out MAE约0.710/0.699，训练均值0.876。**模态有局部性质信息与有限事后互补，但当前不能预知哪个近邻发生cliff。**

![4_latent_13c 真实实验总图](4_latent_13c_outputs/4_latent_13c_spectral_property_cliffs_audit.png)

**重点图解：** **A/B** 最近邻性质gap及cliff率；**C/D** 各自距离与性质gap全局弱相关；**E** FTIR/RDKit几何中等相关；**F** 共同近邻与不同近邻的cliff条件；**G** kNN 1/3/5以及训练均值；**H** 事后RDKit纠正FTIR cliff (seed40 18组)、FTIR纠正RDKit cliff (16组)，必须有真实标签才能判断；**I** 在原始波数域比较cliff/noncliff匹配pairs，1698/1783/2923 cm⁻¹等为**探索性谱差**，不能赋予因果归属或经过验证的官能团效应。

**审计注意：** 13c的随机cliff预期采用本脚本的matched总体及抽样定义，不能简单与13b另一随机诊断数值等同；波数谱差为事后选择而非已验证性质靶区。

#### 70 | `4_latent_13d_identity_property_spectral_information_audit` — 身份、结构可恢复性与性质条件价值的波数分工（已实测）

- **脚本：** [`4_latent_13d_identity_property_spectral_information_audit.py`](4_latent_13d_identity_property_spectral_information_audit.py)
- **结果：** [`4_latent_13d_identity_property_spectral_information_audit.json`](4_latent_13d_outputs/4_latent_13d_identity_property_spectral_information_audit.json)
- **数据/协议：** 129Item/854 spectra、125组RDKit-valid匹配cohort；预定义10个FTIR窗口（400–4100 cm⁻¹），Identity为已见聚合物的随机谱split检索；跨polymer FTIR recovery / CO₂条件贡献为 group-held-out 5 seeds × 5 outer folds、3 inner folds；C与F均做fold-local PCA，Ridge alpha内折选择。Polymer→FTIR为历史Stage1R-A通过Bath SMILES→WPSMILES词法proxy编码，**不是经过验证的原始预训练等价输入**。
- **结论（最重要）：** 全谱closed-set ID accuracy=0.747；单窗1000–1250=0.772、1250–1500=0.798、2800–3100=0.707。该identity诊断和13a身份检索特征方案不同，准确率不可直接当作复现差异。Group-held-out R²：RDKit C=0.2454、FTIR F_all=0.2703、C+F_all=0.3223（本次125组Ridge协议，不同于12d/e 111组）。**1500–1800 cm⁻¹**：RDKit→FTIR window R²=0.5514、Polymer→FTIR=0.3080，却对 C 增量 ΔMSE=-0.0410（5/5 seeds负）；**1000–1250**：RDKit恢复0.3424、Polymer恢复0.0898，ΔMSE=+0.0747（5/5正，但95% CI [-0.0150,0.1829]跨0）；**3100–3600**：RDKit恢复0.0842、Polymer恢复0.0352，ΔMSE=+0.0826（4/5正，CI [-0.0798,0.3362]跨0）；**3600–4100**：RDKit恢复-0.1032、ΔMSE=-0.1828（5/5负，CI [-0.4715,-0.0035]）。这为**光谱可恢复性与下游条件性质价值不一致**提供了具体波段证据，但不能声称已测得严格独立的信息成分。

![4_latent_13d 真实实验总图](4_latent_13d_outputs/4_latent_13d_identity_property_spectral_information_audit.png)

**重点图解：** **a/b** 单窗identity准确率与删窗后的全谱检索损失，注意二者含义不同；**c** 当前125组Ridge C/F/C+F基线；**d** 各窗口相对C的配对ΔMSE与bootstrap区间；**e（重点）** RDKit/Polymer→FTIR逐窗口held-out R²；**f/g** ID、recoverability与conditional utility的散点并不呈一致的单调对应；**h** ΔMSE随seeds变化；**i（重点）** 将 `ID retrieval / ID necessity / CO₂ utility / RDKit recovery / Polymer recovery` 五类度量按**各行Z-score**热图汇总，行与行的颜色**不可直接作为绝对量比较**。

| 预定义窗口 cm⁻¹ | ID-only acc. | RDKit→FTIR R² | Polymer→FTIR R² | 相对C的ΔMSE（正=有益） | 95% bootstrap CI |
|---|---:|---:|---:|---:|---|
| 1000–1250 | 0.7721 | 0.3424 | 0.0898 | +0.0747 | [-0.0150, 0.1829] |
| 1500–1800 | 0.5385 | **0.5514** | 0.3080 | -0.0410 | [-0.0860, -0.0034] |
| 2800–3100 | 0.7073 | 0.4199 | **0.3799** | -0.0101 | [-0.0700, 0.0487] |
| 3100–3600 | 0.2829 | 0.0842 | 0.0352 | **+0.0826** | [-0.0798, 0.3362] |
| 3600–4100 | 0.1239 | -0.1032 | -0.1110 | **-0.1828** | [-0.4715, -0.0035] |

**科学判断：** 当前10窗的 ID-only准确率与conditionalΔMSE、RDKit/Polymer recovery与conditionalΔMSE的相关均很弱（探索性；窗口数量少且宽度不同）。可提出“结构表示容易恢复的FTIR不一定提供RDKit之外的CO₂性质信息”这一假设；**不能把谱带相关性直接解释为膜链堆积/氢键/自由体积机制**，也不能在未校正多重比较下将单窗CI的符号直接视为已证实的稳定物理效应。

### 4_latent 13e：完成身份—性质—光谱主线

#### 71 | `4_latent_13e_recoverable_residual_spectral_information_audit` — 结构可恢复光谱与实测光谱残差的条件性质价值（已实测）

- **脚本：** [`4_latent_13e_recoverable_residual_spectral_information_audit.py`](4_latent_13e_recoverable_residual_spectral_information_audit.py)
- **结果：** [`4_latent_13e_recoverable_residual_spectral_information_audit.json`](4_latent_13e_outputs/4_latent_13e_recoverable_residual_spectral_information_audit.json)
- **实验：** 129 Item/854 spectra，125 RDKit-valid Item。训练折内 Morgan PCA24D、FTIR 全谱24D/单窗4D；3-fold cross-fitting 训练 C→F Ridge，构造 Fhat 与 Fres=F−Fhat，再比较 C、C+Fhat、C+Fres、C+F、C+Fhat+Fres；5 seeds × 5 outer folds，3 inner folds，2000 bootstrap。
- **结论：** 全谱 C R²=0.2373，C+Fhat=0.2390，C+Fres=0.3053，C+F=0.3109，C+Fhat+Fres=0.2929。C+Fres 五个 seed 均改善，ΔMSE=+0.0953，95% CI [-0.0532,0.2765] 跨零。4 个低 P Item 贡献约87%净误差改善；其他121组增益仅+0.0128 MSE。结构可恢复成分并不直接提供新增条件信息；真实谱残差有候选增益，但不能将其等同于物理微结构。

> 原始JSON及脚本已找回；本次未取得原PNG，以下按项目约定链接，需本地确认实际文件。

![4_latent_13e 真实实验总图](4_latent_13e_outputs/4_latent_13e_recoverable_residual_spectral_information_audit.png)

**重点图解（依据原始 JSON；本次未找回原 PNG）：** 全谱 recoverable/residual 对比显示 Fres 比 Fhat 更有用；窗口级比较中 1500–1800 的 Fres 反而有负增益，3100–3600 正向但不确定；低 P 分组揭示整体结果受少量材料支配。

[打开原始 PNG](4_latent_13e_outputs/4_latent_13e_recoverable_residual_spectral_information_audit.png)

**原始数值摘录（JSON；各表指标口径见上文）**

| 窗口 cm⁻¹ | C | C+Fhat | C+Fres | C+F | C+Fhat+Fres |
| --- | --- | --- | --- | --- | --- |
| ALL | 0.2373 | 0.2390 | 0.3053 | 0.3109 | 0.2929 |
| 400–750 | 0.2373 | 0.2295 | 0.2029 | 0.2056 | 0.1902 |
| 750–1000 | 0.2373 | 0.2237 | 0.2247 | 0.2202 | 0.2083 |
| 1000–1250 | 0.2373 | 0.2331 | 0.2672 | 0.2816 | 0.2820 |
| 1250–1500 | 0.2373 | 0.2249 | 0.1924 | 0.2014 | 0.1880 |
| 1500–1800 | 0.2373 | 0.2186 | 0.1927 | 0.2040 | 0.2034 |
| 1800–2200 | 0.2373 | 0.2356 | 0.2270 | 0.2164 | 0.2188 |
| 2200–2800 | 0.2373 | 0.2332 | 0.2303 | 0.2389 | 0.2382 |
| 2800–3100 | 0.2373 | 0.2264 | 0.2266 | 0.2325 | 0.2288 |
| 3100–3600 | 0.2373 | 0.2254 | 0.2883 | 0.2961 | 0.2816 |
| 3600–4100 | 0.2373 | 0.2170 | 0.1065 | 0.0291 | 0.1141 |

<details>
<summary>原始协议（JSON，展开查看）</summary>

```json
{
  "seeds": [
    40,
    42,
    123,
    2025,
    2026
  ],
  "outer_folds": 5,
  "inner_folds": 3,
  "mapper_crossfit_folds": 3,
  "c_dim": 24,
  "full_f_dim": 24,
  "band_f_dim": 4,
  "mapper_alpha": 10.0,
  "alphas": [
    0.1,
    1.0,
    10.0,
    100.0
  ],
  "bootstrap": 2000,
  "preprocess": "raw",
  "low_co2_threshold": -2.0
}
```

</details>

### 4_latent 14a–14h：光谱化学信息与性质泛化、残差学习及背景敏感性

> 14a/b聚焦结构→光谱恢复，14c/d聚焦identity shortcut与性质有效谱段，14e/h逐步转向预测误差。14e–h固定同一组划分；这些结果不是相互独立的数据集验证。

#### 72 | `4_latent_14a_shared_unique_ftir_recoverability_audit` — RDKit 与预训练 Polymer 对 FTIR 的共享和条件互补恢复（已实测）

- **脚本：** [`4_latent_14a_shared_unique_ftir_recoverability_audit.py`](4_latent_14a_shared_unique_ftir_recoverability_audit.py)
- **结果：** [`4_latent_14a_shared_unique_ftir_recoverability_audit.json`](4_latent_14a_outputs/4_latent_14a_shared_unique_ftir_recoverability_audit.json)
- **实验：** 125 matched polymers，714个波数点，10个窗口；C=RDKit Morgan 2048bit PCA24D，S=冻结 Stage1R-A 128D embedding PCA24D，C64敏感性对照；每种polymer一个平均光谱。严格组划分，内折 Ridge 正则选择，比较 C、S、CS、C64、CS64、训练组打乱S；CO₂仅用来确定cohort，不参与光谱预测。
- **结论：** 全谱恢复 R²：C=0.0952、S=0.0886、CS=0.1117、CS shuffled=0.0368。2800–3100 cm⁻¹ 的 S|C 增量+0.0502（5/5 seeds正，CI [0.0065,0.0915]），C|S +0.0564；扩大C到64D后S增量+0.0671。1500–1800 中C恢复0.4552、S 0.2807，但S|C=-0.0471。3100–3600 的S|C=+0.0803，CI跨零。不同结构编码对各波数的条件可预测性不同；shared=C+S−CS 是操作性R²分账，而非严格信息论分解。

> 原始JSON及脚本已找回；本次未取得原PNG，以下按项目约定链接，需本地确认实际文件。

![4_latent_14a 真实实验总图](4_latent_14a_outputs/4_latent_14a_shared_unique_ftir_recoverability_audit.png)

**重点图解（依据原始 JSON；本次未找回原 PNG）：** 逐波数及窗口恢复、条件ΔR²、共享项与未解释项和打乱对照；重点关注2800–3100的双向互补和1500–1800的非对称性。不能据此断言某一谱峰代表 Polymer 独有的物理信息。

[打开原始 PNG](4_latent_14a_outputs/4_latent_14a_shared_unique_ftir_recoverability_audit.png)

**原始数值摘录（JSON；各表指标口径见上文）**

| 窗口 cm⁻¹ | C R² | S R² | CS R² | S|C ΔR² | C|S ΔR² |
| --- | --- | --- | --- | --- | --- |
| 400–750 | 0.1104 | 0.1292 | 0.1632 | +0.0528 | +0.0340 |
| 750–1000 | 0.1251 | 0.0786 | 0.1283 | +0.0031 | +0.0497 |
| 1000–1250 | 0.2651 | 0.1703 | 0.2597 | -0.0054 | +0.0894 |
| 1250–1500 | 0.2391 | 0.1557 | 0.2300 | -0.0090 | +0.0743 |
| 1500–1800 | 0.4552 | 0.2807 | 0.4081 | -0.0471 | +0.1274 |
| 1800–2200 | 0.0469 | 0.0319 | 0.0334 | -0.0135 | +0.0016 |
| 2200–2800 | 0.0227 | 0.0284 | 0.0321 | +0.0094 | +0.0037 |
| 2800–3100 | 0.2356 | 0.2293 | 0.2857 | +0.0502 | +0.0564 |
| 3100–3600 | 0.0304 | 0.1051 | 0.1106 | +0.0803 | +0.0056 |
| 3600–4100 | -0.0403 | -0.0084 | -0.0439 | -0.0036 | -0.0355 |

<details>
<summary>原始协议（JSON，展开查看）</summary>

```json
{
  "target_for_cohort": "CO2",
  "seeds": [
    40,
    42,
    123,
    2025,
    2026
  ],
  "outer_folds": 5,
  "inner_folds": 3,
  "C_dim": 24,
  "S_dim": 24,
  "C_wide_dim": 64,
  "ridge_alpha_candidates": [
    0.1,
    1.0,
    10.0,
    100.0
  ],
  "bootstrap": 2000,
  "preprocess": "raw",
  "n_windows": 10,
  "threads": 4
}
```

</details>

#### 73 | `4_latent_14b_functional_group_count_control_audit` — 控制官能团计数后，Polymer 是否仍含可恢复光谱信息？（已实测）

- **脚本：** [`4_latent_14b_functional_group_count_control_audit.py`](4_latent_14b_functional_group_count_control_audit.py)
- **结果：** [`4_latent_14b_functional_group_count_control_audit.json`](4_latent_14b_outputs/4_latent_14b_functional_group_count_control_audit.json)
- **实验：** 延续14a的125组，加入 G=8类FG counts/presence（Carbonyl、Ester、Amide、Ether、Hydroxyl、Aromatic rings、Nitrile、Sulfonyl）；比较 G、GC、GS、GCS、GC64、GCS64 与组内打乱；对相同8维计数签名且同一测试折的polymer pairs做差分评价。
- **结论：** 2800–3100 的 GC→GCS R² 0.3006→0.3445，条件增量+0.0439（5/5正，CI [-0.0028,0.1003]）；GC64→GCS64 增量+0.0474（CI [0.0198,0.0777]）；shuffle增量-0.0386。全谱G=0.1831、GC=0.1943、GCS=0.1978。精确8FG计数同折配对628对、110个polymer，配对分布高度不均（410对来自单一签名）。控制简单官能团数量后仍有候选补充恢复能力，但不等于已确认跨化学家族普遍成立。

> 原始JSON及脚本已找回；本次未取得原PNG，以下按项目约定链接，需本地确认实际文件。

![4_latent_14b 真实实验总图](4_latent_14b_outputs/4_latent_14b_functional_group_count_control_audit.png)

**重点图解（依据原始 JSON；本次未找回原 PNG）：** FG控制前后窗口条件增量、扩大RDKit容量对照、exact-count matching覆盖与pair差值预测。计数标签重叠且不是完整化学表示；同一签名不代表相同局部环境或膜形态。

[打开原始 PNG](4_latent_14b_outputs/4_latent_14b_functional_group_count_control_audit.png)

**原始数值摘录（JSON；各表指标口径见上文）**

| 窗口 cm⁻¹ | G | GC | GCS | S|G,C | S|G,C64 |
| --- | --- | --- | --- | --- | --- |
| 400–750 | 0.1614 | 0.1853 | 0.2226 | +0.0373 | +0.0187 |
| 750–1000 | 0.1156 | 0.1705 | 0.1610 | -0.0095 | -0.0005 |
| 1000–1250 | 0.1806 | 0.2705 | 0.2906 | +0.0201 | +0.0104 |
| 1250–1500 | 0.2034 | 0.2505 | 0.2679 | +0.0174 | +0.0054 |
| 1500–1800 | 0.4991 | 0.5389 | 0.5245 | -0.0143 | -0.0030 |
| 1800–2200 | 0.0879 | 0.0875 | 0.0602 | -0.0274 | -0.0202 |
| 2200–2800 | 0.1465 | 0.1412 | 0.1427 | +0.0015 | +0.0007 |
| 2800–3100 | 0.1800 | 0.3006 | 0.3445 | +0.0439 | +0.0474 |
| 3100–3600 | 0.3370 | 0.3071 | 0.3154 | +0.0084 | +0.0069 |
| 3600–4100 | 0.0158 | -0.0214 | -0.0374 | -0.0160 | -0.0161 |

<details>
<summary>原始协议（JSON，展开查看）</summary>

```json
{
  "seeds": [
    40,
    42,
    123,
    2025,
    2026
  ],
  "folds": 5,
  "inner_folds": 3,
  "c_dim": 24,
  "s_dim": 24,
  "wide_c_dim": 64,
  "alphas": [
    0.1,
    1.0,
    10.0,
    100.0
  ],
  "bootstrap": 2000,
  "preprocess": "raw",
  "target_for_cohort_only": "CO2",
  "threads": 4
}
```

</details>

#### 74 | `4_latent_14c_polymer_label_permutation` — 保持聚合物身份的标签置乱：验证 Random shortcut（已实测）

- **脚本：** [`4_latent_14c_polymer_label_permutation.py`](4_latent_14c_polymer_label_permutation.py)
- **结果：** [`4_latent_14c_polymer_label_permutation.json`](4_latent_14c_outputs/4_latent_14c_polymer_label_permutation.json)
- **实验：** 129 polymers/854 spectra，FTIR PCA24D+CatBoost400，5-fold Random 与 GroupKFold。保持每个Item所有光谱共享标签，将CO₂标签在polymer之间置乱100次；原始标签5 seeds，置乱固定匹配seed40；加入真实ID查表Oracle。
- **结论：** Random spectrum R² 0.8860→0.6174，Random polymer-macro 0.7110→0.3431；Group polymer-macro 0.2359→-0.1665（真实/置乱均值）。真实 matched-seed 分数超过100次置乱，经验p=1/101。Random Oracle ID spectrum R² 0.9723→0.9499，约95.9%测试谱具有训练已见ID。即使破坏真实结构–性质联系，仍可通过identity识别学习任意标签；真实Group高于置乱说明存在有限可迁移性质信息。置乱R²不能作为identity贡献百分比。

![4_latent_14c 真实实验总图](4_latent_14c_outputs/4_latent_14c_polymer_label_permutation.png)

**重点图解：** **A/B** 谱加权与polymer等权的真实/置乱R²；**C** 随机划分CatBoost和Oracle ID；**D** paired null分布。Random和Group任务必须严格区分。

[打开原始 PNG](4_latent_14c_outputs/4_latent_14c_polymer_label_permutation.png)

**原始数值摘录（JSON；各表指标口径见上文）**

| 划分 | 度量 | 真实均值 | 置乱均值 | matched permutation p |
| --- | --- | --- | --- | --- |
| random | spectrum_R2 | 0.8860 | 0.6174 | 0.0099 |
| random | polymer_macro_R2 | 0.7110 | 0.3431 | 0.0099 |
| polymer_group | spectrum_R2 | 0.0467 | -0.2146 | 0.0099 |
| polymer_group | polymer_macro_R2 | 0.2359 | -0.1665 | 0.0099 |

<details>
<summary>原始协议（JSON，展开查看）</summary>

```json
{
  "real_cv_seeds": [
    40,
    42,
    123,
    2025,
    2026
  ],
  "perm_cv_seed": 40,
  "permutation_rng_seed": 20261403,
  "permutations": 100,
  "folds": 5,
  "ftir_dim": 24,
  "preprocess": "raw",
  "iterations": 400,
  "depth": 6,
  "learning_rate": 0.05,
  "l2_leaf_reg": 5.0,
  "threads": 4,
  "pca_and_scaler_fold_local": true,
  "permutations_are_polymer_level": true,
  "repeated_spectra_share_one_target": true,
  "all_permutations_use_identical_splits_and_features": true,
  "self_test": false
}
```

</details>

#### 75 | `4_latent_14d_property_relevant_ftir_windows` — 固定维度预算下的性质相关 FTIR 窗口（已实测）

- **脚本：** [`4_latent_14d_property_relevant_ftir_windows.py`](4_latent_14d_property_relevant_ftir_windows.py)
- **结果：** [`4_latent_14d_property_relevant_ftir_windows.json`](4_latent_14d_outputs/4_latent_14d_property_relevant_ftir_windows.json)
- **实验：** 129/854，固定 GroupKFold 与CatBoost；对每个窗口w比较 complement PCA24D 与 complement20D+window4D，两侧均为24D。训练折内PCA，1000次polymer bootstrap，SMARTS子组及个体影响度。
- **结论：** 3100–3600 cm⁻¹ ΔR²约+0.087（5/5正，CI约[0.015,0.149]），82/129改善，前三个受益polymer占正向MSE改善约33%，事后排除前三后仍+0.050；2200–2500 +0.034、2800–3100 +0.032，CI跨零；1500–1800 -0.046。最佳窗口模型R²≈0.230，未超过完整FTIR 0.2359。宽窗口贡献为模型条件效应，不是因果官能团归属。

![4_latent_14d 真实实验总图](4_latent_14d_outputs/4_latent_14d_property_relevant_ftir_windows.png)

**重点图解：** **A** 条件ΔR²和CI；**B** 跨seed方向；**C** 最佳窗口个体误差；**D** 重叠SMARTS子组（N-containing仅14组）。PCA容量重新分配会影响结果，负增益不能解释成化学信号有害。

[打开原始 PNG](4_latent_14d_outputs/4_latent_14d_property_relevant_ftir_windows.png)

**原始数值摘录（JSON；各表指标口径见上文）**

| 窗口 cm⁻¹ | with R² | without R² | ΔR² | 95% CI |
| --- | --- | --- | --- | --- |
| 650-900 | 0.2529 | 0.2608 | -0.0079 | [-0.035603, 0.020473] |
| 900-1200 | 0.2360 | 0.2723 | -0.0363 | [-0.059956, -0.011565] |
| 1200-1500 | 0.2315 | 0.2166 | +0.0149 | [-0.018343, 0.04961] |
| 1500-1800 | 0.2457 | 0.2918 | -0.0461 | [-0.073461, -0.010124] |
| 1800-2200 | 0.2256 | 0.2359 | -0.0103 | [-0.029999, 0.007599] |
| 2200-2500 | 0.2581 | 0.2243 | +0.0337 | [-0.011763, 0.098377] |
| 2500-2800 | 0.2336 | 0.2359 | -0.0023 | [-0.023322, 0.02029] |
| 2800-3100 | 0.1977 | 0.1654 | +0.0323 | [-0.018805, 0.094767] |
| 3100-3600 | 0.2298 | 0.1429 | +0.0869 | [0.015163, 0.148833] |
| 3600-4000 | 0.2368 | 0.2474 | -0.0106 | [-0.033227, 0.008849] |

<details>
<summary>原始协议（JSON，展开查看）</summary>

```json
{
  "seeds": [
    40,
    42,
    123,
    2025,
    2026
  ],
  "folds": 5,
  "ftir_dim": 24,
  "window_dim": 4,
  "preprocess": "raw",
  "iterations": 400,
  "depth": 6,
  "learning_rate": 0.05,
  "l2_leaf_reg": 5.0,
  "threads": 4,
  "bootstrap": 1000,
  "bootstrap_seed": 20261404,
  "min_motif_polymers": 6,
  "self_test": false,
  "PCA_and_scaler_fold_local": true,
  "polymer_group_disjoint": true,
  "matched_CatBoost_feature_dimensionality": true
}
```

</details>

#### 76 | `4_latent_14e_virtual_descriptor_discovery` — 性质引导的虚拟描述符搜索（第一版：已有特征数学组合）（已实测）

- **脚本：** [`4_latent_14e_virtual_descriptor_discovery.py`](4_latent_14e_virtual_descriptor_discovery.py)
- **结果：** [`4_latent_14e_virtual_descriptor_discovery.json`](4_latent_14e_outputs/4_latent_14e_virtual_descriptor_discovery.json)
- **实验：** 129/854，nested GroupKFold（5 seeds×5 outer×3 inner），210候选，Ridge初筛、CatBoost复筛，每fold最多选2个；FTIR谱段统计、数学变换、RDKit显式描述符和交叉组合；常数、随机identity负对照。未提供 Polymer embeddings。
- **结论：** FTIR baseline 0.2949，selected 0.2902，noise 0.2823，constant 0.2949；平均ΔR²=-0.0047，固定OOF bootstrap CI [-0.0180,0.0274]。25 folds仅10改善，最常选2200–2500 spread（7次）、TPSA（5次）、1500–1800 RBF（3次）。四个低P组约占seed-averaged baseline MSE的46.3%，Item193单独约27%。没有稳定新增预测价值。14e与14c/d的原始fold分配不同（ID编码差异可能改变划分），不应直接比较其baseline。

![4_latent_14e 真实实验总图](4_latent_14e_outputs/4_latent_14e_virtual_descriptor_discovery.png)

**重点图解：** **A** nested R²；**B** 外层误差差异；**C** 公式选择频率；**D** 实际/预测散点。注意seed-averaged prediction R²（0.3189→0.3200）与mean seed R²不同。

[打开原始 PNG](4_latent_14e_outputs/4_latent_14e_virtual_descriptor_discovery.png)

**原始数值摘录（JSON；各表指标口径见上文）**

| 模型 | mean seed R² | seed-averaged OOF R² |
| --- | --- | --- |
| baseline | 0.2949 | 0.3189 |
| selected | 0.2902 | 0.3200 |
| noise | 0.2823 | 0.3043 |
| constant | 0.2949 | 0.3189 |

<details>
<summary>原始协议（JSON，展开查看）</summary>

```json
{
  "outer_seeds": [
    40,
    42,
    123,
    2025,
    2026
  ],
  "outer_folds": 5,
  "inner_folds": 3,
  "ftir_dim": 24,
  "preprocess": "raw",
  "iterations": 400,
  "depth": 6,
  "learning_rate": 0.05,
  "l2_leaf_reg": 5.0,
  "threads": 4,
  "candidate_limit": 210,
  "shortlist": 6,
  "max_selected": 2,
  "min_inner_mse_gain": 0.005,
  "ridge_alpha": 12.0,
  "bootstrap": 1000,
  "self_test": false,
  "all_CV_splits_disjoint_by_polymer": true,
  "inner_selection_does_not_access_outer_test_labels": true,
  "PCA_scaler_fit_train_fold_only": true,
  "control_noise_same_within_identity": true
}
```

</details>

#### 77 | `4_latent_14f_residual_learnability_audit` — 严格 cross-fitted 残差学习（已实测）

- **脚本：** [`4_latent_14f_residual_learnability_audit.py`](4_latent_14f_residual_learnability_audit.py)
- **结果：** [`4_latent_14f_residual_learnability_audit.json`](4_latent_14f_outputs/4_latent_14f_residual_learnability_audit.json)
- **实验：** 匹配14e划分；外层训练内3-fold产生FTIR CatBoost OOF残差，polymer-level训练第二模型。Prediction-only、FTIR（PCA+窗口mean/std）、RDKit显式描述符、FTIR+RDKit、随机noise；Ridge/GP/CatBoost；修正系数固定0.5和1.0；未加入Polymer embeddings。
- **结论：** λ=0.5，baseline 0.2949→FTIR/Ridge 0.4018（Δ0.1069，CI跨零）、FTIR+RDKit/Ridge 0.3880、RDKit/GP 0.3707（23/25 folds改善，CI约[0.020,0.127]）、RDKit/CatBoost 0.3599。RDKit/GP的OOF残差R²≈0.123、Spearman≈0.352；noise和prediction-only接近零。FTIR/Ridge净改善约94%来自四个低P，RDKit/GP约59%，普通聚合物改善更广。Item159真实-2.699、baseline+0.690、FTIR修正-2.752；Item193仍严重高估。λ=1时FTIR/Ridge仅约0.298，存在过校正。

![4_latent_14f 真实实验总图](4_latent_14f_outputs/4_latent_14f_residual_learnability_audit.png)

**重点图解：** **A** 各残差模型增益；**B** actual/pred residual；**C** 性质预测散点；**D** 个体平方误差改善。B–D采用事后最高分模型，仅探索性；14g需区分残差框架与模型归纳偏置。

[打开原始 PNG](4_latent_14f_outputs/4_latent_14f_residual_learnability_audit.png)

**原始数值摘录（JSON；各表指标口径见上文）**

| 模型（λ=0.5） | mean seed R² | ΔR² | residual R² | Spearman |
| --- | --- | --- | --- | --- |
| baseline | 0.2949 | +0.0000 | — | — |
| pred/ridge@0.5 | 0.2952 | +0.0003 | 0.0019 | 0.0371 |
| pred/gp@0.5 | 0.2792 | -0.0157 | -0.0296 | -0.0655 |
| pred/catboost@0.5 | 0.2808 | -0.0141 | -0.0225 | -0.0596 |
| FTIR/ridge@0.5 | 0.4018 | +0.1069 | 0.0483 | 0.2686 |
| FTIR/gp@0.5 | 0.3122 | +0.0173 | 0.0241 | 0.1449 |
| FTIR/catboost@0.5 | 0.3066 | +0.0117 | 0.0329 | 0.1434 |
| RDKit/ridge@0.5 | 0.3251 | +0.0302 | 0.0190 | 0.2303 |
| RDKit/gp@0.5 | 0.3707 | +0.0758 | 0.1235 | 0.3522 |
| RDKit/catboost@0.5 | 0.3599 | +0.0650 | 0.1480 | 0.2811 |
| FTIR+RDKit/ridge@0.5 | 0.3880 | +0.0931 | 0.0155 | 0.2525 |
| FTIR+RDKit/gp@0.5 | 0.3224 | +0.0275 | 0.0495 | 0.2219 |
| FTIR+RDKit/catboost@0.5 | 0.3127 | +0.0178 | 0.0497 | 0.1440 |
| noise/ridge@0.5 | 0.2964 | +0.0015 | 0.0031 | 0.0603 |

<details>
<summary>原始协议（JSON，展开查看）</summary>

```json
{
  "input_dir": null,
  "reference_script": null,
  "reference_14e": null,
  "out_dir": null,
  "target": "CO2",
  "seeds": [
    40,
    42,
    123,
    2025,
    2026
  ],
  "outer_folds": 5,
  "inner_folds": 3,
  "ftir_dim": 24,
  "preprocess": "raw",
  "iterations": 400,
  "depth": 6,
  "learning_rate": 0.05,
  "l2": 5.0,
  "threads": 4,
  "residual_iterations": 200,
  "ridge_alpha": 10.0,
  "models": [
    "ridge",
    "gp",
    "catboost"
  ],
  "strengths": [
    0.5,
    1.0
  ],
  "polymer_embeddings": null,
  "embedding_prefix": "emb_",
  "embedding_dim": 16,
  "no_rdkit": false,
  "bootstrap": 1000,
  "low_threshold": -2.0,
  "self_test": false
}
```

</details>

#### 78 | `4_latent_14g_residual_chemical_interpretation` — 残差化学归因与直接预测/模型集成对照（已实测）

- **脚本：** [`4_latent_14g_residual_chemical_interpretation.py`](4_latent_14g_residual_chemical_interpretation.py)
- **结果：** [`4_latent_14g_residual_chemical_interpretation.json`](4_latent_14g_outputs/4_latent_14g_residual_chemical_interpretation.json)
- **实验：** 固定14f fold manifest，λ=0.5；Direct Ridge/GP、ensemble 与 residual 对照；FTIR Ridge PCA系数反投影（逆标准化、PCA矩阵），窗口mean/std独立分析；RDKit/GP逐描述符重新拟合消融。
- **结论：** FTIR Ridge ensemble 0.4035≈residual Ridge 0.4018；RDKit direct GP 0.3862>residual GP 0.3707。残差学习本身无独立优势证据。FTIR PCA局部响应1732 cm⁻¹ +0.0516（24/25符号一致）、2856 +0.0226（25/25）；窗口统计消融2200–2500 ΔMSE=+0.1196（24/25），其中Item159约68.5%净贡献；2800–3100 +0.0055（21/25），3100–3600仅+0.0003。RDKit消融TPSA +0.0170、RotBonds +0.0111、FractionCSP3 +0.0093；排除四个低P的事后评价分别约+0.0015/+0.0066/+0.0106。RotBonds和FractionCSP3的贡献更广；TPSA、柔性、骨架构型都只是结构代理，不是膜物理量直接测量。

![4_latent_14g 真实实验总图](4_latent_14g_outputs/4_latent_14g_residual_chemical_interpretation.png)

**重点图解：** **A** 模型归纳偏置/集成；**B** PCA部分反投影；**C** 标准化谱统计系数；**D/E** 逐描述符/窗口消融；**F** 个体误差改善。2200–2500含大气CO₂吸收区域，需排查背景；2800–3100与14a/b/d形成候选交集，但同一数据反复检验非独立验证。

[打开原始 PNG](4_latent_14g_outputs/4_latent_14g_residual_chemical_interpretation.png)

**原始数值摘录（JSON；各表指标口径见上文）**

| 模型 | mean seed R² |
| --- | --- |
| baseline | 0.2949 |
| FTIR residual Ridge | 0.4018 |
| RDKit residual GP | 0.3707 |
| FTIR direct Ridge | 0.3046 |
| RDKit direct GP | 0.3862 |
| FTIR+RDKit direct Ridge | 0.2765 |
| FTIR+RDKit direct GP | 0.3183 |
| FTIR direct GP | 0.2945 |
| RDKit direct Ridge | 0.2305 |
| FTIR Ridge ensemble | 0.4035 |
| RDKit GP ensemble | 0.3833 |
| FTIR+RDKit GP ensemble | 0.3194 |
| pred-only residual Ridge | 0.2952 |
| pred-only residual GP | 0.2792 |

<details>
<summary>原始协议（JSON，展开查看）</summary>

```json
{
  "input_dir": null,
  "reference_script": null,
  "reference_14e": null,
  "reference_14f": null,
  "out_dir": null,
  "manifest": null,
  "target": "CO2",
  "seeds": [
    40,
    42,
    123,
    2025,
    2026
  ],
  "outer_folds": 5,
  "inner_folds": 3,
  "ftir_dim": 24,
  "preprocess": "raw",
  "iterations": 400,
  "depth": 6,
  "learning_rate": 0.05,
  "l2": 5.0,
  "threads": 4,
  "ridge_alpha": 10.0,
  "residual_iterations": 200,
  "bootstrap": 1000,
  "low_threshold": -2.0,
  "self_test": false
}
```

</details>

#### 79 | `4_latent_14h_ftir_artifact_sensitivity_audit` — FTIR 背景与预处理敏感性（已实测）

- **脚本：** [`4_latent_14h_ftir_artifact_sensitivity_audit.py`](4_latent_14h_ftir_artifact_sensitivity_audit.py)
- **结果：** [`4_latent_14h_ftir_artifact_sensitivity_audit.json`](4_latent_14h_outputs/4_latent_14h_ftir_artifact_sensitivity_audit.json)
- **实验：** 同14f/g固定划分与raw基线；屏蔽2300–2400、2200–2500、3600–4000及组合窗口；等宽sham，统计量通道单独屏蔽，二次去趋势，SG一阶导数；每种处理重训CatBoost、Direct Ridge、ensemble、Residual Ridge。
- **结论：** Residual Ridge raw 0.4018；narrow 0.4015，broad 0.2895，stats-only broad 0.3131；二次去趋势0.4147（增量+0.0129，CI跨零），SG导数0.222。Item159预测raw -2.752，narrow -2.723，broad +0.620，stats-only broad +0.623。2350附近窄窗不是性能改善的必要条件；宽窗低维统计是关键，但仍高度依赖个别样本，不能排除其他采集/基线干扰。普通125组seed-averaged R² raw 0.4011→detrend 0.4289。只测试一种SG参数，不可否定所有导数处理。

![4_latent_14h 真实实验总图](4_latent_14h_outputs/4_latent_14h_ftir_artifact_sensitivity_audit.png)

**重点图解：** **A/B** 预处理性能与相对raw差异；**C** seed稳定性；**D/E** 低P误差与Item159/193轨迹；**F** 窄/宽mask散点。后续不再继续14h2谱段追踪，转向无物理先验的虚拟空间。

[打开原始 PNG](4_latent_14h_outputs/4_latent_14h_ftir_artifact_sensitivity_audit.png)

**原始数值摘录（JSON；各表指标口径见上文）**

| 预处理 | CatBoost | Direct Ridge | Ridge ensemble | Residual Ridge |
| --- | --- | --- | --- | --- |
| raw | 0.2949 | 0.3046 | 0.4035 | 0.4018 |
| mask_narrow | 0.2970 | 0.3068 | 0.4023 | 0.4015 |
| mask_broad | 0.2912 | 0.2046 | 0.2915 | 0.2895 |
| mask_high | 0.3026 | 0.3261 | 0.3935 | 0.3926 |
| mask_combined | 0.2864 | 0.2437 | 0.3045 | 0.3028 |
| sham_mask | 0.2935 | 0.3068 | 0.4025 | 0.4009 |
| stats_narrow | 0.2949 | 0.3070 | 0.4029 | 0.4013 |
| stats_broad | 0.2949 | 0.2520 | 0.3154 | 0.3131 |
| detrend | 0.3120 | 0.3403 | 0.4140 | 0.4147 |
| sg_derivative | 0.1854 | 0.1352 | 0.2303 | 0.2221 |

<details>
<summary>原始协议（JSON，展开查看）</summary>

```json
{
  "input_dir": null,
  "reference_script": null,
  "reference_14e": null,
  "reference_14f": null,
  "manifest": null,
  "out_dir": null,
  "target": "CO2",
  "seeds": [
    40,
    42,
    123,
    2025,
    2026
  ],
  "outer_folds": 5,
  "inner_folds": 3,
  "ftir_dim": 24,
  "iterations": 400,
  "depth": 6,
  "learning_rate": 0.05,
  "l2": 5.0,
  "threads": 4,
  "ridge_alpha": 10.0,
  "bootstrap": 1000,
  "low_threshold": -2.0,
  "sg_width": 100.0,
  "modes": [
    "raw",
    "mask_narrow",
    "mask_broad",
    "mask_high",
    "mask_combined",
    "sham_mask",
    "stats_narrow",
    "stats_broad",
    "detrend",
    "sg_derivative"
  ],
  "self_test": false,
  "allow_no_manifest": false
}
```

</details>

### 4_latent 15a–15c：CO₂ 单性质 Virtual Latent Space 与逆向变形

> **重要：** 15系列使用已知CO₂标签优化每个聚合物坐标，R²≥0.95是Oracle构造目标，不能与14系列GroupKFold R²直接比较。15b/c使用125个匹配聚合物，15a为129个。

#### 80 | `4_latent_15a_property_optimal_virtual_latent_space` — 独立随机性质最优 Virtual Latent Space（已实测）

- **脚本：** [`4_latent_15a_property_optimal_virtual_latent_space.py`](4_latent_15a_property_optimal_virtual_latent_space.py)
- **结果：** [`4_latent_15a_property_optimal_virtual_latent_space.json`](4_latent_15a_outputs/4_latent_15a_property_optimal_virtual_latent_space.json)
- **实验：** 129 polymer标签来自14f JSON；129×24D Gaussian随机坐标与Linear/MLP头共同优化，prediction/geometry两种目标，20 restarts×4配置×真实/置乱=160次；Adam lr0.02，最大600步，达到R²≥0.95停止；保存0.3/0.5/0.7/0.9/0.95 checkpoint。Random、Label-only、Label+noise与Shuffled-label控制。**全部为Oracle拟合，非Group泛化。**
- **结论：** 所有真实与置乱运行均达到0.95，最终均值约0.953–0.954；geometry/linear的distance–property Spearman=0.2715（random -0.0250、label+noise 0.1475、label-only≈1），kNN5 gap ratio=0.6727（random 1.0151），但effective rank≈21.78，与random 21.95接近。跨初始化RSA最高仅0.1123。历史事后诊断：第一组geometry/linear初始–最终距离RSA≈0.876；去除标签线性信息后跨初始化RSA≈0.0283。高R²主要来自少数可读出性质方向，不能据此确定其他维度的物理意义。

![4_latent_15a 真实实验总图](4_latent_15a_outputs/4_latent_15a_property_optimal_virtual_latent_space.png)

**重点图解：** **A/B** 优化轨迹与真假标签成功率；**C** 几何随R²演化；**D** 方差谱几乎仍像随机空间；**E** PCA二维无清晰整体性质梯度；**F** 几何改善不超越标签直编码的解释。

[打开原始 PNG](4_latent_15a_outputs/4_latent_15a_property_optimal_virtual_latent_space.png)

**原始数值摘录（JSON；各表指标口径见上文）**

| 优化/头 | true R² | shuffled R² | distance ρ | effective rank | restart RSA |
| --- | --- | --- | --- | --- | --- |
| prediction/linear | 0.9533 | 0.9532 | 0.2046 | 21.82 | 0.0603 |
| geometry/linear | 0.9532 | 0.9539 | 0.2715 | 21.78 | 0.1123 |
| prediction/mlp | 0.9535 | 0.9538 | 0.1335 | 21.91 | 0.0272 |
| geometry/mlp | 0.9541 | 0.9538 | 0.1921 | 21.92 | 0.0600 |

<details>
<summary>原始协议（JSON，展开查看）</summary>

```json
{
  "target": "CO2",
  "reference_json": null,
  "targets_csv": null,
  "target_column": "actual",
  "target_scale": "log10",
  "dims": [
    24
  ],
  "heads": [
    "linear",
    "mlp"
  ],
  "regimes": [
    "prediction",
    "geometry"
  ],
  "restarts": 20,
  "seed": 40,
  "max_steps": 600,
  "stop_r2": 0.95,
  "lr": 0.02,
  "geometry_weight": 0.25,
  "variance_weight": 0.05,
  "covariance_weight": 0.02,
  "drift_weight": 0.001,
  "threads": 4,
  "out_dir": null,
  "self_test": false
}
```

</details>

#### 81 | `4_latent_15b_minimum_virtual_deformation` — 真实三模态空间的线性最小虚拟变形（已实测）

- **脚本：** [`4_latent_15b_minimum_virtual_deformation.py`](4_latent_15b_minimum_virtual_deformation.py)
- **结果：** [`4_latent_15b_minimum_virtual_deformation.json`](4_latent_15b_outputs/4_latent_15b_minimum_virtual_deformation.json)
- **实验：** 125 matched polymers（排除Item1/2/7/40无效SMILES），FTIR平均714D、Morgan2048D、冻结Polymer128D，统一24D PCA白化。Fixed-unit head 与 covariance-preserving 两种解析最小变形，R²阈值0.5/0.7/0.9/0.95，100标签置乱；原始空间另做fold-local Ridge OOF。Oracle使用全体标签和坐标，仅作诊断。
- **结论：** FTIR/RDKit/Polymer 原始OLS Oracle R²=0.6634/0.4740/0.5542，OOF Ridge=0.3553/0.2721/0.1918；covariance-preserving达到0.95的RMS vector shift=0.3909/0.5776/0.5002（置乱约0.855/0.863/0.866）；变形前后RSA=0.9972/0.9859/0.9957。扰动均rank-1，沿预测头投影与原始OLS残差Pearson≈0.981/0.957/0.968。FTIR/RDKit/Polymer Item193扰动约0.36/3.46/1.81。最小扰动排序是原始OLS R²与几何约束的数学函数，不是独立物理指标。

![4_latent_15b 真实实验总图](4_latent_15b_outputs/4_latent_15b_minimum_virtual_deformation.png)

**重点图解：** **A/B** 阈值-扰动曲线和原空间拟合/OOF；**C** 真假标签变形；**D** 原始几何基本保留；**E** 个体扰动；**F** 残差编码。固定线性头下 ΔZ=c r wᵀ/||w||²，故rank≤1。白化空间协方差保持解同样受原始线性可读出性确定。

[打开原始 PNG](4_latent_15b_outputs/4_latent_15b_minimum_virtual_deformation.png)

**原始数值摘录（JSON；各表指标口径见上文）**

| 模态 | OLS Oracle R² | OOF Ridge R² | RMS shift @0.95 | 原始/变形RSA |
| --- | --- | --- | --- | --- |
| FTIR | 0.6634 | 0.3553 | 0.3909 | 0.9972 |
| RDKit | 0.4740 | 0.2721 | 0.5776 | 0.9859 |
| Polymer | 0.5542 | 0.1918 | 0.5002 | 0.9957 |

<details>
<summary>原始协议（JSON，展开查看）</summary>

```json
{
  "target": "CO2",
  "input_dir": null,
  "reference_script": null,
  "reference_15a": null,
  "out_dir": null,
  "embedding_npz": null,
  "polymer_embeddings": null,
  "without_polymer": false,
  "embedding_prefix": "emb_",
  "checkpoint": null,
  "batch_size": 64,
  "dims": [
    24
  ],
  "thresholds": [
    0.5,
    0.7,
    0.9,
    0.95
  ],
  "seed": 40,
  "permutations": 100,
  "threads": 4,
  "self_test": false,
  "encoder_mode": "require",
  "preprocess": "raw",
  "seeds": [
    40,
    42,
    123,
    2025,
    2026
  ],
  "folds": 5
}
```

</details>

#### 82 | `4_latent_15c_nonlinear_virtual_deformation` — 非线性、局部几何约束的虚拟变形（已实测）

- **脚本：** [`4_latent_15c_nonlinear_virtual_deformation.py`](4_latent_15c_nonlinear_virtual_deformation.py)
- **结果：** [`4_latent_15c_nonlinear_virtual_deformation.json`](4_latent_15c_outputs/4_latent_15c_nonlinear_virtual_deformation.json)
- **实验：** 直接复用15b同一125×24D三模态白化坐标；Tanh/Softplus MLP hidden12，训练120步后冻结；5 seeds，β=0/5，kNN5，80步近似优化；真实/固定置乱，共120 runs。Gradient-ray、15b线性、残差条件化、梯度正交对照。仍为Oracle诊断，非独立预测；非线性优化不保证全局最小解。
- **结论：** β=5真实标签，FTIR/RDKit/Polymer原始MLP均值R²=0.9565/0.8526/0.9533，优化后0.9677/0.9515/0.9655；10/10均可行，但FTIR 5/10、Polymer 6/10原本已过阈值。非零扰动RMS约0.052/0.129/0.070，effective rank=2.64/3.62/4.32，梯度ray rank=2.33/3.50/3.23。非零扰动梯度平行能量占比98.5%/78.9%/91.9%。条件化跨头距离RSA=0.502/0.528/0.536；置乱对照=0.542/0.667/0.458；FTIR/Polymer非零只来自Softplus，不能视为跨架构验证。RDKit的梯度正交RSA较高，但置乱组有回退ray解及近零距离导致strain数值不稳，缺乏公平对照。单一置乱重复使用，不是5个独立置乱或显著性检验。

![4_latent_15c 真实实验总图](4_latent_15c_outputs/4_latent_15c_nonlinear_virtual_deformation.png)

**重点图解：** **A** 预测头拟合饱和；**B** 非线性扰动小且接近gradient ray，不可与不同容量/基线的线性头直接比较；**C** rank>1但置乱也高秩；**D** 梯度主导、邻域保留；**E** 条件化与跨头一致性；**F** 个体扰动。结论：非线性扰动主要由残差、模型局部梯度和几何约束决定，尚无独立物理意义证据。

[打开原始 PNG](4_latent_15c_outputs/4_latent_15c_nonlinear_virtual_deformation.png)

**原始数值摘录（JSON；各表指标口径见上文）**

| 模态/标签 | base R² | final R² | RMS shift | effective rank | conditioned RSA |
| --- | --- | --- | --- | --- | --- |
| FTIR|true|5 | 0.9565 | 0.9677 | 0.0259 | 1.322 | 0.502 |
| FTIR|shuffled|5 | 0.8872 | 0.9609 | 0.0786 | 2.240 | 0.542 |
| RDKit|true|5 | 0.8526 | 0.9515 | 0.1292 | 3.616 | 0.528 |
| RDKit|shuffled|5 | 0.7619 | 0.9500 | 0.1753 | 3.946 | 0.667 |
| Polymer|true|5 | 0.9533 | 0.9655 | 0.0282 | 1.729 | 0.536 |
| Polymer|shuffled|5 | 0.7738 | 0.9507 | 0.1986 | 4.479 | 0.458 |

> 表中shift/rank为全runs平均（包含零扰动）；上方正文非零扰动均值另行注明。

<details>
<summary>原始协议（JSON，展开查看）</summary>

```json
{
  "target": "CO2",
  "reference_json": null,
  "out_dir": null,
  "dim": 24,
  "target_r2": 0.95,
  "seeds": [
    40,
    42,
    123,
    2025,
    2026
  ],
  "heads": [
    "tanh",
    "softplus"
  ],
  "geometry_weights": [
    0.0,
    5.0
  ],
  "hidden": 12,
  "head_steps": 120,
  "shift_steps": 80,
  "knn": 5,
  "threads": 4,
  "self_test": false
}
```

</details>

<a id="stage16"></a>

### 4_latent 16a–16c：小样本预测策略（差分、TabPFN、局部检索）

#### 83 | `4_latent_16a_pairwise_difference_regression` — PADRE 成对差分回归（已实测）

- **脚本：** [`4_latent_16a_pairwise_difference_regression.py`](4_latent_16a_pairwise_difference_regression.py)
- **结果：** [`4_latent_16a_pairwise_difference_regression.json`](4_latent_16a_outputs/4_latent_16a_pairwise_difference_regression.json)
- **实验：** 在FTIR、RDKit、Polymer及融合视图中对比直接回归与成对差分学习。训练样本成对构建差值标签，测试聚合物通过训练锚点的已知性质加预测差值恢复绝对值；内层选择邻居数及模型。所有锚点来自对应训练折。
- **结论：** Nested PADRE 未超过直接回归，更没有超过14g历史集成；配对扩展并不增加独立实验标签。停止将PADRE作为主线。
- **重点图解：** 关注直接回归/PADRE对照、锚点数量敏感性、低渗透率误差；不把成对样本数当成独立聚合物数。

| Model/condition | Mean OOF R² |
| --- | --- |
| Historical CatBoost | 0.2949 |
| Historical FTIR ensemble | 0.4035 |
| Nested/direct | 0.3497 |
| Nested/PADRE | 0.3315 |

![16a 原始结果图](4_latent_16a_outputs/4_latent_16a_pairwise_difference_regression.png)

[打开原始 PNG](4_latent_16a_outputs/4_latent_16a_pairwise_difference_regression.png)

<details>
<summary>原始协议（JSON，展开查看）</summary>

```json
{
  "parameters": {
    "target": "CO2",
    "seeds": [
      40,
      42,
      123,
      2025,
      2026
    ],
    "outer_folds": 5,
    "inner_folds": 3,
    "threads": 4,
    "ftir_dim": 24,
    "polymer_dim": 24,
    "bootstrap": 2000,
    "iterations": 400,
    "depth": 6,
    "learning_rate": 0.05,
    "l2": 5.0,
    "pair_iterations": 200,
    "pair_depth": 4,
    "ridge_alpha": 10.0,
    "low_threshold": -2.0,
    "preprocess": "raw",
    "input_dir": null,
    "reference_script": null,
    "reference_14e": null,
    "reference_14f": null,
    "manifest": null,
    "out_dir": null,
    "checkpoint": null,
    "encoder_mode": "require",
    "embedding_npz": null,
    "polymer_embeddings": null,
    "embedding_prefix": "emb_",
    "batch_size": 64,
    "allow_no_manifest": false,
    "self_test": false
  },
  "caveats": [
    "Pairs are dependent combinations of training polymers, not independent new measurements.",
    "Pair CatBoost uses [query,anchor,difference,absolute difference]; prediction is antisymmetrized. Only training labels are used as anchors.",
    "Anchor counts and nested view/model choice are selected on reconstructed absolute inner validation errors. Fixed arms are exploratory; no outer winner is a validated selected estimator.",
    "Linear difference/all-anchor control is algebraically equivalent to direct Ridge under matched regularization.",
    "Bootstrap resamples polymers, averaging squared errors across seeds; repeated seeds are dependent. CIs are descriptive, not external validation.",
    "Historical ensemble is recomputed in the 14g feature style; fold identity is checked against 14f, but no claim of exact historical metric replication without checking old output and software versions.",
    "Optional Polymer embeddings must be frozen and not trained using downstream CO2 labels. Missing embeddings are retained with fold-local imputation and a missingness flag; no 15-series label-optimized coordinates.",
    "Low-P threshold is evaluation only."
  ]
}
```

</details>

#### 84 | `4_latent_16b_tabpfn_benchmark` — TabPFN 小样本基准（未完成）

- **脚本：** [`4_latent_16b_tabpfn_benchmark.py`](4_latent_16b_tabpfn_benchmark.py)
- **实验：** 拟比较 TabPFN 与现有 Ridge/GP/CatBoost。
- **状态：** 历史运行因 Windows 环境下的认证/访问问题未完成；本次找到脚本但没有真实结果JSON/PNG，不能评价 TabPFN 性能。不计入已实测数。

#### 85 | `4_latent_16c_local_retrieval_regression` — 局部检索回归（已实测）

- **脚本：** [`4_latent_16c_local_retrieval_regression.py`](4_latent_16c_local_retrieval_regression.py)
- **结果：** [`4_latent_16c_local_retrieval_regression.json`](4_latent_16c_outputs/4_latent_16c_local_retrieval_regression.json)
- **实验：** 折内标准化的欧氏近邻，K=5/10/20/40/60；局部 Ridge/GP/kNN 与全局模型、固定融合和内层自适应选择比较。保留129 Item。
- **结论：** 局部检索和自适应选择未优于全局回归；历史+Local也未提高14g。历史+Local ΔR²=-0.0060，95% CI [-0.0368,0.0306]。不继续大规模调整K。
- **重点图解：** K敏感性及Nested/global、local、adaptive对照，关注局部近邻不保证性质相近。

| Model/condition | Mean OOF R² |
| --- | --- |
| Historical FTIR ensemble | 0.4035 |
| Nested/global | 0.3497 |
| Nested/local | 0.3158 |
| Nested/blend | 0.3007 |
| Nested/adaptive | 0.3366 |
| Historical+Local | 0.3975 |

![16c 原始结果图](4_latent_16c_outputs/4_latent_16c_local_retrieval_regression.png)

[打开原始 PNG](4_latent_16c_outputs/4_latent_16c_local_retrieval_regression.png)

<details>
<summary>原始协议（JSON，展开查看）</summary>

```json
{
  "parameters": {
    "target": "CO2",
    "seeds": [
      40,
      42,
      123,
      2025,
      2026
    ],
    "outer_folds": 5,
    "inner_folds": 3,
    "threads": 4,
    "ftir_dim": 24,
    "polymer_dim": 24,
    "bootstrap": 2000,
    "iterations": 400,
    "depth": 6,
    "learning_rate": 0.05,
    "l2": 5.0,
    "pair_iterations": 200,
    "pair_depth": 4,
    "ridge_alpha": 10.0,
    "low_threshold": -2.0,
    "neighbors": [
      5,
      10,
      20,
      40,
      60
    ],
    "local_catboost": false,
    "cat_neighbors": [
      20,
      40
    ],
    "preprocess": "raw",
    "input_dir": null,
    "reference_script": null,
    "reference_14e": null,
    "reference_14f": null,
    "reference_16a": null,
    "manifest": null,
    "out_dir": null,
    "checkpoint": null,
    "encoder_mode": "require",
    "embedding_npz": null,
    "polymer_embeddings": null,
    "embedding_prefix": "emb_",
    "batch_size": 64,
    "allow_no_manifest": false,
    "self_test": false
  },
  "caveats": [
    "Retrieval uses Euclidean distance in fold-standardized input space, same feature recipe as 16a. Concatenated views are not dimension-balanced.",
    "One training row per polymer; no query labels in retrieval or local fit. PCA/imputation and scaling fitted on training fold, not separately per local subset.",
    "K is selected by inner absolute-property SSE. Effective K=min(requested K, training size) in each split; fixed K curves are exploratory.",
    "Local Ridge/GP use same fixed hyperparameters as global counterparts; optional CatBoost uses same hyperparameters but single thread, with mean fallback for constant local targets/features.",
    "Nested adaptive chooses global, local or fixed 50/50 blend on inner data only; no outer label gating. Historical+Local is a fixed 50/50 blend.",
    "Paired polymer bootstrap on mean seed squared errors; repeated seeds are dependent. No external validation or claim of recovered missing features.",
    "Historical FTIR ensemble recalculated; compare with 16a historical 0.40347339 for CO2.",
    "Frozen Polymer embeddings only; no Stage 15 target-optimized coordinates."
  ]
}
```

</details>

<a id="stage17"></a>

### 4_latent 17a–17e：链段构象、几何与多尺度拓扑

#### 86 | `4_latent_17a_oligomer_conformer_generation` — 孤立寡聚物构象生成（已实测）

- **脚本：** [`4_latent_17a_oligomer_conformer_generation.py`](4_latent_17a_oligomer_conformer_generation.py)
- **结果：** [`4_latent_17a_oligomer_conformer_generation.json`](4_latent_17a_outputs/4_latent_17a_oligomer_conformer_generation.json)
- **实验：** 129名义Item中125个有效重复单元，117个唯一结构；对合法的双端连接PSMILES构建N=1/3/5规则head-to-tail、H-capped孤立寡聚物。ETKDG生成每个唯一结构每个长度10构象，MMFF94优化（300步）。
- **结论：** 链长增加导致生成与收敛覆盖显著下降；未涉及性质训练。Item 1/2/7/40缺失或不合法，不猜测补全结构。
- **重点图解：** 构象生成与收敛率、链长覆盖和失败诊断。缓存坐标与原子/键/能量及收敛状态用于后续描述符计算；不代表平衡系综、真实膜堆积或自由体积。

| N | 请求 | 嵌入 | 收敛 | 有收敛构象Item |
| --- | --- | --- | --- | --- |
| 1 | 1170 | 1170 | 1158 | 125 |
| 3 | 1170 | 1012 | 605 | 84 |
| 5 | 1170 | 615 | 243 | 40 |

![17a 原始结果图](4_latent_17a_outputs/4_latent_17a_oligomer_conformer_generation.png)

[打开原始 PNG](4_latent_17a_outputs/4_latent_17a_oligomer_conformer_generation.png)

<details>
<summary>原始协议（JSON，展开查看）</summary>

```json
{
  "parameters": {
    "target": "CO2",
    "input_dir": null,
    "reference_16c": null,
    "out_dir": null,
    "lengths": [
      1,
      3,
      5
    ],
    "n_conformers": 10,
    "threads": 4,
    "seed": 40,
    "max_iters": 300,
    "embed_attempts": 100,
    "embed_timeout": 20,
    "max_atoms": 600,
    "coord_step": 0.01,
    "self_test": false
  },
  "caveats": [
    "Only connected units with exactly two degree-one single-bond attachment dummies expanded; no guessed connectivity for other cases.",
    "Regular head-to-tail, hydrogen-capped, isolated oligomers. Copolymer sequences and tacticity not recovered. Unassigned stereo can vary among sampled geometries; not all variation is conformational flexibility.",
    "ETKDG samples are not equilibrium MD ensembles. Relative forcefield energies only for converged geometries within same oligomer, not comparable across N or forcefields.",
    "Nonconverged finite coordinates flagged; downstream default should use converged only.",
    "No target fitting; actual film packing, free volume and crystallinity not measured.",
    "Coordinates centered and quantized; error <= half step per axis. Atom indices refer to stored atom order, not canonical SMILES order. Shortest path may be nonunique in rings.",
    "Duplicate canonical repeat units share geometry cache; actual polymers may differ."
  ]
}
```

</details>

#### 87 | `4_latent_17b_chain_geometry_flexibility` — 链段几何与柔性描述符（已实测）

- **脚本：** [`4_latent_17b_chain_geometry_flexibility.py`](4_latent_17b_chain_geometry_flexibility.py)
- **结果：** [`4_latent_17b_chain_geometry_flexibility.json`](4_latent_17b_outputs/4_latent_17b_chain_geometry_flexibility.json)
- **实验：** 仅使用17a收敛构象，提取每个N的27个几何/柔性描述符（Rg、端到端距离、extension ratio、asphericity、NPR、骨架转角/扭转、重复单元间接触、能量范围、RMSD等），共81维。标准差/能量分布/RMSD等要求至少3构象；缺失标记和matched-direct对照。
- **结论：** 历史+geometry R²=0.450606，相比14g +0.04713，CI [0.00477,0.09854]；但单独Nested/geometry仅0.3788，说明增益依赖集成，且构象覆盖不均。
- **重点图解：** 链长覆盖、模型增益、几何和缺失标记对照；暂不能把增益解释为已测膜柔性。

| Model/condition | Mean OOF R² |
| --- | --- |
| Historical FTIR ensemble | 0.4035 |
| Nested/direct | 0.3397 |
| Nested/geometry | 0.3788 |
| Nested/matched-direct | 0.3310 |
| Nested/mask-only | 0.3219 |
| Historical+geometry | 0.4506 |

![17b 原始结果图](4_latent_17b_outputs/4_latent_17b_chain_geometry_flexibility.png)

[打开原始 PNG](4_latent_17b_outputs/4_latent_17b_chain_geometry_flexibility.png)

<details>
<summary>原始协议（JSON，展开查看）</summary>

```json
{
  "parameters": {
    "target": "CO2",
    "seeds": [
      40,
      42,
      123,
      2025,
      2026
    ],
    "outer_folds": 5,
    "inner_folds": 3,
    "threads": 4,
    "ftir_dim": 24,
    "polymer_dim": 24,
    "bootstrap": 2000,
    "iterations": 400,
    "depth": 6,
    "learning_rate": 0.05,
    "l2": 5.0,
    "pair_iterations": 200,
    "pair_depth": 4,
    "ridge_alpha": 10.0,
    "low_threshold": -2.0,
    "preprocess": "raw",
    "encoder_mode": "off",
    "embedding_prefix": "emb_",
    "batch_size": 64,
    "input_dir": null,
    "reference_script": null,
    "reference_14e": null,
    "reference_14f": null,
    "reference_16a": null,
    "reference_17a": null,
    "reference_16c": null,
    "manifest": null,
    "out_dir": null,
    "checkpoint": null,
    "embedding_npz": null,
    "polymer_embeddings": null,
    "lengths": [
      1,
      3,
      5
    ],
    "min_conformers": 1,
    "models": [
      "Ridge",
      "GP",
      "CatBoost"
    ],
    "allow_no_manifest": false,
    "self_test": false
  },
  "caveats": [
    "17a geometries are isolated regular H-capped oligomers, not real film morphologies. Unspecified stereo can affect geometry and RMSD.",
    "Only converged conformers; SD/energy spread/RMSD require at least three. No equilibrium Boltzmann interpretation. No topology triangles or Betti numbers in this stage.",
    "Primary metrics retain all Items; fold-only imputation and missing indicators; missing geometry query uses matched direct prediction. Mask-only control uses same fallback.",
    "Multi combines partially available lengths; no complete-case filtering. Identical source structures share descriptors; original Item folds may split identical SMILES across folds.",
    "Best observed length arms are descriptive, not independently selected; nested arms selected in training only. Bootstrap resamples Items, not independent data sets."
  ]
}
```

</details>

#### 88 | `4_latent_17c_multiscale_topology` — 多尺度空间拓扑（已实测）

- **脚本：** [`4_latent_17c_multiscale_topology.py`](4_latent_17c_multiscale_topology.py)
- **结果：** [`4_latent_17c_multiscale_topology.json`](4_latent_17c_outputs/4_latent_17c_multiscale_topology.json)
- **实验：** 以重原子点云构造多尺度Vietoris–Rips 2-skeleton（2–4 Å距离尺度），统计边、三角形、连通分量及GF(2)上的β0/β1等，每长度70维、三长度210维。Strict只使用收敛构象；relaxed在无收敛构象时允许有限坐标作为敏感性对照。不是Mol-TDL神经网络复现。
- **结论：** 历史+geometry+topology 0.452766，相对14g +0.04929，CI [0.01529,0.10123]；相对17b仅+0.00216，CI [-0.01553,0.02921]。新增拓扑没有可靠超过几何集成。
- **重点图解：** 拓扑覆盖/尺度、strict与relaxed、17b对照；拓扑代理不是实际膜连通自由体积。

| Model/condition | Mean OOF R² |
| --- | --- |
| Historical FTIR ensemble | 0.4035 |
| Historical+topology | 0.4195 |
| Historical+relaxed | 0.4360 |
| 17b/Historical+geometry | 0.4506 |
| Historical+geometry+topology | 0.4528 |

![17c 原始结果图](4_latent_17c_outputs/4_latent_17c_multiscale_topology.png)

[打开原始 PNG](4_latent_17c_outputs/4_latent_17c_multiscale_topology.png)

<details>
<summary>原始协议（JSON，展开查看）</summary>

```json
{
  "parameters": {
    "target": "CO2",
    "seeds": [
      40,
      42,
      123,
      2025,
      2026
    ],
    "outer_folds": 5,
    "inner_folds": 3,
    "threads": 4,
    "ftir_dim": 24,
    "polymer_dim": 24,
    "bootstrap": 2000,
    "iterations": 400,
    "depth": 6,
    "learning_rate": 0.05,
    "l2": 5.0,
    "pair_iterations": 200,
    "pair_depth": 4,
    "ridge_alpha": 10.0,
    "low_threshold": -2.0,
    "preprocess": "raw",
    "encoder_mode": "off",
    "embedding_prefix": "emb_",
    "batch_size": 64,
    "input_dir": null,
    "reference_script": null,
    "reference_14e": null,
    "reference_14f": null,
    "reference_16a": null,
    "reference_17a": null,
    "reference_16c": null,
    "manifest": null,
    "out_dir": null,
    "checkpoint": null,
    "embedding_npz": null,
    "polymer_embeddings": null,
    "lengths": [
      1,
      3,
      5
    ],
    "min_conformers": 1,
    "models": [
      "Ridge",
      "GP",
      "CatBoost"
    ],
    "allow_no_manifest": false,
    "self_test": false
  },
  "caveats": [
    "All primary scores use all Items; fold-local median fill + missing flags; missing topology queries revert to matched direct model.",
    "Strict uses converged only. Relaxed uses finite nonconverged only when zero converged; quality not assured, separate sensitivity arm. SD requires >=3 conformers.",
    "Heavy-atom VR 2-skeleton, exact beta0 and beta1 over GF(2); not a replication of Mol-TDL network. No real film packing/free volume.",
    "Identical SMILES can occur in different Item folds; comparison preserves historical folds, not strict chemical scaffold holdout.",
    "17b comparison uses stored OOF predictions after fold/source verification; fixed blend is exploratory and does not tune on test labels. Post-hoc best length is descriptive.",
    "Bootstrap resamples Items with paired repeated-seed predictions, does not include retraining uncertainty."
  ]
}
```

</details>

#### 89 | `4_latent_17d_conformer_recovery` — 构象恢复与缓存修复（已实测）

- **脚本：** [`4_latent_17d_conformer_recovery.py`](4_latent_17d_conformer_recovery.py)
- **结果：** [`4_latent_17d_conformer_recovery.json`](4_latent_17d_outputs/4_latent_17d_conformer_recovery.json)
- **实验：** 复用17a已收敛坐标，继续未收敛优化至2000步并对失败结构重试2轮；保持N=1/3/5及每结构10构象目标，不使用CO₂标签。
- **结论：** 收敛数由2006/3510提高至3501/3510，125个有效Item均有三个长度的收敛构象；N5仍有一个结构仅1构象（Item160），无法满足方差统计。4个无效Item仍缺失。缓存采用压缩量化坐标（int16、0.01 Å、zlib+base64），不是平衡MD。
- **重点图解：** 修复前后覆盖及收敛数、重试来源；本阶段不报告性质R²。

| N | 17a收敛数 | 17d收敛数 | 有收敛Item | ≥3构象Item |
| --- | --- | --- | --- | --- |
| 1 | 1158 | 1170 | 125 | 125 |
| 3 | 605 | 1170 | 125 | 125 |
| 5 | 243 | 1161 | 125 | 124 |

![17d 原始结果图](4_latent_17d_outputs/4_latent_17d_conformer_recovery.png)

[打开原始 PNG](4_latent_17d_outputs/4_latent_17d_conformer_recovery.png)

<details>
<summary>原始协议（JSON，展开查看）</summary>

```json
{
  "parameters": {
    "target": "CO2",
    "reference_17a": null,
    "out_dir": null,
    "lengths": [
      1,
      3,
      5
    ],
    "n_conformers": 10,
    "threads": 4,
    "max_iters": 2000,
    "retry_rounds": 2,
    "embed_attempts": 100,
    "embed_timeout": 20,
    "max_atoms": 600,
    "seed": 40,
    "coord_step": 0.01,
    "limit_structures": 0
  },
  "caveats": [
    "Only connected units with exactly two degree-one single-bond attachment dummies expanded; no guessed connectivity for other cases.",
    "Regular head-to-tail, hydrogen-capped, isolated oligomers. Copolymer sequences and tacticity not recovered. Unassigned stereo can vary among sampled geometries; not all variation is conformational flexibility.",
    "ETKDG samples are not equilibrium MD ensembles. Relative forcefield energies only for converged geometries within same oligomer, not comparable across N or forcefields.",
    "Nonconverged finite coordinates flagged; downstream default should use converged only.",
    "No target fitting; actual film packing, free volume and crystallinity not measured.",
    "Coordinates centered and quantized; error <= half step per axis. Atom indices refer to stored atom order, not canonical SMILES order. Shortest path may be nonunique in rings.",
    "Duplicate canonical repeat units share geometry cache; actual polymers may differ.",
    "17d repairs valid repeat units only; missing/invalid Items not guessed. Original converged coordinates and energies retained. New structures are isolated force-field minima, not equilibrium samples or experimental chain states. Duplicate conformers possible.",
    "No CO2 labels used. For repaired records embedded counts retained finite geometries; cumulative new embedding counts stored in recovery."
  ]
}
```

</details>

#### 90 | `4_latent_17e_recovered_chain_benchmark` — 恢复后链段特征联合基准（修复版，已实测）

- **脚本：** [`4_latent_17e_recovered_chain_benchmark.py`](4_latent_17e_recovered_chain_benchmark.py)
- **结果：** [`4_latent_17e_recovered_chain_benchmark.json`](4_latent_17e_outputs/4_latent_17e_recovered_chain_benchmark.json)
- **实验：** 从17d重算Geometry 81D和Topology 210D，联合GT 291D，按固定14f fold manifest测试各分块、直接/缺失控制与固定50:50历史集成。此阶段encoder-mode=off。
- **数值修复：** 初版近常量拓扑列（PTFE Item6等）导致极端标准化值、Ridge预测爆炸；该版作废。修复仅在训练折筛除相对标准差低于1e-8的数值列并将新增描述符标准化值限制在±50，不裁剪预测，不删聚合物。使用上传的 `(1)` JSON/PNG作为有效修复版，项目原名不变。
- **结论：** Hist+GT达到0.459933；相对14g +0.05646，CI [0.00661,0.14324]；相对17c +0.00717，CI [-0.02212,0.05288]。Hist+GT比matched-GT +0.07503 [0.03042,0.13805]，比mask-GT +0.06234 [0.02614,0.12439]；支持数值描述符有增量预测效用，不能归因于某个独立物理机制。恢复更多构象本身未可靠超过17c。
- **重点图解：** 对照几何、拓扑、GT联合及独立集成、paired CI和低P误差；将Hist+GT作为后续强基线。

| Model/condition | Mean OOF R² |
| --- | --- |
| Historical FTIR ensemble | 0.4035 |
| Hist+direct | 0.4188 |
| Hist+G | 0.4183 |
| Hist+T | 0.4382 |
| Hist+GT | 0.4599 |
| Hist+matched-GT | 0.3849 |
| Hist+mask-GT | 0.3976 |
| Hist+G+T | 0.4399 |
| Hist+fixed-G+T | 0.4539 |
| 17b | 0.4506 |
| 17c | 0.4528 |

![17e 原始结果图](4_latent_17e_outputs/4_latent_17e_recovered_chain_benchmark.png)

[打开原始 PNG](4_latent_17e_outputs/4_latent_17e_recovered_chain_benchmark.png)

<details>
<summary>原始协议（JSON，展开查看）</summary>

```json
{
  "parameters": {
    "target": "CO2",
    "seeds": [
      40,
      42,
      123,
      2025,
      2026
    ],
    "outer_folds": 5,
    "inner_folds": 3,
    "threads": 4,
    "ftir_dim": 24,
    "polymer_dim": 24,
    "bootstrap": 2000,
    "iterations": 400,
    "depth": 6,
    "learning_rate": 0.05,
    "l2": 5.0,
    "pair_iterations": 200,
    "pair_depth": 4,
    "ridge_alpha": 10.0,
    "low_threshold": -2.0,
    "preprocess": "raw",
    "encoder_mode": "off",
    "embedding_prefix": "emb_",
    "batch_size": 64,
    "input_dir": null,
    "reference_script": null,
    "reference_14e": null,
    "reference_14f": null,
    "reference_16a": null,
    "reference_17a": null,
    "reference_16c": null,
    "manifest": null,
    "out_dir": null,
    "checkpoint": null,
    "embedding_npz": null,
    "polymer_embeddings": null,
    "lengths": [
      1,
      3,
      5
    ],
    "min_conformers": 1,
    "models": [
      "Ridge",
      "GP",
      "CatBoost"
    ],
    "allow_no_manifest": false,
    "self_test": false,
    "reference_17d": null,
    "reference_17b": null,
    "reference_17c": null,
    "extract_only": false
  },
  "caveats": [
    "Full cohort; fold-local median fill, near-constant numeric descriptor filtering, and standardized feature guard +/-50; original missing flags retained; direct fallback for queries with no descriptor. SD requires >=3 conformers. No prediction clipping or sample removal.",
    "G/T use original 17b/c definitions; GT concatenates both Multi blocks.",
    "Fixed per-fold configurations and blend weights reduce model-selection effects; revised chain scaling means comparisons with saved 17b/c include both cache and preprocessing changes. New nested models selected only on inner folds.",
    "Old predictions verified by source hashes, folds, parameters and historical OOF. Identical SMILES may appear in different Item folds.",
    "Isolated oligomer proxy, not real film morphology; missing stereochemistry and source SMILES errors persist. Bootstrap does not include retraining uncertainty."
  ]
}
```

</details>

<a id="stage18"></a>

### 4_latent 18a–18b：Chain 光谱条件恢复与 ORDER 多模态学习

#### 91 | `4_latent_18a_chain_ftir_backmapping` — Chain-to-FTIR 条件恢复（已实测）

- **脚本：** [`4_latent_18a_chain_ftir_backmapping.py`](4_latent_18a_chain_ftir_backmapping.py)
- **结果：** [`4_latent_18a_chain_ftir_backmapping.json`](4_latent_18a_outputs/4_latent_18a_chain_ftir_backmapping.json)
- **实验：** 复用17e 291D、RDKit 10D、冻结Polymer embedding 128D（Bath lexical proxy），对聚合物平均谱进行折内PCA 24D、Ridge translator（α=1/10/100/1000内层选取）与inverse PCA。RP=RDKit+Polymer。比较Chain单独、联合、训练OOF光谱残差恢复、geometry/topology、mask control。完整129与共同125均为同一批拟合模型的不同评价子集。
- **结论：** 加Chain后全谱恢复下降；共同125的ΔR²=-0.06204，CI [-0.10113,-0.03019]；11个预设宽波段的联合增益均为负。残差模型固定α=10，需对照RP fixed而非把差值全归因于Chain。PCA ceiling≈0.838仅是测得测试谱的诊断重建上限，不是预测分数。
- **重点图解：** a覆盖；b/c全体和共同组；d单模态波数恢复；e/f条件恢复及局部增益；g宽窗口CI；h配对整体增益；i逐Item误差。结论须区分总体负增益与局部事后正增益。

| Model | All 129 spectral R² | Matched 125 spectral R² |
| --- | --- | --- |
| RDKit | 0.2780 | 0.3016 |
| Polymer | 0.2698 | 0.2802 |
| Chain | 0.1664 | 0.1754 |
| RP | 0.3200 | 0.3286 |
| RP+Chain | 0.2609 | 0.2666 |
| RP+Residual | -0.3954 | -0.4100 |
| Mask control | 0.2941 | 0.3151 |
| Geometry | 0.0657 | 0.0698 |
| Topology | 0.1659 | 0.1749 |
| Mean | -0.0181 | -0.0181 |
| PCA ceiling | 0.8354 | 0.8380 |
| RP fixed | 0.2574 | 0.2748 |

**预设窗口恢复（共同125，窗口合并R²）：**

| 波数区间 (cm⁻¹) | RDKit | Polymer | Chain | RP | RP+Chain | ΔR² |
| --- | --- | --- | --- | --- | --- | --- |
| 400-600 | 0.1888 | 0.1358 | 0.0437 | 0.1937 | 0.1092 | -0.0845 |
| 600-1000 | 0.1366 | 0.1016 | 0.0369 | 0.1299 | 0.0938 | -0.0361 |
| 1000-1300 | 0.2744 | 0.2634 | 0.1751 | 0.2967 | 0.2521 | -0.0446 |
| 1300-1500 | 0.1512 | 0.1234 | 0.0774 | 0.1703 | 0.1159 | -0.0544 |
| 1500-1800 | 0.4117 | 0.3726 | 0.2522 | 0.4421 | 0.3522 | -0.0899 |
| 1800-2200 | 0.1360 | 0.0686 | 0.0007 | 0.1150 | 0.0411 | -0.0739 |
| 2200-2500 | 0.0176 | 0.0940 | 0.0414 | 0.1116 | 0.0739 | -0.0376 |
| 2500-2800 | 0.1346 | 0.0343 | 0.0234 | 0.1173 | 0.0544 | -0.0629 |
| 2800-3100 | 0.3913 | 0.4842 | 0.2963 | 0.4948 | 0.4363 | -0.0585 |
| 3100-3700 | 0.3108 | 0.1428 | 0.0779 | 0.2650 | 0.1884 | -0.0766 |
| 3700-4001 | -0.0086 | -0.0385 | -0.0886 | -0.0227 | -0.0819 | -0.0592 |

**事后逐波数审计（重新从原JSON计算，714采样点）：**

Chain 单独同时超过RDKit和Polymer的采样点有12个；RP+Chain超过RP的采样点有39个。896.4–998.0 cm⁻¹为最明显的连续候选区域，19/19点增益为正，平均ΔR²=+0.0646，最大单点ΔR²=+0.0895（930.3 cm⁻¹）。

| 局部896–998 cm⁻¹ | 19点平均逐波数R² |
| --- | --- |
| RDKit | 0.0368 |
| Polymer | 0.0139 |
| Chain | 0.0543 |
| RP | 0.0076 |
| RP+Chain | 0.0722 |

上述是逐点R²算术平均，不能与窗口合并R²直接互换；绝对恢复仍弱，局部区间未独立验证显著性。不能称Chain没有任何额外光谱恢复能力，也不能称已证明光谱互补或解释了CO₂增益。

**历史性质候选波段与本次对比：** 13d的1000–1250、3100–3600有正向ΔMSE但CI跨零；14d的3100–3600 ΔR² +0.0869 [0.0152,0.1488]（相对删窗对照），2200–2500 +0.0337、2800–3100 +0.0323（CI跨零），不能当作超过完整FTIR基线的增益。14g的2200–2500统计特征消融受低P样本影响且需警惕背景CO₂。896–998是新的事后候选，不是此前已验证的性质关键波段。

![18a 原始结果图](4_latent_18a_outputs/4_latent_18a_chain_ftir_backmapping.png)

[打开原始 PNG](4_latent_18a_outputs/4_latent_18a_chain_ftir_backmapping.png)

<details>
<summary>原始协议（JSON，展开查看）</summary>

```json
{
  "parameters": {
    "target": "CO2",
    "seeds": [
      40,
      42,
      123,
      2025,
      2026
    ],
    "outer_folds": 5,
    "inner_folds": 3,
    "threads": 4,
    "bootstrap": 2000,
    "ftir_dim": 24,
    "alphas": [
      1,
      10,
      100,
      1000
    ],
    "residual_alpha": 10,
    "preprocess": "raw",
    "encoder_mode": "require",
    "polymer_dim": 24,
    "embedding_prefix": "emb_",
    "batch_size": 64,
    "allow_no_manifest": false,
    "self_test": false,
    "input_dir": null,
    "reference_script": null,
    "reference_14e": null,
    "reference_14f": null,
    "manifest": null,
    "out_dir": null,
    "checkpoint": null,
    "embedding_npz": null,
    "polymer_embeddings": null,
    "reference_16a": null,
    "reference_17e": null
  },
  "caveats": [
    "Polymer-mean spectra and train-polymer PCA (not raw replicate prediction); all and matched metrics share same fitted full-cohort models. Matched cohort is evaluation-only.",
    "PCA ceiling uses measured test spectra for diagnostic reconstruction only, never model training or selection.",
    "Residual model uses fixed alpha for both stages, with training OOF residuals in wavenumber coordinates; compare RP fixed.",
    "Joint versus RP uses independently nested-selected alpha; missing chain items fall back to RP. Mask control separates missingness from numerical descriptors.",
    "Window bootstrap is exploratory, unadjusted for multiple comparisons, does not include retraining uncertainty; duplicate structure IDs may span Item folds.",
    "Recoverability is statistical association, not causal vibrational attribution. No CO2 target prediction or ORDER training in 18a."
  ]
}
```

</details>

#### 92 | `4_latent_18b_ordinal_multimodal_learning` — 模态内ORDER与跨模态Alignment+ORDER（两版均实测）

- **脚本：** [`4_latent_18b_ordinal_multimodal_learning.py`](4_latent_18b_ordinal_multimodal_learning.py)
- **结果：** [`4_latent_18b_ordinal_multimodal_learning.json`](4_latent_18b_outputs/4_latent_18b_ordinal_multimodal_learning.json)
- **论文启发：** *Learning ordinality-aware multimodal representations for composite materials design*, Nature Communications (2026), DOI `10.1038/s41467-026-75615-3`。本项目为四模态小样本适配而非原论文逐项复现。
- **第一版：** 四模态独立projector（MLP hidden32、latent16、100 epochs、lr 0.002、temperature 0.1），Raw、Regression、ORDER、ORDER+Reg（权重0.5）。ORDER按锚点相对log10 CO₂距离排序，而非标量rank或直接差分回归。融合R²分别0.3749/0.4183/0.3972/0.4116；历史集成0.4408/0.4653/0.4577/0.4642。排序精度改善但未超过普通回归。第一版上传的无后缀JSON/PNG已被本地第二版同名输出覆盖的可能性高，应保留备份（本次两版原始JSON均可核对）。
- **第二版（最终有效记录）：** 增加四组Align、Align+ORDER、Align+ORDER+Reg、Align+ORDER+Raw，四模态6对双向跨模态对比损失与4个模态内ORDER损失分别平均，固定α=0.5；正样本进入NT-Xent分母（与论文印刷式有差异），不使用ORDER-dyn。缺失模态不参与相应损失；单模态缺失用训练均值，融合用零值和可用标记；PCA、projector、下游选择均折内。冻结表示下游Ridge/GP/CatBoost，历史OOF只作固定50:50预测集成，不作为训练特征。
- **结论：** Fusion最佳0.4221，Hist+Fusion最高0.470105，比17e +0.01017、比普通回归集成 +0.00476，均无可靠额外提升。ORDER相对弱的Align-only融合对照可有增益（见CI），但未突破强基线。停止继续调ORDER权重/架构。
- **重点图解：** b/c模态与集成预测；d未见样本距离排序；e相对Align-only的增益；f/g/h个体与低P误差；i跨模态top-1（Align比联合ORDER高，说明两目标存在权衡的迹象，不证明因果信息丢失）。Chain原始0.3480，Align+ORDER后明显下降。真实膜低P预测仍困难。

| 训练方式 | RDKit | Polymer | FTIR | Chain | Fusion | Hist+Fusion |
| --- | --- | --- | --- | --- | --- | --- |
| Raw | 0.3979 | 0.3464 | 0.2708 | 0.3480 | 0.3749 | 0.4408 |
| Regression | 0.3729 | 0.1964 | 0.2511 | 0.2613 | 0.4183 | 0.4653 |
| ORDER | 0.3708 | 0.2195 | 0.2020 | 0.2597 | 0.3972 | 0.4577 |
| ORDER+Reg | 0.3760 | 0.2005 | 0.1734 | 0.2505 | 0.4116 | 0.4642 |
| Align | 0.3618 | 0.2855 | 0.2958 | 0.2899 | 0.3519 | 0.4249 |
| Align+ORDER | 0.4050 | 0.3252 | 0.2770 | 0.2254 | 0.4136 | 0.4612 |
| Align+ORDER+Reg | 0.3835 | 0.2843 | 0.2781 | 0.2112 | 0.4221 | 0.4701 |
| Align+ORDER+Raw | 0.3553 | 0.3099 | 0.2830 | 0.2548 | 0.4167 | 0.4609 |

| 配对对照 | ΔR² | 95% CI |
| --- | --- | --- |
| Align+ORDER/Fusion/nested vs Align/Fusion/nested | +0.0617 | [0.0025, 0.1166] |
| Align+ORDER+Reg/Fusion/nested vs Align/Fusion/nested | +0.0702 | [-0.0049, 0.1263] |
| Align+ORDER+Raw/Fusion/nested vs Align/Fusion/nested | +0.0648 | [0.0098, 0.117] |
| Hist+Align+ORDER+Reg/Fusion/nested vs 17e Hist+GT | +0.0102 | [-0.0278, 0.0377] |
| Hist+Align+ORDER+Reg/Fusion/nested vs Historical FTIR ensemble | +0.0666 | [0.0206, 0.1441] |
| Hist+Align+ORDER+Reg/Fusion/nested vs Hist+Regression/Fusion/nested | +0.0048 | [-0.0139, 0.0288] |

**版本管理：** 项目同名脚本与输出路径下应放第二版（`revision=18b-joint-order-alpha-v2`）；本次上传中 `(1)` 为第二版，无后缀为第一版。第一版图与JSON若已另存，可用其备份路径；不假设用户本地备份文件已存在。

![18b 原始结果图](4_latent_18b_outputs/4_latent_18b_ordinal_multimodal_learning.png)

[打开原始 PNG](4_latent_18b_outputs/4_latent_18b_ordinal_multimodal_learning.png)

<details>
<summary>原始协议（JSON，展开查看）</summary>

```json
{
  "parameters": {
    "target": "CO2",
    "seeds": [
      40,
      42,
      123,
      2025,
      2026
    ],
    "outer_folds": 5,
    "inner_folds": 3,
    "threads": 4,
    "bootstrap": 2000,
    "ftir_dim": 24,
    "polymer_dim": 24,
    "latent_dim": 16,
    "hidden_dim": 32,
    "epochs": 100,
    "lr": 0.002,
    "weight_decay": 0.01,
    "temperature": 0.1,
    "order_weight": 0.5,
    "projector": "mlp",
    "alignment_alpha": 0.5,
    "reg_weight": 1.0,
    "models": [
      "Ridge",
      "GP",
      "CatBoost"
    ],
    "ridge_alpha": 10,
    "iterations": 400,
    "depth": 6,
    "learning_rate": 0.05,
    "l2": 5,
    "low_threshold": -2,
    "preprocess": "raw",
    "encoder_mode": "require",
    "embedding_prefix": "emb_",
    "batch_size": 64,
    "allow_no_manifest": false,
    "self_test": false,
    "input_dir": null,
    "reference_script": null,
    "reference_14e": null,
    "reference_14f": null,
    "manifest": null,
    "out_dir": null,
    "checkpoint": null,
    "reference_16a": null,
    "reference_18a": null,
    "reference_17e": null,
    "embedding_npz": null,
    "polymer_embeddings": null
  },
  "caveats": [
    "ORDER uses relative distances of log10 CO2 training labels, not scalar rank or direct pairwise difference regression. Joint modes average six bidirectional pair alignment losses and four within-view ORDER losses; missing pairs masked. Positive-inclusive NT-Xent denominator used (printed Eq.2 omits positive). Fixed alpha, not ORDER-dyn. Raw bypass reuses identical aligned embeddings.",
    "Projector architecture, epochs, alpha and regression weights fixed in advance; head and feature-space selection use inner OOF SSE. Projectors refit on each outer training fold.",
    "Polymer uses full frozen vectors, FTIR uses PCA of polymer means (not 16a spectral-statistics fusion).",
    "Missing entire modalities excluded from corresponding projector/head training; single-view prediction falls back to training mean; fusion uses zeros and availability indicators. Full cohort retained.",
    "Historical OOF predictions only used for fixed 50:50 outer-test blends, never training or tuning. Comparison to 17e is historical; repeated benchmark reuse makes gains exploratory.",
    "Paired bootstrap conditional on fitted models; not retraining uncertainty. Same-structure different Items may span historical splits."
  ]
}
```

</details>




### 4_latent 18c：统一光谱恢复与性质敏感性汇总

#### 93 | `4_latent_18c_ftir_wavenumber_recovery_visualization` — 集成 FTIR 反映射与 CO₂ 敏感窗口（已实测）

- **脚本：** [`4_latent_18c_ftir_wavenumber_recovery_visualization.py`](4_latent_18c_ftir_wavenumber_recovery_visualization.py)
- **结果：** [`4_latent_18c_ftir_wavenumber_recovery_visualization.json`](4_latent_18c_outputs/4_latent_18c_ftir_wavenumber_recovery_visualization.json)
- **实验：** 统一展示 RDKit、冻结 Polymer、Chain 及所有组合的逐波数恢复曲线；训练折内拟合结构 PCA 和 FTIR PCA（24D），Ridge translator 预测光谱得分后 inverse PCA；独立测试固定24D的 complement 与20D complement+4D window。129 Item/854谱、714波数，fresh grouped repeated nested validation。
- **结论：** 全谱 global R²：RDKit 0.278、Polymer 0.258、Chain 0.146、RDKit+Polymer 0.313、RDKit+Chain 0.207、Polymer+Chain 0.236、All 0.250。窗口增强：3100–3600约+0.154、2800–3100约+0.122、1000–1250约+0.059；前者与1000–1250的描述性CI不跨零。不同输入维度和映射条件下增加Chain未改善全谱恢复，不能据此否定性质增益。
- **图/关键 panel：** a–g：七种恢复曲线；h：固定容量局部窗口条件增益；i：全谱、各结构组合、CO₂候选窗口的信息分布。0.3是经验恢复阈值而非物理分界。h同时改变PCA容量分配，不等同原始波数直接消融；19h用不同translator更新i，不直接比较global R²。

![18c 原始结果图](4_latent_18c_outputs/4_latent_18c_ftir_wavenumber_recovery_visualization.png)

**重点图解：** a–g：七种恢复曲线；h：固定容量局部窗口条件增益；i：全谱、各结构组合、CO₂候选窗口的信息分布。0.3是经验恢复阈值而非物理分界。h同时改变PCA容量分配，不等同原始波数直接消融；19h用不同translator更新i，不直接比较global R²。

[打开原始 PNG](4_latent_18c_outputs/4_latent_18c_ftir_wavenumber_recovery_visualization.png)


<a id="stage19"></a>

### 4_latent 19a–19h：性质导向优化、核潜空间解释及可靠性审计

> 共同背景：129 nominal Item、854条匹配谱、目标log₁₀(CO₂ permeability in Barrer)。19a–19f沿用历史5 seeds×5 outer folds（内层3折），19g冻结模型；19h增加新划分及cluster审计。表中小数来自本次会话已报告结果；19a–19e部分数值为PNG近似或历史代表性记录，不标成完整JSON重新计算。新增链接是项目本地路径约定，文件未随Markdown打包，当前未逐一核验本地实际存在或哈希。

#### 94 | `4_latent_19a_property_learnability_audit` — 面向 CO₂ 的特征维度与可学习性审计（已实测）

- **脚本：** [`4_latent_19a_property_learnability_audit.py`](4_latent_19a_property_learnability_audit.py)
- **结果：** [`4_latent_19a_property_learnability_audit.json`](4_latent_19a_outputs/4_latent_19a_property_learnability_audit.json)
- **实验：** 同一129 Item及历史5×5 outer/3 inner划分下，对FTIR、RDKit、Polymer、Chain分别比较PCA、PLS、Elastic Net、随机维度、完整Ridge和mask；Chain按N及特征族进行消融，检查给定FTIR后的增量。
- **结论：** 完整FTIR Ridge 约0.4457；FTIR PCA 24D约0.28、PLS 16D约0.41、Elastic Net 24D约0.39。RDKit、Polymer、Chain的低维监督表示没有稳定超越完整FTIR。初步定位Chain的几何/拓扑及空间接触候选，不能把高选择频率解释为因果贡献。
- **图/关键 panel：** a–d：不同表征及维数；e：嵌套方法比较；f：链长对照；g/h：Chain单独/给定FTIR的条件必要性；i：Elastic Net选择频率。主要决策：保留完整光谱，停止统一24D压缩。

![19a 原始结果图](4_latent_19a_outputs/4_latent_19a_property_learnability_audit.png)

**重点图解：** a–d：不同表征及维数；e：嵌套方法比较；f：链长对照；g/h：Chain单独/给定FTIR的条件必要性；i：Elastic Net选择频率。主要决策：保留完整光谱，停止统一24D压缩。

[打开原始 PNG](4_latent_19a_outputs/4_latent_19a_property_learnability_audit.png)


#### 95 | `4_latent_19b_full_spectrum_conditional_learnability` — 完整光谱条件下的性质学习（已实测）

- **脚本：** [`4_latent_19b_full_spectrum_conditional_learnability.py`](4_latent_19b_full_spectrum_conditional_learnability.py)
- **结果：** [`4_latent_19b_full_spectrum_conditional_learnability.json`](4_latent_19b_outputs/4_latent_19b_full_spectrum_conditional_learnability.json)
- **实验：** 扩大FTIR PCA容量，比较是否预先按波数标准化、PLS、Elastic Net及完整Ridge；比较直接拼接、分块融合、预测集成、残差学习、匹配mask及波段消融。
- **结论：** 未缩放PCA随维数增加逐渐达到完整核基线；全谱Ridge约0.446。Chain残差候选达到约0.5100；N5及完整Chain提供额外候选信号，RDKit/Polymer的数值融合不稳定。局部窗口删除结果提示1120–1200、2200–2280、3200–3400等；增强1120–1200的趋势较好。
- **图/关键 panel：** a/b：压缩容量；c：嵌套FTIR选择；d/e：特征融合和预测残差；f：相对匹配缺失标记；g：Chain条件必要性；h：波段删除及增强；i：嵌套增益CI，多数跨零。0.5100为固定候选探索记录。

![19b 原始结果图](4_latent_19b_outputs/4_latent_19b_full_spectrum_conditional_learnability.png)

**重点图解：** a/b：压缩容量；c：嵌套FTIR选择；d/e：特征融合和预测残差；f：相对匹配缺失标记；g：Chain条件必要性；h：波段删除及增强；i：嵌套增益CI，多数跨零。0.5100为固定候选探索记录。

[打开原始 PNG](4_latent_19b_outputs/4_latent_19b_full_spectrum_conditional_learnability.png)


#### 96 | `4_latent_19c_performance_first_optimization` — 性能优先：波段增强、残差及集成（已实测）

- **脚本：** [`4_latent_19c_performance_first_optimization.py`](4_latent_19c_performance_first_optimization.py)
- **结果：** [`4_latent_19c_performance_first_optimization.json`](4_latent_19c_outputs/4_latent_19c_performance_first_optimization.json)
- **实验：** 在全谱上比较1120–1200和3200–3400的加权方案，固定与内层选择α；针对Chain、N5、N3+N5、Geometry、All比较残差、ensemble及block kernel，并对历史强预测做共识平均。
- **结论：** 19c代表性共识模型R²=0.5467；完整光谱双波段增强和Chain补充的方向优于盲目继续压缩；部分增强残差和分块核表现较好，但相对19b的多数配对CI跨零。
- **图/关键 panel：** a/b：光谱权重及α；c/d：固定/嵌套残差；e/f：集成和block；g：相对匹配FTIR增益；h：共识预测；i：相对19b Chain residual。保留光谱加权、分块核作为下一轮方向。

![19c 原始结果图](4_latent_19c_outputs/4_latent_19c_performance_first_optimization.png)

**重点图解：** a/b：光谱权重及α；c/d：固定/嵌套残差；e/f：集成和block；g：相对匹配FTIR增益；h：共识预测；i：相对19b Chain residual。保留光谱加权、分块核作为下一轮方向。

[打开原始 PNG](4_latent_19c_outputs/4_latent_19c_performance_first_optimization.png)


#### 97 | `4_latent_19d_multiscale_spectral_stacking` — 多尺度光谱、分块核与 stacking（已实测）

- **脚本：** [`4_latent_19d_multiscale_spectral_stacking.py`](4_latent_19d_multiscale_spectral_stacking.py)
- **结果：** [`4_latent_19d_multiscale_spectral_stacking.json`](4_latent_19d_outputs/4_latent_19d_multiscale_spectral_stacking.json)
- **实验：** 比较原谱、双窗、一次/二次导数、峰形统计；固定双窗残差、嵌套残差、block/blend、独立预测器及stacking。
- **结论：** 代表性最佳Block R²=0.5663；N3+N5分块核是重要候选。D1、D2及峰形未优于双窗原谱；复杂stacking未产生可靠额外提升。
- **图/关键 panel：** a/b：多尺度及峰形；c/d：残差；e：block/blend；f：独立模型；g/h：stacking及权重；i：与19c consensus的配对对照，多数增益不确定。

![19d 原始结果图](4_latent_19d_outputs/4_latent_19d_multiscale_spectral_stacking.png)

**重点图解：** a/b：多尺度及峰形；c/d：残差；e：block/blend；f：独立模型；g/h：stacking及权重；i：与19c consensus的配对对照，多数增益不确定。

[打开原始 PNG](4_latent_19d_outputs/4_latent_19d_multiscale_spectral_stacking.png)


#### 98 | `4_latent_19e_focused_multiple_kernel_optimization` — 多核权重与正则化集中优化（已实测）

- **脚本：** [`4_latent_19e_focused_multiple_kernel_optimization.py`](4_latent_19e_focused_multiple_kernel_optimization.py)
- **结果：** [`4_latent_19e_focused_multiple_kernel_optimization.json`](4_latent_19e_outputs/4_latent_19e_focused_multiple_kernel_optimization.json)
- **实验：** 分别构建FTIR与Chain核，中心化并匹配trace；扫描低Chain权重、FTIR波段权重、N3/N5独立权重、Geometry/Topology及raw-spectrum group RBF，比较内层模型选择和共识预测。
- **结论：** 历史固定Linear R²=0.6078，Mixed R²=0.6043。Panel c固定扫描中8×4波段权重、w=0.1达到约0.584；核权重与α联合搜索继续提高表现。Raw-spectrum RBF增加权重后性能下降，保留FTIR线性方向；N3+N5及较低Chain权重是候选。
- **图/关键 panel：** a：低Chain权重；b/c：波段与Chain权重扫描；d/e：链长和特征族；f：原谱RBF；g/h：嵌套家族及共识；i：相对19d block。不同固定参数与嵌套选择口径不能混淆。

![19e 原始结果图](4_latent_19e_outputs/4_latent_19e_focused_multiple_kernel_optimization.png)

**重点图解：** a：低Chain权重；b/c：波段与Chain权重扫描；d/e：链长和特征族；f：原谱RBF；g/h：嵌套家族及共识；i：相对19d block。不同固定参数与嵌套选择口径不能混淆。

[打开原始 PNG](4_latent_19e_outputs/4_latent_19e_focused_multiple_kernel_optimization.png)


#### 99 | `4_latent_19f_focused_kernel_refinement` — 最强加性核：FTIR Linear + Chain RBF（已实测）

- **脚本：** [`4_latent_19f_focused_kernel_refinement.py`](4_latent_19f_focused_kernel_refinement.py)
- **结果：** [`4_latent_19f_focused_kernel_refinement.json`](4_latent_19f_outputs/4_latent_19f_focused_kernel_refinement.json)
- **实验：** 冻结数据与历史划分，细化α、Chain RBF比例/距离尺度、独立FTIR/Chain核类型、波段权重、嵌套家族与集成。完整光谱714D、N3+N5数值194D，保留历史缺失标记核；每折仅用训练数据拟合预处理、RBF尺度、核中心化及trace。
- **结论：** 最高固定Model A R²=0.644848（w=.05, α=10, γ multiplier=1）；Model B 0.643779（w=.1, α=30, multiplier=1）。两者FTIR波段权重8×4。Panel d匹配α=30,w=.05：FTIR Linear × Chain Linear/Mixed/RBF分别约0.608/0.627/0.640；FTIR Mixed或RBF明显下降。最佳嵌套家族约0.6056（ChainMix）；固定最高值来自多候选事后选择（历史记录261个方案），不是独立外推估计。
- **图/关键 panel：** a–c：α、RBF及联合扫描；d：独立核类型矩阵；e：光谱权重；f：嵌套家族（Independent 0.5051）；g：共识；h：相对mask的数值增益；i：相对19e Mixed。Nested Joint数值增益+0.0884，描述性95% CI [0.0344,0.1721]。A/B作为冻结候选进入19g。

![19f 原始结果图](4_latent_19f_outputs/4_latent_19f_focused_kernel_refinement.png)

**重点图解：** a–c：α、RBF及联合扫描；d：独立核类型矩阵；e：光谱权重；f：嵌套家族（Independent 0.5051）；g：共识；h：相对mask的数值增益；i：相对19e Mixed。Nested Joint数值增益+0.0884，描述性95% CI [0.0344,0.1721]。A/B作为冻结候选进入19g。

[打开原始 PNG](4_latent_19f_outputs/4_latent_19f_focused_kernel_refinement.png)


#### 100 | `4_latent_19g_kernel_latent_space_interpretation` — 冻结核模型的 latent space 解释（已实测）

- **脚本：** [`4_latent_19g_kernel_latent_space_interpretation.py`](4_latent_19g_kernel_latent_space_interpretation.py)
- **结果：** [`4_latent_19g_kernel_latent_space_interpretation.json`](4_latent_19g_outputs/4_latent_19g_kernel_latent_space_interpretation.json)
- **实验：** 复现A/B；匹配FTIR-only、mask、numeric-only及Linear Chain；逐波数有效回归系数、条件波段删除、外层测试Chain解析梯度、特征族与逐特征消融、核特征分解与维度截断、多输出光谱恢复、逐Item模态贡献。固定消融的α、γ及原核尺度，避免重调参。
- **结论：** A/B精确复现（历史报告最大预测差异0）。A：FTIR-only 0.5081，+mask 0.5188，+Linear Chain 0.6018，+RBF数值 0.6256，Full 0.6448；删除N5数值后0.6529（仍保留历史mask、γ及原尺度）；B删除N5后0.6457。Chain数值增益不是仅由mask造成。最关键波段1120–1200；关键结构族Contacts、N3、Topology。详见下方4.12的表格。
- **图/关键 panel：** a：冻结模型与控制；b：波数系数（1161–1179附近正系数突出）；c：波段条件必要性；d：Chain测试梯度（N3主链torsion sin居首）；e：Chain条件必要性；f/g：核方差、目标投影及预测维度；h：Chain Linear/RBF/mask光谱恢复与FTIR自重建对照；i：逐Item模态贡献。不能将梯度、恢复或相关性解释为物理因果。

![19g 原始结果图](4_latent_19g_outputs/4_latent_19g_kernel_latent_space_interpretation.png)

**重点图解：** a：冻结模型与控制；b：波数系数（1161–1179附近正系数突出）；c：波段条件必要性；d：Chain测试梯度（N3主链torsion sin居首）；e：Chain条件必要性；f/g：核方差、目标投影及预测维度；h：Chain Linear/RBF/mask光谱恢复与FTIR自重建对照；i：逐Item模态贡献。不能将梯度、恢复或相关性解释为物理因果。

[打开原始 PNG](4_latent_19g_outputs/4_latent_19g_kernel_latent_space_interpretation.png)


#### 101 | `4_latent_19h_overfitting_audit_and_ftir_landscape` — 过拟合风险与更新的 FTIR 信息分布（已实测）

- **脚本：** [`4_latent_19h_overfitting_audit_and_ftir_landscape.py`](4_latent_19h_overfitting_audit_and_ftir_landscape.py)
- **结果：** [`4_latent_19h_overfitting_audit_and_ftir_landscape.json`](4_latent_19h_outputs/4_latent_19h_overfitting_audit_and_ftir_landscape.json)
- **实验：** 冻结A/B/A N5-drop及匹配FTIR基线；历史5 seeds、新5 seeds 19081–19085、结构簇留出、训练/测试误差、有效自由度、25/50/75/100%学习曲线（每比例3次子抽样）、200次标签置换、Item193删除后重训、跨seed波动；用统一划分重新恢复RDKit/Polymer/Chain RBF的714D FTIR，绘制五行信息分布图。
- **结论：** 最高历史0.6529，新划分最高0.6293；结构簇最高Model B 0.4832。B的历史/新划分/cluster分别0.6438/0.6276/0.4832，匹配FTIR-only 0.5321/0.5231/0.3396。训练R²接近1，高有效自由度、显著train/test gap和未平台化学习曲线提示过拟合及小样本风险；置换结果支持非随机统计关系但不能排除选择偏差。Chain RBF在1120–1200恢复8/14点，优于RDKit 3/14及Polymer 6/14；全谱覆盖RDKit更高。
- **图/关键 panel：** a：历史、新划分、结构簇；b：train/test RMSE；c：有效自由度；d：学习曲线；e：标签置换；f：预测波动vs误差；g：仅Full FTIR、RDKit、Pre-trained Polymer、Chain RBF、CO₂敏感区域。推荐B作为主解释候选，不继续只追最高分。无独立外部验证或校准UQ。

![19h 原始结果图](4_latent_19h_outputs/4_latent_19h_overfitting_audit_and_ftir_landscape.png)

**重点图解：** a：历史、新划分、结构簇；b：train/test RMSE；c：有效自由度；d：学习曲线；e：标签置换；f：预测波动vs误差；g：仅Full FTIR、RDKit、Pre-trained Polymer、Chain RBF、CO₂敏感区域。推荐B作为主解释候选，不继续只追最高分。无独立外部验证或校准UQ。

[打开原始 PNG](4_latent_19h_outputs/4_latent_19h_overfitting_audit_and_ftir_landscape.png)


<a id="stage19i"></a>
### 4_latent 19i：Recoverable / Residual Chain 与性质替代错位

#### 102 | `4_latent_19i_chain_recoverable_residual_audit` — Chain 可恢复/残差核及波段条件替代审计（已实测）

- **脚本：** [`4_latent_19i_chain_recoverable_residual_audit.py`](4_latent_19i_chain_recoverable_residual_audit.py)（项目原名）
- **结果：** [`4_latent_19i_chain_recoverable_residual_audit.json`](4_latent_19i_outputs/4_latent_19i_chain_recoverable_residual_audit.json)

- **实验：** 冻结19h Model B，使用相同 historical/fresh/cluster 划分。将数值 Chain 的训练核坐标作为目标，由 FTIR 线性/RBF translator 恢复，残差为真实坐标减恢复坐标；内层 cross-fit，保留缺失 mask，比较 recoverable、residual、recombined、separate 和 trace-matched RBF 容量控制；移除三个指定波段后重拟合 translator。核参数 alpha=30、Chain weight=0.1、gamma multiplier=1、translator alpha=0.1。FTIR 加权 1120–1200 为8、3200–3400 为4（不是1740–1800）。

| 条件 | historical R² | fresh R² | cluster R² |
|---|---:|---:|---:|
| FTIR | .5321 | .5231 | .3396 |
| FTIR+mask | .5415 | .5261 | .3398 |
| Full | .6438 | .6276 | .4832 |
| RBF recoverable | .5319 | .5127 | .3135 |
| RBF residual | .6150 | .5923 | .3843 |
| RBF separate | .6203 | .5961 | .3960 |

| 波段 cm⁻¹ | 19h 光谱恢复 R²（历史图） | 19i historical 条件增益变化 ΔR² [95% CI] | fresh ΔR² [95% CI] |
|---|---:|---|---|
| 1120–1200 | .296 | +.0753 [.0055,.1538] | +.0353 [-.0343,.0891] |
| 1740–1800 | -.036 | +.0687 [.0211,.1462] | +.0612 [.0231,.1191] |
| 3200–3400 | .272 | -.0115 [-.0356,.0128] | -.0127 [-.0424,.0109] |

- **结论：** residual 比 recoverable 更有预测价值，完整重组恢复 Full；二者非独立、separate 核缺交叉项。1740–1800 光谱恢复失败但条件性质贡献增加，且 fresh 仍为正，是最稳健的错位案例。1120–1200 historical 有正向替代，但 fresh CI 跨零；3200–3400 未见替代。这里的“替代性”是删谱前后 Chain 条件预测增益差，不是证明恢复了被删的化学信息。`tmp_visual.png` 的正值为 historical 19i 数值，不应误标为 fresh。未多重校正，nominal Item 仍可能共享 canonical 结构。
- **重点图解：** recoverable/residual 预测、组分审计（N3、Contacts、Topology）、删波段条件增益。另见 [错位汇总图](tmp_visual.png)（历史会话图；如项目实际名为 tmp_vis，按实际路径调整）。

![19i 原始结果图](4_latent_19i_outputs/4_latent_19i_chain_recoverable_residual_audit.png)

[打开原始 PNG](4_latent_19i_outputs/4_latent_19i_chain_recoverable_residual_audit.png)

<a id="stage20"></a>
### 4_latent 20：精细光谱描述符、差分学习及性质融合（已核实分支）

#### 103 | `4_latent_20a_raw_ftir_feature_extraction_audit` — 原始非均匀 FTIR 网格精细特征审计（已实测）

- **脚本：** [`4_latent_20a_raw_ftir_feature_extraction_audit.py`](4_latent_20a_raw_ftir_feature_extraction_audit.py)（项目原名）
- **结果：** [`4_latent_20a_raw_ftir_feature_extraction_audit.json`](4_latent_20a_outputs/4_latent_20a_raw_ftir_feature_extraction_audit.json)

- **实验：** 直接读取 `2_spec_stage1_reproduction/sources/ftir_prior/data/` 的编号 CSV，以 Graph ID → Item ID 映射对齐。860 源谱，主 cohort 854/129。六窗口：860–920、1120–1200、1740–1800、2200–2280、2800–3000、3200–3400 cm⁻¹。比较 Local 端点基线与 ALS，strict/moderate/relaxed 峰判据；在原始网格积分并检查缺失、点数、峰边界、突出度和半高宽。15个特征为 area、signed_area、centroid、rms_width、skewness、quantile_width_10_90、effective_width、spectral_entropy、peak_count、peak_position、peak_height、prominence、fwhm_isolated、fwhm_apparent、asymmetry。
- **结论：** 波段积分和统计矩覆盖高，单峰参数明显缺失。ALS strict 的1120–1200 area 100%、centroid 99.88%、峰位/峰高约70.49%、isolated FWHM 48.13%；1740–1800 相应为99.65%、98.01%、27.28%、17.10%。宽度/峰位仅对可辨认的峰有效，放宽门槛可能纳入边界或重叠峰。此阶段未进行性质拟合。
- **重点图解：** 原始采样网格、不同判据的覆盖率及失败原因、基线敏感性和新增候选峰质量。原始 CSV 不等于统一网格后谱，不应混用其绝对面积。

![20a 原始结果图](4_latent_20a_outputs/4_latent_20a_raw_ftir_feature_extraction_audit.png)

[打开原始 PNG](4_latent_20a_outputs/4_latent_20a_raw_ftir_feature_extraction_audit.png)

#### 104 | `4_latent_20a2_spectral_preprocessing_and_peak_reliability_audit` — 处理后光谱、基线与峰极性可靠性审计（已实测）

- **脚本：** [`4_latent_20a2_spectral_preprocessing_and_peak_reliability_audit.py`](4_latent_20a2_spectral_preprocessing_and_peak_reliability_audit.py)（项目原名）
- **结果：** [`4_latent_20a2_spectral_preprocessing_and_peak_reliability_audit.json`](4_latent_20a2_outputs/4_latent_20a2_spectral_preprocessing_and_peak_reliability_audit.json)

- **实验：** 以历史处理后的光谱网格为对象，比较 local_up/down、ALS λ=10⁴/10⁵ 的正向及反向六个条件，计算11类特征及谱级/Item级覆盖、谱间差异、均值谱与单谱聚合差异。Local baseline 为端点连线；ALS 为非对称加权平滑背景，λ 越大越平滑。不能把任一种自动视为真实基线。
- **结果：** 原 JSON `decision.status=UNRESOLVED`，historical local_up 并未被确认是吸光度物理真值。ALS 10⁴ positive-up 下，三重点窗口均可保留 Area、Signed area、Peak count 的854条谱；Centroid、RMS width、Skewness 在1740–1800存在缺失。历史记录的有效谱数分别836、836、830；六特征在 Item mean 层面均可覆盖129个 Item，但并不意味着每条光谱都有效。峰位、峰高和FWHM覆盖不足。
- **结论：** 仅在正向吸光度假设成立时使用固定 positive-up 方案，并审计不同基线的敏感性。20a2 是历史处理后网格实验，21a已改为独立重算原始CSV；不再依赖20a2输出。

![20a2 原始结果图](4_latent_20a2_outputs/4_latent_20a2_spectral_preprocessing_and_peak_reliability_audit.png)

[打开原始 PNG](4_latent_20a2_outputs/4_latent_20a2_spectral_preprocessing_and_peak_reliability_audit.png)

#### 105 | `4_latent_20b_raw_spectral_feature_backmapping` — 精细光谱统计量反映射（已实测）

- **脚本：** [`4_latent_20b_raw_spectral_feature_backmapping.py`](4_latent_20b_raw_spectral_feature_backmapping.py)（项目原名）
- **结果：** [`4_latent_20b_raw_spectral_feature_backmapping.json`](4_latent_20b_outputs/4_latent_20b_raw_spectral_feature_backmapping.json)

- **实验：** 六窗口×15种原始网格描述符，主条件 local_strict；对比 RDKit、Polymer、Chain Linear/RBF、N3/N5/Geometry/Contacts/Topology 及 mask/fold mean；控制显式化学与 Morgan（仅历史对照，不作为21系列第四表示）。Historical/fresh/cluster 沿用19h，敏感性比较使用共同有效子集。无 CO₂ 回归。
- **结果：** fresh 的1120–1200 Area（n=129）RDKit RBF .287、Polymer RBF .327、Chain RBF .237、Contacts RBF .309；Chain alpha=1 时 .278。同 cohort 的历史逐波数均值恢复 .276。部分峰形有可学习性，但跨描述符的可用样本和基线差别很大。
- **结论：** 不应将某些特征的正 R² 视为化学峰归属或性质相关机制；未建立可重复的 Chain 特有振动模式解释。
- **重点图解：** 精细描述符覆盖与恢复热图、匹配原网格与历史谱恢复、化学控制与敏感性。

![20b 原始结果图](4_latent_20b_outputs/4_latent_20b_raw_spectral_feature_backmapping.png)

[打开原始 PNG](4_latent_20b_outputs/4_latent_20b_raw_spectral_feature_backmapping.png)

#### 106 | `4_latent_20c_pairwise_structural_spectral_similarity` — 结构相似与精细光谱差分学习（已实测）

- **脚本：** [`4_latent_20c_pairwise_structural_spectral_similarity.py`](4_latent_20c_pairwise_structural_spectral_similarity.py)（项目原名）
- **结果：** [`4_latent_20c_pairwise_structural_spectral_similarity.json`](4_latent_20c_outputs/4_latent_20c_pairwise_structural_spectral_similarity.json)

- **实验：** 计算结构距离与光谱描述符差异 RSA；控制化学距离、近邻与随机参照；直接 Δ regression 与分别预测绝对量再相减（Absolute）比较。两端均在训练折才生成训练对、两端均在测试折才生成测试对；odd-RFF 保证反向差分对称。90个描述符任务，不拟合 CO₂。
- **代表结果：** fresh 1120–1200 Area，zero-centered R²：Absolute Linear .160、Absolute RBF .236、Delta Linear .160、Delta odd-RFF .134、RDKit odd-RFF .192、Polymer odd-RFF .214。直接 Chain Δ-RFF 相对 Absolute RBF 的差为-.102，名义CI [-.197,-.019]；与零基线差的 CI 跨零。全局 Chain distance 与 Area 差异的 Spearman ρ=-.061；最近邻有一定检索效果，但 RDKit 对照更强（1-NN 差异相对随机降低37.9%，Chain 27.8%）。8000测试配对出现次数、5443独特配对并非独立样本数。
- **结论：** 全局配对差分/距离关系不能充分解释精细光谱；不同化学编辑混在一起是重要设计限制。没有证据继续扩大无约束 pairwise 学习。

![20c 原始结果图](4_latent_20c_outputs/4_latent_20c_pairwise_structural_spectral_similarity.png)

[打开原始 PNG](4_latent_20c_outputs/4_latent_20c_pairwise_structural_spectral_similarity.png)

#### 107 | `4_latent_20d_fine_grained_ftir_kernel_fusion` — 在冻结 Model B 上融合精细 FTIR（已实测）

- **脚本：** [`4_latent_20d_fine_grained_ftir_kernel_fusion.py`](4_latent_20d_fine_grained_ftir_kernel_fusion.py)（项目原名）
- **结果：** [`4_latent_20d_fine_grained_ftir_kernel_fusion.json`](4_latent_20d_outputs/4_latent_20d_fine_grained_ftir_kernel_fusion.json)

- **实验：** 保持 B（FTIR window weights 8/4，Chain RBF weight .1，alpha=30），增加原始谱描述符块、线性/RBF 核、加性/交互模式；5个正权重，使用内层选择，并设 mask、capacity、count 对照。外层历史/fresh/cluster 不变。

| 模型 | historical R² | fresh R² | cluster R² |
|---|---:|---:|---:|
| Full B | .6438 | .6276 | .4832 |
| Nested feature fusion | .5900 | .5668 | .4621 |
| Nested mask | .6352 | .6153 | .4839 |
| Nested capacity | .6108 | .6015 | .4786 |
| Nested count | .6409 | .6216 | .4771 |

- **结论：** 没有稳定额外预测价值。某些固定组合外层略高，但属于大量比较，不能以事后最高分代替 nested 结果；不继续盲目堆叠精细谱特征。

![20d 原始结果图](4_latent_20d_outputs/4_latent_20d_fine_grained_ftir_kernel_fusion.png)

[打开原始 PNG](4_latent_20d_outputs/4_latent_20d_fine_grained_ftir_kernel_fusion.png)

#### 108 | `4_latent_20d_functional_group_conformational_attribution` — 官能团控制后的构象归因（同号独立分支）（已实测）

- **脚本：** [`4_latent_20d_functional_group_conformational_attribution.py`](4_latent_20d_functional_group_conformational_attribution.py)（项目原名）
- **结果：** [`4_latent_20d_functional_group_conformational_attribution.json`](4_latent_20d_outputs/4_latent_20d_functional_group_conformational_attribution.json)

- **实验：** 原 JSON 实际名为 `4_latent_20d_functional_group_conformational_attribution.json`，与前一条 kernel fusion 不同。历史20c/20a2派生任务，控制官能团计数、比例、RDKit、Morgan Tanimoto 及 mask，检查 Chain 数值增益、N3/N5/Geometry/Contacts/Topology、同 family/计数配对。无性质拟合。
- **代表结果：** fresh ALS 10⁴ 的1120–1200 FWHM 有76个有效 Item，强2D+mask R² .270，加 Chain .351，Δ=.081 [ .020,.169 ]；容量对照 .276；N3 条件增益 .110 [.037,.209]。这是由先前结果筛选的任务，存在选择偏差，不可解释为构象因果或普适额外能力。
- **归档边界：** 本分支有原 JSON，尚未核验对应 PNG/脚本或其是否曾在本地被改名为20e。20e 独立编号未找到原始记录；保留为未核实，不将此分支擅自重命名。

![20d 原始结果图](4_latent_20d_outputs/4_latent_20d_functional_group_conformational_attribution.png)

[打开原始 PNG](4_latent_20d_outputs/4_latent_20d_functional_group_conformational_attribution.png)

**20e 归档状态：** 历史会话提及20a–e，但本次未找到以20e明确命名的真实JSON/PNG。已分别记录同号20d fusion与functional_group_conformational_attribution。不能确认20e是否为后者的重编号，不虚构结果或文件名。另有历史 `4_latent_20c_chain_to_peak_descriptor_backmapping.py` 脚本，未找到同名实测JSON，不能将其与20c_pairwise结果混为一谈。

<a id="stage21"></a>
### 4_latent 21a–21c2：从 Cal_F 转向受控化学环境与差谱

#### 109 | `4_latent_21a_calculated_ftir_descriptor_learnability` — Cal_F 可学习性及性质贡献（已实测）

- **脚本：** [`4_latent_21a_calculated_ftir_descriptor_learnability.py`](4_latent_21a_calculated_ftir_descriptor_learnability.py)（项目原名）
- **结果：** [`4_latent_21a_calculated_ftir_descriptor_learnability.json`](4_latent_21a_outputs/4_latent_21a_calculated_ftir_descriptor_learnability.json)

- **实验：** 三窗口×6个描述符（Area、Signed area、Centroid、RMS width、Skewness、Peak count）形成18维 Cal_F，使用原始 CSV、ALS λ=10⁴、p=.01。排除任一关联光谱有缺失的整个 Item，不填补 Cal_F；初始3倍采样间隔限制导致17/129 Item、31/854谱而中止，v2.1 移除额外硬限制并记录间隔。836条个别完整谱，118 Item/744谱满足谱级全完整，结构表示等进一步筛选后114 Item/703谱、108 canonical groups。Canonical-group 5-fold，seeds 40/42/123/2025/2026，inner=3、bootstrap=2000。沿用 Model B，RDKit/Polymer/Chain，不引入第四 Morgan latent space。

| 波段 | Chain RBF恢复（Area / Centroid / RMS width / Skewness / Peak count） | 主要观察 |
|---|---|---|
| 1120–1200 | .34/.12/-.06/-.04/-.05 | 主要是积分面积 |
| 1740–1800 | .09/.33/.38/.23/.25 | 部分统计形态量可恢复 |
| 3200–3400 | -.02/-.19/-.22/-.20/-.38 | 六种统计量无稳定恢复 |

- **Panel a/b：** RBF/linear 恢复，1740–1800 Chain 的四种形态量线性R²为负；不能据此证明本征非线性编码（小样本高维、正则化敏感）。Area与Signed area高度冗余（历史核对 r>0.9999）。
- **Panel c/d：** 单描述符 CO₂ R² 最大的1740–1800 Skewness .100、Centroid .064；所有独立正向删除贡献名义CI跨零。删除1120–1200 RMS width反而提升，说明有干扰特征。
- **Panel e/f：** Cal_F all .0805、Recovered/RDKit .1865、Polymer .0941、Chain -.1565；Model B .5544，+全部 Cal_F .5248，+1120–1200 .5723、+1740–1800 .5297、+3200–3400 .5579；所有融合增益CI跨零。Recovered-only 使用内层 cross-fit，不是额外实验信息。不能与19h的129 Item分数直接比较。
- **结论：** 不能从零散R²中筛选特征再附会化学意义。停止以Cal_F堆叠提升R²。最终优化版PNG仅重排刻度（`--plot-only`），不更改实验。

![21a 原始结果图](4_latent_21a_outputs/4_latent_21a_calculated_ftir_descriptor_learnability.png)

[打开原始 PNG](4_latent_21a_outputs/4_latent_21a_calculated_ftir_descriptor_learnability.png)

#### 110 | `4_latent_21b_intensity_shape_substitution_audit` — 整体吸收强度与相对形态分解（已实测）

- **脚本：** [`4_latent_21b_intensity_shape_substitution_audit.py`](4_latent_21b_intensity_shape_substitution_audit.py)（项目原名）
- **结果：** [`4_latent_21b_intensity_shape_substitution_audit.json`](4_latent_21b_outputs/4_latent_21b_intensity_shape_substitution_audit.json)

- **实验：** 三窗口 ALS positive profile，以 I=∫A(ν)dν、S=A/I 分解；恢复 log-area 和完整 unit-area shape；历史FTIR删窗、raw full replacement、固定训练均值形态仅保留Intensity、固定训练均值强度仅保留Shape。114 Item/703谱、108 canonical groups，与21a类似的group CV。三表示的非线性恢复：

| 波段 | RDKit I/S | Polymer I/S | Chain I/S |
|---|---:|---:|---:|
| 1120–1200 | .61/.10 | .52/.05 | .35/.00 |
| 1740–1800 | .39/.20 | .42/.29 | .19/.14 |
| 3200–3400 | .54/-.05 | .14/-.12 | .04/-.22 |

- **Panel c：** 同 cohort 和 folds 重检19h–19i，三个波段 spectral R²约 .272/-.071/-.039；Chain conditional gain change +.077/+.091/-.036。前两个错位定性复现，第三个波段恢复不复现。
- **Panel d：** 1740–1800 删窗后 Chain 增益 .181，raw full .094，Intensity only .101，Shape only .186；shape/intensity 条件增益差 .0853 [.0302,.1711]。提示该任务的条件替代更依赖强度缺失，不支持原先“Shape是替代来源”的猜想。
- **Panel e：** 实测1120–1200 Shape gain +.113，1740–1800 Intensity gain +.064；Chain 恢复的相应谱信息未能重现其预测贡献（约-.010、-.003）。
- **Panel f：** 精确FG count匹配后，结构距离与形态距离的ρ普遍很弱（Chain .16/.05/.18）；不证明构象独立信息。
- **结论：** 整体量级较形态更易恢复（当前定义和预测器下），性质功能重叠≠光谱信息恢复。raw 替换和历史谱不同预处理，trace matching 不能消除核几何差异；所有 CI 名义且未多重校正。

![21b 原始结果图](4_latent_21b_outputs/4_latent_21b_intensity_shape_substitution_audit.png)

[打开原始 PNG](4_latent_21b_outputs/4_latent_21b_intensity_shape_substitution_audit.png)

#### 111 | `4_latent_21b1_controlled_chemical_pair_audit` — 受控化学结构配对审计（已实测）

- **脚本：** [`4_latent_21b1_controlled_chemical_pair_audit.py`](4_latent_21b1_controlled_chemical_pair_audit.py)（项目原名）
- **结果：** [`4_latent_21b1_controlled_chemical_pair_audit.json`](4_latent_21b1_outputs/4_latent_21b1_controlled_chemical_pair_audit.json)

- **实验：** 重新回到129 Item/854谱，不以CO₂、FTIR响应选择；attachment-aware graph edit、最小公共骨架比例 .6、局部片段最多6重原子、主链CH₂变化最多8；14类SMARTS计数作为辅助，不将count相同等同结构相近。
- **Panel a：** 125个有效SMILES、117个canonical结构，93个可严格配对结构（100 Item/683谱）。
- **Panel b/c：** 195严格配对、1144宽松图编辑、416仅FG count；严格配对包括172局部取代、21主链CH₂ homolog、2芳环连接位置变化；119 same FG、76 changed FG；32候选骨架系列（重叠）。
- **Panel d：** 全部严格配对最大不重叠43；same FG 39、changed FG 17；两侧各≥2条谱的140组中最大32；同FG且两侧≥2条谱历史交叉筛选76组、最大28（此处为历史口径，21c1进一步要求同一Item组内支持）。
- **结论：** 有受控结构研究基础，但图规则严格≠实验控制；canonical 去重、非重叠最大匹配不是统计独立。此阶段将FTIR定位为实验化学参照，而非性质增益输入。

![21b1 原始结果图](4_latent_21b1_outputs/4_latent_21b1_controlled_chemical_pair_audit.png)

[打开原始 PNG](4_latent_21b1_outputs/4_latent_21b1_controlled_chemical_pair_audit.png)

#### 112 | `4_latent_21b2_chemical_response_consistency_audit` — 预设化学编辑系列的结构与谱响应对照（已实测）

- **脚本：** [`4_latent_21b2_chemical_response_consistency_audit.py`](4_latent_21b2_chemical_response_consistency_audit.py)（项目原名）
- **结果：** [`4_latent_21b2_chemical_response_consistency_audit.json`](4_latent_21b2_outputs/4_latent_21b2_chemical_response_consistency_audit.json)

- **实验：** 13组预设对照，16独立结构、17 Item、183关联谱。A甲基丙烯酸酯侧链长度149→140→155→136→154；B丁基支化136/145/156；C聚酰胺链长46→45→54→53；D主链甲基取代118→119、159→160、27→149。三波段按波段清理，比较全局 latent 距离百分位和实测组内/组间差异，不训练模型。Q=median between / max(within A,within B)，图用log₂Q；多谱不一定同条件重复实验。
- **Panel a：** 大部分局部编辑全局距离小，不等于不能区分结构。丁基支化 Chain 未见明显额外优势。聚醚甲基取代相对百分位 RDKit .18%、Polymer29.17%、Chain45.51%，单案例不作普遍性解释。
- **Panel b–e：** 1120–1200 丁基异构体 n→iso Shape Q1.08、n→tert4.02、iso→tert4.54；Intensity Q .69/.56/.93；叔丁基相对形态明显变化，约1130–1140增强、1175–1190减弱，面积变化不明显。A/C无稳定连续趋势。
- **Panel f：** 三体系甲基取代的RDKit向量cosine .70/.85/.97，Polymer .35/.40/.32，Chain有缺失，FTIR响应无普遍一致方向。
- **结论：** 优先验证局部连接环境导致的谱形变化，而不是全局相似性或性质R²。

![21b2 原始结果图](4_latent_21b2_outputs/4_latent_21b2_chemical_response_consistency_audit.png)

[打开原始 PNG](4_latent_21b2_outputs/4_latent_21b2_chemical_response_consistency_audit.png)

#### 113 | `4_latent_21b3_branching_spectral_validation` — 侧链支化光谱形态稳健性（已实测）

- **脚本：** [`4_latent_21b3_branching_spectral_validation.py`](4_latent_21b3_branching_spectral_validation.py)（项目原名）
- **结果：** [`4_latent_21b3_branching_spectral_validation.json`](4_latent_21b3_outputs/4_latent_21b3_branching_spectral_validation.json)

- **实验：** 聚焦1120–1200；丁基MA 136/145/156（5/16/9谱），丙基MA155/147（2/4），丁基丙烯酸酯18/25（1/2），癸基MA138/146（1/2）；9结构42谱。三种baseline采用相同Graph IDs；ALS 10⁴/10⁵、Local endpoints；leave-one-graph-out（描述性范围，不是CI）；局部距离以same-FG严格配对为参照。

| 编辑 | ALS10⁴ Q | ALS10⁵ Q | Local Q | RDKit/Polymer/Chain距离百分位 |
|---|---:|---:|---:|---|
| n-butyl→iso | 1.08 | 1.08 | .95 | 10.50/58.40/4.66 |
| n-butyl→tert | 4.02 | 4.11 | 3.30 | 64.29/79.41/27.54 |
| iso→tert | 4.54 | 4.49 | 3.47 | 43.28/18.91/36.86 |
| n-propyl→iso | 1.43 | 1.40 | 2.24 | 10.50/55.88/1.27 |

- **Panel a/b：** 原始谱及unit-area shape均见叔丁基不同；平均shape最大值1150/1150/1135 cm⁻¹（5 cm⁻¹网格，不是高精度峰位）；重心1158.1/1160.8/1146.5。
- **Panel c/d：** 涉及叔丁基的差异在三baseline及有效留一后均明显大于1；n→iso约为1。丙基只有有限组内支持；后两系列不能计算完整Q。
- **Panel e/f：** 不同系列差谱方向不一致；Chain无清晰额外优势。两条叔丁基对照共享结构，不能算独立验证。
- **化学假设：** n/iso-butyl 均为酯氧直接连接CH₂，而 tert-butyl 为O–C(CH₃)₃；支化的位置（官能团附近局部连接环境）可能比笼统的支化程度更有解释力。未进行振动模式归属，不能排除样品条件。

![21b3 原始结果图](4_latent_21b3_outputs/4_latent_21b3_branching_spectral_validation.png)

[打开原始 PNG](4_latent_21b3_outputs/4_latent_21b3_branching_spectral_validation.png)

#### 114 | `4_latent_21c1_chemical_edit_localization_audit` — 官能团参照的实际编辑原子定位（已实测）

- **脚本：** [`4_latent_21c1_chemical_edit_localization_audit.py`](4_latent_21c1_chemical_edit_localization_audit.py)（项目原名）
- **结果：** [`4_latent_21c1_chemical_edit_localization_audit.json`](4_latent_21c1_outputs/4_latent_21c1_chemical_edit_localization_audit.json)

- **实验：** attachment-aware MCS、显式编辑原子与保守官能团实例的最短键距离；不以切割位置替代编辑位置。处理等价映射、repeat boundary和歧义；对各motif分别记录距离而非仅最近motif。L0=编辑与保守motif重合；L1=1键；L2=2键；L3+=≥3键；FG count changed另列（不要把L0一概视为官能团计数变化）。MCS timeout5秒、max matches256、max mappings20000。

| 类别 | 配对数 | 最大不重叠 | 双侧同Item组内谱支持的最大不重叠 |
|---|---:|---:|---:|
| L0 | 10 | 5 | 4 |
| L1 | 48 | 23 | 16 |
| L2 | 17 | 7 | 3 |
| L3+ | 21 | 7 | 3 |
| Ambiguous | 18 | 7 | 6 |
| No reference | 3 | 2 | 2 |
| Unresolved | 2 | 2 | 0 |
| FG changed | 76 | 17 | 13 |

- **Panel c/d：** 119同FG中96组定位成功；酯基特异分类36 L1、17 L2、21 L3+（74组），有组内支持22/10/12，最大不重叠8/4/3。Carbonyl motif另有1/17/23/37（L0/L1/L2/L3+），与ester重叠，不独立。候选家族数重叠。
- **验证：** n→iso-butyl L2，n→tert和iso→tert L1，n→iso-propyl L1，decyl远端支化8键 L3+。
- **结论：** 酯基是当前最有支持的参照官能团；但距离与编辑类型、骨架及编辑大小混杂，尤其L2/L3+支持有限。

![21c1 原始结果图](4_latent_21c1_outputs/4_latent_21c1_chemical_edit_localization_audit.png)

[打开原始 PNG](4_latent_21c1_outputs/4_latent_21c1_chemical_edit_localization_audit.png)

#### 115 | `4_latent_21c2_experimental_differential_ftir_audit` — 酯基邻域编辑的实验差谱与距离效应（已实测）

- **脚本：** [`4_latent_21c2_experimental_differential_ftir_audit.py`](4_latent_21c2_experimental_differential_ftir_audit.py)（项目原名）
- **结果：** [`4_latent_21c2_experimental_differential_ftir_audit.json`](4_latent_21c2_outputs/4_latent_21c2_experimental_differential_ftir_audit.json)

- **实验：** 从21c1选择同FG且ester motif conserved的74组，而非generic nearest FG分类。37 canonical结构、39 Item、187映射谱。原始谱按5 cm⁻¹网格，positive-up absorbance假设，ALS 10⁴/10⁵及Local endpoints，按波段取三baseline共同Graph ID。四窗：1120–1200、1740–1800、1680–1800（扩展羰基）、3200–3400（比较窗，不是化学惰性负对照）。所有canonical Item均有有效谱方可计算差谱，每侧每Item≥2条才计算Q。Item均值等权；Shape用total variation，Intensity用绝对log-area距离；分子间中位数/两侧组内中位数较大值。零分母不可定义；保留B−A signed difference供21c3。无机器学习/CO₂拟合。

| L | 候选 | 1120–1200有效Q | 最大不重叠Q | Shape Q中位数 | Intensity Q中位数 |
|---|---:|---:|---:|---:|---:|
| L1 | 36 | 20 | 7 | 1.95 | .87 |
| L2 | 17 | 10 | 4 | .98 | .82 |
| L3+ | 21 | 12 | 3 | .83 | .51 |

- **Panel a：** 1120–1200共同有效169谱、39 Item，74组均可计算差谱；42组可计算完整Q，涉及22种结构，合并最大不重叠11（不是7+4+3）。
- **Panel b/c：** 1120–1200是最明显的L1形态响应候选。1740–1800共同有效仅18谱、1组Q（L1），不能判断趋势；1680–1800 Shape Q 1.04/1.08/.86，无清晰距离梯度；3200–3400 .92/.78/.63。整体L1 Shape明显，Intensity不超过组内参照的中位数（ALS10⁴）。
- **Panel d：** 1120–1200 Shape Q ALS10⁴ 1.95/.98/.83；ALS10⁵ 1.71/.94/.80；Local 2.52/1.04/.98，整体梯度对baseline稳健。
- **Panel e：** 两个L1（正丁→叔丁、正丙→异丙）的差谱方向不同，距离无法决定方向；癸基远端对照缺完整组内参照。案例证据并非独立普遍规律。
- **Panel f：** 关键反证：

| 1120–1200 strata | L1 Q | L2 Q | L3+ Q |
|---|---:|---:|---:|
| 全部 | 1.95 | .98 | .83 |
| Methacrylate | 1.35 | .88 | .83 |
| H ↔ fragment | 2.46 | .88 | .90 |
| Same-formula isomer | 4.02 | 1.08 | — |
| Methacrylate + H ↔ fragment | 1.00 | .77 | .90 |
| Methacrylate + same-formula isomer | 4.02 | 1.08 | — |

- **结论：** 控制骨架/编辑类型后梯度基本消失，H1距离规律未证明。可保留1120–1200局部环境响应作为案例级证据，不夸大其普适性。42组Q是评价子集，74组差谱可作为候选学习数据，但需端点留出及家族泄漏审计；不能随机拆pair。1740–1800窗口历史重要，却不适合此处完整Q分析。实际JSON还保留每个pair/窗口/基线的有向差谱、有效Graph IDs和item means。

![21c2 原始结果图](4_latent_21c2_outputs/4_latent_21c2_experimental_differential_ftir_audit.png)

[打开原始 PNG](4_latent_21c2_outputs/4_latent_21c2_experimental_differential_ftir_audit.png)


## 3. 关键方法公式、历史发现及研究转折

### 3.1 5b_2：FTIR 化学 probe 及波数回投

以处理后谱 x、train-fitted PCA P、PC 标准差矩阵 D 为例：`z=P(x-μ)`，标准化后 `z_s=D^{-1}(z-μ_z)`，Ridge 预测 RDKit 概念 `ŷ=wᵀ z_s+b`。展开为原波数坐标：

$$
\beta=P^T D^{-1}w,\qquad \hat c=\beta^T x+b'.
$$

若 PCA 前还有逐波数缩放/whitening，必须将其 Jacobian 纳入公式；逐谱非线性归一化的导数不能只用一个全局矩阵。5b_2 是反投影系数（解码敏感性），不是构造或恢复真实物理光谱。Carbonyl top-3 跨25折的 75 个位置中 69 个落在 1700 cm⁻¹ bin，不能当75个 IID 观测；相关波数/共现化学可能影响系数。

### 3.2 6c：独立 translator 的光谱响应

`Fhat = S T + b`，T 在训练组拟合，监督是实验 F latent 而非 RDKit 或 CO2。对概念 c，从训练组得到关联斜率 `d_S=Cov(S,c)/Var(c)`（conditional 版本先控制其他 eligible 概念）；用真实 inverse PCA 的仿射导数 B，得到 `Δx=d_S T B`。这里只是沿统计关联方向的预测响应。A（FTIR probe coefficient）与 B/C（预测/实测关联斜率）含义不同；比较 A 与 B/C 的绝对包络、B 与 C 的有符号相似性。真实谱 C 为 held-out association；随机方向/窗口/打乱配对及 band enrichment 是重要控制。

### 3.3 5b_2 vs 9a–9c：必须保留完整 private complement

| 实验 | Shared 定义 | Private 定义 | 性质验证 | 含义 |
|---|---|---|---|---|
| 5b_2 | 双模态 rCCA 投影坐标，保留两路 | 完整正交补（较多维，父尺度） | KRR，Shared 0.204，Both_private 0.362 | 剩余空间中有可利用的性质信息，非严格独有，维数混杂 |
| 9a | rCCA/JIVE/AJIVE-style 的 4D 共识 | 4D/模态 residual PCA | Ridge，JIVE12 0.254，PS 0.015，PF -0.036 | 统计压缩未保证保留预测信息 |
| 9b | 同 9a，不同 rank | rank 2–6，支持度筛选 | 6–18D 等维 PCA 对照 | 化学解码可改善，性质无稳健增益 |
| 9c | 4 个化学锚点的耦合 Ridge 共识 | 每模态4个具名 conditional residual probe | H 0.147，PS 0.049，PF 0.036，Guided12 0.236 | 化学监督受益但不超越原 RDKit；Residual 8D 亦弱 |

**准确定位：** 未对齐部分是当前分解未捕获的线性共同变化中剩余的成分，可能同时包含模态特异知识、未识别共同知识、噪声与错误注释；它不等于信息论的 unique information。即使 private-only R² 优于 shared-only，也不能保证等维优势或相对于 C+S 的条件增益。5b_2 用不同总体、距离规范和 KRR，9c 用 111 group 的 Ridge；需在同 split、同维数、同估计器重验后归因差别。

### 3.4 结论边界

(1) 化学 probe 解码、化学几何关联、谱带物理对应、性质效用是四类证据，不能互相替代。 (2) 同一种官能团可以同时具有 shared、private-S 和 private-F 成分，不能按官能团名称划分唯一归属。 (3) 没有逐谱样品/provenance，不能将谱 residual 归因于结晶度、链堆积、局部振动环境、氢键或分子量的某一个因素。 (4) 原始标注、物理状态与目标性质不是逐实物配对；任何结论仅限目前数据支持。 (5) 9c 的 anchors 是根据同一总体探索结果选择的；10 系列也属于新的探索性阶段，发表独立证据需要外部验证。 (6) 下游模型无增量不代表表示不含信息。

## 4. 2026-11-19 历史计划：4_latent_10 系列（保留原规划，已被实际实验替代）

> 以下4.1–4.6 是原版研究计划，保留以追溯决策。实际执行的10a–10f见上文第51–56项，尤其10c–10e文件名和设计已变更；不得把以下未实现方案当作实际完成的实验。

**主问题：找到没有被跨模态对齐充分捕获、却对材料性质预测有价值的化学或物理信息。** 不再首先命名或压缩 private descriptors，而是先确认哪部分信息具有稳定且条件性的预测效用，然后解释它是什么。需要区分三个层级：空间整体可用 → 性质相关方向可重现 → 方向能由可验证的化学/实验物理特征解释。

### 4.1 10a — Full private-space utility and rank-matched audit

建议脚本 `4_latent_10a_full_private_property_utility_audit.py`。先复现 5b_2 的原协议（matched cohort/原 KRR/父尺度/固定 rCCA rank），再在 8d–9c 的 111-common-group 同一 partition hash 上复现。分别比较完整 S,F,S+F；双路 shared `[H_S,H_F]`（不强制平均）；完整 `P_S,P_F`；H+P 各消融；显式 C、C+S、C+F、C+S+P_F、C+P_S、C+P_F、C+H+P。严格在每个内层/外层 training set 拟合 PCA、rCCA 和 orthonormal complement。两个分解版本：原 5b_2 parent metric 与 9c 标准化方案单独成层；不要混用分数。rank 网格 r=2/4/6/8（样本/有效维数限制时标记），等维 PCA leading/complement、随机正交投影（重复平均不挑最好）、shuffled pairing；在 private 中取同维低秩表示另作公平控制，不改变主 full complement。Ridge 与 KRR 主对照；其他模型仅在预先声明时加入。报告 group OOF R²/MAE、skill、Δ loss/skill 配对 group bootstrap、多 seed 同向，以及 dimension-specific reconstruction/cross-decodability。预先主 endpoint：`Both_private vs Shared`、`C+S+P_F vs C+S`、`H+P vs H`。后者检验条件增量，前者检验可用性；不同问题不能互推。若完整 private 不优于等维/随机控制，停止声称 special property direction，进入负结果归因。

### 4.2 10b — Property-relevant direction extraction and stability

建议脚本 `4_latent_10b_property_relevant_private_direction_extraction.py`。从 10a 完整补空间出发，分别用 train-only Ridge direction、PLS1/低 rank PLS（最多 1/2/4 或 inner-CV 选择）提取性质相关方向；首要目标 CO2，另测六气体 common PC1、res CO2/CH4 及 log-ratio（探索）。建立两条路径（i）marginal direct y；（ii）conditional on C 或 H：在各父训练集 inner-crossfit 生成基线预测，学习 `r_y=y−ŷ_baseline`，必要时同样将 private features 对 C/H 残差化；测试只用训练基线预测/投影，不使用真 y。若训练内 residual 使用 in-sample 更高拟合会扭曲结果，故使用 crossfit。严格完整 nested pipeline 选择超参、rank 和 predictor，绝不让 outer y 参与方向构建。方向分数统一尺度、符号由训练目标决定；全数据重拟合只做描述性产物。检验 matched random/shuffled-y/unsupervised PCA、等维 shared/full S/F、C+direction；方向的 signed corr、loading cosine 在共同 raw coordinates 上匹配、subspace CKA、held-out stability。使用删除输入块的 loss 差或预测 gain 区分有预测效用的方向与纯方差轴。目标是从完整 private 中挖掘性质有效的低维子空间，而不是复刻 9c 的固定 RDKit 锚点。

### 4.3 10c — Chemical interpretation of property-relevant private directions

建议脚本 `4_latent_10c_private_direction_chemical_attribution.py`。固定 10b 的 OOF 方向学习协议，从每个训练折的方向分数提取独立 chemical association/probe。三层候选：(1) 现有35 RDKit 概念；(2) 8c 的 L1–L4 局部周期环境与 Morgan；(3) 实验谱峰矩/谱段，优先 8b/8c 已预定义的窗口并审计 FG 支持度。比较 marginal association 和 conditional `direction ~ C + L`，评估 held-out conditional skill、增量解释方差及多重比较 BH-FDR；对 chemical probe 必须仍使用同一训练 fold 内构建方向，避免 full-data fit 后交叉验证。将方向亦可反投影回 polymer embedding 或检查结构 analogue/近邻的实际 repeat units，不能把 PCA/Transformer 坐标直接称为原子贡献。对于纯结构 private 方向，预测谱响应需通过独立 S→F translator 验证（不是强制寻找同一波段）；如果有谱响应，应标记未对齐共享信息的可能性。概念无支持时明确 not_assessable。可识别候选是可重复统计关联，不是实验因果。

### 4.4 10d — Spectroscopic localization of property-relevant private FTIR directions

建议脚本 `4_latent_10d_private_ftir_spectral_grounding.py`。设谱的 train affine projection `z_F(x)`，完整 private 投影 Bp；线性性质方向 v 作用于 `p_F = z_F Bp`。组合全部 Jacobian 得 raw 波数权重 `β = J_F^T Bp v`（包括各标准差、CCA 投影尺度与 private score scaling），用程序数值验证合成预测等价。注意 KRR 无单一全局 β；可另报样本局部梯度或固定线性替代，不混称 KRR 权重。与 Haufe-style forward pattern `Cov(X,score)/Var(score)` 对照、held-out band masking/permutation + train-fold refit drop-band、随机同宽窗口、打乱性质标签、不同预处理、bootstrap 方向/谱带稳定性。真实 held-out 的方向–频段物理指标关联/化学条件化后残差；与 8c 有 anchor FG 的 centroid/width 分开检验。原始/归一化/强度相关谱带在不利结果时也报告。目标不是只找到经典 C=O band，而是发现预测方向偏向何种**在已知官能团组成控制之后**仍然保留的光谱信息，例如位移、宽度、相对强度模式；但未有 provenance 或独立物理标签，不能断言某一机制。

### 4.5 10e — Cross-task and robustness validation / final descriptor decision

建议脚本 `4_latent_10e_private_descriptor_generalization_audit.py`。在同 cohort 比较 CO2 方向迁移到其他气体 vs task-specific direction，公共与 residual task 的差别，seed/split/leave-family-out（若家族样本支持）及不同 FTIR 聚合（raw mean/trim等）敏感性。严禁将 log-ratio 当实验 selectivity，将六气体误当六个独立实验。若同时存在稳定 conditional gain、可靠化学或光谱归因、跨任务或外部确认，方可称为候选 functional descriptor；若仅稳定预测无物理解释，称 property-oriented latent feature；若仅具化学意义无预测增益，称 chemically anchored descriptor；没有稳定证据则报告 null。可选后续独立数据/控制实验验证同构型、MW、处理、形态、扩散/溶解度或 free volume，须有实测或可信模拟标签。

### 4.6 10 系列实施规范

- 优先完成 10a，审计历史分数和共同组、rank、预处理、父距离与 estimator；不要直接用 9c 具名 4D private 做 10b。
- 建议命令行同既有约定，CPU，种子 40 42 123 2025 2026，5 outer / 3 inner / 2000 group bootstrap；每阶段只输出一个 PNG、一个 JSON。记录 exact partition hashes、source/checkpoint hash、候选选择、OOF predictions、raw-space directions、band supports、所有置信区间和局限。
- 10a 拟图：a cohort/rank；b 历史复现；c full/shared/private；d 等维 controls；e rank sensitivity；f 条件增益；g Ridge/KRR 差异；h paired CI；i 跨模态残余可解码性；j 误差/低值或 cliff；k 几何；l audit。10b/10c/10d 面板待 10a 真实结果确定，不事先宣称结果。
- 研究成功条件不是所有指标都提高，而是把“统计上不共享、性质上可利用、化学上可验证”三件事严格区分，并证明哪部分在当前数据上成立；所有阶段可重复的 null 结果也是成果。

## 4.7 2026-11-20 历史研究判断与下一步（截至11e，已被12a–12c推进）

### 综合证据链

- **9a–9c：** 统计/化学锚定 shared/private 可改善结构语义解释，却没有稳定提升性质预测。不能用宏观化学 probe 分数替代实际性质效用。
- **10a–10b：** 完整 FTIR complement 在若干估计器下有条件效用；Active 等监督投影可优于等维 PCA，但随机补空间、完整空间和条件增益对照限制了结论。没有证据支持低维 private 必然最有价值。
- **10c–10d：** 可迁移性与性质效用是两个量；C 与 S 同源结构信息，并非独立物理模态。七空间只是操作性分解；PF 对 C+S 在多个非线性读出有增量，但不能稳定超越最强 RDKit-only。
- **10e–10f：** 羰基谱带消融及方差匹配提供比单纯反投影更直接的预测证据；类型间差异解释 centroid learnability，完整谱形/一阶导数比四矩更强。同类精细谱形尚不能定性为介观物理信息。
- **11a：** 物理标签来源冲突（Tg分段错位迹象、图谱身份不一致），且缺乏样品级同步标签。用户明确暂停引入额外物理描述符；不启动11a_1。
- **11b：** 盲目双谱带交互未泛化；完整光谱线性信息可能较分散，非线性组合不应预设有优势。
- **11c–11d：** 局部化学结构距离、三表示几何、性质变化不能混为一谈。FTIR 在匹配对距离和方向上有优势线索，RDKit 在有符号定量预测上领先；结构无法恢复的差谱无可靠增量。相同化学修饰的响应可依赖结构环境，但目前属于假设。
- **11e：** Frozen Native 与 PCA32 相近；当前轻量 LoRA/Adapter 几乎不改变几何，完整 ΔFTIR 辅助训练不提升预测。应改变监督目标，而非直接扩大复杂模型。

### 当前融合方式与真实信息路径

当前 encoder 读取 PSMILES token，输出 native128D；历史预测通常 S=PCA32，F=实测601D谱→PCA24，C=35候选RDKit描述符（实际有效维数随折变化）。11d 按训练折 RMS 尺度平衡后拼接差值；11e 中 E5 的 FTIR 是训练辅助目标，不是 Transformer 的输入，RDKit 则在微调后才拼接做 Ridge。没有实现三模态联合 cross-attention。早期2_spec_11曾有对比融合 encoder，但与当前微调任务不同。

### 11f — Property-direction-guided spectral distillation（待执行）

拟用脚本 `4_latent_11f_property_direction_guided_spectral_distillation.py`（尚未生成/运行）。用户核心问题：利用历史 FTIR 反投影发现，把预训练 polymer latent 向 CO2 性质敏感方向引导；不是恢复整个 FTIR，也不引入新物理标签。

对外层/内层训练数据分别拟合 `z_F=A_F(x−μ)`，线性 teacher `q_F=w_Fᵀz_F`；原波数导数 `β=A_Fᵀw_F`（包含训练尺度），有符号贡献 `q_{F,k}=Σ_{ν∈B_k} β_ν(x_ν−μ_ν)`。预定义窗口 Fingerprint 900–1300（关注1100–1140）、Carbonyl 1600–1800（关注1700–1800）、CH stretch 2800–3000、剩余谱（包括3100–3600）；分块必须互斥且覆盖全谱。多个贡献相加等于中心化的原线性预测分数（截距单独处理），不是多个独立性质标签或独立物理量。单一 Ridge 方向学习属于性质预测知识蒸馏，不自动重塑 latent geometry。

对 A→B 计算 Δq_F（或多窗口 ΔQ_F），用可训练 projection `q_S=W_S S'` 与其匹配，训练 `L_y + λ_delta L_Δy + λ_teacher L_ΔQ + λ_anchor L_anchor`。对 RDKit-conditioned teacher，先 cross-fit C→y 得训练残差 `r_y`，再拟合 F→r_y，同时与 direct teacher 对照；历史 residual 无稳定增益，不预设其有效。若教师直接用同训练样本的 y 拟合，蒸馏目标应优先由训练折内部交叉拟合生成，统一 raw-space 对齐、符号与尺度；教师性能及结构可学习性必须单独报告。不能用10d/11d的全数据/OOF汇总权重为当前测试生成监督。前序波数发现可作预先候选，但同数据上仍属探索。

| 计划对照 | 目的 |
|---|---|
| Frozen native/PCA32 + 同一 Ridge probe | 复现11e |
| Direct CO2 supervision | 分离蒸馏的增量 |
| Full24D FTIR delta supervision | 复现11e E5 |
| One-dimensional CO2-sensitive FTIR teacher | 性质方向蒸馏 |
| Multi-band signed response teacher | 分布式谱带响应蒸馏 |
| RDKit-conditioned FTIR teacher | 条件补充信息 |
| Equal-dimensional random spectral teacher / shuffled control | 排除通用正则及维数效应 |

扩大训练至111组中所有不属于外层/内层测试端点的允许组（匹配对只用于局部Δ监督），所有方法同等数据量；同时保留原59端点训练的历史复现。评价 absolute 111-group（另设独立协议）与原129匹配对75 cells（不要混用端点样本R²）、MAE、方向准确率、zero-skill、C+S条件增量、teacher recovery、共同 held-out 距离相关/热图、signed raw loading stability。所有预处理、teacher、alpha、epochs、loss权重及选择在训练内部完成；使用固定 OOF endpoint bootstrap/组 bootstrap，明确探索性CI。成功条件是相对于直接监督及完整FTIR teacher 有稳定样本外增益，并显示能够恢复性质相关谱方向；几何变化不是充分条件，独立实验同样未证明。

**研究执行约定更新：** 用户希望结果解读固定三个部分：逐panel如何看/说明什么、整体结论、下一步建议；简明。后续代码默认 CPU、5 seeds 40 42 123 2025 2026；只输出一个 PNG 和一个 JSON，JSON ≤10 MB，保存足够的绘图数据、关键参数、配对/OOF/CI，避免重复保存大量逐折矩阵。10a/10b 已有原始 JSON 超10MB，原样历史归档，不追溯修改证据。相同修饰的距离、方向与性质分别评估，不将129配对视作129独立样本。所有结论应区分预测、模型相关性、实际振动物理机制及因果关系。


## 4.8 2026-11-22 最新进展：12a–12e

- **12a：** FTIR CO₂轴LoRA提升局部光谱信息但未改善matched ΔCO₂；RDKit优势仍然明显。
- **12b：** 高方差PC承担主要性质贡献，PLS4可达到接近原生128D的absolute预测；不能把低方差直接定义为性质有效区域。
- **12c：** 非线性解码（特别PC平方项）把absolute S的R²从0.229提升至0.302；但更复杂的非线性metric并不优于native，matched差值任务更不稳定。
- **12d：** C-only R²=0.490，直接C+S/C+F/C+S+F分别0.449/0.348/0.419；错误修正幅度成本常超过收益，结构→光谱恢复不保证预测收益。
- **12e：** 训练内preflight不能稳定预测融合是否值得；Strict准入后R²=0.426仍低于C-only 0.441；约63%被接纳融合实际有害。存在信息互补性与可部署准入之间的鸿沟。

## 4.9 2026-11-22 研究转折与下一步（历史13e计划，现已实测）

**当前科学主线：**

1. **13a：Polymer ID shortcut**——Random光谱划分中95.5%的测试谱所属Item在训练出现；FTIR closed-set 1NN身份准确率86.5%，Random高R²并不等于新polymer性质可迁移。
2. **13b：误差来源**——Group预测MSE中95.5%是polymer-level bias²，组内FTIR预测离散不是主要失效来源；FTIR距离与CO₂性质差异只有弱全局关联（ρ≈0.092）。
3. **13c：局部邻域/Property cliffs**——FTIR/RDKit近邻都优于随机，但各约28%存在≥10倍的CO₂性质差异，且两种模态1NN一致仅17.4%；事后可纠错≠可事前选模态。
4. **13d：最重要的候选新发现**——RDKit/Polymer→FTIR恢复容易的1500–1800 cm⁻¹窗口没有CO₂条件增益；相对恢复较弱的3100–3600及中等恢复的1000–1250出现正向但未确证的增益。Identity、结构recoverability和下游utility不应视为同一度量；Panel e/i将三类功能集中展示。

**当时的下一步建议 `4_latent_13e`（现已完成，结果见第71项）：** 冻结结构编码器，在严格outer group CV内，以cross-fitted C→F映射把每个预定义FTIR窗口分成 `F_hat(C)`（结构可预测）和 `F_res=F−F_hat(C)`（结构未解释残差）；比较C、C+F_hat、C+F_res、C+F，控制维度、正则、模型容量、随机窗口和光谱噪声/采集来源。优先检查1000–1250、1500–1800、3100–3600 cm⁻¹并保留全部10窗对照。特别注意**F_hat(C)是C的确定性函数，不能产生新的条件信息；下游提升只能解释为信息组织/归纳偏置改善**。FTIR残差即便能改善CO₂也不能自动赋予含水量、氢键、链堆积或自由体积的物理机制。

**结果边界与论文化要求：** 125与111 group两个cohort不可直接跨阶段比较R²；nominal Item的FTIR与CO₂不是同一样品逐谱同步测量；同一Item谱行有重复、不能视为独立标签；5个seeds不是5批外部聚合物；所有单窗探索均涉及多重比较，必要时做不同训练子集/外部数据确认。后续 PNG 必须保持 9a–11e 的字体、字号、配色、线宽和行列间距；仍保持**单PNG+单JSON，JSON<10MB**。

## 4.10 2026-11-26 当前研究判断（截至15c）

> 历史快照：此节保留11月26日的判断和未决方案，当前计划以4.11为准。

### 已建立的两项主要化学发现

1. 冻结 Polymer latent 与 RDKit 表示能够通过训练折内 translator 部分重建 FTIR；利用 PCA inverse transformation/权重反投影将可学习信息定位到原始波数及候选官能团吸收区域。恢复并不等于完整振动机理或因果贡献。
2. 两个结构表示对波数的可预测性具有共享和条件互补性。14a/b的2800–3100 cm⁻¹是重点候选：S|C +0.0502，控制FG后 +0.0439，扩大C容量后仍有正向增量；不是已证实的独立物理信息，跨家族及外部数据仍待验证。

### CO₂ 性质学习与数据来源

- 14c通过polymer-level置乱验证identity shortcut：Random即使打乱真实化学–性质联系仍高分，Group真实标签又显著好于置乱，说明现有表示仍含有限可迁移信息。14d显示光谱可恢复性与性质相关性不同；14e的已有描述符组合搜索未产生稳定增益；14f/g表明Ridge/GP与CatBoost的归纳偏置和误差互补能提高性能，但残差框架不优于简单集成。14h二次去趋势的平均R²约0.415，增益尚不确定，不能称为可靠物理发现。
- Bath数据来源：[数据仓库](https://researchdata.bath.ac.uk/1709/)、[数据DOI](https://doi.org/10.15125/BATH-01709)、[论文DOI](https://doi.org/10.1016/j.memsci.2026.126184)。此前对官方README的核查：ATR-FTIR来自SpectraBase，而气体渗透率来自文献，按nominal polymer Item配对；SMILES是重复单元表示，不是直接测得的实际膜三维构型。没有证据证明谱图和permeability来自同一块膜。分子量、膜形态、制备和测量条件可能造成未观测异质性，当前无法分解其贡献。此处为历史来源核查记录，本次不重新联网。

### 15系列：当前最重要的三条结论

1. **15a：** 毫无物理先验的随机latent space可以通过目标监督优化到Oracle R²>0.95，随机置乱标签同样可达到；大量坐标自由度仍然随机。高拟合R²不是物理信息的证据。
2. **15b：** 真实FTIR、RDKit和Polymer latent space在较小虚拟扰动下都能达到Oracle R²=0.95，整体几何基本不变；固定线性头的最小扰动退化为Rank-1残差编码，变形量与原始线性可读出性存在确定数学关系。
3. **15c：** 非线性预测头与局部几何约束能够产生多方向扰动，但主要仍由residual × model gradient及几何约束控制；部分预测头甚至无需扰动已超过阈值。**尚未发现独立于预测残差及模型结构的物理意义。**

残差本身可能包含真实物理信息（14f已有部分可学习性证据），但编码残差、预测残差与解释残差的物理成因是不同层次的科学任务。当前没有证据表明15a–c的虚拟变量可用于未知聚合物预测。

### 数学非唯一性与下一步未决问题

固定线性头 w、指定预测变化 δy 时，所有满足 ΔZ w=δy 的扰动可表示为 `ΔZ = δy wᵀ/||w||² + Q`，其中 `Qw=0`。最小欧氏范数选择Q=0，唯一性来自人为约束，并非CO₂性质本身。只要求相同R²比要求相同预测向量更弱。非线性头的局部一阶近似为 `Δz_i ∝ r_i ∇f(z_i)/(||∇f(z_i)||²+ε)`；高秩不等价于多种独立缺失物理量。

**下一步尚未决定（15d未执行）：** 可选思路包括相同R²/扰动预算下搜索可行解族并提取不变量，或多模态/多预测头共同约束同一虚拟描述符；必须排除旋转、缩放、零空间、直接标签/残差编码与模型容量造成的平凡变化。若要检验实际价值，需严格outer group划分、训练折内重新拟合PCA、在训练聚合物中构造虚拟空间、用真实输入恢复未见polymer的虚拟坐标，并与直接残差学习、直接多模态预测比较。单性质仍固定CO₂，不默认引入其他气体或外部物理描述符。用户当前更关心：除了R²之外，能否找到不预设物理意义但使virtual descriptor具备非平凡可辨识性的数学约束。

**实施规范（最新）：** `4_latent_<stage>_outputs/`；一张PNG、一份JSON（<10 MB）；PNG统一600 DPI，panel长宽比尽量接近1:1并按内容调整；保持9a–11e的配色字体线宽，报告图→结论→建议；记录cohort、fold manifest、seed、模型参数与Oracle/OOF口径。15b/c的Polymer embedding仍是历史Bath SMILES lexical proxy，不等于经验证的WPSMILES输入；RDKit Morgan与14f/g显式描述符不能混同。

<a id="current20261128"></a>

## 4.11 2026-11-28 历史研究判断（截至18b，现由4.12更新）

### 主线发现（可以作为后续研究叙事）

1. **表征能够恢复部分光谱信息。** RDKit与冻结pre-trained Polymer latent均能通过折内translator及inverse PCA定位到FTIR波数（6a/9a/10c/14a–d），而不是只比较latent相似性。
2. **两种结构表征对不同波数存在共性与条件互补性。** 14a/b的2800–3100 cm⁻¹为较有证据的条件互补候选；1500–1800通常较易恢复。不同阶段使用的cohort、特征容量和映射方法不同，不混用R²。13d/14a曾提示1800–2200、2200–2800、3100–3600恢复较弱；18a统一对照见第91项。
3. **计算链段特征的预测价值。** 17b–e将历史集成R²=0.403473提高到0.459933。17e的GT对matched与mask对照仍有正增益，支持现有模型可利用链段表示中的信息；不能宣称是实际膜自由体积或扩散系数的直接测量。Chain由重复单元计算，属于新的显式编码/物理代理，而非新的独立实验观测。
4. **Chain未改善全谱恢复，但不能说完全没有额外恢复。** 18a全谱及11个预设窗口均为负增益；事后发现896–998 cm⁻¹的19个采样点均有正增益，逐波数平均ΔR²=+0.0646，绝对R²仍很低。需独立验证，不做因果峰归属。
5. **光谱恢复与性质预测是不同任务。** 17e的性质增益与18a光谱总体负增益并存。待检验解释：（A）少量性质相关光谱信息被补充；（B）Chain表达FTIR难以反映的空间构象信息；（C）相同重复单元经计算重编码后更适合小样本回归。当前无法区分，不能声称Chain的增益已证明独立于FTIR。
6. **身份、对齐与性质预测不可混同。** 同一Item多FTIR差异明显（8d），Random高分可能主要学习identity（13a/14c）；18b的距离排序、跨模态检索虽可改善对应指标，却没有可靠超越强性质基线。停止ORDER连续调参。

### 同一14f manifest上的性质基线演进

| 记录 | Mean OOF R² | 解释 |
| --- | ---: | --- |
| 14f/g FTIR CatBoost | 0.294900 | 基础预测 |
| 14g FTIR Ridge ensemble | 0.403473 | 历史强集成 |
| 17b Hist+geometry | 0.450606 | 相对14g有正增益 |
| 17c Hist+geometry+topology | 0.452766 | 未可靠超过17b |
| 17e Hist+GT（修复版） | 0.459933 | 当前可靠对照之一 |
| 18b Hist+Regression Fusion | 0.465347 | 普通回归投影集成 |
| 18b Hist+Align+ORDER+Reg Fusion | 0.470105 | 数值最高，未可靠超过17e或普通回归集成 |

目标仍为可靠的Group Split R² >0.50，而非标签优化Oracle、挑最佳seed、平均预测后计算的不同口径或删除困难样本。反复在同一固定fold上探索会带来研究者选择偏差；CI基于已拟合OOF预测且不包含全重训不确定性。另需在最终候选上追加严格canonical structure grouping（125有效Item/117唯一结构，旧Item分组可能跨折共享结构），保留原固定benchmark作可比对照；外部数据验证尚未完成。

### 下一步拟议（未执行）

优先方向为19阶段面向性质的特征选择：不继续增加复杂对齐模型，先从现有四空间中提取有用信息。具体实验编号和最终实现尚待用户决定。

| 优先级 | 方向 | 验证目标 |
| --- | --- | --- |
| 1 | FTIR特定波段增强 | 896–998、2200–2500、3100–3600 cm⁻¹与历史2800–3100候选，使用局部统计/局部PCA或删除窗对照，严格训练折内选择 |
| 2 | Chain特征筛选 | 291D按N、geometry/topology及描述符族进行折内筛选/正则化；对照全特征、同容量随机选择及缺失标记 |
| 3 | Chain–FTIR信息审计（曾拟18c） | RP/FTIR对Chain交叉拟合得到可恢复部分和残差，再分别预测CO₂；删除候选窗前后加入Chain，检验增益是否随窗变化。统计可恢复/残差不是严格PID或因果分解 |
| 4 | 多链段/链间信息 | 堆积、接触、自由体积代理；如前两方向失败再考虑额外计算 |
| 5 | 多性质监督 | 利用其它气体渗透率的辅助训练；测试时不可默认使用未知目标属性，需明确可用性 |

历史候选3100–3600的+0.0869来自14d局部窗添加与删除对照，并非全谱之上的提升；14g的2200–2500消融效应受少数低P Item支配。896–998与旧候选无直接重叠；其他局部正增益1077–1088、2997–3008分别与1000–1250、2800–3100有重叠，仍无证据说明它们介导17e的增益。选择窗应在外层训练数据中完成，或在新验证集确认事后假设。

**实施规范：** 保留129 Item、854谱来源、5 seeds及固定manifest用于主比较；PCA、缩放、筛选、监督学习和模型选择严格折内；不得用历史OOF作训练特征或外层调参。每次输出一个PNG（600 dpi、近方形panels、9a–11e风格）与一个JSON，合计≤10 MB，目录`4_latent_<stage>_outputs/`。报告图→结论→建议，优先实际性能而不是为失败强行寻找正面解释。


<a id="current20261129"></a>

## 4.12 2026-11-29 历史研究判断（截至19h；由4.13更新）

**研究状态：** 18c与19a–19h已实测；19i尚未执行。保留历史记录供比较，不再把18b的0.4701作为当前最高值。当前主问题从“如何提升R²”转向“增益来自何种光谱/结构信息，以及该增益能否泛化”。

### 4.12.1 关键性能节点

下表为同一研究主线的代表性历史记录，混有不同候选、融合方式及事后消融，不是严格逐步累积消融或独立验证曲线。

| 阶段 | 方法 | Mean OOF R² |
|---|---|---:|
| 14f | FTIR CatBoost | 0.2949 |
| 14g | FTIR预测集成 | 0.4035 |
| 17b | Chain geometry | 0.4506 |
| 17e | 完整Chain修复版 | 0.4599 |
| 18b | ORDER/融合 | 0.4701 |
| 19a | 完整FTIR Ridge | 0.4457 |
| 19b | Chain residual | 0.5100 |
| 19c | 波段增强与共识 | 0.5467 |
| 19d | Block kernel | 0.5663 |
| 19e | 多核优化固定Linear | 0.6078 |
| 19f | Model A：FTIR Linear + Chain RBF | 0.6448 |
| 19g | A N5-drop，事后消融最高 | 0.6529 |
| 19h | Model B：新划分 / 结构簇 | 0.6276 / 0.4832 |

### 4.12.2 最新预测器的具体构建（19f，19g/19h冻结）

- 数据：854条匹配FTIR属于129个nominal Item；每个Item取光谱均值，得到129×714；标签是数据库Item的log10 CO₂ Barrer，不等于每条光谱对应的同一实测膜标签。
- 光谱采样范围约376.973–4402.64 cm⁻¹、步长约5.646 cm⁻¹、714个离散采样强度；并非714种官能团或714个峰。仪器实际分辨率及发布前插值情况未确认。
- FTIR保留全谱，训练折内中位数填补、近常量过滤、标准化、极端标准化值截断；不使用PCA。1120–1200和3200–3400 cm⁻¹核权重分别8和4，其他为1（等效特征乘sqrt(8)、sqrt(4)）。有缺失标记时按历史实现处理。
- Chain：线性连接原始重复单元，保留原有侧基/环，不随机产生新支化或交联。N为重复单元数，构象采样改变三维坐标而非化学连接。N3+N5原始数值194D（每个97D），无需PCA；训练折可能滤除无效维度。历史完整291D的缺失标记另建线性核，因此删除N5数值不代表彻底删除N5缺失模式。
- 核岭回归：训练折中心化；FTIR线性核 `K_F=F W F^T`；Chain数值RBF `K_R(i,j)=exp(-γ ||c_i-c_j||²)`，γ=multiplier/训练集非零平方距离中位数。RBF先匹配Chain线性核trace，叠加历史mask线性核，再匹配FTIR trace得到 `K̃_C`。融合 `K=K_F+w K̃_C`。核回归系数 `a=(K+αI)^(-1)(y-y_mean)`，预测 `y_hat=y_mean+k_*^T a`，实际数值求解采用特征分解；测试–训练核用训练统计量中心化。
- w为尺度匹配后核相对权重，非R²贡献占比；α越大正则化越强；RBF multiplier越大相似度随距离衰减越快。固定权重加性多核KRR，不是梯度学习的多核权重、不含FTIR×Chain交互核。RDKit独立10D及冻结Polymer 128D不进入最强模型。

| 模型 | Chain数值 | w | α | multiplier | 历史R² |
|---|---|---:|---:|---:|---:|
| FTIR A | 无 | 0 | 10 | — | 0.5081 |
| FTIR B | 无 | 0 | 30 | — | 0.5321 |
| A | N3+N5 RBF | .05 | 10 | 1 | 0.6448 |
| B | N3+N5 RBF | .10 | 30 | 1 | 0.6438 |
| A N5-drop | N3数值，保留原mask和尺度 | .05 | 10 | 原A实际γ | 0.6529 |

19f最佳内层选择策略0.6056（Nested ChainMix）。固定参数候选在261种方案中依据外层表现筛选；19g删除N5属于事后消融。Nested CV是在外层训练集内选择参数，外层测试打分；但长期反复查看同一数据的外层成绩仍有研究者选择偏差。最高0.6529不代表无偏泛化性能。19h推荐B，原因是结构簇、小样本、有效自由度和极端Item敏感性，而不是历史最高分。

### 4.12.3 Chain几何/拓扑字典及分组（汇报答疑）

每个N计算12个几何量，每个取有效构象mean和SD，加3个构象统计，27D。N1/N3/N5总81D。几何量：

| 特征 | 含义 |
|---|---|
| Heavy-atom Rg | 重原子相对于几何中心的均方根空间距离 |
| Mass-weighted Rg | 质量加权相对于质心的均方根距离 |
| End-to-end distance | 两端连接原子间直线距离 |
| Extension ratio | 端距与主链路径长度的比值 |
| Asphericity | 整体形状偏离球形的程度 |
| NPR1/NPR2（两项） | 最小/中间主惯性矩与最大主惯性矩之比；历史实现为重原子坐标 |
| Backbone Rg | 连接端点的主链最短化学键路径的Rg |
| Backbone turn cos | 相邻骨架键方向间转角余弦均值 |
| Backbone torsion cos/sin（两项） | 四个连续骨架原子定义的二面角余弦/正弦均值 |
| Inter-repeat contact fraction | 不同重复单元、非直接成键的重原子对中距离小于4 Å的比例 |

额外3项：每重复单元能量极差、每重复单元能量SD、对齐后构象对重原子RMSD均值。有效构象数量不保证相同；历史实现对构象变化统计有最少构象条件，以代码为准。

拓扑：每个三维构象以重原子为节点，分别用2/2.5/3/3.5/4 Å距离阈值建立Vietoris–Rips复型；原子对接近形成边，三点两两相连形成填充三角形。7项：

| 特征 | 含义 |
|---|---|
| Edge density | 距离阈值内的边占所有可能边的比例 |
| Triangles per atom | 三角形数/原子数 |
| Betti β0 per atom | 连通分量数/原子数 |
| Betti β1 per atom | 独立未被填充三角形消除的一维拓扑环数/原子数，不是化学环或真实膜孔 |
| Nonlocal contact fraction | 化学图中至少相隔三步的原子对的空间接触比例 |
| Interrepeat contact fraction | 不同重复单元且非直接成键的原子对的接触比例 |
| Interrepeat triangle fraction | 涉及多个重复单元的空间三角形比例 |

每个N：7×5×2=70D，三个N共210D；加81D得291D。N3特征组97D；N3+N5 Topology 140D；Contacts按名称含contact/triangle/edge_density筛选，跨geometry/topology及N3/N5，与其他组重叠。17d panel i颜色表示重复单元，支状结构可来自原有侧基；二维投影的横纵显示比例不等不代表真实距离变化，绘图可用 `ax.set_aspect('equal', adjustable='box')`，描述符始终基于原始三维坐标。

### 4.12.4 19g关键消融、波数系数与潜空间

固定A匹配控制：FTIR-only 0.5081，FTIR+mask 0.5188，FTIR+Linear Chain 0.6018，FTIR+RBF numeric（无mask）0.6256，Full 0.6448。Full相对mask ΔR²=+0.1261（描述性95% CI [0.0472,0.2510]），相对Linear Chain +0.0431 [0.0082,0.0990]。保留mask也有贡献+0.0192 [0.0036,0.0365]；不能将全部增益归因于真实结构。93/129 Item相对mask改善，B为89/129。删除193后重新评价仍有增量。

| FTIR删除窗口/cm⁻¹ | A ΔR² | B ΔR² | A删除后R² |
|---|---:|---:|---:|
| 1120–1200 | 0.1626 | 0.1315 | 0.4823 |
| 1740–1800 | 0.0723 | 0.0439 | 0.5725 |
| 3200–3400 | 0.0724 | 0.0896 | 0.5724 |
| 2800–3000 | 0.0568 | 0.0379 | 0.5880 |
| 2200–2280 | 0.0337 | 0.0505 | 0.6111 |
| 860–920 | 0.0333 | 0.0196 | 0.6115 |

前三个窗口A/B的描述性配对CI均不跨零；其余为较弱候选。A的1120–1200 CI [0.0939,0.2795]。取消增强（权重改1）与删除是不同对照，A损失约0.0205/0.0100，CI跨零，不能证明8和4是最优。线性核可直接反算有效标准化光谱系数 `β_F=W F^T a`；1161–1179附近最大正系数，1173.07 A/B约+0.1435/+0.1241；1167.43约+0.1283/+0.1260；1190.01为负。符号折间一致性不等于独立重复统计或峰归属；权重影响系数大小。

| Chain删除组 | A ΔR² | A 95% CI | B ΔR²（如已记录） |
|---|---:|---|---:|
| Contacts | 0.0695 | [0.0340,0.1291] | 0.0590 |
| N3 | 0.0673 | [0.0289,0.1349] | 0.0486 |
| Topology | 0.0620 | [0.0230,0.1269] | 0.0492 |
| N3 Topology | 0.0253 | [0.0065,0.0567] | — |
| N3 Geometry | 0.0170 | [0.0030,0.0406] | — |
| Geometry | 0.0048 | [-0.0178,0.0360] | — |
| N5 | -0.0081 | [-0.0311,0.0132] | 约-0.0019 |

删除N5后A=0.6529，属于探索性增益，CI跨零且19h结构簇表现变差。N3_backbone_torsion_sin_mean梯度约0.0343，为单特征敏感性首位，删除后A约0.6373；其余高梯度多为局部接触/三角形/edge density的构象SD。高梯度不等于独立贡献。三个重要特征组存在重叠，ΔR²不能相加。孤立低聚物接触不能直接当作真实膜自由体积、链间堆积或扩散路径；P=D×S也不能证明FTIR对应S或Chain对应D。

Kernel PCA：中心化 `K=UΛU^T`，训练坐标`UΛ^1/2`，测试坐标`K_* UΛ^-1/2`。约103训练样本时有效秩最多102，实际折间变化；不同折坐标不能未经对齐直接平均。输入908D数值并不意味着融合核latent为908D。以下固定A参数截断：

| 维度 | Fused核累计方差 | FTIR R² | Chain R² | Fused R² |
|---|---:|---:|---:|---:|
| 24 | 92.35% | 0.4401 | 0.2797 | 0.4613 |
| 32 | 95.00% | 0.4562 | 0.2959 | 0.5032 |
| 48 | 97.72% | 0.3901 | 0.2806 | 0.5098 |
| 64 | 98.99% | 0.4388 | 0.2807 | 0.5813 |
| 80 | 99.63% | 0.4911 | 0.2905 | 0.6329 |
| All | 100% | 0.5081 | 0.2961 | 0.6448 |

低方差方向对当前固定正则化模型有重要预测价值；不代表低维模型重新调参也必然失败。训练集标签投影能量不是外层泛化。19g h中融合KPCA自重建不能用作Chain学习光谱证据。

### 4.12.5 最新 FTIR 信息分布（19h panel g）

18c Ridge translator：结构向量→预测FTIR PCA 24个得分→inverse PCA→714D；19h改为多输出KRR直接恢复714D，训练折trace归一化、translator α=0.1（与性质模型α不同）；RDKit 10D、Polymer PCA24D使用Linear；Chain N3+N5 194D用RBF，三个均不使用mask作为恢复特征。输入空间、核及输出协议有变化，不直接比较18c global R²和19h逐点mean R²。每一波数的OOF R²是在各测试Item间比较真实/预测强度，不是对单谱单点计算R²。经验阈值≥0.3且至少3连续点。

| 表征 | 全谱点数 | 平均逐波数R² |
|---|---:|---:|
| RDKit | 103/714 | 0.1379 |
| Pre-trained Polymer | 50/714 | -0.0470 |
| Chain RBF | 66/714 | -0.0205 |

| CO₂窗口/cm⁻¹ | 点数 | RDKit平均R² / 覆盖点 | Polymer平均R² / 覆盖点 | Chain RBF平均R² / 覆盖点 |
|---|---:|---|---|---|
| 860–920 | 11 | -0.0428 / 0 | -0.2268 / 0 | -0.0543 / 0 |
| 1120–1200 | 14 | 0.2335 / 3 | 0.2558 / 6 | 0.2958 / 8 |
| 1740–1800 | 11 | 0.0960 / 1 | -0.0385 / 0 | -0.0360 / 1 |
| 2200–2280 | 15 | 0.0332 / 0 | 0.0282 / 0 | -0.1133 / 0 |
| 2800–3000 | 35 | 0.3067 / 18 | 0.3601 / 22 | 0.1876 / 12 |
| 3200–3400 | 36 | 0.3667 / 26 | 0.0177 / 0 | 0.2724 / 10 |

Chain RBF恢复区间（近似取整/cm⁻¹）：1134–1173、1241–1297、1529–1568、1625–1687、1721–1743、2844–2861、2895–2935、3268–3319。最重要1120–1200内，Chain恢复8/14，Polymer 6/14，RDKit 3/14；但三者核和容量不完全匹配，不能把差异全部归因于输入信息。19g同Chain的Linear→RBF恢复在1120–1200由-0.1468升至0.2958，在3200–3400由-0.1633升至0.2724；全谱仍弱，和FTIR绝对系数Spearman相关A/B约0.238/0.306。1740–1800有性质贡献但三者恢复均弱；不能称FTIR绝对独有信息，可能是现有translator/容量不足。

最终图只有5行：Full FTIR / RDKit / Pre-trained Polymer / Chain RBF / CO₂-sensitive，不使用ΔChain或组合行。深绿色表示A/B删除窗的CI均为正（1120–1200、1740–1800、3200–3400）；浅绿色为点估计正、证据较弱的窗口。恢复能力与性质预测效用不等价；Chain增益的机制仍未分离。

### 4.12.6 19h过拟合、泛化与不确定性

| 模型 | Historical | Fresh | Structure-cluster |
|---|---:|---:|---:|
| FTIR A | 0.5081 | 0.5020 | 0.3053 |
| FTIR B | 0.5321 | 0.5231 | 0.3396 |
| A | 0.6448 | 0.6248 | 0.4516 |
| B | 0.6438 | 0.6276 | 0.4832 |
| A N5-drop | 0.6529 | 0.6293 | 0.4044 |

19h a原图仅画3个融合模型，FTIR A/B在JSON中。Cluster是RDKit和Polymer PCA24D尺度匹配后拼接、K-means得到5个结构簇，每次留出完整簇；不使用CO₂标签聚类，不等同人工化学类别，也不保证跨簇完全无近似结构。全数据无监督聚类构建划分属于特定内部压力测试，非独立外部验证。B相对匹配FTIR-only增益+0.1117/+0.1045/+0.1436（点估计，不比较显著性）。需继续严格canonical structure分组审计（见4.11），不能认为nominal Item split消除了所有结构重复风险。

| 模型 | Train R² | Train RMSE | Test fold mean RMSE | df/n_train | Item193删除后重训R² |
|---|---:|---:|---:|---:|---:|
| FTIR A | 0.9766 | 0.1787 | 0.8154 | 0.7359 | — |
| FTIR B | 0.9465 | 0.2703 | 0.7968 | 0.5961 | — |
| A | 0.9942 | 0.0892 | 0.6884 | 0.8507 | 0.5440 |
| B | 0.9853 | 0.1417 | 0.6897 | 0.7580 | 0.5668 |
| A N5-drop | 0.9916 | 0.1072 | 0.6814 | 0.8171 | 0.5443 |

RMSE为log10尺度，逐折平均与逐seed拼接OOF后计算口径不同。有效自由度`1+Σ λ/(λ+α)`含截距；高df/n为警示而非固定过拟合阈值。训练接近完美与外层较大误差提示高方差；样本规模和结构外推也是限制。Item193 (2e-6 Barrer) 同时影响R²分母与训练；仅删除后重算A/B/N5drop 0.5729/0.5886/0.5817；真正删除重训见表。不能因难预测就排除。

| 训练样本约数 | A OOF R² | B OOF R² | N5-drop OOF R² |
|---|---:|---:|---:|
| 26 | -0.1726 | -0.0332 | -0.2356 |
| 52 | 0.3303 | 0.3836 | 0.3140 |
| 77 | 0.5153 | 0.5393 | 0.5162 |
| 103 | 0.6448 | 0.6438 | 0.6529 |

训练R²一直近1，OOF未平台化；扩大有效样本比继续盲目调参值得优先，但不能按当前曲线定量外推。

200次标签置换的平均R² A/B/N5drop为-1.1774/-0.7828/-1.3526，经验p=(0+1)/(200+1)=0.00498。仅为冻结模型的置换检验，未重放整个模型搜索，不能消除研究者选择偏差或所有泄漏可能。

| 模型 | 历史R²描述性95% CI | Fresh CI | Cluster CI | 跨seed预测SD中位数 | SD-误差 Spearman |
|---|---|---|---|---:|---:|
| A | [0.457,0.749] | [0.424,0.739] | [0.085,0.639] | 0.1857 | 0.3702 |
| B | [0.470,0.734] | [0.438,0.730] | [0.148,0.647] | 0.1541 | 0.3052 |
| A N5-drop | [0.464,0.755] | [0.422,0.746] | [-0.009,0.625] | 0.1872 | 0.3494 |

Bootstrap固定已有OOF预测，非全流程重训CI，未多重校正；重复seed相关。跨seed SD表示划分敏感性，不是校准预测区间；模型可能稳定地预测错误。19h未完成GP、conformal或独立外部验证。Model B为当前稳健解释候选，不声称已经排除过拟合。

### 4.12.7 当时的结论、未决问题及19i计划（历史记录；19i现已完成）

1. 当前最强预测结构是完整加权FTIR Linear + Chain RBF + KRR，性能改善主要来自使用现有信息的方式，而不是引入更复杂Transformer；不应称真实物理关系严格线性/非线性。
2. 在现有验证中Chain数值及非线性核具有增量预测价值；局部空间接触、N3、Topology是条件贡献候选。不能将这些组的重叠贡献相加或直接声称膜机制。
3. 强制低维PCA可能丢掉性质信息；当前融合核空间32D保留95%方差仍明显损失R²。
4. 最新19h图显示RDKit总体恢复更多，而Chain RBF更好恢复1120–1200；Chain有无真正独立于FTIR的信息仍需检验。光谱恢复、模型增益与因果解释是不同任务。
5. 19h证明新内部划分仍约0.63，但结构簇仅0.48左右；训练测试差距大。0.6529仅历史探索记录，主模型采用B（0.6438/0.6276/0.4832）。
6. 拟议19i：固定B，交叉拟合FTIR→Chain核潜空间translator（线性和非线性）；比较FTIR-only、FTIR+recoverable、FTIR+residual、FTIR+full Chain，以及N3/Contacts/Topology分组；折内坐标对齐或使用一致核表示，避免OOF残差处于不相同的坐标基。保留mask控制、同容量基线、新划分/结构簇验证。未能由translator恢复的部分不等价于信息论private或独立物理信号。
7. 后续若需要UQ：在冻结核上进行GP方差或训练折内conformal校准，报告coverage、interval width等；未执行。独立数据验证、严格canonical grouping及真实膜测量仍是重要缺口。不要继续以反复查看固定外层分数作为调参依据。

**项目约定：** 一张600 dpi PNG + 一份精简JSON（≤10 MB，优先控制合计大小），目录`4_latent_<stage>_outputs/`；图按9a–11e风格，图→结论→建议。汇报PPT `1130_latent_space_Stage19_updated.pptx` 共19页，新增13–19页覆盖19f、19g、19h；仅图片矩形占位（完整文件名+panel）。19h panel a如用于汇报建议补画匹配FTIR A/B两组基线，尚未重绘。构象示意图可改等比例坐标，仅是可视化修改，不改变实验结果。

**本次归档证据说明：** 18c与19a–19h的数值来自当前会话已展示的真实实验图和此前JSON核对记录；本次通过文件检索定位了部分原JSON/脚本，但未逐项重新解析全部原始JSON、未重跑、未生成新哈希。19a–19e的部分代表性分数为历史报告或图上近似，不替代原JSON。所有新增图片及脚本链接使用项目原名及约定目录，未打包附件，也不保证本地存在同名最终版本。


<a id="current20261201"></a>
## 4.13 2026-12-01 当前研究判断（截至21c2）

### 4.13.1 保留的核心发现，不夸大负面结果

1. **结构到谱的逐波数恢复是可检验的。** RDKit/Polymer/Chain 能恢复部分FTIR，RDKit总体覆盖更高，Chain特定窗口可恢复；不能从预测恢复直接声称真实振动模式、膜形态或因果机制。
2. **性质预测与光谱恢复错位。** 19i在冻结B下，1740–1800的条件替代增益在historical和fresh为正，但整体谱恢复差；21b在114 Item共同cohort定性复现。1120–1200历史替代强但19i fresh不稳健；3200–3400光谱恢复在21b未复现。不能把 recoverable/residual 当成严格信息论分解；性质层面互补/替代不等于同一物理信息。
3. **当前预测基线仍是19f/19h Model B**（历史 .6438、fresh .6276、cluster .4832；历史最高 .6529仅探索性）。权重1120–1200=8，3200–3400=4，alpha=30，Chain kernel weight=.1。Stage20/21没有可靠提升，不继续扩大堆叠。21a B=.5544来自不同cohort，不表示此前模型突然退化。
4. **精细谱更适合作为独立的实验参照。** Cal_F反映射及融合证据弱；受控结构配对的丁基MA案例在1120–1200具有跨baseline/留一稳健的相对形态变化。不能证明普遍支化规律或Chain额外能力；局部环境（酯氧邻位原子）是更精确的化学变量。
5. **21c2未证明普适距离梯度。** 整体分层趋势在三基线下保持，但控制MA骨架与H↔fragment编辑后Q约1/.77/.90，原梯度消失；仅有少量同分子式异构体支持。编辑距离不足以决定差谱方向。应以此设计更强对照，而非继续包装小发现。

### 4.13.2 FTIR 在课题中的定位

| 数据/表示 | 角色 |
|---|---|
| RDKit | 显式二维化学信息基线 |
| Polymer | 预训练隐式结构表示 |
| Chain | 线性寡聚链构象、几何和拓扑描述符（不是实际膜结构） |
| FTIR | 实验振动响应参照；既可评估结构表征，又可作为独立性质输入，但两种任务分开 |
| CO₂ | 下游性质验证，暂不参与21c的编辑分类和差谱学习 |

术语：Cal_F为6种统计量×3窗口，已暂停作为主要路线；Intensity为正向校正吸收的积分面积（恢复时可取log），Shape为unit-area完整相对吸收分布；Q为组间谱差异/两侧组内差异较大值，log₂Q=0表示相等，不是显著性统计。FG保持不变仅指所定义SMARTS计数及参照motif保守；同分子式也不保证实验条件一致。

### 4.13.3 Stage21c 后续方案（截至本版未执行）

- 21c3：Chemistry-guided Differential Backmapping。主窗1120–1200；用21c2 B−A的完整Shape差谱，比较 ΔRDKit、ΔPolymer、ΔChain；零差谱、编辑距离/类型/计数变化、显式局部原子环境变化为基线；同时比较分别预测绝对光谱后相减。直接delta模型须注意方向反转对称；不得把任意A/B顺序当作化学方向。按结构端点整体留出，所有测试配对两端不能出现在训练；检查家族/骨架重叠，若连通组件太大则报告不可行，不采用随机pair split。先审计训练有效结构数和holdout覆盖。用cosine方向、幅度误差、波段定位、zero-relative skill；42组Q子集重点评价，74组候选差谱并非74个独立样本。
- 21c4：Conditional differential backmapping；仅21c3超过简单基线且具有可复现结果时开展。比较RDKit+Polymer / RDKit+Chain 与强显式局部环境控制，保持模型容量公平。不能以Chain距离较大作为额外信息的证明。
- 21c5：Chemical family transfer；整体留出化学系列且排除共享结构。若数据支持不足，停止而非强行拟合。只有后续稳定证据才考虑回到CO₂。

### 4.13.4 项目级研究主线调整（5_latent_space 初步计划，未实施）

12月1日讨论决定不再围绕单个小提升反复测试。未来新项目围绕FTIR波数可学性地图、不同结构表示对波段信息的恢复、FTIR与性质预测空间的联系开展；保留RDKit/Polymer/Chain及FTIR四个空间，不因控制工作量而删除Chain，也不盲目加Morgan或堆叠描述符。19i错位和19h约0.64方案是待解释的历史证据，不是新项目的预设结论。具体1a、1b…的完整设计另行制定，不把计划写成已完成实验。

### 4.13.5 数据、命令和实现注意事项

- 项目根目录 `D:\TJU\Automatic experiment\meso_encoder\polybench2026`；原始CSV `2_spec_stage1_reproduction/sources/ftir_prior/data/`；存在两份graphs.csv，已确认21a/21b/21c2使用 `2_spec_stage1_reproduction/data/bath1709/graphs.csv`，SHA256 `d1e9d96731c33c3db1a2e485cdfab95bda7a238cd83f4cb30bfbff9f9ae02117`（21c2 JSON）。不擅自替换映射；旧源映射可能不同。
- 21a v2.1不依赖20a2 JSON；保留原始网格gap审计，默认不硬剔除3倍间隔。21a/21b使用整个Item完整性筛选；21b2以后按波段清理；21c2同波段三baseline取共同Graph IDs。低面积/SNR阈值是操作性规则，不是校准物理SNR。正向吸光度为默认假设；物理ordinate未被独立验证。
- 21b1需要21b JSON中的原始cohort，不是清理后的114组；修复默认目录 `4_latent_21b_outputs/`，可显式传 `--cohort-json`。21c1仅依赖21b1 JSON。21c2依赖21c1、21b1 JSON、原始CSV/graphs；不依赖历史模型权重或Stage20脚本。通常使用 `python .\4_latent_21c2_experimental_differential_ftir_audit.py --target CO2 --threads 4`，`--plot-only`重绘、`--check-inputs`检查输入、`--self-test`模拟验证（各脚本选项以实际代码为准）。
- 每阶段一张600 dpi PNG+一个≤10MB JSON；不将synthetic self-test当成真实实验。当前档案不重新训练，不使用未校准的推断显著性。保持数据、图、脚本可追溯；后续解释优先采用实测规律，负面结果直接记录。


## 5. 历史档案入口及核对规则

- [早期 4_latent_summary.md](latent_archive_sources/4_latent_summary.md)：截至 4_latent_5 的六个关键 panels、研究动机和历史方案（有后续更新，本档案保留原文件）。
- [2_spec README](latent_archive_sources/README_2_spec.md)，[数据准备原 ZIP](latent_archive_sources/2_spec_stage0_preparation.zip)，[复现原 ZIP](latent_archive_sources/2_spec_stage1_reproduction.zip)。两个旧 zip 可能包含相同数据/脚本；完整复现实验仍需用户本地 frozen weights、数据、依赖及运行环境。
- 本档案未重跑代码，未穷尽用户本地未上传文件或所有历史修订版本。原图原文件名保留；图的来源为历史上传，是否每张为最新重画版无法保证。源文件中某些数值与之前聊天中的近似汇总可能有所差异，原始 JSON 优先。该文档包含已找到的所有阶段，而不是保证涵盖本地目录每个未上传的实验。

## 6. 历史文件清单与 SHA-256（历史截至11e；12a–13d 见新增校验清单）

下表为归档内文件的原始名称、字节数及哈希，可用于核对与后续复现。旧 ZIP 内的原始资源保持原样。绝不将此清单视作源数据真实性/实验标签来源验证。

| 文件 | bytes | SHA-256 |
|---|---:|---|

| [`1112_spec_dataset_audit.py`](latent_archive_sources/1112_spec_dataset_audit.py) | 34386 | `198add86605a2564053250e02d9f65b6c05163fcd72da2694ce9d4ab1bcbf17e` |

| [`1112_spec_dataset_audit_v2.py`](latent_archive_sources/1112_spec_dataset_audit_v2.py) | 34386 | `198add86605a2564053250e02d9f65b6c05163fcd72da2694ce9d4ab1bcbf17e` |

| [`1112_spec_dataset_branch.json`](latent_archive_sources/1112_spec_dataset_branch.json) | 350160 | `17addc3ad82eb80c84e6172fb337ab75800cda86d652959b5f9c3200cd725081` |

| [`1112_spec_dataset_branch.png`](latent_archive_sources/1112_spec_dataset_branch.png) | 250718 | `151f919e888958778fdeb108214f0de9eba288658ef02932f74512f5210060fe` |

| [`1112_spec_peak_pos_trend.json`](latent_archive_sources/1112_spec_peak_pos_trend.json) | 5905878 | `0824357526c3e28b4dda06e53024224d826f224d59159980f9a50c1ce775faf1` |

| [`1112_spec_peak_pos_trend.png`](latent_archive_sources/1112_spec_peak_pos_trend.png) | 473902 | `6c9de4ece7ee32814cbd07ef0c77df9118e5af2019c66a9340e171f1fdc35136` |

| [`1112_spec_peak_pos_trend.py`](latent_archive_sources/1112_spec_peak_pos_trend.py) | 38688 | `d30d75d67601962cc72606f7da7384a1622bf2d8e1f61cdb83cab58242e562cf` |

| [`2_spec_0_audit.json`](latent_archive_sources/2_spec_0_audit.json) | 1782 | `cae9fd07b4301aba531f5c36f5609e411714676d27926ac9c3ee44e7e23cebac` |

| [`2_spec_0_audit.py`](latent_archive_sources/2_spec_0_audit.py) | 3726 | `f36365742da34b062b4e948a0d1bd0c62dedde5e5d0c80df76e584ef628d0a97` |

| [`2_spec_10_co2_spectral_pretraining_identifiability.json`](latent_archive_sources/2_spec_10_co2_spectral_pretraining_identifiability.json) | 259878 | `84560832bfa4e56dd2437ec1e477ac2094dccf2c930d1cc78dd41cc454f0c3ed` |

| [`2_spec_10_co2_spectral_pretraining_identifiability.png`](latent_archive_sources/2_spec_10_co2_spectral_pretraining_identifiability.png) | 308438 | `bfaf1e694773ec595e5704d49ae92b6d9bf8113aa56751fee20dc7d4a261267c` |

| [`2_spec_10_spectral_pretraining_identifiability.py`](latent_archive_sources/2_spec_10_spectral_pretraining_identifiability.py) | 24657 | `e3a67993cc5a79c83ac8b08b20a62a62234f321c3c3c0efbf1826b0f9a3411fa` |

| [`2_spec_11_co2_matmcl_fusion_encoder.json`](latent_archive_sources/2_spec_11_co2_matmcl_fusion_encoder.json) | 127402 | `14cf7761c1b34b7876562d224b9f05f64ce6db282395c8b02d7f1e4dfb8947ce` |

| [`2_spec_11_co2_matmcl_fusion_encoder.png`](latent_archive_sources/2_spec_11_co2_matmcl_fusion_encoder.png) | 372843 | `1804fd8a2b943ff7a799362ec334a3a854f51031147d162c8b437042f3129870` |

| [`2_spec_11_co2_matmcl_spectral_alignment.json`](latent_archive_sources/2_spec_11_co2_matmcl_spectral_alignment.json) | 475412 | `deb475cd6115d713072f54561ac315e9a2dd3936ac753d68aab5dbb8364d0421` |

| [`2_spec_11_co2_matmcl_spectral_alignment.png`](latent_archive_sources/2_spec_11_co2_matmcl_spectral_alignment.png) | 327521 | `81f0e0ef5acae414fc10ce5126d9b62c2ad9def5f1051706524b7e92ac2492ca` |

| [`2_spec_11_matmcl_inspired_fusion_encoder.py`](latent_archive_sources/2_spec_11_matmcl_inspired_fusion_encoder.py) | 24942 | `d515027b4c7735f10a331ac1d5179b49e8f157fff6c7a2690ef3d25d41418a32` |

| [`2_spec_11_matmcl_inspired_spectral_alignment.py`](latent_archive_sources/2_spec_11_matmcl_inspired_spectral_alignment.py) | 27787 | `65c7ee0ffde495e7f9b9178ab1f4ad818ee0c3dd638acdb593798d30a9782646` |

| [`2_spec_12_co2_hierarchical_baseline_benchmark.json`](latent_archive_sources/2_spec_12_co2_hierarchical_baseline_benchmark.json) | 136969 | `843b48c33b4e7628e57903a6f7ba5561a8361397082eb71722785f7d364fe5d0` |

| [`2_spec_12_co2_hierarchical_baseline_benchmark.png`](latent_archive_sources/2_spec_12_co2_hierarchical_baseline_benchmark.png) | 390199 | `e689b4c6569d585bf063d1e493b6b9413881ff61790438036688cedd4ac1df5b` |

| [`2_spec_12_hierarchical_baseline_benchmark.py`](latent_archive_sources/2_spec_12_hierarchical_baseline_benchmark.py) | 18680 | `7708effe75d19b62afe8a474e5869c5f36238a920f01e1af8f5a9f5620b70192` |

| [`2_spec_13_co2_split_protocol_comparison.json`](latent_archive_sources/2_spec_13_co2_split_protocol_comparison.json) | 129700 | `5f4245a1eca98e3774a43b92af91da9481134aaad6dde1b7f365e0bf9dc6ff72` |

| [`2_spec_13_co2_split_protocol_comparison.png`](latent_archive_sources/2_spec_13_co2_split_protocol_comparison.png) | 356110 | `1cb5f1066804b80e12819413c2875d19a0e724fd8652fedeca8940cb6af0dc19` |

| [`2_spec_13_split_protocol_comparison.py`](latent_archive_sources/2_spec_13_split_protocol_comparison.py) | 17669 | `40b59626fe700fd1c799838905820c5e5d47d0b07d87c02c9ac92bfddab106f1` |

| [`2_spec_14_co2_low_permeability_audit.json`](latent_archive_sources/2_spec_14_co2_low_permeability_audit.json) | 169684 | `ff2a352439e5993df5c376942aff3026ac57c1d7ab5d7f014066b345337062b1` |

| [`2_spec_14_co2_low_permeability_audit.png`](latent_archive_sources/2_spec_14_co2_low_permeability_audit.png) | 353800 | `4572f430b768610ac09dbdd4639c66fdff9feed22041615d4816a20d91722f47` |

| [`2_spec_14_low_co2_failure_audit.py`](latent_archive_sources/2_spec_14_low_co2_failure_audit.py) | 27037 | `475607fe059905eac10b960db3444efed111014b653f1b689b30c86186ff7d39` |

| [`2_spec_15_co2_extreme_low_ablation.json`](latent_archive_sources/2_spec_15_co2_extreme_low_ablation.json) | 130307 | `fe09453740e433382807f224f0069fee020478b7869990d148fb837c743c0c18` |

| [`2_spec_15_co2_extreme_low_ablation.png`](latent_archive_sources/2_spec_15_co2_extreme_low_ablation.png) | 410915 | `30f150b15341851acdcde76e53bd29372dc8b0634cd168f0bf2f666592b5a864` |

| [`2_spec_15_extreme_low_co2_ablation.py`](latent_archive_sources/2_spec_15_extreme_low_co2_ablation.py) | 16557 | `b2f86303c8bf6605626ea4e7814a269352428b197e612f3188db1babc6e17127` |

| [`2_spec_16_co2_alignment_evidence.json`](latent_archive_sources/2_spec_16_co2_alignment_evidence.json) | 202888 | `a830e49050eb961038bc9c209a2bd5871dbca3b75f74f14a9689bc9deb1540a0` |

| [`2_spec_16_co2_alignment_evidence.png`](latent_archive_sources/2_spec_16_co2_alignment_evidence.png) | 286832 | `6d8c752f4ad655903670e6210d2e3faac08027b810f93f3fe38346e02f3648df` |

| [`2_spec_16_cross_modal_alignment_evidence.py`](latent_archive_sources/2_spec_16_cross_modal_alignment_evidence.py) | 24299 | `58bf0fc2f17eaec90699b5130b2e2ce2667a5dc1b6889c8b941c9474ad5e3fdc` |

| [`2_spec_17_shared_trend.json`](latent_archive_sources/2_spec_17_shared_trend.json) | 9824758 | `d457b59f256871f6afa5327e05eeca7cf256bd69f09dbe385ad41e3012a31bee` |

| [`2_spec_17_shared_trend.png`](latent_archive_sources/2_spec_17_shared_trend.png) | 421386 | `d1b5e3198e97162023ca6e11ce7d33eeb3ff176b285b728fc1370d13c8f0d6b9` |

| [`2_spec_17_shared_trend.py`](latent_archive_sources/2_spec_17_shared_trend.py) | 27244 | `b62c058618035bf7f4b7acd679efbb8da372d87fa21317f247f318082feec063` |

| [`2_spec_1_co2_reproduction.json`](latent_archive_sources/2_spec_1_co2_reproduction.json) | 14925 | `2d1b259ac9dbd5dcf64c2ca4c858595f70a0324403b1599b1c7c406ccc8112b0` |

| [`2_spec_1_co2_reproduction.png`](latent_archive_sources/2_spec_1_co2_reproduction.png) | 417096 | `1f9f12ef576d53b14e9ecb15b45ada22d7162896678272ee93ac939be7f00555` |

| [`2_spec_1_reproduce.py`](latent_archive_sources/2_spec_1_reproduce.py) | 9061 | `34192d8fa1ec80f04d8d18e5f5850d31281a273df59608be51a318e36b07af11` |

| [`2_spec_2_co2_generalization_diagnosis.json`](latent_archive_sources/2_spec_2_co2_generalization_diagnosis.json) | 42569 | `90d0880058b1f37ecf3364ce25de181e60b0b137341dc90c1e7b4abff31d88cd` |

| [`2_spec_2_co2_generalization_diagnosis.png`](latent_archive_sources/2_spec_2_co2_generalization_diagnosis.png) | 357763 | `11a3dcf0f0116d262486debbe3d046202eb2932df54134812b8bd9a15333946d` |

| [`2_spec_2_generalization_diagnosis.py`](latent_archive_sources/2_spec_2_generalization_diagnosis.py) | 15269 | `487fc9a57561503121eea78d63729518132da1afc558fa14fdd587a7371bdd18` |

| [`2_spec_2b_co2_paper_reproduction_audit.json`](latent_archive_sources/2_spec_2b_co2_paper_reproduction_audit.json) | 131225 | `eaa423558d3d1651121254c4ce284eb9b5f786a988fa15d7b2a26cddce96e944` |

| [`2_spec_2b_co2_paper_reproduction_audit.png`](latent_archive_sources/2_spec_2b_co2_paper_reproduction_audit.png) | 362687 | `7f3e29162336080a05502c96c4b08b0b1b40f9b4eef2c868c5d72e55abb4a211` |

| [`2_spec_2b_paper_reproduction_audit.py`](latent_archive_sources/2_spec_2b_paper_reproduction_audit.py) | 16176 | `bef5b59927eeaa9456b8821b32ed7a61092226691e5593ffbe2218f47b2ef0d5` |

| [`2_spec_3_co2_polymer_rep_fusion.json`](latent_archive_sources/2_spec_3_co2_polymer_rep_fusion.json) | 47474 | `17d694c5b69db4115ebfcaab8df4ab228e3781e8f5f77e3efdb6b32ea0608078` |

| [`2_spec_3_co2_polymer_rep_fusion.png`](latent_archive_sources/2_spec_3_co2_polymer_rep_fusion.png) | 314776 | `2805e501a91d7fffea0aa43dec0a79932ce3175b34651a884a77b8b0f1f02f39` |

| [`2_spec_3_polymer_rep_fusion.py`](latent_archive_sources/2_spec_3_polymer_rep_fusion.py) | 19549 | `6f83c3d6b498ffde2e030ae6b9654855a796fc3b74d1c99e6813e7a62599d8a1` |

| [`2_spec_4_co2_representation_contribution_audit.json`](latent_archive_sources/2_spec_4_co2_representation_contribution_audit.json) | 29001 | `fc1c716e5211e8533ae3da0e3e136531a56fb8dacd880db34d2be13e6c0c53b3` |

| [`2_spec_4_co2_representation_contribution_audit.png`](latent_archive_sources/2_spec_4_co2_representation_contribution_audit.png) | 315177 | `c5c107eca73eb44ba7b421dfecb8f0b4188a5551ba0c93c1e19cfba8c4e8f3e2` |

| [`2_spec_4_representation_contribution_audit.py`](latent_archive_sources/2_spec_4_representation_contribution_audit.py) | 21273 | `27e72d964c751d90b5a4714691ca1f646fb9fc67e921b2cb36fe7c7abd3c20fd` |

| [`2_spec_5_co2_spectral_information_audit.json`](latent_archive_sources/2_spec_5_co2_spectral_information_audit.json) | 32365 | `cbf297ec2149ed56a4257b96d816a6c1a1f8ff69509f57c965c28d3d425f9edb` |

| [`2_spec_5_co2_spectral_information_audit.png`](latent_archive_sources/2_spec_5_co2_spectral_information_audit.png) | 342919 | `2e6176fd9eda679e22d985fd42e0f14cdbdc4ce7cb661b6d70882cb5cc1cf15b` |

| [`2_spec_5_spectral_information_audit.py`](latent_archive_sources/2_spec_5_spectral_information_audit.py) | 17751 | `0583bd3a18b67dc78ee23e1e868f8fb946cc6eb1010c9245a55f033860ca1c5f` |

| [`2_spec_6_co2_polymer_translator_audit.json`](latent_archive_sources/2_spec_6_co2_polymer_translator_audit.json) | 133537 | `cc229b7de91f414f83c6d6b5e84049b52272ff234aa1d3d5656cbfac67233ede` |

| [`2_spec_6_co2_polymer_translator_audit.png`](latent_archive_sources/2_spec_6_co2_polymer_translator_audit.png) | 300891 | `4435c0149b9f7d6a4cb238cc1bebe1e63e4a91963a6153087e9e40e5b5f5bd63` |

| [`2_spec_6_polymer_translator_audit.py`](latent_archive_sources/2_spec_6_polymer_translator_audit.py) | 21642 | `4d3cd43987b297a5a70ee89ffc6b2b0eb12c4a2f31b3b35f91930c62fb5a2c85` |

| [`2_spec_7_co2_spectral_encoder_baseline.json`](latent_archive_sources/2_spec_7_co2_spectral_encoder_baseline.json) | 52456 | `977f7a7867f49fe8317b897a2a0577f54d03cf065a491a3187426e8db29d1ecf` |

| [`2_spec_7_co2_spectral_encoder_baseline.png`](latent_archive_sources/2_spec_7_co2_spectral_encoder_baseline.png) | 315144 | `b0dc8558678c6531d734b84985bbdfe72c1af7a2ea4cdaa6fdc7e7013567da9c` |

| [`2_spec_7_spectral_encoder_baseline.py`](latent_archive_sources/2_spec_7_spectral_encoder_baseline.py) | 22330 | `835ed6023f0bea5dbdd9f3861ebcba371704b5b6f01a26bbad520f308a6df4c6` |

| [`2_spec_8_co2_cross_modal_alignment.json`](latent_archive_sources/2_spec_8_co2_cross_modal_alignment.json) | 58079 | `4ddea633057d4b825ad2b5ee69145f6075b33d0db5e8f1ea5f64234ff4b0d575` |

| [`2_spec_8_co2_cross_modal_alignment.png`](latent_archive_sources/2_spec_8_co2_cross_modal_alignment.png) | 300226 | `2e91e35d258215cc9e19a7114ba7d16954f5f28b7642e3d5e6c652540c29c5cb` |

| [`2_spec_8_cross_modal_alignment.py`](latent_archive_sources/2_spec_8_cross_modal_alignment.py) | 21666 | `c14b15c78fb9181aad66c3f7a904fcf98a2f883731d536f9cdc973df0efe4f1f` |

| [`2_spec_9_co2_shared_residual_audit.json`](latent_archive_sources/2_spec_9_co2_shared_residual_audit.json) | 40153 | `322ba7e17bc819ccaaa459e4a8fd9d1970e1a0cbae91b30921dc71776669075b` |

| [`2_spec_9_co2_shared_residual_audit.png`](latent_archive_sources/2_spec_9_co2_shared_residual_audit.png) | 298102 | `8aaf882973d83fdd90342c57a29fc1a556c595edf94332713f3a51876ec1043c` |

| [`2_spec_9_shared_residual_audit.py`](latent_archive_sources/2_spec_9_shared_residual_audit.py) | 19711 | `c9936d637bb648f1cfc539f0f68fb5320775be523482e820a2f01e2385c145d9` |

| [`2_spec_stage0_preparation.zip`](latent_archive_sources/2_spec_stage0_preparation.zip) | 3375944 | `74f730d1623ec6cc0797fbaa0d330915b7f90f477e4de5d482a48b5bc98c3080` |

| [`2_spec_stage1_reproduction.zip`](latent_archive_sources/2_spec_stage1_reproduction.zip) | 3814007 | `3f93635680f0af43dfe30af8275d511bbd1c927a8f97bf89a62c2b5df5cad086` |

| [`4_latent_1_co2_information_audit.json`](latent_archive_sources/4_latent_1_co2_information_audit.json) | 274544 | `c2235851e8f5b9bc34f4645a799baf60e22c3649875144a6110359bac9e6c1cf` |

| [`4_latent_1_co2_information_audit.png`](latent_archive_sources/4_latent_1_co2_information_audit.png) | 551114 | `06c53cd548f68b9b8458b4e335027f206e9c9aa8964c72f9f4bb70c3f6216365` |

| [`4_latent_1_information_audit.py`](latent_archive_sources/4_latent_1_information_audit.py) | 22635 | `798c9296bc194d4638727671538b84afc6b5d31d5157fe90f7e304c613aebea7` |

| [`4_latent_2_alignment_strength_sweep.py`](latent_archive_sources/4_latent_2_alignment_strength_sweep.py) | 32836 | `15370878a28094ea34a87277d2b5d7e4339f3e9eff192352d8e8e19753fa2cb3` |

| [`4_latent_2_co2_alignment_strength_sweep.json`](latent_archive_sources/4_latent_2_co2_alignment_strength_sweep.json) | 5349149 | `f8b606e5e0a721a8151b5e8bb1bffce39b96ac1eb6c8b3a254f0440ae83d543d` |

| [`4_latent_2_co2_alignment_strength_sweep.png`](latent_archive_sources/4_latent_2_co2_alignment_strength_sweep.png) | 758299 | `9efc215f11bec5a2c063c037c6828f681fecfc75eebd472a133ee3960ee6953b` |

| [`4_latent_2b_1_co2_extended_annotation_recovery.json`](latent_archive_sources/4_latent_2b_1_co2_extended_annotation_recovery.json) | 1039482 | `38f4db3b9ca4941dd605d8a266e68cf49c923826217cb10e1c8828ffc6c774f5` |

| [`4_latent_2b_1_co2_extended_annotation_recovery.png`](latent_archive_sources/4_latent_2b_1_co2_extended_annotation_recovery.png) | 244688 | `b7a21403e41a6934cf7517276d6e14c59372cae00e5fe9e6be84562f0edc369b` |

| [`4_latent_2b_1_extended_annotation_recovery.py`](latent_archive_sources/4_latent_2b_1_extended_annotation_recovery.py) | 28604 | `362f6f5866a4473579a7d1d3e6d04d8e231938d537049f3deb1487cc5a1f2e33` |

| [`4_latent_2b_co2_structure_annotation_audit.json`](latent_archive_sources/4_latent_2b_co2_structure_annotation_audit.json) | 861595 | `9898e78b4fa36a5db5cf1ec0d5edcb2fca872936e790bab36e8c56841d2a9c42` |

| [`4_latent_2b_co2_structure_annotation_audit.png`](latent_archive_sources/4_latent_2b_co2_structure_annotation_audit.png) | 272870 | `70897aac3a7770d6394dae4217bc0977bdf9433ae86f0044f1de2c9cc8417abe` |

| [`4_latent_2b_structure_annotation_audit.py`](latent_archive_sources/4_latent_2b_structure_annotation_audit.py) | 30327 | `aa30dccd077863c017d7ec1b38d8c1003c47428974b6f4b93a7c7f88887be7d7` |

| [`4_latent_2c_co2_corrected_structure_ablation.json`](latent_archive_sources/4_latent_2c_co2_corrected_structure_ablation.json) | 26857666 | `7cd9c20d74d7feeaac8e8e7b065353011d77fadc2daa80a38f5910334506c05f` |

| [`4_latent_2c_co2_corrected_structure_ablation.png`](latent_archive_sources/4_latent_2c_co2_corrected_structure_ablation.png) | 629052 | `cdf9a1560ddb43be9b00d5f5726ebdb57e55b8df625f91daddcb9f3be2c54582` |

| [`4_latent_2c_corrected_structure_ablation.py`](latent_archive_sources/4_latent_2c_corrected_structure_ablation.py) | 30621 | `d3eee7021b6ec02ef10d8afe163ef820a982ac1513b6bd6923e8959154a6c797` |

| [`4_latent_3_co2_shared_private_decomposition.json`](latent_archive_sources/4_latent_3_co2_shared_private_decomposition.json) | 45451250 | `46909324e8c716a23aed29731b61d50399c8a06456091b37135d5dacaa06c963` |

| [`4_latent_3_co2_shared_private_decomposition.png`](latent_archive_sources/4_latent_3_co2_shared_private_decomposition.png) | 738649 | `9ef1ed4fab2b63259311408034e337b03a0f8fdce9514ba3e8921f979ecdae68` |

| [`4_latent_3_shared_private_decomposition.py`](latent_archive_sources/4_latent_3_shared_private_decomposition.py) | 27865 | `a898a87e2676b64e3d2f6b4baf326243d4cf6d5a7de402631176a6af80028419` |

| [`4_latent_3b_co2_kernel_geometry_audit.json`](latent_archive_sources/4_latent_3b_co2_kernel_geometry_audit.json) | 101086 | `24e06ec354b709a02c7f245a931c2c888a8b5a7a315325f87ded63d5b52399e5` |

| [`4_latent_3b_co2_kernel_geometry_audit.png`](latent_archive_sources/4_latent_3b_co2_kernel_geometry_audit.png) | 399489 | `5748c3b39b82f66b3f5709177b669d9cbddce689701d48e7fec9e8559ce6cac4` |

| [`4_latent_3b_kernel_geometry_audit.py`](latent_archive_sources/4_latent_3b_kernel_geometry_audit.py) | 22630 | `ebdab40e23ea829a0f54214cac29be205b46a5dc6b7f4c96badc4b3ea44da833` |

| [`4_latent_4_co2_modality_specific_metric_learning.json`](latent_archive_sources/4_latent_4_co2_modality_specific_metric_learning.json) | 39030 | `41ab8015e70d12dc71530ad0475db425f836dd7a3510f44f1e1df17788a9341d` |

| [`4_latent_4_co2_modality_specific_metric_learning.png`](latent_archive_sources/4_latent_4_co2_modality_specific_metric_learning.png) | 464111 | `0f059e69aa27bf2413c7f781deba28e34e150d736881e89a32a487bac52162ed` |

| [`4_latent_4_modality_specific_metric_learning.py`](latent_archive_sources/4_latent_4_modality_specific_metric_learning.py) | 21458 | `0930757299f9b1aa2e3da0938525757141b738cf2d080521db6ec52c1de26f18` |

| [`4_latent_4b_co2_paper_benchmark_reassessment.json`](latent_archive_sources/4_latent_4b_co2_paper_benchmark_reassessment.json) | 148477 | `5b53058df69ce719e83fe27b477e97cb412d92e80bef655135d4c9070c9404d0` |

| [`4_latent_4b_co2_paper_benchmark_reassessment.png`](latent_archive_sources/4_latent_4b_co2_paper_benchmark_reassessment.png) | 340407 | `bd2c149f9f3492d9f0d6d969e4b4a71505d15b98493bb82890326d0dad9c7c1f` |

| [`4_latent_4b_paper_benchmark_reassessment.py`](latent_archive_sources/4_latent_4b_paper_benchmark_reassessment.py) | 23472 | `8739962f0cf0a9bb5759bb0102d0a4b7c6539135e3471a7db0de5ce82863fc78` |

| [`4_latent_5_co2_local_geometry_alignment_audit.json`](latent_archive_sources/4_latent_5_co2_local_geometry_alignment_audit.json) | 78560 | `5098aa346397954017b52e13a5224aafda16dbc0e5886428789eb0b483c0415a` |

| [`4_latent_5_co2_local_geometry_alignment_audit.png`](latent_archive_sources/4_latent_5_co2_local_geometry_alignment_audit.png) | 676240 | `abda3d4c1ddc3aba46448b563937e7f02e5c74c34c3931fafe67def4f961db50` |

| [`4_latent_5_local_geometry_alignment_audit.py`](latent_archive_sources/4_latent_5_local_geometry_alignment_audit.py) | 24703 | `beb5522698892803e3fe898a9e5bf536c674c32ccf5848c9d59bb3861ec2eab7` |

| [`4_latent_5a_1_chemically_anchored_alignment.py`](latent_archive_sources/4_latent_5a_1_chemically_anchored_alignment.py) | 28042 | `b99579530d7f90a79d2d79804cf43aa9b6440c66d9402ff6f45a22ae157f150b` |

| [`4_latent_5a_1_co2_chemically_anchored_alignment.json`](latent_archive_sources/4_latent_5a_1_co2_chemically_anchored_alignment.json) | 95825 | `f07798cd442cf8600e52f30b2a4aacd1d68f51b0171cb31b50d63c47ad6d18aa` |

| [`4_latent_5a_1_co2_chemically_anchored_alignment.png`](latent_archive_sources/4_latent_5a_1_co2_chemically_anchored_alignment.png) | 346586 | `db7d7e8b7adef240c42503a563b9d1894f002d331b500a1b020c2d92674565d0` |

| [`4_latent_5a_2_co2_compact_latent_geometry_audit.json`](latent_archive_sources/4_latent_5a_2_co2_compact_latent_geometry_audit.json) | 169628 | `5dcdd588fa241574c6697c5ee55b0e679c2a328ecbfc1136694f9031afd00fcb` |

| [`4_latent_5a_2_co2_compact_latent_geometry_audit.png`](latent_archive_sources/4_latent_5a_2_co2_compact_latent_geometry_audit.png) | 401427 | `52858b02e0fea5603ea7f7e31cf2bdea4da9302d1c7507fca83b361f8e20e638` |

| [`4_latent_5a_2_compact_latent_geometry_audit.py`](latent_archive_sources/4_latent_5a_2_compact_latent_geometry_audit.py) | 25510 | `5cde567d19be38820b3e17d63c938c60547f8cc0f88d64ebeea239c6553986c0` |

| [`4_latent_5a_chemical_latent_probing.py`](latent_archive_sources/4_latent_5a_chemical_latent_probing.py) | 26210 | `ae71a7f931103a1bdbc2bb9e7fb498865097e81c57e7c3ce9e7a93726ee38c80` |

| [`4_latent_5a_co2_chemical_latent_probing.json`](latent_archive_sources/4_latent_5a_co2_chemical_latent_probing.json) | 72825 | `74e8b6568b69c8d494857d5bddbde469dc9fddd98925317db5cb60bf15b661cc` |

| [`4_latent_5a_co2_chemical_latent_probing.png`](latent_archive_sources/4_latent_5a_co2_chemical_latent_probing.png) | 328546 | `e0c74ea25bdceed5c37a6d9911fe8ec207ec288dead594c780291011af558644` |

| [`4_latent_5b_1_chemical_direction_alignment_audit.py`](latent_archive_sources/4_latent_5b_1_chemical_direction_alignment_audit.py) | 35694 | `48b3e5b5224b1e543cc83df1d0b419a30236265fe2c0f26b6930af15bfaeac92` |

| [`4_latent_5b_1_co2_chemical_direction_alignment_audit.json`](latent_archive_sources/4_latent_5b_1_co2_chemical_direction_alignment_audit.json) | 338258 | `754be7da10ef89528ec23c3f5a9b41ad6383b204e7095d0c63beb34b8027a001` |

| [`4_latent_5b_1_co2_chemical_direction_alignment_audit.png`](latent_archive_sources/4_latent_5b_1_co2_chemical_direction_alignment_audit.png) | 374294 | `cd44d031619891b8be043b9586bdaf0f3011e8402c9bce84fe5e1beea2cb3f42` |

| [`4_latent_5b_2_co2_property_relevant_shared_private_audit.json`](latent_archive_sources/4_latent_5b_2_co2_property_relevant_shared_private_audit.json) | 269066 | `f04949a0e8245d3844e32865802bbe2addd966436517ba903d0a37043947ac0f` |

| [`4_latent_5b_2_co2_property_relevant_shared_private_audit.png`](latent_archive_sources/4_latent_5b_2_co2_property_relevant_shared_private_audit.png) | 411348 | `efb824ec91a30010cc129027653be0128b3b278d9242b4b0ddbbecfe5361eeff` |

| [`4_latent_5b_2_property_relevant_shared_private_audit.py`](latent_archive_sources/4_latent_5b_2_property_relevant_shared_private_audit.py) | 37988 | `934c22959eb8410e4d5a28a6f046312295f5113c33900473aafebf588aa12413` |

| [`4_latent_6a_co2_dual_modal_semantic_probe.json`](latent_archive_sources/4_latent_6a_co2_dual_modal_semantic_probe.json) | 490260 | `c4ac6044d09ca3793c6a551c6a4831ac707538a5a6c8bb2b2e2d2a8edce2af98` |

| [`4_latent_6a_co2_dual_modal_semantic_probe.png`](latent_archive_sources/4_latent_6a_co2_dual_modal_semantic_probe.png) | 347239 | `db555bf9d954bb22a70a3d60565a2835d9c4b3ff3af6cb176f7962028dc0190c` |

| [`4_latent_6a_dual_modal_semantic_probe.py`](latent_archive_sources/4_latent_6a_dual_modal_semantic_probe.py) | 30610 | `3d5237c13aa8ef86872ea8752a3444274c6d0e1f2e8a669bdb50779157e88370` |

| [`4_latent_6b_chemical_semantic_alignment.py`](latent_archive_sources/4_latent_6b_chemical_semantic_alignment.py) | 28552 | `e910a35307d1e5855541d614e85d1a1cf3f97ae54866fb00eb15aa53cdb7c0f9` |

| [`4_latent_6b_co2_chemical_semantic_alignment.json`](latent_archive_sources/4_latent_6b_co2_chemical_semantic_alignment.json) | 773102 | `e7b21f724a5d2c372c473e8e6e59259c0e4191144dc1f490c0bcafed2c5cb60d` |

| [`4_latent_6b_co2_chemical_semantic_alignment.png`](latent_archive_sources/4_latent_6b_co2_chemical_semantic_alignment.png) | 411192 | `f6eff2b07be22c66b723a165f16ced07f2fc01de4a611b8b038ed6620ae7a1ff` |

| [`4_latent_6c_co2_cross_modal_spectral_grounding.json`](latent_archive_sources/4_latent_6c_co2_cross_modal_spectral_grounding.json) | 9762361 | `8c4cc56a115849da3e5440dca0b20a29a3d5b9c4c3b84b8499d284fac7635d55` |

| [`4_latent_6c_co2_cross_modal_spectral_grounding.png`](latent_archive_sources/4_latent_6c_co2_cross_modal_spectral_grounding.png) | 607749 | `0360ca690a368490caeb3d2040b87464a2da74b014e9e03eecfe7f638db66cad` |

| [`4_latent_6c_cross_modal_spectral_grounding.py`](latent_archive_sources/4_latent_6c_cross_modal_spectral_grounding.py) | 41412 | `877bd42c11e1e25bf9b9c518d8b67822780aceacee41c1a1902c0256a33b85ba` |

| [`4_latent_7a_2_common_specific_property_decomposition.json`](latent_archive_sources/4_latent_7a_2_common_specific_property_decomposition.json) | 300371 | `24af42d6704185c847f01181b4f7434fd862a5abf18fb45fe08787141bf6996e` |

| [`4_latent_7a_2_common_specific_property_decomposition.png`](latent_archive_sources/4_latent_7a_2_common_specific_property_decomposition.png) | 427041 | `3f2459b37e043a2a98ea456daa78e27354393c5493e1ae84bafe324469e867a8` |

| [`4_latent_7a_2_common_specific_property_decomposition.py`](latent_archive_sources/4_latent_7a_2_common_specific_property_decomposition.py) | 25838 | `68e0eeb4cbe07ec778a72f8b5cf98729dd5d08c71fff3c444d9f62ea5ae253bc` |

| [`4_latent_7a_3_information_accessibility_audit.json`](latent_archive_sources/4_latent_7a_3_information_accessibility_audit.json) | 234674 | `c217f85b2f518eed6af82813016b8b579f3d4b54fdc8022028cb60dc648864c8` |

| [`4_latent_7a_3_information_accessibility_audit.png`](latent_archive_sources/4_latent_7a_3_information_accessibility_audit.png) | 367900 | `1cd36054821c6fd740f436aab1e8e00521aeddb4c6cfd82da31c3b367b4efe25` |

| [`4_latent_7a_3_information_accessibility_audit.py`](latent_archive_sources/4_latent_7a_3_information_accessibility_audit.py) | 37081 | `ebb42e5643c5d4acc04a426aef0a9655cc7349776443e9960511eea6cf52221c` |

| [`4_latent_7a_multi_gas_task_specific_latent_sensitivity.json`](latent_archive_sources/4_latent_7a_multi_gas_task_specific_latent_sensitivity.json) | 12458024 | `f1b454f5191333eb17208b89d1585d316295686a1800f7774aaf9fe2b00da1eb` |

| [`4_latent_7a_multi_gas_task_specific_latent_sensitivity.png`](latent_archive_sources/4_latent_7a_multi_gas_task_specific_latent_sensitivity.png) | 443709 | `c584cdd8cc6c20377e09aa9ac390a36ffa8a1395c7f55c589a789c791121c9bd` |

| [`4_latent_7a_task_specific_latent_sensitivity.py`](latent_archive_sources/4_latent_7a_task_specific_latent_sensitivity.py) | 28712 | `a00c27b0735d20c1cb57d69c2006867dce192939b67ae98febd6710bf35d9d63` |

| [`4_latent_8a_spectral_residual_property_prediction.json`](latent_archive_sources/4_latent_8a_spectral_residual_property_prediction.json) | 241392 | `5fd1a8e68c3f7196e440eb732868eec10ebf8844adcee92e3664fd697317b506` |

| [`4_latent_8a_spectral_residual_property_prediction.png`](latent_archive_sources/4_latent_8a_spectral_residual_property_prediction.png) | 300755 | `ca1a3586bd2ba4a19f9d2bf9ff1a096d0bf4a93cc150ad942b6c402db879e9f8` |

| [`4_latent_8a_spectral_residual_property_prediction.py`](latent_archive_sources/4_latent_8a_spectral_residual_property_prediction.py) | 29526 | `37dd785f5ca393cbf0f83a9496d76a7d9e6eae244663a5b0e2f3eadfaf4a5bcd` |

| [`4_latent_8b_functional_group_additivity_audit.json`](latent_archive_sources/4_latent_8b_functional_group_additivity_audit.json) | 379926 | `665459826e301711c353879499b9a532afff1eeb69b839c6dcdf839a2a7fe7a8` |

| [`4_latent_8b_functional_group_additivity_audit.png`](latent_archive_sources/4_latent_8b_functional_group_additivity_audit.png) | 470793 | `cbf709bef22ca43b1798a715a8c5ead6bf978645b71cc039704da8a15dbcb565` |

| [`4_latent_8b_functional_group_additivity_audit.py`](latent_archive_sources/4_latent_8b_functional_group_additivity_audit.py) | 33361 | `725005e329e4aafda6bd5880f1613bce9437ffd61a5902f90ce643684ff4c9df` |

| [`4_latent_8c_local_chemical_environment_audit.json`](latent_archive_sources/4_latent_8c_local_chemical_environment_audit.json) | 205729 | `65786e105fd8f04a4600fe126ad5e4a8c6a153677183895964cfa1609c9bee40` |

| [`4_latent_8c_local_chemical_environment_audit.png`](latent_archive_sources/4_latent_8c_local_chemical_environment_audit.png) | 515567 | `38b6276e2f350ae62773c3599fb3c8f1dd4b9462f2ff9440c2a75d0b67e49e34` |

| [`4_latent_8c_local_chemical_environment_audit.py`](latent_archive_sources/4_latent_8c_local_chemical_environment_audit.py) | 32271 | `ddf9e2bc5ae80bdf0020df06facab8a68a6dc809d6a273dd889a667b3504895d` |

| [`4_latent_8d_spectral_provenance_heterogeneity_audit.json`](latent_archive_sources/4_latent_8d_spectral_provenance_heterogeneity_audit.json) | 953494 | `485ea9b2784ee316b209f49ddc02c4c03be78b8f4e9f4924c4e39cd9fbef037d` |

| [`4_latent_8d_spectral_provenance_heterogeneity_audit.png`](latent_archive_sources/4_latent_8d_spectral_provenance_heterogeneity_audit.png) | 404544 | `b3b7b588cd13fa8f9c2f57060c0ebd370bf758126bb0c1d372c47b42d82a49e1` |

| [`4_latent_8d_spectral_provenance_heterogeneity_audit.py`](latent_archive_sources/4_latent_8d_spectral_provenance_heterogeneity_audit.py) | 34541 | `0abc438b1363483d9d26d0fb8c98113569d7681d5d20cf542d3fba64b3904a33` |

| [`4_latent_9a_shared_private_descriptor_extraction.json`](latent_archive_sources/4_latent_9a_shared_private_descriptor_extraction.json) | 1123318 | `e1b8986ee7df7466d51bde3ad7c3a95e59ed262517869d0a731ba7d1d6a1c7f3` |

| [`4_latent_9a_shared_private_descriptor_extraction.png`](latent_archive_sources/4_latent_9a_shared_private_descriptor_extraction.png) | 402312 | `28cc0ced3b4908ce3ede477e633f460fb223e76f0430e2118a60a967ace59a1c` |

| [`4_latent_9a_shared_private_descriptor_extraction.py`](latent_archive_sources/4_latent_9a_shared_private_descriptor_extraction.py) | 27384 | `293f71dff0229b7c7e7f96109f2c063b62e3e6b01b7fef9b4933d3eb6a058ed6` |

| [`4_latent_9b_chemical_descriptor_attribution_rank_audit.json`](latent_archive_sources/4_latent_9b_chemical_descriptor_attribution_rank_audit.json) | 1661024 | `523d688d4a63aee5be935828f85b52daff518292bb4710ca832487fb9e4b577a` |

| [`4_latent_9b_chemical_descriptor_attribution_rank_audit.png`](latent_archive_sources/4_latent_9b_chemical_descriptor_attribution_rank_audit.png) | 508983 | `0568c5381566b8e38bb41479bd8c4471bf9cad88f098ecbbab1c9c7df551ef01` |

| [`4_latent_9b_chemical_descriptor_attribution_rank_audit.py`](latent_archive_sources/4_latent_9b_chemical_descriptor_attribution_rank_audit.py) | 30151 | `1f2e404e8da5523ca6760421ae92260f0a6344a1ff31f8b25cff965aa03a5734` |

| [`4_latent_9c_chemistry_guided_shared_private_descriptor_extraction.json`](latent_archive_sources/4_latent_9c_chemistry_guided_shared_private_descriptor_extraction.json) | 1175752 | `9f67de8aa8ab1199d02a5e21f73450197fc46519d369baaf906b226f78381f8b` |

| [`4_latent_9c_chemistry_guided_shared_private_descriptor_extraction.png`](latent_archive_sources/4_latent_9c_chemistry_guided_shared_private_descriptor_extraction.png) | 388401 | `c89b120cd33dfb5e571e358a0f4485e983d92f84973fd3398506f467732b2bd5` |

| [`4_latent_9c_chemistry_guided_shared_private_descriptor_extraction.py`](latent_archive_sources/4_latent_9c_chemistry_guided_shared_private_descriptor_extraction.py) | 27794 | `e85f00f52088c25871efa62ab5ee9d57543456f5c0c60734e0455daf323689c0` |

| [`4_latent_summary.md`](latent_archive_sources/4_latent_summary.md) | 10404 | `d3953fd197e6c73f491683814770257d2afaa27209ecfe09e2467ef2650e0b4c` |

| [`README_2_spec.md`](latent_archive_sources/README_2_spec.md) | 2244 | `7d6ca4b5bf6411d9717b65148bf6ec2ed43889375e35583146ef5286cb53f7d2` |


### 2026-11-20 新增源文件校验清单

| 文件 | bytes | SHA-256 |
| --- | ---: | ---: |
| [`4_latent_10a_full_private_property_utility_audit.py`](latent_archive_sources/4_latent_10a_full_private_property_utility_audit.py) | 30976 | `891c01660d4ec2642abaf7a69bd19859ce0e1e7e42c3585fe4044f4041dadfa2` |
| [`4_latent_10a_full_private_property_utility_audit.json`](latent_archive_sources/4_latent_10a_full_private_property_utility_audit.json) | 15527746 | `f5ec6cdf5aff0abd27a61e3257a4d4646cd8747fe1d3532f4a00375a8394c81a` |
| [`4_latent_10a_full_private_property_utility_audit.png`](latent_archive_sources/4_latent_10a_full_private_property_utility_audit.png) | 416420 | `0189e42d4cb3c28c28c1b79aa7e589add024adff54b0e4b8c8d43a3e29fed999` |
| [`4_latent_10b_property_relevant_private_direction_extraction.py`](latent_archive_sources/4_latent_10b_property_relevant_private_direction_extraction.py) | 40644 | `7a0b6795dfe259c37d5978da2fc15f6248573282169f90a0ab83cb7b305d58d8` |
| [`4_latent_10b_property_relevant_private_direction_extraction.json`](latent_archive_sources/4_latent_10b_property_relevant_private_direction_extraction.json) | 101511873 | `17a539bb6bf52f84d2e5e0e337d287176a3924ac11e05a07a043dc9d8f5a0986` |
| [`4_latent_10b_property_relevant_private_direction_extraction.png`](latent_archive_sources/4_latent_10b_property_relevant_private_direction_extraction.png) | 498803 | `913b388d0019b404c14806420274cb467635ad01576369b3b799bc6011e1f719` |
| [`4_latent_10c_trimodal_learnability_property_attribution.py`](latent_archive_sources/4_latent_10c_trimodal_learnability_property_attribution.py) | 46248 | `6182928150fa43b0a9ced1e1dc25ce72cd8391a671569a546d8475f5ed8be313` |
| [`4_latent_10c_trimodal_learnability_property_attribution.json`](latent_archive_sources/4_latent_10c_trimodal_learnability_property_attribution.json) | 3234497 | `c565ba001f735379f1ffdd7b9da3712dc224f0d5ea09e1807f19c975141d358d` |
| [`4_latent_10c_trimodal_learnability_property_attribution.png`](latent_archive_sources/4_latent_10c_trimodal_learnability_property_attribution.png) | 521635 | `83bef88ed97deb991009645296c9d2d84baa52a711e449422abf2516d2dd383f` |
| [`4_latent_10d_model_comparison_spectral_mapping.py`](latent_archive_sources/4_latent_10d_model_comparison_spectral_mapping.py) | 29558 | `89d098e21cebca5142c6a2723669f8648226a4ec5e9fbbc95223875ce5c1b902` |
| [`4_latent_10d_model_comparison_spectral_mapping.json`](latent_archive_sources/4_latent_10d_model_comparison_spectral_mapping.json) | 1166034 | `844f2ebd53d2ffcc6e52191e3e472926d4d96b04d611c183b4526f92073ea86d` |
| [`4_latent_10d_model_comparison_spectral_mapping.png`](latent_archive_sources/4_latent_10d_model_comparison_spectral_mapping.png) | 542982 | `95e289c97a75fa43cb8974d1e62ff9fa29b7b58d594b3c43d15d84afedcdf477` |
| [`4_latent_10e_carbonyl_shared_private_spectral_audit.py`](latent_archive_sources/4_latent_10e_carbonyl_shared_private_spectral_audit.py) | 29730 | `e1a6525e70f3c5d19d50e5550eeff4edd42be5bf7f9e1f82cd670886b715d00d` |
| [`4_latent_10e_carbonyl_shared_private_spectral_audit.json`](latent_archive_sources/4_latent_10e_carbonyl_shared_private_spectral_audit.json) | 423890 | `13b6fcecf1af647b76e587b322dedd137f051a32665cf9c223e1fc44a12ca1d1` |
| [`4_latent_10e_carbonyl_shared_private_spectral_audit.png`](latent_archive_sources/4_latent_10e_carbonyl_shared_private_spectral_audit.png) | 455489 | `dcc17016701bcc5f521eb9e4a9fa0b0cd5f9299ba214abec61075034b0a19f31` |
| [`4_latent_10f_carbonyl_spectral_fine_structure_audit.py`](latent_archive_sources/4_latent_10f_carbonyl_spectral_fine_structure_audit.py) | 31044 | `7f2ef5e9cc9a93d7112ce2786d6ab74f25630d05409c9cf9462a5aa274a66713` |
| [`4_latent_10f_carbonyl_spectral_fine_structure_audit.json`](latent_archive_sources/4_latent_10f_carbonyl_spectral_fine_structure_audit.json) | 859924 | `75b86fc6942861896097b7d6a6629dbf80447ccdfbb20dbfe094bfb5e87d159d` |
| [`4_latent_10f_carbonyl_spectral_fine_structure_audit.png`](latent_archive_sources/4_latent_10f_carbonyl_spectral_fine_structure_audit.png) | 480239 | `eb5a0625e0560c42f5f3177b3d7877700686eabd6b022065a34b22d50ea32681` |
| [`4_latent_11a_polymer_physical_information_audit.py`](latent_archive_sources/4_latent_11a_polymer_physical_information_audit.py) | 30602 | `6f06df81063ee4e17135a72b284843abc7eb340992391d44593d64fdf3de5e2d` |
| [`4_latent_11a_polymer_physical_information_audit.json`](latent_archive_sources/4_latent_11a_polymer_physical_information_audit.json) | 1217747 | `cc03bbc231d41ee8a1dce0d8103f9a18b2d3109c2dc3d19171276606bf11b0c7` |
| [`4_latent_11a_polymer_physical_information_audit.png`](latent_archive_sources/4_latent_11a_polymer_physical_information_audit.png) | 448150 | `20e87382819d807938ea340b6f3239f55b2a2937e111225cd3fe74b79062e83f` |
| [`4_latent_11b_spectral_interaction_mapping.py`](latent_archive_sources/4_latent_11b_spectral_interaction_mapping.py) | 29455 | `450faad25b0e07acf12c678196c25b6e1c7a21c385837608c0e54c44892b5a3e` |
| [`4_latent_11b_spectral_interaction_mapping.json`](latent_archive_sources/4_latent_11b_spectral_interaction_mapping.json) | 541353 | `8723e569c5ee5e90873935cad9eb0dd65dae2451028ba1509b913cd2fc405343` |
| [`4_latent_11b_spectral_interaction_mapping.png`](latent_archive_sources/4_latent_11b_spectral_interaction_mapping.png) | 473278 | `9a8991715387008a33d9da7974472e8cc5607f89f87a6da20170aee0bad4c93a` |
| [`4_latent_11c_matched_polymer_latent_change_audit.py`](latent_archive_sources/4_latent_11c_matched_polymer_latent_change_audit.py) | 36810 | `5b3fedb8e65ae4399153f39733321bda481f96fcd7d55d6800d99b5e6e98dbd5` |
| [`4_latent_11c_matched_polymer_latent_change_audit.json`](latent_archive_sources/4_latent_11c_matched_polymer_latent_change_audit.json) | 5737347 | `52db82c620645d2b224d3349ffbc018c9140f2fb4134145b9f75d28ad509a407` |
| [`4_latent_11c_matched_polymer_latent_change_audit.png`](latent_archive_sources/4_latent_11c_matched_polymer_latent_change_audit.png) | 1302983 | `fa0ebc6cea7f9dc2867c6993411b10cd07d550504b0add0467d3c212c74163a6` |
| [`4_latent_11d_matched_polymer_property_delta_learning.py`](latent_archive_sources/4_latent_11d_matched_polymer_property_delta_learning.py) | 29549 | `db3b383bbd1ed3db3594ab1905bf75bd62131093f8c9c020c29f5c7f14414d85` |
| [`4_latent_11d_matched_polymer_property_delta_learning.json`](latent_archive_sources/4_latent_11d_matched_polymer_property_delta_learning.json) | 551357 | `7b3060b5c404f2f39513eb4c5cba496cb8c5c8b6de4e69b6e046e81653534544` |
| [`4_latent_11d_matched_polymer_property_delta_learning.png`](latent_archive_sources/4_latent_11d_matched_polymer_property_delta_learning.png) | 570865 | `7c4aa0085868d52a95e99884d985325e8056992277cce61da5bf9c6f44bd2843` |
| [`4_latent_11e_polymer_task_specific_finetuning.py`](latent_archive_sources/4_latent_11e_polymer_task_specific_finetuning.py) | 30494 | `0104a3a4d5ed76c870427f10a03fb6992dd9afd754de8daf132db5549126664a` |
| [`4_latent_11e_polymer_task_specific_finetuning.json`](latent_archive_sources/4_latent_11e_polymer_task_specific_finetuning.json) | 751828 | `62cfd9df878376bd188aecd3551694b07e171879397d09b6a9a2e8945df83555` |
| [`4_latent_11e_polymer_task_specific_finetuning.png`](latent_archive_sources/4_latent_11e_polymer_task_specific_finetuning.png) | 520887 | `535c166bea90a56ccb21c807f80fa17462c5017f8fed141facee5357f8ab2e53` |

新归档中11a原始上传的 `(1)` 后缀仅在归档路径中消除，文件内容不改变。历史10a、10b大 JSON保留原始数据，以ZIP压缩；其大小不代表后续代码输出约定。所有新增实验采用提供的实际结果JSON/PNG/Python，未重跑。历史聊天中的补算/近似另有标记。

### 2026-11-22 新增实测源文件校验清单（12c–13d）

以下为本次工作环境中可读取的原始文件校验值；用户本地请按已运行输出保留原文件。

| 文件（相对项目根目录） | 大小（bytes） | SHA-256 |
|---|---:|---|
| [`4_latent_12c_nonlinear_entanglement_metric_learning.py`](4_latent_12c_nonlinear_entanglement_metric_learning.py) | 26,503 | `649025d5df0da12210990d39039c174e6cbfbcd516a6be61adf7b1e672809477` |
| [`4_latent_12c_nonlinear_entanglement_metric_learning.json`](4_latent_12c_outputs/4_latent_12c_nonlinear_entanglement_metric_learning.json) | 1,144,267 | `47162f95b52d214bc3528be08adcb310ba1b8bfad213e3184a93d2b918a11016` |
| [`4_latent_12c_nonlinear_entanglement_metric_learning.png`](4_latent_12c_outputs/4_latent_12c_nonlinear_entanglement_metric_learning.png) | 526,246 | `85ebc39b0e00ce3f5204f6f5ffa26ccafafd35e9160acbba4864ab89535957a6` |
| [`4_latent_12d_mechanistic_negative_transfer_audit.py`](4_latent_12d_mechanistic_negative_transfer_audit.py) | 31,102 | `bbfe6b269449a7de9406c5b9bc880f2b7d94673f70d33723d76e1fe747fcda07` |
| [`4_latent_12d_mechanistic_negative_transfer_audit.json`](4_latent_12d_outputs/4_latent_12d_mechanistic_negative_transfer_audit.json) | 288,365 | `ce1089ed1ad4c1f100a4e1f3c6eefd5926f91b926905e4963542450f82de3bf3` |
| [`4_latent_12d_mechanistic_negative_transfer_audit.png`](4_latent_12d_outputs/4_latent_12d_mechanistic_negative_transfer_audit.png) | 472,868 | `02b5f75bc1caa1efa0798f98898d473ee9cd1201161e04094228e2d5899a1f36` |
| [`4_latent_12e_multimodal_composability_audit.py`](4_latent_12e_multimodal_composability_audit.py) | 33,806 | `c626050d742d05c973f629956a270df7162943f113d889c5d40b472b2c32071d` |
| [`4_latent_12e_multimodal_composability_audit.json`](4_latent_12e_outputs/4_latent_12e_multimodal_composability_audit.json) | 190,248 | `2fbefa0f8b827212c236220735a72fed809937684fae9abe831ad87c17f57410` |
| [`4_latent_12e_multimodal_composability_audit.png`](4_latent_12e_outputs/4_latent_12e_multimodal_composability_audit.png) | 498,960 | `d7c4e0de1401b43ca4b30a8bbdb0b3c5bb827c3ea16f5a4b189626b9784be820` |
| [`4_latent_13a_polymer_identification_audit.py`](4_latent_13a_polymer_identification_audit.py) | 32,793 | `8ecf06e70e2ff5a4996fa62045df2895b9ba003040a8329d72286933cc941c78` |
| [`4_latent_13a_polymer_identification_audit.json`](4_latent_13a_outputs/4_latent_13a_polymer_identification_audit.json) | 213,982 | `2d7056f42b4b66bc307f80f3e1b88f8d2f2dd28819c0bf0a05d46c54e9d1200d` |
| [`4_latent_13a_polymer_identification_audit.png`](4_latent_13a_outputs/4_latent_13a_polymer_identification_audit.png) | 422,334 | `4b7602dc0f0ec1bcd0e90a4d23278b412cd0dd3819d60a3013dacbb87747af41` |
| [`4_latent_13b_identity_property_gap_audit.py`](4_latent_13b_identity_property_gap_audit.py) | 40,238 | `1c034fce20486ee7db524a1c6a57d0bd5ca690afe39402fe7fd99fa1895e92f5` |
| [`4_latent_13b_identity_property_gap_audit.json`](4_latent_13b_outputs/4_latent_13b_identity_property_gap_audit.json) | 106,769 | `204a65129247c045e89e1551e3897fed95f1dd88fc7c0f235211d683172be567` |
| [`4_latent_13b_identity_property_gap_audit.png`](4_latent_13b_outputs/4_latent_13b_identity_property_gap_audit.png) | 535,061 | `3b03e796d134cf34cea548dd0585c58977b413bf81eea3f5bdf9bc9bead7fbbb` |
| [`4_latent_13c_spectral_property_cliffs_audit.py`](4_latent_13c_spectral_property_cliffs_audit.py) | 45,360 | `18b6cccd8fc710a96aca6901e290138f1b024747a49fc65ad07e6f3aa20f98e9` |
| [`4_latent_13c_spectral_property_cliffs_audit.json`](4_latent_13c_outputs/4_latent_13c_spectral_property_cliffs_audit.json) | 157,074 | `e1569d2cd215e5e71ac39410f3d53aaa040aa6f19baead67790577830659a3d3` |
| [`4_latent_13c_spectral_property_cliffs_audit.png`](4_latent_13c_outputs/4_latent_13c_spectral_property_cliffs_audit.png) | 587,549 | `66bb3ece59423b117325193daf4c8e1286d3e27a0f62bc3795304665e0512365` |
| [`4_latent_13d_identity_property_spectral_information_audit.py`](4_latent_13d_identity_property_spectral_information_audit.py) | 30,047 | `a9e02ada3739f604e5e2d131b6609e8a5a3d1f2108e7d1aff32d536c392930dc` |
| [`4_latent_13d_identity_property_spectral_information_audit.json`](4_latent_13d_outputs/4_latent_13d_identity_property_spectral_information_audit.json) | 159,051 | `a0f707bc39fedc3aa4570a81aa8e0a932aaae38da371cafa6176460b9427b89a` |
| [`4_latent_13d_identity_property_spectral_information_audit.png`](4_latent_13d_outputs/4_latent_13d_identity_property_spectral_information_audit.png) | 478,341 | `81bd926b2bd9b24862e7fad344fc3a37088aa793b2737d5a74246504f367bb97` |


### 2026-11-26 新增实测源文件校验清单（13e–15c）

以下哈希来自本次可读取文件（原始结果JSON而非合成自检输出）。13e、14a、14b的原PNG未找回，仅保留项目约定相对链接；14a脚本在取回时文件名含 `_2`，链接使用项目原名，哈希对应取回版本，不能保证是本地最终版。未重新运行实验。

| 文件（相对项目根目录） | 大小（bytes） | SHA-256 |
| --- | --- | --- |
| [`4_latent_13e_recoverable_residual_spectral_information_audit.py`](4_latent_13e_recoverable_residual_spectral_information_audit.py) | 32,484 | `b53bc9199cd18b9c283283c6da77acb3113c84a1163d556265cac431dcb8cead` |
| [`4_latent_13e_recoverable_residual_spectral_information_audit.json`](4_latent_13e_outputs/4_latent_13e_recoverable_residual_spectral_information_audit.json) | 173,182 | `47a079e39956880c1620f77a152c9645ec47461750e9d61cc990c1cc84cce4f6` |
| `4_latent_13e_recoverable_residual_spectral_information_audit.png` | 未找回 | — |
| [`4_latent_14a_shared_unique_ftir_recoverability_audit.py`](4_latent_14a_shared_unique_ftir_recoverability_audit.py) | 33,227 | `58a557ac2d88df747c4b9893b46076feefe2aa718e8d63d71ba19f0443951027` |
| [`4_latent_14a_shared_unique_ftir_recoverability_audit.json`](4_latent_14a_outputs/4_latent_14a_shared_unique_ftir_recoverability_audit.json) | 47,871 | `aaae5ee2951cb0ce4af51b47ac2a75cd415458d820ecc1e8247b07cfc6400191` |
| `4_latent_14a_shared_unique_ftir_recoverability_audit.png` | 未找回 | — |
| [`4_latent_14b_functional_group_count_control_audit.py`](4_latent_14b_functional_group_count_control_audit.py) | 30,235 | `2fb98080ce17b5db3185eb1f078e8fd9876b85cc3a2ad6a569453bed7b0913f9` |
| [`4_latent_14b_functional_group_count_control_audit.json`](4_latent_14b_outputs/4_latent_14b_functional_group_count_control_audit.json) | 52,640 | `8973cfb83426681f54906bbf355d2b59736cf5d00a82c69c699959b477b02719` |
| `4_latent_14b_functional_group_count_control_audit.png` | 未找回 | — |
| [`4_latent_14c_polymer_label_permutation.py`](4_latent_14c_polymer_label_permutation.py) | 26,502 | `7defe591b7f9b89bdb5aeb4eebf452b2c0014dfa825345e595631bc6d2fd67be` |
| [`4_latent_14c_polymer_label_permutation.json`](4_latent_14c_outputs/4_latent_14c_polymer_label_permutation.json) | 170,936 | `6f9695be9ba292dfb1fe2621322c6dd8bd802e13d1b948c8eb5bf9699ee4a5ae` |
| [`4_latent_14c_polymer_label_permutation.png`](4_latent_14c_outputs/4_latent_14c_polymer_label_permutation.png) | 359,568 | `ae3da6daccc83798e4cf8a173d3e1e5d09301ba64a42470efccdb589036c0991` |
| [`4_latent_14d_property_relevant_ftir_windows.py`](4_latent_14d_property_relevant_ftir_windows.py) | 34,671 | `b156a24d0fbf01703f69db29f71d9a80c4cdbd92188b83f4b56ba401746fe396` |
| [`4_latent_14d_property_relevant_ftir_windows.json`](4_latent_14d_outputs/4_latent_14d_property_relevant_ftir_windows.json) | 35,585 | `a66c7a4e36f7a2c34ff49e0ee9dc57bc7f5e14425e2262decf3d45797af576ff` |
| [`4_latent_14d_property_relevant_ftir_windows.png`](4_latent_14d_outputs/4_latent_14d_property_relevant_ftir_windows.png) | 489,109 | `3aa36f9987e3ff63b24c06c6d5db17f6b825b57bab74104d487d329bc961f1f8` |
| [`4_latent_14e_virtual_descriptor_discovery.py`](4_latent_14e_virtual_descriptor_discovery.py) | 41,965 | `66de42b254ed765a9d606733b80d9eadc1bb5a63b9b0b51027ca179c8cf79904` |
| [`4_latent_14e_virtual_descriptor_discovery.json`](4_latent_14e_outputs/4_latent_14e_virtual_descriptor_discovery.json) | 70,247 | `82ca15f09a46dce22d850916d80c6265724e4ffb95bc7e098751a4271ee14810` |
| [`4_latent_14e_virtual_descriptor_discovery.png`](4_latent_14e_outputs/4_latent_14e_virtual_descriptor_discovery.png) | 514,836 | `e670bc4572f5832d798c3119af93158995430e3bbedc64f64ced3490ed15dad2` |
| [`4_latent_14f_residual_learnability_audit.py`](4_latent_14f_residual_learnability_audit.py) | 17,774 | `e845e6b96f30ca6ec0df861d6a8464301f4b6f32712fb2fdc1297b0bcb4e7330` |
| [`4_latent_14f_residual_learnability_audit.json`](4_latent_14f_outputs/4_latent_14f_residual_learnability_audit.json) | 161,220 | `8526485a1a1819b4d4d1018b36a49a78afbf6e3e7dbfdd581c03e1cdee8545a1` |
| [`4_latent_14f_residual_learnability_audit.png`](4_latent_14f_outputs/4_latent_14f_residual_learnability_audit.png) | 545,110 | `071d22cf63b726c91a5bf5f1a9eab98bc68b56007734effa67538db60d8dc959` |
| [`4_latent_14g_residual_chemical_interpretation.py`](4_latent_14g_residual_chemical_interpretation.py) | 18,256 | `8c5b820cf51916a9198431cb365ac8e7a09c095542fdc61644564f0341eae1ae` |
| [`4_latent_14g_residual_chemical_interpretation.json`](4_latent_14g_outputs/4_latent_14g_residual_chemical_interpretation.json) | 366,860 | `746cff3689eb04f51c8169b61c4048fd178216669e0b80818ec858a2675f8c45` |
| [`4_latent_14g_residual_chemical_interpretation.png`](4_latent_14g_outputs/4_latent_14g_residual_chemical_interpretation.png) | 477,567 | `b3d47755585e0f31a762bc1499dced194e4c07a2ea0bd8b07cf9b8e15a4cb5e6` |
| [`4_latent_14h_ftir_artifact_sensitivity_audit.py`](4_latent_14h_ftir_artifact_sensitivity_audit.py) | 17,642 | `ef6d63da97a6543c80e8861c249b915e532332aa17c9732faafda011ee316c41` |
| [`4_latent_14h_ftir_artifact_sensitivity_audit.json`](4_latent_14h_outputs/4_latent_14h_ftir_artifact_sensitivity_audit.json) | 254,899 | `474deb0963be2664877e9e354b11de1dc4cde333894b1f23ebcbe80a006748e8` |
| [`4_latent_14h_ftir_artifact_sensitivity_audit.png`](4_latent_14h_outputs/4_latent_14h_ftir_artifact_sensitivity_audit.png) | 589,915 | `6f16450034e9726fc6bd7a576742745e7a7e7c166ae212a2e4a95246580ec4aa` |
| [`4_latent_15a_property_optimal_virtual_latent_space.py`](4_latent_15a_property_optimal_virtual_latent_space.py) | 17,884 | `9ffa32b7af7a4f0163ae324526eb6b7e0f74d5865f9eedfd8a02ac971cb598d8` |
| [`4_latent_15a_property_optimal_virtual_latent_space.json`](4_latent_15a_outputs/4_latent_15a_property_optimal_virtual_latent_space.json) | 7,036,099 | `3604ed9106bfc82221f6539a1241d438f585d1656662e8b9f90c22ee1070ab5f` |
| [`4_latent_15a_property_optimal_virtual_latent_space.png`](4_latent_15a_outputs/4_latent_15a_property_optimal_virtual_latent_space.png) | 549,012 | `16fe0cadba4b5630c60e08c4422998e1a18d967adc9d1d0b82915a5404feaf48` |
| [`4_latent_15b_minimum_virtual_deformation.py`](4_latent_15b_minimum_virtual_deformation.py) | 17,465 | `06be1d0e83b458ce7568b38cd93b4c187d05fc94bd5d4c5587b72c0d7aad92d2` |
| [`4_latent_15b_minimum_virtual_deformation.json`](4_latent_15b_outputs/4_latent_15b_minimum_virtual_deformation.json) | 463,366 | `c8ec5bb6113efa518b801fbde0459790ad7bb4c7becda91d1cdc418a3089dfd7` |
| [`4_latent_15b_minimum_virtual_deformation.png`](4_latent_15b_outputs/4_latent_15b_minimum_virtual_deformation.png) | 477,333 | `600a2ee25c2c9471677b28df644f03fae5315bdce78b93ad4b1021d56e75dc0a` |
| [`4_latent_15c_nonlinear_virtual_deformation.py`](4_latent_15c_nonlinear_virtual_deformation.py) | 16,714 | `62a62f1ae501a54246ae648341cb83602ac5e7fa78f34ca640199deac273f981` |
| [`4_latent_15c_nonlinear_virtual_deformation.json`](4_latent_15c_outputs/4_latent_15c_nonlinear_virtual_deformation.json) | 7,379,656 | `341de4e5edb4a8747dbcfa42d895995a5beceee057488c2ddc8fb47aeaf409c3` |
| [`4_latent_15c_nonlinear_virtual_deformation.png`](4_latent_15c_outputs/4_latent_15c_nonlinear_virtual_deformation.png) | 360,431 | `a4321582147645f240d73a1d9f4325c1f9c3d087bda7d7be9ae45d2a301320bf` |


### 2026-11-28 新增实测源文件校验清单（16a–18b）

以下为实际工作环境中取回的文件名与SHA-256；上传后缀不是本地项目路径。17e/18b修订版映射至正文原名路径，旧版需用户另行保存；16b无真实结果文件。脚本哈希仅证明本次取回版本，不能证明与每个历史运行完全相同。

| 上传文件名 | 版本说明 | bytes | SHA-256 |
| --- | --- | --- | --- |
| `4_latent_16a_pairwise_difference_regression.json` | 取回版本 | 685,503 | `5891c9c7b8084935775249857043e46c1185d7d5c48c2a28c49feaf10f5d4f72` |
| `4_latent_16a_pairwise_difference_regression.png` | 取回版本 | 450,688 | `c67463ce56aaa0e45ee681933454bee6ddd38c4380bce48c917d365372ac289d` |
| `4_latent_16a_pairwise_difference_regression.py` | 取回版本 | 26,226 | `ad7cb2a53f060790d8513dcd6c4cd9343f48cfb9ebf8f4ecd8b2e19879f519fa` |
| `4_latent_16b_tabpfn_benchmark.py` | 取回版本 | 18,654 | `c042dc7b4e18ffd22e4b99b209c4d4dfbcc85d645078f1803e948091ffc56975` |
| `4_latent_16c_local_retrieval_regression.json` | 取回版本 | 2,779,280 | `2506f8114e300b4d738d1314ab07539942b068591a3e2f85a24037f948aa94cf` |
| `4_latent_16c_local_retrieval_regression.png` | 取回版本 | 478,313 | `e51113bacf444d4bd4a344e15aee62d2031eb7f6a69943b44a4925ce957b2dd6` |
| `4_latent_16c_local_retrieval_regression.py` | 取回版本 | 22,315 | `ac0dfc590ab90bc71a8fed880bf00ba1ad727c84c2387d1488a7b55263913a83` |
| `4_latent_17a_oligomer_conformer_generation.json` | 取回版本 | 2,874,396 | `a90b5d6c43a913611879cabd1dbc062469fcd1e759a9153dda8e0be9397e13a7` |
| `4_latent_17a_oligomer_conformer_generation.png` | 取回版本 | 411,034 | `ceb81e7a85b71729f10c0e7fd10c35d3d7d267fb6efc1bc607772912474e3843` |
| `4_latent_17a_oligomer_conformer_generation.py` | 取回版本 | 20,087 | `bcf8ab6d1825bf63cd42fea51129eb3e4e565a5d2aa62c21f6f27db04bf3a328` |
| `4_latent_17b_chain_geometry_flexibility.json` | 取回版本 | 1,120,194 | `6acac8d5e27079d7a5aab815ad05094c9b97685bf73b4481db5ba4f7ff3c5a55` |
| `4_latent_17b_chain_geometry_flexibility.png` | 取回版本 | 499,793 | `e1ad4a0ca064d52669d7acdd5d8743df37552d20b1ff2ca795195b78ac2d1665` |
| `4_latent_17b_chain_geometry_flexibility.py` | 取回版本 | 22,179 | `00cb2c8edf8c62098a48218de15a6e8c684748f6f179d7826b9ae9f87d61e868` |
| `4_latent_17c_multiscale_topology.json` | 取回版本 | 1,729,699 | `45801450c61194c34be487122c886ec83048b6d57bce03ea860cb0a737866cc0` |
| `4_latent_17c_multiscale_topology.png` | 取回版本 | 512,370 | `9bd7b92509db1e35f7a0f970c19b1eba266b9af2435db63a060baafa1b7593a6` |
| `4_latent_17c_multiscale_topology.py` | 取回版本 | 17,259 | `3c5b565749caf25b0d0f52da58d4a227e39db3e62f01da668e6ff5ef01520331` |
| `4_latent_17d_conformer_recovery.json` | 取回版本 | 3,790,141 | `37fff917ea9a329c1aa90e78179bbdd2e381bab2e383edd4a41b383357df6174` |
| `4_latent_17d_conformer_recovery.png` | 取回版本 | 422,896 | `876302a0618f2114beccfc21155ec36bd68aad19f31df8024f5f9bcf957ca7fc` |
| `4_latent_17d_conformer_recovery.py` | 取回版本 | 16,291 | `67a0b42e3e512af3fef3fd8461505981e8ca74c5c01b32701f7379c509d78677` |
| `4_latent_17e_recovered_chain_benchmark(1).json` | 修复版（项目原名） | 3,290,481 | `49194e6956d8399e653ca1f98e665ca628d0ce7ae1d06f65a6aa899572ff0157` |
| `4_latent_17e_recovered_chain_benchmark(1).png` | 修复版（项目原名） | 456,657 | `a07fd4b52d5f5f39bad7ccd8827216b891019af4c6662633f77fd4ba1c2cf555` |
| `4_latent_17e_recovered_chain_benchmark.json` | 初版（作废） | 2,500,728 | `07fb7ef28f0056124ae310d1c184ff0f0447048371a7cd5fcf95e988ec14c238` |
| `4_latent_17e_recovered_chain_benchmark.png` | 初版（作废） | 456,117 | `e76ce37c010849c14419e8c557a6ca441776d90a43a2aa4b29be00d22a1f59f2` |
| `4_latent_17e_recovered_chain_benchmark.py` | 取回版本 | 18,378 | `3dbaeb555632a6c0bb0475f22df40b5d64ade7b34848f02bca7c402f6f240c1d` |
| `4_latent_18a_chain_ftir_backmapping.json` | 取回版本 | 291,865 | `45cc61ac1c60063dcc39b2b65c42caf72426df96004d838e543087c994ffec85` |
| `4_latent_18a_chain_ftir_backmapping.png` | 取回版本 | 673,647 | `7f3e0aa88d82eb30da31a22aa6f20bb80c8129473e8a255c0412d94a17ff306f` |
| `4_latent_18a_chain_ftir_backmapping.py` | 取回版本 | 17,896 | `ccf7f4d29523bb4a106c1a98987f08ea0ab8993bf0d39519ec97b16b59200849` |
| `4_latent_18b_ordinal_multimodal_learning(1).json` | 第二版（项目原名） | 1,949,797 | `d490ec5bda8815702f36dc559a2625c017afe04cf16275567ec022ef54b07d74` |
| `4_latent_18b_ordinal_multimodal_learning(1).png` | 第二版（项目原名） | 560,398 | `032a9c3e2e1458e1a6fd315d00d43fcd3cb4cf6cf4a35f6c6e36556195a42801` |
| `4_latent_18b_ordinal_multimodal_learning.json` | 第一版（历史备份） | 927,330 | `b540ee1dac5f6476cb45a418a6b52568a38ead69241ec2b6d73e405d67c0c9bb` |
| `4_latent_18b_ordinal_multimodal_learning.png` | 第一版（历史备份） | 547,220 | `0e60a9406025442ab8c6d37bddedfa9a763c18c4b0ad54b2becb1199eb27b85a` |
| `4_latent_18b_ordinal_multimodal_learning.py` | 取回版本 | 27,617 | `e392f7ab5cc6547313b89795d74bf5c017de832460c4e437a21de167eca223f4` |


### 2026-12-01 新增源文件核验清单（19i–21c2）

本次实际可读取的原始文件，上传路径/版本后缀可能与项目输出路径不同；仅记录确实存在的文件字节和SHA-256。正文19i–20的PNG链接是历史命名约定，未重新取得图文件；同号20d分支和20c历史脚本的独立版本需在本地核对。

| 实际文件（本次工作区相对路径） | bytes | SHA-256 |
|---|---:|---|
| `21a_optimized/4_latent_21a_calculated_ftir_descriptor_learnability.png` | 2,074,412 | `43bb7ebf83463247e7452ce8f63a195b2a5cad33d75a41867bafdf68386ec3ef` |
| `4_latent_21a_calculated_ftir_descriptor_learnability(2).png` | 562,080 | `abd3cdaec6cab2ed84ed7c7acf68acaf444724f35368c2b3499513c6845a70c7` |
| `4_latent_21a_calculated_ftir_descriptor_learnability.json` | 2,197,527 | `fc43c555341a34b0496f09a41efffb676f5a4b81ff5a7606d53c8cf0b4aad830` |
| `4_latent_21a_calculated_ftir_descriptor_learnability.png` | 629,525 | `0cbd7e686dbf4e48c59e0ffc1d041d69cedb6159a762c848347b1181a37cc193` |
| `4_latent_21a_calculated_ftir_descriptor_learnability.py` | 35,106 | `b5e016d1c13acf8e3399d879f4227cc635cd5d24aa20ec79755ef192fc04d30c` |
| `4_latent_21b1_controlled_chemical_pair_audit.json` | 1,117,976 | `a638dbae440fa4ff225f2ad26521f61bd3746eef076558b8dcb638d74940d685` |
| `4_latent_21b1_controlled_chemical_pair_audit.png` | 263,803 | `b9de34cf68b2075ca6d82640951a262531f649b96b415effe68d70ceee4a9337` |
| `4_latent_21b1_controlled_chemical_pair_audit.py` | 25,814 | `7012480e1ce68adb4f547eea2ce7c57283ab4163f31a25eafa3da5b4164af9e7` |
| `4_latent_21b2_chemical_response_consistency_audit.json` | 173,715 | `a0f9b4d9c33a5e9a7c79233fa633bb342400ef201fb8f27a296e1014bc821e89` |
| `4_latent_21b2_chemical_response_consistency_audit.png` | 725,483 | `c7ee30cbd8cefd519d0976c729432f13984e89b04efc5cdf4f5857ce1cd56905` |
| `4_latent_21b2_chemical_response_consistency_audit.py` | 21,849 | `7591f40869d91dc20f3d9b789a9d4f3f41cb0fe19b27908da316f896002fa10b` |
| `4_latent_21b3_branching_spectral_validation.json` | 175,738 | `74e47fefc56966008620f89992e1c30722839c62d1756f2f57b3d9f55334abe8` |
| `4_latent_21b3_branching_spectral_validation.png` | 837,665 | `30abfb14de52f6f25e5b9c5c6d70b6403999d4aea5efaabff5a4f5f61b9bc310` |
| `4_latent_21b3_branching_spectral_validation.py` | 19,280 | `e5be63c174179d9be1361b73e66f4813d5b5ae5b27b232c157b70e2fd5325d74` |
| `4_latent_21b_intensity_shape_substitution_audit.json` | 1,092,645 | `c1b13e6e963cdcf5eab70aead25d8e3c27925b6e6cca292e7fb85c5540a31f6a` |
| `4_latent_21b_intensity_shape_substitution_audit.png` | 472,996 | `67e5e1b7a09435907872fac30c3865a66c76fde9b7c64e3aade4687e7e249eb6` |
| `4_latent_21b_intensity_shape_substitution_audit.py` | 32,769 | `ae6b089f0d76951c6c0da7f9bb5d1efd290a5cc3bb8edf9ac03cdd1ea27a6a89` |
| `4_latent_21c1_chemical_edit_localization_audit(1).json` | 479,628 | `624cffda23920be2c8c23e7ebf6462848e3a1e82ae2faca9e516ef9b35667c37` |
| `4_latent_21c1_chemical_edit_localization_audit(1).png` | 274,667 | `44a63e6255a11f1ba2a8f3a9f14e1def92fc66645c46297e55d70876adf424ae` |
| `4_latent_21c1_chemical_edit_localization_audit.py` | 23,176 | `3e2bb722d5130626753e838b916a467428bf3f0331979e5b3b6b84ce5ae30c23` |
| `4_latent_21c2_experimental_differential_ftir_audit.json` | 5,042,087 | `e5f941d7809ae60972626f2ea2071928ed5e8b038dbd1c3f37d804c889a7c135` |
| `4_latent_21c2_experimental_differential_ftir_audit.png` | 769,793 | `4caafb9d4b7af744606223ee75acd5645fea845f319b198ab85542af29199dfd` |
| `4_latent_21c2_experimental_differential_ftir_audit.py` | 29,579 | `62468bbb05fe1b92aaeb08442270b56de8599ec21365fe01e5e3c3759556e80b` |
| `files/4_latent_19i_chain_recoverable_residual_audit.json` | 745,654 | `357c4a52cad746c832c8458b7c00057df850912a2e0a1a0c569ec026aec7b262` |
| `files/4_latent_19i_chain_recoverable_residual_audit.py` | 42,688 | `feded402de69d4e69c57d4889e65a17f0c0c56d82ccb020bd4db9884e672d5b4` |
| `files/4_latent_20a2_spectral_preprocessing_and_peak_reliability_audit.json` | 1,649,593 | `303de315d9c477654c2c5e80bca9b05cd5830f347a747b06ef90d854b60aabaf` |
| `files/4_latent_20a2_spectral_preprocessing_and_peak_reliability_audit.py` | 21,992 | `aa0484ef52b42717d0fad5353f92c672f66c7e5805f6422fdcdb9f3481706466` |
| `files/4_latent_20a_raw_ftir_feature_extraction_audit.json` | 4,185,239 | `3b38a29fa31bdb625e6126236295140a65cf2e86492841a081a432f76750a3bf` |
| `files/4_latent_20a_raw_ftir_feature_extraction_audit.py` | 24,049 | `4a62721e2f486742ee4597d68ea080506e679d4f8a0912ebfa029fd6909d0e7f` |
| `files/4_latent_20a_raw_ftir_feature_extraction_audit_2.json` | 4,185,239 | `3b38a29fa31bdb625e6126236295140a65cf2e86492841a081a432f76750a3bf` |
| `files/4_latent_20b_raw_spectral_feature_backmapping.json` | 2,603,875 | `683079dce69216dbc4a5fe9a519bdd29ae8b4166f94289c609e8a66f133077e2` |
| `files/4_latent_20c_chain_to_peak_descriptor_backmapping.py` | 21,649 | `4f3222e56e6271e3ba4baab3caf2c94bd1d6f893ff583ced9ba0887f59cb917b` |
| `files/4_latent_20c_pairwise_structural_spectral_similarity.json` | 4,533,564 | `9900fdeda09231fe0d1705879f293874aa814a1ba428024b3b6c04b9c286ba70` |
| `files/4_latent_20d_fine_grained_ftir_kernel_fusion.json` | 2,089,666 | `d9b97c95a4135b0e7f2a459c166d7deb57184fd8676015340319ae64fca2367f` |
| `files/4_latent_20d_fine_grained_ftir_kernel_fusion.py` | 24,456 | `1c04921669369f3fa184cdb8832cd5ea222c94f9f8bdeb9b464ecd04a7cd29a0` |
| `files/4_latent_20d_functional_group_conformational_attribution.json` | 160,357 | `eed0cc790182344228b2e101d9a2143a1dfe3e30d8e2633314131bbbd39fdcdb` |
| `tmp_visual.png` | 185,987 | `e92433412b1a3dc3386890779afb898b64e301c014ed5c68a37aed0d5b5fe789` |
