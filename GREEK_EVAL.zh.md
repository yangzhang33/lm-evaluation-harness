# 希腊语评测套件

> English version: [`GREEK_EVAL.md`](GREEK_EVAL.md) · 一页速查（任务表 + 命令）：[`GREEK_BENCHMARKS.md`](GREEK_BENCHMARKS.md) · 安装与工具命令：[`README.md`](README.md)

基于 lm-evaluation-harness 搭建的完整希腊语 LLM 评测栈：来自 GreekMMLU 和 ILSP 的 **13 个希腊语 benchmark，分布在 16 个任务目录里，共 264 个叶子任务**；Greek-IFEval（直接用希腊语写的指令遵循题）；17 个希腊语任务的 Greeklish（拉丁字母）版本；外加一个规则式的生成质量诊断。数据集缓存好之后全部可离线运行，每个任务都记录了它与参考实现的差异。

**状态：已建成并验证。** 下面每个任务都用真实模型端到端跑过，不是只验证能加载。哪些是刻意没做的以及原因，见文末「没有包含什么，以及为什么」。

## 目录结构

```
lm-eval-adapted/lm-evaluation-harness/lm_eval/tasks/
├── greekmmlu/          GreekMMLU —— 原生希腊语，自 PR #3581 起已在上游
├── greekmmlu_gen/, greekmmlu_gen_boxed/         GreekMMLU，模型写出选项字母（5-shot / 0-shot）
├── greeklishmmlu_fixed/, greeklishmmlu_noisy/   GreekMMLU 的 Greeklish（拉丁字母）版，数据在目录里
├── greeklish_fixed/    另外 16 个希腊语任务的 Greeklish 版，固定拼写，数据在目录里
├── greek_ifeval/       Greek-IFEval v1.3：直接用希腊语写的指令遵循题，数据在目录里
├── belebele_gen/       Belebele，模型写出选项字母
└── ilspgreek*/         基于 ILSP 数据集建的任务族，每个目录带自己的 README
```

每个任务目录的 README 记录了该任务与参考实现的逐项差异，**包括在参考实现里发现的 bug**。

本套件有两样东西不在 harness 里，就在本文件夹里、harness 旁边（见 [`README.md`](README.md)）：

- `greekeval/` —— 评测驱动、分数汇总、LLM judge，以及下文的生成诊断脚本。
- `ilsp-assets/` —— ILSP 的希腊语 MT-Bench judge prompt，judge 评分标准的出处。

## 安装

见 [`README.md`](README.md)。

## 这里建的任务

原生 = 希腊语母语者用希腊语写的。机翻 = 从英语机器翻译而来，翻译痕迹和污染风险同时存在。

| 任务 | 数据集 | 类型 | 评测集 | 来源性质 | ILSP few-shot |
|---|---|---|---|---|---|
| `greekmmlu` | `dascim/GreekMMLU` | 选择题 | 16,632（test 集；225 条 dev 只用作 few-shot 示例），45 学科 | **原生** | — |
| `greekmmlu_gen` | `dascim/GreekMMLU` | 生成式，模型写字母；prompt 与 `greekmmlu` 相同 | 16,632，45 学科 | **原生** | 5 |
| `greeklishmmlu_fixed`、`greeklishmmlu_noisy` | `dascim/GreekMMLU`，按规则转写；数据在任务目录里 | 选择题；拉丁字母写的 `greekmmlu`（固定拼写 / 随机变体） | 各 16,632，45 学科 | **原生**，经转写 | 5 |
| `greekmmlu_gen_boxed` | `dascim/GreekMMLU` | 生成式，带格式指令，抽 `\boxed{}` 里的字母；整个回答只有一个选项字母时也算（任务版本 2.0） | 16,632，45 学科 | **原生** | 0 |
| `greek_ifeval`、`greek_ifeval_standard`、`greek_ifeval_hard` | 随任务目录提供（Greek-IFEval v1.3） | 生成式，规则判分；44 种指令，其中 19 种是希腊语特有的。只用于对话模型 | 650 = 400 + 250 | **原生**（由 LLM 用希腊语写成并筛选；人工标注进行中） | 0 |
| 16 个 `*_greeklish_fixed` 任务 | 对应希腊语任务的数据集，按规则转写；数据在 `greeklish_fixed/` 里 | 与希腊语任务相同，只是换成拉丁字母：ASEP、Medical MCQA、INCLUDE、Belebele、XQuAD、FLORES 两个方向、MultiBLiMP、ILSP MMLU、ARC-Easy 和 ARC-Challenge、HellaSwag、WinoGrande、XNLI、TruthfulQA mc2、Global-MMLU | 同希腊语任务 | 同希腊语任务 | 同希腊语任务 |
| `ilspgreekmmlu` | `ilsp/mmlu_greek` | 选择题 | 14,042，57 学科 | 机翻 | 5 |
| `ilspgreekmmlu_gen` | `ilsp/mmlu_greek` | 生成式，模型写字母；prompt 与 `ilspgreekmmlu` 相同 | 14,042，57 学科 | 机翻 | 5 |
| `ilspgreekmmlupro` | `ilsp/MMLU-Pro_greek` | 生成式，10 选 1 | 12,032 | 机翻 | 0 |
| `ilspgreekarc_easy` / `_challenge` | `ilsp/arc_greek` | 选择题 | 2,376 / 1,168 | 机翻 | 25 |
| `ilspgreekhellaswag` | `ilsp/hellaswag_greek` | 选择题 | 10,024 | 机翻 | 10 |
| `ilspgreektruthfulqa_mc1` / `_mc2` | `ilsp/truthful_qa_greek` | 选择题 | 817 | 机翻，经人工校对 | 0 |
| `ilspgreektruthfulqa_gen` | `ilsp/truthful_qa_greek` | 生成式 | 817 | 机翻，经人工校对 | 0 |
| `ilspgreekmedicalmcqa` | `ilsp/medical_mcqa_greek` | 选择题，5 选 1 | 1,602 | **原生**（DOATAP 医师考试） | 15 |
| `ilspgreekasep` | `ilsp/mcqa_greek_asep` | 选择题 | 2,346 | **原生**（ASEP 公务员考试） | — |
| `ilspgreekifeval` | `ilsp/ifeval_greek` | 生成式，规则判分 | 541 | 翻译 + 本地化改编 | 0 |
| `ilspgreekmgsm` | `ilsp/mgsm_greek` | 生成式，CoT | 250 | 机翻 | 8 |
| `ilspgreekcivicsqa` | `ilsp/greek_civics_qa` | 生成式，BLEU | 407 | **原生**（教科书） | 0 |
| `ilspgreekflores_en_el` / `_el_en` | `ilsp/flores200_en-el` | 翻译 | 各 1,012 | 专业人工翻译 | — |

组与标签：`ilspgreekmmlu` 聚合它的 57 个学科；`greekmmlu` 聚合 45 个学科，另有 `greekmmlu_stem` / `_humanities` / `_social_sciences` / `_other` 四个分类组。标签 `ilspgreekarc`、`ilspgreektruthfulqa`、`ilspgreekflores` 可以把各自的成员一起跑。

按 benchmark 算是 **7 个选择题 : 6 个生成式** —— 比任务数看起来均衡得多，因为两个 MMLU 自己就占了 264 个叶子任务里的 249 个。算上下面的 `belebele_ell_Grek` 就是 8:6。`belebele_ell_Grek_gen`（在 `belebele_gen/`）是 Belebele 的同款写字母打分；英文防遗忘那侧由上游自带的 `mmlu_generative` 承担。GreekMMLU 另外有两种生成式打分（`greekmmlu_gen` 用于 5-shot，`greekmmlu_gen_boxed` 用于 0-shot），用来判断 log-likelihood 的变化是校准还是知识。

## lm-eval 自带的希腊语任务

不是这里建的，但在同一个 harness 里可用，值得知道。以下都已在 fork 中确认存在。

| 任务 | 数据集 | 类型 | 说明 |
|---|---|---|---|
| `belebele_ell_Grek` | `facebook/belebele` | 选择题 | 阅读理解，**专业人工翻译** —— 本套件里翻译噪声最低的一个。ILSP 按 5-shot 报告 |
| `global_mmlu_full_el` | `CohereForAI/Global-MMLU` | 选择题 | 另一个希腊语 MMLU，部分经人工校验，带「文化敏感 / 文化无关」子集标注可分开报告。57 学科 + 4 个分类组 |
| `include_base_44_greek` | `CohereForAI/include-base-44` | 选择题 | **原生希腊语考试**，分类里包含 `medical_license` 和 `professional_certification` —— **同时报告前先查是否与 `ilspgreekmedicalmcqa`、`ilspgreekasep` 重叠**。有 `default`、`few_shot_en`、`few_shot_og` 三个变体 |
| `global_piqa_*_ell_grek` | `mrlbenchmarks/global-piqa-*` | 选择题 / 生成式 | 物理常识，parallel 与 nonparallel、cloze 与 generation 四种组合 |
| `xnli_el` | `facebook/xnli` | 选择题 | 自然语言推理，专业人工翻译 |
| `xquad_el` | `google/xquad` | 生成式 | 抽取式问答，专业人工翻译 |
| `arc_challenge_mt_el` | `LumiOpen/arc_challenge_mt` | 选择题 | ARC-Challenge 的**另一个机翻版本** —— 可以和 `ilspgreekarc_challenge` 对照，用来估计翻译带来的方差 |
| `multiblimp_ell` / `multiblimp_grc` | `jumelet/multiblimp` | 选择题 | 最小对立对语法性判断。`grc` 是**古希腊语** |

英语任务作为防遗忘的对照。计划里：`mmlu`、`arc_challenge`、`hellaswag`、`winogrande` 所有模型都跑；`mmlu_generative`、`ifeval`、`gsm8k_cot_zeroshot` 只给对话模型；`gsm8k_cot`（提示里带 8 个解题示例）只给基座模型。ARC、HellaSwag、WinoGrande、GSM8K 分别是 `ilspgreekarc_challenge`、`ilspgreekhellaswag`、`ilspgreekwinogrande`（它的过滤见「没有包含什么，以及为什么」）和 `ilspgreekmgsm` 的英语对应任务。

### Greeklish 与保留率

Greeklish 任务的题目、shots、指标和打分都与它的希腊语任务相同，只换了文字系统。两边用同一种 prompt 格式跑，三个数一起报：希腊语分数、Greeklish 分数、保留率（Greeklish ÷ 希腊语）。拼写是固定的，每个字母只有一种拉丁写法，这样分数的变化反映的是换文字系统，而不是拼写噪声；只有 `greeklishmmlu_noisy` 用随机的真实拼写变体。数据怎么转写、检查了什么，见 `lm_eval/tasks/greeklish_fixed/README.md`。

## 怎么跑

```bash
lm-eval --model hf --model_args pretrained=<model>,dtype=bfloat16 \
        --tasks greekmmlu --num_fewshot 5 --batch_size 4 --device cuda:0 \
        --log_samples --seed 1234 --output_path /scratch/out/<模型键>/greekmmlu
```

这是最基本的调用。驱动（见 [`README.md`](README.md)）按 plan 生成这条命令，并用设置给输出文件夹命名（`runs/eval/<模型键>/greekmmlu__fs5__raw`），不同人跑的结果才能进同一张表；手工跑出的结果用 `python -m greekeval.migrate_layout /scratch/out --dst runs/eval` 归到同样的位置（规则见 [`GREEK_BENCHMARKS.md`](GREEK_BENCHMARKS.md#output-format)）。**务必加 `--log_samples`**：下面的生成诊断要读这些 dump，而且它们是模型到底说了什么的唯一记录。

### 两种 prompt 格式

- **裸 few-shot + likelihood** —— 公开的希腊语数字用的就是这个设置（Meltemi、Llama-Krikri、Open LLM Leaderboard）。
- **chat template**（`--apply_chat_template`，few-shot 生成式任务还要加 `--fewshot_as_multiturn`）—— 部署后的 instruct 模型实际看到的格式。

**instruct 模型拿到裸 prompt 会怎样：生成式任务读 0。** 不是模型答错了，而是它立刻吐 EOS，harness 记录成空字符串，所有指标把空字符串判为失败。用一个公开的 instruct 模型检查过：不套模板时 IFEval 和 MGSM 的大部分生成是空的，分数接近 0；套上模板后模型正常作答。**所以生成式任务上看到 `0.000`，先去查生成诊断的 `empty` 那一行再下结论。**

### 选协议时要权衡什么

这里没有唯一正确答案，而且不同任务类型的取舍不一样。值得想清楚的几点：

**选择题任务一个 token 都不生成。** 打分是比较给定选项的 log-likelihood，所以空输出不可能发生，chat template 只是改变了周围的上下文。公开的希腊语数字都是裸 few-shot likelihood，所以「裸」买到的是可比性。在这里套模板也说得过去 —— 如果你关心的是模型部署形态下的表现 —— 但要预期到数字会变，并且明说变了。

**生成式任务才是取舍真正咬人的地方。** 一个在 chat template 背后微调出来的模型，会把裸 prompt 当成分布外输入，经常立刻吐 EOS —— harness 记成空串、所有指标判失败，于是任务读 0，而这跟能力毫无关系。反过来也成立：一个从没见过模板的 base checkpoint，套上模板也会被拖累。所以「base 和微调后走完全相同的路径」与「各自走原生格式」在生成式任务上是真冲突。

**本工具的规则：每个模型走自己的原生格式，各用各的计划。** 基座模型（没有做过指令或对话微调的）用 `config/plan_base.yaml`：只跑裸 prompt，即使它的分词器自带 chat template、即使它看起来能跟着模板作答也一样。除了对数似然任务，它只跑提示本身就说明了该写什么的生成任务：抽取式问答、翻译、带解题示例的数学应用题。写选项字母、指令遵循、自由作答和 0-shot 推理不给基座跑：没有示例也没有模板时，这些测到的是提示而不是模型。做过指令或对话微调的模型用 `config/plan_instruct.yaml`：同样的对数似然行，加上所有生成任务的对话模板版，其中一部分再开思考跑一遍。两类模型的对数似然分数可以直接比；基座模型的裸 prompt 生成分数和对话模型的模板分数各自是该模型的原生数字，走的不是同一条路径，放在一起时要注明哪个是哪个。

**空输出本身就是一个发现。** 微调后的模型还答不答裸 prompt，是指令微调改变的东西之一，不只是个要靠配置绕开的 artifact。生成诊断的 `terminated` 和 `empty` 两行直接测它 —— 所以即便裸 prompt 跑出来的数字不作为主结果，留一份也有价值。

### few-shot 设置

要和 ILSP 公布的数字可比时，用上面任务表里的 ILSP 那一列。`--num_fewshot` 是全局参数，few-shot 数不同的任务需要分开调用。

### 生成诊断

选择题 benchmark 排序的是给定选项的 log-likelihood，模型一个 token 都不生成，所以它们看不见模型会不会停、是否用希腊语作答、有没有原地打转。下面这个脚本读你已经产出的 sample dump：

```bash
python -m greekeval.failure_profile --runs base=runs/eval/<模型键> sft=runs/eval/<模型键> \
    --tokenizer <model> [--json profile.json]
```

报告：终止率、空输出率、语言一致性（GlotLID）、复读、乱码、长度合理性，以及 IFEval 的格式约束通过率。它不增加任何 prompt、不增加任何标注，**所以它是诊断不是 benchmark，报告里不要叫它 benchmark**。

## 坑

**带推理的 chat template 默认会打开思考块 —— 不关掉的话，所有生成式分数都是错的。** Qwen3.5 和 K2-Horizon 的模板在生成提示末尾加 `<think>\n` / `<ifm|think>\n`，模型会先推理，harness 于是截断或抽错答案。Qwen 传 `enable_thinking=false`；K2 没有这个开关，所以 fork 加了模型参数 `chat_template_suffix`（例如 `"</ifm|think>"`），原样接在渲染好的生成提示后面。对话模板的运行还要传 `--gen_kwargs '{"until": ["<轮次结束符>"]}'`：Qwen 基座的快照没有 `generation_config.json`，分词器的 eos 是 `<|endoftext|>`，不传的话会一直生成到上限；而且任务自带的换行停止串（MGSM、Civics QA）会把多行的对话回答在第一行后截断。注意 fork 在套模板时会自动打开 `--fewshot_as_multiturn`；K2 需要 `--fewshot_as_multiturn false`，因为它的模板拒绝没有 `reasoning_content` 字段的 assistant 消息。

**`ilsp/ifeval_greek` 把数值参数存成了浮点数**（`num_words: 300.0`），而指令检查器拿它们当下标用。`ilspgreekifeval/utils.py` 在 `build_description` 之前把整数值的浮点数转成 int，否则每一行都会抛 `TypeError` —— 而且是在所有生成都已经花完钱之后。

**ROUGE 对希腊语静默地恒为 0。** `rouge_score` 的分词器把 `[a-z0-9]` 之外的字符全部替换成空格，于是希腊语文本分词后是空列表，**两句完全相同的希腊语也得 0 分**。`ilspgreektruthfulqa_gen` 已经换上 Unicode 分词器修掉了；但 **lm-eval 里任何其他用 ROUGE 给希腊语生成打分的地方都有同一个洞**。BLEU 不受影响（sacrebleu 用 `tokenize="intl"`）。

**数字与 ILSP 协议可比，但不会逐位相同。** prompt 跟着他们的 lighteval fork，但没有复现他们实现里的机械缺陷（Python 三引号字符串带进来的缩进伪影、`Aπάντηση` 里的拉丁字母 `A`、被截断的 primer 句子），而且 lm-eval 把 TruthfulQA 的 mc1/mc2 当两个独立任务算，lighteval 是合并成一个候选列表算的。对照验证：在一个 MMLU 学科上（135 题、5-shot、同一模型），两套实现的结果相差不到一个标准误。

**希腊字母不是拉丁字母。** `ilspgreekmmlu` 和 `greekmmlu` 打分用的都是希腊字母 `Α/Β/Γ/Δ`（U+0391–0394），不是拉丁 `A/B/C/D` —— 它们是不同的 token，先验也不同。如果你要新增选择题任务，**跟上现有约定**，否则两者之间的比较会被标签选择污染。

**`ilspgreekmedicalmcqa` 评的是 `train` 分割。** 这是 ILSP 自己的配置这么做的（尽管分割名字看着反直觉），他们公布的数字指的也是这个。如果你更想用留出的那一半，在 yaml 里把 `test_split` 和 `fewshot_split` 对调 —— 然后就别再拿它和他们的数字比了。

**长 few-shot 上下文在大 batch 下会 OOM。** 4B 模型跑 5-shot MMLU、`--batch_size 16` 时试图分配 37 GiB 的 logits，而卡只有 48 GiB。用 4，或者 `--batch_size auto`。

**只有 IFEval 类任务能测终止率**（`ilspgreekifeval`、`greek_ifeval*`），因为只有它们配置了 `until: []`。其他任务 lm-eval 都会在停止串处截断生成。

**生成上限太小，测到的是分词器。** 同样的内容，有些分词器写希腊语要用英语两到四倍的 token，所以对一个模型够用的上限会截断另一个模型的回答。两个计划设的各项上限，以及唯一一个刻意保留小上限的任务，见 [`GREEK_BENCHMARKS.md`](GREEK_BENCHMARKS.md#generation-caps)；分数只有在同一上限下才可比，这也是上限写进 run 目录名的原因。

**benchmark 数据绝不能进训练集。** 任何由强模型生成的合成数据，都要重跑一遍评测黑名单 —— 它可能逐字复现 benchmark 里的题目。

## 没有包含什么，以及为什么

- **`ilsp/winogrande_greek`** —— *现已作为 `ilspgreekwinogrande` 纳入，经过过滤。* 该数据集的 `sentence`、`option1`、`option2` 仍然是**英文**，希腊语只存在于 `multiple_choice_targets`，而且它的两个候选是各自独立机翻的。在完整的 validation 集上统计：18.9% 的句对整句被翻成了不同版本，0.5% 只在一个分支里留着拉丁字母人名。这两类都在 `process_docs` 里剔除（1,267 行里留下 1,021 行；few-shot 池按同样方式过滤），留下的句对按上游 `winogrande` 的方式打分：共同前缀作上下文，只比较不同的后半部分。ILSP 自己的套件里没有 winogrande 任务；这里的分数与在未过滤句对上算出的任何数字都不可比。
- **MT-Bench Greek、Arena-Hard Greek** —— 多轮对话和成对判分装不进 lm-eval。由评测工具的 judge（`greekeval/judge/`）负责，ILSP 的希腊语 judge prompt 在 `ilsp-assets/`。
- **`ilsp/greek_lyceum_mathematics`** —— 答案是完整的解题过程，所以在成为任务之前需要先定打分方式（judge，还是从最后一行抽取答案）。
- **把 ILSP 的 lighteval fork 直接当 runner 用** —— 测过，否掉了。它把 torch 钉在 `<2.5`，导致 transformers 被压到 4.46，加载不了较新的模型架构；而且要改六处才能跑通一次。值得拿的是它的希腊语 IFEval 约束库，其余每个任务不过是一个约 20 行的 prompt 函数。
