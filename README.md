# Emotional Dynamics LLM

Emotional Dynamics LLM 是一个情感模拟方向的 1.0 研究原型。

这个项目的出发点很简单：当前很多 AI 回复虽然正确，但常常显得冰冷、模板化、缺少情绪温度。我希望探索一种方法，让语言模型不只是根据 prompt 表面模仿情绪，而是拥有一个可连续变化的“内部情绪状态”，并用这个状态影响模型的生成风格。

本项目并不声称 AI 真的拥有情感。它做的是情感状态模拟和情绪条件生成：用 Valence-Arousal 情绪坐标表示当前情绪状态，再通过 Hypernetwork 动态生成 LoRA 权重，注入冻结的大模型，使同一个模型在不同情绪状态下产生不同的回复风格。

## 为什么做这个项目

我做这个项目的原因，是因为我感觉现在很多 AI 的情感表达仍然不理想。

它们可以写出安慰的话、鼓励的话、礼貌的话，但很多时候这些文字像是模板拼出来的：正确，却不够有温度；流畅，却不够像一个有情绪状态的交流对象。

所以我想尝试一个问题：

> 如果 AI 不只是被要求“用某种语气回答”，而是拥有一个随对话变化的内部情绪状态，它的表达会不会更自然？

Emotional Dynamics LLM 是这个想法的第一步。

## 核心思路

项目目前使用 Valence-Arousal，也就是 V-A 情绪空间，表示一个连续的情绪状态：

- Valence：情绪正负，例如积极或消极
- Arousal：情绪激活度，例如平静或兴奋

不同情绪状态会被送入一个 Hypernetwork。这个 Hypernetwork 不直接生成文本，而是生成 Dynamic LoRA 权重，并把这些权重注入到冻结的大语言模型中。

当前 1.0 版本使用的是 `Qwen/Qwen2.5-0.5B`，并将 Dynamic LoRA 注入到 attention 层的 `q_proj` 和 `v_proj`。

简化流程：

```text
文本输入
-> 情绪编码
-> V-A 情绪状态更新
-> Hypernetwork 生成 Dynamic LoRA
-> 注入冻结 Qwen
-> 生成带有不同情绪风格的回复
```

## 当前 1.0 版本已经完成

目前项目已经完成了从概念到真实模型实验的闭环：

- 实现了 V-A 情绪状态表示
- 实现了情感动力学状态更新
- 实现了 Dynamic LoRA Hypernetwork
- 接入了真实 HuggingFace 模型 `Qwen/Qwen2.5-0.5B`
- 冻结 Qwen 主体，只训练 Dynamic LoRA hypernetwork
- 在本地 GPU 上完成多轮训练
- 建立了训练报告和独立验证评估
- 验证了不同 V-A 坐标会明显改变模型输出分布

## 项目结构

```text
emotional-dynamics-llm/
  src/emotional_dynamics_llm/
    adapters/      # HuggingFace 接入、Dynamic LoRA 注入、checkpoint 工具
    data/          # V-A 数据工具
    dynamics/      # 情感动力学引擎
    encoder/       # 文本到情绪坐标的编码器
    lora/          # Dynamic LoRA 和 Hypernetwork 实现
    runtime/       # 端到端运行编排
    text/          # 小型文本模型实验
    training/      # 训练工具和阶段训练逻辑
  scripts/         # 各阶段训练、评估和数据生成脚本
  data/            # 小规模中文 V-A SFT 数据集
  reports/         # 训练和评估报告
  tests/           # 单元测试
```

## 当前实验结果

在 `Qwen/Qwen2.5-0.5B` 上，项目将 Dynamic LoRA 注入 24 层 attention 的 `q_proj` 和 `v_proj`，共 48 个模块。

训练中，Qwen 主体参数保持冻结，只训练约 231 万个 Dynamic LoRA hypernetwork 参数。

目前观察到：

- 不同 V-A 情绪坐标会显著改变模型 logits
- 同一个 prompt 在四种情绪象限下会生成不同风格回复
- 高 Valence / 高 Arousal 更偏积极行动
- 低 Valence / 高 Arousal 更偏紧张警觉
- 低 Valence / 低 Arousal 更偏低落缓慢
- 高 Valence / 低 Arousal 更偏平静温和

这说明情绪控制信号已经不只是停留在 prompt 层，而是进入了模型参数调制路径。

## 训练和评估报告

项目保留了部分 JSON 报告，用于记录不同阶段的训练和评估结果。重点报告包括：

- `reports/phase13_qwen_va_sft_train.json`
- `reports/phase14_qwen_va_sft_train.json`
- `reports/phase15_va_quality_eval.json`
- `reports/phase16_qwen_va_sft_train.json`
- `reports/phase16_va_quality_eval.json`

注意：仓库默认不上传 `.pt` adapter checkpoint 和 HuggingFace 模型缓存。checkpoint 后续可以通过 GitHub Release 或 HuggingFace Hub 单独发布。

## 安装

建议使用 Python 3.10+。

```bash
pip install -e .
pip install -e ".[hf]"
```

如果只运行基础模块，不接入 HuggingFace 模型，可以只安装基础依赖。

## 基础测试

```bash
pytest
```

## 运行示例

Phase 12：加载 adapter 并评估不同 V-A 坐标下的 Qwen 输出：

```bash
python scripts/phase12_qwen_va_generation_eval.py --device cuda --local-files-only --dtype auto
```

Phase 15：在独立验证集上评估 V-A 控制质量：

```bash
python scripts/phase15_va_quality_eval.py --device cuda --local-files-only --dtype auto
```

如果没有本地 HuggingFace 缓存，需要先允许模型下载，或者手动准备 `Qwen/Qwen2.5-0.5B`。

## 当前局限性

这是一个 1.0 研究原型，还有很多不成熟的地方：

1. 数据质量有限  
   当前训练数据主要是人工设计和规则生成的小规模中文情绪样本，容易产生模板化表达。

2. 生成质量不稳定  
   虽然 V-A 坐标可以明显影响输出，但部分生成仍会出现重复、句式僵硬或局部病句。

3. 情绪空间较简单  
   当前只使用二维 Valence-Arousal 坐标，还不能完整表达复杂人类情绪。

4. 模型规模较小  
   当前实验基座是 `Qwen/Qwen2.5-0.5B`，适合验证路线，但距离更强的情绪表达能力还有差距。

5. 它不是“真正的情感”  
   本项目模拟的是情绪状态和表达风格，不代表模型拥有主观感受。

## 后续方向

下一步计划包括：

- 构建更自然、更高质量的情绪对话数据
- 加入 validation loss 和多 checkpoint 自动选择
- 对比 prompt-only、固定 LoRA、多 adapter 和 Dynamic LoRA
- 扩展 V-A 到 VAD 或更丰富的情绪表示
- 接入更大的 Qwen / LLaMA 风格模型
- 让情绪状态真正随多轮对话动态变化

## 研究定位

这个项目不是从零发明“情绪 AI”这个领域。它处在几个已有方向的交叉点上：

- 情绪可控生成
- Valence-Arousal / VAD 情绪空间
- Dynamic LoRA
- Hypernetwork 生成 adapter
- 情感动力学状态建模

本项目的 1.0 版本重点探索的是：

> 使用连续变化的情感动力学状态，通过 Hypernetwork 动态生成 LoRA 权重，从参数层调制冻结大语言模型的回复风格。

## License

This project is currently released as a research prototype. A formal open-source license has not been selected yet.
