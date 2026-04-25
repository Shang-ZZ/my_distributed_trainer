# my_distributed_trainer

> 通用分布式深度学习训练框架，专为**不同模型架构的对比研究**而设计。
> 无需修改训练代码，只改配置文件即可切换模型、数据集、分布式策略。

---

## 目录

- [这个框架是什么](#这个框架是什么)
- [项目结构总览](#项目结构总览)
- [环境安装](#环境安装)
- [核心概念](#核心概念)
- [快速开始](#快速开始)
- [配置系统详解](#配置系统详解)
- [内置模型](#内置模型)
- [内置数据集](#内置数据集)
- [训练功能详解](#训练功能详解)
- [断点续训](#断点续训)
- [分布式训练](#分布式训练)
- [架构对比实验](#架构对比实验)
- [超参数扫描（Optuna）](#超参数扫描optuna)
- [添加自己的模型](#添加自己的模型)
- [添加自己的数据集](#添加自己的数据集)
- [TinyMSA 模型说明](#tinymsa-模型说明)
- [查看训练结果](#查看训练结果)
- [常见问题](#常见问题)
- [速查命令表](#速查命令表)

---

## 这个框架是什么

### 传统方式的痛点

做研究时，你通常会为每个模型单独写一个训练脚本：

```
train_transformer.py   ← 300 行
train_mamba.py         ← 复制粘贴 + 小改动，又 300 行
train_my_model.py      ← 再复制粘贴……
```

换数据集、换优化器、加多卡支持，每个文件都要改一遍。比较实验结果也很麻烦。

### 本框架的解决方式

```
一套训练代码  ←→  任意模型（插件式注册）
              ←→  任意数据集（插件式注册）
              ←→  任意配置（YAML 文件 + 命令行覆盖）
              ←→  单卡 / 多卡 DDP / FSDP（配置切换）
```

**切换模型只需改一个单词：**

```bash
python scripts/train.py model=transformer   # Transformer
python scripts/train.py model=mamba         # Mamba
python scripts/train.py model=tiny_msa      # TinyMSA（你自己的模型）
```

---

## 项目结构总览

```
my_distributed_trainer/
│
├── configs/                    ← 所有超参数配置（YAML 文件）
│   ├── config.yaml             ← 主配置入口（默认使用什么）
│   ├── model/                  ← 每个模型的参数
│   │   ├── transformer.yaml
│   │   ├── mamba.yaml
│   │   └── tiny_msa.yaml
│   ├── data/                   ← 每个数据集的参数
│   │   ├── wikitext.yaml
│   │   └── msa_translation.yaml
│   ├── trainer/                ← 训练策略
│   │   ├── base.yaml           ← 单卡
│   │   ├── ddp.yaml            ← 多卡 DDP
│   │   └── fsdp.yaml           ← 大模型分片
│   ├── optimizer/
│   │   └── adamw.yaml
│   ├── experiment/             ← 实验预设（常用组合打包）
│   │   ├── transformer_lm.yaml
│   │   ├── mamba_lm.yaml
│   │   └── tiny_msa_mt.yaml
│   └── sweep/                  ← Optuna 扫参配置
│       └── tiny_msa_sweep.yaml
│
├── models/                     ← 模型库
│   ├── __init__.py             ← 注册表（@register_model 装饰器）
│   ├── base.py                 ← BaseModel 抽象接口
│   ├── transformer/model.py    ← GPT-style Transformer 实现
│   ├── mamba/model.py          ← SSM/Mamba 实现
│   └── tiny_msa/               ← TinyMSA 封装
│       ├── loader.py           ← 安全 import 机制
│       └── model.py            ← TinyMSAMT 封装类
│
├── data/                       ← 数据集库
│   ├── __init__.py             ← 注册表（@register_dataset 装饰器）
│   ├── base.py                 ← BaseDataModule 抽象接口
│   └── datasets/
│       ├── language_modeling.py  ← WikiText / 本地文本
│       └── msa_translation.py    ← TinyMSA MT 数据集
│
├── trainers/
│   └── distributed_trainer.py  ← 核心训练引擎（Accelerate 封装）
│
├── callbacks/                  ← 可插拔回调
│   ├── base.py                 ← Callback 基类
│   ├── checkpoint.py           ← 保存 Top-K 检查点
│   ├── early_stopping.py       ← 早停
│   ├── metric_logger.py        ← WandB / TensorBoard 日志
│   └── bleu_callback.py        ← Beam Search BLEU 评估
│
├── utils/
│   ├── logging.py              ← 日志工具（rank-0 过滤）
│   ├── distributed.py          ← 分布式辅助函数
│   └── profiling.py            ← GPU 显存追踪
│
├── scripts/
│   ├── train.py                ← 训练入口（你每次运行的脚本）
│   ├── compare.py              ← 多架构自动对比
│   └── sweep.py                ← Optuna 超参扫描
│
├── launch/
│   ├── local_ddp.sh            ← 多卡 DDP 启动脚本
│   └── torchrun.sh             ← torchrun 启动脚本
│
├── requirements.txt
└── README.md
```

---

## 环境安装

### 第一步：安装 Python 依赖

```bash
# 进入项目目录
cd F:\ShangResearchPaper\exampleTorebuild\my_distributed_trainer

# 安装所有依赖
pip install -r requirements.txt
```

`requirements.txt` 包含的主要库：

| 库 | 作用 |
|----|------|
| `torch` | PyTorch 深度学习框架 |
| `accelerate` | HuggingFace 分布式训练封装 |
| `hydra-core` | 配置管理系统 |
| `wandb` | 实验追踪（可选） |
| `tensorboard` | 训练曲线可视化 |
| `sacrebleu` | 机器翻译 BLEU 评估 |
| `optuna` | 超参数自动搜索 |

### 第二步：初始化分布式配置（首次使用多卡时需要）

```bash
accelerate config
```

它会问你几个问题，**单机单卡** 直接全部回车选默认即可。
多卡时选择 `multi-GPU`，然后填写 GPU 数量。

---

## 核心概念

在使用框架之前，理解这三个概念会让你事半功倍。

### 概念 1：注册表（Registry）

框架维护了一个"模型目录"和"数据集目录"。
你只要在自己的模型类上加一行装饰器，它就会自动出现在目录里：

```python
@register_model("my_model")   # ← 注册，名字叫 "my_model"
class MyModel(BaseModel):
    ...
```

之后通过名字调用它：

```bash
python scripts/train.py model=my_model
```

### 概念 2：配置系统（Hydra）

所有超参数都写在 YAML 文件里，命令行可以直接覆盖任何值：

```bash
# 点号表示嵌套层级
python scripts/train.py trainer.num_epochs=50    # 覆盖 trainer 下的 num_epochs
python scripts/train.py optimizer.lr=1e-4        # 覆盖学习率
python scripts/train.py model.d_model=256        # 覆盖模型维度
```

**你永远不需要修改代码来改超参数。**

### 概念 3：Callback 回调

训练过程中会触发一系列事件钩子，你可以在任意钩子上插入自定义逻辑：

```
on_train_start  → on_epoch_start → on_step_end → on_epoch_end → on_train_end
                                                ↑
                                   CheckpointCallback、EarlyStoppingCallback
                                   BLEUCallback 都挂在这里
```

---

## 快速开始

所有命令都在项目根目录下运行。

### 最简单的训练（Transformer + WikiText）

```bash
python scripts/train.py
```

你会看到：

```
experiment_name: transformer_wikitext_baseline
model:
  name: transformer
  d_model: 512
  n_layers: 6
  ...

Model: TransformerLM | Params: 85,032,960
Strategy: no | Precision: no | Grad accum: 1

Epoch 1 [train]: 100%|████| 500/500 [loss=3.2145, lr=3.00e-04]
Epoch 1 [val]:   100%|████| 50/50
Epoch 1/10 | train_loss=3.2145 | val_loss=3.1823 | val_ppl=24.10
[Checkpoint] Saved (top-3) val_loss=3.1823 → epoch0001_val_loss=3.1823.pt
```

训练结果保存在 `outputs/transformer_wikitext_baseline/`。

### 切换到 TinyMSA 机器翻译

```bash
python scripts/train.py +experiment=tiny_msa_mt
```

### 快速验证代码是否正常（只跑 1 轮）

```bash
python scripts/train.py trainer.num_epochs=1 data.batch_size=2
```

---

## 配置系统详解

### 主配置文件：`configs/config.yaml`

```yaml
defaults:
  - model: transformer      ← 默认用 transformer.yaml
  - data: wikitext          ← 默认用 wikitext.yaml
  - trainer: base           ← 默认用 base.yaml（单卡）
  - optimizer: adamw        ← 默认用 adamw.yaml

experiment_name: "transformer_wikitext_baseline"
seed: 42
output_dir: "outputs/${experiment_name}"
```

### 命令行覆盖规则

```bash
# 规则1：切换整组配置（如切换模型）
python scripts/train.py model=mamba          # 使用 configs/model/mamba.yaml

# 规则2：修改具体数值（点号分隔层级）
python scripts/train.py model.d_model=1024   # 覆盖 model.d_model 的值

# 规则3：加载实验预设（+ 号代表追加）
python scripts/train.py +experiment=tiny_msa_mt

# 规则4：同时使用多个覆盖（空格分隔）
python scripts/train.py model=mamba trainer.num_epochs=50 optimizer.lr=1e-4

# 规则5：传字符串值时加引号
python scripts/train.py experiment_name="my_experiment_v2"
```

### 实验预设：把常用配置组合打包

`configs/experiment/tiny_msa_mt.yaml`：

```yaml
# @package _global_
defaults:
  - override /model: tiny_msa      ← 覆盖默认模型
  - override /trainer: ddp         ← 覆盖默认训练策略

experiment_name: "tiny_msa_mt_d1024_L8"
trainer:
  num_epochs: 100
  mixed_precision: "bf16"
```

使用：`python scripts/train.py +experiment=tiny_msa_mt`

---

## 内置模型

### Transformer（GPT-style 解码器）

配置文件：`configs/model/transformer.yaml`

```yaml
name: "transformer"
vocab_size: 50257     # GPT-2 词表大小
d_model: 512          # 隐层维度（越大越强，越慢）
n_layers: 6           # Transformer 层数
n_heads: 8            # 注意力头数（必须整除 d_model）
d_ff: 2048            # 前馈网络维度（通常 = d_model × 4）
max_seq_len: 1024     # 最大序列长度
dropout: 0.1
```

### Mamba（SSM 状态空间模型）

配置文件：`configs/model/mamba.yaml`

```yaml
name: "mamba"
vocab_size: 50257
d_model: 512
n_layers: 6
d_state: 16           # SSM 状态维度
d_conv: 4             # 卷积核大小
expand: 2             # 内部扩展倍数
max_seq_len: 2048
dropout: 0.1
```

### TinyMSA（你自己的 MT 模型）

配置文件：`configs/model/tiny_msa.yaml`

```yaml
name: "tiny_msa"
tgt_vocab_size: 2110   # 目标语言词表大小
d_model: 1024
n_heads: 16
d_ff: 4096
n_layers: 8
max_seq_len: 256
tf_start: 0.9          # Teacher forcing 起始比例
tf_end: 0.3            # Teacher forcing 终止比例
label_smoothing: 0.1
```

---

## 内置数据集

### WikiText-103（语言模型预训练）

配置文件：`configs/data/wikitext.yaml`

```yaml
name: "wikitext"
tokenizer: "gpt2"       # 使用 GPT-2 的分词器（自动下载）
seq_len: 1024           # 每条样本的 token 数量
batch_size: 8
num_workers: 4
```

### 本地文本文件

创建 `configs/data/my_text.yaml`：

```yaml
name: "text_file"
tokenizer: "gpt2"
seq_len: 512
batch_size: 16
train_file: "路径/train.txt"   # 你的训练集文本文件
val_file:   "路径/val.txt"     # 你的验证集文本文件
```

### TinyMSA 机器翻译数据集

配置文件：`configs/data/msa_translation.yaml`

```yaml
name: "msa_translation"
train_file:     "D:/...TinyMSA.../data/train.json"
val_file:       "D:/...TinyMSA.../data/val.json"
src_vocab_file: "D:/...TinyMSA.../data/src_vocab.json"
tgt_vocab_file: "D:/...TinyMSA.../data/tgt_vocab.json"
max_seq_len: 256
max_docs: 4             # 每条样本最多使用几篇参考文档
batch_size: 64
```

**数据格式要求（JSON 数组）：**

```json
[
    {
        "src":  "source language sentence",
        "tgt":  "target language sentence",
        "docs": ["reference doc 1", "reference doc 2"]
    },
    ...
]
```

---

## 训练功能详解

### 训练器参数（`configs/trainer/base.yaml`）

```yaml
num_epochs: 10                      # 总训练轮数
mixed_precision: "no"               # 精度：no | fp16 | bf16
gradient_accumulation_steps: 1      # 梯度累积（显存不够时增大）
max_grad_norm: 1.0                  # 梯度裁剪阈值
log_every_n_steps: 50               # 每隔多少步记录一次 loss
early_stopping_patience: 10         # 连续多少轮无改善则停止
save_top_k: 3                       # 保存最优的几个检查点
monitor: "val_loss"                 # 监控哪个指标（也可以是 val_bleu）

scheduler:
  name: "cosine"                    # 学习率调度：cosine | linear | constant
  warmup_steps: 200                 # 前 N 步线性 warmup
```

### 优化器参数（`configs/optimizer/adamw.yaml`）

```yaml
name: "adamw"
lr: 3.0e-4          # 学习率（最重要的超参数之一）
weight_decay: 0.1   # 权重衰减（正则化）
betas: [0.9, 0.95]  # AdamW β1、β2
eps: 1.0e-8
```

### 常见调参场景

```bash
# 显存不够 → 减小 batch，用梯度累积等效放大
# （下面等效于 batch_size=16，但实际显存只用 4 的量）
python scripts/train.py data.batch_size=4 trainer.gradient_accumulation_steps=4

# 开启混合精度（几乎免费的 1.5~2 倍提速，强烈推荐）
python scripts/train.py trainer.mixed_precision=bf16

# 调整学习率
python scripts/train.py optimizer.lr=1e-3

# 用 val_bleu 而不是 val_loss 来保存最佳模型
python scripts/train.py trainer.monitor=val_bleu +bleu_eval_every=5
```

---

## 断点续训

当训练意外中断（断电、显存爆炸、服务器重启）时，可以从上次保存的检查点继续：

```bash
# 找到 last.pt 的路径
# 例如：outputs/tiny_msa_mt_d1024_L8/checkpoints/last.pt

python scripts/train.py +experiment=tiny_msa_mt \
    resume_from=outputs/tiny_msa_mt_d1024_L8/checkpoints/last.pt
```

框架会自动恢复：
- 模型权重
- 优化器状态（动量等）
- 学习率调度器状态
- 当前 epoch 和全局步数

> **提示**：检查点保存策略由 `save_top_k` 和 `save_last` 控制。
> `last.pt` 每轮覆盖，`epoch****_val_loss=*.pt` 保留最优的 K 个。

---

## 分布式训练

### 三种策略对比

| 策略 | 适用场景 | 配置文件 |
|------|---------|---------|
| 单卡（默认） | 调试、小模型 | `trainer=base` |
| DDP（数据并行） | 多卡加速，模型能放入单卡 | `trainer=ddp` |
| FSDP（分片并行） | 模型太大，单卡放不下 | `trainer=fsdp` |

**切换策略不需要改代码，只改配置。**

### 单卡（默认）

```bash
python scripts/train.py
```

### 多卡 DDP（推荐的多卡方式）

```bash
# 方式1：使用封装好的启动脚本
bash launch/local_ddp.sh 4 +experiment=tiny_msa_mt

# 方式2：直接使用 accelerate launch
accelerate launch --num_processes 4 scripts/train.py +experiment=tiny_msa_mt trainer=ddp

# 方式3：使用 torchrun
torchrun --nproc_per_node 4 scripts/train.py +experiment=tiny_msa_mt trainer=ddp
```

> **注意**：`data.batch_size` 是**每张卡**的 batch size。
> 4 卡 × batch_size=32 = 实际 128 的总 batch size。

### FSDP（超大模型）

```bash
accelerate launch --num_processes 4 scripts/train.py \
    +experiment=tiny_msa_mt trainer=fsdp
```

---

## 架构对比实验

### 自动对比多个模型

```bash
# 对比 Transformer、Mamba、TinyMSA，各训 30 轮
python scripts/compare.py \
    --models transformer mamba tiny_msa \
    --data msa_translation \
    --epochs 30 \
    --metrics val_loss val_ppl val_bleu \
    --plot \
    --output results/compare_report.md
```

运行结束后 `results/compare_report.md` 包含：

```markdown
# Architecture Comparison — 2026-04-24 15:30:00

**Models**: transformer, mamba, tiny_msa
**Epochs**: 30

## Results

| Model       | val_loss | val_ppl | val_bleu | Status |
|-------------|----------|---------|----------|--------|
| transformer | 2.8432   | 17.18   | 12.34    | OK     |
| mamba       | 2.7215   | 15.21   | 13.89    | OK     |
| tiny_msa    | 2.5104   | 12.31   | 18.42    | OK     |

## Training Curves

![Training Curves](training_curves.png)
```

### 手动对比（更精确控制）

```bash
# 实验1：Transformer baseline
python scripts/train.py \
    experiment_name=exp_transformer_baseline \
    model=transformer trainer.num_epochs=30

# 实验2：Mamba，完全相同的训练设置
python scripts/train.py \
    experiment_name=exp_mamba_baseline \
    model=mamba trainer.num_epochs=30

# 实验3：TinyMSA
python scripts/train.py \
    experiment_name=exp_tinymsa_baseline \
    +experiment=tiny_msa_mt trainer.num_epochs=30
```

结果分别在：
```
outputs/exp_transformer_baseline/
outputs/exp_mamba_baseline/
outputs/exp_tinymsa_baseline/
```

用 TensorBoard 同时对比：

```bash
tensorboard --logdir outputs/
```

---

## 超参数扫描（Optuna）

当你不确定最优超参数时，用 Optuna 自动搜索。

### 运行扫描

```bash
# 使用内置的 TinyMSA 扫描配置（30 个 trial）
python scripts/sweep.py +sweep=tiny_msa_sweep

# 持久化存储（断点续扫）
python scripts/sweep.py +sweep=tiny_msa_sweep \
    sweep.storage="sqlite:///sweep.db" \
    sweep.study_name=my_sweep_v1
```

### 扫描配置文件：`configs/sweep/tiny_msa_sweep.yaml`

```yaml
sweep:
  n_trials: 30              # 总共尝试多少组超参数
  metric: "val_loss"        # 优化目标
  direction: "minimize"
  max_epochs_per_trial: 20  # 每个 trial 最多训多少轮（加速）

  search_space:             # 搜索范围定义
    optimizer.lr:
      type: "loguniform"    # 对数均匀分布（适合学习率）
      low: 1.0e-5
      high: 1.0e-3

    model.d_model:
      type: "categorical"   # 离散选项
      choices: [512, 1024]

    model.dropout:
      type: "uniform"       # 均匀分布
      low: 0.0
      high: 0.3
```

### 搜索类型说明

| 类型 | 用途 | 示例 |
|------|------|------|
| `loguniform` | 对数空间均匀采样，适合学习率 | `lr: 1e-5 ~ 1e-3` |
| `uniform` | 线性空间均匀采样，适合比例类参数 | `dropout: 0.0 ~ 0.3` |
| `int` | 整数采样 | `n_layers: 4 ~ 12` |
| `categorical` | 离散选项 | `d_model: [256, 512, 1024]` |

扫描结束后会输出：

```
Best trial:   #17
Best val_loss: 2.3841
Best params:
  optimizer.lr: 0.000234
  model.d_model: 1024
  model.dropout: 0.12
```

---

## 添加自己的模型

### 第一步：创建模型文件

新建 `models/my_model/model.py`：

```python
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig

from models import register_model        # 注册装饰器
from models.base import BaseModel        # 必须继承的基类


@register_model("my_model")             # 注册名称，命令行用这个名字
class MyModel(BaseModel):

    def __init__(self, vocab_size, d_model, n_layers):
        super().__init__()
        # 在这里定义你的模型结构
        self.embed = nn.Embedding(vocab_size, d_model)
        # ... 更多层 ...
        self.head = nn.Linear(d_model, vocab_size)

    # ── 必须实现：从配置构建模型 ──────────────────────────────────
    @classmethod
    def from_config(cls, cfg: DictConfig) -> "MyModel":
        return cls(
            vocab_size=cfg.vocab_size,
            d_model=cfg.d_model,
            n_layers=cfg.n_layers,
        )

    # ── 必须实现：前向传播 ────────────────────────────────────────
    def forward(self, batch):
        # batch 是一个字典，包含你 DataModule 的 collate_fn 返回的所有键
        input_ids = batch["input_ids"]   # [B, T]
        labels    = batch["labels"]      # [B, T]

        # 你的前向计算逻辑
        x      = self.embed(input_ids)
        # ...
        logits = self.head(x)
        loss   = F.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1))

        # 必须返回包含 "loss" 键的字典
        return {"loss": loss, "logits": logits}

    # ── 可选：每轮验证后计算的指标 ────────────────────────────────
    def compute_metrics(self, batch, outputs):
        import math
        loss = outputs["loss"].item()
        return {
            "val_loss": loss,
            "val_ppl": math.exp(min(loss, 20)),   # 困惑度
        }

    # ── 可选：分组学习率（如 bias 和 norm 不加权重衰减）────────────
    def get_param_groups(self):
        decay, no_decay = [], []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if "bias" in name or "norm" in name:
                no_decay.append(param)
            else:
                decay.append(param)
        return [
            {"params": decay,    "weight_decay": 0.1},
            {"params": no_decay, "weight_decay": 0.0},
        ]
```

### 第二步：创建空的 `__init__.py`

新建 `models/my_model/__init__.py`（空文件即可）

### 第三步：注册到框架

在 `models/__init__.py` 末尾加一行：

```python
from models.my_model import model as ____  # noqa
```

### 第四步：创建配置文件

新建 `configs/model/my_model.yaml`：

```yaml
name: "my_model"    # 必须和 @register_model("my_model") 一致
vocab_size: 50257
d_model: 512
n_layers: 6
# 其他你需要的参数...
```

### 第五步：运行

```bash
python scripts/train.py model=my_model
```

---

## 添加自己的数据集

### 第一步：创建 DataModule 文件

新建 `data/datasets/my_dataset.py`：

```python
from typing import Dict, List
import torch
from torch.utils.data import Dataset
from omegaconf import DictConfig

from data import register_dataset         # 注册装饰器
from data.base import BaseDataModule      # 必须继承的基类


class MyDataset(Dataset):
    """你的 Dataset，返回单条样本"""

    def __init__(self, data_path):
        # 加载数据
        self.data = ...

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx) -> Dict:
        item = self.data[idx]
        # 返回字典，key 名称要和 model.forward(batch) 里用的一致
        return {
            "input_ids": ...,
            "labels": ...,
        }


@register_dataset("my_dataset")          # 注册名称
class MyDataModule(BaseDataModule):

    def __init__(self, cfg: DictConfig):
        super().__init__(cfg)
        self._train = None
        self._val   = None

    # ── 必须实现：数据准备（下载、分词等）────────────────────────
    def setup(self):
        self._train = MyDataset(self.cfg.train_file)
        self._val   = MyDataset(self.cfg.val_file)

    # ── 必须实现：返回训练集 ──────────────────────────────────────
    def train_dataset(self):
        return self._train

    # ── 必须实现：返回验证集 ──────────────────────────────────────
    def val_dataset(self):
        return self._val

    # ── 可选：自定义如何把样本拼成 batch ─────────────────────────
    def collate_fn(self, batch: List[Dict]):
        # 对齐 padding、转换为 tensor 等
        return {
            "input_ids": torch.stack([torch.tensor(x["input_ids"]) for x in batch]),
            "labels":    torch.stack([torch.tensor(x["labels"])    for x in batch]),
        }
```

### 第二步：注册到框架

在 `data/__init__.py` 末尾加：

```python
from data.datasets import my_dataset as ___  # noqa
```

### 第三步：创建配置文件

新建 `configs/data/my_dataset.yaml`：

```yaml
name: "my_dataset"
train_file: "data/train.json"
val_file:   "data/val.json"
batch_size: 32
num_workers: 4
```

### 第四步：运行

```bash
python scripts/train.py data=my_dataset
```

---

## TinyMSA 模型说明

### 模型架构

TinyMSA_DDTree_MT 是一个文档路由辅助的神经机器翻译模型：

```
源句子 [B, S]  ──→  TinyMSA Encoder ──→
                                         DocFusion（门控融合）──→ FastDecoder ──→ 翻译结果
参考文档 [B, N, L] ──→  TinyMSA Encoder ──→
```

**关键特性：**
- **KV Cache**：推理时 O(n) 每步（非 O(n²)）
- **FlashAttention 2**：通过 PyTorch 2.0 的 `scaled_dot_product_attention` 自动启用
- **Beam Search**：GNMT 长度惩罚，并行 Beam Fusion
- **Teacher Forcing 衰减**：平方根衰减从 0.9 降到 0.3

### 数据格式

```json
[
    {
        "src":  "how do i reset my password",
        "tgt":  "如何重置密码",
        "docs": [
            "password reset instructions step by step",
            "account security guide"
        ]
    }
]
```

### 训练 TinyMSA

```bash
# 使用预设（推荐）
python scripts/train.py +experiment=tiny_msa_mt

# 开启 BLEU 评估（每 5 轮运行一次 beam search，较慢）
python scripts/train.py +experiment=tiny_msa_mt +bleu_eval_every=5

# 用 BLEU 而非 loss 来保存最佳模型
python scripts/train.py +experiment=tiny_msa_mt \
    +bleu_eval_every=5 \
    trainer.monitor=val_bleu

# 多卡训练
accelerate launch --num_processes 4 \
    scripts/train.py +experiment=tiny_msa_mt trainer=ddp
```

### 关于 import 机制

TinyMSA 的内部代码使用 `from models.xxx import ...` 这样的导入，
会与本框架的 `models` 包名冲突。框架通过 `models/tiny_msa/loader.py`
中的安全加载机制解决了这个问题，**用户无需关心此细节**。

如果你移动了 TinyMSA 项目的位置，只需修改 `loader.py` 中的一行：

```python
TINYMSA_ROOT = r"D:\pythonProject\ResearchTraining\TinyMSA_DDTree_MT"
                                                            ↑ 改成新路径
```

---

## 查看训练结果

### 输出目录结构

```
outputs/
└── tiny_msa_mt_d1024_L8/
    ├── train.log                              ← 完整文字日志
    ├── final_metrics.json                     ← 最终指标（供 compare.py 读取）
    ├── logs/                                  ← TensorBoard 事件文件
    │   └── events.out.tfevents.xxxxx
    └── checkpoints/
        ├── last.pt                            ← 最新检查点（每轮覆盖）
        ├── epoch0010_val_loss=2.5104.pt       ← Top-K 最佳检查点
        ├── epoch0023_val_loss=2.4312.pt
        └── epoch0041_val_loss=2.3891.pt
```

### 用 TensorBoard 可视化

```bash
# 单个实验
tensorboard --logdir outputs/tiny_msa_mt_d1024_L8/logs

# 同时对比多个实验（自动分颜色）
tensorboard --logdir outputs/

# 浏览器打开 http://localhost:6006
```

### 加载已保存的模型做推理

```python
import torch
from omegaconf import OmegaConf
from models import build_model

# 加载检查点
ckpt = torch.load("outputs/tiny_msa_mt_d1024_L8/checkpoints/last.pt", map_location="cpu")

# 用 checkpoint 里保存的配置重建模型（保证架构一致）
cfg   = OmegaConf.create(ckpt["cfg"])
model = build_model(cfg.model)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()

print(f"加载成功！")
print(f"  保存于 epoch {ckpt['epoch']}")
print(f"  val_loss = {ckpt['metrics']['val_loss']:.4f}")
```

---

## 常见问题

### Q：显存不够怎么办？

```bash
# 组合拳：小 batch + 梯度累积 + bf16 精度
python scripts/train.py \
    data.batch_size=4 \
    trainer.gradient_accumulation_steps=8 \
    trainer.mixed_precision=bf16
# 效果等同于 batch_size=32，但显存只用 4 的量
```

### Q：训练太慢怎么办？

```bash
# 1. 开启混合精度（最简单，几乎无副作用）
python scripts/train.py trainer.mixed_precision=bf16

# 2. 多卡并行
accelerate launch --num_processes 4 scripts/train.py trainer=ddp

# 3. 增加 DataLoader worker 数量
python scripts/train.py data.num_workers=8
```

### Q：模型注册后找不到怎么办？

确认以下两点：
1. `models/__init__.py` 末尾有 `from models.your_model import model as ___`
2. `configs/model/your_model.yaml` 中的 `name:` 和 `@register_model("...")` 里的字符串完全一致

### Q：TinyMSA 报错 `FileNotFoundError`？

检查 `models/tiny_msa/loader.py` 中的路径：

```python
TINYMSA_ROOT = r"D:\pythonProject\ResearchTraining\TinyMSA_DDTree_MT"
```

确保路径指向 TinyMSA 项目根目录（包含 `models/` 子目录的那一层）。

### Q：多卡训练时日志重复打印？

这是正常的，框架内部会过滤只让 `rank 0` 打印。
如果仍然重复，检查你是否用了 `print()` 而非 `trainer.accelerator.print()`。

### Q：如何用 WandB 代替 TensorBoard？

```bash
# 先登录（首次使用）
wandb login

# 训练时指定
python scripts/train.py trainer.log_with=wandb wandb.entity=你的用户名
```

---

## 速查命令表

| 我想做什么 | 命令 |
|-----------|------|
| 跑默认 Transformer | `python scripts/train.py` |
| 跑 Mamba | `python scripts/train.py model=mamba` |
| 跑 TinyMSA MT | `python scripts/train.py +experiment=tiny_msa_mt` |
| 训 50 轮 | `... trainer.num_epochs=50` |
| 省显存 | `... data.batch_size=4 trainer.gradient_accumulation_steps=4` |
| 开 bf16 | `... trainer.mixed_precision=bf16` |
| 4 卡 DDP | `accelerate launch --num_processes 4 scripts/train.py trainer=ddp` |
| 断点续训 | `... resume_from=outputs/.../checkpoints/last.pt` |
| BLEU 评估 | `... +bleu_eval_every=5` |
| 超参扫描 | `python scripts/sweep.py +sweep=tiny_msa_sweep` |
| 三架构对比 | `python scripts/compare.py --models transformer mamba tiny_msa --plot` |
| 看训练曲线 | `tensorboard --logdir outputs/` |
| 只跑 1 轮测试 | `... trainer.num_epochs=1 data.batch_size=2` |
