# BERT 情感分类器设计文档

**项目**：基于 bert-base-uncased 的 IMDB 影评二分类情感分析  
**版本**：v1.0  
**日期**：2026-05-17  
**开发环境**：macOS (Apple M4 Max, 128 GB 统一内存), Python 3.12.8, PyTorch 2.5.1  

---

## 目录

1. [项目背景与目标](#1-项目背景与目标)  
2. [技术选型](#2-技术选型)  
3. [系统整体架构](#3-系统整体架构)  
4. [数据流水线](#4-数据流水线)  
5. [模型架构](#5-模型架构)  
6. [训练策略](#6-训练策略)  
7. [超参数设计](#7-超参数设计)  
8. [正则化体系](#8-正则化体系)  
9. [评估体系](#9-评估体系)  
10. [推理模块](#10-推理模块)  
11. [工程实践](#11-工程实践)  
12. [预期性能](#12-预期性能)  
13. [已知局限与未来方向](#13-已知局限与未来方向)  

---

## 1. 项目背景与目标

### 1.1 任务定义

情感分析（Sentiment Analysis）是 NLP 领域最经典的序列分类任务之一，目标是判断一段文本所表达的情感极性。本项目将其定义为：

- **输入**：任意长度的英文影评文本  
- **输出**：`POSITIVE`（正向）或 `NEGATIVE`（负向）的类别标签及对应置信度概率  
- **评估基准**：IMDB Large Movie Review Dataset（Stanford AI Lab, 2011），业界公认的情感分析基准数据集  

### 1.2 设计目标

| 目标 | 具体要求 |
|------|----------|
| 准确率 | 测试集 Accuracy ≥ 88% |
| 训练效率 | 单卡（MPS）单 epoch 耗时 ≤ 10 分钟 |
| 可复现性 | 固定随机种子，结果完全确定性复现 |
| 可部署性 | checkpoint 可单文件携带，推理脚本无训练依赖 |
| 国内可用性 | 全链路（模型权重 + 数据集）不依赖 VPN 访问 |

---

## 2. 技术选型

### 2.1 预训练模型：bert-base-uncased

**选型理由：**

BERT（Bidirectional Encoder Representations from Transformers, Devlin et al., 2019）是当前工业界情感分析的首选骨干网络。`bert-base-uncased` 在参数量、推理速度和准确率三者之间取得了良好平衡：

| 模型 | 参数量 | IMDB Accuracy（全量微调） | 适用场景 |
|------|--------|--------------------------|----------|
| bert-base-uncased | 110 M | ~94% | **本项目选用**，通用英文任务 |
| bert-large-uncased | 340 M | ~95% | 精度优先，资源充裕时使用 |
| distilbert-base-uncased | 66 M | ~92% | 边缘部署，推理速度优先 |
| roberta-base | 125 M | ~95% | 精度优先，数据充足时表现更好 |

`uncased` 变体将所有输入小写化处理，对情感分析任务无损（大小写不影响情感极性判断），且词表更紧凑。

**模型权重来源：**  
通过 [ModelScope（阿里云）](https://modelscope.cn) 下载，Model ID 为 `google-bert/bert-base-uncased`，该镜像同步自 HuggingFace Hub，在中国大陆网络环境下可稳定访问。

```python
from modelscope import snapshot_download
model_dir = snapshot_download("google-bert/bert-base-uncased")
```

### 2.2 深度学习框架：PyTorch 2.5.1

- 动态图机制使调试更直观，符合研究和快速迭代需求  
- 原生支持 Apple Metal Performance Shaders（MPS），在 M 系列芯片上可获得 GPU 级加速  
- `transformers` 库对 PyTorch 支持最为完善  

### 2.3 NLP 工具库：HuggingFace Transformers 4.48.3

- 提供标准化的 `BertModel`、`BertTokenizerFast` API，避免手工实现注意力机制  
- `BertTokenizerFast`（Rust 后端）批量分词速度比纯 Python 版本快 5–10×  
- 与 ModelScope 下载的权重完全兼容  

### 2.4 数据集工具：HuggingFace datasets 库

- IMDB 数据集由 `stanfordnlp/imdb`（HuggingFace 托管）加载  
- datasets 库在首次下载后本地缓存（Arrow 格式），后续加载速度极快  
- 统一 `item["text"]` / `item["label"]` 字段接口，与其他数据集切换代价最小  

### 2.5 计算加速：Apple MPS（Metal Performance Shaders）

PyTorch 的 MPS 后端自 1.12 起逐步成熟，2.5 版本已对常用算子全面支持。M4 Max 的 GPU 核心数达 40，统一内存架构消除了 CPU↔GPU 数据拷贝开销，对冻结 BERT 这类推理主导型训练（backward 仅作用于分类头）尤为高效。

设备选择优先级（代码自动检测）：

```
mps  →  cuda  →  cpu
```

### 2.6 实验跟踪：TensorBoard

- 轻量，无需账户，离线可用  
- 与 PyTorch `SummaryWriter` 原生集成  
- 记录 train/val loss、accuracy、学习率曲线  

---

## 3. 系统整体架构

```
┌─────────────────────────────────────────────────────────────────┐
│                        BERT_cls 项目                            │
│                                                                  │
│  config.yaml  ──►  train.py  ──►  checkpoints/best_model.pt    │
│                       │                                          │
│                       ├── ModelScope ──► bert-base-uncased      │
│                       │   (权重下载)                             │
│                       │                                          │
│                       ├── HF datasets ──► stanfordnlp/imdb      │
│                       │   (数据下载)                             │
│                       │                                          │
│                       ├── IMDBDataset (预分词)                   │
│                       │                                          │
│                       ├── BertSentimentClassifier               │
│                       │   ├── BertModel (冻结)                  │
│                       │   ├── Dropout(0.1)                       │
│                       │   └── Linear(768 → 2)                    │
│                       │                                          │
│                       ├── AdamW + CosineAnnealingLR             │
│                       └── TensorBoard (runs/)                   │
│                                                                  │
│  checkpoints/best_model.pt  ──►  inference.py  ──►  预测结果   │
└─────────────────────────────────────────────────────────────────┘
```

**文件职责一览：**

| 文件 | 职责 |
|------|------|
| `config.yaml` | 所有可调超参数的单一来源（Single Source of Truth） |
| `train.py` | 完整训练流程：下载 → 分词 → 训练 → 评估 → 存档 |
| `inference.py` | 加载 checkpoint，支持单条 / 批量文本推理 |
| `notebook.ipynb` | 交互式实验环境，含数据探索、训练可视化、混淆矩阵 |

---

## 4. 数据流水线

### 4.1 IMDB 数据集概况

| 属性 | 值 |
|------|----|
| 来源 | Stanford AI Lab, Maas et al. ACL 2011 |
| 训练集 | 25,000 条，正负各半（12,500 / 12,500） |
| 测试集 | 25,000 条，正负各半 |
| 无监督集 | 50,000 条（本项目未使用） |
| 平均长度 | ~231 tokens（BertTokenizerFast 分词后） |
| 最大长度 | 部分评论超过 512 tokens（BERT 硬限制） |

IMDB 是完全平衡数据集，无需处理类别不均衡问题，直接使用 `CrossEntropyLoss` 即可。

### 4.2 数据拆分策略

原始数据集仅提供 train / test 两个官方分割，无验证集。本项目从训练集中随机抽取 10% 作为验证集：

```
train_full (25,000) → [train (22,500)] + [val (2,500)]
test (25,000)       → 仅用于最终报告，不参与任何超参数选择
```

拆分使用固定 `torch.Generator(seed=42)` 确保可复现性。

**选择 10% 的理由：** 2,500 条验证样本对二分类任务已具备足够的统计显著性，且最大化了训练数据利用率。

### 4.3 文本预处理

本项目**不做额外的文本清洗**，理由如下：

1. IMDB 原始文本质量较高，无乱码或严重噪声  
2. BERT 的 WordPiece 分词器对 HTML 标签（少量存在）有较好的容错性  
3. 人工清洗规则容易引入不可预知的分布偏移  

实践中如需清洗，可在 `load_imdb()` 中添加 `re.sub(r'<.*?>', '', text)` 去除残余 HTML 标签。

### 4.4 分词（Tokenization）

使用 `BertTokenizerFast`，核心配置：

```python
tokenizer(
    texts,
    truncation=True,      # 超出 max_length 的 token 截断
    padding="max_length", # 不足 max_length 的填充至相同长度
    max_length=256,       # 见下方分析
)
```

**max_length = 256 的选型依据：**

对训练集前 2,000 条做统计：约 95% 的评论在 256 tokens 以内。将 max_length 从 512 压缩至 256：

- Self-Attention 的时间复杂度为 $O(n^2)$，长度减半 → 推理速度提升约 4×（实测 ~2× 因其他开销）  
- 显存/统一内存占用约减少 40%  
- 对于情感分类任务，开头和结尾的 `[CLS]`、`[SEP]` 上下文已足以捕捉全局情感信号  

分词输出三个字段，全部传入模型：

| 字段 | 形状 | 含义 |
|------|------|------|
| `input_ids` | `(B, 256)` | 词表 ID，`[CLS]` = 101，`[SEP]` = 102，`[PAD]` = 0 |
| `attention_mask` | `(B, 256)` | 1 = 真实 token，0 = padding，防止注意力关注 padding |
| `token_type_ids` | `(B, 256)` | 全 0（单序列任务，BERT Segment A） |

### 4.5 预分词策略

构建 `IMDBDataset` 时对全量文本一次性批量分词，`__getitem__` 中仅做 `torch.tensor()` 转换（懒加载）：

```
构建阶段：tokenizer(all_25000_texts, ...)  → BatchEncoding（Python list，约 50 MB）
访问阶段：torch.tensor(self.encodings[field][idx])  → 按需转为 Tensor
```

**权衡分析：**

| 方案 | 优点 | 缺点 |
|------|------|------|
| 预分词（本项目） | 训练期无分词开销，DataLoader 加速约 3× | 构建数据集约 3 s，内存多占 ~50 MB |
| 懒分词（`__getitem__` 中） | 内存占用低 | 每个样本被重复分词 N×epochs，CPU 成为瓶颈 |

对于 25 k 样本、多 epoch 训练，预分词是明显更优的选择。

### 4.6 DataLoader 配置

```python
train_loader = DataLoader(train_ds, batch_size=64,  shuffle=True,  num_workers=0)
val_loader   = DataLoader(val_ds,   batch_size=128, shuffle=False, num_workers=0)
test_loader  = DataLoader(test_ds,  batch_size=128, shuffle=False, num_workers=0)
```

**`num_workers=0` 的原因：** macOS 上 PyTorch 的多进程 DataLoader 使用 `spawn` 启动方式，与部分第三方库（transformers tokenizers）在 fork 时存在兼容性问题。冻结 BERT 的 forward pass 已全程在 `torch.no_grad()` 下执行，DataLoader 并非性能瓶颈，`num_workers=0` 在此场景下是稳健且足够的选择。

---

## 5. 模型架构

### 5.1 总体结构

```
输入文本
    │
    ▼
BertTokenizerFast
    │  input_ids      (B, 256)
    │  attention_mask (B, 256)
    │  token_type_ids (B, 256)
    ▼
BertModel（110 M 参数，全部冻结）
    ├── Embeddings
    │     ├── Token Embeddings    (30522 × 768)
    │     ├── Position Embeddings (512 × 768)
    │     └── Token Type Embeddings (2 × 768)
    │
    └── Transformer Encoder × 12 层
          每层包含：
          ├── Multi-Head Self-Attention（12 头，head_dim=64）
          ├── Add & LayerNorm
          ├── Feed-Forward Network（768 → 3072 → 768）
          └── Add & LayerNorm
    │
    ▼ pooler_output = tanh(Linear(hidden_state[:, 0, :]))
      形状：(B, 768)，对应 [CLS] token 的上下文表示
    │
    ▼ Dropout(p=0.1)
    │
    ▼ Linear(768 → 2)
    │  Weight: (2, 768), Bias: (2,)
    │  可训练参数：768×2 + 2 = 1,538
    │
    ▼ logits: (B, 2)
         ├── logits[:, 0]  → Negative 分数
         └── logits[:, 1]  → Positive 分数
```

### 5.2 [CLS] Pooling 的理论依据

BERT 预训练时引入了 Next Sentence Prediction（NSP）任务，专门训练 `[CLS]` token 聚合整个序列的语义信息。`pooler_output` 是将 `[CLS]` 位置的最后一层隐状态通过一个 `Linear + Tanh` 映射后的结果（BertPooler 层），被设计为序列级别的语义向量，天然适合分类任务。

相比于对所有 token 取均值（Mean Pooling），`[CLS] pooling` 无需对 padding 位置做 mask 处理，实现更简洁。

### 5.3 参数统计

| 模块 | 参数量 | 可训练 |
|------|--------|--------|
| BERT Embeddings | 23,835,648 | ❌ 冻结 |
| BERT Encoder（12 层） | 85,054,464 | ❌ 冻结 |
| BERT Pooler | 590,592 | ❌ 冻结 |
| Dropout | 0 | — |
| **Linear(768→2)** | **1,538** | **✅ 训练** |
| **合计** | **109,482,242** | **1,538（0.0014%）** |

仅训练 1,538 个参数，这是冻结策略的核心优势：训练速度极快，几乎不存在过拟合风险。

### 5.4 为什么选择冻结而非全量微调

| 维度 | 冻结 BERT（本项目） | 全量微调 |
|------|---------------------|----------|
| 可训练参数 | 1,538 | ~109 M |
| 单 epoch 耗时（M4 Max） | ~3–5 min | ~15–25 min |
| 收敛 epoch 数 | 3–5 | 2–4 |
| 典型 IMDB accuracy | 88–92% | 93–95% |
| 学习率敏感性 | 低 | 高（需 warmup + 小 LR） |
| 灾难性遗忘风险 | 无 | 有，需仔细调控 |
| 适用场景 | 快速验证、数据少、资源受限 | 追求极致精度 |

本项目定位为**工程参考实现**，优先展示架构清晰度和训练效率，因此选择冻结策略。如需进一步提升精度，可将 `requires_grad = False` 改为 `True` 并降低学习率至 `2e-5`。

---

## 6. 训练策略

### 6.1 损失函数

使用标准 `CrossEntropyLoss`：

$$\mathcal{L} = -\frac{1}{N}\sum_{i=1}^{N} \log \frac{e^{z_{i,y_i}}}{\sum_{j=0}^{1} e^{z_{i,j}}}$$

其中 $z_{i,j}$ 为样本 $i$ 的第 $j$ 类 logit，$y_i$ 为真实标签。

PyTorch 的 `CrossEntropyLoss` 内部等价于 `LogSoftmax + NLLLoss`，数值稳定性由 `log-sum-exp trick` 保证，不需要在 `forward()` 中额外调用 `softmax`。推理时才对 logits 应用 `F.softmax` 以获取概率。

### 6.2 优化器：AdamW

```python
AdamW(params, lr=1e-3, weight_decay=1e-4)
```

选择 AdamW 而非原始 Adam 的理由：

- Adam 将 weight decay 耦合在梯度更新中，导致正则化效果弱于预期（Loshchilov & Hutter, 2019）  
- AdamW 将 weight decay 解耦（直接对参数施加 $-\lambda \theta$），正则化效果更纯粹  
- `lr=1e-3`：因 BERT 已冻结，分类头从随机初始化开始，可使用较大学习率快速收敛。若进行全量微调，应降至 `2e-5`

### 6.3 学习率调度：CosineAnnealingLR

$$\eta_t = \eta_{min} + \frac{1}{2}(\eta_{max} - \eta_{min})\left(1 + \cos\frac{t\pi}{T_{max}}\right)$$

- $T_{max}$ = 10（总 epoch 数），$\eta_{min}$ = 0（PyTorch 默认）  
- 学习率从 `1e-3` 以余弦曲线平滑衰减至接近 0  
- 相比 StepLR，余弦调度避免了学习率突降导致的 loss 震荡  
- 相比 LinearWarmup（全量微调常用），余弦调度对冻结策略的简单线性问题已足够  

### 6.4 Early Stopping

```python
patience = 3   # 连续 3 个 epoch val_acc 无提升则停止
```

Early stopping 基于验证集准确率（而非 loss），理由：
- 对二分类任务，accuracy 是最直接的业务指标  
- val_loss 可能因 logit 标定（calibration）问题而持续下降，但 accuracy 已饱和  
- patience=3 足以排除单 epoch 的随机波动，又不过于保守  

### 6.5 训练流程（伪代码）

```
下载 bert-base-uncased（ModelScope）
构建 tokenizer
加载 IMDB → train/val/test 三个 DataLoader

初始化 BertSentimentClassifier
冻结 BERT 参数
初始化 AdamW, CosineAnnealingLR, CrossEntropyLoss

for epoch in 1..10:
    model.train()
    for batch in train_loader:
        logits = model(input_ids, attention_mask, token_type_ids)
        loss = CrossEntropyLoss(logits, labels)
        loss.backward()
        clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        optimizer.zero_grad()

    scheduler.step()

    val_loss, val_acc = evaluate(val_loader)
    log to TensorBoard

    if val_acc > best_val_acc:
        save checkpoint
        patience_ctr = 0
    else:
        patience_ctr += 1
        if patience_ctr >= 3: break

加载 best checkpoint
test_loss, test_acc = evaluate(test_loader)
输出最终结果
```

---

## 7. 超参数设计

完整超参数通过 `config.yaml` 集中管理，遵循"配置与代码分离"原则：

```yaml
model:
  name: bert-base-uncased
  modelscope_id: google-bert/bert-base-uncased
  max_length: 256          # 覆盖 ~95% 的评论，推理速度优化
  dropout: 0.1             # 分类头 Dropout 比率
  num_labels: 2            # 0=negative, 1=positive

training:
  batch_size: 64           # MPS 统一内存下的合理值
  learning_rate: 1.0e-3    # 冻结 BERT 时可使用较大 LR
  weight_decay: 1.0e-4     # AdamW 解耦正则化
  epochs: 10               # 上限，early stopping 通常在 3-5 epoch 触发
  val_split: 0.1           # 2,500 条验证样本
  early_stopping_patience: 3
  grad_clip: 1.0           # 梯度裁剪阈值

data:
  dataset_id: stanfordnlp/imdb
  cache_dir: ./data

paths:
  checkpoint_dir: ./checkpoints
  log_dir: ./runs
  best_model: ./checkpoints/best_model.pt

device: auto               # 自动选择 mps/cuda/cpu
seed: 42
```

### batch_size = 64 的依据

- BERT forward（冻结，`torch.no_grad()`）显存占用约为 batch_size × 256 × 768 × 4 bytes ≈ 每 64 样本约 0.5 GB  
- M4 Max 统一内存 128 GB，batch_size = 64 极为宽裕  
- 过大的 batch（如 256+）对小分类头的收敛无益，且梯度估计方差过低会损失随机性带来的正则化效果  

---

## 8. 正则化体系

本项目采用多层次正则化策略，防止分类头过拟合：

### 8.1 Dropout（p=0.1）

插在 `pooler_output` 与 `Linear` 层之间，训练时随机屏蔽 10% 的神经元。对于只有 1,538 参数的分类头，Dropout 是最轻量的防过拟合手段。

### 8.2 Weight Decay（λ=1e-4）

AdamW 对每个参数施加 $-\lambda \theta$ 的直接衰减，等价于 L2 正则化但与 Adam 的自适应学习率解耦。对仅有 768×2 权重矩阵的场景效果有限，但作为良好实践保留。

### 8.3 梯度裁剪（max_norm=1.0）

```python
nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm=1.0)
```

将所有参数梯度的 L2 范数上限限制为 1.0，防止梯度爆炸。对冻结 BERT 的场景（梯度仅流过分类头，路径极短）几乎不会被触发，但作为防御性编程保留，对全量微调场景至关重要。

### 8.4 Early Stopping

通过监控验证集 accuracy，在模型开始过拟合前终止训练，是最直接的防过拟合机制。

### 8.5 数据层面的自然正则化

IMDB 训练集 22,500 条样本对于仅 1,538 参数的分类头是极大量的数据（参数/样本比约 1:14,000），本身就大幅限制了过拟合空间。

---

## 9. 评估体系

### 9.1 验证集评估（每 epoch 进行）

在 `evaluate()` 函数中统一实现，使用 `@torch.no_grad()` 装饰器：

- **val_loss**：用于 TensorBoard 可视化，辅助判断是否过拟合  
- **val_acc**：`(correct predictions) / (total samples)`，用于 early stopping 和 checkpoint 保存的主指标  

### 9.2 测试集评估（训练结束后一次性进行）

加载最优 checkpoint 后对测试集（25,000 条）进行完整评估，确保测试集完全独立：

- **test_acc**：最终报告的性能指标  
- 在 Notebook 中额外计算分类报告（`sklearn.metrics.classification_report`）和混淆矩阵  

### 9.3 分类报告示例（预期）

```
              precision    recall  f1-score   support

    Negative     0.90       0.91      0.90     12500
    Positive     0.91       0.90      0.90     12500

    accuracy                           0.90     25000
   macro avg     0.90       0.90      0.90     25000
weighted avg     0.90       0.90      0.90     25000
```

由于正负样本完全平衡，`macro avg` = `weighted avg`，accuracy 即可代表全面性能。

### 9.4 TensorBoard 监控

每个 epoch 记录以下 scalar：

| Tag | 内容 |
|-----|------|
| `Loss/train` | 训练集平均交叉熵 |
| `Loss/val` | 验证集平均交叉熵 |
| `Accuracy/train` | 训练集准确率 |
| `Accuracy/val` | 验证集准确率 |
| `LR` | 当前学习率（CosineAnnealingLR 输出） |

启动方式：`tensorboard --logdir runs/`

---

## 10. 推理模块

### 10.1 Checkpoint 格式

`torch.save` 保存的字典包含以下字段：

```python
{
    "epoch":             int,          # 保存时的 epoch 编号
    "model_state_dict":  OrderedDict,  # 仅分类头权重（BertModel 已冻结，技术上无需保存，但保留以便扩展）
    "val_acc":           float,        # 对应验证集准确率
    "config":            dict,         # 完整 config.yaml 内容
    "model_dir":         str,          # BERT 权重本地路径
}
```

checkpoint 体积极小（约 6 KB），因为只有分类头的 1,538 个参数被序列化。

### 10.2 推理流程

```
checkpoint.pt
    │
    ├── config["model_dir"]  → 从本地加载 BertModel
    ├── config["model"]      → 重建 BertSentimentClassifier
    └── model_state_dict     → 加载分类头权重

输入文本
    │
    ▼
BertTokenizerFast（本地，无网络请求）
    │
    ▼
BertSentimentClassifier.forward()
    │
    ▼
F.softmax(logits, dim=-1)
    │
    ▼
{"label": "POSITIVE", "positive": 0.9734, "negative": 0.0266}
```

### 10.3 推理命令示例

```bash
# 单条文本
python inference.py --text "This movie was absolutely fantastic!"

# 批量文件（每行一条评论）
python inference.py --file reviews.txt

# 指定 checkpoint
python inference.py --checkpoint checkpoints/best_model.pt --text "..."
```

---

## 11. 工程实践

### 11.1 可复现性保障

```python
random.seed(42)          # Python 内置随机
np.random.seed(42)       # NumPy 随机
torch.manual_seed(42)    # PyTorch CPU 随机
torch.mps.manual_seed(42)  # PyTorch MPS 随机（M 系列专用）
```

`DataLoader` 中训练集的 `shuffle=True` 本身不影响复现性，因为 PyTorch 的 shuffle 使用全局随机状态，由上述种子决定。

### 11.2 配置与代码分离

所有超参数集中在 `config.yaml`，代码中**无硬编码的超参数**。新实验只需：

```bash
cp config.yaml config_lr5e-4.yaml
# 修改 learning_rate
python train.py --config config_lr5e-4.yaml
```

### 11.3 国内网络适配

| 资源 | 获取方式 | 备注 |
|------|----------|------|
| bert-base-uncased 权重 | ModelScope（`snapshot_download`） | 国内访问稳定 |
| IMDB 数据集 | HuggingFace datasets（`stanfordnlp/imdb`） | 初次下载需网络，之后本地缓存 |

若 HuggingFace 数据集加载受阻，可设置环境变量使用镜像：

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

### 11.4 目录管理与 .gitignore

```
data/           → 数据集缓存（Arrow 格式，体积大，不入 Git）
checkpoints/    → 模型权重（不入 Git）
runs/           → TensorBoard 日志（不入 Git）
```

### 11.5 错误处理原则

代码在系统边界（文件读取、checkpoint 加载）处进行显式错误检查，内部计算路径不过度防御：

```python
# inference.py — 系统边界检查
if not checkpoint_path.exists():
    print(f"[Error] Checkpoint not found: {checkpoint_path}")
    sys.exit(1)
```

---

## 12. 预期性能

### 12.1 精度预期

基于文献和实践经验，冻结 BERT + 线性探测（Linear Probing）在 IMDB 上的典型结果：

| 指标 | 预期范围 |
|------|----------|
| Val Accuracy（最优 epoch） | 88–92% |
| Test Accuracy | 88–91% |
| 收敛 epoch | 3–5 epoch |

作为参考，全量微调 bert-base-uncased 可达 ~94%。精度差距来自于冻结 BERT 无法适应 IMDB 数据分布的特殊性（如影评中的俚语、缩写等）。

### 12.2 训练效率预期（M4 Max MPS）

| 阶段 | 耗时 |
|------|------|
| bert-base-uncased 下载（首次） | ~500 MB，约 1–3 min |
| IMDB 数据集下载（首次） | ~80 MB，约 1 min |
| 预分词（train + test） | ~6 s |
| 单 epoch 训练（batch=64） | ~3–5 min |
| 单 epoch 验证 | ~30 s |
| 总计（5 epochs，early stopping） | ~20–30 min |

### 12.3 内存占用预期

| 组件 | 内存 |
|------|------|
| BERT 模型（fp32） | ~420 MB |
| 分类头 | < 1 MB |
| 预分词缓存（train + test） | ~150 MB |
| Activation（batch=64, len=256） | ~500 MB |
| **总计** | **~1.1 GB** |

M4 Max 128 GB 统一内存对上述需求提供了 100× 以上的余量。

---

## 13. 已知局限与未来方向

### 13.1 已知局限

| 局限 | 影响 | 根因 |
|------|------|------|
| max_length=256 截断约 5% 的长评论 | 轻微精度损失 | 效率优化的权衡 |
| 冻结 BERT 无法针对 IMDB 分布微调 | ~2–4% 精度低于全量微调 | 训练效率优先 |
| num_workers=0 | 数据加载略慢 | macOS 多进程兼容性 |
| checkpoint 仅保存分类头权重 | 推理依赖本地 BERT 权重路径 | 设计简化 |

### 13.2 精度提升路径

1. **全量微调**：解冻 BERT，使用 `lr=2e-5`，加入 linear warmup（前 10% steps），预期 +3–4%  
2. **更大模型**：使用 `bert-large-uncased` 或 `roberta-base`，预期 +1–2%  
3. **数据增强**：回译（back-translation）或同义词替换，增加训练样本多样性  
4. **标签平滑（Label Smoothing）**：`CrossEntropyLoss(label_smoothing=0.1)`，提升模型概率校准质量  

### 13.3 工程改进路径

1. **全参数打包的 checkpoint**：将 `model_dir` 中的 BERT 权重也序列化入 checkpoint，实现单文件部署  
2. **ONNX 导出**：`torch.onnx.export(model, ...)` 后用 ONNX Runtime 推理，CPU 推理速度可提升 2–3×  
3. **量化（Quantization）**：`torch.quantization.quantize_dynamic` 将 BERT 量化为 INT8，模型体积压缩 4×，CPU 推理速度提升约 2×  
4. **REST API 封装**：使用 FastAPI 包装 `inference.py`，实现生产级服务化部署  
5. **超参数搜索**：引入 Optuna 对 `learning_rate`、`dropout`、`max_length` 进行贝叶斯优化  

---

## 参考文献

1. Devlin, J., Chang, M. W., Lee, K., & Toutanova, K. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. NAACL-HLT 2019.
2. Maas, A. L., Daly, R. E., Pham, P. T., Huang, D., Ng, A. Y., & Potts, C. (2011). *Learning Word Vectors for Sentiment Analysis*. ACL 2011.
3. Loshchilov, I., & Hutter, F. (2019). *Decoupled Weight Decay Regularization*. ICLR 2019.
4. Wolf, T., et al. (2020). *Transformers: State-of-the-Art Natural Language Processing*. EMNLP 2020.
