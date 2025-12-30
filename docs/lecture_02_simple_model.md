# 实验2讲稿：定义简单的Embedding模型

## 开场介绍

大家好，欢迎来到实验2。在上一课中，我们准备了三元组数据。今天我们要学习如何构建一个神经网络模型，将文本转换为固定维度的向量嵌入（embedding）。这个模型是整个语义搜索引擎的核心组件。我们将从模型架构、数学原理、代码实现三个层面深入讲解。

## 一、Embedding模型的核心思想

### 1.1 什么是文本嵌入？

文本嵌入是将文本映射到高维向量空间的过程：
$$f: \text{Text} \rightarrow \mathbb{R}^d$$

其中 $d$ 是嵌入维度（在我们的模型中 $d=64$）。

**关键特性**：
1. **语义相似性**：语义相似的文本在向量空间中距离更近
2. **固定维度**：所有文本都映射到相同维度的向量
3. **归一化**：向量经过L2归一化，长度为1，便于计算余弦相似度

### 1.2 向量空间中的语义关系

在训练好的模型中：
- 相似句子：$||f(\text{"How old are you?"}) - f(\text{"What is your age?"})||_2 \approx 0.1$
- 不相似句子：$||f(\text{"How old are you?"}) - f(\text{"I like pizza"})||_2 \approx 1.4$

余弦相似度公式：
$$\text{cosine}(v_1, v_2) = \frac{v_1 \cdot v_2}{||v_1|| \cdot ||v_2||} = v_1 \cdot v_2$$

（因为向量已归一化，$||v_1|| = ||v_2|| = 1$）

## 二、模型架构详解

### 2.1 整体架构

我们的 `SimpleEmbeddingModel` 包含以下组件：

```
输入文本 → 分词器 → 词索引序列 → 词嵌入层 → 位置编码 → 
Transformer编码器 → 平均池化 → 全连接层 → 层归一化 → 
L2归一化 → 输出向量
```

### 2.2 各组件数学描述

#### 2.2.1 词嵌入层（Embedding Layer）

将词汇索引转换为密集向量：
$$E \in \mathbb{R}^{V \times d_e}$$

其中：
- $V$ 是词汇表大小（vocab_size = 1000）
- $d_e$ 是嵌入维度（embedding_dim = 128）

对于输入序列 $x = [x_1, x_2, ..., x_L]$（$L$ 是序列长度）：
$$\text{Embed}(x) = [E[x_1], E[x_2], ..., E[x_L]] \in \mathbb{R}^{L \times d_e}$$

#### 2.2.2 位置编码（Positional Encoding）

为序列添加位置信息。我们使用可学习的位置编码：
$$P \in \mathbb{R}^{1 \times L_{max} \times d_e}$$

其中 $L_{max} = 50$ 是最大序列长度。

编码后的序列：
$$\text{PosEnc}(x) = \text{Embed}(x) + P[:, :L, :]$$

#### 2.2.3 Transformer编码器

Transformer编码器使用多头自注意力机制捕获序列中的长距离依赖。

**自注意力机制**：
$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

其中：
- $Q, K, V$ 分别是查询、键、值矩阵
- $d_k$ 是键的维度（在我们的模型中 $d_k = d_e / \text{num_heads} = 128/8 = 16$）

**多头注意力**（8个头）：
$$\text{MultiHead}(X) = \text{Concat}(\text{head}_1, ..., \text{head}_8)W^O$$

每个头：
$$\text{head}_i = \text{Attention}(XW_i^Q, XW_i^K, XW_i^V)$$

**前馈网络**：
$$\text{FFN}(x) = \text{ReLU}(xW_1 + b_1)W_2 + b_2$$

其中 $W_1 \in \mathbb{R}^{d_e \times d_h}$，$d_h = 256$ 是隐藏层维度。

**层归一化**：
$$\text{LayerNorm}(x) = \gamma \odot \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta$$

其中 $\mu$ 和 $\sigma^2$ 是均值和方差，$\gamma$ 和 $\beta$ 是可学习参数。

**Transformer编码器层**（2层）：
```
X_0 = PosEnc(x)
for l in [1, 2]:
    X_l' = LayerNorm(X_{l-1} + MultiHead(X_{l-1}))
    X_l = LayerNorm(X_l' + FFN(X_l'))
```

#### 2.2.4 平均池化（Mean Pooling）

将序列表示聚合为单个向量，同时处理padding：

$$\text{Pool}(X) = \frac{\sum_{i=1}^{L} m_i \cdot X_i}{\sum_{i=1}^{L} m_i + \epsilon}$$

其中 $m_i \in \{0, 1\}$ 是mask（1表示非padding位置，0表示padding）。

#### 2.2.5 全连接层

将Transformer输出映射到最终嵌入维度：

$$\text{FC}(x) = W_2 \cdot \text{ReLU}(\text{Dropout}(W_1 x + b_1)) + b_2$$

其中：
- $W_1 \in \mathbb{R}^{d_e \times d_h}$，$W_2 \in \mathbb{R}^{d_h \times d_o}$
- $d_o = 64$ 是输出维度

#### 2.2.6 L2归一化

将向量归一化到单位长度：

$$f_{\text{final}}(x) = \frac{x}{||x||_2} = \frac{x}{\sqrt{\sum_{i=1}^{d_o} x_i^2}}$$

## 三、代码详细解析

### 3.1 模型初始化

```python
class SimpleEmbeddingModel(nn.Module):
    def __init__(self, vocab_size=1000, embedding_dim=128, 
                 hidden_dim=256, output_dim=64, 
                 num_heads=8, num_layers=2, max_seq_length=50):
        super(SimpleEmbeddingModel, self).__init__()
        
        self.embedding_dim = embedding_dim
        self.max_seq_length = max_seq_length
        
        # 词嵌入层
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        
        # 位置编码（可学习参数）
        self.pos_encoding = nn.Parameter(torch.zeros(1, max_seq_length, embedding_dim))
        
        # Transformer编码器
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,      # 128
            nhead=num_heads,            # 8
            dim_feedforward=hidden_dim, # 256
            dropout=0.1,
            activation='relu',
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, 
            num_layers=num_layers  # 2
        )
        
        # 全连接层
        self.fc = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),  # 128 -> 256
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, output_dim)      # 256 -> 64
        )
        
        # 层归一化
        self.layer_norm = nn.LayerNorm(output_dim)
```

**参数数量估算**：
- 词嵌入：$1000 \times 128 = 128,000$
- 位置编码：$1 \times 50 \times 128 = 6,400$
- Transformer编码器（2层，8头）：
  - 每层注意力：$4 \times 128 \times 128 = 65,536$（Q, K, V, O各一个）
  - 每层FFN：$128 \times 256 + 256 + 256 \times 128 + 128 = 98,304$
  - 2层：$(65,536 + 98,304) \times 2 = 327,680$
- 全连接层：$128 \times 256 + 256 + 256 \times 64 + 64 = 49,152$
- 层归一化：$64 \times 2 = 128$
- **总计**：约 $1,066,432$ 个参数

### 3.2 前向传播过程

```python
def forward(self, text_indices: torch.Tensor) -> torch.Tensor:
    batch_size, seq_length = text_indices.shape
    
    # 1. 词嵌入
    embedded = self.embedding(text_indices)  
    # [batch_size, seq_length, embedding_dim]
    
    # 2. 添加位置编码
    pos_emb = self.pos_encoding[:, :seq_length, :]
    embedded = embedded + pos_emb
    
    # 3. 创建padding mask
    padding_mask = (text_indices == 0)  # PAD_TOKEN=0
    # [batch_size, seq_length]
    
    # 4. Transformer编码器
    transformer_out = self.transformer_encoder(
        embedded, 
        src_key_padding_mask=padding_mask
    )  # [batch_size, seq_length, embedding_dim]
    
    # 5. 平均池化（忽略padding）
    mask = (~padding_mask).float().unsqueeze(-1)  
    # [batch_size, seq_length, 1]
    masked_output = transformer_out * mask
    seq_lengths = mask.sum(dim=1)  # [batch_size, 1]
    pooled = masked_output.sum(dim=1) / (seq_lengths + 1e-9)
    # [batch_size, embedding_dim]
    
    # 6. 全连接层
    output = self.fc(pooled)  # [batch_size, output_dim]
    
    # 7. 层归一化
    output = self.layer_norm(output)
    
    # 8. L2归一化
    output = nn.functional.normalize(output, p=2, dim=1)
    
    return output  # [batch_size, output_dim]
```

### 3.3 简单分词器

```python
class SimpleTokenizer:
    def __init__(self, vocab_size=1000):
        self.vocab_size = vocab_size
        self.char_to_idx = {}
        self.idx_to_char = {}
        
        # 特殊token
        self.PAD_TOKEN = 0
        self.UNK_TOKEN = 1
        
        # 构建词汇表
        chars = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
        chars += "0123456789 .,!?;:'\"-()[]{}<>/=+*&%$#@~`|\\_^"
        chars += "你好吗怎么样天气时间年龄名字喜欢学习编程技术人工智能"
        
        idx = 2
        for char in chars:
            if idx < vocab_size:
                self.char_to_idx[char] = idx
                self.idx_to_char[idx] = char
                idx += 1
    
    def encode(self, text: str, max_length=50) -> List[int]:
        indices = []
        for char in text[:max_length]:
            if char in self.char_to_idx:
                indices.append(self.char_to_idx[char])
            else:
                indices.append(self.UNK_TOKEN)  # 未知字符
        
        # 填充到max_length
        while len(indices) < max_length:
            indices.append(self.PAD_TOKEN)
        
        return indices
```

**分词器特点**：
- 基于字符级别（char-level），简单但有效
- 支持中英文混合
- 处理未知字符（UNK_TOKEN）
- 自动padding到固定长度

## 四、算法流程（白板演示）

### 4.1 文本到向量的完整流程

```
算法：文本嵌入
输入：文本 t，模型 M，分词器 T
输出：嵌入向量 v

1. // 分词和编码
2. indices ← T.encode(t, max_length=50)
3. // 词嵌入
4. E ← M.embedding(indices)  // [50, 128]
5. // 位置编码
6. P ← M.pos_encoding[:, :50, :]  // [1, 50, 128]
7. X ← E + P  // [50, 128]
8. // Transformer编码
9. mask ← (indices == 0)  // padding mask
10. X' ← M.transformer_encoder(X, mask)  // [50, 128]
11. // 池化
12. v_pooled ← mean(X', mask)  // [128]
13. // 全连接
14. v_fc ← M.fc(v_pooled)  // [64]
15. // 归一化
16. v_norm ← LayerNorm(v_fc)  // [64]
17. v ← L2_normalize(v_norm)  // [64]
18. return v
```

### 4.2 相似度计算

```
算法：计算文本相似度
输入：文本 t1, t2，模型 M，分词器 T
输出：相似度分数 s

1. v1 ← embed(t1, M, T)
2. v2 ← embed(t2, M, T)
3. s ← cosine_similarity(v1, v2)
4. return s
```

## 五、模型设计选择

### 5.1 为什么使用Transformer而不是LSTM？

1. **并行计算**：Transformer可以并行处理整个序列，LSTM必须顺序处理
2. **长距离依赖**：自注意力机制直接建模任意距离的依赖关系
3. **可解释性**：注意力权重可以可视化，理解模型关注什么

### 5.2 为什么使用平均池化而不是最大池化？

- **平均池化**：保留序列的整体信息，适合语义理解
- **最大池化**：只保留最显著的特征，可能丢失重要信息

### 5.3 为什么需要L2归一化？

1. **余弦相似度**：归一化后，点积等于余弦相似度
2. **数值稳定**：避免向量长度差异过大
3. **训练稳定**：归一化后的向量在单位球面上，梯度更稳定

## 六、模型测试与验证

### 6.1 测试代码

```python
def test_model():
    # 创建模型
    model = SimpleEmbeddingModel(
        vocab_size=1000,
        embedding_dim=128,
        hidden_dim=256,
        output_dim=64
    )
    
    # 创建分词器
    tokenizer = SimpleTokenizer(vocab_size=1000)
    
    # 测试文本
    test_texts = ["How old are you?", "What is your age?", "你好吗？"]
    
    # 编码
    batch_texts = [tokenizer.encode(text) for text in test_texts]
    batch_tensor = torch.tensor(batch_texts, dtype=torch.long)
    
    # 前向传播
    model.eval()
    with torch.no_grad():
        embeddings = model(batch_tensor)
        # [3, 64]
        
        # 计算相似度
        for i in range(len(test_texts)):
            for j in range(i+1, len(test_texts)):
                similarity = torch.cosine_similarity(
                    embeddings[i:i+1], 
                    embeddings[j:j+1]
                ).item()
                print(f"'{test_texts[i]}' vs '{test_texts[j]}': {similarity:.4f}")
```

### 6.2 预期输出

未训练的模型，相似度可能不准确（这是正常的）：
- "How old are you?" vs "What is your age?": 可能约 0.85-0.95
- "How old are you?" vs "你好吗？": 可能约 0.3-0.5

训练后，相似句子的相似度应该接近1.0。

## 七、实际应用中的改进方向

### 7.1 使用预训练模型

在实际应用中，应该使用预训练的Transformer模型：
- **BERT**：双向编码器，适合理解任务
- **SBERT**：专门为句子嵌入优化的模型
- **RoBERTa**：改进的BERT

### 7.2 更好的分词器

- **WordPiece**：BERT使用的分词方法
- **SentencePiece**：支持多语言的分词方法
- **BPE**：字节对编码

### 7.3 模型优化

- **知识蒸馏**：用大模型训练小模型
- **量化**：减少模型大小，加速推理
- **剪枝**：移除不重要的参数

## 八、总结与下一步

### 8.1 本实验要点

1. **模型架构**：理解Transformer编码器的各个组件
2. **数学原理**：掌握注意力机制、池化、归一化的数学公式
3. **代码实现**：能够实现基本的embedding模型
4. **向量空间**：理解文本如何在向量空间中表示

### 8.2 关键公式回顾

- 自注意力：$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$
- 余弦相似度：$\text{cosine}(v_1, v_2) = v_1 \cdot v_2$（归一化后）
- L2归一化：$v_{\text{norm}} = \frac{v}{||v||_2}$

### 8.3 下一步

运行脚本验证模型：
```bash
python scripts/02_simple_model.py
```

检查输出：
- 模型参数数量：约1,066,432个
- 输入输出形状：正确匹配
- 相似度计算：能够输出数值

下一课我们将学习如何使用三元组损失函数训练这个模型。

---

**讲稿使用提示**：
- 在白板上绘制Transformer架构图，标注各层维度
- 演示注意力机制的计算过程（Q, K, V矩阵）
- 解释为什么需要位置编码（展示无位置编码的问题）
- 对比平均池化和最大池化的效果
- 强调L2归一化对余弦相似度计算的重要性

