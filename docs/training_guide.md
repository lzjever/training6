# 语义搜索引擎训练教程 - 详细讲解稿

## 目录

1. [实验1: 准备数据集](#实验1-准备数据集)
2. [实验2: 定义简单的Embedding模型](#实验2-定义简单的embedding模型)
3. [实验3: 训练模型](#实验3-训练模型)
4. [实验4: 测试模型](#实验4-测试模型)

---

## 实验1: 准备数据集

### 目标
生成三元组格式的训练数据，这是语义搜索模型训练的基础。

### 核心概念：三元组（Triplet）

三元组是语义搜索模型训练的核心数据结构，由三个部分组成：

- **Anchor（锚点）**: 基准句子
- **Positive（正例）**: 与anchor意思相近的句子
- **Negative（负例）**: 与anchor意思不相关的句子

### 为什么需要三元组？

通过向模型展示大量三元组，我们的训练目标变得非常明确：
- **拉近** anchor和positive在向量空间中的距离
- **推远** anchor和negative在向量空间中的距离

### 负例选择策略

一个好的负例不应是完全不相关的句子，而应该是那些"看似相关但实则不同"的"硬负例（hard negatives）"。

在我们的实现中，我们使用了两种策略：
1. **随机负例**: 从完全不相关的句子集合中选择
2. **批内负例**: 将同一批次中其他样本的positive用作当前样本的negative

批内负例策略的优势：
- 极大地丰富了负例的多样性
- 显著提升了计算效率
- 使得在大规模数据集上的训练在计算上变得可行

### 代码解析

```python
def generate_training_triplets() -> List[Tuple[str, str, str]]:
    # 定义语义相似的句子对
    similar_pairs = [
        ("How old are you?", "What is your age?"),
        ("你好吗？", "你怎么样？"),
        # ... 更多相似对
    ]
    
    # 定义不相关的句子（用作负例）
    unrelated_sentences = [
        "The sky is blue today.",
        "I like to eat pizza.",
        # ... 更多不相关句子
    ]
    
    # 生成三元组
    triplets = []
    for anchor, positive in similar_pairs:
        for negative in unrelated_sentences:
            if negative != anchor and negative != positive:
                triplets.append((anchor, positive, negative))
    
    return triplets
```

### 运行实验1

```bash
python scripts/01_prepare_data.py
```

**预期输出**:
- 生成 `data/train_triplets.json` 包含训练三元组
- 生成 `data/test_queries.json` 包含测试查询

---

## 实验2: 定义简单的Embedding模型

### 目标
创建一个简单的神经网络模型，将文本转换为固定维度的向量嵌入。

### 模型架构

我们的 `SimpleEmbeddingModel` 包含以下组件：

1. **词嵌入层 (Embedding Layer)**
   - 将词汇索引转换为向量
   - 输入: 词汇索引序列
   - 输出: 词嵌入向量

2. **LSTM层**
   - 捕获序列信息
   - 使用双向LSTM以捕获前后文信息
   - 输入: 词嵌入序列
   - 输出: 序列表示

3. **全连接层 (Fully Connected Layers)**
   - 将LSTM输出映射到最终嵌入维度
   - 包含ReLU激活和Dropout正则化

4. **层归一化 (Layer Normalization)**
   - 稳定训练过程

5. **L2归一化**
   - 将向量归一化到单位长度
   - 方便计算余弦相似度

### 为什么使用简单的模型？

在实际应用中，我们会使用预训练的模型（如BERT、SBERT）。但为了教学目的，我们使用简单的神经网络来：
- 理解embedding模型的基本原理
- 在CPU上快速运行
- 避免复杂的依赖

### 简单分词器

我们实现了一个基于字符的简单分词器。在实际应用中，应该使用更专业的tokenizer（如BERT的tokenizer）。

### 代码解析

```python
class SimpleEmbeddingModel(nn.Module):
    def __init__(self, vocab_size=1000, embedding_dim=128, 
                 hidden_dim=256, output_dim=64):
        super().__init__()
        
        # 词嵌入层
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        
        # LSTM层（双向）
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, 
                           batch_first=True, bidirectional=True)
        
        # 全连接层
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, output_dim)
        )
        
        self.layer_norm = nn.LayerNorm(output_dim)
    
    def forward(self, text_indices):
        # 1. 词嵌入
        embedded = self.embedding(text_indices)
        
        # 2. LSTM处理
        lstm_out, _ = self.lstm(embedded)
        last_hidden = lstm_out[:, -1, :]  # 取最后一个时间步
        
        # 3. 全连接层
        output = self.fc(last_hidden)
        
        # 4. 层归一化
        output = self.layer_norm(output)
        
        # 5. L2归一化
        output = nn.functional.normalize(output, p=2, dim=1)
        
        return output
```

### 运行实验2

```bash
python scripts/02_simple_model.py
```

**预期输出**:
- 显示模型结构
- 测试文本编码
- 计算句子相似度示例

---

## 实验3: 训练模型

### 目标
使用三元组损失函数训练模型，学习语义相似度。

### 核心概念：三元组损失函数 (Triplet Loss)

三元组损失函数是实现"拉近正例，推远负例"目标的数学工具。

#### 数学表达式

```
Loss = max(||anchor - positive|| - ||anchor - negative|| + margin, 0)
```

其中：
- `||anchor - positive||`: anchor和positive之间的距离
- `||anchor - negative||`: anchor和negative之间的距离
- `margin (ε)`: 边界值，要求正例对的距离至少要比负例对的距离小ε

#### 直观理解

- 如果 `||anchor - positive||` 已经小于 `||anchor - negative|| - margin`，损失为0，模型无需调整
- 否则，模型需要调整参数，使正例更近，负例更远

### 训练流程

1. **加载数据**: 从JSON文件加载三元组
2. **创建模型**: 初始化SimpleEmbeddingModel
3. **定义损失**: 使用TripletLoss
4. **优化器**: 使用Adam优化器
5. **训练循环**: 
   - 前向传播：计算三个嵌入向量
   - 计算损失
   - 反向传播：更新模型参数

### 评估指标

在训练过程中，我们监控：
- **平均正例距离**: anchor和positive的平均距离（越小越好）
- **平均负例距离**: anchor和negative的平均距离（越大越好）
- **距离差 (margin)**: 负例距离 - 正例距离（越大越好）

### 代码解析

```python
class TripletLoss(nn.Module):
    def __init__(self, margin=0.5):
        super().__init__()
        self.margin = margin
    
    def forward(self, anchor, positive, negative):
        # 计算距离（L2距离的平方）
        pos_distance = torch.sum((anchor - positive) ** 2, dim=1)
        neg_distance = torch.sum((anchor - negative) ** 2, dim=1)
        
        # 三元组损失
        loss = torch.clamp(pos_distance - neg_distance + self.margin, min=0.0)
        
        return loss.mean()
```

### 训练技巧

1. **学习率**: 使用较小的学习率（0.001）确保稳定训练
2. **批次大小**: 较小的批次（16）适合CPU训练
3. **Epochs**: 10个epoch通常足够看到效果
4. **模型保存**: 保存margin最大的模型

### 运行实验3

```bash
python scripts/03_train_model.py
```

**预期输出**:
- 显示训练配置
- 每个epoch的训练损失
- 评估指标（正例距离、负例距离、margin）
- 保存最佳模型到 `models/best_model.pt`

**训练时间**: 在CPU上，10个epoch大约需要几分钟到十几分钟，取决于数据集大小。

---

## 实验4: 测试模型

### 目标
使用训练好的模型进行语义搜索测试，评估模型性能。

### 语义搜索流程

1. **离线索引阶段**:
   - 使用训练好的模型将所有文档转换为向量
   - 存储向量（在实际应用中，使用向量数据库）

2. **在线查询阶段**:
   - 将查询文本转换为向量
   - 计算查询向量与所有文档向量的相似度
   - 返回相似度最高的Top-K个文档

### 相似度计算：余弦相似度

对于归一化的向量，我们使用余弦相似度：

```
Cosine Similarity(A, B) = (A · B) / (||A|| ||B||) = A · B
```

（因为向量已归一化，||A|| = ||B|| = 1）

结果范围: [-1, 1]，但在我们的实现中，由于使用L2归一化，结果通常在[0, 1]范围内。

### 评估指标

1. **Precision@1**: 排名第一的结果是相关文档的比例
2. **Recall@3**: 前3个结果中包含至少一个相关文档的比例

### 代码解析

```python
def semantic_search(query, documents, model, tokenizer, device, top_k=3):
    # 编码查询和文档
    query_emb = encode_texts(model, tokenizer, [query], device)
    doc_embs = encode_texts(model, tokenizer, documents, device)
    
    # 计算余弦相似度
    similarities = cosine_similarity(query_emb, doc_embs)[0]
    
    # 排序并返回top_k
    top_indices = np.argsort(similarities)[::-1][:top_k]
    
    results = [(documents[i], similarities[i]) for i in top_indices]
    
    return results
```

### 运行实验4

```bash
python scripts/04_test_model.py
```

**预期输出**:
- 语义搜索演示：展示不同查询的搜索结果
- 测试集评估：显示Precision@1和Recall@3指标

### 预期结果

经过训练后，模型应该能够：
- 将语义相似的句子映射到相近的向量空间位置
- 在搜索时，优先返回语义相关的文档
- 即使查询和文档的字面表达不同，也能找到相关结果

例如：
- 查询 "How old are you?" 应该能找到 "What is your age?"
- 查询 "你好吗？" 应该能找到 "你怎么样？"

---

## 总结

通过这四个实验，我们完成了：

1. ✅ **数据准备**: 理解三元组数据的结构和重要性
2. ✅ **模型定义**: 理解embedding模型的基本架构
3. ✅ **模型训练**: 理解三元组损失函数和训练过程
4. ✅ **模型应用**: 理解语义搜索的工作原理

### 关键收获

1. **三元组是核心**: 三元组数据格式是语义搜索模型训练的基础
2. **损失函数驱动学习**: 三元组损失函数明确地指导模型学习语义相似度
3. **向量空间映射**: 模型学习将语义关系映射到向量空间中的几何关系
4. **相似度计算**: 通过计算向量相似度实现语义搜索

### 下一步

1. **扩展数据集**: 使用更大、更多样化的数据集
2. **改进模型**: 使用预训练模型（如SBERT）作为基础
3. **优化训练**: 尝试不同的超参数和训练策略
4. **实际应用**: 集成到实际项目中，使用向量数据库（如Qdrant、Milvus）

### 常见问题

**Q: 为什么模型在CPU上训练很慢？**
A: 神经网络训练需要大量计算。如果可能，使用GPU可以显著加速。对于教学目的，我们使用小规模模型和数据集，在CPU上也能在合理时间内完成。

**Q: 如何提高模型性能？**
A: 
- 使用更大的数据集
- 使用预训练模型（如SBERT）
- 调整超参数（学习率、margin等）
- 使用更复杂的模型架构

**Q: 实际应用中应该使用什么？**
A: 
- 使用预训练的SBERT模型
- 使用专业的tokenizer（如BERT tokenizer）
- 使用向量数据库存储和检索
- 考虑使用GPU加速

---

## 参考资料

- [Sentence Transformers Documentation](https://www.sbert.net/)
- [Triplet Loss in Deep Learning](https://towardsdatascience.com/triplet-loss-algorithm-explained-3f1c9b8e2c5a)
- [Semantic Search with Embeddings](https://www.pinecone.io/learn/semantic-search/)

