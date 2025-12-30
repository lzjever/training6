# 实验4讲稿：测试模型

## 开场介绍

大家好，欢迎来到实验4，也是我们语义搜索引擎训练教程的最后一课。在前三课中，我们完成了数据准备、模型定义和模型训练。今天我们要学习如何使用训练好的模型进行语义搜索，并评估模型的性能。这是将模型应用到实际场景的关键步骤。我们将深入讲解语义搜索的原理、相似度计算、评估指标，以及如何优化搜索性能。

## 一、语义搜索的核心原理

### 1.1 什么是语义搜索？

语义搜索不同于传统的关键词搜索：
- **关键词搜索**：匹配字面文本，例如搜索"年龄"只能找到包含"年龄"的文档
- **语义搜索**：理解语义，例如搜索"How old are you?"可以找到"What is your age?"

**核心思想**：将文本转换为向量，在向量空间中计算相似度。

### 1.2 语义搜索的数学表示

给定查询 $q$ 和文档集合 $D = \{d_1, d_2, ..., d_N\}$：

1. **编码阶段**：
   $$v_q = f(q), \quad v_{d_i} = f(d_i), \quad i = 1, 2, ..., N$$

2. **相似度计算**：
   $$s_i = \text{similarity}(v_q, v_{d_i}) = v_q \cdot v_{d_i}$$

3. **排序**：
   $$\text{rank}(D) = \text{argsort}([s_1, s_2, ..., s_N], \text{descending=True})$$

4. **返回Top-K**：
   $$\text{results} = \{d_{\text{rank}[1]}, d_{\text{rank}[2]}, ..., d_{\text{rank}[K]}\}$$

### 1.3 搜索流程

**离线索引阶段**（一次性）：
```
for each document d in corpus:
    v_d = model.encode(d)
    index.store(d, v_d)
```

**在线查询阶段**（实时）：
```
query = "How old are you?"
v_q = model.encode(query)
similarities = index.search(v_q, top_k=10)
return documents with highest similarities
```

## 二、相似度计算详解

### 2.1 余弦相似度

对于归一化的向量（$||v||_2 = 1$），余弦相似度等于点积：

$$\text{cosine}(v_1, v_2) = \frac{v_1 \cdot v_2}{||v_1||_2 \cdot ||v_2||_2} = v_1 \cdot v_2$$

**性质**：
- 范围：$[-1, 1]$（对于归一化向量，通常在 $[0, 1]$）
- 值越大，相似度越高
- 几何意义：两个向量夹角的余弦值

### 2.2 欧氏距离与余弦相似度的关系

对于归一化向量：
$$||v_1 - v_2||_2^2 = ||v_1||_2^2 + ||v_2||_2^2 - 2v_1 \cdot v_2 = 2 - 2\cos(v_1, v_2)$$

因此：
- 最小化欧氏距离 $\Leftrightarrow$ 最大化余弦相似度
- 距离范围：$[0, 2]$（归一化向量的最小和最大距离）

### 2.3 相似度计算代码

```python
def cosine_similarity(v1: np.ndarray, v2: np.ndarray) -> float:
    """
    计算两个向量的余弦相似度
    
    参数:
        v1: [d] 向量1
        v2: [d] 向量2
    
    返回:
        相似度分数 [0, 1]
    """
    # 对于归一化向量，点积等于余弦相似度
    similarity = np.dot(v1, v2)
    return float(similarity)

# 批量计算
def batch_cosine_similarity(query_vec: np.ndarray, 
                           doc_vecs: np.ndarray) -> np.ndarray:
    """
    计算查询向量与多个文档向量的相似度
    
    参数:
        query_vec: [d] 查询向量
        doc_vecs: [N, d] 文档向量矩阵
    
    返回:
        similarities: [N] 相似度数组
    """
    # 矩阵乘法：query_vec @ doc_vecs^T
    similarities = np.dot(doc_vecs, query_vec)
    return similarities
```

**时间复杂度**：
- 单个相似度：$O(d)$，其中 $d$ 是向量维度
- 批量相似度：$O(N \times d)$，其中 $N$ 是文档数量

## 三、代码实现详解

### 3.1 模型加载

```python
def load_model(model_path: str, device: torch.device):
    """加载训练好的模型"""
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    
    config = checkpoint['config']
    vocab_size = checkpoint.get('tokenizer_vocab_size', config['vocab_size'])
    
    # 重新创建tokenizer（因为不能直接序列化）
    tokenizer = SimpleTokenizer(vocab_size=vocab_size)
    
    # 重建模型
    model = SimpleEmbeddingModel(
        vocab_size=config['vocab_size'],
        embedding_dim=config['embedding_dim'],
        hidden_dim=config['hidden_dim'],
        output_dim=config['output_dim']
    ).to(device)
    
    # 加载参数
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()  # 设置为评估模式
    
    return model, tokenizer, config
```

**关键点**：
1. 使用 `map_location=device` 确保模型加载到正确的设备
2. 重建tokenizer（因为Python对象不能直接序列化）
3. 使用 `model.eval()` 禁用dropout和batch normalization的训练模式

### 3.2 文本编码函数

```python
def encode_texts(model: SimpleEmbeddingModel, tokenizer: SimpleTokenizer, 
                 texts: List[str], device: torch.device, 
                 max_length: int = 50) -> np.ndarray:
    """将文本列表编码为嵌入向量"""
    model.eval()
    embeddings = []
    
    with torch.no_grad():  # 禁用梯度计算，节省内存和加速
        for text in texts:
            # 编码文本
            indices = tokenizer.encode(text, max_length)
            tensor = torch.tensor([indices], dtype=torch.long).to(device)
            
            # 前向传播
            embedding = model(tensor)  # [1, 64]
            embeddings.append(embedding.cpu().numpy()[0])  # [64]
    
    return np.array(embeddings)  # [N, 64]
```

**优化建议**：
- 批量编码可以提高效率：
```python
def encode_texts_batch(model, tokenizer, texts, device, max_length=50, batch_size=32):
    """批量编码文本"""
    model.eval()
    all_embeddings = []
    
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            batch_indices = [tokenizer.encode(t, max_length) for t in batch_texts]
            batch_tensor = torch.tensor(batch_indices, dtype=torch.long).to(device)
            
            batch_embeddings = model(batch_tensor)  # [batch_size, 64]
            all_embeddings.append(batch_embeddings.cpu().numpy())
    
    return np.vstack(all_embeddings)  # [N, 64]
```

### 3.3 语义搜索函数

```python
def semantic_search(query: str, documents: List[str], 
                   model: SimpleEmbeddingModel,
                   tokenizer: SimpleTokenizer, 
                   device: torch.device, 
                   top_k: int = 3) -> List[Tuple[str, float]]:
    """
    语义搜索
    
    参数:
        query: 查询文本
        documents: 文档列表
        model: 训练好的模型
        tokenizer: 分词器
        device: 设备
        top_k: 返回前k个结果
    
    返回:
        List[Tuple[str, float]]: (文档, 相似度分数) 列表，按相似度降序排列
    """
    # 1. 编码查询和文档
    query_emb = encode_texts(model, tokenizer, [query], device)  # [1, 64]
    doc_embs = encode_texts(model, tokenizer, documents, device)  # [N, 64]
    
    # 2. 计算余弦相似度
    # query_emb: [1, 64], doc_embs: [N, 64]
    # similarities: [N]
    similarities = cosine_similarity(query_emb[0], doc_embs)
    # 或者使用sklearn:
    # from sklearn.metrics.pairwise import cosine_similarity
    # similarities = cosine_similarity(query_emb, doc_embs)[0]
    
    # 3. 排序并返回top_k
    top_indices = np.argsort(similarities)[::-1][:top_k]
    
    results = [(documents[i], float(similarities[i])) for i in top_indices]
    
    return results
```

**算法复杂度**：
- 编码时间：$O((N+1) \times L \times d)$，其中 $L$ 是序列长度
- 相似度计算：$O(N \times d)$
- 排序：$O(N \log N)$
- 总复杂度：$O(N \times (L \times d + d + \log N))$

## 四、评估指标

### 4.1 Precision@K

**定义**：前K个结果中相关文档的比例

$$\text{Precision}@K = \frac{|\{相关文档\} \cap \{前K个结果\}|}{K}$$

**例子**：
- 查询："How old are you?"
- 相关文档：{"What is your age?", "How old are you?"}
- 返回结果：["What is your age?", "I like pizza", "The sky is blue"]
- Precision@1 = 1/1 = 100%（第一个结果相关）
- Precision@3 = 1/3 = 33.3%（前3个结果中1个相关）

### 4.2 Recall@K

**定义**：前K个结果中包含的相关文档占所有相关文档的比例

$$\text{Recall}@K = \frac{|\{相关文档\} \cap \{前K个结果\}|}{|\{相关文档\}|}$$

**例子**（同上）：
- Recall@1 = 1/2 = 50%（找到了1个相关文档，共2个）
- Recall@3 = 1/2 = 50%（找到了1个相关文档，共2个）

### 4.3 Mean Reciprocal Rank (MRR)

**定义**：相关文档排名的倒数的平均值

$$\text{MRR} = \frac{1}{|Q|} \sum_{i=1}^{|Q|} \frac{1}{\text{rank}_i}$$

其中 $\text{rank}_i$ 是第 $i$ 个查询的第一个相关文档的排名。

**例子**：
- 查询1：第一个相关文档排第1位，MRR贡献 = 1/1 = 1.0
- 查询2：第一个相关文档排第3位，MRR贡献 = 1/3 = 0.33
- 查询3：第一个相关文档排第2位，MRR贡献 = 1/2 = 0.5
- 平均MRR = (1.0 + 0.33 + 0.5) / 3 = 0.61

### 4.4 评估代码实现

```python
def evaluate_on_test_set(model: SimpleEmbeddingModel, 
                         tokenizer: SimpleTokenizer,
                         test_file: str, 
                         device: torch.device):
    """在测试集上评估模型"""
    with open(test_file, 'r', encoding='utf-8') as f:
        test_data = json.load(f)
    
    test_queries = test_data['test_queries']
    
    # 收集所有文档
    all_docs = []
    for query_data in test_queries:
        all_docs.extend(query_data['relevant_docs'])
        all_docs.extend(query_data['irrelevant_docs'])
    all_docs = list(set(all_docs))  # 去重
    
    correct_at_1 = 0  # Precision@1计数
    correct_at_3 = 0  # Recall@3计数
    total = len(test_queries)
    reciprocal_ranks = []  # MRR计算
    
    for i, query_data in enumerate(test_queries):
        query = query_data['query']
        relevant_docs = set(query_data['relevant_docs'])
        
        # 执行搜索
        results = semantic_search(query, all_docs, model, tokenizer, device, top_k=10)
        retrieved_docs = [doc for doc, _ in results]
        
        # 计算Precision@1
        if retrieved_docs[0] in relevant_docs:
            correct_at_1 += 1
        
        # 计算Recall@3
        retrieved_set = set(retrieved_docs[:3])
        if len(retrieved_set & relevant_docs) > 0:
            correct_at_3 += 1
        
        # 计算MRR
        for rank, doc in enumerate(retrieved_docs, 1):
            if doc in relevant_docs:
                reciprocal_ranks.append(1.0 / rank)
                break
        else:
            reciprocal_ranks.append(0.0)  # 没有找到相关文档
    
    # 计算指标
    precision_at_1 = correct_at_1 / total
    recall_at_3 = correct_at_3 / total
    mrr = np.mean(reciprocal_ranks)
    
    print(f"Precision@1: {precision_at_1:.2%} ({correct_at_1}/{total})")
    print(f"Recall@3: {recall_at_3:.2%} ({correct_at_3}/{total})")
    print(f"MRR: {mrr:.4f}")
```

## 五、搜索性能优化

### 5.1 向量索引（Vector Indexing）

对于大规模文档集合（如百万级），逐个计算相似度太慢。可以使用向量索引：

**方法1：Faiss（Facebook AI Similarity Search）**
```python
import faiss

# 创建索引
dimension = 64
index = faiss.IndexFlatIP(dimension)  # 内积索引（适合归一化向量）

# 添加文档向量
doc_vectors = encode_texts_batch(...)  # [N, 64]
index.add(doc_vectors.astype('float32'))

# 搜索
query_vector = encode_texts(...)[0:1]  # [1, 64]
distances, indices = index.search(query_vector.astype('float32'), k=10)
```

**方法2：Annoy（Approximate Nearest Neighbors Oh Yeah）**
```python
from annoy import AnnoyIndex

# 创建索引
dimension = 64
index = AnnoyIndex(dimension, 'angular')  # 使用角度距离（等价于余弦距离）

# 添加文档向量
for i, vector in enumerate(doc_vectors):
    index.add_item(i, vector)

index.build(10)  # 构建索引（10棵树）

# 搜索
query_vector = encode_texts(...)[0]
nearest_indices = index.get_nns_by_vector(query_vector, k=10)
```

### 5.2 批量查询优化

如果有多个查询，可以批量处理：

```python
def batch_semantic_search(queries: List[str], documents: List[str],
                         model: SimpleEmbeddingModel,
                         tokenizer: SimpleTokenizer,
                         device: torch.device,
                         top_k: int = 3) -> List[List[Tuple[str, float]]]:
    """批量语义搜索"""
    # 批量编码查询和文档
    query_embs = encode_texts_batch(model, tokenizer, queries, device)  # [M, 64]
    doc_embs = encode_texts_batch(model, tokenizer, documents, device)  # [N, 64]
    
    # 批量计算相似度
    similarities = np.dot(query_embs, doc_embs.T)  # [M, N]
    
    # 对每个查询排序
    results = []
    for i in range(len(queries)):
        top_indices = np.argsort(similarities[i])[::-1][:top_k]
        query_results = [(documents[j], float(similarities[i, j])) 
                         for j in top_indices]
        results.append(query_results)
    
    return results
```

**时间复杂度**：
- 编码：$O((M+N) \times L \times d)$
- 相似度计算：$O(M \times N \times d)$
- 排序：$O(M \times N \log N)$

### 5.3 缓存机制

对于频繁查询的文档，可以缓存嵌入向量：

```python
from functools import lru_cache

@lru_cache(maxsize=10000)
def cached_encode(model, tokenizer, text, max_length):
    """缓存编码结果"""
    return encode_texts(model, tokenizer, [text], max_length)[0]
```

## 六、实际应用场景

### 6.1 文档检索系统

```python
class DocumentRetrievalSystem:
    def __init__(self, model, tokenizer, device):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.documents = []
        self.doc_vectors = None
    
    def add_documents(self, documents: List[str]):
        """添加文档到索引"""
        self.documents.extend(documents)
        # 批量编码新文档
        new_vectors = encode_texts_batch(
            self.model, self.tokenizer, documents, self.device
        )
        if self.doc_vectors is None:
            self.doc_vectors = new_vectors
        else:
            self.doc_vectors = np.vstack([self.doc_vectors, new_vectors])
    
    def search(self, query: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """搜索文档"""
        query_vector = encode_texts(
            self.model, self.tokenizer, [query], self.device
        )[0]
        
        similarities = np.dot(self.doc_vectors, query_vector)
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        return [(self.documents[i], float(similarities[i])) 
                for i in top_indices]
```

### 6.2 推荐系统

语义搜索可以用于推荐系统：
- 用户查询："我喜欢科幻电影"
- 系统返回：相似的电影、书籍、音乐等

### 6.3 问答系统

结合检索和生成：
1. 使用语义搜索找到相关文档
2. 将文档作为上下文输入到生成模型
3. 生成答案

## 七、模型性能分析

### 7.1 成功案例

训练好的模型应该能够：
- 识别语义相似的句子，即使字面不同
  - "How old are you?" ↔ "What is your age?"
  - "你好吗？" ↔ "你怎么样？"
- 区分不相关的句子
  - "How old are you?" ✗ "I like pizza"

### 7.2 失败案例分析

**问题1：所有相似度都很高（接近1.0）**
- 可能原因：模型没有充分训练，所有向量都映射到相近位置
- 解决方案：增加训练轮数，调整学习率

**问题2：相似度都很低（接近0）**
- 可能原因：模型过拟合或数据质量问题
- 解决方案：增加训练数据，使用正则化

**问题3：相关文档排名靠后**
- 可能原因：模型容量不足或训练数据不足
- 解决方案：使用更大的模型，增加训练数据

## 八、总结与展望

### 8.1 本实验要点

1. **语义搜索原理**：理解向量空间中的相似度计算
2. **相似度计算**：掌握余弦相似度的数学原理和实现
3. **评估指标**：学会使用Precision@K、Recall@K、MRR评估模型
4. **性能优化**：了解向量索引和批量处理技术

### 8.2 关键公式回顾

- 余弦相似度：$\text{cosine}(v_1, v_2) = v_1 \cdot v_2$（归一化向量）
- Precision@K：$\text{Precision}@K = \frac{|\text{相关} \cap \text{前K}|}{K}$
- Recall@K：$\text{Recall}@K = \frac{|\text{相关} \cap \text{前K}|}{|\text{相关}|}$
- MRR：$\text{MRR} = \frac{1}{|Q|} \sum_{i=1}^{|Q|} \frac{1}{\text{rank}_i}$

### 8.3 下一步改进方向

1. **使用预训练模型**：SBERT、BERT等
2. **大规模索引**：使用Faiss、Milvus等向量数据库
3. **混合搜索**：结合关键词搜索和语义搜索
4. **重排序（Reranking）**：使用更复杂的模型对初步结果重排序
5. **多语言支持**：扩展到更多语言

### 8.4 完整流程回顾

通过四个实验，我们完成了：
1. ✅ **数据准备**：生成三元组训练数据
2. ✅ **模型定义**：构建Transformer-based embedding模型
3. ✅ **模型训练**：使用三元组损失函数训练模型
4. ✅ **模型应用**：实现语义搜索和性能评估

**核心思想**：将语义关系映射到向量空间的几何关系，通过计算向量相似度实现语义搜索。

---

**讲稿使用提示**：
- 在白板上绘制向量空间示意图，展示相似文档的聚类
- 演示余弦相似度的几何意义（向量夹角）
- 解释评估指标的计算过程（用具体例子）
- 对比传统关键词搜索和语义搜索的差异
- 展示大规模搜索的优化策略（向量索引）
- 强调实际应用中的性能优化重要性

