# 实验1讲稿：准备数据集

## 开场介绍

大家好，欢迎来到语义搜索引擎训练教程的第一课。今天我们要学习的是如何准备训练数据。在深度学习中，数据是模型学习的基石，对于语义搜索任务来说，我们需要一种特殊的数据格式——三元组（Triplet）。接下来我将详细讲解三元组的概念、生成方法，以及如何为我们的模型准备训练数据。

## 一、三元组（Triplet）的核心概念

### 1.1 什么是三元组？

三元组是语义搜索模型训练的核心数据结构，由三个文本组成：
- **Anchor（锚点）**：基准句子，例如 "How old are you?"
- **Positive（正例）**：与anchor语义相近的句子，例如 "What is your age?"
- **Negative（负例）**：与anchor语义不相关的句子，例如 "I like to eat pizza."

### 1.2 三元组的数学表示

设文本集合为 $T$，对于每个三元组 $(a, p, n)$，其中：
- $a \in T$ 是anchor
- $p \in T$ 是positive，满足 $sim(a, p) > \theta$（相似度阈值）
- $n \in T$ 是negative，满足 $sim(a, n) < \theta$

我们的训练目标是学习一个嵌入函数 $f: T \rightarrow \mathbb{R}^d$，使得：
$$||f(a) - f(p)||_2 < ||f(a) - f(n)||_2$$

即：在向量空间中，anchor和positive的距离应该小于anchor和negative的距离。

### 1.3 为什么需要三元组？

传统的监督学习需要标注数据（输入-输出对），但语义相似度很难直接标注。三元组提供了一种相对标注方式：
- 不需要精确的相似度分数
- 只需要知道"哪些句子相似，哪些不相似"
- 这种弱监督信号足以训练出有效的嵌入模型

## 二、负例选择策略

### 2.1 随机负例策略

最简单的方法是从完全不相关的句子集合中随机选择负例。在我们的代码中：

```python
unrelated_sentences = [
    "The sky is blue today.",
    "I like to eat pizza.",
    "今天天气很好",
    # ... 更多不相关句子
]

for anchor, positive in similar_pairs:
    for negative in unrelated_sentences:
        if negative != anchor and negative != positive:
            triplets.append((anchor, positive, negative))
```

**优点**：实现简单，计算效率高  
**缺点**：负例可能太"容易"，模型学习不充分

### 2.2 批内负例策略（In-batch Negatives）

更高效的策略是将同一批次中其他样本的positive用作当前样本的negative：

```python
for i, (anchor, positive) in enumerate(similar_pairs):
    for j, (_, other_positive) in enumerate(similar_pairs):
        if i != j:
            if other_positive != anchor and other_positive != positive:
                triplets.append((anchor, positive, other_positive))
```

**数学原理**：假设批次大小为 $B$，每个样本有1个positive，那么：
- 传统方法需要 $B$ 次前向传播计算negative
- 批内负例只需要1次前向传播，得到 $B$ 个positive嵌入，然后：
  - 对于样本 $i$，其negative可以是样本 $j \neq i$ 的positive
  - 这样每个样本有 $B-1$ 个候选负例

**优点**：
1. 计算效率高：一次前向传播得到多个负例
2. 负例多样性好：同一批次内的不同语义都被用作负例
3. 硬负例：其他样本的positive可能是"看似相关但实则不同"的硬负例

**时间复杂度分析**：
- 传统方法：$O(B \times N)$，其中 $N$ 是候选负例数量
- 批内负例：$O(B)$，负例数量为 $B-1$

## 三、代码详细解析

### 3.1 数据生成函数

让我们看 `generate_training_triplets()` 函数：

```python
def generate_training_triplets() -> List[Tuple[str, str, str]]:
    # 定义语义相似的句子对
    similar_pairs = [
        ("How old are you?", "What is your age?"),
        ("你好吗？", "你怎么样？"),
        # ... 10个相似对
    ]
    
    # 定义不相关的句子（用作负例）
    unrelated_sentences = [
        "The sky is blue today.",
        # ... 10个不相关句子
    ]
    
    triplets = []
    
    # 策略1：为每个相似对创建多个三元组（使用随机负例）
    for anchor, positive in similar_pairs:
        for negative in unrelated_sentences:
            if negative != anchor and negative != positive:
                triplets.append((anchor, positive, negative))
    
    # 策略2：使用批内负例策略
    for i, (anchor, positive) in enumerate(similar_pairs):
        for j, (_, other_positive) in enumerate(similar_pairs):
            if i != j:
                if other_positive != anchor and other_positive != positive:
                    triplets.append((anchor, positive, other_positive))
    
    return triplets
```

**数据量计算**：
- 相似对数量：$P = 10$
- 不相关句子数量：$U = 10$
- 策略1生成：$P \times U = 10 \times 10 = 100$ 个三元组（排除重复后约90个）
- 策略2生成：$P \times (P-1) = 10 \times 9 = 90$ 个三元组（排除重复后约80个）
- 总计：约190个三元组

### 3.2 数据保存格式

三元组保存为JSON格式，便于后续加载：

```python
def save_triplets(triplets: List[Tuple[str, str, str]], output_path: str):
    data = {
        "triplets": [
            {
                "anchor": anchor,
                "positive": positive,
                "negative": negative
            }
            for anchor, positive, negative in triplets
        ]
    }
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
```

**JSON结构示例**：
```json
{
  "triplets": [
    {
      "anchor": "How old are you?",
      "positive": "What is your age?",
      "negative": "The sky is blue today."
    },
    ...
  ]
}
```

### 3.3 测试数据生成

测试数据包含查询和相关文档：

```python
def generate_test_queries() -> List[dict]:
    test_data = [
        {
            "query": "How old are you?",
            "relevant_docs": [
                "What is your age?",
                "How old are you?",
            ],
            "irrelevant_docs": [
                "What's the weather like?",
                "I like to eat pizza.",
            ]
        },
        # ... 更多测试查询
    ]
    return test_data
```

**测试数据用途**：
- `query`：测试查询
- `relevant_docs`：相关文档（ground truth）
- `irrelevant_docs`：不相关文档（用于评估）

## 四、算法流程（白板演示）

### 4.1 三元组生成算法

```
算法：生成训练三元组
输入：相似对集合 S，不相关句子集合 U
输出：三元组集合 T

1. T ← ∅
2. // 策略1：随机负例
3. for each (a, p) in S do
4.     for each n in U do
5.         if n ≠ a and n ≠ p then
6.             T ← T ∪ {(a, p, n)}
7.         end if
8.     end for
9. end for
10. // 策略2：批内负例
11. for i = 1 to |S| do
12.     (a_i, p_i) ← S[i]
13.     for j = 1 to |S| do
14.         if i ≠ j then
15.             (a_j, p_j) ← S[j]
16.             if p_j ≠ a_i and p_j ≠ p_i then
17.                 T ← T ∪ {(a_i, p_i, p_j)}
18.             end if
19.         end if
20.     end for
21. end for
22. return T
```

### 4.2 时间复杂度分析

- 策略1：$O(|S| \times |U|)$
- 策略2：$O(|S|^2)$
- 总复杂度：$O(|S| \times |U| + |S|^2)$

在我们的例子中：$O(10 \times 10 + 10^2) = O(200)$

## 五、数据质量检查要点

### 5.1 数据一致性检查

1. **避免重复**：确保 `negative ≠ anchor` 且 `negative ≠ positive`
2. **语义合理性**：positive应该与anchor语义相似
3. **负例多样性**：负例应该覆盖不同的语义领域

### 5.2 数据统计

运行脚本后，检查：
- 三元组总数：应该约190个
- 唯一anchor数量：10个
- 唯一positive数量：10个
- 唯一negative数量：约20个（10个不相关 + 10个其他positive）

## 六、实际应用中的改进

### 6.1 大规模数据生成

在实际应用中，可以使用：
1. **数据增强**：同义词替换、回译等
2. **自动挖掘**：从大规模语料中自动发现相似对
3. **众包标注**：人工标注高质量三元组

### 6.2 硬负例挖掘（Hard Negative Mining）

训练过程中动态选择困难负例：
- 初始阶段：使用随机负例
- 训练中期：选择模型当前认为"相似"但实际不相关的句子作为负例
- 这样可以持续提升模型性能

## 七、总结与下一步

### 7.1 本实验要点

1. **三元组是核心**：理解anchor、positive、negative的作用
2. **负例策略重要**：批内负例提高效率和效果
3. **数据格式规范**：JSON格式便于后续处理
4. **测试数据准备**：为模型评估做准备

### 7.2 数学公式回顾

- 训练目标：$||f(a) - f(p)||_2 < ||f(a) - f(n)||_2$
- 数据量：$|T| = |S| \times |U| + |S| \times (|S|-1)$

### 7.3 下一步

运行脚本验证数据生成：
```bash
python scripts/01_prepare_data.py
```

检查生成的文件：
- `data/train_triplets.json`：训练数据
- `data/test_queries.json`：测试数据

下一课我们将学习如何定义embedding模型，将文本转换为向量。

---

**讲稿使用提示**：
- 在讲解代码时，建议打开 `scripts/01_prepare_data.py` 逐行讲解
- 在白板上绘制三元组的向量空间示意图
- 演示批内负例策略的计算效率优势
- 强调数据质量对模型性能的重要性

