# 实验3讲稿：训练模型

## 开场介绍

大家好，欢迎来到实验3。在前两课中，我们准备了三元组数据，定义了embedding模型。今天我们要学习如何使用三元组损失函数训练模型，让模型学会将语义相似的文本映射到相近的向量空间位置。这是整个语义搜索引擎训练的核心环节。我们将深入讲解损失函数、优化算法、训练流程，以及如何监控训练过程。

## 一、三元组损失函数（Triplet Loss）

### 1.1 损失函数的数学定义

三元组损失函数的目标是：**拉近anchor和positive的距离，推远anchor和negative的距离**。

**数学表达式**：
$$L(a, p, n) = \max(||f(a) - f(p)||_2^2 - ||f(a) - f(n)||_2^2 + \text{margin}, 0)$$

其中：
- $f(a), f(p), f(n) \in \mathbb{R}^d$ 分别是anchor、positive、negative的嵌入向量
- $||\cdot||_2$ 是L2范数（欧氏距离）
- $\text{margin} = 0.5$ 是边界值（超参数）

**批量损失**（batch size = $B$）：
$$L_{\text{batch}} = \frac{1}{B} \sum_{i=1}^{B} L(a_i, p_i, n_i)$$

### 1.2 损失函数的直观理解

让我们分析损失函数的三种情况：

**情况1：模型已经满足要求**
$$||f(a) - f(p)||_2^2 + \text{margin} < ||f(a) - f(n)||_2^2$$

此时：
$$L = \max(\text{负数}, 0) = 0$$

模型无需调整，损失为0。

**情况2：模型需要调整**
$$||f(a) - f(p)||_2^2 + \text{margin} \geq ||f(a) - f(n)||_2^2$$

此时：
$$L = ||f(a) - f(p)||_2^2 - ||f(a) - f(n)||_2^2 + \text{margin} > 0$$

模型需要：
- 减小 $||f(a) - f(p)||_2^2$（拉近anchor和positive）
- 增大 $||f(a) - f(n)||_2^2$（推远anchor和negative）

### 1.3 Margin的作用

Margin（边界值）控制正例对和负例对之间需要保持的最小距离差：

$$\text{margin} = ||f(a) - f(n)||_2^2 - ||f(a) - f(p)||_2^2$$

- **margin太小**（如0.1）：模型可能学习不充分，正例和负例距离太近
- **margin太大**（如2.0）：训练困难，模型可能无法收敛
- **margin适中**（如0.5）：平衡训练难度和模型性能

### 1.4 为什么使用L2距离的平方？

对于归一化的向量（$||v||_2 = 1$），L2距离的平方与余弦距离的关系：

$$||v_1 - v_2||_2^2 = ||v_1||_2^2 + ||v_2||_2^2 - 2v_1 \cdot v_2 = 2 - 2\cos(v_1, v_2)$$

因此：
- 最小化 $||f(a) - f(p)||_2^2$ 等价于最大化 $\cos(f(a), f(p))$
- 最大化 $||f(a) - f(n)||_2^2$ 等价于最小化 $\cos(f(a), f(n))$

## 二、代码实现详解

### 2.1 三元组损失函数实现

```python
class TripletLoss(nn.Module):
    def __init__(self, margin: float = 0.5):
        super(TripletLoss, self).__init__()
        self.margin = margin
    
    def forward(self, anchor: torch.Tensor, positive: torch.Tensor, 
                negative: torch.Tensor) -> torch.Tensor:
        """
        计算三元组损失
        
        参数:
            anchor: [batch_size, embedding_dim]
            positive: [batch_size, embedding_dim]
            negative: [batch_size, embedding_dim]
        
        返回:
            loss: 标量
        """
        # 计算L2距离的平方
        pos_distance = torch.sum((anchor - positive) ** 2, dim=1)  
        # [batch_size]
        
        neg_distance = torch.sum((anchor - negative) ** 2, dim=1)  
        # [batch_size]
        
        # 三元组损失：max(pos_distance - neg_distance + margin, 0)
        loss = torch.clamp(
            pos_distance - neg_distance + self.margin, 
            min=0.0
        )  # [batch_size]
        
        # 返回平均损失
        return loss.mean()
```

**关键点**：
1. 使用 `torch.sum(..., dim=1)` 计算每个样本的距离
2. 使用 `torch.clamp(..., min=0.0)` 实现max函数
3. 返回 `loss.mean()` 得到批量平均损失

### 2.2 数据集类（Dataset）

```python
class TripletDataset(Dataset):
    def __init__(self, triplets_file: str, tokenizer: SimpleTokenizer, 
                 max_length: int = 50):
        with open(triplets_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        self.triplets = data['triplets']
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.triplets)
    
    def __getitem__(self, idx):
        triplet = self.triplets[idx]
        
        anchor = self.tokenizer.encode(triplet['anchor'], self.max_length)
        positive = self.tokenizer.encode(triplet['positive'], self.max_length)
        negative = self.tokenizer.encode(triplet['negative'], self.max_length)
        
        return {
            'anchor': torch.tensor(anchor, dtype=torch.long),
            'positive': torch.tensor(positive, dtype=torch.long),
            'negative': torch.tensor(negative, dtype=torch.long),
            'anchor_text': triplet['anchor'],
            'positive_text': triplet['positive'],
            'negative_text': triplet['negative'],
        }
```

**PyTorch Dataset要点**：
- 继承 `torch.utils.data.Dataset`
- 实现 `__len__()` 和 `__getitem__()`
- `__getitem__()` 返回一个样本的字典

### 2.3 训练循环

```python
def train_epoch(model, dataloader, criterion, optimizer, device):
    """训练一个epoch"""
    model.train()  # 设置为训练模式
    total_loss = 0.0
    num_batches = 0
    
    progress_bar = tqdm(dataloader, desc="Training")
    
    for batch in progress_bar:
        # 1. 将数据移到设备（CPU/GPU）
        anchor = batch['anchor'].to(device)
        positive = batch['positive'].to(device)
        negative = batch['negative'].to(device)
        
        # 2. 前向传播：计算嵌入向量
        anchor_emb = model(anchor)      # [batch_size, 64]
        positive_emb = model(positive)  # [batch_size, 64]
        negative_emb = model(negative)  # [batch_size, 64]
        
        # 3. 计算损失
        loss = criterion(anchor_emb, positive_emb, negative_emb)
        
        # 4. 反向传播
        optimizer.zero_grad()  # 清零梯度
        loss.backward()        # 计算梯度
        optimizer.step()       # 更新参数
        
        # 5. 记录损失
        total_loss += loss.item()
        num_batches += 1
        
        # 6. 更新进度条
        progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    return total_loss / num_batches  # 返回平均损失
```

**训练步骤详解**：

1. **前向传播**：计算三个嵌入向量
   - 输入：文本索引序列
   - 输出：64维嵌入向量

2. **损失计算**：使用TripletLoss
   - 输入：三个嵌入向量
   - 输出：标量损失值

3. **反向传播**：
   - `optimizer.zero_grad()`：清零上一轮的梯度
   - `loss.backward()`：计算梯度（链式法则）
   - `optimizer.step()`：根据梯度更新参数

### 2.4 优化器：Adam

我们使用Adam优化器，它是自适应学习率的优化算法：

**Adam更新规则**：
$$m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t$$
$$v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2$$
$$\hat{m}_t = \frac{m_t}{1-\beta_1^t}$$
$$\hat{v}_t = \frac{v_t}{1-\beta_2^t}$$
$$\theta_{t+1} = \theta_t - \frac{\alpha}{\sqrt{\hat{v}_t} + \epsilon} \hat{m}_t$$

其中：
- $g_t$ 是梯度
- $\beta_1 = 0.9$，$\beta_2 = 0.999$ 是动量参数
- $\alpha = 0.001$ 是学习率
- $\epsilon = 10^{-8}$ 是数值稳定性常数

**Adam的优势**：
- 自适应学习率：不同参数有不同的学习率
- 动量机制：加速收敛
- 适合处理稀疏梯度

### 2.5 模型评估函数

```python
def evaluate_model(model, dataloader, device):
    """评估模型（计算平均距离）"""
    model.eval()  # 设置为评估模式
    pos_distances = []
    neg_distances = []
    
    with torch.no_grad():  # 禁用梯度计算，节省内存
        for batch in dataloader:
            anchor = batch['anchor'].to(device)
            positive = batch['positive'].to(device)
            negative = batch['negative'].to(device)
            
            anchor_emb = model(anchor)
            positive_emb = model(positive)
            negative_emb = model(negative)
            
            # 计算距离
            pos_dist = torch.sum((anchor_emb - positive_emb) ** 2, dim=1)
            neg_dist = torch.sum((anchor_emb - negative_emb) ** 2, dim=1)
            
            pos_distances.extend(pos_dist.cpu().numpy())
            neg_distances.extend(neg_dist.cpu().numpy())
    
    avg_pos_dist = np.mean(pos_distances)
    avg_neg_dist = np.mean(neg_distances)
    margin = avg_neg_dist - avg_pos_dist  # 距离差
    
    return avg_pos_dist, avg_neg_dist, margin
```

**评估指标**：
- **平均正例距离**：越小越好（理想值接近0）
- **平均负例距离**：越大越好（理想值接近2，因为归一化向量的最大距离是2）
- **距离差（margin）**：越大越好，表示模型区分正负例的能力

## 三、训练流程算法

### 3.1 完整训练算法

```
算法：训练三元组模型
输入：数据集 D，模型 M，损失函数 L，优化器 O，epoch数 E
输出：训练好的模型 M*

1. // 初始化
2. best_margin ← -∞
3. 
4. for epoch = 1 to E do
5.     // 训练阶段
6.     M.train()
7.     total_loss ← 0
8.     
9.     for each batch (a, p, n) in D do
10.         // 前向传播
11.         emb_a ← M(a)
12.         emb_p ← M(p)
13.         emb_n ← M(n)
14.         
15.         // 计算损失
16.         loss ← L(emb_a, emb_p, emb_n)
17.         
18.         // 反向传播
19.         O.zero_grad()
20.         loss.backward()
21.         O.step()
22.         
23.         total_loss ← total_loss + loss
24.     end for
25.     
26.     // 评估阶段
27.     M.eval()
28.     avg_pos_dist, avg_neg_dist, margin ← evaluate(M, D)
29.     
30.     // 保存最佳模型
31.     if margin > best_margin then
32.         best_margin ← margin
33.         save(M, 'best_model.pt')
34.     end if
35.     
36.     print(f"Epoch {epoch}: loss={total_loss}, margin={margin}")
37. end for
38. 
39. return M*
```

### 3.2 梯度计算（白板演示）

让我们推导损失函数对模型参数的梯度：

$$\frac{\partial L}{\partial \theta} = \frac{\partial L}{\partial f(a)} \cdot \frac{\partial f(a)}{\partial \theta} + \frac{\partial L}{\partial f(p)} \cdot \frac{\partial f(p)}{\partial \theta} + \frac{\partial L}{\partial f(n)} \cdot \frac{\partial f(n)}{\partial \theta}$$

其中：

$$\frac{\partial L}{\partial f(a)} = 2(f(a) - f(p)) - 2(f(a) - f(n)) = 2(f(n) - f(p))$$

$$\frac{\partial L}{\partial f(p)} = -2(f(a) - f(p))$$

$$\frac{\partial L}{\partial f(n)} = 2(f(a) - f(n))$$

**直观理解**：
- 梯度指向使损失增大的方向
- 反向传播计算负梯度，使损失减小
- 参数更新：$\theta \leftarrow \theta - \alpha \frac{\partial L}{\partial \theta}$

## 四、超参数设置

### 4.1 训练配置

```python
config = {
    'batch_size': 16,        # 批次大小
    'learning_rate': 0.001,   # 学习率
    'num_epochs': 10,        # 训练轮数
    'margin': 0.5,           # 边界值
    'max_length': 50,        # 最大序列长度
    'vocab_size': 1000,
    'embedding_dim': 128,
    'hidden_dim': 256,
    'output_dim': 64,
}
```

### 4.2 超参数选择原则

**Batch Size（批次大小）**：
- 太小（如4）：训练不稳定，梯度噪声大
- 太大（如128）：内存占用大，可能过拟合
- 适中（如16）：平衡稳定性和效率

**Learning Rate（学习率）**：
- 太大（如0.1）：可能发散，无法收敛
- 太小（如0.0001）：收敛慢，训练时间长
- 适中（如0.001）：通常是不错的起点

**Margin（边界值）**：
- 根据数据特点调整
- 可以通过实验选择：0.3, 0.5, 1.0

**Epochs（训练轮数）**：
- 观察验证集性能，避免过拟合
- 使用早停（early stopping）机制

## 五、训练监控与调试

### 5.1 关键指标

训练过程中需要监控：

1. **损失值（Loss）**：
   - 应该逐渐下降
   - 如果震荡，可能需要降低学习率
   - 如果不变，可能学习率太小或模型容量不足

2. **平均正例距离**：
   - 应该逐渐减小
   - 理想值接近0（归一化向量，最小距离为0）

3. **平均负例距离**：
   - 应该逐渐增大
   - 理想值接近2（归一化向量，最大距离为2）

4. **距离差（Margin）**：
   - 应该逐渐增大
   - 表示模型区分正负例的能力

### 5.2 常见问题与解决方案

**问题1：损失不下降**
- 检查学习率是否太小
- 检查数据是否正确加载
- 检查模型是否在训练模式（`model.train()`）

**问题2：损失为0**
- 可能是margin太大，所有三元组都满足条件
- 检查距离计算是否正确

**问题3：训练很慢**
- 使用GPU加速（如果可用）
- 减小batch size或模型大小
- 使用混合精度训练

## 六、模型保存与加载

### 6.1 保存模型

```python
torch.save({
    'model_state_dict': model.state_dict(),
    'tokenizer_vocab_size': config['vocab_size'],
    'config': config,
    'epoch': epoch + 1,
    'margin': margin,
}, 'models/best_model.pt')
```

**保存内容**：
- `model_state_dict`：模型参数
- `config`：训练配置（用于重建模型）
- `epoch`：训练轮数
- `margin`：最佳margin值

### 6.2 加载模型

```python
checkpoint = torch.load('models/best_model.pt', map_location=device)
config = checkpoint['config']

model = SimpleEmbeddingModel(
    vocab_size=config['vocab_size'],
    embedding_dim=config['embedding_dim'],
    hidden_dim=config['hidden_dim'],
    output_dim=config['output_dim']
).to(device)

model.load_state_dict(checkpoint['model_state_dict'])
model.eval()
```

## 七、训练技巧与最佳实践

### 7.1 学习率调度

可以使用学习率衰减策略：

```python
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
# 每5个epoch，学习率减半
```

### 7.2 梯度裁剪

防止梯度爆炸：

```python
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

### 7.3 早停（Early Stopping）

如果验证集性能不再提升，提前停止训练：

```python
patience = 5
best_margin = -float('inf')
patience_counter = 0

for epoch in range(num_epochs):
    # ... 训练 ...
    margin = evaluate_model(...)
    
    if margin > best_margin:
        best_margin = margin
        patience_counter = 0
        save_model(...)
    else:
        patience_counter += 1
        if patience_counter >= patience:
            print("Early stopping!")
            break
```

## 八、总结与下一步

### 8.1 本实验要点

1. **三元组损失函数**：理解数学原理和实现
2. **训练流程**：掌握前向传播、损失计算、反向传播
3. **优化算法**：理解Adam优化器的工作原理
4. **模型评估**：学会监控训练过程和评估指标

### 8.2 关键公式回顾

- 三元组损失：$L = \max(||f(a) - f(p)||_2^2 - ||f(a) - f(n)||_2^2 + \text{margin}, 0)$
- 批量损失：$L_{\text{batch}} = \frac{1}{B} \sum_{i=1}^{B} L(a_i, p_i, n_i)$
- 参数更新：$\theta \leftarrow \theta - \alpha \frac{\partial L}{\partial \theta}$

### 8.3 下一步

运行训练脚本：
```bash
python scripts/03_train_model.py
```

观察训练过程：
- 损失值应该逐渐下降
- margin应该逐渐增大
- 训练完成后，模型保存在 `models/best_model.pt`

下一课我们将学习如何使用训练好的模型进行语义搜索和评估。

---

**讲稿使用提示**：
- 在白板上绘制损失函数的图像，展示margin的作用
- 演示梯度计算过程（链式法则）
- 解释Adam优化器的自适应学习率机制
- 展示训练曲线（损失、距离、margin随时间变化）
- 强调模型保存的重要性（防止训练中断导致数据丢失）

