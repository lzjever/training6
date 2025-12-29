# 快速开始指南

## 前置要求

- Python 3.7+
- pip 或 conda

## 安装步骤

### 1. 激活conda环境（如果使用conda）

```bash
conda activate mbos
```

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

或者使用conda：

```bash
conda install numpy scikit-learn tqdm
conda install pytorch cpuonly -c pytorch  # CPU版本
# 或者
conda install pytorch -c pytorch  # 如果有GPU
```

## 运行实验

按照以下顺序运行脚本：

### 实验1: 准备数据集

```bash
python scripts/01_prepare_data.py
```

**预期输出**:
- 生成 `data/train_triplets.json` (190个训练三元组)
- 生成 `data/test_queries.json` (3个测试查询)

### 实验2: 查看模型定义（可选）

```bash
python scripts/02_simple_model.py
```

**预期输出**:
- 显示模型结构
- 测试文本编码
- 计算句子相似度示例

### 实验3: 训练模型

```bash
python scripts/03_train_model.py
```

**预期输出**:
- 训练10个epoch
- 每个epoch显示损失和评估指标
- 保存最佳模型到 `models/best_model.pt`

**训练时间**: 在CPU上大约需要5-15分钟

### 实验4: 测试模型

```bash
python scripts/04_test_model.py
```

**预期输出**:
- 语义搜索演示
- 测试集评估结果（Precision@1, Recall@3）

## 预期结果

训练完成后，模型应该能够：
- 将语义相似的句子映射到相近的向量空间
- 在搜索时优先返回语义相关的文档
- 即使查询和文档的字面表达不同，也能找到相关结果

例如：
- 查询 "How old are you?" 应该能找到 "What is your age?"
- 查询 "你好吗？" 应该能找到 "你怎么样？"

## 故障排除

### 问题1: ModuleNotFoundError: No module named 'torch'

**解决方案**: 安装PyTorch
```bash
pip install torch
# 或
conda install pytorch -c pytorch
```

### 问题2: 训练很慢

**原因**: 在CPU上训练神经网络较慢
**解决方案**: 
- 这是正常的，小规模模型在CPU上需要几分钟
- 如果有GPU，PyTorch会自动使用

### 问题3: 导入错误

**解决方案**: 确保在项目根目录运行脚本
```bash
cd /home/developer/workspace/traning1
python scripts/01_prepare_data.py
```

## 下一步

- 阅读 `docs/training_guide.md` 了解详细讲解
- 尝试修改超参数（学习率、margin等）
- 添加更多训练数据
- 使用预训练模型（如SBERT）提升性能

