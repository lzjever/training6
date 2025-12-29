"""
实验3: 训练模型

使用三元组损失函数训练embedding模型，学习语义相似度。
"""

import json
import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import numpy as np

# 添加scripts目录到路径，以便导入其他脚本
script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(script_dir)
sys.path.insert(0, parent_dir)

# 导入模型定义（使用importlib因为模块名以数字开头）
import importlib.util
model_file = os.path.join(script_dir, '02_simple_model.py')
spec = importlib.util.spec_from_file_location("simple_model", model_file)
simple_model = importlib.util.module_from_spec(spec)
spec.loader.exec_module(simple_model)
SimpleEmbeddingModel = simple_model.SimpleEmbeddingModel
SimpleTokenizer = simple_model.SimpleTokenizer


class TripletDataset(Dataset):
    """三元组数据集"""
    
    def __init__(self, triplets_file: str, tokenizer: SimpleTokenizer, max_length: int = 50):
        """
        初始化数据集
        
        参数:
            triplets_file: 三元组JSON文件路径
            tokenizer: 分词器
            max_length: 最大序列长度
        """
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


class TripletLoss(nn.Module):
    """
    三元组损失函数
    
    目标：拉近anchor和positive的距离，推远anchor和negative的距离
    
    损失函数: max(||anchor - positive|| - ||anchor - negative|| + margin, 0)
    """
    
    def __init__(self, margin: float = 0.5):
        """
        初始化损失函数
        
        参数:
            margin: 边界值（epsilon），要求正例对的距离至少比负例对的距离小margin
        """
        super(TripletLoss, self).__init__()
        self.margin = margin
    
    def forward(self, anchor: torch.Tensor, positive: torch.Tensor, negative: torch.Tensor) -> torch.Tensor:
        """
        计算三元组损失
        
        参数:
            anchor: 锚点嵌入 [batch_size, embedding_dim]
            positive: 正例嵌入 [batch_size, embedding_dim]
            negative: 负例嵌入 [batch_size, embedding_dim]
        
        返回:
            loss: 损失值
        """
        # 计算距离（使用L2距离，因为向量已经归一化，所以等价于余弦距离）
        # 对于归一化向量，||a - p||^2 = 2 - 2*cos(a, p)
        # 所以我们可以直接使用欧氏距离的平方
        
        # 计算anchor和positive的距离
        pos_distance = torch.sum((anchor - positive) ** 2, dim=1)  # [batch_size]
        
        # 计算anchor和negative的距离
        neg_distance = torch.sum((anchor - negative) ** 2, dim=1)  # [batch_size]
        
        # 三元组损失：max(pos_distance - neg_distance + margin, 0)
        loss = torch.clamp(pos_distance - neg_distance + self.margin, min=0.0)
        
        # 返回平均损失
        return loss.mean()


def train_epoch(model, dataloader, criterion, optimizer, device):
    """训练一个epoch"""
    model.train()
    total_loss = 0.0
    num_batches = 0
    
    progress_bar = tqdm(dataloader, desc="Training")
    
    for batch in progress_bar:
        anchor = batch['anchor'].to(device)
        positive = batch['positive'].to(device)
        negative = batch['negative'].to(device)
        
        # 前向传播
        anchor_emb = model(anchor)
        positive_emb = model(positive)
        negative_emb = model(negative)
        
        # 计算损失
        loss = criterion(anchor_emb, positive_emb, negative_emb)
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        num_batches += 1
        
        # 更新进度条
        progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    return total_loss / num_batches


def evaluate_model(model, dataloader, device):
    """评估模型（计算平均距离）"""
    model.eval()
    pos_distances = []
    neg_distances = []
    
    with torch.no_grad():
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
    margin = avg_neg_dist - avg_pos_dist
    
    return avg_pos_dist, avg_neg_dist, margin


def main():
    """主训练函数"""
    print("=" * 60)
    print("实验3: 训练模型")
    print("=" * 60)
    print()
    
    # 配置
    config = {
        'data_file': 'data/train_triplets.json',
        'model_save_dir': 'models',
        'batch_size': 16,
        'learning_rate': 0.001,
        'num_epochs': 10,
        'margin': 0.5,
        'max_length': 50,
        'vocab_size': 1000,
        'embedding_dim': 128,
        'hidden_dim': 256,
        'output_dim': 64,
    }
    
    # 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    print()
    
    # 创建分词器
    print("初始化分词器...")
    tokenizer = SimpleTokenizer(vocab_size=config['vocab_size'])
    
    # 加载数据集
    print(f"加载数据集: {config['data_file']}")
    dataset = TripletDataset(config['data_file'], tokenizer, config['max_length'])
    dataloader = DataLoader(
        dataset, 
        batch_size=config['batch_size'], 
        shuffle=True,
        num_workers=0  # Windows上设为0，Linux可以设为2
    )
    print(f"数据集大小: {len(dataset)} 个三元组")
    print()
    
    # 创建模型
    print("创建模型...")
    model = SimpleEmbeddingModel(
        vocab_size=config['vocab_size'],
        embedding_dim=config['embedding_dim'],
        hidden_dim=config['hidden_dim'],
        output_dim=config['output_dim']
    ).to(device)
    
    print(f"模型参数数量: {sum(p.numel() for p in model.parameters()):,}")
    print()
    
    # 定义损失函数和优化器
    criterion = TripletLoss(margin=config['margin'])
    optimizer = optim.Adam(model.parameters(), lr=config['learning_rate'])
    
    print(f"训练配置:")
    print(f"  - Batch size: {config['batch_size']}")
    print(f"  - Learning rate: {config['learning_rate']}")
    print(f"  - Epochs: {config['num_epochs']}")
    print(f"  - Margin: {config['margin']}")
    print()
    
    # 训练前评估
    print("训练前评估...")
    avg_pos_dist, avg_neg_dist, margin_before = evaluate_model(model, dataloader, device)
    print(f"  平均正例距离: {avg_pos_dist:.4f}")
    print(f"  平均负例距离: {avg_neg_dist:.4f}")
    print(f"  距离差 (margin): {margin_before:.4f}")
    print()
    
    # 训练循环
    print("开始训练...")
    print()
    
    best_margin = margin_before
    os.makedirs(config['model_save_dir'], exist_ok=True)
    model_path = os.path.join(config['model_save_dir'], 'best_model.pt')
    
    for epoch in range(config['num_epochs']):
        print(f"Epoch {epoch + 1}/{config['num_epochs']}")
        print("-" * 60)
        
        # 训练
        avg_loss = train_epoch(model, dataloader, criterion, optimizer, device)
        print(f"平均损失: {avg_loss:.4f}")
        
        # 评估
        avg_pos_dist, avg_neg_dist, margin = evaluate_model(model, dataloader, device)
        print(f"平均正例距离: {avg_pos_dist:.4f}")
        print(f"平均负例距离: {avg_neg_dist:.4f}")
        print(f"距离差 (margin): {margin:.4f}")
        
        # 保存最佳模型
        if margin > best_margin:
            best_margin = margin
            torch.save({
                'model_state_dict': model.state_dict(),
                'tokenizer_vocab_size': config['vocab_size'],  # 只保存配置，不保存对象
                'config': config,
                'epoch': epoch + 1,
                'margin': margin,
            }, model_path)
            print(f"✓ 保存最佳模型 (margin: {margin:.4f})")
        
        print()
    
    # 如果没有任何模型被保存（margin始终为0），保存最后一个epoch的模型
    if not os.path.exists(model_path):
        torch.save({
            'model_state_dict': model.state_dict(),
            'tokenizer_vocab_size': config['vocab_size'],
            'config': config,
            'epoch': config['num_epochs'],
            'margin': margin,
        }, model_path)
        print(f"✓ 保存最终模型 (epoch {config['num_epochs']})")
    
    print("=" * 60)
    print("训练完成！")
    print("=" * 60)
    print()
    print(f"最佳margin: {best_margin:.4f}")
    print(f"模型已保存到: {model_path}")
    print()
    print("下一步: 运行 scripts/04_test_model.py 测试模型")


if __name__ == "__main__":
    main()

