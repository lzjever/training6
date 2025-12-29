"""
实验2: 定义简单的Embedding模型

这个脚本展示了如何创建一个简单的神经网络模型来生成文本嵌入向量。
由于我们要在CPU上运行，我们使用轻量级的模型架构。
"""

import torch
import torch.nn as nn
import numpy as np
from typing import List

class SimpleEmbeddingModel(nn.Module):
    """
    简单的文本嵌入模型（基于Transformer Encoder）
    
    这个模型将文本（通过Transformer编码器）转换为固定维度的向量。
    模型架构：
    1. 词嵌入层：将词汇索引转换为向量
    2. 位置编码：为序列添加位置信息
    3. Transformer编码器：使用多头注意力机制捕获序列信息
    4. 平均池化：将序列表示聚合为单个向量
    5. 全连接层：映射到最终嵌入维度
    6. 归一化：L2归一化输出向量
    
    在实际应用中，我们会使用预训练的词嵌入，但为了教学目的，
    这里我们使用一个简单的神经网络来学习嵌入。
    """
    
    def __init__(self, vocab_size: int = 1000, embedding_dim: int = 128, hidden_dim: int = 256, output_dim: int = 64, 
                 num_heads: int = 8, num_layers: int = 2, max_seq_length: int = 50):
        """
        初始化模型
        
        参数:
            vocab_size: 词汇表大小（简化版，实际应用中会更大）
            embedding_dim: 词嵌入维度
            hidden_dim: 隐藏层维度（用于Transformer的前馈网络）
            output_dim: 输出向量维度（最终嵌入维度）
            num_heads: Transformer多头注意力的头数
            num_layers: Transformer编码器层数
            max_seq_length: 最大序列长度（用于位置编码）
        """
        super(SimpleEmbeddingModel, self).__init__()
        
        self.embedding_dim = embedding_dim
        self.max_seq_length = max_seq_length
        
        # 词嵌入层：将词汇索引转换为向量
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        
        # 位置编码：为序列添加位置信息
        self.pos_encoding = nn.Parameter(torch.zeros(1, max_seq_length, embedding_dim))
        
        # Transformer编码器层
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim,
            dropout=0.1,
            activation='relu',
            batch_first=True  # 使用batch_first格式
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # 全连接层：将Transformer输出映射到最终的嵌入维度
        self.fc = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, output_dim)
        )
        
        # 层归一化：稳定训练
        self.layer_norm = nn.LayerNorm(output_dim)
        
        # 初始化位置编码
        self._init_pos_encoding()
    
    def _init_pos_encoding(self):
        """初始化位置编码"""
        nn.init.normal_(self.pos_encoding, std=0.02)
    
    def forward(self, text_indices: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        参数:
            text_indices: 文本的词汇索引 [batch_size, seq_length]
        
        返回:
            embeddings: 文本嵌入向量 [batch_size, output_dim]
        """
        batch_size, seq_length = text_indices.shape
        
        # 1. 词嵌入
        embedded = self.embedding(text_indices)  # [batch_size, seq_length, embedding_dim]
        
        # 2. 添加位置编码
        # 只取前seq_length个位置编码
        pos_emb = self.pos_encoding[:, :seq_length, :]  # [1, seq_length, embedding_dim]
        embedded = embedded + pos_emb  # [batch_size, seq_length, embedding_dim]
        
        # 3. 创建padding mask（PAD_TOKEN=0需要被mask）
        # src_key_padding_mask: True表示需要mask的位置
        padding_mask = (text_indices == 0)  # [batch_size, seq_length]
        
        # 4. Transformer编码器处理序列
        # Transformer期望输入为 [batch_size, seq_length, embedding_dim]
        transformer_out = self.transformer_encoder(
            embedded, 
            src_key_padding_mask=padding_mask
        )  # [batch_size, seq_length, embedding_dim]
        
        # 5. 池化：使用平均池化获取序列表示（忽略padding）
        # 对于每个序列，计算非padding位置的平均值
        mask = (~padding_mask).float().unsqueeze(-1)  # [batch_size, seq_length, 1]
        masked_output = transformer_out * mask  # [batch_size, seq_length, embedding_dim]
        seq_lengths = mask.sum(dim=1)  # [batch_size, 1]
        pooled = masked_output.sum(dim=1) / (seq_lengths + 1e-9)  # [batch_size, embedding_dim]
        
        # 6. 全连接层映射到最终维度
        output = self.fc(pooled)  # [batch_size, output_dim]
        
        # 7. 层归一化
        output = self.layer_norm(output)
        
        # 8. L2归一化（使向量长度为1，方便计算余弦相似度）
        output = nn.functional.normalize(output, p=2, dim=1)
        
        return output


class SimpleTokenizer:
    """
    简单的分词器
    
    为了简化，我们使用基于字符的简单编码方式。
    在实际应用中，应该使用更专业的tokenizer（如BERT的tokenizer）。
    """
    
    def __init__(self, vocab_size: int = 1000):
        """
        初始化分词器
        
        参数:
            vocab_size: 词汇表大小
        """
        self.vocab_size = vocab_size
        # 创建字符到索引的映射
        self.char_to_idx = {}
        self.idx_to_char = {}
        
        # 初始化特殊token
        self.PAD_TOKEN = 0
        self.UNK_TOKEN = 1
        
        self.char_to_idx['<PAD>'] = self.PAD_TOKEN
        self.char_to_idx['<UNK>'] = self.UNK_TOKEN
        self.idx_to_char[self.PAD_TOKEN] = '<PAD>'
        self.idx_to_char[self.UNK_TOKEN] = '<UNK>'
        
        # 从常见字符开始构建词汇表
        self._build_vocab()
    
    def _build_vocab(self):
        """构建词汇表"""
        # 添加常见字符（字母、数字、标点等）
        chars = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        chars += " .,!?;:'\"-()[]{}<>/=+*&%$#@~`|\\_^"
        chars += "你好吗怎么样天气时间年龄名字喜欢学习编程技术人工智能"
        
        idx = 2  # 从2开始，因为0和1是特殊token
        for char in chars:
            if idx < self.vocab_size:
                self.char_to_idx[char] = idx
                self.idx_to_char[idx] = char
                idx += 1
    
    def encode(self, text: str, max_length: int = 50) -> List[int]:
        """
        将文本编码为索引序列
        
        参数:
            text: 输入文本
            max_length: 最大序列长度
        
        返回:
            indices: 索引列表
        """
        indices = []
        for char in text[:max_length]:
            if char in self.char_to_idx:
                indices.append(self.char_to_idx[char])
            else:
                indices.append(self.UNK_TOKEN)
        
        # 填充到max_length
        while len(indices) < max_length:
            indices.append(self.PAD_TOKEN)
        
        return indices
    
    def decode(self, indices: List[int]) -> str:
        """将索引序列解码为文本"""
        text = ""
        for idx in indices:
            if idx == self.PAD_TOKEN:
                break
            if idx in self.idx_to_char:
                text += self.idx_to_char[idx]
        return text


def test_model():
    """测试模型"""
    print("=" * 60)
    print("实验2: 定义简单的Embedding模型")
    print("=" * 60)
    print()
    
    # 创建模型
    print("创建模型...")
    model = SimpleEmbeddingModel(
        vocab_size=1000,
        embedding_dim=128,
        hidden_dim=256,
        output_dim=64
    )
    
    print(f"模型参数数量: {sum(p.numel() for p in model.parameters()):,}")
    print()
    
    # 创建分词器
    print("创建分词器...")
    tokenizer = SimpleTokenizer(vocab_size=1000)
    
    # 测试编码
    test_texts = ["How old are you?", "What is your age?", "你好吗？"]
    print("\n测试文本编码:")
    for text in test_texts:
        indices = tokenizer.encode(text)
        print(f"  '{text}' -> {indices[:20]}... (长度: {len(indices)})")
    
    # 测试模型前向传播
    print("\n测试模型前向传播...")
    model.eval()
    with torch.no_grad():
        # 准备输入
        batch_texts = [tokenizer.encode(text) for text in test_texts]
        batch_tensor = torch.tensor(batch_texts, dtype=torch.long)
        
        # 前向传播
        embeddings = model(batch_tensor)
        
        print(f"输入形状: {batch_tensor.shape}")
        print(f"输出形状: {embeddings.shape}")
        print(f"输出向量示例 (前5维): {embeddings[0, :5].tolist()}")
        
        # 计算相似度
        print("\n计算句子相似度:")
        for i in range(len(test_texts)):
            for j in range(i+1, len(test_texts)):
                similarity = torch.cosine_similarity(
                    embeddings[i:i+1], 
                    embeddings[j:j+1]
                ).item()
                print(f"  '{test_texts[i]}' vs '{test_texts[j]}': {similarity:.4f}")
    
    print()
    print("=" * 60)
    print("模型定义测试完成！")
    print("=" * 60)


if __name__ == "__main__":
    test_model()

