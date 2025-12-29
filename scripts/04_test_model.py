"""
实验4: 测试模型

使用训练好的模型进行语义搜索测试，评估模型性能。
"""

import json
import os
import sys
import torch
import numpy as np
from typing import List, Tuple
from sklearn.metrics.pairwise import cosine_similarity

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


def load_model(model_path: str, device: torch.device):
    """加载训练好的模型"""
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    
    config = checkpoint['config']
    vocab_size = checkpoint.get('tokenizer_vocab_size', config['vocab_size'])
    
    # 重新创建tokenizer（因为不能直接序列化）
    tokenizer = SimpleTokenizer(vocab_size=vocab_size)
    
    model = SimpleEmbeddingModel(
        vocab_size=config['vocab_size'],
        embedding_dim=config['embedding_dim'],
        hidden_dim=config['hidden_dim'],
        output_dim=config['output_dim']
    ).to(device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    return model, tokenizer, config


def encode_texts(model: SimpleEmbeddingModel, tokenizer: SimpleTokenizer, 
                 texts: List[str], device: torch.device, max_length: int = 50) -> np.ndarray:
    """将文本列表编码为嵌入向量"""
    model.eval()
    embeddings = []
    
    with torch.no_grad():
        for text in texts:
            indices = tokenizer.encode(text, max_length)
            tensor = torch.tensor([indices], dtype=torch.long).to(device)
            embedding = model(tensor)
            embeddings.append(embedding.cpu().numpy()[0])
    
    return np.array(embeddings)


def semantic_search(query: str, documents: List[str], model: SimpleEmbeddingModel,
                   tokenizer: SimpleTokenizer, device: torch.device, top_k: int = 3) -> List[Tuple[str, float]]:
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
    # 编码查询和文档
    query_emb = encode_texts(model, tokenizer, [query], device)
    doc_embs = encode_texts(model, tokenizer, documents, device)
    
    # 计算余弦相似度
    similarities = cosine_similarity(query_emb, doc_embs)[0]
    
    # 排序并返回top_k
    top_indices = np.argsort(similarities)[::-1][:top_k]
    
    results = [(documents[i], float(similarities[i])) for i in top_indices]
    
    return results


def evaluate_on_test_set(model: SimpleEmbeddingModel, tokenizer: SimpleTokenizer,
                        test_file: str, device: torch.device):
    """在测试集上评估模型"""
    with open(test_file, 'r', encoding='utf-8') as f:
        test_data = json.load(f)
    
    test_queries = test_data['test_queries']
    
    print("=" * 60)
    print("在测试集上评估模型")
    print("=" * 60)
    print()
    
    all_docs = []
    for query_data in test_queries:
        all_docs.extend(query_data['relevant_docs'])
        all_docs.extend(query_data['irrelevant_docs'])
    
    # 去重
    all_docs = list(set(all_docs))
    
    correct_at_1 = 0
    correct_at_3 = 0
    total = len(test_queries)
    
    for i, query_data in enumerate(test_queries):
        query = query_data['query']
        relevant_docs = set(query_data['relevant_docs'])
        
        # 执行搜索
        results = semantic_search(query, all_docs, model, tokenizer, device, top_k=3)
        
        # 检查结果
        retrieved_docs = [doc for doc, _ in results]
        retrieved_set = set(retrieved_docs)
        
        # 计算准确率
        if retrieved_docs[0] in relevant_docs:
            correct_at_1 += 1
        if len(retrieved_set & relevant_docs) > 0:
            correct_at_3 += 1
        
        # 打印结果
        print(f"查询 {i+1}: {query}")
        print(f"相关文档: {', '.join(relevant_docs)}")
        print("搜索结果:")
        for rank, (doc, score) in enumerate(results, 1):
            is_relevant = "✓" if doc in relevant_docs else "✗"
            print(f"  {rank}. [{is_relevant}] {doc} (相似度: {score:.4f})")
        print()
    
    # 计算指标
    precision_at_1 = correct_at_1 / total
    recall_at_3 = correct_at_3 / total
    
    print("=" * 60)
    print("评估结果")
    print("=" * 60)
    print(f"Precision@1: {precision_at_1:.2%} ({correct_at_1}/{total})")
    print(f"Recall@3: {recall_at_3:.2%} ({correct_at_3}/{total})")
    print()


def demonstrate_semantic_search(model: SimpleEmbeddingModel, tokenizer: SimpleTokenizer,
                               device: torch.device):
    """演示语义搜索功能"""
    print("=" * 60)
    print("语义搜索演示")
    print("=" * 60)
    print()
    
    # 文档库
    documents = [
        "How old are you?",
        "What is your age?",
        "你好吗？",
        "你怎么样？",
        "What's the weather like?",
        "How is the weather?",
        "我喜欢编程",
        "我热爱写代码",
        "What time is it?",
        "What's the time now?",
        "人工智能很有趣",
        "AI技术非常有意思",
        "I like to eat pizza.",
        "The sky is blue today.",
        "今天天气很好",
        "我喜欢看电影",
    ]
    
    # 测试查询
    test_queries = [
        "How old are you?",
        "你好吗？",
        "What's the weather like?",
        "我喜欢编程",
    ]
    
    for query in test_queries:
        print(f"查询: '{query}'")
        print("-" * 60)
        
        results = semantic_search(query, documents, model, tokenizer, device, top_k=5)
        
        for rank, (doc, score) in enumerate(results, 1):
            print(f"  {rank}. {doc} (相似度: {score:.4f})")
        
        print()


def main():
    """主函数"""
    print("=" * 60)
    print("实验4: 测试模型")
    print("=" * 60)
    print()
    
    # 配置
    model_path = 'models/best_model.pt'
    test_file = 'data/test_queries.json'
    
    # 检查文件是否存在
    if not os.path.exists(model_path):
        print(f"错误: 模型文件不存在: {model_path}")
        print("请先运行 scripts/03_train_model.py 训练模型")
        return
    
    if not os.path.exists(test_file):
        print(f"错误: 测试文件不存在: {test_file}")
        print("请先运行 scripts/01_prepare_data.py 准备数据")
        return
    
    # 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    print()
    
    # 加载模型
    print(f"加载模型: {model_path}")
    model, tokenizer, config = load_model(model_path, device)
    print("✓ 模型加载成功")
    print()
    
    # 演示语义搜索
    demonstrate_semantic_search(model, tokenizer, device)
    
    # 在测试集上评估
    evaluate_on_test_set(model, tokenizer, test_file, device)
    
    print("=" * 60)
    print("测试完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()

