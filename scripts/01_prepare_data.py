"""
实验1: 准备数据集
生成三元组格式的训练数据（anchor, positive, negative）

三元组是语义搜索模型训练的核心数据结构：
- anchor: 基准句子
- positive: 与anchor意思相近的句子
- negative: 与anchor意思不相关的句子

"""

import json
import os
from typing import List, Tuple

def generate_training_triplets() -> List[Tuple[str, str, str]]:
    """
    生成训练用的三元组数据
    
    返回:
        List[Tuple[str, str, str]]: (anchor, positive, negative) 三元组列表
    """
    # 定义一些语义相似的句子对
    similar_pairs = [
        ("How old are you?", "What is your age?"),
        ("你好吗？", "你怎么样？"),
        ("What's the weather like?", "How is the weather?"),
        ("我喜欢编程", "我热爱写代码"),
        ("What time is it?", "What's the time now?"),
        ("人工智能很有趣", "AI技术非常有意思"),
        ("How are you doing?", "How do you do?"),
        ("Python是一门编程语言", "Python是一种计算机语言"),
        ("What's your name?", "May I know your name?"),
        ("机器学习很强大", "ML技术非常强大"),
    ]
    
    # 定义一些不相关的句子（用作负例）
    unrelated_sentences = [
        "The sky is blue today.",
        "I like to eat pizza.",
        "今天天气很好",
        "我喜欢看电影",
        "The cat is sleeping.",
        "汽车在路上行驶",
        "I need to buy groceries.",
        "这本书很有趣",
        "The music is too loud.",
        "我正在学习新技能",
    ]
    
    # 生成三元组
    triplets = []
    
    # 为每个相似对创建多个三元组
    for anchor, positive in similar_pairs:
        # 为每个anchor-positive对，选择不同的负例
        for negative in unrelated_sentences:
            # 确保negative与anchor和positive都不同
            if negative != anchor and negative != positive:
                triplets.append((anchor, positive, negative))
    
    # 添加一些额外的三元组，使用批内负例策略
    # 将其他样本的positive作为当前样本的negative
    # 注意：直接从similar_pairs生成，而不是从triplets中取
    for i, (anchor, positive) in enumerate(similar_pairs):
        # 使用其他样本的positive作为负例
        for j, (_, other_positive) in enumerate(similar_pairs):
            if i != j:
                # 确保other_positive不等于anchor和positive
                if other_positive != anchor and other_positive != positive:
                    triplets.append((anchor, positive, other_positive))
    
    return triplets

def save_triplets(triplets: List[Tuple[str, str, str]], output_path: str):
    """保存三元组到JSON文件"""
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
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    
    print(f"✓ 已生成 {len(triplets)} 个三元组")
    print(f"✓ 数据已保存到: {output_path}")

def generate_test_queries() -> List[dict]:
    """
    生成测试查询数据
    
    返回:
        List[dict]: 包含查询和相关文档的测试数据
    """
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
                "The sky is blue today.",
            ]
        },
        {
            "query": "你好吗？",
            "relevant_docs": [
                "你怎么样？",
                "你好吗？",
            ],
            "irrelevant_docs": [
                "我喜欢编程",
                "今天天气很好",
                "我正在学习新技能",
            ]
        },
        {
            "query": "What's the weather like?",
            "relevant_docs": [
                "How is the weather?",
                "What's the weather like?",
            ],
            "irrelevant_docs": [
                "What time is it?",
                "I need to buy groceries.",
                "The music is too loud.",
            ]
        },
    ]
    
    return test_data

def save_test_queries(test_data: List[dict], output_path: str):
    """保存测试查询到JSON文件"""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump({"test_queries": test_data}, f, ensure_ascii=False, indent=2)
    
    print(f"✓ 已生成 {len(test_data)} 个测试查询")
    print(f"✓ 测试数据已保存到: {output_path}")

def main():
    """主函数"""
    print("=" * 60)
    print("实验1: 准备数据集")
    print("=" * 60)
    print()
    
    # 生成训练三元组
    print("正在生成训练三元组...")
    triplets = generate_training_triplets()
    
    # 保存训练数据
    train_data_path = "data/train_triplets.json"
    save_triplets(triplets, train_data_path)
    
    print()
    
    # 生成测试查询
    print("正在生成测试查询...")
    test_data = generate_test_queries()
    
    # 保存测试数据
    test_data_path = "data/test_queries.json"
    save_test_queries(test_data, test_data_path)
    
    print()
    print("=" * 60)
    print("数据准备完成！")
    print("=" * 60)
    print()
    print("数据统计:")
    print(f"  - 训练三元组数量: {len(triplets)}")
    print(f"  - 测试查询数量: {len(test_data)}")
    print()
    print("下一步: 运行 scripts/03_train_model.py 开始训练模型")

if __name__ == "__main__":
    main()

