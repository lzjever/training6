"""测试Transformer模型是否能正常工作"""
import torch
import sys
import os

# 添加scripts目录到路径
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(script_dir, 'scripts'))

# 导入模型定义
import importlib.util
model_file = os.path.join(script_dir, 'scripts', '02_simple_model.py')
spec = importlib.util.spec_from_file_location("simple_model", model_file)
simple_model = importlib.util.module_from_spec(spec)
spec.loader.exec_module(simple_model)
SimpleEmbeddingModel = simple_model.SimpleEmbeddingModel
SimpleTokenizer = simple_model.SimpleTokenizer

print("=" * 60)
print("测试Transformer模型")
print("=" * 60)
print()

# 创建模型
print("创建模型...")
try:
    model = SimpleEmbeddingModel(
        vocab_size=1000,
        embedding_dim=128,  # 128能被8整除
        hidden_dim=256,
        output_dim=64,
        num_heads=8,
        num_layers=2,
        max_seq_length=50
    )
    print(f"✓ 模型创建成功")
    print(f"  模型参数数量: {sum(p.numel() for p in model.parameters()):,}")
    print()
except Exception as e:
    print(f"✗ 模型创建失败: {e}")
    sys.exit(1)

# 创建分词器
print("创建分词器...")
try:
    tokenizer = SimpleTokenizer(vocab_size=1000)
    print("✓ 分词器创建成功")
    print()
except Exception as e:
    print(f"✗ 分词器创建失败: {e}")
    sys.exit(1)

# 测试前向传播
print("测试前向传播...")
try:
    model.eval()
    test_texts = ["How old are you?", "What is your age?"]
    batch_texts = [tokenizer.encode(text) for text in test_texts]
    batch_tensor = torch.tensor(batch_texts, dtype=torch.long)
    
    with torch.no_grad():
        embeddings = model(batch_tensor)
    
    print(f"✓ 前向传播成功")
    print(f"  输入形状: {batch_tensor.shape}")
    print(f"  输出形状: {embeddings.shape}")
    print(f"  输出向量示例 (前5维): {embeddings[0, :5].tolist()}")
    print()
    
    # 计算相似度
    similarity = torch.cosine_similarity(
        embeddings[0:1], 
        embeddings[1:2]
    ).item()
    print(f"  相似度: {similarity:.4f}")
    print()
    
except Exception as e:
    print(f"✗ 前向传播失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("=" * 60)
print("✓ 所有测试通过！Transformer模型工作正常。")
print("=" * 60)

