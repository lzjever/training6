"""检查三元组数据的正确性"""
import json

# 读取生成的数据
with open('data/train_triplets.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

triplets = data['triplets']

# 检查错误
errors = []
duplicates = []
seen = set()

for i, t in enumerate(triplets):
    anchor = t['anchor']
    positive = t['positive']
    negative = t['negative']
    
    # 检查1: negative是否等于positive
    if negative == positive:
        errors.append({
            'index': i,
            'type': 'negative_equals_positive',
            'triplet': t
        })
    
    # 检查2: negative是否等于anchor
    if negative == anchor:
        errors.append({
            'index': i,
            'type': 'negative_equals_anchor',
            'triplet': t
        })
    
    # 检查3: 重复
    key = (anchor, positive, negative)
    if key in seen:
        duplicates.append({
            'index': i,
            'triplet': t
        })
    seen.add(key)

print("=" * 60)
print("三元组数据检查报告")
print("=" * 60)
print()
print(f"总三元组数: {len(triplets)}")
print(f"唯一三元组数: {len(seen)}")
print(f"错误三元组数: {len(errors)}")
print(f"重复三元组数: {len(duplicates)}")
print()

if errors:
    print("错误详情:")
    print("-" * 60)
    for err in errors[:10]:  # 只显示前10个
        print(f"索引 {err['index']}: {err['type']}")
        print(f"  anchor: {err['triplet']['anchor']}")
        print(f"  positive: {err['triplet']['positive']}")
        print(f"  negative: {err['triplet']['negative']}")
        print()
    
    if len(errors) > 10:
        print(f"... 还有 {len(errors) - 10} 个错误")
        print()

if duplicates:
    print("重复详情:")
    print("-" * 60)
    for dup in duplicates[:10]:  # 只显示前10个
        print(f"索引 {dup['index']}:")
        print(f"  anchor: {dup['triplet']['anchor']}")
        print(f"  positive: {dup['triplet']['positive']}")
        print(f"  negative: {dup['triplet']['negative']}")
        print()
    
    if len(duplicates) > 10:
        print(f"... 还有 {len(duplicates) - 10} 个重复")
        print()

if not errors and not duplicates:
    print("✓ 数据检查通过！所有三元组都是正确的且唯一的。")
else:
    print("✗ 发现问题，请检查数据生成脚本。")

