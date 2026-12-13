"""快速验证数据加载是否正常"""
import pandas as pd
from PIL import Image

df = pd.read_csv(r"d:\毕业论文\data\train.csv")
print(f"训练集样本数: {len(df)}")

# 测试前5张图
success = 0
failed = 0
for i in range(min(5, len(df))):
    path = df.iloc[i]["image_path"]
    try:
        img = Image.open(path)
        success += 1
        print(f"  ✓ {path} - {img.size}")
    except Exception as e:
        failed += 1
        print(f"  ✗ {path} - {e}")

print(f"\n成功: {success}, 失败: {failed}")
