# -*- coding: utf-8 -*-
import os
import re

target_dir = r"G:\博客\myblog\source\_posts"

files = [
    "cxr-multimodal-diagnosis.md",
    "rag-llm-engineering.md",
    "product-design-to-code.md",
]

all_components_used = set()
all_images_used = set()

for fname in files:
    fpath = os.path.join(target_dir, fname)
    with open(fpath, "r", encoding="utf-8") as f:
        content = f.read()

    # 统计汉字数
    chinese_chars = re.findall(r'[\u4e00-\u9fff]', content)
    hanzi_count = len(chinese_chars)

    # 查找所有 class="..." 中的组件类
    class_matches = re.findall(r'class="([^"]+)"', content)
    components_in_file = set()
    for m in class_matches:
        for cls in m.split():
            components_in_file.add(cls.strip())
            all_components_used.add(cls.strip())

    # 查找 cover: / top_img: /images/*.svg 引用
    cover_matches = re.findall(r'(?:cover|top_img):\s*(\S+)', content)
    img_caption_matches = re.findall(r'<div class="img-caption">(.*?)</div>', content, re.DOTALL)
    images_in_file = set()
    for m in cover_matches:
        images_in_file.add(m.strip())
        all_images_used.add(m.strip())

    print(f"\n{'='*60}")
    print(f"文件: {fname}")
    print(f"汉字数: {hanzi_count}")
    print(f"使用的组件类: {sorted(components_in_file)}")
    print(f"引用的图片: {sorted(images_in_file)}")

print(f"\n{'='*60}")
print("所有文件统计汇总:")
print(f"全部使用的组件类 ({len(all_components_used)} 个):")
for c in sorted(all_components_used):
    print(f"  - .{c}")
print(f"\n全部引用的图片 ({len(all_images_used)} 个):")
for i in sorted(all_images_used):
    print(f"  - {i}")
