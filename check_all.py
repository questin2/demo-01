# -*- coding: utf-8 -*-
"""check_all.py - 6 篇博客升级检查报告生成器"""
import os
import re
import sys

TARGET_DIR = r"G:\博客\myblog\source\_posts"

FILES = [
    ("5.1", "cxr-multimodal-diagnosis.md",
     ["icon-check", "icon-code", "icon-database", "icon-chart", "icon-alert"],
     ["files/losses.py - AsymmetricLoss 修复版",
      "files/train_v2.py - EarlyFusion 训练与早停逻辑",
      "backend/app/services/diagnosis_service.py - 诊断推理服务"]),
    ("5.2", "face-retrieve.md",
     ["icon-search", "icon-database", "icon-check", "icon-alert", "icon-chart"],
     ["app/features/extractor.py - 人脸特征提取器",
      "app/retrieval/vector_store.py - MongoDB 向量存储 + CuPy 检索",
      "性能验证段中加表格"]),
    ("5.3", "medical-image-segmentation.md",
     ["icon-check", "icon-code", "icon-chart", "icon-alert", "icon-book"],
     ["backend/services/segmentation_service.py",
      "backend/services/llm_service.py",
      "frontend/src/components/LVEFChart.vue"]),
    ("5.4", "ecommerce-sales-dashboard.md",
     ["icon-database", "icon-search", "icon-code", "icon-chart", "icon-check"],
     ["backend/app/services/intent_router.py",
      "backend/app/core/llm_client_pool.py",
      "backend/app/services/report_generator.py"]),
    ("5.5", "wechat-ai-bot.md",
     ["icon-database", "icon-code", "icon-check", "icon-alert", "icon-book"],
     ["app/core/chat_router.py",
      "app/tools/tool_registry.py",
      "app/adapters/wechaty_adapter.ts"]),
    ("5.6", "computer-vision-project.md",
     ["icon-code", "icon-check", "icon-chart", "icon-alert", "icon-database"],
     ["vision/digit_cnn/train.py - LeNet++ 训练",
      "vision/style_transfer/losses.py - VGG19 感知损失",
      "vision/unet/model.py - 简化 U-Net + DiceBCE"]),
]

REQUIRED_H2 = [
    "一、项目背景", "二、目标与核心指标", "三、系统架构与数据流", "四、核心代码实现",
    "五、关键算法与工程决策", "六、性能与效果验证", "七、踩坑与收获", "八、可扩展方向与后续工作"
]


def count_code_chars(content: str):
    """计算 ``` 代码块内的字符总数；code-title div 不计入代码，算作正文"""
    total = len(content)
    code_chars = 0
    pattern = re.compile(r"```[a-zA-Z0-9_+\-]*\n([\s\S]*?)```", re.MULTILINE)
    for m in pattern.finditer(content):
        code_chars += len(m.group(1))
    text_chars = total - code_chars
    ratio = (code_chars / total * 100) if total > 0 else 0.0
    return total, text_chars, code_chars, ratio


def count_emojis(text: str) -> int:
    """简单统计 emoji 范围字符数量"""
    # Unicode emoji 常用范围
    emoji_re = re.compile(
        "["
        "\U0001F300-\U0001F9FF"  # Misc Symbols / Pictographs
        "\U0001F600-\U0001F64F"  # Emoticons
        "\U0001F680-\U0001F6FF"  # Transport / Map Symbols
        "\u2600-\u26FF"          # Misc symbols
        "\u2700-\u27BF"          # Dingbats
        "\U0001F700-\U0001F77F"
        "\U0001FA70-\U0001FAFF"
        "]+", flags=re.UNICODE)
    matches = emoji_re.findall(text)
    total = sum(len(m) for m in matches)
    return total


def check_h2_sections(content: str):
    present = [f"## {t}" in content for t in REQUIRED_H2]
    found = [REQUIRED_H2[i] for i, ok in enumerate(present) if ok]
    missing = [REQUIRED_H2[i] for i, ok in enumerate(present) if not ok]
    return sum(present), found, missing


def check_kpi_icons(content: str, expected_icons):
    hits = [(f'xlink:href="#{ic}"' in content) for ic in expected_icons]
    # 同时也得有 .project-kpi 的 div
    kpi_div = bool(re.search(r'class="project-kpi"', content))
    return kpi_div, all(hits), hits


def check_code_titles(content: str, expected_titles_list):
    hits = []
    for expected in expected_titles_list:
        # 5.2 的第三段是表格，不是 code-title，特殊处理
        if expected == "性能验证段中加表格":
            found = "NumPy" in content and "CuPy" in content and "1,000" in content and "12,800" in content
        else:
            found = expected in content
        hits.append(found)
    return all(hits), hits


def check_file_size(path):
    try:
        kb = os.path.getsize(path) / 1024
        return kb > 10, kb
    except Exception as e:
        return False, 0


def main():
    print("=" * 90)
    print("  6 篇博客升级 — 完整检查报告")
    print("=" * 90)
    all_pass = True
    for idx, filename, expected_icons, expected_code_titles in FILES:
        path = os.path.join(TARGET_DIR, filename)
        print()
        print(f"【{idx}】 {filename}")
        print("-" * 90)

        # 文件存在 & 大小
        exists_ok, kb = check_file_size(path)
        if not exists_ok:
            print(f"  [FAIL] 文件检查：文件不存在或 <= 10KB (当前 {kb:.1f} KB)")
            all_pass = False
            continue
        print(f"  [PASS] 文件检查：存在，大小 {kb:.1f} KB（>10KB）")

        with open(path, "r", encoding="utf-8") as f:
            content = f.read()

        # 1. 字符数 & 代码块占比
        total_chars, text_chars, code_chars, ratio = count_code_chars(content)
        ok = ratio >= 35.0
        status = "PASS" if ok else "FAIL"
        if not ok: all_pass = False
        print(f"  [{status}] 代码块占比：正文字符 {text_chars} / 代码字符 {code_chars} / "
              f"总计 {total_chars}  |  占比 {ratio:.1f}%  (≥35% {'PASS' if ok else 'FAIL'})")

        # 2. 8 段标题
        h2_count, h2_found, h2_missing = check_h2_sections(content)
        ok = h2_count == 8
        status = "PASS" if ok else "FAIL"
        if not ok: all_pass = False
        check_str = "✓" if ok else "✗"
        print(f"  [{status}] 8 段标题：{h2_count}/8 {check_str}")
        if h2_missing:
            print(f"         缺失段落：{h2_missing}")

        # 3. KPI 卡 5 列
        kpi_div_ok, icons_ok, icon_hits = check_kpi_icons(content, expected_icons)
        ok = kpi_div_ok and icons_ok
        status = "PASS" if ok else "FAIL"
        if not ok: all_pass = False
        icons_present = sum(1 for h in icon_hits if h)
        print(f"  [{status}] KPI 卡：project-kpi div {'PASS' if kpi_div_ok else 'FAIL'}，"
              f"5 列图标 {icons_present}/5 {'PASS' if icons_ok else 'FAIL'}")
        if not icons_ok:
            print(f"         图标命中详情：{list(zip(expected_icons, icon_hits))}")

        # 4. 3 段核心代码 + code-title
        codes_ok, code_hits = check_code_titles(content, expected_code_titles)
        codes_hit_count = sum(1 for h in code_hits if h)
        status = "PASS" if codes_ok else "FAIL"
        if not codes_ok: all_pass = False
        print(f"  [{status}] 核心代码 + code-title：{codes_hit_count}/3 "
              f"{'PASS' if codes_ok else 'FAIL'}")
        if not codes_ok:
            print(f"         命中详情：{list(zip(expected_code_titles, code_hits))}")

        # 5. Emoji 数量
        em = count_emojis(content)
        ok = em == 0
        status = "PASS" if ok else "FAIL"
        if not ok: all_pass = False
        print(f"  [{status}] Emoji 数量：{em} 个（要求 0）")

    print()
    print("=" * 90)
    if all_pass:
        print("  [✓] 6 篇博客全部通过检查！🎉")
    else:
        print("  [✗] 存在未通过项，请按上面的 FAIL 条目修正。")
    print("=" * 90)
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
