import logging
from pathlib import Path


logger = logging.getLogger(__name__)


def configure_chinese_font():
    """
    配置 matplotlib 中文字体。
    按优先级检测系统字体，找不到时手动注册 NotoSansSC-VF.ttf。
    应在所有 matplotlib 绘图代码的最开头调用一次。
    """
    candidates = [
        "SimHei",
        "Microsoft YaHei",
        "Noto Sans SC",
        "NotoSansSC",
        "STHeiti",
        "WenQuanYi Micro Hei",
    ]

    import matplotlib.pyplot as plt
    import matplotlib.font_manager as fm

    # 刷新字体缓存
    fm.fontManager.__init__()
    available = set(f.name for f in fm.fontManager.ttflist)

    for font_name in candidates:
        if font_name in available:
            plt.rcParams['font.sans-serif'] = [font_name] + plt.rcParams.get('font.sans-serif', [])
            plt.rcParams['axes.unicode_minus'] = False
            logger.info("已配置中文字体: %s", font_name)
            return font_name

    # 兜底：手动注册 Windows 常见路径的 Noto Sans SC
    font_path = Path(r"C:\Windows\Fonts\NotoSansSC-VF.ttf")
    if font_path.exists():
        fm.fontManager.addfont(str(font_path))
        plt.rcParams['font.sans-serif'] = ["Noto Sans SC"] + plt.rcParams.get('font.sans-serif', [])
        plt.rcParams['axes.unicode_minus'] = False
        logger.info("已手动注册字体: %s", font_path)
        return "Noto Sans SC"

    logger.warning("未找到可用中文字体，图表中的中文可能显示为方框")
    return None
