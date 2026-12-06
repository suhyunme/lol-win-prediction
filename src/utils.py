from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent

# 모든 특징은 "블루팀 − 레드팀" (퍼스트 블러드/타워는 블루 +1, 레드 −1, 아직 없음 0)
FEATURES = [
    "gold_diff", "xp_diff", "cs_diff", "kill_diff",
    "dragon_diff", "herald_diff", "grub_diff", "tower_diff",
    "first_blood", "first_tower",
]


def set_korean_font():
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Malgun Gothic", "AppleGothic", "NanumGothic"):
        if name in have:
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False


def load_config(path=None):
    with open(path or ROOT / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)
