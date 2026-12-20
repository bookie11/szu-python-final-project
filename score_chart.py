"""Matplotlib 匹配分数柱状图绘制模块（复用 Project 2 可视化思路）。

对照课程 PPT 第 3、4 页：
- 柱状图始终按数据库行号（01..N）排列，便于横向比较同一查询与库中每条记录的相似度。
- 使用醒目红色高亮得分最高（Top-1）的条目，Top-K 其余条目使用主蓝色，未入选条目使用浅灰蓝色。
- 避免依赖系统缺失的中文字体，图内标签统一采用清晰的英文/数字格式以确保跨平台无方块乱码。
"""
import io
import base64

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def render_score_chart_bytes(scores, records, top_indices, mode_label, query_label):
    """绘制分数柱状图并返回 PNG 字节流。"""
    scores = np.asarray(scores, dtype=np.float32)
    n = len(scores)
    x = np.arange(n)

    top_set = set(int(i) for i in top_indices)
    best_idx = int(top_indices[0]) if len(top_indices) > 0 else int(np.argmax(scores))

    # 配色方案：Top-1 用珊瑚红突出，其余 Top-K 用科技蓝，其余候选用冷灰蓝
    colors = []
    for i in range(n):
        if i == best_idx:
            colors.append("#dc2626")
        elif i in top_set:
            colors.append("#2563eb")
        else:
            colors.append("#cbd5e1")

    fig, ax = plt.subplots(figsize=(8.4, 3.35), dpi=160)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#f8fafc")

    bars = ax.bar(x, scores, width=0.62, color=colors, edgecolor="#ffffff", linewidth=0.8, zorder=3)

    # 动态设定 Y 轴范围，保证柱顶数字与图例留足空间，不被裁切或遮挡
    min_s = float(scores.min())
    max_s = float(scores.max())
    span = max(max_s - min_s, 0.15)
    y_low = max(-0.2, min(0.0, min_s - 0.15 * span))
    y_high = max_s + 0.38 * span
    ax.set_ylim(y_low, y_high)

    # 柱顶标出精确到 3 位小数的余弦相似度
    for i, (bar, val) in enumerate(zip(bars, scores)):
        label = f"{float(val):.3f}"
        weight = "bold" if i == best_idx else "normal"
        text_color = "#b91c1c" if i == best_idx else ("#1d4ed8" if i in top_set else "#475569")
        offset = 0.025 * span if val >= 0 else -0.045 * span
        va = "bottom" if val >= 0 else "top"
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            float(val) + offset,
            label,
            ha="center",
            va=va,
            fontsize=8.5,
            fontweight=weight,
            color=text_color,
        )

    # X 轴按数据库行号排列，并附带简短主题名
    xtick_labels = [f"{r['row_label']}\n{r['short_label']}" for r in records]
    ax.set_xticks(x)
    ax.set_xticklabels(xtick_labels, fontsize=8, color="#334155")

    ax.axhline(0, color="#94a3b8", linewidth=0.8, zorder=2)
    ax.grid(axis="y", linestyle="--", linewidth=0.6, color="#e2e8f0", zorder=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#cbd5e1")
    ax.spines["bottom"].set_color("#cbd5e1")

    safe_query = query_label if len(query_label) <= 44 else query_label[:41] + "..."
    best_row = records[best_idx]
    ax.set_title(
        f"{mode_label}  |  Query: {safe_query}  |  Top-1: Row {best_row['row_label']} ({best_row['short_label']}, {float(scores[best_idx]):.3f})",
        fontsize=10,
        fontweight="bold",
        color="#0f172a",
        pad=10,
    )
    ax.set_ylabel("Cosine Similarity", fontsize=9, color="#334155")
    ax.set_xlabel("Gallery Row (ordered 01 to 10)", fontsize=8.5, color="#64748b", labelpad=5)

    # 紧凑图例说明颜色含义
    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor="#dc2626", label="Top-1 match"),
        Patch(facecolor="#2563eb", label="Other Top-K"),
        Patch(facecolor="#cbd5e1", label="Other rows"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="upper left",
        frameon=True,
        facecolor="#ffffff",
        edgecolor="#e2e8f0",
        fontsize=7.6,
        ncol=3,
    )

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def render_score_chart_base64(scores, records, top_indices, mode_label, query_label):
    """返回前端 <img src="data:image/png;base64,..."> 可直接使用的字符串。"""
    png_bytes = render_score_chart_bytes(scores, records, top_indices, mode_label, query_label)
    return "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")
