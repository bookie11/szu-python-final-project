"""生成实验报告配图：
1. figs/system_overview.png：完整系统架构与张量维度流图（红框标出个人实现模块）
2. figs/score_charts_comparison.png：文搜图（"a panda"）与图搜文（Photo 08）分数柱状图双联对比图
"""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from clip import CLIP
from build_gallery import load_gallery


def draw_box(ax, x, y, w, h, tag, title, subtitle, shape_text, is_mine=False):
    if is_mine:
        edge = "#C81C18"
        face = "#FFF5F5"
        tag_bg = "#C81C18"
        title_color = "#991B1B"
        sub_color = "#7F1D1D"
        lw = 1.7
    else:
        edge = "#64748B"
        face = "#F1F5F9"
        tag_bg = "#475569"
        title_color = "#1E293B"
        sub_color = "#475569"
        lw = 1.2

    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.007,rounding_size=0.014",
        facecolor=face,
        edgecolor=edge,
        linewidth=lw,
        zorder=2,
    )
    ax.add_patch(box)

    header_y = y + h - 0.025
    tag_w = max(0.050, len(tag) * 0.0067)
    tag_box = FancyBboxPatch(
        (x + 0.007, header_y - 0.014),
        tag_w,
        0.028,
        boxstyle="round,pad=0.002,rounding_size=0.006",
        facecolor=tag_bg,
        edgecolor="none",
        zorder=3,
    )
    ax.add_patch(tag_box)
    ax.text(
        x + 0.007 + tag_w / 2,
        header_y,
        tag,
        color="white",
        fontsize=6.8,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=4,
    )

    ax.text(
        x + 0.013 + tag_w,
        header_y,
        title,
        color=title_color,
        fontsize=8.0,
        fontweight="bold",
        ha="left",
        va="center",
        zorder=4,
    )

    if shape_text:
        ax.text(
            x + w - 0.007,
            header_y,
            shape_text,
            color=edge,
            fontsize=6.6,
            ha="right",
            va="center",
            bbox={"boxstyle": "round,pad=0.16", "facecolor": "white", "edgecolor": edge, "linewidth": 0.65},
            zorder=4,
        )

    ax.text(
        x + 0.009,
        y + 0.010,
        subtitle,
        color=sub_color,
        fontsize=7.1,
        ha="left",
        va="bottom",
        linespacing=1.30,
        zorder=4,
    )


def draw_arrow(ax, x1, y1, x2, y2, color="#64748B", style="-|>", ls="-", rad=0.0):
    conn = f"arc3,rad={rad}" if rad != 0 else "arc3,rad=0.0"
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops={
            "arrowstyle": style,
            "color": color,
            "lw": 1.45,
            "ls": ls,
            "mutation_scale": 10.0,
            "connectionstyle": conn,
        },
        zorder=5,
    )


def make_system_overview(out_path: Path):
    fig, ax = plt.subplots(figsize=(14.4, 6.2), dpi=220)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # 顶栏标题与图例完全分离，不重叠
    ax.text(
        0.012,
        0.958,
        "Final Project: OpenCLIP Multimodal Retrieval Pipeline",
        fontsize=12.4,
        fontweight="bold",
        color="#0F172A",
        ha="left",
        va="center",
    )

    leg_mine = FancyBboxPatch(
        (0.545, 0.933), 0.235, 0.048,
        boxstyle="round,pad=0.004,rounding_size=0.010",
        facecolor="#FFF5F5", edgecolor="#C81C18", linewidth=1.65,
    )
    ax.add_patch(leg_mine)
    ax.text(0.6625, 0.957, "Implemented / Reused by Student",
            color="#B91C1C", fontsize=7.9, fontweight="bold", ha="center", va="center")

    leg_prov = FancyBboxPatch(
        (0.793, 0.933), 0.195, 0.048,
        boxstyle="round,pad=0.004,rounding_size=0.010",
        facecolor="#F1F5F9", edgecolor="#64748B", linewidth=1.2,
    )
    ax.add_patch(leg_prov)
    ax.text(0.8905, 0.957, "Provided Starter & Weights",
            color="#334155", fontsize=7.9, fontweight="bold", ha="center", va="center")

    # 三大区域面板
    cols = [
        (0.012, 0.312, "(a) Dual-Tower Encoders (P1 + P4)"),
        (0.344, 0.312, "(b) Matching, Loss & Local Gallery"),
        (0.676, 0.312, "(c) Visualization & Web App (P2 + P3)"),
    ]
    for cx, cw, ctitle in cols:
        panel = FancyBboxPatch(
            (cx, 0.020), cw, 0.890,
            boxstyle="round,pad=0.005,rounding_size=0.015",
            facecolor="#FFFFFF", edgecolor="#CBD5E1", linewidth=1.0, zorder=1,
        )
        ax.add_patch(panel)
        ax.text(cx + 0.012, 0.882, ctitle, fontsize=9.2, fontweight="bold", color="#0F172A", ha="left", va="center")

    bw = 0.286
    # 四行统一盒高与间距，保证文字不撞标题栏
    h_box = 0.162
    y_rows = [0.688, 0.476, 0.264, 0.052]

    # ---------- Column A: Dual-Tower Encoders ----------
    ax_x = 0.026
    draw_box(
        ax, ax_x, y_rows[0], bw, h_box,
        "Provided", "Preprocess & Weights",
        "PreprocessImage: 224x224 -> [B,3,224,224]\nPreprocessText: byte-BPE -> [B,77]\nopenclip.npz: fine-tuned ViT-B/32 weights",
        "Given", is_mine=False,
    )
    draw_box(
        ax, ax_x, y_rows[1], bw, h_box,
        "P1 Reuse", "ImageEncoder (TODO 01-06)",
        "Patchify [B,49,3072] -> embed [B,50,768]\n12x TransformerBlock (12 heads, causal=False)\nCLS -> post_norm -> visual.proj -> L2 norm",
        "[B,512]", is_mine=True,
    )
    draw_box(
        ax, ax_x, y_rows[2], bw, h_box,
        "TODO-07", "TextEncoder.__call__",
        "Token + pos [B,77,512] -> 12x causal Block\n(8 heads, causal=True, no padding mask)\nFirst EOT=49407 -> text_projection -> L2 norm",
        "[B,512]", is_mine=True,
    )
    draw_box(
        ax, ax_x, y_rows[3], bw, h_box,
        "Provided", "Numerical Helpers",
        "helpers.py: LayerNorm, exact erf GELU,\nattention_weights, causal_mask, unit_vector\nShared cleanly by image & text towers",
        "FP32", is_mine=False,
    )
    # 箭头都在框外走，绝不压文字
    draw_arrow(ax, ax_x + bw / 2, y_rows[0], ax_x + bw / 2, y_rows[1] + h_box, "#C81C18")
    # 左侧空白缝隙绕过 ImageEncoder 连向 TextEncoder
    ax.plot([ax_x - 0.008, ax_x - 0.008], [y_rows[0] + h_box * 0.35, y_rows[2] + h_box * 0.65],
            color="#C81C18", lw=1.35, ls="--", zorder=5)
    ax.plot([ax_x - 0.008, ax_x], [y_rows[0] + h_box * 0.35, y_rows[0] + h_box * 0.35],
            color="#C81C18", lw=1.35, ls="--", zorder=5)
    draw_arrow(ax, ax_x - 0.008, y_rows[2] + h_box * 0.65, ax_x, y_rows[2] + h_box * 0.65, "#C81C18", ls="--")
    draw_arrow(ax, ax_x + bw / 2, y_rows[3] + h_box, ax_x + bw / 2, y_rows[2], "#64748B")

    # ---------- Column B: Matching, Loss & Local Gallery ----------
    bx_x = 0.357
    draw_box(
        ax, bx_x, y_rows[0], bw, h_box,
        "TODO-08", "CLIP.similarity()",
        "Cosine similarity matrix: images @ texts.T\nUnit-length vectors -> dot product = cosine\nShared by Text->Image & Image->Text queries",
        "[N,M]", is_mine=True,
    )
    draw_box(
        ax, bx_x, y_rows[1], bw, h_box,
        "TODO-09", "CLIP.contrastive_loss()",
        "Scale by exp(logit_scale)=100 -> logits [B,B]\nRow-max shift + log-sum-exp cross-entropy\nAverage I2T & T2I loss -> Python float",
        "scalar", is_mine=True,
    )
    draw_box(
        ax, bx_x, y_rows[2], bw, h_box,
        "Gallery", "build_gallery.py",
        "Pre-encode 10 demo pairs into local DB:\ngallery/records.json (img, caption, headline)\ngallery/features.npz (img/text [10,512])",
        "10 rows", is_mine=True,
    )
    draw_box(
        ax, bx_x, y_rows[3], bw, h_box,
        "Check", "test.py --check",
        "Verify vs teacher FP32 reference embeddings\nCheck finite symmetric loss & 10/10 cases\nResult: max_abs <= 2.8e-7, 10/10 PASS",
        "10/10", is_mine=False,
    )
    draw_arrow(ax, bx_x + bw / 2, y_rows[0], bx_x + bw / 2, y_rows[1] + h_box, "#C81C18")
    draw_arrow(ax, bx_x + bw / 2, y_rows[2], bx_x + bw / 2, y_rows[3] + h_box, "#64748B")

    # 跨列连接 A -> B
    draw_arrow(ax, ax_x + bw, y_rows[1] + h_box * 0.55, bx_x, y_rows[0] + h_box * 0.45, "#C81C18")
    draw_arrow(ax, ax_x + bw, y_rows[2] + h_box * 0.72, bx_x, y_rows[0] + h_box * 0.20, "#C81C18")
    draw_arrow(ax, ax_x + bw, y_rows[2] + h_box * 0.42, bx_x, y_rows[2] + h_box * 0.50, "#C81C18", ls="--")

    # ---------- Column C: Visualization & Web App ----------
    cx_x = 0.689
    draw_box(
        ax, cx_x, y_rows[0], bw, h_box,
        "P2 Chart", "score_chart.py",
        "Matplotlib bar chart ordered by row 01..10\nHighlight Top-1 in red, other Top-K in blue\nEncode PNG base64 for live frontend display",
        "PNG", is_mine=True,
    )
    draw_box(
        ax, cx_x, y_rows[1], bw, h_box,
        "P3 API", "web_app.py (FastAPI)",
        "Uvicorn server at http://127.0.0.1:8765\nPOST /api/search/text & /api/search/image\nRank via model.rank(scores), clean uploads",
        "FastAPI", is_mine=True,
    )
    draw_box(
        ax, cx_x, y_rows[2], bw, h_box,
        "Web UI", "web/index.html",
        "Text search box + drag-and-drop photo upload\nTop-K selector, live score chart, ranked cards\nGallery strip & one-click stop-server button",
        "HTML/JS", is_mine=True,
    )
    draw_box(
        ax, cx_x, y_rows[3], bw, h_box,
        "Output", "Bidirectional Retrieval",
        "T2I ('a panda'): Row 08 Panda (0.7133) #1\nI2T (Photo 08):  Row 08 Chengdu (0.8119) #1\nAligned original photos, captions & scores",
        "Top-K", is_mine=True,
    )
    draw_arrow(ax, cx_x + bw / 2, y_rows[0], cx_x + bw / 2, y_rows[1] + h_box, "#C81C18")
    draw_arrow(ax, cx_x + bw / 2, y_rows[1], cx_x + bw / 2, y_rows[2] + h_box, "#C81C18")
    draw_arrow(ax, cx_x + bw / 2, y_rows[2], cx_x + bw / 2, y_rows[3] + h_box, "#C81C18")

    # 跨列连接 B -> C
    draw_arrow(ax, bx_x + bw, y_rows[0] + h_box * 0.50, cx_x, y_rows[0] + h_box * 0.50, "#C81C18")
    draw_arrow(ax, bx_x + bw, y_rows[2] + h_box * 0.50, cx_x, y_rows[1] + h_box * 0.50, "#C81C18")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight", pad_inches=0.06, facecolor="white")
    plt.close(fig)
    print("SAVED", out_path)


def make_score_comparison(out_path: Path):
    model = CLIP()
    records, img_mat, txt_mat = load_gallery(model=model)

    q_txt = model.encode_text("a panda")
    s_t2i = model.similarity(img_mat, q_txt)[:, 0]
    top_t2i = model.rank(s_t2i)[:3]

    q_img = model.encode_image(ROOT / records[7]["img"])
    s_i2t = model.similarity(q_img, txt_mat)[0]
    top_i2t = model.rank(s_i2t)[:3]

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 3.65), dpi=200, sharey=True)
    fig.patch.set_facecolor("white")

    panels = [
        (axes[0], s_t2i, top_t2i, '(a) Text -> Image: query = "a panda"'),
        (axes[1], s_i2t, top_i2t, "(b) Image -> Text: query = Photo 08 (Panda)"),
    ]

    short_axis = [
        "Art", "Ice\nCream", "Lincoln", "Shop", "Birds",
        "Founders", "Vintage\nCar", "Panda", "Sketch", "Van\nGogh",
    ]
    x = np.arange(len(records))
    xtick_labels = [f"{r['row_label']}\n{short_axis[i]}" for i, r in enumerate(records)]

    for ax, scores, top_idx, title in panels:
        ax.set_facecolor("#F8FAFC")
        top_set = set(int(i) for i in top_idx)
        best = int(top_idx[0])
        colors = [
            "#DC2626" if i == best else ("#2563EB" if i in top_set else "#CBD5E1")
            for i in range(len(scores))
        ]
        bars = ax.bar(x, scores, width=0.62, color=colors, edgecolor="white", linewidth=0.7, zorder=3)
        for i, (bar, val) in enumerate(zip(bars, scores)):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                float(val) + 0.016,
                f"{float(val):.3f}",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold" if i == best else "normal",
                color="#B91C1C" if i == best else ("#1D4ED8" if i in top_set else "#475569"),
            )
        ax.set_xticks(x)
        ax.set_xticklabels(xtick_labels, fontsize=7.2, color="#334155")
        ax.set_ylim(0.0, 0.96)
        ax.grid(axis="y", linestyle="--", linewidth=0.6, color="#E2E8F0", zorder=1)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#CBD5E1")
        ax.spines["bottom"].set_color("#CBD5E1")
        ax.set_title(title, fontsize=9.8, fontweight="bold", color="#0F172A", pad=8)
        ax.set_xlabel("Gallery Row (ordered 01 to 10)", fontsize=8.3, color="#475569", labelpad=4)

    axes[0].set_ylabel("Cosine Similarity", fontsize=8.8, color="#334155")
    legend_handles = [
        Patch(facecolor="#DC2626", label="Top-1 (Row 08)"),
        Patch(facecolor="#2563EB", label="Rank #2 & #3"),
        Patch(facecolor="#CBD5E1", label="Other rows"),
    ]
    axes[1].legend(
        handles=legend_handles,
        loc="upper left",
        frameon=True,
        facecolor="white",
        edgecolor="#E2E8F0",
        fontsize=7.6,
        ncol=3,
    )

    fig.tight_layout(w_pad=1.5)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight", pad_inches=0.06, facecolor="white")
    plt.close(fig)
    print("SAVED", out_path)


if __name__ == "__main__":
    figs_dir = Path(__file__).resolve().parent / "figs"
    make_system_overview(figs_dir / "system_overview.png")
    make_score_comparison(figs_dir / "score_charts_comparison.png")
