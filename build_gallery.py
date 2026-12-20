"""构建并持久化本地多模态图文检索数据库（Gallery）。

对照课程 PPT 第 2 页数据结构设计：
每条记录包含：
- img: 相对路径（指向 demo_data/images/ 下原图）
- text: 完整英文原文（caption + headline）
- img_feature: 512 维 L2 归一化图像特征（保存在 gallery/features.npz）
- text_feature: 512 维 L2 归一化文本特征（保存在 gallery/features.npz）

records.json 与 features.npz 严格按同一行序（0..N-1，对应界面 Row 01..N）对齐。
"""
import json
import time
from pathlib import Path

import numpy as np

from clip import CLIP

ROOT = Path(__file__).resolve().parent
DEMO_CASES_PATH = ROOT / "demo_data" / "cases.json"
GALLERY_DIR = ROOT / "gallery"
RECORDS_PATH = GALLERY_DIR / "records.json"
FEATURES_PATH = GALLERY_DIR / "features.npz"

# 为 10 条演示图库提供简短英文/中文标签，方便在柱状图坐标轴与网页中清晰展示
SHORT_LABELS = {
    "n24_01dd13ff-83c5-58ce-a321-018c6ae986e5": "Art Wall",
    "n24_0001e992-dc11-5150-88f8-950f63d314c1": "Ice Cream",
    "n24_00bce0e8-553b-5136-ac37-6ee9b80a5d11": "Lincoln",
    "n24_004e0475-5158-5a31-b045-b22dd52f5fbd": "Maternity",
    "n24_0765c4df-9090-5263-89d6-609b7c035f9d": "Birds",
    "n24_0008f3ae-3f53-53e7-8439-163c0024c186": "Founders",
    "n24_013f8125-c120-525a-89c1-e12d6ae07bc6": "Vintage Car",
    "n24_017ea726-ccc3-5ace-840d-11dac408bbea": "Panda",
    "n24_020d509f-5f3d-5715-8d16-acafa9d4a034": "Michelangelo",
    "n24_03abf0c4-9202-55fc-abf2-2e2f3427b322": "Van Gogh",
}


def build_gallery(model=None):
    """编码 demo_data/cases.json 中所有图文对并写入 gallery/ 目录。"""
    t0 = time.perf_counter()
    if model is None:
        model = CLIP()

    with DEMO_CASES_PATH.open(encoding="utf-8") as f:
        demo = json.load(f)

    records = []
    img_features = []
    text_features = []

    for row_idx, item in enumerate(demo["gallery"]):
        img_rel = f"demo_data/{item['image']}"
        img_abs = ROOT / img_rel
        text = item["text"]
        # 单样本编码返回 [1, 512]，取 [0] 得到长度为 512 的单位向量
        img_feat = model.encode_image(img_abs)[0].astype(np.float32)
        text_feat = model.encode_text(text)[0].astype(np.float32)

        img_features.append(img_feat)
        text_features.append(text_feat)
        records.append(
            {
                "index": row_idx,
                "row_label": f"{row_idx + 1:02d}",
                "short_label": SHORT_LABELS.get(item["article_id"], item["topic"]),
                "article_id": item["article_id"],
                "img": img_rel,
                "filename": Path(item["image"]).name,
                "caption": item["caption"],
                "headline": item["headline"],
                "text": text,
                "topic": item["topic"],
                "url": item["url"],
            }
        )

    img_matrix = np.stack(img_features, axis=0)   # [N, 512]
    text_matrix = np.stack(text_features, axis=0)  # [N, 512]

    GALLERY_DIR.mkdir(parents=True, exist_ok=True)
    RECORDS_PATH.write_text(
        json.dumps(records, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    np.savez(
        FEATURES_PATH,
        img_features=img_matrix,
        text_features=text_matrix,
    )

    elapsed = time.perf_counter() - t0
    print(f"Built gallery with {len(records)} rows in {elapsed:.2f}s")
    print(f"  records:  {RECORDS_PATH}")
    print(f"  features: {FEATURES_PATH} (img={img_matrix.shape}, text={text_matrix.shape})")
    return records, img_matrix, text_matrix


def load_gallery(model=None):
    """加载已构建的 gallery；若不存在则自动构建。"""
    if not RECORDS_PATH.exists() or not FEATURES_PATH.exists():
        return build_gallery(model=model)
    records = json.loads(RECORDS_PATH.read_text(encoding="utf-8"))
    with np.load(FEATURES_PATH, allow_pickle=False) as data:
        img_matrix = data["img_features"].astype(np.float32)
        text_matrix = data["text_features"].astype(np.float32)
    return records, img_matrix, text_matrix


if __name__ == "__main__":
    build_gallery()
