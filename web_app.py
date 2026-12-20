"""FastAPI + Uvicorn 图文双向检索 Web 应用（整合 Project 1 ~ Project 4）。

功能：
- 文搜图（POST /api/search/text）：文本查询 -> TextEncoder -> 与 img_features 计算余弦相似度 -> Top-K + Matplotlib 分数柱状图
- 图搜文（POST /api/search/image）：上传图片（或选择演示图） -> ImageEncoder -> 与 text_features 计算余弦相似度 -> Top-K + Matplotlib 分数柱状图
- 图库信息（GET /api/info）：返回 10 条本地图库元数据与模型配置
- 停止服务（POST /api/shutdown）：对应课程演示视频右上角“停止服务”按钮

启动命令：
    python3 -B web_app.py
或：
    python3 -m uvicorn web_app:app --host 127.0.0.1 --port 8765
"""
import os
import signal
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from build_gallery import load_gallery
from clip import CLIP
from score_chart import render_score_chart_base64

ROOT = Path(__file__).resolve().parent
DEMO_IMAGES_DIR = ROOT / "demo_data" / "images"
WEB_DIR = ROOT / "web"

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MAX_UPLOAD_BYTES = 8 * 1024 * 1024  # 8 MB


class AppState:
    """保存常驻内存的模型与已预计算的图库特征矩阵，避免每次请求重复加载。"""
    model: Optional[CLIP] = None
    records: list = []
    img_features: Optional[np.ndarray] = None
    text_features: Optional[np.ndarray] = None
    load_seconds: float = 0.0


state = AppState()


def ensure_loaded():
    if state.model is None:
        t0 = time.perf_counter()
        state.model = CLIP()
        state.records, state.img_features, state.text_features = load_gallery(model=state.model)
        state.load_seconds = time.perf_counter() - t0


@asynccontextmanager
async def lifespan(app: FastAPI):
    ensure_loaded()
    yield


app = FastAPI(
    title="NumPy CLIP · 图文检索",
    description="OpenCLIP ViT-B/32 纯 NumPy 图文双向检索系统（SZU Python 程序设计综合项目）",
    version="1.0.0",
    lifespan=lifespan,
)

# 静态资源挂载：演示图片与前端页面资源
if DEMO_IMAGES_DIR.exists():
    app.mount("/demo_images", StaticFiles(directory=str(DEMO_IMAGES_DIR)), name="demo_images")
if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


class TextSearchRequest(BaseModel):
    query: str
    top_k: int = 5


class DemoImageSearchRequest(BaseModel):
    row_index: int
    top_k: int = 5


def _format_results(scores: np.ndarray, top_indices: np.ndarray):
    results = []
    for rank_idx, row_idx in enumerate(top_indices, start=1):
        idx = int(row_idx)
        row = state.records[idx]
        results.append(
            {
                "rank": rank_idx,
                "row_index": idx,
                "row_label": row["row_label"],
                "short_label": row["short_label"],
                "score": float(scores[idx]),
                "article_id": row["article_id"],
                "image_url": f"/demo_images/{row['filename']}",
                "caption": row["caption"],
                "headline": row["headline"],
                "text": row["text"],
                "topic": row["topic"],
                "source_url": row["url"],
            }
        )
    return results


@app.get("/")
def index():
    index_path = WEB_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="前端页面 web/index.html 不存在")
    return FileResponse(str(index_path))


@app.get("/api/info")
def get_info():
    ensure_loaded()
    return {
        "model": "OpenCLIP ViT-B/32 (NumPy · CPU)",
        "gallery_count": len(state.records),
        "feature_dim": int(state.img_features.shape[1]),
        "load_seconds": round(state.load_seconds, 2),
        "records": [
            {
                "index": r["index"],
                "row_label": r["row_label"],
                "short_label": r["short_label"],
                "topic": r["topic"],
                "headline": r["headline"],
                "caption": r["caption"],
                "image_url": f"/demo_images/{r['filename']}",
                "source_url": r["url"],
            }
            for r in state.records
        ],
    }


@app.post("/api/search/text")
def search_text(payload: TextSearchRequest):
    ensure_loaded()
    query = (payload.query or "").strip()
    if not query:
        raise HTTPException(status_code=400, detail="请输入英文描述或关键词")

    top_k = max(1, min(int(payload.top_k), len(state.records)))
    t0 = time.perf_counter()

    # 1. 编码文本查询得到 [1, 512]，与图库图像特征 [N, 512] 计算余弦相似度
    query_feature = state.model.encode_text(query)
    scores = state.model.similarity(state.img_features, query_feature)[:, 0]
    order = state.model.rank(scores)
    top_indices = order[:top_k]

    elapsed = time.perf_counter() - t0
    chart_data_url = render_score_chart_base64(
        scores=scores,
        records=state.records,
        top_indices=top_indices,
        mode_label="Text -> Image",
        query_label=query,
    )

    return {
        "mode": "text_to_image",
        "query": query,
        "elapsed_seconds": round(elapsed, 2),
        "gallery_count": len(state.records),
        "top_k": top_k,
        "scores": [float(s) for s in scores],
        "chart_data_url": chart_data_url,
        "results": _format_results(scores, top_indices),
    }


@app.post("/api/search/image/demo")
def search_demo_image(payload: DemoImageSearchRequest):
    """直接使用图库内的指定演示图执行图搜文，便于一键验证 PPT 第 4 页示例。"""
    ensure_loaded()
    idx = int(payload.row_index)
    if idx < 0 or idx >= len(state.records):
        raise HTTPException(status_code=400, detail="演示图片行号越界")

    top_k = max(1, min(int(payload.top_k), len(state.records)))
    row = state.records[idx]
    img_path = ROOT / row["img"]

    t0 = time.perf_counter()
    query_feature = state.model.encode_image(img_path)
    scores = state.model.similarity(query_feature, state.text_features)[0]
    order = state.model.rank(scores)
    top_indices = order[:top_k]
    elapsed = time.perf_counter() - t0

    query_label = f"Row {row['row_label']} ({row['short_label']})"
    chart_data_url = render_score_chart_base64(
        scores=scores,
        records=state.records,
        top_indices=top_indices,
        mode_label="Image -> Text",
        query_label=query_label,
    )

    return {
        "mode": "image_to_text",
        "query": query_label,
        "query_image_url": f"/demo_images/{row['filename']}",
        "elapsed_seconds": round(elapsed, 2),
        "gallery_count": len(state.records),
        "top_k": top_k,
        "scores": [float(s) for s in scores],
        "chart_data_url": chart_data_url,
        "results": _format_results(scores, top_indices),
    }


@app.post("/api/search/image")
async def search_image(
    file: UploadFile = File(...),
    top_k: int = Form(5),
):
    """接收用户上传的图片，编码后检索图库中最匹配的原始图文描述。"""
    ensure_loaded()
    filename = file.filename or "upload.jpg"
    suffix = Path(filename).suffix.lower() or ".jpg"
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="仅支持 JPG / PNG / WebP / BMP 图片格式")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="上传文件为空")
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=400, detail="图片大小超过 8 MB 限制")

    top_k = max(1, min(int(top_k), len(state.records)))
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(content)
            tmp_path = Path(tmp.name)

        t0 = time.perf_counter()
        # 1. 编码上传图片得到 [1, 512]，与图库文本特征 [N, 512] 计算余弦相似度
        query_feature = state.model.encode_image(tmp_path)
        scores = state.model.similarity(query_feature, state.text_features)[0]
        order = state.model.rank(scores)
        top_indices = order[:top_k]
        elapsed = time.perf_counter() - t0
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"图片解析或推理失败：{exc}") from exc
    finally:
        # 遵循演示说明：查询结束后立即删除临时上传文件
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    chart_data_url = render_score_chart_base64(
        scores=scores,
        records=state.records,
        top_indices=top_indices,
        mode_label="Image -> Text",
        query_label=filename,
    )

    return {
        "mode": "image_to_text",
        "query": filename,
        "elapsed_seconds": round(elapsed, 2),
        "gallery_count": len(state.records),
        "top_k": top_k,
        "scores": [float(s) for s in scores],
        "chart_data_url": chart_data_url,
        "results": _format_results(scores, top_indices),
    }


@app.post("/api/shutdown")
def shutdown():
    """响应右上角“停止服务”按钮，短暂延迟后向当前进程发送 SIGINT。"""
    def _stop():
        time.sleep(0.35)
        os.kill(os.getpid(), signal.SIGINT)

    threading.Thread(target=_stop, daemon=True).start()
    return JSONResponse({"status": "stopping", "message": "服务正在停止..."})


if __name__ == "__main__":
    import uvicorn
    print("Starting NumPy CLIP Multimodal Retrieval at http://127.0.0.1:8765")
    uvicorn.run(app, host="127.0.0.1", port=8765, log_level="info")
