# Final Project: OpenCLIP 多模态图文双向检索系统（NumPy + FastAPI）

深圳大学《Python 程序设计》Final Project 完整代码、Web 应用与实验报告源码。

- 姓名：胡书奇（2025040061）
- 指导教师：樊超

> 注：完整模型权重 `openclip.npz`（585 MB）、原始全量记录 `data.csv`（23 MB）以及运行生成的 `.npz` 特征缓存文件体积较大，按课程要求不上传至仓库；将课程下发包中的 `openclip.npz`、`demo_data/reference.npz` 与 `demo_data/restore_sources/` 放到项目根目录对应位置即可离线完整运行。

## 项目概览

本项目在纯 NumPy（CPU）环境下串联了课程前期各模块，构建了一套支持**文搜图（Text-to-Image）**与**图搜文（Image-to-Text）**的本地多模态检索应用：

1. **检索模型（复用 Project 1 + 完成 Project 4）**
   - `image_encoder.py` + `helpers.py`：复用 Project 1 已通过校验的 OpenCLIP ViT-B/32 图像编码器（12 层、宽 768、12 头，`TODO-01` ~ `TODO-06`），保留 `causal` 开关与按 `self.heads` 动态拆分多头的通用接口。
   - `text_encoder.py`（`TODO-07`）：完成 12 层因果自注意力（`causal=True`、8 头、宽 512）文本编码、首个 `EOT=49407` 位置池化、`text_projection` 投影及 L2 单位化。
   - `clip.py`（`TODO-08` ~ `TODO-09`）：完成归一化特征余弦相似度矩阵 `similarity`（`[N, M]`）以及基于可学习缩放系数 `exp(logit_scale)` 的数值稳定对称交叉熵损失 `contrastive_loss`。
2. **本地图文数据库（`build_gallery.py`）**
   - 预编码 10 条演示图文对，按相同行序保存至 `gallery/records.json`（图片路径、完整 `caption` 与 `headline`、主题、原文链接）与 `gallery/features.npz`（`img_features` `[10, 512]`、`text_features` `[10, 512]`）。
3. **匹配分数柱状图（衔接 Project 2：`score_chart.py`）**
   - 使用 Matplotlib 按数据库行号 `01` ~ `10` 绘制查询与全部候选记录的余弦相似度柱状图，红色突出 Top-1，蓝色标出其余 Top-K。
4. **Web 检索应用（衔接 Project 3：`web_app.py` + `web/index.html`）**
   - 基于 FastAPI + Uvicorn（`http://127.0.0.1:8765`）提供文本搜索、本地拖拽/上传图片、Top-K 选择、实时 Matplotlib 分数柱状图、排序卡片及一键停止服务；上传的临时图片在推理结束后立即删除。

## 目录结构

```text
.
├── image_encoder.py          # 复用的 Project 1 ViT-B/32 图像编码器（含通用 TransformerBlock）
├── helpers.py                # 数值辅助模块（LayerNorm、精确 GELU、causal_mask、unit_vector）
├── preprocess_image.py       # 图像预处理（224x224 双三次缩放与中心裁剪）
├── preprocess_text.py        # 文本预处理（49,408 词表字节级 BPE）
├── text_encoder.py           # TODO-07：因果文本编码器与 EOT 池化
├── clip.py                   # TODO-08 / TODO-09：CLIP 相似度矩阵与对称对比损失
├── test.py                   # 数值校验、十案例测试与命令行交互入口
├── build_gallery.py          # 本地图文数据库构建脚本（输出 gallery/records.json 与 features.npz）
├── score_chart.py            # Matplotlib 按行号余弦相似度柱状图绘制模块
├── web_app.py                # FastAPI + Uvicorn 后端服务入口
├── web/
│   └── index.html            # 图文双向检索前端页面
├── gallery/
│   └── records.json          # 10 条本地演示图库元数据（features.npz 本地运行生成）
├── demo_data/                # 10 张演示图片、cases.json、data.csv 与恢复脚本
├── outputs/                  # Web 端实测运行截图（文搜图与图搜文）
├── requirements.txt          # Python 依赖列表
├── README.md                 # 项目说明与复现指南
└── report/                   # Overleaf 实验报告源码（XeLaTeX）
    ├── main.tex
    ├── make_report_figs.py
    └── figs/
```

## 环境与运行步骤

使用 Python 3.9 及以上版本，在项目根目录执行：

```bash
# 1. 安装依赖
python3 -m pip install -r requirements.txt

# 2. 运行参考对齐校验、对称对比损失与 10/10 案例测试
python3 -B test.py --check

# 3. 命令行单次查询 / 连续交互测试
python3 -B test.py --text "a panda"
python3 -B test.py --image "demo_data/images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg"
python3 -B test.py --interactive

# 4. 构建本地图文特征库（生成 gallery/records.json 与 gallery/features.npz）
python3 -B build_gallery.py

# 5. 启动本地 Web 检索服务（默认监听 http://127.0.0.1:8765）
python3 -B web_app.py
```

启动后在浏览器访问 `http://127.0.0.1:8765`，即可进行文搜图、上传图片搜文并实时查看 Matplotlib 全库分数柱状图。

## 数值校验与实测结果

### 1. `python3 -B test.py --check` 输出

```text
PASS: image/text embeddings agree with teacher FP32 reference
PASS: symmetric CLIP loss = 1.2921942248535493e-05
T2I-01 PASS For Naomi Watts, Art Is Like a Tattoo. She Explains How.
T2I-02 PASS Celebrating America, Scoop by Frosty Scoop
T2I-03 PASS Was Mary Todd Lincoln Driven 'Mad' by a Vitamin Deficiency?
T2I-04 PASS Millennial Moms-to-Be Don't Hide the Bump
T2I-05 PASS Using the Airbnb Model to Protect the Environment
I2T-01 PASS The Athletic Lays Off 8 Percent of Staff
I2T-02 PASS Weekend Auto Calendar: Pebble, Pebble Everywhere
I2T-03 PASS In Chengdu, Finding Peace in Parks and Heat in Cuisine
I2T-04 PASS Met Museum Plans Michelangelo Exhibition
I2T-05 PASS Preserving the Past for Museum Visitors of the Future
Passed 10/10 curated examples; 10 candidates; this is not dataset accuracy.
```

### 2. 关键定量指标

| 检查项 | 维度 / 数值 | 备注 |
| --- | --- | --- |
| 文本 BPE Tokens | `(10, 77)` | 与教师参考逐元素完全一致 |
| 图像特征误差 | `(10, 512)`，`max_abs = 2.757e-07`，`mean_abs = 4.140e-08` | 远小于容差 `(atol=5e-5, rtol=5e-4)`，模长均为 `1.000000` |
| 文本特征误差 | `(10, 512)`，`max_abs = 1.937e-07`，`mean_abs = 3.663e-08` | 远小于容差 `(atol=5e-5, rtol=5e-4)`，模长均为 `1.000000` |
| 对称对比损失 | `1.292194e-05` | `logit_scale = 4.605170`，`exp(logit_scale) = 100.0` |
| 文搜图 `"a panda"` | Top-1: Row 08 Panda (`0.7133`) | #2 Row 05 Birds (`0.5523`)，#3 Row 07 Vintage Car (`0.5419`)，Web 耗时 `0.23s` |
| 图搜文 Photo 08 | Top-1: Row 08 Panda (`0.8119`) | #2 Row 02 Ice Cream (`0.5867`)，#3 Row 10 Van Gogh (`0.5820`)，Web 耗时 `0.24s` |

## 主要张量维度变化

- **图像分支**：`[B, 3, 224, 224]` → `patchify` `[B, 49, 3072]` → `embed(+CLS+Pos)` `[B, 50, 768]` → 12 层 `TransformerBlock(heads=12, causal=False)` `[B, 50, 768]` → 取 `CLS` `[B, 768]` → `post_norm` & `visual.proj [768, 512]` → 单位化 `[B, 512]`。
- **文本分支**：`[B, 77]` → 词向量与位置编码 `[B, 77, 512]` → 12 层 `TransformerBlock(heads=8, causal=True)` `[B, 77, 512]` → `post_norm` → 抽取首个 `EOT=49407` `[B, 512]` → `text_projection [512, 512]` → 单位化 `[B, 512]`。
- **检索与损失**：图像 `[N, 512]` 与文本 `[M, 512]` 经 `images @ texts.T` 得余弦相似度 `[N, M]`；对比损失将配对矩阵 `[B, B]` 乘以 `exp(logit_scale)` 后沿两个方向分别计算行最大值平移的交叉熵并取平均。
