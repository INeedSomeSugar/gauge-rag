# 多模态检索与重排

Knowledge RAG Lab 提供本地文搜图和图搜文。CLIP 在共享的 512 维空间做精确召回。图库有文字时，文搜图可组合原项目的 BM25。BLIP 的图文匹配头作为独立重排信号，用于比较固定重排和按需重排。

- [冻结实验协议](../../evaluation/multimodal/PROTOCOL.md)
- [实验分析与真实失败案例](EXPERIMENT.md)
- [独立测试集报告](../../evaluation/multimodal/runs/flickr8k-20261119/RESULTS.md)
- [原始排名、计时与离线复核命令](../../evaluation/multimodal/runs/flickr8k-20261119/README.md)

## 实现

```mermaid
flowchart LR
    A[查询文本] --> C[CLIP 文本塔]
    B[查询图像] --> D[CLIP 图像塔]
    C --> E[图像向量精确检索]
    D --> F[Caption 向量精确检索]
    A --> G[图库文字 BM25]
    G --> K[RRF 或归一化分数融合]
    E --> K
    E --> H[CLIP Top-10]
    F --> H
    H --> I[比较 Top-1 与 Top-2 余弦分差]
    I --> J[必要时运行 BLIP ITM]
```

| 层 | 实现与约定 |
| --- | --- |
| 配对数据 | [data.py](../../app/multimodal/data.py) 使用原始图像文件名和 `文件名#标注序号`。合并完全相同的重复图像记录，拒绝冲突 ID、重复图像内容及跨划分重合。相同文字仍保留其各自标注 ID，批量编码时复用向量。 |
| CLIP | [models.py](../../app/multimodal/models.py) 调用发布的 tokenizer 和图像预处理，图像转 RGB 后按 224 像素配置缩放、中心裁剪、归一化，文本最多 77 token。对投影向量用 float32 计算 L2 范数，使用单位向量点积作为余弦，不乘温度系数。 |
| 索引 | [index.py](../../app/multimodal/index.py) 缓存键绑定模型修订、权重、运行版本、预处理、批大小与有序内容摘要。向量通过临时文件原子发布，载入时核对形状和范数。精确检索按 ID 稳定处理平分。 |
| 融合 | [retrieval.py](../../app/multimodal/retrieval.py) 适配原有 BM25 并共享 [RRF 求和函数](../../app/rank_fusion.py)。先在各路前 50 内独立计算分数或排名，再以图片 ID 合并。标准图搜文直接检索 Caption ID。 |
| 重排 | [models.py](../../app/multimodal/models.py) 在 384 像素 BLIP 视觉特征上用文本交叉注意力，按匹配与不匹配两类 logit 的差值重排。提前计算图库视觉序列，在线图搜文复用单个查询图像的视觉序列。固定和按需重排序分支共用相同候选集。 |

Flickr8k 图像来自 Flickr。作者以研究与教育用途提供数据，图像使用需遵守相应权利和 Flickr 条款。此仓库记录来源、查询 ID、原始排名和指标，图像存在本地被 Git 忽略的工作目录。原计数与标注来自原始 Flickr8k 标注归档，图像来自固定版本的 Parquet 镜像，导入时交叉验证原始划分 IDs 和每条 Caption。 [Flickr8k 作者说明](https://hockenmaier.cs.illinois.edu/Framing_Image_Description/KCCA.html) · [原论文](https://doi.org/10.1613/jair.3994) · [数据锁](../../evaluation/multimodal/assets.json)

## 本地调用

从仓库根目录运行。复现 GPU 实验时，使用已经验证可以导入 Transformers 和推理的 ROCm PyTorch 环境。CPU 的最低成本路径可先安装 PyTorch 的 CPU wheel，再安装项目的 `multimodal` 可选依赖。

```powershell
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev,multimodal]"
$env:PYTHONUTF8='1'
python -m scripts.multimodal.fetch validation clip
python -m scripts.multimodal.prepare validation
python -m scripts.multimodal.smoke --output work/multimodal/my-cpu-smoke.json
```

下面两条命令在同一个小样本库上查询。去掉 `--limit-images` 使用整个验证分片。词面或融合查询可添加 `--method bm25`、`--method rrf`，或 `--method minmax --bm25-weight 0.25`。默认设备是 CPU。

```powershell
python -m scripts.multimodal.search --text "a dog jumps into water" --limit-images 16 --top-k 5
$sampleImage = (Get-ChildItem work/multimodal/flickr8k/validation/images -Filter '*.jpg' | Select-Object -First 1).FullName
python -m scripts.multimodal.search --image "$sampleImage" --limit-images 16 --top-k 5
```

## 正式复现

原实验使用 Windows 11、AMD Ryzen 7 9700X、RX 9070 XT 和 Python 3.12.14。PyTorch 版本为 `2.13.0+rocm10.0.0`，HIP 版本字段为 `7.15.26333`。GPU 调用使用 PyTorch 的设备名 `cuda`，可通过报告的 `hip` 和 `accelerator` 字段核对设备。CPU 与 GPU 的真实模型冒烟记录见[运行目录](../../evaluation/multimodal/runs/flickr8k-20261119/verification/)。

```powershell
$python = (Get-Command python).Source
$env:PYTHONUTF8='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:TOKENIZERS_PARALLELISM='false'
$env:HF_HUB_OFFLINE='1'
$runRoot = 'work/multimodal/replay-flickr8k'
$cacheRoot = (New-Item -ItemType Directory -Path 'work/multimodal' -Force).FullName
$env:MIOPEN_USER_DB_PATH = Join-Path $cacheRoot 'miopen-db'
$env:MIOPEN_CUSTOM_CACHE_DIR = Join-Path $cacheRoot 'miopen-cache'
New-Item -ItemType Directory -Path $env:MIOPEN_USER_DB_PATH,$env:MIOPEN_CUSTOM_CACHE_DIR -Force | Out-Null

& $python -m scripts.multimodal.fetch validation clip blip
& $python -m scripts.multimodal.prepare validation
& $python -m scripts.multimodal.smoke --device gpu --precision float16 --with-blip --output "$cacheRoot/my-gpu-smoke.json"
& $python -m scripts.multimodal.evaluate --split validation --output-dir "$runRoot/validation"

& $python -m scripts.multimodal.fetch test
& $python -m scripts.multimodal.prepare test
& $python -m scripts.multimodal.evaluate --split test --selection "$runRoot/validation/selection.json" --output-dir "$runRoot/test"
& $python -m scripts.multimodal.benchmark --selection "$runRoot/validation/selection.json" --output-dir "$runRoot/timing"
& $python -m scripts.multimodal.report "$runRoot"
```

把 `$python` 指向实际环境即可。质量和计时输出路径要求为新目录。CPU 若要跑全量对照，可复制一份协议，把 `runtime.device` 与 `runtime.precision` 改为 `cpu`、`float32`，验证、测试和计时都用同一份 `--protocol` 重新生成选择。固定 GPU 计时与该 CPU 运行属于不同环境。已发布结果的选参文件绑定当时源码的字节，重新生成选择可适配不同工作树的换行与运行库。

- [OpenAI CLIP 代码](https://github.com/openai/CLIP) · [CLIP 论文](https://proceedings.mlr.press/v139/radford21a.html) · [所用 CLIP checkpoint](https://huggingface.co/openai/clip-vit-base-patch32)
- [BLIP 论文](https://arxiv.org/abs/2201.12086) · [所用 BLIP ITM checkpoint](https://huggingface.co/Salesforce/blip-itm-base-coco)
