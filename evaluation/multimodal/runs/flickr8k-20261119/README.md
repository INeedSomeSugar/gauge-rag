# Flickr8k 双向检索运行记录

2026-11-19 的实验在标准验证集上选择门控阈值，再在独立测试集上比较 CLIP、按需 BLIP、全量 BLIP 和同预算随机门控。文搜图以一条描述为一次查询，判断首位图片是否命中。图搜文以一张图为一次查询，首位描述命中该图的任一条标注即计为正确。[完整结果与配对区间](RESULTS.md)

## 离线复核

在仓库根目录执行以下命令。复核读取已保存的查询排名和计时记录，可在 CPU 上完成。首次准备 Python 环境时安装项目的开发依赖即可。

```shell
python -m pip install -e ".[dev]"
python -m scripts.multimodal.report evaluation/multimodal/runs/flickr8k-20261119 --check
```

`--check` 校验排名文件、验证集选择与计时文件的 SHA-256，重算每种方法的检索指标、重排查询数和配对区间，然后逐项核对已发布的分析与报告。输出 `Verified` 表示核对通过。需要从图像和模型权重重新运行推理时，见[完整复现命令](../../../../docs/multimodal/README.md)。

## 原始记录

| 要核对的内容 | 文件 |
| --- | --- |
| 验证集和测试集的定义、候选池、门控与随机对照 | [实验协议](../../PROTOCOL.md) · [协议参数](../../protocol.json) · [模型与数据版本](../../assets.json) |
| 验证集阈值、质量指标与逐查询排名 | [冻结选择](validation/selection.json) · [验证汇总](validation/quality.json) · [验证排名](validation/rankings.jsonl.gz) |
| 测试集各方法的 Top-1 命中和 BLIP 调用数 | [测试汇总](test/quality.json) · [测试排名](test/rankings.jsonl.gz) |
| 测试集配对区间、改善与退化的查询 ID | [逐项分析](analysis.json) |
| 960 条在线测量记录及同查询的延迟对照 | [计时汇总](timing/online.json) · [逐查询计时](timing/online.jsonl) |
| 台式机运行时的数据划分与设备核验 | [划分检查](verification/checks.json) · [CPU 冒烟](verification/cpu-smoke.json) · [GPU 冒烟](verification/gpu-smoke.json) |

两份压缩排名都使用 JSON Lines 格式。标准双向检索的记录包含查询 ID、正确匹配 ID、各方法的前十候选、CLIP 分差、BLIP 得分与各方法的调用标记。验证与测试的图像 ID 以及原图内容摘要均无交集。
