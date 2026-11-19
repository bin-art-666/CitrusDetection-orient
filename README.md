# 基于 YOLO26 的树上与地面柑橘检测

首次使用可阅读 [CitrusDetection 使用说明书](docs/使用说明书.md)，从样例图片检测开始。

神经网络课程实验代码，使用 CitDet 的两个检测类别：`0 fruit_on_tree`、`1 fruit_on_ground`。同一图片可同时出现两类果实。本项目提供原始数据导入、COCO 转 YOLO、树分组验证集、3×3 切片、三种模型基线、AFSS 采样适配、独立评估、检测计数及报告图表导出。

截至 2026-11-19，数据与切片已准备，官方 YOLO26n/s/m 预训练权重已下载；自动测试已通过。`runs/` 目录下的历史训练、评估与报告结果由早前的 YOLOv8 版本产生，仅供流程参考，**不能与本实现的 YOLO26 结果混入同一张对比表**。YOLO26 的正式训练、其他尺寸与消融实验尚未运行。小规模调试结果不能作为论文复现精度。

## 环境与快速检查

```powershell
conda activate citrus-yolo
cd E:\CitrusDetection
python main.py --help
python main.py check --data config/citrus.yaml --output runs/preflight_full.json
python main.py check --data config/citrus_tiled.yaml --output runs/preflight_tiled.json
python main.py train --experiment yolo26n_baseline --dry-run
python main.py plan --base-scale n
python -m unittest discover -s tests -v
python scripts/smoke_check.py
```

以上命令均不启动训练。`smoke_check.py` 在临时合成图片上构建实际训练器、初始化优化器、加载批次、执行随机网络的 EMA 前向评分，并检查没有梯度或权重变化；临时网络不会作为训练结果保存。

当前实测环境：Python 3.11.18、torch 2.15.0+cu132、torchvision 0.29.2+cu132、Ultralytics 8.4.213，CUDA 可用（NVIDIA GeForce RTX 4070 Ti SUPER，16 GB）。新环境先按设备安装相容的 PyTorch/torchvision，再执行 `python -m pip install -r requirements.txt`。YOLO26 由 Ultralytics 8.4.213 原生提供，AFSS 私有接口适配同样固定为 Ultralytics 8.4.213；更换版本需要重新运行检查。

## 项目目录

```text
main.py                       统一 CLI
citrus/common.py              路径、标签校验、JSON/CSV、哈希
citrus/data.py                安全导入、COCO 转换、分组、切片、统计图
citrus/afss.py                独立 AFSS 调度与状态序列化
citrus/trainer.py             连续训练中的 AFSS 适配器
citrus/experiment.py          六组实验配置、dry-run、基线选择、结果汇总
citrus/inference.py           原图/重叠切片推理、NMS、计数与可视化
citrus/metrics.py             一对一匹配、AP/P/R/F1、PR/F1/混淆矩阵
citrus/evaluate.py            验证阈值校准、独立测试、原图结果导出
config/                       数据、训练、采样、实验注册表
scripts/                      各阶段独立入口及无训练 smoke check
tests/                        合成数据与数值回归检查
datasets/raw/UTA_CSE_Dataset/  从 E 盘复制的原始数据
datasets/citdet/              全图 YOLO 数据、manifest、官方统计
datasets/citdet_tiled/        3×3 YOLO 切片、原图映射
models/pretrained/            官方 YOLO26n/s/m 权重
runs/data_stats/              实际数据统计、真实框预览
```

相对路径均以项目根目录解析，脚本可从其他工作目录调用。生成的 `dataset.yaml` 含当前绝对路径；移动整个项目后，应更新两个数据目录中该文件的 `path` 字段。图片在同一磁盘时使用硬链接避免额外副本，**不要原地修改生成图片**，以免同时改变原始图片；代码会用哈希检查修改。

## 本机小规模真实训练验证

针对 Core Ultra 7 155H、约 32 GB 内存、CPU 版 PyTorch，提供以下入口。**该命令会真的训练**，输出自动放入新的时间戳目录：

```powershell
python scripts/verify_local.py
```

默认 YOLO26n、imgsz=320、batch/nbs=2、workers=0、4 个 CPU 计算线程；从原划分固定抽取训练 16 张、验证 4 张、测试 4 张，保持集合隔离。全图基线跑 2 轮，3×3 切片+AFSS 跑 3 轮；为在短运行中触发评分，AFSS 预热和评分间隔均调整为 1，LR warmup=0。这些覆盖只作用于此验证运行。

验证包含：数据子集审计、统计和切片、真实反向传播、best/last 保存、AFSS 逐轮状态、重新加载权重、验证集阈值校准、原图独立测试、原图/重叠切片预测计数、曲线与结果表导出。结果在 `runs/local_verify/<运行目录>/`，其中 `summary.json` 记录状态、参数、耗时和观察到的进程内存占用，`comparison.csv` 汇总调试结果。少量数据、低分辨率和少轮次下精度低属于预期，不能据此评价正式模型或 AFSS 是否优于基线。

可用 `--threads 4 --imgsz 320 --train-images 16 --val-images 4 --test-images 4` 调整规模；`--output` 必须指定一个尚不存在的目录，避免覆盖已有结果。

本次本机实测目录为 `runs/local_verify/cpu_320_batch2/`（由 YOLOv8 版本产生，仅供流程参考），完整流程通过，总耗时约 102 秒（基线训练含收尾约 9 秒，切片+AFSS 约 69 秒）。训练回调采样观察到的进程 RSS 峰值约 0.76 GiB；它不是整个系统或所有瞬时阶段的精确峰值。AFSS 三轮实际使用 144、133、104 张切片，验证了动态采样确实生效。该目录包含真实调试权重和指标，正式实验目录未启动。

## 数据阶段

本次数据已从 `E:\神经网络文件夹\UTA_CSE_Dataset` 完整复制到项目。以下是从新副本重建的命令；已有输出时程序会拒绝覆盖，需使用新的 `--output` 目录。

```powershell
python main.py import-data --source "E:\神经网络文件夹\UTA_CSE_Dataset"
python main.py prepare --raw datasets/raw/UTA_CSE_Dataset --seed 42 --val-fraction 0.2
python main.py stats --data config/citrus.yaml --output runs/data_stats/full
python main.py tile --data config/citrus.yaml --grid 3
python main.py stats --data config/citrus_tiled.yaml --output runs/data_stats/tiled
```

`import-data` 也接受官方外层 ZIP 或含 train/test ZIP 的目录，会检查解压路径。转换按类别名称映射；官方 JSON 中未使用的父类别不进入检测任务。COCO 框越界时裁剪并记录，非法/未知类别则报错。当前原数据有 11 个训练框发生边界裁剪，框数量未改变。

验证集按文件名中树 ID 分组。FTP 文件去掉 `_Fruit-...`，Bingo 文件去掉 `_TreeFront/Back...`；未知命名报错，可通过 `--groups filename_to_tree_id.json` 提供完整映射。先分组再切片，避免同一原图的切片进入不同集合。

| 集合 | 原图数 | 原图框数 | 切片数 | 切片框数 |
| --- | ---: | ---: | ---: | ---: |
| 实际训练 | 367 | 25,279 | 3,303 | 27,519 |
| 验证 | 93 | 7,292 | 837 | 7,973 |
| 官方测试 | 119 | 10,082 | 1,071 | 10,991 |
| 合计 | 579 | 42,653 | 5,211 | 46,483 |

报告表 1 的官方 Train 为训练+验证：460 张、32,571 框；详见 `datasets/citdet/official_statistics.csv`。切片框增加是跨边界框保留片段所致，不代表新增独立果实。小于 1e-5 像素的边界浮点碎片视为数值零而忽略。统计结果来自当前下载版本，可能不同于论文摘要或其他版本表格。

官方训练/测试本身共享 **61 个树 ID**，已保存在 manifest 中，并保留原划分；因此不能宣称测试集完全由未见过的树构成。新增训练/验证之间没有树 ID、原图或相同图片字节泄漏。

## 训练入口与六组对比

本机正式 YOLO26n 全流程使用独立 CPU 配置：

```powershell
# 真实训练，完成后自动校准验证阈值、测试和导出
python scripts/run_cpu_baseline.py
# 中断后恢复，或训练完成后继续尚未完成的导出
python scripts/run_cpu_baseline.py --resume
# 仅查看正式 CPU 参数，不训练
python main.py train --experiment yolo26n_baseline --profile config/train_cpu.yaml --dry-run
```

`config/train_cpu.yaml` 覆盖为输入 320、batch/nbs=2、4 CPU 线程、最多 50 轮、patience=10、每 5 轮保留检查点，使用全部 367/93/119 张原图划分。训练结果位于 `runs/train/yolo26n_baseline/`，逐轮进度为该目录的 `progress.json`，正式汇总位于 `runs/report/yolo26n_cpu_full/`。本机小规模调试结果仍独立保存在 local_verify 目录中。该 CPU 配置可同样用于后续尺寸/消融对比，需保持比较条件一致。该配置为 CPU 环境设计；本机 CUDA 可用时可改用 GPU（如 `--device 0`）获得更快训练。

本次正式运行中用户要求改为第 20 轮停止，已通过 `runs/train/v8n_baseline/control.json` 执行（该记录由早前 YOLOv8 版本产生，作为流程与停止协议参考保留），并保留原 50 轮学习率计划；从第 16 轮检查点恢复后正常完成第 20 轮。训练 CSV 恰有 20 行，验证指标最佳轮数为第 18 轮。119 张官方测试图的宏平均 P/R/F1 为 0.6519/0.3782/0.4787，mAP50=0.3909、mAP50-95=0.1378；展示阈值 0.17 来自验证集。训练记录累计约 1265 秒，采样观察进程 RSS 峰值约 0.67 GiB。完整报告包为 `runs/report/v8n_cpu_full_results.zip`，所有测试预测图片在 `runs/predict/v8n_baseline_test/`。**这些指标来自 YOLOv8 版本，不能代表 YOLO26 的结果**，YOLO26 需重新训练后再填表。后续对比应明确这次实际轮数和中途停止协议。

所有参数集中在 `config/train.yaml`：50 轮、640 输入、batch/nbs=4、AdamW、lr0=0.001、seed=42。初始权重全部来自相应尺寸的 COCO 预训练模型（YOLO26n/s/m）。为保证采样方法不通过增强间接访问未选图片，所有组统一关闭 Mosaic/MixUp/CutMix/CopyPaste，保留单图颜色和几何增强。这是课程适配配置，不是逐参数复现原论文。

**下面这些不带 `--dry-run` 的 train 命令会真正启动训练。**

```powershell
# 1. 三种尺寸基线
python main.py train --experiment yolo26n_baseline
python main.py train --experiment yolo26s_baseline
python main.py train --experiment yolo26m_baseline

# 2. 分别完成验证集评估后选择最佳基线尺寸（下节给出评估命令）
python main.py select-best --root runs/eval/val

# 3. 数据、训练策略及组合消融；自动读取 runs/selection.json 的尺寸
python main.py train --experiment best_tiled
python main.py train --experiment best_afss
python main.py train --experiment best_tiled_afss
```

改进实验也可显式 `--base-scale n`，但最终报告应根据验证结果解释选择。所有组从相同来源的初始预训练权重开始，不从已经微调的基线 best.pt 开始。模型名与输出目录例如 `yolo26n_baseline`、`yolo26n_tiled`、`yolo26n_afss`、`yolo26n_tiled_afss`。

每组保存 `experiment.json`（配置、环境、初始权重与数据哈希）、原生 `args.yaml`、`results.csv`、训练曲线、`weights/best.pt`、`last.pt` 和总耗时。AFSS 另保存逐轮选样、评分开销和恢复状态，见 [AFSS 适配说明](docs/AFSS.md)。采样不会重建优化器、调度器或 EMA。

仅在配置和数据未改变时恢复中断运行：

```powershell
python main.py train --experiment yolo26n_baseline --resume runs/train/yolo26n_baseline/weights/last.pt
python main.py train --experiment best_afss --base-scale n --resume runs/train/yolo26n_afss/weights/last.pt
```

已完成训练并被 Ultralytics 去掉优化器状态的权重不可用于恢复。AFSS 恢复还要求对应 `afss/state_epoch_NNNN.json` 存在。当前适配只支持单设备、workers=0，不支持 DDP、自动 batch、compile 或按时间重排轮数；遇到 OOM 会明确失败，需统一修改各组 batch/nbs 后重新开始。

## 验证与独立测试

训练后先使用验证集校准每个模型的展示/计数阈值，AP 始终收集 conf≥0.001 的候选：

```powershell
python main.py evaluate --weights runs/train/yolo26n_baseline/weights/best.pt --split val --calibrate --output runs/eval/val/yolo26n_baseline_val
python main.py evaluate --weights runs/train/yolo26s_baseline/weights/best.pt --split val --calibrate --output runs/eval/val/yolo26s_baseline_val
python main.py evaluate --weights runs/train/yolo26m_baseline/weights/best.pt --split val --calibrate --output runs/eval/val/yolo26m_baseline_val
python main.py select-best --root runs/eval/val

# 独立测试必须加载同一权重、数据、输入尺寸与推理设置的验证阈值
python main.py evaluate --weights runs/train/yolo26n_baseline/weights/best.pt --split test --threshold-file runs/eval/val/yolo26n_baseline_val/threshold.json --output runs/eval/test/yolo26n_baseline_test
```

改进组使用对应 best.pt 重复同样步骤。比较切片训练模型在原图应用中的效果时，**仍使用 `config/citrus.yaml` 的原图真实框**，添加 `--mode sliding --grid 3 --overlap 0.2`，验证和测试两次的推理设置必须一致：

```powershell
python main.py evaluate --weights runs/train/yolo26n_tiled/weights/best.pt --data config/citrus.yaml --split val --mode sliding --calibrate --output runs/eval/val/yolo26n_tiled_val
python main.py evaluate --weights runs/train/yolo26n_tiled/weights/best.pt --data config/citrus.yaml --split test --mode sliding --threshold-file runs/eval/val/yolo26n_tiled_val/threshold.json --output runs/eval/test/yolo26n_tiled_test
```

这里“yolo26n”仅为示例，实际替换成验证集选择的尺寸。`sliding` 采用 3×3 重叠推理、坐标回映、类别内 NMS，与训练用的不重叠切片不同；重叠降低切边问题，但不保证所有片段都可重建。直接在 `config/citrus_tiled.yaml` 上评估则属于**片段标注基准**，单独输出，不与原图基准混为一张对比表。

每次评估生成 `metrics.csv/json`、预测及真实框 JSON、PR/F1 曲线、混淆矩阵、原图与预测并排图片。测试集不校准或导出“最优测试阈值”。自定义评估采用同类别、置信度排序、一对一 IoU 匹配；AP 为 IoU=0.50:0.05:0.95 的 101 点插值，未实现 COCO 面积分组，**不等同于 Ultralytics 默认插值及汇总的所有细节**。论文数字与本实现的绝对值对比需说明此协议差异。

P/R/F1 在验证集锁定的同一阈值及 IoU=0.5 上计算；All 为测试中实际有真实目标类别的宏平均（F1 是类别 F1 的均值）。混淆矩阵先按位置匹配，便于展示树/地类别混淆，因此不能直接从矩阵对角线推回类别感知 AP。评估报告写明最大 1000 个检测及端到端平均推理耗时。

```powershell
# 只汇总同一 split、原图/片段单位和真实框集合的真实报告
python main.py collect --root runs/eval/test --output runs/report/table2_and_table3.csv
```

混用验证/测试或全图/片段报告会被拒绝；没有训练评估结果时不会生成占位精度。

## 图片预测与计数

```powershell
python main.py predict --weights runs/train/yolo26n_baseline/weights/best.pt --source datasets/citdet/images/test --output runs/predict/baseline --conf 0.25
python main.py predict --weights runs/train/yolo26n_tiled/weights/best.pt --source datasets/citdet/images/test --output runs/predict/tiled --mode sliding --conf 0.25
```

输出标注图片、`counts.csv`、预测框 JSON。正式展示时把 `--conf` 设置为对应验证阈值。只接受两类 CitDet 模型，避免将 COCO 的“orange”误当成树/地分类。这里统计的是图片内可见果实，不代表整棵树真实产量，也不解决视频跨帧重复计数。

## 参考资料

- James et al. CitDet: A Benchmark Dataset for Citrus Fruit Detection. IEEE RA-L, 2024, 9(12):10788–10795. [项目](https://robotic-vision-lab.github.io/citdet/) · [官方代码和数据入口](https://github.com/robotic-vision-lab/CitDet-A-Benchmark-Dataset-For-Citrus-Fruit-Detection)
- Xie et al. Does YOLO Really Need to See Every Training Image in Every Epoch? CVPR 2026. 使用用户提供 PDF 的方法部分，具体实现差异见 AFSS 说明。
- [Ultralytics YOLO26 文档](https://docs.ultralytics.com/models/yolo26/) · [自定义训练器](https://docs.ultralytics.com/usage/engine/) · [训练](https://docs.ultralytics.com/modes/train/) · [验证](https://docs.ultralytics.com/modes/val/)

原始作业规划见 [实验实施方案](docs/实验实施方案.md)，实际运行命令与当前实现以本 README 为准。
