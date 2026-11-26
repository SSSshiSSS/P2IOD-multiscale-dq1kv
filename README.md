# P²IOD + Multi-scale MLP + DQ-1KV

历史方法的迁移版本，基于 P²IOD 的 MS COCO 预训练 Deformable DETR 实现。
多尺度 MLP 原内部编号为 M5，正式名称不再使用该编号。

完整模型、训练、融合与评估代码均在本仓库，不是只有启动脚本。
源码来自增加 global48_region48 之前的 before 快照，保持逐文件一致。
保留历史 global Top-96；未加入 48+48。冻结 DQ 空间响应并非目标概率，响应选点的有效性仍在诊断中。
快照中还保留历史其他可选分支；本仓库四个启动脚本只启用以下配置。

## 四组实验

| 脚本 scripts/voc15_5/ | 方法 | 历史配置说明 |
| --- | --- | --- |
| baseline.sh | P²IOD | 不开启多尺度 MLP 或 DQ |
| multiscale_mlp.sh | 多尺度 MLP | alpha=0.2，scale_prompt_no_hist，常量尺度输入 |
| dq_1kv.sh | DQ-1KV | 冻结 DQ，原 Top-96，额外独立 1K/1V |
| multiscale_mlp_dq_1kv.sh | 组合 | alpha=0.2，使用 DQ 尺度证据，不设置 no_hist |

独立多尺度 MLP 与组合方案的尺度输入不同，这是历史配置差异，不应宣称只相差一个完全独立的开关。
公共配置：seed=42，单 GPU，batch=2，梯度累积16，有效 batch=32，每阶段100epoch，lr_drop=80，lr=1e-4，lr_old=1e-5，融合比例0.5/0.5。
新机器两张 GPU 可各跑一个独立实验。暂不在迁移验收中改为两卡 DDP。

## 环境与外部文件

历史环境：Python 3.9.25、torch 1.13.1+cu116、torchvision 0.14.1+cu116。
完整历史 pip freeze 在 provenance/environment-original.txt，仅作记录，不建议盲目整体安装。
建议在隔离环境先安装上述 PyTorch 组合，再安装 requirements.txt；在新 A800 上仍需实际验收，不保证跨机器逐位一致。

```bash
python -m pip install torch==1.13.1+cu116 torchvision==0.14.1+cu116 --extra-index-url https://download.pytorch.org/whl/cu116
python -m pip install -r requirements.txt
cp configs/paths.example.sh configs/paths.local.sh
```

编辑 paths.local.sh，指定 VOC07 train/val 图像目录、COCO 检测器目录及 DQ 权重。
检测器目录应完整保留 config、预处理配置、模型权重等文件，不能只带一个 pth。
代码原样保留对仓库根目录 resnet50.a1_in1k/pytorch_model.bin 的相对路径依赖：

```bash
ln -s /实际路径/resnet50.a1_in1k ./resnet50.a1_in1k
```

DQ 权重：DQ-DETR 官方的 dqdetr_best305.pth（AI-TOD-V2）。权重、数据、训练结果均不上传 Git。
迁移时优先传输旧机器已验证的权重并核对 SHA256，而不是任意替换同名模型。
原环境自定义 deformable attention CUDA 扩展加载曾有警告并使用回退路径；新机器需检查实际后端，不宣称已完成 CUDA 扩展验证。

## 运行

先检查命令，不启动训练：

```bash
bash scripts/voc15_5/baseline.sh --dry-run
bash scripts/voc15_5/multiscale_mlp.sh --dry-run
bash scripts/voc15_5/dq_1kv.sh --dry-run
bash scripts/voc15_5/multiscale_mlp_dq_1kv.sh --dry-run
```

验收后去掉 --dry-run 启动。每次自动创建包含方法、seed、时间戳的新输出目录。
paths.local.sh 中 CUDA_VISIBLE_DEVICES 指定显卡。并行时请确保每个进程的配置指向不同 GPU。

## 数据与评估协议

随包的 split_dataset/voc_15_5/*.json 是历史划分，仅含标注，不含图片。
训练Task1=4502图，Task2=1152图，重叠643图；只提供当前任务类别真实标注。
历史测试旧类4423图，新类1125图，全部类别4952图。
P²IOD论文要求旧类/新类也在整个测试集上评估，历史脚本的任务子集口径与该描述不同。
不要混报两种口径。datasets/split_incremental_task.py 的 --full_test_set 可另行生成完整测试图片版本；保留历史文件，使用 TASK_ANN_DIR 指向新目录，并验证评估器保留空GT图片。
完成两阶段时 All-seen 已覆盖4952图。AP@[.50:.95]不能直接与论文AP50比较。
历史组合 All-seen AP=61.99 是过去单次运行结果，不是本迁移仓库在新机器已经复现的结果。
本次仅准备 VOC15+5；10+10、19+1 应分别核对历史运行配置后补充，不能仅改目录名。

## 迁移验收

1. 加载历史组合融合checkpoint并评估，对照历史口径。
2. 检查baseline和三个方法的参数开关、冻结情况与短程前向/反向。
3. 验收通过后才启动完整训练；复现实验从初始预训练权重开始，不从历史训练好的Prompt开始。

## 来源

- P²IOD: https://github.com/EMLS-ICTCAS/P2IOD
- DQ-DETR: https://github.com/hoiliu-0801/DQ-DETR
- 源码来源及SHA256：provenance/source.json

保留各源码原有版权头。本导出不为上游代码额外授予许可证；根目录未找到可直接沿用的统一许可证，不擅自添加 MIT。建议先用私有仓库管理，公开前核对上游及第三方授权。
