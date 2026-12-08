# Airfoil 统一 VGAE

在已分配四卡的单机 Linux 环境运行。要求 Bash、nvidia-smi、NCCL、Python ≥3.10、CUDA 版 PyTorch ≥2.4、匹配的 torchvision 与 PyG ≥2.6、NumPy ≥1.26、h5py ≥3.16、matplotlib、tqdm 和项目依赖。沿用已有环境，无自动安装。首次下载需可访问数据源。共享文件系统须支持原子重命名和硬链接。

Train1000，训练帧 0–64，步长 0.0016 s。全节点预测 UVP。默认 remesh，改用 fixed 时同时更换数据和结果目录。选模损失在模型网格计算，变网格验证与测试的物理指标在原网格计算，roundtrip_ 前缀单列真值往返误差。 全部使用 Train 归一化。每 10 轮四卡各评 25 条 Validation，评分帧 1–64，按帧、轨迹等权。全局批量 4×4×1，每轮 63 步。第 30 轮起 raw 参与选择，第 40 轮起加入 EMA，并以 EMA 的 Validation100 UVP 总损失调度。Train24 仅用于监控。

## 从头训练

```bash
git clone --single-branch -b feature/airfoil-unified-vgae-4gpu https://github.com/yan-borui/vgae-cylinderflow-stride8.git vgae-airfoil
cd vgae-airfoil
export PYTHON=${PYTHON:-python} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}
export AIRFOIL_MESH=remesh
export DATA_DIR="$HOME/data/airfoil-remesh"
export RESULT_ROOT="$HOME/runs/airfoil-unified"
bash scripts/unified_vgae_4gpu.sh data && bash scripts/unified_vgae_4gpu.sh train
```

DATA_DIR 可指向已有同协议数据，准备过程加锁。RESULT_ROOT 必须为全新绝对路径。保留以上环境变量和同一源码、设备顺序与依赖。停训后自动生成 best.pt、endpoint.json、validation_curve.csv、alternate.json 及 export 下的 codec.pt、dit_autoencoder.pt、codec_metadata.json 和 native_acceptance.json。

## 中断后从最近完整轮恢复

```bash
bash scripts/unified_vgae_4gpu.sh resume
```

## 已停训时单独导出

```bash
bash scripts/unified_vgae_4gpu.sh export
```

## 固定权重评测

```bash
bash scripts/unified_vgae_4gpu.sh test
```

在完整官方 Test100 上用后验均值重建帧 1–64。结果见 `$RESULT_ROOT/test100/summary.json`、逐轨迹 JSON 和 NPZ。重复评测请设置新的 EVAL_DIR。物理误差、KL 见 metrics，时间幅度和帧互换见 frame_comparison。
