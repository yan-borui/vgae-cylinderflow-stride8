**[统一 VGAE 四卡训练、续训、导出和 Test100](UNIFIED_VGAE.md)**。本分支请使用该入口。下文为基线历史说明。

**Test 评测：**[官方下载、1+64 转换与完整 Test100 入口](TEST.md)。

[三组实验的四卡启动、恢复与配对评测](https://github.com/yan-borui/graph-dit-cylinderflow-stride8/blob/feature/airfoil-remesh/MESH_EXPERIMENTS.md) · 本仓库的 Airfoil 入口为 `bash scripts/airfoil_mesh.sh remesh train`。

# GLaDiT VGAE · Airfoil UVP

**NAS 运行：**[启动入口与共享目录设置](NAS.md)。

`feature/airfoil-uvp-4gpu`提供默认四卡的Airfoil训练与恢复入口。
完整数据契约、环境、固定配方和命令见[Airfoil操作说明](AIRFOIL.md)。

GLaDiT使用已锁定的5090模型配方；本分支只训练一个seed0配置。

设置原始数据目录和四卡训练结果目录后，一条命令自动完成缺文件下载、
全量stride8转换、Train归一化、模型缓存准备及训练：

```bash
export RAW_DATA_DIR=/data/datasets/meshgraphnets/airfoil
export RESULT_ROOT=/shared/runs/airfoil_vgae_seed0
export CUDA_VISIBLE_DEVICES=0,1,2,3  # 使用Slurm时保留调度器分配的值
bash scripts/airfoil_4gpu.sh train
```

已有数据/缓存自动复用，`resume`恢复训练。只处理全量数据时运行
`bash scripts/airfoil_4gpu.sh data`，无需GPU。

此分支已做静态检查，目标四卡运行验收尚未执行。Test 入口见 [TEST.md](TEST.md)。
原上游源码、许可证和历史CylinderFlow记录保留。
