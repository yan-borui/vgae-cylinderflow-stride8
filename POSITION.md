# CylinderFlow 双端位置编码 VGAE

`plain` 和 `rope` 分别从 seed 0 初始化并训练。两组共用论文的 UVP 主干，编码器宽度 512、三级深度 [4,4,2]、每个粗节点 4 维 latent。原 VGAE 的参考权重为 Validation24 UVP 总损失选中的 epoch 1180，其 Validation100 面积加权速度相对 RMSE 为 **2.66251%**。原模型用单卡 batch 16，本次两组用相同的四卡配方。比较 `rope` 与 `plain` 可单独检验坐标旋转的作用。

## 启动与恢复

在集群分配的单节点四张 NVIDIA GPU 上使用现有 Linux CUDA、PyTorch、PyG 环境。首次检出分支后在仓库根目录操作。

```bash
git clone --branch feature/cylinderflow-vgae-rope-4gpu https://github.com/yan-borui/vgae-cylinderflow-stride8.git
cd vgae-cylinderflow-stride8
bash scripts/train_position.sh plain
bash scripts/train_position.sh rope
```

两条命令可在同一台机器依次执行。入口保留调度器给出的 `CUDA_VISIBLE_DEVICES`，未指定时使用 0,1,2,3。默认数据目录为 `data/stride8`，结果根目录为 `runs/cylinderflow_position`。如使用共享盘，启动前设置 `DATA_DIR` 和 `POSITION_ROOT`。两组共用数据和网格缓存，各自的正式结果在 `$POSITION_ROOT/runs/plain`、`$POSITION_ROOT/runs/rope`。另做一次独立实验时指定新的结果根目录。

训练命令会自动准备数据、标定波长并记录四卡环境。也可以提前在数据节点准备。中断后用同一结果根目录恢复训练，恢复点包含优化器、学习率调度器、各卡随机状态和模型选择记录。

```bash
python -m vgae_cf prepare-position --data "${DATA_DIR:-data/stride8}"
bash scripts/train_position.sh rope --resume
```

在正式四卡环境需要缩量验收时运行 `bash scripts/train_position.sh rope --acceptance`。它复用正式入口和模型，首轮保存，恢复后完成第二轮、缩量验证及导出，输出在独立的 `acceptance/rope` 目录。若第一次启动在写入首个恢复点前退出，排除错误后同一组可用 `--retry-initial` 再启动。

## 数据、位置与优化

- Train 为 1,000 条轨迹，Validation 为 100 条。每个 epoch 从每条 Train 轨迹的存储帧 0–74 抽一帧。两组的轨迹顺序、抽帧和种子相同。速度、压力归一化来自 Train。入口和壁面的速度回填该轨迹第 0 帧，所有节点的压力由模型预测。
- 编码器在第三级消息传递与高斯后验头之间加入注意力。解码器在第三级消息传递与第一次上采样之间加入注意力。每端各有一个独立的 8 头残差注意力块，每头 64 维。候选节点是同一网格的一跳邻居和该节点自身，按接收节点和注意力头做 softmax。
- `rope` 按 `graph.pos_3` 的连续物理坐标旋转 Q 和 K，V 保留原值。每轴有 16 对通道。波长下限取全部 Train 第三级无向边长度中位数的 4 倍，上限取 Train 各网格流道长度的中位数，中间按对数等距取值。`position_scales.json` 记录统计量和波长，检查点和导出文件携带这组数值。`plain` 使用相同的邻域与投影结构，跳过旋转。每组的两层注意力共新增 2,103,296 个可训练参数。
- FP32、SyncBatchNorm，每卡 batch 4，累积 1 次，全局 batch 16。每个完整 epoch 共 63 次优化更新，最后一批 8 张图。Adam 学习率从 0.0001 开始，梯度裁剪为 1。归一化 UVP 平方误差按四卡的细网格节点与通道总数取均值，KL 按四卡的粗网格 latent 元素总数取均值，权重为 0.000001。ReduceLROnPlateau 使用每个 epoch 的平均训练总损失。

## 重建评测与导出

模型按固定 Validation24 上的归一化 UVP MSE 与 $10^{-6}$ 倍 KL 之和选优。正式训练结束时自动载入所选权重，在完整 Validation100 的存储帧 1–64 逐帧做后验均值重建。每条轨迹先用物理面积计算速度相对 RMSE，再对轨迹等权平均。`result.json` 的 `validation100.metrics.area_uv_relative_rmse` 是比例值，乘 100 即为百分比。完整结果还含压力去常数偏移后的 RMSE、涡量 RMSE 和逐轨迹结果。

以下命令分别用所选权重重新评测和导出。

```bash
bash scripts/train_position.sh rope --evaluate runs/rope_validation100
bash scripts/train_position.sh rope --export
```

`--evaluate` 接收一个新的输出目录。将上例中的 `rope` 换为 `plain` 可操作对照组。每组训练目录包含 `best.json`、`latest.pt`、`codec.pt` 和 `dit_autoencoder.pt`。同一组的两个导出共享所选权重和表示 ID，重复导出保留该 ID。独立读取物理场使用本分支的 `vgae_cf.model.UVPCodec`。后续 DiT 加载器须使用本分支支持粗图注意力的 VGAE 定义，并为每组权重生成独立的 latent 缓存。
