# 线段评估

在仓库根目录激活 `deeplsd` 环境后执行。运行前检查各入口顶部的数据路径和方法列表。Mesh 使用 `PRED_LINE_NAMES`，屋脊和大型建筑使用 `METHODS`，大型建筑主对比使用 `MAIN_METHODS`。

## Mesh

| 数据集 | geo_aligned 下的参考网格 | 有效区域 | 输出 |
|---|---|---|---|
| Dublin | `lidar_mesh_1101_level11_filtered.obj` | 两端点均在 XY 包围盒内缩 50 m 的范围内 | `evaluate/results/dublin/` |
| Nanjing | `fused_geo.obj` | 整条 XY 投影位于网格凸包内缩 20 m 的范围内 | `evaluate/results/nanjing/` |

```bash
python evaluate/evaluate_dublin.py
python evaluate/evaluate_nanjing.py
```

Dublin 读取 `center_coords.txt` 和 `evaluate/dublin_registration.txt`，对所有方法应用同一个固定相似变换。Nanjing 在局部坐标下直接计算到网格的距离，仅在导出绝对坐标时加回中心偏移。

沿线采样步长为 0.01 m。端点误差先对一条线的两端取平均，再统计线段间的分布。整线指标包括各距离阈值下的表面命中比例和满足指定覆盖比例的线段占比。每次运行写出 `evaluation.json`、`metrics.csv`、各方法的 JSON、逐端点 NPZ 和图表。同名文件会覆盖，移除某方法后其旧文件仍会留在原目录。

## 屋脊与大型建筑

```bash
python evaluate/evaluate_ridge_dublin.py
python evaluate/evaluate_ridge_nanjing.py
python evaluate/evaluate_large_building.py --main
python evaluate/evaluate_large_building.py
```

屋脊结果写入 `evaluate/ridge_results/{dublin,nanjing}/`。Dublin 屋脊与 Mesh 共用 TXT 加载和配准逻辑，两个基线和全部 sup* 方法均使用 dublin_registration.txt。每个方法目录须有唯一的 Line3D++*.txt，兼容带参数的基线文件名。OBJ 仅用于导出。南京屋脊使用 `geo_aligned/optimized_translation.txt`。长度召回率按 GT 线段上满足距离与方向条件的采样区间长度计算。

Dublin 大型建筑使用原始局部坐标，默认排除与竖直方向夹角不超过 5° 的 GT。主对比写入 `evaluate/large_building_results/`，消融写入其 `ablation_modes/` 子目录。

## 重新出图

- 端点图先运行 `python work/endpoint/sample.py`，再运行 `python work/endpoint/figure.py`。
- 大型建筑主对比完成后运行 `python work/large_building/figure.py --prepare`。
- 屋脊图需要手工更新 `work/ridge/coverage.csv`，列为 `city,building,ELSRPP,Line3D++,Ours`，数值用百分数且不带百分号。城市名使用 Dublin 和 Jianye。准备好对应截图后运行 `python work/ridge/figure.py`。

## 测试

```bash
for test in evaluate/tests/test_*.py; do python "$test" || exit 1; done
```

测试使用临时数据，无需启动正式实验。
