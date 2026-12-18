# HSE 单卡优化

`hse` 以 ABACUS `db18108` 为起点。ABACUS 负责分块计算 k 到 R 的变换、复用应力张量并释放积分缓存。主要的 GPU 加速来自 `LibRI.patch`，构建时必须应用该补丁。它按实际非空块组织矩阵乘法，并把各方向共用的导数系数只算一次。仅当几何张量和密度矩阵的虚部严格为零时才走实数路径。

新收缩算法适用于 DDLA、单 MPI 进程及默认原子分配和过滤方式。请求保存完整导数哈密顿矩阵时保留逐方向计算。

在 CUDA 上，`exx_tiles.cu` 将同一原子中心的相邻积分块和密度矩阵块按行列位置拼接，空位补零。LibRI 通过 DDLA 调用大矩阵乘法，计算中间量、交换哈密顿矩阵以及积分导数的系数。写回时原子操作累加映射到同一位置的周期像。计算精度和筛选阈值保持不变。

拼接矩阵的临时空间上限为 96 MiB，不包括输出、中间量和索引。单块放不下时使用原来的逐块算法。生成中间量时，若非空块占比低于六分之一，也保留逐块算法。其余成对矩阵乘法的工作区目标由 384 MiB 调至 192 MiB，至少保留一个完整乘积的空间。

## SAI 构建

从仓库根目录提交构建任务。仓库的上一级是项目目录（本项目为 `code/`），用于存放 `slurm-log/`、`benchmark/` 和 `pp_orb/`。Slurm 在脚本执行前打开输出文件，因此首次提交前需要创建日志目录。构建与算例的标准输出、错误输出统一保存在 `slurm-log/slurm-<作业号>.out`。

脚本从 `abacus/3.11.0-beta15-auto` 使用现有的 DDLA 动态库，校验依赖源码归档后在节点临时目录应用补丁。需要指定账户时，在 `sbatch` 后加 `-A` 和账户名。

```bash
mkdir -p ../slurm-log
sbatch tools/hse/build.sbatch
sbatch --qos=rush-1o2gpu --gpus-per-node=1 tools/hse/build.sbatch check
```

默认构建生成 `$HOME/.cache/abacus-hse/abacus-opt`。`check` 单独检查矩阵块拼接、补零、周期像累加及分块傅里叶变换，并用非对称实数和复数张量比较 LibRI CPU 与 GPU 的哈密顿矩阵、能量、力、应力。可选的 `develop` 参数用于构建未优化的基线程序，需要本地有基线提交。

## 复测

在仓库根目录执行以下命令。先完成默认的 opt 构建。将 APNS v1 的 `apns-pseudopotentials-v1` 与 `apns-orbitals-efficiency-v1` 放在 `../pp_orb/` 下，或将 `../pp_orb` 链接至已有目录。算例目录约定为 `../benchmark/版本/材料`，以保证 INPUT 的相对路径有效。

```bash
set -e
scripts="$PWD/tools/hse/benchmark"
mkdir -p ../benchmark ../slurm-log
cd ../benchmark
for version in beta15-pulay opt; do
    mkdir "$version"
    for material in PbTiO3 BaTiO3 SrTiO3 HfO2; do
        case_dir="$version/$material"
        mkdir "$case_dir"
        cp "$scripts/INPUT" "$case_dir/INPUT"
        cp "$scripts/$material.STRU" "$case_dir/STRU"
        exe=()
        if [[ "$version" != beta15-pulay ]]; then
            exe=("$HOME/.cache/abacus-hse/abacus-$version")
        fi
        (cd "$case_dir" && sbatch --partition=4V100 "$scripts/run.sbatch" "${exe[@]}")
    done
done
```

全部结束后在同一终端的 `benchmark` 目录执行 `python3 "$scripts/compare.py"`。若官方版因 DDLA 显存不足而终止，脚本只报告优化版用时和显存，不计算该项加速比及数值差异。

## 2026-12-18 第一轮优化（hse a436022）

每例使用一张 V100-SXM2 32 GB、一个 MPI 进程和四个 OpenMP 线程。总耗时取单次运行的 wall_s，含两段 SCF、力和应力，显存每 100 ms 采样一次。

| 材料 | 总耗时 (s) | 加速 | 采样峰值显存 (MiB) | 主机峰值 RSS (GiB) | EXX 力与应力合计 (s) |
|---|---:|---:|---:|---:|---:|
| PbTiO3 | 931.97 → 242.51 | 3.84× | 18150 → 5894 | 16.39 → 13.84 | 508.91 → 48.53 |
| BaTiO3 | 755.21 → 162.76 | 4.64× | 24032 → 5632 | 14.76 → 13.18 | 404.40 → 38.04 |
| HfO2 | 750.83 → 160.96 | 4.66× | 19802 → 5658 | 10.45 → 8.31 | 426.96 → 35.47 |
| SrTiO3 | 1176.24 → 290.95 | 4.04× | 18886 → 5702 | 17.21 → 14.43 | 668.78 → 51.20 |

前三项对比官方模块。SrTiO₃ 的官方运行在 32 GB 卡上显存溢出，表中的 4.04× 来自当时的分块对照，仅作历史记录。前三项若对比同编译设置的本地未优化源码，加速分别为 3.59×、4.13× 和 3.98×。四个算例的两段 SCF 步数分别与对照一致。按日志输出精度，最大绝对偏差为总能量 1.0×10⁻¹¹ eV、力分量 1.0×10⁻¹⁰ eV/Å、应力分量 8.5×10⁻⁹ kbar。

## 2026-12-18 第二轮优化

对照为 `hse` 的 `a436022`。下表使用同一套输入与单卡配置，包含力和应力。两个版本的结果分别保存在 `benchmark/opt` 和 `benchmark/packed`，可在 `benchmark` 目录运行 `python3 ../abacus-develop/tools/hse/benchmark/compare.py packed opt` 复核。

| 材料 | 总耗时 (s) | 耗时缩短 | 采样峰值显存 (MiB) | 主机峰值 RSS (GiB) | EXX 力与应力合计 (s) |
|---|---:|---:|---:|---:|---:|
| PbTiO3 | 242.51 → 192.40 | 20.7% | 5894 → 5766 | 13.84 → 13.82 | 48.53 → 34.50 |
| BaTiO3 | 162.76 → 139.60 | 14.2% | 5632 → 5472 | 13.18 → 13.24 | 38.04 → 32.02 |
| HfO2 | 160.96 → 140.84 | 12.5% | 5658 → 5498 | 8.31 → 8.40 | 35.47 → 27.45 |
| SrTiO3 | 290.95 → 246.03 | 15.4% | 5702 → 5702 | 14.43 → 14.42 | 51.20 → 38.22 |

四个算例的两段 SCF 步数分别与对照相同，所有力分量在日志输出精度内一致。最大总能量差为 6.37×10⁻¹² eV，最大应力分量差为 2×10⁻¹⁰ kbar。另在微扰后的 BaTiO₃、PbTiO₃ 中心结构上复核，所有力分量也一致，最大应力分量差为 3.5×10⁻⁹ kbar。以上是两个版本之间的差异，能量中心差分检验另用原版 hse 完成。
