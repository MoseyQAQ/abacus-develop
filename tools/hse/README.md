# HSE 单卡优化

`hse` 以 ABACUS `db18108` 为起点。ABACUS 负责分块计算 k 到 R 的变换、复用应力张量并释放积分缓存。主要的 GPU 加速来自 `LibRI.patch`，构建时必须应用该补丁。它按实际非空块组织矩阵乘法，并把各方向共用的导数系数只算一次。仅当几何张量和密度矩阵的虚部严格为零时才走实数路径。

新收缩算法适用于 DDLA、单 MPI 进程及默认原子分配和过滤方式。请求保存完整导数哈密顿矩阵时保留逐方向计算。

## SAI 构建

在仓库根目录运行。脚本从 `abacus/3.11.0-beta15-auto` 使用现有的 DDLA 动态库，校验依赖源码归档后在节点临时目录应用补丁。需要指定账户时，在 `sbatch` 后加 `-A` 和账户名。

```bash
sbatch tools/hse/build.sbatch
sbatch --qos=rush-1o2gpu --gpus-per-node=1 tools/hse/build.sbatch check
```

第一条生成 `$HOME/.cache/abacus-hse/abacus-opt`。第二条独立检查分块傅里叶变换，并用非对称实数和复数张量比较 LibRI CPU 与 GPU 的哈密顿矩阵、能量、力、应力。构建脚本另支持 `develop` 和 `tiled`，分别生成基线程序和仅对基线分块的对照程序，需要本地有基线提交。

## 复测

在仓库根目录执行以下命令。先用上面的构建脚本分别构建默认的 opt 版本和 tiled 版本。将 APNS v1 的 `apns-pseudopotentials-v1` 与 `apns-orbitals-efficiency-v1` 放在 `pp_orb/` 下，或将 `pp_orb` 链接至已有目录。算例目录约定为 `benchmark/版本/材料`，以保证 INPUT 的相对路径有效。

```bash
set -e
scripts="$PWD/tools/hse/benchmark"
mkdir -p benchmark
cd benchmark
for version in beta15-pulay tiled opt; do
    mkdir "$version"
    for material in PbTiO3 BaTiO3 SrTiO3 HfO2; do
        if [[ "$version" == tiled && "$material" != SrTiO3 ]]; then continue; fi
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

全部结束后在 `benchmark` 下执行 `python3 ../tools/hse/benchmark/compare.py`。官方版 SrTiO₃ 可能显存溢出，脚本对此项核对输入后用 `tiled` 作为数值和计时对照。

## 2026-12-18 复测

每例使用一张 V100-SXM2 32 GB、一个 MPI 进程和四个 OpenMP 线程。总耗时取单次运行的 wall_s，含两段 SCF、力和应力，显存每 100 ms 采样一次。

| 材料 | 总耗时 (s) | 加速 | 采样峰值显存 (MiB) | 主机峰值 RSS (GiB) | EXX 力与应力合计 (s) |
|---|---:|---:|---:|---:|---:|
| PbTiO3 | 931.97 → 242.51 | 3.84× | 18150 → 5894 | 16.39 → 13.84 | 508.91 → 48.53 |
| BaTiO3 | 755.21 → 162.76 | 4.64× | 24032 → 5632 | 14.76 → 13.18 | 404.40 → 38.04 |
| HfO2 | 750.83 → 160.96 | 4.66× | 19802 → 5658 | 10.45 → 8.31 | 426.96 → 35.47 |
| SrTiO3 | 1176.24 → 290.95 | 4.04× | 18886 → 5702 | 17.21 → 14.43 | 668.78 → 51.20 |

前三项对比官方模块。SrTiO₃ 的官方运行在 32 GB 卡上显存溢出，表中使用分块对照。前三项若对比同编译设置的本地未优化源码，加速分别为 3.59×、4.13× 和 3.98×。四个算例的两段 SCF 步数分别与对照一致。按日志输出精度，最大绝对偏差为总能量 1.0×10⁻¹¹ eV、力分量 1.0×10⁻¹⁰ eV/Å、应力分量 8.5×10⁻⁹ kbar。
