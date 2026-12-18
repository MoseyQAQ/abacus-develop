"""从单卡 SCF 日志复核输入、收敛、峰值用量和全部力、应力分量。"""
import csv
import math
from pathlib import Path
import re
import sys

ROOT = Path.cwd()
ATOMS = {"PbTiO3": 5, "BaTiO3": 5, "HfO2": 3, "SrTiO3": 10}


def read(case, nat):
    log = (case / "abacus.log").read_text()
    scf = (case / "OUT.hse/running_scf.log").read_text()
    match = re.search(r"wall_s=([\d.]+) max_rss_kb=(\d+) exitcode=0\s*\Z", log)
    if not match or "#SCF IS CONVERGED#" not in scf:
        raise ValueError(f"{case} 未结束或未收敛")
    time, rss = map(float, match.groups())
    with (case / "memory.csv").open() as file:
        rows = csv.reader(file)
        next(rows)
        gpu = max(int(row[4].split()[0]) for row in rows if len(row) == 5 and "MiB" in row[4])
    energy = float(scf.rsplit("!FINAL_ETOT_IS", 1)[1].split()[0])
    force = scf.rsplit("#TOTAL-FORCE", 1)[1].splitlines()[4:4+nat]
    stress = scf.rsplit("#TOTAL-STRESS", 1)[1].splitlines()[4:7]
    labels = [line.split()[0] for line in force]
    forces = [float(x) for line in force for x in line.split()[1:]]
    stresses = [float(x) for line in stress for x in line.split()]
    if len(forces) != 3*nat or len(stresses) != 9 or not all(map(math.isfinite, [energy]+forces+stresses)):
        raise ValueError(f"{case} 结果不完整")
    steps = [len(re.findall(r"^\s*CU\d+ ", block, re.M)) for block in log.split("Entering 2nd SCF")]
    if len(steps) != 2 or min(steps) == 0:
        raise ValueError(f"{case} 缺少 SCF 迭代")
    return time, gpu, rss/1048576, labels, steps, ([energy], forces, stresses)


def verify_inputs(old, new):
    for file in ("INPUT", "STRU", "OUT.hse/KPT.info"):
        if (old/file).read_bytes() != (new/file).read_bytes():
            raise ValueError(f"{new} {file} 不一致")

    def effective(case):
        params = {}
        for line in (case / "OUT.hse/INPUT.info").read_text().splitlines():
            fields = line.partition("#")[0].split()
            if fields:
                params[fields[0]] = fields[1:]
        return params

    # 两个版本的输出目录默认值与部分注释不同。核对实际生效的计算参数。
    x, y = effective(old), effective(new)
    keys = set("basis_type device device_exx device_xc gamma_only ecutwfc scf_thr scf_nmax "
               "symmetry nspin kspacing smearing_method smearing_sigma mixing_type mixing_beta "
               "dft_functional cal_force cal_stress".split())
    keys.update(k for k in x if k.startswith("exx_"))
    changed = sorted(k for k in keys if k not in x or x[k] != y.get(k))
    if changed:
        raise ValueError(f"{new} 生效参数不一致 {changed}")


def compare(variant, reference):
    print("材料 对照 SCF 时间(s) 倍速 显存(MiB) RSS(GiB) |ΔE|(eV) max|ΔF|(eV/Å) max|Δσ|(kbar)")
    for material, nat in ATOMS.items():
        old = ROOT / reference / material
        new = ROOT / variant / material
        t, g, r, atoms, steps, data = read(new, nat)
        if not old.is_dir() and (ROOT / reference).is_dir():
            print(material, reference, f"缺少对照，当前版本 {t:.2f} s，{g} MiB，未比较")
            continue
        verify_inputs(old, new)
        if b"DDLA_STATUS_INTERNAL_ERROR: out of memory" in (old / "abacus.log").read_bytes():
            print(material, reference, f"对照显存不足，当前版本 {t:.2f} s，{g} MiB，未比较")
            continue
        t0, g0, r0, atoms0, steps0, data0 = read(old, nat)
        if atoms0 != atoms or steps != steps0:
            raise ValueError(f"{material} 原子顺序或迭代次数改变 {steps0} -> {steps}")
        errors = [max(abs(x-y) for x, y in zip(a, b)) for a, b in zip(data0, data)]
        print(material, reference, "+".join(map(str, steps)), f"{t0:.2f}→{t:.2f} {t0/t:.2f}×",
              f"{g0}→{g} {r0:.2f}→{r:.2f}", *(f"{e:.3g}" for e in errors))


if __name__ == "__main__":
    compare(sys.argv[1] if len(sys.argv) > 1 else "opt", sys.argv[2] if len(sys.argv) > 2 else "beta15-pulay")
