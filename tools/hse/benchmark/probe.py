"""汇总 HSE 双进程 probe 构建的独占计时和块分布，不改变原始输出。"""
import argparse
import math
from pathlib import Path
from statistics import mean

import numpy as np


def interval_union_seconds(spans):
    """发给本进程和对端的工作并发，重合部分只计一次。"""
    covered = 0.0
    right = -math.inf
    for start, end in sorted(spans):
        covered += max(0.0, end - max(start, right))
        right = max(right, end)
    return covered


def read_rank(directory, rank):
    windows = []
    intervals = []
    keys = {}
    libcomm = {}
    source_key = None
    for line in (directory / f"phase-{rank}.log").read_text().splitlines():
        tag, name, *args = line.split()
        if tag == "span":
            peer, start, end, size = args
            intervals.append((name, int(peer), float(start), float(end), int(size)))
            if name == "data_exchange":
                libcomm[float(start)] = source_key
        elif tag == "window":
            step, start, end = args
            window = dict(name=name, step=int(step), start=float(start), end=float(end),
                          host={}, device={}, counts={}, transfers=[])
            windows.append(window)
        elif tag == "row":
            seconds, device, count = args
            window["host"][name] = float(seconds)
            window["device"][name] = float(device)
            window["counts"][name] = int(count)
        elif tag == "keys":
            step, count, size = map(int, args)
            keys[step, name] = count, size
            source_key = name
        else:
            raise ValueError(line)
    for w in windows:
        duration = w["end"] - w["start"]
        if not math.isclose(duration, sum(w["host"].values()), abs_tol=0.001):
            raise ValueError(f"计时未闭合 {rank} {w['name']} {w['step']}")
        for label, peer, t0, t1, size in intervals:
            if label != "data_exchange" or not (w["start"] <= t0 <= t1 <= w["end"]):
                continue
            exchange = {"elapsed": t1-t0, "start": t0, "end": t1}
            if w["name"] == "exx":
                exchange["matrix"] = {"Dinput": "D", "Hinput": "H"}[libcomm[t0]]
            work = []
            for stage, source, a, b, n in intervals:
                if stage == "key_exchange" and w["start"] <= a <= b <= t0:
                    exchange["keys"] = b-a
                    exchange["begin"] = a
                if source < 0 or not (t0 <= a <= b <= t1):
                    continue
                if stage in ("pack", "copy", "unpack", "merge"):
                    work.append((a, b))
                direction = "local" if rank == source else "remote"
                exchange[direction+"."+stage] = b-a
                if n:
                    exchange[direction+"."+stage+".bytes"] = n
            exchange["pack_copy_unpack_merge_union"] = interval_union_seconds(work)
            w["transfers"].append(exchange)
    return windows, keys


def blocks(directory, ranks, step, name):
    arrays = []
    for rank, (_, keys) in enumerate(ranks):
        data = np.fromfile(directory / f"phase-{rank}-{step}-{name}.bin", dtype=np.uint16)
        count, size = keys[step, name]
        if data.size != 135*135*27 or np.count_nonzero(data) != count or data.sum() != size:
            raise ValueError(f"块记录不完整 {rank} {step} {name}")
        arrays.append(data)
    left, right = arrays
    both = (left > 0) & (right > 0)
    if not np.array_equal(left[both], right[both]):
        raise ValueError("相同键的块尺寸不一致")
    return left, right, np.maximum(left, right), np.minimum(left, right)


def select(ranks, kind, steps):
    return [[w for w in windows if w["name"] == kind and w["step"] in steps]
            for windows, _ in ranks]


def paired(items, category, name):
    return [mean(w[category].get(name, 0) for w in ws) for ws in items]


def table(ranks, kind, steps):
    groups = select(ranks, kind, steps)
    recorded = [[w["step"] for w in ws] for ws in groups]
    if recorded[0] != recorded[1] or set(recorded[0]) != set(steps):
        raise ValueError(f"缺少双进程记录 {kind} {steps}")
    print(kind, steps, "samples", len(groups[0]), "host_s(r0,r1) device_s(r0,r1)")

    def duration(ws):
        return mean(w["end"] - w["start"] for w in ws)

    print("total", *(round(duration(ws), 5) for ws in groups))
    names = sorted({key for ws in groups for w in ws for key in w["host"]})
    for name in names:
        values = paired(groups, "host", name) + paired(groups, "device", name)
        print(name, *(round(value, 5) for value in values))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    ranks = [read_rank(args.directory, rank) for rank in (0, 1)]
    table(ranks, "init", [0])
    for rank, ws in enumerate(select(ranks, "init", [0])):
        for index, ex in enumerate(ws[0]["transfers"]):
            print("init", rank, index, {k: round(v, 5) for k, v in ex.items()})
    table(ranks, "solve", [0])
    table(ranks, "exx", [1])
    table(ranks, "solve", [1])
    table(ranks, "k2r", [0])
    table(ranks, "exx", [2, 3])
    table(ranks, "solve", [2, 3])
    table(ranks, "k2r", [1, 2])
    for step in (1, 2, 3):
        for name in ("Dinput", "Dfull", "Dscreen", "Hinput", "Houtput"):
            arrays = blocks(args.directory, ranks, step, name)
            print(step, name, "rank0 rank1 union overlap (keys,bytes)",
                  *((np.count_nonzero(a), int(a.sum())) for a in arrays))
        for rank, ws in enumerate(select(ranks, "exx", [step])):
            if len(ws) != 1:
                raise ValueError(f"交换记录不完整 {rank} {step}")
            for direction, label in (("D", "D.comm"), ("H", "H.delivery")):
                transfers = [ex for ex in ws[0]["transfers"] if ex["matrix"] == direction]
                if transfers:
                    for ex in transfers:
                        print(step, rank, direction, {k: round(v, 5) for k, v in ex.items() if k != "matrix"})
                else:
                    print(step, rank, direction, "no LibComm", ws[0]["host"][label])


if __name__ == "__main__":
    main()
