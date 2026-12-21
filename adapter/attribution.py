"""
Match profiled kernels to logical ops by launch order, and measure each op's
GPU and CPU time. No annotation in the model code is needed: the profiled run
only wraps each forward step in record_function(STEP), outside the model.

Per step:
- kernels are ordered by correlation id (= launch order, across streams);
- each op takes, in order, the kernels its regexes describe, plus optional
  lead / extra kernels right around it; anything else goes to "framework"
  (input preparation, gathers, small torch ops);
- GPU time of an op = sum of its kernel durations;
- CPU time of an op = sum over its kernels of (end of this launch call -
  end of the previous launch call), i.e. the host work spent getting to
  each launch. What is left after the last launch (waiting for the GPU,
  .tolist()) goes to "sync".
"""

import re

import torch

from adapter.ops import Op
from adapter.profiling import STEP


def collect_steps(prof) -> list[dict]:
    """[{"start_ns", "end_ns", "kernels": [{name, dur_us, stream, launch_end_ns}]}] in time order"""
    events = prof.profiler.kineto_results.events()
    cuda = torch.autograd.DeviceType.CUDA
    steps = sorted(
        ((e.start_ns(), e.end_ns()) for e in events
         if e.name() == STEP and e.device_type() != cuda),
    )
    # Host-side launch calls (cudaLaunchKernel, cuLaunchKernel, cudaMemcpyAsync, ...), by correlation id
    launches = {e.correlation_id(): e for e in events
                if e.device_type() != cuda and e.name().startswith("cu") and e.correlation_id()}
    kernels = sorted(
        (e for e in events if e.device_type() == cuda and not e.is_user_annotation() and e.name() != STEP),
        key=lambda e: e.correlation_id(),
    )

    out = [{"start_ns": s, "end_ns": t, "kernels": []} for s, t in steps]
    for k in kernels:
        launch = launches.get(k.correlation_id())
        if launch is None:
            continue
        for st in out:
            if st["start_ns"] <= launch.start_ns() <= st["end_ns"]:
                st["kernels"].append({
                    "name": k.name(),
                    "dur_us": k.duration_ns() / 1e3,
                    "stream": k.device_resource_id(),
                    "launch_end_ns": launch.end_ns(),
                })
                break
    return out


def align(step: dict, ops: list[Op]) -> dict:
    """
    Assign the kernels of one step to ops. Return
    {"ok": bool, "missing": [op names], "ops": [{"gpu_us", "cpu_us", "kernels": [names]}] parallel to ops,
     "framework": {...}, "sync_cpu_us": float, "wall_us": float, "gpu_busy_us": float}
    """
    slots = [{"gpu_us": 0.0, "cpu_us": 0.0, "kernels": [], "done": 0} for _ in ops]
    framework = {"gpu_us": 0.0, "cpu_us": 0.0, "kernels": []}

    prev_end = step["start_ns"]
    i = 0           # next op to match
    last = None     # index of the last completed op, for its extra kernels
    unassigned = [] # framework kernels so far, for before_next lookback

    def put(slot, k, cpu_us):
        slot["gpu_us"] += k["dur_us"]
        slot["cpu_us"] += cpu_us
        slot["kernels"].append(k["name"])

    for k in step["kernels"]:
        cpu_us = (k["launch_end_ns"] - prev_end) / 1e3
        prev_end = k["launch_end_ns"]
        name = k["name"]

        # 1. continues the op being matched (multi-kernel ops such as decode attention)
        if i < len(ops) and 0 < slots[i]["done"] < len(ops[i].kernels) and re.search(ops[i].kernels[slots[i]["done"]], name):
            put(slots[i], k, cpu_us)
            slots[i]["done"] += 1
            if slots[i]["done"] == len(ops[i].kernels):
                last, i = i, i + 1
            continue
        # 2. trailing kernel of the op just completed
        if last is not None and ops[last].extra and re.search(ops[last].extra, name):
            put(slots[last], k, cpu_us)
            continue
        # 3. a "before_next" op is pending and this kernel starts the op after it:
        #    the pending op takes the last framework kernel that matches it
        if i + 1 < len(ops) and ops[i].before_next and slots[i]["done"] == 0 and re.search(ops[i + 1].kernels[0], name):
            for j in range(len(unassigned) - 1, -1, -1):
                uk, ucpu = unassigned[j]
                if re.search(ops[i].kernels[0], uk["name"]):
                    del unassigned[j]
                    framework["gpu_us"] -= uk["dur_us"]
                    framework["cpu_us"] -= ucpu
                    framework["kernels"].remove(uk["name"])
                    put(slots[i], uk, ucpu)
                    slots[i]["done"] = 1
                    break
            # Found or not, move on; a miss is reported in "missing"
            last, i = i, i + 1
        # 4. first kernel of the next op
        if i < len(ops) and not ops[i].before_next and re.search(ops[i].kernels[0], name):
            put(slots[i], k, cpu_us)
            slots[i]["done"] = 1
            if len(ops[i].kernels) == 1:
                last, i = i, i + 1
            continue
        # 5. lead kernel of the next op (e.g. cuBLAS workspace memset)
        if i < len(ops) and ops[i].lead and re.search(ops[i].lead, name):
            put(slots[i], k, cpu_us)
            continue
        put(framework, k, cpu_us)
        unassigned.append((k, cpu_us))

    missing = [ops[j].name for j in range(len(ops)) if slots[j]["done"] < len(ops[j].kernels)]
    return {
        "ok": not missing,
        "missing": missing,
        "ops": [{"gpu_us": s["gpu_us"], "cpu_us": s["cpu_us"], "kernels": s["kernels"]} for s in slots],
        "framework": framework,
        "sync_cpu_us": (step["end_ns"] - prev_end) / 1e3,
        "wall_us": (step["end_ns"] - step["start_ns"]) / 1e3,
        "gpu_busy_us": sum(k["dur_us"] for k in step["kernels"]),
    }


def summarize(steps_ops: list[list[Op]], aligned: list[dict], ceil: dict) -> dict:
    """
    Average aligned steps into one per-step report, ops merged by name (summed over layers).
    steps_ops[i] are the ops expected in step i (decode lengths grow each step);
    ceil is runspec.hardware.ceilings(...). Theory is averaged over all steps,
    measurements over the steps that aligned.
    """
    from runspec.hardware import bound

    n = len(aligned)
    good = [j for j in range(n) if aligned[j]["ok"]]
    rows, order = {}, []
    for j in range(n):
        for op, m in zip(steps_ops[j], aligned[j]["ops"]):
            r = rows.get(op.name)
            if r is None:
                r = rows[op.name] = {
                    "name": op.name, "module": op.module, "unit": op.unit, "layers": 0,
                    "flops": 0.0, "bytes": 0.0, "theory": {"datasheet": 0.0, "measured": 0.0},
                    "bound": None, "gpu_us": 0.0, "cpu_us": 0.0, "kernels": {},
                }
                order.append(op.name)
            if j == 0:
                r["layers"] += 1
            r["flops"] += op.flops / n
            r["bytes"] += op.bytes / n
            for key in ("datasheet", "measured"):
                if ceil.get(key):
                    b = bound(op.flops, op.bytes, op.unit, ceil[key])
                    r["theory"][key] += b["us"] / n
                    if key == "datasheet":
                        r["bound"] = b["bound"]
            if j in good:
                r["gpu_us"] += m["gpu_us"] / len(good)
                r["cpu_us"] += m["cpu_us"] / len(good)
                for k in m["kernels"]:
                    r["kernels"][k] = r["kernels"].get(k, 0) + 1 / len(good)
    for r in rows.values():
        r["intensity"] = r["flops"] / r["bytes"] if r["bytes"] else None
        if not ceil.get("measured"):
            r["theory"]["measured"] = None

    def mean(key, src=None):
        vals = [(src or (lambda a: a[key]))(aligned[j]) for j in good]
        return sum(vals) / len(vals) if vals else None

    fw_kernels = {}
    for j in good:
        for k in aligned[j]["framework"]["kernels"]:
            fw_kernels[k] = fw_kernels.get(k, 0) + 1 / len(good)
    missing = {}
    for a in aligned:
        for name in a["missing"]:
            missing[name] = missing.get(name, 0) + 1
    return {
        "steps": n,
        "aligned_steps": len(good),
        "missing": missing,
        "wall_us": mean("wall_us"),
        "gpu_busy_us": mean("gpu_busy_us"),
        "sync_cpu_us": mean("sync_cpu_us"),
        "ops": [rows[k] for k in order] if good else [],
        "framework": {
            "gpu_us": mean(None, lambda a: a["framework"]["gpu_us"]),
            "cpu_us": mean(None, lambda a: a["framework"]["cpu_us"]),
            "kernels": fw_kernels,
        },
    }
