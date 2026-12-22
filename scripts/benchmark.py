"""Synchronous pinned host-to-host latency and separate GPU segmentation."""
import copy
import csv
import ctypes as ct
import random
import time
import platform
import json
from collections import defaultdict
import torch
import numpy as np
from common import (load, samples, graph, prepare, Pathway, MODES, TYPES, BATCHES, OUT)

def nvml():
    lib = ct.WinDLL("nvml.dll")
    handle = ct.c_void_p()
    power = ct.c_uint()
    assert lib.nvmlInit_v2() == 0
    assert lib.nvmlDeviceGetHandleByIndex_v2(0, ct.byref(handle)) == 0
    assert lib.nvmlDeviceGetPowerUsage(handle, ct.byref(power)) == 0
    lib.nvmlShutdown()
    return power.value

def profile(path,x,info,writer):
    events = [torch.cuda.Event(enable_timing=True, external=True) for _ in range(len(path.segments())+1)]
    g,y = graph(lambda:path(x,events))
    for i in range(70):
        g.replay()
        torch.cuda.current_stream().synchronize()
        if i >= 10:
            for tag,a,b in zip(path.segments(),events,events[1:]):
                writer.writerow([*info, i-10, tag, round(a.elapsed_time(b)*1000,4)])

def measure(path,host,info,methods,layers,times):
    x = host.cuda()
    g,y = graph(lambda:path(x))
    dst = torch.empty_like(host,pin_memory=True)
    sync = torch.cuda.current_stream().synchronize
    def run(method):
        start = time.perf_counter_ns()
        x.copy_(host,non_blocking=True)
        if method == "graph":
            g.replay()
            z = y
        else:
            z = path(x)
        dst.copy_(z,non_blocking=True)
        submit = time.perf_counter_ns()
        sync()
        return (time.perf_counter_ns()-start)/1e6, (submit-start)/1e6
    for method in methods:
        for _ in range(12):
            run(method)
    rows = defaultdict(list)
    for rep in range(3):
        for method in methods[::1 if rep%2==0 else -1]:
            for i in range(40):
                t,c = run(method)
                times.writerow([*info,method,rep,i,t,c,path.gflops()])
                rows[method].append(t)
    if layers:
        # Uninstrumented GPU reference with only outer events.
        a,b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        for i in range(60):
            a.record()
            g.replay()
            b.record()
            sync()
            layers.writerow([*info,i,"outer",round(a.elapsed_time(b)*1000,4)])
        profile(path,x,info,layers)
    print(*info, {k:round(np.median(v).item(),4) for k,v in rows.items()},flush=True)

def main():
    torch.set_num_threads(4)
    torch.manual_seed(451)
    torch.cuda.set_device(0)
    meta = dict(os=platform.platform(),python=platform.python_version(), torch=torch.__version__,
                cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(), sm=torch.cuda.get_device_capability(),
                bf16=torch.cuda.is_bf16_supported(),nvml_start_mW=nvml())
    print(meta,flush=True)
    data = {d:samples(d)[:32].clone() for d in ("D17","D18")}
    models = {k:load(k) for k in ["small","base","large"]}
    jobs = []
    for dt in TYPES:
        for size in models:
            for mode in MODES if size=="base" and dt=="bf16" else (
                    ["full","heads","ffn","both","E3","D1","E3D1"] if size=="base" else ["full"]):
                if dt=="fp16" and size!="base":
                    continue
                jobs.append(("D17",size,dt,mode,False))
    for ds in data:
        for mode in (MODES if ds=="D17" else ["full","E5","E4","E3","D3","D2","D1","E3D1"]):
            jobs.append((ds,"base","bf16",mode,True))
        jobs.append((ds,"small","bf16","full",True))
    random.seed(451)
    random.shuffle(jobs)
    with (OUT/"timing.csv").open("w",newline="") as ft,(OUT/"segments.csv").open("w",newline="") as fl:
        times,layers=csv.writer(ft),csv.writer(fl)
        cols=["dataset","size","dtype","mode","backend","batch"]
        times.writerow(cols+["method","rep","i","wall_ms","submit_ms","gflops_per_item"])
        layers.writerow(cols+["i","segment","us"])
        for ds,size,dt,mode,sdpa in jobs:
            m=prepare(copy.deepcopy(models[size]),mode,sdpa).to(TYPES[dt])
            z=data[ds]
            p=Pathway(m,z.shape)
            batches=list(BATCHES)
            random.shuffle(batches)
            for b in batches:
                host=z[:b,:,:z.size(2)//2].contiguous().to(TYPES[dt]).pin_memory()
                info=[ds,size,dt,mode,"sdpa" if sdpa else "native",b]
                detail = mode=="full" and ds=="D17"
                measure(p,host,info,["graph","eager"] if detail or (not sdpa and size=="base") else ["graph"],
                        layers if detail else None,times)
            ft.flush()
            fl.flush()
    meta.update(nvml_end_mW=nvml(),peak_alloc_MiB=torch.cuda.max_memory_allocated()/2**20)
    (OUT/"machine.json").write_text(json.dumps(meta,indent=2))

if __name__=="__main__":
    with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):
        main()
