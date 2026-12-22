"""Isolate Dec1 rebatching. Same shape, same inputs, same-stream graph."""
import csv
import time
import torch
from common import load, prepare, samples, Pathway, graph, OUT

def main():
    torch.set_num_threads(4)
    m=prepare(load("base"),"full",True).bfloat16()
    z=samples("D17")[:32]
    path=Pathway(m,z.shape)
    captured=[]
    handler=m.decoder_blocks[0].register_forward_pre_hook(lambda layer,args:captured.append(args[0]))
    path(z[:,:,:8].contiguous().cuda().bfloat16())
    handler.remove()
    d=m.decoder_blocks[0]
    rows=[]
    for b in [1,2,4,8,16]:
        x=captured[0][:2*b]
        a,c=x.chunk(2)
        # Split returns output views for free. Separate returns two buffers.
        def separate():
            return d(a),d(c)
        def cat():
            return d(torch.cat([a,c])).chunk(2)
        def ready():
            return d(x).chunk(2)
        ref=torch.cat(separate())
        for tag,fn in [("separate",separate),("cat",cat),("ready",ready)]:
            g,y=graph(fn)
            delta=(torch.cat(y).float()-ref.float()).abs().max().item()
            a0,a1=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            sync=torch.cuda.current_stream().synchronize
            for i in range(120):
                a0.record()
                g.replay()
                a1.record()
                sync()
                gpu=a0.elapsed_time(a1)*1000
                start=time.perf_counter_ns()
                g.replay()
                sync()
                wall=(time.perf_counter_ns()-start)/1000
                if i>=20:
                    rows.append([b,tag,i-20,gpu,wall,delta])
    with (OUT/"merge.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["half_batch","plan","i","gpu_us","wall_us","max_delta"])
        w.writerows(rows)

if __name__=="__main__":
    with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):
        main()
