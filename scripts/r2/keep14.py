"""One matched-decoder control. Fix Enc1-3 and Dec4. Toggle only Dec1 vs Dec2."""
import torch
import csv
import copy
from contextlib import ExitStack
from core import OUT, load, prepare, noisy, samples, ASSET
from distill import training_split,train,evaluate

def main():
    torch.set_num_threads(4)
    data=training_split()
    tests={}
    for ds in ["D17","D18"]:
        obs,y=samples(ds).cuda().chunk(2,2)
        tests[ds]=noisy(obs),y.contiguous()
    m=prepare(load("small"),"full",True).requires_grad_(False)
    net=copy.deepcopy(m).requires_grad_(True)
    net.blocks=net.blocks[:3]
    net.decoder_blocks=torch.nn.ModuleList([net.decoder_blocks[0],net.decoder_blocks[3]])
    info=["small",3,2,"keep14"]
    with ExitStack() as files:
        def emit(key):
            r=csv.writer(files.enter_context((OUT/f"keep14_{key}.csv").open("w",newline="")))
            r.writerow((OUT/f"kd_{key}.csv").read_text().splitlines()[0].split(","))
            return r
        score,dist,trace,lat=[emit(k) for k in ("results","samples","train","timing")]
        evaluate(net,tests,info,"pre",score,lat,dist)
        train(m,net,data,"keep14",info,trace)
        evaluate(net,tests,info,"post",score,lat,dist)
        torch.save(net.state_dict(),ASSET/"r2_small_3_2_keep14.pth")

if __name__=="__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
