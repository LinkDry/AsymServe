import time,sys,subprocess,os,ctypes,csv,json
from plan import D,A
def sample():
    sys.path.insert(0,str(A/"pkg"))
    import pynvml as n
    n.nvmlInit()
    h=n.nvmlDeviceGetHandleByIndex(0)
    ids=[n.NVML_FI_DEV_POWER_INSTANT,n.NVML_FI_DEV_POWER_AVERAGE]
    with (D/"power"/"samples.csv").open("x",newline="") as f:
        w=csv.writer(f)
        w.writerow(["ns","query_ns","usage_mw","instant_mw","average_mw","energy_mj","sm_mhz","temp_c","limit_mw"])
        print("ready",flush=True)
        while not (A/"stop").exists():
            a=time.perf_counter_ns()
            v=n.nvmlDeviceGetPowerUsage(h)
            fi=n.nvmlDeviceGetFieldValues(h,ids)
            assert all(q.nvmlReturn==0 and q.valueType==1 for q in fi)
            e=n.nvmlDeviceGetTotalEnergyConsumption(h)
            c=n.nvmlDeviceGetClockInfo(h,n.NVML_CLOCK_SM)
            t=n.nvmlDeviceGetTemperature(h,n.NVML_TEMPERATURE_GPU)
            lim=n.nvmlDeviceGetPowerManagementLimit(h)
            b=time.perf_counter_ns()
            w.writerow([(a+b)//2,b-a,v,fi[0].value.uiVal,fi[1].value.uiVal,e,c,t,lim])
            time.sleep(.01)
    n.nvmlShutdown()
class Sensor:
    def __init__(self,mode):
        self.mode=mode
        if mode=="power":
            (A/"stop").unlink(missing_ok=True)
            self.proc=subprocess.Popen([sys.executable,"-B","-u",__file__],stdout=subprocess.PIPE,text=True,creationflags=subprocess.CREATE_NO_WINDOW)
            assert self.proc.stdout.readline().strip()=="ready"
            time.sleep(6)
            self.idle=time.perf_counter_ns()
            time.sleep(10)
            (D/mode/"idle.json").write_text(json.dumps([self.idle,time.perf_counter_ns()]))
        else:
            self.cuda=os.add_dll_directory(str(os.path.join(os.environ["CUDA_PATH"],"bin","x64")))
            self.lib=ctypes.CDLL(str(A/"load.dll"))
            for f,args in zip(["setup","launch","stop","finish"],[[ctypes.c_char_p],[ctypes.c_int]*2,[],[]]):
                fun=getattr(self.lib,f);fun.restype=None;fun.argtypes=args
            self.lib.setup(str(D/mode/"bursts.csv").encode())
    def arm(self,job,rep):
        if self.mode=="contend":self.lib.launch(job,rep)
        else:assert self.proc.poll() is None
    def finish(self,job,start,stop):
        if self.mode=="contend":self.lib.stop()
    def close(self):
        if self.mode=="power":
            time.sleep(1)
            (A/"stop").touch()
            assert self.proc.wait(timeout=10)==0
        else:self.lib.finish()
if __name__=="__main__":sample()
