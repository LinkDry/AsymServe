#define NOMINMAX
// Same primary context as torch, distinct nonblocking stream. QPC interval log per burst.
#include <windows.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <thread>
#include <vector>
#include <cmath>
#include <cstdlib>
#define CHECK(x) do{if((x)!=0){fprintf(stderr,"CUDA or BLAS failure %d\n",__LINE__);abort();}}while(0)
#define API extern "C" __declspec(dllexport)
static cudaStream_t stream;
static cudaEvent_t b,e;
static cudaGraphExec_t graph[3];
static cublasHandle_t handle;
static void *x,*y,*z;
static int count[3]={0,1,1};
static std::atomic<bool> running(false);
static std::thread worker;
static double freq;
static FILE *file;
static long long now(){
    LARGE_INTEGER n;
    QueryPerformanceCounter(&n);
    return (long long)(n.QuadPart*(1e9/freq));
}
static void gemm(){
    const int n=1536;
    const float one=1,zero=0;
    CHECK(cublasGemmEx(handle,CUBLAS_OP_N,CUBLAS_OP_N,n,n,n,&one,x,CUDA_R_16F,n,
        y,CUDA_R_16F,n,&zero,z,CUDA_R_16F,n,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
}
static void make(int i){
    cudaGraph_t g;
    CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
    for(int j=0;j<count[i];j++)gemm();
    CHECK(cudaStreamEndCapture(stream,&g));
    CHECK(cudaGraphInstantiate(&graph[i],g,0));
    CHECK(cudaGraphDestroy(g));
}
static float fire(int i){
    float ms;
    CHECK(cudaEventRecord(b,stream));
    CHECK(cudaGraphLaunch(graph[i],stream));
    CHECK(cudaEventRecord(e,stream));
    CHECK(cudaEventSynchronize(e));
    CHECK(cudaEventElapsedTime(&ms,b,e));
    return ms*1000;
}
static double median(int i){
    std::vector<float> v;
    for(int j=0;j<10;j++)fire(i);
    for(int j=0;j<51;j++){
        v.push_back(fire(i));
        fprintf(file,"%d,%d,%d,0,0,%.6f\n",-1-i,j,count[i],v.back());
    }
    std::sort(v.begin(),v.end());
    return v[25];
}
API void setup(const char *path){
    LARGE_INTEGER f;QueryPerformanceFrequency(&f);freq=(double)f.QuadPart;
    fopen_s(&file,path,"w");
    fprintf(file,"job,period,gemm,start_ns,finish_ns,event_us\n");
    CHECK(cudaSetDevice(0));
    CHECK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    CHECK(cublasCreate(&handle));
    CHECK(cublasSetStream(handle,stream));
    CHECK(cudaEventCreate(&b));CHECK(cudaEventCreate(&e));
    const int bytes=2*1536*1536;
    CHECK(cudaMalloc(&x,bytes));CHECK(cudaMalloc(&y,bytes));CHECK(cudaMalloc(&z,bytes));
    CHECK(cudaMemsetAsync(x,48,bytes,stream));CHECK(cudaMemsetAsync(y,42,bytes,stream));
    for(int k=0;k<100;k++)gemm();
    CHECK(cudaStreamSynchronize(stream));
    count[0]=16;make(0);
    double unit=median(0)/16;
    for(int i=1;i<=2;i++){
        count[i]=std::max(1,int(std::round(800*i/unit)));
        make(i);median(i);
    }
    fflush(file);
}
struct Record{int k; long long a,b; float t;};
API void launch(int job,int pct){
    if(!pct)return;
    running=true;
    worker=std::thread([=]{
        CHECK(cudaSetDevice(0));
        std::vector<Record> data;
        data.reserve(2048);
        int i=pct/20;
        const long long period=4000000;
        auto start=now();
        int k=0;
        while(running){
            auto t=now();
            if(t<start+k*period){YieldProcessor();continue;}
            k=int((t-start)/period);
            auto d=fire(i);
            data.push_back({k,t,now(),d});
            k++;
        }
        for(auto &r:data)fprintf(file,"%d,%d,%d,%lld,%lld,%.6f\n",job,r.k,count[i],r.a,r.b,r.t);
        fflush(file);
    });
}
API void stop(){
    running=false;
    if(worker.joinable())worker.join();
}
API void finish(){
    fclose(file);
    cublasDestroy(handle);
    for(auto &g:graph)cudaGraphExecDestroy(g);
    cudaEventDestroy(b);cudaEventDestroy(e);cudaStreamDestroy(stream);
    cudaFree(x);cudaFree(y);cudaFree(z);
}
