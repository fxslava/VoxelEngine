#include "material/contract.h"
#include <cuda.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
using namespace wave6;
static void check(CUresult rc) {
    if(rc==CUDA_SUCCESS)return;
    const char* text=nullptr;cuGetErrorString(rc,&text);
    throw std::runtime_error(text?text:"CUDA error");
}
// Replay an actual native DX12 capture through the shipped driver kernel.
// This is an offline device comparison. It never writes to the editor pool.
int main(int argc,char** argv) try {
    if(argc!=4)throw std::runtime_error("w6_replay dx.bin w6Material.ptx new-cuda.bin");
    if(std::filesystem::exists(argv[3]))throw std::runtime_error("Keep previous evidence");
    std::ifstream in(argv[1],std::ios::binary);
    in.exceptions(std::ios::badbit|std::ios::failbit);
    U n,h;
    in.read(reinterpret_cast<char*>(&n),4);in.read(reinterpret_cast<char*>(&h),4);
    if(!n||n>2048||!h||h>1024*80*256)throw std::runtime_error("Invalid capture size");
    std::vector<Job> jobs(n);
    std::vector<uint16_t> latent(h);
    std::vector<Sample> output(n*64);
    in.read(reinterpret_cast<char*>(jobs.data()),n*sizeof(Job));
    in.read(reinterpret_cast<char*>(latent.data()),h*2);
    for(const auto& j:jobs){
        if((j.components!=32&&j.components!=256)||j.latentLod<5||j.latentLod>7||j.key.lod<-4||j.key.lod>3)
            throw std::runtime_error("Invalid capture job");
        for(auto v:j.surface)if(v>=h/j.components)throw std::runtime_error("2D bounds");
        for(auto v:j.solid)if(v>=h/j.components)throw std::runtime_error("3D bounds");
    }
    check(cuInit(0));
    CUdevice dev; check(cuDeviceGet(&dev,0));
    CUcontext ctx;check(cuDevicePrimaryCtxRetain(&ctx,dev));check(cuCtxSetCurrent(ctx));
    CUmodule mod;check(cuModuleLoad(&mod,argv[2]));
    CUfunction fn;check(cuModuleGetFunction(&fn,mod,"w6_material"));
    CUdeviceptr a,b,c;
    check(cuMemAlloc(&a,n*sizeof(Job)));check(cuMemAlloc(&b,h*2));check(cuMemAlloc(&c,n*1024));
    check(cuMemcpyHtoD(a,jobs.data(),n*sizeof(Job)));check(cuMemcpyHtoD(b,latent.data(),h*2));
    void* args[]={&a,&b,&c};check(cuLaunchKernel(fn,n,1,1,64,1,1,0,nullptr,args,nullptr));
    check(cuMemcpyDtoH(output.data(),c,n*1024));
    check(cuMemFree(c));check(cuMemFree(b));check(cuMemFree(a));check(cuModuleUnload(mod));
    check(cuCtxSetCurrent(nullptr));check(cuDevicePrimaryCtxRelease(dev));
    std::ofstream out(argv[3],std::ios::binary);
    out.exceptions(std::ios::badbit|std::ios::failbit);
    out.write(reinterpret_cast<char*>(&n),4);out.write(reinterpret_cast<char*>(&h),4);
    out.write(reinterpret_cast<char*>(jobs.data()),n*sizeof(Job));
    out.write(reinterpret_cast<char*>(latent.data()),h*2);
    out.write(reinterpret_cast<char*>(output.data()),n*1024);out.close();
    std::cout<<"CUDA replayed "<<n<<" DX12 jobs\n";
} catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
