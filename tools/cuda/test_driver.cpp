// Test-only Driver API stand-in. Load only in an isolated test process.
#include <cstdint>
#include <cstdlib>
#include <cstring>
#define __global__
struct Dim { unsigned x; };
static Dim blockIdx, blockDim, threadIdx;
#include "strict_f64.cu"
using Ptr = std::uint64_t;
extern "C" {
int cuInit(unsigned) { return 0; }
int cuDeviceGet(int *d,int) { *d=0; return 0; }
int cuCtxCreate_v2(void **p,unsigned,int) { *p=nullptr; return 0; }
int cuModuleLoad(void **p,const char*) { *p=nullptr; return 0; }
int cuModuleGetFunction(void **p,void*,const char *name) {
    *p=const_cast<char*>(name); return 0;
}
int cuMemAlloc_v2(Ptr *p,std::size_t size) {
    *p=reinterpret_cast<Ptr>(std::malloc(size)); return *p ? 0 : 2;
}
int cuMemcpyHtoD_v2(Ptr dst,const void *src,std::size_t n) {
    std::memcpy(reinterpret_cast<void*>(dst),src,n); return 0;
}
int cuMemcpyDtoH_v2(void *dst,Ptr src,std::size_t n) {
    std::memcpy(dst,reinterpret_cast<void*>(src),n); return 0;
}
int cuLaunchKernel(void *kernel,unsigned grid,unsigned,unsigned,unsigned block,unsigned,unsigned,
                   unsigned,void*,void **args,void**) {
    auto u=[&](int i){return *static_cast<unsigned*>(args[i]);};
    auto p=[&](int i){return reinterpret_cast<double*>(*static_cast<Ptr*>(args[i]));};
    auto name=static_cast<char*>(kernel);
    blockDim.x=block;
    for (blockIdx.x=0;blockIdx.x<grid;++blockIdx.x)
        for (threadIdx.x=0;threadIdx.x<block;++threadIdx.x) {
            if (!std::strcmp(name,"mn19_sum")) mn19_sum(u(0),p(1),p(2));
            else if (!std::strcmp(name,"mn19_matmul")) mn19_matmul(u(0),u(1),u(2),p(3),p(4),p(5));
            else if (!std::strcmp(name,"mn19_element")) mn19_element(u(0),u(1),p(2),p(3),p(4));
            else return 1;
        }
    return 0;
}
int cuCtxSynchronize() { return std::getenv("MN_TEST_SYNC_FAIL") ? 700 : 0; }
int cuMemFree_v2(Ptr p) { std::free(reinterpret_cast<void*>(p)); return 0; }
int cuModuleUnload(void*) { return 0; }
int cuCtxDestroy_v2(void*) { return 0; }
}
