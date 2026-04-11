#include <cfloat>
#include <cuda.h>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>

struct PageUpdateCmd {
    uint32_t macroIdx;
    uint32_t pageIndex;
};

extern "C" __global__ void update_page_table_kernel(
    uint32_t* pageTable,
    const PageUpdateCmd* commands,
    uint32_t count)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    
    pageTable[commands[i].macroIdx] = commands[i].pageIndex;
}