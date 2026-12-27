#pragma once
#include "compute/svo/wave41Trace.h"
#include <cuda.h>

// ISOLITH_PAGE_TRACE. slot = resource class, x = CUresult, y = call site.
// revision counts submitted payload bytes for copies (including kernel copies)
// or CPU microseconds inside the original CUDA call for waits and queries.
// Async waits enqueue an ordering constraint. They do not measure GPU stall time.
namespace compute::traffic {
enum Resource : uint32_t { Density = 1, Mesh, Table, Staging, Interop };

inline CUresult submit(const char* event, Resource resource, int site,
                       uint64_t bytes, CUresult status) {
    if (svo::wave41Tracing())
        svo::tracePage(event, {0, int(status), site, 0}, resource,
                       status == CUDA_SUCCESS ? bytes : 0);
    return status;
}

inline CUresult h2d(Resource r, int site, CUdeviceptr dst, const void* src,
                    size_t bytes, CUstream stream) {
    return submit("cudaH2D", r, site, bytes, cuMemcpyHtoDAsync(dst, src, bytes, stream));
}

inline CUresult d2h(Resource r, int site, void* dst, CUdeviceptr src,
                    size_t bytes, CUstream stream) {
    return submit("cudaD2H", r, site, bytes, cuMemcpyDtoHAsync(dst, src, bytes, stream));
}

inline CUresult d2d(Resource r, int site, CUdeviceptr dst, CUdeviceptr src,
                    size_t bytes, CUstream stream) {
    return submit("cudaD2D", r, site, bytes, cuMemcpyDtoDAsync(dst, src, bytes, stream));
}

// The kernel wrapper exposes no CUresult. Count logical payload requested,
// separately from successful API copies and from internal scan traffic.
inline void kernelCopy(Resource r, int site, uint64_t bytes) {
    if (svo::wave41Tracing())
        svo::tracePage("cudaKernelD2D", {0, 0, site, 0}, r, bytes);
}

template<class Call>
inline CUresult timed(const char* event, Resource r, int site, Call call) {
    if (!svo::wave41Tracing()) return call();
    const auto start = svo::wave41Micros();
    const auto status = call();
    svo::tracePage(event, {0, int(status), site, 0}, r, svo::wave41Micros() - start);
    return status;
}

inline CUresult poll(Resource r, int site, CUevent event) {
    return timed("cudaEventPoll", r, site, [=]{ return cuEventQuery(event); });
}

inline CUresult eventSync(Resource r, int site, CUevent event) {
    return timed("cudaEventSync", r, site, [=]{ return cuEventSynchronize(event); });
}

inline CUresult streamSync(Resource r, int site, CUstream stream) {
    return timed("cudaStreamSync", r, site, [=]{ return cuStreamSynchronize(stream); });
}

inline CUresult contextSync(Resource r, int site) {
    return timed("cudaContextSync", r, site, []{ return cuCtxSynchronize(); });
}

inline CUresult wait(Resource r, int site, CUstream stream, CUevent event, unsigned flags) {
    return timed("cudaStreamWait", r, site, [=]{ return cuStreamWaitEvent(stream, event, flags); });
}

inline CUresult fence(Resource r, int site, const CUexternalSemaphore* semaphores,
                      const CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS* params,
                      unsigned count, CUstream stream) {
    return timed("cudaFenceWait", r, site, [=]{
        return cuWaitExternalSemaphoresAsync(semaphores, params, count, stream);
    });
}
}
