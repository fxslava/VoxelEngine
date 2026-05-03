#include <iostream>
#include <vector>
#include <iomanip>
#include <fstream>
#include <string>
#include <stdexcept>
#include <tuple>

#include <cuda_runtime.h>

#include "compute/cudaManager.h"
#include "compute/cuda/voxelEncoder.h"
#include "compute/cuda/voxelDecoder.h"
#include "topology_generators.h" 

#include <nvcomp/lz4.hpp>
#include <nvcomp/snappy.hpp>
#include <nvcomp/gdeflate.hpp> 

using namespace compute;

struct BenchmarkResult {
    std::string topology;
    uint32_t chunks;
    size_t voxels;
    float rawSizeMB;
    
    // CA Codec
    float ca_SizeMB; float ca_Ratio; float ca_EncTimeMs; float ca_EncBW_GBs; float ca_DecTimeMs; float ca_DecBW_GBs;
    // LZ4
    float lz4_SizeMB; float lz4_Ratio; float lz4_EncTimeMs; float lz4_EncBW_GBs; float lz4_DecTimeMs; float lz4_DecBW_GBs;
    // Snappy
    float snappy_SizeMB; float snappy_Ratio; float snappy_EncTimeMs; float snappy_EncBW_GBs; float snappy_DecTimeMs; float snappy_DecBW_GBs;
    // Gdeflate
    float gdeflate_SizeMB; float gdeflate_Ratio; float gdeflate_EncTimeMs; float gdeflate_EncBW_GBs; float gdeflate_DecTimeMs; float gdeflate_DecBW_GBs;
    // Cascade (CA + LZ4)
    float cascade_SizeMB; float cascade_Ratio; float cascade_EncTimeMs; float cascade_EncBW_GBs; float cascade_DecTimeMs; float cascade_DecBW_GBs;
};

float measureExecutionTime(CudaManager* cuda, std::function<void()> launchKernel, int iterations = 20) {
    CUevent start, stop;
    cuEventCreate(&start, CU_EVENT_DEFAULT);
    cuEventCreate(&stop, CU_EVENT_DEFAULT);

    cuEventRecord(start, cuda->getMainStream());
    for (int i = 0; i < iterations; ++i) {
        launchKernel();
    }
    cuEventRecord(stop, cuda->getMainStream());
    cuStreamSynchronize(cuda->getMainStream());

    float ms = 0;
    cuEventElapsedTime(&ms, start, stop);

    cuEventDestroy(start);
    cuEventDestroy(stop);

    return ms / iterations;
}

int main() {
    core::Logger::init();

    std::cout << "=========================================================\n";
    std::cout << "  VOXEL CODEC R&D PROFILER (CA vs LZ4 vs Snappy vs Gdeflate)\n";
    std::cout << "=========================================================\n\n";

    CudaManager cuda;
    if (!cuda.initialize()) {
        std::cerr << "Failed to initialize CUDA!" << std::endl;
        return -1;
    }

    cudaMemPoolProps poolProps = {};
    poolProps.allocType = cudaMemAllocationTypePinned;
    poolProps.handleTypes = cudaMemHandleTypeNone;
    poolProps.location.type = cudaMemLocationTypeDevice;
    poolProps.location.id = 0; 

    #ifndef cudaMemPoolCreateUsageHwDecompress
    #define cudaMemPoolCreateUsageHwDecompress 0x2
    #endif
    
    poolProps.usage = cudaMemPoolCreateUsageHwDecompress; 

    cudaMemPool_t hwDecompPool = nullptr;
    if (cudaMemPoolCreate(&hwDecompPool, &poolProps) == cudaSuccess) {
        std::cout << "[INFO] Memory pool created. Drivers will route to DE if applicable.\n";
    } else {
        std::cout << "[WARNING] Memory pool creation failed. Falling back to cuMemAlloc.\n";
        hwDecompPool = nullptr;
    }

    auto allocBuffer = [&](size_t size) -> CUdeviceptr {
        if (hwDecompPool) {
            void* p = nullptr;
            cudaError_t err = cudaMallocFromPoolAsync(&p, size, hwDecompPool, cuda.getMainStream());
            if (err != cudaSuccess) throw std::runtime_error("cudaMallocFromPoolAsync failed");
            cudaStreamSynchronize(cuda.getMainStream());
            return reinterpret_cast<CUdeviceptr>(p);
        } else {
            CUdeviceptr p;
            cuMemAlloc(&p, size);
            return p;
        }
    };

    auto freeBuffer = [&](CUdeviceptr p) {
        if (p == 0) return;
        if (hwDecompPool) {
            cudaFreeAsync(reinterpret_cast<void*>(p), cuda.getMainStream());
            cudaStreamSynchronize(cuda.getMainStream());
        } else {
            cuMemFree(p);
        }
    };

    std::vector<uint32_t> batchSizes = { 1, 16, 64, 256, 1024, 4096 };
    std::vector<std::string> topologies = { "Heightmap", "Complex (Sphere+Island)" };
    std::vector<BenchmarkResult> allResults;

    try {
        for (const auto& topoName : topologies) {
            std::cout << "\n>>> Sweeping Topology: " << topoName << " <<<\n";

            for (uint32_t chunks : batchSizes) {
                size_t totalVoxels = chunks * 32768ull;
                float rawSizeMB = totalVoxels / (1024.0f * 1024.0f);

                std::vector<uint8_t> h_densities(totalVoxels, 0);
                std::vector<std::vector<uint16_t>> h_seeds(chunks);

                for (uint32_t c = 0; c < chunks; ++c) {
                    std::vector<uint8_t> chunkData;
                    if (topoName == "Heightmap") {
                        test_utils::generateHeightmapChunk(c % 64, c / 64, chunkData, h_seeds[c]); 
                    } else {
                        test_utils::generateComplexTopologyChunk(chunkData, h_seeds[c]);
                    }
                    std::copy(chunkData.begin(), chunkData.end(), h_densities.begin() + c * 32768);
                }

                VoxelEncoder encoder;
                VoxelDecoder decoder;
                encoder.initialize(&cuda, chunks);
                decoder.initialize(&cuda);

                CUdeviceptr d_densities;
                cuMemAlloc(&d_densities, totalVoxels);
                encoder.uploadDensitiesAsync(d_densities, h_densities.data(), totalVoxels);
                encoder.uploadDataForTest(d_densities, h_seeds, chunks);

                encoder.executeKernelsForTest(d_densities, chunks, 0); 
                cuStreamSynchronize(cuda.getMainStream());

                float ca_encTime = measureExecutionTime(&cuda, [&]() {
                    encoder.executeKernelsForTest(d_densities, chunks, 0);
                });

                uint32_t compBytes = encoder.getCompressedSizeBytes();
                float ca_compMB = compBytes / (1024.0f * 1024.0f);
                float ca_ratio = (float)totalVoxels / compBytes;
                // ИСПРАВЛЕННАЯ МАТЕМАТИКА: (MB / 1024) = GB
                float ca_encGBs = (rawSizeMB / 1024.0f) / (ca_encTime / 1000.0f);

                CUdeviceptr d_bitstream = encoder.getBitstreamBufferPtr();
                CUdeviceptr d_outDensities;
                cuMemAlloc(&d_outDensities, totalVoxels);
                cuMemsetD8(d_outDensities, 0, totalVoxels);

                decoder.decodeBatchAsync(d_bitstream, d_outDensities, chunks); 
                cuStreamSynchronize(cuda.getMainStream());

                float ca_decTime = measureExecutionTime(&cuda, [&]() {
                    decoder.decodeBatchAsync(d_bitstream, d_outDensities, chunks);
                }, 50); 
                float ca_decGBs = (rawSizeMB / 1024.0f) / (ca_decTime / 1000.0f);

                BenchmarkResult res = {};
                res.topology = topoName; res.chunks = chunks; res.voxels = totalVoxels; res.rawSizeMB = rawSizeMB;
                res.ca_SizeMB = ca_compMB; res.ca_Ratio = ca_ratio; res.ca_EncTimeMs = ca_encTime; 
                res.ca_EncBW_GBs = ca_encGBs; res.ca_DecTimeMs = ca_decTime; res.ca_DecBW_GBs = ca_decGBs;

                std::cout << "  Chunks: " << std::setw(5) << chunks << " (" << rawSizeMB << " MB)\n";
                std::cout << std::fixed << std::setprecision(2);
                std::cout << "    [" << std::setw(12) << "CA Codec" << "] Size: " << std::setw(6) << res.ca_SizeMB 
                          << " MB | Ratio: " << std::setw(6) << res.ca_Ratio << "x | Enc: " << std::setw(5) << res.ca_EncTimeMs 
                          << " ms | Dec: " << std::setw(5) << res.ca_DecTimeMs << " ms (" << res.ca_DecBW_GBs << " GB/s)\n";

                auto runNvcompAlgo = [&](auto& manager, const std::string& name, float& sMB, float& r, float& eT, float& eBW, float& dT, float& dBW) {
                    nvcomp::CompressionConfig c_conf = manager.configure_compression(totalVoxels);
                    CUdeviceptr d_comp = allocBuffer(c_conf.max_compressed_buffer_size);

                    eT = measureExecutionTime(&cuda, [&](){
                        manager.compress(reinterpret_cast<const uint8_t*>(d_densities), reinterpret_cast<uint8_t*>(d_comp), c_conf);
                    });

                    size_t out_sz = manager.get_compressed_output_size(reinterpret_cast<uint8_t*>(d_comp));
                    sMB = out_sz / (1024.0f * 1024.0f);
                    r = (float)totalVoxels / out_sz;
                    eBW = (rawSizeMB / 1024.0f) / (eT / 1000.0f);

                    nvcomp::DecompressionConfig d_conf = manager.configure_decompression(reinterpret_cast<const uint8_t*>(d_comp));
                    CUdeviceptr d_decomp = allocBuffer(d_conf.decomp_data_size);

                    dT = measureExecutionTime(&cuda, [&](){
                        manager.decompress(reinterpret_cast<uint8_t*>(d_decomp), reinterpret_cast<const uint8_t*>(d_comp), d_conf);
                    });
                    dBW = (rawSizeMB / 1024.0f) / (dT / 1000.0f);

                    std::cout << "    [" << std::setw(12) << name << "] Size: " << std::setw(6) << sMB 
                              << " MB | Ratio: " << std::setw(6) << r << "x | Enc: " << std::setw(5) << eT 
                              << " ms | Dec: " << std::setw(5) << dT << " ms (" << dBW << " GB/s)\n";

                    freeBuffer(d_comp);
                    freeBuffer(d_decomp);
                };

                nvcomp::LZ4Manager lz4_manager(65536);
                runNvcompAlgo(lz4_manager, "LZ4", res.lz4_SizeMB, res.lz4_Ratio, res.lz4_EncTimeMs, res.lz4_EncBW_GBs, res.lz4_DecTimeMs, res.lz4_DecBW_GBs);

                nvcomp::SnappyManager snappy_manager(65536);
                runNvcompAlgo(snappy_manager, "Snappy", res.snappy_SizeMB, res.snappy_Ratio, res.snappy_EncTimeMs, res.snappy_EncBW_GBs, res.snappy_DecTimeMs, res.snappy_DecBW_GBs);

                nvcomp::GdeflateManager gdeflate_manager(65536);
                runNvcompAlgo(gdeflate_manager, "Gdeflate", res.gdeflate_SizeMB, res.gdeflate_Ratio, res.gdeflate_EncTimeMs, res.gdeflate_EncBW_GBs, res.gdeflate_DecTimeMs, res.gdeflate_DecBW_GBs);


                // --- 3. КАСКАДНОЕ СЖАТИЕ (CA Codec -> LZ4) ---
                size_t ca_sz = compBytes; 
                nvcomp::CompressionConfig c_conf = lz4_manager.configure_compression(ca_sz);
                CUdeviceptr d_cascade_comp = allocBuffer(c_conf.max_compressed_buffer_size);

                float cascade_enc_t = measureExecutionTime(&cuda, [&]() {
                    lz4_manager.compress(reinterpret_cast<const uint8_t*>(d_bitstream), reinterpret_cast<uint8_t*>(d_cascade_comp), c_conf);
                });

                size_t cascade_actual_sz = lz4_manager.get_compressed_output_size(reinterpret_cast<uint8_t*>(d_cascade_comp));
                nvcomp::DecompressionConfig d_conf = lz4_manager.configure_decompression(reinterpret_cast<const uint8_t*>(d_cascade_comp));
                CUdeviceptr d_cascade_decomp = allocBuffer(d_conf.decomp_data_size);

                float cascade_dec_t = measureExecutionTime(&cuda, [&]() {
                    lz4_manager.decompress(reinterpret_cast<uint8_t*>(d_cascade_decomp), reinterpret_cast<const uint8_t*>(d_cascade_comp), d_conf);
                });

                res.cascade_SizeMB = cascade_actual_sz / (1024.0f * 1024.0f);
                res.cascade_Ratio = (float)totalVoxels / cascade_actual_sz;
                res.cascade_EncTimeMs = ca_encTime + cascade_enc_t;
                res.cascade_DecTimeMs = ca_decTime + cascade_dec_t;
                res.cascade_EncBW_GBs = (rawSizeMB / 1024.0f) / (res.cascade_EncTimeMs / 1000.0f);
                res.cascade_DecBW_GBs = (rawSizeMB / 1024.0f) / (res.cascade_DecTimeMs / 1000.0f);

                std::cout << "    [" << std::setw(12) << "Cascade(Dual)" << "] Size: " << std::setw(6) << res.cascade_SizeMB 
                          << " MB | Ratio: " << std::setw(6) << res.cascade_Ratio << "x | Enc: " << std::setw(5) << res.cascade_EncTimeMs 
                          << " ms | Dec: " << std::setw(5) << res.cascade_DecTimeMs << " ms (" << res.cascade_DecBW_GBs << " GB/s)\n\n";

                freeBuffer(d_cascade_comp);
                freeBuffer(d_cascade_decomp);
                cuMemFree(d_densities);
                cuMemFree(d_outDensities);
                encoder.destroy();
                decoder.destroy();
                
                allResults.push_back(res);

                // Защита от OOM: принудительно возвращаем память пула системе
                if (hwDecompPool) {
                    size_t bytesToKeep = 0;
                    cudaMemPoolTrimTo(hwDecompPool, bytesToKeep);
                }
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "\n[CRITICAL RUNTIME ERROR]: " << e.what() << "\n";
    }

    if (hwDecompPool) cudaMemPoolDestroy(hwDecompPool);

    std::ofstream csv("benchmark_results.csv");
    csv << "Topology,Chunks,Voxels,RawSize_MB,"
        << "CA_SizeMB,CA_Ratio,CA_EncTime,CA_EncBW,CA_DecTime,CA_DecBW,"
        << "LZ4_SizeMB,LZ4_Ratio,LZ4_EncTime,LZ4_EncBW,LZ4_DecTime,LZ4_DecBW,"
        << "Snappy_SizeMB,Snappy_Ratio,Snappy_EncTime,Snappy_EncBW,Snappy_DecTime,Snappy_DecBW,"
        << "Gdeflate_SizeMB,Gdeflate_Ratio,Gdeflate_EncTime,Gdeflate_EncBW,Gdeflate_DecTime,Gdeflate_DecBW,"
        << "Cascade_SizeMB,Cascade_Ratio,Cascade_EncTime,Cascade_EncBW,Cascade_DecTime,Cascade_DecBW\n";
        
    for (const auto& r : allResults) {
        csv << r.topology << "," << r.chunks << "," << r.voxels << "," << r.rawSizeMB << ","
            << r.ca_SizeMB << "," << r.ca_Ratio << "," << r.ca_EncTimeMs << "," << r.ca_EncBW_GBs << "," << r.ca_DecTimeMs << "," << r.ca_DecBW_GBs << ","
            << r.lz4_SizeMB << "," << r.lz4_Ratio << "," << r.lz4_EncTimeMs << "," << r.lz4_EncBW_GBs << "," << r.lz4_DecTimeMs << "," << r.lz4_DecBW_GBs << ","
            << r.snappy_SizeMB << "," << r.snappy_Ratio << "," << r.snappy_EncTimeMs << "," << r.snappy_EncBW_GBs << "," << r.snappy_DecTimeMs << "," << r.snappy_DecBW_GBs << ","
            << r.gdeflate_SizeMB << "," << r.gdeflate_Ratio << "," << r.gdeflate_EncTimeMs << "," << r.gdeflate_EncBW_GBs << "," << r.gdeflate_DecTimeMs << "," << r.gdeflate_DecBW_GBs << ","
            << r.cascade_SizeMB << "," << r.cascade_Ratio << "," << r.cascade_EncTimeMs << "," << r.cascade_EncBW_GBs << "," << r.cascade_DecTimeMs << "," << r.cascade_DecBW_GBs << "\n";
    }
    csv.close();

    std::cout << "\n[INFO] Profiling complete! Results saved to 'benchmark_results.csv'.\n";
    return 0;
}