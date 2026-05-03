#include <iostream>
#include <vector>
#include <iomanip>
#include <fstream>
#include <string>
#include <stdexcept>

#include <cuda_runtime.h>

#include "compute/cudaManager.h"
#include "compute/cuda/voxelEncoder.h"
#include "compute/cuda/voxelDecoder.h"
#include "topology_generators.h" 

#include <nvcomp/lz4.hpp>

using namespace compute;

struct BenchmarkResult {
    std::string topology;
    uint32_t chunks;
    size_t voxels;
    float rawSizeMB;
    
    // CA Codec
    float compressedSizeMB;
    float ratio;
    float encodeTimeMs;
    float encodeBandwidth;
    float decodeTimeMs;
    float decodeBandwidth;
    
    // nvCOMP 
    float nvcomp_SizeMB;
    float nvcomp_Ratio;
    float nvcomp_EncTimeMs;
    float nvcomp_EncBandwidth;
    float nvcomp_DecTimeMs;
    float nvcomp_DecBandwidth;

    // Cascade
    float cascade_SizeMB;
    float cascade_Ratio;
    float cascade_EncTimeMs;
    float cascade_EncBandwidth;
    float cascade_DecTimeMs;
    float cascade_DecBandwidth;
};

// Функция для замера времени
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
    std::cout << "         VOXEL CODEC R&D PROFILER (Release Mode)         \n";
    std::cout << "=========================================================\n\n";

    CudaManager cuda;
    if (!cuda.initialize()) {
        std::cerr << "Failed to initialize CUDA!" << std::endl;
        return -1;
    }

    // =======================================================================
    // ИНИЦИАЛИЗАЦИЯ ПУЛА ПАМЯТИ ДЛЯ BLACKWELL DE (HW DECOMPRESSION)
    // =======================================================================
    cudaMemPoolProps poolProps = {};
    poolProps.allocType = cudaMemAllocationTypePinned;
    poolProps.handleTypes = cudaMemHandleTypeNone;
    poolProps.location.type = cudaMemLocationTypeDevice;
    poolProps.location.id = 0; 

    // Защита макроса на случай, если старый SDK (этот вариант рабочий!)
    #ifndef cudaMemPoolCreateUsageHwDecompress
    #define cudaMemPoolCreateUsageHwDecompress 0x2
    #endif
    
    poolProps.usage = cudaMemPoolCreateUsageHwDecompress; 

    cudaMemPool_t hwDecompPool = nullptr;
    if (cudaMemPoolCreate(&hwDecompPool, &poolProps) == cudaSuccess) {
        std::cout << "[INFO] Hardware DE pool initialized successfully! Blackwell is READY.\n";
    } else {
        std::cout << "[WARNING] HW DE pool creation failed. Falling back to SM-based decompression.\n";
        hwDecompPool = nullptr;
    }

    // Безопасные аллокаторы
    auto allocBuffer = [&](size_t size) -> CUdeviceptr {
        if (hwDecompPool) {
            void* p = nullptr;
            cudaError_t err = cudaMallocFromPoolAsync(&p, size, hwDecompPool, cuda.getMainStream());
            if (err != cudaSuccess) {
                throw std::runtime_error("cudaMallocFromPoolAsync failed: " + std::string(cudaGetErrorString(err)));
            }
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

                // --- 1. ПРОФИЛИРОВАНИЕ ЭНКОДЕРА ---
                encoder.executeKernelsForTest(d_densities, chunks, 0); 
                cuStreamSynchronize(cuda.getMainStream());

                float encTime = measureExecutionTime(&cuda, [&]() {
                    encoder.executeKernelsForTest(d_densities, chunks, 0);
                });

                uint32_t compBytes = encoder.getCompressedSizeBytes();
                float compMB = compBytes / (1024.0f * 1024.0f);
                float ratio = (float)totalVoxels / compBytes;
                float encGBs = (totalVoxels / (1024.0f * 1024.0f * 1024.0f)) / (encTime / 1000.0f);

                // --- 2. ПРОФИЛИРОВАНИЕ ДЕКОДЕРА ---
                CUdeviceptr d_bitstream = encoder.getBitstreamBufferPtr();
                CUdeviceptr d_outDensities;
                cuMemAlloc(&d_outDensities, totalVoxels);
                cuMemsetD8(d_outDensities, 0, totalVoxels);

                decoder.decodeBatchAsync(d_bitstream, d_outDensities, chunks); 
                cuStreamSynchronize(cuda.getMainStream());

                float decTime = measureExecutionTime(&cuda, [&]() {
                    decoder.decodeBatchAsync(d_bitstream, d_outDensities, chunks);
                }, 50); 

                float decGBs = (totalVoxels / (1024.0f * 1024.0f * 1024.0f)) / (decTime / 1000.0f);

                // =======================================================================
                // 3. ПРОФИЛИРОВАНИЕ КОНКУРЕНТА (nvCOMP GPU LZ4)
                // =======================================================================
                // Используем правильный конструктор
                nvcomp::LZ4Manager nvcomp_manager(65536);

                nvcomp::CompressionConfig comp_config = nvcomp_manager.configure_compression(totalVoxels);
                CUdeviceptr d_nvcomp_compressed = allocBuffer(comp_config.max_compressed_buffer_size);

                float nvcomp_enc_time = measureExecutionTime(&cuda, [&]() {
                    nvcomp_manager.compress(
                        reinterpret_cast<const uint8_t*>(d_densities),        
                        reinterpret_cast<uint8_t*>(d_nvcomp_compressed),      
                        comp_config
                    );
                });

                size_t h_nvcomp_actual_size = nvcomp_manager.get_compressed_output_size(
                    reinterpret_cast<uint8_t*>(d_nvcomp_compressed)
                );

                nvcomp::DecompressionConfig decomp_config = nvcomp_manager.configure_decompression(
                    reinterpret_cast<const uint8_t*>(d_nvcomp_compressed)
                );
                
                CUdeviceptr d_nvcomp_decompressed = allocBuffer(decomp_config.decomp_data_size);

                float nvcomp_dec_time = measureExecutionTime(&cuda, [&]() {
                    nvcomp_manager.decompress(
                        reinterpret_cast<uint8_t*>(d_nvcomp_decompressed),   
                        reinterpret_cast<const uint8_t*>(d_nvcomp_compressed),
                        decomp_config                                         
                    );
                });

                float nvcomp_compMB = h_nvcomp_actual_size / (1024.0f * 1024.0f);
                float nvcomp_ratio = (float)totalVoxels / h_nvcomp_actual_size;
                float nvcomp_encGBs = (totalVoxels / (1024.0f * 1024.0f * 1024.0f)) / (nvcomp_enc_time / 1000.0f);
                float nvcomp_decGBs = (totalVoxels / (1024.0f * 1024.0f * 1024.0f)) / (nvcomp_dec_time / 1000.0f);

                // =======================================================================
                // 4. ЭКСПЕРИМЕНТ: КАСКАДНОЕ СЖАТИЕ (CA Codec -> nvCOMP LZ4)
                // =======================================================================
                // Берем сжатые данные напрямую из твоего энкодера, без копирования
                size_t ca_compressed_size = compBytes; 
                nvcomp::CompressionConfig cascade_comp_config = nvcomp_manager.configure_compression(ca_compressed_size);
                CUdeviceptr d_cascade_compressed = allocBuffer(cascade_comp_config.max_compressed_buffer_size);

                float cascade_lz4_enc_time = measureExecutionTime(&cuda, [&]() {
                    nvcomp_manager.compress(
                        reinterpret_cast<const uint8_t*>(d_bitstream), 
                        reinterpret_cast<uint8_t*>(d_cascade_compressed),
                        cascade_comp_config
                    );
                });

                size_t h_cascade_actual_size = nvcomp_manager.get_compressed_output_size(
                    reinterpret_cast<uint8_t*>(d_cascade_compressed)
                );

                nvcomp::DecompressionConfig cascade_decomp_config = nvcomp_manager.configure_decompression(
                    reinterpret_cast<const uint8_t*>(d_cascade_compressed)
                );
                
                CUdeviceptr d_cascade_decompressed = allocBuffer(cascade_decomp_config.decomp_data_size);

                float cascade_lz4_dec_time = measureExecutionTime(&cuda, [&]() {
                    nvcomp_manager.decompress(
                        reinterpret_cast<uint8_t*>(d_cascade_decompressed),
                        reinterpret_cast<const uint8_t*>(d_cascade_compressed),
                        cascade_decomp_config
                    );
                });

                float cascade_compMB = h_cascade_actual_size / (1024.0f * 1024.0f);
                float cascade_ratio = (float)totalVoxels / h_cascade_actual_size;
                float cascade_total_enc_time = encTime + cascade_lz4_enc_time;
                float cascade_total_dec_time = decTime + cascade_lz4_dec_time;
                float cascade_encGBs = (totalVoxels / (1024.0f * 1024.0f * 1024.0f)) / (cascade_total_enc_time / 1000.0f);
                float cascade_decGBs = (totalVoxels / (1024.0f * 1024.0f * 1024.0f)) / (cascade_total_dec_time / 1000.0f);

                // --- СОХРАНЯЕМ РЕЗУЛЬТАТ В ВЕКТОР ---
                allResults.push_back({ 
                    topoName, chunks, totalVoxels, rawSizeMB, 
                    compMB, ratio, encTime, encGBs, decTime, decGBs,
                    nvcomp_compMB, nvcomp_ratio, nvcomp_enc_time, nvcomp_encGBs, nvcomp_dec_time, nvcomp_decGBs,
                    cascade_compMB, cascade_ratio, cascade_total_enc_time, cascade_encGBs, cascade_total_dec_time, cascade_decGBs
                });

                std::cout << std::fixed << std::setprecision(2);
                std::cout << "  Chunks: " << std::setw(5) << chunks << " (" << rawSizeMB << " MB)\n"
                          << "    [CA Codec    ] Size: " << std::setw(6) << compMB << " MB | Ratio: " << std::setw(6) << ratio << "x | Enc: " << std::setw(5) << encTime << " ms | Dec: " << std::setw(5) << decTime << " ms (" << decGBs << " GB/s)\n"
                          << "    [nvCOMP LZ4  ] Size: " << std::setw(6) << nvcomp_compMB << " MB | Ratio: " << std::setw(6) << nvcomp_ratio << "x | Enc: " << std::setw(5) << nvcomp_enc_time << " ms | Dec: " << std::setw(5) << nvcomp_dec_time << " ms (" << nvcomp_decGBs << " GB/s)\n"
                          << "    [Cascade Dual] Size: " << std::setw(6) << cascade_compMB << " MB | Ratio: " << std::setw(6) << cascade_ratio << "x | Enc: " << std::setw(5) << cascade_total_enc_time << " ms | Dec: " << std::setw(5) << cascade_total_dec_time << " ms (" << cascade_decGBs << " GB/s)\n\n";

                // Строго безопасная очистка (двойного free больше не будет)
                freeBuffer(d_nvcomp_compressed);
                freeBuffer(d_nvcomp_decompressed);
                freeBuffer(d_cascade_compressed);
                freeBuffer(d_cascade_decompressed);
                cuMemFree(d_densities);
                cuMemFree(d_outDensities);
                encoder.destroy();
                decoder.destroy();
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "\n[CRITICAL RUNTIME ERROR]: " << e.what() << "\n";
    }

    if (hwDecompPool) cudaMemPoolDestroy(hwDecompPool);

    // --- ЭКСПОРТ В CSV ---
    std::ofstream csv("benchmark_results.csv");
    csv << "Topology,Chunks,Voxels,RawSize_MB,"
        << "CA_Compressed_MB,CA_Ratio,CA_EncTime_ms,CA_EncBW_GBs,CA_DecTime_ms,CA_DecBW_GBs,"
        << "LZ4_Compressed_MB,LZ4_Ratio,LZ4_EncTime_ms,LZ4_EncBW_GBs,LZ4_DecTime_ms,LZ4_DecBW_GBs,"
        << "Cascade_Compressed_MB,Cascade_Ratio,Cascade_EncTime_ms,Cascade_EncBW_GBs,Cascade_DecTime_ms,Cascade_DecBW_GBs\n";
        
    for (const auto& res : allResults) {
        csv << res.topology << "," << res.chunks << "," << res.voxels << "," << res.rawSizeMB << ","
            << res.compressedSizeMB << "," << res.ratio << "," << res.encodeTimeMs << "," << res.encodeBandwidth << ","
            << res.decodeTimeMs << "," << res.decodeBandwidth << ","
            << res.nvcomp_SizeMB << "," << res.nvcomp_Ratio << "," << res.nvcomp_EncTimeMs << "," << res.nvcomp_EncBandwidth << ","
            << res.nvcomp_DecTimeMs << "," << res.nvcomp_DecBandwidth << ","
            << res.cascade_SizeMB << "," << res.cascade_Ratio << "," << res.cascade_EncTimeMs << "," << res.cascade_EncBandwidth << ","
            << res.cascade_DecTimeMs << "," << res.cascade_DecBandwidth << "\n";
    }
    csv.close();

    std::cout << "\n[INFO] Profiling complete! Results saved to 'benchmark_results.csv'.\n";
    return 0;
}