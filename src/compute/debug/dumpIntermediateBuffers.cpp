#include "dumpIntermediateBuffers.h"
#include "compute/svo/voxelRenderManager.h"
#include <cuda.h>
#include <cmath>
#include <algorithm>
#include <iostream>
#include <vector>
#include <fstream>

namespace cuda {

namespace {
    // =======================================================================
    // DRY Helper: Сохраняет сырой RGB (8 бит на канал) массив в BMP файл.
    // Берет на себя всю работу с заголовками, паддингами и переворотом Y.
    // =======================================================================
    void saveBMP(const std::string& filename, uint32_t width, uint32_t height, const std::vector<uint8_t>& rgbData) {
        uint32_t rowStride = width * 3;
        uint32_t padding = (4 - (rowStride % 4)) % 4;
        uint32_t paddedRowSize = rowStride + padding;
        uint32_t dataSize = paddedRowSize * height;
        uint32_t fileSize = 54 + dataSize; 

        std::vector<uint8_t> bmpData(fileSize, 0);

        // --- Заголовки (BITMAPFILEHEADER & BITMAPINFOHEADER) ---
        bmpData[0] = 'B'; bmpData[1] = 'M';
        *reinterpret_cast<uint32_t*>(&bmpData[2]) = fileSize;
        *reinterpret_cast<uint32_t*>(&bmpData[10]) = 54; 
        *reinterpret_cast<uint32_t*>(&bmpData[14]) = 40; 
        *reinterpret_cast<uint32_t*>(&bmpData[18]) = width;
        *reinterpret_cast<uint32_t*>(&bmpData[22]) = height;
        *reinterpret_cast<uint16_t*>(&bmpData[26]) = 1;  
        *reinterpret_cast<uint16_t*>(&bmpData[28]) = 24; 

        // --- Запись пикселей (переворот Y, конвертация RGB -> BGR) ---
        uint8_t* pixelData = &bmpData[54];
        for (uint32_t y = 0; y < height; ++y) {
            uint32_t bmpY = height - 1 - y;
            uint8_t* rowPtr = pixelData + bmpY * paddedRowSize;
            const uint8_t* srcRow = rgbData.data() + y * width * 3;
            
            for (uint32_t x = 0; x < width; ++x) {
                rowPtr[x * 3 + 0] = srcRow[x * 3 + 2]; // B
                rowPtr[x * 3 + 1] = srcRow[x * 3 + 1]; // G
                rowPtr[x * 3 + 2] = srcRow[x * 3 + 0]; // R
            }
        }

        // --- Сброс на диск ---
        std::ofstream file(filename, std::ios::binary);
        if (file) {
            file.write(reinterpret_cast<char*>(bmpData.data()), bmpData.size());
        } else {
            std::cerr << "[Debug] Failed to create file: " << filename << "\n";
        }
    }
}

    void dumpFloatArrayToBMP(CUarray array, uint32_t width, uint32_t height, int numChannels, const std::string& filename) {
        if (numChannels < 1 || numChannels > 4) {
            std::cerr << "[Debug] Invalid number of channels (" << numChannels << "). Supported: 1-4.\n";
            return;
        }

        size_t pixelSize = numChannels * sizeof(float); 
        std::vector<float> cpuData(width * height * numChannels);

        CUDA_MEMCPY2D copyDesc = {};
        copyDesc.srcMemoryType = CU_MEMORYTYPE_ARRAY;
        copyDesc.srcArray = array;
        copyDesc.dstMemoryType = CU_MEMORYTYPE_HOST;
        copyDesc.dstHost = cpuData.data();
        copyDesc.dstPitch = width * pixelSize;
        copyDesc.WidthInBytes = width * pixelSize;
        copyDesc.Height = height;

        if (cuMemcpy2D(&copyDesc) != CUDA_SUCCESS) {
            std::cerr << "[Debug] Failed to copy CUarray to host memory.\n";
            return;
        }

        std::vector<uint8_t> rgbData(width * height * 3);
        for (uint32_t i = 0; i < width * height; ++i) {
            uint32_t baseIdx = i * numChannels;
            uint8_t r = 0, g = 0, b = 0;

            if (numChannels == 1) {
                uint8_t val = static_cast<uint8_t>(std::clamp(cpuData[baseIdx], 0.0f, 1.0f) * 255.0f);
                r = g = b = val;
            } else {
                r = static_cast<uint8_t>(std::clamp(cpuData[baseIdx], 0.0f, 1.0f) * 255.0f);
                if (numChannels >= 2) g = static_cast<uint8_t>(std::clamp(cpuData[baseIdx + 1], 0.0f, 1.0f) * 255.0f);
                if (numChannels >= 3) b = static_cast<uint8_t>(std::clamp(cpuData[baseIdx + 2], 0.0f, 1.0f) * 255.0f);
            }

            rgbData[i * 3 + 0] = r;
            rgbData[i * 3 + 1] = g;
            rgbData[i * 3 + 2] = b;
        }

        saveBMP(filename, width, height, rgbData);
        std::cout << "[Debug] Saved texture to " << filename << " (" << width << "x" << height << ", " << numChannels << "ch)\n";
    }

    void dumpIsActiveToBMPSlices(CUdeviceptr d_buf, uint32_t gridX, uint32_t gridY, uint32_t gridZ, const std::string& prefix) {
        size_t totalChunks = (size_t)gridX * gridY * gridZ;
        std::vector<uint8_t> h_buf(totalChunks);

        if (cuMemcpyDtoH(h_buf.data(), d_buf, totalChunks * sizeof(uint8_t)) != CUDA_SUCCESS) {
            std::cerr << "[Debug] Failed to copy m_isActiveBuf to host.\n";
            return;
        }

        for (uint32_t y = 0; y < gridY; ++y) {
            std::vector<uint8_t> rgbData(gridX * gridZ * 3);
            
            for (uint32_t z = 0; z < gridZ; ++z) {
                for (uint32_t x = 0; x < gridX; ++x) {
                    uint32_t idx = (y * gridX * gridZ) + (z * gridX) + x;
                    uint8_t isActive = h_buf[idx];

                    uint32_t outIdx = (z * gridX + x) * 3;
                    
                    uint8_t r = 0, g = 0, b = 0;
                    if (isActive == 1) {
                        // Поверхность (Surface) - Неоновый Зеленый
                        r = 50; g = 255; b = 50;
                    } else if (isActive == 2) {
                        // Монолит (Solid) - Синий
                        r = 50; g = 50; b = 255;
                    } else if (isActive == 3) {
                        // Фолбак на карту высот - Красный
                        r = 255; g = 50; b = 50;
                    }

                    rgbData[outIdx + 0] = r;
                    rgbData[outIdx + 1] = g;
                    rgbData[outIdx + 2] = b;
                }
            }

            std::string filename = prefix + "_" + (y < 10 ? "0" : "") + std::to_string(y) + ".bmp";
            saveBMP(filename, gridX, gridZ, rgbData);
        }

        std::cout << "[Debug] Successfully saved " << gridY << " slices to " << prefix << "_*.bmp\n";
    }

    void dumpChunkToBMPSlices(CUdeviceptr d_chunkDensity, const std::string& prefix) {
        constexpr uint32_t DIM = 32;
        constexpr size_t bytes = DIM * DIM * DIM * sizeof(uint8_t);
        std::vector<uint8_t> h_density(bytes);

        if (cuMemcpyDtoH(h_density.data(), d_chunkDensity, bytes) != CUDA_SUCCESS) {
            std::cerr << "[Debug] Failed to copy chunk density to host.\n";
            return;
        }

        for (uint32_t y = 0; y < DIM; ++y) {
            std::vector<uint8_t> rgbData(DIM * DIM * 3);
            for (uint32_t z = 0; z < DIM; ++z) {
                for (uint32_t x = 0; x < DIM; ++x) {
                    // Раскладка SVO: [Y][Z][X]
                    uint32_t idx = y * (DIM * DIM) + z * DIM + x;
                    uint8_t val = h_density[idx];
                    
                    uint32_t outIdx = (z * DIM + x) * 3;
                    rgbData[outIdx + 0] = val; // R
                    rgbData[outIdx + 1] = val; // G
                    rgbData[outIdx + 2] = val; // B
                }
            }
            std::string filename = prefix + "_" + (y < 10 ? "0" : "") + std::to_string(y) + ".bmp";
            saveBMP(filename, DIM, DIM, rgbData);
        }
        std::cout << "[Debug] Saved chunk to " << prefix << "_*.bmp (" << DIM << " slices)\n";
    }

	void dumpVoxelLayerToBMP(const compute::svo::SvoManager* svo, uint32_t voxelY, const std::string& filename, uint32_t lod) {
        if (!svo || !svo->getHostPageTable()) {
            std::cerr << "[Debug] SvoManager is null or page table is not initialized.\n";
            return;
        }

        if (lod >= compute::svo::SVO_MAX_LODS) {
            std::cerr << "[Debug] Invalid LOD level requested.\n";
            return;
        }

        // Получаем размерность чанка для запрошенного LOD (32, 16 или 8)
        uint32_t lodDim = compute::svo::SVO_LOD_DIM[lod];
        uint32_t lodPageBytes = compute::svo::getLodPageBytes(lod);

        uint32_t gridX = svo->getGridX();
        uint32_t gridY = svo->getGridY();
        uint32_t gridZ = svo->getGridZ();

        uint32_t width = gridX * lodDim;
        uint32_t depth = gridZ * lodDim;

        // Определяем индексы (масштабируем voxelY относительно выбранного LOD)
        uint32_t cy = voxelY / lodDim; 
        uint32_t ly = voxelY % lodDim; 

        if (cy >= gridY) {
            std::cerr << "[Debug] voxelY (" << voxelY << ") is out of bounds for LOD " << lod << ".\n";
            return;
        }

        std::vector<uint8_t> rgbData(width * depth * 3, 0);

        const uint32_t* hostTable = svo->getHostPageTable();
        CUdeviceptr voxelPool = svo->getVoxelPool(lod); // ЯВНО берем нужный LOD

        std::vector<uint8_t> tempChunk(lodPageBytes);
        uint32_t chunksDownloaded = 0;
        uint32_t solidChunksInferred = 0;

        for (uint32_t cz = 0; cz < gridZ; ++cz) {
            for (uint32_t cx = 0; cx < gridX; ++cx) {
                uint32_t macroIdx = (cy * gridX * gridZ) + (cz * gridX) + cx;
                uint32_t pageIndex = hostTable[macroIdx];

                if (pageIndex == compute::svo::SVO_PAGE_EMPTY) {
                    continue;
                } 
                else if (pageIndex == compute::svo::SVO_PAGE_SOLID) {
                    solidChunksInferred++;
                    for (uint32_t lz = 0; lz < lodDim; ++lz) {
                        for (uint32_t lx = 0; lx < lodDim; ++lx) {
                            uint32_t globalX = cx * lodDim + lx;
                            uint32_t globalZ = cz * lodDim + lz;
                            uint32_t imgIdx = (globalZ * width + globalX) * 3;

                            rgbData[imgIdx + 0] = 255;
                            rgbData[imgIdx + 1] = 255;
                            rgbData[imgIdx + 2] = 255;
                        }
                    }
                }
                else if (pageIndex == compute::svo::SVO_PAGE_FALLBACK) {
                    solidChunksInferred++;
                    for (uint32_t lz = 0; lz < lodDim; ++lz) {
                        for (uint32_t lx = 0; lx < lodDim; ++lx) {
                            uint32_t globalX = cx * lodDim + lx;
                            uint32_t globalZ = cz * lodDim + lz;
                            uint32_t imgIdx = (globalZ * width + globalX) * 3;

                            rgbData[imgIdx + 0] = 127;
                            rgbData[imgIdx + 1] = 255;
                            rgbData[imgIdx + 2] = 127;
                        }
                    }
                }
                else {
                    CUdeviceptr chunkPtr = voxelPool + pageIndex * lodPageBytes;
                    
                    if (cuMemcpyDtoH(tempChunk.data(), chunkPtr, lodPageBytes) == CUDA_SUCCESS) {
                        chunksDownloaded++;

                        for (uint32_t lz = 0; lz < lodDim; ++lz) {
                            for (uint32_t lx = 0; lx < lodDim; ++lx) {
                                // Раскладка SVO чанка: [ly][lz][lx]
                                uint8_t val = tempChunk[(ly * lodDim * lodDim) + (lz * lodDim) + lx];
                                
                                uint32_t globalX = cx * lodDim + lx;
                                uint32_t globalZ = cz * lodDim + lz;
                                uint32_t imgIdx = (globalZ * width + globalX) * 3;

                                rgbData[imgIdx + 0] = val; 
                                rgbData[imgIdx + 1] = val; 
                                rgbData[imgIdx + 2] = val; 
                            }
                        }
                    }
                }
            }
        }

        saveBMP(filename, width, depth, rgbData);
        std::cout << "[Debug] Saved SVO LOD " << lod << " layer " << voxelY << " to " << filename 
                  << " (" << width << "x" << depth << "). Surface chunks: " << chunksDownloaded 
                  << ", Solid chunks: " << solidChunksInferred << "\n";
    }


    void dumpRenderInstancesToCSV(const compute::render::VoxelRenderManager* renderMgr, uint32_t lod, const std::string& prefix, uint32_t maxVoxelsToDump) {
        if (!renderMgr) {
            std::cerr << "[Debug] VoxelRenderManager is null.\n";
            return;
        }

        // Получаем тайлы (они общие для всех LOD)
        CUdeviceptr d_tileArgs  = renderMgr->getTileIndirectArgs();
        CUdeviceptr d_tileInst  = renderMgr->getTileInstanceBuf();
        
        // Получаем воксели для конкретного LOD-а
        // Убедитесь, что геттеры getShellIndirectArgs(lod) и getShellInstanceBuf(lod) существуют в VoxelRenderManager!
        CUdeviceptr d_shellArgs = renderMgr->getShellIndirectArgs(lod);
        CUdeviceptr d_shellInst = renderMgr->getShellInstanceBuf(lod);

        if (!d_tileArgs || !d_shellArgs) {
            std::cerr << "[Debug] Render buffers are not initialized.\n";
            return;
        }

        // Читаем аргументы
        uint32_t tileArgs[4] = {0};
        uint32_t shellArgs[4] = {0};

        CUDA_CHECK(cuMemcpyDtoH(tileArgs, d_tileArgs, sizeof(tileArgs)));
        CUDA_CHECK(cuMemcpyDtoH(shellArgs, d_shellArgs, sizeof(shellArgs)));

        uint32_t tileCount = tileArgs[1];
        uint32_t shellCount = shellArgs[1];

        // ---------------------------------------------------------
        // 1. ДАМП ТАЙЛОВ КАРТЫ ВЫСОТ (X, Z) - Только для LOD 0
        // ---------------------------------------------------------
        if (lod == 0 && tileCount > 0) {
            std::string tileFilename = prefix + "_tiles.csv";
            std::ofstream outTiles(tileFilename);
            
            if (outTiles) {
                outTiles << "X,Z\n"; 
                
                std::vector<uint32_t> tiles(tileCount);
                CUDA_CHECK(cuMemcpyDtoH(tiles.data(), d_tileInst, tileCount * sizeof(uint32_t)));

                for (uint32_t i = 0; i < tileCount; ++i) {
                    uint32_t packed = tiles[i];
                    uint32_t tx = packed & 0xFFFF;
                    uint32_t tz = (packed >> 16) & 0xFFFF;
                    outTiles << tx << "," << tz << "\n";
                }
                outTiles.close();
                std::cout << "[Debug] Dumped " << tileCount << " tiles to " << tileFilename << "\n";
            }
        }

        // ---------------------------------------------------------
        // 2. ДАМП СКОРЛУПЫ ВОКСЕЛЕЙ (X, Y, Z, Normal) для текущего LOD
        // ---------------------------------------------------------
        if (shellCount > 0) {
            // Добавляем суффикс LOD в имя файла
            std::string voxelFilename = prefix + "_voxels_lod" + std::to_string(lod) + ".csv";
            std::ofstream outVoxels(voxelFilename);

            if (outVoxels) {
                outVoxels << "X,Y,Z,PackedNormal\n"; // Изменил Color на PackedNormal для точности

                uint32_t dumpCount = std::min(shellCount, maxVoxelsToDump);
                
                // Структура должна совпадать с alignas(8) ShellInstance из ядра
                struct ShellInst { uint16_t x, y, z, packedNormal; };
                std::vector<ShellInst> shells(dumpCount);

                CUDA_CHECK(cuMemcpyDtoH(shells.data(), d_shellInst, dumpCount * sizeof(ShellInst)));

                for (uint32_t i = 0; i < dumpCount; ++i) {
                    outVoxels << shells[i].x << "," 
                              << shells[i].y << "," 
                              << shells[i].z << "," 
                              << shells[i].packedNormal << "\n";
                }
                outVoxels.close();
                
                std::cout << "[Debug] Dumped " << dumpCount << " (out of " << shellCount << ") voxels to " << voxelFilename << "\n";
            }
        }
    }

} // namespace cuda