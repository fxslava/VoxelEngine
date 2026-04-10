#pragma once
#include <cuda.h>
#include <cmath>
#include <DirectXMath.h>

#include <algorithm>
#include <iostream>
#include <vector>
#include <fstream>
#include <string>

namespace cuda {
	/**
     * Дампит CUarray (формат FLOAT) в BMP файл.
     * @param numChannels От 1 до 4 (для 1 канала выводит градации серого, альфа-канал игнорируется в BMP).
     */
    void dumpFloatArrayToBMP(CUarray array, uint32_t width, uint32_t height, int numChannels, const std::string& filename) {
        if (numChannels < 1 || numChannels > 4) {
            std::cerr << "[Debug] Invalid number of channels (" << numChannels << "). Supported: 1-4.\n";
            return;
        }

        size_t pixelSize = numChannels * sizeof(float); 
        std::vector<float> cpuData(width * height * numChannels);

        // 1. Копируем данные из VRAM в RAM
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

        // 2. Подготовка BMP файла
        uint32_t rowStride = width * 3; // В BMP пишем 3 байта на пиксель (RGB/BGR) независимо от входа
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

        // 3. Запись пикселей (bottom-up)
        uint8_t* pixelData = &bmpData[54];
        for (uint32_t y = 0; y < height; ++y) {
            uint32_t bmpY = height - 1 - y;
            uint8_t* rowPtr = pixelData + bmpY * paddedRowSize;
            
            for (uint32_t x = 0; x < width; ++x) {
                uint32_t baseIdx = (y * width + x) * numChannels;

                uint8_t r = 0, g = 0, b = 0;

                if (numChannels == 1) {
                    // 1 канал: Градации серого (удобно для карт сложности, высот и т.д.)
                    uint8_t val = static_cast<uint8_t>(std::clamp(cpuData[baseIdx], 0.0f, 1.0f) * 255.0f);
                    r = g = b = val;
                } else {
                    // 2-4 канала: Маппинг в RGB
                    r = static_cast<uint8_t>(std::clamp(cpuData[baseIdx], 0.0f, 1.0f) * 255.0f);
                    if (numChannels >= 2) g = static_cast<uint8_t>(std::clamp(cpuData[baseIdx + 1], 0.0f, 1.0f) * 255.0f);
                    if (numChannels >= 3) b = static_cast<uint8_t>(std::clamp(cpuData[baseIdx + 2], 0.0f, 1.0f) * 255.0f);
                }

                // ВАЖНО: BMP хранит цвета в формате BGR
                rowPtr[x * 3 + 0] = b;
                rowPtr[x * 3 + 1] = g;
                rowPtr[x * 3 + 2] = r;
            }
        }

        // 4. Сброс на диск
        std::ofstream file(filename, std::ios::binary);
        if (file) {
            file.write(reinterpret_cast<char*>(bmpData.data()), bmpData.size());
            std::cout << "[Debug] Saved texture to " << filename << " (" << width << "x" << height << ", " << numChannels << "ch)\n";
        } else {
            std::cerr << "[Debug] Failed to create file: " << filename << "\n";
        }
    }

	void dumpIsActiveToBMPSlices(CUdeviceptr d_buf, uint32_t gridX, uint32_t gridY, uint32_t gridZ, const std::string& prefix) {
        size_t totalChunks = (size_t)gridX * gridY * gridZ;
        
        // 1. Безопасное выделение памяти (Pinned Memory)
        uint8_t* h_buf = nullptr;
        if (cuMemAllocHost(reinterpret_cast<void**>(&h_buf), totalChunks * sizeof(uint8_t)) != CUDA_SUCCESS) {
            std::cerr << "[Debug] Failed to allocate pinned host memory for isActive dump!\n";
            return;
        }

        // 2. Скачиваем весь 3D буфер разом
        if (cuMemcpyDtoH(h_buf, d_buf, totalChunks * sizeof(uint8_t)) != CUDA_SUCCESS) {
            std::cerr << "[Debug] Failed to copy m_isActiveBuf to host.\n";
            cuMemFreeHost(h_buf);
            return;
        }

        // 3. Нарезаем на слои Y и сохраняем как BMP
        uint32_t rowStride = gridX * 3; // 3 байта на пиксель (RGB)
        uint32_t padding = (4 - (rowStride % 4)) % 4;
        uint32_t paddedRowSize = rowStride + padding;
        uint32_t dataSize = paddedRowSize * gridZ;
        uint32_t fileSize = 54 + dataSize; 

        for (uint32_t y = 0; y < gridY; ++y) {
            std::vector<uint8_t> bmpData(fileSize, 0);

            // --- Заголовки BMP ---
            bmpData[0] = 'B'; bmpData[1] = 'M';
            *reinterpret_cast<uint32_t*>(&bmpData[2]) = fileSize;
            *reinterpret_cast<uint32_t*>(&bmpData[10]) = 54; 
            *reinterpret_cast<uint32_t*>(&bmpData[14]) = 40; 
            *reinterpret_cast<uint32_t*>(&bmpData[18]) = gridX;
            *reinterpret_cast<uint32_t*>(&bmpData[22]) = gridZ;
            *reinterpret_cast<uint16_t*>(&bmpData[26]) = 1;  
            *reinterpret_cast<uint16_t*>(&bmpData[28]) = 24; 

            uint8_t* pixelData = &bmpData[54];
            
            // Записываем пиксели слоя (с учетом того, что BMP пишется снизу-вверх)
            for (uint32_t z = 0; z < gridZ; ++z) {
                uint32_t bmpZ = gridZ - 1 - z;
                uint8_t* rowPtr = pixelData + bmpZ * paddedRowSize;
                
                for (uint32_t x = 0; x < gridX; ++x) {
                    uint32_t idx = (y * gridX * gridZ) + (z * gridX) + x;
                    uint8_t isActive = h_buf[idx];

                    // Цвет: Воздух = Черный, Гора = Неоновый зеленый (для красоты)
                    rowPtr[x * 3 + 0] = isActive ? 50  : 0; // Blue
                    rowPtr[x * 3 + 1] = isActive ? 255 : 0; // Green
                    rowPtr[x * 3 + 2] = isActive ? 50  : 0; // Red
                }
            }

            // Формируем имя: slice_00.bmp, slice_01.bmp и т.д.
            std::string filename = prefix + "_" + (y < 10 ? "0" : "") + std::to_string(y) + ".bmp";
            std::ofstream file(filename, std::ios::binary);
            if (file) {
                file.write(reinterpret_cast<char*>(bmpData.data()), bmpData.size());
            }
        }

        std::cout << "[Debug] Successfully saved " << gridY << " slices to " << prefix << "_*.bmp\n";
        
        // 4. Очищаем память
        cuMemFreeHost(h_buf);
    }
}