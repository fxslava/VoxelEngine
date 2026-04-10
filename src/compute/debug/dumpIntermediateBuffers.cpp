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
	void dumpMinMaxToBMP(CUarray array, uint32_t width, uint32_t height, const std::string& filename) {
	    // В CUarray лежат 2 канала формата FLOAT
	    size_t pixelSize = 2 * sizeof(float); 
	    std::vector<float> cpuData(width * height * 2);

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
	    // BMP формат требует выравнивания строк по 4 байта
	    uint32_t rowStride = width * 3; // 3 байта на пиксель (RGB)
	    uint32_t padding = (4 - (rowStride % 4)) % 4;
	    uint32_t paddedRowSize = rowStride + padding;
	    uint32_t dataSize = paddedRowSize * height;
	    uint32_t fileSize = 54 + dataSize; // 54 байта - размер заголовков

	    std::vector<uint8_t> bmpData(fileSize, 0);

	    // --- Заголовок файла (BITMAPFILEHEADER) ---
	    bmpData[0] = 'B'; bmpData[1] = 'M';
	    *reinterpret_cast<uint32_t*>(&bmpData[2]) = fileSize;
	    *reinterpret_cast<uint32_t*>(&bmpData[10]) = 54; // Оффсет до начала пикселей

	    // --- Заголовок информации (BITMAPINFOHEADER) ---
	    *reinterpret_cast<uint32_t*>(&bmpData[14]) = 40; // Размер второго заголовка
	    *reinterpret_cast<uint32_t*>(&bmpData[18]) = width;
	    *reinterpret_cast<uint32_t*>(&bmpData[22]) = height;
	    *reinterpret_cast<uint16_t*>(&bmpData[26]) = 1;  // Количество слоев
	    *reinterpret_cast<uint16_t*>(&bmpData[28]) = 24; // Бит на пиксель (RGB)

	    // 3. Запись пикселей
	    // ВАЖНО: BMP пишет пиксели снизу вверх (bottom-up), поэтому инвертируем Y
	    uint8_t* pixelData = &bmpData[54];
	    for (uint32_t y = 0; y < height; ++y) {
	        uint32_t bmpY = height - 1 - y;
	        uint8_t* rowPtr = pixelData + bmpY * paddedRowSize;
	        
	        for (uint32_t x = 0; x < width; ++x) {
	            float minH = cpuData[(y * width + x) * 2];     // Первый float
	            float maxH = cpuData[(y * width + x) * 2 + 1]; // Второй float

	            // Переводим float [0.0 - 1.0] в байт [0 - 255]
	            uint8_t r = static_cast<uint8_t>(std::clamp(minH, 0.0f, 1.0f) * 255.0f);
	            uint8_t g = static_cast<uint8_t>(std::clamp(maxH, 0.0f, 1.0f) * 255.0f);
	            uint8_t b = 0; // Оставляем синий пустым

	            // ВАЖНО: BMP хранит цвета в формате BGR, а не RGB!
	            rowPtr[x * 3 + 0] = b;
	            rowPtr[x * 3 + 1] = g;
	            rowPtr[x * 3 + 2] = r;
	        }
	    }

	    // 4. Сброс на диск
	    std::ofstream file(filename, std::ios::binary);
	    if (file) {
	        file.write(reinterpret_cast<char*>(bmpData.data()), bmpData.size());
	        std::cout << "[Debug] Saved MinMax map to " << filename << " (" << width << "x" << height << ")\n";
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