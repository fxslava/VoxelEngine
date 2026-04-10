#pragma once
#include <cuda.h>
#include <DirectXMath.h>
#include <string>

namespace cuda {
	void dumpFloatArrayToBMP(CUarray array, uint32_t width, uint32_t height, int numChannels, const std::string& filename);
	void dumpIsActiveToBMPSlices(CUdeviceptr d_buf, uint32_t gridX, uint32_t gridY, uint32_t gridZ, const std::string& prefix);
}