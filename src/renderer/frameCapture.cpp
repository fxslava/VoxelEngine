#include "renderer/frameCapture.h"
#include <stdexcept>
#include <algorithm>
#include <fstream>
#include <vector>
#include <cstring>
#pragma warning(push)
#pragma warning(disable: 4996)
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>
#pragma warning(pop)

namespace renderer {
    void FrameCapture::record(rhi::graphicsDevice& device, rhi::d3d12CommandList& mainList,
                              rhi::gpuResource& texture, D3D12_RESOURCE_STATES restore) {
        auto* target = &texture;
        auto desc = target->getNative()->GetDesc();
        device.getNativeDevice()->GetCopyableFootprints(&desc,0,1,0,&layout,nullptr,nullptr,&bytes);
        if (!capture.create(device.getAllocator(),bytes,D3D12_HEAP_TYPE_READBACK,D3D12_RESOURCE_STATE_COPY_DEST))
            throw std::runtime_error("Cannot allocate screenshot readback");
        mainList.transitionBarrier(target,D3D12_RESOURCE_STATE_COPY_SOURCE);
        D3D12_TEXTURE_COPY_LOCATION src{}, dst{};
        src.pResource = target->getNative();
        dst.pResource = capture.getNative();
        dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        dst.PlacedFootprint = layout;
        mainList.getGraphicsCommandList()->CopyTextureRegion(&dst,0,0,0,&src,nullptr);
        mainList.transitionBarrier(target,restore);
    }

    void FrameCapture::saveShadowStats(const std::string& path, unsigned side, unsigned count) {
        const auto& f = layout.Footprint;
        if(!side || count>4 || f.Width!=side*(count>1?2:1) || f.Height!=f.Width)
            throw std::runtime_error("Unexpected shadow layout");
        const auto* data=static_cast<const unsigned char*>(capture.mapForRead(bytes));
        if(!data) throw std::runtime_error("Shadow readback failed");
        std::ofstream out(path);
        out << "cascade,side,covered,depth_fingerprint\n";
        for(unsigned i=0;i<count;++i) {
            uint64_t hash=14695981039346656037ull;
            unsigned covered=0;
            for(unsigned y=0;y<side;++y) {
                auto* row=data+layout.Offset+size_t((i>>1)*side+y)*f.RowPitch;
                for(unsigned x=0;x<side;++x) {
                    uint32_t bits;
                    std::memcpy(&bits,row+4*((i&1)*side+x),4);
                    covered+=bits!=0x3f800000u;
                    hash=(hash^bits)*1099511628211ull;
                }
            }
            out << i << ',' << side << ',' << covered << ',' << hash << '\n';
        }
        capture.unmapAfterRead();
        out.close();
        if(!out) throw std::runtime_error("Shadow statistics write failed");
    }

    void FrameCapture::saveDepthAfterFlush(const std::string& path) {
        const auto& f = layout.Footprint;
        if (f.Format != DXGI_FORMAT_R32_TYPELESS && f.Format != DXGI_FORMAT_D32_FLOAT &&
            f.Format != DXGI_FORMAT_R32_FLOAT)
            throw std::runtime_error("Expected D32 depth capture");
        std::ofstream out(path, std::ios::binary);
        const auto* data = static_cast<const char*>(capture.mapForRead(bytes));
        if (!data) throw std::runtime_error("Depth readback failed");
        // Preserve D32 bits exactly, excluding the adapter's row padding.
        for (UINT y = 0; y < f.Height; ++y)
            out.write(data + layout.Offset + size_t(y) * f.RowPitch, f.Width * sizeof(float));
        capture.unmapAfterRead();
        out.close();
        if (!out) throw std::runtime_error("Depth write failed");
    }

    // Opt-in review sequences trade file size for short, deterministic
    // export stalls. One unfiltered RGBA row per stored DEFLATE block.
    // The ordinary screenshot path and the global stb encoder settings
    // remain unchanged. All sources use the same row pitch as stbi_write_png.
    static bool reviewPng(const std::string& path, unsigned width,unsigned height,
                          unsigned pitch,const unsigned char* pixels) {
        const unsigned bytes=4*width;
        const unsigned len=bytes+1;
        const unsigned payload=6+height*(5+len);
        std::vector<unsigned char> out;
        out.reserve(size_t(payload)+64);
        auto big=[&](unsigned v) {
            for(int shift=24;shift>=0;shift-=8) out.push_back(static_cast<unsigned char>(v>>shift));
        };
        auto chunk=[&](unsigned n) { big(stbiw__crc32(out.data()+out.size()-n-4,int(n+4))); };
        big(0x89504e47); big(0x0d0a1a0a);
        big(13); big(0x49484452); big(width); big(height);
        out.insert(out.end(),{8,6,0,0,0}); chunk(13);
        big(payload); big(0x49444154);
        out.push_back(0x78); out.push_back(1);
        unsigned sum=1;
        uint64_t cumulative=0;
        for(unsigned y=0;y<height;++y) {
            out.push_back(y+1==height?1:0);
            for(unsigned x:{len,~len}) {
                out.push_back(static_cast<unsigned char>(x));
                out.push_back(static_cast<unsigned char>(x>>8));
            }
            out.push_back(0);
            const auto* row=pixels+size_t(y)*pitch;
            out.insert(out.end(),row,row+bytes);
            cumulative+=sum;
            for(unsigned x=0;x<bytes;++x) { sum+=row[x]; cumulative+=sum; }
            sum%=65521;
            cumulative%=65521;
        }
        big(unsigned(cumulative<<16)|sum); chunk(payload);
        big(0); big(0x49454e44); chunk(0);
        std::ofstream stream(path,std::ios::binary);
        stream.write(reinterpret_cast<const char*>(out.data()),std::streamsize(out.size()));
        stream.close();
        return bool(stream);
    }

    void FrameCapture::savePngAfterFence(const std::string& path, unsigned maxWidth) {
        const auto& f = layout.Footprint;
        const auto width = maxWidth && maxWidth < f.Width ? maxWidth : f.Width;
        const auto height = (std::max)(1u, unsigned(uint64_t(width) * f.Height / f.Width));
        std::vector<unsigned char> pixels(size_t(width) * height * 4);
        const auto* data = static_cast<const unsigned char*>(capture.mapForRead(bytes));
        if (!data) throw std::runtime_error("Viewport readback failed");
        // Preserve the viewport aspect ratio and average whole source pixels.
        for (unsigned y = 0; y < height; ++y) {
            for (unsigned x = 0; x < width; ++x) {
                unsigned rgb[3]{}, count = 0;
                for (auto v = y * f.Height / height; v < (y + 1) * f.Height / height; ++v) {
                    const auto* row = data + layout.Offset + size_t(v) * f.RowPitch;
                    for (auto u = x * f.Width / width; u < (x + 1) * f.Width / width; ++u) {
                        for (unsigned i = 0; i < 3; ++i) rgb[i] += row[4*u+i];
                        ++count;
                    }
                }
                auto* pixel = pixels.data() + 4*(size_t(y)*width+x);
                for (unsigned i = 0; i < 3; ++i) pixel[i] = static_cast<unsigned char>(rgb[i] / count);
                pixel[3] = 255;
            }
        }
        capture.unmapAfterRead();
        if (!stbi_write_png(path.c_str(), width, height, 4, pixels.data(), 4*width))
            throw std::runtime_error("Viewport PNG write failed");
    }

    void FrameCapture::save(rhi::graphicsDevice& device, const std::string& path,bool review) {
        device.flush();
        const auto* data = capture.mapForRead(bytes);
        if (!data) throw std::runtime_error("Screenshot readback failed");
        const auto& f = layout.Footprint;
        int written=0;
        try {
            written=review && f.Width<=16383 && f.Height<=16384
                ? reviewPng(path,f.Width,f.Height,f.RowPitch,static_cast<const unsigned char*>(data)+layout.Offset)
                : stbi_write_png(path.c_str(), f.Width, f.Height, 4, data, f.RowPitch);
        } catch(...) {
            capture.unmapAfterRead();
            throw;
        }
        capture.unmapAfterRead();
        if (!written) throw std::runtime_error("Screenshot write failed");
    }
}
