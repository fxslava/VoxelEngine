#include "editor/brushAlphas.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <windows.h>
#include <wincodec.h>
#include <wrl/client.h>
#pragma comment(lib, "windowscodecs.lib")
#pragma comment(lib, "ole32.lib")

namespace editor {
namespace {
using compute::svo::AlphaMask;
using Microsoft::WRL::ComPtr;

float saturate(float x) { return std::clamp(x, 0.f, 1.f); }
float smooth(float x) {
    x = saturate(x);
    return x*x*(3-2*x);
}

// Hash integer lattice points, including negative coordinates, with well
// defined unsigned wraparound. Presets are deterministic across launches.
float hash(int x, int y) {
    uint32_t v = uint32_t(x)*0x912db7abu + uint32_t(y)*0x6a2d8be5u + 0x9b2374abu;
    v ^= v >> 16;
    v *= 0x73c4beadu;
    v ^= v >> 13;
    return float(v & 65535) / 65535.f;
}

float noise(float x, float y) {
    int i = int(std::floor(x)), j = int(std::floor(y));
    float a = smooth(x-i), b = smooth(y-j);
    auto row = [&](int k) { return hash(i,k)*(1-a) + hash(i+1,k)*a; };
    return row(j)*(1-b) + row(j+1)*b;
}

// Rock and Cracks share warped cellular boundaries. One lights the faces,
// the other isolates the thin joints between adjacent faces.
float cells(float x, float y, bool cracks) {
    x = x*3 + .24f*noise(x*11,y*11);
    y = y*3 + .28f*noise(x*6,y*18);
    float nearest = 100, second = 100, face = 0;
    for(int j=int(std::floor(y))-1; j<=int(std::floor(y))+1; ++j)
        for(int i=int(std::floor(x))-1; i<=int(std::floor(x))+1; ++i) {
            float dx=x-i-.2f-.6f*hash(i,j), dy=y-j-.2f-.6f*hash(i+219,j-14);
            float d=dx*dx+dy*dy;
            if(d<nearest) {
                second=nearest;
                nearest=d;
                face=.38f+.5f*hash(j,i+11)-.55f*dy-.32f*dx;
            } else second=std::min(second,d);
        }
    float joint = std::sqrt(second)-std::sqrt(nearest);
    return cracks ? 1-smooth(joint/.18f)
                  : smooth(joint/.2f)*saturate(face+.23f*(noise(8*x,8*y)-.5f));
}

float sample(int index,float x,float y) {
    float r2 = x*x+y*y;
    switch(index) {
    case 1: return smooth(1-std::sqrt(r2));
    case 2: return smooth((.75f-r2)*24);
    case 3: return smooth((.78f-std::max(std::abs(x),std::abs(y)))*42);
    case 4: {
        float a=x*x, b=y*y;
        float bed=smooth((.5f-a*a-1.6f*b*b)*3);
        return bed*(.69f+.2f*noise(x*18,y*2)+.11f*noise(x*95,y*6));
    }
    case 5: return std::exp(-7*r2);
    case 6: return saturate(.5f+1.6f*(noise(x*15,y*15)-.5f)+.6f*(noise(x*60,y*60)-.5f));
    case 7: return cells(x,y,true);
    case 8: {
        float layer=37*y+4*std::sin(3*x+y)+2*noise(4*x,4*y);
        return (.65f+.35f*noise(x*6,y*12))*std::pow(.5f+.5f*std::cos(layer),2.f);
    }
    case 9: return cells(x,y,false);
    default: throw std::out_of_range("Unknown built-in alpha.");
    }
}

std::array<Alpha,builtinAlphaCount> generate() {
    constexpr const char* names[] = {"Solid","Soft Round","Hard Round","Square","Clay",
                                     "Gaussian","Noise","Cracks","Strata","Rock"};
    constexpr int n=192;
    std::array<Alpha,builtinAlphaCount> library{};
    for(int i=1;i<builtinAlphaCount;++i) {
        auto mask=std::make_shared<AlphaMask>();
        mask->name=names[i];
        mask->width=mask->height=n;
        mask->pixels.reserve(n*n);
        for(int y=0;y<n;++y) for(int x=0;x<n;++x) {
            float t=sample(i,(2.f*x+1)/n-1,(2.f*y+1)/n-1);
            mask->pixels.push_back(uint16_t(std::lround(saturate(t)*65535.f)));
        }
        library[i]=std::move(mask);
    }
    return library;
}

struct ComApartment {
    HRESULT result = CoInitializeEx(nullptr,COINIT_APARTMENTTHREADED);
    ~ComApartment() { if(SUCCEEDED(result)) CoUninitialize(); }
};

void check(HRESULT hr) {
    if(FAILED(hr)) throw std::runtime_error("Cannot decode grayscale PNG.");
}
}

Alpha builtinAlpha(int index) {
    static const auto library=generate();
    return library.at(index);
}

Alpha readAlphaPng(const std::filesystem::path& path) {
    ComApartment apartment;
    // The calling editor thread may already use the multithreaded apartment.
    if(apartment.result!=RPC_E_CHANGED_MODE) check(apartment.result);
    ComPtr<IWICImagingFactory> factory;
    check(CoCreateInstance(CLSID_WICImagingFactory,nullptr,CLSCTX_INPROC_SERVER,
                           IID_PPV_ARGS(&factory)));
    ComPtr<IWICBitmapDecoder> decoder;
    check(factory->CreateDecoderFromFilename(path.c_str(),nullptr,GENERIC_READ,
                                             WICDecodeMetadataCacheOnDemand,&decoder));
    GUID format{};
    check(decoder->GetContainerFormat(&format));
    if(format!=GUID_ContainerFormatPng) throw std::runtime_error("Select a PNG file.");
    ComPtr<IWICBitmapFrameDecode> frame;
    check(decoder->GetFrame(0,&frame));
    UINT w=0,h=0;
    check(frame->GetSize(&w,&h));
    if(!w || !h || w>2048 || h>2048)
        throw std::runtime_error("PNG dimensions must be between 1 and 2048 pixels.");
    check(frame->GetPixelFormat(&format));
    if(format!=GUID_WICPixelFormat8bppGray && format!=GUID_WICPixelFormat16bppGray)
        throw std::runtime_error("Use an 8-bit or 16-bit grayscale PNG without transparency.");

    auto mask=std::make_shared<AlphaMask>();
    mask->name=path.stem().u8string();
    mask->width=w;
    mask->height=h;
    mask->pixels.resize(w*h);
    auto* bytes=reinterpret_cast<BYTE*>(mask->pixels.data());
    if(format==GUID_WICPixelFormat16bppGray) {
        check(frame->CopyPixels(nullptr,w*2,w*h*2,bytes));
    } else {
        check(frame->CopyPixels(nullptr,w,w*h,bytes));
        // Expand in place from the end without trampling unread bytes.
        for(UINT n=w*h;n>0;--n) mask->pixels[n-1]=uint16_t(bytes[n-1]*257);
    }
    return mask;
}
}
