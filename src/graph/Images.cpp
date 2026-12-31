#include "graph/Images.h"
#include "core/assetInput.h"
#include <stb_image.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <memory>
#include <cmath>

namespace sg {
namespace {
namespace fs=std::filesystem;
using Json=nlohmann::json;
using Bytes=std::vector<uint8_t>;
using std::string;

float linear(float x) {
    return x<=.04045f?x/12.92f:std::pow((x+.055f)/1.055f,2.4f);
}
float encode(float x) {
    return x<=.0031308f?x*12.92f:1.055f*std::pow(x,1.f/2.4f)-.055f;
}
// sRGB conversion applies to RGB only. Displacement in alpha is linear.
void mipmap(Image& result) {
    unsigned w=result.width,h=result.height;
    while(w>1 || h>1) {
        unsigned nw=std::max(1u,w/2),nh=std::max(1u,h/2);
        Bytes next(nw*nh*4);
        const auto& src=result.levels.back();
        for(unsigned y=0;y<nh;y++) for(unsigned x=0;x<nw;x++) {
            for(unsigned c=0;c<4;c++) {
                float sum=0;
                const bool convert=result.srgb && c<3;
                for(unsigned i=0;i<4;i++) {
                    unsigned u=(2*x+(i&1))%w,v=(2*y+(i>>1))%h;
                    float sample=src[4*(v*w+u)+c]/255.f;
                    sum+=convert?linear(sample):sample;
                }
                next[4*(y*nw+x)+c]=uint8_t(255*(convert?encode(sum*.25f):sum*.25f)+.5f);
            }
        }
        result.levels.push_back(std::move(next));
        w=nw;h=nh;
    }
}
}

bool changed(const Image& image) {
    std::error_code ec;
    for(auto& [path,stamp]:image.sources)
        if(fs::last_write_time(core::assetInput(path),ec)!=stamp || ec) return true;
    return false;
}

Image decode(const string& uri) {
    Image image;
    auto track=[&](Path p) {
        Path file=core::assetInput(p);
        image.sources[p]=fs::last_write_time(file);
        return file;
    };
    const auto split=uri.find('#');
    Path path=uri.substr(0,split);
    string part=split==string::npos?"":uri.substr(split+1);
    const bool set=path.extension()==".isopbr";
    Json asset;
    if(set) {
        asset=Json::parse(std::ifstream(track(path)));
        if(asset.at("version")!=1 || asset.at("metres").get<float>()<=0)
            throw std::runtime_error("Unsupported PBR set or physical width: "+uri);
        if(part.empty()) part="pigment";
    }
    std::map<string,Bytes> planes;
    auto plane=[&](string channel) {
        if(set && !asset.contains(channel)) return;
        Path file=track(set?path.parent_path()/asset.at(channel).get<string>():path);
        int w,h,c;
        std::unique_ptr<stbi_uc,decltype(&stbi_image_free)> pixels(
            stbi_load(file.string().c_str(),&w,&h,&c,4),stbi_image_free);
        if(!pixels || w<1 || h<1 || w>8192 || h>8192 ||
            (image.width && (image.width!=unsigned(w)||image.height!=unsigned(h))))
            throw std::runtime_error("Bad or mismatched map "+uri+" / "+channel);
        image.width=w;image.height=h;
        planes[channel]=Bytes(pixels.get(),pixels.get()+size_t(w)*h*4);
    };
    image.srgb=part=="pigment" || part=="srgb";
    if(!set) plane("raw");
    else if(part=="pigment") {plane("baseColor");plane("height");}
    else if(part=="relief") plane("normal");
    else if(part=="arm") {plane("arm");plane("ao");plane("roughness");plane("metallic");}
    else throw std::runtime_error("Unknown packed plane: "+uri);
    if(!image.width) image.width=image.height=1;
    Bytes pixels(image.width*image.height*4);
    const bool flip=set && asset.value("normalConvention","GL")=="DX";
    if(!set) pixels=std::move(planes["raw"]);
    else for(size_t i=0;i<pixels.size();i+=4) {
        auto read=[&](const char* key,int c,int fallback)->uint8_t {
            auto it=planes.find(key);
            return it==planes.end()?uint8_t(fallback):it->second[i+c];
        };
        if(part=="pigment") {
            for(int c=0;c<3;c++) pixels[i+c]=read("baseColor",c,188);
            pixels[i+3]=read("height",0,128);
        } else if(part=="relief") {
            pixels[i]=read("normal",0,128);
            pixels[i+1]=read("normal",1,128);
            if(flip) pixels[i+1]=255-pixels[i+1];
            pixels[i+2]=pixels[i+3]=255;
        } else {
            pixels[i]=read("ao",0,read("arm",0,255));
            pixels[i+1]=read("roughness",0,read("arm",1,178));
            pixels[i+2]=read("metallic",0,read("arm",2,0));
            pixels[i+3]=255;
        }
    }
    image.levels.push_back(std::move(pixels));
    mipmap(image);
    return image;
}
}
