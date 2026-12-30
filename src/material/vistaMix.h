#pragma once
#include "material/vegetation.h"
#include <algorithm>
#include <cmath>
#include <cstring>

// A descriptor is shared by every receiver satisfying the same rules.
// The 32 palette bins contain conditional means over equal probability
// intervals. Splitting at bin boundaries retains even sub-bin flower mass.
namespace wave6 {
struct VistaMix {
    using V=std::array<float,4>;
    V pigment{},side{},response{},material{};
    float dominant=0;
    uint32_t row=0;
    std::vector<V> colors;
    void add(const isolith::vegetation::Footprint& fp,V rgb,float mass,uint32_t address,bool blade) {
        if(mass<=0) return;
        const float sideColor[]={.56426667f,.4976f,.45093333f};
        V surface{.68f,.8f,.67f,.32f};
        if(!fp.mips.empty() && fp.mips.back().vista.size()==1) {
            auto packed=fp.mips.back().vista.front();
            for(int k=0;k<4;k++) surface[k]=float((packed>>(8*k))&255)/255;
            // Convert a spatial mean to loss per unit projected area.
            surface[0]=1-std::clamp((1-surface[0])/std::max(fp.stats.coverage,.001f),0.f,1.f);
        }
        for(int k=0;k<4;k++) {
            pigment[k]+=mass*(k==3?1:rgb[k]);
            if(blade) side[k]+=mass*(k==3?1:rgb[k]*sideColor[k]);
            response[k]+=mass*fp.response[k];
            material[k]+=mass*surface[k];
        }
        if(!blade && mass>dominant) { dominant=mass; row=address; }
        if(fp.palette.empty()) {
            rgb[3]=mass;
            colors.push_back(rgb);
        } else for(auto c:fp.palette) {
            c[3]*=mass;
            colors.push_back(c);
        }
    }
    static constexpr uint32_t bins=32, words=20+bins;
    void append(std::vector<uint32_t>& dst) {
        const auto origin=dst.size();
        dst.resize(origin+words);
        const float total=pigment[3];
        if(!(total>0)) return;
        V values[]={pigment,side,response,material};
        for(auto& v:values) for(float& f:v) f/=total;
        values[0][3]=total;
        std::memcpy(dst.data()+origin,values,sizeof(values));
        dst[origin+16]=row;
        auto luma=[](const V& c){return .2126f*c[0]+.7152f*c[1]+.0722f*c[2];};
        std::stable_sort(colors.begin(),colors.end(),[&](const V& a,const V& b){return luma(a)<luma(b);});
        double start=0;
        V average{};
        for(const auto& c:colors) {
            double end=start+bins*double(c[3])/total;
            for(int i=int(start);i<int(bins) && i<end;i++) {
                float w=float(std::min(end,i+1.)-std::max(start,double(i)));
                for(int k=0;k<3;k++) average[k]+=w*c[k];
                if(end>=i+1. || &c==&colors.back()) {
                    uint32_t code=0;
                    for(int k=0;k<3;k++) code|=uint32_t(1023*std::clamp(average[k],0.f,1.f)+.5f)<<(10*k);
                    dst[origin+20+i]=code;
                    average={};
                }
            }
            start=end;
        }
    }
};
}
