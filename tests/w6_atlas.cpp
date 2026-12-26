#include "material/atlas.h"
#include <cassert>
#include <iostream>
using namespace wave6;
int main(){
    Cache c(1);Key a{-1,2,-3,0},b{0,2,3,1};
    auto old=c.reserve(a,1); assert(c.reserve(b,1).slot==~0u);
    auto now=c.reserve(b,2);assert(!c.publish(old)&&c.publish(now));c.clear();assert(!c.publish(now));
    Settings s;Atlas atlas(3,16);
    for(int width:{32,256})for(int level:{5,6,7}){
        s.components=width;s.lod=level;
        auto batch=atlas.plan({a,b},s,2);assert(batch.count==2);atlas.publish();
        assert(batch.halfCapacity==16*80*width);
        assert(batch.jobs[0].solid[0]%64==51);
        atlas.plan({a,b},s,2);assert(s.hits==2 && !s.generated);
        ++s.geometry; s.decode=false;atlas.plan({a,b},s,2);assert(s.hits==2);
        ++s.seed;atlas.plan({a,b},s,2);assert(s.pending==2);s.decode=true;
    }
    std::cout<<"Atlas fixtures passed\n";
}
