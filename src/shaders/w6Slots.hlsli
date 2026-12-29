#ifndef W6_SLOTS
#define W6_SLOTS
uint w6Slot(int3 key,uint lod) {
    uint h=w6Hash(key,lod);
    [loop] for(uint n=0;n<128;++n) {
        uint4 entry=W6_TABLE.Load4(((h+n)&131071)*16);
        if(!entry.w) break;
        if((entry.w&15)==lod && all(entry.xyz==asuint(key))) return (entry.w>>4)-1;
    }
    return ~0u;
}

#endif
