#ifndef W6_SLOTS
#define W6_SLOTS
uint w6Slot(int3 key,uint lod) {
    uint h=w6Hash(key,lod),mask=W6_TABLE.Load(0);
    [loop] for(uint n=0;n<=mask;++n) {
        uint4 entry=W6_TABLE.Load4(16+((h+n)&mask)*16);
        if(!entry.w) break;
        if((entry.w&15)==lod && all(entry.xyz==asuint(key))) return (entry.w>>4)-1;
    }
    return ~0u;
}

#endif
