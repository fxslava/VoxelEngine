#ifndef W6_SLOTS
#define W6_SLOTS
// Zero is the only empty tag. Signed right shifts select negative chunks
// by floor division. Each level has its own independent sparse directory.
uint w6Directory(int3 key,uint lod,uint mask) {
    // Byte offsets address 16-byte entries in a power-of-two table.
    // Reject malformed masks before the inclusive probe counter can wrap.
    if(mask>=0x0fffffffu || (mask&(mask+1u))!=0) return 0;
    uint h=w6Hash(key,lod);
    [loop] for(uint n=0;n<=mask;++n) {
        uint4 entry=W6_TABLE.Load4(16+((h+n)&mask)*16);
        if(!entry.w) break;
        if((entry.w&15)==lod && all(entry.xyz==asuint(key))) return entry.w;
    }
    return 0;
}
bool w6ChunkResident(int3 key,uint lod) {
    uint3 header=W6_TABLE.Load3(0);
    return w6Directory(key>>int(header.z),lod,header.x)!=0;
}
uint w6Slot(int3 key,uint lod) {
    uint4 header=W6_TABLE.Load4(0);
    uint shift=header.z;
    uint tag=w6Directory(key>>int(shift),lod,header.x);
    // The flat GPU map keeps an unpublished owner's reservation during
    // edit refresh. A stale tap forces a complete coarser-level footprint.
    // The chunked CPU map uses the same bit for overflow links below.
    if(!shift) return (tag&0x80000000u)?~0u:(tag>>4)-1;
    if(!tag) return ~0u;
    uint3 xyz=asuint(key)&((1u<<shift)-1);
    uint cell=xyz.x|(xyz.y<<shift)|(xyz.z<<(2*shift));
    if(!(tag&0x80000000u)) return W6_TABLE.Load((tag&~15u)+4*cell)-1;
    // Chunks beyond the independent dense budget have one link per
    // resident slot. A complete chunk bounds the longest possible chain.
    uint owner=(tag&0x7fffffffu)>>4;
    [loop] for(uint i=0;owner && i<(1u<<(3*shift));++i) {
        uint2 link=W6_TABLE.Load2(header.w+8*(owner-1));
        if(link.x==cell) return owner-1;
        owner=link.y;
    }
    return ~0u;
}
#endif
