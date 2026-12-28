// Geometry is independent of root translation and the current material.
// The VS adds the live root and blends terrain albedo towards packed linear
// RGB using the vertex alpha. Reprojection never invalidates blade offsets.
BladeVertex grassVertex(float4 orientation,float3 localPosition,float3 rgb,float tip) {
    BladeVertex v;
    v.pos=rotateGrass(orientation,localPosition);
    uint4 rgba=uint4(saturate(float4(rgb,tip))*255.f+.5f);
    v.color=rgba.r | (rgba.g<<8u) | (rgba.b<<16u) | (rgba.a<<24u);
    return v;
}

// The same stem survives all LOD changes. Near adds a shorter crossing
// shoot. Middle keeps the bent ribbon. Far folds it to a wider triangle.
void emitGrassStem(Instance root,uint address,uint lod,bool second) {
    float variation=float(root.id&1023u)/1023.f;
    float sun=float((root.id>>10u)&1023u)/1023.f;
    float bend=float((root.id>>20u)&1023u)/1023.f;
    float lengthM=(.29f+.31f*variation)*(second ? .77f : 1.f);
    float halfWidth=(.020f+.013f*bend)*(lod==2 ? 1.65f : lod==1 ? 1.25f : 1.f);
    float3 side=second ? float3(.28f,0,.96f) : float3(1,0,0);
    float3 forward=float3(-side.z,0,side.x);
    float3 lean=forward*(.10f+.28f*bend)+side*((sun-.5f)*.24f);
    float3 foot=float3(0,-.015f,0);
    float3 knee=lengthM*(float3(0,.57f,0)+.20f*lean);
    float3 tip=lengthM*(float3(0,.96f,0)+lean);
    // Maximum offset stays below 0.7 m including the ribbon width, inside
    // the 1 m conservative visibility bound for every unit quaternion.
    float3 green=lerp(float3(.060f,.175f,.026f),float3(.21f,.31f,.055f),sun);
    float3 gold=lerp(green*1.35f,float3(.53f,.44f,.105f),sun*sun);
    BladeVertex a=grassVertex(root.quat,foot-side*halfWidth,green,0);
    BladeVertex b=grassVertex(root.quat,foot+side*halfWidth,green,0);
    BladeVertex e=grassVertex(root.quat,tip,gold,1);
    geometry[address]=a;
    geometry[address+1]=b;
    if(lod==2) {
        geometry[address+2]=e;
        return;
    }
    BladeVertex c=grassVertex(root.quat,knee-side*(.67f*halfWidth),green,.74f);
    BladeVertex d=grassVertex(root.quat,knee+side*(.67f*halfWidth),green,.74f);
    geometry[address+2]=c;
    geometry[address+3]=c;
    geometry[address+4]=b;
    geometry[address+5]=d;
    geometry[address+6]=c;
    geometry[address+7]=d;
    geometry[address+8]=e;
}

[numthreads(256,1,1)]
void Generate(uint3 groupId : SV_GroupID,uint lane : SV_GroupIndex) {
    Chunk chunk=chunks[groupId.x];
    if(!chunk.identity) return;
    // GPU counters include actual current-frame demand, distinct from the
    // frame-lagged votes used for host-side admission and LRU replacement.
    if(lane<3) {
        uint visible=feedback[4*groupId.x+1+lane];
        if(visible) InterlockedAdd(stats[chunk.slot[lane]==0xffffffffu ? 22u : 23u],visible);
    }
    [branch] if(!(chunk.dirty&14u)) return;
    // Initialize every lane, including currently masked candidates. Surface
    // and mask updates can reactivate them without rebuilding this slot.
    Instance root=instances[groupId.x*256u+lane];
    [unroll] for(uint lod=0;lod<3;++lod) {
        uint slot=chunk.slot[lod];
        [branch] if((chunk.dirty&(2u<<lod)) && slot!=0xffffffffu) {
            uint address=vertexBase[lod]+(slot*256u+lane)*vertexCount[lod];
            emitGrassStem(root,address,lod,false);
            if(lod==0) emitGrassStem(root,address+9,lod,true);
            if(lane==0) {
                InterlockedAdd(stats[16+lod],1);
                InterlockedAdd(stats[19+lod],256u*vertexCount[lod]);
            }
        }
    }
}
