// Same byte stream and traversal for the DX12 density shader, CUDA and the
// CPU query oracle. Leaf records reference triangles in packed object space.
// Distances may saturate outside the active band. Parity is always evaluated
// to the end of the ray, including when every surface lies outside the band.
#ifdef __CUDACC__
#define MF_FN __device__ __forceinline__
#define MF_BASE const uint8_t*
#define MF_U(i) (*reinterpret_cast<const uint32_t*>(data+(i)))
#define MF_F(i) (*reinterpret_cast<const float*>(data+(i)))
#define MF_MUL __fmul_rn
#define MF_LOOP
#define MF_MIN fminf
#define MF_MAX fmaxf
#define MF_SQRT sqrtf
#elif defined(ISOLITH_MESH_CPU)
#define MF_FN inline
#define MF_BASE const uint8_t*
#define MF_U(i) meshRead<uint32_t>(data+(i))
#define MF_F(i) meshRead<float>(data+(i))
#define MF_MUL(a,b) ((a)*(b))
#define MF_LOOP
#define MF_MIN std::min
#define MF_MAX std::max
#define MF_SQRT std::sqrt
#else
#define MF_FN
#define MF_BASE uint
#define MF_U(i) source.Load(data+(i))
#define MF_F(i) asfloat(MF_U(i))
#define MF_MUL(a,b) ((a)*(b))
#define MF_LOOP [loop]
#define MF_MIN min
#define MF_MAX max
#define MF_SQRT sqrt
#endif

struct MfVec { float x,y,z; };
MF_FN MfVec mfVec(float x,float y,float z) {
    MfVec v; v.x=x; v.y=y; v.z=z; return v;
}
MF_FN MfVec mfSub(MfVec a,MfVec b) { return mfVec(a.x-b.x,a.y-b.y,a.z-b.z); }
MF_FN float mfDot(MfVec a,MfVec b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
MF_FN MfVec mfCross(MfVec a,MfVec b) {
    return mfVec(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);
}
MF_FN float mfSegment2(MfVec a,MfVec ab) {
    float t=MF_MIN(1.f,MF_MAX(0.f,-mfDot(a,ab)/MF_MAX(1e-36f,mfDot(ab,ab))));
    MfVec q=mfVec(a.x+t*ab.x,a.y+t*ab.y,a.z+t*ab.z);
    return mfDot(q,q);
}
// The origin is the sample point. If its orthogonal projection is outside
// an edge half-space, the nearest point lies on one of the three segments.
MF_FN float mfDistance2(MfVec a,MfVec b,MfVec c) {
    MfVec ab=mfSub(b,a),bc=mfSub(c,b),ca=mfSub(a,c);
    MfVec n=mfCross(ab,bc);
    float nn=mfDot(n,n);
    float result=0.f;
    if (nn>1e-36f && mfDot(mfCross(ab,n),a)>=0.f &&
        mfDot(mfCross(bc,n),b)>=0.f && mfDot(mfCross(ca,n),c)>=0.f) {
        float h=mfDot(n,a);
        result=(h*h)/nn;
    } else {
        result=MF_MIN(mfSegment2(a,ab),MF_MIN(mfSegment2(b,bc),mfSegment2(c,ca)));
    }
    return result;
}

// Do not fuse either product. Two faces sharing an edge must compute
// opposite determinants even if their third vertices are very different.
MF_FN float mfEdge(MfVec a,MfVec b) {
#if !defined(__CUDACC__) && !defined(ISOLITH_MESH_CPU)
    precise float det=MF_MUL(a.y,b.z)-MF_MUL(b.y,a.z);
#else
    float det=MF_MUL(a.y,b.z)-MF_MUL(b.y,a.z);
#endif
    return det;
}
MF_FN bool mfPositive(float d,MfVec a,MfVec b) {
    return d>0.f || (d==0.f && (a.z<b.z || (a.z==b.z && a.y>b.y)));
}
// Half-open projected edge ownership is equivalent to an infinitesimal
// perturbation in Y then Z. Tangencies count zero or twice. A ray through
// a face diagonal counts once, without an epsilon proportional to scale.
MF_FN bool mfCrosses(MfVec a,MfVec b,MfVec c) {
    float u=mfEdge(b,c),v=mfEdge(c,a),w=mfEdge(a,b);
    bool side=mfPositive(u,b,c);
    bool covers=side==mfPositive(v,c,a) && side==mfPositive(w,a,b);
    float x=u*a.x+v*b.x+w*c.x;
    return covers && (side ? x>0.f : x<0.f);
}
MF_FN MfVec mfLoad(MF_BASE data,uint pos,MfVec p) {
    return mfVec(MF_F(pos)-p.x,MF_F(pos+4)-p.y,MF_F(pos+8)-p.z);
}
MF_FN float meshField(MF_BASE data,uint count,float reach,float x,float y,float z) {
    // Only the root can carry an axis tag. Its triangles and bounds have
    // already undergone the same cyclic permutation during preprocessing.
    uint axis=MF_U(28)>>30;
    MfVec p=mfVec(x,y,z);
    if (axis==1u) p=mfVec(y,z,x);
    if (axis==2u) p=mfVec(z,x,y);
    MfVec rootLo=mfLoad(data,0,p),rootHi=mfLoad(data,16,p);
    bool possibleInside=rootLo.x<=0.f && rootLo.y<=0.f && rootLo.z<=0.f &&
                        rootHi.x>=0.f && rootHi.y>=0.f && rootHi.z>=0.f;
    float best=reach*reach;
    uint parity=0;
    MF_LOOP for (uint i=0;i<count && best>0.f;) {
        uint at=i*32;
        MfVec lo=mfLoad(data,at,p),hi=mfLoad(data,at+16,p);
        // Half-open bounds match mfPositive: negative infinitesimal Y,Z.
        bool ray=possibleInside && hi.x>0.f && lo.y<0.f && hi.y>=0.f && lo.z<0.f && hi.z>=0.f;
        MfVec delta=mfVec(MF_MAX(0.f,MF_MAX(lo.x,-hi.x)),MF_MAX(0.f,MF_MAX(lo.y,-hi.y)),
                          MF_MAX(0.f,MF_MAX(lo.z,-hi.z)));
        bool closer=mfDot(delta,delta)<best;
        if (!ray && !closer) {
            uint escape=MF_U(at+12);
            if (escape<=i) break;
            i=escape;
            continue;
        }
        ++i;
        uint packed=MF_U(at+28);
        uint start=count*32+(packed>>3)*36;
        MF_LOOP for (uint k=0;k<(packed&7u);++k) {
            uint base=start+k*36;
            MfVec a=mfLoad(data,base,p),b=mfLoad(data,base+12,p),c=mfLoad(data,base+24,p);
            if (closer) best=MF_MIN(best,mfDistance2(a,b,c));
            if (ray && mfCrosses(a,b,c)) parity^=1u;
        }
    }
    return (parity!=0u ? -1.f : 1.f)*MF_SQRT(best);
}
#undef MF_FN
#undef MF_BASE
#undef MF_U
#undef MF_F
#undef MF_MUL
#undef MF_LOOP
#undef MF_MIN
#undef MF_MAX
#undef MF_SQRT
