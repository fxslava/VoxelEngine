#pragma once
#include "compute/svo/csgContracts.h"
#include "compute/svo/splineField.h"
#include <cstring>
#include <stdexcept>

namespace compute::svo {
    // Leaf relocation is relative to the global program, never its shared
    // memory copy. Reuse an immutable payload across every page in a batch.
    class SplineUpload {
        std::unordered_map<uint32_t,uint32_t> offsets;
    public:
        void relocate(std::vector<uint8_t>& bytes,uint32_t programOffset,
                      const CsgTree& tree,const CsgProgram& program) {
            for (unsigned i=0;i<program.header.leafCount;++i) {
                auto leaf=program.leaves[i];
                if (leaf.shapeOp!=CSG_OP_PUSH_SPLINE) continue;
                const auto& node=tree.nodes().at(leaf._pad);
                const auto& path=*node.sweep;
                const auto& params=path.parameters();
                // CUDA resolves relative offsets with a signed 32-bit add.
                if (bytes.size()>INT32_MAX) throw std::length_error("Spline batch exceeds 2 GiB");
                auto [it,first]=offsets.try_emplace(leaf._pad,uint32_t(bytes.size()));
                if (first) {
                    auto append=[&](const void* ptr,size_t count) {
                        if (count>INT32_MAX-bytes.size()) throw std::length_error("Spline payload exceeds 2 GiB");
                        auto b=static_cast<const uint8_t*>(ptr);
                        bytes.insert(bytes.end(),b,b+count);
                    };
                    append(path.nodes().data(),path.nodes().size()*sizeof(SplineNode));
                    append(path.segments().data(),path.segments().size()*sizeof(SplineSegment));
                    if (node.slice) append(node.slice->values,sizeof(node.slice->values));
                    bytes.resize((bytes.size()+15)&~size_t(15));
                }
                leaf._pad=it->second-programOffset;
                leaf.octaves=uint32_t(path.nodes().size());
                leaf.seed=uint32_t(params.profile);
                leaf.halfHeight=params.topRatio;
                leaf.cornerRadius=params.cornerRadius;
                leaf.extents[0]=params.offset.x;
                leaf.extents[1]=params.offset.y;
                std::memcpy(bytes.data()+programOffset+offsetof(CsgProgram,leaves)+i*sizeof(leaf),
                            &leaf,sizeof(leaf));
            }
        }
    };
}
