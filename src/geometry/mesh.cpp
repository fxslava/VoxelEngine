#include "geometry/mesh.h"
#include "geometry/meshValidation.h"

#include <nlohmann/json.hpp>
#include <atomic>
#include <charconv>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string_view>

namespace geometry {
namespace {
    using namespace detail;
    using json=nlohmann::json;
    namespace fs=std::filesystem;
    constexpr size_t maxVertices=8'000'000;
    constexpr size_t maxFaces=8'000'000;
    constexpr size_t maxPolygon=4096;

    // Stable geometry identity, independent of source path or JSON layout.
    std::string meshIdentity(const Mesh& m) {
        uint64_t hash=14695981039346656037ull;
        auto bytes=[&](const void* data,size_t n) {
            const auto* p=static_cast<const unsigned char*>(data);
            for (size_t i=0; i<n; ++i) hash=(hash^p[i])*1099511628211ull;
        };
        auto stream=[&](auto& v) {
            uint64_t length=v.size();
            bytes(&length,sizeof(length));
            bytes(v.data(),v.size()*sizeof(v[0]));
        };
        static_assert(sizeof(Point)==sizeof(float)*3);
        bytes(&m.solid,sizeof(m.solid));
        stream(m.positions);
        stream(m.indices);
        stream(m.normals);
        stream(m.normalIndices);
        stream(m.texcoords);
        stream(m.texcoordIndices);
        if (!m.colors.empty()) stream(m.colors); // keep existing uncolored IDs
        for (auto& g:m.groups) {
            bytes(&g.firstTriangle,sizeof(g.firstTriangle));
            stream(g.object);
            stream(g.group);
        }
        std::ostringstream s;
        s.imbue(std::locale::classic());
        s<<"mesh-"<<std::hex<<std::setw(16)<<std::setfill('0')<<hash;
        return s.str();
    }

    void validateStreams(const Mesh& m) {
        require(!m.positions.empty() && m.positions.size()<=maxVertices,"Empty or oversized position array.");
        require(!m.indices.empty() && m.indices.size()%3==0 && m.indices.size()/3<=maxFaces,
                "Mesh must contain 1 to 8,000,000 complete triangles.");
        require(std::isfinite(m.sourceScale) && m.sourceScale>0,"Invalid import scale.");
        require(m.colors.empty() || m.colors.size()==m.positions.size(),"Incomplete vertex colors.");
        for (auto* values:{&m.positions,&m.normals,&m.texcoords,&m.colors}) {
            require(values->size()<=maxVertices,"Too many attributes.");
            for (auto p:*values)
                if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z))
                    throw std::runtime_error("Non-finite mesh coordinate.");
        }
        auto check=[&](const auto& stream,size_t count,bool optional) {
            require((optional && stream.empty()) || stream.size()==m.indices.size(),
                    "Incomplete corner attribute indices.");
            for (auto i:stream)
                if (i>=count && !(optional && i==UINT32_MAX))
                    throw std::runtime_error("Mesh index out of range.");
        };
        check(m.indices,m.positions.size(),false);
        check(m.normalIndices,m.normals.size(),true);
        check(m.texcoordIndices,m.texcoords.size(),true);
        size_t next=0;
        for (auto& g:m.groups) {
            require(g.firstTriangle>=next && g.firstTriangle<m.indices.size()/3,"Invalid group range.");
            for (auto* label:{&g.object,&g.group}) {
                require(label->find_first_of("\r\n#\0",0,4)==std::string::npos,"Invalid object or group name.");
                // Reject invalid UTF-8 before registration. A scene containing
                // such a label could not be saved with the JSON serializer.
                (void)json(*label).dump();
            }
            next=size_t(g.firstTriangle)+1;
        }
    }

    void prepare(Mesh& m,const MeshOptions& options,MeshReport& r) {
        r.vertices=m.positions.size();
        r.triangles=m.indices.size()/3;
        validateStreams(m);
        if (options.weld) {
            std::map<Vec,uint32_t> unique;
            std::vector<uint32_t> remap;
            for (auto v:m.positions) {
                auto result=unique.try_emplace(vec(v),uint32_t(unique.size()));
                if (result.second) m.positions[result.first->second]=v;
                if (!m.colors.empty()) {
                    auto& dst=m.colors[result.first->second];
                    auto rgb=m.colors[remap.size()];
                    require(result.second || (dst.x==rgb.x && dst.y==rgb.y && dst.z==rgb.z),
                            "Weld would discard a vertex color seam.");
                    dst=rgb;
                }
                remap.push_back(result.first->second);
            }
            for (auto& i:m.indices) i=remap[i];
            m.positions.resize(unique.size());
            if (!m.colors.empty()) m.colors.resize(unique.size());
            r.weldedVertices=r.vertices-unique.size();
            r.vertices=m.positions.size();
        }
        // Unreferenced OBJ vertices are retained but must not affect culling.
        m.minimum=m.maximum=m.positions[m.indices.front()];
        for (auto index:m.indices) {
            auto v=m.positions[index];
            m.minimum={std::min(v.x,m.minimum.x),std::min(v.y,m.minimum.y),std::min(v.z,m.minimum.z)};
            m.maximum={std::max(v.x,m.maximum.x),std::max(v.y,m.maximum.y),std::max(v.z,m.maximum.z)};
        }
        r.minimum=m.minimum;
        r.maximum=m.maximum;
        // Resident CPU streams and conservative allowance for solid triangles,
        // spatial index and traversal records, excluding transient import scratch.
        r.memoryBytes=sizeof(Mesh)+12*(r.vertices+m.colors.size()+m.normals.size()+m.texcoords.size())+
            4*(m.indices.size()+m.normalIndices.size()+m.texcoordIndices.size())+
            (options.solid ? 128*r.triangles : 0);
        require(!options.solid || r.triangles<=options.triangleLimit,
                "Mesh Solid triangle limit exceeded ("+std::to_string(r.triangles)+" > "+
                std::to_string(options.triangleLimit)+"). Simplify or import as Static Mesh.");
        topology(m,options,r);
        m.solid=options.solid;
        m.id=meshIdentity(m);
    }

    struct Corner { uint32_t v=UINT32_MAX,t=UINT32_MAX,n=UINT32_MAX; };

    void emit(Mesh& mesh, Corner a, Corner b, Corner c) {
        for (auto v:{a,b,c}) {
            mesh.indices.push_back(v.v);
            mesh.normalIndices.push_back(v.n);
            mesh.texcoordIndices.push_back(v.t);
        }
    }

    // Reject non-simple polygons before clipping ears. Inclusive point tests
    // prevent skipping a collinear vertex on a new diagonal (a T-junction).
    void triangulate(Mesh& m,const std::vector<Corner>& face) {
        const auto count=face.size();
        require(count>=3,"Face needs at least three corners.");
        require(m.indices.size()/3+count-2<=maxFaces,"OBJ exceeds 8,000,000 triangles.");
        if (count==3) {
            emit(m,face[0],face[1],face[2]);
            return;
        }
        std::vector<Vec> p;
        for (auto c:face) p.push_back(vec(m.positions[c.v]));
        Vec normal{};
        double span=0;
        for (size_t i=1; i<count; ++i) {
            auto delta=p[i]-p[0];
            auto contribution=cross(delta,p[(i+1)%count]-p[0]);
            for (int k=0; k<3; ++k) normal[k]+=contribution[k];
            span=std::max(span,std::abs(delta[dominant(delta)]));
        }
        const int axis=dominant(normal), u=(axis+1)%3, v=(axis+2)%3;
        int direction=sign(normal[axis]);
        require(direction!=0,"Face is degenerate or self-intersecting.");
        auto between=[&](Vec a,Vec b,Vec q) {
            return !orient2(a,b,q,axis) && (q[u]-a[u])*(q[u]-b[u])<=0 &&
                (q[v]-a[v])*(q[v]-b[v])<=0;
        };
        for (size_t i=0; i<count; ++i) {
            Vec a=p[i], b=p[(i+1)%count];
            require(std::abs(dot(normal,a-p[0]))<=1e-5*span*std::abs(normal[axis]),
                    "Non-planar face. Triangulate it before import.");
            require(a!=b,"Consecutive duplicate vertices.");
            for (size_t j=0; j<count; ++j) {
                if (j==i || j==(i+1)%count) continue;
                if (between(a,b,p[j]) || crosses(a,b,p[j],p[(j+1)%count],axis))
                    throw std::runtime_error("Self-intersecting or repeated polygon boundary.");
            }
        }
        std::vector<size_t> ring(count);
        std::iota(ring.begin(),ring.end(),size_t(0));
        size_t work=0;
        while (ring.size()>3) {
            bool found=false;
            for (size_t i=0; i<ring.size(); ++i) {
                size_t a=ring[(i+ring.size()-1)%ring.size()], b=ring[i], c=ring[(i+1)%ring.size()];
                if (orient2(p[a],p[b],p[c],axis)!=direction) continue;
                bool blocked=false;
                for (auto k:ring) {
                    if (++work>32'000'000) throw std::runtime_error("Face too complex. Triangulate before import.");
                    if (k!=a && k!=b && k!=c && inside(p[k],p[a],p[b],p[c],axis)) {
                        blocked=true;
                        break;
                    }
                }
                if (blocked) continue;
                emit(m,face[a],face[b],face[c]);
                ring.erase(ring.begin()+i);
                found=true;
                break;
            }
            require(found,"Could not triangulate polygon.");
        }
        emit(m,face[ring[0]],face[ring[1]],face[ring[2]]);
    }

    template<class T>
    T number(std::string_view token) {
        if (!token.empty() && token.front()=='+') {
            token.remove_prefix(1);
            require(!token.empty() && token.front()!='-', "Invalid signed number.");
        }
        T result{};
        const auto end=token.data()+token.size();
        auto parsed=std::from_chars(token.data(),end,result);
        if (parsed.ec!=std::errc{} || parsed.ptr!=end || !std::isfinite(double(result)))
            throw std::runtime_error("Invalid number '"+std::string(token.substr(0,40))+"'.");
        return result;
    }

    uint32_t parseIndex(std::string_view token,size_t count) {
        auto i=number<int64_t>(token);
        if (!i || i>int64_t(count) || i< -int64_t(count))
            throw std::runtime_error("Index out of range or zero. Check vertex, UV and normal counts.");
        return uint32_t(i>0 ? i-1 : int64_t(count)+i);
    }

    Corner parseCorner(const Mesh& m,std::string_view token) {
        Corner c;
        auto slash=token.find('/');
        c.v=parseIndex(token.substr(0,slash),m.positions.size());
        if (slash==token.npos) return c;
        token.remove_prefix(slash+1);
        slash=token.find('/');
        if (slash!=0) c.t=parseIndex(token.substr(0,slash),m.texcoords.size());
        if (slash!=token.npos) c.n=parseIndex(token.substr(slash+1),m.normals.size());
        return c;
    }

    void parseObj(std::istream& input,const MeshOptions& options,Mesh& m) {
        require(std::isfinite(options.scale) && options.scale>0,"Import scale must be finite and positive.");
        m.sourceScale=options.scale;
        m.sourceZUp=options.zUp;
        MeshGroup current;
        std::vector<Corner> face;
        size_t lineNumber=0;
        try {
            std::vector<char> buffer(1024*1024+2);
            while (input.getline(buffer.data(),std::streamsize(buffer.size()))) {
                const auto length=input.gcount()-(input.eof() ? 0 : 1);
                std::string_view line(buffer.data(),size_t(length));
                ++lineNumber;
                require(line.size()<=1024*1024 && line.find('\0')==line.npos,"Malformed or oversized line.");
                if (lineNumber==1 && line.compare(0,3,"\xef\xbb\xbf")==0) line.remove_prefix(3);
                auto comment=line.find('#');
                line=line.substr(0,comment);
                constexpr auto space=" \t\r\v\f";
                auto readToken=[&](std::string_view& token) {
                    auto start=line.find_first_not_of(space);
                    if (start==line.npos) return false;
                    line.remove_prefix(start);
                    token=line.substr(0,line.find_first_of(space));
                    line.remove_prefix(token.size());
                    return true;
                };
                std::string_view command,token;
                if (!readToken(command)) continue;
                if (command=="v" || command=="vn" || command=="vt") {
                    float values[6]{};
                    unsigned count=0;
                    while (readToken(token)) {
                        require(count<6,"Too many coordinate fields.");
                        values[count++]=number<float>(token);
                    }
                    Point p{values[0],values[1],values[2]};
                    if (command=="vt") {
                        require(count>=1 && count<=3,"Expected vt u [v [w]].");
                        m.texcoords.push_back(p);
                    } else {
                        if (options.zUp) p={p.x,p.z,-p.y};
                        if (command=="vn") {
                            require(count==3,"Expected vn x y z.");
                            m.normals.push_back(p);
                        } else {
                            require(count==3 || (count==4 && values[3]!=0) || count==6,"Expected v x y z [w | r g b].");
                            if (count==6) {
                                if (m.colors.empty()) m.colors.resize(m.positions.size(),{1,1,1});
                                m.colors.push_back({values[3],values[4],values[5]});
                            } else if (!m.colors.empty()) m.colors.push_back({1,1,1});
                            double scale=double(options.scale)/(count==4 ? values[3] : 1.f);
                            p={float(scale*p.x),float(scale*p.y),float(scale*p.z)};
                            require(std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z),
                                    "Position overflows after scaling.");
                            m.positions.push_back(p);
                        }
                    }
                    require(std::max({m.positions.size(),m.normals.size(),m.texcoords.size()})<=maxVertices,
                            "Too many OBJ attributes.");
                } else if (command=="f") {
                    face.clear();
                    while (readToken(token)) {
                        require(face.size()<maxPolygon,"Face exceeds 4096 corners. Triangulate before import.");
                        face.push_back(parseCorner(m,token));
                    }
                    if (m.groups.empty() || current.object!=m.groups.back().object ||
                        current.group!=m.groups.back().group) {
                        current.firstTriangle=uint32_t(m.indices.size()/3);
                        m.groups.push_back(current);
                    }
                    triangulate(m,face);
                } else if (command=="o" || command=="g") {
                    line=line.substr(0,line.find_last_not_of(space)+1);
                    if (!line.empty()) line.remove_prefix(line.find_first_not_of(space));
                    (command=="o" ? current.object : current.group)=line;
                } else if (command!="s" && command!="usemtl" && command!="mtllib") {
                    throw std::runtime_error("Unsupported OBJ statement '"+std::string(command.substr(0,40))+"'.");
                }
            }
            require(input.eof(),"OBJ read error or line exceeds 1 MiB.");
        } catch (const std::exception& e) {
            throw std::runtime_error("OBJ line "+std::to_string(lineNumber)+". "+e.what());
        }
        for (auto* stream:{&m.normalIndices,&m.texcoordIndices})
            if (std::all_of(stream->begin(),stream->end(),[](uint32_t i){return i==UINT32_MAX;}))
                stream->clear();
        if (m.groups.size()==1 && m.groups[0].object.empty() && m.groups[0].group.empty())
            m.groups.clear();
    }

    template<class Writer>
    bool writeFile(const fs::path& path, std::string& error, Writer write) {
        static std::atomic<uint64_t> next{0};
        error.clear();
        fs::path temporary;
        bool created=false;
        try {
            temporary=path;
            temporary+="."+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())+
                       "."+std::to_string(++next)+".tmp";
            require(!fs::exists(temporary),"Conflicting temporary output file.");
            std::ofstream out(temporary,std::ios::binary);
            require(bool(out),"Cannot create output file. Check directory and permissions.");
            created=true;
            out.imbue(std::locale::classic());
            out.exceptions(std::ios::failbit | std::ios::badbit);
            write(out);
            out.close();
            fs::rename(temporary,path);
            return true;
        } catch (const std::exception& e) {
            if (created) {
                std::error_code ignored;
                fs::remove(temporary,ignored);
            }
            error=e.what();
            return false;
        }
    }

    json encodePoints(const std::vector<Point>& points) {
        json values=json::array();
        for (auto v:points) values.push_back(vec(v));
        return values;
    }

    void decodePoints(const json& values,std::vector<Point>& points) {
        require(values.is_array() && values.size()<=maxVertices,"Invalid coordinate array.");
        points.reserve(values.size());
        for (auto& v:values) {
            require(v.is_array() && v.size()==3 && v[0].is_number() && v[1].is_number() && v[2].is_number(),
                    "Expected three numbers per coordinate.");
            points.emplace_back(v[0].get<float>(),v[1].get<float>(),v[2].get<float>());
        }
    }

    uint32_t decodeIndex(const json& v) {
        require(v.is_number_integer() && v>=0 && v<=UINT32_MAX,"Invalid unsigned index.");
        return v.get<uint32_t>();
    }

    void decodeIndices(const json& values,std::vector<uint32_t>& stream) {
        require(values.is_array() && values.size()<=3*maxFaces,"Invalid index array.");
        stream.reserve(values.size());
        for (auto& v:values) stream.push_back(decodeIndex(v));
    }
}

bool prepareMesh(Mesh& dst,const MeshOptions& options,MeshReport& report) {
    report={};
    try {
        Mesh m=dst;
        prepare(m,options,report);
        dst=std::move(m);
        return true;
    } catch (const std::exception& e) {
        report.error=e.what();
        return false;
    }
}

bool importObj(const fs::path& path,const MeshOptions& options,Mesh& dst,MeshReport& report) {
    report={};
    try {
        std::ifstream input(path,std::ios::binary);
        require(bool(input),"Cannot open OBJ.");
        require(fs::file_size(path)<=512ull*1024*1024,"OBJ exceeds 512 MiB input budget.");
        Mesh m;
        m.source=path.filename().u8string();
        parseObj(input,options,m);
        prepare(m,options,report);
        dst=std::move(m);
        return true;
    } catch (const std::exception& e) {
        report.error=e.what();
        return false;
    }
}

bool exportObj(const fs::path& path,const Mesh& m,std::string& error) {
    return writeFile(path,error,[&](std::ostream& out) {
        validateStreams(m);
        std::string buffer;
        buffer.reserve(65536);
        auto flush=[&] {
            out.write(buffer.data(),std::streamsize(buffer.size()));
            buffer.clear();
        };
        auto number=[&](auto value) {
            char text[64];
            auto converted=std::to_chars(text,text+sizeof(text),value);
            require(converted.ec==std::errc{},"Cannot format OBJ value.");
            buffer.append(text,converted.ptr);
        };
        auto write=[&](const char* command,const std::vector<Point>& values) {
            size_t index=0;
            for (auto p:values) {
                buffer+=command;
                number(p.x);
                buffer+=' ';
                number(p.y);
                buffer+=' ';
                number(p.z);
                if (&values==&m.positions && !m.colors.empty()) {
                    auto c=m.colors[index++];
                    for(float v:{c.x,c.y,c.z}) { buffer+=' '; number(v); }
                }
                buffer+='\n';
                if (buffer.size()>=65000) flush();
            }
        };
        write("v ",m.positions);
        write("vt ",m.texcoords);
        write("vn ",m.normals);
        size_t group=0;
        for (size_t i=0; i<m.indices.size(); i+=3) {
            if (group<m.groups.size() && m.groups[group].firstTriangle==i/3) {
                const auto& g=m.groups[group++];
                buffer+="o "+g.object+"\ng "+g.group+"\n";
            }
            buffer+='f';
            for (size_t c=i; c<i+3; ++c) {
                const auto t=m.texcoordIndices.empty() ? UINT32_MAX : m.texcoordIndices[c];
                const auto n=m.normalIndices.empty() ? UINT32_MAX : m.normalIndices[c];
                buffer+=' ';
                number(m.indices[c]+1);
                if (t!=UINT32_MAX || n!=UINT32_MAX) buffer+='/';
                if (t!=UINT32_MAX) number(t+1);
                if (n!=UINT32_MAX) {
                    buffer+='/';
                    number(n+1);
                }
            }
            buffer+='\n';
            if (buffer.size()>=65000) flush();
        }
        flush();
    });
}

json encodeReport(const MeshReport& r) {
    return {
        {"error",r.error},{"vertices",r.vertices},{"triangles",r.triangles},{"components",r.components},
        {"boundaryEdges",r.boundaryEdges},{"nonManifoldEdges",r.nonManifoldEdges},
        {"nonManifoldVertices",r.nonManifoldVertices},{"duplicateTriangles",r.duplicateTriangles},
        {"degenerateTriangles",r.degenerateTriangles},{"inconsistentEdgesBeforeRepair",r.inconsistentEdges},
        {"cavities",r.cavities},{"weldedVertices",r.weldedVertices},{"flippedTriangles",r.flippedTriangles},
        {"memoryBytes",r.memoryBytes},{"volume",r.volume},
        {"minimum",vec(r.minimum)},{"maximum",vec(r.maximum)}
    };
}

json encodeMesh(const Mesh& m) {
    json groups=json::array();
    for (auto& g:m.groups)
        groups.push_back({{"firstTriangle",g.firstTriangle},{"object",g.object},{"group",g.group}});
    return {
        {"format","isolith-mesh-1"},{"id",m.id},{"source",m.source},{"solid",m.solid},
        {"sourceScale",m.sourceScale},{"sourceZUp",m.sourceZUp},
        {"minimum",vec(m.minimum)},{"maximum",vec(m.maximum)},
        {"colors",encodePoints(m.colors)},{"positions",encodePoints(m.positions)},{"indices",m.indices},
        {"normals",encodePoints(m.normals)},{"normalIndices",m.normalIndices},
        {"texcoords",encodePoints(m.texcoords)},{"texcoordIndices",m.texcoordIndices},
        {"groups",std::move(groups)}
    };
}

bool decodeMesh(const json& j,Mesh& dst,MeshReport& report,uint32_t triangleLimit) {
    report={};
    try {
        require(j.at("format")=="isolith-mesh-1","Unknown mesh asset format.");
        Mesh m;
        m.source=j.at("source").get<std::string>();
        m.sourceScale=j.at("sourceScale").get<float>();
        m.sourceZUp=j.at("sourceZUp").get<bool>();
        MeshOptions options;
        options.solid=j.at("solid").get<bool>();
        options.triangleLimit=triangleLimit;
        decodePoints(j.at("positions"),m.positions);
        if(j.contains("colors")) decodePoints(j.at("colors"),m.colors);
        decodeIndices(j.at("indices"),m.indices);
        decodePoints(j.at("normals"),m.normals);
        decodeIndices(j.at("normalIndices"),m.normalIndices);
        decodePoints(j.at("texcoords"),m.texcoords);
        decodeIndices(j.at("texcoordIndices"),m.texcoordIndices);
        require(j.at("groups").is_array() && j.at("groups").size()<=m.indices.size()/3,
                "Invalid mesh group table.");
        for (auto& g:j.at("groups"))
            m.groups.push_back({decodeIndex(g.at("firstTriangle")),g.at("object").get<std::string>(),
                                g.at("group").get<std::string>()});
        // Never trust a serialized solid flag, object bounds, or stable ID.
        prepare(m,options,report);
        require(j.at("id")==m.id,"Asset ID does not match mesh contents.");
        dst=std::move(m);
        return true;
    } catch (const std::exception& e) {
        report.error=e.what();
        return false;
    }
}

bool saveMesh(const fs::path& path,const Mesh& m,std::string& error) {
    return writeFile(path,error,[&](std::ostream& out) {
        validateStreams(m);
        require(m.id==meshIdentity(m),"Prepare mesh after editing before saving.");
        out<<encodeMesh(m);
    });
}

bool loadMesh(const fs::path& path,Mesh& dst,MeshReport& report,uint32_t triangleLimit) {
    report={};
    try {
        std::ifstream input(path,std::ios::binary);
        require(bool(input),"Cannot open mesh asset.");
        require(fs::file_size(path)<=512ull*1024*1024,"Mesh asset exceeds 512 MiB input budget.");
        auto depthLimit=[](int depth,json::parse_event_t,json&) {
            require(depth<=16,"Mesh asset exceeds expected nesting depth.");
            return true;
        };
        return decodeMesh(json::parse(input,depthLimit),dst,report,triangleLimit);
    } catch (const std::exception& e) {
        report.error=e.what();
        return false;
    }
}
}
