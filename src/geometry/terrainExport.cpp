#include "geometry/terrainExport.h"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>
#include <unordered_map>

namespace geometry {
namespace {
using World = compute::svo::SvoWorldConfig;
using Key = compute::svo::VoxelChunkKey;
using Point = std::array<double,3>;
using Coord = std::array<int,3>;
using Axis = TerrainExportOptions::Axis;
namespace fs = std::filesystem;
constexpr int dim = compute::svo::SVO_PAGE_DIM;

Point operator+(Point a, const Point& b) {
    for (int i=0; i<3; ++i) a[i] += b[i];
    return a;
}
Point operator-(Point a, const Point& b) {
    for (int i=0; i<3; ++i) a[i] -= b[i];
    return a;
}
Point operator*(Point a, double s) {
    for (double& x : a) x *= s;
    return a;
}
Point cross(const Point& a, const Point& b) {
    return {a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]};
}
double dot(const Point& a, const Point& b) {
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
}

struct Region {
    Point origin, offset{}, lo{}, hi{};
    Coord first{}, end{}, pages{}, worldPages{};
    double pitch;
    TerrainEstimate estimate;

    Region(const World& world, const TerrainExportOptions& o)
        : origin{world.worldMin.x, world.worldMin.y, world.worldMin.z} {
        if (o.lod >= compute::svo::SVO_MAX_LODS)
            throw std::invalid_argument("Unsupported terrain LOD.");
        if (!std::isfinite(o.scale) || o.scale <= 0 ||
            (o.axis != Axis::YUp && o.axis != Axis::ZUp && o.axis != Axis::FlipZ))
            throw std::invalid_argument("Choose a finite positive scale and valid output axes.");
        const uint32_t grid[] = {world.gridX,world.gridY,world.gridZ};
        for (auto n : grid) if (!n || n > INT32_MAX/dim)
            throw std::invalid_argument("Invalid terrain grid size.");
        pitch = std::ldexp(double(world.getVoxelSizeX()), int(o.lod));
        if (!std::isfinite(pitch) || !(pitch>0))
            throw std::invalid_argument("Invalid terrain voxel pitch.");
        const Point limit{world.worldMax.x,world.worldMax.y,world.worldMax.z};
        uint64_t cells[3];
        estimate.cells = estimate.chunks = 1;
        for (int i=0; i<3; ++i) {
            double a = o.bounds ? o.bounds->lo[i] : origin[i];
            double b = o.bounds ? o.bounds->hi[i] : limit[i];
            if (!std::isfinite(origin[i]) || !std::isfinite(limit[i]) ||
                !std::isfinite(a) || !std::isfinite(b) || !(a<b))
                throw std::invalid_argument("Expected finite, increasing terrain bounds.");
            if (o.local) offset[i] = a;
            worldPages[i] = int(((grid[i]-1) >> o.lod)+1);
            lo[i] = (std::max(a,origin[i])-origin[i])/pitch;
            hi[i] = std::min(double(worldPages[i])*dim,(std::min(b,limit[i])-origin[i])/pitch);
            if (!(lo[i]<hi[i])) throw std::invalid_argument("Region lies outside the terrain world.");
            first[i] = int(std::floor(lo[i]));
            end[i] = int(std::ceil(hi[i]));
            pages[i] = (end[i]-1)/dim - first[i]/dim + 1;
            cells[i] = uint64_t(end[i]-first[i]);
            if (estimate.cells > UINT64_MAX/cells[i])
                throw std::invalid_argument("Region is too large. Increase the export LOD.");
            estimate.chunks *= pages[i];
            estimate.cells *= cells[i];
        }
        // A single flat sheet crosses eight tetrahedral triangles per XZ cell.
        // No camera or GPU page counters enter this rough planning estimate.
        double faces = 8.*cells[0]*cells[2];
        if (o.closed) faces += 4.*(double(cells[0])*cells[1]+double(cells[1])*cells[2]+double(cells[0])*cells[2]);
        const double bytes = faces*((o.weld || o.closed) ? 120. : 210.);
        estimate.estimatedBytes = bytes >= double(UINT64_MAX) ? UINT64_MAX : uint64_t(bytes);
    }

    uint64_t ordinal(Coord p) const {
        return (uint64_t(p[1]-first[1]/dim)*pages[2] + (p[2]-first[2]/dim))*pages[0] + (p[0]-first[0]/dim);
    }
};

// Write beside the destination to make the final rename atomic. Never truncate
// a previous good file or reuse a temporary path owned by a different export.
struct JobFiles {
    fs::path dir;
    explicit JobFiles(const fs::path& path) {
        if (path.filename().empty()) throw std::invalid_argument("Choose an output OBJ file.");
        dir = path.parent_path()/(".isolith-obj-"+std::to_string(std::random_device{}()));
        if (!fs::create_directory(dir)) throw std::runtime_error("Cannot reserve OBJ staging directory.");
    }
    ~JobFiles() {
        std::error_code ec;
        for (auto name : {"mesh.obj","seams","offsets"}) fs::remove(dir/name,ec);
        fs::remove(dir,ec);
    }
};

struct Hash {
    size_t operator()(const Point& p) const {
        size_t h=0;
        for (double v : p) h ^= std::hash<double>{}(v)+0x9e3779b9+(h<<6)+(h>>2);
        return h;
    }
};

// A chunk owns its cells, including the last cell before a positive face.
// Only border indices cross chunks. Back them with a fixed-width disk index
// so even a sheet covering the full world has a bounded working set.
struct Seams {
    struct Entry { Point p; uint64_t id; };
    struct Block { int64_t offset; uint64_t count; };
    std::fstream offsets, data;
    std::unordered_map<Point,uint64_t,Hash> ids;
    std::vector<Entry> border;
    Point low{}, high{};

    explicit Seams(const fs::path& dir, bool spill) {
        if (spill) {
            auto open = [&](auto& file,const char* name) {
                file.exceptions(std::ios::badbit | std::ios::failbit);
                file.open(dir/name,std::ios::binary|std::ios::in|std::ios::out|std::ios::trunc);
            };
            open(offsets,"offsets");
            open(data,"seams");
        }
    }

    void begin(const Region& r, Coord p) {
        ids.clear();
        if (!data.is_open()) return;
        for (int i=0; i<3; ++i) {
            low[i] = p[i]*dim;
            high[i] = low[i]+dim;
        }
        for (int y=-1; y<=0; ++y) for (int z=-1; z<=1; ++z) for (int x=-1; x<=1; ++x) {
            Coord q{p[0]+x, p[1]+y, p[2]+z};
            bool valid=true;
            for (int i=0; i<3; ++i)
                if (q[i]<r.first[i]/dim || q[i]>(r.end[i]-1)/dim) valid=false;
            if (!valid || r.ordinal(q)>=r.ordinal(p)) continue;
            Block block;
            offsets.seekg(std::streamoff(r.ordinal(q)*sizeof(Block)));
            offsets.read(reinterpret_cast<char*>(&block),sizeof(block));
            if (!block.count) continue;
            border.resize(size_t(block.count));
            data.seekg(block.offset);
            data.read(reinterpret_cast<char*>(border.data()),std::streamsize(block.count*sizeof(Entry)));
            for (const auto& entry : border) {
                const auto& a = entry.p;
                if (a[0]>=low[0] && a[0]<=high[0] && a[1]>=low[1] && a[1]<=high[1] && a[2]>=low[2] && a[2]<=high[2])
                    ids.emplace(a,entry.id);
            }
        }
        border.clear();
    }

    void finish() {
        if (!data.is_open()) return;
        data.seekp(0,std::ios::end);
        const Block block{std::streamoff(data.tellp()),border.size()};
        if (!border.empty()) data.write(reinterpret_cast<const char*>(border.data()),
                                        std::streamsize(border.size()*sizeof(Entry)));
        offsets.seekp(0,std::ios::end);
        offsets.write(reinterpret_cast<const char*>(&block),sizeof(block));
    }
};

struct Writer {
    const Region& r;
    const TerrainExportOptions& o;
    TerrainExportResult& result;
    Seams seams;
    std::ofstream out;
    std::string buffer;

    Writer(const Region& region, const TerrainExportOptions& options, TerrainExportResult& report, const fs::path& dir)
        : r(region), o(options), result(report), seams(dir,(o.closed || o.weld) && r.estimate.chunks>1) {
        out.exceptions(std::ios::badbit|std::ios::failbit);
        out.open(dir/"mesh.obj",std::ios::binary);
        buffer.reserve(65536);
        buffer = "# ISOLITH composed terrain LOD "+std::to_string(o.lod)+"\no Terrain\n";
    }

    void flush() {
        out.write(buffer.data(),std::streamsize(buffer.size()));
        result.bytes += buffer.size();
        buffer.clear();
    }
    template<class T> void number(T n) {
        char buf[64];
        auto text = std::to_chars(buf,buf+sizeof(buf),n);
        if (text.ec != std::errc{}) throw std::runtime_error("Cannot format terrain OBJ value.");
        buffer.append(buf,text.ptr);
    }
    void vector(const char* type, const Point& v) {
        buffer += type;
        for (auto x : v) {
            buffer += ' ';
            number(x);
        }
        buffer += '\n';
    }
    Point convert(Point p) const {
        p = ((r.origin-r.offset) + p*r.pitch)*o.scale;
        for (double v : p) if (!std::isfinite(v) || std::abs(v)>std::numeric_limits<float>::max())
            throw std::runtime_error("Position exceeds mesh precision. Reduce scale or use local coordinates.");
        if (o.axis==Axis::ZUp) return {p[0],-p[2],p[1]};
        if (o.axis==Axis::FlipZ) p[2] = -p[2];
        return p;
    }
    uint64_t vertex(const Point& key, const Point& p) {
        if (o.closed || o.weld) {
            auto entry = seams.ids.emplace(key,result.vertices+1);
            if (!entry.second) return entry.first->second;
            if (seams.data.is_open()) for (int i=0; i<3; ++i)
                if (key[i]==seams.low[i] || key[i]==seams.high[i]) {
                    seams.border.push_back({key,result.vertices+1});
                    break;
                }
        }
        vector("v",p);
        return ++result.vertices;
    }
    void triangle(Point a, Point b, Point c, const Point& outward) {
        const double area = dot(cross(b-a,c-a),outward);
        if (area==0) throw std::runtime_error("Degenerate terrain cut. Use a larger voxel pitch or shift the bounds.");
        if ((area<0) != (o.axis==Axis::FlipZ)) std::swap(b,c);
        const Point x=convert(a), y=convert(b), z=convert(c);
        auto n = cross(y-x,z-x);
        const double length=std::sqrt(dot(n,n));
        if (!(length>0)) throw std::runtime_error("Output precision collapses a triangle. Use region-local coordinates.");
        const uint64_t v[] = {vertex(a,x),vertex(b,y),vertex(c,z)};
        vector("vn",n*(1./length));
        ++result.triangles;
        buffer += 'f';
        for (auto id : v) {
            buffer += ' ';
            number(id);
            buffer += "//";
            number(result.triangles);
        }
        buffer += '\n';
        if (buffer.size()>64000) flush();
    }
};

// Freudenthal subdivision: all cubes use the same body diagonal. Every shared
// square chooses the same diagonal even in alternating-sign cases. Within a
// tetrahedron the scalar field is affine, so clipping its convex volume first
// and intersecting the resulting faces produces precisely matching cap edges.
struct Polygon {
    Point p[12]{};
    int count=0;

    void add(const Point& v) {
        for (int i=0; i<count; ++i) if (p[i]==v) return;
        if (count==12) throw std::runtime_error("Invalid convex cut topology.");
        p[count++] = v;
    }
    void order(const Point& normal) {
        if (count<=3) return;
        int k=0;
        for (int i=1; i<3; ++i) if (std::abs(normal[i])>std::abs(normal[k])) k=i;
        const int u=(k+1)%3, v=(k+2)%3;
        Point center{};
        for (int i=0; i<count; ++i) center = center+p[i];
        center = center*(1./count);
        auto angle = [&](const Point& a) { return std::atan2(a[v]-center[v],a[u]-center[u]); };
        std::sort(p,p+count,[&](const Point& a,const Point& b) { return angle(a)<angle(b); });
    }
    void emit(Writer& w, const Point& cell, const Point& outward) const {
        for (int j=2; j<count; ++j)
            w.triangle(cell+p[0],cell+p[j-1],cell+p[j],outward);
    }
};

struct Polyhedron {
    Polygon faces[10];
    int count=0;

    bool clip(int axis, double bound, int sign) {
        Polygon cap;
        int kept=0;
        bool inside=false, outside=false;
        for (int i=0; i<count; ++i) {
            const auto& face=faces[i];
            Polygon part;
            Point a=face.p[face.count-1];
            for (int j=0; j<face.count; ++j) {
                Point b=face.p[j];
                const double da=(a[axis]-bound)*sign, db=(b[axis]-bound)*sign;
                inside |= db>0;
                outside |= db<0;
                if ((da<0 && db>0) || (da>0 && db<0)) {
                    // Tetrahedral edges are coordinate axes or diagonals.
                    // Axis cuts preserve this property, so the new point has
                    // each varying coordinate exactly equal to the bound.
                    Point p=a;
                    for (int k=0; k<3; ++k) if (a[k]!=b[k]) p[k]=bound;
                    cap.add(p);
                    part.add(p);
                }
                if (db==0) cap.add(b);
                if (db>=0) part.add(b);
                a=b;
            }
            if (part.count>=3) faces[kept++]=part;
        }
        if (!inside) return false;
        if (outside && cap.count>=3) {
            Point n{};
            n[axis]=sign;
            cap.order(n);
            faces[kept++]=cap;
        }
        count=kept;
        return true;
    }
};

struct Cut {
    Point cell, low, high;
    bool lower[3], upper[3];

    Point normal(const Polygon& face) const {
        for (int k=0; k<3; ++k) {
            const double x=face.p[0][k];
            if (!(lower[k] && x==low[k]) && !(upper[k] && x==high[k])) continue;
            bool planar=true;
            for (int j=1; j<face.count; ++j) if (face.p[j][k]!=x) planar=false;
            if (planar) {
                Point n{};
                n[k]=x==low[k] ? -1. : 1.;
                return n;
            }
        }
        return {};
    }

    void tetra(Writer& w, const Coord& order, const double samples[8]) const {
        Point v[4] = {{},{},{},{1,1,1}};
        double d[4]={samples[0],0,0,samples[7]};
        Point outward{};
        int index=0;
        for (int i=0; i<3; ++i) {
            const int k=order[i];
            index |= 1<<k;
            v[i+1]=v[i];
            v[i+1][k]=1;
            d[i+1]=samples[index];
            outward[k]=d[i]-d[i+1];
        }
        if (*std::max_element(d,d+4)<=0) return;
        const bool solid = *std::min_element(d,d+4)>0;
        if (solid && !w.o.closed) return;
        Polyhedron body;
        body.count=4;
        for (int i=0; i<4; ++i) for (int j=0; j<4; ++j)
            if (j!=i) body.faces[i].add(v[j]);
        for (int k=0; k<3; ++k) {
            if (low[k]>0 && !body.clip(k,low[k],1)) return;
            if (high[k]<1 && !body.clip(k,high[k],-1)) return;
        }

        // Barycentric weights vanish exactly on shared simplex faces. Use the
        // same endpoint order on both sides for bit-identical intersections.
        auto value = [&](const Point& p) {
            const double a=p[order[0]], b=p[order[1]], c=p[order[2]];
            return (1-a)*d[0] + (a-b)*d[1] + (b-c)*d[2] + c*d[3];
        };
        Polygon contour;
        bool positive=false;
        for (int i=0; i<body.count; ++i) {
            const auto& face=body.faces[i];
            const Point n=w.o.closed ? normal(face) : Point{};
            const bool cap=n!=Point{};
            if (solid) {
                if (cap) face.emit(w,cell,n);
                continue;
            }
            Polygon part;
            Point a=face.p[face.count-1];
            double da=value(a);
            for (int j=0; j<face.count; ++j) {
                const Point b=face.p[j];
                const double db=value(b);
                // A surface may just graze a clipping plane from the discarded
                // side. Retain its exact patch in surface mode only.
                if (!w.o.closed && db==0) contour.add(b);
                if ((da>0)!=(db>0)) {
                    const Point& pos=da>0 ? a : b;
                    const Point& neg=da>0 ? b : a;
                    const double from=std::min(da,db);
                    Point p=neg + (pos-neg)*(-from/std::abs(da-db));
                    contour.add(p);
                    if (cap) part.add(p);
                }
                if (db>0) {
                    positive=true;
                    if (cap) part.add(b);
                }
                a=b;
                da=db;
            }
            if (cap) part.emit(w,cell,n);
        }
        if ((positive || !w.o.closed) && contour.count>=3) {
            contour.order(outward);
            contour.emit(w,cell,outward);
        }
    }
};

// Read each sample from its owning 32-cubed page, just like collisionSamples.
// Retain a small LRU of neighbors for successive chunks. No missing or failed
// read is silently substituted with camera geometry or an empty field.
struct Samples {
    struct Page {
        Key key{};
        uint64_t stamp=0;
        std::array<uint8_t,dim*dim*dim> values;
    };
    std::vector<Page> cache=std::vector<Page>(32);
    uint64_t clock=0;
    uint8_t air[dim*dim*dim]{};
    const uint8_t* neighbors[8]{};

    void load(const Region& r, Coord p, uint32_t lod, const dxcompute::TerrainSampler& sampler) {
        for (int i=0; i<8; ++i) {
            Key key{lod,p[0]+(i&1),p[1]+((i>>1)&1),p[2]+((i>>2)&1)};
            if (key.x>=r.worldPages[0] || key.y>=r.worldPages[1] || key.z>=r.worldPages[2] ||
                key.x>r.end[0]/dim || key.y>r.end[1]/dim || key.z>r.end[2]/dim) {
                neighbors[i]=air;
                continue;
            }
            Page* slot=&cache[0];
            for (auto& page : cache) {
                if (page.stamp && page.key==key) { slot=&page; break; }
                if (page.stamp<slot->stamp) slot=&page;
            }
            if (!slot->stamp || !(slot->key==key)) {
                if (!sampler(key,slot->values.data()))
                    throw std::runtime_error("Cannot read composed terrain page "+std::to_string(key.x)+", "+
                                             std::to_string(key.y)+", "+std::to_string(key.z)+". Retry on a stable scene.");
                slot->key=key;
            }
            slot->stamp=++clock;
            neighbors[i]=slot->values.data();
        }
    }

    int at(int x,int y,int z) const {
        int i=(x==dim) + 2*(y==dim) + 4*(z==dim);
        return neighbors[i][(x%dim)+dim*((z%dim)+dim*(y%dim))];
    }
};

void extract(Writer& w, Coord page, const Samples& data) {
    const Region& r=w.r;
    Coord start{}, end{}, base{};
    for (int k=0; k<3; ++k) {
        base[k]=page[k]*dim;
        start[k]=std::max(r.first[k],base[k]);
        end[k]=std::min(r.end[k],base[k]+dim);
    }
    for (int y=start[1]; y<end[1]; ++y)
        for (int z=start[2]; z<end[2]; ++z)
            for (int x=start[0]; x<end[0]; ++x) {
                const Coord cell{x,y,z};
                double d[8];
                int mask=0;
                for (int i=0; i<8; ++i) {
                    const int value=data.at(x-base[0]+(i&1),y-base[1]+((i>>1)&1),z-base[2]+((i>>2)&1));
                    if (value>127) mask |= 1<<i;
                    // Match computeMesh's >127 sign. Resolve samples exactly
                    // on the isovalue slightly toward air to avoid pinched links.
                    d[i]=value==127 ? -0.125 : double(value-127);
                }
                if (!mask || (mask==255 && !w.o.closed)) continue;
                Cut cut;
                bool boundary=false;
                for (int k=0; k<3; ++k) {
                    cut.cell[k]=cell[k];
                    cut.lower[k]=cell[k]==r.first[k];
                    cut.upper[k]=cell[k]+1==r.end[k];
                    boundary |= cut.lower[k] || cut.upper[k];
                    cut.low[k]=std::max(0.,r.lo[k]-cell[k]);
                    cut.high[k]=std::min(1.,r.hi[k]-cell[k]);
                }
                if (mask==255 && !boundary) continue;
                constexpr Coord orders[]={{0,1,2},{0,2,1},{1,0,2},{1,2,0},{2,0,1},{2,1,0}};
                for (const auto& order : orders) cut.tetra(w,order,d);
            }
}
}

TerrainEstimate estimateTerrain(const World& world, const TerrainExportOptions& options) {
    try { return Region(world,options).estimate; }
    catch (const std::invalid_argument&) { return {}; }
}

TerrainExportResult exportTerrainObj(const fs::path& path, const World& world,
                                     const dxcompute::TerrainSampler& sampler, const TerrainExportOptions& o) {
    TerrainExportResult report;
    try {
        const Region region(world,o);
        if (!sampler) throw std::invalid_argument("No composed terrain sampler.");
        const JobFiles files(path);
        Writer writer(region,o,report,files.dir);
        Samples data;
        auto proceed = [&] {
            if (!o.progress || o.progress(report.chunks,region.estimate.chunks,report.bytes)) return true;
            report.cancelled=true;
            report.error="Terrain export cancelled.";
            return false;
        };
        if (!proceed()) return report;
        for (int y=region.first[1]/dim; y<=(region.end[1]-1)/dim; ++y)
            for (int z=region.first[2]/dim; z<=(region.end[2]-1)/dim; ++z)
                for (int x=region.first[0]/dim; x<=(region.end[0]-1)/dim; ++x) {
                    const Coord page{x,y,z};
                    data.load(region,page,o.lod,sampler);
                    writer.seams.begin(region,page);
                    extract(writer,page,data);
                    writer.seams.finish();
                    writer.flush();
                    ++report.chunks;
                    if (!proceed()) return report;
                }
        if (!report.triangles) throw std::runtime_error("No terrain surface in this region at the selected LOD.");
        writer.out.close();
        fs::rename(files.dir/"mesh.obj",path);
        report.ok=true;
    } catch (const std::ios_base::failure& e) {
        report.error=std::string("Cannot write OBJ or seam data. Check free space and permissions. ")+e.what();
    } catch (const std::exception& e) {
        report.error=e.what();
    }
    return report;
}
}
