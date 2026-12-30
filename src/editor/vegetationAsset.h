#pragma once
#include "editor/vegetationVista.h"
#include "geometry/mesh.h"
#include <map>

namespace editor {class AssetBrowser;}
namespace editor::flora {
using namespace isolith::vegetation;
using Point = DirectX::XMFLOAT3;
namespace fs = std::filesystem;
struct Document {
    Asset asset; // local, untransformed streams
    Point pivot{}, rotation{}, offset{};
    float scale=1, tint=1;
    int resolution=128;
    std::array<std::string,3> sources;
    FootprintRecipe recipe;
    uint64_t bakedSource=0;
    VistaRecipe vistaRecipe, bakedVista;
    bool hasVista=false;
};
const std::map<std::string,Document>& library();
Model convert(const geometry::Mesh&,fs::path source={});
void assign(Document&,int level,const fs::path&);
Document fromStatic(const geometry::Mesh&);
Asset transform(const Document&);
void publish(Document);
void prepareFootprint(Document&); // Editor thread, GPU capture only when stale.
void finishFootprint(Document&,const std::atomic<bool>* cancel=nullptr); // CPU, private draft only.
void bakeFootprint(Document&);
Model previewPatch(const Document&,float yaw);
Document load(const fs::path&);
void initialize();
Model rasterize(const Model&,int resolution,int views,float yaw,float cutoff,bool crossed);
void drawInspector(const AssetBrowser&);
void assignTexture(Model&,const fs::path&);
void writeAsset(Document,const fs::path&);
void inspect(const std::string&);
void inspect(const geometry::Mesh&);
void open();
}
