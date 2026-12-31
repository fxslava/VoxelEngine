#include "editor/graphPanel.h"
#include "editor/panels/assetBrowser.h"
#include "graph/Runtime.h"
#include "scene/uuid.h"

#include <imgui.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <set>
#include <stdexcept>
#include <utility>

namespace sg {
namespace {
using std::string;
using Json = nlohmann::json;
namespace fs = std::filesystem;

string lower(string s) {
    for (char& c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
    return s;
}
bool enabled(const char* key) {
    const auto* value = std::getenv(key);
    return value && *value && *value != '0';
}
string uid() { return core::uuidToString(core::makeUUID()); }

const Definition* lookup(const Registry& r, const string& type) {
    const auto it = r.nodes.find(type);
    return it == r.nodes.end() ? nullptr : &it->second;
}
Node& node(Graph& g, const string& id) {
    for (auto& n : g.nodes) if (n.id == id) return n;
    throw std::runtime_error("Unknown node " + id);
}
const Port& port(Graph& g, const Registry& r, const string& id, const string& pin, bool output) {
    const auto& n = node(g, id);
    if (const auto* d = lookup(r, n.type))
        for (const auto& p : output ? d->outputs : d->inputs)
            if (p.id == pin) return p;
    throw std::runtime_error(n.type + " (" + id + ") has no " + (output ? "output " : "input ") + pin);
}
bool material(const Definition& d) {
    return d.domain.empty() || d.domain == "*" || d.domain == "Material";
}
template<class Pred>
void dropWires(Graph& g, Pred pred) {
    g.edges.erase(std::remove_if(g.edges.begin(), g.edges.end(), pred), g.edges.end());
}
} // namespace

Node& addNode(Graph& g, const Definition& d, float x, float y) {
    if (!material(d)) throw std::runtime_error(d.name + " is unavailable in Material");
    Node fresh;
    fresh.id = uid();
    fresh.type = d.id;
    fresh.x = x;
    fresh.y = y;
    g.nodes.push_back(std::move(fresh));
    if (g.root.empty())
        for (const auto& p : d.outputs)
            if (p.type == "SurfaceMaterial") {
                g.root = g.nodes.back().id;
                g.output = p.id;
                break;
            }
    return g.nodes.back();
}

void connect(Graph& g, const Registry& r, const Edge& e) {
    const auto& src = port(g, r, e.from, e.output, true);
    const auto& dst = port(g, r, e.to, e.input, false);
    if (dst.isStatic || src.type != dst.type)
        throw std::runtime_error("Cannot wire " + src.name + " (" + src.type + ") to " + dst.name +
                                 " (" + (dst.isStatic ? "static " : "") + dst.type + ")");
    // Reject a back edge before discarding the previous connection.
    std::set<string> visited;
    std::vector<string> todo{e.to};
    while (!todo.empty()) {
        auto id = todo.back();
        todo.pop_back();
        if (id == e.from) throw std::runtime_error("Cycle from " + e.from + " to " + e.to);
        if (visited.insert(id).second)
            for (const auto& wire : g.edges) if (wire.from == id) todo.push_back(wire.to);
    }
    dropWires(g, [&](const Edge& w) { return w.to == e.to && w.input == e.input; });
    g.edges.push_back(e);
}

namespace {
struct Pin {
    string id, port;
    bool out = false;
    bool matches(const Edge& e) const {
        return out ? e.from == id && e.output == port : e.to == id && e.input == port;
    }
    explicit operator bool() const { return !id.empty(); }
};

constexpr const char* defaultPath = "assets/materials/Mountain.isograph";

// Keep saves in the private content root, even when a source was imported from
// a different checkout or resolved through the read-only development map.
Path privateTarget(const Path& path) {
    const auto local = path.lexically_normal();
    if (local.parent_path() != "assets/materials" || local.filename().empty() ||
        local.filename().string().find_first_of(":*?\"<>|") != string::npos ||
        (local.extension() != ".isograph" && local.extension() != ".isoinstance"))
        throw std::runtime_error("Choose a local name under assets/materials using Save As");
    fs::create_directories(local.parent_path());
    return local;
}

struct Document {
    Graph graph, saved;
    std::deque<Graph> undo, redo;
    std::set<string> selected;
    string primary, message;
    Path path, base;
    bool dirty = false, changedAssets = false;
    bool instance() const { return !base.empty(); }
    void topology() const {
        if (instance()) throw std::runtime_error("Edit topology on the source graph, or Save As a graph.");
    }
    void select(const string& id = {}) {
        selected.clear();
        primary = id;
        if (!id.empty()) selected.insert(id);
    }
    void reset(Graph g, Path asset, Path source) {
        path = std::move(asset);
        base = std::move(source);
        graph = std::move(g);
        saved = graph;
        undo.clear();
        redo.clear();
        select(graph.root);
        dirty = path.empty();
        message.clear();
    }
    void open(const Path& asset) {
        Graph g;
        Path source;
        if (asset.empty()) g.id = uid();
        else {
            g = loadAsset(asset);
            if (lower(asset.extension().string()) == ".isoinstance") source = baseGraph(asset);
        }
        reset(std::move(g), asset, source);
    }
    void persist(const Path& asset) {
        const Path target = privateTarget(asset);
        Graph next = graph;
        if (target != path) next.id = uid();
        if (target.extension() == ".isoinstance") {
            const auto source = instance() ? base : path;
            if (source.empty() || (!instance() && dirty))
                throw std::runtime_error("Save the source graph before creating an instance.");
            saveInstance(next, source, target);
            if (!instance()) base = source;
        } else {
            save(next, target);
            base.clear();
        }
        if (target != path) {
            undo.clear();
            redo.clear();
        }
        path = target;
        graph.id = next.id;
        saved = graph;
        dirty = false;
        changedAssets = true;
        apply(path.generic_string());
        message = "Saved " + path.filename().string();
    }
    void checkpoint() {
        if (undo.size() == 80) undo.pop_front();
        undo.push_back(graph);
        redo.clear();
        dirty = true;
        message.clear();
    }
    void history(bool forward) {
        auto& src = forward ? redo : undo;
        auto& dst = forward ? undo : redo;
        if (src.empty()) return;
        dst.push_back(std::move(graph));
        graph = std::move(src.back());
        src.pop_back();
        select();
        dirty = true;
        message.clear();
    }
    void wire(const Edge& edge) {
        topology();
        Graph next = graph;
        connect(next, registry(), edge);
        checkpoint();
        graph.edges.swap(next.edges);
    }
    void output(const string& id, const string& pin) {
        topology();
        if (port(graph, registry(), id, pin, true).type != "SurfaceMaterial")
            throw std::runtime_error("Choose a SurfaceMaterial output");
        checkpoint();
        graph.root = id;
        graph.output = pin;
    }
    void removeSelection() {
        topology();
        if (selected.empty()) return;
        checkpoint();
        auto& nodes = graph.nodes;
        nodes.erase(std::remove_if(nodes.begin(), nodes.end(),
            [&](const Node& n) { return selected.count(n.id); }), nodes.end());
        dropWires(graph, [&](const Edge& e) { return selected.count(e.from) || selected.count(e.to); });
        if (selected.count(graph.root)) graph.root.clear();
        select();
    }
    void duplicate() {
        topology();
        if (selected.empty()) return;
        checkpoint();
        std::map<string, string> copies;
        for (const auto& original : undo.back().nodes) {
            if (!selected.count(original.id)) continue;
            auto n = original;
            n.x += 36;
            n.y += 56;
            copies[n.id] = uid();
            n.id = copies[n.id];
            graph.nodes.push_back(std::move(n));
        }
        for (const auto& e : undo.back().edges) {
            if (copies.count(e.to))
                graph.edges.push_back({copies.count(e.from) ? copies[e.from] : e.from,
                                       e.output, copies[e.to], e.input});
        }
        const auto last = copies.find(primary);
        select(last != copies.end() ? last->second : string{});
        for (const auto& copy : copies) selected.insert(copy.second);
    }
    string add(const string& type, const ImVec2& at, const string& id = {}) {
        topology();
        const auto* d = lookup(registry(), type);
        if (!d) throw std::runtime_error("Unknown type " + type);
        if (!id.empty())
            for (const auto& n : graph.nodes) if (n.id == id) throw std::runtime_error("Duplicate node ID");
        checkpoint();
        auto& n = addNode(graph, *d, at.x, at.y);
        if (!id.empty()) {
            if (graph.root == n.id) graph.root = id;
            n.id = id;
        }
        select(n.id);
        return n.id;
    }
};

// One optional, local single-request mailbox for repeatable in-editor testing.
// Every mutation passes through the document above. Commands never touch GPU state.
struct Probe {
    Json response;
    void run(Document& doc, int& geometry, int& channel, bool& fit) {
        constexpr auto file = "graph-command.json";
        std::error_code ec;
        if (!fs::exists(file, ec)) return;
        Json request;
        try {
            std::ifstream in(file);
            if (!in) return;
            request = Json::parse(in, nullptr, false);
            if (request.is_discarded()) return; // writer has not closed it yet
            in.close();
            if (!fs::remove(file, ec)) return;
            response = {{"ok", true}, {"message", ""}, {"token", request.value("token", "")}};
            const string op = request.at("op").get<string>();
            response["op"] = op;
            const string id = request.value("id", "");
            auto field = [&](const char* key) { return request.at(key).get<string>(); };
            if (op == "add") {
                response["id"] = doc.add(field("type"), {request.value("x", 0.f),request.value("y", 0.f)}, id);
                fit = true;
            } else if (op == "connect") {
                doc.wire({field("from"),field("output"),field("to"),field("input")});
            } else if (op == "save") doc.persist(request.value("path", doc.path.generic_string()));
            else if (op == "open") {
                doc.open(privateTarget(field("path")));
                fit = true;
            } else if (op == "view") {
                geometry = std::clamp(request.value("geometry", geometry), 0, 3);
                channel = std::clamp(request.value("channel", channel), 0, 7);
            } else if (op == "set") {
                const auto& p = port(doc.graph, registry(), id, field("port"), false);
                const auto& value = request.at("value");
                auto& n = node(doc.graph, id);
                if (doc.instance() && p.isStatic) throw std::runtime_error("Static specialization belongs to graph");
                if ((p.type == "Texture2D" || p.type == "TextureIndex")) {
                    auto asset = value.get<string>();
                    doc.checkpoint();
                    n.textures[p.id] = std::move(asset);
                } else {
                    if (!p.semantic.empty()) throw std::runtime_error("Wire semantic inputs to override");
                    Value v{};
                    if (value.is_array()) {
                        if (value.size() > 4) throw std::runtime_error("At most four components");
                        for (size_t i=0; i<value.size(); ++i) v[i]=value[i].get<float>();
                    } else v[0]=value.is_boolean() ? float(value.get<bool>()) : value.get<float>();
                    doc.checkpoint();
                    n.values[p.id]=v;
                }
            } else if (op == "remove") {
                node(doc.graph, id);
                doc.select(id);
                doc.removeSelection();
            } else if (op == "output") doc.output(id, field("port"));
            else if (op == "undo" || op == "redo") doc.history(op == "redo");
            else if (op != "status") throw std::runtime_error("Unknown graph command " + op);
        } catch (const std::exception& e) {
            response["ok"] = false;
            response["message"] = e.what();
        }
    }
    void reply(const Document& doc, const Preview& frame) {
        if (response.is_null()) return;
        response["path"] = doc.path.generic_string();
        response["graph"] = doc.graph.id;
        response["dirty"] = doc.dirty;
        response["root"] = doc.graph.root;
        response["nodes"] = Json::object();
        response["edges"] = Json::array();
        response["registry"] = Json::object();
        for (const auto& n : doc.graph.nodes) {
            response["nodes"][n.id] = n.type;
            response["values"][n.id] = n.values;
        }
        for (const auto& e : doc.graph.edges)
            response["edges"].push_back({{"from",e.from},{"output",e.output},{"to",e.to},{"input",e.input}});
        for (const auto& [id,d] : registry().nodes) {
            Json def = {{"name",d.name},{"inputs",Json::object()},{"outputs",Json::object()}};
            for (const auto& p : d.inputs) {
                def["inputs"][p.id] = p.type;
                def["defaults"][p.id] = p.value;
            }
            for (const auto& p : d.outputs) def["outputs"][p.id] = p.type;
            response["registry"][id] = std::move(def);
        }
        response["diagnostics"] = registry().diagnostics;
        response["error"] = frame.error;
        response["status"] = frame.status;
        response["pending"] = frame.pending;
        response["image"] = frame.image;
        constexpr auto tmp = "graph-response.tmp";
        std::ofstream out(tmp);
        out << response.dump(2, ' ', false, Json::error_handler_t::replace);
        out.close();
        if (!out) return;
        std::error_code ec;
        fs::rename(tmp, "graph-response.json", ec);
        if (!ec) response = Json{};
    }
};

using Point = ImVec2;
Point plus(Point a, Point b) { return {a.x+b.x,a.y+b.y}; }
Point minus(Point a, Point b) { return {a.x-b.x,a.y-b.y}; }
Point scale(Point a, float m) { return {a.x*m,a.y*m}; }
ImU32 pinColor(const string& type) {
    if (type == "SurfaceMaterial") return IM_COL32(236,178,88,255);
    if (type == "Texture2D" || type == "TextureIndex" || type == "SamplerState") return IM_COL32(200,149,240,255);
    if (type == "float") return IM_COL32(105,211,179,255);
    if (type == "float2") return IM_COL32(120,189,253,255);
    if (type == "float3") return IM_COL32(253,148,133,255);
    if (type == "float4") return IM_COL32(223,144,192,255);
    return IM_COL32(186,199,213,255);
}
void drawWire(ImDrawList& list, Point a, Point b, ImU32 rgb, float zoom) {
    const float tangent = std::clamp(std::abs(b.x-a.x)*.5f, 45*zoom, 180*zoom);
    list.AddBezierCubic(a,{a.x+tangent,a.y},{b.x-tangent,b.y},b,rgb,2.f);
}
struct Layout {
    Point pos, size;
    const Definition* def = nullptr;
    bool folded = false;
    Point pin(size_t index, bool output) const {
        return plus(pos,{output ? size.x : 0.f, 47.f+float(index)*23.f});
    }
    bool inside(Point p) const {
        return pos.x <= p.x && p.x <= pos.x+size.x && pos.y <= p.y && p.y <= pos.y+size.y;
    }
};
using Socket = std::pair<string,string>;
struct Canvas {
    Point pan{40,40}, origin{}, insertion{};
    float zoom = .8f;
    bool fit = true, moving = false, moved = false, overview = true;
    string centerNode;
    Pin wire;
    char query[128]{};

    Point screen(Point p) const { return plus(plus(origin,pan),scale(p,zoom)); }
    Point local(Point p) const { return scale(minus(minus(p,origin),pan),1.f/zoom); }
    void frame(const std::vector<Layout>& boxes, Point extent) {
        fit = false;
        if (boxes.empty()) { pan = {40,40}; zoom = .85f; return; }
        Point lo = boxes.front().pos, hi = lo;
        for (const auto& b : boxes) {
            lo = {std::min(lo.x,b.pos.x),std::min(lo.y,b.pos.y)};
            hi = {std::max(hi.x,b.pos.x+b.size.x),std::max(hi.y,b.pos.y+b.size.y)};
        }
        zoom = std::clamp(std::min((extent.x-64)/(hi.x-lo.x),(extent.y-64)/(hi.y-lo.y)),.24f,1.f);
        pan = scale(minus(extent,scale(plus(hi,lo),zoom)),.5f);
    }
    void menu(Document& doc) {
        if (!ImGui::BeginPopup("Add node")) return;
        if (ImGui::IsWindowAppearing()) {
            query[0] = '\0';
            ImGui::SetKeyboardFocusHere();
        }
        const float libraryWidth=std::min(24.f*ImGui::GetFontSize(),.8f*ImGui::GetMainViewport()->WorkSize.x);
        ImGui::SetNextItemWidth(libraryWidth);
        ImGui::InputTextWithHint("##search","Search nodes or categories",query,sizeof query);
        const auto pattern = lower(query);
        std::multimap<string,const Definition*> matches;
        for (const auto& [id,d] : registry().nodes) {
            if (!material(d)) continue;
            if (lower(d.category+" "+d.name+" "+id).find(pattern) != string::npos)
                matches.emplace(d.category+" / "+d.name,&d);
        }
        const float height=std::min(.5f*ImGui::GetMainViewport()->WorkSize.y,
                                    ImGui::GetTextLineHeightWithSpacing()*float(std::max<size_t>(1,matches.size())));
        if (ImGui::BeginChild("library",{libraryWidth,height})) {
            if (matches.empty()) ImGui::TextDisabled("No compatible nodes");
            for (const auto& [label,d] : matches) {
                ImGui::PushID(d->id.c_str());
                if (ImGui::Selectable(label.c_str())) {
                    doc.add(d->id,insertion);
                    ImGui::CloseCurrentPopup();
                }
                ImGui::SetItemTooltip("%s\n%s",d->id.c_str(),d->doc.c_str());
                ImGui::PopID();
            }
        }
        ImGui::EndChild();
        ImGui::EndPopup();
    }
    void draw(Document&, const string& error, bool add);
};

void Canvas::draw(Document& doc, const string& error, bool add) {
    origin = ImGui::GetCursorScreenPos();
    Point area = ImGui::GetContentRegionAvail();
    area.x = std::max(area.x,1.f);
    area.y = std::max(area.y,1.f);
    ImGui::InvisibleButton("##canvas",area,ImGuiButtonFlags_MouseButtonLeft |
                            ImGuiButtonFlags_MouseButtonRight | ImGuiButtonFlags_MouseButtonMiddle);
    const auto& io = ImGui::GetIO();
    const Point mouse = io.MousePos;
    const bool hover = ImGui::IsItemHovered();
    if (hover && io.MouseWheel != 0) {
        const Point before = local(mouse);
        zoom = std::clamp(zoom * std::pow(1.13f,io.MouseWheel),.18f,1.8f);
        pan = plus(pan,minus(mouse,screen(before)));
    }
    if (ImGui::IsItemActive() && ImGui::IsMouseDragging(2)) pan = plus(pan,io.MouseDelta);

    const auto& g = doc.graph;
    std::vector<Layout> boxes;
    std::map<Socket,Point> inputs, outputs;
    std::map<Socket,ImU32> palette;
    // Fit large libraries without shrinking every pin to a few pixels. The
    // compact layout is view-only, never persisted to the graph.
    std::set<Socket> connectedInputs, connectedOutputs;
    for (const auto& e : g.edges) {
        connectedOutputs.insert({e.from,e.output});
        connectedInputs.insert({e.to,e.input});
    }
    float top = 0, bottom = 0;
    for (const auto& n : g.nodes) {
        top = std::min(top,n.y);
        bottom = std::max(bottom,n.y);
    }
    const float compression = overview && bottom-top > 1500 ? std::max(.25f,850.f/(bottom-top)) : 1.f;
    for (const auto& n : g.nodes) {
        const auto* d = lookup(registry(),n.type);
        const bool fold = overview && d && d->inputs.size() > 9;
        size_t rows = 0;
        if (d) for (const auto& p : d->inputs)
            if (!fold || connectedInputs.count({n.id,p.id})) ++rows;
        rows = d ? std::max(rows,d->outputs.size()) : 1;
        boxes.push_back({{n.x,n.y*compression},{260,43.f+float(rows)*23},d,fold});
    }
    if (compression != 1.f) {
        std::vector<Layout*> sorted;
        for (auto& box : boxes) sorted.push_back(&box);
        std::stable_sort(sorted.begin(),sorted.end(),[](auto* a,auto* b) {return a->pos.y < b->pos.y;});
        for (auto* b : sorted) {
            for (const auto* a : sorted) {
                if (a == b) break;
                if (std::abs(a->pos.x-b->pos.x)<a->size.x)
                    b->pos.y = std::max(b->pos.y,a->pos.y+a->size.y+25);
            }
        }
    }
    for (size_t i=0; i<boxes.size(); ++i) {
        const auto& n = g.nodes[i];
        const auto& b = boxes[i];
        const auto* d = b.def;
        if (!d) continue;
        if (centerNode == n.id) {
            zoom = 1;
            pan = minus(scale(area,.5f),plus(b.pos,scale(b.size,.5f)));
            fit = false;
        }
        size_t row = 0;
        for (const auto& p : d->inputs)
            if (!b.folded || connectedInputs.count({n.id,p.id}))
                inputs[{n.id,p.id}] = b.pin(row++,false);
        for (size_t j=0; j<d->outputs.size(); ++j) {
            const Socket k{n.id,d->outputs[j].id};
            outputs[k] = b.pin(j,true);
            palette[k] = pinColor(d->outputs[j].type);
        }
    }
    centerNode.clear();
    if (fit) frame(boxes,area);
    auto& list = *ImGui::GetWindowDrawList();
    list.PushClipRect(origin,plus(origin,area),true);
    list.AddRectFilled(origin,plus(origin,area),IM_COL32(21,25,31,255));
    const float grid = (zoom < .5f ? 96.f : 48.f)*zoom;
    for (float x=std::fmod(pan.x,grid); x<area.x; x+=grid)
        list.AddLine(plus(origin,{x,0}),plus(origin,{x,area.y}),IM_COL32(33,39,47,255));
    for (float y=std::fmod(pan.y,grid); y<area.y; y+=grid)
        list.AddLine(plus(origin,{0,y}),plus(origin,{area.x,y}),IM_COL32(33,39,47,255));
    for (const auto& e : g.edges) {
        const Socket a{e.from,e.output}, b{e.to,e.input};
        if (outputs.count(a) && inputs.count(b))
            drawWire(list,screen(outputs.at(a)),screen(inputs.at(b)),palette.at(a),zoom);
    }
    Pin hit;
    string pick, tip;
    const float font = 15.f*zoom;
    auto label = [&](Point p, const string& text, float width, ImU32 c, bool right=false) {
        const auto at = screen(p);
        const ImVec4 clip{at.x,at.y,at.x+width*zoom,at.y+21*zoom};
        float start = at.x;
        if (right) start += std::max(0.f,width*zoom-ImGui::GetFont()->CalcTextSizeA(
            font,10000,0,text.c_str()).x);
        list.AddText(nullptr,font,{start,at.y},c,text.c_str(),nullptr,0,&clip);
    };
    for (size_t i=0; i<boxes.size(); ++i) {
        const auto& n = g.nodes[i];
        const auto& b = boxes[i];
        const bool root = n.id == g.root;
        const bool selected = doc.selected.count(n.id) != 0;
        const bool invalid = !b.def || error.find(n.id) != string::npos ||
            error.find(n.type) != string::npos || (b.def && error.find(b.def->file.filename().string()) != string::npos);
        const auto lo = screen(b.pos), hi = screen(plus(b.pos,b.size));
        const auto edge = invalid ? IM_COL32(245,102,100,255) : selected ? IM_COL32(109,222,205,255)
                          : root ? IM_COL32(232,177,89,255) : IM_COL32(66,80,94,255);
        list.AddRectFilled(plus(lo,{3,4}),plus(hi,{3,4}),IM_COL32(0,0,0,80),6);
        list.AddRectFilled(lo,hi,IM_COL32(36,43,53,255),6);
        list.AddRectFilled(lo,{hi.x,lo.y+31*zoom},root ? IM_COL32(99,71,41,255) :
            IM_COL32(35,73,79,255),6,ImDrawFlags_RoundCornersTop);
        list.AddRect(lo,hi,edge,6,0,selected || invalid ? 2.f : 1.f);
        label(plus(b.pos,{12,8}),b.def ? b.def->name : n.type,root ? 186.f : 236.f,IM_COL32_WHITE);
        if (root) label(plus(b.pos,{195,8}),"OUT",52,IM_COL32(247,199,120,255),true);
        if (hover && b.inside(local(mouse))) {
            pick = n.id;
            hit = {};
            tip = b.def ? b.def->doc : "Implementation missing";
            if (invalid) tip += "\n" + error;
        }
        if (!b.def) {
            label(plus(b.pos,{10,39}),"Missing definition",210,edge);
            continue;
        }
        if (b.folded && !std::any_of(b.def->inputs.begin(),b.def->inputs.end(),
              [&](const Port& p){ return connectedInputs.count({n.id,p.id}); }))
            label(plus(b.pos,{10,39}),n.id,122,IM_COL32(174,194,215,255));
        for (bool out : {false,true}) {
            const auto& pins = out ? b.def->outputs : b.def->inputs;
            for (size_t j=0; j<pins.size(); ++j) {
                const Port& p = pins[j];
                if (b.folded && !out && !inputs.count({n.id,p.id})) continue;
                const auto point = out ? b.pin(j,true) : inputs.at({n.id,p.id});
                const auto center = screen(point);
                const auto delta = minus(mouse,center);
                const bool hot = hover && delta.x*delta.x+delta.y*delta.y < 100;
                const auto tint = pinColor(p.type);
                const float radius = std::max(3.f,5.f*zoom)+(hot ? 2 : 0);
                if (p.isStatic)
                    list.AddRectFilled(minus(center,{radius,radius}),plus(center,{radius,radius}),tint,1);
                else if ((out ? connectedOutputs : connectedInputs).count({n.id,p.id}))
                    list.AddCircleFilled(center,radius,tint);
                else list.AddCircle(center,radius,tint,12,1.7f);
                const float w = out ? 105.f : 125.f;
                label(plus(point,{out ? -w-10 : 11,-7.5f}),p.name,w,tint,out);
                if (hot) {
                    hit = {n.id,p.id,out};
                    tip = p.name+"  /  "+p.type+"\n"+p.doc;
                    if (!p.semantic.empty()) tip += "\nContext: "+p.semantic;
                    if (p.isStatic) tip += "\nCompile-time property";
                }
            }
        }
    }
    if (wire) {
        const auto& pins = wire.out ? outputs : inputs;
        const auto it = pins.find({wire.id,wire.port});
        if (it != pins.end()) {
            const Point center = screen(it->second);
            drawWire(list,wire.out ? center : mouse,wire.out ? mouse : center,IM_COL32_WHITE,zoom);
        }
    }
    if (boxes.empty()) list.AddText(plus(origin,{24,30}),IM_COL32(171,183,197,255),
                                   "Right-click to add the first node");
    list.PopClipRect();
    if (!tip.empty()) ImGui::SetTooltip("%s",tip.c_str());
    if (hover && ImGui::IsMouseClicked(0)) {
        if (hit && !doc.instance()) {
            if (io.KeyAlt) {
                doc.checkpoint();
                dropWires(doc.graph,[&](const Edge& e) { return hit.matches(e); });
            } else wire = hit;
        } else if (!pick.empty()) {
            if (io.KeyCtrl || io.KeyShift) {
                if (doc.selected.erase(pick)) doc.primary = doc.selected.empty() ? "" : *doc.selected.begin();
                else { doc.selected.insert(pick); doc.primary = pick; }
            } else if (!doc.selected.count(pick)) doc.select(pick);
            else doc.primary = pick;
            if (ImGui::IsMouseDoubleClicked(0)) {
                overview = false;
                centerNode = pick;
            }
            moving = !doc.instance() && doc.selected.count(pick);
            moved = false;
        } else doc.select();
    }
    if (moving && ImGui::IsMouseDragging(0)) {
        if (!moved) doc.checkpoint();
        moved = true;
        for (auto& n : doc.graph.nodes) if (doc.selected.count(n.id)) {
            n.x += io.MouseDelta.x/zoom;
            n.y += io.MouseDelta.y/(zoom*compression);
        }
    }
    if (!ImGui::IsMouseDown(0)) {
        moving = false;
        if (wire && hit && wire.out != hit.out && ImGui::IsMouseReleased(0)) {
            const auto& a = wire.out ? wire : hit;
            const auto& b = wire.out ? hit : wire;
            try { doc.wire({a.id,a.port,b.id,b.port}); }
            catch (const std::exception& e) { doc.message = e.what(); }
        }
        wire = {};
    }
    if (!doc.instance() && (add || (hover && ImGui::IsMouseClicked(1)))) {
        insertion = add ? local(plus(origin,scale(area,.42f))) : local(mouse);
        insertion.y /= compression;
        ImGui::OpenPopup("Add node");
    }
    menu(doc);
}

bool numericEditor(const Port& p, Value& value) {
    if (p.type == "bool") {
        bool b = value[0] != 0;
        const bool edited = ImGui::Checkbox("##value",&b);
        value[0] = float(b);
        return edited;
    }
    constexpr auto clamp = ImGuiSliderFlags_AlwaysClamp;
    if (p.type == "int" || p.type == "uint") {
        int v = int(value[0]);
        const bool edited = ImGui::DragInt("##value",&v,1,int(p.minimum),int(p.maximum),"%d",clamp);
        value[0] = float(v);
        return edited;
    }
    const auto count = p.type == "float" ? 1 : p.type == "float2" ? 2 :
                       p.type == "float3" ? 3 : p.type == "float4" ? 4 : 0;
    if (count == 0) {
        ImGui::TextDisabled("%s",p.type == "SamplerState" ? "Domain sampler" : "Connect a compatible output");
        return false;
    }
    if (lower(p.editor) == "color") {
        if (count == 3) return ImGui::ColorEdit3("##value",value.data(),ImGuiColorEditFlags_Float);
        if (count == 4) return ImGui::ColorEdit4("##value",value.data(),ImGuiColorEditFlags_Float);
    }
    const float speed = std::clamp((p.maximum-p.minimum)*.005f,.0001f,.02f);
    return ImGui::DragScalarN("##value",ImGuiDataType_Float,value.data(),count,speed,
                              &p.minimum,&p.maximum,"%.4g",clamp);
}

bool textureEditor(string& text) {
    char buf[1024]{};
    std::snprintf(buf,sizeof buf,"%s",text.c_str());
    bool edited = ImGui::InputTextWithHint("##texture","Drop texture or enter asset path",buf,sizeof buf);
    if (edited) text = buf;
    if (ImGui::BeginDragDropTarget()) {
        if (const auto* payload = ImGui::AcceptDragDropPayload(editor::kAssetDragDropId)) {
            const string uri = static_cast<const char*>(payload->Data);
            if (uri.rfind("file://",0) == 0) {
                text = uri.substr(7);
                edited = true;
            }
        }
        ImGui::EndDragDropTarget();
    }
    return edited;
}

struct Panel {
    Document doc;
    Canvas canvas;
    Probe probe;
    int geometry = 1, channel = 0;
    const bool test = enabled("ISOLITH_GRAPH_TEST");
    bool open = test || enabled("ISOLITH_GRAPH_EDITOR");
    bool focused = false, focusNext = false, initialized = false, source = false;
    bool requested = false, saveInstanceMode = false;
    Path requestedPath;
    char name[128]{};
    string editing;

    template<class Fn>
    void attempt(Fn&& fn) {
        try { fn(); }
        catch (const std::exception& e) { doc.message = e.what(); }
    }
    void request(Path path) {
        open = focusNext = requested = true;
        requestedPath = std::move(path);
    }
    void loadRequested() {
        requested = false;
        initialized = true;
        attempt([&] {
            doc.open(requestedPath);
            canvas = {};
            editing.clear();
        });
    }
    void saveAs(bool instance) {
        name[0] = '\0';
        saveInstanceMode = instance;
        ImGui::OpenPopup("Save As");
    }
    void dialogs() {
        if (requested) {
            if (doc.dirty) {
                requested = false;
                ImGui::OpenPopup("Unsaved graph");
            } else loadRequested();
        }
        if (ImGui::BeginPopupModal("Unsaved graph",nullptr,ImGuiWindowFlags_AlwaysAutoResize)) {
            ImGui::TextUnformatted("Discard the current draft and switch graphs?");
            if (ImGui::Button("Discard draft")) { loadRequested(); ImGui::CloseCurrentPopup(); }
            ImGui::SameLine();
            if (ImGui::Button("Keep editing")) ImGui::CloseCurrentPopup();
            ImGui::EndPopup();
        }
        if (ImGui::BeginPopupModal("Save As",nullptr,ImGuiWindowFlags_AlwaysAutoResize)) {
            ImGui::TextUnformatted(saveInstanceMode ? "New material instance" : "New material graph");
            if (ImGui::IsWindowAppearing()) ImGui::SetKeyboardFocusHere();
            ImGui::SetNextItemWidth(315);
            const bool enter = ImGui::InputTextWithHint("##name","Asset name",name,sizeof name,
                                                        ImGuiInputTextFlags_EnterReturnsTrue);
            const string stem = name;
            const Path path = Path("assets/materials") / (stem + (saveInstanceMode ? ".isoinstance" : ".isograph"));
            bool valid = !stem.empty() && stem.find_first_of("\\/:*?\"<>|") == string::npos;
            std::error_code ec;
            valid = valid && !fs::exists(path,ec) && !ec;
            if (!valid) ImGui::TextDisabled("Enter a new file name without a directory.");
            else ImGui::TextDisabled("%s",path.generic_string().c_str());
            ImGui::BeginDisabled(!valid);
            if ((ImGui::Button("Create") || enter) && valid) {
                attempt([&] { doc.persist(path); });
                ImGui::CloseCurrentPopup();
            }
            ImGui::EndDisabled();
            ImGui::SameLine();
            if (ImGui::Button("Cancel")) ImGui::CloseCurrentPopup();
            ImGui::EndPopup();
        }
    }
    void properties() {
        if (doc.primary.empty()) {
            ImGui::TextWrapped("Select a node to inspect its inputs and outputs.");
            return;
        }
        auto& n = node(doc.graph,doc.primary);
        const auto* def = lookup(registry(),n.type);
        if (!def) {
            ImGui::TextWrapped("Definition missing for %s",n.type.c_str());
            return;
        }
        ImGui::PushID(n.id.c_str());
        ImGui::SeparatorText(def->name.c_str());
        ImGui::TextDisabled("%s",n.type.c_str());
        ImGui::SetItemTooltip("%s  /  %s:%zu",n.id.c_str(),def->file.generic_string().c_str(),def->line);
        if (!def->doc.empty()) ImGui::TextWrapped("%s",def->doc.c_str());
        if (doc.instance()) ImGui::TextDisabled("Instance of %s",doc.base.filename().string().c_str());
        // Plane names and scale controls belong to the reflected resource
        // schema. The UI needs no knowledge of the sampling function.
        if (std::any_of(def->inputs.begin(),def->inputs.end(),[](auto& p){return p.editor.rfind("pbr.",0)==0;})) {
            auto bindSet=[&](const Path& path) {
                attempt([&]{
                    const auto info=Json::parse(std::ifstream(path));
                    float width=info.at("metres").get<float>();
                    if(info.at("version")!=1 || !(width>0)) throw std::runtime_error("Invalid scan dimensions");
                    doc.checkpoint();
                    for(const auto& p:def->inputs) {
                        if(p.isStatic && doc.instance()) continue;
                        if(p.editor.rfind("pbr.",0)==0 && (p.type=="Texture2D" || p.type=="TextureIndex"))
                            n.textures[p.id]=path.generic_string()+"#"+p.editor.substr(4);
                        if(p.editor=="tileWidth" && !n.values.count(p.id)) n.values[p.id]={width};
                    }
                });
            };
            ImGui::SetNextItemWidth(-1);
            if(ImGui::BeginCombo("##set","PBR texture set")) {
                std::error_code ec;
                for(const auto& f:fs::recursive_directory_iterator("assets/materials",ec))
                    if(f.path().extension()==".isopbr" && ImGui::Selectable(f.path().generic_string().c_str()))
                        bindSet(f.path());
                ImGui::EndCombo();
            }
            if(ImGui::BeginDragDropTarget()) {
                if(const auto* payload=ImGui::AcceptDragDropPayload("ISOLITH_PBR_SET")) {
                    string uri=static_cast<const char*>(payload->Data);
                    if(uri.rfind("file://",0)==0) bindSet(uri.substr(7));
                }
                ImGui::EndDragDropTarget();
            }
            ImGui::SetItemTooltip("Bind all packed planes. Preserve authored tiling or use the scan width.");
        }
        for (const auto& p : def->outputs) {
            if (p.type != "SurfaceMaterial" || doc.instance()) continue;
            ImGui::PushID(p.id.c_str());
            const bool root = doc.graph.root == n.id && doc.graph.output == p.id;
            if (ImGui::RadioButton(("Graph output / "+p.name).c_str(),root) && !root) doc.output(n.id,p.id);
            ImGui::PopID();
        }
        for (const auto& p : def->inputs) {
            ImGui::PushID(p.id.c_str());
            const Pin pin{n.id,p.id,false};
            const auto& edges = doc.graph.edges;
            const auto it = std::find_if(edges.begin(),edges.end(),[&](const Edge& e){return pin.matches(e);});
            ImGui::TextUnformatted(p.name.c_str());
            ImGui::SetItemTooltip("%s  /  %s%s\n%s",p.id.c_str(),p.type.c_str(),
                                  p.isStatic ? " / static" : "",p.doc.c_str());
            if (it != edges.end()) {
                ImGui::TextDisabled("From %s.%s",it->from.c_str(),it->output.c_str());
                if (!doc.instance() && ImGui::SmallButton("Disconnect")) {
                    doc.checkpoint();
                    dropWires(doc.graph,[&](const Edge& e) { return pin.matches(e); });
                }
            } else if (!p.semantic.empty()) {
                ImGui::TextDisabled("Context / %s",p.semantic.c_str());
            } else {
                const bool texture = (p.type == "Texture2D" || p.type == "TextureIndex");
                auto v = n.values.count(p.id) ? n.values.at(p.id) : p.value;
                auto t = n.textures.count(p.id) ? n.textures.at(p.id) : p.texture;
                const auto key = n.id+"."+p.id;
                ImGui::BeginDisabled(p.isStatic && doc.instance());
                ImGui::SetNextItemWidth(-1);
                const bool change = texture ? textureEditor(t) : numericEditor(p,v);
                if (change) {
                    if (editing != key) doc.checkpoint();
                    editing = key;
                    if (texture) n.textures[p.id] = std::move(t);
                    else n.values[p.id] = v;
                    doc.dirty = true;
                }
                if (editing == key && (!ImGui::IsItemActive() || ImGui::IsItemDeactivated())) editing.clear();
                if (p.isStatic) ImGui::SetItemTooltip("Compile-time specialization");
                if (ImGui::BeginPopupContextItem("property actions")) {
                    if (ImGui::MenuItem(doc.instance() ? "Restore base value" : "Restore declared default")) {
                        attempt([&] {
                            Graph base;
                            if (doc.instance()) base = loadAsset(doc.base);
                            const Node original = doc.instance() ? node(base,n.id) : Node{};
                            doc.checkpoint();
                            n.textures.erase(p.id);
                            n.values.erase(p.id);
                            if (original.values.count(p.id)) n.values[p.id] = original.values.at(p.id);
                            if (original.textures.count(p.id)) n.textures[p.id] = original.textures.at(p.id);
                        });
                    }
                    ImGui::EndPopup();
                }
                ImGui::EndDisabled();
            }
            ImGui::PopID();
        }
        ImGui::PopID();
    }

    void toolbar(bool& add) {
        const auto& io = ImGui::GetIO();
        const bool keys = focused && !io.WantTextInput && !ImGui::IsAnyItemActive() &&
            !ImGui::IsPopupOpen(nullptr,ImGuiPopupFlags_AnyPopup);
        auto pressed = [&](ImGuiKey k) { return keys && io.KeyCtrl && ImGui::IsKeyPressed(k,false); };
        if (ImGui::Button("Open")) ImGui::OpenPopup("Graphs");
        if (ImGui::BeginPopup("Graphs")) {
            if (ImGui::MenuItem("New graph")) request({});
            ImGui::Separator();
            for (const auto& asset : assets())
                if (ImGui::MenuItem(asset.c_str())) request(asset);
            ImGui::EndPopup();
        }
        ImGui::SameLine();
        if (ImGui::Button("Save") || pressed(ImGuiKey_S)) {
            if (doc.path.empty() || doc.path.parent_path() != "assets/materials") saveAs(doc.instance());
            else attempt([&] { doc.persist(doc.path); });
        }
        ImGui::SetItemTooltip("Ctrl+S   Save the draft and update any existing assignments");
        ImGui::SameLine();
        if (ImGui::Button("Save As")) saveAs(false);
        ImGui::SetItemTooltip("Duplicate as an independent graph");
        ImGui::SameLine();
        ImGui::BeginDisabled(doc.path.empty() || (!doc.instance() && doc.dirty));
        if (ImGui::Button("Instance")) saveAs(true);
        ImGui::EndDisabled();
        ImGui::SetItemTooltip("Save the source first. An instance stores only parameter overrides.");
        ImGui::SameLine();
        ImGui::BeginDisabled(doc.undo.empty());
        if (ImGui::Button("Undo") || (!io.KeyShift && pressed(ImGuiKey_Z))) doc.history(false);
        ImGui::EndDisabled();
        ImGui::SameLine();
        ImGui::BeginDisabled(doc.redo.empty());
        if (ImGui::Button("Redo") || pressed(ImGuiKey_Y) || (io.KeyShift && pressed(ImGuiKey_Z))) doc.history(true);
        ImGui::EndDisabled();
        ImGui::SameLine();
        ImGui::BeginDisabled(doc.instance());
        add = ImGui::Button("+ Node");
        ImGui::SameLine();
        ImGui::BeginDisabled(doc.selected.empty());
        if ((ImGui::Button("Duplicate") || pressed(ImGuiKey_D)) && !doc.instance()) doc.duplicate();
        ImGui::SameLine();
        if ((ImGui::Button("Delete") || (keys && ImGui::IsKeyPressed(ImGuiKey_Delete,false))) && !doc.instance())
            doc.removeSelection();
        ImGui::EndDisabled();
        ImGui::EndDisabled();
        ImGui::SameLine();
        if (ImGui::Button("Fit") || (keys && ImGui::IsKeyPressed(ImGuiKey_F,false))) {
            canvas.fit = canvas.overview = true;
        }
        ImGui::SameLine();
        if (ImGui::Button("All pins")) {
            canvas.overview = false;
            canvas.centerNode = doc.primary;
            canvas.fit = doc.primary.empty();
        }
        ImGui::SetItemTooltip("Double-click a node to reveal all pins. F restores the overview.");
        ImGui::SameLine();
        ImGui::Checkbox("HLSL",&source);
        ImGui::TextColored(ImVec4(.47f,.87f,.79f,1),"%s%s",doc.path.empty() ? "Untitled graph" :
                           doc.path.generic_string().c_str(),doc.dirty ? " *" : "");
        ImGui::SameLine();
        ImGui::TextDisabled("/  %zu nodes    %zu links    %.0f%%",doc.graph.nodes.size(),
                            doc.graph.edges.size(),canvas.zoom*100);
        if (!doc.message.empty()) {
            ImGui::SameLine();
            ImGui::TextColored(ImVec4(.99f,.78f,.45f,1),"%s",doc.message.c_str());
            ImGui::SetItemTooltip("%s",doc.message.c_str());
        }
    }
    void sidebar(const Preview& frame) {
        static const char* shapes[] = {"Plane","Sphere","Cube","Terrain"};
        static const char* channels[] = {"Lit","Albedo","Normal","Height","Roughness","AO","Projections","Blend weights"};
        const float w = ImGui::GetContentRegionAvail().x;
        ImGui::SetNextItemWidth(w*.40f);
        ImGui::Combo("##shape",&geometry,shapes,IM_ARRAYSIZE(shapes));
        ImGui::SameLine();
        ImGui::SetNextItemWidth(-1);
        ImGui::Combo("##channel",&channel,channels,IM_ARRAYSIZE(channels));
        const float size = std::min(w,278.f);
        if (frame.image) ImGui::Image(ImTextureID(frame.image),{size,size});
        else ImGui::TextDisabled("Waiting for GPU preview");
        if (frame.pending) ImGui::TextColored({1,.77f,.4f,1},"Compiling...");
        else if(frame.status.rfind("ready ",0)==0) {
            ImGui::TextColored({.48f,.85f,.69f,1},"Ready");
            ImGui::SameLine();
            ImGui::TextDisabled("Shader and cache details");
            ImGui::SetItemTooltip("%s",frame.status.c_str());
        } else ImGui::TextWrapped("%s",frame.status.c_str());
        ImGui::BeginDisabled(frame.pending || !frame.error.empty() || !frame.image);
        if (ImGui::Button("Apply")) {
            if (doc.path.empty() || doc.path.parent_path() != "assets/materials")
                doc.message = "Use Save As to create a local graph before applying";
            else attempt([&]{ doc.persist(doc.path); });
        }
        ImGui::EndDisabled();
        ImGui::SetItemTooltip("Save this revision and refresh layers that use it");
        ImGui::SameLine();
        if (ImGui::Button("Revert")) {
            doc.checkpoint();
            doc.graph = doc.saved;
            doc.dirty = doc.path.empty();
            doc.select(doc.graph.root);
            canvas.fit = true;
        }
        ImGui::SetItemTooltip("Restore the last saved revision");
        if (!frame.error.empty() || !registry().diagnostics.empty()) {
            ImGui::PushStyleColor(ImGuiCol_Text,ImVec4(1,.53f,.49f,1));
            ImGui::TextWrapped("%s\n%s",frame.error.c_str(),registry().diagnostics.c_str());
            ImGui::PopStyleColor();
        }
        properties();
    }
    void draw() {
        focused = false;
        if (!open) return;
        if (!initialized && !requested) {
            requestedPath = defaultPath;
            loadRequested();
            if (doc.graph.id.empty()) {
                doc.graph.id = uid();
                doc.saved = doc.graph;
            }
        }
        if (test) probe.run(doc,geometry,channel,canvas.fit);
        const auto* viewport = ImGui::GetMainViewport();
        ImGui::SetNextWindowSize({std::min(1300.f,viewport->WorkSize.x*.95f),
                                  std::min(860.f,viewport->WorkSize.y*.92f)},ImGuiCond_FirstUseEver);
        ImGui::SetNextWindowPos(viewport->GetWorkCenter(),ImGuiCond_FirstUseEver,{.5f,.5f});
        if (focusNext) { ImGui::SetNextWindowFocus(); focusNext = false; }
        const bool visible = ImGui::Begin("Material Graph",&open,ImGuiWindowFlags_HorizontalScrollbar);
        focused = ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows);
        if (visible) {
            bool add = false;
            toolbar(add);
            dialogs();
            const auto& frame = preview(doc.graph,geometry,channel);
            if (test) probe.reply(doc,frame);
            const float em=ImGui::GetFontSize();
            const float h = std::max(em*8,ImGui::GetContentRegionAvail().y-ImGui::GetFrameHeightWithSpacing());
            const float room = std::max(em*30,ImGui::GetContentRegionAvail().x-ImGui::GetStyle().ItemSpacing.x);
            const float w = room-std::clamp(room*.3f,em*13,em*20);
            ImGui::SetNextWindowSizeConstraints({em*16,h},{room-em*13,h});
            if (ImGui::BeginChild("graph",{w,h},ImGuiChildFlags_Borders|ImGuiChildFlags_ResizeX,
                                  ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse)) {
                canvas.draw(doc,frame.error,add);
            }
            ImGui::EndChild();
            ImGui::SameLine();
            if (ImGui::BeginChild("properties",{std::max(em*13,ImGui::GetContentRegionAvail().x),h},ImGuiChildFlags_Borders)) sidebar(frame);
            ImGui::EndChild();
            ImGui::TextDisabled("Right-click to add    Double-click for all pins    Drag pins to wire    Alt-click to detach    Ctrl-click to select    Middle drag to pan    Wheel to zoom");
            if (source) {
                ImGui::SetNextWindowSize({760,540},ImGuiCond_FirstUseEver);
                if (ImGui::Begin("Generated HLSL",&source,ImGuiWindowFlags_HorizontalScrollbar)) {
                    if (ImGui::Button("Copy source")) ImGui::SetClipboardText(frame.source.c_str());
                    ImGui::SameLine();
                    ImGui::TextDisabled("%s",frame.status.c_str());
                    ImGui::Separator();
                    ImGui::TextUnformatted(frame.source.c_str());
                }
                ImGui::End();
            }
        } else if (test) probe.reply(doc,preview(doc.graph,geometry,channel));
        ImGui::End();
    }
};
Panel& panel() {
    static Panel p;
    return p;
}
} // namespace

void openGraphPanel(const std::string& path) {
    if (!path.empty()) panel().request(path);
    else panel().open = panel().focusNext = true;
}
void newGraphPanel() { panel().request({}); }
void drawGraphPanel() { panel().draw(); }
bool graphPanelFocused() { return panel().focused; }
bool takeGraphAssetChange() { return std::exchange(panel().doc.changedAssets,false); }

} // namespace sg
