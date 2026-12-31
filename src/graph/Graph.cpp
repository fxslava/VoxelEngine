#include "graph/Graph.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <fstream>
#include <iterator>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <nlohmann/json.hpp>

namespace sg {
namespace {
namespace fs = std::filesystem;
using std::string;
using View = std::string_view;
using Fields = std::map<string, string>;
using Json = nlohmann::json;

void check(bool ok, const string& problem) {
    if (!ok) throw std::runtime_error(problem);
}

string readSource(const fs::path& file) {
    std::ifstream stream(file, std::ios::binary);
    check(stream.good(), "Cannot read " + file.generic_string());
    string source{std::istreambuf_iterator<char>{stream}, std::istreambuf_iterator<char>{}};
    check(!stream.bad(), "Error reading " + file.generic_string());
    if (source.compare(0, 3, "\xef\xbb\xbf") == 0) source.erase(0, 3);
    return source;
}

bool space(char c) { return std::isspace(static_cast<unsigned char>(c)) != 0; }
bool word(char c) { return c == '_' || std::isalnum(static_cast<unsigned char>(c)); }

View trim(View text) {
    while (!text.empty() && space(text.front())) text.remove_prefix(1);
    while (!text.empty() && space(text.back())) text.remove_suffix(1);
    return text;
}

bool take(View& text, char c) {
    if (text.empty() || text.front() != c) return false;
    text.remove_prefix(1);
    text = trim(text);
    return true;
}

string token(View& text) {
    text = trim(text);
    size_t n = 0;
    if (take(text, '"')) {
        n = text.find('"');
        check(n != View::npos, "Unclosed quote in annotation");
        const string value(text.substr(0, n));
        text = trim(text.substr(n + 1));
        return value;
    }
    while (n < text.size() && !space(text[n]) && text[n] != '=') ++n;
    check(n != 0, "Expected annotation value");
    const string value(text.substr(0, n));
    text = trim(text.substr(n));
    return value;
}

// The leading positional token, if supplied, is stored under the empty key.
Fields fields(View text) {
    Fields result;
    while (!text.empty()) {
        const string key = token(text);
        if (take(text, '=')) {
            check(result.emplace(key, token(text)).second, "Duplicate annotation key " + key);
        } else {
            check(result.empty(), "Expected key=value near " + key);
            result[""] = key;
        }
    }
    return result;
}

string get(const Fields& values, const string& key, const string& fallback = {}) {
    const auto it = values.find(key);
    return it == values.end() ? fallback : it->second;
}


// Numeric metadata and serialized values are data, never user-provided expressions.
float number(View text) {
    text = trim(text);
    if (text == "true") return 1;
    if (text == "false") return 0;
    float v = 0;
    const auto result = std::from_chars(text.data(), text.data() + text.size(), v);
    check(result.ec == std::errc{} && result.ptr == text.data() + text.size() && std::isfinite(v),
          "Invalid finite number '" + string(text) + "'");
    return v;
}

unsigned components(const string& type) {
    if (type == "float" || type == "int" || type == "bool" || type == "uint") return 1;
    if (type == "float2") return 2;
    if (type == "float3") return 3;
    if (type == "float4") return 4;
    return 0;
}

bool flag(const string& value) {
    check(value == "0" || value == "1" || value == "true" || value == "false", "Expected a boolean");
    return value == "true" || value == "1";
}

void readDefault(Port& port, View text) {
    if (port.type == "Texture2D" || port.type == "TextureIndex") {
        port.texture = string(text);
        return;
    }
    if (text.empty()) return;
    const size_t width = components(port.type);
    size_t index = 0;
    for (;;) {
        const auto end = text.find(',');
        check(index < width, "Too many components in default for " + port.id);
        port.value[index++] = number(text.substr(0, end));
        if (end == View::npos) break;
        text.remove_prefix(end + 1);
    }
    if (index == 1) std::fill_n(port.value.begin(), width, port.value.front());
    else check(index == width, "Wrong number of components in default for " + port.id);
}

struct Annotations {
    Fields node;
    std::map<string, Fields> inputs, outputs;

    void parse(View line) {
        const auto key = token(line);
        if (key == "node") {
            node = fields(line);
        } else if (key == "input" || key == "output") {
            const auto values = fields(line);
            const string arg = get(values, "");
            check(!arg.empty() || key == "output", "Missing @input parameter");
            auto& ports = key == "input" ? inputs : outputs;
            check(ports.emplace(arg, values).second, "Duplicate @" + key + " " + arg);
        } else if (key == "name" || key == "category" || key == "domain" || key == "doc") {
            node[key] = line.empty() || line.front() != '"' ? string(line) : token(line);
        } else {
            throw std::runtime_error("Unknown annotation @" + key);
        }
    }

    Port port(bool output, const string& arg, const string& type) {
        auto& ports = output ? outputs : inputs;
        const auto info = ports.extract(arg);
        const Fields attrs = info.empty() ? Fields{} : info.mapped();
        Port p;
        p.type = type;
        p.id = get(attrs, "id", arg.empty() ? "result" : arg);
        p.name = get(attrs, "name", arg.empty() ? "Result" : arg);
        p.semantic = get(attrs, "semantic");
        p.editor = get(attrs, "editor");
        p.doc = get(attrs, "doc");
        p.isStatic = flag(get(attrs, "static", "false"));
        if (attrs.count("min")) p.minimum = number(attrs.at("min"));
        if (attrs.count("max")) p.maximum = number(attrs.at("max"));
        check(p.minimum <= p.maximum, "Inverted range for " + p.id);
        check(!p.id.empty(), "Empty port id");
        check(!p.isStatic || (components(type) && p.semantic.empty()),
              "Static port must be numeric and have no semantic " + p.id);
        readDefault(p, get(attrs, "default"));
        return p;
    }
};

// A small declaration grammar, independent of DXIL optimizations. Bodies are
// left to DXC. Offsets are retained for link errors and editor navigation.
string identifier(View& text) {
    size_t count = 0;
    while (count < text.size() && word(text[count])) ++count;
    check(count && !std::isdigit(static_cast<unsigned char>(text.front())),
          "Expected HLSL identifier near " + string(text.substr(0, 30)));
    const string id(text.substr(0, count));
    text = trim(text.substr(count));
    return id;
}

string typeName(View& text) {
    auto type = identifier(text);
    if (type == "Texture2D" && take(text, '<')) {
        check(identifier(text) == "float4" && take(text, '>'), "Expected Texture2D<float4>");
    }
    return type;
}

Definition declaration(Annotations& a, const Path& path, size_t line, View text) {
    Definition def;
    def.file = path;
    def.line = line;
    def.id = get(a.node, "id", get(a.node, ""));
    check(!def.id.empty(), "Missing @node id");
    auto result = typeName(text);
    while (result == "static" || result == "inline") result = typeName(text);
    def.function = identifier(text);
    def.name = get(a.node, "name", def.function);
    def.category = get(a.node, "category", "Functions");
    def.domain = get(a.node, "domain");
    def.doc = get(a.node, "doc");
    def.hasReturn = result != "void";
    if (def.hasReturn) def.outputs.push_back(a.port(true, "", result));

    check(take(text, '('), "Missing '(' in " + def.function);
    if (!take(text, ')')) {
        do {
            string type = typeName(text);
            while (type == "in" || type == "const" || type == "uniform") type = typeName(text);
            const bool out = type == "out";
            check(type != "inout", "Use separate inputs and out parameters in " + def.function);
            if (out) type = typeName(text);
            const auto arg = identifier(text);
            auto& ports = out ? def.outputs : def.inputs;
            auto port = a.port(out, arg, type);
            for (const auto& old : ports)
                check(old.id != port.id, "Duplicate port id " + port.id);
            def.arguments.emplace_back(out, ports.size());
            ports.push_back(std::move(port));
        } while (take(text, ','));
        check(take(text, ')'), "Missing ')' or unsupported parameter in " + def.function);
    }
    check(take(text, '{'), "Expected function definition for " + def.function);
    if (!a.inputs.empty()) throw std::runtime_error("Unknown @input " + a.inputs.begin()->first);
    if (!a.outputs.empty()) throw std::runtime_error("Unknown @output " + a.outputs.begin()->first);
    check(!def.outputs.empty(), "Node needs a return value or out parameter");
    return def;
}

// Hide comments without moving signature offsets. Markup is recognized
// only at the beginning of an actual line comment on its own line.
string scan(const string& source, std::map<size_t, View>& markup) {
    string code = source;
    bool block = false;
    size_t line = 1, start = 0;
    for (size_t i = 0; i < code.size(); ++i) {
        if (code[i] == '\n') { ++line; start = i + 1; continue; }
        if (block) {
            if (code[i] == '*' && code[i + 1] == '/') {
                code[i++] = ' ';
                block = false;
            }
            code[i] = ' ';
        } else if (code[i] == '"') {
            const auto end = code.find_first_of("\"\n", i + 1);
            if (end == string::npos) break;
            i = code[end] == '\n' ? end - 1 : end;
        } else if (code[i] == '/' && code[i + 1] == '*') {
            block = true;
            code[i++] = ' ';
            code[i] = ' ';
        } else if (code[i] == '/' && code[i + 1] == '/') {
            const auto end = std::min(code.find('\n', i), code.size());
            View body = trim(View(source).substr(i + 2, end - i - 2));
            if (trim(View(code).substr(start, i - start)).empty() && take(body, '@'))
                markup.emplace(line, body);
            std::fill(code.begin() + i, code.begin() + end, ' ');
            i = end - 1;
        }
    }
    return code;
}

template<class F> void eachLine(const string& source, F visit) {
    size_t pos = 0, line = 1;
    while (pos < source.size()) {
        const auto end = std::min(source.find('\n', pos), source.size());
        visit(line++, pos, trim(View(source).substr(pos, end - pos)));
        pos = end + 1;
    }
}

void reflect(Registry& reg, const Path& path, const string& source, std::set<string>& duplicates) {
    std::map<size_t, View> markup;
    const string code = scan(source, markup);
    Annotations meta;
    size_t start = 0;
    auto report = [&](size_t line, const string& problem) {
        reg.diagnostics += path.generic_string() + ":" + std::to_string(line) + ": " + problem + "\n";
        start = 0;
    };
    eachLine(code, [&](size_t line, size_t pos, View text) {
        try {
            auto tag = markup.find(line);
            if (tag != markup.end()) {
                const auto body = tag->second;
                if (body.substr(0, body.find_first_of(" \t")) == "node") {
                    if (start) report(start, "Missing annotated declaration");
                    start = line;
                    meta = {};
                }
                if (start) meta.parse(body);
            }
            if (start && !text.empty()) {
                Definition def = declaration(meta, path, line, trim(View(code).substr(pos)));
                const auto previous = reg.nodes.find(def.id);
                if (previous != reg.nodes.end()) {
                    const auto original = previous->second.file.generic_string();
                    duplicates.insert(def.id);
                    reg.nodes.erase(previous);
                    report(line, "Duplicate node id " + def.id + " also declared in " + original);
                } else if (duplicates.count(def.id)) {
                    report(line, "Duplicate node id " + def.id);
                } else {
                    const auto id = def.id;
                    reg.nodes.emplace(id, std::move(def));
                }
                start = 0;
            }
        } catch (const std::exception& error) { report(line, error.what()); }
    });
    if (start) report(start, "Missing annotated declaration");
}

} // namespace

Registry discover(const std::vector<Path>& roots) {
    Registry registry;
    std::set<string> duplicates;
    for (const auto& root : roots) {
        try {
            if (!fs::is_directory(root)) continue;
            registry.roots.push_back(fs::canonical(root));
            for (const auto& entry : fs::recursive_directory_iterator(root)) {
                if (!entry.is_regular_file()) continue;
                auto ext = entry.path().extension().string();
                for (auto& c : ext) c = char(std::tolower(static_cast<unsigned char>(c)));
                if (ext != ".hlsl" && ext != ".hlsli") continue;
                const auto file = fs::canonical(entry.path());
                if (registry.sources.count(file)) continue;
                try {
                    registry.sources.emplace(file, readSource(file));
                } catch (const std::exception& error) {
                    registry.diagnostics += string(error.what()) + "\n";
                }
            }
        } catch (const std::exception& error) {
            registry.diagnostics += string(error.what()) + "\n";
        }
    }
    for (const auto& item : registry.sources) reflect(registry, item.first, item.second, duplicates);
    return registry;
}

namespace {

using Pin = std::pair<string, string>; // persistent node and port identifiers

const Port& findPort(const std::vector<Port>& ports, const string& id, const string& node) {
    for (const auto& p : ports) if (p.id == id) return p;
    throw std::runtime_error("Unknown port " + node + "." + id);
}

string location(const Node& node, const Definition& def) {
    return "Node " + node.id + " (" + def.function + ", " + def.file.generic_string() + ":" +
           std::to_string(def.line) + ")";
}

// One call per live node before common subexpression elimination. All input
// links have already been resolved to a particular producer output and type.
struct Call {
    const Node* node;
    const Definition* definition;
    std::vector<const Edge*> arguments;
};

struct Topology {
    std::map<string, const Node*> nodes;
    std::map<Pin, const Edge*> wires;

    explicit Topology(const Graph& graph) {
        check(!graph.id.empty(), "Empty graph id");
        for (const auto& n : graph.nodes) {
            check(!n.id.empty() && !n.type.empty(), "Missing node identity");
            check(nodes.emplace(n.id, &n).second, "Duplicate node " + n.id);
        }
        for (const auto& e : graph.edges) {
            const auto endpoints = e.from + "." + e.output + " -> " + e.to + "." + e.input;
            check(nodes.count(e.from) && nodes.count(e.to) && !e.output.empty() && !e.input.empty(),
                  "Missing connection endpoint " + endpoints);
            check(wires.emplace(Pin{e.to, e.input}, &e).second, "Multiple drivers for " + endpoints);
        }
    }

    std::vector<Call> link(const Graph& graph, const Registry& registry, const Domain& domain) const {
        check(nodes.count(graph.root) != 0, "Missing graph root " + graph.root);
        const auto definition = [&](const string& id) -> const Definition& {
            const auto& n = *nodes.at(id);
            const auto found = registry.nodes.find(n.type);
            check(found != registry.nodes.end(), "Node " + id + ": unknown type " + n.type +
                  (registry.diagnostics.empty() ? "" : "\n" + registry.diagnostics));
            const auto& def = found->second;
            check(def.domain.empty() || def.domain == "*" || def.domain == domain.name,
                  location(n, def) + " requires domain " + def.domain + " instead of " + domain.name);
            return def;
        };

        const auto& root = findPort(definition(graph.root).outputs, graph.output, graph.root);
        check(root.type == domain.resultType, "Node " + graph.root + "." + root.id + " returns " +
              root.type + ", expected " + domain.resultType);

        // Dependency-first traversal in declared argument order. The explicit
        // stack also handles very long chains in serialized project files.
        std::vector<std::pair<string, bool>> stack{{graph.root, false}};
        std::set<string> pending, done;
        std::vector<Call> calls;
        while (!stack.empty()) {
            auto [id, exiting] = stack.back();
            stack.pop_back();
            if (done.count(id)) continue;
            const Node& n = *nodes.at(id);
            const auto& def = definition(id);
            if (!exiting) {
                check(pending.insert(id).second, location(n, def) + ": connection cycle");
                for (auto it = wires.lower_bound({id, ""}); it != wires.end() && it->first.first == id; ++it)
                    findPort(def.inputs, it->first.second, id);
                stack.emplace_back(id, true);
                for (auto it = def.inputs.rbegin(); it != def.inputs.rend(); ++it) {
                    auto edge = wires.find({id, it->id});
                    if (edge != wires.end()) stack.emplace_back(edge->second->from, false);
                }
                continue;
            }
            Call call{&n, &def, {}};
            for (const auto& p : def.inputs) {
                auto edge = wires.find({id, p.id});
                const Edge* wire = edge == wires.end() ? nullptr : edge->second;
                if (wire) {
                    const auto& port = findPort(definition(wire->from).outputs, wire->output, wire->from);
                    check(!p.isStatic, location(n, def) + ": static input " + p.id + " cannot be connected");
                    check(port.type == p.type, location(n, def) + ": incompatible connection " +
                          wire->from + "." + wire->output + " (" + port.type + ") -> " +
                          id + "." + p.id + " (" + p.type + ")");
                }
                call.arguments.push_back(wire);
            }
            pending.erase(id);
            done.insert(id);
            calls.push_back(std::move(call));
        }
        return calls;
    }
};

// Library files are immutable snapshots. A declaration and its HLSL body
// cannot come from different revisions, even during a concurrent save.
struct Library {
    const Registry& registry;
    Product& product;
    std::set<Path> active, emitted;
    std::map<string, const Definition*> symbols;

    string label(const Path& file) const {
        for (size_t i = 0; i < registry.roots.size(); ++i) {
            auto relative = file.lexically_relative(registry.roots[i]);
            if (!relative.empty() && *relative.begin() != "..")
                return "library" + std::to_string(i) + "/" + relative.generic_string();
        }
        return file.generic_string();
    }

    Path resolve(const Path& file, const string& name) const {
        auto path = (file.parent_path() / name).lexically_normal();
        if (registry.sources.count(path)) return path;
        for (const auto& root : registry.roots) {
            path = (root / name).lexically_normal();
            if (registry.sources.count(path)) return path;
        }
        throw std::runtime_error("Missing library include " + name + " in " + file.generic_string());
    }

    void include(const Path& file) {
        if (emitted.count(file)) return;
        check(active.insert(file).second, "Circular library include in " + file.generic_string());
        check(active.size() <= 128, "Too many nested library includes at " + file.generic_string());
        product.dependencies.push_back(file);
        const auto& source = registry.sources.at(file);
        std::map<size_t, View> ignored;
        const auto code = scan(source, ignored);
        auto lineDirective = [&](size_t line) {
            product.source += "\n#line " + std::to_string(line) + " \"" + label(file) + "\"\n";
        };
        lineDirective(1);
        size_t start = 0;
        eachLine(code, [&](size_t line, size_t pos, View text) {
            if (!take(text, '#') || text.substr(0, 7) != "include") return;
            text = trim(text.substr(7));
            check(!text.empty() && text.front() == '"', "Expected quoted #include in " + label(file));
            const auto name = token(text);
            check(text.empty(), "Unexpected #include suffix in " + label(file));
            product.source.append(source, start, pos - start);
            include(resolve(file, name));
            lineDirective(line + 1);
            const auto newline = source.find('\n', pos);
            start = newline == string::npos ? source.size() : newline + 1;
        });
        product.source.append(source, start);
        product.source += "\n";
        active.erase(file);
        emitted.insert(file);
    }

    void require(const Definition& def) {
        string signature = def.function;
        for (const auto& arg : def.arguments)
            signature += ":" + (arg.first ? def.outputs : def.inputs)[arg.second].type;
        const auto insertion = symbols.emplace(signature, &def);
        const auto& prior = *insertion.first->second;
        check(prior.id == def.id, "HLSL symbol collision " + signature + " with " +
              prior.id + " in " + prior.file.generic_string());
        include(def.file);
    }
};

string literal(const string& type, Value value) {
    string result = type + "(";
    for (unsigned i = 0; i < components(type); ++i) {
        if (i) result += ",";
        char buffer[64];
        const auto end = std::to_chars(buffer, buffer + sizeof(buffer), value[i]);
        check(end.ec == std::errc{}, "Cannot encode static value");
        result.append(buffer, end.ptr);
    }
    return result + ")";
}

using Expressions = std::map<Pin, string>;

string bind(const Domain& domain, Product& product, const Node& node, const Port& p) {
    if (!p.semantic.empty()) {
        const auto context = domain.semantics.find(p.semantic);
        check(context != domain.semantics.end(), "Unknown semantic " + p.semantic + " for " + p.id);
        return context->second;
    }
    Slot slot{node.id, p.id, p.type, p.value, p.texture};
    if (p.type == "Texture2D" || p.type == "TextureIndex") {
        slot.texture = get(node.textures, p.id, p.texture);
        check(!slot.texture.empty(), "Missing Texture2D resource for " + p.id);
    } else if (p.type != "SamplerState") {
        check(components(p.type) > 0, "Input " + p.id + " (" + p.type + ") needs a connection");
        auto overrideValue = node.values.find(p.id);
        if (overrideValue != node.values.end()) slot.value = overrideValue->second;
        for (float v : slot.value) check(std::isfinite(v), "Non-finite input " + p.id);
        if (p.isStatic) return literal(p.type, slot.value);
    }
    check(bool(domain.binding), "Domain does not provide a binding adapter for " + p.id);
    string expression = domain.binding(slot, product.slots.size());
    check(!expression.empty(), "Unsupported binding " + p.type + " for " + p.id);
    product.slots.push_back(std::move(slot));
    return expression;
}

string diagnosticName(string id) {
    for (char& c : id) if (!word(c) && c != '-' && c != '.') c = '_';
    return id;
}

} // namespace

Product generate(const Graph& graph, const Registry& registry, const Domain& domain) {
    const auto calls = Topology(graph).link(graph, registry, domain);
    Product product;
    Library library{registry, product, {}, {}, {}};
    Expressions values;
    std::map<std::vector<string>, std::vector<string>> common;
    string body;
    for (const auto& call : calls) {
        const auto& def = *call.definition;
        const auto& node = *call.node;
        try {
            library.require(def);
            std::vector<string> key{def.id};
            for (size_t i = 0; i < def.inputs.size(); ++i) {
                const auto* e = call.arguments[i];
                key.push_back(e ? values.at({e->from, e->output}) :
                              bind(domain, product, node, def.inputs[i]));
            }

            // Only identical typed calls share storage. Independently editable
            // runtime slots remain distinct even when their values coincide.
            const auto insertion = common.try_emplace(key);
            auto& outputs = insertion.first->second;
            if (insertion.second) {
                body += "\n#line 1 \"node/" + diagnosticName(node.id) + "/" + def.function + "\"\n";
                for (size_t i = 0; i < def.outputs.size(); ++i) {
                    outputs.push_back("sg_value_" + std::to_string(common.size()) + "_" + std::to_string(i));
                    body += "    " + def.outputs[i].type + " " + outputs.back() + ";\n";
                }
                body += "    ";
                if (def.hasReturn) body += outputs.front() + " = ";
                body += def.function + "(";
                bool comma = false;
                for (const auto& arg : def.arguments) {
                    if (comma) body += ", ";
                    body += arg.first ? outputs[arg.second] : key[arg.second + 1];
                    comma = true;
                }
                body += ");\n";
            }
            for (size_t i = 0; i < outputs.size(); ++i)
                values[{node.id, def.outputs[i].id}] = outputs[i];
        } catch (const std::exception& error) {
            throw std::runtime_error(location(node, def) + ": " + error.what());
        }
    }

    product.source += "\n#line 1 \"graph/evaluate\"\n" + domain.signature + " {\n" + body +
                      "    return " + values.at({graph.root, graph.output}) + ";\n}\n" +
                      "#line 1 \"graph/adapter\"\n";
    return product;
}


namespace {
Value decodeValue(const Json& data) {
    Value result{};
    if (data.is_array()) {
        check(!data.empty() && data.size() <= result.size(), "Expected one to four components");
        for (size_t i = 0; i < data.size(); ++i) result[i] = data.at(i).get<float>();
    } else if (data.is_boolean()) {
        result[0] = data.get<bool>() ? 1.f : 0.f;
    } else {
        result[0] = data.get<float>();
    }
    for (float v : result) check(std::isfinite(v), "Non-finite node value");
    return result;
}

Json encode(const Graph& graph) {
    const Topology validated(graph);
    Json nodes = Json::array(), edges = Json::array();
    for (const auto& n : graph.nodes) {
        for (const auto& item : n.values)
            for (float value : item.second)
                check(std::isfinite(value), "Non-finite node value " + n.id);
        check(std::isfinite(n.x) && std::isfinite(n.y), "Non-finite node position " + n.id);
        nodes.push_back({{"id", n.id}, {"type", n.type}, {"x", n.x}, {"y", n.y},
                         {"values", n.values}, {"textures", n.textures}});
    }
    for (const auto& e : graph.edges) {
        edges.push_back({{"from", e.from}, {"output", e.output}, {"to", e.to}, {"input", e.input}});
    }
    return {{"version", 1}, {"id", graph.id}, {"root", graph.root}, {"output", graph.output},
            {"nodes", std::move(nodes)}, {"edges", std::move(edges)}};
}
} // namespace

Graph load(const Path& path) {
    try {
        const auto json = Json::parse(readSource(path));
        // Prototype v0 assets encode implicit return ports and 'connections'.
        // Migrate in memory so read-only shared assets are never rewritten.
        const auto version = json.value("version", 0);
        check(version == 0 || version == 1, "Unsupported graph version");
        Graph graph;
        graph.id = json.at("id").get<string>();
        graph.root = json.at("root").get<string>();
        graph.output = json.value("output", "result");
        check(json.at("nodes").is_array(), "Expected nodes array");
        for (const auto& object : json.at("nodes")) {
            auto& node = graph.nodes.emplace_back();
            node.id = object.at("id").get<string>();
            node.type = object.at("type").get<string>();
            node.x = object.value("x", 0.f);
            node.y = object.value("y", 0.f);
            check(std::isfinite(node.x) && std::isfinite(node.y), "Non-finite node position");
            if (object.contains("values")) {
                const auto& values = object.at("values");
                check(values.is_object(), "Expected values object");
                for (auto it = values.begin(); it != values.end(); ++it)
                    node.values[it.key()] = decodeValue(it.value());
            }
            if (object.contains("textures")) object.at("textures").get_to(node.textures);
        }
        const char* key = version == 0 && json.contains("connections") ? "connections" : "edges";
        if (json.contains(key)) {
            check(json.at(key).is_array(), "Expected edges array");
            for (const auto& object : json.at(key)) {
                graph.edges.push_back({object.at("from").get<string>(), object.value("output", "result"),
                                       object.at("to").get<string>(), object.at("input").get<string>()});
            }
        }
        const Topology validated(graph);
        return graph;
    } catch (const std::exception& error) {
        throw std::runtime_error(path.generic_string() + ": " + error.what());
    }
}

void save(const Graph& graph, const Path& path) {
    const auto data = encode(graph).dump(2);
    auto temporary = path;
    temporary += ".saving";
    try {
        std::ofstream out(temporary, std::ios::binary);
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out << data << '\n';
        out.close();
        fs::rename(temporary, path);
    } catch (...) {
        std::error_code ignored;
        fs::remove(temporary, ignored);
        throw;
    }
}

} // namespace sg
