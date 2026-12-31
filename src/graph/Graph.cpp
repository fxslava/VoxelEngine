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
    if (port.type == "Texture2D") {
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
