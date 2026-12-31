// CPU-only. Invoke with the checkout root as argument from an isolated
// directory containing a shaders/ snapshot. See docs/w17-shader-graphs.md.
#include "graph/Dxc.h"
#include "graph/Material.h"

#include <fstream>
#include <iostream>
#include <stdexcept>

int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::runtime_error("Expected checkout root");
        const auto root = sg::Path(argv[1]) / "src/graph";
        const auto registry = sg::discover({root / "nodes"});
        std::cout << "registry " << registry.nodes.size() << " nodes\n";
        if (!registry.diagnostics.empty()) throw std::runtime_error(registry.diagnostics);
        auto graph = sg::load(root / "examples/Mountain.isograph");
        for (int variant = -1; variant < 4; ++variant) {
            const auto program = sg::generateMaterial(graph, registry, variant);
            std::ofstream("source" + std::to_string(variant) + ".hlsl") << program.source;
            const auto binary = sg::compile(program.source);
            std::cout << "variant " << variant << " slots " << program.slots.size() << " bytes "
                      << binary.dxil.size() << " " << binary.status << "\n";
            const auto hot = sg::compile(program.source);
            if (hot.dxil != binary.dxil || hot.status.rfind("hit", 0) != 0)
                throw std::runtime_error("Cache parity failed: " + hot.status);
            std::cout << hot.status << "\n";
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
