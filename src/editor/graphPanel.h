#pragma once
#include <string>

namespace sg {
struct Graph;
struct Registry;
struct Definition;
struct Edge;
struct Node;

// The same operations support mouse edits and scripted authoring.
Node& addNode(Graph&, const Definition&, float x, float y);
void connect(Graph&, const Registry&, const Edge&);

void openGraphPanel(const std::string& logicalPath = {});
void newGraphPanel();
void drawGraphPanel();
bool graphPanelFocused();
bool takeGraphAssetChange();
}
