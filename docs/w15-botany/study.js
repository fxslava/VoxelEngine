"use strict";
const byId = id => document.getElementById(id);
const query = new URLSearchParams(location.search);
const names = {
    ShortGrass: ["Short grass", "Red fescue"],
    TallGrass: ["Tall grass", "Tufted hairgrass"],
    Broadleaf: ["Broadleaf", "Broadleaf plantain"],
    FloweringGrass: ["Flowering grass", "Reed with panicles"],
    Wildflower: ["Wildflowers", "Oxeye daisies"],
    Fern: ["Fern", "Male fern"],
    Shrub: ["Shrub", "Hazel"],
    DryGrass: ["Dry grass", "Wood small-reed"],
    Rock: ["Small rock", "Fractured limestone"]
};
function localPath(key) {
    const path = query.get(key);
    if (!path) return null;
    const url = new URL(path, location.href);
    if (url.protocol !== location.protocol || url.host !== location.host) return null;
    return url.href;
}
const bakes = localPath("bakes");
const field = localPath("field");
if (field) {
    byId("field").href = field;
    byId("field").hidden = false;
}
const keys = Object.keys(specimens);
let active, level = 0;
function selectLevel(index) {
    level = index;
    const count = specimens[active].lods[index];
    byId("prepared").src = active + (index + 1) + ".webp";
    byId("levelLabel").textContent = "LOD " + index + " · " + count + " triangles";
    Array.from(byId("levels").children).forEach((button, i) => button.setAttribute("aria-pressed", index === i));
}
function select(name) {
    active = name;
    const data = specimens[name];
    const index = keys.indexOf(name);
    Array.from(byId("library").children).forEach((button, i) => button.setAttribute("aria-pressed", index === i));
    if (byId("library").scrollWidth > byId("library").clientWidth) {
        const element = byId("library").children[index];
        byId("library").scrollLeft = element.offsetLeft - byId("library").clientWidth / 2 + element.offsetWidth / 2;
    }
    byId("number").textContent = "No. " + String(index + 1).padStart(2, "0");
    byId("name").textContent = names[name][0];
    byId("sub").textContent = names[name][1] + "  ·  " + (100*data.height).toFixed(1) + " cm  ·  " +
        data.source.toLocaleString("en-US") + " source triangles";
    byId("source").src = name + "0.webp";
    byId("levels").replaceChildren();
    data.lods.forEach((count, i) => {
        const button = document.createElement("button");
        button.innerHTML = '<img alt="" src="' + name + (i+1) + '.webp"><span><b>LOD ' + i + '</b>' + count + ' triangles</span>';
        button.onclick = () => selectLevel(i);
        byId("levels").append(button);
    });
    selectLevel(level);
    if (bakes) {
        const url = bakes.replace(/\/$/, "") + "/" + name + "-atlas.png";
        const atlas = byId("atlas");
        byId("bake").hidden = false;
        byId("film").hidden = true;
        byId("atlasFile").hidden = true;
        byId("bakeNote").textContent = "Loading the editor bake…";
        atlas.onload = () => {
            byId("film").hidden = false;
            byId("atlasFile").hidden = false;
            byId("atlasFile").href = url;
            byId("bakeNote").textContent = atlas.naturalWidth + " × " + atlas.naturalHeight + " pixels";
        };
        atlas.onerror = () => { byId("bakeNote").textContent = "No editor bake found for this specimen."; };
        atlas.src = url;
    }
}
for (const name of keys) {
    const button = document.createElement("button");
    button.innerHTML = '<img alt="" src="' + name + '0.webp">' + names[name][0];
    button.onclick = () => select(name);
    byId("library").append(button);
}
byId("wipe").oninput = event => byId("viewer").style.setProperty("--split", event.target.value + "%");
select(keys.includes(location.hash.slice(1)) ? location.hash.slice(1) : "FloweringGrass");

