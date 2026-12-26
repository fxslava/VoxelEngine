// Run the embedded application with Node 22+ and a canvas stub. No CUDA dependencies.
const fs = require("node:fs"),
  vm = require("node:vm"),
  assert = require("node:assert/strict");
const html = fs.readFileSync(process.argv[2], "utf8");
const source = html.split("<script>")[1].split("</script>")[0];
const elements = {},
  ctx = new Proxy({}, { get: (target, key) => target[key] || (() => {}) });
function element() {
  return {
    clientWidth: 1300,
    style: {},
    checked: false,
    children: [],
    dataset: {},
    add() {},
    appendChild(child) {
      this.append(child);
    },
    append(child) {
      this.children.push(child);
    },
    classList: { toggle() {} },
    getContext() {
      return ctx;
    },
    replaceChildren() {
      this.children = [];
    },
    click() {
      this.onclick();
    },
    getBoundingClientRect() {
      return { left: 0, top: 0 };
    },
    setPointerCapture() {},
  };
}
const runtime = {
  window: {},
  document: {
    getElementById(id) {
      return (elements[id] ??= element());
    },
    createElement: element,
  },
  Option: class {},
  Blob,
  Response,
  DecompressionStream,
  atob,
  console,
  assert,
  innerHeight: 900,
  innerWidth: 1350,
  devicePixelRatio: 1,
};
const tests = `
(async()=>{
 await boot();
 let views=0;
 for(const a of arms)for(let n=0;n<data[a].steps.length;n++){
  arm=a;idx=n;layer=-1;update();
  assert.equal(hi,t.wall);
  assert.equal(Object.keys(byId).length,Object.keys(R).length);
  assert.equal(sum(lanes[24],e=>e.b-e.a),t.wall);
  for(const [id,r] of Object.entries(R)){
   assert.equal(byId[id].id,+id);
   if(r[5])assert.equal(r[4],0);
   for(const p of r[12])assert(R[p][1]<=r[0]);
   if(physical(r)&&r[9])assert(related[id].includes(r[9]));
   if(r[6]==="cudaStreamWaitEvent"&&r[9])assert.equal(R[r[9]][6],"cudaEventRecord");
  }
  for(let l=-1;l<bounds.length;l++){
   layer=l;fit();views++;
   assert(hi>lo&&visible[24].length);
   if(l>=0)assert(bounds[l][0]>=lo&&bounds[l][1]<=hi);
  }
  $('links').checked=true;navigate(1);
  const x=toX((lo+hi)/2);
  cv.onwheel({clientX:x,clientY:0,deltaY:-1,preventDefault(){}});
  const old=lo;
  cv.onpointerdown({button:0,clientX:x,clientY:0});
  cv.onpointermove({clientX:x+20,clientY:0});
  cv.onpointerup({clientX:x+20,clientY:0});
  assert(lo<old);
  const rec=Object.values(byId).find(e=>R[e.id][9]);
  if(rec){
    jump(rec);assert($('inspector').innerHTML.includes("Correlated"));
    assert(details(rec).includes("Slack"));
    assert(hit(toX((rec.a+rec.b)/2),rowY(rec.lane)+4));
  }
  $('focus').checked=true;draw();
  $('focus').checked=false;
  $('full').click();assert.equal(hi,t.wall);
  for(const card of $('notes').children.slice(-3))card.click();
 }
 console.log(views+" views, correlations, critical paths, links, zoom and pan passed");
})()`;
vm.runInNewContext(source.slice(0, source.lastIndexOf("boot().catch")) + tests, runtime).catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
