// Offline logic and link checks, no adapter use.
const fs=require('node:fs'),assert=require('node:assert/strict')
const page=fs.readFileSync('index.html','utf8')
const source=page.split('<script>')[1].split('</script>')[0]
const nodes={}
const exists=name=>assert(fs.existsSync(name),name)
class Control{
    constructor(id){
        this.id=id
        this.value=({kind:'All',sort:'speed',phase:'stationary',scene:'Both',swipe:'50'})[id]
        this.style={};this.classList={toggle(){},remove(){}}
    }
    set innerHTML(text){
        assert(!/NaN|undefined|Infinity/.test(text),this.id)
        this.text=text
        for(const m of text.matchAll(/href="([^"]+)"/g)) exists(m[1])
    }
    set src(name){exists(name);this.path=name}
    get src(){return this.path}
    scrollIntoView(){}
}
for(const match of page.split('<script>')[0].matchAll(/id="(\w+)"/g))nodes[match[1]]=new Control(match[1])
const doc={getElementById:id=>nodes[id],addEventListener(){}}
const api=new Function('document',source+';return {draw,routes,picture,data,pick:id=>{chosen=id;draw()}}')(doc)
for(const id of api.data.entries.map(x=>x.id)) api.pick(id)
for(const k of ['All','EXACT','APPROXIMATE'])for(const n of [128,512,2048,8192])for(let g=1;g<=7;g++){
    nodes.kind.value=k;nodes.size.value=n;nodes.gen.value=g;api.draw()
    nodes.only.onclick();nodes.only.onclick()
}
for(const k of ['stationary','cold','flight','rapid','sculpt','repaint']){
    nodes.phase.value=k;api.routes()
}
for(const k in api.data.images){nodes.visual.value=k;nodes.diff.onclick();nodes.split.onclick()}
console.log(api.data.entries.length,'registry entries,',api.data.routes.length,'routes, chart controls and file links passed')
