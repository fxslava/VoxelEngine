// Exercise offline controls and relative links without launching any GPU client.
const fs = require('node:fs'), path = require('node:path'), assert = require('node:assert/strict')
const folder = process.argv[2] || __dirname
const page = fs.readFileSync(path.join(folder, 'report.html'), 'utf8')
const [markup, script] = page.split('<script>')
const controls = {}
const check = file => assert(fs.existsSync(path.join(folder, file)), file)
class Control {
  constructor(id){
    this.style = {}
    this.value = ({kind:'All',sort:'RTX rank',streamMetric:'Stationary residency',phase:'cold',swipe:'50'})[id] || ''
  }
  set innerHTML(text){
    assert(!/NaN|undefined|Infinity/.test(text), text.slice(0,200))
    if (text.startsWith('<option>')) this.value = text.split('>')[1].split('<')[0]
    for (const match of text.matchAll(/href="([^"]+)"/g)) check(match[1])
    this.text = text
  }
  set src(file){check(file)}
  scrollIntoView(){}
}
for (const match of markup.matchAll(/id="(\w+)"/g)) controls[match[1]] = new Control(match[1])
const doc = {getElementById:id=>controls[id]}
const api = new Function('document', script.split('</script>')[0] +
  ';return {data,setSize,pick,view,picture,routes,ranking,streaming,sweepModes}')(doc)
const {entries,sizes,editor,images,sweep} = api.data
for(const link of ['scheduler.html','validation/trajectory.html','validation/ownership.md','pathological.html','LaunchP7a.cmd','LaunchP14b.cmd']){
  assert(markup.includes('href="'+link+'"'), link)
  check(link)
}
for(const runs of [editor,sweep]){
  assert.equal(runs.length,16)
  assert.deepEqual(new Set(runs.map(r=>r.id)),new Set(['P7a','P14b']))
  assert(runs.every(r=>r.camera_sha256===api.data.camera_hash))
}
assert.equal(controls.left.value,'P7a')
assert.equal(controls.right.value,'P14b')
for(const n of sizes){
  api.setSize(n)
  for(const gpu of ['intel','rtx']){
    const metrics = entries.map(e=>e[gpu].metrics[n])
    assert.equal(new Set(metrics.map(m=>m.rank)).size,49)
    for (const e of entries) {
      const m = e[gpu].metrics[n]
      const dominated = entries.some(o=>!o[gpu].failed && o[gpu].cost <= e[gpu].cost &&
        o[gpu].metrics[n].speed >= m.speed && (o[gpu].cost < e[gpu].cost || o[gpu].metrics[n].speed > m.speed))
      assert.equal(m.front,!e[gpu].failed && !dominated,e.id)
    }
  }
  for(const e of entries) api.pick(e.id)
  for(const kind of ['All','Intel frontier','RTX frontier','Flagged']){
    controls.kind.value=kind
    api.ranking()
    assert(controls.rows.text.includes('<tr'))
  }
}
if(editor.length){
  for(const phase of ['cold','fill','warm','near','flight']){
    controls.phase.value=phase
    api.routes()
    assert.equal(controls.runs.text.match(/<tr/g).length,editor.length)
  }
}
if(sweep.length){
  for(const scene of new Set(sweep.map(r=>r.scene))){
    controls.streamScene.value=scene
    const repeats=new Set(sweep.filter(r=>r.scene===scene).map(r=>r.repeat))
    for(const repeat of ['All',...repeats])for(const key of Object.keys(api.sweepModes)){
      controls.streamRun.value=repeat
      controls.streamMetric.value=key
      api.streaming()
      assert.equal(controls.streamCharts.text.match(/<article>/g).length,4)
      const rows=sweep.filter(r=>r.scene===scene&&(repeat==='All'||r.repeat===repeat))
      assert.equal(controls.streamTable.text.match(/<tr/g).length,rows.length+1)
      if(scene==='MountainCaves'){
        assert.equal(rows.length,4)
        assert(!controls.streamTable.text.includes('<td>65,536</td>'))
      }
    }
  }
}
for(const {scene,id} of images){
  controls.view.value=scene
  api.view()
  controls.right.value=id
  api.picture()
  controls.swipe.oninput()
}
console.log(entries.length,'shaders,',editor.length,'editor runs,',images.length,'views,',sweep.length,'streaming runs. Interactive controls passed.')
