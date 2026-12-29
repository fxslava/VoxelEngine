// Validate the local report, associated captures and filters with no GPU client.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const folder=process.argv[2]||__dirname
const [markup,source]=fs.readFileSync(path.join(folder,'scheduler.html'),'utf8').split('<script>')
const controls={}
function check(file){assert(fs.existsSync(path.join(folder,file)),file)}
class Control{
  constructor(id){
    this.style={}
    this.value=({shader:'Both',mode:'view',swipe:'50'})[id]||''
  }
  set innerHTML(t){
    assert(!/NaN|undefined|Infinity|null/.test(t),t.slice(0,200))
    if(t.startsWith('<option>'))this.value=t.split('>')[1].split('<')[0]
    this.text=t
  }
  set src(file){check(file);this.file=file}
}
for(const match of markup.matchAll(/id="(\w+)"/g))controls[match[1]]=new Control(match[1])
for(const match of markup.matchAll(/href="([^"#]+)"/g))check(match[1])
const doc={getElementById:id=>controls[id]}
const api=new Function('document',source.split('</script>')[0]+
  ';return {data,scene,choose,selectBand,shot,picture}')(doc)
const {stats,images,bands}=api.data
for(const s of new Set(stats.map(r=>r.scene))){
  controls.scene.value=s
  api.scene()
  for(const budget of new Set(stats.filter(r=>r.scene===s).map(r=>r.budget))){
    controls.budget.value=String(budget)
    const group=stats.filter(r=>r.scene===s&&r.budget===budget)
    for(const phase of new Set(group.map(r=>r.phase)))for(const shader of ['Both','P7a','P14b']){
      controls.shader.value=shader
      api.choose(phase)
      const n=shader==='Both'?6:3
      for(const field of ['frames','work','residency'])assert.equal(controls[field].text.match(/<tr>/g).length,n+1)
      assert.equal(!!controls.convergence.text,phase==='cold')
      for(let i=0;i<bands.length;i++){
        api.selectBand(i)
        assert.equal(controls.bandTable.text.match(/<tr>/g).length,n+1)
      }
    }
  }
}
assert.equal(images.length,36)
for(const image of images)for(const mode of ['view','heat']){
  controls.mode.value=mode
  controls.leftShader.value=image.id
  controls.left.value=image.policy
  api.shot(image.frame)
  assert.equal(controls.imgA.file,image[mode])
  assert.equal(controls.legend.hidden,mode==='view')
  controls.swap.onclick()
  assert.equal(controls.imgB.file,image[mode])
  controls.compare.onclick()
  assert.equal(controls.leftShader.value,'P7a')
  assert.equal(controls.rightShader.value,'P14b')
  assert.equal(controls.left.value,controls.right.value)
  controls.swipe.oninput()
}
console.log(stats.length,'windows,',api.data.distance.length,'distance records and',images.length*2,'captures checked.')
