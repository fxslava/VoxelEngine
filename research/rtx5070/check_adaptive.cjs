// Validate the local report, associated captures and filters with no GPU client.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const folder=process.argv[2]||__dirname
const [markup,source]=fs.readFileSync(path.join(folder,'adaptive.html'),'utf8').split('<script>')
const controls={}
function check(file){assert(fs.existsSync(path.join(folder,file)),file)}
class Control{
  constructor(id){
    this.style={}
    this.value=({shader:'Both',group:'all',threshold:'100',mode:'view',swipe:'50'})[id]||''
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
  ';return {data,choose,selectBand,shot,picture}')(doc)
const {stats,images,bands}=api.data
assert.equal(controls.left.value,'Legacy-600')
assert.equal(controls.right.value,'MotionAdaptive-600')
for(const phase of new Set(stats.map(r=>r.phase)))for(const shader of ['Both','P7a','P14b'])for(const group of ['all','motion','matched']){
  controls.shader.value=shader
  controls.group.value=group
  api.choose(phase)
  const n=stats.filter(r=>r.phase===phase&&(shader==='Both'||shader===r.id)&&
    (group==='all'||(group==='matched'?r.budget===600:r.policy==='MotionAdaptive'))).length
  assert(n>0)
  for(const field of ['stages','frames','work','residency','lod'])assert.equal(controls[field].text.match(/<tr>/g).length,n+1)
  if(phase==='cold'||phase==='stop'){
    for(const threshold of ['95','99','100']){
      controls.threshold.value=threshold
      controls.threshold.onchange()
      assert.equal(controls.convergence.text.match(/<tr>/g).length,n*2+1)
    }
  }else assert(controls.limits.hidden)
  for(let i=0;i<bands.length;i++){
    api.selectBand(i)
    assert.equal(controls.bandTable.text.match(/<tr>/g).length,n+1)
  }
}
assert(images.length>=28)
for(const image of images)for(const mode of ['view','heat']){
  controls.mode.value=mode
  controls.leftShader.value=image.id
  controls.left.value=image.key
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
