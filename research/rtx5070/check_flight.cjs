// Run the embedded report against an in-memory canvas and verify navigation.
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path')
const html=fs.readFileSync(process.argv[2]==='-'?0:path.join(process.argv[2]||__dirname,'flight.html'),'utf8')
const [markup,script]=html.split('<script>')
const controls={}
let segments=0
function coordinate(...args){assert(args.every(Number.isFinite))}
const ctx={
  beginPath(){},stroke(){},scale:coordinate,moveTo:coordinate,fillRect:coordinate,setLineDash(){},
  lineTo(x,y){coordinate(x,y);segments++},
  fillText(s,x,y){coordinate(x,y);assert(!/NaN|Infinity|undefined/.test(s))}
}
function element(id){
  return {value:({group:'0',zoom:'all',view:'all',smooth:'0'})[id]||'',style:{},clientWidth:960,
    setAttribute(){},getContext:()=>ctx,getBoundingClientRect:()=>({left:0}),
    set innerHTML(t){
      assert(!/NaN|Infinity|undefined|null/.test(t),id)
      this.text=t
      if(id==='charts')register(t)
    }}
}
function register(t){for(const m of t.matchAll(/id="(\w+)"/g))controls[m[1]]=element(m[1])}
register(markup)
const $=id=>controls[id]
const api=new Function('document','window',script.split('</script>')[0]+
  ';return {groups,metrics,toggle,nearest,shown:()=>shown,charts:()=>charts,bounds:()=>[lo,hi],time:()=>time}')({getElementById:$},{devicePixelRatio:1.5})
assert.equal(api.metrics.length,11)
for(const [i,group] of api.groups.entries()){
  $('group').value=String(i)
  $('group').onchange()
  assert.equal(api.shown().length,group.runs.length)
  assert.equal($('timing').text.match(/<tr>/g).length,group.runs.length+1)
  const frame=group.runs[0].trace[0]
  assert.equal(api.nearest(group.runs[0].trace,-Infinity),frame)
  $('smooth').value='5'
  $('smooth').onchange()
  if(group.runs.length>1){
    api.toggle(0,{checked:false})
    assert.equal(api.shown().length,group.runs.length-1)
    api.toggle(0,{checked:true})
  }
  for(const z of ['accel','cruise','brake','stop','all']){
    $('zoom').value=z
    $('zoom').onchange()
    const [lo,hi]=api.bounds()
    assert(hi>lo)
    $('scrub').value='5000'
    $('scrub').oninput()
    assert(Math.abs(api.time()-(lo+hi)/2)<1e-8)
    for(const c of api.charts())assert.equal($('cursor'+c.k).style.left,$('cursorfps').style.left)
    $('plotfps').onclick({clientX:360})
    const t=api.time()
    $('plotms').onpointermove({clientX:750})
    assert.equal(api.time(),t)
    $('pin').onclick()
    $('plotms').onpointermove({clientX:750})
    assert(api.time()>t)
  }
  for(const v of ['detail','pacing','all']){
    $('view').value=v
    $('view').onchange()
    assert.equal(api.charts().length,v==='all'?11:6)
  }
  $('smooth').value='0'
}
assert(segments>0)
console.log(api.groups.length,'groups and',api.metrics.length,'synchronized plots checked')
