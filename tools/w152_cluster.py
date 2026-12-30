"""blender --background --factory-startup --python tools/w152_cluster.py -- <slot>"""
import bpy, hashlib, json, math, random, sys
from pathlib import Path
from mathutils import Vector
slot=Path(sys.argv[-1])
manifest=json.loads((slot/'reports/vegetation-inputs.json').read_text())
entry=manifest['Wave15Vegetation/Wave15Vegetation.blend']
source=Path(entry['source'])
assert hashlib.sha256(source.read_bytes()).hexdigest()==entry['sha256']
output=slot/'demos/Alpine patches.blend'
if output.exists(): raise FileExistsError(output)
output.parent.mkdir(exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
with bpy.data.libraries.load(str(source),link=False) as (library,selected):
    print('Source meshes',library.objects)
    selected.objects=[name for name in library.objects if 'lod0' in name.lower()]
objects={obj.name.split('.')[0].split('_')[0].split(' ')[0]:obj for obj in selected.objects if obj and obj.type=='MESH'}
print('Loaded',list(objects))
rng=random.Random(152)
for label,x0,counts in [('Meadow',-1.35,{'ShortGrass':37,'TallGrass':12,'Wildflower':8,'Broadleaf':13}),
                       ('Forest floor',1.35,{'Fern':15,'Shrub':3,'Rock':4,'DryGrass':12})]:
    collection=bpy.data.collections.new(label)
    bpy.context.scene.collection.children.link(collection)
    for kind,count in counts.items():
        source=next(obj for obj in selected.objects if obj and kind.lower() in obj.name.lower())
        for i in range(count):
            obj=source.copy()
            collection.objects.link(obj)
            a=rng.random()*2*math.pi
            r=math.sqrt(rng.random())
            obj.location=Vector((x0+math.cos(a)*r,math.sin(a)*r,0))
            obj.rotation_euler.z=rng.random()*2*math.pi
            obj.scale*=rng.uniform(.78,1.22)
            obj.hide_viewport=obj.hide_render=False
            obj['distribution_uri']='dist://'+kind
print('Authored',len(bpy.context.scene.objects))
bpy.ops.wm.save_as_mainfile(filepath=str(output))
