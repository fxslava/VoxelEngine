"""Assemble native 1280x720 captures for inline review. No relighting or tone edits."""
import argparse
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont

def sheet(root,title,items,cols,width,target):
    height=width*9//16
    canvas=Image.new("RGB",(cols*(width+12)+12,56+(height+50)*((len(items)+cols-1)//cols)),"#10181e")
    pen=ImageDraw.Draw(canvas)
    pen.text((14,10),title,font=ImageFont.truetype("segoeuib.ttf",23),fill="#f3cfb6")
    for i,(name,path) in enumerate(items):
        with Image.open(root/path) as img:
            if img.size!=(1280,720): raise ValueError(path)
            x,y=12+i%cols*(width+12),54+i//cols*(height+50)
            canvas.paste(img.convert("RGB").resize((width,height),Image.Resampling.LANCZOS),(x,y))
            pen.text((x+1,y+height+6),name,font=ImageFont.truetype("segoeui.ttf",18),fill="#e1edee")
    canvas.save(root/target,quality=96,subsampling=0)

VIEWS=[("Mountain  /  eye height","tiling/Eye/frame-310.png"),
       ("Mountain  /  intermediate","tiling/Intermediate/frame-310.png"),
       ("Mountain  /  elevated","views/Mountain2/frame-69.png"),
       ("MountainCaves  /  eye height","views/MountainCaves0/frame-69.png"),
       ("MountainCaves  /  intermediate","views/MountainCaves1/frame-69.png"),
       ("MountainCaves  /  elevated","views/MountainCaves2/frame-69.png")]
LIGHT=[("Direct only",134),("Direct + bump",139),("Direct + bump + ambient",144),
       ("Direct + bump + ambient with material AO",149)]
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("reports",type=Path)
    p.add_argument("subject",choices=["base","dense","scenes"])
    a=p.parse_args()
    if a.subject=="scenes":
        sheet(a.reports,"8×   /   Intel UHD 630    •    DX12   /   Isolated material lighting",VIEWS,3,480,"scenes.jpg")
    else:
        sheet(a.reports,"Mountain   /   8×   /   "+("30.52 mm" if a.subject=="base" else "7.63 mm")+" finest pitch",
              [(name,f"sampling/{a.subject}/frame-{i}.png") for name,i in LIGHT],2,644,a.subject+"-light.jpg")
