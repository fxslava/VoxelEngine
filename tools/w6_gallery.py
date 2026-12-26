"""Build the portable review gallery from original editor captures and encoder outputs."""
from pathlib import Path
import argparse, shutil, json

parser=argparse.ArgumentParser()
parser.add_argument("reports",type=Path)
parser.add_argument("stage",type=Path)
args=parser.parse_args()
dst=args.stage/"Images"
dst.mkdir(exist_ok=True)
def copy(source,target):
    shutil.copyfile(args.reports/source,dst/target)
for arm in ("cu","dx"):
    copy(f"crystal/{arm}-cut/frame-380.png",f"{arm}-crystal.png")
    for case in "far mid close cut reopen detail gain freeze travel height voxel lod5 lod6 lod7".split():
        copy(f"final/{arm}-{case}/frame-420.png",f"{arm}-{case}.png")
    for case in ("ridge","overview"):
        copy(f"proof/{arm}-{case}/frame-165.png",f"{arm}-{case}.png")
    copy(f"final/{arm}-cut/frame-85.png",f"{arm}-before.png")
    copy(f"final/{arm}-cut/frame-420.png.ui.png",f"{arm}-editor.png")
    copy(f"final/{arm}-mid/frame-300.png",f"{arm}-earlier.png")
for case in "reference base roughness gradient microheight metallic ao coat coatrough emission transmission latent active misses normals lod".split():
    copy(f"channels/dx-{case}/frame-158.png",f"channel-{case}.png")
for a in ("Albedo","Norm"):
    copy(f"source/Mountain_{a}_reference.png",f"{a}.png")
copy("palette/palette.png","palette.png")
for l in (5,6,7):
    for name in ("weights","biomes","normal","parameters","reconstruction"):
        copy(f"latent/{name}-LOD{l}.png",f"{name}-{l}.png")
page=Path(__file__).with_name("w6_gallery.html").read_text(encoding="utf-8")
(args.stage/"Gallery.html").write_text(page,encoding="utf-8")
print("Gallery files",len(list(dst.glob("*.png"))))
