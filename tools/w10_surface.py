"""Build the Mountain height seed for the GPU distribution pass."""
import json
from pathlib import Path
from voxel_masks import mountain_sources

runtime=Path("out/dev/src/editor")
assets=json.loads((runtime/"inputs.json").read_text())["assets"]
elevation,_,_=mountain_sources(assets)
(elevation-50).astype("<f4").tofile(runtime/"Mountain.grass.f32")
