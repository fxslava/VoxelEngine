"""Short fixed-step x dolly across the foreground. Run under the adapter lease."""
import argparse
import os
from pathlib import Path
from w111_run import shot
from w9_run import run
from w12_tiling import POSES

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    parser.add_argument("--fields",type=Path,required=True)
    args=parser.parse_args()
    pose=POSES["Close"]
    os.environ.update(ISOLITH_GEO_FIELDS=str(args.fields.resolve()),ISOLITH_MATERIALS="1",
        ISOLITH_GEO_ENABLE="1",ISOLITH_GEO_EVAL="1",ISOLITH_GEO_BATCH="2048",
        ISOLITH_GRASS_MODE="0",ISOLITH_GRASS_PROFILE="1",ISOLITH_MATERIAL_COVERAGE="1",
        ISOLITH_GEO_DENSITY="170",ISOLITH_GEO_REFINEMENT="0",ISOLITH_GEO_TILING="8",
        ISOLITH_MATERIAL_POOL_MIB="256")
    script=[shot(72,"start")]
    for i in range(16):
        t=74+2*i
        script.extend([dict(op="teleport",atFrame=t,eye=[.012*(i+1),*pose[1:3]]),
                       shot(t+1,f"step{i+1:02d}")])
    script.append(shot(140,"settled"))
    return 0 if run(Path("out/dev/src/editor").resolve(),args.out.resolve(),"assets/scenes/Mountain.scene",
                    145,pose,script=script,shots=True,trace=True) else 1

if __name__=="__main__":
    raise SystemExit(main())
