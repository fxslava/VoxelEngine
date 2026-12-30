"""Short live MCP walkthrough with periodic frame samples. No captures on timing frames."""
import argparse
import json
from pathlib import Path
import time
from bunker import free_flight
from client import Client


def walk(instance):
    with Client(instance) as client, free_flight(client.call):
        q=client.call
        if not q('scene')['path'].endswith('/UndergroundBunker.scene'):
            raise RuntimeError('Open UndergroundBunker first')
        samples=[]
        poses=[]
        start=time.perf_counter()
        for i in range(120):
            u=i/119
            z=45+51*u
            x=-103-1.6*max(0,(z-91)/5)
            y=35+1.35*max(0,(55-z)/10)
            yaw=22*max(0,(z-91)/5)
            q('view',op='set',position=[x,y,z],yaw=yaw,pitch=4,fov=66)
            poses.append(client.latency_ms)
            if i%5==4:
                samples.append(q('status'))
        return dict(seconds=time.perf_counter()-start,poses_ms=poses,frames=samples)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--instance',required=True)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    result=walk(args.instance)
    if args.output:
        args.output.write_text(json.dumps(result,indent=2))
    print(len(result['poses_ms']),'poses in',round(result['seconds'],2),'seconds')
