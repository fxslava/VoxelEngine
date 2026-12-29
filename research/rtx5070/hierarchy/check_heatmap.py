"""CPU-only synthetic coverage cases including blank bands and missing blend levels."""
import csv
from pathlib import Path
import tempfile

import numpy as np

from heatmap import CHAIN, FIELDS, check, decode, render


def test():
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        (folder/'materials.csv').write_text('frame,visible_pixels,exact_pixels,fallback_pixels,uncovered_pixels\n'
                                           '2,0,0,0,0\n1,7,1,5,1\n')
        with (folder/'materials.csv.bands.csv').open('w', newline='') as f:
            table = csv.writer(f)
            table.writerow(['frame','band',*FIELDS,*CHAIN])
            for frame in [2,1]:
                for j in range(6):
                    values = [0]*12
                    if frame==1 and j==0:
                        values = [6,1,1,4,0,640,640,1920,1536,768,2,3]
                    if frame==1 and j==5:
                        values = [1,0,0,0,1,3072,0,0,0,0,0,0]
                    table.writerow([frame,j,*values,0,0,0])
        def word(state, band, req, res):
            return state | (band<<3) | (req<<6) | (res<<18)
        pixels = [0,word(1,0,128,128),word(2,0,256,0),word(3,0,0,256),
                  word(3,0,0,512),word(3,0,0,768),word(3,0,256,256),word(4,5,3072,0)]
        path = folder/'materials.csv.frame-1.bin'
        np.array([4,2,1,*pixels],dtype='<u4').tofile(path)
        np.array([4,2,2,*([0]*8)],dtype='<u4').tofile(folder/'materials.csv.frame-2.bin')
        rows = check(folder)
        render(folder,1,folder/'1.png',rows)
        render(folder,2,folder/'2.png')
        pixels[1] = word(1,0,200,200)
        np.array([4,2,1,*pixels],dtype='<u4').tofile(path)
        try:
            decode(folder,1)
        except ValueError:
            return
        raise AssertionError('Changed sample was accepted')


if __name__ == '__main__':
    test()
    print('Heatmap checks passed.')
