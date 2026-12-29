from pixels import *
import tempfile
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    for words in [1,2]:
        with (root/'materials.csv.pixels').open('wb') as pixels, (root/'materials.csv').open('w') as f:
            print('frame,visible_pixels,exact_pixels,fallback_pixels,uncovered_pixels',file=f)
            for i in reversed(range(1,19)):
                print(f'{i},0,0,0,0' if i == 1 else f'{i},4,2,1,1',file=f)
                pixels.write(struct.pack('<4I',i,5,1,words))
                codes=[0,1+256,9+512,2+768,(5 if i!=18 else 2)+256]
                gaps=[0,0,1,100,5]
                for code,gap in zip(codes,gaps):
                    if i==1:code=gap=0
                    if words==1:pixels.write(struct.pack('<I',code))
                    else:pixels.write(struct.pack('<II',code+(gap<<10),0xffffffff if code==0 else 0x3f000000+i))
        rows=reduce_pixels(root)
        assert rows[0]['visible']==0 and rows[1]['prev_gained']==4
        assert rows[1]['backface']==1 and rows[1]['ancestor_vista']==1 and rows[1]['native_vista']==2
        assert rows[-1]['phase_switch']==1 and rows[-1]['prev_switch']==1
        if words==2:
            assert rows[-1]['ties']==1 and rows[-1]['near4']==2 and rows[-1]['overlap']==3
            assert rows[-1]['phase_near4_switch']==1 and rows[-1]['phase_depth_change']==4
        render(root,18,root/'test.png')
        with (root/'materials.csv.pixels').open('ab') as pixels:pixels.write(bytes(16))
        try: reduce_pixels(root)
        except ValueError: pass
        else: raise AssertionError('Expected invalid frame rejection')
print('Synthetic pixel validation passed')
