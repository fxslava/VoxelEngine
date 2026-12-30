"""Encode unmodified ordered viewport captures. Never mix these frames with profiler samples."""
import json, subprocess, sys
from w152_stats import images, reports, log
import imageio_ffmpeg

def film(case):
    folder=reports/case
    files=[folder/value for key,value in images(folder).items() if key.startswith('step')]
    if len(files)!=241 or not all(f.exists() for f in files): raise ValueError((case,len(files)))
    index=folder/'sequence.txt'
    index.write_text(''.join(f"file '{p.name}'\n" for p in files))
    output=folder/'flight.mp4'
    ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
    with subprocess.Popen([ffmpeg,'-hide_banner','-v','error','-n','-f','image2pipe','-framerate','24',
                           '-c:v','png','-i','pipe:0','-an','-c:v','libx264','-threads','4','-crf','15',
                           '-pix_fmt','yuv420p','-movflags','+faststart',str(output)],stdin=subprocess.PIPE) as proc:
        for image in files: proc.stdin.write(image.read_bytes())
        proc.stdin.close()
        if proc.wait(): raise RuntimeError('Flight encode failed')
    verify=subprocess.check_output([ffmpeg,'-v','error','-xerror','-progress','pipe:1','-i',str(output),
                                    '-f','null','-'],text=True)
    if 'frame=241' not in verify.splitlines(): raise ValueError('Incomplete decode')
    print('Decoded all 241 samples at 24 fps',output)

if __name__=='__main__': film(sys.argv[1])
