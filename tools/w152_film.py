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
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-v','warning','-n','-f','concat','-safe','1',
                    '-r','24','-i',str(index),'-an','-c:v','libx264','-threads','4','-crf','15','-pix_fmt','yuv420p',
                    '-movflags','+faststart',str(output)],check=True)
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-xerror','-i',str(output),'-f','null','-'],check=True)

if __name__=='__main__': film(sys.argv[1])
