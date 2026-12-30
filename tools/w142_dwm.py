"""Sample desktop composition counters on the same QPC clock as Present.
Only desktop-level timing counters are available here. No pixels or other windows are read.
"""
from pathlib import Path
import ctypes as C
import csv
import datetime
import time

# Windows SDK dwmapi.h uses pshpack1.h, two UINTs per UNSIGNED_RATIO.
class Timing(C.Structure):
    _pack_=1
    _fields_=[(s,C.c_uint32 if s.startswith(('cb','rate','cDX')) or s=='cFramesOutstanding' else C.c_uint64)
              for s in """cbSize rateRefreshNumerator rateRefreshDenominator qpcRefreshPeriod
              rateComposeNumerator rateComposeDenominator qpcVBlank cRefresh cDXRefresh qpcCompose cFrame
              cDXPresent cRefreshFrame cFrameSubmitted cDXPresentSubmitted cFrameConfirmed cDXPresentConfirmed
              cRefreshConfirmed cDXRefreshConfirmed cFramesLate cFramesOutstanding cFrameDisplayed
              qpcFrameDisplayed cRefreshFrameDisplayed cFrameComplete qpcFrameComplete cFramePending
              qpcFramePending cFramesDisplayed cFramesComplete cFramesPending cFramesAvailable cFramesDropped
              cFramesMissed cRefreshNextDisplayed cRefreshNextPresented cRefreshesDisplayed cRefreshesPresented
              cRefreshStarted cPixelsReceived cPixelsDrawn cBuffersEmpty""".split()]


def sample(proc, out, timeout=310):
    user=C.windll.user32
    kernel=C.windll.kernel32
    dwm=C.windll.dwmapi
    freq=C.c_int64()
    kernel.QueryPerformanceFrequency(C.byref(freq))
    qpc=C.c_int64()
    keys=[key for key,kind in Timing._fields_ if key!='cbSize']
    start=time.monotonic()
    with (out/'dwm.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['local_time','qpc','frequency','hr','desktop_w','desktop_h',*keys])
        while proc.poll() is None:
            row=Timing(cbSize=C.sizeof(Timing))
            hr=dwm.DwmGetCompositionTimingInfo(None,C.byref(row))
            kernel.QueryPerformanceCounter(C.byref(qpc))
            writer.writerow([datetime.datetime.now().isoformat(),qpc.value,freq.value,hr,
                             user.GetSystemMetrics(0),user.GetSystemMetrics(1),*[getattr(row,k) for k in keys]])
            if timeout and time.monotonic()-start>timeout:
                raise TimeoutError("Please inspect the comparison editor")
            time.sleep(.025)

