"""Low-frequency Windows GPU utilization samples for diagnosing outside load."""
import ctypes as c
from ctypes import wintypes as w
import subprocess
import time
import re


class Value(c.Structure):
    _fields_ = [('status', w.DWORD), ('value', c.c_double)]


class Item(c.Structure):
    _fields_ = [('name', w.LPWSTR), ('value', Value)]


class Load:
    def __init__(self):
        self.pdh = c.WinDLL('pdh')
        self.handle = w.HANDLE()
        self.counter = w.HANDLE()
        if self.pdh.PdhOpenQueryW(None, 0, c.byref(self.handle)):
            return
        if not self.pdh.PdhAddEnglishCounterW(self.handle, r'\GPU Engine(*)\Utilization Percentage',
                                              0, c.byref(self.counter)):
            self.pdh.PdhCollectQueryData(self.handle)

    def close(self):
        if self.handle:
            self.pdh.PdhCloseQuery(self.handle)

    def sample(self):
        if not self.counter or self.pdh.PdhCollectQueryData(self.handle):
            return {}
        size, count = w.DWORD(), w.DWORD()
        args = (self.counter, 0x200, c.byref(size), c.byref(count))
        self.pdh.PdhGetFormattedCounterArrayW(*args, None)
        if not size.value:
            return {}
        data = c.create_string_buffer(size.value)
        if self.pdh.PdhGetFormattedCounterArrayW(*args, data):
            return {}
        result = {}
        for item in c.cast(data, c.POINTER(Item*count.value)).contents:
            match = re.match(r'pid_(\d+)_.*_engtype_3D$', item.name)
            if match and item.value.status <= 1 and item.value.value > .01:
                pid = match[1]
                result[pid] = round(max(result.get(pid, 0), item.value.value), 2)
        return result


def launch(command, cwd, environment, stream, receipt):
    # The backend is a child of the launcher. Store only numeric process IDs
    # and utilization on the busiest 3D engine per process, no application names.
    probe = Load()
    start = time.monotonic()
    samples = receipt['load3D'] = []
    try:
        with subprocess.Popen(command, cwd=cwd, env=environment, stdout=stream, stderr=stream) as app:
            while True:
                try:
                    return app.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    elapsed = time.monotonic()-start
                    samples.append([round(elapsed, 2), probe.sample()])
                    if elapsed >= 420:
                        app.kill()
                        raise
    finally:
        probe.close()
