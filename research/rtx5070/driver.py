"""Read the NVIDIA DRS profile only. See NVIDIA/nvapi nvapi.h, nvapi_interface.h
and NvApiDriverSettings.h. Windows x64, NVDRS_SETTING_V1 packed to 4 bytes."""
import ctypes as c
import json

query = c.WinDLL('nvapi64.dll', winmode=0x800).nvapi_QueryInterface
query.argtypes = [c.c_uint]
query.restype = c.c_void_p
ptr = c.c_void_p


def call(code, types=(), args=(), allowed=()):
    address = query(code)
    if not address:
        raise RuntimeError(hex(code))
    status = c.CFUNCTYPE(c.c_int, *types)(address)(*args)
    if status and status not in allowed:
        raise RuntimeError(hex(code), status)
    return status


class Setting(c.Structure):
    _pack_ = 4
    _fields_ = [('version',c.c_uint), ('name',c.c_wchar*2048),
                ('id',c.c_uint), ('type',c.c_uint), ('location',c.c_uint),
                ('default',c.c_uint), ('valid',c.c_uint),
                ('factory',c.c_uint*1025), ('value',c.c_uint*1025)]


def read(session, exe):
    profile = ptr()
    app = (c.c_uint * (2+3*1024))()
    app[0] = c.sizeof(app) | 65536
    missing = exe != 'base' and call(0xeee566b2,(ptr,c.c_wchar_p,ptr,ptr),
                   (session,exe,c.byref(profile),app),(-166,))
    if exe == 'base':
        call(0xda8466a0,(ptr,ptr),(session,c.byref(profile)))
    elif missing:
        call(0x617bff9f,(ptr,ptr),(session,c.byref(profile)))
    data = {'profile':'base' if exe=='base' else 'global' if missing else 'application'}
    for key,code in [('max_fps',0x10835002),('idle_fps',0x10835016),('vsync',0x00A879CF)]:
        item = Setting()
        item.version = c.sizeof(item) | 65536
        absent = call(0x73bf8338,(ptr,ptr,c.c_uint,ptr),
                      (session,profile,code,c.byref(item)),(-160,))
        if absent:
            data[key] = 'unset'
        else:
            assert item.id == code and item.type == 0
            data[key] = hex(item.value[0]) if key=='vsync' else item.value[0]
    return data


if __name__ == '__main__':
    call(0x0150e828)
    session = ptr()
    call(0x0694d52e,(ptr,),(c.byref(session),))
    try:
        call(0x375dbd6b,(ptr,),(session,))
        print(json.dumps({exe:read(session,exe) for exe in
                          ['base','EditorDx12.exe','EditorApp.exe','replay.exe']},indent=2))
    finally:
        call(0xdad9cff8,(ptr,),(session,))
