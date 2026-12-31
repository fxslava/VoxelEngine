"""Read the private UE5.3 editor's 2K RGBA16F source textures using its local SDK.

No downloads, package modification, encrypted or cooked formats. Only the
original editor textures in this collection's fixed source layout are supported.
"""
import ctypes as ct
import hashlib
import json
import struct
import zlib
from pathlib import Path

import numpy as np
from PIL import Image


class Source:
    def __init__(self, surfaces: Path, sdk: Path):
        self.surfaces = surfaces
        self.sdk = ct.CDLL(str(sdk.resolve(strict=True)))
        self.unpack = self.sdk.OodleLZ_Decompress
        p, n, i = ct.c_void_p, ct.c_int64, ct.c_int32
        self.unpack.argtypes = [p,n,p,n,i,i,i,p,n,p,p,p,n,i]
        self.unpack.restype = n

    def plane(self, asset, channel):
        paths = list(self.surfaces.glob(f"*_{asset}/T*_2K_{channel}.uasset"))
        if len(paths) != 1:
            raise ValueError(f"Expected one texture for {asset} {channel}")
        package = paths[0].read_bytes()
        start = package.find(b"\xb7ucb",0,1<<20)
        if b"TSF_RGBA16F" not in package[:2048] or b"2048x2048" not in package[:65536]:
            raise ValueError(f"Unsupported source layout {paths[0]}")
        image = self.current(package, start) if start >= 0 else self.legacy(package)
        if not np.isfinite(image).all():
            raise ValueError(f"Nonfinite source pixels in {paths[0]}")
        return image, dict(name=paths[0].name,sha256=hashlib.sha256(package).hexdigest())


    @staticmethod
    def legacy(package):
        start = package.index(struct.pack("<QQ", 0x9e2a83c1, 131072), 4, 65536)
        size, raw = struct.unpack_from("<QQ",package,start+16)
        body = start + 32 + 256*16
        if raw != 2048*2048*8 or size+body != len(package)-4:
            raise ValueError("Invalid source dimensions")
        target = bytearray()
        for off in range(start+32,body,16):
            length, stride = struct.unpack_from("<QQ",package,off)
            if stride != 131072 or not 0<length<=stride+256:
                raise ValueError("Invalid texture block")
            stream = zlib.decompressobj()
            block = stream.decompress(package[body:body+length],stride+1)
            if len(block) != stride or not stream.eof or stream.unused_data:
                raise ValueError("Incomplete texture block")
            target.extend(block)
            body += length
        if body != len(package)-4:
            raise ValueError("Mismatched payload size")
        return np.frombuffer(target,dtype="<f2").reshape(2048,2048,4)

    def current(self,package,start):
        crc, method, log, count, size, total = struct.unpack_from(">IB2xBIQQ",package,start+4)
        body = start+64+4*count
        if (method!=3 or log!=18 or count!=128 or size!=2048*2048*8 or
                start+total!=len(package)-4 or zlib.crc32(package[start+8:body])!=crc):
            raise ValueError("Invalid or unsupported compressed buffer")
        sizes = struct.unpack_from(">128I",package,start+64)
        if sum(sizes)+body!=start+total or min(sizes)==0 or max(sizes)>1<<log:
            raise ValueError("Invalid texture block lengths")
        image = np.empty((2048,2048,4),dtype="<f2")
        stride = 1 << log
        for j, length in enumerate(sizes):
            block = package[body:body+length]
            dest = image.ctypes.data+j*stride
            if length==stride:
                ct.memmove(dest,block,stride)
            elif self.unpack(block,length,dest,stride,1,0,0,None,0,None,None,None,0,3)!=stride:
                raise ValueError(f"Texture read failed for block {j}")
            body += length
        return image

def bytes8(array):
    return np.rint(np.clip(array,0,1)*255).astype(np.uint8)


def prepare(source, asset, folder, name, width):
    folder.mkdir(parents=True,exist_ok=True)
    descriptor = dict(version=1, metres=width, normalConvention="DX")
    inputs = []
    def quarter(channel):
        image, meta = source.plane(asset,channel)
        inputs.append(meta)
        # Preserve energy when reducing a linear 2K source to a 1K mip.
        return image.reshape(1024,2,1024,2,4).mean(axis=(1,3),dtype=np.float32)[:,:,:3]

    def save(channel, plane):
        descriptor[channel] = name+"-"+channel+".png"
        Image.fromarray(bytes8(plane)).save(folder/descriptor[channel],compress_level=2)

    albedo = np.clip(quarter("D"),0,1)
    srgb = np.where(albedo<=.0031308,12.92*albedo,1.055*albedo**(1/2.4)-.055)
    save("baseColor",srgb)
    normal = 2*quarter("N")-1
    normal /= np.maximum(np.linalg.norm(normal,axis=2,keepdims=True),1.e-6)
    save("normal",.5*normal+.5)
    packed = quarter("ORDp")
    save("height",packed[:,:,2])
    packed[:,:,2]=0   # ORDp carries displacement, the palette is dielectric.
    save("arm",packed)
    (folder/(name+".isopbr")).write_text(json.dumps(descriptor,indent=2)+"\n")
    (folder/(name+".source.json")).write_text(json.dumps(dict(asset=asset,sources=inputs),indent=2)+"\n")
    encoded = bytes8(srgb).astype(np.float64)/255.
    linear = np.where(encoded<=.04045,encoded/12.92,((encoded+.055)/1.055)**2.4)
    return linear.reshape(-1,3),inputs[0]["sha256"]
