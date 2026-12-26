"""Independent memory model for tiled 32-cubed material fixtures at decoded L0."""
from argparse import ArgumentParser
import csv
import math
import sys

CAPACITY = 65536
PAGE = 65536
JOBS = 2048
FRAMES = 2


def classify(kind):
    # Tiled XZ with no surface at either Y limit. A cell straddles the
    # composed surface iff one or more corners differ in sign. At equal
    # quality every such cell requests the eight trilinear sample corners.
    top = {}
    for z in range(32):
        for x in range(32):
            top[x, z] = {
                'flat': 13.45,
                'rough': 16.34 + 5.32*math.sin(math.tau*x/16)*math.cos(math.tau*z/32)
                               + 2.19*math.sin(math.tau*(x-z)/8),
                'cave': 23.45 + 1.5*math.sin(math.tau*x/32)*math.cos(math.tau*z/16)
            }[kind]
    occupied = set()
    for (x, z), height in top.items():
        for y in range(32):
            tube = (z-15.35)**2 + (y-10.72-1.6*math.cos(math.tau*x/32))**2 < 5.26**2
            if y < height and not (kind == 'cave' and tube):
                occupied.add((x,y,z))
    bricks, samples = set(), set()
    cells = 0
    for z in range(32):
        for x in range(32):
            for y in range(31):
                corners = [((x+dx)%32,y+dy,(z+dz)%32)
                           for dx in (0,1) for dy in (0,1) for dz in (0,1)]
                if 0 < sum(p in occupied for p in corners) < 8:
                    samples.update(corners)
                    cells += 1
    for x,y,z in samples:
        bricks.add((x//4,y//4,z//4))
    assert 0 < len(samples) <= len(bricks)*64 <= 32**3
    if kind == 'flat':
        assert cells == 32**2 and len(samples)==2048 and len(bricks)==64
    return cells,len(samples),len(bricks)


def padded(n):
    return math.ceil(n/PAGE)*PAGE


def model(kind, counts, tiles, backend, channels):
    cells, samples, active = counts
    chunks = tiles**2
    sparse = active*chunks
    dense = 512*chunks
    # Both use the same fixed latent atlas policy and generation batch limits.
    # CUDA scratch allocations use requested lengths. DX buffers are modeled
    # individually at a 64 KiB resource alignment.
    latent = 1024*80*2*(256 if backend=='dx' else channels)
    if backend=='dx':
        common = FRAMES*(padded(JOBS*112)+padded(16))
        staging_ceiling = FRAMES*1024*80*2*channels
    else:
        common = FRAMES*padded(JOBS*1024) + JOBS*(112+1024)
        staging_ceiling = 0
    feedback = padded(CAPACITY*8)+(1+FRAMES)*padded((CAPACITY+2)*4)
    table = padded(CAPACITY*36)
    scratch = common+feedback+FRAMES*table
    sparse_bytes = CAPACITY*1024+latent+table+scratch
    # Dense comparison grants one page per chunk and trivial direct lookup
    # with no GPU feedback, since every chunk in this fixture is requested.
    dense_bytes = dense*1024+latent+common+padded(36*chunks)*(1+FRAMES)
    halo_bytes = padded(sparse*216*16)
    return dict(scene=kind, backend=backend, channels=channels,
                surface_cells_per_chunk=cells, support_samples_per_chunk=samples,
                bricks_per_chunk=active, chunks=chunks, requested_bricks=sparse,
                generation_savings_pct=round(100*(1-sparse/dense),3),
                referenced_pbr_bytes=samples*chunks*16, active_payload_bytes=sparse*1024,
                aligned_6cubed_halo_payload_bytes=halo_bytes, dense_payload_bytes=dense*1024,
                pool_bytes=CAPACITY*1024, pool_slack_bytes=max(CAPACITY-sparse,0)*1024,
                overflow_bricks=max(sparse-CAPACITY,0), latent_bytes=latent,
                index_bytes=table, scratch_bytes_excl_dynamic=scratch,
                scratch_alignment_bytes=scratch-(common+CAPACITY*8+(1+FRAMES)*(CAPACITY+2)*4+FRAMES*table)
                                        +(FRAMES*(padded(JOBS*112)-JOBS*112+padded(16)-16) if backend=='dx' else 0),
                dynamic_stage_upper_bytes=staging_ceiling, sparse_floor_bytes=sparse_bytes,
                dense_floor_bytes=dense_bytes,
                residency_savings_pct_at_floor=round(100*(1-sparse_bytes/dense_bytes),3)
                                              if sparse<=CAPACITY else 'DOES_NOT_FIT')


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--tiles',type=int,default=15,help='XZ tile count per axis')
    args=parser.parse_args()
    if args.tiles<1:
        parser.error('positive tile count required')
    rows=[]
    for kind in ('flat','rough','cave'):
        counts=classify(kind)
        for backend in ('dx','cu'):
            for channels in (32,256):
                rows.append(model(kind,counts,args.tiles,backend,channels))
    writer=csv.DictWriter(sys.stdout,fieldnames=rows[0],lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)


if __name__=='__main__':
    main()
