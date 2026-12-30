"""Meter-scale modular steelwork. Only mesh assets are written here.
The example client imports each part and places editable instances via MCP.
"""
from collections import defaultdict
from math import cos, sin, tau, radians

PALETTE = {
    'basalt': dict(color=[.063, .083, .098], metallic=.52, roughness=.49),
    'zinc': dict(color=[.28, .34, .35], metallic=.47, roughness=.55),
    'porcelain': dict(color=[.56, .57, .48], roughness=.63),
    'ochre': dict(color=[.94, .36, .035], metallic=.17),
    'vermillion': dict(color=[.62, .065, .018], roughness=.49),
    'strip': dict(color=[.85, .95, 1], emissive=[.66, .93, 1]),
    'amber': dict(color=[1, .31, .035], emissive=[1, .21, .01]),
    'cyan': dict(color=[.02,.58,.76], emissive=[.02,.61,.89]),
    'glass': dict(color=[.018, .095, .135], metallic=.6, roughness=.18),
}


class Part:
    def __init__(self):
        self.vertices = []
        self.faces = []

    def extrude(self, outline, start, end):
        # Counter-clockwise XY outline, extruded along local Z.
        n = len(outline)
        offset = len(self.vertices) + 1
        self.vertices.extend((x, y, z) for z in (start, end) for x, y in outline)
        for i in range(n):
            a, b = offset + i, offset + (i + 1) % n
            self.faces.extend([(a, b, b+n), (a, b+n, a+n)])
        for i in range(1, n-1):
            a = offset + i
            self.faces.extend([(offset, a+1, a), (offset+n, a+n, a+n+1)])

    def box(self, x, y, z, width, height, depth, angle=0, bevel=0):
        c, s = cos(radians(angle)), sin(radians(angle))
        u, v = width / 2, height / 2
        if bevel:
            r = min(bevel, u*.9, v*.9)
            loop = [(-u+r,-v),(u-r,-v),(u,-v+r),(u,v-r),(u-r,v),(-u+r,v),(-u,v-r),(-u,-v+r)]
        else:
            loop = [(-u,-v),(u,-v),(u,v),(-u,v)]
        self.extrude([(x+a*c-b*s, y+a*s+b*c) for a,b in loop], z-depth/2, z+depth/2)

    def pipe(self, x, y, z, radius, length):
        self.extrude([(x+radius*cos(i*tau/16), y+radius*sin(i*tau/16)) for i in range(16)],
                     z-length/2, z+length/2)

    def save(self, path):
        with path.open('w', encoding='ascii') as f:
            for v in self.vertices:
                f.write('v %.6f %.6f %.6f\n' % v)
            for a,b,c in self.faces:
                f.write(f'f {a} {b} {c}\n')


def portal():
    p = defaultdict(Part)
    dark, trim, paint = p['basalt'], p['zinc'], p['ochre']
    for side in (-1, 1):
        x = side*3.35
        trim.box(x, 2.45, .55, 2.95, 5.5, 2.9, bevel=.34)
        dark.box(x, 2.5, -.93, 2.42, 4.9, .23, bevel=.28)
        for j in range(3):
            trim.box(x, .92+j*1.6, -1.08, 2.18, 1.53, .14, bevel=.1)
        paint.box(x, 1.5, -1.16, 2.14, .23, .05)
        for j in range(7):
            dark.box(x, 3.73+j*.115, -1.21, 1.65, .072, .14)
        dark.box(side*1.9, 1.93, -.28, .43, 4.2, 1.54)
        paint.box(side*1.71, 1.8, -1.09, .16, 3.36, .13)
        p['strip'].box(side*2.32, 2.25, -1.26, .12, 1.10, .12)
        for j in range(4):
            dark.box(side*1.71, .35+j*.21, -1.165, .165, .095, .022, 26*side)
        for j in range(6):
            dark.pipe(x+side*.88, .37+.81*j, -1.21, .043, .07)
        dark.box(side*1.49, 3.42, -.1, .48, 1.1, 2.3, side*45)
        for j in range(3):
            dark.pipe(side*(2.86+j*.41), 4.98, -1.3, .11, .38)
    dark.box(0, 4.36, .28, 5.15, 1.59, 3.24, bevel=.18)
    trim.box(0, 5.23, .22, 9.94, .42, 3.68, bevel=.16)
    paint.box(0, 4.91, -1.39, 4.8, .13, .12)
    p['strip'].box(0, 3.62, -1.36, 2.56, .10, .10)
    # Backlit station code 16, flanked by registration bars.
    for x,segments in ((-.37,'bc'),(.26,'acdefg')):
        for seg,(dx,dy,w,h) in zip('abcdefg',[(0,.38,.42,.087),(.21,.19,.085,.38),
                (.21,-.19,.085,.38),(0,-.38,.42,.087),(-.21,-.19,.085,.38),
                (-.21,.19,.085,.38),(0,0,.42,.087)]):
            if seg in segments:
                p['strip'].box(x+dx,4.27+dy,-1.37,w,h,.06,bevel=.02)
    for i in range(3):
        for d in (-1,1):
            paint.box(d*(1.15+.31*i),4.24,-1.39,.16,.51,.08, -26)
    return p


def rib():
    p = defaultdict(Part)
    for d in (-1,1):
        p['basalt'].box(d*2.08,1.92,0,.54,4.1,.52,bevel=.09)
        p['zinc'].box(d*2.06,1.93,-.29,.34,3.8,.11,bevel=.09)
        p['basalt'].box(d*1.72,3.48,0,.46,1.44,.50,d*45)
        p['ochre'].box(d*1.72,3.48,-.265,.19,1.27,.09,d*45)
        p['ochre'].box(d*2.07,.63,0,.56,.27,.68)
        p['amber'].box(d*1.92,1.25,-.36,.1,.38,.07)
    p['basalt'].box(0,3.98,0,4.16,.5,.5)
    p['strip'].box(0,3.715,0,2.4,.09,.38)
    return p


def deck():
    p = defaultdict(Part)
    p['basalt'].box(0,-.18,0,4.51,.24,6)
    for i in range(4):
        for d in (-1,1):
            z=-2.25+1.5*i
            p['zinc'].box(d*.775,-.045,z,1.52,.09,1.47)
            p['basalt'].box(d*1.88,-.04,z,.66,.08,1.47)
            p['ochre'].box(d*1.39,.005,z,.072,.012,1.46)
            for j in range(10):
                p['zinc'].box(d*1.77,.007,z-.63+j*.14,.32,.018,.052)
    return p


def services():
    p = defaultdict(Part)
    for d in (-1,1):
        for i, key in enumerate(('vermillion','basalt','zinc')):
            x=d*(1.94-.32*i)
            p[key].pipe(x,3.61,0,.125,6)
            for z in (-2.72,0,2.72):
                p['zinc' if i!=2 else 'basalt'].pipe(x,3.61,z,.158,.115)
        for z in (-2.32,2.32):
            p['basalt'].box(d*2.14,.28,z,.26,.56,1.34)
            p['amber'].box(d*1.99,.23,z,.04,.055,1.2)
    p['basalt'].box(0,4.06,0,2.64,.18,6)
    for d in (-1,1):
        p['zinc'].box(d*.72,3.93,0,.46,.13,4.1)
        p['strip'].box(d*.72,3.83,0,.32,.09,3.83)
    return p


def bulkhead():
    p = defaultdict(Part)
    p['basalt'].box(0,1.95,0,2.96,4.14,.23,bevel=.09)
    p['porcelain'].box(0,1.9,-.15,2.84,3.70,.12,bevel=.12)
    p['ochre'].box(0,1.16,-.22,2.79,.16,.04)
    p['glass'].box(0,2.42,-.22,2.46,.92,.07,bevel=.1)
    for j in range(4):
        p['zinc'].box(0,.35+j*.13,-.24,2.21,.08,.08)
    p['strip'].box(0,3.58,-.26,1.55,.085,.08)
    return p


def telemetry():
    # Rack-width evacuation readout, scoped to one instrument bay.
    p = defaultdict(Part)
    p['basalt'].box(0,0,0,2.38,.83,.065,bevel=.075)
    def mark(x,y,w,h,material='cyan',angle=0):
        p[material].box(x,y,-.041,w,h,.014,angle)
    mark(-.84,.319,.43,.042,'strip')
    mark(-.475,.319,.21,.042,'amber')
    for j in range(5):
        mark(-.94,-.26+.098*j,.19,.015,'strip')
        mark(-.62,-.26+.098*j,.11,.015)
    for i in range(22):
        h=.07+.12*(1+sin(i*.46))+.055*(1+cos(i*.98))
        mark(-.38+.041*i,-.229+h/2,.024,h,'amber' if i in (4,5,16) else 'cyan')
    for i in range(36):
        a=tau*i/36
        mark(.805+.225*cos(a),.225*sin(a),.067 if i%3==0 else .03,.013,
             'amber' if i in range(3,9) else 'cyan',360*i/36)
    mark(.86,.064,.175,.018,'strip',45)
    mark(.805,0,.052,.052,'amber')
    for n in range(10):
        mark(-.32+n*.088,.31,.053,.019)
    return p


def landing():
    p = defaultdict(Part)
    for side in (-1,1):
        p['ochre'].box(side*1.56,.012,0,.076,.022,8.94)
        for i in range(12):
            p['basalt'].box(side*2.35,.007,-4.06+i*.72,.42,.015,.33)
            for j in range(4):
                p['zinc'].box(side*2.35,.019,-4.18+i*.72+j*.079,.4,.012,.026)
        for i in range(6):
            p['porcelain'].box(side*1.74,.01,-3.87+i*1.5,.15,.02,.4)
        for i in range(3):
            p['ochre'].box(side*.29,.011,-2.61+i*.38,.59,.023,.09)
    p['basalt'].box(0,-1.23,0,9.12,2.12,8.88)
    for i in range(8):
        p['zinc'].box(0,-.25-.15*i,-4.73-.38*i,4.62,.2,.4)
        p['ochre'].box(0,-.146-.15*i,-4.89-.38*i,4.59,.01,.05)
    return p


def library(runtime):
    directory = runtime/'assets/steel'
    directory.mkdir(exist_ok=True, parents=True)
    kit = {}
    unit = Part()
    unit.box(0,0,0,1,1,1)
    unit.save(directory/'unit.obj')
    for generate in (portal, rib, deck, services, bulkhead, telemetry, landing):
        name = generate.__name__
        kit[name] = []
        for finish, part in generate().items():
            path = directory/f'{name}-{finish}.obj'
            part.save(path)
            kit[name].append((finish, path.relative_to(runtime).as_posix()))
    return kit
