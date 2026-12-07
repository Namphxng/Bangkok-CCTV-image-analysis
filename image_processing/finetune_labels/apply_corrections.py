"""Apply corrections to YOLO label files.
Corrections file lines:  <stem> | <op>; <op>; ...
ops:  del i,j,...        delete pre-label boxes by index
      cls i=<c>          change class of box i (c in car/moto/bus/truck)
      add <c> x1 y1 x2 y2   new box, normalized corners
      ok                 no change
Indices always refer to the ORIGINAL pre-label (labels_prelabel_backup), so re-running is idempotent.
"""
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]); CORR = Path(sys.argv[2])
C = {'car': 0, 'moto': 1, 'bus': 2, 'truck': 3}

def apply(lines, ops):
    boxes = [l.split() for l in lines if l.strip()]
    dele, new = set(), []
    for op in (o.strip() for o in ops.split(';') if o.strip()):
        k, *rest = op.split(None, 1)
        arg = rest[0] if rest else ''
        if k == 'ok':
            continue
        elif k == 'del':
            dele |= {int(i) for i in arg.replace(' ', '').split(',')}
        elif k == 'cls':
            for part in arg.split(','):
                i, c = part.split('=')
                boxes[int(i)][0] = str(C[c.strip()])
        elif k == 'add':
            c, *v = arg.split()
            x1, y1, x2, y2 = map(float, v)
            assert 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1, op
            new.append([str(C[c]), f'{(x1+x2)/2:.6f}', f'{(y1+y2)/2:.6f}', f'{x2-x1:.6f}', f'{y2-y1:.6f}'])
        else:
            raise ValueError(op)
    assert all(i < len(boxes) for i in dele), (dele, len(boxes))
    out = [b for i, b in enumerate(boxes) if i not in dele] + new
    keep = []   # drop a box that duplicates an earlier one of the same class (IoU > 0.5)
    for b in out:
        if not any(k[0] == b[0] and iou(k, b) > 0.5 for k in keep):
            keep.append(b)
    return [' '.join(b) for b in keep]

def iou(a, b):
    def xyxy(r):
        x, y, w, h = map(float, r[1:]); return x - w / 2, y - h / 2, x + w / 2, y + h / 2
    a, b = xyxy(a), xyxy(b)
    i = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)

if __name__ == '__main__':
    assert apply(['0 .5 .5 .1 .1', '1 .2 .2 .1 .1'], 'del 0; cls 1=car; add moto 0.1 0.1 0.3 0.5') == \
        ['0 .2 .2 .1 .1', '1 0.200000 0.300000 0.200000 0.400000']
    seen, dropped = set(), []
    for line in CORR.read_text().splitlines():
        if not line.strip() or line.startswith('#'):
            continue
        stem, ops = (s.strip() for s in line.split('|', 1))
        assert stem not in seen, f'duplicate {stem}'; seen.add(stem)
        if ops.split(';')[0].strip().startswith('drop'):   # too dense/dark to label reliably: excluded from training
            dropped.append(stem); continue
        src = (ROOT / 'labels_prelabel_backup' / f'{stem}.txt').read_text().splitlines()
        (ROOT / 'labels' / f'{stem}.txt').write_text('\n'.join(apply(src, ops)))
    (ROOT.parent / 'dropped.txt').write_text('\n'.join(dropped))
    print(f'applied {len(seen) - len(dropped)} images, dropped {len(dropped)}')
