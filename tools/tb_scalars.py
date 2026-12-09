"""Scalars of a TensorBoard event file without TensorFlow: python tb_scalars.py EVENTS OUT.json [TAG_SUBSTRING ...]

Reads the TFRecord framing and the few protobuf fields needed (Event: wall_time 1, step 2, summary 5;
Summary.Value: tag 1, simple_value 2). OUT.json: {tag: [[wall_time, step, value], ...]}."""
import json
import struct
import sys


def varint(b, i):
    x = s = 0
    while True:
        c = b[i]
        i += 1
        x |= (c & 127) << s
        s += 7
        if c < 128:
            return x, i


def fields(b):
    i, n = 0, len(b)
    while i < n:
        k, i = varint(b, i)
        f, w = k >> 3, k & 7
        if w == 0:
            v, i = varint(b, i)
        elif w == 1:
            v, i = b[i:i + 8], i + 8
        elif w == 2:
            l, i = varint(b, i)
            v, i = b[i:i + l], i + l
        elif w == 5:
            v, i = b[i:i + 4], i + 4
        else:
            return
        yield f, w, v


def main():
    path, out, subs = sys.argv[1], sys.argv[2], sys.argv[3:]
    res = {}
    with open(path, "rb") as fh:
        while True:
            h = fh.read(12)
            if len(h) < 12:
                break
            n = struct.unpack("<Q", h[:8])[0]
            rec = fh.read(n)
            fh.read(4)
            if len(rec) < n:
                break
            wall, step, summ = 0.0, 0, None
            for f, w, v in fields(rec):
                if f == 1 and w == 1:
                    wall = struct.unpack("<d", v)[0]
                elif f == 2 and w == 0:
                    step = v
                elif f == 5 and w == 2:
                    summ = v
            if summ is None:
                continue
            for f, w, v in fields(summ):
                if f != 1 or w != 2:
                    continue
                tag, val = None, None
                for g, w2, u in fields(v):
                    if g == 1 and w2 == 2:
                        tag = u.decode("utf-8", "replace")
                    elif g == 2 and w2 == 5:
                        val = struct.unpack("<f", u)[0]
                if tag is None or val is None or (subs and not any(s in tag for s in subs)):
                    continue
                res.setdefault(tag, []).append([wall, step, val])
    json.dump(res, open(out, "w"))
    for t in sorted(res):
        print(f"{t:50s} {len(res[t]):7d} last {res[t][-1][2]:.4g}")


if __name__ == "__main__":
    main()
