"""Minimal ISO-BMFF (MP4) sample reader: per-frame byte ranges and presentation times.

Needed because OpenCV decodes AgiBot's 16-bit depth video (codec 'png', pix_fmt gray16be)
as 8-bit. In that video every sample is a complete PNG file, so reading the raw sample
and decoding it with cv2.imdecode(IMREAD_UNCHANGED) gives the true uint16 values.
Standard library only.
"""
import struct
from pathlib import Path

CONTAINERS = {b'moov', b'trak', b'mdia', b'minf', b'stbl', b'edts'}


def _boxes(buf, start=0, end=None):
    end = len(buf) if end is None else end
    i = start
    while i + 8 <= end:
        size, kind = struct.unpack('>I4s', buf[i:i + 8])
        header = 8
        if size == 1:
            size = struct.unpack('>Q', buf[i + 8:i + 16])[0]
            header = 16
        elif size == 0:
            size = end - i
        if size < header or i + size > end:
            raise ValueError(f'corrupt MP4 box {kind!r} at {i}')
        yield kind, i + header, i + size
        i += size


def _find(buf, path, start=0, end=None):
    for kind, s, e in _boxes(buf, start, end):
        if kind == path[0]:
            return (s, e) if len(path) == 1 else _find(buf, path[1:], s, e)
    return None


def _read_moov(path):
    """Return the moov box bytes, scanning top-level boxes without reading mdat."""
    with open(path, 'rb') as f:
        size = Path(path).stat().st_size
        pos = 0
        while pos + 8 <= size:
            f.seek(pos)
            hdr = f.read(16)
            box, kind = struct.unpack('>I4s', hdr[:8])
            if box == 1:
                box = struct.unpack('>Q', hdr[8:16])[0]
            elif box == 0:
                box = size - pos
            if kind == b'moov':
                f.seek(pos)
                return f.read(box)
            if box < 8:
                raise ValueError('corrupt MP4 top-level box')
            pos += box
    raise ValueError(f'{path}: no moov box')


class Track:
    def __init__(self, path, buf, s, e):
        self.path = path
        hdlr = _find(buf, [b'mdia', b'hdlr'], s, e)
        self.handler = buf[hdlr[0] + 8:hdlr[0] + 12].decode()
        mdhd = _find(buf, [b'mdia', b'mdhd'], s, e)
        v = buf[mdhd[0]]
        self.timescale = struct.unpack('>I', buf[mdhd[0] + (20 if v == 1 else 12):][:4])[0]
        st = _find(buf, [b'mdia', b'minf', b'stbl'], s, e)
        tables = {k: (a, b) for k, a, b in _boxes(buf, *st)}
        a, _ = tables[b'stsd']
        self.codec = buf[a + 12:a + 16].decode(errors='replace')
        self.width, self.height = struct.unpack('>HH', buf[a + 8 + 32:a + 8 + 36])
        self.sizes = self._stsz(buf, *tables[b'stsz'])
        self.offsets = self._offsets(buf, tables)
        dts = self._stts(buf, *tables[b'stts'])
        cts = self._ctts(buf, *tables[b'ctts']) if b'ctts' in tables else [0] * len(dts)
        self.edit_shift = self._edit_shift(buf, s, e)
        self.pts = [(d + c - self.edit_shift) / self.timescale for d, c in zip(dts, cts)]
        if not (len(self.sizes) == len(self.offsets) == len(self.pts)):
            raise ValueError('inconsistent sample tables')

    @staticmethod
    def _stsz(buf, a, b):
        fixed, n = struct.unpack('>II', buf[a + 4:a + 12])
        return [fixed] * n if fixed else list(struct.unpack(f'>{n}I', buf[a + 12:a + 12 + 4 * n]))

    @staticmethod
    def _stts(buf, a, b):
        n = struct.unpack('>I', buf[a + 4:a + 8])[0]
        out, t = [], 0
        for k in range(n):
            count, delta = struct.unpack('>II', buf[a + 8 + 8 * k:a + 16 + 8 * k])
            for _ in range(count):
                out.append(t)
                t += delta
        return out

    @staticmethod
    def _ctts(buf, a, b):
        v = buf[a]
        n = struct.unpack('>I', buf[a + 4:a + 8])[0]
        out = []
        for k in range(n):
            count, off = struct.unpack('>I' + ('i' if v else 'I'), buf[a + 8 + 8 * k:a + 16 + 8 * k])
            out += [off] * count
        return out

    def _edit_shift(self, buf, s, e):
        elst = _find(buf, [b'edts', b'elst'], s, e)
        if not elst:
            return 0
        a, _ = elst
        v, n = buf[a], struct.unpack('>I', buf[a + 4:a + 8])[0]
        for k in range(n):
            if v == 1:
                _, media_time = struct.unpack('>Qq', buf[a + 8 + 20 * k:a + 24 + 20 * k])
            else:
                _, media_time = struct.unpack('>Ii', buf[a + 8 + 12 * k:a + 16 + 12 * k])
            if media_time >= 0:  # first non-empty edit gives the media start
                return media_time
        return 0

    def _offsets(self, buf, tables):
        if b'stco' in tables:
            a, _ = tables[b'stco']
            n = struct.unpack('>I', buf[a + 4:a + 8])[0]
            chunks = struct.unpack(f'>{n}I', buf[a + 8:a + 8 + 4 * n])
        else:
            a, _ = tables[b'co64']
            n = struct.unpack('>I', buf[a + 4:a + 8])[0]
            chunks = struct.unpack(f'>{n}Q', buf[a + 8:a + 8 + 8 * n])
        a, _ = tables[b'stsc']
        n = struct.unpack('>I', buf[a + 4:a + 8])[0]
        runs = [struct.unpack('>III', buf[a + 8 + 12 * k:a + 20 + 12 * k]) for k in range(n)]
        offsets, sample = [], 0
        for r, (first, per_chunk, _) in enumerate(runs):
            last = runs[r + 1][0] - 1 if r + 1 < len(runs) else len(chunks)
            for c in range(first, last + 1):
                pos = chunks[c - 1]
                for _ in range(per_chunk):
                    offsets.append(pos)
                    pos += self.sizes[sample]
                    sample += 1
        return offsets

    def __len__(self):
        return len(self.sizes)

    def sample(self, i, f=None):
        own = f is None
        f = open(self.path, 'rb') if own else f
        try:
            f.seek(self.offsets[i])
            data = f.read(self.sizes[i])
        finally:
            if own:
                f.close()
        if len(data) != self.sizes[i]:
            raise ValueError(f'{self.path}: truncated sample {i}')
        return data


def video_track(path):
    buf = _read_moov(path)
    for kind, s, e in _boxes(buf, 8):
        if kind == b'trak':
            t = Track(path, buf, s, e)
            if t.handler == 'vide':
                return t
    raise ValueError(f'{path}: no video track')
