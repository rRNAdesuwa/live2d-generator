"""Version-scoped, offline CAFF interoperability for user-owned Cubism models.

Format evidence: installed Cubism 5.3.04 ArchiveReader, ArchiveWriter and
RandomAccess; JAR SHA256 c9bb3e9960bf49908a531b7010421c393a8dd5f9376745eb6fdb273f41a1cf5d.
This edits model documents, never the installed program or its licensing.
Editor acceptance and exported runtime verification remain separate gates.
"""
from dataclasses import dataclass
from pathlib import Path
import argparse
import hashlib
import io
import json
import struct
import zipfile
import zlib


def xor_mask(key, size):
    # The installed Java code promotes a signed int before `(long)key << 32 |
    # (long)key`. A negative key sign-extends the second operand, so its upper
    # 32 bits are all ones rather than a repeated unsigned key.
    if size <= 4:
        return key
    return (key << 32 | key) if key < 0x80000000 else (0xffffffff00000000 | key)


@dataclass
class Entry:
    name: str
    tag: str
    obfuscated: bool
    compression: int
    stored: bytes
    decoded: bytes


@dataclass
class Archive:
    header: bytes
    key: int
    entries: list[Entry]

    def get(self, name):
        return next(e.decoded for e in self.entries if e.name == name)

    def write_new(self, path, replacements=None, keep_names=None):
        """Write a new file only, retaining unknown entries unless selected out."""
        path = Path(path)
        if path.exists():
            raise FileExistsError(path)
        replacements = replacements or {}
        if set(replacements) - {e.name for e in self.entries}:
            raise ValueError('Replacement must identify an existing entry')
        entries = []
        for e in self.entries:
            if keep_names is not None and e.name not in keep_names:
                continue
            stored = e.stored
            if e.name in replacements:
                raw = replacements[e.name]
                if e.compression == 16:
                    stored = raw
                else:
                    buffer = io.BytesIO()
                    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED,
                                         compresslevel=1 if e.compression == 33 else 5) as z:
                        z.writestr('contents', raw)
                    stored = buffer.getvalue()
                if e.obfuscated:
                    stored = bytes(b ^ (self.key & 255) for b in stored)
            entries.append((e, stored))

        def integer(value, size):
            mask = xor_mask(self.key, size)
            return ((value ^ mask) & ((1 << (8 * size)) - 1)).to_bytes(size, 'big')

        def string(value):
            raw = value.encode('utf-8')
            size = len(raw)
            if size >= 0x10000000:
                raise ValueError('CAFF string too long')
            chunks = [size & 127]
            size >>= 7
            while size:
                chunks.insert(0, (size & 127) | 128)
                size >>= 7
            return bytes(b ^ (self.key & 255) for b in chunks) + bytes(
                b ^ (self.key & 255) for b in raw)

        encoded_names = [(string(e.name), string(e.tag)) for e, _ in entries]
        table_size = 54 + 4 + sum(len(n) + len(t) + 22 for n, t in encoded_names)
        table = bytearray(self.header)
        # This reader/writer currently accepts models without a separate header preview.
        assert int.from_bytes(self.header[34:42], 'big') == 0
        table += integer(len(entries), 4)
        offset = table_size
        for (e, stored), (n, t) in zip(entries, encoded_names):
            table += n + t + integer(offset, 8) + integer(len(stored), 4)
            table += integer(int(e.obfuscated), 1) + integer(e.compression, 1)
            table += bytes(8)
            offset += len(stored)
        assert len(table) == table_size
        data = bytes(table) + b''.join(stored for _, stored in entries)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as handle:
            handle.write(data)
        check = read_archive(path)
        assert [e.name for e in check.entries] == [e.name for e, _ in entries]
        for old, new in zip((e for e, _ in entries), check.entries):
            assert new.decoded == replacements.get(old.name, old.decoded), old.name
        return path


def decompress_stream(blob):
    # ArchiveWriter closes the entry without closing ZipOutputStream, so some
    # originals have a data descriptor but no central directory. ZipFile alone
    # does not read those. Match the installed ZipInputStream path and verify CRC.
    if blob[:4] != b'PK\x03\x04' or len(blob) < 30:
        raise ValueError('Unsupported compressed entry')
    fields = struct.unpack_from('<5H3I2H', blob, 4)
    if fields[2] != 8 or fields[1] & 1:
        raise ValueError('Unsupported ZIP method or encrypted entry')
    offset = 30 + fields[-2] + fields[-1]
    decoder = zlib.decompressobj(-15)
    raw = decoder.decompress(blob[offset:]) + decoder.flush()
    if not decoder.eof:
        raise ValueError('Truncated compressed entry')
    if fields[1] & 8:
        descriptor = decoder.unused_data
        if descriptor[:4] != b'PK\x07\x08' or len(descriptor) < 16:
            raise ValueError('Missing data descriptor')
        crc, stored, size = struct.unpack_from('<III', descriptor, 4)
    else:
        crc, stored, size = fields[5:8]
    actual_stored = len(blob[offset:]) - len(decoder.unused_data)
    if zlib.crc32(raw) != crc or len(raw) != size or actual_stored != stored:
        raise ValueError('Compressed entry integrity mismatch')
    return raw


def read_archive(path):
    data = Path(path).read_bytes()
    if data[:4] != b'CAFF' or len(data) < 58 or data[4:7] != bytes(3):
        raise ValueError('Not a supported CAFF v0 archive')
    key = int.from_bytes(data[14:18], 'big')
    p = 54

    def integer(size):
        nonlocal p
        if p + size > len(data):
            raise ValueError('Truncated table')
        v = int.from_bytes(data[p:p + size], 'big')
        p += size
        mask = xor_mask(key, size)
        return (v ^ mask) & ((1 << (8 * size)) - 1)

    def string():
        nonlocal p
        size = 0
        for _ in range(4):
            b = integer(1)
            size = (size << 7) | (b & 127)
            if b < 128:
                break
        else:
            raise ValueError('Unsupported string length')
        if p + size > len(data):
            raise ValueError('Truncated string')
        v = bytes(b ^ (key & 255) for b in data[p:p + size])
        p += size
        return v.decode('utf-8')

    count = integer(4)
    if count < 1 or count > 100000:
        raise ValueError('Unsupported entry count')
    entries, names = [], set()
    for _ in range(count):
        name, tag = string(), string()
        start, size = integer(8), integer(4)
        obfuscated, compression = bool(integer(1)), integer(1)
        p += 8
        if name in names or compression not in (16, 33, 37) or start + size > len(data):
            raise ValueError('Unsupported entry metadata')
        names.add(name)
        stored = data[start:start + size]
        blob = bytes(b ^ (key & 255) for b in stored) if obfuscated else stored
        decoded = blob if compression == 16 else decompress_stream(blob)
        entries.append(Entry(name, tag, obfuscated, compression, stored, decoded))
    return Archive(data[:54], key, entries)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('model', type=Path)
    parser.add_argument('--roundtrip', type=Path)
    args = parser.parse_args()
    archive = read_archive(args.model)
    if args.roundtrip:
        archive.write_new(args.roundtrip)
    print(json.dumps({'model': str(args.model),
                      'sha256': hashlib.sha256(args.model.read_bytes()).hexdigest(),
                      'entries': [{'name': e.name, 'tag': e.tag, 'bytes': len(e.decoded)} for e in archive.entries],
                      'roundtrip': str(args.roundtrip) if args.roundtrip else None}, ensure_ascii=False))


if __name__ == '__main__':
    main()
