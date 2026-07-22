import struct, sys

def run(path, mac):
    mac = bytes(int(b, 16) for b in mac.split(":"))
    with open(path, "rb") as f:
        gh = f.read(24)
        n = b = 0
        t0 = t1 = None
        while True:
            rh = f.read(16)
            if len(rh) < 16:
                break
            ts_s, ts_us, incl, orig = struct.unpack("<IIII", rh)
            data = f.read(incl)
            if len(data) < incl:
                break
            # radiotap skip if present
            off = 0
            if len(data) >= 4 and data[0] == 0 and data[1] == 0:
                rl = struct.unpack_from("<H", data, 2)[0]
                if 8 <= rl <= len(data):
                    off = rl
            addr2 = data[off+10:off+16] if len(data) >= off+16 else None
            if addr2 != mac:
                continue
            t = ts_s + ts_us * 1e-6
            t0 = t if t0 is None else min(t0, t)
            t1 = t if t1 is None else max(t1, t)
            n += 1
            b += orig
    dur = (t1 - t0) if n > 1 else 0
    mbps = b*8/dur/1e6 if dur else 0
    print(f"{path}: frames={n} bytes={b} duration={dur:.1f}s "
          f"pps={n/dur:.2f} Mbps={mbps:.3f}")

run(sys.argv[1], sys.argv[2])
