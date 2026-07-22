#!/usr/bin/env python3
"""
Dependency-free pcap statistics (capinfos replacement).

Reports per file: frame count, total bytes (original on-air frame lengths),
capture duration, packets/sec, and Mbps. Supports classic pcap (usec and
nsec variants, both endiannesses) and pcapng (Enhanced/Simple Packet
Blocks). Optional --mac filter matches 802.11 addr1/addr2/addr3 beneath a
radiotap header (equivalent to Wireshark's `wlan.addr`).

Usage:
    python pcap_stats.py PCAPs/*.pcap
    python pcap_stats.py --mac 48:e1:e9:1a:22:6c merged.pcap
"""
import argparse
import struct
import sys
from pathlib import Path

PCAP_MAGICS = {
    b"\xa1\xb2\xc3\xd4": (">", 1e-6),  # big-endian, microseconds
    b"\xd4\xc3\xb2\xa1": ("<", 1e-6),  # little-endian, microseconds
    b"\xa1\xb2\x3c\x4d": (">", 1e-9),  # big-endian, nanoseconds
    b"\x4d\x3c\xb2\xa1": ("<", 1e-9),  # little-endian, nanoseconds
}
PCAPNG_MAGIC = b"\x0a\x0d\x0d\x0a"


def parse_mac(s):
    return bytes(int(b, 16) for b in s.split(":"))


def frame_matches_mac(data, mac, role="any"):
    """Match 802.11 addresses beneath an optional radiotap header.

    role: 'any' matches addr1/addr2/addr3 (like wlan.addr);
          'src' matches addr2 only (transmitter, like wlan.ta/wlan.sa);
          'dst' matches addr1 only (receiver).
    """
    off = 0
    if len(data) >= 4 and data[0] == 0 and data[1] == 0:
        rt_len = struct.unpack_from("<H", data, 2)[0]
        if 8 <= rt_len <= len(data):
            off = rt_len
    if len(data) < off + 10:
        return False
    addr1 = data[off + 4: off + 10] if len(data) >= off + 10 else None
    addr2 = data[off + 10: off + 16] if len(data) >= off + 16 else None
    addr3 = data[off + 16: off + 22] if len(data) >= off + 22 else None
    if role == "src":
        return addr2 == mac
    if role == "dst":
        return addr1 == mac
    return mac in (addr1, addr2, addr3)


def stats_pcap(f, endian, tick, mac, role):
    hdr = f.read(20)  # rest of global header (already read magic)
    if len(hdr) < 20:
        raise ValueError("truncated pcap global header")
    linktype = struct.unpack(endian + "I", hdr[16:20])[0]
    n = b = 0
    t0 = t1 = None
    rec = struct.Struct(endian + "IIII")
    while True:
        rh = f.read(16)
        if len(rh) < 16:
            break
        ts_s, ts_f, incl, orig = rec.unpack(rh)
        data = f.read(incl)
        if len(data) < incl:
            break
        if mac is not None and not frame_matches_mac(data, mac, role):
            continue
        t = ts_s + ts_f * tick
        t0 = t if t0 is None else min(t0, t)
        t1 = t if t1 is None else max(t1, t)
        n += 1
        b += orig
    return n, b, t0, t1, linktype


def stats_pcapng(f, mac, role):
    f.seek(0)
    n = b = 0
    t0 = t1 = None
    linktype = None
    resolutions = {}  # interface id -> seconds per tick
    endian = "<"
    while True:
        head = f.read(8)
        if len(head) < 8:
            break
        btype = head[0:4]
        if btype == PCAPNG_MAGIC:  # Section Header Block: detect endianness
            body_probe = f.read(4)
            endian = "<" if body_probe == b"\x4d\x3c\x2b\x1a" else ">"
            blen = struct.unpack(endian + "I", head[4:8])[0]
            f.seek(blen - 12, 1)
            continue
        blen = struct.unpack(endian + "I", head[4:8])[0]
        body = f.read(blen - 12)
        f.seek(4, 1)  # trailing block length
        bt = struct.unpack(endian + "I", btype)[0]
        if bt == 1:  # Interface Description Block
            linktype = struct.unpack(endian + "H", body[0:2])[0]
            res = 1e-6
            opt = body[8:]
            while len(opt) >= 4:
                code, olen = struct.unpack(endian + "HH", opt[:4])
                val = opt[4:4 + olen]
                if code == 9 and olen >= 1:  # if_tsresol
                    v = val[0]
                    res = 2.0 ** -(v & 0x7F) if v & 0x80 else 10.0 ** -v
                pad = (4 - olen % 4) % 4
                opt = opt[4 + olen + pad:]
                if code == 0:
                    break
            resolutions[len(resolutions)] = res
        elif bt == 6:  # Enhanced Packet Block
            iface, ts_hi, ts_lo, cap, orig = struct.unpack(
                endian + "IIIII", body[:20])
            data = body[20:20 + cap]
            if mac is not None and not frame_matches_mac(data, mac, role):
                continue
            res = resolutions.get(iface, 1e-6)
            t = ((ts_hi << 32) | ts_lo) * res
            t0 = t if t0 is None else min(t0, t)
            t1 = t if t1 is None else max(t1, t)
            n += 1
            b += orig
        elif bt == 3:  # Simple Packet Block (no timestamp)
            orig = struct.unpack(endian + "I", body[:4])[0]
            n += 1
            b += orig
    return n, b, t0, t1, linktype


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--role", default="any", choices=["any","src","dst"],
                    help="address role for --mac (any=wlan.addr, src=transmitter)")
    ap.add_argument("--mac", default=None,
                    help="optional 802.11 MAC filter, e.g. 48:e1:e9:1a:22:6c")
    args = ap.parse_args()
    mac = parse_mac(args.mac) if args.mac else None

    print(f"{'file':<28}{'frames':>10}{'bytes':>14}{'duration_s':>12}"
          f"{'pkts/s':>10}{'Mbps':>9}  linktype")
    for path in args.files:
        p = Path(path)
        try:
            with open(p, "rb") as f:
                magic = f.read(4)
                if magic in PCAP_MAGICS:
                    endian, tick = PCAP_MAGICS[magic]
                    n, b, t0, t1, lt = stats_pcap(f, endian, tick, mac, args.role)
                elif magic == PCAPNG_MAGIC:
                    n, b, t0, t1, lt = stats_pcapng(f, mac, args.role)
                else:
                    print(f"{p.name:<28}  unrecognized magic {magic.hex()}")
                    continue
        except Exception as e:
            print(f"{p.name:<28}  ERROR: {e}")
            continue
        dur = (t1 - t0) if (t0 is not None and t1 is not None and n > 1) else 0
        pps = n / dur if dur > 0 else float("nan")
        mbps = b * 8 / dur / 1e6 if dur > 0 else float("nan")
        print(f"{p.name:<28}{n:>10}{b:>14}{dur:>12.1f}"
              f"{pps:>10.2f}{mbps:>9.3f}  {lt}")


if __name__ == "__main__":
    main()
