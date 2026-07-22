"""
pcap_parser.py
--------------
Pure-Python pcap/pcapng parser for 802.11 (linktype 105) captures.
No external dependencies — uses only struct from the standard library.

Replaces scapy for this project since we only need:
  - Timestamps
  - Packet lengths
  - Dot11 addr1 (receiver) and addr2 (transmitter) MAC addresses

Supports:
  - Classic pcap (magic 0xa1b2c3d4, both endiannesses)
  - pcapng (magic 0x0a0d0d0a with SHB/IDB/EPB blocks)

Usage:
    from pcap_parser import iter_packets

    for pkt in iter_packets("Bulb.pcap"):
        print(pkt.timestamp, pkt.length, pkt.addr2, pkt.addr1)
"""

import struct
from dataclasses import dataclass
from typing import Iterator, Optional


@dataclass
class Packet:
    """A parsed packet with the fields we need."""
    timestamp: float       # Epoch seconds (float)
    length: int            # Original packet length (bytes)
    captured_length: int   # Captured length (may be less)
    addr1: Optional[str]   # Dot11 receiver MAC (lowercase), or None
    addr2: Optional[str]   # Dot11 transmitter MAC (lowercase), or None


def _mac_bytes_to_str(data: bytes) -> str:
    """Convert 6 raw bytes to colon-separated lowercase MAC string."""
    return ":".join(f"{b:02x}" for b in data)


def _parse_dot11_macs(pkt_data: bytes):
    """
    Extract addr1 and addr2 from a raw Dot11 frame (linktype 105).

    Dot11 header layout:
      Bytes 0-1:   Frame Control
      Bytes 2-3:   Duration/ID
      Bytes 4-9:   Address 1 (Receiver)
      Bytes 10-15: Address 2 (Transmitter)
      Bytes 16-21: Address 3 (BSSID or other)
      Bytes 22-23: Sequence Control
    """
    if len(pkt_data) < 24:
        return None, None
    addr1 = _mac_bytes_to_str(pkt_data[4:10])
    addr2 = _mac_bytes_to_str(pkt_data[10:16])
    return addr1, addr2


# ─────────────────────── Classic pcap format ─────────────────────────

def _iter_pcap(f, magic_bytes: bytes) -> Iterator[Packet]:
    """Parse classic pcap format."""
    # Determine endianness from magic number
    magic = struct.unpack("<I", magic_bytes)[0]
    if magic == 0xa1b2c3d4:
        endian = "<"
        ts_divisor = 1e6  # microsecond timestamps
    elif magic == 0xd4c3b2a1:
        endian = ">"
        ts_divisor = 1e6
    elif magic == 0xa1b23c4d:
        endian = "<"
        ts_divisor = 1e9  # nanosecond timestamps
    elif magic == 0x4d3cb2a1:
        endian = ">"
        ts_divisor = 1e9
    else:
        raise ValueError(f"Unknown pcap magic: {hex(magic)}")

    # Read rest of global header (20 bytes after magic)
    ghdr = f.read(20)
    if len(ghdr) < 20:
        return
    ver_maj, ver_min, tz, sigfigs, snaplen, linktype = struct.unpack(
        f"{endian}HHiIII", ghdr)

    if linktype != 105:
        raise ValueError(f"Expected linktype 105 (802.11), got {linktype}")

    # Read packets
    phdr_fmt = f"{endian}IIII"
    phdr_size = 16

    while True:
        phdr = f.read(phdr_size)
        if len(phdr) < phdr_size:
            break

        ts_sec, ts_frac, incl_len, orig_len = struct.unpack(phdr_fmt, phdr)
        timestamp = ts_sec + ts_frac / ts_divisor

        pkt_data = f.read(incl_len)
        if len(pkt_data) < incl_len:
            break

        addr1, addr2 = _parse_dot11_macs(pkt_data)

        yield Packet(
            timestamp=timestamp,
            length=orig_len,
            captured_length=incl_len,
            addr1=addr1,
            addr2=addr2,
        )


# ─────────────────────── pcapng format ───────────────────────────────

def _iter_pcapng(f) -> Iterator[Packet]:
    """Parse pcapng format (handles SHB, IDB, EPB blocks)."""
    ts_resol = 1e-6  # default: microsecond resolution
    linktype = None

    while True:
        blk_hdr = f.read(8)
        if len(blk_hdr) < 8:
            break

        blk_type = struct.unpack("<I", blk_hdr[:4])[0]
        blk_len = struct.unpack("<I", blk_hdr[4:8])[0]

        # Body = total block length - type(4) - length(4) - trailing_length(4)
        body_len = blk_len - 12
        if body_len < 0:
            break

        body = f.read(body_len)
        trailing = f.read(4)  # trailing block total length

        if len(body) < body_len:
            break

        if blk_type == 0x0A0D0D0A:
            # Section Header Block — verify byte order magic
            if len(body) >= 4:
                bom = struct.unpack("<I", body[:4])[0]
                if bom != 0x1A2B3C4D:
                    raise ValueError(f"Unexpected SHB byte-order magic: {hex(bom)}")

        elif blk_type == 0x00000001:
            # Interface Description Block
            if len(body) >= 8:
                lt = struct.unpack("<H", body[:2])[0]
                linktype = lt
                if lt != 105:
                    raise ValueError(f"Expected linktype 105, got {lt}")

                # Parse options for timestamp resolution
                opt_off = 8  # skip linktype(2) + reserved(2) + snaplen(4)
                while opt_off + 4 <= len(body):
                    opt_code = struct.unpack("<H", body[opt_off:opt_off+2])[0]
                    opt_len = struct.unpack("<H", body[opt_off+2:opt_off+4])[0]
                    if opt_code == 0:  # end of options
                        break
                    if opt_code == 9 and opt_off + 4 < len(body):  # if_tsresol
                        resol_byte = body[opt_off + 4]
                        if resol_byte & 0x80:
                            ts_resol = 1.0 / (2 ** (resol_byte & 0x7F))
                        else:
                            ts_resol = 1.0 / (10 ** (resol_byte & 0x7F))
                    opt_off += 4 + opt_len
                    # Pad to 4-byte boundary
                    if opt_off % 4:
                        opt_off += 4 - (opt_off % 4)

        elif blk_type == 0x00000006:
            # Enhanced Packet Block
            if len(body) < 20:
                continue

            # iface_id = struct.unpack("<I", body[0:4])[0]
            ts_hi = struct.unpack("<I", body[4:8])[0]
            ts_lo = struct.unpack("<I", body[8:12])[0]
            cap_len = struct.unpack("<I", body[12:16])[0]
            orig_len = struct.unpack("<I", body[16:20])[0]

            ts_raw = (ts_hi << 32) | ts_lo
            timestamp = ts_raw * ts_resol

            pkt_data = body[20:20 + cap_len] if len(body) >= 20 + cap_len else body[20:]

            addr1, addr2 = _parse_dot11_macs(pkt_data)

            yield Packet(
                timestamp=timestamp,
                length=orig_len,
                captured_length=cap_len,
                addr1=addr1,
                addr2=addr2,
            )

        # Skip other block types (NRB, ISB, etc.)


# ─────────────────────── Public API ──────────────────────────────────

def iter_packets(pcap_path: str) -> Iterator[Packet]:
    """
    Iterate over packets in a pcap or pcapng file.

    Yields Packet objects with timestamp, length, addr1, addr2.
    Auto-detects format from magic bytes.

    Args:
        pcap_path: Path to .pcap or .pcapng file

    Yields:
        Packet objects
    """
    with open(pcap_path, "rb") as f:
        magic = f.read(4)
        if len(magic) < 4:
            return

        magic_val = struct.unpack("<I", magic)[0]

        if magic_val == 0x0A0D0D0A:
            # pcapng — the magic is part of the SHB block header
            # We need to continue reading the SHB
            # Re-read: the SHB block type is 0x0A0D0D0A, followed by block length
            blk_len_bytes = f.read(4)
            if len(blk_len_bytes) < 4:
                return
            blk_len = struct.unpack("<I", blk_len_bytes)[0]

            # Read SHB body
            body_len = blk_len - 12
            body = f.read(body_len)
            trailing = f.read(4)

            # Verify BOM
            if len(body) >= 4:
                bom = struct.unpack("<I", body[:4])[0]
                if bom != 0x1A2B3C4D:
                    raise ValueError(f"Bad pcapng BOM: {hex(bom)}")

            # Now continue reading remaining blocks
            yield from _iter_pcapng(f)

        elif magic_val in (0xa1b2c3d4, 0xd4c3b2a1, 0xa1b23c4d, 0x4d3cb2a1):
            # Classic pcap
            f.seek(0)
            yield from _iter_pcap(f, f.read(4))

        else:
            raise ValueError(
                f"Unrecognized file format (magic: {hex(magic_val)}). "
                f"Expected pcap or pcapng.")


def load_device_traffic(pcap_path: str, device_mac: str, ap_macs: set):
    """
    Load all packets involving a specific device from a pcap file.

    Includes packets where:
      - addr2 == device_mac  (device transmitting), OR
      - addr2 in ap_macs AND addr1 == device_mac  (AP sending to device)

    Args:
        pcap_path:  Path to pcap/pcapng file
        device_mac: Device MAC address (any case)
        ap_macs:    Set of AP MAC addresses (any case)

    Returns:
        (timestamps, lengths) — sorted numpy-compatible lists
    """
    device_mac = device_mac.lower()
    ap_macs_lower = {m.lower() for m in ap_macs}

    timestamps = []
    lengths = []

    for pkt in iter_packets(pcap_path):
        a2 = pkt.addr2
        a1 = pkt.addr1
        if a2 is None:
            continue

        if a2 == device_mac or (a2 in ap_macs_lower and a1 == device_mac):
            timestamps.append(pkt.timestamp)
            lengths.append(pkt.length)

    # Sort by timestamp
    if timestamps:
        pairs = sorted(zip(timestamps, lengths), key=lambda x: x[0])
        timestamps, lengths = zip(*pairs)

    return list(timestamps), list(lengths)
