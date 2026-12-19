"""Read a Cactus .cact archive (format per cactus-compute/cactus export.py).

Layout: TAG 0x05E12A84; 120/196-byte geometry header (<48If); codebook_len
f32 codebooks; a nameless tensor directory ({u8 dtype, u8 ndim, u16 pad,
u32 shape[4], u64 offset, u64 nbytes, u32 group, u32 bits} per tensor);
64-byte-aligned blobs. dtypes: 1=FP16, 2=FP32, 3=CQ (Lloyd-Max codebook +
Hadamard, bits 1-4, 5=ternary), 4=RAW. Ends with the RAW SentencePiece dump.

Modes:
  shapes  - print the tensor table (index, dtype, shape, bytes)
  dump FP index... - extract tensors as .npy (CQ dequantized to FP32)
"""
import struct
import sys
from pathlib import Path

import numpy as np

TAG = 0x05E12A84
_HDR = "<48If"
_REC = "<BBHIIIIQQII"
FP16, FP32, CQ, RAW = 1, 2, 3, 4


def hadamard(n: int) -> np.ndarray:
    H = np.ones((1, 1), dtype=np.float32)
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return H / np.sqrt(n)


def dequant_cq(blob: bytes, out_dim: int, in_dim: int, group: int, bits: int, codebooks: dict) -> np.ndarray:
    """Reconstruct a CQ [out, in] matrix: packed indices + per-group L2 norms."""
    in_pad = ((in_dim + group - 1) // group) * group
    idx_bytes = out_dim * in_pad * bits // 8
    idx = np.frombuffer(blob[:idx_bytes], dtype=np.uint8)
    # LSB-first bitstream: index k occupies bits [k*bits, (k+1)*bits)
    bits_per = np.unpackbits(idx.reshape(-1, 1), axis=1, bitorder="little").reshape(-1)
    vals = np.zeros(out_dim * in_pad, dtype=np.int64)
    for b in range(bits):
        vals += bits_per[b::bits][: out_dim * in_pad].astype(np.int64) << b
    idx = vals.reshape(out_dim, in_pad)
    norms = np.frombuffer(blob[idx_bytes : idx_bytes + out_dim * in_pad // group * 2], dtype=np.float16).astype(np.float32)
    H = hadamard(group)
    cb = codebooks[bits].astype(np.float32)  # [codebook_size] unit-sphere entries
    out = np.zeros((out_dim, in_pad), dtype=np.float32)
    ngroups = in_pad // group
    for g in range(ngroups):
        ids = idx[:, g * group : (g + 1) * group]
        out[:, g * group : (g + 1) * group] = (cb[ids] * norms[:, g : g + 1]) @ H
    return out[:, :in_dim]


def parse(path: str):
    data = Path(path).read_bytes()
    tag, = struct.unpack_from("<I", data, 0)
    assert tag == TAG, f"bad tag {tag:#x}"
    hdr = struct.unpack_from(_HDR, data, 0)
    (tag, num_tensors, codebook_len, kv_window, kv_bits, vocab, out_vocab, d_model,
     num_heads, num_kv_heads, num_layers, qk_hd, v_hd, max_seq, hada_n, mhc_lanes,
     sliding, gm_lo, gm_hi, qkv_taps, engram_slots, engram_sub, engram_tables,
     engram_taps, engram_dil, engram_seeds, engram_orders_n,
     eo0, eo1, eo2, eo3, sites_n, *site_list, rope_theta) = hdr
    geom = dict(num_tensors=num_tensors, codebook_len=codebook_len, kv_bits=kv_bits,
                vocab=vocab, out_vocab=out_vocab, d_model=d_model, heads=num_heads,
                kv_heads=num_kv_heads, layers=num_layers, qk_hd=qk_hd, v_hd=v_hd,
                max_seq=max_seq, engram_slots=engram_slots, sites=site_list[:sites_n])
    off = struct.calcsize(_HDR) + codebook_len * 4
    codebooks = {}
    for bits, size in ((2, 4), (3, 8), (4, 16)):
        cb = np.frombuffer(data, dtype=np.float32, count=size, offset=struct.calcsize(_HDR) + (4 * (4 + 8)))
        codebooks[bits] = cb
    recs = []
    rec_size = struct.calcsize(_REC)
    for i in range(num_tensors):
        r = struct.unpack_from(_REC, data, off + i * rec_size)
        dtype, ndim, _, s0, s1, s2, s3, offset, nbytes, group, bits = r
        recs.append({"i": i, "dtype": dtype, "shape": [s0, s1, s2, s3][:ndim], "offset": offset,
                     "nbytes": nbytes, "group": group, "bits": bits})
    return data, geom, codebooks, recs


def get_tensor(data, rec, codebooks):
    blob = data[rec["offset"] : rec["offset"] + rec["nbytes"]]
    if rec["dtype"] == FP16:
        return np.frombuffer(blob, dtype=np.float16).astype(np.float32).reshape(rec["shape"])
    if rec["dtype"] == FP32:
        return np.frombuffer(blob, dtype=np.float32).reshape(rec["shape"])
    if rec["dtype"] == CQ:
        shape = [s for s in rec["shape"] if s]
        out_dim, in_dim = shape[0], int(np.prod(shape[1:])) if len(shape) > 1 else shape[0]
        return dequant_cq(blob, out_dim, in_dim, rec["group"], rec["bits"], codebooks).reshape(shape)
    return blob  # RAW


def main() -> int:
    path = sys.argv[1]
    data, geom, codebooks, recs = parse(path)
    print("geometry:", geom)
    if sys.argv[2] == "shapes":
        dt = {1: "FP16", 2: "FP32", 3: "CQ", 4: "RAW"}
        for r in recs:
            print(f"{r['i']:4d} {dt.get(r['dtype'], r['dtype']):>4} {str(r['shape']):>24} "
                  f"{r['nbytes']:>10} B g{r['group']} b{r['bits']}")
    elif sys.argv[2] == "dump":
        for idx in map(int, sys.argv[3:]):
            t = get_tensor(data, recs[idx], codebooks)
            np.save(f"D:/models/verify-2026/cact-tensors/t{idx:04d}.npy", t)
            print(idx, t.shape, float(np.abs(t).max()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
