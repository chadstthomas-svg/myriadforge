"""Mirage describe on the host CPU via the Cactus engine, bypassing the
main-branch agent's strict 14-symbol bind (the 4.1.1 engine lacks
cactus_render, which the agent requires; cactus_describe exists).

The golden reference for the NCS2 vision-tower port, and a working
structured-scene-describe use case today: scene, objects (bbox/score/mask),
regions, text, relations, events, reasoning — JSON out.

Usage:
  python tools/mirage_describe.py <image.png> [options-json]

Requires the cactus runtime DLL staged at
D:/models/verify-2026/cactus-pkg/cactus/libcactus.dll (4.1.1 wheel, tested)
and the mirage.cact snapshot in the HF cache. The engine binds only the
symbols that exist; cactus_render is absent from 4.1.1 by design.
"""
import ctypes
import json
import os
import sys

DLL = os.environ.get("CACTUS_LIB_PATH",
                     "D:/models/verify-2026/cactus-pkg/cactus/libcactus.dll")
CACT = os.environ.get(
    "MIRAGE_CACT",
    "D:/hf-cache/hub/models--Cactus-Compute--mirage/snapshots/"
    "76c1e9e53381aca8fc3843c636216c96ff220122/mirage.cact")


def main() -> int:
    from PIL import Image
    import numpy as np

    lib = ctypes.CDLL(os.path.abspath(DLL))
    lib.cactus_load.argtypes = [ctypes.c_char_p, ctypes.c_uint64]
    lib.cactus_load.restype = ctypes.c_int
    lib.cactus_models.restype = ctypes.c_int
    lib.cactus_last_error.restype = ctypes.c_char_p
    lib.cactus_describe.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
                                    ctypes.c_char_p, ctypes.c_char_p,
                                    ctypes.c_char_p, ctypes.c_char_p,
                                    ctypes.c_uint64]
    lib.cactus_describe.restype = ctypes.c_int

    data = open(CACT, "rb").read()
    if lib.cactus_load(data, len(data)) < 0:
        raise SystemExit("load failed: " + lib.cactus_last_error().decode())
    if not lib.cactus_models() & 4:
        raise SystemExit("archive is not a Mirage vision model")

    image = Image.open(sys.argv[1]).convert("RGB")
    rgb = image.tobytes()
    width, height = image.size
    options = json.dumps(json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}).encode()
    language = b"en"
    keywords = ctypes.c_char_p(None)
    buffer = ctypes.create_string_buffer(16 * 1024 * 1024)
    code = lib.cactus_describe(rgb, width, height, options, language, keywords,
                               buffer, len(buffer))
    if code < 0:
        raise SystemExit("describe failed: " + lib.cactus_last_error().decode())
    print(json.dumps(json.loads(buffer.value.decode("utf-8")), indent=1,
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
