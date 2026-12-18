"""Host input packing and vector normalization shared by training and replay."""

import numpy as np


def byte_tensor(text, length):
    """Encode UTF-8 deterministically with two one-hot nibbles per byte."""
    payload = text.casefold().encode("utf-8")
    if not payload.strip() or len(payload) > length:
        raise ValueError("Use 1 to %d UTF-8 bytes after case folding" % length)
    values = np.frombuffer(payload, dtype=np.uint8)
    positions = np.arange(len(values))
    result = np.zeros((32, 1, length), dtype=np.float32)
    result[values >> 4, 0, positions] = 1
    result[16 + (values & 15), 0, positions] = 1
    return result


def image_tensor(path, side):
    from PIL import Image, ImageOps

    with Image.open(path) as original:
        image = ImageOps.fit(ImageOps.exif_transpose(original).convert("RGB"),
                             (side, side), method=Image.Resampling.BILINEAR)
        return np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0


def unit(rows):
    norm = np.linalg.norm(rows, axis=1, keepdims=True)
    if not np.isfinite(norm).all() or np.any(norm == 0):
        raise ValueError("Embeddings must have finite, nonzero norm")
    return rows / norm



def retrieval_vectors(rows, layout):
    """Normalize each descriptor before applying its share of the cosine score."""
    parts, start = [], 0
    for part in layout:
        width = part["dimensions"]
        parts.append(unit(rows[:, start:start + width]) * np.sqrt(np.float32(part["weight"])))
        start += width
    if start != rows.shape[1]:
        raise ValueError("Embedding layout does not match the output width")
    return np.concatenate(parts, axis=1)
