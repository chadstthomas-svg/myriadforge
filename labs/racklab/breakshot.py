"""Streaming BreakShot v7 backed by the verified bounded-history graphs."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter_ns
import wave

import numpy as np

from local_graphs import Graphs

BLOCK = 8192
FRAME = 512
RATE = 16_000
MIN_SPEECH = 4_000
MIN_SILENCE = 1_600
PAD = 480


class SpeechEvents:
    def __init__(self, onset=0.85):
        if not 0.15 < onset <= 1.0:
            raise ValueError("Onset must be greater than 0.15 and at most 1")
        self.onset = onset
        self.offset = onset - 0.15
        self.start = self.quiet = None
        self.confirmed = False

    def close(self, stop, available):
        events = []
        if self.start is not None and stop - self.start > MIN_SPEECH:
            start = max(0, self.start - PAD)
            if not self.confirmed:
                events.append({"type": "wake", "start": start, "available_samples": available})
            events.append({"type": "interval", "start": start, "end": min(available, stop + PAD)})
        self.start = self.quiet = None
        self.confirmed = False
        return events

    def push(self, probability, position, available):
        if probability >= self.onset:
            if self.start is None:
                self.start = position
            self.quiet = None
        if self.start is None:
            return []
        if probability < self.offset:
            if self.quiet is None:
                self.quiet = position
            if position - self.quiet >= MIN_SILENCE:
                return self.close(self.quiet, available)
        elif self.quiet is None and not self.confirmed and position - self.start > MIN_SPEECH:
            self.confirmed = True
            return [{"type": "wake", "start": max(0, self.start - PAD), "available_samples": available}]
        return []


class Stream:
    def __init__(self, posterior, onset=0.85, block=BLOCK, history_samples=BLOCK):
        if block not in (BLOCK // 2, BLOCK):
            raise ValueError("Use 256 ms or 512 ms blocks")
        if history_samples < block or history_samples % FRAME:
            raise ValueError("History must span at least one block and whole analysis frames")
        self.block = block
        self.history_samples = history_samples
        self.posterior = posterior
        self.onset = onset
        self.reset()

    def reset(self):
        self.pending = self.previous = np.empty(0, dtype=np.float32)
        self.prior_context = np.zeros(64, dtype=np.float32)
        self.events = SpeechEvents(self.onset)
        self.samples = 0
        self.closed = False

    def _step(self, pcm):
        p = np.asarray(self.posterior(pcm, self.previous, self.prior_context), dtype=np.float32)
        count = (len(pcm) + FRAME - 1) // FRAME
        if p.shape != (count,) or not np.isfinite(p).all() or (p < 0).any() or (p > 1.001).any():
            raise RuntimeError("Invalid streaming posterior")
        available = self.samples + len(pcm)
        found = []
        for index, point in enumerate(p):
            found.extend(self.events.push(point, self.samples + index * FRAME, available))
        history = np.concatenate((self.previous, pcm))
        limit = self.history_samples
        if len(history) > limit:
            self.prior_context = history[-limit - 64:-limit].copy()
        self.previous = history[-limit:].copy()
        self.samples = available
        return found

    def push(self, samples):
        if self.closed:
            raise RuntimeError("Reset the stream before pushing more audio")
        pcm = np.asarray(samples)
        if pcm.ndim != 1 or pcm.dtype.kind != "i" or pcm.dtype.itemsize != 2:
            raise ValueError("Expected mono signed PCM16 samples")
        joined = np.concatenate((self.pending, pcm.astype(np.float32) / 32768))
        ready = len(joined) // self.block * self.block
        found = []
        try:
            for start in range(0, ready, self.block):
                found.extend(self._step(joined[start:start + self.block]))
        except Exception:
            self.closed = True
            raise
        self.pending = joined[ready:].copy()
        return found

    def flush(self):
        if self.closed:
            return []
        self.closed = True
        found = self._step(self.pending) if len(self.pending) else []
        self.pending = np.empty(0, dtype=np.float32)
        return found + self.events.close(self.samples, self.samples)


def open_stream(root, backend, *, frames=16, variants=None):
    native = root / "native-silero"
    models = root / "voxconverse-test-v1/stream16"
    sys.path[:0] = [str(native), str(models.parent)]
    from frontend import frame, magnitudes
    from replay_vox import ncs1_paths, windows_usb_identity

    def prepare():
        identity = windows_usb_identity("ncs1")
        ncs1_paths.setup()
        return identity

    graphs = Graphs(backend, prepare)
    model = {}
    if frames not in (8, 16) or (frames == 8 and variants is None):
        raise ValueError("The 256 ms schedule requires reshaped v7 artifacts")
    for count in ((16, 32) if frames == 16 else (8, 16, 24)):
        name = "clean{}".format(count)
        directory = models if count in (16, 32) else variants
        model[count] = graphs.load(directory / (name + ".onnx"), directory / (name + "-ir") / name)

    def posterior(pcm, previous, context):
        packet, count = frame(np.concatenate((previous, pcm)))
        overlap = len(previous) // FRAME
        packet[0, :64] = context
        size = frames + overlap
        return model[size]({"features": magnitudes(packet[:size])}).reshape(-1)[overlap:count]

    return Stream(posterior, block=frames * FRAME), graphs.identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="BreakShot research artifact directory")
    parser.add_argument("wav", type=Path)
    parser.add_argument("--backend", required=True, choices=("cpu", "ncs1"))
    parser.add_argument("--frames", type=int, choices=(8, 16), default=16)
    parser.add_argument("--variants", type=Path)
    parser.add_argument("--cached-artifact", type=Path, help="Optional bounded-feature-cache experiment")
    args = parser.parse_args()
    if args.cached_artifact:
        if args.variants is not None:
            parser.error("Choose either cached-artifact or v7 variants")
        from breakshot_cached import open_cached
        stream, identity = open_cached(args.root / "silero-mini/acoustic-state", args.cached_artifact, args.backend)
    else:
        stream, identity = open_stream(args.root, args.backend, frames=args.frames, variants=args.variants)
    found, timed = [], []
    with wave.open(str(args.wav), "rb") as source:
        if (source.getnchannels(), source.getsampwidth(), source.getframerate()) != (1, 2, RATE):
            raise ValueError("Expected mono PCM16 at 16 kHz")
        for pcm in iter(lambda: source.readframes(stream.block), b""):
            start = perf_counter_ns()
            found.extend(stream.push(np.frombuffer(pcm, dtype="<i2")))
            timed.append((perf_counter_ns() - start) / 1e6)
    found.extend(stream.flush())
    print(json.dumps({**identity, "samples": stream.samples, "events": found,
                      "block_call_p95_ms": float(np.percentile(timed, 95)) if timed else None}, indent=2))


if __name__ == "__main__":
    main()

