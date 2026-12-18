"""Connect the released MagicEightBall CPU or physical NCS1 head to RailShot."""

import hashlib
from pathlib import Path
import subprocess
import sys

from .runtime import encode


MODEL_DIR = Path(__file__).resolve().parents[2] / "labs" / "shave_models" / "boolean"
DEFAULT_ARTIFACT = MODEL_DIR / "bundles" / "magiceightball-radix" / "model.onnx"
NCS1_ARTIFACT = MODEL_DIR / "bundles" / "magiceightball-ncs1-compact.m8b"


class MagicEightBall:
    def __init__(self, artifact, backend="cpu", toolchain=None, bank=None):
        # The released runner uses sibling imports when launched as a script.
        sys.path.insert(0, str(MODEL_DIR))
        try:
            from compact_tokenizer import TOKENIZER_HASH
            from stream import DecisionStream

            artifact = Path(artifact)
            device = {}
            if backend == "cpu":
                from portable_runtime import PortableRuntime
                self.engine = PortableRuntime(artifact).policy_view(bank)
            elif backend == "ncs1":
                suffix = artifact.suffix.casefold()
                if suffix not in (".m8b", ".blob"):
                    raise ValueError("Use a MagicEightBall .m8b archive or a .blob with its bundle manifest")
                from benchmark_batch_heads import windows_usb_identity
                from runtime import Runtime
                try:
                    device = windows_usb_identity("ncs1")
                except subprocess.SubprocessError as exc:
                    raise RuntimeError("Unable to check NCS1 USB identity") from exc
                if suffix == ".m8b":
                    self.engine = Runtime(artifact, toolchain=toolchain, bank=bank, release_stick="ncs1")
                else:
                    blob = artifact.resolve()
                    self.engine = Runtime(blob.parent, toolchain=toolchain, blob=blob, bank=bank)
            else:
                raise ValueError("Unsupported RailShot backend: " + backend)
            self.stream_class = DecisionStream
            self.identity = encode({
                "adapter": "magiceightball/1",
                "artifact_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
                "manifest": self.engine.info,
                "tokenizer_sha256": TOKENIZER_HASH,
                **device,
                **({"bank": bank} if bank is not None else {}),
            })
        finally:
            sys.path.remove(str(MODEL_DIR))

    def open_stream(self):
        return self.stream_class(self.engine)
