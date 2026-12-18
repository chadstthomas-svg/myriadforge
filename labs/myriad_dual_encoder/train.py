"""Train and export a static image/text retrieval pair for the two Myriad VPUs."""

from argparse import ArgumentParser
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from inputs import byte_tensor, retrieval_vectors


@dataclass(frozen=True)
class Design:
    side: int
    text_bytes: int
    dims: int
    vision: tuple[int, ...]
    repeats: tuple[int, ...]
    text: tuple[int, ...]


DESIGNS = {
    "portable": Design(96, 64, 64, (24, 32, 48, 64, 96), (0, 0, 1, 1, 1), (32, 48, 64, 96)),
    "myriad-x": Design(192, 128, 128, (32, 64, 96, 160, 256, 384), (0, 1, 1, 2, 2, 2),
                       (64, 96, 128, 192, 256)),
}


def conv(incoming, outgoing, kernel, stride=1, activation=True):
    layers = [
        nn.Conv2d(incoming, outgoing, kernel, stride=stride,
                  padding=tuple(size // 2 for size in kernel), bias=False),
        nn.BatchNorm2d(outgoing),
    ]
    if activation:
        layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.path = nn.Sequential(conv(width, width, (3, 3)),
                                  conv(width, width, (3, 3), activation=False))

    def forward(self, x):
        return F.relu(x + self.path(x))


def towers(cfg):
    image = []
    width = 3
    side = cfg.side
    for output, repeats in zip(cfg.vision, cfg.repeats, strict=True):
        image.append(conv(width, output, (3, 3), 2))
        image.extend(Residual(output) for _ in range(repeats))
        width = output
        side = (side + 1) // 2
    image.extend([nn.AvgPool2d((side, side)), nn.Conv2d(width, cfg.dims, 1), nn.Flatten(1)])

    text = []
    width = 32
    for output in cfg.text:
        text.append(conv(width, output, (1, 5)))
        width = output
    text.extend([nn.AvgPool2d((1, cfg.text_bytes)), nn.Conv2d(width, cfg.dims, 1), nn.Flatten(1)])
    return nn.ModuleDict({"image": nn.Sequential(*image), "text": nn.Sequential(*text)})

COLORS = {"red": (0.88, 0.16, 0.18), "green": (0.12, 0.71, 0.20), "blue": (0.16, 0.30, 0.88)}
SHAPES = ("circle", "square", "triangle", "cross")
LABELS = [(color, shape) for color in COLORS for shape in SHAPES]
TRAIN_CAPTIONS = (
    "a {color} {shape}", "{color} {shape}", "show a {color} {shape}",
    "locate the {color} {shape}", "look for the {color} {shape}", "pick the {color} {shape}",
)
EVAL_CAPTIONS = "find the {color} {shape}"


def example_image(side, color, shape, rng, coordinates):
    y, x = coordinates
    x = (x - rng.uniform(-0.25, 0.25)) / rng.uniform(0.28, 0.43)
    y = (y - rng.uniform(-0.25, 0.25)) / rng.uniform(0.28, 0.43)
    if shape == "circle":
        mask = x*x + y*y < 1
    elif shape == "square":
        mask = np.maximum(np.abs(x), np.abs(y)) < 0.88
    elif shape == "triangle":
        mask = (y < 0.9) & (y > -1) & (np.abs(x) < (y + 1) * 0.62)
    else:
        mask = ((np.abs(x) < 0.32) & (np.abs(y) < 1)) | ((np.abs(y) < 0.32) & (np.abs(x) < 1))
    image = rng.uniform(0.1, 0.48) + rng.normal(0, 0.045, (3, side, side)).astype(np.float32)
    image[:, mask] = np.array(COLORS[color], dtype=np.float32)[:, None] * rng.uniform(0.76, 1.10)
    return np.clip(image, 0, 1).astype(np.float32)


def fixture(cfg, per_label, seed, paired=False):
    rng = np.random.default_rng(seed)
    render_side = DESIGNS["myriad-x"].side if paired else cfg.side
    axis = np.linspace(-1, 1, render_side, dtype=np.float32)
    coords = np.meshgrid(axis, axis, indexing="ij")
    reduction = render_side // cfg.side
    images, ids = [], []
    for index, (color, shape) in enumerate(LABELS):
        for _ in range(per_label):
            image = example_image(render_side, color, shape, rng, coords)
            if reduction > 1:
                image = image.reshape(3, cfg.side, reduction, cfg.side, reduction).mean((2, 4))
            images.append(image)
            ids.append(index)
    return np.stack(images), np.array(ids, dtype=np.int64)


def captions(cfg, templates):
    return np.stack([
        np.stack([byte_tensor(template.format(color=color, shape=shape), cfg.text_bytes)
                  for template in templates])
        for color, shape in LABELS
    ])


def contrastive(image, text, labels):
    logits = F.normalize(image, dim=1) @ F.normalize(text, dim=1).T * 12
    positives = labels[:, None] == labels[None, :]
    targets = positives / positives.sum(1, keepdim=True)
    return (F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets)) / 2



def restore(model, checkpoint):
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return model.eval()


@torch.inference_mode()
def teacher_targets(teacher, images, texts, batch):
    portable = DESIGNS["portable"]
    scale = images.shape[-1] // portable.side
    image = torch.cat([teacher["image"](F.avg_pool2d(part, scale)) for part in images.split(batch)])
    text = teacher["text"](texts[..., :portable.text_bytes].flatten(0, 1))
    return image, text.reshape(*texts.shape[:2], portable.dims)


def imitation(image, text, teacher_image, teacher_text):
    dims = teacher_image.shape[1]
    return (1 - F.cosine_similarity(image[:, :dims], teacher_image).mean()
            + 1 - F.cosine_similarity(text[:, :dims], teacher_text).mean())


def train(args):
    cfg = DESIGNS[args.variant]
    torch.manual_seed(192)
    rng = np.random.default_rng(192)
    model = towers(cfg)
    image_array, labels = fixture(cfg, args.examples, 211)
    images = torch.from_numpy(image_array)
    texts = torch.from_numpy(captions(cfg, TRAIN_CAPTIONS))
    # These training heads separate same-color shapes even when a contrastive
    # batch contains few hard negatives. Neither head is exported.
    auxiliaries = nn.ModuleDict({name: nn.Linear(cfg.dims, len(LABELS)) for name in model})
    lr = 0.002 if args.variant == "portable" else 0.0008
    optimizer = torch.optim.AdamW([*model.parameters(), *auxiliaries.parameters()], lr=lr)
    teacher_model = restore(towers(DESIGNS["portable"]), args.teacher) if args.teacher else None
    teacher = teacher_targets(teacher_model, images, texts, args.batch) if teacher_model else None
    for epoch in range(args.epochs):
        model.train()
        losses = []
        for indices in rng.permutation(len(images)).reshape(-1, args.batch):
            class_ids = labels[indices]
            variant_ids = rng.integers(len(TRAIN_CAPTIONS), size=len(indices))
            target = torch.from_numpy(class_ids)
            image = model["image"](images[indices])
            text = model["text"](texts[class_ids, variant_ids])
            supervised = F.cross_entropy(auxiliaries["image"](image), target)
            supervised += F.cross_entropy(auxiliaries["text"](text), target)
            loss = contrastive(image, text, target) + 0.5 * supervised
            if teacher is not None:
                loss = loss + 2 * imitation(image, text, teacher[0][indices],
                                             teacher[1][class_ids, variant_ids])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        print(f"{args.variant} epoch {epoch + 1}/{args.epochs} loss={np.mean(losses):.4f}", flush=True)

    return model.eval()


class RefinedTower(nn.Module):
    def __init__(self, portable, detail, prepare):
        super().__init__()
        self.portable = portable
        self.detail = detail
        self.prepare = prepare

    def forward(self, x):
        return torch.cat((self.portable(self.prepare(x)), self.detail(x)), dim=1)


def deployment(model, variant, teacher_checkpoint):
    cfg = DESIGNS[variant]
    if variant == "portable":
        return model, [{"dimensions": cfg.dims, "weight": 1.0}]
    portable = DESIGNS["portable"]
    reference = restore(towers(portable), teacher_checkpoint)
    return nn.ModuleDict({
        "image": RefinedTower(reference["image"], model["image"], nn.AvgPool2d(2)),
        "text": RefinedTower(reference["text"], model["text"], lambda x: x[..., :portable.text_bytes]),
    }).eval(), [
        {"dimensions": portable.dims, "weight": 0.9},
        {"dimensions": cfg.dims, "weight": 0.1},
    ]


def export(model, cfg, out, variant, layout):
    out.mkdir(parents=True, exist_ok=True)
    images, labels = fixture(cfg, 3, 619, paired=True)
    texts = captions(cfg, [EVAL_CAPTIONS])[:, 0]
    inputs = {"image": images, "text": texts}
    details = {}
    references = {}
    for kind, data in inputs.items():
        tower = model[kind]
        path = out / (kind + ".onnx")
        torch.onnx.export(tower, (torch.from_numpy(data[:1]),), str(path), opset_version=11,
                          dynamo=False, input_names=[kind], output_names=["embedding"])
        with torch.inference_mode():
            references[kind] = tower(torch.from_numpy(data)).numpy()
        details[kind] = {
            "input_shape": list(data[:1].shape),
            "parameters": sum(parameter.numel() for parameter in tower.parameters()),
            "onnx_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    scores = (retrieval_vectors(references["image"], layout)
              @ retrieval_vectors(references["text"], layout).T)
    np.savez_compressed(out / "replay.npz", image=images, text=texts, labels=labels,
                        reference_image=references["image"], reference_text=references["text"])
    info = {
        "schema": "myriadforge.dual-encoder/1", "variant": variant,
        "dimension": sum(part["dimensions"] for part in layout), "embedding_layout": layout,
        "scope": "Procedurally generated color and shape retrieval",
        "labels": [" ".join(label) for label in LABELS], "towers": details,
        "fixture": "36 renders from seed 619 at 192px, area-downsampled for portable, with a held-out caption template",
        "cpu_correct": int((scores.argmax(1) == labels).sum()), "examples": len(labels),
    }
    info["fixture_sha256"] = hashlib.sha256((out / "replay.npz").read_bytes()).hexdigest()
    (out / "model.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(info), flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=DESIGNS)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--examples", type=int, default=24, help="Training images per label")
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--teacher", type=Path, help="Distill the larger model from a portable checkpoint")
    parser.add_argument("--checkpoint", type=Path, help="Export existing weights without retraining")
    args = parser.parse_args()
    if bool(args.teacher) != (args.variant == "myriad-x"):
        parser.error("Supply a portable --teacher checkpoint for the larger variant")
    if min(args.epochs, args.examples, args.batch, args.threads) < 1:
        parser.error("Training counts must be positive")
    if len(LABELS) * args.examples % args.batch:
        parser.error("Batch size must divide the training set size")
    cfg = DESIGNS[args.variant]
    torch.set_num_threads(args.threads)
    model = restore(towers(cfg), args.checkpoint) if args.checkpoint else train(args)
    deployed, layout = deployment(model, args.variant, args.teacher)
    export(deployed, cfg, args.output, args.variant, layout)
    torch.save(model.state_dict(), args.output / "checkpoint.pt")


if __name__ == "__main__":
    main()
