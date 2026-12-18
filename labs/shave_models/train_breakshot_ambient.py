"""Controlled data/architecture experiment for BreakShot's frozen frontend."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from train_vad import TinyVad
from vad_spec import FIRE_THRESHOLD, CLASSES, TASK_SPEC_VERSION

SEED = 714


class BandAwareVad(nn.Module):
    """Learn local frequency patterns, then pool spectrotemporal features."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(1, 8, (5, 7), padding=(2, 3), stride=(1, 2))
        self.context = nn.Conv2d(8, 12, (3, 5), padding=(1, 2))
        self.head = nn.Linear(12, len(CLASSES))

    def forward(self, samples):
        spectrum = F.max_pool2d(F.relu(self.stem(samples)), (2, 2))
        context = F.max_pool2d(F.relu(self.context(spectrum)), (2, 2))
        return self.head(context.mean(dim=(2, 3)))


def score(model,x,y):
    with torch.inference_mode():
        output=torch.cat([model(batch) for batch in x.split(96)])
        probabilities=output.softmax(dim=1)
        predicted=output.argmax(dim=1)
        fires=(predicted==0)&(probabilities[:,0]>=FIRE_THRESHOLD)
        speech=(y==0)
        ambient=(y==1)
        speech_recall=float(fires[speech].float().mean())
        ambient_rate=float(fires[ambient].float().mean())
        return {
            "argmax_accuracy":float((predicted==y).float().mean()),
            "speech_recall":speech_recall,
            "ambient_fire_rate":ambient_rate,
            "selection_score": (speech_recall+1-ambient_rate)/2,
        }


def train(data, architecture, args, device):
    label, constructor=architecture
    print("training",label,flush=True)
    torch.manual_seed(SEED)
    model=constructor().to(device)
    optim=torch.optim.AdamW(model.parameters(),lr=0.002, weight_decay=1e-4)
    train_x, train_y, val_x, val_y=data
    counts=torch.bincount(train_y,minlength=len(CLASSES)).to(dtype=torch.float32)
    weight=counts.clamp_min(1).rsqrt()
    weight=weight/weight.mean()
    best,best_score=None,-math.inf
    history=[]
    for epoch in range(args.epochs):
        model.train()
        order=torch.randperm(len(train_y),device=device)
        loss_sum=torch.zeros((),device=device)
        for chunk in order.split(96):
            x,y=train_x[chunk],train_y[chunk]
            optim.zero_grad(set_to_none=True)
            loss=F.cross_entropy(model(x),y,weight=weight)
            loss.backward()
            optim.step()
            loss_sum += loss.detach()*len(y)
        model.eval()
        report={**score(model,val_x,val_y),"epoch":epoch+1,"loss":float(loss_sum)/len(train_y)}
        history.append(report)
        if report["selection_score"]>best_score:
            best={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            best_score=report["selection_score"]
        print(json.dumps(report),flush=True)
    model.cpu().load_state_dict(best)
    model.eval()
    dest=args.out/label
    dest.mkdir(parents=True,exist_ok=False)
    torch.save(model.state_dict(),dest/"weights.pt")
    onnx=dest/"model.onnx"
    torch.onnx.export(model,torch.zeros(1,1,40,200),str(onnx),opset_version=9,
                      input_names=["features"],output_names=["logits"],dynamo=False)
    manifest={
        "model":"breakshot-experimental",
        "architecture":label,
        "spec_version":TASK_SPEC_VERSION,
        "classes":list(CLASSES),
        "input_shape":[1,1,40,200],
        "train_count":len(train_y),
        "validation_count":len(val_y),
        "parameter_count":sum(p.numel() for p in model.parameters()),
        "torch":torch.__version__,
        "training_device":str(device),
        "onnx_sha256":hashlib.sha256(onnx.read_bytes()).hexdigest(),
        "seed":SEED,
        "threshold":FIRE_THRESHOLD,
        "selection":"Maximum equal-weight speech recall and ambient specificity at locked 0.9 threshold",
        "validation_history":history,
    }
    (dest/"model.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--epochs",type=int,default=20)
    args=p.parse_args()
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    with np.load(args.dataset,allow_pickle=False) as data:
        val=data["val"]
        features,labels=data["x"],data["y"]
        combined=tuple(t.to(device) for t in (torch.from_numpy(features[~val]),torch.from_numpy(labels[~val]),
                                              torch.from_numpy(features[val]),torch.from_numpy(labels[val])))
    for arch in (("same-architecture",TinyVad),("band-aware",BandAwareVad)):
        train(combined,arch,args,device)


if __name__=="__main__":
    main()
