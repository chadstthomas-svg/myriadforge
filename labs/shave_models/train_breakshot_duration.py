"""Train the two duration-augmented BreakShot candidates from a frozen NPZ."""

from pathlib import Path
import argparse
import numpy as np
import torch
import torch.nn.functional as F

from train_breakshot_ambient import BandAwareVad,train

class TemporalMaxVad(BandAwareVad):
    def forward(self,samples):
        x=F.max_pool2d(F.relu(self.stem(samples)),(2,2))
        x=F.max_pool2d(F.relu(self.context(x)),(2,2))
        # Pool across local frequency bands before keeping the strongest speech interval.
        return self.head(x.mean(dim=2).amax(dim=2))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("dataset",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--epochs",type=int,default=24)
    a=p.parse_args()
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    dev=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with np.load(a.dataset,allow_pickle=False) as raw:
        v=raw["val"]; x=raw["x"]; y=raw["y"]
        data=tuple(torch.from_numpy(value).to(dev) for value in (x[~v],y[~v],x[v],y[v]))
    for candidate in (("duration-augmented",BandAwareVad),("duration-max-pool",TemporalMaxVad)):
        train(data,candidate,a,dev)

if __name__=="__main__": main()
