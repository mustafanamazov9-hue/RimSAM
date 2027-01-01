"""Train a compatible lightweight head without fine-tuning the shared encoder."""
from pathlib import Path
import argparse
import json
import random
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from .heads import WheelSemanticHead,RimSemantic
from .engine import read_image,load_weights,BASE_SHA256

def target(path, expected, hw):
    with Image.open(path) as f:
        m=f.convert("L")
        if m.size!=expected:raise ValueError("mask dimensions differ from oriented source")
        m=m.resize((hw[1],hw[0]),Image.Resampling.NEAREST)
    grid=Image.new("L",(1024,1024),0);grid.paste(m,(0,0))
    return (np.asarray(grid.resize((256,256),Image.Resampling.NEAREST))>127).astype(np.float32)

def validate(rows,channels):
    groups={}
    for row in rows:
        sp=row["split"];group=row["group"]
        if sp not in ("train","val","test"):raise ValueError("unknown split")
        if not group or (group in groups and groups[group]!=sp):raise ValueError("group leakage")
        groups[group]=sp
        if len(row["masks"])!=channels or (row.get("valid") and len(row["valid"])!=channels):
            raise ValueError("incorrect channel count")
    if not {"train","val"}.issubset(set(groups.values())):raise ValueError("train/val required")

def objective(logit,y,valid):
    p=logit.sigmoid()
    ce=(F.binary_cross_entropy_with_logits(logit,y,reduction="none")*valid).sum()/valid.sum().clamp_min(1)
    num=2*(p*y*valid).sum((2,3))
    den=((p+y)*valid).sum((2,3))
    enabled=(valid.sum((2,3))>0)
    dice=((1-(num+1)/(den+1))*enabled).sum()/enabled.sum().clamp_min(1)
    return ce+dice

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("task",choices=["wheel","rim"])
    p.add_argument("manifest",type=Path)
    p.add_argument("--mobile-checkpoint",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--epochs",type=int,default=12)
    p.add_argument("--threads",type=int,default=3)
    a=p.parse_args()
    if a.epochs<1 or a.threads<1: p.error("positive epochs and threads required")
    if a.out.exists():p.error("output already exists")
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);torch.manual_seed(7)
    from mobile_sam import sam_model_registry,SamPredictor
    model=sam_model_registry["vit_t"](checkpoint=None)
    model.load_state_dict(load_weights(a.mobile_checkpoint,BASE_SHA256),strict=True);model.eval()
    for par in model.parameters():par.requires_grad_(False)
    pred=SamPredictor(model)
    rows=json.loads(a.manifest.read_text(encoding="utf-8"))
    channels=3 if a.task=="wheel" else 2
    validate(rows,channels)
    source=a.manifest.parent
    cache=[]
    for rec in rows:
        im=read_image(source/rec["image"])
        with torch.no_grad():
            pred.set_image(np.asarray(im));feat=pred.get_image_embedding()[0].cpu().to(torch.float16).clone()
            hw=pred.input_size;pred.reset_image()
        y=np.stack([target(source/q,im.size,hw) for q in rec["masks"]])
        valid=np.zeros((1024,1024),np.uint8);valid[:hw[0],:hw[1]]=255
        valid=np.asarray(Image.fromarray(valid).resize((256,256),Image.Resampling.NEAREST))>0
        v=np.broadcast_to(valid,(channels,256,256)).copy().astype(np.float32)
        if rec.get("valid"):
            v*=np.stack([target(source/q,im.size,hw) for q in rec["valid"]])
        cache.append((rec["split"],feat,torch.from_numpy(y),torch.from_numpy(v)))
    head=WheelSemanticHead() if a.task=="wheel" else RimSemantic()
    opt=torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.0001)
    train=[q for q in cache if q[0]=="train"]
    val=[q for q in cache if q[0]=="val"];test=[q for q in cache if q[0]=="test"]
    @torch.inference_mode()
    def measure(rows):
        if not rows:return None
        head.eval();values=[]
        for _,x,y,v in rows:
            pr=head(x[None].float())[0].sigmoid()>=.5
            m=v>0;truth=y>0
            i=(pr&truth&m).sum();u=((pr|truth)&m).sum()
            if u>0:values.append(float(i/u))
        return float(np.mean(values)) if values else 0.
    best=-1.;selected=None
    for ep in range(a.epochs):
        head.train();order=list(range(len(train)));random.Random(17+ep).shuffle(order)
        for j in range(0,len(order),4):
            batch=[train[z] for z in order[j:j+4]]
            x=torch.stack([q[1] for q in batch]).float()
            y=torch.stack([q[2] for q in batch]);v=torch.stack([q[3] for q in batch])
            loss=objective(head(x),y,v)
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        metric=measure(val)
        print(json.dumps({"epoch":ep+1,"masked_val_iou":metric}),flush=True)
        if metric>best:
            selected={k:w.detach().clone() for k,w in head.state_dict().items()};best=metric
    head.load_state_dict(selected)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    torch.save({"state":selected,"threshold":.5,"architecture":"WheelSemanticHead"} if a.task=="wheel" else selected,a.out)
    print(json.dumps({"checkpoint":a.out.name,"best_val_iou":best,"test_iou":measure(test)}))
if __name__=="__main__":main()
