"""Local-only candidate inference. No provider API, no fitment or safety claim."""
from pathlib import Path
import hashlib
import math
import time
import numpy as np
import cv2 as cv
import torch
from PIL import Image, ImageOps
from .heads import WheelSemanticHead, RimSemantic

BASE_SHA256 = "6dbb90523a35330fedd7f1d3dfc66f995213d81b29a5ca8108dbcdd4e37d6c2f"
KNOWN_HEADS = {
    "wheelsam.npz":"67cc2c6d352068ffc6cab9f9a5dade3fd91cf3ca0475d3846131331d809efd24",
    "rimsam-semantic-v1.npz":"4b0a6e70c0a83a4c95a0c3393074a1884e20bc333f3c7e4747a398bf00301600",
    "rimsam-semantic-v7.npz":"df870a5dd896e079b25e90899c73620871cd2f10bc4bbdcfec0bd77579d5595d",
    "wheelsam.pt":"ba4fcedac1f8571e4b3cf10d5d1d3ddda8a6f21532305556f940ae1b23fe0c39",
    "rimsam-semantic-v1.pth":"1ada4c2f6a5955cbe8292d507d43bcf50483746d489c6c470608a2a44d5ea889",
    "rimsam-semantic-v7.pth":"8982aa82e74878cd2a759861bb028d2a5d26479c6cf0301b155fe83ed9f380ce",
}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()

def load_weights(path, expected=None):
    if expected and sha256(path) != expected:
        raise ValueError(f"SHA256 mismatch: {Path(path).name}")
    if Path(path).suffix.lower()==".npz":
        # Release weights are numeric-only, exact copies of the original tensors.
        # No pickle/object data is accepted. A scalar threshold is wheel-head metadata.
        with np.load(path,allow_pickle=False) as archive:
            arrays={k:archive[k].copy() for k in archive.files}
        threshold=arrays.pop("__threshold__",None)
        if not arrays or any(a.dtype.kind not in "fiu" or not np.isfinite(a).all() for a in arrays.values()):
            raise ValueError("invalid numeric checkpoint")
        state={k:torch.from_numpy(a) for k,a in arrays.items()}
        if threshold is not None:
            if threshold.shape!=() or not np.isfinite(threshold):
                raise ValueError("invalid threshold metadata")
            return {"state":state,"threshold":float(threshold)}
        return state
    # Official upstream models and custom locally trained state dictionaries.
    # Restrict deserialization to tensor/primitive state dictionaries.
    return torch.load(path, map_location="cpu", weights_only=True)

def read_image(path):
    with Image.open(path) as raw:
        return ImageOps.exif_transpose(raw).convert("RGB")

def clip_box(box, size):
    w,h=size
    if len(box)!=4 or not all(math.isfinite(float(x)) for x in box):
        raise ValueError("ROI must be finite x0,y0,x1,y1")
    x0,y0,x1,y1=map(lambda x:int(round(x)),box)
    result=(max(0,x0),max(0,y0),min(w,x1),min(h,y1))
    if result[2]-result[0]<8 or result[3]-result[1]<8:
        raise ValueError("ROI too small or outside image")
    return result

def project_probability(p, input_hw, size):
    """Map 256-grid right/bottom-padded prediction back to EXIF-oriented native pixels."""
    rh,rw=input_hw
    p=np.asarray(p,dtype=np.float32)
    if p.shape!=(256,256):
        raise ValueError("expected 256-square prediction")
    expanded=cv.resize(p,(1024,1024),interpolation=cv.INTER_LINEAR)
    return cv.resize(expanded[:rh,:rw],size,interpolation=cv.INTER_LINEAR)

def components(mask, min_area=30):
    """Independent connected components; never force exactly two."""
    n,l,stats,_=cv.connectedComponentsWithStats(mask.astype(np.uint8),connectivity=8)
    out=[]
    for j in range(1,n):
        x,y,w,h,area=map(int,stats[j])
        if area>=min_area and min(w,h)>=3:
            out.append((l==j,(x,y,x+w,y+h),area))
    return sorted(out,key=lambda a:(-a[2],a[1]))

def outline(mask):
    cs,_=cv.findContours(mask.astype(np.uint8),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_NONE)
    if not cs:
        return []
    p=cv.approxPolyDP(max(cs,key=cv.contourArea),.3,True).reshape(-1,2)
    return p.astype(int).tolist()

def diagnostic_ellipse(mask):
    cs,_=cv.findContours(mask.astype(np.uint8),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_NONE)
    if not cs or len(max(cs,key=cv.contourArea))<5:
        return None
    try:
        (x,y),(w,h),ang=cv.fitEllipse(max(cs,key=cv.contourArea))
    except cv.error:
        return None
    if min(w,h)<=0 or not np.isfinite([x,y,w,h,ang]).all():
        return None
    phase=np.linspace(0,2*np.pi,160,endpoint=False);a=np.deg2rad(ang)
    q=np.c_[w/2*np.cos(phase),h/2*np.sin(phase)]@np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])+[x,y]
    filled=np.zeros_like(mask,dtype=np.uint8)
    cv.fillPoly(filled,[np.rint(q).astype(np.int32)],1)
    f=filled>0
    return {"points":q.tolist(),"mask_iou":float((f&mask).sum()/max(1,(f|mask).sum())),
            "status":"diagnostic_only_not_observed_boundary"}

def bbox_iou(a,b):
    x0=max(a[0],b[0]);y0=max(a[1],b[1]);x1=min(a[2],b[2]);y1=min(a[3],b[3])
    i=max(0,x1-x0)*max(0,y1-y0)
    return i/max(1,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i)

class Engine:
    """Independent wheel ROI candidates and two-channel native crop proposals."""
    def __init__(self, mobile_checkpoint, wheel_checkpoint, rim_checkpoint, device="cpu"):
        from mobile_sam import sam_model_registry, SamPredictor
        self.device=torch.device(device)
        m=sam_model_registry["vit_t"](checkpoint=None)
        m.load_state_dict(load_weights(mobile_checkpoint,BASE_SHA256),strict=True)
        m.eval().to(self.device)
        for p in m.parameters():
            p.requires_grad_(False)
        self.pred=SamPredictor(m)
        self.wheel=WheelSemanticHead().eval().to(self.device)
        ck=load_weights(wheel_checkpoint,KNOWN_HEADS.get(Path(wheel_checkpoint).name))
        self.wheel.load_state_dict(ck["state"],strict=True)
        self.wheel_threshold=float(ck["threshold"])
        if not 0<self.wheel_threshold<1:
            raise ValueError("invalid wheel threshold")
        self.rim=RimSemantic().eval().to(self.device)
        self.rim.load_state_dict(load_weights(rim_checkpoint,KNOWN_HEADS.get(Path(rim_checkpoint).name)),strict=True)
        self.hashes={k:sha256(p) for k,p in [("encoder",mobile_checkpoint),("wheel_head",wheel_checkpoint),("rim_head",rim_checkpoint)]}

    @torch.inference_mode()
    def predict(self, im, head):
        self.pred.set_image(np.asarray(im))
        try:
            e=self.pred.get_image_embedding()
            p=head(e).sigmoid()[0].cpu().numpy()
            size=self.pred.input_size
            return p,size
        finally:
            self.pred.reset_image()

    def locate(self, im):
        """Whole-wheel ROI proposals with no hidden manual reference."""
        w,h=im.size
        def region(rect, route):
            crop=im.crop(rect)
            p,hw=self.predict(crop,self.wheel)
            # Component extraction in model grid keeps full-frame memory bounded.
            gh,gw=math.ceil(hw[0]/4),math.ceil(hw[1]/4)
            pp=p[0,:gh,:gw]
            sx=crop.width/(hw[1]/4);sy=crop.height/(hw[0]/4)
            rows=[]
            for m,(x0,y0,x1,y1),ar in components(pp>=self.wheel_threshold,8):
                try:
                    box=clip_box((rect[0]+x0*sx,rect[1]+y0*sy,
                        min(rect[2],rect[0]+x1*sx),min(rect[3],rect[1]+y1*sy)),im.size)
                except ValueError:
                    continue
                bw,bh=box[2]-box[0],box[3]-box[1]
                if not .07 < bw/bh < 2.2:
                    continue
                rows.append({"roi":list(box),"route":route,"area_grid":ar,
                    "mean_probability":float(pp[m].mean()),"status":"candidate"})
            return rows
        all_rows=region((0,0,w,h),"full")
        if len(all_rows)!=2 and min(w,h)>50:
            for a,b in [(0,.65),(.35,1.),(.15,.85)]:
                all_rows+=region((int(w*a),int(h*.25),int(w*b),h),"context_crop")
        # No top-two forcing. Deduplicate overlapping ROI proposals deterministically.
        chosen=[]
        for r in sorted(all_rows,key=lambda q:(-q["mean_probability"],-q["area_grid"],q["roi"])):
            if not any(bbox_iou(r["roi"],s["roi"])>=.55 for s in chosen):
                chosen.append(r)
        return chosen

    def segment(self, im, box, margin=1.38):
        x0,y0,x1,y1=clip_box(box,im.size)
        size=max(8,round(max(x1-x0,y1-y0)*margin))
        cx=(x0+x1)/2;cy=(y0+y1)/2
        a,b=round(cx-size/2),round(cy-size/2)
        crop_box=(a,b,a+size,b+size)
        crop=im.crop(crop_box)
        raw,hw=self.predict(crop,self.rim)
        # Work only in local crop; clip artificial padding and map exact native origin.
        valid_box=(max(0,a),max(0,b),min(im.width,a+size),min(im.height,b+size))
        u,v,w,z=valid_box
        masks=[project_probability(p,hw,crop.size)[v-b:z-b,u-a:w-a]>=.5 for p in raw]
        wheel,rim=masks
        nesting=float((wheel&rim).sum()/max(1,rim.sum()))
        return {"crop":list(valid_box), "raw_wheel":wheel, "raw_rim":rim,
                "rim_pixels":int(rim.sum()),"wheel_pixels":int(wheel.sum()),
                "rim_inside_wheel_fraction":nesting,"rim_outline":outline(rim),
                "wheel_outline":outline(wheel),"ellipse":diagnostic_ellipse(rim),
                "status":"unverified_candidate"}
