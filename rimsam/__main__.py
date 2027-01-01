"""Command-line entrypoint: python -m rimsam ..."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from PIL import Image
import torch
from .engine import Engine,read_image,sha256,clip_box

def main():
    parser=argparse.ArgumentParser(description="Local research wheel/rim segmentation candidates.")
    parser.add_argument("image",type=Path)
    parser.add_argument("--mobile-checkpoint",type=Path,required=True)
    parser.add_argument("--wheel-checkpoint",type=Path,required=True)
    parser.add_argument("--rim-checkpoint",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True,help="new or empty output directory")
    parser.add_argument("--roi",nargs=4,type=int,action="append",metavar=("X0","Y0","X1","Y1"),
                        help="optional manually provided native wheel ROI (bypasses automatic location)")
    parser.add_argument("--threads",type=int,default=3)
    parser.add_argument("--device",default="cpu",choices=["cpu","cuda"])
    args=parser.parse_args()
    if args.threads<1:parser.error("--threads must be positive")
    if args.out.exists() and any(args.out.iterdir()):parser.error("--out must be new or empty")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    st=time.perf_counter()
    im=read_image(args.image)
    engine=Engine(args.mobile_checkpoint,args.wheel_checkpoint,args.rim_checkpoint,args.device)
    args.out.mkdir(parents=True,exist_ok=True)
    # Explicit manual inputs are identified in the output. No automatic fitment decision.
    proposals=([{"roi":list(clip_box(q,im.size)),"route":"manual_roi"} for q in args.roi]
               if args.roi else engine.locate(im))
    overlay=np.asarray(im).copy()
    results=[]
    for i,rec in enumerate(proposals):
        r=engine.segment(im,rec["roi"])
        for layer,color in [("raw_wheel",(40,190,80)),("raw_rim",(25,155,220))]:
            mask=r.pop(layer)
            name=f"candidate-{i+1:02d}-{layer}.png"
            Image.fromarray(mask.astype(np.uint8)*255).save(args.out/name)
            r[layer+"_file"]=name
            x0,y0,x1,y1=r["crop"];tile=overlay[y0:y1,x0:x1]
            tile[mask]=np.rint(.55*tile[mask]+.45*np.asarray(color)).astype(np.uint8)
        results.append({**rec,**r,"coordinate_note":"ROI/crop native xyxy; mask and outline/ellipse coords relative to crop origin"})
    Image.fromarray(overlay).save(args.out/"overlay.png")
    report={"schema_version":1,"status":"research_candidates_only","safe_for_automatic_editing":False,
            "source_sha256":sha256(args.image),"image_size":list(im.size),"checkpoint_sha256":engine.hashes,
            "candidates":results,"seconds":round(time.perf_counter()-st,3),
            "warning":"Raw masks, probabilities and ellipse proposals are not verified metal boundaries or tire/occlusion preservation."}
    (args.out/"result.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps({"candidates":len(results),"seconds":report["seconds"],"status":report["status"]}))
if __name__=="__main__":main()
