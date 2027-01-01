"""Generate an original schematic for smoke tests (not evidence of photo accuracy)."""
from PIL import Image,ImageDraw
from pathlib import Path
import argparse,math

def main():
    p=argparse.ArgumentParser();p.add_argument("output",type=Path);args=p.parse_args()
    im=Image.new("RGB",(640,360),(225,230,235));d=ImageDraw.Draw(im)
    d.rectangle((0,290,640,360),fill=(156,160,160))
    d.polygon([(90,230),(135,165),(235,145),(300,90),(440,90),(530,160),(565,185),(585,230),(570,267),(75,267)],fill=(44,99,160))
    d.polygon([(260,145),(311,103),(366,103),(366,145)],fill=(165,199,217))
    d.polygon([(380,103),(432,103),(492,145),(380,145)],fill=(165,199,217))
    for cx in (184,479):
        cy=264
        d.ellipse((cx-48,cy-48,cx+48,cy+48),fill=(24,25,27))
        d.ellipse((cx-34,cy-34,cx+34,cy+34),fill=(185,190,196))
        d.ellipse((cx-27,cy-27,cx+27,cy+27),fill=(55,59,61))
        for k in range(5):
            phi=2*math.pi*k/5
            d.line((cx,cy,cx+26*math.cos(phi),cy+26*math.sin(phi)),fill=(207,209,211),width=8)
        d.ellipse((cx-8,cy-8,cx+8,cy+8),fill=(170,175,180))
    im.save(args.output)
if __name__=="__main__":main()
