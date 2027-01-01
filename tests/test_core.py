import unittest
from pathlib import Path
import numpy as np
import torch
from rimsam.heads import WheelSemanticHead,RimSemantic
from rimsam.engine import clip_box,bbox_iou,components,diagnostic_ellipse,project_probability,load_weights,KNOWN_HEADS

class TestCore(unittest.TestCase):
    def test_heads_shape_and_parameters(self):
        torch.set_num_threads(2)
        x=torch.zeros((1,256,64,64))
        for cls,count,shape in [(WheelSemanticHead,72627,(1,3,256,256)),(RimSemantic,125282,(1,2,256,256))]:
            n=cls().eval()
            self.assertEqual(sum(p.numel() for p in n.parameters()),count)
            with torch.inference_mode():
                out=n(x)
            self.assertEqual(tuple(out.shape),shape)
            self.assertTrue(torch.isfinite(out).all())

    def test_release_numeric_heads(self):
        directory=Path(__file__).resolve().parents[1]/"weights"
        for filename,head in [("wheelsam.npz",WheelSemanticHead),("rimsam-semantic-v1.npz",RimSemantic),("rimsam-semantic-v7.npz",RimSemantic)]:
            p=directory/filename
            state=load_weights(p,KNOWN_HEADS[filename])
            if filename=="wheelsam.npz":
                self.assertAlmostEqual(state["threshold"],.7)
                state=state["state"]
            head().load_state_dict(state,strict=True)
            with self.assertRaises(ValueError):
                load_weights(p,"0"*64)

    def test_padding_native_mapping(self):
        logits=np.zeros((256,256),np.float32)
        logits[:128]=1
        p=project_probability(logits,(512,1024),(320,160))
        self.assertEqual(p.shape,(160,320))
        self.assertGreater(float(p.mean()),.99)

    def test_two_components_and_empty(self):
        a=np.zeros((64,64),bool);a[10:20,10:21]=1;a[30:45,30:42]=1
        self.assertEqual(len(components(a)),2)
        self.assertEqual(components(np.zeros_like(a)),[])
        self.assertIsNone(diagnostic_ellipse(np.zeros_like(a)))

    def test_ellipse_is_diagnostic(self):
        yy,xx=np.mgrid[:80,:100]
        m=((xx-50)/30)**2+((yy-40)/15)**2<1
        e=diagnostic_ellipse(m)
        self.assertGreater(e["mask_iou"],.90)
        self.assertEqual(len(e["points"]),160)
        self.assertIn("diagnostic",e["status"])

    def test_box_bounds(self):
        self.assertEqual(clip_box((-4,-5,40,90),(50,60)),(0,0,40,60))
        self.assertEqual(bbox_iou((0,0,10,10),(0,0,10,10)),1)
        with self.assertRaises(ValueError):clip_box((0,0,1,1),(50,60))

if __name__=="__main__":unittest.main()
