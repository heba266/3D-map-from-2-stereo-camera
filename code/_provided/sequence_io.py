"""Provided: load the prepared datasets without exposing source conventions."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
from PIL import Image

@dataclass
class Frame:
    index: int
    source_frame: int
    left: np.ndarray
    right: np.ndarray
    left_gray: np.ndarray
    right_gray: np.ndarray
    pose: np.ndarray
    valid_left: np.ndarray
    valid_right: np.ndarray
    static_mask: np.ndarray
    depth: np.ndarray | None
    depth_right: np.ndarray | None
    entry: dict

def grayscale(rgb):
    """Return float32 luminance in [0,1]. RGB input is uint8."""
    return (np.asarray(rgb,dtype=np.float32) @ np.array([.299,.587,.114],np.float32))/255.0

class Sequence:
    """Prepared rectified sequence. Every pose maps its left camera to world."""
    def __init__(self, directory):
        self.root=Path(directory).resolve()
        self.meta=json.loads((self.root/'sequence.json').read_text())
        self.id=self.meta.get('id',self.root.name)
        self.label=self.meta.get('label',self.id)
        self.K=np.asarray(self.meta['K'],dtype=np.float64)
        self.baseline=float(self.meta['baseline_m'])
        self.frames=self.meta['frames']
        self.poses=np.load(self.root/self.meta.get('poses','poses.npy')).astype(np.float64)
        if self.K.shape!=(3,3) or self.poses.shape!=(len(self.frames),4,4):
            raise ValueError('Calibration or pose shape does not match sequence.')
        if self.baseline<=0 or not np.allclose(self.poses[0],np.eye(4),atol=1e-5):
            raise ValueError('Require positive baseline and first pose identity.')
        self.width=int(self.meta['width']);self.height=int(self.meta['height'])
        self.d_min=0
        self.z_min=float(self.meta.get('z_min',2.0));self.z_max=float(self.meta.get('z_max',40.0))
        self.d_max=int(self.meta.get('d_max',np.ceil(self.K[0,0]*self.baseline/self.z_min)+2))
        self.d_max=min(self.d_max,self.width-15)
        self.comparison_indices=list(self.meta.get('comparison_indices',[0,len(self.frames)//2]))

    def __len__(self):return len(self.frames)

    def _mask(self,path,default=True):
        if path is None:return np.full((self.height,self.width),default,dtype=bool)
        a=np.asarray(Image.open(self.root/path).convert('L'))
        if a.shape!=(self.height,self.width):raise ValueError(f'Wrong mask size: {path}')
        return a>0

    def _depth(self,path):
        if path is None:return None
        p=self.root/path
        if p.suffix=='.npy':a=np.load(p)
        elif p.suffix=='.npz':
            with np.load(p) as z:a=z['depth'] if 'depth' in z else z[z.files[0]]
        else:
            if 'depth_scale_to_metres' not in self.meta:raise ValueError('PNG depth needs explicit metric scale.')
            a=np.asarray(Image.open(p))*float(self.meta['depth_scale_to_metres'])
        a=np.asarray(a,dtype=np.float32)
        if a.shape!=(self.height,self.width):raise ValueError(f'Wrong depth size: {path}')
        return a

    def load(self,index):
        e=self.frames[index]
        left=np.asarray(Image.open(self.root/e['left']).convert('RGB'))
        right=np.asarray(Image.open(self.root/e['right']).convert('RGB'))
        if left.shape!=(self.height,self.width,3) or right.shape!=left.shape:
            raise ValueError(f'Wrong image dimensions at frame {index}.')
        return Frame(index,int(e.get('source_frame',index)),left,right,grayscale(left),grayscale(right),
                     self.poses[index],self._mask(e.get('valid_left',self.meta.get('valid_left'))),self._mask(e.get('valid_right',self.meta.get('valid_right'))),
                     self._mask(e.get('static_mask')),self._depth(e.get('depth')),
                     self._depth(e.get('depth_right')),e)

def write_json(path,data):
    """Write portable strict JSON; convert NumPy values before serialization."""
    def conv(x):
        if isinstance(x,np.ndarray):return conv(x.tolist())
        if isinstance(x,np.generic):return conv(x.item())
        if isinstance(x,float) and not np.isfinite(x):return None
        if isinstance(x,dict):return {str(k):conv(v) for k,v in x.items()}
        if isinstance(x,(list,tuple)):return [conv(v) for v in x]
        return x
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(conv(data),indent=2,allow_nan=False))

