"""Provided: fixed evaluation domains, and accuracy and coverage metrics."""
from __future__ import annotations
import numpy as np
from scipy.ndimage import minimum_filter

def reference_disparity(depth,K,baseline):
    out=np.full(depth.shape,np.nan,dtype=np.float32)
    ok=np.isfinite(depth)&(depth>0)
    out[ok]=float(K[0,0])*float(baseline)/depth[ok]
    return out

def evaluation_mask(frame,seq,largest_window=15):
    """Eligible left pixels, fixed across every method and window size.

    Requires GT in BOTH cameras. Visibility compares axial depths at the
    nearest right pixel with an explicitly recorded tolerance. Source depth
    sampling and quantization make this an approximate visibility check.
    Static/object masks never enter this stereo-accuracy domain.
    """
    if frame.depth is None or frame.depth_right is None:
        raise ValueError('Quantitative stereo evaluation requires both reference depth maps.')
    Z=frame.depth;D=reference_disparity(Z,seq.K,seq.baseline)
    H,W=Z.shape;r=largest_window//2
    vv,uu=np.indices((H,W))
    # Conservative shared support for every disparity and required window.
    M=(uu>=seq.d_max+r)&(uu<W-r)&(vv>=r)&(vv<H-r)
    fullL=minimum_filter(frame.valid_left.astype(np.uint8),size=largest_window,mode='constant',cval=0)>0
    fullR=minimum_filter(frame.valid_right.astype(np.uint8),size=largest_window,mode='constant',cval=0)>0
    M &= fullL & np.isfinite(Z)&(Z>=seq.z_min)&(Z<=seq.z_max)&np.isfinite(D)&(D>=seq.d_min)&(D<=seq.d_max)
    safe=np.where(np.isfinite(D),uu-D,-1.)
    ur=np.rint(safe).astype(np.int64)
    inside=(ur>=0)&(ur<W)
    uri=np.clip(ur,0,W-1)
    Zr=frame.depth_right[vv,uri]
    visibility=inside&fullR[vv,uri]&np.isfinite(Zr)&(Zr>0)&(np.abs(Z-Zr)<=np.maximum(.10,.02*Z))
    M &= visibility
    return M,D

def disparity_metrics(pred,valid,truth,mask,*,depth_gt=None,fx_baseline=None):
    M=np.asarray(mask,dtype=bool)
    V=M&np.asarray(valid,dtype=bool)&np.isfinite(pred)&(pred>=0)
    count=int(M.sum());n=int(V.sum())
    if count==0:raise ValueError('Empty evaluation domain; do not report a score.')
    e=np.abs(pred[V]-truth[V]).astype(np.float64)
    correct=int(np.count_nonzero(e<=2.))
    result={'eligible_pixels':count,'valid_pixels':n,'coverage_percent':100*n/count,
            'mae_px':float(e.mean()) if n else None,'median_error_px':float(np.median(e)) if n else None,
            'bad2_all_percent':100*(count-correct)/count,'bad2_valid_percent':100*float(np.mean(e>2.)) if n else None,
            'sum_absolute_error_px':float(e.sum()),'correct_within_2px':correct}
    if depth_gt is not None and fx_baseline is not None:
        Q=V&(pred>0)
        if Q.any():
            z=float(fx_baseline)/pred[Q];dz=z-depth_gt[Q]
            result.update(depth_mae_m=float(np.mean(np.abs(dz))),depth_rmse_m=float(np.sqrt(np.mean(dz*dz))),
                          depth_absolute_relative_error=float(np.mean(np.abs(dz)/depth_gt[Q])),depth_valid_pixels=int(Q.sum()))
    return result

def pool_metrics(rows):
    n=sum(r['valid_pixels'] for r in rows);m=sum(r['eligible_pixels'] for r in rows)
    c=sum(r['correct_within_2px'] for r in rows);err=sum(r['sum_absolute_error_px'] for r in rows)
    return {'eligible_pixels':m,'valid_pixels':n,'coverage_percent':100*n/m if m else None,
            'mae_px':err/n if n else None,'bad2_all_percent':100*(m-c)/m if m else None,
            'bad2_valid_percent':100*(n-c)/n if n else None,'correct_within_2px':c,'sum_absolute_error_px':err}

def reprojection_errors(points,pixels,P):
    Xh=np.c_[points,np.ones(len(points))];q=Xh@P.T
    uv=q[:,:2]/q[:,2:3]
    return np.linalg.norm(uv-pixels,axis=1)

