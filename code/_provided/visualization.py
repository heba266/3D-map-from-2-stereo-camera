"""Provided plotting, point selection, map export, and diagnostic figures."""
from __future__ import annotations
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.ticker import MaxNLocator

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                    'axes.titleweight':'bold','figure.facecolor':'white','savefig.facecolor':'white'})

def colorize(values,vmin,vmax,cmap='turbo',valid=None,bad=(22,29,28)):
    a=np.asarray(values);ok=np.isfinite(a)
    if valid is not None:ok&=valid
    q=np.clip((np.nan_to_num(a,nan=vmin)-vmin)/max(vmax-vmin,1e-8),0,1)
    rgb=(plt.get_cmap(cmap)(q)[...,:3]*255).astype(np.uint8)
    rgb[~ok]=bad
    return rgb

def save_color(path,values,vmin,vmax,cmap='turbo',valid=None):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    Image.fromarray(colorize(values,vmin,vmax,cmap,valid)).save(p)
    return str(p)

def save_image(path,rgb):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    Image.fromarray(np.asarray(rgb,dtype=np.uint8)).save(p)
    return str(p)

def finish(fig,path):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    extra=fig.get_default_bbox_extra_artists()+[a.zaxis.label for a in fig.axes if hasattr(a,'zaxis')]
    fig.savefig(p,dpi=150,bbox_inches='tight',bbox_extra_artists=extra);plt.close(fig)
    return str(p)

def stereo_panel(frame,D,keep,Dgt,mask,seq,path,metrics):
    fig,axs=plt.subplots(2,3,figsize=(15,6.8),layout='constrained')
    images=[frame.left,frame.right,colorize(D,0,seq.d_max,valid=np.isfinite(D)),
            colorize(D,0,seq.d_max,valid=keep),
            colorize(Dgt,0,seq.d_max,valid=mask) if Dgt is not None else np.full_like(frame.left,255),
            colorize(np.abs(D-Dgt),0,5,valid=mask&np.isfinite(D)) if Dgt is not None else np.repeat((keep*255).astype(np.uint8)[...,None],3,axis=2)]
    titles=['Left image','Right image','SSD disparity (before consistency)',
            'Retained disparity (after consistency)',
            'Reference disparity on evaluation domain' if Dgt is not None else 'No reference disparity for real data',
            'Absolute disparity error, 0-5 px' if Dgt is not None else 'Consistency mask: white = retained']
    if metrics.get('reference_depth_debug'):
        titles[2]='Reference-depth debug: supplied disparity'
        titles[3]='Reference-depth debug: no stereo matching'
    for ax,img,title in zip(axs.flat,images,titles):ax.imshow(img);ax.set_title(title,fontsize=10);ax.axis('off')
    for ax in [axs[0,2],axs[1,0]]:
        fig.colorbar(plt.cm.ScalarMappable(norm=colors.Normalize(0,seq.d_max),cmap='turbo'),ax=ax,orientation='horizontal',fraction=.04,pad=.025,label='Disparity (pixels)')
    if Dgt is not None:
        fig.colorbar(plt.cm.ScalarMappable(norm=colors.Normalize(0,5),cmap='turbo'),ax=axs[1,2],orientation='horizontal',fraction=.04,pad=.025,label='Absolute error (pixels; saturates at 5)')
    title=f'{seq.label} | source frame {frame.source_frame} | window {metrics.get("window_size",9)}'
    fig.suptitle(title,fontsize=15)
    return finish(fig,path)

def window_comparison(frame,outputs,seq,path):
    fig,axs=plt.subplots(2,2,figsize=(13,5.0),layout='constrained')
    axs[0,0].imshow(frame.left);axs[0,0].set_title(f'Left image | source {frame.source_frame}');axs[0,0].axis('off')
    for ax,r in zip(list(axs.flat)[1:],outputs):
        ax.imshow(colorize(r['disparity'],0,seq.d_max,valid=r['valid']));ax.axis('off')
        m=r['raw_metrics'];ax.set_title(f'{r["window_size"]} x {r["window_size"]} | MAE {m["mae_px"]:.2f} px | Bad-2 {m["bad2_all_percent"]:.1f}%',fontsize=11)
    fig.suptitle('One pair, three SSD block sizes',fontsize=15)
    fig.colorbar(plt.cm.ScalarMappable(norm=colors.Normalize(0,seq.d_max),cmap='turbo'),ax=list(axs.flat),shrink=.55,pad=.02,label='Disparity (pixels)')
    return finish(fig,path)

def select_map_points(points,pixels,frame,z_min=2.,z_max=40.,stride=3):
    if not len(points):return points,pixels
    u,v=pixels.T
    q=(points[:,2]>=z_min)&(points[:,2]<=z_max)&frame.static_mask[v,u]
    q &= (u%stride==0)&(v%stride==0)
    return points[q],pixels[q]

def voxel_downsample(points,colors_rgb,voxel=.15):
    if not len(points):return points,colors_rgb
    vox=np.floor(np.asarray(points)/voxel).astype(np.int64)
    _,idx,inv,count=np.unique(vox,axis=0,return_index=True,return_inverse=True,return_counts=True)
    inv=inv.reshape(-1)
    p=np.column_stack([np.bincount(inv,weights=points[:,j])/count for j in range(3)])
    c=np.column_stack([np.bincount(inv,weights=colors_rgb[:,j])/count for j in range(3)]).round().clip(0,255).astype(np.uint8)
    return p,c

def export_ply(path,points,colors_rgb):
    """Binary little-endian PLY, compatible with common 3D viewers."""
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    data=np.empty(len(points),dtype=[('x','<f4'),('y','<f4'),('z','<f4'),('red','u1'),('green','u1'),('blue','u1')])
    for j,key in enumerate(['x','y','z']):data[key]=points[:,j]
    for j,key in enumerate(['red','green','blue']):data[key]=colors_rgb[:,j]
    header=f'ply\nformat binary_little_endian 1.0\nelement vertex {len(points)}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n'
    with p.open('wb') as f:f.write(header.encode());data.tofile(f)

def cloud_figure(points,colors_rgb,poses,path,title,reference=None,frame='World'):
    fig=plt.figure(figsize=(14,6.5));axes=[fig.add_subplot(121,projection='3d'),fig.add_subplot(122)]
    rng=np.random.default_rng(7);idx=rng.choice(len(points),min(len(points),45000),replace=False) if len(points) else np.array([],int)
    p=points[idx];c=colors_rgb[idx]/255.
    if len(p):
        axes[0].scatter(p[:,0],p[:,2],-p[:,1],c=c,s=.7,depthshade=False,rasterized=True)
        axes[1].scatter(p[:,0],p[:,2],c=c,s=.55,rasterized=True)
    C=poses[:,:3,3]
    if len(C)>1:
        axes[0].plot(C[:,0],C[:,2],-C[:,1],color='#D2462D',lw=2,label='Supplied camera path')
        axes[1].plot(C[:,0],C[:,2],color='#D2462D',lw=2,label='Supplied camera path')
    else:axes[1].scatter(C[:,0],C[:,2],color='black',s=25,label='Left camera')
    axes[0].scatter(C[0,0],C[0,2],-C[0,1],color='black',s=25)
    axes[0].set_xlabel(f'{frame} X (m)');axes[0].set_ylabel(f'{frame} Z (m)')
    axes[0].set_zlabel('Height (m)',labelpad=6);axes[0].zaxis.set_major_locator(MaxNLocator(3))
    axes[0].xaxis.set_major_locator(MaxNLocator(5));axes[0].yaxis.set_major_locator(MaxNLocator(5))
    axes[0].xaxis.labelpad=axes[0].yaxis.labelpad=10
    axes[0].view_init(elev=30,azim=-72)
    if len(p):
        lo=np.percentile(p,[1],axis=0)[0];hi=np.percentile(p,[99],axis=0)[0]
        axes[0].set_box_aspect((max(hi[0]-lo[0],2),max(hi[2]-lo[2],2),max(hi[1]-lo[1],2)))
        axes[0].set_zlim(max(-hi[1],-8),min(-lo[1],15))
    axes[1].set_xlabel(f'{frame} X (m)');axes[1].set_ylabel(f'{frame} Z (m)');axes[1].set_aspect('equal',adjustable='datalim');axes[1].grid(alpha=.2)
    axes[0].set_title('Perspective view');axes[1].set_title('Top view');axes[1].legend(loc='best')
    fig.suptitle(title,fontsize=15);fig.tight_layout()
    b=axes[1].get_position();axes[1].set_position([b.x0+.035,b.y0,b.width-.035,b.height])
    return finish(fig,path)

def error_depth_figure(D,Dgt,mask,seq,path):
    valid=mask&np.isfinite(D)&(D>0)&np.isfinite(Dgt)&(Dgt>0)
    zgt=seq.K[0,0]*seq.baseline/Dgt[valid]
    derror=np.abs(D[valid]-Dgt[valid]);zerror=np.abs(seq.K[0,0]*seq.baseline/D[valid]-zgt)
    bins=np.array([2,5,10,15,20,30,40.])
    centers=(bins[:-1]+bins[1:])/2
    md=[];mz=[]
    for a,b in zip(bins[:-1],bins[1:]):
        q=(zgt>=a)&(zgt<b);md.append(float(np.median(derror[q])) if q.any() else np.nan);mz.append(float(np.median(zerror[q])) if q.any() else np.nan)
    fig,axes=plt.subplots(1,2,figsize=(11,3.6),layout='constrained')
    for ax,y,label in zip(axes,[md,mz],['Median disparity error (px)','Median depth error (m)']):
        ax.plot(centers,y,'o-',color='#1F7A55',lw=2);ax.set_xlabel('Reference depth (m)');ax.set_ylabel(label);ax.grid(alpha=.2)
    fig.suptitle('Disparity error becomes a larger distance error at long range',fontsize=13)
    return finish(fig,path)

