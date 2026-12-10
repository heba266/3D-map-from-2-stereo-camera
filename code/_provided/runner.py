"""Provided runners for the four required parts and optional ZNCC bonus."""
from __future__ import annotations
import argparse,csv,hashlib,importlib,importlib.util,json,os,shutil,sys,time
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .sequence_io import Sequence,write_json
from .evaluation import evaluation_mask,reference_disparity,disparity_metrics,pool_metrics,reprojection_errors
from .visualization import (colorize,save_color,save_image,finish,stereo_panel,window_comparison,
                           select_map_points,voxel_downsample,export_ply,cloud_figure,error_depth_figure)

ROOT=Path(__file__).resolve().parents[2]

def core_modules(module_dir):
    module_dir=Path(module_dir).resolve();sys.path.insert(0,str(module_dir))
    modules=[importlib.import_module(n) for n in ('geometry','stereo','reconstruction')]
    for m in modules:
        if Path(m.__file__).resolve().parent!=module_dir:
            raise RuntimeError(f'Wrong module imported: {m.__file__}')
    for m in modules:source_bytes(m.__file__)
    source_bytes(module_dir/'helpers.py')
    return modules

_SOURCES={}
def source_bytes(path):
    """A source file's bytes as first read in this run: edits saved during a run cannot mislabel the cache."""
    path=Path(path).resolve()
    if path not in _SOURCES:_SOURCES[path]=path.read_bytes() if path.exists() else b''
    return _SOURCES[path]

def pair_prediction(frame,seq,window,stereo,out,method='ssd'):
    cache=Path(out)/'_cache'/seq.id;cache.mkdir(parents=True,exist_ok=True)
    file=cache/f'{frame.index:06d}_w{window}_d{seq.d_max}_{method}.npz'
    fn=stereo.block_match_ssd
    method_file=Path(stereo.__file__)
    extra_code = b''
    if method == 'zncc':
        optional = importlib.import_module('_provided.bonus_support')
        cost_module = importlib.import_module('bonus')
        fn = optional.block_match_zncc
        method_file = Path(optional.__file__)
        extra_code = source_bytes(cost_module.__file__)
    elif method != 'ssd':
        raise ValueError('Unknown matcher: ' + method)
    helper_file=Path(stereo.__file__).with_name('helpers.py')
    helper_bytes=source_bytes(helper_file)
    digest=hashlib.sha256(frame.left_gray.tobytes()+frame.right_gray.tobytes()+frame.valid_left.tobytes()+frame.valid_right.tobytes()+source_bytes(method_file)+source_bytes(stereo.__file__)+helper_bytes+extra_code).hexdigest()
    if file.exists():
        try:
            with np.load(file) as saved:
                if str(saved['fingerprint'])==digest:
                    return {k:saved[k] for k in saved.files if k!='fingerprint'}
        except Exception:pass   # an unreadable cache file, e.g. from an interrupted run, is recomputed
    t=time.perf_counter()
    dl,vl=fn(frame.left_gray,frame.right_gray,reference_side='left',d_min=0,d_max=seq.d_max,window_size=window,ref_valid=frame.valid_left,other_valid=frame.valid_right)
    dr,vr=fn(frame.right_gray,frame.left_gray,reference_side='right',d_min=0,d_max=seq.d_max,window_size=window,ref_valid=frame.valid_right,other_valid=frame.valid_left)
    elapsed=time.perf_counter()-t
    keep=stereo.left_right_consistent(dl,vl,dr,vr,tolerance=1.)
    result={'d_left':dl,'valid_left':vl,'d_right':dr,'valid_right':vr,'keep':keep,'matching_seconds':np.array(elapsed)}
    tmp=file.with_name(file.stem+'.tmp.npz')
    np.savez_compressed(tmp,fingerprint=digest,**result);os.replace(tmp,file)
    return result

def preview(sequences,out):
    directory=Path(out)/'preview';directory.mkdir(parents=True,exist_ok=True)
    summaries=[]
    for seq in sequences:
        ids=[0,len(seq)//2,len(seq)-1]
        fig,axs=plt.subplots(3,2,figsize=(14,7),layout='constrained')
        for row,i in enumerate(ids):
            f=seq.load(i)
            for col,(im,label) in enumerate([(f.left,'Left'),(f.right,'Right')]):
                axs[row,col].imshow(im);axs[row,col].set_title(f'{label} | source frame {f.source_frame}');axs[row,col].axis('off')
        fig.suptitle(seq.label,fontsize=16);finish(fig,directory/f'{seq.id}_stereo_preview.png')
        C=seq.poses[:,:3,3];distance=float(np.linalg.norm(np.diff(C,axis=0),axis=1).sum())
        summaries.append({'id':seq.id,'pairs':len(seq),'width':seq.width,'height':seq.height,'baseline_m':seq.baseline,'K':seq.K,
                          'path_length_m':distance,'source_frames':[e.get('source_frame') for e in seq.frames],
                          'd_max':seq.d_max,'depth_gt_available':seq.load(0).depth is not None,'pose_source':'provided reference'})
    write_json(directory/'data_summary.json',summaries)
    print('Preview complete.',flush=True)
    return summaries

def geometry_run(seq,geometry,out):
    directory=Path(out)/'geometry';directory.mkdir(parents=True,exist_ok=True)
    case_path=seq.root/'geometry_case.npz'
    if not case_path.exists():raise FileNotFoundError('Missing data/vkitti/geometry_case.npz. Extract the complete student pack.')
    c=dict(np.load(case_path));a,b=map(int,c['frame_indices']);f1=seq.load(a);f2=seq.load(b)
    uv1,z1,v1=geometry.project_points(c['points_world'],c['K1'],c['R1'],c['C1'])
    uv2,z2,v2=geometry.project_points(c['points_world'],c['K2'],c['R2'],c['C2'])
    F=geometry.fundamental_from_pose(c['K1'],c['K2'],c['R'],c['t'])
    X,valid=geometry.triangulate_linear(c['pixels1'],c['pixels2'],c['P1'],c['P2'])
    p1=np.c_[c['pixels1'],np.ones(len(X))];p2=np.c_[c['pixels2'],np.ones(len(X))]
    lines2=p1@F.T;lines1=p2@F
    line_err=np.abs(np.sum(p2*lines2,axis=1))/np.linalg.norm(lines2[:,:2],axis=1)
    e1=reprojection_errors(X[valid],c['pixels1'][valid],c['P1']);e2=reprojection_errors(X[valid],c['pixels2'][valid],c['P2'])
    projection_err=np.r_[np.linalg.norm(uv1-c['pixels1'],axis=1),np.linalg.norm(uv2-c['pixels2'],axis=1)]
    result={'pair_indices':[a,b],'source_frames':[f1.source_frame,f2.source_frame],'point_count':len(X),'valid_triangulated':int(valid.sum()),
            'projection_mean_px':float(projection_err.mean()),'projection_max_px':float(projection_err.max()),
            'epipolar_mean_px':float(line_err.mean()),'epipolar_max_px':float(line_err.max()),
            'triangulation_mean_reprojection_px':float(np.mean(np.r_[e1,e2])),
            'triangulation_max_reprojection_px':float(np.max(np.r_[e1,e2])),
            'triangulation_mean_3d_error_m':float(np.linalg.norm(X[valid]-c['points_world'][valid],axis=1).mean()),'F':F}
    fig,axs=plt.subplots(2,1,figsize=(13,8),layout='constrained')
    palette=plt.get_cmap('tab10')
    for ax,frame,uv,lines,title in [(axs[0],f1,c['pixels1'],lines1,'View 1'),(axs[1],f2,c['pixels2'],lines2,'View 2')]:
        ax.imshow(frame.left)
        for i in range(min(10,len(uv))):
            aa,bb,cc=lines[i];color=palette(i)
            if abs(bb)>1e-9:
                xx=np.array([0,seq.width-1]);yy=-(aa*xx+cc)/bb;ax.plot(xx,yy,color=color,lw=.9,alpha=.8)
            elif abs(aa)>1e-9:ax.axvline(-cc/aa,color=color,lw=.9)
            ax.plot(uv[i,0],uv[i,1],'o',ms=6,mfc='none',mec=color,mew=2);ax.annotate(str(i+1),(uv[i,0]+4,uv[i,1]-4),color=color,fontsize=9,weight='bold')
        ax.set_xlim(0,seq.width);ax.set_ylim(seq.height,0);ax.set_title(f'{title}: source frame {frame.source_frame}');ax.axis('off')
    fig.suptitle('Calibrated epipolar lines in two frames of the same drive',fontsize=15)
    finish(fig,directory/'epipolar_geometry.png')
    fig=plt.figure(figsize=(10,6.5));ax=fig.add_subplot(111,projection='3d')
    for C,col in [(c['C1'],'#1F7A55'),(c['C2'],'#C15B32')]:
        ax.scatter(C[0],C[2],-C[1],s=60,c=col,marker='^')
        for xx in X[valid]:ax.plot([C[0],xx[0]],[C[2],xx[2]],[-C[1],-xx[1]],c=col,alpha=.18,lw=.7)
    ax.scatter(X[valid,0],X[valid,2],-X[valid,1],c=np.arange(valid.sum()),cmap='tab20',s=40)
    ax.set_xlabel('World X (m)');ax.set_ylabel('World Z (m)');ax.set_zlabel('Height = -world Y (m)');ax.view_init(26,-55)
    ax.set_title('Triangulated landmarks and the two viewing rays');finish(fig,directory/'triangulation_rays.png')
    cols=np.tile(np.array([[31,122,85]],np.uint8),(len(X),1))
    np.savez_compressed(directory/'sparse_cloud.npz',points=X[valid].astype(np.float32),colors=cols[valid],frame_index=np.zeros(valid.sum(),np.int32))
    np.save(directory/'poses.npy',seq.poses[[a,b]])
    write_json(directory/'calibration.json',{'fx':seq.K[0,0],'fy':seq.K[1,1],
               'cx':seq.K[0,2],'cy':seq.K[1,2],'width':seq.width,'height':seq.height,'baseline':seq.baseline})
    rng=np.random.default_rng(1729);noise=[]
    for sigma in [0.,.25,.5,1.,2.]:
        errors=[];valid_count=0
        for _ in range(20):
            x,v=geometry.triangulate_linear(c['pixels1']+rng.normal(0,sigma,c['pixels1'].shape),c['pixels2']+rng.normal(0,sigma,c['pixels2'].shape),c['P1'],c['P2'])
            errors.extend(np.linalg.norm(x[v]-c['points_world'][v],axis=1));valid_count+=int(v.sum())
        noise.append({'pixel_noise_std':sigma,'median_3d_error_m':float(np.median(errors)),'p90_3d_error_m':float(np.percentile(errors,90)),'valid_count':valid_count})
    fig,ax=plt.subplots(figsize=(8,3.8),layout='constrained')
    ax.plot([r['pixel_noise_std'] for r in noise],[r['median_3d_error_m'] for r in noise],'o-',label='Median',color='#1F7A55')
    ax.plot([r['pixel_noise_std'] for r in noise],[r['p90_3d_error_m'] for r in noise],'s--',label='90th percentile',color='#B46035')
    ax.set_xlabel('Added image-point noise, standard deviation (px)');ax.set_ylabel('3D point error (m)');ax.set_title('Triangulation sensitivity (20 deterministic noise draws)');ax.legend();ax.grid(alpha=.2)
    finish(fig,directory/'triangulation_noise.png');result['noise_experiment']=noise;write_json(directory/'geometry_metrics.json',result)
    with (directory/'geometry_metrics.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['metric','value']);w.writerows((k,v) for k,v in result.items() if isinstance(v,(int,float)))
    print('Geometry complete:',result['valid_triangulated'],'points;',result['triangulation_mean_3d_error_m'],'m mean error.',flush=True)
    return result

def write_window_summary(path,summary):
    """Provided: export the pooled raw/filtered rows used in the report."""
    with Path(path).open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['window','state','mae_px','coverage_percent','bad2_all_percent','mean_matching_seconds'])
        for row in summary:
            for state in ['raw','filtered']:
                metric=row[state]
                writer.writerow([row['window_size'],state,metric['mae_px'],metric['coverage_percent'],
                                 metric['bad2_all_percent'],row['mean_matching_seconds']])

def consistency_comparison(frame,prediction,seq,window,path):
    """Provided: show the same predicted disparity before and after masking."""
    fig,axs=plt.subplots(1,2,figsize=(13,3.4),layout='constrained')
    for ax,valid,title in zip(axs,[prediction['valid_left'],prediction['keep']],
                             ['Raw SSD','After left-right consistency']):
        ax.imshow(colorize(prediction['d_left'],0,seq.d_max,valid=valid))
        ax.set_title(title,fontsize=12);ax.axis('off')
    scale=plt.cm.ScalarMappable(norm=plt.Normalize(0,seq.d_max),cmap='turbo')
    bar=fig.colorbar(scale,ax=axs,orientation='horizontal',fraction=.07,pad=.04,shrink=.65,aspect=50)
    bar.set_label('Disparity (pixels) | Dark pixels: invalid or rejected',fontsize=10)
    fig.suptitle(f'Source frame {frame.source_frame} | Selected window {window} x {window}',fontsize=14)
    return finish(fig,path)

def experiment_run(seq,stereo,out):
    directory=Path(out)/'experiments';directory.mkdir(parents=True,exist_ok=True)
    rows=[]
    for i in seq.comparison_indices:
        frame=seq.load(i);mask,truth=evaluation_mask(frame,seq);outputs=[]
        for window in [5,9,15]:
            q=pair_prediction(frame,seq,window,stereo,out)
            raw=disparity_metrics(q['d_left'],q['valid_left'],truth,mask)
            filtered=disparity_metrics(q['d_left'],q['keep'],truth,mask)
            row={'frame_index':i,'source_frame':frame.source_frame,'window_size':window,'matching_seconds':float(q['matching_seconds']),'raw':raw,'filtered':filtered}
            rows.append(row);outputs.append({'disparity':q['d_left'],'valid':q['valid_left'],'window_size':window,'raw_metrics':raw})
        window_comparison(frame,outputs,seq,directory/f'window_comparison_{frame.source_frame:06d}.png')
    summary=[]
    for w in [5,9,15]:
        r=[a for a in rows if a['window_size']==w]
        summary.append({'window_size':w,'raw':pool_metrics([a['raw'] for a in r]),'filtered':pool_metrics([a['filtered'] for a in r]),'mean_matching_seconds':float(np.mean([a['matching_seconds'] for a in r]))})
    choice=min(summary,key=lambda a:a['raw']['bad2_all_percent'])['window_size']
    result={'rows':rows,'summary':summary,'chosen_window':choice,'selection_rule':'Lowest unfiltered Bad-2 over the two selection pairs, pooled by eligible pixels.'}
    write_json(directory/'window_metrics.json',result)
    write_window_summary(directory/'window_summary.csv',summary)
    with (directory/'window_metrics.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['frame','source_frame','window','state','coverage_percent','mae_px','bad2_all_percent','matching_seconds'])
        for r in rows:
            for state in ['raw','filtered']:
                m=r[state];writer.writerow([r['frame_index'],r['source_frame'],r['window_size'],state,m['coverage_percent'],m['mae_px'],m['bad2_all_percent'],r['matching_seconds']])
    fig,axs=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    for ax,key,label in zip(axs,['mae_px','coverage_percent','bad2_all_percent'],['MAE on retained pixels (px)','Retained coverage (%)','Bad-2 including missing (%)']):
        for state,col,style in [('raw','#8C9A91','o--'),('filtered','#1F7A55','s-')]:
            ax.plot([r['window_size'] for r in summary],[r[state][key] for r in summary],style,c=col,label=state)
        ax.set_xticks([5,9,15]);ax.set_xlabel('Window side (pixels)');ax.set_ylabel(label);ax.grid(alpha=.2)
    axs[0].legend();fig.suptitle('Error and coverage must be read together',fontsize=14);finish(fig,directory/'window_metrics.png')
    for i in seq.comparison_indices:
        frame=seq.load(i)
        prediction=pair_prediction(frame,seq,choice,stereo,out)
        consistency_comparison(frame,prediction,seq,choice,directory/f'consistency_comparison_{frame.source_frame:06d}.png')
    print('Experiments complete; chosen window',choice,flush=True)
    return result

def patch_diagnostic(frame,D,Dgt,mask,window,seq,path,failure=False):
    eligible=mask&np.isfinite(D)&(D>0)
    from scipy.ndimage import uniform_filter
    texture=uniform_filter(frame.left_gray**2,size=window)-uniform_filter(frame.left_gray,size=window)**2
    error=np.abs(D-Dgt)
    candidate=eligible&(texture>(1e-4 if not failure else 1e-6))
    if failure:candidate&=error>4
    else:candidate&=error<.75
    vv,uu=np.nonzero(candidate)
    if not len(uu):return None
    if failure:pick=np.argsort(error[vv,uu])[len(uu)//2]
    else:pick=np.argsort(texture[vv,uu])[int(.7*(len(uu)-1))]
    u,v=int(uu[pick]),int(vv[pick]);r=window//2
    left=frame.left_gray[v-r:v+r+1,u-r:u+r+1]
    cost=np.full(seq.d_max+1,np.nan)
    for d in range(seq.d_max+1):
        if u-d-r>=0 and u-d+r<seq.width:
            right=frame.right_gray[v-r:v+r+1,u-d-r:u-d+r+1]
            cost[d]=np.sum((left-right)**2)
    fig,axs=plt.subplots(1,3,figsize=(13,3.7),gridspec_kw={'width_ratios':[1.1,1.1,2]},layout='constrained')
    half=28
    for ax,img,cx,title in [(axs[0],frame.left,u,'Left neighborhood'),(axs[1],frame.right,u-int(D[v,u]),'Right at selected disparity')]:
        ax.imshow(img);ax.set_xlim(cx-half,cx+half);ax.set_ylim(v+half,v-half);ax.axhline(v,c='yellow',lw=.8);ax.axvline(cx,c='yellow',lw=.8);ax.set_title(title);ax.axis('off')
    axs[2].plot(np.arange(len(cost)),cost,c='#1F7A55');axs[2].axvline(D[v,u],c='#C06431',label=f'Chosen {D[v,u]:.0f} px');axs[2].axvline(Dgt[v,u],c='#4350A0',ls='--',label=f'Reference {Dgt[v,u]:.2f} px');axs[2].legend(fontsize=8);axs[2].set_xlabel('Candidate disparity (px)');axs[2].set_ylabel('Window SSD');axs[2].grid(alpha=.2)
    fig.suptitle(('A misleading minimum' if failure else 'How one block finds its match')+f' | pixel ({u}, {v})',fontsize=14)
    return finish(fig,path)

def map_run(seq,stereo,reconstruction,out,window,limit=None,reference_depth=False,method='ssd'):
    directory=Path(out)/('reference_depth_debug' if reference_depth else seq.id);directory.mkdir(parents=True,exist_ok=True)
    clouds=[];colors=[];indices=[];rawclouds=[];rawcolors=[];rawindices=[];refs=[];refcolors=[];refindices=[];frames=[];metrics=[]
    if limit is not None and limit < 1:
        raise ValueError('The frame limit must be positive.')
    total=min(len(seq),limit) if limit is not None else len(seq)
    geometric_support = None
    if method == 'zncc' and not reference_depth:
        from helpers import disparity_candidates
        first = seq.load(0)
        geometric_support = np.zeros(first.left_gray.shape, dtype=bool)
        for _, _, supported in disparity_candidates(first.right_gray,
                reference_side='left', d_min=0, d_max=seq.d_max,
                window_size=window, ref_valid=first.valid_left,
                other_valid=first.valid_right):
            geometric_support |= supported
    for i in range(total):
        f=seq.load(i);frame_dir=directory/'frames'/f'{i:06d}';frame_dir.mkdir(parents=True,exist_ok=True)
        if reference_depth:
            if f.depth is None:raise ValueError('Reference-depth debug is only available for the synthetic sequence.')
            dl=reference_disparity(f.depth,seq.K,seq.baseline);keep=np.isfinite(dl);rawvalid=keep
            q={'d_left':dl,'d_right':np.full_like(dl,np.nan),'valid_left':keep,'valid_right':np.zeros_like(keep),'keep':keep,'matching_seconds':np.array(0.)}
        else:
            q=pair_prediction(f,seq,window,stereo,out,method=method);dl=q['d_left'];keep=q['keep'];rawvalid=q['valid_left']
        gt=reference_disparity(f.depth,seq.K,seq.baseline) if f.depth is not None else None
        M=None;row={'frame_index':i,'source_frame':f.source_frame,'window_size':window,'matching_seconds':float(q['matching_seconds']),
                    'reference_depth_debug':reference_depth,
                    'image_support_pixels':int(rawvalid.sum()) if geometric_support is None else int(geometric_support.sum()),
                    'matcher_valid_pixels':int(rawvalid.sum()),'consistency_retained_pixels':int(keep.sum())}
        if gt is not None:
            M,gt=evaluation_mask(f,seq)
            row['raw']=disparity_metrics(dl,rawvalid,gt,M,depth_gt=f.depth,fx_baseline=seq.K[0,0]*seq.baseline)
            row['filtered']=disparity_metrics(dl,keep,gt,M,depth_gt=f.depth,fx_baseline=seq.K[0,0]*seq.baseline)
        Xc,pixels=reconstruction.disparity_to_points(dl,keep,seq.K,seq.baseline)
        Xc,pixels=select_map_points(Xc,pixels,f,seq.z_min,seq.z_max,stride=3)
        Xw=reconstruction.camera_to_world(Xc,f.pose);col=f.left[pixels[:,1],pixels[:,0]]
        clouds.append(Xw.astype(np.float32));colors.append(col);indices.append(np.full(len(Xw),i,np.int32))
        row['map_input_points']=len(Xw)
        if i==0:
            export_ply(directory/'local_cloud.ply',Xc,col)
            cloud_figure(Xc,col,np.eye(4)[None],directory/'local_cloud.png','One stereo pair: points in the left camera frame',frame='Camera')
        Xr,pr=reconstruction.disparity_to_points(dl,rawvalid,seq.K,seq.baseline)
        Xr,pr=select_map_points(Xr,pr,f,seq.z_min,seq.z_max,stride=3)
        rawclouds.append(reconstruction.camera_to_world(Xr,f.pose).astype(np.float32));rawcolors.append(f.left[pr[:,1],pr[:,0]]);rawindices.append(np.full(len(pr),i,np.int32))
        if gt is not None:
            Xg,pg=reconstruction.disparity_to_points(gt,np.isfinite(gt),seq.K,seq.baseline)
            Xg,pg=select_map_points(Xg,pg,f,seq.z_min,seq.z_max,stride=3)
            refs.append(reconstruction.camera_to_world(Xg,f.pose).astype(np.float32));refcolors.append(f.left[pg[:,1],pg[:,0]]);refindices.append(np.full(len(pg),i,np.int32))
        np.savez_compressed(frame_dir/'prediction.npz',**q)
        np.save(frame_dir/'disparity.npy',dl)
        np.save(frame_dir/'left_gray.npy',f.left_gray)
        np.save(frame_dir/'right_gray.npy',f.right_gray)
        images={'left':str((seq.root/f.entry['left']).resolve()),'right':str((seq.root/f.entry['right']).resolve())}
        images['raw_disparity']=save_color(frame_dir/'raw_disparity.png',dl,0,seq.d_max,valid=rawvalid)
        images['disparity']=save_color(frame_dir/'disparity.png',dl,0,seq.d_max,valid=keep)
        depth=np.full(dl.shape,np.nan,np.float32);validz=keep&np.isfinite(dl)&(dl>0);depth[validz]=seq.K[0,0]*seq.baseline/dl[validz]
        images['depth']=save_color(frame_dir/'depth.png',depth,seq.z_min,seq.z_max,cmap='magma_r',valid=validz)
        # Green retained, orange rejected, dark unsupported; all H x W.
        cm=np.zeros((*dl.shape,3),np.uint8)+np.array([22,29,28],np.uint8);cm[rawvalid]=[198,91,43];cm[keep]=[40,163,113]
        images['consistency']=save_image(frame_dir/'consistency.png',cm)
        if gt is not None:
            images['reference_disparity']=save_color(frame_dir/'reference_disparity.png',gt,0,seq.d_max,valid=M)
            images['error']=save_color(frame_dir/'error.png',np.abs(dl-gt),0,5,valid=M&rawvalid)
            np.save(frame_dir/'reference_disparity.npy',gt)
        view={'index':i,'source_frame':f.source_frame,'images':{k:str(Path(v).resolve()) for k,v in images.items()},
              'disparity_npy':str((frame_dir/'disparity.npy').resolve()),
              'left_gray_npy':str((frame_dir/'left_gray.npy').resolve()),
              'right_gray_npy':str((frame_dir/'right_gray.npy').resolve()),'metrics':row}
        if gt is not None:view['reference_disparity_npy']=str((frame_dir/'reference_disparity.npy').resolve())
        frames.append(view);metrics.append(row)
        if i in set(seq.comparison_indices+[0,total-1]):
            stereo_panel(f,dl,keep,gt,M,seq,directory/f'diagnostics_{i:06d}.png',row)
            if gt is not None and not reference_depth and method == 'ssd':
                error_depth_figure(dl,gt,M&keep,seq,directory/f'depth_error_{i:06d}.png')
                patch_diagnostic(f,dl,gt,M,window,seq,directory/f'matching_patch_{i:06d}.png')
                patch_diagnostic(f,dl,gt,M,window,seq,directory/f'matching_failure_{i:06d}.png',failure=True)
        print(f'{seq.id}: {i+1}/{total}, {float(q["matching_seconds"]):.3f} s matching, {len(Xw)} map points',flush=True)
    pts=np.concatenate(clouds);rgb=np.concatenate(colors);fi=np.concatenate(indices)
    np.savez_compressed(directory/'cloud.npz',points=pts,colors=rgb,frame_index=fi)
    np.savez_compressed(directory/'raw_cloud.npz',points=np.concatenate(rawclouds),colors=np.concatenate(rawcolors),frame_index=np.concatenate(rawindices))
    reduced,rc=voxel_downsample(pts,rgb,.15);export_ply(directory/'map.ply',reduced,rc)
    np.save(directory/'poses.npy',seq.poses[:total]);cloud_figure(reduced,rc,seq.poses[:total],directory/'map.png',seq.label+(' | reference-depth debug' if reference_depth else ' | '+method.upper()+' reconstruction'))
    write_json(directory/'camera_path.json',{
        'coordinate_system':'camera_x_right_y_down_z_forward',
        'label':seq.label+' | supplied camera path',
        'poses':seq.poses[:total],
        'source_frames':[frame['source_frame'] for frame in frames],
        'calibration':{'fx':seq.K[0,0],'fy':seq.K[1,1],'cx':seq.K[0,2],'cy':seq.K[1,2],
                       'width':seq.width,'height':seq.height}})
    reference_path=None
    if refs:
        gp=np.concatenate(refs);gc=np.concatenate(refcolors);gi=np.concatenate(refindices)
        reference_path=directory/'reference_cloud.npz';np.savez_compressed(reference_path,points=gp,colors=gc,frame_index=gi)
        gpr,gcr=voxel_downsample(gp,gc,.15);export_ply(directory/'reference_map.ply',gpr,gcr)
        cloud_figure(gpr,gcr,seq.poses[:total],directory/'reference_map.png',seq.label+' | reference-depth reconstruction')
    time_key='timestamp_s' if 'timestamp_s' in seq.frames[0] else 'nominal_timestamp_s'
    elapsed=float(seq.frames[total-1][time_key]-seq.frames[0][time_key]) if time_key in seq.frames[0] else None
    path_length=float(np.linalg.norm(np.diff(seq.poses[:total,:3,3],axis=0),axis=1).sum())
    summary={'id':seq.id,'label':seq.label,'pairs':total,'window_size':window,'d_max':seq.d_max,'baseline_m':seq.baseline,
             'source_frames':[frame['source_frame'] for frame in frames],
             'duration_s':elapsed,'time_basis':'recorded timestamps' if time_key=='timestamp_s' else 'nominal playback rate',
             'camera_path_length_m':path_length,
             'matching_total_seconds':sum(m['matching_seconds'] for m in metrics),'matching_mean_seconds':float(np.mean([m['matching_seconds'] for m in metrics])),
             'sampled_filtered_points':len(pts),'exported_voxel_points':len(reduced),'depth_range_m':[seq.z_min,seq.z_max],
             'source':'reference disparity debug' if reference_depth else 'submitted '+method.upper()+' implementation',
             'pose_source':'provided reference camera poses','method':method,'metrics':metrics}
    if refs:
        summary['aggregate_raw']=pool_metrics([m['raw'] for m in metrics]);summary['aggregate_filtered']=pool_metrics([m['filtered'] for m in metrics])
    write_json(directory/'summary.json',summary)
    with (directory/'frame_metrics.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['frame','source_frame','matching_seconds','state','coverage_percent','mae_px','bad2_all_percent','map_input_points'])
        for m in metrics:
            for state in (['raw','filtered'] if 'raw' in m else ['qualitative']):
                r=m.get(state,{});w.writerow([m['frame_index'],m['source_frame'],m['matching_seconds'],state,r.get('coverage_percent'),r.get('mae_px'),r.get('bad2_all_percent'),m['map_input_points']])
    initial_source=seq.meta.get('viewer_initial_source_frame',frames[0]['source_frame'])
    initial_index=next((j for j,frame in enumerate(frames) if frame['source_frame']==initial_source),0)
    viewer={'id':seq.id,'title':seq.label,'status':'complete','frames':frames,'cloud':str((directory/'cloud.npz').resolve()),
            'initial_frame':initial_index,'duration_s':elapsed,'camera_path_length_m':path_length,
            'map_ply':str((directory/'map.ply').resolve()),'poses_json':str((directory/'camera_path.json').resolve()),
            'raw_cloud':str((directory/'raw_cloud.npz').resolve()),'poses':str((directory/'poses.npy').resolve()),
            'valid_left_mask':str((seq.root/seq.meta['valid_left']).resolve()),
            'valid_right_mask':str((seq.root/seq.meta['valid_right']).resolve()),
            'calibration':{'fx':seq.K[0,0],'fy':seq.K[1,1],'cx':seq.K[0,2],'cy':seq.K[1,2],'baseline':seq.baseline,'width':seq.width,'height':seq.height},
            'description':seq.meta.get('static_mask_description','')+' Mapping uses estimated camera depth from 2 to 40 m. The camera trajectory is supplied.',
            'window_size':window,'d_max':seq.d_max,'metrics':[],
            'comparison_images':[{'title':p.stem.replace('_',' '),'path':str(p.resolve())} for p in sorted(directory.glob('*.png'))]}
    if reference_path:viewer['reference_cloud']=str(reference_path.resolve())
    if refs:
        viewer['metrics']=[{'state':state,**summary['aggregate_'+state]} for state in ['raw','filtered']]
    else:viewer['metrics']=[{'state':'real data: no dense reference labels','frames':total,'matching_mean_seconds':summary['matching_mean_seconds'],'map_points':len(reduced)}]
    viewer=portable_paths(viewer,Path(out).resolve())
    viewer['paths_relative_to']='parent results directory'
    write_json(directory/'viewer_sequence.json',viewer)
    return summary,viewer

def portable_paths(value,base):
    """Store generated asset paths relative to the results directory."""
    if isinstance(value,dict):return {k:portable_paths(v,base) for k,v in value.items()}
    if isinstance(value,list):return [portable_paths(v,base) for v in value]
    if isinstance(value,str) and os.path.isabs(value) and Path(value).exists():
        try:return Path(os.path.relpath(value,base)).as_posix()
        except ValueError:return value   # on another drive: keep the absolute path
    return value

def build_manifest(out):
    out = Path(out).resolve()
    seqs = []
    for name in ['vkitti', 'kitti']:
        path = out / name / 'viewer_sequence.json'
        zpath = out / 'zncc' / name / 'viewer_sequence.json'
        if not path.exists():
            if zpath.exists():
                # A standalone optional map can be viewed before an SSD map exists.
                scene = json.loads(zpath.read_text())
                for key in ['cloud', 'map_ply', 'poses', 'poses_json']:
                    if scene.get(key): scene[key] = 'zncc/' + scene[key]
                scene['title'] = scene['title'] + ' | ZNCC'
                scene['baseline_label'] = 'Integer ZNCC'
                scene['id'] = name
                seqs.append(scene)
            continue
        scene = json.loads(path.read_text())
        if zpath.exists():
            zsummary = json.loads((zpath.parent / 'summary.json').read_text())
            baseline = json.loads((path.parent / 'summary.json').read_text())
            zposes = np.load(zpath.parent / 'poses.npy')
            bposes = np.load(path.parent / 'poses.npy')
            if (zsummary['window_size'] == baseline['window_size'] and
                    zsummary['source_frames'] == baseline['source_frames'] and
                    np.array_equal(zposes, bposes)):
                metric_rows = []
                if name == 'vkitti':
                    for label, key, unit, digits in [
                        ('Disparity MAE on valid pixels', 'mae_px', 'px', 3),
                        ('Valid coverage', 'coverage_percent', '%', 2),
                        ('Bad > 2 px, including missing', 'bad2_all_percent', '%', 2)]:
                        metric_rows.append({'label': label, 'values': [baseline['aggregate_filtered'][key],
                                            zsummary['aggregate_filtered'][key]], 'unit': unit, 'digits': digits})
                note = ('Same fixed eligible reference pixels. MAE is on valid estimates; coverage and Bad > 2 px include the entire eligible set.'
                        if name == 'vkitti' else 'No dense reference depth is supplied for real KITTI; point counts are output diagnostics, not accuracy scores.')
                figures = []
                bonus = out / 'bonus/brightness_metrics.json'
                if name == 'vkitti' and bonus.exists():
                    figures = json.loads(bonus.read_text()).get('figures', [])
                scene['zncc'] = {
                    'map_ply': f'zncc/{name}/map.ply', 'label': 'ZNCC', 'title': 'SSD vs ZNCC',
                    'columns': ['Integer SSD', 'Integer ZNCC'],
                    'method': 'Same integer search, window, left-right check and map settings.',
                    'metrics': {'scope_label': 'Full clip after left-right consistency',
                                'comparison_note': 'Only the matching cost changes.',
                                'evaluation_note': note, 'rows': metric_rows},
                    'map_metrics': {'scope_label': 'Full accumulated maps', 'rows': [
                        {'label': 'Stereo pairs', 'values': [baseline['pairs'], zsummary['pairs']], 'digits': 0},
                        {'label': 'Voxel map points', 'values': [baseline['exported_voxel_points'],
                                                                zsummary['exported_voxel_points']], 'digits': 0}]},
                    'figures': figures}
            else:
                print(f'ZNCC overlay for {name} needs the same window and source frames as SSD; use --window 9 for both.', flush=True)
        seqs.append(scene)
    manifest = {'title': 'Assignment 3 | Stereo to a 3D map',
                'description': 'Predicted maps with supplied camera paths.', 'sequences': seqs}
    manifest = portable_paths(manifest, out)
    write_json(out / 'viewer_manifest.json', manifest)
    return manifest


def build_map_viewers(out):
    """Build the offline viewer from the user's own predicted maps."""
    out = Path(out)
    builder = Path(__file__).resolve().parent / 'viewer/build_viewer.py'
    if not builder.is_file():
        raise FileNotFoundError('Keep the supplied code/_provided/viewer/ folder with the assignment.')
    spec = importlib.util.spec_from_file_location('assignment3_map_viewer_builder', builder)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.build_viewer(out / 'viewer_manifest.json', out / 'Map_Viewer.html', max_points=1_000_000)
    (out / 'Assignment3_Results.html').write_text(
        '<!doctype html><html><meta charset="utf-8"><meta http-equiv="refresh" content="0;url=Map_Viewer.html">'
        '<title>Assignment 3 maps</title><a href="Map_Viewer.html">Open Map Viewer</a></html>')


def main():
    for stream in (sys.stdout,sys.stderr):
        if hasattr(stream,'reconfigure'):stream.reconfigure(errors='backslashreplace')
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode',choices=['preview','geometry','experiments','map','bonus','all'])
    ap.add_argument('--data',type=Path,default=ROOT/'data');ap.add_argument('--output',type=Path,default=ROOT/'results')
    ap.add_argument('--module-dir',type=Path,default=Path(__file__).resolve().parents[1])
    ap.add_argument('--sequence',choices=['all','vkitti','kitti'],default='all')
    ap.add_argument('--window',default='auto');ap.add_argument('--max-frames','--frame-limit',dest='frame_limit',type=int,
                    help='Use only the first N pairs for a quick debug map; omit for the complete clip')
    ap.add_argument('--reference-depth',action='store_true')
    ap.add_argument('--method',choices=['ssd','zncc'],default='ssd',help='Map matcher; ZNCC requires only the optional bonus cost')
    args=ap.parse_args();args.output=args.output.resolve();args.output.mkdir(parents=True,exist_ok=True)
    if args.frame_limit is not None and args.frame_limit < 1:ap.error('--max-frames must be positive')
    if args.window!='auto' and not (args.window.isdigit() and int(args.window)%2==1):
        ap.error('--window must be auto or a positive odd number, such as 9')
    if args.method == 'zncc' and args.mode != 'map':ap.error('--method zncc is only used with map; run bonus already compares both methods')
    if args.method == 'zncc' and args.reference_depth:ap.error('--method zncc cannot be combined with --reference-depth')
    if args.method == 'zncc' and args.window != '9':ap.error('For the controlled optional map comparison, use --method zncc --window 9')
    sequences=[Sequence(args.data/name) for name in ['vkitti','kitti'] if (args.data/name/'sequence.json').exists() and args.sequence in ['all',name]]
    if not sequences:raise SystemExit('No prepared sequence.json files found under --data.')
    vk=next((s for s in sequences if s.id=='vkitti'),None)
    if args.mode=='preview':preview(sequences,args.output);return
    geometry,stereo,reconstruction=core_modules(args.module_dir)
    if args.mode in ['all','geometry']:
        if vk is None:raise SystemExit('Geometry uses the prepared Virtual KITTI sequence.')
        geometry_run(vk,geometry,args.output)
    exp=None
    if args.mode in ['all','experiments']:
        if vk is None:raise SystemExit('Quantitative experiments use Virtual KITTI.')
        exp=experiment_run(vk,stereo,args.output)
    if args.window=='auto':
        fp=args.output/'experiments/window_metrics.json'
        if args.mode == 'map' and not fp.exists() and not args.reference_depth:
            ap.error(f'--window auto needs {fp}. Run experiments with the same --output first, '
                     'or give an explicit --window for a quick test')
        window=(exp or (json.loads(fp.read_text()) if fp.exists() else {})).get('chosen_window',9)
    else:window=int(args.window)
    if args.mode=='all':preview(sequences,args.output)
    if args.mode in ['all','map']:
        for seq in sequences:
            if args.reference_depth and seq.id!='vkitti':continue
            map_output = args.output / 'zncc' if args.method == 'zncc' else args.output
            map_run(seq,stereo,reconstruction,map_output,window,args.frame_limit,args.reference_depth,args.method)
    if args.mode=='bonus':
        if vk is None:raise SystemExit('Bonus exposure experiment uses Virtual KITTI.')
        from .bonus_experiment import run_bonus
        run_bonus(vk,stereo,args.output,pair_prediction)
    build_manifest(args.output)
    if args.mode in ['all','map','bonus'] and not args.reference_depth:
        if (args.output/'viewer_manifest.json').exists() and json.loads((args.output/'viewer_manifest.json').read_text())['sequences']:
            build_map_viewers(args.output)
    print('Done. Outputs:',args.output,flush=True)

if __name__=='__main__':main()
