#!/usr/bin/env python3
"""Document-requested YCB-V 50--59 SAM-mask selector experiment.

Masks are generated on demand with SAM ViT-H.  The prompt is the 2-D box of
the preserved initial pose rendered from the observation-derived proxy mesh;
no test GT mask or test GT box is read.  The script is restartable per scene.
"""
import argparse, csv, json, math, os, subprocess, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
import trimesh

ROOT=Path('/private'); UNOP=ROOT/'UNOPose'; FP=ROOT/'FoundationPose'; CNOS=FP/'third_party/cnos'
sys.path[:0]=[str(FP),str(CNOS)]
from Utils import make_mesh_tensors,nvdiffrast_render,set_seed
from datareader import get_bop_reader
import nvdiffrast.torch as dr
from segment_anything import sam_model_registry, SamPredictor

W=np.asarray((-.124870,.241,.289090,-.059660,.011560,.048320,.041380,-.089660))
CHECKPOINT=FP/'cnos_work/pretrained/segment-anything/sam_vit_h_4b8939.pth'

def paths(scene):
 if scene==50: root=UNOP/'output/scene50_unopose_full_fake_proxy_bpa_rerun'; c=root/'candidates_fp_refiner_full'
 elif scene<=54: root=UNOP/f'output/scene51_54_unopose_full_fake_proxy_bpa_rerun/scene{scene}'; c=root/'candidates_fp_refiner_full'
 else: root=UNOP/f'output/scene55_59_unopose_full_fake_proxy_bpa_rerun/scene{scene}'; c=root/'candidates_fp_refiner_full'
 meta=json.loads((c/'candidate_refine_meta.json').read_text())
 return c,Path(meta['targets_json']),Path(meta['cad_root']),meta['cad_mesh_rel']

def krow(r): return (int(r['scene_id']),int(r['im_id']),int(r['obj_id']))
def load_cands(p):
 d=defaultdict(list)
 with open(p,newline='') as f:
  fields=csv.DictReader(f).fieldnames; f.seek(0); rd=csv.DictReader(f)
  for r in rd:
   T=np.eye(4,dtype=np.float32);T[:3,:3]=np.fromstring(r['R'],sep=' ',dtype=np.float32).reshape(3,3);T[:3,3]=np.fromstring(r['t'],sep=' ',dtype=np.float32)/1000;d[krow(r)].append((r,T))
 return dict(d),fields
def rle(mask):
 a=np.asarray(mask,dtype=np.uint8).reshape(-1,order='F'); out=[]; prev=0; count=0
 for x in a:
  if x==prev: count+=1
  else: out.append(count);count=1;prev=x
 out.append(count);return {'size':[int(mask.shape[0]),int(mask.shape[1])],'counts':out}
def decode_rle(obj):
 size=obj['size']; counts=obj['counts']; total=int(size[0])*int(size[1]); a=np.zeros(total,dtype=np.uint8); pos=0; val=0
 for n in counts:
  n=int(n); a[pos:min(total,pos+n)]=val; pos+=n; val=1-val
 return a.reshape((int(size[0]),int(size[1])),order='F').astype(bool)
def load_pred_masks(root, scene):
 out={}
 d=Path(root)/f'scene{scene}'/'per_image'
 for p in sorted(d.glob('*.json')):
  try: rows=json.loads(p.read_text())
  except Exception: continue
  for x in rows:
   key=(int(x['scene_id']),int(x['image_id']),int(x['category_id']))
   out[key]=(decode_rle(x['segmentation']),float(x.get('score',-1)))
 return out
def norm(v):
 v=np.asarray(v,float);good=np.isfinite(v)
 if not good.any():return np.zeros_like(v)
 x=v.copy();x[~good]=x[good].min();lo,hi=x.min(),x.max();return np.zeros_like(x) if hi<=lo else (x-lo)/(hi-lo)
def features(rows):
 raw=[[x['mask_iou']for x in rows],[x['mask_recall']for x in rows],[x['mask_precision']for x in rows],[x['depth_inlier_frac']for x in rows],[x['depth_coverage']for x in rows],[-x['depth_mae']for x in rows],[x['fp_score']for x in rows],[-abs(math.log(x['render_area']/x['mask_area'])) if x['render_area'] and x['mask_area'] else -math.inf for x in rows]]
 return sum(w*norm(v) for w,v in zip(W,raw))
def render(K,H,Wd,poses,glctx,mesh,tensors):
 b=torch.as_tensor(poses,dtype=torch.float32,device='cuda');_,z,_=nvdiffrast_render(K=K,H=H,W=Wd,ob_in_cams=b,glctx=glctx,mesh=mesh,mesh_tensors=tensors,output_size=np.asarray([H,Wd]),extra={});return z.detach().cpu().numpy()
def bbox(mask,H,Wd):
 y,x=np.nonzero(mask)
 if len(x)==0:return None
 return np.array([max(0,x.min()-4),max(0,y.min()-4),min(Wd-1,x.max()+4),min(H-1,y.max()+4)],dtype=np.float32)
def metric(z,mask,obs,row):
 rm=z>.001; inter=rm&mask; union=rm|mask; valid=rm&mask&(obs>.001)
 if valid.any():
  diff=np.abs(z[valid]-obs[valid]); inn=diff<.01; mae=float(diff.mean()); inf=float(inn.mean());cov=float(inn.sum()/mask.sum()) if mask.sum() else 0
 else:mae,inf,cov=math.inf,0.,0.
 return {'mask_iou':float(inter.sum()/union.sum())if union.sum()else 0.,'mask_recall':float(inter.sum()/mask.sum())if mask.sum()else 0.,'mask_precision':float(inter.sum()/rm.sum())if rm.sum()else 0.,'depth_mae':mae,'depth_inlier_frac':inf,'depth_coverage':cov,'render_area':int(rm.sum()),'mask_area':int(mask.sum()),'fp_score':float(row['score'])}
def writecsv(path,fields,rows):
 with open(path,'w',newline='')as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--scene',type=int,required=True);ap.add_argument('--out-root',type=Path,required=True);ap.add_argument('--limit',type=int);ap.add_argument('--skip-eval',action='store_true');ap.add_argument('--sam-dir',type=Path);a=ap.parse_args()
 if not CHECKPOINT.exists():raise FileNotFoundError(CHECKPOINT)
 cdir,targets,cadroot,rel=paths(a.scene); groups,fields=load_cands(cdir/'all_candidates_ycbv-test.csv'); ts=[(int(x['scene_id']),int(x['im_id']),int(x['obj_id'])) for x in json.loads(targets.read_text())];ts=ts[:a.limit]if a.limit else ts
 if any(len(groups[x])!=20 for x in ts):raise RuntimeError('candidate pool is not 20 per target')
 out=a.out_root/f'scene{a.scene}';out.mkdir(parents=True,exist_ok=True);done=out/'done.json'
 if done.exists():print('already complete',out);return
 os.environ['YCB_VIDEO_DIR']=str(UNOP/'datasets/BOP_DATASETS/ycbv');os.environ['BOP_DIR']=str(UNOP/'datasets/BOP_DATASETS');set_seed(0);torch.cuda.set_device(0);ctx=dr.RasterizeCudaContext()
 pred_masks=load_pred_masks(a.sam_dir,a.scene) if a.sam_dir else None
 if pred_masks is not None: print(f'loaded predicted masks: {len(pred_masks)}',flush=True)
 else:
  sam=sam_model_registry['vit_h'](checkpoint=str(CHECKPOINT));sam.to('cuda');predictor=SamPredictor(sam)
 readers={}; meshes={}; masks=[]; metrics=[]; selected={n:[]for n in ('single','samsil','samfull','gtfull','gtsil')}; diag=[]
 for n,key in enumerate(ts,1):
  sid,iid,oid=key;rd=readers.setdefault(sid,get_bop_reader(str(FP/'datasets/ycbv/test'/f'{sid:06d}')));frame=rd.id_strs.index(f'{iid:06d}');obs=rd.get_depth(frame);rgb=rd.get_color(frame);K=rd.get_K(frame).astype(np.float32);H,Wd=obs.shape
  if oid not in meshes:
   m=trimesh.load(cadroot/f'ob_{oid:07d}'/rel,process=False);meshes[oid]=(m,make_mesh_tensors(m))
  m,tens=meshes[oid];poses=np.stack([x[1]for x in groups[key]]);z=render(K,H,Wd,poses,ctx,m,tens);box=bbox(z[0]>.001,H,Wd);mask=np.zeros((H,Wd),bool);score=-1.
  if pred_masks is not None:
   if key in pred_masks: mask,score=pred_masks[key]
  elif box is not None:
   predictor.set_image(rgb);pm,ps,_=predictor.predict(box=box,multimask_output=True);j=int(np.argmax(ps));mask=pm[j].astype(bool);score=float(ps[j])
  masks.append({'scene_id':sid,'image_id':iid,'category_id':oid,'score':score,'bbox':box.tolist()if box is not None else None,'segmentation':rle(mask),'prompt':'proxy_rendered_initial_pose_box'})
  sm=[metric(q,mask,obs,row)for q,(row,_) in zip(z,groups[key])];gtmask=rd.get_mask(frame,oid,type='mask_visib').astype(bool);gm=[metric(q,gtmask,obs,row)for q,(row,_) in zip(z,groups[key])]
  ss=features(sm);gs=features(gm);sil=np.asarray([x['mask_iou']+x['mask_recall']+x['mask_precision']for x in sm]);gsi=np.asarray([x['mask_iou']+x['mask_recall']+x['mask_precision']for x in gm])
  ix={'single':1,'samsil':int(np.argmax(sil))if mask.any()else 0,'samfull':int(np.argmax(ss))if mask.any()else 0,'gtfull':int(np.argmax(gs)),'gtsil':int(np.argmax(gsi))}
  for name,i in ix.items():selected[name].append(groups[key][i][0])
  for i,x in enumerate(sm):metrics.append({'scene_id':sid,'im_id':iid,'obj_id':oid,'cand_idx':i,'mask_source':'sam',**x,'wgcs_score':float(ss[i]),'silhouette_score':float(sil[i])})
  diag.append({'scene_id':sid,'im_id':iid,'obj_id':oid,'sam_available':int(mask.any()),'sam_score':score,**{f'{q}_idx':v for q,v in ix.items()}})
  if n%10==0:print(f'{a.scene} {n}/{len(ts)}',flush=True)
 writecsv(out/'sam_masks.json',['scene_id','image_id','category_id','score','bbox','segmentation','prompt'],masks);writecsv(out/'sam_metrics.csv',list(metrics[0]),metrics);writecsv(out/'selection.csv',list(diag[0]),diag)
 for name,rows in selected.items():writecsv(out/f'{name}{a.scene}_ycbv-test.csv',fields,rows)
 meta={'scene':a.scene,'targets':len(ts),'checkpoint':str(CHECKPOINT),'sam_model':'ViT-H','prompt':'proxy mesh rendered at preserved UNOPose initial pose; 4-pixel padded box; choose highest SAM predicted-IoU mask','no_test_gt_for_sam':True,'empty_mask_fallback':'candidate 0','methods':list(selected),'limit':a.limit};done.write_text(json.dumps(meta,indent=2)+'\n');print(json.dumps(meta,indent=2))
 if not a.skip_eval:
  env=os.environ.copy();env.update({'BOP_PATH':str(UNOP/'datasets/BOP_DATASETS'),'LD_LIBRARY_PATH':'/usr/lib/x86_64-linux-gnu:'+str(ROOT/'osmesa_runtime/root/usr/lib/x86_64-linux-gnu'),'PYTHONPATH':':'.join([str(ROOT/'bop_renderer/build_pybind303_cpp14'),str(UNOP/'third_party/bop_toolkit'),str(UNOP)])})
  for name in selected:subprocess.run([str(ROOT/'conda_envs/foundationpose/bin/python'),str(UNOP/'third_party/bop_toolkit/scripts/eval_bop19_pose.py'),'--renderer_type=cpp',f'--result_filenames={name}{a.scene}_ycbv-test.csv',f'--results_path={out}',f'--eval_path={out/"eval"}',f'--targets_filename={targets}','--num_workers=1'],check=True,env=env)
if __name__=='__main__':main()
