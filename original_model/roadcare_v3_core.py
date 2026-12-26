"""RoadCare_V3 baseline core: segmentation + pixel-wise depth only."""
import math, random, re
from pathlib import Path
import cv2, numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from torch.utils.data import Dataset
from transformers import SegformerForSemanticSegmentation

MEAN=[0.485,0.456,0.406]
STD=[0.229,0.224,0.225]
DEPTH_MIN_CM=1.0
DEPTH_MAX_CM=120.0
DEPTH_RANGE_CM=DEPTH_MAX_CM-DEPTH_MIN_CM
NUM_CLASSES=2
ID2LABEL={0:"background",1:"pothole"}
LABEL2ID={"background":0,"pothole":1}

def seed_everything(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def normalized_to_cm(x):
    return x*DEPTH_RANGE_CM+DEPTH_MIN_CM

def safe_mean(vals):
    vals=np.asarray(vals,dtype=np.float32); vals=vals[np.isfinite(vals)]
    return float(np.mean(vals)) if len(vals) else float('nan')

def resolve_data_dir(data_dir):
    p=Path(data_dir).expanduser().resolve()
    if not p.exists(): raise FileNotFoundError(f"Data directory does not exist: {p}")
    if (p/'images').exists() and (p/'depths').exists() and (p/'labels').exists(): return p
    for c in [p]+[x for x in p.rglob('*') if x.is_dir()]:
        if (c/'images').exists() and (c/'depths').exists() and (c/'labels').exists(): return c
    raise RuntimeError('Could not find images/, depths/, labels/ folders.')

def key_from_filename(path):
    m=re.match(r"(\d{8}_\d{6})", path.name)
    return m.group(1) if m else path.stem

def build_file_map(dataset_dir):
    img_dir=dataset_dir/'images'; depth_dir=dataset_dir/'depths'; label_dir=dataset_dir/'labels'
    images={}
    for ext in ['*.jpg','*.jpeg','*.png','*.bmp','*.tif','*.tiff']:
        for f in img_dir.glob(ext): images[key_from_filename(f)]=str(f)
    depths={key_from_filename(f):str(f) for f in depth_dir.glob('*.npy')}
    labels={key_from_filename(f):str(f) for f in label_dir.glob('*.txt')}
    common=sorted(set(images)&set(depths)&set(labels))
    if not common: raise RuntimeError('No matching RGB/depth/label triplets found.')
    out=[{'key':k,'img':images[k],'depth':depths[k],'label':labels[k]} for k in common]
    print(f'Found {len(out)} matched image-depth-label triplets.')
    return out

def split_file_map(file_map, train_split=0.70, val_split=0.15, seed=42):
    rng=np.random.default_rng(seed); idx=rng.permutation(len(file_map)).tolist()
    n=len(idx); ntr=math.floor(n*train_split); nval=math.floor(n*val_split)
    return [file_map[i] for i in idx[:ntr]], [file_map[i] for i in idx[ntr:ntr+nval]], [file_map[i] for i in idx[ntr+nval:]]

def load_depth_normalized_and_valid(path):
    d=np.load(path).astype(np.float32)/10.0  # dataset mm -> cm
    valid=np.isfinite(d)&(d>=DEPTH_MIN_CM)&(d<=DEPTH_MAX_CM)
    dn=np.zeros_like(d,dtype=np.float32)
    dn[valid]=(d[valid]-DEPTH_MIN_CM)/DEPTH_RANGE_CM
    return np.clip(dn,0,1).astype(np.float32), valid.astype(np.uint8)

def yolo_label_to_mask(label_path,h,w):
    mask=np.zeros((h,w),dtype=np.uint8)
    lp=Path(label_path)
    if not lp.exists(): return mask
    with open(lp,'r',encoding='utf-8') as f:
        for line in f:
            parts=line.strip().split()
            if len(parts)<5: continue
            vals=[float(x) for x in parts]; coords=vals[1:]
            if len(coords)==4:
                xc,yc,bw,bh=coords
                x1=int((xc-bw/2)*w); y1=int((yc-bh/2)*h); x2=int((xc+bw/2)*w); y2=int((yc+bh/2)*h)
                x1,y1=max(0,x1),max(0,y1); x2,y2=min(w-1,x2),min(h-1,y2)
                cv2.rectangle(mask,(x1,y1),(x2,y2),1,-1); continue
            pts=[]
            for i in range(0,len(coords)-1,2): pts.append((int(coords[i]*w),int(coords[i+1]*h)))
            if len(pts)>=3: cv2.fillPoly(mask,[np.array(pts,dtype=np.int32)],1)
    return mask

class PotholeRGBDDataset(Dataset):
    def __init__(self,file_map,img_size=352,train=False): self.file_map=file_map; self.img_size=img_size; self.train=train
    def __len__(self): return len(self.file_map)
    def __getitem__(self,idx):
        it=self.file_map[idx]
        bgr=cv2.imread(it['img'],cv2.IMREAD_COLOR)
        if bgr is None: raise RuntimeError(f"Could not read image: {it['img']}")
        img=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB); h,w=img.shape[:2]
        depth,valid=load_depth_normalized_and_valid(it['depth'])
        if depth.shape!=(h,w):
            depth=cv2.resize(depth,(w,h),interpolation=cv2.INTER_LINEAR)
            valid=cv2.resize(valid,(w,h),interpolation=cv2.INTER_NEAREST)
        mask=yolo_label_to_mask(it['label'],h,w)
        size=(self.img_size,self.img_size)
        img=cv2.resize(img,size,interpolation=cv2.INTER_LINEAR)
        mask=cv2.resize(mask,size,interpolation=cv2.INTER_NEAREST)
        depth=cv2.resize(depth,size,interpolation=cv2.INTER_LINEAR)
        valid=cv2.resize(valid,size,interpolation=cv2.INTER_NEAREST)
        if self.train and random.random()<0.5:
            img=cv2.flip(img,1).copy(); mask=cv2.flip(mask,1).copy(); depth=cv2.flip(depth,1).copy(); valid=cv2.flip(valid,1).copy()
        img_t=TF.normalize(TF.to_tensor(Image.fromarray(img)), MEAN, STD)
        return img_t, torch.from_numpy(mask.astype(np.int64)), torch.from_numpy(depth.astype(np.float32)), torch.from_numpy(valid.astype(np.uint8)).bool(), it['key']

class LowParamDepthHead(nn.Module):
    def __init__(self,in_channels=(32,64,160,256),embed_dim=48,img_size=352):
        super().__init__(); self.img_size=img_size
        self.proj=nn.ModuleList([nn.Sequential(nn.Conv2d(c,embed_dim,1,bias=False),nn.GroupNorm(4,embed_dim),nn.GELU()) for c in in_channels])
        fc=embed_dim*len(in_channels)
        self.fuse=nn.Sequential(nn.Conv2d(fc,fc,3,padding=1,groups=fc,bias=False),nn.GroupNorm(8,fc),nn.GELU(),nn.Conv2d(fc,embed_dim,1,bias=False),nn.GroupNorm(4,embed_dim),nn.GELU(),nn.Conv2d(embed_dim,1,1),nn.Sigmoid())
    def forward(self,hs):
        target=hs[0].shape[2:]; feats=[]
        for i,h in enumerate(hs):
            x=self.proj[i](h)
            if x.shape[2:]!=target: x=F.interpolate(x,size=target,mode='bilinear',align_corners=False)
            feats.append(x)
        x=self.fuse(torch.cat(feats,dim=1))
        return F.interpolate(x,size=(self.img_size,self.img_size),mode='bilinear',align_corners=False).squeeze(1)

class RoadCareV3BaselineModel(nn.Module):
    def __init__(self,img_size=352,depth_embed_dim=48):
        super().__init__(); self.img_size=img_size
        self.seg_model=SegformerForSemanticSegmentation.from_pretrained('nvidia/segformer-b0-finetuned-ade-512-512',num_labels=NUM_CLASSES,id2label=ID2LABEL,label2id=LABEL2ID,ignore_mismatched_sizes=True)
        self.depth_head=LowParamDepthHead(tuple(self.seg_model.config.hidden_sizes),depth_embed_dim,img_size)
    def forward(self,pixel_values):
        out=self.seg_model(pixel_values=pixel_values,output_hidden_states=True,return_dict=True)
        seg=F.interpolate(out.logits,size=(self.img_size,self.img_size),mode='bilinear',align_corners=False)
        dep=self.depth_head(list(out.hidden_states))
        return seg,dep

class DiceLoss(nn.Module):
    def __init__(self,smooth=1e-6): super().__init__(); self.smooth=smooth
    def forward(self,logits,targets):
        p=torch.softmax(logits,dim=1)[:,1]; t=(targets==1).float()
        inter=(p*t).sum(dim=(1,2)); union=p.sum(dim=(1,2))+t.sum(dim=(1,2))
        return 1-((2*inter+self.smooth)/(union+self.smooth)).mean()

class BaselineSegDepthLoss(nn.Module):
    def __init__(self,seg_weight=1.0,depth_weight=2.0):
        super().__init__(); self.seg_weight=seg_weight; self.depth_weight=depth_weight; self.ce=nn.CrossEntropyLoss(); self.dice=DiceLoss()
    def forward(self,seg_logits,depth_pred,seg_gt,depth_gt,depth_valid):
        seg_loss=0.5*self.ce(seg_logits,seg_gt)+0.5*self.dice(seg_logits,seg_gt)
        valid=(seg_gt==1)&depth_valid&(depth_gt>0)
        depth_loss=F.smooth_l1_loss(depth_pred[valid],depth_gt[valid],beta=0.05) if valid.sum()>0 else depth_pred.sum()*0.0
        total=self.seg_weight*seg_loss+self.depth_weight*depth_loss
        return {'total':total,'seg':seg_loss,'depth':depth_loss}

@torch.no_grad()
def compute_batch_metrics(seg_logits,depth_pred,seg_gt,depth_gt,depth_valid):
    pred=torch.argmax(seg_logits,dim=1)
    tp=((pred==1)&(seg_gt==1)).sum().float(); tn=((pred==0)&(seg_gt==0)).sum().float(); fp=((pred==1)&(seg_gt==0)).sum().float(); fn=((pred==0)&(seg_gt==1)).sum().float()
    pixacc=((tp+tn)/(tp+tn+fp+fn+1e-6)).item(); prec=(tp/(tp+fp+1e-6)).item(); rec=(tp/(tp+fn+1e-6)).item(); spec=(tn/(tn+fp+1e-6)).item(); f1=(2*prec*rec)/(prec+rec+1e-6)
    union=((pred==1)|(seg_gt==1)).sum().float(); iou=(tp/(union+1e-6)).item(); dice=((2*tp)/((pred==1).sum().float()+(seg_gt==1).sum().float()+1e-6)).item()
    maes=[]; rmses=[]; w5=[]; w10=[]; w20=[]
    for b in range(depth_pred.shape[0]):
        v=(seg_gt[b]==1)&depth_valid[b]&(depth_gt[b]>0)
        if v.sum()<1: continue
        err=torch.abs(normalized_to_cm(depth_pred[b][v])-normalized_to_cm(depth_gt[b][v]))
        maes.append(err.mean()); rmses.append(torch.sqrt((err**2).mean())); w5.append((err<=5).float().mean()); w10.append((err<=10).float().mean()); w20.append((err<=20).float().mean())
    def m(xs): return torch.stack(xs).mean().item() if xs else 0.0
    return {'pixel_acc':pixacc,'precision':prec,'recall':rec,'specificity':spec,'f1':f1,'iou':iou,'dice':dice,'depth_mae_cm':m(maes),'depth_rmse_cm':m(rmses),'depth_within_5cm':m(w5),'depth_within_10cm':m(w10),'depth_within_20cm':m(w20)}
