from __future__ import annotations
from dataclasses import dataclass
import cv2, numpy as np

FEATURE_NAMES = [
    "top_area_frac","top_support_width_frac","top_support_height_frac","top_fill_ratio",
    "top_centroid_dx","top_centroid_dy","front_height_frac","front_width_frac",
    "front_slenderness","front_base_width_frac","front_top_width_frac",
    "front_centroid_dx","front_tilt","front_top_heaviness",
]

@dataclass(frozen=True)
class GeometryReasoningConfig:
    min_component_area_ratio: float = 0.002

def _fg(rgb, cfg):
    gray = cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    hsv  = cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    sat, val = hsv[:,:,1], hsv[:,:,2]
    mask = ((sat>np.percentile(sat,60))|(gray<np.percentile(gray,45))|(val<np.percentile(val,35))).astype(np.uint8)*255
    mask = cv2.morphologyEx(mask,cv2.MORPH_OPEN, np.ones((3,3),np.uint8))
    mask = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8),iterations=2)
    n,labels,stats,_ = cv2.connectedComponentsWithStats(mask,8)
    if n<=1: return (mask>0).astype(np.uint8)
    h,w = gray.shape; min_a = int(cfg.min_component_area_ratio*h*w)
    best,best_a = 1,0
    for i in range(1,n):
        x,y,ww,hh,a = stats[i]
        if a>=min_a and ww>=8 and hh>=8 and a<0.995*h*w and a>best_a:
            best,best_a=i,a
    return (labels==best).astype(np.uint8)

def _bbox(mask):
    ys,xs = np.where(mask>0); h,w = mask.shape
    return (0,0,w-1,h-1) if not len(xs) else (int(xs.min()),int(ys.min()),int(xs.max()),int(ys.max()))

def _band(mask,y1,y2):
    b = mask[max(0,y1):max(y1+1,y2),:]
    ys,xs = np.where(b>0)
    if not len(xs): return 0.,0.
    return float(xs.max()-xs.min()+1)/mask.shape[1], float(xs.mean()/max(mask.shape[1]-1,1))

def extract_geometry_features(front_rgb, top_rgb, cfg=None):
    if cfg is None: cfg = GeometryReasoningConfig()
    tm = _fg(top_rgb,cfg); fm = _fg(front_rgb,cfg)
    th,tw = tm.shape; fh,fw = fm.shape
    tx1,ty1,tx2,ty2 = _bbox(tm); fx1,fy1,fx2,fy2 = _bbox(fm)
    top_area = float(tm.mean())
    bbox_a = max(1.,(tx2-tx1+1.)*(ty2-ty1+1.))
    tys,txs = np.where(tm>0); fys,fxs = np.where(fm>0)
    bh = max(fy2-fy1+1,1)
    tw_frac,th_frac = float((tx2-tx1+1)/max(tw,1)), float((ty2-ty1+1)/max(th,1))
    top_cw,top_cc = _band(fm,fy1,fy1+max(1,int(round(0.25*bh))))
    base_cw,base_cc = _band(fm,fy2-max(1,int(round(0.20*bh)))+1,fy2+1)
    mid = fy1+bh//2
    tp = float(fm[fy1:mid,:].sum()); bp = float(fm[mid:fy2+1,:].sum())
    return {
        "top_area_frac": top_area,
        "top_support_width_frac": tw_frac,
        "top_support_height_frac": th_frac,
        "top_fill_ratio": float(tm.sum()/bbox_a),
        "top_centroid_dx": float((txs.mean()/max(tw-1,1)-0.5)*2) if len(txs) else 0.,
        "top_centroid_dy": float((tys.mean()/max(th-1,1)-0.5)*2) if len(tys) else 0.,
        "front_height_frac": float((fy2-fy1+1)/max(fh,1)),
        "front_width_frac": float((fx2-fx1+1)/max(fw,1)),
        "front_slenderness": float((fy2-fy1+1)/max(fx2-fx1+1,1)),
        "front_base_width_frac": base_cw,
        "front_top_width_frac": top_cw,
        "front_centroid_dx": float((fxs.mean()/max(fw-1,1)-0.5)*2) if len(fxs) else 0.,
        "front_tilt": float(top_cc-base_cc),
        "front_top_heaviness": tp/max(tp+bp,1.),
    }

def collapse_margin(feats):
    raw = (1.20*feats["top_support_width_frac"]+0.90*feats["front_base_width_frac"]
           +0.50*feats["top_fill_ratio"]-0.75*abs(feats["top_centroid_dx"])
           -0.55*abs(feats["front_tilt"])-0.20*feats["front_slenderness"]
           -0.25*feats["front_top_heaviness"])
    return float(np.clip(0.5+0.35*raw,0.,1.))

def feature_vector(front_rgb, top_rgb, cfg=None):
    feats = extract_geometry_features(front_rgb, top_rgb, cfg)
    vec = np.array([feats[n] for n in FEATURE_NAMES], dtype=np.float32)
    sup = np.array([feats["top_support_width_frac"],feats["top_area_frac"]], dtype=np.float32)
    return vec, sup, collapse_margin(feats)

class GeometryFeatureCache:
    def __init__(self, cfg=None):
        self.cfg = cfg or GeometryReasoningConfig()
        self._c = {}
    def get(self, sid, front_rgb, top_rgb):
        if sid not in self._c:
            self._c[sid] = feature_vector(front_rgb, top_rgb, self.cfg)
        return self._c[sid]
