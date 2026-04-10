from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional
import cv2, numpy as np
from PIL import Image


@dataclass(frozen=True)
class CheckerboardTopNormConfig:
    enabled: bool = True
    ring_ratio: float = 0.10
    rot_line_min: int = 10
    rot_conf_min: float = 0.20
    pad_value: int = 128


def _fg_mask(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hsv  = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    sat, val = hsv[:,:,1], hsv[:,:,2]
    mask = ((sat > np.percentile(sat,60)) | (gray < np.percentile(gray,45)) | (val < np.percentile(val,35))).astype(np.uint8)*255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  np.ones((3,3),np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5,5),np.uint8), iterations=2)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n <= 1: return (mask>0).astype(np.uint8)
    h, w = gray.shape
    best, best_a = 1, 0
    for i in range(1, n):
        x,y,ww,hh,a = stats[i]
        if a > best_a and ww>8 and hh>8 and a < 0.995*h*w:
            best, best_a = i, a
    return (labels==best).astype(np.uint8)

def _ring(h, w, r):
    r = max(1, int(round(min(h,w)*r)))
    m = np.zeros((h,w),np.uint8); m[:r,:]=m[-r:,:]=m[:,:r]=m[:,-r:]=1
    return m

def _line_angles(edge):
    lines = cv2.HoughLinesP(edge,1,np.pi/180,30,minLineLength=24,maxLineGap=6)
    if lines is None or not len(lines): return np.zeros(0,np.float32), np.zeros(0,np.float32)
    angs, lens = [], []
    for l in lines[:400]:
        x1,y1,x2,y2 = l[0]
        ln = float(np.hypot(x2-x1,y2-y1))
        if ln < 8: continue
        angs.append((float(np.degrees(np.arctan2(y2-y1,x2-x1)))+180)%180)
        lens.append(ln)
    return np.array(angs,np.float32), np.array(lens,np.float32)

def estimate_top_rotation(rgb, cfg):
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    bg = 1 - _fg_mask(rgb)
    if int(bg.sum()) < int(0.03*h*w): bg = _ring(h,w,cfg.ring_ratio)
    gx = cv2.Scharr(gray,cv2.CV_32F,1,0); gy = cv2.Scharr(gray,cv2.CV_32F,0,1)
    mag = cv2.magnitude(gx,gy); mag = (mag/(mag.max()+1e-6)*255).astype(np.uint8)
    edges = cv2.bitwise_and(cv2.Canny(mag,40,120), cv2.Canny(mag,40,120), mask=(bg*255).astype(np.uint8))
    angles, lengths = _line_angles(edges)
    if not len(angles):
        return {"angle_deg":0.,"rot_conf":0.,"rot_ok":False,"rot_fail_reason":"no_lines","rot_line_count":0}
    hist, _ = np.histogram(angles,180,(0.,180.),weights=lengths)
    pp = int(np.argmax(hist)); pv = float(hist[pp])
    hs = hist.copy()
    for d in range(-8,9): hs[(pp+d)%180] = 0.
    sp = int(np.argmax(hs)); sv = float(hs[sp])
    mods = angles%90.; theta = mods*(2*np.pi/90.)
    cx = float(np.sum(lengths*np.cos(theta))); cy = float(np.sum(lengths*np.sin(theta)))
    rot = float((np.degrees(np.arctan2(cy,cx))*(90./360.))%90.)
    pr_s = pv/(pv+sv+1e-6)
    conf = float(np.clip(
        0.35*pr_s
        + 0.25*min(len(angles)/60.,1.)
        + 0.20*float(np.clip(1-np.sqrt(np.average((mods-np.average(mods,weights=lengths))**2,weights=lengths))/20.,0,1))
        + 0.20*float(np.clip(hist[(pp+90)%180]/(pv+1e-6),0,1)),
        0, 1))
    reasons = (["line_count_low"] if len(angles)<cfg.rot_line_min else []) + (["confidence_low"] if conf<cfg.rot_conf_min else [])
    return {"angle_deg":-rot,"rot_conf":conf,"rot_ok":not reasons,"rot_fail_reason":"|".join(reasons),"rot_line_count":len(angles)}

class CheckerboardTopNormalizer:
    def __init__(self, cfg=None):
        self.cfg = cfg or CheckerboardTopNormConfig()
        self._cache: Dict[str,Optional[float]] = {}

    def normalize(self, path, image):
        if not self.cfg.enabled: return image
        key = str(Path(path).resolve())
        if key not in self._cache:
            info = estimate_top_rotation(np.asarray(image.convert("RGB")), self.cfg)
            self._cache[key] = float(info["angle_deg"]) if info["rot_ok"] else None
        angle = self._cache[key]
        if angle is None: return image
        rgb = np.asarray(image.convert("RGB"))
        h, w = rgb.shape[:2]
        M = cv2.getRotationMatrix2D((w/2.,h/2.), angle, 1.)
        rotated = cv2.warpAffine(rgb,M,(w,h),flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_CONSTANT,
                                  borderValue=(self.cfg.pad_value,)*3)
        return Image.fromarray(rotated)

