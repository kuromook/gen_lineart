import sys, glob, os, json; sys.path.insert(0,'tools/exclusion')
from multiprocessing import Pool
import numpy as np, cv2
import q13_panels as Q, q18_r2 as M, q16_rotate_join as R
def job(path):
    g=cv2.imread(path,0); img=np.where(g<128,0,255).astype(np.uint8); sw=Q.stroke_width(img); ink=img<128
    R.RECT_IN=M.RECT_IN2; a=R.rotate_rects(ink,sw); line=M.join_ends2(a,sw); rot=a&~ink
    pred=M.regions(line,sw,evid=line&~rot); out=[]
    k=np.ones((9,9),np.uint8)
    for m in pred:
        ring=(cv2.dilate(m.astype(np.uint8),k)>0)&~m&line
        if ring.sum()==0: continue
        out.append(float(rot[ring].mean()))
    return os.path.basename(path), len(pred), out
paths=sorted(glob.glob("data/frames/q18_hearing/img/*_layer.png")+glob.glob("data/frames/q16_hearing/img/*_layer.png")+glob.glob("data/frames/q17_hearing/img/*_layer.png")+glob.glob("data/frames/q21_hearing/img/*_layer.png")+glob.glob("data/census/q22_pages_images_20261124/*_L*.png"))
seen=set(); P=[]
for p in paths:
    k=os.path.basename(p).split("_layer")[0].split("_L")[0]
    if k in seen: continue
    seen.add(k); P.append(p)
with Pool(8) as pool: res=pool.map(job,P)
tot=sum(n for _,n,_ in res); hi=[(q,sum(f>=0.5 for f in fr)) for q,_,fr in res if any(f>=0.5 for f in fr)]
print("頁",len(res),"区画",tot,"周りの線の半分以上が回転の写しの区画",sum(c for _,c in hi),"頁",len(hi))
print(hi)
