"""Keep what the scores of the sealed test need: predictions for hours whose price moved more than 4% on either side, all models of a file in one array.
  python3 hidden_pack.py pack SCORES OUT          SCORES/{main,short,long,ablation}/FILE/*.npz to OUT/SET_FILE.npz
  python3 hidden_pack.py unpack PACKED SCORES     the way back. hidden_score.py then gives the same numbers
  python3 hidden_pack.py params FIT_DIR OUT.npz   the fitted numbers of our layer, 106 per run"""
import sys,os,glob,pickle,numpy as np
what,a,b=sys.argv[1:4]
if what=='pack':
    os.makedirs(b,exist_ok=True)
    for d in sorted(glob.glob(f'{a}/*/*/')):
        t,g=d.rstrip('/').split('/')[-2:]
        if t not in('main','short','long','ablation') or g in('C0','C0f','ARM') or (len(sys.argv)>4 and not g.startswith(sys.argv[4])): continue
        F=sorted(glob.glob(d+'*.npz'));P=[];ref=None
        for f in F:
            z=np.load(f);k=z['drop'].min(1)<-.04;r=(z['key'][k],z['y'][k],z['drop'][k]);ref=ref or r;assert all((x==y).all() for x,y in zip(r,ref));P.append(z['pred'][k])
        np.savez_compressed(f'{b}/{t}_{g}.npz',names=[os.path.basename(f)[:-4] for f in F],key=ref[0],y=ref[1],drop=ref[2],pred=np.stack(P))
elif what=='unpack':
    for f in glob.glob(f'{a}/*_*.npz'):
        t,g=os.path.basename(f)[:-4].split('_',1);z=np.load(f);os.makedirs(f'{b}/{t}/{g}',exist_ok=True)
        for n,p in zip(z['names'],z['pred']): np.savez_compressed(f'{b}/{t}/{g}/{n}.npz',key=z['key'],pred=p,y=z['y'],drop=z['drop'])
else:
    from jax.tree_util import tree_flatten_with_path as flat,keystr
    np.savez_compressed(b,**{f"{os.path.basename(os.path.dirname(f))}/{os.path.basename(f)[:-4]}{keystr(k)}":np.asarray(v) for f in sorted(glob.glob(a+'/*/ours*.pkl')) for k,v in flat(pickle.load(open(f,'rb')))[0]})
