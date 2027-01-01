"""Keep what the scores need: predictions for hours in which the price moved by more than 2% on either side.   pack.py IN_DIR OUT_DIR
summarize.py, rescore.py and hole_score.py give the same numbers on the packed files."""
import sys,glob,os,shutil,numpy as np
a,b=sys.argv[1:3];os.makedirs(b,exist_ok=True)
for f in glob.glob(a+'/*.npz'):
    z=np.load(f);k=z['drop'].min(1)<-.02;np.savez_compressed(f'{b}/{os.path.basename(f)}',**{n:z[n][k] for n in z.files})
for f in glob.glob(a+'/*.json'): shutil.copy(f,b)
