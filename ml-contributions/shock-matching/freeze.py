"""Write protocol.json: what will be run once, what we predict, and the hash of every script that runs it."""
import hashlib,json,sys
F=['losses.py','domains.py','train.py','discrete.py','certificate.py','surrogate.py','epidemic.py','onchain.py','queue_test.py','summarize.py','../backward-error-bench/real.py','../backward-error-bench/core.py']
H={f:hashlib.sha256(open(f,'rb').read()).hexdigest()[:16] for f in F if f!='summarize.py'}
if len(sys.argv)>1: P=json.load(open('protocol.json'));print({f:(H[f]==h) for f,h in P['hashes'].items()});sys.exit()
P=dict(frozen='2027-01-01, before any run with --split test',
 rule='Each line of queue_test.py runs once. A crashed job may be rerun unchanged. Nothing is retuned after a test number is seen. Anything else is reported as post hoc.',
 primary='clean error: mean absolute outcome error against the noise-free outcome, divided by its standard deviation, on 3000 fresh contexts, five training sets. Learning rate per method from four values by validation outcome error, which favours outcome losses.',
 main_rival='mae_clip: absolute error with the gradient norm clipped to one. It was the strongest ordinary loss in development.',
 known_from_development=['At low noise (rel 0.33) shock matching only tied with mae_clip on firesale and switch.','At rel 1.0 it was behind mae_clip on both fire-sale levels tried (0.065 against 0.058, 0.076 against 0.067).','Evolution strategies with a tuned width matched the exact residual on discrete cascades.','The epidemic shock was first extra imports (worse than log loss), then a shift of log transmission (level with log loss). The second is used.','On MakerDAO the learned agents stayed at "nobody acts".','Liquity v1 has almost emptied since 2025, so its cascades are trivial.'],
 predictions={
  'P1':'Averaged over the 12 cells of the four amplifying domains, shock has lower clean error than mae_clip (ratio of geometric means below 1, and lower in at least 8 of 12).',
  'P2':'In the three top-level cells contagion 1.6, spiral 0.8 and switch 1.3, shock is below mae_clip, mae and mse_clip.',
  'P3':'firesale shows no gain over mae_clip.',
  'P4':'reservoirs (no amplification) shows no difference beyond 10% at any level.',
  'P5':'Theorem 6: across the 15 cells the predicted relative efficiency RE ranks the measured gain over plain absolute error (mae), Spearman correlation above 0.5.',
  'P6':'With noise added to outcomes instead of shocks the gain over mae_clip disappears in the three top-level cells (average ratio at least 0.95).',
  'P7':'Gradient spikes (largest over median norm) stay below 20 for shock in every cell and exceed 500 for mae in some.',
  'P8':'Discrete cascades: the exact shock residual beats every smoothed and straight-through variant on average over the three levels, ties with evolution strategies within 15%, and the exact simulator with autodiff learns nothing.',
  'P9':'Certificates calibrated at the calmest level: shock intervals cover at least 80% at every level of every domain and at least 80% in the most amplified tenth of contexts; the learned rival falls below 60% at the top level of every domain.',
  'P10':'Trained at the calmest level only, the hybrid has at most a third of the learned rival\'s error at the top level of every domain.',
  'P11':'Epidemics: shock beats mae_clip, laplace, mse_clip and mae on states in mean absolute error and is within 5% of the log loss.',
  'P12':'On-chain: no significant difference from "nobody acts" on either protocol.',
  'P13':'PredatorPrey (not monotone): shock_maj beats shock; no claim against mae_clip.'},hashes=H)
json.dump(P,open('protocol.json','w'),indent=1);print(hashlib.sha256(open('protocol.json','rb').read()).hexdigest()[:16])
