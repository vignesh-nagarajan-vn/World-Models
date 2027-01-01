"""Write protocol.json: what runs once on the test periods, what we predict, and the hash of every script.   freeze.py | freeze.py check"""
import hashlib,json,sys
F=['core.py','perp_data.py','perp.py','rivals.py','trees.py','unseen.py','calm_range.py','chain_data.py','chain.py','chain_score.py','leak_check.py','summarize.py','queue_test.py']
H={f:hashlib.sha256(open(f,'rb').read()).hexdigest()[:16] for f in F}
if 'check' in sys.argv: P=json.load(open('protocol.json'));print({f:H[f]==h for f,h in P['hashes'].items()});sys.exit()
P=dict(frozen='2027-01-01, before any file with test data was built for this question',
 rule='Each line of queue_test.py runs once. A crashed job may be rerun unchanged. Nothing is retuned after a test number is seen. Anything else is reported as post hoc.',
 data=dict(perp='45 coin-margined perpetuals. Fit 2023-06-26 to 2024-05-31, test 2024-06-01 to 2024-10-14, where the public liquidation dump ends. It holds the crash of 5 August 2024.',
  unseen='Quarterly contracts of the same exchange, never used for fitting any model. Same test period. Market offsets are zero.',
  chain='24 MakerDAO collateral types and Liquity v1. Fit before 2022-07-01, test 2022-07-01 to 2026-12-28. Other questions of this repository have used this period, this one has not.'),
 models='Ours: fragility, 4 epochs, settings fixed in development. Sequence rivals: learning rate per model and mode from the development grid (lowest validation loss), then refitted on the whole fit period. Trees and log-linear: settings from the last 45 days of the fit period (on-chain: two days of every week), then refitted. Seeds 0 to 2 for ours, GRU and SSM, one seed for the rest.',
 primary='Share of Poisson deviance explained over contract-hours in which the price fell by more than 4%, fragility trained on calm hours against the best rival in either mode. Intervals resample calendar days across contracts.',
 known_from_development=['Development scores on falls over 4%: ours calm 0.76, GRU 0.70 in both modes, SSM 0.65, trees 0.53. Three days hold 85% of the liquidations, so the interval of the gap to the GRU included zero.',
  'Under a first definition of calm, which let hours with an upward spike count as calm, the GRU trained on calm hours scored 0.34. Under the corrected definition it scores 0.70. The advantage over the GRU from calm-only training is therefore not robust on the long side.',
  'Erasing what failed changes nothing on exchange data, where few of the crossed agents fail. One leaving rate does as well as one per distance.',
  'The correction step was added after the first development results, mainly for the short side (0.52 to 0.74 on moves over 4%).',
  'On-chain, trees have the lower error at drops of 10%, and the average training map, which has seen the truth, ties with us at 40%.',
  'The first versions of the transformer and First Passage Attention rivals could see the step they predict. leak_check.py found it, both were fixed before this file was written, and their development grids were still running when it was.',
  'A second, faster clock for the rate update was tried and rejected (short side 0.74 to 0.48 over 4%).',
  'On net open interest (no liquidation data) the model failed: it did not beat trees and added nothing to them. That data set was dropped.'],
 predictions={
  'P1':'Unseen contracts, falls over 4%: ours calm is above every rival in either mode and the 95% interval of the gap to the best one excludes zero.',
  'P2':'Trained contracts, falls over 4%: ours calm is above every rival in either mode. The interval of the gap to the best one may include zero.',
  'P3':'Calm is enough: ours calm is within 0.03 of ours all on falls over 4%, trained contracts.',
  'P4':'Short side, rises over 4%, trained contracts: ours calm is above every rival in either mode.',
  'P5':'Trees and log-linear regression trained on calm hours score below zero on falls over 7%.',
  'P6':'Redrawing the crowd every step (fresh), dropping the correction (noassim) and dropping the rate update (noadapt) each lower the score of ours calm, averaged over falls and rises over 4%.',
  'P7':'The industry heatmap (fixed leverage, no learned kernel) is at least 0.1 below ours calm on falls over 4%.',
  'P8':'On-chain, dollars at risk: ours all has a lower error than trees, GRU, SSM and log-linear at drops of 20% and 30%, and the 95% interval excludes zero for each of them.',
  'P9':'On-chain, mean rank correlation within a market over days: ours all is above every rival at drops of 10%, 15%, 20% and 30%.',
  'P10':'On-chain: no advantage over trees at drops of 5% and 10%.',
  'P11':'On-chain: ours calm has an error within 0.05 of ours all at drops of 20% and 30%.'},hashes=H)
json.dump(P,open('protocol.json','w'),indent=1);print(hashlib.sha256(open('protocol.json','rb').read()).hexdigest()[:16])
