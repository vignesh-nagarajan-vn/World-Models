"""Write protocol_hidden.json: the sealed test on 2026 with the running hour hidden.   freeze_hidden.py | freeze_hidden.py check"""
import hashlib,json,sys,datetime
F=['core.py','rivals.py','hl_extract.py','hl_steps.py','hidden.py','hidden_attn.py','hidden_trees.py','hidden_apply.py','hidden_score.py','hidden_test.sh','contracts_A.txt','contracts_B.txt','contracts_C.txt']
H={f:hashlib.sha256(open(f,'rb').read()).hexdigest()[:16] for f in F}
if 'check' in sys.argv: P=json.load(open('protocol_hidden.json'));print({f:H[f]==h for f,h in P['hashes'].items()});sys.exit()
S=json.load(open('hidden_settings.json'));L={k:open(f'contracts_{k}.txt').read().split() for k in('A','B','C')}
P=dict(frozen=datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d %H:%M UTC')+', before any file with 2026 model steps was built',
 question='Given everything up to now and the price path of the next hour, which share of open interest is force-sold? Volume, open interest and liquidations of that hour are withheld from every model.',
 rule='Each run is made once. A crashed run may be repeated unchanged. Nothing is retuned after a 2026 score is seen. Anything else is reported as post hoc.',
 data='Hyperliquid fills from AWS Open Data. They name the trader and mark every liquidation, so the record is complete. Fit: 2025-05-25 to 2025-12-31. Test: 2026-01-01 to 2026-12-31. States warm up from 2025-11-15.',
 groups=dict(A='the 61 contracts of the fit, those that still trade',B='crypto contracts never used in a fit, traded for more than $1.5m on at least 20 days of 2026',C='stocks, indices, commodities and currencies under the same rule. Four crypto copies listed under another prefix are left out'),contracts={k:len(v) for k,v in L.items()},
 chosen_how='Groups B and C are picked by traded value in 2026. No liquidation was read for it. Of these, 18 of B and 15 of C were scored in development on October to December 2025.',
 seen_of_2026=['Total liquidations by coin in three single hours, while checking file formats: 2026-02-05 15h, 2026-08-10 14h, 2026-12-15 14h.','How many contract-hours per day moved more than 4% and 7%, from prices.','Traded value per contract and day.'],
 metric='Share of Poisson deviance explained over contract-hours whose price moved more than 4% against the side. Falls: longs. Rises: shorts. Seeds: mean deviance. Predictions are capped at one. Intervals: 4,000 resamples of whole days. The best rival is the one with the best test score in its pool, which favours the rivals.',
 models=dict(ours='hidden.py, 2 passes, rate .15, seeds 0 to 2',rivals='GRU and state-space model (12 passes, seeds 0 to 2), no memory (1 seed), transformer and First Passage Attention (3 passes, 1 seed), boosted trees, log-linear regression',modes='calm: only hours with a price range below 3% carry loss. all: every hour does',settings=S,short='The same with December 2025 as the only month of loss, seed 0. State-space model only in mode all',long='Twelve-hour paths instead of one hour, group A, seed 0: ours and GRU in both modes, state-space model in mode all',ablations='ours with the crowd redrawn at every step, and ours without speed law, level, evidence cap, correction: mode all, seed 0'),
 primary='H1',
 predictions={
  'H1':'A, falls: ours calm beats the best rival trained on calm hours, interval above zero.',
  'H2':'A, falls: ours calm is at least as good as the best rival in either mode (point estimate).',
  'H3':'A, falls: ours all beats the best rival in either mode, interval above zero.',
  'H4':'A, rises: ours calm beats the best rival in either mode, interval above zero.',
  'H5':'B, falls: ours calm beats the best rival trained on calm hours, interval above zero.',
  'H6':'B, falls: ours all is at least as good as the best rival in either mode (point estimate).',
  'H7':'B, rises: ours all beats the best rival in either mode, interval above zero.',
  'H8':'C, falls: ours calm beats the best rival trained on calm hours (point estimate).',
  'H9':'C, rises: ours calm beats the best rival trained on calm hours (point estimate).',
  'H10':'Short fit, A, falls: ours calm with one month beats every rival with the same month in either mode, interval above zero.',
  'H11':'Short fit, A, falls: ours calm with one month is at least as good as the best rival with all of 2025 in either mode (point estimate).',
  'H12':'Twelve-hour paths, A, falls: ours all beats the GRU and the state-space model in either mode (point estimate).',
  'H13':'Falls, mean of A and B: redrawing the crowd and dropping the speed law each cost at least 0.03. Dropping the correction changes the score by less than 0.02.'},
 development=S['development'],hashes=H)
del P['models']['settings']['development'];json.dump(P,open('protocol_hidden.json','w'),indent=1);print(hashlib.sha256(open('protocol_hidden.json','rb').read()).hexdigest()[:16])
