"""Amendment to protocol_hidden.json.   amend_hidden.py write | check | settings GRU_ALL GRU_CALM SSM_ALL SSM_CALM"""
import json,sys,hashlib,datetime as dt
P,F='protocol_hidden.json','protocol_hidden_amendment.json';old=json.load(open(P));files=list(old['hashes'])+['hidden_parts.py','leak_check_raw.py','hidden_predictions.py','hidden_tables.py'];H=lambda:{f:hashlib.sha256(open(f,'rb').read()).hexdigest()[:16] for f in files};now=lambda:dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d %H:%M UTC')
if sys.argv[1]=='check': a=json.load(open(F));h=H();print({f:h[f]==a['hashes'][f] for f in files});sys.exit()
if sys.argv[1]=='settings': a=json.load(open(F));a['rates_chosen']=dict(zip(('gru all','gru calm','ssm all','ssm calm'),sys.argv[2:6]),when=now());a['hashes']=H()
else: a=dict(written=now(),status='Before any model was applied to a 2026 file and before any 2026 score existed. Four fits on 2025 had finished and four were running. They were stopped and none is used.',
 what='A leak in hidden.py. A one-day running mean of trading volume kept updating inside the hidden hour. It was an input of the GRU, the state-space model, the network without memory, the transformer and First Passage Attention, and it set the quiet exits of our layer. So volume of the hidden hour reached later steps of the same hour, which the protocol forbids. Boosted trees and log-linear regression were not affected.',
 size='Multiplying the volume of a hidden hour by five moved predictions for that hour by about 0.001 of open interest in the rivals and by 0.0000001 in our layer.',
 how_found='By changing raw data inside a busy hour and comparing predictions. The earlier check changed prepared inputs and missed it.',
 fix='One line: inside a hidden block the mean keeps its value from before the block. leak_check_raw.py tests every model on raw data, and all pass.',
 settings='Development runs of the rivals are repeated with the fix for the two best learning rates of each rival and mode, and the better one is used. Ours, transformer, First Passage Attention and the short fits keep their settings. Predictions stay as frozen.',hashes=H())
json.dump(a,open(F,'w'),indent=1);print(json.dumps(a,indent=1)[:600])
