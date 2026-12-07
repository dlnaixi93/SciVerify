"""Paired evaluation runner. Uses an OpenAI-compatible chat endpoint; no credentials stored."""
import argparse, json, os, urllib.request, random, math
from pathlib import Path
from repair import generate, check
from benchmark import verify
import numpy as np

def ask(messages, model):
    url=os.environ.get('SCIVERIFY_BASE_URL','https://api.openai.com/v1').rstrip('/')+'/chat/completions'
    key=os.environ['OPENAI_API_KEY']
    body=json.dumps(dict(model=model,messages=messages)).encode()
    req=urllib.request.Request(url,data=body,headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=120) as response:
        return json.load(response)['choices'][0]['message']['content']

def parse(raw):
    raw=raw.strip()
    if raw.startswith('```'): raw=raw.split('\n',1)[1].rsplit('```',1)[0]
    obj=json.loads(raw)
    if type(obj['fault_present']) is not bool or not isinstance(obj['diagnosis'],str) or not isinstance(obj['source'],str): raise ValueError('invalid response schema')
    return obj

def score(obj, truth):
    checks=check(obj['source'])
    return dict(detection=int(obj['fault_present']==(truth!='clean')),diagnosis=int(obj['diagnosis'].strip().lower()==truth),component_verification=int(all(checks.values())))

def run_case(case, truth, model):
    prompt='Inspect this synthetic linearized vascular network. SI units, positive wall compliance, three-element RCR outlets, and conservative junctions are required. Return JSON only with fault_present (boolean), diagnosis (clean/outlet/units/wall/junction), explanation (string), source (complete corrected arithmetic functions). Preserve signatures. No imports or calls.\n'+json.dumps(case)
    messages=[{'role':'user','content':prompt}]
    raw=ask(messages,model); first=parse(raw)
    results={'direct':score(first,truth)}
    for arm,feedback in [('reflection','Review your reasoning and revise if necessary.'),('physics','Independent field residuals: '+json.dumps(verify(np.array(case['field_real'])+1j*np.array(case['field_imag']),case['omega'],case['scale']))+'; candidate component checks: '+json.dumps(check(first['source'])))]:
        revised=parse(ask(messages+[{'role':'assistant','content':raw},{'role':'user','content':feedback+' Return the same JSON schema.'}],model))
        results[arm]=score(revised,truth)
    return results

def summarize(rows, seed=123):
    rng=random.Random(seed); out={}
    for arm in ['direct','reflection','physics']:
        out[arm]={}
        for metric in ['detection','diagnosis','component_verification']:
            vals=[r['scores'][arm][metric] for r in rows]; n=len(vals)
            if not n: continue
            boot=sorted(sum(rng.choices(vals,k=n))/n for _ in range(2000))
            out[arm][metric]={'mean':sum(vals)/n,'case_bootstrap_95':[boot[50],boot[1949]],'n':n}
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--model',required=True); p.add_argument('--limit',type=int,default=1); p.add_argument('--seed',type=int,default=42); p.add_argument('--output',default='results.json'); a=p.parse_args()
    cases,keys=generate(a.seed); rows=[]; errors=[]
    for c in cases[:a.limit]:
        try: rows.append({'id':c['id'],'scores':run_case(c,keys[c['id']],a.model)})
        except Exception as e: errors.append({'id':c['id'],'error':type(e).__name__})
        Path(a.output).write_text(json.dumps({'model':a.model,'seed':a.seed,'rows':rows,'errors':errors,'summary':summarize(rows)},indent=2))
    print('completed',len(rows),'failed',len(errors))
