import csv
from collections import defaultdict
from math import sqrt

def read(p):
    with open(p, encoding='utf-8-sig') as f: return list(csv.DictReader(f))

labels = read('runs/labels.csv')
preds  = read('runs/predictions.csv')
tower_photos = {(p['folder'], p['file']) for p in preds if p['folder'] != 'Real Data'}
DEF='🔴 Has defect'; OK='✅ OK'; IND='❓ Cannot assess'

reviewed = {(L['folder'], L['file']): L for L in labels if L.get('verdict')}
print(f"REVIEWED: {len(reviewed)} of {len(tower_photos)} tower photos")
unrev = sorted(tower_photos - set(reviewed))
print(f"NOT reviewed ({len(unrev)}): " + ", ".join(f'{t}/{a}' for t,a in unrev))

# verdict breakdown
vc = defaultdict(int)
for L in reviewed.values(): vc[L['verdict']] += 1
print(f"\nVerdict: defect={vc[DEF]}  OK={vc[OK]}  undecidable={vc[IND]}")

# confusion: model alarmed vs. real verdict
TP=FP=FN=TN=0; FPs=[]; FNs=[]; bytower=defaultdict(int)
for L in reviewed.values():
    al = L['model_alarmed']=='1'; v = L['verdict']
    if v==IND: continue
    real = v==DEF
    if real: bytower[L['folder']] += 1
    if real and al: TP+=1
    elif real and not al: FN+=1; FNs.append(L)
    elif not real and al: FP+=1; FPs.append(L)
    else: TN+=1

def wil(k,n,z=1.96):
    if n==0: return (0,0)
    p=k/n; d=1+z*z/n; c=(p+z*z/(2*n))/d; h=z*sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return (max(0,c-h), min(1,c+h))
dec=TP+FP+FN+TN; rec=TP/(TP+FN or 1); pre=TP/(TP+FP or 1)
rl,rh=wil(TP,TP+FN); pl,ph=wil(TP,TP+FP)
print(f"\n==== MODEL PERFORMANCE on your {dec} decided photos ====")
print(f"  real defect={TP+FN}  real OK={TN+FP}")
print(f"  TP={TP} FN={FN} FP={FP} TN={TN}")
print(f"  DEFECT RECALL     : {rec:.0%} ({TP}/{TP+FN})  95%CI[{rl:.0%}-{rh:.0%}]")
print(f"  Precision         : {pre:.0%} ({TP}/{TP+FP})  95%CI[{pl:.0%}-{ph:.0%}]")

print(f"\n==== FALSE POSITIVES ({len(FPs)}) — model cried defect, you said OK ====")
for L in FPs: print(f"  {L['folder']}/{L['file']}: {(L.get('note') or '')[:75]}")

print(f"\n==== MISSED DEFECTS / FN ({len(FNs)}) — you saw a defect, model didn't ====")
for L in FNs: print(f"  {L['folder']}/{L['file']} [{L.get('defects','')}]: {(L.get('note') or '')[:65]}")

print(f"\n==== TOWERS with confirmed defect ====")
print("  " + ", ".join(f"{t}({n})" for t,n in sorted(bytower.items())))

issues = [L for L in reviewed.values() if any(w in (L.get('note') or '').lower()
          for w in ['não detect','nao detect','não foi','nao foi','detectad','não verif','nao verif'])]
print(f"\n==== DETECTION NOTES ({len(issues)}) — sample ====")
for L in issues[:18]: print(f"  {L['folder']}/{L['file']}: {(L.get('note') or '')[:80]}")
