import csv
from collections import defaultdict
from math import sqrt

def read(p):
    with open(p, encoding='utf-8-sig') as f: return list(csv.DictReader(f))

labels = read('runs/labels_producao.csv')
preds  = read('runs/preds_producao.csv')
tower_photos = {(p['pasta'], p['arquivo']) for p in preds if p['pasta'] != 'Real Data'}
DEF='🔴 Tem defeito'; OK='✅ Está OK'; IND='❓ Não dá pra avaliar'

reviewed = {(L['pasta'], L['arquivo']): L for L in labels if L.get('veredito_real')}
print(f"REVISADAS: {len(reviewed)} de {len(tower_photos)} fotos de torre")
unrev = sorted(tower_photos - set(reviewed))
print(f"NÃO revisadas ({len(unrev)}): " + ", ".join(f'{t}/{a}' for t,a in unrev))

# veredito breakdown
vc = defaultdict(int)
for L in reviewed.values(): vc[L['veredito_real']] += 1
print(f"\nVeredito: defeito={vc[DEF]}  OK={vc[OK]}  indecidível={vc[IND]}")

# confusão: modelo alarmou x veredito real
TP=FP=FN=TN=0; FPs=[]; FNs=[]; bytower=defaultdict(int)
for L in reviewed.values():
    al = L['modelo_alarmou']=='1'; v = L['veredito_real']
    if v==IND: continue
    real = v==DEF
    if real: bytower[L['pasta']] += 1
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
print(f"\n==== DESEMPENHO DO MODELO nas suas {dec} fotos decididas ====")
print(f"  defeito real={TP+FN}  OK real={TN+FP}")
print(f"  TP={TP} FN={FN} FP={FP} TN={TN}")
print(f"  RECALL-de-defeito : {rec:.0%} ({TP}/{TP+FN})  IC95%[{rl:.0%}-{rh:.0%}]")
print(f"  Precisão          : {pre:.0%} ({TP}/{TP+FP})  IC95%[{pl:.0%}-{ph:.0%}]")

print(f"\n==== FALSOS POSITIVOS ({len(FPs)}) — modelo gritou defeito, você disse OK ====")
for L in FPs: print(f"  {L['pasta']}/{L['arquivo']}: {(L.get('observacao') or '')[:75]}")

print(f"\n==== DEFEITOS PERDIDOS / FN ({len(FNs)}) — você viu defeito, modelo não ====")
for L in FNs: print(f"  {L['pasta']}/{L['arquivo']} [{L.get('defeitos','')}]: {(L.get('observacao') or '')[:65]}")

print(f"\n==== TORRES com defeito confirmado ====")
print("  " + ", ".join(f"{t}({n})" for t,n in sorted(bytower.items())))

issues = [L for L in reviewed.values() if any(w in (L.get('observacao') or '').lower()
          for w in ['não detect','nao detect','não foi','nao foi','detectad','não verif','nao verif'])]
print(f"\n==== OBSERVAÇÕES sobre DETECÇÃO ({len(issues)}) — amostra ====")
for L in issues[:18]: print(f"  {L['pasta']}/{L['arquivo']}: {(L.get('observacao') or '')[:80]}")
