from pathlib import Path
import csv, statistics, math
from collections import Counter
root=Path(__file__).resolve().parent
def table(path):
    with (root/path).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))
rows=table("predictions/control_predictions.csv")
assert len(rows)==len(set(r["Key"] for r in rows))==47
labels=["XS","S","M","L","XL","extreme L"]
for r in rows:
    assert all(v and v.strip() for v in r.values())
    for name in ("Трудозатраты, ч","Lead time, дни"):
        lo,p,hi=[float(r[name+" ("+x+")"]) for x in ("P10","прогноз","P90")]
        assert 0<=lo<=p<=hi and math.isfinite(hi),r["Key"]
    h=float(r["Трудозатраты, ч (прогноз)"])
    assert labels[sum(h>=x for x in (16,40,80,160,320))]==r["Размер (прогноз)"]
print("Контроль",Counter(r["Размер (прогноз)"] for r in rows))
cv=table("reports/cv_results.csv")
oof=table("reports/cv_oof_predictions.csv")
for t in ("hours","lead"):
    g=[x for x in oof if x["target"]==t]
    assert len(set(x["Key"] for x in g))==len(g)
    for model in ("B0 медиана","Ансамбль CatBoost+Ridge","Ансамбль + поправка на дрейф"):
        values=[]
        for k in range(5):
            f=[x for x in g if int(x["fold"])==k]
            ref,=[x for x in cv if x["target"]==t and int(x["fold"])==k and x["model"]==model]
            mae=statistics.mean(abs(float(x["y"])-float(x[model])) for x in f)
            assert len(f)==int(ref["n_test"]) and abs(mae-float(ref["MAE"]))<1e-5
            values.append(mae)
        print(t,model,statistics.mean(values))
    def hit(x,expand):
        y,lo,hi,p=map(float,[x["y"],x["lo"],x["hi"],x["Ансамбль + поправка на дрейф"]])
        return min(lo,p)<=y<=max(hi,p) if expand else lo<=y<=hi
    print(t,"Покрытие по строкам до и после расширения",*[statistics.mean(hit(x,b) for x in g) for b in (False,True)])
