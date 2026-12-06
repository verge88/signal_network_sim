"""Aggregate complete prospective runs, using seeds as replication units."""
import argparse
import json
from pathlib import Path
from statistics import mean,stdev
SEEDS={12803,12809,12821,12829,12841,12853,12863,12871,12889,12893}

def stats(values):
    return dict(n=len(values),mean=mean(values),sd=stdev(values) if len(values)>1 else None,
                minimum=min(values),maximum=max(values),per_seed=values)

def run(root,output):
    data=[json.loads(p.read_text()) for p in root.glob("open5gs-v9-fresh-*/v9_summary.json")]
    data.sort(key=lambda d:d["seed"])
    ids=[d["seed"] for d in data]
    if len(ids)!=len(set(ids)) or not set(ids)<=SEEDS:
        raise ValueError("unexpected/duplicate seed")
    result=dict(seeds=ids,missing=sorted(SEEDS-set(ids)),complete=set(ids)==SEEDS,
                scientific_success_claim=False,unit="seed",strata=[])
    if not data:
        output.write_text(json.dumps(result,indent=2))
        raise ValueError("no completed seed")
    for p in data[0]["strata"]:
        key=(p["phase"],p["modified"],p["clients"])
        groups=[next(s for s in d["strata"] if (s["phase"],s["modified"],s["clients"])==key) for d in data]
        row=dict(phase=key[0],modified=key[1],clients=key[2])
        for level in ("windows","episodes"):
            metrics={}
            for name in p[level]:
                if name=="n":
                    continue
                total=sum(g[level]["n"] for g in groups)
                hits=sum(g[level][name] for g in groups)
                metrics[name]=dict(hits=hits,n=total,rate=hits/total,
                    run_rates=stats([g[level][name]/g[level]["n"] for g in groups]))
            row[level]=metrics
        row["paired_gain_sbi_to_resource_windows"]=stats([(g["windows"]["v8_resource"]-g["windows"]["sbi_only"])/g["windows"]["n"] for g in groups])
        row["median_delay_per_run_s"]={k:[g["median_observed_delay_s"][k] for g in groups] for k in p["median_observed_delay_s"]}
        result["strata"].append(row)
    for name in ("normal","truthful","modified","washout"):
        groups=[d[name] for d in data]
        result[name]={k:dict(hits=sum(g[k] for g in groups),n=sum(g["n"] for g in groups),
            run_rates=stats([g[k]/g["n"] for g in groups])) for k in groups[0] if k!="n"}
    output.write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps({"seeds":ids,"missing":result["missing"],"complete":result["complete"],
        "normal_resource":result["normal"]["v8_resource"],
        "truthful_report_contradiction":result["truthful"]["report_contradiction"]},indent=2))
    if not result["complete"]:
        raise RuntimeError("partial panel; aggregate retained but not full validation")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    run(a.root,a.output)
