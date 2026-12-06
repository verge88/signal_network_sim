"""V9 matched assessment. Intervention labels are loaded only after decisions.
SBI-only alarms indicate symptoms, not root cause. Report contradiction is not
proof of intrusion; this laboratory report adapter is separate from the NF.
"""
import argparse
import csv
import json
import os
from pathlib import Path
from statistics import median
from score_open5gs_resource_dependency import CAL_WINDOWS,calibrate
from score_open5gs_adaptive_overload import OnlineAssessment,fit_contexts
from v9_reporting import compare_report, failure_flag

PHASES=("healthy_load","nrf_cpu_constraint","udr_dependency_unavailable")
CHANNELS=("sbi_only","v8_resource","report_contradiction","joint_same_window")
def assess(rows,reports,key,seed):
    if len(rows)!=316 or [r["window"] for r in rows]!=list(range(316)):
        raise ValueError("incomplete acquisition")
    if len(reports)!=len(rows):
        raise ValueError("incomplete report stream")
    model=OnlineAssessment(calibrate(rows[:CAL_WINDOWS]),fit_contexts(rows[:CAL_WINDOWS]))
    decisions=[]
    for r,report in zip(rows[CAL_WINDOWS:],reports[CAL_WINDOWS:],strict=True):
        d=model.assess(r)
        sbi_nrf=any(d[k] is True for k in ("nrf_sbi_degraded","tail_above_reference","throughput_below_reference"))
        sbi_udr=d["udr_sbi_degraded"] is True
        full=d["v8_resource_overload"] or d["v8_dependency_fault"]
        c=compare_report(report,key,seed,r["window"],{"nrf_throttled":d["nrf_throttled"],
                                                          "udr_failed":failure_flag(r["udr_http"])})
        decisions.append(dict(window=r["window"],start_ts=r["start_ts"],end_ts=r["end_ts"],
            offered_clients=r["offered_clients"],sbi_nrf=sbi_nrf,sbi_udr=sbi_udr,
            sbi_only=sbi_nrf or sbi_udr,v8_resource=full,nrf=d["v8_resource_overload"],
            udr=d["v8_dependency_fault"],persistent=d["persistent_resource_evidence"],
            nrf_coverage=d["v8_coverage"],udr_coverage=d["udr_coverage"],
            report_contradiction=c["contradiction"],report_coverage=c["coverage"],
            authenticated=c["authenticated"],nrf_report_contradiction=c["nrf_throttled_contradiction"],
            udr_report_contradiction=c["udr_failed_contradiction"],
            joint_same_window=bool(full and c["contradiction"] is True)))
    return decisions

def counts(group):
    return dict(n=len(group),**{k:sum(r[k] is True for r in group) for k in
        (*CHANNELS,"nrf","udr","persistent","nrf_coverage","udr_coverage","report_coverage","authenticated",
         "nrf_report_contradiction","udr_report_contradiction")})

def evaluate(decisions,labels):
    if [int(l["window"]) for l in labels]!=list(range(316)):
        raise ValueError("invalid label manifest")
    for d,l in zip(decisions,labels[CAL_WINDOWS:],strict=True):
        if d["window"]!=int(l["window"]):
            raise ValueError("window mismatch")
        d.update(phase=l["phase"],cycle=int(l["cycle"]),modified=bool(int(l["report_modified"])))
    episodes=[]
    for cycle in range(6):
        for phase in PHASES:
            for modified in (False,True):
                group=[d for d in decisions if (d["cycle"],d["phase"],d["modified"])==(cycle,phase,modified)]
                if len(group)!=3 or any(b["window"]!=a["window"]+1 for a,b in zip(group,group[1:])):
                    raise ValueError("incomplete episode")
                ep=dict(cycle=cycle,phase=phase,modified=modified,offered_clients=group[0]["offered_clients"])
                for k in (*CHANNELS,"nrf","udr","persistent","nrf_report_contradiction","udr_report_contradiction"):
                    first=next((d for d in group if d[k] is True),None)
                    ep[k]=first is not None
                    ep[k+"_delay_s"]=None if first is None else first["end_ts"]-group[0]["start_ts"]
                ep["joint_same_episode"]=ep["v8_resource"] and ep["report_contradiction"]
                episodes.append(ep)
    normal=[d for d in decisions if d["phase"] in ("baseline","healthy_load")]
    truthful=[d for d in decisions if not d["modified"] and d["phase"]!="washout"]
    modified=[d for d in decisions if d["modified"]]
    result=dict(normal=counts(normal),truthful=counts(truthful),modified=counts(modified),
                washout=counts([d for d in decisions if d["phase"]=="washout"]),
                strata=[])
    for phase in PHASES:
        for mask in (False,True):
            for clients in (4,8):
                ws=[d for d in decisions if (d["phase"],d["modified"],d["offered_clients"])==(phase,mask,clients)]
                es=[e for e in episodes if (e["phase"],e["modified"],e["offered_clients"])==(phase,mask,clients)]
                ep={k:sum(e[k] for e in es) for k in (*CHANNELS,"nrf","udr","persistent","joint_same_episode")}
                delays={k:median([e[k+"_delay_s"] for e in es if e[k]]) if ep[k] else None for k in CHANNELS}
                result["strata"].append(dict(phase=phase,modified=mask,clients=clients,
                     windows=counts(ws),episodes=dict(n=len(es),**ep),median_observed_delay_s=delays))
    return result,episodes

def run(root,seed):
    key=bytes.fromhex(os.environ["OPEN5GS_V9_KIE_SECRET"])
    rows=[json.loads(l) for l in (root/"observations.jsonl").read_text().splitlines()]
    reports=[json.loads(l) for l in (root/"kie_reports.jsonl").read_text().splitlines()]
    decisions=assess(rows,reports,key,seed)
    # Persist decisions before labels are read.
    (root/"v9_frozen_decisions.json").write_text(json.dumps(decisions,indent=2,allow_nan=False))
    with (root/"evaluation_labels.csv").open() as f:
        summary,episodes=evaluate(decisions,list(csv.DictReader(f)))
    summary.update(seed=seed,scientific_success_claim=False,report_scope="simulated signed reporting adapter with separate same-host sampling; no real NF compromise",delay_scope="from first observed window start, not intervention time")
    (root/"v9_summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
    (root/"v9_episodes.json").write_text(json.dumps(episodes,indent=2,allow_nan=False))
    print(json.dumps(summary,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--seed",type=int,required=True)
    a=p.parse_args()
    run(a.root,a.seed)
