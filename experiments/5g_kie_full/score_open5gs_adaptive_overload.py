"""V8: calibrated tail latency and throughput in real NRF resource diagnosis.

V7 decisions remain unchanged. V8 reports contemporaneous evidence separately
from causal persistent episodes. No phase/labels or intervention values are
used in decisions. The offered-client count is a known probe-load context,
not an inferred production traffic level. The development replay is not
independent validation.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import deque
from pathlib import Path
from statistics import median

from score_open5gs_resource_dependency import CAL_WINDOWS, calibrate, quantile, score

MIN_NRF_PROBES=12
LOAD_CONTEXTS=(4,8)
PHASES=("healthy_load","nrf_cpu_constraint","udr_dependency_unavailable")


def measurements(row):
    clients=row.get("offered_clients",8) # V7 used a constant eight clients
    if clients not in LOAD_CONTEXTS:
        return None
    samples=row["nrf_http"]
    elapsed=row["end_ts"]-row["start_ts"]
    if len(samples)<MIN_NRF_PROBES or not math.isfinite(elapsed) or elapsed<=0:
        return None
    times=[float(p["duration_s"]) for p in samples]
    if any(not math.isfinite(x) or x<0 for x in times):
        return None
    return dict(clients=clients,p90=quantile(times,.90),
                goodput=sum(p["ok"] for p in samples)/elapsed,
                failure_rate=sum(not p["ok"] for p in samples)/len(samples))


def fit_contexts(rows):
    if len(rows)!=CAL_WINDOWS:
        raise ValueError("fixed calibration prefix required")
    groups={}
    for row in rows:
        m=measurements(row)
        if m is None or m["failure_rate"]>.05:
            raise ValueError("invalid calibration coverage")
        groups.setdefault(m["clients"],[]).append(m)
    cuts={}
    for clients,group in groups.items():
        if len(group)<20:
            raise ValueError("at least 20 calibration windows per context")
        cuts[clients]=dict(n=len(group),
            p90_high_s=max(.020,1.5*max(m["p90"] for m in group)),
            goodput_low_rps=.90*min(m["goodput"] for m in group),
            reference_p90_s=median(m["p90"] for m in group),
            reference_goodput_rps=median(m["goodput"] for m in group))
    return cuts


class OnlineAssessment:
    def __init__(self,legacy_cuts,context_cuts):
        self.legacy_cuts=legacy_cuts
        self.context_cuts=context_cuts
        self.history=deque(maxlen=3)
        self.last_window=None
        self.last_context=None

    def assess(self,row):
        old=score(row,self.legacy_cuts)
        m=measurements(row)
        ref=self.context_cuts.get(m["clients"]) if m is not None else None
        known=m is not None and ref is not None
        tail=bool(m["p90"]>ref["p90_high_s"]) if known else None
        throughput=bool(m["goodput"]<ref["goodput_low_rps"]) if known else None
        throttle=old["nrf_throttled"]
        raw=old["nrf_resource_overload"]
        new=bool(raw or (throttle is True and (tail is True or throughput is True)))
        context=m["clients"] if known else None
        wid=row["window"]
        if (self.last_window is None or wid!=self.last_window+1
                or context!=self.last_context or throttle is not True or not known):
            self.history.clear()
        if throttle is True and known:
            self.history.append(new)
        persistent=len(self.history)>=2 and sum(self.history)>=2
        self.last_window,self.last_context=wid,context
        cpu=row.get("nrf_cpu")
        elapsed=row["end_ts"]-row["start_ts"]
        throttle_time=(cpu.get("throttled_usec",0)/(1e6*elapsed)
                       if cpu is not None and "throttled_usec" in cpu and elapsed>0 else None)
        state=("degradation_with_resource_constraint" if new else
               "persistent_resource_risk" if persistent else
               "resource_constraint_only" if throttle is True else
               "insufficient_coverage" if not known or throttle is None else
               "unattributed_sbi_degradation" if old["nrf_sbi_degraded"] is True or tail is True or throughput is True else
               "no_resource_indicator")
        return dict(**old,offered_clients=context,tail_p90_s=m["p90"] if m else None,
            successful_rps=m["goodput"] if m else None,throttled_time_ratio=throttle_time,
            tail_above_reference=tail,throughput_below_reference=throughput,
            v8_resource_overload=new,persistent_resource_evidence=persistent,
            v8_state=state,v8_coverage=known and old["nrf_coverage"],
            v8_dependency_fault=old["udr_dependency_fault"])


def run(root,output,panel,seed):
    rows=[json.loads(line) for line in (root/"observations.jsonl").read_text().splitlines()]
    if len(rows)!=208 or [r["window"] for r in rows]!=list(range(208)):
        raise ValueError("incomplete or noncontiguous raw observations")
    legacy=calibrate(rows[:CAL_WINDOWS])
    contexts=fit_contexts(rows[:CAL_WINDOWS])
    model=OnlineAssessment(legacy,contexts)
    decisions=[model.assess(r) for r in rows[CAL_WINDOWS:]]
    labels=list(csv.DictReader((root/"evaluation_labels.csv").open()))
    if [int(r["window"]) for r in labels]!=list(range(208)):
        raise ValueError("invalid label manifest")
    for d,l in zip(decisions,labels[CAL_WINDOWS:],strict=True):
        if d["window"]!=int(l["window"]):
            raise ValueError("label mismatch")
        d.update(phase=l["phase"],cycle=int(l["cycle"]))
    cols=("nrf_throttled","nrf_sbi_degraded","nrf_resource_overload",
          "tail_above_reference","throughput_below_reference","v8_resource_overload",
          "persistent_resource_evidence","udr_dependency_fault","v8_dependency_fault","v8_coverage")
    def counts(group):
        return dict(n=len(group),**{c:sum(d[c] is True for d in group) for c in cols})
    by_phase={p:counts([d for d in decisions if d["phase"]==p])
              for p in sorted({d["phase"] for d in decisions})}
    by_load={str(c):{p:counts([d for d in decisions if d["phase"]==p and d["offered_clients"]==c])
                     for p in sorted(by_phase)} for c in contexts}
    episodes=[]
    for cycle in range(6):
        for phase in PHASES:
            group=[d for d in decisions if d["phase"]==phase and d["cycle"]==cycle]
            if len(group)!=3:
                raise ValueError("incomplete episode")
            episodes.append(dict(cycle=cycle,phase=phase,
                **{c:any(d[c] is True for d in group) for c in cols},
                first_v8_window=next((i for i,d in enumerate(group) if d["v8_resource_overload"]),None),
                first_persistent_window=next((i for i,d in enumerate(group) if d["persistent_resource_evidence"]),None)))
    by_episode={p:counts([d for d in episodes if d["phase"]==p]) for p in PHASES}
    normal=[d for d in decisions if d["phase"] in ("baseline","healthy_load")]
    positive=[d for d in decisions if d["phase"]=="nrf_cpu_constraint"]
    if any(d["nrf_resource_overload"] and not d["v8_resource_overload"] for d in decisions):
        raise AssertionError("V7 alarm lost")
    if any(d["udr_dependency_fault"]!=d["v8_dependency_fault"] for d in decisions):
        raise AssertionError("V7 dependency changed")
    result=dict(seed=seed,panel=panel,legacy_thresholds_s=legacy,load_contexts=contexts,
        windows_by_phase=by_phase,windows_by_load=by_load,episodes_by_phase=by_episode,
        paired_nrf=dict(n=len(positive),v7_hits=sum(d["nrf_resource_overload"] for d in positive),
            v8_hits=sum(d["v8_resource_overload"] for d in positive),
            gained=sum(d["v8_resource_overload"] and not d["nrf_resource_overload"] for d in positive),
            lost=0),
        normal_windows=len(normal),
        normal_v7_false_windows=sum(d["nrf_resource_overload"] or d["udr_dependency_fault"] for d in normal),
        normal_v8_false_windows=sum(d["v8_resource_overload"] or d["v8_dependency_fault"] for d in normal),
        normal_persistent_risk_windows=sum(d["persistent_resource_evidence"] for d in normal),
        normal_covered_windows=sum(d["v8_coverage"] for d in normal),
        incorrect_nrf_diagnoses_on_dependency=sum(d["v8_resource_overload"] for d in decisions if d["phase"]=="udr_dependency_unavailable"),
        nrf_constraint_tail_median_s=median(d["tail_p90_s"] for d in positive if d["tail_p90_s"] is not None),
        normal_tail_median_s=median(d["tail_p90_s"] for d in normal if d["tail_p90_s"] is not None),
        scientific_success_claim=False,security_evaluation="not assessed",
        scope="Measured resource constraint with contemporaneous SBI degradation; persistent evidence reported separately; not all constraint windows are known degraded.")
    output.mkdir(parents=True,exist_ok=True)
    for name,data in (("v8_decisions.csv",decisions),("v8_episodes.csv",episodes)):
        with (output/name).open("w",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
    (output/"v8_summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result,indent=2,allow_nan=False))
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--panel",choices=["replay","fresh"],required=True)
    p.add_argument("--seed",type=int,required=True)
    a=p.parse_args()
    run(a.root,a.output,a.panel,a.seed)
