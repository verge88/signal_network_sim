"""Frozen rule evaluation on actual measured responses and independent counters.

No orchestration phase, CPU quota value, pause flag or intervention schedule
is provided to score(). Calibration uses a fixed first prefix of benign data.
The label manifest is read only after every decision has been calculated.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median

CAL_WINDOWS=40
MIN_HTTP=4


def quantile(values,q):
    if not values:
        raise ValueError("No reference values")
    return sorted(values)[min(len(values)-1,math.ceil(q*len(values))-1)]


def calibrate(rows):
    if len(rows)!=CAL_WINDOWS:
        raise ValueError("Expected fixed calibration prefix")
    thresholds={}
    for nf in ("nrf","udr"):
        samples=[p["duration_s"] for row in rows for p in row[nf+"_http"] if p["ok"]]
        all_samples=[p for row in rows for p in row[nf+"_http"]]
        if len(samples)<100 or len(samples)<.95*len(all_samples):
            raise ValueError(f"Insufficient healthy calibration for {nf}")
        thresholds[nf]=max(.05,3*quantile(samples,.99))
    return thresholds


def degraded(probes,threshold):
    if len(probes)<MIN_HTTP:
        return None
    bad=sum(not p["ok"] or p["duration_s"]>threshold for p in probes)
    return bad>=2 and bad/len(probes)>=.25


def score(row,thresholds):
    nrf=degraded(row["nrf_http"],thresholds["nrf"])
    udr=degraded(row["udr_http"],thresholds["udr"])
    cpu=row.get("nrf_cpu")
    throttle=(None if cpu is None else bool(cpu["nr_periods"]>=1 and
        cpu["nr_throttled"]>=2 and cpu["nr_throttled"]/cpu["nr_periods"]>=.20))
    mongo=row["mongo"]
    dep=(None if len(mongo)<2 else sum(not p["ok"] for p in mongo)>=2 and
         sum(not p["ok"] for p in mongo)/len(mongo)>=.5)
    begin,end=row.get("udr_invocation_start"),row.get("udr_invocation_end")
    stable=None if not begin or not end else begin==end
    resource=bool(nrf is True and throttle is True)
    dependency=bool(udr is True and dep is True and stable is True)
    return dict(window=row["window"],nrf_sbi_degraded=nrf,udr_sbi_degraded=udr,
        nrf_throttled=throttle,mongo_unavailable=dep,udr_process_stable=stable,
        nrf_resource_overload=resource,udr_dependency_fault=dependency,
        nrf_coverage=nrf is not None and throttle is not None,
        udr_coverage=udr is not None and dep is not None and stable is not None,
        nrf_probes=len(row["nrf_http"]),udr_probes=len(row["udr_http"]),
        mongo_probes=len(mongo),security_state="not_assessed")


def run(root):
    rows=[json.loads(line) for line in (root/"observations.jsonl").read_text().splitlines()]
    if [r["window"] for r in rows]!=list(range(len(rows))):
        raise ValueError("Noncontiguous observation windows")
    cuts=calibrate(rows[:CAL_WINDOWS])
    predictions=[score(r,cuts) for r in rows[CAL_WINDOWS:]]
    labels=list(csv.DictReader((root/"evaluation_labels.csv").open()))
    if [int(r["window"]) for r in labels]!=list(range(len(rows))):
        raise ValueError("Incomplete label manifest")
    for p,label in zip(predictions,labels[CAL_WINDOWS:],strict=True):
        if p["window"]!=int(label["window"]):
            raise ValueError("Window mismatch")
        p.update(phase=label["phase"],cycle=int(label["cycle"]))
    if len(predictions)!=168:
        raise ValueError(f"Expected 60 baseline + 18*6 scenario/washout windows, got {len(predictions)}")
    fields=("nrf_sbi_degraded","udr_sbi_degraded","nrf_throttled","mongo_unavailable",
            "nrf_resource_overload","udr_dependency_fault","nrf_coverage","udr_coverage")
    metrics={}
    for phase in sorted({p["phase"] for p in predictions}):
        part=[p for p in predictions if p["phase"]==phase]
        metrics[phase]=dict(n=len(part),**{f:sum(p[f] is True for p in part) for f in fields})
    episodes=[]
    for cycle in range(6):
        for phase in ("healthy_load","nrf_cpu_constraint","udr_dependency_unavailable"):
            part=[p for p in predictions if p["cycle"]==cycle and p["phase"]==phase]
            if len(part)!=3:
                raise ValueError("Incomplete episode")
            episodes.append(dict(cycle=cycle,phase=phase,**{f:any(p[f] is True for p in part) for f in fields}))
    ep_metrics={}
    for phase in ("healthy_load","nrf_cpu_constraint","udr_dependency_unavailable"):
        part=[p for p in episodes if p["phase"]==phase]
        ep_metrics[phase]=dict(n=len(part),**{f:sum(p[f] for p in part) for f in fields})
    normal=[p for p in predictions if p["phase"] in ("baseline","healthy_load")]
    report=dict(calibration_thresholds_s=cuts,windows_by_phase=metrics,episodes_by_phase=ep_metrics,
        normal_windows=len(normal),normal_fault_alarm_windows=sum(p["nrf_resource_overload"] or
            p["udr_dependency_fault"] for p in normal),
        normal_sbi_alarm_windows=sum(p["nrf_sbi_degraded"] is True or p["udr_sbi_degraded"] is True for p in normal),
        total_measured_http_requests=sum(len(r["nrf_http"])+len(r["udr_http"]) for r in rows),
        total_mongo_probes=sum(len(r["mongo"]) for r in rows),
        observation_bytes=(root/"observations.jsonl").stat().st_size,
        scientific_success_claim=False,security_evaluation="not assessed in this new panel",
        interpretation="Controlled resource constraint and dependency intervention; report service degradation separately. No proof of malicious intent or absence thereof.")
    for name,data in (("resource_decisions.csv",predictions),("resource_episodes.csv",episodes)):
        with (root/name).open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
    (root/"resource_summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    run(p.parse_args().root)
