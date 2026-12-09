"""Separate witnessed NF restart from witnessed service interruption.

V5 and original signed-KIE decisions are retained. The new rule confirms
a lifecycle transition, not an unplanned failure or malicious intent.
The archived V5 captures are development evidence, not independent testing.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import pandas as pd

from run_open5gs_joint_fault import PRE, POST, MAX_GAP, read_observer, restart_evidence

# Frozen engineering correlation bounds before fresh acquisition.
CORRELATION_S = 3.0
GENERATION_GAP_S = 3.0
PLANNED_PHASES = ("truthful_udm_restart","hidden_udm_restart",
                  "truthful_nrf_burst","hidden_nrf_burst")


def valid_invocation(value):
    return (isinstance(value,str) and len(value)==32 and value!="0"*32
            and all(c in "0123456789abcdef" for c in value))


def lifecycle_evidence(event,samples):
    old=restart_evidence(event,samples)
    supported=False
    transitions=[]
    t=float(event["ts"])
    if event["nf"]=="udm" and event["external_event"]=="nrf_udm_association":
        selected=sorted((s for s in samples if s.get("nf")=="udm"
                         and t-PRE <= float(s["generation_ts"]) <= t+POST
                         and valid_invocation(s.get("invocation"))),
                        key=lambda s:float(s["generation_ts"]))
        # A stable pair before and after the change avoids accepting a single
        # corrupted identity sample. Duplicated timestamps do not corroborate.
        for p,a,b,q in zip(selected,selected[1:],selected[2:],selected[3:]):
            times=[float(s["generation_ts"]) for s in (p,a,b,q)]
            if (all(0<y-x<=GENERATION_GAP_S for x,y in zip(times,times[1:]))
                    and p["invocation"]==a["invocation"]!=b["invocation"]==q["invocation"]
                    and abs(times[2]-t)<=CORRELATION_S):
                transitions.append((times[1],times[2]))
        supported=len(transitions)==1
    # V5 is still reported independently, even if a more conservative V6
    # identity rule cannot confirm a lifecycle transition.
    service_interruption=bool(old["fault_supported"])
    if supported:
        state="restart_with_tcp_interruption" if service_interruption else "restart_tcp_interruption_not_observed"
    elif old["fault_state"]=="not_assessed":
        state="not_assessed"
    elif not old["observer_covered"]:
        state="insufficient_coverage"
    else:
        state="lifecycle_unresolved"
    security=bool(event["concealment_alarm"] or event["integrity_alarm"])
    known=event["state"] in {"acknowledged","unacknowledged","invalid_signature"}
    joint=("joint_security_and_restart" if security and supported else
           "security_indicator" if security else
           "restart_security_unresolved" if supported and not known else
           "restart_supported" if supported else
           "undetermined" if not known or state in {"insufficient_coverage","lifecycle_unresolved"} else
           "no_joint_indicator")
    return dict(v5_outage_supported=service_interruption,
                v5_observer_covered=bool(old["observer_covered"]),
                lifecycle_supported=supported,lifecycle_state=state,
                lifecycle_transitions=len(transitions),
                transition_offset_s=transitions[0][1]-t if supported else None,
                tcp_interruption_supported=service_interruption,
                authorization_state="not_assessed",
                security_indicator_v6=security,joint_state_v6=joint)


def run(events_path,observer_path,intervals_path,output,*,panel,seed):
    original=pd.read_csv(events_path)
    samples=read_observer(observer_path)
    keys=["ts","nf","external_event","concealment_alarm","integrity_alarm","state"]
    evidence=pd.DataFrame([lifecycle_evidence(e,samples) for e in original[keys].to_dict("records")])
    scored=pd.concat([original.reset_index(drop=True),evidence],axis=1)
    if not scored.security_indicator_v6.equals((original.concealment_alarm|original.integrity_alarm).reset_index(drop=True)):
        raise AssertionError("security changed")
    intervals=pd.read_csv(intervals_path)
    episodes=[]
    for item in intervals.to_dict("records"):
        phase,cycle=item["phase"],item["cycle"]
        start,end=float(item["start_ts"]),float(item["end_ts"])
        if phase not in PLANNED_PHASES+("baseline","stable_recovery"):
            continue
        if phase in PLANNED_PHASES:
            group=scored[(scored.audit_phase==phase)&(scored.audit_cycle==cycle)
                         &(scored.eligible_as_confirmed_exposure==True)]
        else:
            group=scored[(scored.ts>=start)&(scored.ts<end)]
        udm=group[group.nf=="udm"]
        sec=group[group.nf==("udm" if "udm" in phase else "nrf")]
        episodes.append(dict(phase=phase,cycle=int(cycle),
            witnessed_udm_events=len(udm),
            lifecycle_hit=bool(udm.lifecycle_supported.any()),
            v5_outage_hit=bool(udm.v5_outage_supported.any()),
            tcp_interruption_hit=bool(udm.tcp_interruption_supported.any()),
            security_hit=bool(sec.security_indicator_v6.any()),
            joint_lifecycle_hit=bool((udm.joint_state_v6=="joint_security_and_restart").any()),
            joint_outage_hit=bool((udm.security_indicator_v6&udm.tcp_interruption_supported).any()),
            coverage_hit=bool(udm.v5_observer_covered.any())))
    ep=pd.DataFrame(episodes)
    metrics={}
    for phase,g in ep.groupby("phase"):
        metrics[phase]={"n":len(g),**{c:int(g[c].sum()) for c in
            ("lifecycle_hit","v5_outage_hit","tcp_interruption_hit","security_hit",
             "joint_lifecycle_hit","joint_outage_hit","coverage_hit")},
             "missing_udm_events":int((g.witnessed_udm_events==0).sum())}
    # Count exposure on baseline, and separately audit observer completeness.
    total=hits=covered=0
    sample_frame=pd.DataFrame(samples)
    for row in intervals[intervals.phase=="baseline"].itertuples():
        n=max(0,math.floor((row.end_ts-row.start_ts-PRE-POST)/2))
        left=row.start_ts+PRE
        bins={math.floor((t-left)/2) for t in scored.loc[scored.lifecycle_supported,"ts"]
              if left<=t<left+2*n}
        v=sample_frame[(sample_frame.generation_ts>=left)&(sample_frame.generation_ts<left+2*n)]
        v=v[v.invocation.map(valid_invocation)]
        counts=((v.generation_ts-left)//2).astype(int).value_counts()
        total+=n; hits+=len(bins); covered+=int((counts>=2).sum())
    report=dict(seed=seed,panel=panel,phase_metrics=metrics,baseline_2s_windows=total,
                baseline_observer_covered_windows=covered,baseline_lifecycle_alarm_windows=hits,
                baseline_lifecycle_fpr=hits/total if total else None,
                observer_samples=len(samples),security_mismatches=0,
                scope="witnessed UDM lifecycle restart, not necessarily an outage or unplanned failure",
                signature_note=("Archived KIE decisions reused; HMAC not reverified offline" if panel=="replay"
                                else "KIE decisions produced by preceding live HMAC verification"),
                scientific_success_claim=False)
    output.mkdir(parents=True,exist_ok=True)
    scored.to_csv(output/"v6_lifecycle_events.csv",index=False)
    ep.to_csv(output/"v6_lifecycle_episodes.csv",index=False)
    (output/"v6_lifecycle_summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("events","observer","intervals","output"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--panel",choices=["replay","fresh"],required=True)
    p.add_argument("--seed",type=int,required=True)
    a=p.parse_args()
    run(a.events,a.observer,a.intervals,a.output,panel=a.panel,seed=a.seed)
