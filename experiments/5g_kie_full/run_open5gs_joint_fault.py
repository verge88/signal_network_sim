"""Preserve original KIE concealment/integrity results; add measured UDM restart evidence.

The classifier accepts event identity and external observer records only.
The old KIE v2 decisions are retained verbatim; labels are joined afterwards.
Real TCP/SBI readiness and NRF association corroborate a process generation
change. An acknowledged restart is not proof of absence of malicious intent.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import math
import pandas as pd

# Windows fixed before the new acquisition. Registration can follow the
# transient outage; classification is finite-lag, not instantaneous.
PRE = 10.0
POST = 6.0
MAX_GAP = 1.5


def read_observer(path):
    rows = []
    for line in path.read_text().splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            # Interrupted final write is unavailable, not a successful probe.
            continue
        if row.get("nf") == "udm" and type(row.get("tcp_ready")) is bool:
            rows.append(row)
    if not rows:
        raise ValueError("no independent external readiness samples")
    return rows


def restart_evidence(event, samples):
    if event["nf"] != "udm" or event["external_event"] != "nrf_udm_association":
        return {"fault_state":"not_assessed", "fault_supported":False,
                "generation_changes":0,"failed_probes":0,"observer_covered":False}
    t = float(event["ts"])
    readings = sorted([s for s in samples if s.get("nf") == "udm"
                       and t-PRE <= float(s["probe_ts"]) <= t+POST],
                      key=lambda x:float(x["probe_ts"]))
    valid = [s for s in readings if isinstance(s.get("invocation"),str) and
             s["invocation"] and t-PRE <= float(s["generation_ts"]) <= t+POST]
    gaps = [b["probe_ts"]-a["probe_ts"] for a,b in zip(readings,readings[1:])]
    covered = bool(len(readings)>=8 and len(valid)>=4 and
                   readings[0]["probe_ts"] <= t-PRE+MAX_GAP and
                   readings[-1]["probe_ts"] >= t+POST-MAX_GAP and
                   max(gaps,default=0)<=MAX_GAP)
    transitions = [(a,b) for a,b in zip(valid,valid[1:])
                   if a["invocation"] != b["invocation"]
                   and b["generation_ts"]-a["generation_ts"] <= 3.0]
    # Require proximity between the two independent observations; a readiness
    # failure elsewhere in the experiment cannot support this transition.
    related = [(a,b) for a,b in transitions if any(
        not s["tcp_ready"] and a["generation_ts"]-1 <= s["probe_ts"] <= b["generation_ts"]+1
        for s in readings)]
    fail_count = sum(not s["tcp_ready"] for s in readings)
    supported = bool(related)
    state = ("restart_supported" if supported else
             "insufficient_coverage" if not covered else
             "lifecycle_change_unresolved" if transitions or fail_count else "no_restart_evidence")
    return dict(fault_state=state,fault_supported=supported,
                generation_changes=len(transitions),failed_probes=fail_count,observer_covered=covered)


def score_joint(event, samples):
    r = restart_evidence(event, samples)
    # The previously verified KIE v2 security outputs are retained, never masked.
    security = bool(event["concealment_alarm"] or event["integrity_alarm"])
    unknown = event["state"] not in {"acknowledged","unacknowledged","invalid_signature"}
    fault = r["fault_supported"]
    r["joint_state"] = ("joint_security_and_restart" if security and fault else
                        "security_indicator" if security else
                        "restart_security_unresolved" if fault and unknown else
                        "restart_supported" if fault else
                        "undetermined" if unknown or r["fault_state"] in
                        {"insufficient_coverage","lifecycle_change_unresolved"} else "no_joint_indicator")
    r["security_indicator"] = security
    return r


def run(events_path, observer_path, intervals_path, output):
    original = pd.read_csv(events_path)
    samples = read_observer(observer_path)
    # Selection explicitly excludes all phase, mask, eligibility and truth columns.
    keys = ["ts","nf","external_event","concealment_alarm","integrity_alarm","state"]
    evidence = pd.DataFrame([score_joint(e,samples) for e in original[keys].to_dict("records")])
    scored = pd.concat([original.reset_index(drop=True),evidence],axis=1)
    if not scored["security_indicator"].equals(
            (original["concealment_alarm"] | original["integrity_alarm"]).reset_index(drop=True)):
        raise AssertionError("original security decisions changed")
    intervals = pd.read_csv(intervals_path)
    episode_rows = []
    for item in intervals.to_dict("records"):
        phase, start, end = item["phase"], float(item["start_ts"]), float(item["end_ts"])
        if phase not in {"truthful_udm_restart","hidden_udm_restart",
                         "truthful_nrf_burst","hidden_nrf_burst","stable_recovery","baseline"}:
            continue
        # Evaluation only; all planned restart episodes count including missing events.
        # Existing packet/journal boundary audit labels identify observed events.
        group = scored[(scored["audit_phase"] == phase) &
                       (scored["audit_cycle"] == item["cycle"]) &
                       (scored["eligible_as_confirmed_exposure"] == True)] if phase.startswith(("truthful_","hidden_")) else scored[
                        (scored["ts"]>=start)&(scored["ts"]<end)]
        udm = group[group["nf"]=="udm"]
        expected_nf = "udm" if "udm" in phase else "nrf"
        security_group = group[group["nf"]==expected_nf]
        episode_rows.append(dict(phase=phase,cycle=int(item["cycle"]),duration_s=end-start,
            witnessed_events=len(udm),fault_detected=bool(udm["fault_supported"].any()),
            security_detected=bool(security_group["security_indicator"].any()),
            strict_joint_detected=bool((udm["joint_state"]=="joint_security_and_restart").any()),
            observer_covered=bool(udm["observer_covered"].any())))
    episodes = pd.DataFrame(episode_rows)
    summary = {}
    for phase,g in episodes.groupby("phase"):
        summary[phase] = dict(n=len(g),fault_hits=int(g["fault_detected"].sum()),
            security_hits=int(g["security_detected"].sum()),
            strict_joint_hits=int(g["strict_joint_detected"].sum()),
            missing_udm_witness=int((g["witnessed_events"]==0).sum()))
    # Window-denominator baseline FPR is specific to the NEW restart rule.
    # An event decision at t+POST is assigned to its event's window, not
    # represented as an instantaneous decision at t.
    normals = intervals[intervals.phase=="baseline"]
    total, hits = 0, 0
    for b in normals.itertuples():
        n = max(0, math.floor((b.end_ts-b.start_ts-PRE-POST)/2))
        left = b.start_ts + PRE
        event_bins = {math.floor((t-left)/2) for t in scored.loc[scored.fault_supported,"ts"]
                      if left<=t<left+2*n}
        total += n
        hits += len(event_bins)
    report = dict(phase_metrics=summary, baseline_2s_windows=total,
        baseline_restart_false_windows=hits, baseline_restart_fpr=hits/total if total else None,
        observer_samples=len(samples), original_security_mismatches=0,
        experimental_scope="real Open5GS UDM restart, controlled report masking; NRF burst negative control",
        limitations=["Only UDM restart fault mechanism assessed; not five-class V4 validation",
                     "TCP readiness is not full SBI procedure readiness",
                     "Same-host observers; HMAC not hardware attestation",
                     "Episode rates not window-level attack Recall",
                     "Finite-lag classification; missing evidence is not a negative finding"])
    output.mkdir(parents=True,exist_ok=True)
    scored.to_csv(output/"joint_fault_events.csv",index=False)
    episodes.to_csv(output/"joint_fault_episodes.csv",index=False)
    (output/"joint_fault_summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))
    return report


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("events","observer","intervals","output"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    run(a.events,a.observer,a.intervals,a.output)
