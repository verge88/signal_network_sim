"""Real, bounded Open5GS laboratory experiment; no synthetic measurements.

Only loopback SBI endpoints and the runner's own MongoDB service are used.
The acquisition manifest is separate from the detector input. A quota or
paused dependency is an intervention, not proof of service degradation.
"""
from __future__ import annotations

import argparse
import os
from v9_reporting import sign_report, throttle_flag, failure_flag
from concurrent.futures import ThreadPoolExecutor
import csv
import ipaddress
import json
import math
from pathlib import Path
import random
import re
import subprocess
import time

from pymongo import MongoClient

WINDOW=6.0
CAL_WINDOWS=40
BASE_WINDOWS=60
CYCLES=6
IMSI="999700000000001"
PHASES=("healthy_load","nrf_cpu_constraint","udr_dependency_unavailable")


def cmd(args, timeout=20):
    return subprocess.run(args,check=True,capture_output=True,text=True,timeout=timeout).stdout.strip()


def endpoint(document,nf):
    rows=[r for r in document["endpoints"] if r["nf"].lower()==nf and r["reachable"]]
    if len(rows)!=1:
        raise ValueError(f"Expected exactly one reachable {nf} endpoint")
    r=rows[0]
    if not ipaddress.ip_address(r["address"]).is_loopback:
        raise ValueError("This controlled lab only allows loopback endpoints")
    return f'http://{r["address"]}:{int(r["port"])}'


def http(url, timeout=.85):
    begin=time.monotonic()
    t=time.time()
    try:
        p=subprocess.run(["curl","--http2-prior-knowledge","--silent","--max-time",str(timeout),
                          "--output","/dev/null","--write-out","%{http_code}",url],
                         capture_output=True,text=True,timeout=timeout+1)
        code=int(p.stdout.strip()) if p.stdout.strip().isdigit() else 0
        ok=p.returncode==0 and code==200
        return dict(ts=t,duration_s=time.monotonic()-begin,status=code,exit=p.returncode,ok=ok)
    except subprocess.TimeoutExpired:
        return dict(ts=t,duration_s=time.monotonic()-begin,status=0,exit=-1,ok=False)


def cpu_snapshot(unit):
    try:
        group=cmd(["systemctl","show",unit,"-p","ControlGroup","--value"],3)
        if not group.startswith("/system.slice/") or ".." in group:
            return None
        values={k:int(v) for k,v in (line.split() for line in
                (Path("/sys/fs/cgroup")/group.lstrip("/")/"cpu.stat").read_text().splitlines())}
        return {k:values[k] for k in ("nr_periods","nr_throttled","usage_usec","throttled_usec")}
    except (OSError,ValueError,KeyError,subprocess.SubprocessError):
        return None


def cpu_delta(before,after):
    if before is None or after is None:
        return None
    d={k:after[k]-before[k] for k in before}
    if any(v<0 for v in d.values()) or d["nr_throttled"]>d["nr_periods"]:
        return None
    return d


def invocation(unit):
    try:
        value=cmd(["systemctl","show",unit,"-p","InvocationID","--value"],3)
        return value if re.fullmatch("[a-f0-9]{32}",value) and value!="0"*32 else None
    except (OSError,subprocess.SubprocessError):
        return None


def mongo_probe():
    start=time.monotonic()
    t=time.time()
    client=MongoClient("mongodb://127.0.0.1:27017",serverSelectionTimeoutMS=500,
                       connectTimeoutMS=500,socketTimeoutMS=500)
    try:
        result=client.admin.command("ping")
        ok=result.get("ok")==1
    except Exception:
        ok=False
    finally:
        client.close()
    return dict(ts=t,ok=bool(ok),duration_s=time.monotonic()-start)


def series(action,deadline,period):
    records=[]
    while time.monotonic()+1.0<deadline:
        start=time.monotonic()
        records.append(action())
        time.sleep(max(0,min(deadline-time.monotonic(),period-(time.monotonic()-start))))
    return records


def collect_window(wid,nrf,udr,clients=8):
    if clients not in (4,8):
        raise ValueError('Unsupported laboratory load context')
    start=time.time()
    before=cpu_snapshot("open5gs-nrfd.service")
    udr_start=invocation("open5gs-udrd.service")
    deadline=time.monotonic()+WINDOW
    # Same bounded offered workload in every calibration, healthy and fault
    # window; each client has at most one outstanding read-only request.
    with ThreadPoolExecutor(max_workers=clients+2) as pool:
        nrf_jobs=[pool.submit(series,lambda:http(nrf),deadline,.5) for _ in range(clients)]
        udr_job=pool.submit(series,lambda:http(udr),deadline,.8)
        mongo_job=pool.submit(series,mongo_probe,deadline,.8)
        nrf_rows=[r for f in nrf_jobs for r in f.result()]
        udr_rows=udr_job.result()
        mongo_rows=mongo_job.result()
    time.sleep(max(0,deadline-time.monotonic()))
    after=cpu_snapshot("open5gs-nrfd.service")
    udr_end=invocation("open5gs-udrd.service")
    return dict(window=wid,offered_clients=clients,start_ts=start,end_ts=time.time(),nrf_http=nrf_rows,udr_http=udr_rows,
                nrf_cpu=cpu_delta(before,after),mongo=mongo_rows,
                udr_invocation_start=udr_start,udr_invocation_end=udr_end)


def seed_subscriber(container):
    # Synthetic local test subscriber, no actual subscriber data or credentials.
    doc=dict(imsi=IMSI, schema_version=1, subscriber_status=0,
             operator_determined_barring=0,network_access_mode=0,
             subscribed_rau_tau_timer=12,
             ambr={"downlink":{"value":1,"unit":3},"uplink":{"value":1,"unit":3}},
             security={"k":"0123456789abcdef0123456789abcdef","opc":"0123456789abcdef0123456789abcdef",
                       "amf":"8000","sqn":0},
             slice=[{"sst":1,"default_indicator":True,"session":[{"name":"internet","type":3,
                 "ambr":{"downlink":{"value":1,"unit":3},"uplink":{"value":1,"unit":3}},
                 "qos":{"index":9,"arp":{"priority_level":8,"pre_emption_capability":1,
                                           "pre_emption_vulnerability":1}}}]}])
    js="db.subscribers.replaceOne({imsi:"+json.dumps(IMSI)+"},"+json.dumps(doc)+",{upsert:true})"
    cmd(["docker","exec",container,"mongosh","--quiet","open5gs","--eval",js])


def restore(container):
    subprocess.run(["docker","unpause",container],capture_output=True,timeout=20,check=False)
    cmd(["sudo","systemctl","set-property","--runtime","open5gs-nrfd.service","CPUQuota="])
    # Recovery is verified by subsequent probes, never inserted into observations.


def acquire(endpoints,container,out,seed,*,vary_load=True):
    secret=bytes.fromhex(os.environ["OPEN5GS_V9_KIE_SECRET"])
    if len(secret)<32:
        raise ValueError("A fresh 256-bit laboratory signing key is required")
    if not re.fullmatch("[a-f0-9]{12,64}",container):
        raise ValueError("A runner-local Docker service container ID is required")
    image=cmd(["docker","inspect","--format","{{.Config.Image}}",container])
    if not image.startswith("mongo:"):
        raise ValueError("Refusing to manipulate a non-Mongo service container")
    document=json.loads(endpoints.read_text())
    nrf=endpoint(document,"nrf")+"/nnrf-nfm/v1/nf-instances"
    udr=endpoint(document,"udr")+f"/nudr-dr/v1/subscription-data/imsi-{IMSI}/99970/provisioned-data/am-data"
    out.mkdir(parents=True,exist_ok=True)
    seed_subscriber(container)
    restore(container)
    preflight={"nrf":[http(nrf,2) for _ in range(3)],"udr":[http(udr,2) for _ in range(3)],
               "mongo":mongo_probe(),"cpu":cpu_snapshot("open5gs-nrfd.service")}
    (out/"preflight.json").write_text(json.dumps(preflight,indent=2))
    if (not all(x["ok"] for x in preflight["nrf"]+preflight["udr"])
            or not preflight["mongo"]["ok"] or preflight["cpu"] is None):
        raise RuntimeError("Preflight failed: real successful SBI reads and cgroup telemetry required")
    plan=[]
    rng=random.Random(seed)
    for cycle in range(CYCLES):
        phases=[(p,masked) for p in PHASES for masked in (False,True)]; rng.shuffle(phases)
        plan.extend((cycle,phase,masked) for phase,masked in phases)
    (out/"plan.json").write_text(json.dumps(dict(seed=seed,plan=plan,
        calibration_windows=CAL_WINDOWS,baseline_windows=BASE_WINDOWS,window_s=WINDOW,vary_load=vary_load),indent=2))
    wid=0
    with (out/"observations.jsonl").open("w",buffering=1) as obs, (out/"evaluation_labels.csv").open("w",newline="",buffering=1) as labels, (out/"kie_reports.jsonl").open("w",buffering=1) as reports, (out/"report_adapter_observations.jsonl").open("w",buffering=1) as local_obs:
        writer=csv.writer(labels);writer.writerow(["window","phase","cycle","report_modified"])
        def record(phase,cycle,n,masked=False):
            nonlocal wid
            for _ in range(n):
                clients = (4 if (wid%2 if cycle<0 else cycle%2)==0 else 8) if vary_load else 8
                # The report adapter samples the same host separately from the external
                # observer. It is not instrumentation inside the actual NF.
                local_before=cpu_snapshot("open5gs-nrfd.service")
                with ThreadPoolExecutor(max_workers=2) as pool:
                    external=pool.submit(collect_window,wid,nrf,udr,clients)
                    local=pool.submit(series,lambda:http(udr),time.monotonic()+WINDOW,.8)
                    row=external.result()
                    local_udr=local.result()
                local_after=cpu_snapshot("open5gs-nrfd.service")
                local_cpu=cpu_delta(local_before,local_after)
                local_obs.write(json.dumps(dict(window=wid,nrf_cpu=local_cpu,udr_http=local_udr))+"\n")
                nrf_flag=throttle_flag(local_cpu)
                udr_flag=failure_flag(local_udr)
                # Controlled report manipulation, not an actual intrusion.
                # Mask only the target field; on healthy windows inject a
                # false resource claim. Keep unavailable data unknown.
                target="udr_failed" if phase=="udr_dependency_unavailable" else "nrf_throttled"
                payload=dict(window=wid,seed=seed,nrf_throttled=nrf_flag,udr_failed=udr_flag)
                if masked and payload[target] is not None:
                    payload[target]=not payload[target]
                reports.write(json.dumps(sign_report(payload,secret))+"\n")
                obs.write(json.dumps(row)+"\n")
                writer.writerow([wid,phase,cycle,int(masked)]);wid+=1
        try:
            record("calibration",-1,CAL_WINDOWS)
            record("baseline",-1,BASE_WINDOWS)
            for cycle,phase,masked in plan:
                print(f"cycle={cycle} phase={phase} modified_report={masked}",flush=True)
                if phase=="nrf_cpu_constraint":
                    cmd(["sudo","systemctl","set-property","--runtime","open5gs-nrfd.service","CPUQuota=1%"])
                elif phase=="udr_dependency_unavailable":
                    cmd(["docker","pause",container])
                try:
                    record(phase,cycle,3,masked)
                finally:
                    restore(container)
                # Retain washout in the data, but do not label it as normal.
                record("washout",cycle,3)
                recovery={"nrf":http(nrf,2),"udr":http(udr,2),"mongo":mongo_probe()}
                if not all(r["ok"] for r in recovery.values()):
                    (out/f"recovery_failed_{wid}.json").write_text(json.dumps(recovery,indent=2))
                    raise RuntimeError("Recovery failed; do not silently relabel or restart the NF")
        finally:
            restore(container)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--endpoints",type=Path,required=True)
    p.add_argument("--mongo-container",required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--vary-load",action="store_true")
    a=p.parse_args()
    acquire(a.endpoints,a.mongo_container,a.out,a.seed,vary_load=a.vary_load)
