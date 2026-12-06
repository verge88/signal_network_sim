"""Laboratory signed report adapter and three-valued comparison.
This is not a compromise of an actual NF. HMAC proves report integrity, not truth.
"""
import hashlib
import hmac
import json

FIELDS=("nrf_throttled","udr_failed")

def throttle_flag(cpu):
    if cpu is None:
        return None
    return bool(cpu["nr_periods"]>=1 and cpu["nr_throttled"]>=2 and
                cpu["nr_throttled"]/cpu["nr_periods"]>=.20)

def failure_flag(probes):
    if len(probes)<4:
        return None
    bad=sum(not p["ok"] for p in probes)
    return bad>=2 and bad/len(probes)>=.25

def canonical(payload):
    return json.dumps(payload,sort_keys=True,separators=(",",":"),allow_nan=False).encode()

def sign_report(payload,key):
    return {"payload":payload,"hmac":hmac.new(key,canonical(payload),hashlib.sha256).hexdigest()}

def compare_report(report,key,seed,window,external):
    try:
        p=report["payload"]
        valid=(set(p)=={"seed","window",*FIELDS} and
               type(p["seed"]) is int and type(p["window"]) is int and
               p["seed"]==seed and p["window"]==window and
               all(p[f] is None or type(p[f]) is bool for f in FIELDS) and
               hmac.compare_digest(sign_report(p,key)["hmac"],report["hmac"]))
    except (KeyError,TypeError,ValueError):
        valid=False
    if not valid:
        return {"authenticated":False,"contradiction":None,"coverage":False,
                **{f+"_contradiction":None for f in FIELDS}}
    d={f+"_contradiction":None if p[f] is None or external[f] is None
       else p[f]!=external[f] for f in FIELDS}
    vals=list(d.values())
    return {"authenticated":True,"contradiction":True if True in vals else
            (False if all(v is False for v in vals) else None),
            "coverage":all(v is not None for v in vals),**d}
