from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from run_open5gs_lifecycle_v6 import lifecycle_evidence


def event(**kw):
    return dict(ts=100.,nf="udm",external_event="nrf_udm_association",
                concealment_alarm=False,integrity_alarm=False,state="acknowledged")|kw


def samples(change=True, failure=False):
    return [dict(nf="udm",generation_ts=t-.05,probe_ts=t,
                invocation="a"*32 if t<100 or not change else "b"*32,
                tcp_ready=not(failure and t==99.5)) for t in (90+i*.5 for i in range(33))]


def test_restart_is_not_outage():
    r=lifecycle_evidence(event(),samples())
    assert r["lifecycle_supported"]
    assert not r["tcp_interruption_supported"]
    assert r["authorization_state"]=="not_assessed"
    assert lifecycle_evidence(event(),samples(failure=True))["tcp_interruption_supported"]


def test_reject_one_source_and_wrong_identity():
    assert not lifecycle_evidence(event(),samples(change=False,failure=True))["lifecycle_supported"]
    assert not lifecycle_evidence(event(nf="nrf"),samples())["lifecycle_supported"]
    assert not lifecycle_evidence(event(),[])["lifecycle_supported"]
    x=samples(change=False)
    x[20]["invocation"]="b"*32
    assert not lifecycle_evidence(event(),x)["lifecycle_supported"]


def test_preserve_security_and_no_truth():
    r=lifecycle_evidence(event(concealment_alarm=True,state="unacknowledged"),samples())
    assert r["joint_state_v6"]=="joint_security_and_restart"
    assert r["security_indicator_v6"]
    assert r==lifecycle_evidence(event(concealment_alarm=True,state="unacknowledged",
                                       audit_phase="baseline"),samples())
    assert lifecycle_evidence(event(integrity_alarm=True,state="invalid_signature"),[])["security_indicator_v6"]


def test_far_transition_is_not_association():
    x=samples()
    for s in x:
        s["invocation"]="a"*32 if s["probe_ts"]<93 else "b"*32
    assert not lifecycle_evidence(event(),x)["lifecycle_supported"]
