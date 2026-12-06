from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from run_open5gs_joint_fault import score_joint, restart_evidence


def event(**kw):
    return dict(ts=100.,nf="udm",external_event="nrf_udm_association",
                concealment_alarm=False,integrity_alarm=False,state="acknowledged") | kw


def samples(change=True, failure=True, nf="udm"):
    return [dict(nf=nf,generation_ts=t-.05,probe_ts=t,invocation="a" if t<98 or not change else "b",
                 tcp_ready=not(failure and t in (97.5,98.))) for t in (90+i*.5 for i in range(33))]


def test_requires_two_independent_observations_and_association():
    assert restart_evidence(event(),samples())["fault_supported"]
    assert not restart_evidence(event(),samples(change=False))["fault_supported"]
    assert not restart_evidence(event(),samples(failure=False))["fault_supported"]
    assert not restart_evidence(event(),samples(nf="nrf"))["fault_supported"]
    assert not restart_evidence(event(external_event="other"),samples())["fault_supported"]


def test_security_preserved_and_joint_requires_both():
    assert score_joint(event(concealment_alarm=True,state="unacknowledged"),samples())["joint_state"]=="joint_security_and_restart"
    assert score_joint(event(concealment_alarm=True,state="unacknowledged"),[])["security_indicator"]
    assert score_joint(event(state="insufficient_reports"),samples())["joint_state"]=="restart_security_unresolved"


def test_labels_are_not_inputs_and_missing_is_unknown():
    assert score_joint(event(audit_phase="hidden_udm_restart"),samples())==score_joint(event(audit_phase="baseline"),samples())
    assert restart_evidence(event(),[])["fault_state"]=="insufficient_coverage"


def test_unrelated_failure_not_corroboration():
    s=samples(failure=False)
    s[1]["tcp_ready"]=False
    assert not restart_evidence(event(),s)["fault_supported"]
