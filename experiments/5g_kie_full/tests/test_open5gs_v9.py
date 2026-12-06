import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from v9_reporting import sign_report,compare_report,throttle_flag,failure_flag
from score_open5gs_v9 import assess,evaluate

KEY=b"x"*32
def test_report_integrity_distinct_from_truth():
    p=dict(seed=1,window=42,nrf_throttled=False,udr_failed=False)
    signed=sign_report(p,KEY)
    d=compare_report(signed,KEY,1,42,dict(nrf_throttled=True,udr_failed=False))
    assert d["authenticated"] and d["coverage"] and d["contradiction"]
    assert compare_report(signed,KEY,1,43,dict(nrf_throttled=True,udr_failed=False))["contradiction"] is None
    signed["payload"]["nrf_throttled"]=True
    assert not compare_report(signed,KEY,1,42,dict(nrf_throttled=True,udr_failed=False))["authenticated"]

def test_unknown_not_normal():
    p=dict(seed=1,window=42,nrf_throttled=None,udr_failed=False)
    d=compare_report(sign_report(p,KEY),KEY,1,42,dict(nrf_throttled=True,udr_failed=False))
    assert d["contradiction"] is None and not d["coverage"]
    assert throttle_flag(None) is None and failure_flag([]) is None

def test_acquisition_contract():
    import pytest
    with pytest.raises(ValueError):
        assess([],[],KEY,1)
