from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from score_open5gs_resource_dependency import score,calibrate


def row(bad=False,throttle=False,dep=False,stable=True):
    return dict(window=0,nrf_http=[{"ok":not bad,"duration_s":.01}]*8,
        udr_http=[{"ok":not bad,"duration_s":.01}]*5,
        nrf_cpu={"nr_periods":10,"nr_throttled":5 if throttle else 0},
        mongo=[{"ok":not dep}]*4,udr_invocation_start="a",
        udr_invocation_end="a" if stable else "b")


def test_two_witnesses():
    cuts={"nrf":.05,"udr":.05}
    assert score(row(True,True),cuts)["nrf_resource_overload"]
    assert not score(row(False,True),cuts)["nrf_resource_overload"]
    assert not score(row(True,False),cuts)["nrf_resource_overload"]
    assert score(row(True,False,True),cuts)["udr_dependency_fault"]
    assert not score(row(False,False,True),cuts)["udr_dependency_fault"]
    assert not score(row(True,False,True,False),cuts)["udr_dependency_fault"]


def test_missing_not_normal_and_no_labels():
    r=row(True,True,True)
    cuts={"nrf":.05,"udr":.05}
    assert score(r,cuts)==score(dict(r,phase="normal",fault="none"),cuts)
    r["nrf_cpu"]=None;r["mongo"]=[]
    s=score(r,cuts)
    assert not s["nrf_coverage"] and not s["udr_coverage"]
    assert not s["nrf_resource_overload"] and not s["udr_dependency_fault"]
    assert s["security_state"]=="not_assessed"


def test_calibration_fixed():
    cuts=calibrate([row() for _ in range(40)])
    assert cuts=={"nrf":.05,"udr":.05}
