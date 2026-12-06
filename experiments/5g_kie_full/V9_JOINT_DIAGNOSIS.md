# V9 prospective Open5GS joint diagnosis pilot

New, randomized balanced factorial lab panel (six cycles per seed, 10 fresh seeds).
Three technical conditions (healthy load, CPU constraint, dependency unavailable)
crossed with truthful or deliberately modified signed adapter reports. Both 4 and
8 offered NRF clients; 40 calibration windows, 60 separate baseline windows,
3 measured windows per scenario, 3 washout windows per scenario (316 total).
V8 untouched. Same measurements for SBI-only and resource corroboration.
SBI-only detects symptoms and is not a causal attribution comparator. Resource
constraint is an intervention, not ground truth of service outage. Report
adapter makes separate same-host measurements around the external collector;
it is not installed inside an NF. The controlled bit inversion does not model
all possible dishonest reports. HMAC authenticates integrity, not correctness.
Separate coverage, authenticated/contradictory/unknown, same-window and
same-episode joint outcomes. Delay from first observed window start, conditional
on detection. No claim of attack detection or measured survivability improvement.
Washout is reported separately. Per-run keys are deliberately not archived;
signed report verification is performed during CI, frozen decisions retained.
Do not treat windows as independent replicates. Report run-level dispersion.
