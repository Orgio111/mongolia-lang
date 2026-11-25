"""Check the numerical, sampling and primary timing criteria on two recorded runs."""
import argparse
import json
import statistics
from pathlib import Path

from phase18_kernel import PARENT


def check(paths):
    seeds = set()
    host = None
    for path in paths:
        data = json.loads(path.read_text())
        system = (data["model"], data["cpu"], data["cc"],data["host"],data["flags"])
        if host is None:
            host = system
        if data["parent"]!=PARENT or system!=host or data["seed"] in seeds:
            raise ValueError(f"{path}: mismatched baseline/host or repeated seed")
        seeds.add(data["seed"])
        if not all(data["validation"].get(key)=="3322 shape/input cases" for key in ("phase17","phase18")):
            raise ValueError(f"{path}: missing numerical conformance")
        for n,case in data["results"].items():
            old,new = (case["ns_per_call"][k] for k in ("phase17","phase18"))
            if len(old)!=15 or len(new)!=15 or min(*old,*new)<=0:
                raise ValueError(f"{path}: incomplete timing block")
            ratio = statistics.median(new)/statistics.median(old)
            if n=="4" and (ratio>0.90 or case["paired_speedup_ci95"][0]<=1.10):
                raise ValueError(f"{path}: primary 4×4 threshold missed")
            if n!="4" and ratio>1.10:
                print(f"Review {path.name}: {n}×{n} median time increased by {ratio-1:.1%}")
        if set(data["results"])!={"1","2","3","4"}:
            raise ValueError(f"{path}: missing shapes")
        print(f"{path.name}: strict 4×4 gate met")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("samples",type=Path,nargs=2)
    check(ap.parse_args().samples)
