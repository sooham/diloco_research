"""Aggregate completed CIFAR-100 endpoints; reject smoke results/duplicate seeds."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    groups = defaultdict(list)
    for path in sorted(args.root.rglob("result.json")):
        result = json.loads(path.read_text())
        if result["dataset"] != "cifar100" or not result["completed_schedule"]:
            continue
        metadata = json.loads((path.parent / "metadata.json").read_text())
        contract = metadata["contract"]
        config = dict(contract["config"])
        seed, mask_seed = config.pop("seed"), config.pop("mask_seed")
        # Keep changed optimizers, model widths, devices and source revisions in
        # separate groups instead of pooling incompatible runs into one number.
        key = json.dumps({"config": config, "source_sha256": contract["source_sha256"],
                          "engine": contract["engine"], "device": contract["device"],
                          "placement": contract.get("placement"),
                          "monitoring": contract.get("monitoring"),
                          "torch_version": contract["torch_version"]}, sort_keys=True)
        if any(item["seed"] == seed for item in groups[key]):
            raise ValueError(f"Duplicate completed seed {seed} in group: {path}")
        groups[key].append({"seed": seed, "mask_seed": mask_seed, "top1": result["top1_percent"],
                            "loss": result["loss"], "path": str(path)})
    rows = []
    for key, runs in groups.items():
        accuracies = [r["top1"] for r in runs]
        rows.append({**json.loads(key), "n": len(runs), "top1_mean": statistics.mean(accuracies),
                     "top1_sample_std": statistics.stdev(accuracies) if len(runs) > 1 else None,
                     "runs": runs})
    print(json.dumps({"groups": rows, "interpretation": "reconstruction results; not an exact reproduction claim"}, indent=2))


if __name__ == "__main__":
    main()
