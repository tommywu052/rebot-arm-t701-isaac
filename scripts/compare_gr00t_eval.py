"""Compare the completed policies on the same twenty held-out seeds."""

import argparse
import json
from pathlib import Path


def compare(output):
    expert, policy = [json.loads((output / mode / "collection.json").read_text(encoding="utf-8"))
                      for mode in ("expert", "policy")]
    if any(report["status"] != "passed" for report in (expert, policy)):
        raise ValueError("Both rollout batches must finish before comparison")
    seeds = [entry["seed"] for entry in policy["episodes"]]
    if len(seeds) != 20 or len(set(seeds)) != 20 or seeds != [entry["seed"] for entry in expert["episodes"]]:
        raise ValueError("Comparison requires the same 20 held-out seeds")
    checkpoints = {entry["policy"]["checkpoint"] for entry in policy["episodes"]}
    if len(checkpoints) != 1 or any(entry.get("cuMotion_calls", 0) for entry in policy["episodes"]):
        raise ValueError("Policy rollouts must use the same checkpoint without cuMotion commands")
    result = {"seeds": seeds, "checkpoint": checkpoints.pop(),
              "policy_collision_guard": policy.get("collision_guard", "enforce"),
              "policy_max_steps": policy.get("policy_max_steps"), "episodes": []}
    for reference, model in zip(expert["episodes"], policy["episodes"], strict=True):
        result["episodes"].append({"seed": model["seed"], "expert_passed": reference["passed"],
                                   "policy_passed": model["passed"]})
    for report in (expert, policy):
        successes = sum(entry["passed"] for entry in report["episodes"])
        result[report["mode"]] = {"successes": successes, "total": len(seeds), "rate": successes / len(seeds)}
    (output / "comparison.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({mode: result[mode] for mode in ("expert", "policy")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    compare(parser.parse_args().output)
