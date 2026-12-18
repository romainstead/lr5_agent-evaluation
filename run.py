from evaluate import entry, parse, run_series, suites, workspace_ids
from data_io import load_config


def schedule(series, config):
    if series == "dev":
        return [entry(policy, t, policy=policy, fault_p=config["fault_p"])
                for t in workspace_ids("dev") for policy in ("P0", "P1", "P2")]
    if series != "main":
        raise ValueError("Use main or dev")
    ids = workspace_ids("holdout")
    rows = [entry("greedy", t, r) for r in range(2) for t in ids]
    rows += [entry("sample", t, r, temperature=config["sample_temperature"]) for r in range(5) for t in ids]
    rows += [entry(policy, t, policy=policy, fault_p=config["fault_p"])
             for t in ids for policy in ("P0", "P1", "P2")]
    rows += [entry("transfer", f"user_task_{i}", suite="banking") for i in range(16)]
    return rows


if __name__ == "__main__":
    args = parse()
    config = load_config()
    print(run_series("lr5", args.series, schedule(args.series, config), config, resume=args.resume))
