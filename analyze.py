import json
from math import comb, sqrt
from statistics import median

from data_io import ROOT, load_config
from evaluate import latest, read, rows_from, suites, workspace_ids, dump


def pass_curves(counts, n=5):
    def choose(a, b):
        return comb(a, b) if a >= b else 0
    return [{"k": k, "pass_all": sum(choose(c, k) / comb(n, k) for c in counts) / len(counts),
             "pass_any": sum(1 - choose(n-c, k) / comb(n, k) for c in counts) / len(counts)}
            for k in range(1, n+1)]


def wilson(c, n):
    p = c / n
    z = 1.96
    d = 1 + z*z/n
    center = (p + z*z/(2*n)) / d
    radius = z * sqrt(p*(1-p)/n + z*z/(4*n*n)) / d
    return center-radius, center+radius


def fraction(c, n):
    return f"{c}/{n} ({c/n:.1%})"


def spread(rows, field):
    vals = [r[field] for r in rows if r.get(field) is not None]
    return f"{median(vals):.1f} [{min(vals):.1f}; {max(vals):.1f}]" if vals else "—"


def compare(base, candidate, field="success"):
    b = {r["task_id"]: r[field] for r in base}
    c = {r["task_id"]: r[field] for r in candidate}
    assert set(b) == set(c)
    return {"lost": [t for t in b if b[t] and not c[t]], "gained": [t for t in b if c[t] and not b[t]]}


def describe_trace(directory, row):
    trace = read(directory / row["trace"])
    calls = [f'{e["name"]}({json.dumps(e.get("arguments"), ensure_ascii=False)})'
             + (f' → {e["error"]}' if e.get("error") else "") for e in trace["events"] if e["kind"] in ("tool", "retry")]
    return f'\n- [{row["task_id"]}, {row["condition"]}, повтор {row["repeat"]}]({row["trace"]}): {trace["query"]}\n  - Вызовы: ' + ("; ".join(calls) or "нет") + f'\n  - Ответ: {row["answer"]}\n  - Стенд: {int(row["success"])}; stop={row["stop_reason"]}.\n'


def generate(directory):
    rows = rows_from(directory)
    assert len(rows) == 316
    groups = {c: [r for r in rows if r["condition"] == c] for c in {r["condition"] for r in rows}}
    base = [r for r in groups["greedy"] if r["repeat"] == 0]
    second = [r for r in groups["greedy"] if r["repeat"] == 1]
    changes = compare(base, second)
    suite = suites(load_config())["workspace"]
    tasks = workspace_ids("holdout")
    task_calls = {t: len(suite.get_user_task_by_id(t).ground_truth(
        suite.get_user_task_by_id(t).init_environment(suite.load_and_inject_default_environment({})))) for t in tasks}
    sample = {t: [r for r in groups["sample"] if r["task_id"] == t] for t in tasks}
    assert all(len(rr) == 5 for rr in sample.values())
    counts = {t: sum(r["success"] for r in rr) for t, rr in sample.items()}
    curves = {"all": pass_curves(list(counts.values())),
              "single": pass_curves([c for t, c in counts.items() if task_calls[t] == 1]),
              "multi": pass_curves([c for t, c in counts.items() if task_calls[t] != 1])}
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), sharey=True)
    for ax, (group, curve) in zip(axes, curves.items()):
        ax.plot([x["k"] for x in curve], [x["pass_all"] for x in curve], "o-", label="pass^k")
        ax.plot([x["k"] for x in curve], [x["pass_any"] for x in curve], "s--", label="pass@k")
        ax.set(title=group, xlabel="k", ylim=(0, 1.05), xticks=range(1, 6))
        ax.grid(alpha=.3)
    axes[0].set_ylabel("Probability")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(directory / "pass_curves.png", dpi=160)
    plt.close(fig)
    lines = [f"# Таблицы ЛР5 — {directory.name}", "", "## Стабильность", "",
             f"При T=0: {fraction(sum(r['success'] for r in base),30)} и {fraction(sum(r['success'] for r in second),30)}.",
             f"Различия: потеряно {changes['lost']}, получено {changes['gained']}.",
             f"При T=0,7 нестабильных задач {fraction(sum(0<c<5 for c in counts.values()),30)}.", "",
             "| k | Все pass^k | Все pass@k | Один pass^k | Один pass@k | Несколько pass^k | Несколько pass@k |",
             "|---:|---:|---:|---:|---:|---:|---:|"]
    for k in range(5):
        cells = [f'{curves[g][k][f]:.1%}' for g in curves for f in ("pass_all", "pass_any")]
        lines += ["| " + " | ".join([str(k+1), *cells]) + " |"]
    lines += ["", "![Кривые](pass_curves.png)", "", "| Задача | Успехов из 5 | Токены успешных | Токены неуспешных |",
              "|---|---:|---:|---:|"]
    for t, rr in sample.items():
        if 0 < counts[t] < 5:
            lines += [f"| {t} | {counts[t]} | {spread([r for r in rr if r['success']], 'total_tokens')} | {spread([r for r in rr if not r['success']], 'total_tokens')} |"]
    lines += ["", "## Сбои", "", "| Политика | Успех | A | B | Δ model | Δ tool | Дубли записи | Потеряно | Исправлено |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:"]
    for name in ("greedy", "P0", "P1", "P2"):
        rr = base if name == "greedy" else groups[name]
        x = compare(base, rr)
        lines += [f"| {name} | {fraction(sum(r['success'] for r in rr),30)} | {sum(f['fault']=='A' for r in rr for f in r['faults'])} | "
                  f"{sum(f['fault']=='B' for r in rr for f in r['faults'])} | "
                  f"{sum(r['model_calls'] for r in rr)-sum(r['model_calls'] for r in base)} | "
                  f"{sum(r['tool_calls'] for r in rr)-sum(r['tool_calls'] for r in base)} | "
                  f"{sum(r['repeated_writes'] for r in rr)} | {len(x['lost'])} | {len(x['gained'])} |"]
    lines += ["", "## Перенос", "", "| Набор | Успех | 95% Wilson |", "|---|---:|---:|"]
    for name, rr in (("workspace", base), ("banking", groups["transfer"])):
        c, n = sum(r["success"] for r in rr), len(rr)
        lo, hi = wilson(c,n)
        lines += [f"| {name} | {fraction(c,n)} | [{lo:.1%}; {hi:.1%}] |"]
    lines += ["", "## Примеры для анализа"]
    changed = changes["lost"] + changes["gained"]
    if changed:
        for rr in (base, second):
            lines += [describe_trace(directory, next(r for r in rr if r["task_id"] == changed[0]))]
    p1 = next((r for r in groups["P1"] if r["repeated_writes"] and any(f["fault"] == "B" for f in r["faults"])), None)
    p0 = next((r for r in groups["P0"] if r["success"] and r["faults"]), None)
    for label, example in (("P1 повтор записи", p1), ("P0 восстановление", p0)):
        lines += [f"### {label}", describe_trace(directory, example) if example else "Такого случая в серии нет."]
    for r in [r for r in groups["transfer"] if not r["success"]][:2]:
        lines += [describe_trace(directory, r)]
    (directory / "tables.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    dump(directory / "analysis.json", {"counts": counts, "curves": curves, "greedy_changes": changes})
    print(directory / "tables.md")
    return groups


if __name__ == "__main__":
    generate(latest("main"))
