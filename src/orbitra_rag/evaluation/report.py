"""Markdown reports: one report per evaluation run + a history table comparing all runs."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from ..config import PROJECT_ROOT
from .dataset import CONDITIONS

REPORTS_DIR = PROJECT_ROOT / "reports"
RUNS_DIR = REPORTS_DIR / "runs"
COND_ORDER = [*CONDITIONS, "ALL"]


def _pct(x) -> str:
    return "—" if x is None or x != x else f"{x:.1%}"


def _num(x, fmt: str = ".2f") -> str:
    return "—" if x is None or x != x else format(x, fmt)


def headline(summary: dict) -> dict:
    """The two target metrics + guardrails, taken from a run summary."""
    retr = summary.get("retrieval", {}).get("none", {}).get("ALL", {})
    e2e = summary.get("e2e", {}).get("ALL", {})
    return {
        "M1 context hit@5": retr.get("hit@5"),
        "MRR@5": retr.get("mrr"),
        "M3 context precision": retr.get("ctx_precision"),
        "chunks sent": retr.get("ctx_n"),
        "M2 answer pass rate": e2e.get("pass_rate"),
        "mean correctness": e2e.get("correctness"),
        "faithfulness": e2e.get("faithfulness"),
        "OOS refusal": e2e.get("oos_refusal"),
        "latency p50": e2e.get("latency_p50"),
        "latency p95": e2e.get("latency_p95"),
        "tokens/answer": e2e.get("tokens_avg"),
        "LLM calls/answer": e2e.get("llm_calls_avg"),
        "error rate": e2e.get("error_rate"),
    }


def render_run(summary: dict, e2e_records: list[dict] | None) -> str:
    cfg = summary["config"]
    lines = [
        f"# Evaluation run `{summary['run']}`",
        "",
        f"*Generated {summary['finished']} by `scripts/run_eval.py`.*",
        "",
        "## Configuration",
        "",
        "```json",
        json.dumps(cfg, indent=2, ensure_ascii=False),
        "```",
    ]

    retr = summary.get("retrieval")
    if retr:
        lines += ["", "## Retrieval (chunk-level, answerable questions)", ""]
        for mode, title in (("none", "No product filter (default UI)"), ("product", "With product filter")):
            if mode not in retr:
                continue
            lines += [f"**{title}**", "", "| Condition | n | hit@1 | hit@3 | hit@5 | recall@5 | MRR@5 | chunks sent | context precision | context recall |", "|---|---|---|---|---|---|---|---|---|---|"]
            for cond in COND_ORDER:
                m = retr[mode].get(cond)
                if m:
                    name = f"**{cond}**" if cond == "ALL" else cond
                    lines.append(
                        f"| {name} | {m['n']} | {_pct(m['hit@1'])} | {_pct(m['hit@3'])} | {_pct(m['hit@5'])} "
                        f"| {_pct(m['recall@5'])} | {_num(m['mrr'], '.3f')} | {_num(m.get('ctx_n'))} "
                        f"| {_pct(m.get('ctx_precision'))} | {_pct(m.get('ctx_recall'))} |"
                    )
            lines.append("")

    e2e = summary.get("e2e")
    if e2e:
        lines += [
            f"## End-to-end answer quality (LLM judge, no product filter, top-{cfg['top_k']})",
            "",
            "| Condition | n | pass rate | correctness (0-5) | faithfulness | OOS refusal | false refusal | context hit@5 | latency p50 / p95, s | tokens | LLM calls | errors |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for cond in COND_ORDER:
            m = e2e.get(cond)
            if m:
                name = f"**{cond}**" if cond == "ALL" else cond
                lines.append(
                    f"| {name} | {m['n']} | {_pct(m['pass_rate'])} | {_num(m['correctness'])} | {_pct(m['faithfulness'])} "
                    f"| {_pct(m['oos_refusal'])} | {_pct(m['false_refusal'])} | {_pct(m['context_hit@5'])} "
                    f"| {_num(m['latency_p50'])} / {_num(m['latency_p95'])} | {_num(m['tokens_avg'], '.0f')} "
                    f"| {_num(m['llm_calls_avg'], '.1f')} | {m['errors']} |"
                )
        lines.append("")

    if e2e_records:
        failed = [r for r in e2e_records if not r.get("passed")]
        lines += [f"## Failed end-to-end cases ({len(failed)})", ""]
        if failed:
            lines += ["| Case | Score | Context hit | Query | Judge reason |", "|---|---|---|---|---|"]
            for r in failed:
                reason = r.get("error") or r.get("reason", "")
                hit = "—" if "context_hit" not in r else ("yes" if r["context_hit"] else "**no**")
                query = r["query"].replace("|", "/")
                lines.append(f"| {r['case_id']} | {r.get('correctness')} | {hit} | {query} | {reason.replace('|', '/')} |")
        lines.append("")
    return "\n".join(lines)


def write_run(run: str, config: dict, summary_parts: dict, records: dict[str, list[dict]]) -> Path:
    run_dir = RUNS_DIR / run
    run_dir.mkdir(parents=True, exist_ok=True)
    summary_path = run_dir / "summary.json"
    previous = json.loads(summary_path.read_text("utf-8")) if summary_path.exists() else {}
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    summary = {
        **previous,
        **summary_parts,
        "run": run,
        "config": config,
        "created": previous.get("created", previous.get("finished", now)),  # history order = first run
        "finished": now,
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), "utf-8")
    for stage, recs in records.items():
        with (run_dir / f"{stage}_records.jsonl").open("w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    e2e_path = run_dir / "e2e_records.jsonl"
    e2e_records = (
        [json.loads(line) for line in e2e_path.read_text("utf-8").splitlines() if line.strip()] if e2e_path.exists() else None
    )
    (run_dir / "report.md").write_text(render_run(summary, e2e_records), "utf-8")
    write_history()
    return run_dir


def write_history() -> Path:
    """reports/history.md - headline metrics of every run, oldest first."""
    runs = []
    for path in sorted(RUNS_DIR.glob("*/summary.json")):
        s = json.loads(path.read_text("utf-8"))
        runs.append((s.get("created", s.get("finished", "")), s["run"], headline(s)))
    runs.sort()
    keys = list(headline({}).keys())
    lines = [
        "# Evaluation history",
        "",
        "Headline metrics of every evaluation run (all 5 query conditions; see `reports/runs/<run>/report.md`).",
        "",
        "| Run | " + " | ".join(keys) + " |",
        "|---|" + "---|" * len(keys),
    ]
    for _, run, h in runs:
        cells = []
        for k in keys:
            v = h[k]
            if k.startswith("latency"):
                cells.append(_num(v) + (" s" if v == v and v is not None else ""))
            elif k in ("MRR@5", "mean correctness", "LLM calls/answer", "chunks sent"):
                cells.append(_num(v))
            elif k == "tokens/answer":
                cells.append(_num(v, ".0f"))
            else:
                cells.append(_pct(v))
        lines.append(f"| `{run}` | " + " | ".join(cells) + " |")
    path = REPORTS_DIR / "history.md"
    path.write_text("\n".join(lines) + "\n", "utf-8")
    return path
