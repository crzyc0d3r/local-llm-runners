"""Benchmark the same prompt across every available runner.

Each run streams the answer and records:

* ``ttft_s`` - time to first token, measured from the streamed chunks
* ``total_s`` - wall-clock time of the whole request
* ``completion_tokens`` - server-reported when available, otherwise the
  number of streamed text chunks (flagged with ``tokens_estimated``)
* ``tokens_per_s`` - decode throughput derived from the above

Runs are sequential on purpose: benchmarking two engines at the same time
on one machine would make both look slow.  :func:`format_table` is a small
dependency-free ASCII table writer that the CLI reuses.
"""
from __future__ import annotations

import json
import statistics
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

from .base import Runner
from .http import RunnerError

Progress = Optional[Callable[[str], None]]


@dataclass
class BenchRun:
    index: int
    ok: bool
    ttft_s: Optional[float] = None
    total_s: Optional[float] = None
    tokens_per_s: Optional[float] = None
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    tokens_estimated: bool = False
    error: Optional[str] = None
    text: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return dict(self.__dict__)


@dataclass
class BenchSummary:
    runner: str
    base_url: str
    model: str
    runs: List[BenchRun] = field(default_factory=list)

    @property
    def ok_runs(self) -> List[BenchRun]:
        return [run for run in self.runs if run.ok]

    @property
    def errors(self) -> List[BenchRun]:
        return [run for run in self.runs if not run.ok]

    def _values(self, attr: str) -> List[float]:
        return [getattr(run, attr) for run in self.ok_runs if getattr(run, attr) is not None]

    def _mean(self, attr: str) -> Optional[float]:
        values = self._values(attr)
        return statistics.fmean(values) if values else None

    @property
    def mean_ttft_s(self) -> Optional[float]:
        return self._mean("ttft_s")

    @property
    def mean_total_s(self) -> Optional[float]:
        return self._mean("total_s")

    @property
    def mean_tokens_per_s(self) -> Optional[float]:
        return self._mean("tokens_per_s")

    @property
    def best_tokens_per_s(self) -> Optional[float]:
        values = self._values("tokens_per_s")
        return max(values) if values else None

    @property
    def mean_completion_tokens(self) -> Optional[float]:
        return self._mean("completion_tokens")

    @property
    def tokens_estimated(self) -> bool:
        return any(run.tokens_estimated for run in self.ok_runs)

    @property
    def first_error(self) -> Optional[str]:
        for run in self.errors:
            if run.error:
                return run.error
        return None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "runner": self.runner,
            "base_url": self.base_url,
            "model": self.model,
            "ok_runs": len(self.ok_runs),
            "total_runs": len(self.runs),
            "mean_ttft_s": self.mean_ttft_s,
            "mean_total_s": self.mean_total_s,
            "mean_tokens_per_s": self.mean_tokens_per_s,
            "best_tokens_per_s": self.best_tokens_per_s,
            "mean_completion_tokens": self.mean_completion_tokens,
            "tokens_estimated": self.tokens_estimated,
            "first_error": self.first_error,
            "runs": [run.to_dict() for run in self.runs],
        }


def _one_run(
    runner: Runner,
    prompt: str,
    index: int,
    model: str,
    max_tokens: int,
    temperature: float,
    mode: str,
) -> BenchRun:
    try:
        if mode == "chat":
            stream = runner.chat(
                [{"role": "user", "content": prompt}],
                model=model, max_tokens=max_tokens, temperature=temperature, stream=True,
            )
        else:
            stream = runner.generate(prompt, model=model, max_tokens=max_tokens, temperature=temperature, stream=True)
        result = stream.result  # type: ignore[union-attr]  # drains the stream
    except RunnerError as exc:
        return BenchRun(index=index, ok=False, error=str(exc))
    return BenchRun(
        index=index,
        ok=True,
        ttft_s=result.ttft_s,
        total_s=result.total_s,
        tokens_per_s=result.tokens_per_s,
        prompt_tokens=result.prompt_tokens,
        completion_tokens=result.completion_tokens,
        tokens_estimated=result.tokens_estimated,
        text=result.text,
    )


def benchmark_runner(
    runner: Runner,
    prompt: str,
    runs: int = 3,
    max_tokens: int = 128,
    temperature: float = 0.0,
    model: Optional[str] = None,
    mode: str = "chat",
    warmup: bool = True,
    on_progress: Progress = None,
) -> BenchSummary:
    """Run ``prompt`` ``runs`` times on one runner and summarise the timings.

    ``mode`` is ``"chat"`` (one user message) or ``"generate"`` (raw prompt).
    With ``warmup=True`` an extra, unrecorded run loads the model first so the
    first measured run does not pay for model loading.
    """
    if mode not in ("chat", "generate"):
        raise ValueError("mode must be 'chat' or 'generate'")
    report = on_progress or (lambda message: None)
    try:
        resolved = runner.resolve_model(model)
    except RunnerError as exc:
        report(f"{runner.name}: skipped ({exc})")
        return BenchSummary(
            runner=runner.name,
            base_url=runner.base_url,
            model=model or "?",
            runs=[BenchRun(index=i, ok=False, error=str(exc)) for i in range(runs)],
        )
    summary = BenchSummary(runner=runner.name, base_url=runner.base_url, model=resolved)
    if warmup:
        report(f"{runner.name}/{resolved}: warmup")
        _one_run(runner, prompt, -1, resolved, max_tokens, temperature, mode)
    for index in range(runs):
        run = _one_run(runner, prompt, index, resolved, max_tokens, temperature, mode)
        summary.runs.append(run)
        if run.ok:
            report(
                f"{runner.name}/{resolved}: run {index + 1}/{runs} "
                f"ttft={_fmt(run.ttft_s, 3)}s tok/s={_fmt(run.tokens_per_s, 1)} total={_fmt(run.total_s, 2)}s"
            )
        else:
            report(f"{runner.name}/{resolved}: run {index + 1}/{runs} failed: {run.error}")
    return summary


def run_benchmark(
    runners: Iterable[Runner],
    prompt: str,
    runs: int = 3,
    max_tokens: int = 128,
    temperature: float = 0.0,
    model: Optional[str] = None,
    mode: str = "chat",
    warmup: bool = True,
    on_progress: Progress = None,
) -> List[BenchSummary]:
    """Benchmark every runner in turn with the same settings."""
    return [
        benchmark_runner(runner, prompt, runs, max_tokens, temperature, model, mode, warmup, on_progress)
        for runner in runners
    ]


def summaries_to_json(summaries: Sequence[BenchSummary]) -> str:
    return json.dumps([summary.to_dict() for summary in summaries], indent=2)


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #
def _fmt(value: Optional[float], digits: int = 2) -> str:
    if value is None:
        return "-"
    return f"{value:.{digits}f}"


def format_table(headers: Sequence[str], rows: Iterable[Sequence[Any]], align: Optional[Sequence[str]] = None) -> str:
    """Render an ASCII table; ``align`` holds ``"<"`` or ``">"`` per column."""
    str_rows = [["" if cell is None else str(cell) for cell in row] for row in rows]
    widths = [len(h) for h in headers]
    for row in str_rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    aligns = list(align) if align else ["<"] * len(headers)

    def line(cells: Sequence[str]) -> str:
        return "  ".join(f"{cell:{aligns[i]}{widths[i]}}" for i, cell in enumerate(cells)).rstrip()

    out = [line(list(headers)), "  ".join("-" * w for w in widths)]
    out.extend(line(row) for row in str_rows)
    return "\n".join(out)


def format_bench_table(summaries: Sequence[BenchSummary]) -> str:
    headers = ["runner", "model", "ok/runs", "ttft s", "tok/s", "best tok/s", "total s", "tokens", "note"]
    align = ["<", "<", ">", ">", ">", ">", ">", ">", "<"]
    rows = []
    for s in summaries:
        notes = []
        if s.tokens_estimated:
            notes.append("tokens counted from chunks")
        if s.first_error:
            notes.append(f"error: {s.first_error}")
        rows.append(
            [
                s.runner,
                s.model,
                f"{len(s.ok_runs)}/{len(s.runs)}",
                _fmt(s.mean_ttft_s, 3),
                _fmt(s.mean_tokens_per_s, 1),
                _fmt(s.best_tokens_per_s, 1),
                _fmt(s.mean_total_s, 2),
                _fmt(s.mean_completion_tokens, 0),
                "; ".join(notes),
            ]
        )
    return format_table(headers, rows, align)
