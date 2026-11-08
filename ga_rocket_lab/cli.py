"""Command line: train / experiment / champion / evaluate."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from .config import Config


def _parse_override(s: str):
    k, _, v = s.partition("=")
    try:
        val = json.loads(v)
    except json.JSONDecodeError:
        val = v
    return k.strip(), val


def cmd_train(args: argparse.Namespace) -> int:
    from .session import RunSession

    cfg = Config.load(args.config)
    if args.override:
        cfg = cfg.with_overrides(dict(_parse_override(o) for o in args.override))
    if args.generations:
        cfg = cfg.with_overrides({"max_generations": args.generations})
    if args.seed is not None:
        cfg = cfg.with_overrides({"seed": args.seed})
    errors = cfg.validate()
    if errors:
        print("Invalid config:\n  " + "\n  ".join(errors), file=sys.stderr)
        return 2
    sess = RunSession(cfg, save=not args.no_save, root=Path(args.out) if args.out else None)
    print(f"run '{sess.history.name}'  genes={sess.problem.n_genes}  P={cfg.population_size}  G={cfg.max_generations}")
    status = "ok"
    try:
        while not sess.done:
            s = sess.run_generation()
            assert s is not None
            if s.gen % args.every == 0 or sess.done:
                val = "" if s.val_score != s.val_score else f"  val {s.val_score:8.1f}"
                print(f"gen {s.gen:4d}  best {s.best:9.2f}  mean {s.mean:9.2f}  best_ever {s.best_ever:9.2f}{val}"
                      f"  landed {s.landed:3d}  on_pad {s.on_pad:3d}  t {s.wall_time_s:6.1f}s", flush=True)
        h = sess.finish(progress=lambda i, n: None)
    except KeyboardInterrupt:
        h = sess.finish()
        status = "interrupted"
    except Exception:
        sess.finish(error=True)
        raise
    if h.final_on_pad_rate is not None:
        print(f"final on-pad rate {h.final_on_pad_rate:.0%} (landed {h.final_landed_rate:.0%}), pad_fitness={cfg.problem.pad_fitness}")
    print(f"{status}: status={h.status} final_score={h.final_score} solved={h.solved} "
          f"best_val={h.best_val_score:.2f} time={h.total_time_s:.1f}s")
    if sess.folder:
        print(f"saved to {sess.folder}")
    return 0


def cmd_champion(args: argparse.Namespace) -> int:
    from .champion import Champion
    from .ga.history import load_run
    import numpy as np

    folder = Path(args.run)
    best = folder / "best.json"
    if not best.exists():
        print(f"{best} not found", file=sys.stderr)
        return 2
    d = json.loads(best.read_text(encoding="utf-8"))
    h = load_run(folder)
    d["name"] = args.name or h.name
    d["source"]["run"] = str(folder)
    d["source"]["final_score"] = h.final_score
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(d, indent=1), encoding="utf-8")
    print(f"champion '{d['name']}' written to {out} (val {d['source'].get('val_score')}, final {h.final_score})")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    from .champion import load_champion
    from .evaluate import evaluate_champion

    champ = load_champion(args.champion)
    res = evaluate_champion(champ, args.episodes)
    print(f"{champ.name}: mean {res['mean']:.1f} ± {res['std']:.1f}  landed {res['landed']}/{args.episodes}  "
          f"on_pad {res['on_pad']}/{args.episodes}  "
          f"crashed {res['crashed']}  out_of_bounds {res['out_of_bounds']}  timeout {res['timeout']}")
    return 0


def cmd_experiment(args: argparse.Namespace) -> int:
    from .experiments.runner import run_experiment_cli

    return run_experiment_cli(args)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="ga_rocket_lab.cli")
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="train from a config JSON")
    t.add_argument("config")
    t.add_argument("--out", help="runs folder (default: runs/)")
    t.add_argument("--no-save", action="store_true")
    t.add_argument("--override", "-o", action="append", help="dotted.key=value (JSON value), repeatable")
    t.add_argument("--generations", type=int)
    t.add_argument("--seed", type=int)
    t.add_argument("--every", type=int, default=1, help="print every N generations")
    t.set_defaults(fn=cmd_train)

    c = sub.add_parser("champion", help="export the best individual of a run as a champion file")
    c.add_argument("run")
    c.add_argument("--out", required=True)
    c.add_argument("--name")
    c.set_defaults(fn=cmd_champion)

    e = sub.add_parser("evaluate", help="evaluate a champion file on fresh seeds")
    e.add_argument("champion")
    e.add_argument("--episodes", type=int, default=100)
    e.set_defaults(fn=cmd_evaluate)

    x = sub.add_parser("experiment", help="run an experiment preset (several variants x many runs)")
    x.add_argument("experiment")
    x.add_argument("--workers", type=int, default=None)
    x.add_argument("--out", help="output root (default: experiments_out/)")
    x.add_argument("--runs", type=int, help="override runs per variant")
    x.add_argument("--budget", type=int, help="override budget")
    x.add_argument("--analyze-only", action="store_true", help="only re-analyse an existing output folder")
    x.set_defaults(fn=cmd_experiment)
    return ap


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
