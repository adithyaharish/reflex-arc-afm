"""
build_single_file.py -- merge the 3.1 RL code into ONE integrated file, like the insect
reflex-arc script (Kiru 2026-12-15): simulator, sim backend, critical-gain probe, config +
rewards, reflex controller, sensors, worlds, line loop, gym env, policies, evaluation,
PPO training with the best-safe checkpoint, and the seed pick.

  python tools/build_single_file.py          -> afm31_reflex_rl.py (next to this folder)

The modules stay the source of truth for the problem scripts (problems_2026-12-15 import
acrl); re-run this after any change so the single file is identical code. Rules:
  * project imports (acrl, ac_mode_sim, backends, probe, fit, evaluate, train_ppo) are
    dropped (inside functions they become `pass`); `C.` keeps working via C = this module
  * sys.path tweaks and `if __name__ == "__main__":` blocks are dropped
  * each module's main() is renamed <module>_main and reached by a subcommand
"""
from __future__ import annotations

import ast
import os
import re
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # ac_rl_2026-12-15
ROOT = os.path.dirname(HERE)
SOURCES = [   # (path, section title, rename main to)
    (f"{ROOT}/ac_sim_2026-12-14/ac_mode_sim.py", "SIMULATOR (AC-mode cantilever, tip-sample forces, feedback loop)", "sim_main"),
    (f"{ROOT}/twin_probe_2026-12-15/backends.py", "BACKENDS (simulator backend; real-twin backend for reference)", None),
    (f"{ROOT}/twin_probe_2026-12-15/probe.py", "PROBES (critical integral gain and loop checks)", None),
    (f"{HERE}/acrl/config.py", "CONFIG (knob ranges, observations, REWARDS v1 + v2)", None),
    (f"{HERE}/acrl/controller.py", "REFLEX CONTROLLER (knobs, reflexes, arbiter, observation)", None),
    (f"{HERE}/acrl/sensors.py", "SENSORS (rule sensors; optional learned sensors)", "sensors_main"),
    (f"{HERE}/acrl/world.py", "WORLDS (random twin-matched worlds v4, v5 = fitted to the twin)", None),
    (f"{HERE}/acrl/loop.py", "LINE LOOP + PER-LINE REWARD", None),
    (f"{HERE}/acrl/env.py", "GYM ENVIRONMENT (one step = one scan line)", None),
    (f"{HERE}/acrl/policies.py", "POLICIES (numpy PPO actor, hold policy)", None),
    (f"{HERE}/evaluate.py", "EVALUATION (grid of fixed settings, held-out comparison)", "evaluate_main"),
    (f"{HERE}/train_ppo.py", "PPO TRAINING (pinned start, noise clamp, logistic actions, best-safe checkpoint)", "train_main"),
    (f"{HERE}/pick_best_seed.py", "SEED PICK (validation worlds pick, test worlds report)", "pick_main"),
    (f"{HERE}/tests/test_controller.py", "SELF-TEST (controller rules and reward v2)", "test_main"),
    # twin run (Kiru 2026-12-15: train, pick and run on the twin with this one file + one weights file)
    (f"{ROOT}/twin_api_2026-12-15/official/afm_client.py", "OFFICIAL TWIN CLIENT (organisers' afm_client.py, unchanged)", None),
    (f"{ROOT}/problems_2026-12-15/twin_common.py", "TWIN HELPERS (connect with AFM_TWIN_KEY, tune at resonance)", None),
    (f"{HERE}/weights.py", "WEIGHTS FILE (all problems' tuners in one afm31_weights.json)", None),
    (f"{ROOT}/problems_2026-12-15/p123_scan/run_scan.py", "TWIN RUN, PROBLEMS 1-3 (same line loop as training)", "run_main"),
]
PROJECT = {"acrl", "ac_mode_sim", "backends", "probe", "fit", "evaluate", "train_ppo", "pick_best_seed",
           "afm_client", "fake_afm_client", "twin_common", "weights", "run_scan"}
OUT = os.path.join(HERE, "afm31_reflex_rl.py")


def _is_project(node) -> bool:
    if isinstance(node, ast.ImportFrom):
        mod = node.module or ""
        return node.level > 0 or mod.split(".")[0] in PROJECT
    if isinstance(node, ast.Import):
        return any(a.name.split(".")[0] in PROJECT for a in node.names)
    return False


def _drop_lines(src: str, tree: ast.Module) -> dict[int, str | None]:
    """line number (1-based) -> replacement (None = delete)."""
    out: dict[int, str | None] = {}
    body = tree.body
    if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant) \
            and isinstance(body[0].value.value, str):
        for i in range(body[0].lineno, body[0].end_lineno + 1):
            out[i] = None                                   # module docstring -> section header
    for node in body:
        drop = False
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            drop = True
        elif _is_project(node):
            drop = True
        elif isinstance(node, ast.If) and "__name__" in ast.unparse(node.test):
            drop = True
        elif isinstance(node, ast.Expr) and "sys.path" in ast.unparse(node):
            drop = True
        if drop:
            for i in range(node.lineno, node.end_lineno + 1):
                out[i] = None
    for node in ast.walk(tree):                             # project imports inside functions
        if node in body:
            continue
        if _is_project(node) or (isinstance(node, ast.Expr) and "sys.path.insert" in ast.unparse(node)):
            ind = " " * node.col_offset
            out[node.lineno] = ind + "pass  # (single file: was " + ast.unparse(node).replace("\n", " ") + ")"
            for i in range(node.lineno + 1, node.end_lineno + 1):
                out[i] = None
    return out


def main():
    parts = ['''#!/usr/bin/env python3
"""
afm31_reflex_rl.py -- Challenge 3.1 (AC-mode AFM digital twin): reflex arc + PPO tuner,
ALL IN ONE FILE (like the insect reflex-arc code). GENERATED by tools/build_single_file.py
from the modules (ac_sim, twin_probe, acrl, evaluate, train_ppo, pick_best_seed); same code.

Subcommands
  python afm31_reflex_rl.py evaluate grid --task 3 --limit 10 --worlds v5 --out eval_v5/grid_t3_L10_v5.json
  python afm31_reflex_rl.py train --task 3 --worlds v5 --limit 10 \\
         --start-json eval_v5/grid_t3_L10_v5.json --log-std-init -1 \\
         --steps 150000 --envs 8 --seed 0 --device cpu --out runs/v5_t3_L10_s0
  python afm31_reflex_rl.py evaluate eval --task 3 --limit 10 --grid ... --actor runs/.../actor.json --out ...
  python afm31_reflex_rl.py pick --problem 3 --runs runs --procs 8 --sim v5
         (also writes afm31_weights.json: every problem's choice + PPO weights, ONE file)
  python afm31_reflex_rl.py weights --grids eval_v5 --sim v5      (rebuild that file by hand)
  AFM_TWIN_KEY=afm_... python afm31_reflex_rl.py run --problem 1|2|3
         (the real twin; loads afm31_weights.json from AFM31_WEIGHTS, the current folder or
          next to this file; without it: fixed grid settings + reflexes)
  python afm31_reflex_rl.py test            (controller + reward v2 checks)
  python afm31_reflex_rl.py sim ...         (the simulator's own command line)

Reward v2 + policy changes (Kiru approved 2026-12-15; insect code), see CONFIG section:
  worst-pixel barrier 2.5 (max(0, F/limit - 0.75)/0.25)^2 | over-limit streak 1.0 min(n-1, 20)
  | crisis 3.5 above 2x limit | potential shaping on image error (0.25, gamma 0.99)
  | reward scale 0.1 + running-return normalisation | policy starts at the best fixed
  setting (action-head bias 0) | exploration std clamped [0.08, 1] | logistic-normal
  bounded actions | best-safe checkpoint kept during training (runs/<run>/best_ckpt).
Simulator v5 (2026-12-15 twin fit, --worlds v5): twin raw phase, twin sample geometry and
moduli, fitted tip-sample force law (twin_fit_2026-12-15/README.md); drive at resonance and a
6.2 um/s tip-speed cap in the controller.
Not in this file: problems 4 and 5, the offline fake twin (--fake) and the fake-twin gate
(gate.py); --centre (old twin fit) is not available here.
"""
from __future__ import annotations
''']
    for path, title, main_name in SOURCES:
        src = open(path).read()
        tree = ast.parse(src)
        repl = _drop_lines(src, tree)
        lines = src.split("\n")
        kept = []
        for i, line in enumerate(lines, start=1):
            if i in repl:
                if repl[i] is not None:
                    kept.append(repl[i])
                continue
            if line.startswith("import os as _os; _CODE_ROOT"):
                kept.append("_CODE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))")
                continue
            kept.append(line)
        text = "\n".join(kept).strip("\n")
        if main_name:
            text = re.sub(r"^def main\(", f"def {main_name}(", text, flags=re.M)
        rel = os.path.relpath(path, ROOT)
        bar = "#" * 100
        parts.append(f"\n\n{bar}\n# {title}\n# (from {rel})\n{bar}\nimport os\n\n{text}\n")
        if path.endswith("acrl/config.py"):
            parts.append("\nC = sys.modules[__name__]      # the modules use config as `C.`; here it is this file\n")
    parts.append('''

####################################################################################################
# COMMAND LINE
####################################################################################################
COMMANDS = {"train": "train_main", "evaluate": "evaluate_main", "pick": "pick_main", "test": "test_main",
            "sim": "sim_main", "sensors": "sensors_main", "run": "run_main", "weights": "weights_main"}


def _cli():
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        print(__doc__)
        sys.exit("usage: afm31_reflex_rl.py {" + ",".join(COMMANDS) + "} [args]")
    fn = globals()[COMMANDS[sys.argv[1]]]
    sys.argv = [f"{sys.argv[0]} {sys.argv[1]}"] + sys.argv[2:]
    fn()


if __name__ == "__main__":
    _cli()
''')
    text = "".join(parts)
    # the twin client needs `requests` only for a twin run; training machines may not have it
    text = text.replace("\nimport requests\n", "\ntry:\n    import requests\nexcept ImportError:  # only a twin run needs it\n"
                        "    requests = None\n", 1)
    ast.parse(text)
    open(OUT, "w").write(text)
    print(f"wrote {OUT}: {text.count(chr(10))} lines")


if __name__ == "__main__":
    main()
