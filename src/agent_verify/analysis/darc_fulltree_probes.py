"""Leakage-free Symbolic & Public Execution Probes for Full-Tree Verification.

All probes observe strictly public task specifications, public test cases
(LiveCodeBench public_test_cases, HumanEval docstring examples, BigCodeBench
prompt signatures/contracts), and Student artifacts observed up to the current
decision prefix. Hidden test cases, future artifacts, and Teacher costs never
enter any probe.
"""

from __future__ import annotations

import ast
import builtins
import doctest
import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from tqdm.auto import tqdm

from agent_verify.analysis.cbv_v01_experiment import _artifact, _passed
from agent_verify.analysis.darc_fulltree_data import PREFIXES, SEQUENCES
from agent_verify.analysis.darc_qwen38_data import load_qwen38_full8_groups
from agent_verify.analysis.darc_v04_data import MultiHistoryState
from agent_verify.analysis.execution_repair_pilot import (
    load_livecodebench_public_tests,
    run_public_feedback,
)

BUILTIN_NAMES = frozenset(dir(builtins))
EXCEPTION_NAMES = (
    "ValueError",
    "TypeError",
    "KeyError",
    "IndexError",
    "FileNotFoundError",
    "ZeroDivisionError",
    "RuntimeError",
    "AssertionError",
    "LookupError",
    "OSError",
    "IOError",
)

PROBE_NAMES: tuple[str, ...] = (
    # Regime & dataset indicators (6)
    "is_cp1",
    "is_cp2",
    "is_cp3",
    "is_bigcodebench",
    "is_humaneval",
    "is_livecodebench",
    # CP1 Planner structural & contract alignment probes (11)
    "plan_steps_count",
    "plan_edge_cases_count",
    "plan_mentions_entry_point",
    "plan_mentions_req_exc",
    "plan_mentions_req_imports",
    "plan_detail_ratio",
    "plan_mentions_params_ratio",
    "plan_mentions_return_type",
    "plan_missing_req_exc_ratio",
    "plan_complexity_present",
    "plan_prompt_coverage_ratio",
    # Current code AST, CFG & contract probes (25)
    "code_present",
    "syntax_ok",
    "syntax_error",
    "entry_point_present",
    "signature_match",
    "missing_req_import_ratio",
    "req_raise_satisfied",
    "undefined_name_count",
    "unused_param_count",
    "stub_or_missing_return",
    "plan_adherence_ratio",
    "code_lines_log",
    "ast_nodes_log",
    "max_nesting_depth",
    "cyclomatic_complexity_log",
    "return_stmt_count",
    "raise_stmt_count",
    "try_except_count",
    "broad_except_swallow",
    "missing_req_exc_ratio",
    "shadowed_builtin_count",
    "print_in_return_fn",
    "return_type_static_mismatch",
    "missing_starter_import_ratio",
    "cp2_to_cp3_ast_nodes_delta",
    # Current code sandboxed public execution & public-spec probes (12)
    "smoke_exec_ok",
    "public_tests_avail",
    "public_tests_passed",
    "public_pass_ratio",
    "public_fail_ratio",
    "public_runtime_error",
    "public_timeout",
    "spec_default_ran",
    "spec_default_bug_crash",
    "spec_default_ret_mismatch",
    "spec_exc_checked",
    "spec_exc_satisfied",
    # Cross-stage CP2 -> CP3 trajectory delta probes (10)
    "cp2_syntax_ok",
    "cp2_smoke_exec_ok",
    "cp2_public_passed",
    "cp2_to_cp3_syntax_fixed",
    "cp2_to_cp3_syntax_broken",
    "cp2_to_cp3_public_fixed",
    "cp2_to_cp3_public_broken",
    "cp2_to_cp3_code_diff_ratio",
    "reviewer_changed",
    "reviewer_issue_count",
)


@dataclass(frozen=True)
class ProbeBundle:
    """Cached matrix aligned 1-to-1 with MultiHistoryState list."""

    state_keys: tuple[str, ...]
    feature_names: tuple[str, ...]
    features: np.ndarray  # [N_states, D_probe]
    audit: dict[str, Any]

    def save(self, npz_path: Path, audit_path: Path) -> None:
        npz_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_npz = npz_path.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp_npz,
            state_keys=np.asarray(self.state_keys, dtype=str),
            feature_names=np.asarray(self.feature_names, dtype=str),
            features=self.features.astype(np.float32),
        )
        tmp_npz.replace(npz_path)
        tmp_json = audit_path.with_suffix(".tmp.json")
        tmp_json.write_text(json.dumps(self.audit, indent=2) + "\n", encoding="utf-8")
        tmp_json.replace(audit_path)

    @classmethod
    def load(cls, npz_path: Path, audit_path: Path) -> ProbeBundle:
        with np.load(npz_path, allow_pickle=False) as payload:
            state_keys = tuple(str(x) for x in payload["state_keys"].tolist())
            feature_names = tuple(str(x) for x in payload["feature_names"].tolist())
            features = np.asarray(payload["features"], dtype=np.float32)
        audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.is_file() else {}
        return cls(
            state_keys=state_keys,
            feature_names=feature_names,
            features=features,
            audit=audit,
        )


SHADOW_CHECK_BUILTINS = frozenset(
    {
        "list",
        "dict",
        "set",
        "str",
        "int",
        "float",
        "sum",
        "min",
        "max",
        "len",
        "id",
        "type",
        "open",
        "input",
        "range",
        "map",
        "filter",
        "zip",
        "round",
    }
)


def _extract_bcb_inline_doctests(prompt: str, entry_point: str) -> list[str]:
    """Parse inline `>>> task_func(...) expected` examples from BigCodeBench prompts."""
    if not entry_point or ">>>" not in prompt:
        return []
    examples: list[str] = []
    pat = re.compile(rf">>>\s*({re.escape(entry_point)}\([^\n]*?\))\s+([^\n#>]+)")
    for m in pat.finditer(prompt):
        call_expr = m.group(1).strip()
        expected_expr = m.group(2).strip().rstrip(".,;")
        if not call_expr or not expected_expr or "task_func" in expected_expr:
            continue
        try:
            ast.parse(call_expr, mode="eval")
            ast.parse(expected_expr, mode="eval")
            examples.append(f">>> {call_expr} == {expected_expr}\nTrue")
        except SyntaxError:
            continue
    return examples


def _extract_prompt_contract(prompt: str, entry_point: str) -> dict[str, Any]:
    """Parse strictly public contract items from the problem prompt."""
    required_imports: set[str] = set()
    for match in re.finditer(r"^\s*(?:import|from)\s+([A-Za-z_][A-Za-z0-9_]*)", prompt, re.M):
        required_imports.add(match.group(1))

    starter_imports: set[str] = set()
    starter_match = re.search(r"starting with:\s*```(?:python)?\s*(.*?)```", prompt, flags=re.S | re.I)
    if starter_match:
        for line in starter_match.group(1).splitlines():
            imp_m = re.match(r"^\s*(?:import|from)\s+([A-Za-z_][A-Za-z0-9_]*)", line)
            if imp_m:
                starter_imports.add(imp_m.group(1))
    required_imports.update(starter_imports)

    required_exceptions: set[str] = set()
    for line in prompt.splitlines():
        lower = line.lower()
        if "raise" in lower or "exception" in lower:
            for exc in EXCEPTION_NAMES:
                if exc in line:
                    required_exceptions.add(exc)

    expected_params: list[str] = []
    all_defaults = False
    n_pos_args = 0
    if entry_point:
        sig_match = re.search(
            rf"def\s+{re.escape(entry_point)}\s*\(([^\n]+)\)(?:\s*->\s*([^\n:]+))?:",
            prompt,
        )
        if sig_match:
            raw_args = sig_match.group(1)
            try:
                sig_ast = ast.parse(f"def {entry_point}({raw_args}):\n    pass")
                fn_ast = sig_ast.body[0]
                if isinstance(fn_ast, ast.FunctionDef):
                    expected_params = [
                        a.arg
                        for a in (
                            *fn_ast.args.posonlyargs,
                            *fn_ast.args.args,
                            *fn_ast.args.kwonlyargs,
                        )
                    ]
                    n_pos_args = len(fn_ast.args.args)
                    n_req = n_pos_args - len(fn_ast.args.defaults)
                    all_defaults = (
                        n_pos_args > 0
                        and n_req <= 0
                        and len(fn_ast.args.kwonlyargs)
                        == sum(d is not None for d in fn_ast.args.kw_defaults)
                    )
            except SyntaxError:
                for part in raw_args.split(","):
                    name = part.strip().lstrip("*").split(":")[0].split("=")[0].strip()
                    if name:
                        expected_params.append(name)

    expected_return_type = ""
    out_m = re.search(
        r"Should output with:\s*\n\s*([^\n:]+)\s*:", prompt
    )
    if out_m:
        expected_return_type = out_m.group(1).strip()

    expects_return = any(
        token in prompt.lower()
        for token in ("should output with:", "return ", "returns ", "output:")
    )
    prompt_lower = prompt.lower()
    needs_network = any(tok in prompt_lower for tok in ("http://", "https://", "requests.", "urllib"))
    prompt_keywords = tuple(
        sorted(
            {
                tok
                for tok in re.findall(r"[a-z_][a-z0-9_]{4,}", prompt_lower)
                if tok
                not in {
                    "function",
                    "should",
                    "output",
                    "starting",
                    "write",
                    "python",
                    "raise",
                    "exception",
                    "example",
                    "return",
                    "returns",
                    "default",
                    "specified",
                    "following",
                    "contained",
                }
            }
        )[:30]
    )
    return {
        "required_imports": tuple(sorted(required_imports)),
        "starter_imports": tuple(sorted(starter_imports)),
        "required_exceptions": tuple(sorted(required_exceptions)),
        "expected_params": tuple(expected_params),
        "all_defaults": all_defaults,
        "n_pos_args": n_pos_args,
        "expected_return_type": expected_return_type,
        "expects_return": expects_return,
        "needs_network": needs_network,
        "inline_doctests": tuple(_extract_bcb_inline_doctests(prompt, entry_point)),
        "prompt_keywords": prompt_keywords,
    }


def _collect_undefined_and_unused(
    tree: ast.Module, entry_point: str
) -> tuple[int, int]:
    """Conservative AST scope analysis for undefined names and unused params."""
    top_defined: set[str] = set(BUILTIN_NAMES)
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                name = alias.asname or alias.name.split(".")[0]
                top_defined.add(name)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            top_defined.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    top_defined.add(target.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            top_defined.add(node.target.id)

    target_fn: ast.FunctionDef | ast.AsyncFunctionDef | None = None
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
            node.name == entry_point or target_fn is None
        ):
            target_fn = node
            if node.name == entry_point:
                break
    if target_fn is None:
        return 0, 0

    local_bound = set(top_defined)
    params = [
        arg.arg
        for arg in (
            *target_fn.args.posonlyargs,
            *target_fn.args.args,
            *target_fn.args.kwonlyargs,
        )
    ]
    if target_fn.args.vararg:
        params.append(target_fn.args.vararg.arg)
    if target_fn.args.kwarg:
        params.append(target_fn.args.kwarg.arg)
    local_bound.update(params)

    used_names: set[str] = set()
    for node in ast.walk(target_fn):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            local_bound.add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            local_bound.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                local_bound.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ExceptHandler) and node.name:
            local_bound.add(node.name)
        elif isinstance(node, ast.comprehension):
            for target in ast.walk(node.target):
                if isinstance(target, ast.Name):
                    local_bound.add(target.id)
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            for target in ast.walk(node.target):
                if isinstance(target, ast.Name):
                    local_bound.add(target.id)
        elif isinstance(node, ast.withitem) and node.optional_vars is not None:
            for target in ast.walk(node.optional_vars):
                if isinstance(target, ast.Name):
                    local_bound.add(target.id)
        elif isinstance(node, ast.Lambda):
            for arg in (
                *node.args.posonlyargs,
                *node.args.args,
                *node.args.kwonlyargs,
            ):
                local_bound.add(arg.arg)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            used_names.add(node.id)

    undefined = len(used_names - local_bound)
    unused_params = sum(1 for p in params if p not in used_names and not p.startswith("_"))
    return undefined, unused_params


def _max_block_depth(node: ast.AST, depth: int = 0) -> int:
    block_types = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.Try, ast.With, ast.AsyncWith)
    best = depth
    for child in ast.iter_child_nodes(node):
        next_d = depth + (1 if isinstance(child, block_types) else 0)
        best = max(best, _max_block_depth(child, next_d))
    return best


def _static_contract_probes(
    code: str,
    entry_point: str,
    contract: dict[str, Any],
    plan_artifact: dict[str, Any] | None,
) -> dict[str, float]:
    out = {
        "code_present": float(bool(code.strip())),
        "syntax_ok": 0.0,
        "syntax_error": 0.0,
        "entry_point_present": 0.0,
        "signature_match": 0.0,
        "missing_req_import_ratio": 0.0,
        "req_raise_satisfied": 1.0,
        "undefined_name_count": 0.0,
        "unused_param_count": 0.0,
        "stub_or_missing_return": 0.0,
        "plan_adherence_ratio": 0.0,
        "code_lines_log": float(np.log1p(len(code.splitlines()))),
        "ast_nodes_log": 0.0,
        "max_nesting_depth": 0.0,
        "cyclomatic_complexity_log": 0.0,
        "return_stmt_count": 0.0,
        "raise_stmt_count": 0.0,
        "try_except_count": 0.0,
        "broad_except_swallow": 0.0,
        "missing_req_exc_ratio": 0.0,
        "shadowed_builtin_count": 0.0,
        "print_in_return_fn": 0.0,
        "return_type_static_mismatch": 0.0,
        "missing_starter_import_ratio": 0.0,
        "cp2_to_cp3_ast_nodes_delta": 0.0,
        "_ast_node_count": 0.0,
    }
    if not code.strip():
        out["stub_or_missing_return"] = 1.0
        return out
    try:
        tree = ast.parse(code)
    except SyntaxError:
        out["syntax_error"] = 1.0
        return out
    out["syntax_ok"] = 1.0
    nodes = list(ast.walk(tree))
    out["_ast_node_count"] = float(len(nodes))
    out["ast_nodes_log"] = float(np.log1p(len(nodes)))
    funcs = {
        n.name: n
        for n in nodes
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    fn = funcs.get(entry_point)
    out["entry_point_present"] = float(fn is not None)

    expected_params = contract["expected_params"]
    if fn is not None and expected_params:
        actual_params = [
            arg.arg for arg in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs)
        ]
        out["signature_match"] = float(len(actual_params) >= len(expected_params))
    elif fn is not None:
        out["signature_match"] = 1.0

    imported: set[str] = set()
    for n in nodes:
        if isinstance(n, ast.Import):
            for alias in n.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(n, ast.ImportFrom) and n.module:
            imported.add(n.module.split(".")[0])

    req_imports = contract["required_imports"]
    if req_imports:
        missing = sum(1 for mod in req_imports if mod not in imported)
        out["missing_req_import_ratio"] = float(missing) / float(len(req_imports))

    starter_imports = contract.get("starter_imports", ())
    if starter_imports:
        missing_st = sum(1 for mod in starter_imports if mod not in imported)
        out["missing_starter_import_ratio"] = float(missing_st) / float(len(starter_imports))

    req_excs = contract["required_exceptions"]
    if req_excs:
        has_raise = any(isinstance(n, ast.Raise) for n in nodes)
        mentioned = sum(1 for exc in req_excs if exc in code)
        out["req_raise_satisfied"] = float(has_raise and mentioned > 0)
        out["missing_req_exc_ratio"] = float(len(req_excs) - mentioned) / float(len(req_excs))

    undef, unused = _collect_undefined_and_unused(tree, entry_point)
    out["undefined_name_count"] = float(undef)
    out["unused_param_count"] = float(unused)

    scope_node = fn if fn is not None else tree
    scope_nodes = list(ast.walk(scope_node))
    out["max_nesting_depth"] = float(_max_block_depth(scope_node))
    branch_nodes = sum(
        1
        for n in scope_nodes
        if isinstance(n, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.ExceptHandler))
    )
    bool_ops = sum(len(n.values) - 1 for n in scope_nodes if isinstance(n, ast.BoolOp))
    out["cyclomatic_complexity_log"] = float(np.log1p(1 + branch_nodes + bool_ops))
    returns = [n for n in scope_nodes if isinstance(n, ast.Return)]
    out["return_stmt_count"] = float(len(returns))
    out["raise_stmt_count"] = float(sum(1 for n in scope_nodes if isinstance(n, ast.Raise)))
    out["try_except_count"] = float(sum(1 for n in scope_nodes if isinstance(n, ast.Try)))

    broad_swallow = 0.0
    for n in scope_nodes:
        if isinstance(n, ast.ExceptHandler):
            is_broad = n.type is None or (
                isinstance(n.type, ast.Name) and n.type.id in ("Exception", "BaseException")
            )
            has_re_raise = any(isinstance(sub, ast.Raise) for sub in ast.walk(n))
            if is_broad and not has_re_raise:
                broad_swallow = 1.0
                break
    out["broad_except_swallow"] = broad_swallow

    shadowed = 0
    for n in scope_nodes:
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store) and n.id in SHADOW_CHECK_BUILTINS:
            shadowed += 1
    out["shadowed_builtin_count"] = float(shadowed)

    has_print = any(
        isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "print"
        for n in scope_nodes
    )
    out["print_in_return_fn"] = float(bool(contract["expects_return"]) and has_print and not returns)

    exp_ret = str(contract.get("expected_return_type", "")).lower()
    if exp_ret and fn is not None:
        if "tuple" in exp_ret:
            has_tuple_ret = any(isinstance(r.value, ast.Tuple) for r in returns if r.value is not None)
            if returns and not has_tuple_ret and all(
                isinstance(r.value, (ast.List, ast.Dict, ast.Constant)) for r in returns if r.value is not None
            ):
                out["return_type_static_mismatch"] = 1.0
        elif "axes" in exp_ret and ("plt.show" in code or ".show()" in code) and not returns:
            out["return_type_static_mismatch"] = 1.0
        elif "figure" in exp_ret and ("plt.show" in code or ".show()" in code) and not returns:
            out["return_type_static_mismatch"] = 1.0
        elif exp_ret == "none" and any(
            r.value is not None and not (isinstance(r.value, ast.Constant) and r.value.value is None)
            for r in returns
        ):
            out["return_type_static_mismatch"] = 1.0

    if fn is not None:
        body_non_doc = [
            stmt
            for stmt in fn.body
            if not (
                isinstance(stmt, ast.Expr)
                and isinstance(stmt.value, ast.Constant)
                and isinstance(stmt.value.value, str)
            )
        ]
        is_stub = not body_non_doc or (
            len(body_non_doc) == 1 and isinstance(body_non_doc[0], ast.Pass)
        )
        has_ret = any(isinstance(n, (ast.Return, ast.Yield)) for n in scope_nodes)
        missing_ret = bool(contract["expects_return"]) and not has_ret
        out["stub_or_missing_return"] = float(is_stub or missing_ret or "TODO" in code)

    if plan_artifact:
        plan_text = json.dumps(plan_artifact, ensure_ascii=False).lower()
        plan_tokens = {
            tok
            for tok in re.findall(r"[a-z_][a-z0-9_]{3,}", plan_text)
            if tok not in {"edge", "cases", "algorithm", "step", "steps", "return", "input", "output"}
        }
        if plan_tokens:
            code_lower = code.lower()
            hits = sum(1 for tok in plan_tokens if tok in code_lower)
            out["plan_adherence_ratio"] = float(hits) / float(len(plan_tokens))
    return out


def _plan_probes(
    prompt: str, entry_point: str, contract: dict[str, Any], plan_artifact: dict[str, Any]
) -> dict[str, float]:
    plan_text = json.dumps(plan_artifact, ensure_ascii=False)
    plan_lower = plan_text.lower()
    steps = plan_artifact.get("algorithm", [])
    edge_cases = plan_artifact.get("edge_cases", [])
    req_excs = contract["required_exceptions"]
    req_imps = contract["required_imports"]
    exp_params = contract["expected_params"]
    exp_ret = str(contract.get("expected_return_type", "")).lower()
    ret_kw = ""
    for kw in ("dataframe", "series", "tuple", "axes", "figure", "ndarray", "dict", "list", "str", "float", "int", "bool", "none"):
        if kw in exp_ret:
            ret_kw = kw
            break
    prompt_kws = contract.get("prompt_keywords", ())
    missing_exc = (
        sum(1 for exc in req_excs if exc.lower() not in plan_lower) / float(len(req_excs))
        if req_excs
        else 0.0
    )
    return {
        "plan_steps_count": float(len(steps) if isinstance(steps, list) else 0),
        "plan_edge_cases_count": float(len(edge_cases) if isinstance(edge_cases, list) else 0),
        "plan_mentions_entry_point": float(bool(entry_point) and entry_point in plan_text),
        "plan_mentions_req_exc": (
            float(any(exc.lower() in plan_lower for exc in req_excs)) if req_excs else 1.0
        ),
        "plan_mentions_req_imports": (
            float(sum(1 for mod in req_imps if mod.lower() in plan_lower)) / float(len(req_imps))
            if req_imps
            else 1.0
        ),
        "plan_detail_ratio": float(len(plan_text)) / float(max(len(prompt), 1)),
        "plan_mentions_params_ratio": (
            float(sum(1 for p in exp_params if p.lower() in plan_lower)) / float(len(exp_params))
            if exp_params
            else 1.0
        ),
        "plan_mentions_return_type": float(ret_kw in plan_lower) if ret_kw else 1.0,
        "plan_missing_req_exc_ratio": float(missing_exc),
        "plan_complexity_present": float(bool(str(plan_artifact.get("complexity", "")).strip())),
        "plan_prompt_coverage_ratio": (
            float(sum(1 for kw in prompt_kws if kw in plan_lower)) / float(len(prompt_kws))
            if prompt_kws
            else 1.0
        ),
    }


def _clean_humaneval_prompt_for_doctest(prompt: str, entry_point: str) -> str:
    """Extract clean docstring without closing quotes so DocTestParser doesn't include `\"\"\"`."""
    try:
        tree = ast.parse(prompt)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
                node.name == entry_point or not entry_point
            ):
                doc = ast.get_docstring(node)
                if doc:
                    return doc
    except SyntaxError:
        pass
    return prompt


def _extract_humaneval_inline_assertions(prompt: str, entry_point: str) -> list[tuple[str, str]]:
    """Parse non-doctest inline examples like `fn(x) == y` or `fn(x) ➞ y` from HumanEval prompts."""
    if not entry_point:
        return []
    doc = _clean_humaneval_prompt_for_doctest(prompt, entry_point)
    examples: list[tuple[str, str]] = []
    pattern = re.compile(
        rf"({re.escape(entry_point)}\([^\n]*?\))\s*(?:==|➞|=>|->|#\s*returns?:?)\s*([^\n#]+)"
    )
    for match in pattern.finditer(doc):
        call_expr = match.group(1).strip()
        expected_expr = match.group(2).strip().rstrip(".,;")
        if not call_expr or not expected_expr:
            continue
        try:
            ast.parse(call_expr, mode="eval")
            ast.parse(expected_expr, mode="eval")
            examples.append((call_expr, expected_expr))
        except SyntaxError:
            continue
    return examples


def _execute_one_code(
    *,
    root: Path,
    pilot_cfg: Any,
    dataset: str,
    task: Any,
    code: str,
    lcb_projection: dict[str, Any] | None,
    bcb_projection: dict[str, Any] | None,
    official_repo: Path,
) -> dict[str, float]:
    """Execute one untrusted code string in the Landlock/seccomp public worker."""
    try:
        ast.parse(code)
    except SyntaxError:
        return {
            "smoke_exec_ok": 0.0,
            "public_tests_avail": 0.0,
            "public_tests_passed": 0.0,
            "public_pass_ratio": 0.0,
            "public_fail_ratio": 0.0,
            "public_runtime_error": 0.0,
            "public_timeout": 0.0,
            "spec_default_ran": 0.0,
            "spec_default_bug_crash": 0.0,
            "spec_default_ret_mismatch": 0.0,
            "spec_exc_checked": 0.0,
            "spec_exc_satisfied": 0.0,
        }

    exec_task = task
    if dataset == "humaneval":
        clean_doc = _clean_humaneval_prompt_for_doctest(task.prompt, task.entry_point)
        # Prepend header imports from prompt if Student omitted them (matching HumanEval eval).
        header_lines = [
            line
            for line in task.prompt.splitlines()
            if line.strip().startswith(("import ", "from ")) and line.strip() not in code
        ]
        exec_code = ("\n".join(header_lines) + "\n" + code) if header_lines else code
        exec_task = SimpleNamespace(
            task_id=task.task_id,
            prompt=clean_doc,
            entry_point=task.entry_point,
        )
    else:
        exec_code = code

    proj = (
        lcb_projection
        if dataset == "livecodebench"
        else bcb_projection
        if dataset == "bigcodebench"
        else None
    )
    res = run_public_feedback(
        root=root,
        config=pilot_cfg,
        dataset=dataset,
        task=exec_task,
        code=exec_code,
        public_projection=proj,
        official_repo=official_repo,
    )
    if dataset == "humaneval" and not res.get("available") and res.get("passed"):
        inline = _extract_humaneval_inline_assertions(task.prompt, task.entry_point)
        if inline:
            # Verify via doctest using repr comparison with clean zero indentation.
            synthetic_lines = [f">>> {call} == {exp}\nTrue" for call, exp in inline]
            synthetic_task = SimpleNamespace(
                task_id=task.task_id,
                prompt="\n".join(synthetic_lines) + "\n",
                entry_point=task.entry_point,
            )
            res = run_public_feedback(
                root=root,
                config=pilot_cfg,
                dataset="humaneval",
                task=synthetic_task,
                code=exec_code,
                public_projection=None,
                official_repo=official_repo,
            )

    status = str(res.get("status", ""))
    avail = float(bool(res.get("available", False)))
    passed = float(bool(res.get("passed", False)))
    test_count = int(res.get("test_count", 0) or 0)
    failed_count = int(res.get("failed_count", 0) or 0)
    is_timeout = float("TIMEOUT" in status)
    is_runtime_err = float(status.startswith("RUNTIME_ERROR") or status == "ENTRY_POINT_MISSING")
    smoke_ok = float(not is_timeout and not is_runtime_err)
    if avail > 0 and test_count > 0:
        pass_ratio = float(max(0, test_count - failed_count)) / float(test_count)
        fail_ratio = float(failed_count) / float(test_count)
    else:
        pass_ratio = passed if avail > 0 else 0.0
        fail_ratio = (1.0 - passed) if avail > 0 else 0.0

    return {
        "smoke_exec_ok": smoke_ok,
        "public_tests_avail": avail,
        "public_tests_passed": passed if avail > 0 else 0.0,
        "public_pass_ratio": pass_ratio,
        "public_fail_ratio": fail_ratio,
        "public_runtime_error": is_runtime_err,
        "public_timeout": is_timeout,
        "spec_default_ran": float(res.get("spec_default_ran", 0.0)),
        "spec_default_bug_crash": float(res.get("spec_default_bug_crash", 0.0)),
        "spec_default_ret_mismatch": float(res.get("spec_default_ret_mismatch", 0.0)),
        "spec_exc_checked": float(res.get("spec_exc_checked", 0.0)),
        "spec_exc_satisfied": float(res.get("spec_exc_satisfied", 0.0)),
    }


def _code_diff_ratio(a: str, b: str) -> float:
    if a == b:
        return 0.0
    lines_a = set(a.splitlines())
    lines_b = set(b.splitlines())
    union = lines_a | lines_b
    if not union:
        return 0.0
    return float(len(union - (lines_a & lines_b))) / float(len(union))


def extract_or_load_fulltree_probes(
    groups: dict[str, Any],
    states: list[MultiHistoryState],
    cache_dir: Path,
    *,
    split: str,
    root: Path = Path("."),
    official_repo: Path = Path(".vendor/LiveCodeBench"),
    max_workers: int = 8,
    use_tqdm: bool = True,
) -> ProbeBundle:
    """Extract or load leakage-free symbolic & public execution probes aligned with `states`."""
    npz_path = cache_dir / f"probes_{split}.npz"
    audit_path = cache_dir / f"probes_{split}_audit.json"
    expected_keys = tuple(state.state_key for state in states)
    if npz_path.is_file() and audit_path.is_file():
        bundle = ProbeBundle.load(npz_path, audit_path)
        if bundle.state_keys == expected_keys and bundle.feature_names == PROBE_NAMES:
            return bundle

    started = time.perf_counter()
    lcb_ids = {
        group.task.task_id
        for group in groups.values()
        if str(group.task.dataset).lower() == "livecodebench"
    }
    lcb_public = load_livecodebench_public_tests(lcb_ids) if lcb_ids else {}
    contracts = {
        key: _extract_prompt_contract(group.task.prompt, group.task.entry_point)
        for key, group in groups.items()
    }

    # Deduplicate sandbox executions across (task_key, sha256(code)) for speed.
    unique_jobs: dict[tuple[str, str], tuple[str, Any, str]] = {}
    for state in states:
        if state.checkpoint not in (2, 3):
            continue
        group = groups[state.task_key]
        obs_seq = state.prefix + "S" * (3 - len(state.prefix))
        row = group.rows[obs_seq]
        for cp in range(2, state.checkpoint + 1):
            code = str(_artifact(row, cp).get("code", ""))
            code_hash = hashlib.sha256(code.encode("utf-8")).hexdigest()
            job_key = (state.task_key, code_hash)
            if job_key not in unique_jobs:
                unique_jobs[job_key] = (state.task_key, group.task, code)

    pilot_cfg = SimpleNamespace(
        runtime=SimpleNamespace(
            public_timeout_seconds=5,
            public_memory_mb=1024,
            public_max_processes=16,
            max_feedback_characters=4000,
        )
    )
    exec_cache: dict[tuple[str, str], dict[str, float]] = {}
    with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as pool:
        future_to_key = {
            pool.submit(
                _execute_one_code,
                root=root,
                pilot_cfg=pilot_cfg,
                dataset=str(task.dataset).lower(),
                task=task,
                code=code,
                lcb_projection=lcb_public.get(task.task_id)
                if str(task.dataset).lower() == "livecodebench"
                else None,
                bcb_projection={
                    "run_public_spec": True,
                    "public_spec": {
                        "inline_doctests": list(contracts[task_key]["inline_doctests"]),
                        "all_defaults": contracts[task_key]["all_defaults"],
                        "n_pos_args": contracts[task_key]["n_pos_args"],
                        "needs_network": contracts[task_key]["needs_network"],
                        "expected_return_type": contracts[task_key]["expected_return_type"],
                        "required_exceptions": list(contracts[task_key]["required_exceptions"]),
                    },
                }
                if str(task.dataset).lower() == "bigcodebench"
                else None,
                official_repo=official_repo,
            ): job_key
            for job_key, (task_key, task, code) in unique_jobs.items()
        }
        bar = tqdm(
            as_completed(future_to_key),
            total=len(future_to_key),
            desc="Public execution probes",
            unit="snippet",
            disable=not use_tqdm,
            dynamic_ncols=True,
        )
        for future in bar:
            job_key = future_to_key[future]
            exec_cache[job_key] = future.result()

    rows: list[list[float]] = []
    for state in states:
        group = groups[state.task_key]
        ds = str(group.task.dataset).lower()
        contract = contracts[state.task_key]
        obs_seq = state.prefix + "S" * (3 - len(state.prefix))
        row_data = group.rows[obs_seq]
        cp = state.checkpoint

        values: dict[str, float] = {name: 0.0 for name in PROBE_NAMES}
        values["is_cp1"] = float(cp == 1)
        values["is_cp2"] = float(cp == 2)
        values["is_cp3"] = float(cp == 3)
        values["is_bigcodebench"] = float(ds == "bigcodebench")
        values["is_humaneval"] = float(ds == "humaneval")
        values["is_livecodebench"] = float(ds == "livecodebench")

        plan_art = _artifact(row_data, 1)
        values.update(_plan_probes(group.task.prompt, group.task.entry_point, contract, plan_art))

        if cp >= 2:
            cp2_art = _artifact(row_data, 2)
            cp2_code = str(cp2_art.get("code", ""))
            cp2_hash = hashlib.sha256(cp2_code.encode("utf-8")).hexdigest()
            cp2_static = _static_contract_probes(
                cp2_code, group.task.entry_point, contract, plan_art
            )
            cp2_exec = exec_cache[(state.task_key, cp2_hash)]
            if cp == 2:
                values.update(cp2_static)
                values.update(cp2_exec)
            else:
                cp3_art = _artifact(row_data, 3)
                cp3_code = str(cp3_art.get("code", ""))
                cp3_hash = hashlib.sha256(cp3_code.encode("utf-8")).hexdigest()
                cp3_static = _static_contract_probes(
                    cp3_code, group.task.entry_point, contract, plan_art
                )
                cp3_exec = exec_cache[(state.task_key, cp3_hash)]
                values.update(cp3_static)
                values.update(cp3_exec)
                values["cp2_syntax_ok"] = cp2_static["syntax_ok"]
                values["cp2_smoke_exec_ok"] = cp2_exec["smoke_exec_ok"]
                values["cp2_public_passed"] = cp2_exec["public_tests_passed"]
                values["cp2_to_cp3_syntax_fixed"] = float(
                    cp2_static["syntax_ok"] == 0.0 and cp3_static["syntax_ok"] == 1.0
                )
                values["cp2_to_cp3_syntax_broken"] = float(
                    cp2_static["syntax_ok"] == 1.0 and cp3_static["syntax_ok"] == 0.0
                )
                values["cp2_to_cp3_public_fixed"] = float(
                    cp2_exec["public_tests_avail"] == 1.0
                    and cp2_exec["public_tests_passed"] == 0.0
                    and cp3_exec["public_tests_passed"] == 1.0
                )
                values["cp2_to_cp3_public_broken"] = float(
                    cp2_exec["public_tests_passed"] == 1.0
                    and cp3_exec["public_tests_avail"] == 1.0
                    and cp3_exec["public_tests_passed"] == 0.0
                )
                values["cp2_to_cp3_code_diff_ratio"] = _code_diff_ratio(cp2_code, cp3_code)
                n_cp2 = max(cp2_static.get("_ast_node_count", 0.0), 1.0)
                n_cp3 = cp3_static.get("_ast_node_count", 0.0)
                values["cp2_to_cp3_ast_nodes_delta"] = float(n_cp3 - cp2_static.get("_ast_node_count", 0.0)) / float(n_cp2)
                values["reviewer_changed"] = float(bool(cp3_art.get("changed", False)))
                issues = cp3_art.get("issues_found", [])
                values["reviewer_issue_count"] = float(
                    len(issues) if isinstance(issues, list) else 0
                )

        rows.append([values[name] for name in PROBE_NAMES])

    matrix = np.asarray(rows, dtype=np.float32)
    audit = _compute_probe_audit(groups, states, matrix, elapsed=time.perf_counter() - started)
    bundle = ProbeBundle(
        state_keys=expected_keys,
        feature_names=PROBE_NAMES,
        features=matrix,
        audit=audit,
    )
    bundle.save(npz_path, audit_path)
    return bundle


def _compute_probe_audit(
    groups: dict[str, Any],
    states: list[MultiHistoryState],
    matrix: np.ndarray,
    *,
    elapsed: float,
) -> dict[str, Any]:
    """Summarize observable probe separation at CP3 (`SS`) without leaking into features."""
    idx = {name: i for i, name in enumerate(PROBE_NAMES)}
    ss_rows = [i for i, st in enumerate(states) if st.prefix == "SS"]
    sss_pass = np.asarray(
        [_passed(groups[states[i].task_key].rows["SSS"]) for i in ss_rows], dtype=np.int32
    )
    ssv_pass = np.asarray(
        [_passed(groups[states[i].task_key].rows["SSV"]) for i in ss_rows], dtype=np.int32
    )
    ss_mat = matrix[ss_rows]
    syn_err = ss_mat[:, idx["syntax_error"]] > 0.5
    pub_avail = ss_mat[:, idx["public_tests_avail"]] > 0.5
    pub_fail = pub_avail & (ss_mat[:, idx["public_tests_passed"]] < 0.5)
    pub_pass = pub_avail & (ss_mat[:, idx["public_tests_passed"]] > 0.5)
    smoke_fail = ss_mat[:, idx["smoke_exec_ok"]] < 0.5

    return {
        "states": len(states),
        "probe_dim": len(PROBE_NAMES),
        "elapsed_seconds": round(elapsed, 2),
        "cp3_ss_summary": {
            "total_tasks": len(ss_rows),
            "sss_pass_count": int(sss_pass.sum()),
            "ssv_pass_count": int(ssv_pass.sum()),
            "syntax_error_count": int(syn_err.sum()),
            "syntax_error_sss_pass": int(sss_pass[syn_err].sum()),
            "syntax_error_ssv_rescued": int(((ssv_pass - sss_pass) > 0)[syn_err].sum()),
            "smoke_fail_count": int(smoke_fail.sum()),
            "smoke_fail_sss_pass": int(sss_pass[smoke_fail].sum()),
            "public_avail_count": int(pub_avail.sum()),
            "public_fail_count": int(pub_fail.sum()),
            "public_fail_sss_pass": int(sss_pass[pub_fail].sum()),
            "public_fail_ssv_rescued": int(((ssv_pass - sss_pass) > 0)[pub_fail].sum()),
            "public_pass_count": int(pub_pass.sum()),
            "public_pass_sss_pass": int(sss_pass[pub_pass].sum()),
            "public_pass_ssv_gain": int((ssv_pass[pub_pass] - sss_pass[pub_pass]).sum()),
        },
    }
