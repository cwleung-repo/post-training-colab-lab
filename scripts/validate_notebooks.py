#!/usr/bin/env python3
"""
Automated validator for post-training-colab-lab notebooks (.ipynb) and
Distill.pub-style interactive dashboards (dashboards/*.html).

Checks:
  Notebooks (.ipynb):
    1. Valid JSON & nbformat v4 structure (empty outputs / null execution_count)
    2. Every Python code cell parses cleanly with ast.parse (stripping % / ! / %% magics)
    3. Presence of CFG hardware auto-detection & clear_vram()
    4. Zero forbidden placeholders (# TODO, NotImplementedError, pass  # implement, stub Ellipsis)
    5. Zero unguarded flash_attention_2 or unguarded torch.bfloat16
    6. Presence of assert unit tests and Matplotlib plotting calls
    7. Presence of IPython.display.HTML dashboard rendering, DASHBOARD_DATA,
       export of nb0X_dashboard.html, scoped container distill-nb0X, and zero CDN tags

  Dashboards (dashboards/index.html & dashboards/nb01_dashboard.html .. nb12_dashboard.html):
    1. File exists and is non-empty above size floor
    2. Zero external CDN dependencies (<script src="http, <link href="http, @import url(http, <img src="http)
    3. Valid HTML5 skeleton (<style>, </style>, <script>, </script>)
    4. For nb0X_dashboard.html: scoped container id="distill-nb0X", CSS scoping under #distill-nb0X,
       IIFE JS wrapper, inline SVG/Canvas, Colab telemetry section, and JS syntax check via `node --check`
    5. For index.html: links to all 12 nb01..nb12 dashboards, all 5 tracks, and Open in Colab links
    6. Traditional Chinese hygiene check (detects common stray Simplified Chinese terms)
"""

from __future__ import annotations

import ast
import builtins
import json
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Set, Tuple


REPO_ROOT = Path(__file__).resolve().parent.parent
BUILTIN_NAMES: Set[str] = set(dir(builtins)) | {"__name__", "__file__", "__doc__", "display", "get_ipython"}

FORBIDDEN_PLACEHOLDERS = [
    (re.compile(r"#\s*TODO\b", re.IGNORECASE), "Forbidden '# TODO' placeholder"),
    (re.compile(r"\bNotImplementedError\b"), "Forbidden 'NotImplementedError'"),
    (re.compile(r"pass\s+#\s*implement", re.IGNORECASE), "Forbidden 'pass # implement' placeholder"),
]

CDN_PATTERNS = [
    (re.compile(r"""<script[^>]+src\s*=\s*["']https?://""", re.IGNORECASE), "External <script src='http...'> CDN"),
    (re.compile(r"""<link[^>]+href\s*=\s*["']https?://""", re.IGNORECASE), "External <link href='http...'> CDN"),
    (re.compile(r"""@import\s+url\(\s*["']?https?://""", re.IGNORECASE), "External CSS @import http CDN"),
    (re.compile(r"""<img[^>]+src\s*=\s*["']https?://""", re.IGNORECASE), "External <img src='http...'> URL"),
]

# Unambiguous Simplified Chinese multi-char terms that should be Traditional Chinese
SIMPLIFIED_TERMS = [
    "奖励", "权重", "损失", "长度", "计算", "内存", "训练", "验证",
    "实验", "曲线", "对比", "采样", "优化", "对齐", "参数",
    "矩阵", "阈值", "节点", "模拟", "切换", "错误", "诊断", "评估",
    "评测", "统计", "标签", "隐藏", "数据管线",
    "注意事项", "说明", "显示", "结果", "问题", "解决", "代码",
    "环境", "检查", "测试", "总结", "面试", "推导", "单卡", "模型权重",
]


@dataclass
class CheckResult:
    path: str
    kind: str  # "notebook" or "dashboard"
    metric_a: str  # e.g. "22 cells" or "42.1 KB"
    metric_b: str  # e.g. "612 loc" or "JS OK / 0 CDN"
    passed: bool = True
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def fail(self, msg: str) -> None:
        self.passed = False
        self.errors.append(msg)

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)


def strip_jupyter_magics(code: str) -> Tuple[Optional[str], bool]:
    """Strip Jupyter line/cell magics so valid notebook cells parse via ast.parse.

    Returns (cleaned_code, should_parse).
    """
    lines = code.splitlines()
    if not lines:
        return "", True

    first_stripped = lines[0].lstrip()
    if first_stripped.startswith("%%"):
        # %%writefile foo.py -> parse remaining lines as Python
        m = re.match(r"^%%writefile\s+(?:-a\s+)?(\S+)", first_stripped)
        if m and m.group(1).endswith(".py"):
            return "\n".join(lines[1:]), True
        # Non-Python cell magic (%%bash, %%html, %%time, etc.)
        if first_stripped.startswith(("%%time", "%%capture")):
            return "\n".join(lines[1:]), True
        return None, False

    cleaned: List[str] = []
    for line in lines:
        stripped = line.lstrip()
        if stripped.startswith("%") or stripped.startswith("!"):
            indent = line[: len(line) - len(stripped)]
            cleaned.append(f"{indent}pass  # magic stripped")
        else:
            cleaned.append(line)
    return "\n".join(cleaned), True


def has_stub_ellipsis_function(tree: ast.AST) -> List[str]:
    """Detect functions/methods whose body is only `...` (placeholder stub)."""
    bad: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            # Ignore leading docstring
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
                body = body[1:]
            if len(body) == 1 and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and body[0].value.value is Ellipsis:
                bad.append(node.name)
    return bad


def check_unguarded_ampere_features(code: str, cell_idx: int) -> List[str]:
    """Ensure flash_attention_2 and torch.bfloat16 are never unguarded for T4."""
    issues: List[str] = []
    lines = code.splitlines()
    in_ampere_block = False
    ampere_indent = -1

    for lineno, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(line) - len(line.lstrip())
        if in_ampere_block and indent <= ampere_indent and not stripped.startswith(("elif", "else")):
            in_ampere_block = False
            ampere_indent = -1

        if re.search(r"\bif\b.*\b(IS_AMPERE_OR_NEWER|IS_HIGH_VRAM)\b", stripped):
            in_ampere_block = True
            ampere_indent = indent

        # Check flash_attention_2 in executable code (ignore inside comments/HTML text)
        code_part = line.split("#", 1)[0]
        if re.search(r"""["']flash_attention_2["']""", code_part):
            if not (in_ampere_block or "IS_AMPERE_OR_NEWER" in code_part):
                issues.append(f"Cell {cell_idx} L{lineno}: unguarded 'flash_attention_2' (breaks Colab T4 sm_75)")

        # Check torch.bfloat16
        if "torch.bfloat16" in code_part:
            guarded = (
                in_ampere_block
                or "IS_AMPERE_OR_NEWER" in code_part
                or "IS_HIGH_VRAM" in code_part
                or "get_device_capability" in code_part
                or 'CFG["dtype"]' in code_part
                or "CFG['dtype']" in code_part
            )
            if not guarded:
                issues.append(f"Cell {cell_idx} L{lineno}: unguarded 'torch.bfloat16' (must be gated by IS_AMPERE_OR_NEWER)")

    return issues


def extract_nb_num(filename: str) -> Optional[str]:
    m = re.match(r"^(0[1-9]|1[0-2])_", filename)
    if m:
        return m.group(1)
    m2 = re.match(r"^nb(0[1-9]|1[0-2])_dashboard\.html$", filename)
    if m2:
        return m2.group(1)
    return None


def find_simplified_terms(text: str) -> List[str]:
    hits = [term for term in SIMPLIFIED_TERMS if term in text]
    return hits


class _CrossCellScopeChecker(ast.NodeVisitor):
    """Lightweight AST lexical scope checker catching undefined symbols across cells."""

    def __init__(self, initial_globals: Set[str]):
        self.scopes: List[Set[str]] = [set(initial_globals)]
        self.undefined: List[Tuple[int, str]] = []

    def _is_defined(self, name: str) -> bool:
        return any(name in s for s in reversed(self.scopes)) or name in BUILTIN_NAMES

    def _bind(self, target: ast.AST) -> None:
        if isinstance(target, ast.Name):
            self.scopes[-1].add(target.id)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for elt in target.elts:
                self._bind(elt)
        elif isinstance(target, ast.Starred):
            self._bind(target.value)

    def _collect_local_defs(self, body: List[ast.stmt]) -> Set[str]:
        defs: Set[str] = set()

        class _DefFinder(ast.NodeVisitor):
            def visit_FunctionDef(self, n): defs.add(n.name)
            def visit_AsyncFunctionDef(self, n): defs.add(n.name)
            def visit_ClassDef(self, n): defs.add(n.name)
            def visit_Import(self, n):
                for a in n.names:
                    defs.add(a.asname or a.name.split(".")[0])
            def visit_ImportFrom(self, n):
                for a in n.names:
                    if a.name != "*":
                        defs.add(a.asname or a.name)
            def visit_Name(self, n):
                if isinstance(n.ctx, ast.Store):
                    defs.add(n.id)
            def visit_ExceptHandler(self, n):
                if n.name:
                    defs.add(n.name)
                self.generic_visit(n)
            def visit_Global(self, n):
                defs.update(n.names)
            def visit_Nonlocal(self, n):
                defs.update(n.names)

        df = _DefFinder()
        for stmt in body:
            df.visit(stmt)
        return defs

    def visit_Import(self, node):
        for a in node.names:
            self.scopes[-1].add(a.asname or a.name.split(".")[0])

    def visit_ImportFrom(self, node):
        for a in node.names:
            if a.name != "*":
                self.scopes[-1].add(a.asname or a.name)

    def visit_Assign(self, node):
        self.visit(node.value)
        for t in node.targets:
            self._bind(t)
            self.visit(t)

    def visit_AnnAssign(self, node):
        if node.annotation:
            self.visit(node.annotation)
        if node.value:
            self.visit(node.value)
        self._bind(node.target)
        self.visit(node.target)

    def visit_AugAssign(self, node):
        self.visit(node.value)
        self.visit(node.target)
        self._bind(node.target)

    def visit_For(self, node):
        self.visit(node.iter)
        self._bind(node.target)
        for s in node.body:
            self.visit(s)
        for s in node.orelse:
            self.visit(s)

    def visit_With(self, node):
        for item in node.items:
            self.visit(item.context_expr)
            if item.optional_vars:
                self._bind(item.optional_vars)
        for s in node.body:
            self.visit(s)

    def visit_ExceptHandler(self, node):
        if node.type:
            self.visit(node.type)
        if node.name:
            self.scopes[-1].add(node.name)
        for s in node.body:
            self.visit(s)

    def visit_FunctionDef(self, node):
        for d in node.decorator_list:
            self.visit(d)
        for d in node.args.defaults:
            self.visit(d)
        for d in node.args.kw_defaults:
            if d:
                self.visit(d)
        self.scopes[-1].add(node.name)
        fn_scope: Set[str] = {
            a.arg for a in (node.args.posonlyargs + node.args.args + node.args.kwonlyargs)
        }
        if node.args.vararg:
            fn_scope.add(node.args.vararg.arg)
        if node.args.kwarg:
            fn_scope.add(node.args.kwarg.arg)
        fn_scope |= self._collect_local_defs(node.body)
        self.scopes.append(fn_scope)
        for s in node.body:
            self.visit(s)
        self.scopes.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Lambda(self, node):
        for d in node.args.defaults:
            self.visit(d)
        fn_scope: Set[str] = {
            a.arg for a in (node.args.posonlyargs + node.args.args + node.args.kwonlyargs)
        }
        if node.args.vararg:
            fn_scope.add(node.args.vararg.arg)
        if node.args.kwarg:
            fn_scope.add(node.args.kwarg.arg)
        self.scopes.append(fn_scope)
        self.visit(node.body)
        self.scopes.pop()

    def visit_ClassDef(self, node):
        for b in node.bases:
            self.visit(b)
        for kw in node.keywords:
            self.visit(kw.value)
        for d in node.decorator_list:
            self.visit(d)
        self.scopes[-1].add(node.name)
        self.scopes.append(self._collect_local_defs(node.body))
        for s in node.body:
            self.visit(s)
        self.scopes.pop()

    def _visit_comp(self, node, elt_nodes):
        self.scopes.append(set())
        for gen in node.generators:
            self.visit(gen.iter)
            self._bind(gen.target)
            for cond in gen.ifs:
                self.visit(cond)
        for e in elt_nodes:
            self.visit(e)
        self.scopes.pop()

    def visit_ListComp(self, n): self._visit_comp(n, [n.elt])
    def visit_SetComp(self, n): self._visit_comp(n, [n.elt])
    def visit_GeneratorExp(self, n): self._visit_comp(n, [n.elt])
    def visit_DictComp(self, n): self._visit_comp(n, [n.key, n.value])

    def visit_NamedExpr(self, n):
        self.visit(n.value)
        self._bind(n.target)

    def visit_Name(self, node):
        if isinstance(node.ctx, ast.Load) and not self._is_defined(node.id):
            self.undefined.append((node.lineno, node.id))


def validate_notebook(nb_path: Path) -> CheckResult:
    rel = str(nb_path.relative_to(REPO_ROOT)) if nb_path.is_relative_to(REPO_ROOT) else str(nb_path)
    res = CheckResult(path=rel, kind="notebook", metric_a="0 cells", metric_b="0 loc")

    if not nb_path.exists():
        res.fail("File does not exist")
        return res

    try:
        data = json.loads(nb_path.read_text(encoding="utf-8"))
    except Exception as exc:
        res.fail(f"Invalid JSON: {exc}")
        return res

    if data.get("nbformat") != 4:
        res.fail(f"Expected nbformat=4, got {data.get('nbformat')}")

    cells = data.get("cells")
    if not isinstance(cells, list) or len(cells) < 6:
        res.fail(f"Expected >= 6 cells, got {len(cells) if isinstance(cells, list) else 'non-list'}")
        return res

    code_cells = []
    md_cells = []
    total_code_lines = 0
    all_code_joined = []
    all_text_joined = []
    defined_so_far: Set[str] = set()

    for idx, cell in enumerate(cells):
        ctype = cell.get("cell_type")
        src = cell.get("source", "")
        if isinstance(src, list):
            src_text = "".join(src)
        elif isinstance(src, str):
            src_text = src
        else:
            res.fail(f"Cell {idx}: invalid source type")
            continue

        all_text_joined.append(src_text)

        if ctype == "markdown":
            md_cells.append((idx, src_text))
        elif ctype == "code":
            code_cells.append((idx, src_text))
            total_code_lines += len(src_text.splitlines())
            all_code_joined.append(src_text)

            if cell.get("outputs") not in ([], None):
                res.warn(f"Cell {idx}: outputs not empty")
            if cell.get("execution_count") is not None:
                res.warn(f"Cell {idx}: execution_count is not null")

            # AST parse + cross-cell undefined symbol check
            cleaned, should_parse = strip_jupyter_magics(src_text)
            if should_parse and cleaned is not None:
                try:
                    tree = ast.parse(cleaned)
                    stubs = has_stub_ellipsis_function(tree)
                    if stubs:
                        res.fail(f"Cell {idx}: stub '...' function(s): {', '.join(stubs)}")
                    checker = _CrossCellScopeChecker(defined_so_far)
                    checker.visit(tree)
                    cell_top_defs = set(checker.scopes[0]) - defined_so_far
                    real_undef = [(ln, nm) for (ln, nm) in checker.undefined if nm not in cell_top_defs]
                    if real_undef:
                        sample = ", ".join(f"{nm}@L{ln}" for ln, nm in real_undef[:6])
                        res.fail(f"Cell {idx}: undefined symbol(s) ({len(real_undef)}): {sample}")
                    defined_so_far |= checker.scopes[0]
                except SyntaxError as exc:
                    res.fail(f"Cell {idx}: Python SyntaxError at line {exc.lineno}: {exc.msg}")

            # Placeholders
            for pat, msg in FORBIDDEN_PLACEHOLDERS:
                if pat.search(src_text):
                    res.fail(f"Cell {idx}: {msg}")

            # Unguarded T4 killers
            for issue in check_unguarded_ampere_features(src_text, idx):
                res.fail(issue)

            # External CDN checks inside notebook HTML strings
            for pat, msg in CDN_PATTERNS:
                if pat.search(src_text):
                    res.fail(f"Cell {idx}: {msg}")

    res.metric_a = f"{len(cells)} cells ({len(md_cells)}m/{len(code_cells)}c)"
    res.metric_b = f"{total_code_lines} loc"

    joined_code = "\n".join(all_code_joined)
    joined_all = "\n".join(all_text_joined)

    # Required CFG & clear_vram
    for req_token, desc in [
        ("IS_AMPERE_OR_NEWER", "Hardware auto-detection IS_AMPERE_OR_NEWER"),
        ("IS_HIGH_VRAM", "Hardware auto-detection IS_HIGH_VRAM"),
        ("CFG = {", "CFG dictionary definition"),
        ("def clear_vram(", "clear_vram() helper function"),
    ]:
        if req_token not in joined_code:
            res.fail(f"Missing required {desc}")

    # Assert unit tests
    if not re.search(r"(?m)^\s*assert\s+", joined_code):
        res.fail("Missing 'assert' unit test in code cells")

    # Matplotlib plotting
    if not re.search(r"\b(plt\.|matplotlib)\b", joined_code):
        res.fail("Missing Matplotlib visualization call")

    # Addendum: Dashboard rendering & export
    if not ("IPython.display" in joined_code and "HTML(" in joined_code):
        res.fail("Missing IPython.display.HTML dashboard rendering")

    if "DASHBOARD_DATA" not in joined_code:
        res.fail("Missing DASHBOARD_DATA real-telemetry hydration dict")

    nb_num = extract_nb_num(nb_path.name)
    if nb_num:
        expected_export = f"nb{nb_num}_dashboard.html"
        expected_scope = f"distill-nb{nb_num}"
        if expected_export not in joined_code:
            res.fail(f"Missing export to '{expected_export}'")
        if expected_scope not in joined_code:
            res.fail(f"Missing scoped dashboard container ID '{expected_scope}'")

    # Traditional Chinese hygiene check (ignore Python identifiers, inspect text)
    simp_hits = find_simplified_terms(joined_all)
    if simp_hits:
        res.fail(f"Simplified Chinese terms detected (must be Traditional Chinese): {', '.join(simp_hits[:8])}")

    return res


def check_js_syntax(html_text: str, label: str) -> List[str]:
    """Extract all inline <script> blocks and validate JS syntax with `node --check`."""
    node_bin = shutil.which("node")
    if not node_bin:
        return []
    scripts = re.findall(r"<script\b[^>]*>([\s\S]*?)</script>", html_text, re.IGNORECASE)
    errors: List[str] = []
    for idx, script in enumerate(scripts):
        if not script.strip():
            continue
        with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8", delete=True) as tf:
            tf.write(script)
            tf.flush()
            proc = subprocess.run([node_bin, "--check", tf.name], capture_output=True, text=True)
            if proc.returncode != 0:
                err_msg = (proc.stderr or proc.stdout).strip().splitlines()[:3]
                errors.append(f"JS syntax error in <script> #{idx + 1}: {' | '.join(err_msg)}")
    return errors


def validate_dashboard(html_path: Path) -> CheckResult:
    rel = str(html_path.relative_to(REPO_ROOT)) if html_path.is_relative_to(REPO_ROOT) else str(html_path)
    res = CheckResult(path=rel, kind="dashboard", metric_a="0 KB", metric_b="0 scripts")

    if not html_path.exists():
        res.fail("File does not exist")
        return res

    raw = html_path.read_text(encoding="utf-8")
    size_bytes = len(raw.encode("utf-8"))
    res.metric_a = f"{size_bytes / 1024:.1f} KB"

    is_index = html_path.name == "index.html"
    min_size = 3000 if is_index else 10000
    if size_bytes < min_size:
        res.fail(f"File too small ({size_bytes} bytes < {min_size} bytes)")

    if "<!DOCTYPE html>" not in raw and "<!doctype html>" not in raw:
        res.fail("Missing <!DOCTYPE html>")
    if "<style" not in raw or "</style>" not in raw:
        res.fail("Missing inline <style> block")

    # Zero external CDN dependencies
    cdn_hits = 0
    for pat, msg in CDN_PATTERNS:
        if pat.search(raw):
            res.fail(msg)
            cdn_hits += 1

    # JS syntax validation
    scripts = re.findall(r"<script\b[^>]*>([\s\S]*?)</script>", raw, re.IGNORECASE)
    js_errors = check_js_syntax(raw, rel)
    for err in js_errors:
        res.fail(err)

    js_status = "JS OK" if not js_errors else f"JS ERR({len(js_errors)})"
    res.metric_b = f"{js_status} / {cdn_hits} CDN"

    if is_index:
        # Check links to all 12 dashboards and 5 tracks
        for i in range(1, 13):
            target = f"nb{i:02d}_dashboard.html"
            if target not in raw:
                res.fail(f"Missing link to {target}")
        for track in [
            "SFT Foundations",
            "Offline Alignment",
            "Online RLVR & GRPO",
            "Systems & Evaluation",
            "Scale & Agentic RL",
        ]:
            if track not in raw and track.replace("&", "&amp;") not in raw:
                res.fail(f"Missing track section '{track}'")
        if "Open in Colab" not in raw:
            res.fail("Missing 'Open in Colab' badge/link")
    else:
        nb_num = extract_nb_num(html_path.name)
        if nb_num:
            scope_id = f"distill-nb{nb_num}"
            if f'id="{scope_id}"' not in raw and f"id='{scope_id}'" not in raw:
                res.fail(f"Missing root container id='{scope_id}'")
            if f"#{scope_id}" not in raw:
                res.fail(f"Missing CSS scoping under '#{scope_id}'")
        if "distill-root" not in raw:
            res.fail("Missing class 'distill-root'")
        if not scripts:
            res.fail("Missing inline <script> block")
        else:
            joined_js = "\n".join(scripts)
            if not re.search(r"\(\s*\(\s*\)\s*=>|\(\s*function\s*\(", joined_js):
                res.fail("JS must be wrapped in an IIFE (() => { ... })()")
        if "<svg" not in raw.lower() and "<canvas" not in raw.lower():
            res.fail("Missing inline SVG or Canvas visualization")
        if "Colab" not in raw:
            res.fail("Missing Colab telemetry comparison section")

    if re.search(r'<svg\b[^>]*\bheight\s*=\s*["\']auto["\']', raw, re.IGNORECASE):
        res.fail('Invalid SVG attribute height="auto" (use CSS style="height:auto" instead)')

    # Traditional Chinese check
    simp_hits = find_simplified_terms(raw)
    if simp_hits:
        res.fail(f"Simplified Chinese terms detected: {', '.join(simp_hits[:8])}")

    return res


def discover_all_targets() -> Tuple[List[Path], List[Path]]:
    nb_dir = REPO_ROOT / "notebooks"
    db_dir = REPO_ROOT / "dashboards"

    expected_nbs = [
        nb_dir / "01_sft_data_pipeline_and_masking_traps.ipynb",
        nb_dir / "02_sft_internals_packing_and_vram_accounting.ipynb",
        nb_dir / "03_reward_modeling_dpo_and_simpo_from_scratch.ipynb",
        nb_dir / "04_offline_alignment_failure_debugging_lab.ipynb",
        nb_dir / "05_rlvr_and_grpo_from_scratch.ipynb",
        nb_dir / "06_online_rl_stability_and_debugging_lab.ipynb",
        nb_dir / "07_post_training_systems_vllm_and_logprob_mismatch.ipynb",
        nb_dir / "08_eval_passk_llm_judge_and_alignment_tax.ipynb",
        nb_dir / "09_distributed_training_fsdp_zero_and_memory_math.ipynb",
        nb_dir / "10_agentic_multi_turn_rl_and_tool_use.ipynb",
        nb_dir / "11_ppo_gae_and_online_rlhf_with_reward_model.ipynb",
        nb_dir / "12_rejection_sampling_prm_and_distillation.ipynb",
    ]
    expected_dbs = [db_dir / "index.html"] + [
        db_dir / f"nb{i:02d}_dashboard.html" for i in range(1, 13)
    ]
    return expected_nbs, expected_dbs


def print_table(results: List[CheckResult]) -> None:
    headers = ["Artifact", "Type", "Size/Cells", "Code/JS", "Status", "Notes"]
    rows = []
    for r in results:
        status = "PASS" if r.passed else "FAIL"
        notes = "; ".join(r.errors[:2]) if r.errors else ("; ".join(r.warnings[:2]) if r.warnings else "OK")
        if len(notes) > 76:
            notes = notes[:73] + "..."
        rows.append([r.path, r.kind, r.metric_a, r.metric_b, status, notes])

    widths = [len(h) for h in headers]
    for row in rows:
        for i, val in enumerate(row):
            widths[i] = max(widths[i], len(val))

    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    fmt = "| " + " | ".join(f"{{:<{w}}}" for w in widths) + " |"

    print(sep)
    print(fmt.format(*headers))
    print(sep)
    for row in rows:
        print(fmt.format(*row))
    print(sep)

    # Full error detail dump for any failing file
    failures = [r for r in results if not r.passed]
    if failures:
        print("\nDetailed Failure Report:")
        for r in failures:
            print(f"\n[FAIL] {r.path}")
            for err in r.errors:
                print(f"  - ERROR: {err}")
            for warn in r.warnings:
                print(f"  - WARN:  {warn}")

    passed_cnt = sum(1 for r in results if r.passed)
    print(f"\nSummary: {passed_cnt}/{len(results)} artifacts passed.")


def main(argv: List[str]) -> int:
    results: List[CheckResult] = []
    if not argv or "--all" in argv:
        nbs, dbs = discover_all_targets()
        for nb in nbs:
            results.append(validate_notebook(nb))
        for db in dbs:
            results.append(validate_dashboard(db))
    else:
        for arg in argv:
            p = Path(arg).resolve()
            if p.suffix == ".ipynb":
                results.append(validate_notebook(p))
            elif p.suffix == ".html":
                results.append(validate_dashboard(p))
            else:
                res = CheckResult(path=arg, kind="unknown", metric_a="-", metric_b="-")
                res.fail(f"Unsupported file extension: {p.suffix}")
                results.append(res)

    print_table(results)
    return 0 if all(r.passed for r in results) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
