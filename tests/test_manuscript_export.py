from pathlib import Path

import pytest

from manuscript_tables import LABELS
from reproduce_manuscript import FIGURES, TABLES, compare_to_manuscript, load_reference_runs


@pytest.fixture
def artifacts(tmp_path):
    out = tmp_path / "export"
    out.mkdir()
    manuscript = tmp_path / "paper"
    (manuscript / "figures").mkdir(parents=True)
    includes = []
    blocks = []
    for name in FIGURES:
        body = f"Test EPS for {name}\r\n".encode()
        (out / name).write_bytes(body)
        (manuscript / "figures" / name).write_bytes(body)
        includes.append(rf"\includegraphics[width=\linewidth]{{{name}}}")
    for label, name in zip(LABELS, TABLES, strict=True):
        block = "\\begin{table}[htbp]\n" + rf"\label{{tab:{label}}}" + "\n\\end{table}\n"
        (out / name).write_text(block, encoding="utf-8")
        blocks.append(block)
    tex = manuscript / "main.tex"
    tex.write_text("\n".join(includes + blocks), encoding="utf-8")
    return out, tex


def test_compare_exact(artifacts):
    compare_to_manuscript(*artifacts)


def test_detect_figure_drift(artifacts):
    out, _ = artifacts
    (out / "Fig4.eps").write_bytes(b"Different art")
    with pytest.raises(ValueError, match="Fig4.eps: EPS differs"):
        compare_to_manuscript(*artifacts)


def test_detect_table_drift(artifacts):
    out, _ = artifacts
    path = out / "Table2.tex"
    path.write_text(path.read_text(encoding="utf-8").replace("tab:preflib", "tab:changed"),
                    encoding="utf-8")
    with pytest.raises(ValueError, match=r"main\.tex \(tab:preflib\)"):
        compare_to_manuscript(*artifacts)


def test_missing_runs_explain_required_input(tmp_path):
    with pytest.raises(FileNotFoundError, match="full synthetic experiment suite"):
        load_reference_runs(Path(tmp_path))
