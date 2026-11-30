"""Minimal reader for PrefLib files (soc, soi, toc, toi, cat), with download cache.

Each file is returned as grouped ballots: ``levels`` (U, M), higher is better,
and ``counts`` (U,), the multiplicity of each distinct ballot.

* Ordinal files (soc, soi, toc, toi): a ballot ``a, {b, c}, d`` with r ranked
  classes gives level r to its first class, ..., 1 to its last; unranked
  alternatives get level 0 (tied at the bottom).
* Categorical files (cat): categories are listed best first. With K
  categories, category i (1-based) gets level K - i. Alternatives a voter
  left uncategorized are merged into the lowest category (level 0), as the
  Voter Autrement codebooks do for missing scores; ``n_uncategorized`` counts
  them.

Format: https://preflib.github.io/PrefLib-Jekyll/format
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PREFLIB_COMMIT = "03f5a88df70668ea0ab30062562fd57bf721d360"
RAW = f"https://raw.githubusercontent.com/PrefLib/PrefLib-Data/{PREFLIB_COMMIT}/"
TREE = f"https://api.github.com/repos/PrefLib/PrefLib-Data/git/trees/{PREFLIB_COMMIT}?recursive=1"
ORDINAL = ("soc", "soi", "toc", "toi")


@dataclass
class PreflibFile:
    name: str                  # file name, e.g. 00001-00000001.soi
    title: str
    data_type: str             # soc, soi, toc, toi or cat
    alternatives: list[str]
    levels: np.ndarray         # (U, M) ballot levels, higher is better, 0 = bottom
    counts: np.ndarray         # (U,) multiplicities
    categories: list[str]      # category names, best first (cat only)
    n_uncategorized: int = 0   # voter-alternative pairs left uncategorized (cat only)

    @property
    def n_voters(self) -> int:
        return int(self.counts.sum())


def list_files(cache_dir: Path) -> list[str]:
    """Paths of every file of the PrefLib-Data repository (cached)."""
    cache_dir = cache_dir / PREFLIB_COMMIT
    cache = cache_dir / "tree.json"
    if not cache.exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
        tree = json.load(urllib.request.urlopen(TREE, timeout=60))
        if tree.get("truncated"):
            raise RuntimeError("GitHub tree listing truncated")
        cache.write_text(json.dumps([i["path"] for i in tree["tree"] if i["type"] == "blob"]))
    return json.loads(cache.read_text())


def fetch(path: str, cache_dir: Path) -> Path:
    """Download ``path`` (relative to the repository root) once, return the local copy."""
    local = cache_dir / PREFLIB_COMMIT / path
    if not local.exists():
        local.parent.mkdir(parents=True, exist_ok=True)
        tmp = local.with_suffix(local.suffix + ".part")
        for attempt in range(5):
            try:
                with urllib.request.urlopen(RAW + urllib.parse.quote(path), timeout=120) as r:
                    tmp.write_bytes(r.read())
                break
            except OSError:
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)
        os.replace(tmp, local)
    return local


def _split_items(body: str) -> list[list[int]]:
    """``1, {2,3}, 4, {}`` -> [[1], [2, 3], [4], []]."""
    items = []
    for m in re.finditer(r"\{([^}]*)\}|(\d+)", body):
        if m.group(2) is not None:
            items.append([int(m.group(2))])
        else:
            inner = m.group(1).strip()
            items.append([int(x) for x in inner.split(",") if x.strip()] if inner else [])
    return items


def read(path: Path) -> PreflibFile:
    meta: dict[str, str] = {}
    alternatives: dict[int, str] = {}
    categories: dict[int, str] = {}
    rows: list[tuple[int, list[list[int]]]] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith("#"):
                m = re.match(r"# ALTERNATIVE NAME (\d+): (.*)", line)
                if m:
                    alternatives[int(m.group(1))] = m.group(2)
                    continue
                m = re.match(r"# CATEGORY NAME (\d+): (.*)", line)
                if m:
                    categories[int(m.group(1))] = m.group(2)
                    continue
                m = re.match(r"# ([A-Z ]+): ?(.*)", line)
                if m:
                    meta[m.group(1)] = m.group(2)
                continue
            count, body = line.split(":", 1)
            rows.append((int(count), _split_items(body)))

    data_type = meta["DATA TYPE"].strip()
    m = int(meta["NUMBER ALTERNATIVES"])
    names = [alternatives.get(j, str(j)) for j in range(1, m + 1)]
    levels = np.zeros((len(rows), m), dtype=float)
    counts = np.array([c for c, _ in rows], dtype=float)
    uncategorized = 0
    for u, (c, items) in enumerate(rows):
        if data_type == "cat":
            k = len(categories)
            seen = np.zeros(m, dtype=bool)
            for i, alts in enumerate(items):
                for a in alts:
                    levels[u, a - 1] = k - 1 - i
                    seen[a - 1] = True
            uncategorized += c * int((~seen).sum())  # stay at level 0
        elif data_type in ORDINAL:
            r = len(items)
            for i, alts in enumerate(items):
                for a in alts:
                    levels[u, a - 1] = r - i
        else:
            raise ValueError(f"unsupported data type {data_type}")
    return PreflibFile(
        name=path.name,
        title=meta.get("TITLE", path.stem),
        data_type=data_type,
        alternatives=names,
        levels=levels,
        counts=counts,
        categories=[categories[i] for i in sorted(categories)],
        n_uncategorized=uncategorized,
    )
