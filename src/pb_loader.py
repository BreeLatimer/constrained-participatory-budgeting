"""Loader for Pabulib .pb files (participatory budgeting instances).

A .pb file has three sections, each introduced by a line holding only its name:

    META      key;value rows (budget, num_projects, num_votes, vote_type, ...)
    PROJECTS  a header row, then one row per project (project_id, cost, votes, category, ...)
    VOTES     a header row, then one row per voter (voter_id, vote, ...)

Fields are separated by semicolons. In the VOTES section the `vote` field is a
comma-separated list of project ids for approval voting.

The loader returns an `Instance` that every method (greedy, exact solver, NSGA-II)
shares, so all three work on exactly the same numbers.
"""
import csv
import io
from collections import Counter
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Instance:
    """One participatory-budgeting election, ready for optimization.

    Attributes:
        name:        instance name from META (falls back to the file name).
        budget:      total money available.
        ids:         project ids as strings, in file order; position = project index.
        costs:       float array, cost of each project.
        file_votes:  approval counts stated in the PROJECTS table (used only as a check).
        categories:  per project, a tuple of category names (empty tuple = none given).
        ballots:     list of (project-index tuple, how many voters cast exactly that ballot).
        n_voters:    number of voters with a non-empty ballot.
        meta:        the raw META dictionary.
    """
    name: str
    budget: float
    ids: list
    costs: np.ndarray
    file_votes: np.ndarray
    categories: list
    ballots: list
    n_voters: int
    meta: dict = field(default_factory=dict)
    group_names: list = field(default_factory=list)   # e.g. neighbourhood names (empty if the file has none)
    gballots: list = field(default_factory=list)      # (project-index tuple, group index, count)

    @property
    def n(self):
        """Number of projects."""
        return len(self.ids)

    def votes_per_project(self):
        """Approval votes recomputed from the ballots (one vote per voter per project)."""
        v = np.zeros(self.n)
        for ballot, count in self.ballots:
            for j in ballot:
                v[j] += count
        return v

    def category_names(self):
        """Sorted list of all category names that appear."""
        return sorted({c for cats in self.categories for c in cats})


def _split_sections(text):
    """Cut the file text into {'META': [...rows...], 'PROJECTS': [...], 'VOTES': [...]}."""
    sections, current = {}, None
    for line in text.splitlines():
        stripped = line.strip().lstrip("﻿")
        if stripped in ("META", "PROJECTS", "VOTES"):
            current = stripped
            sections[current] = []
        elif current is not None and stripped:
            sections[current].append(line)
    return sections


def _rows(lines):
    """Parse semicolon-separated lines (with quoting) into a list of rows."""
    return list(csv.reader(io.StringIO("\n".join(lines)), delimiter=";", quotechar='"'))


def _to_float(s):
    """Parse a number that may contain spaces or comma/point decimal marks."""
    s = str(s).strip().replace(" ", "").replace(" ", "")
    if s.count(",") == 1 and "." not in s:
        s = s.replace(",", ".")
    else:
        s = s.replace(",", "")
    return float(s)


def load_pb(path):
    """Read a .pb file and return an Instance.

    Only approval ballots are supported (the project's scope). Projects that
    appear in a ballot but not in the PROJECTS table are ignored.
    """
    with open(path, encoding="utf-8-sig") as fh:
        text = fh.read()
    sec = _split_sections(text)
    for need in ("META", "PROJECTS", "VOTES"):
        if need not in sec:
            raise ValueError(f"{path}: missing section {need}")

    meta = {r[0].strip(): (r[1].strip() if len(r) > 1 else "") for r in _rows(sec["META"]) if r}
    if meta.get("vote_type", "approval") != "approval":
        raise ValueError(f"{path}: vote_type {meta.get('vote_type')!r} is not approval")

    # --- PROJECTS -----------------------------------------------------------
    prows = _rows(sec["PROJECTS"])
    header = [h.strip() for h in prows[0]]
    col = {h: i for i, h in enumerate(header)}
    ids, costs, fvotes, cats = [], [], [], []
    for r in prows[1:]:
        if not r:
            continue
        ids.append(r[col["project_id"]].strip())
        costs.append(_to_float(r[col["cost"]]))
        fvotes.append(_to_float(r[col["votes"]]) if "votes" in col and r[col["votes"]].strip() else 0.0)
        raw = r[col["category"]].strip() if "category" in col and col["category"] < len(r) else ""
        # A project can carry several categories separated by commas.
        cats.append(tuple(c.strip() for c in raw.split(",") if c.strip()))
    index = {pid: k for k, pid in enumerate(ids)}

    # --- VOTES --------------------------------------------------------------
    vrows = _rows(sec["VOTES"])
    vheader = [h.strip() for h in vrows[0]]
    vcol = vheader.index("vote")
    gcol = vheader.index("neighborhood") if "neighborhood" in vheader else None
    group_index, gcounter = {}, Counter()
    counter = Counter()
    for r in vrows[1:]:
        if not r or vcol >= len(r):
            continue
        # Accept both "1,2,3" and the python-list look "['1','2']" seen in web previews.
        raw = r[vcol].replace("[", "").replace("]", "").replace("'", "")
        picked = sorted({index[p.strip()] for p in raw.split(",") if p.strip() in index})
        if picked:
            counter[tuple(picked)] += 1  # identical ballots are merged here
            if gcol is not None and gcol < len(r) and r[gcol].strip() not in ("", "-"):
                g = group_index.setdefault(r[gcol].strip(), len(group_index))
                gcounter[(tuple(picked), g)] += 1  # same ballot, kept apart per neighbourhood
    ballots = list(counter.items())
    n_voters = sum(c for _, c in ballots)

    budget = _to_float(meta["budget"])
    return Instance(
        name=meta.get("instance", str(path)),
        budget=budget,
        ids=ids,
        costs=np.array(costs),
        file_votes=np.array(fvotes),
        categories=cats,
        ballots=ballots,
        n_voters=n_voters,
        meta=meta,
        group_names=sorted(group_index, key=group_index.get),
        gballots=[(b, g, c) for (b, g), c in gcounter.items()],
    )


def check(inst):
    """Print the numbers that must match the file's META and PROJECTS table."""
    print(f"{inst.name}: {inst.n} projects (META says {inst.meta.get('num_projects')}), "
          f"{inst.n_voters} voters with ballots (META num_votes {inst.meta.get('num_votes')}), "
          f"{len(inst.ballots)} distinct ballots, budget {inst.budget:,.0f}")
    diff = np.abs(inst.votes_per_project() - inst.file_votes)
    print(f"  max |recomputed votes - PROJECTS votes| = {diff.max():.0f}")
    print(f"  total cost of all projects = {inst.costs.sum():,.0f} "
          f"({inst.costs.sum() / inst.budget:.1f}x the budget)")
    print(f"  categories: {Counter(c for cs in inst.categories for c in (cs or ('(none)',))).most_common()}")


if __name__ == "__main__":
    import sys
    for p in sys.argv[1:]:
        check(load_pb(p))
