"""Paths for optional manuscript tools maintained in the research workspace."""

from pathlib import Path
import sys


ENGINE = Path(__file__).resolve().parents[1]


def research_papers():
    if ENGINE.parent.name != 'modules':
        raise FileNotFoundError('Manuscript tools require the matterweave-micro-repo workspace')
    workspace = ENGINE.parent.parent
    papers = workspace/'papers'
    if not papers.is_dir():
        raise FileNotFoundError('The workspace papers directory is missing')
    if str(workspace) not in sys.path:
        sys.path.insert(0, str(workspace))
    return papers


def recorded_path(path):
    """Resolve legacy manuscript paths without changing recorded evidence keys."""
    path = Path(path)
    try:
        relative = path.relative_to(ENGINE/'paper')
    except ValueError:
        return path
    protocol = ENGINE/'benchmarks/protocols'/relative
    return protocol if protocol.is_file() else research_papers()/relative
