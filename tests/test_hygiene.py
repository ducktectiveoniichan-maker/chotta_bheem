"""House rules that hold for every file in the repository."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEXT = {".py", ".md", ".toml", ".json", ".txt", ".yml", ".yaml", ".cfg", ".ini"}
DASHES = {"\u2014": "em dash", "\u2013": "en dash", "\u2015": "horizontal bar"}


def files():
    for path in ROOT.rglob("*"):
        if path.is_file() and path.suffix in TEXT and not {".git", "__pycache__", ".venv"} & set(path.parts):
            yield path


def test_no_em_or_en_dashes_anywhere():
    found = []
    for path in files():
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            for ch, name in DASHES.items():
                if ch in line:
                    found.append(f"{path.relative_to(ROOT)}:{n}: {name}")
    assert not found, "\n".join(found)
