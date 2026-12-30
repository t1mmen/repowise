"""Disposable progress for the worker's immutable, single-revision source view."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import structlog

from repowise.core.cache_seal import dump_sealed_pickle, load_sealed_pickle

log = structlog.get_logger(__name__)


@dataclass(frozen=True)
class Progress:
    directory: Path
    identity: str

    def parse(self, files: list, parse_guarded: Any, macro_facts: Any) -> list:
        """Keep successful batches until the regular parse cache can replace them."""
        results = []
        for start in range(0, len(files), 256):
            batch = files[start : start + 256]
            keys = [(fi.path, fi.language, digest) for _, (fi, _), digest in batch]
            signature = (keys, macro_facts.digest if macro_facts is not None else None)
            name = f"parse-{start}.pkl"
            saved = self.read(name)
            if saved and saved[0] == signature:
                parsed = saved[1]
                for item, (_, (fi, _), _) in zip(parsed, batch, strict=True):
                    item.file_info = fi
            else:
                parsed = parse_guarded(batch, macro_facts=macro_facts)
                if all(hasattr(item, "file_info") for item in parsed):
                    self.write(name, (signature, parsed))
            results.extend(parsed)
        return results

    def read(self, name: str) -> Any:
        try:
            return load_sealed_pickle(self.directory / name, domain=self.identity + name)
        except FileNotFoundError:
            return None
        except Exception as exc:
            log.warning("checkpoint_ignored", reason=type(exc).__name__)
            return None

    def write(self, name: str, value: Any) -> bool:
        try:
            dump_sealed_pickle(self.directory / name, value, domain=self.identity + name)
        except Exception as exc:
            log.warning("checkpoint_skipped", reason=type(exc).__name__)
            return False
        return True


def progress(root: Path | None) -> Progress | None:
    if root is None or str(root) != os.getenv("PAM_REPOWISE_SOURCE"):
        return None
    pin = os.getenv("PAM_REPOWISE_PIN")
    if not pin or os.getenv("REPOWISE_DEFER_ANALYSIS") != "1":
        return None
    return _pinned_progress(root, pin)


@lru_cache(maxsize=1)
def _pinned_progress(root: Path, pin: str) -> Progress | None:
    from repowise.core.ingestion.graph_fingerprint import graph_fingerprint
    from repowise.core.workspace.update import get_head_commit

    owner = Path(os.environ["PAM_REPOWISE_PRIMARY_ONLY"])
    folder = root.parent.parent
    if (
        root.parent.name != "view"
        or folder.parent != Path.home() / ".local/share/personal-agentic-marketplace/repowise/demand"
        or not folder.name.startswith("resume-")
        or folder.resolve() != folder
        or not (root / ".repowise").samefile(owner / ".repowise")
        or get_head_commit(root) != pin
    ):
        return None
    key = (str(owner), str(root), pin, graph_fingerprint())
    return Progress(folder, hashlib.sha256(repr(key).encode()).hexdigest())
