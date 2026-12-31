"""Only immutable source views may reuse an interrupted build."""
import asyncio
import subprocess

import pytest

from repowise.core.ingestion.git_indexer import function_blame
from repowise.core.pipeline.incremental import graph
from repowise.core.update_progress import progress


def test_pinned_retry_reuses_graph_and_history(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    folder = tmp_path / ".local/share/personal-agentic-marketplace/repowise/demand/resume-test"
    root = folder / "view" / "repo"
    root.mkdir(parents=True)
    owner = tmp_path / "owner"
    index = owner / ".repowise"
    index.mkdir(parents=True)
    (root / ".repowise").symlink_to(index)
    target = root / "example.py"

    def git(*args):
        return subprocess.check_output(["git", "-C", root, *args], text=True).strip()

    def commit(content):
        target.write_text(content)
        git("add", "example.py")
        git("-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-qm", "edit")
        return git("rev-parse", "HEAD")

    git("init", "-q")
    pin = commit("def first(): return 1\n")
    assert progress(root) is None
    monkeypatch.setenv("PAM_REPOWISE_SOURCE", str(root))
    monkeypatch.setenv("PAM_REPOWISE_PRIMARY_ONLY", str(owner))
    monkeypatch.setenv("REPOWISE_DEFER_ANALYSIS", "1")
    monkeypatch.setenv("PAM_REPOWISE_PIN", pin)
    assert progress(root) is not None

    from repowise.core.ingestion import ChangeDetector, parser

    parsed = []
    original = parser.parse_file

    def interrupt_second(info, source, *args, **kwargs):
        parsed.append(source)
        if len(parsed) == 2:
            raise KeyboardInterrupt
        return original(info, source, *args, **kwargs)

    with monkeypatch.context() as ctx:
        ctx.setattr(parser, "parse_file", interrupt_second)
        before = b"def previous(): return 0\n"
        after = target.read_bytes()
        detector = ChangeDetector(root)
        old = detector.parse_bytes(before, target.name)
        with pytest.raises(KeyboardInterrupt):
            detector.parse_bytes(after, target.name)
        retry = ChangeDetector(root)
        recovered = retry.parse_bytes(before, target.name)
        current = retry.parse_bytes(after, target.name)
        assert parsed == [before, after, after]
        assert old.symbols == recovered.symbols and recovered.symbols[0].name == "previous"
        assert current.symbols[0].name == "first"
        assert old.file_info is not recovered.file_info
        retry.parse_bytes(after, "other.py")
        assert len(parsed) == 4

    async def no_seed(*args, **kwargs):
        return None, None

    class Stop(Exception):
        pass

    graphs = []
    rewritten = []

    async def history(path, diffs, cfg, patterns, builder, sources, **kwargs):
        graphs.append((set(builder.graph().nodes), sources))
        rewritten.append(graph.persisted_paths(diffs, builder))
        raise Stop

    monkeypatch.setattr(graph, "_load_update_seed", no_seed)
    monkeypatch.setattr(graph, "_index_git_metadata", history)
    build = graph.build_repo_graph
    calls = []

    def count(*args, **kwargs):
        calls.append(1)
        return build(*args, **kwargs)

    monkeypatch.setattr(graph, "build_repo_graph", count)

    def attempt():
        with pytest.raises(Stop):
            asyncio.run(graph.rebuild_graph_and_git(root, [], {}, [], patch_graph=True))

    attempt()
    assert (folder / "graph.pkl").is_file()
    (index / "state.json").write_text(
        '{"graph_update":{"incomplete_sources":["example.py","gone.py"]}}'
    )
    attempt()
    assert rewritten == [[], ["example.py"]]
    assert graphs[0] == graphs[1] and graphs[0][0] and len(calls) == 1
    (folder / "graph.pkl").write_bytes(b"truncated")
    attempt()
    assert len(calls) == 2
    blames = []

    def blame(*args):
        blames.append(1)
        return "a" * 40 + " 1 1 1\nauthor Tester\nauthor-time 123\n\tline\n"

    monkeypatch.setattr(function_blame, "_run_blame", blame)
    for _ in range(2):
        assert function_blame.build_blame_index(None, "example.py", repo_path=root).lines
    assert len(blames) == 1
    monkeypatch.setenv("PAM_REPOWISE_PIN", commit("def second(): return 2\n"))
    attempt()
    assert len(calls) == 3 and graphs[-1][0] != graphs[0][0]
    assert function_blame.build_blame_index(None, "example.py", repo_path=root).lines
    assert len(blames) == 2


def test_partial_parse_restarts_at_unfinished_batch(tmp_path):
    from types import SimpleNamespace

    from repowise.core.update_progress import Progress

    cache = Progress(tmp_path, "first")
    files = [(i, (SimpleNamespace(path=str(i), language="python"), b""), str(i)) for i in range(257)]
    calls = []

    def parse(batch, **kwargs):
        calls.append(len(batch))
        if len(calls) == 2:
            raise InterruptedError
        return [SimpleNamespace(file_info=fi) for _, (fi, _), _ in batch]

    with pytest.raises(InterruptedError):
        cache.parse(files, parse, None)
    results = cache.parse(files, parse, None)
    assert calls == [256, 1, 1]
    assert all(row.file_info is item[1][0] for row, item in zip(results, files, strict=True))
    files[0] = (0, files[0][1], "changed")
    cache.parse(files, parse, None)
    assert calls[-1] == 256

@pytest.mark.parametrize("failure", ["timeout", "read"])
@pytest.mark.parametrize("persistent", [True, False])
def test_pinned_retry_keeps_other_files_and_records_gaps(tmp_path, monkeypatch, failure, persistent):
    from repowise.core.pipeline.phases import ingestion

    (tmp_path / "tax.py").write_text("def tax(): return 1\n")
    (tmp_path / "user.py").write_text("def user(): return 2\n")
    monkeypatch.setenv("PAM_REPOWISE_SOURCE", str(tmp_path))
    calls = []
    read = ingestion._read_sources
    parse = ingestion.parse_guarded

    def interrupted_read(files, progress):
        calls.append([fi.path for fi in files])
        return [
            (fi, data) for fi, data in read(files, progress)
            if fi.path != "tax.py" or (not persistent and len(calls) > 1)
        ]

    def interrupted_parse(jobs, **kwargs):
        calls.append([fi.path for _, (fi, _), _ in jobs])
        return [
            TimeoutError("deadline") if fi.path == "tax.py" and (persistent or len(calls) == 1)
            else result
            for (_, (fi, _), _), result in zip(jobs, parse(jobs, **kwargs), strict=True)
        ]

    if failure == "timeout":
        monkeypatch.setattr(ingestion, "parse_guarded", interrupted_parse)
    else:
        monkeypatch.setattr(ingestion, "_read_sources", interrupted_read)

    files, _, builder, _, _ = graph.build_repo_graph(tmp_path, [])
    assert calls[1:] == [["tax.py"]]
    assert {pf.file_info.path for pf in files} == ({"user.py"} if persistent else {"user.py", "tax.py"})
    assert builder.incomplete_sources == (["tax.py"] if persistent else [])


@pytest.mark.parametrize("pinned", [False, True])
async def test_withdraw_missing_symbols_only_for_managed_updates(tmp_path, monkeypatch, pinned):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from repowise.core.persistence import crud
    from repowise.core.pipeline import persist
    from repowise.core.pipeline.incremental.persist_index import persist_symbols

    monkeypatch.setenv("PAM_REPOWISE_SOURCE", str(tmp_path if pinned else tmp_path / "other"))
    reconcile = AsyncMock()
    refresh = AsyncMock()
    monkeypatch.setattr(crud, "reconcile_symbols_for_files", reconcile)
    monkeypatch.setattr(persist, "persist_incremental_symbols", refresh)
    ctx = SimpleNamespace(
        session=object(), repo_id="shop", timings=None, parsed_files=[], repo_path=tmp_path,
        graph_builder=SimpleNamespace(incomplete_sources=["tax.py"]), changed_paths={"tax.py"},
    )
    await persist_symbols(ctx)
    refresh.assert_awaited_once_with(ctx.session, "shop", [], {"tax.py"})
    if pinned:
        reconcile.assert_awaited_once_with(ctx.session, "shop", ["tax.py"], [])
    else:
        reconcile.assert_not_awaited()
