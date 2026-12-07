"""The manifest of what is in an index, and incremental ingestion of folders (plan step 5.1)."""

from __future__ import annotations

import shutil
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from ragkit.cli import app
from ragkit.embed.fake import FakeEmbedder
from ragkit.ingest.chunkers.structure_aware import StructureAwareChunker
from ragkit.ingest.loaders.markdown import MarkdownLoader
from ragkit.ingest.manifest import MemoryManifest, SqliteManifest
from ragkit.ingest.pipeline import IngestPipeline, SyncResult
from ragkit.models import ManifestEntry
from ragkit.ports import Manifest
from ragkit.stores.keyword.bm25 import Bm25Index
from ragkit.stores.vector.memory_store import MemoryVectorStore
from ragkit.tokenize import WordTokenizer

INDEX = "docs@v1"
LOADERS = [MarkdownLoader()]


class CountingEmbedder(FakeEmbedder):
    def __init__(self) -> None:
        super().__init__()
        self.texts: list[str] = []

    async def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        self.texts.extend(texts)
        return await super().embed_documents(texts)


# --- the manifest itself --------------------------------------------------------------------------


@pytest.fixture(params=["memory", "sqlite"])
def manifest(request: pytest.FixtureRequest, tmp_path: Path) -> Manifest:
    if request.param == "memory":
        return MemoryManifest()
    return SqliteManifest(tmp_path / "manifest.sqlite")


def entry(doc_id: str, fingerprint: str = "h1", named: bool = False) -> ManifestEntry:
    return ManifestEntry(doc_id, f"/src/{doc_id}", doc_id, fingerprint, named)


async def test_entries_are_recorded_replaced_and_forgotten_per_index(manifest: Manifest) -> None:
    await manifest.record(INDEX, [entry("a"), entry("b", named=True)])
    await manifest.record("other@v1", [entry("a", "z")])
    await manifest.record(INDEX, [entry("a", "h2")])
    assert await manifest.entries(INDEX) == {"a": entry("a", "h2"), "b": entry("b", named=True)}
    await manifest.forget(INDEX, ["a", "never-there"])
    assert list(await manifest.entries(INDEX)) == ["b"]
    assert list(await manifest.entries("other@v1")) == ["a"]


async def test_a_sqlite_manifest_survives_reopening(tmp_path: Path) -> None:
    await SqliteManifest(tmp_path / "m.sqlite").record(INDEX, [entry("a")])
    assert await SqliteManifest(tmp_path / "m.sqlite").entries(INDEX) == {"a": entry("a")}


# --- syncing a folder -----------------------------------------------------------------------------


class Kit:
    def __init__(self, max_tokens: int = 100) -> None:
        self.store = MemoryVectorStore()
        self.keyword = Bm25Index()
        self.manifest = MemoryManifest()
        self.embedder = CountingEmbedder()
        self.max_tokens = max_tokens

    def pipeline(self) -> IngestPipeline:
        chunker = StructureAwareChunker(
            tokenizer=WordTokenizer(), max_tokens=self.max_tokens, min_tokens=0
        )
        return IngestPipeline(
            chunker, self.embedder, self.store, self.keyword, manifest=self.manifest
        )

    async def sync(self, *paths: Path) -> SyncResult:
        self.embedder.texts.clear()
        return await self.pipeline().sync(INDEX, list(paths), LOADERS)

    async def stored(self) -> dict[str, str]:
        found: dict[str, str] = {}
        for chunk in sorted(await self.store.list_chunks(INDEX), key=lambda c: (c.doc_id, c.start)):
            found[chunk.doc_id] = found.get(chunk.doc_id, "") + chunk.text
        return found


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    write(tmp_path / "docs" / "a.md", "# A\n\nApples are red.")
    write(tmp_path / "docs" / "b.md", "# B\n\nBananas are yellow.")
    return tmp_path / "docs"


async def test_syncing_an_unchanged_folder_embeds_and_writes_nothing(folder: Path) -> None:
    kit = Kit()
    first = await kit.sync(folder)
    assert (first.report.documents, first.report.updated, first.report.unchanged) == (2, 2, 0)
    generation = await kit.store.generation(INDEX)
    again = await kit.sync(folder)
    assert (again.report.updated, again.report.unchanged, again.report.chunks) == (0, 2, 0)
    assert kit.embedder.texts == [] and again.report.deleted == []
    assert await kit.store.generation(INDEX) == generation


async def test_only_the_changed_document_is_embedded_again(folder: Path) -> None:
    kit = Kit()
    await kit.sync(folder)
    write(folder / "b.md", "# B\n\nBananas turn brown.")
    done = await kit.sync(folder)
    assert (done.report.updated, done.report.unchanged) == (1, 1)
    assert len(kit.embedder.texts) == 1 and "brown" in kit.embedder.texts[0]
    assert "yellow" not in str(await kit.stored())


async def test_changed_metadata_or_chunking_is_a_change(folder: Path) -> None:
    kit = Kit()
    write(folder / "a.md", "# A\n\nApples are red. They are sweet too.")
    write(folder / "b.md", "# B\n\nBananas are yellow. They are soft too.")
    await kit.sync(folder)
    write(folder / "a.md", "---\nproduct: fruit\n---\n# A\n\nApples are red. They are sweet too.")
    assert (await kit.sync(folder)).report.updated == 1
    kit.max_tokens = 5  # the same files, cut differently
    assert (await kit.sync(folder)).report.updated == 2


async def test_a_deleted_file_disappears_from_the_index(folder: Path) -> None:
    kit = Kit()
    await kit.sync(folder)
    (folder / "a.md").unlink()
    done = await kit.sync(folder)
    assert done.report.deleted == ["a.md"]
    assert list(await kit.stored()) == ["b.md"]
    assert await kit.keyword.search(INDEX, "apples", 5) == []
    assert list(await kit.manifest.entries(INDEX)) == ["b.md"]
    (folder / "b.md").unlink()  # an emptied folder empties its documents
    assert (await kit.sync(folder)).report.deleted == ["b.md"]
    assert await kit.stored() == {}


async def test_syncing_one_folder_does_not_remove_another_ones_documents(tmp_path: Path) -> None:
    kit = Kit()
    one = write(tmp_path / "one" / "x.md", "# X\n\nOne.").parent
    two = write(tmp_path / "two" / "y.md", "# Y\n\nTwo.").parent
    await kit.sync(one)
    done = await kit.sync(two)
    assert done.report.deleted == [] and sorted(await kit.stored()) == ["x.md", "y.md"]


async def test_a_file_that_fails_to_load_keeps_its_old_version(folder: Path) -> None:
    kit = Kit()
    await kit.sync(folder)
    (folder / "a.md").write_bytes(b"\xff\xfe\xff not utf-8")
    done = await kit.sync(folder)
    assert len(done.failures) == 1 and done.report.deleted == []
    assert "Apples" in (await kit.stored())["a.md"]


async def test_documents_the_store_lost_are_ingested_again(folder: Path) -> None:
    kit = Kit()
    await kit.sync(folder)
    await kit.store.delete_doc(INDEX, "a.md")  # as after a crash or a removed index file
    done = await kit.sync(folder)
    assert done.report.updated == 1 and sorted(await kit.stored()) == ["a.md", "b.md"]


async def test_a_crash_while_writing_is_repaired_even_if_the_file_went_back(folder: Path) -> None:
    kit = Kit()
    await kit.sync(folder)
    original = (folder / "a.md").read_text(encoding="utf-8")
    write(folder / "a.md", "# A\n\nApples are green.")

    class Crash(RuntimeError):
        pass

    async def fail() -> None:
        raise Crash

    save, kit.store.save = kit.store.save, fail  # type: ignore[method-assign]
    with pytest.raises(Crash):
        await kit.sync(folder)
    kit.store.save = save  # type: ignore[method-assign]
    write(folder / "a.md", original)
    assert (await kit.sync(folder)).report.updated == 1  # not taken for unchanged
    assert "red" in (await kit.stored())["a.md"]


async def test_documents_stored_before_the_manifest_are_counted_not_removed(folder: Path) -> None:
    kit = Kit()
    old = IngestPipeline(
        StructureAwareChunker(tokenizer=WordTokenizer(), min_tokens=0), kit.embedder, kit.store
    )
    await old.ingest(INDEX, MarkdownLoader().load(str(folder / "a.md")))
    done = await kit.sync(folder)
    assert done.untracked == 1 and len(await kit.stored()) == 3


# --- one copy of a file, however it was named -----------------------------------------------------


async def test_a_file_named_first_and_then_its_folder_is_stored_once(tmp_path: Path) -> None:
    kit = Kit()
    handbook = write(tmp_path / "team" / "folder" / "handbook.md", "# H\n\nRead me.")
    await kit.sync(handbook)
    assert list(await kit.stored()) == ["handbook.md"]
    done = await kit.sync(tmp_path / "team")
    assert list(await kit.stored()) == ["folder/handbook.md"]  # the folder's ID replaces it
    assert done.report.deleted == ["handbook.md"]


async def test_naming_a_file_again_after_its_folder_keeps_the_folders_id(tmp_path: Path) -> None:
    kit = Kit()
    handbook = write(tmp_path / "team" / "folder" / "handbook.md", "# H\n\nRead me.")
    await kit.sync(tmp_path / "team")
    done = await kit.sync(handbook)
    assert done.report.unchanged == 1 and list(await kit.stored()) == ["folder/handbook.md"]
    done = await kit.sync(tmp_path / "team" / "folder")  # a nearer folder does not rename it
    assert done.report.unchanged == 1 and list(await kit.stored()) == ["folder/handbook.md"]


async def test_two_files_may_not_take_the_same_id_across_runs(tmp_path: Path) -> None:
    kit = Kit()
    one = write(tmp_path / "one" / "readme.md", "# 1\n\nFirst.").parent
    two = write(tmp_path / "two" / "readme.md", "# 2\n\nSecond.").parent
    await kit.sync(one)
    with pytest.raises(ValueError, match=r"same document ID 'readme\.md'"):
        await kit.sync(two)
    assert "First." in (await kit.stored())["readme.md"]  # nothing was replaced
    (one / "readme.md").unlink()
    await kit.sync(two)  # the first is gone, so its ID is free
    assert "Second." in (await kit.stored())["readme.md"]


# --- the command ----------------------------------------------------------------------------------


def test_the_ingest_command_reports_what_changed_and_keeps_one_copy(tmp_path: Path) -> None:
    handbook = write(tmp_path / "docs" / "sub" / "handbook.md", "# H\n\nRead me.")
    config = tmp_path / "cfg.yaml"
    config.write_text(
        "chunker: { tokenizer: words }\n"
        "embedder: { type: fake, model: fake, dim: 16, cache_path: null }\n"
        f"vector_store: {{ type: faiss, path: '{(tmp_path / 'index').as_posix()}' }}\n",
        encoding="utf-8",
    )
    run = lambda *args: CliRunner().invoke(app, ["ingest", *args, "--config", str(config)])  # noqa: E731
    first = run(str(handbook))
    assert first.exit_code == 0 and "1 new or changed, 0 unchanged, 0 removed" in first.output
    second = run(str(tmp_path / "docs"))
    assert "1 new or changed, 0 unchanged, 1 removed" in second.output
    third = run(str(tmp_path / "docs"))
    assert "0 new or changed, 1 unchanged, 0 removed" in third.output


# --- paths that no longer exist -------------------------------------------------------------------


async def prune(kit: Kit, *paths: Path) -> SyncResult:
    return await kit.pipeline().sync(INDEX, list(paths), LOADERS, prune_missing=True)


async def test_a_deleted_folders_documents_are_removed_only_on_request(tmp_path: Path) -> None:
    kit = Kit()
    gone = write(tmp_path / "old" / "x.md", "# X\n\nOld.").parent
    write(tmp_path / "old" / "deep" / "z.md", "# Z\n\nDeep.")
    kept = write(tmp_path / "older" / "y.md", "# Y\n\nStays.").parent  # a similar name
    await kit.sync(gone, kept)
    shutil.rmtree(gone)
    with pytest.raises(ValueError, match="path not found"):
        await kit.sync(gone)
    assert len(await kit.stored()) == 3
    done = await prune(kit, gone)
    assert done.report.deleted == ["deep/z.md", "x.md"]
    assert list(await kit.stored()) == ["y.md"]
    assert list(await kit.manifest.entries(INDEX)) == ["y.md"]


async def test_a_deleted_file_named_directly_is_removed(tmp_path: Path) -> None:
    kit = Kit()
    one = write(tmp_path / "a.md", "# A\n\nOne.")
    await kit.sync(one)
    one.unlink()
    assert (await prune(kit, one)).report.deleted == ["a.md"]
    assert await kit.stored() == {}


async def test_existing_paths_are_ingested_in_the_same_run(tmp_path: Path) -> None:
    kit = Kit()
    old = write(tmp_path / "old" / "a.md", "# A\n\nMoved.").parent
    await kit.sync(old)
    old.rename(tmp_path / "new")
    done = await prune(kit, old, tmp_path / "new")
    assert list(await kit.stored()) == ["a.md"] and done.report.deleted == []
    assert (await kit.manifest.entries(INDEX))["a.md"].source.endswith("new/a.md")


async def test_a_missing_path_nothing_came_from_is_an_error_and_changes_nothing(
    folder: Path, tmp_path: Path
) -> None:
    kit = Kit()
    with pytest.raises(ValueError, match="nothing was ingested from"):
        await prune(kit, folder, tmp_path / "typo")
    assert await kit.stored() == {}


def test_the_command_reports_what_pruning_removed(tmp_path: Path) -> None:
    docs = write(tmp_path / "docs" / "a.md", "# A\n\nOne.").parent
    config = tmp_path / "cfg.yaml"
    config.write_text(
        "chunker: { tokenizer: words }\n"
        "embedder: { type: fake, model: fake, dim: 16, cache_path: null }\n"
        f"vector_store: {{ type: faiss, path: '{(tmp_path / 'index').as_posix()}' }}\n",
        encoding="utf-8",
    )
    run = lambda *args: CliRunner().invoke(app, ["ingest", *args, "--config", str(config)])  # noqa: E731
    assert run(str(docs)).exit_code == 0
    shutil.rmtree(docs)
    refused = run(str(docs))
    assert refused.exit_code == 1 and "path not found" in refused.output
    done = run("--prune-missing", str(docs))
    assert done.exit_code == 0, done.output
    assert "removed: a.md" in done.output and "1 removed" in done.output
