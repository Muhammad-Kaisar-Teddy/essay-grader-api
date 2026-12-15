"""
Lemmatizer Bahasa Indonesia hemat memori berbasis SQLite untuk data `nlp-id`.

Menggantikan pemuatan penuh `lemma_dict.json` (~19.9 MB di disk, ~96 MB sebagai `dict` Python di RAM)
menjadi indeks B-Tree SQLite read-only (`WITHOUT ROWID`) dengan cache halaman terbatas (~1 MB RAM)
tanpa mengubah hasil lemmatisasi `nlp-id` sedikit pun (100% identik).
"""

import importlib.util
import json.decoder
import os
from pathlib import Path
import sqlite3
import tempfile
import threading
from functools import lru_cache
from typing import Iterator, Optional, Tuple


def _locate_nlp_id_dir() -> str:
    """Temukan direktori instalasi paket `nlp_id` tanpa mengeksekusi `nlp_id/__init__.py`."""
    spec = importlib.util.find_spec("nlp_id")
    if spec is None or not spec.submodule_search_locations:
        raise ImportError("Paket 'nlp-id' tidak ditemukan di environment Python.")
    return list(spec.submodule_search_locations)[0]


def _load_base_lemmatizer_class():
    """Muat kelas `Lemmatizer` asli dari `nlp_id/lemmatizer.py` tanpa memuat `nlp_id.postag`."""
    nlp_id_dir = _locate_nlp_id_dir()
    lemmatizer_file = os.path.join(nlp_id_dir, "lemmatizer.py")
    spec = importlib.util.spec_from_file_location("_nlp_id_lemmatizer_mod", lemmatizer_file)
    if spec is None or spec.loader is None:
        raise ImportError(f"Gagal memuat modul lemmatizer dari {lemmatizer_file}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Lemmatizer, nlp_id_dir


def _iter_flat_json_str_pairs(json_path: str, chunk_size: int = 262_144) -> Iterator[Tuple[str, str]]:
    """
    Membaca objek JSON flat `{"kata": "lemma", ...}` secara streaming per potongan (chunk)
    menggunakan `json.decoder.scanstring` bawaan CPython agar pembuatan database SQLite
    tidak pernah memicu lonjakan RAM ~100 MB.
    """
    scanstring = json.decoder.scanstring
    ws = " \t\r\n"

    with open(json_path, "r", encoding="utf-8") as f:
        buf = f.read(chunk_size)
        eof = len(buf) < chunk_size
        pos = 0

        def _ensure_buffer(min_remaining: int = 8192) -> None:
            nonlocal buf, pos, eof
            if not eof and (len(buf) - pos) < min_remaining:
                chunk = f.read(chunk_size)
                if len(chunk) < chunk_size:
                    eof = True
                buf = buf[pos:] + chunk
                pos = 0

        # Cari pembuka '{'
        while True:
            _ensure_buffer(64)
            while pos < len(buf) and buf[pos] in ws:
                pos += 1
            if pos >= len(buf):
                return
            if buf[pos] == "{":
                pos += 1
                break
            raise ValueError("Format lemma_dict.json tidak diawali '{'.")

        while True:
            _ensure_buffer()
            while pos < len(buf) and buf[pos] in ws:
                pos += 1
            if pos >= len(buf):
                break

            ch = buf[pos]
            if ch == "}":
                break
            if ch == ",":
                pos += 1
                continue
            if ch != '"':
                raise ValueError(f"Karakter tak terduga '{ch}' pada posisi {pos}")

            # Baca key
            key, pos = scanstring(buf, pos + 1)

            _ensure_buffer(256)
            while pos < len(buf) and buf[pos] in ws:
                pos += 1
            if pos >= len(buf) or buf[pos] != ":":
                raise ValueError("Diharapkan ':' setelah key JSON.")
            pos += 1

            _ensure_buffer()
            while pos < len(buf) and buf[pos] in ws:
                pos += 1
            if pos >= len(buf) or buf[pos] != '"':
                raise ValueError("Diharapkan string value setelah ':'.")

            # Baca value
            val, pos = scanstring(buf, pos + 1)
            yield key, val


def _resolve_default_db_path() -> str:
    """Menentukan lokasi file cache SQLite untuk `lemma_dict`."""
    env_path = os.environ.get("LEMMA_DB_PATH", "").strip()
    if env_path:
        return env_path

    project_root = Path(__file__).resolve().parent.parent
    local_cache_db = project_root / ".cache" / "lemma_dict.sqlite"
    if local_cache_db.is_file():
        return str(local_cache_db)

    try:
        local_cache_db.parent.mkdir(parents=True, exist_ok=True)
        # Uji izin tulis direktori .cache
        probe = local_cache_db.parent / f".write_test_{os.getpid()}"
        with open(probe, "w", encoding="utf-8") as f:
            f.write("ok")
        probe.unlink(missing_ok=True)
        return str(local_cache_db)
    except OSError:
        return os.path.join(tempfile.gettempdir(), "essay_grader_lemma_dict.sqlite")


def ensure_lemma_sqlite_db(json_path: Optional[str] = None, db_path: Optional[str] = None) -> str:
    """
    Memastikan database SQLite `lemma_dict` sudah tersedia dan sinkron dengan `lemma_dict.json`.
    Dapat dipanggil saat proses Docker build (`RUN python -m nlp_pipeline.sqlite_lemmatizer`)
    maupun otomatis saat runtime pertama kali.
    """
    if json_path is None:
        nlp_id_dir = _locate_nlp_id_dir()
        json_path = os.path.join(nlp_id_dir, "data", "lemma_dict.json")
    if db_path is None:
        db_path = _resolve_default_db_path()

    source_size = str(os.path.getsize(json_path))

    if os.path.isfile(db_path):
        try:
            uri = f"file:{Path(db_path).resolve().as_posix()}?mode=ro"
            conn = sqlite3.connect(uri, uri=True)
            try:
                row = conn.execute(
                    "SELECT value FROM meta WHERE key = 'source_size'"
                ).fetchone()
                if row and row[0] == source_size:
                    return db_path
            finally:
                conn.close()
        except sqlite3.Error:
            pass

    os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
    tmp_path = f"{db_path}.tmp.{os.getpid()}"
    if os.path.exists(tmp_path):
        try:
            os.remove(tmp_path)
        except OSError:
            pass

    conn = sqlite3.connect(tmp_path)
    try:
        conn.execute("PRAGMA page_size = 4096;")
        conn.execute("PRAGMA synchronous = OFF;")
        conn.execute("PRAGMA journal_mode = MEMORY;")
        conn.execute(
            "CREATE TABLE lemma_map (word TEXT PRIMARY KEY, lemma TEXT) WITHOUT ROWID;"
        )
        conn.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT) WITHOUT ROWID;")

        batch = []
        with conn:
            for pair in _iter_flat_json_str_pairs(json_path):
                batch.append(pair)
                if len(batch) >= 10_000:
                    conn.executemany(
                        "INSERT OR REPLACE INTO lemma_map (word, lemma) VALUES (?, ?)",
                        batch,
                    )
                    batch.clear()
            if batch:
                conn.executemany(
                    "INSERT OR REPLACE INTO lemma_map (word, lemma) VALUES (?, ?)",
                    batch,
                )
                batch.clear()
            conn.execute(
                "INSERT INTO meta (key, value) VALUES ('source_size', ?)",
                (source_size,),
            )
    finally:
        conn.close()

    try:
        os.replace(tmp_path, db_path)
    except OSError:
        if os.path.isfile(db_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        else:
            raise

    return db_path


class SqliteLemmaDict:
    """
    Mapping read-only pengganti `dict` untuk `Lemmatizer.lemma_dict` yang menyimpan data di SQLite
    dengan batas cache memori ~1 MB dan LRU cache kata populer di Python.
    """

    def __init__(self, json_path: str, db_path: Optional[str] = None) -> None:
        self._db_path = ensure_lemma_sqlite_db(json_path=json_path, db_path=db_path)
        uri = f"file:{Path(self._db_path).resolve().as_posix()}?mode=ro"
        self._conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
        self._conn.execute("PRAGMA cache_size = -1024;")  # Maks ~1 MB page cache SQLite
        self._conn.execute("PRAGMA mmap_size = 0;")       # Hindari pemakaian RSS dari mmap
        self._conn.execute("PRAGMA temp_store = MEMORY;")
        self._lock = threading.Lock()
        self._cached_lookup = lru_cache(maxsize=4096)(self._query_word)

    def _query_word(self, word: str) -> Optional[str]:
        with self._lock:
            row = self._conn.execute(
                "SELECT lemma FROM lemma_map WHERE word = ?",
                (word,),
            ).fetchone()
        return row[0] if row is not None else None

    def __contains__(self, word: object) -> bool:
        if not isinstance(word, str):
            return False
        return self._cached_lookup(word) is not None

    def __getitem__(self, word: str) -> str:
        val = self._cached_lookup(word)
        if val is None:
            raise KeyError(word)
        return val

    def get(self, word: str, default=None):
        val = self._cached_lookup(word)
        return default if val is None else val


_BaseIdLemmatizer, _NLP_ID_DIR = _load_base_lemmatizer_class()


class LowRamIdLemmatizer(_BaseIdLemmatizer):
    """
    Subclass `nlp_id.lemmatizer.Lemmatizer` dengan logika morfologi 100% identik,
    tetapi memakai `SqliteLemmaDict` sehingga menghemat ~95 MB RAM.
    """

    def __init__(self, db_path: Optional[str] = None) -> None:
        root_word_file = os.path.join(_NLP_ID_DIR, "data", "root-word.txt")
        dictionary_file = os.path.join(_NLP_ID_DIR, "data", "lemma_dict.json")
        with open(root_word_file, "r", encoding="utf-8") as f:
            self.root_word = set(f.read().splitlines())
        self.lemma_dict = SqliteLemmaDict(json_path=dictionary_file, db_path=db_path)


if __name__ == "__main__":
    built_path = ensure_lemma_sqlite_db()
    print(f"SQLite lemma_dict siap di: {built_path} ({os.path.getsize(built_path) / (1024 * 1024):.2f} MB)")
