"""
RAG Engine - Retrieval Augmented Generation
ChromaDB + Sentence Transformers + Hybrid Search + Reranking + Auto-Ingest
"""
import hashlib
import math
import re
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import chromadb
from chromadb.config import Settings

PROJECT_ROOT = Path(__file__).parent.parent
RAG_DIR = Path(__file__).parent / "data" / "rag"
RAG_DIR.mkdir(parents=True, exist_ok=True)

EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
CHUNK_SIZE = 512
CHUNK_OVERLAP = 64
COLLECTION_NAME = "newbrain_knowledge"

AUTO_INGEST_EXTENSIONS = {".py", ".md", ".txt", ".json", ".yaml", ".yml", ".toml", ".cfg", ".pdf"}
AUTO_INGEST_SKIP = {"venv", "node_modules", "__pycache__", ".git", "checkpoints", "data"}

RECURSIVE_SEPARATORS = ["\n\n", "\n", ". ", "! ", "? ", "; ", ", ", " "]
RERANK_MODEL = "cross-encoder/ms-marco-multilingual-MiniLM-L-12-v2"


# ── BM25 Keyword Search ──

class BM25Index:
    """Lightweight BM25 index for keyword-based search alongside semantic search."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.docs: list[dict] = []
        self.doc_freqs: list[Counter] = []
        self.avg_dl = 0.0
        self.idf_cache: dict[str, float] = {}

    def _tokenize(self, text: str) -> list[str]:
        return re.findall(r'\w+', text.lower())

    def add_documents(self, docs: list[dict]):
        for doc in docs:
            tokens = self._tokenize(doc["text"])
            self.doc_freqs.append(Counter(tokens))
            self.docs.append(doc)
        total_len = sum(sum(df.values()) for df in self.doc_freqs)
        self.avg_dl = total_len / max(len(self.docs), 1)
        self.idf_cache.clear()

    def _idf(self, term: str) -> float:
        if term in self.idf_cache:
            return self.idf_cache[term]
        n = len(self.docs)
        df = sum(1 for freq in self.doc_freqs if term in freq)
        score = math.log((n - df + 0.5) / (df + 0.5) + 1.0)
        self.idf_cache[term] = score
        return score

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        if not self.docs:
            return []
        query_tokens = self._tokenize(query)
        scores = []
        for i, freq in enumerate(self.doc_freqs):
            doc_len = sum(freq.values())
            score = 0.0
            for term in query_tokens:
                tf = freq.get(term, 0)
                idf = self._idf(term)
                numerator = tf * (self.k1 + 1)
                denominator = tf + self.k1 * (1 - self.b + self.b * doc_len / self.avg_dl)
                score += idf * numerator / denominator
            if score > 0:
                scores.append((i, score))

        scores.sort(key=lambda x: x[1], reverse=True)
        results = []
        for idx, bm25_score in scores[:top_k]:
            doc = self.docs[idx].copy()
            doc["bm25_score"] = round(bm25_score, 4)
            results.append(doc)
        return results

    def clear(self):
        self.docs.clear()
        self.doc_freqs.clear()
        self.avg_dl = 0.0
        self.idf_cache.clear()


class RAGEngine:
    def __init__(self):
        self._embedder = None
        self._reranker = None
        self.client = chromadb.PersistentClient(
            path=str(RAG_DIR / "chromadb"),
            settings=Settings(anonymized_telemetry=False),
        )
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        self.bm25 = BM25Index()
        self._stats_cache = None
        self._rebuild_bm25()

    def _rebuild_bm25(self):
        """BM25 index'ini ChromaDB'deki mevcut belgelerden yeniden olustur."""
        self.bm25.clear()
        count = self.collection.count()
        if count > 0:
            data = self.collection.get(include=["documents", "metadatas"])
            docs = []
            for i, doc_text in enumerate(data["documents"]):
                meta = data["metadatas"][i] if i < len(data["metadatas"]) else {}
                docs.append({"text": doc_text, "source": meta.get("source", ""), "doc_id": data["ids"][i]})
            self.bm25.add_documents(docs)

    @property
    def embedder(self):
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer
            self._embedder = SentenceTransformer(EMBEDDING_MODEL)
        return self._embedder

    @property
    def reranker(self):
        if self._reranker is None:
            from sentence_transformers import CrossEncoder
            self._reranker = CrossEncoder(RERANK_MODEL)
        return self._reranker

    def _split_recursive(self, text: str, separators: list[str] | None = None) -> list[str]:
        """RecursiveCharacterTextSplitter benzeri bolme."""
        seps = separators or list(RECURSIVE_SEPARATORS)
        text = text.strip()
        if len(text) <= CHUNK_SIZE:
            return [text] if len(text) > 20 else []

        for i, sep in enumerate(seps):
            if sep in text:
                parts = [p.strip() for p in text.split(sep) if p.strip()]
                if len(parts) > 1:
                    sub_seps = seps[i + 1 :] if i + 1 < len(seps) else []
                    out: list[str] = []
                    for p in parts:
                        out.extend(self._split_recursive(p, sub_seps))
                    return out
        step = max(CHUNK_SIZE - CHUNK_OVERLAP, 64)
        return [text[i : i + CHUNK_SIZE] for i in range(0, len(text), step)]

    def _merge_chunks(self, splits: list[str]) -> list[str]:
        """Kucuk parcalari birlestir, buyukleri overlap ile bol."""
        merged: list[str] = []
        cur = ""
        for s in splits:
            s = s.strip()
            if not s:
                continue
            if not cur:
                cur = s
                continue
            if len(cur) + 2 + len(s) <= CHUNK_SIZE:
                cur = f"{cur}\n\n{s}"
            else:
                if len(cur) > 20:
                    merged.append(cur)
                overlap = cur[-CHUNK_OVERLAP:] if len(cur) > CHUNK_OVERLAP else ""
                cur = (overlap + " " + s).strip() if overlap else s
        if cur and len(cur) > 20:
            merged.append(cur)
        return merged

    def _chunk_text(self, text: str, source: str = "") -> list[dict]:
        text = re.sub(r"\n{3,}", "\n\n", text.strip())
        raw_splits = self._split_recursive(text)
        chunks = self._merge_chunks(raw_splits)
        if not chunks:
            return []

        return [
            {
                "text": c,
                "source": source,
                "chunk_idx": i,
                "doc_id": hashlib.md5(f"{source}:{i}:{c[:100]}".encode()).hexdigest()[:16],
            }
            for i, c in enumerate(chunks)
            if len(c) > 20
        ]

    def _fetch_html(self, url: str, timeout: int = 25) -> tuple[str | None, str | None]:
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "newBrain-RAG/1.0 (+https://github.com/newbrain)"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
            return raw.decode("utf-8", errors="ignore"), None
        except (urllib.error.URLError, OSError, ValueError) as e:
            return None, str(e)

    def _html_to_text_bs4(self, html: str) -> str:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(html, "lxml")
        for tag in soup(["script", "style", "noscript", "nav", "footer", "header"]):
            tag.decompose()
        return soup.get_text(separator="\n", strip=True)

    def ingest_url(self, url: str, timeout: int = 25, depth: int = 1) -> dict:
        """URL icerigini cekip RAG'e ekler; trafilatura + BeautifulSoup fallback; depth>1 ile link takibi."""
        html, err = self._fetch_html(url, timeout=timeout)
        if html is None:
            return {"status": "error", "message": err or "fetch failed"}

        text = None
        try:
            import trafilatura

            extracted = trafilatura.extract(html, url=url)
            if extracted and len(extracted.strip()) >= 40:
                text = extracted
        except Exception:
            pass

        if text is None:
            try:
                text = self._html_to_text_bs4(html)
            except Exception as e:
                return {"status": "error", "message": f"parse: {e}"}

        total = {"chunks": 0, "pages": 0}
        if len(text.strip()) >= 40:
            r = self.ingest_text(text, source=url[:200])
            total["chunks"] += r.get("chunks", 0)
            total["pages"] += 1
            if r.get("status") == "ok":
                pass

        if depth >= 2 and total["pages"] < 5:
            try:
                from bs4 import BeautifulSoup

                base = urllib.parse.urlparse(url)
                soup = BeautifulSoup(html, "lxml")
                seen = {url}
                for a in soup.find_all("a", href=True):
                    if total["pages"] >= 6:
                        break
                    href = urllib.parse.urljoin(url, a["href"])
                    p = urllib.parse.urlparse(href)
                    if p.scheme not in ("http", "https"):
                        continue
                    if p.netloc != base.netloc:
                        continue
                    if href in seen:
                        continue
                    seen.add(href)
                    h2, e2 = self._fetch_html(href, timeout=timeout)
                    if not h2:
                        continue
                    t2 = None
                    try:
                        import trafilatura

                        t2 = trafilatura.extract(h2, url=href)
                    except Exception:
                        pass
                    if not t2 or len(t2.strip()) < 40:
                        try:
                            t2 = self._html_to_text_bs4(h2)
                        except Exception:
                            continue
                    if len(t2.strip()) >= 40:
                        r2 = self.ingest_text(t2, source=href[:200])
                        total["chunks"] += r2.get("chunks", 0)
                        total["pages"] += 1
            except Exception:
                pass

        if total["chunks"] == 0 and len(text.strip()) < 40:
            return {"status": "empty", "message": "Yetersiz metin"}
        if total["chunks"] == 0:
            return {"status": "empty", "message": "Yetersiz metin"}
        return {
            "status": "ok",
            "chunks": total["chunks"],
            "pages_ingested": total["pages"],
            "total_chunks": self.collection.count(),
        }

    def ingest_pdf(self, filepath: str) -> dict:
        """PDF metnini cikarip RAG'e ekler."""
        path = Path(filepath)
        if not path.exists():
            return {"status": "error", "message": f"File not found: {filepath}"}
        try:
            from pypdf import PdfReader
            reader = PdfReader(str(path))
            parts: list[str] = []
            for page in reader.pages:
                t = page.extract_text() or ""
                if t.strip():
                    parts.append(t)
            text = "\n\n".join(parts)
        except Exception as e:
            return {"status": "error", "message": str(e)}
        if len(text.strip()) < 20:
            return {"status": "empty", "message": "PDF metin cikaramadi"}
        return self.ingest_text(text, source=path.name)

    def ingest_text(self, text: str, source: str = "manual") -> dict:
        chunks = self._chunk_text(text, source)
        if not chunks:
            return {"status": "empty", "chunks": 0}

        texts = [c["text"] for c in chunks]
        embeddings = self.embedder.encode(texts, show_progress_bar=False).tolist()
        ids = [c["doc_id"] for c in chunks]
        now = datetime.now(timezone.utc).isoformat()
        metadatas = [
            {"source": c["source"], "chunk_idx": c["chunk_idx"], "ingested_at": now}
            for c in chunks
        ]

        existing = set(self.collection.get(ids=ids)["ids"])
        new_indices = [i for i, doc_id in enumerate(ids) if doc_id not in existing]
        if not new_indices:
            return {"status": "duplicate", "chunks": 0}

        new_docs = []
        for i in new_indices:
            new_docs.append({"text": texts[i], "source": source, "doc_id": ids[i]})

        self.collection.add(
            ids=[ids[i] for i in new_indices],
            embeddings=[embeddings[i] for i in new_indices],
            documents=[texts[i] for i in new_indices],
            metadatas=[metadatas[i] for i in new_indices],
        )
        self.bm25.add_documents(new_docs)
        self._stats_cache = None
        return {"status": "ok", "chunks": len(new_indices), "total_chunks": self.collection.count()}

    def ingest_file(self, filepath: str) -> dict:
        path = Path(filepath)
        if not path.exists():
            return {"status": "error", "message": f"File not found: {filepath}"}

        if path.suffix.lower() == ".pdf":
            return self.ingest_pdf(str(path))

        text = path.read_text(encoding="utf-8", errors="ignore")
        return self.ingest_text(text, source=path.name)

    def auto_ingest_project(self, root: Path | None = None, max_files: int = 100) -> dict:
        """Proje dosyalarini otomatik olarak RAG'e yukle."""
        root = root or PROJECT_ROOT
        ingested = 0
        skipped = 0
        errors = 0

        for path in sorted(root.rglob("*")):
            if ingested >= max_files:
                break
            if any(skip in path.parts for skip in AUTO_INGEST_SKIP):
                continue
            if not path.is_file() or path.suffix not in AUTO_INGEST_EXTENSIONS:
                continue
            if path.stat().st_size > 100_000:
                skipped += 1
                continue

            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
                if len(text.strip()) < 50:
                    skipped += 1
                    continue
                rel = path.relative_to(root)
                result = self.ingest_text(text, source=str(rel))
                if result.get("status") == "ok":
                    ingested += result.get("chunks", 0)
                else:
                    skipped += 1
            except Exception:
                errors += 1

        return {"ingested_chunks": ingested, "skipped": skipped, "errors": errors}

    def query(self, question: str, n_results: int = 5) -> list[dict]:
        if self.collection.count() == 0:
            return []

        embedding = self.embedder.encode([question], show_progress_bar=False).tolist()
        results = self.collection.query(
            query_embeddings=embedding,
            n_results=min(n_results, self.collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        output = []
        for i in range(len(results["ids"][0])):
            output.append({
                "text": results["documents"][0][i],
                "source": results["metadatas"][0][i].get("source", ""),
                "distance": round(results["distances"][0][i], 4),
                "relevance": round(1 - results["distances"][0][i], 4),
                "method": "semantic",
            })
        return output

    def hybrid_query(self, question: str, n_results: int = 5,
                     semantic_weight: float = 0.7, use_rerank: bool = True) -> list[dict]:
        """Semantic + BM25 hybrid search; istege bagli cross-encoder rerank."""
        semantic_results = self.query(question, n_results=max(n_results * 4, 20))
        bm25_results = self.bm25.search(question, top_k=max(n_results * 4, 20))

        scored: dict[str, dict] = {}

        def _merge_key(text, source=""):
            return hashlib.md5(f"{source}:{text[:200]}".encode()).hexdigest()

        for rank, r in enumerate(semantic_results):
            key = _merge_key(r["text"], r.get("source", ""))
            rrf_score = 1.0 / (60 + rank)
            scored[key] = {
                "text": r["text"],
                "source": r["source"],
                "semantic_score": r["relevance"],
                "bm25_score": 0.0,
                "combined": rrf_score * semantic_weight,
                "method": "semantic",
            }

        for rank, r in enumerate(bm25_results):
            key = _merge_key(r["text"], r.get("source", ""))
            rrf_score = 1.0 / (60 + rank)
            if key in scored:
                scored[key]["bm25_score"] = r.get("bm25_score", 0)
                scored[key]["combined"] += rrf_score * (1 - semantic_weight)
                scored[key]["method"] = "hybrid"
            else:
                scored[key] = {
                    "text": r["text"],
                    "source": r.get("source", ""),
                    "semantic_score": 0.0,
                    "bm25_score": r.get("bm25_score", 0),
                    "combined": rrf_score * (1 - semantic_weight),
                    "method": "keyword",
                }

        ranked = sorted(scored.values(), key=lambda x: x["combined"], reverse=True)

        for item in ranked:
            item["relevance"] = round(item["combined"] * 60, 4)
            item["combined"] = round(item["combined"], 6)

        top = ranked[: max(20, n_results * 4)]
        if use_rerank and top:
            try:
                pairs = [[question, x["text"]] for x in top]
                scores = self.reranker.predict(pairs, show_progress_bar=False)
                for i, item in enumerate(top):
                    item["rerank_score"] = float(scores[i])
                top.sort(key=lambda x: x.get("rerank_score", 0), reverse=True)
            except Exception:
                pass

        return top[:n_results]

    def build_context(self, question: str, n_results: int = 3) -> str:
        results = self.hybrid_query(question, n_results)
        if not results:
            return ""
        lines = []
        for r in results:
            if r["relevance"] > 0.3:
                method_tag = f"[{r['method']}]" if r.get("method") != "semantic" else ""
                lines.append(f"[{r['source']}]{method_tag} {r['text']}")
        return "\n---\n".join(lines)

    def list_sources(self) -> list[dict]:
        """Kaynak bazli chunk sayisi ve ilk yukleme zamani."""
        if self.collection.count() == 0:
            return []
        data = self.collection.get(include=["metadatas"])
        agg: dict[str, dict] = defaultdict(
            lambda: {"chunk_count": 0, "ingested_at": None}
        )
        for m in data["metadatas"]:
            src = m.get("source", "unknown")
            agg[src]["chunk_count"] += 1
            ia = m.get("ingested_at")
            if ia:
                cur = agg[src]["ingested_at"]
                if cur is None or ia < cur:
                    agg[src]["ingested_at"] = ia
        out = [
            {
                "source": k,
                "chunk_count": v["chunk_count"],
                "ingested_at": v["ingested_at"],
            }
            for k, v in sorted(agg.items(), key=lambda x: x[0])
        ]
        return out

    def delete_source(self, source: str) -> dict:
        """Belirtilen kaynaga ait tum chunklari sil."""
        if not source or not str(source).strip():
            return {"status": "error", "deleted": 0}
        src = str(source).strip()
        ids: list = []
        try:
            res = self.collection.get(where={"source": src}, include=[])
            ids = res.get("ids") or []
            if ids:
                self.collection.delete(ids=ids)
        except Exception as e:
            return {"status": "error", "message": str(e), "deleted": 0}
        self._rebuild_bm25()
        self._stats_cache = None
        return {"status": "ok", "deleted": len(ids), "source": src}

    def get_stats(self) -> dict:
        if self._stats_cache is None:
            count = self.collection.count()
            sources = set()
            if count > 0:
                meta = self.collection.get(include=["metadatas"])
                for m in meta["metadatas"]:
                    sources.add(m.get("source", "unknown"))
            self._stats_cache = {
                "total_chunks": count,
                "bm25_docs": len(self.bm25.docs),
                "sources": sorted(sources),
                "source_count": len(sources),
                "embedding_model": EMBEDDING_MODEL,
                "collection": COLLECTION_NAME,
            }
        return self._stats_cache

    def clear(self):
        self.client.delete_collection(COLLECTION_NAME)
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        self.bm25.clear()
        self._stats_cache = None
        return {"status": "cleared"}
