"""RAG: BM25, chunk, ingest, hybrid_query (izole Chroma dizini)."""
import rag_engine as re_mod


def test_bm25_search():
    idx = re_mod.BM25Index()
    idx.add_documents([
        {"text": "Python programlama dili hakkinda", "source": "a"},
        {"text": "JavaScript web tarayicisinda calisir", "source": "b"},
    ])
    hits = idx.search("python", top_k=2)
    assert len(hits) >= 1
    assert any("Python" in h["text"] for h in hits)


def test_chunk_text_paragraphs(tmp_path, monkeypatch):
    d = tmp_path / "rag"
    d.mkdir()
    monkeypatch.setattr(re_mod, "RAG_DIR", d)
    monkeypatch.setattr(re_mod, "COLLECTION_NAME", f"test_chunks_{id(tmp_path) & 0xFFFFFF}")

    engine = re_mod.RAGEngine()
    long_para = "x" * 300 + "\n\n" + "y" * 300
    chunks = engine._chunk_text(long_para, source="unit")
    assert isinstance(chunks, list)
    assert all(len(c["text"]) > 20 for c in chunks)


def test_ingest_and_hybrid_query(tmp_path, monkeypatch):
    d = tmp_path / "rag"
    d.mkdir()
    monkeypatch.setattr(re_mod, "RAG_DIR", d)
    monkeypatch.setattr(re_mod, "COLLECTION_NAME", f"test_hybrid_{id(tmp_path) & 0xFFFFFF}")

    engine = re_mod.RAGEngine()
    body = (
        "newBrain projesi Turkce dil modeli egitimi icin kullanilir. "
        "RAG sistemi ChromaDB ve BM25 ile calisir.\n\n"
        "Ikinci paragraf ek bilgi icerir."
    )
    r = engine.ingest_text(body, source="test_doc")
    assert r.get("status") in ("ok", "duplicate")
    if r.get("status") == "ok":
        assert r.get("chunks", 0) >= 1

    q = engine.hybrid_query("Turkce dil modeli", n_results=3, use_rerank=False)
    assert isinstance(q, list)
