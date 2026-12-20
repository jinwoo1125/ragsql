import asyncio
from contextlib import closing

import pytest

from ragsql import AsyncEngine, Engine
from ragsql.adapters._search import SearchQuery


@pytest.fixture
def engine(tmp_path):
    (tmp_path / "products.csv").write_text(
        "id,body,dept,units\nA,Sam's apricot jam,food,2\nB,Sam's tea set,household,4\n"
    )
    with closing(Engine(base_dir=tmp_path)) as engine:
        engine.ingest_table("products.csv", "kb", text_col="body", id_col="id")
        yield engine


def test_langchain_retriever_contract(engine):
    pytest.importorskip("langchain_core")
    from langchain_core.documents import Document
    from langchain_core.retrievers import BaseRetriever

    from ragsql.adapters.langchain import RAGSQLRetriever

    retriever = RAGSQLRetriever(engine, "kb", mode="keyword", k=1, filters={"dept": "food"})
    assert isinstance(retriever, BaseRetriever)
    (doc,) = retriever.invoke("Sam's apricot")
    assert isinstance(doc, Document)
    assert doc.page_content == "Sam's apricot jam"
    assert doc.metadata["doc_id"] == "products.csv::A"
    assert doc.metadata["units"] == 2 and doc.metadata["score"] > 0.0
    assert doc.id == doc.metadata["chunk_id"]
    assert asyncio.run(retriever.ainvoke("Sam's apricot")) == [doc]


def test_llamaindex_retriever_contract(engine):
    pytest.importorskip("llama_index.core")
    from llama_index.core.retrievers import BaseRetriever
    from llama_index.core.schema import NodeWithScore, QueryBundle

    from ragsql.adapters.llamaindex import RAGSQLRetriever

    retriever = RAGSQLRetriever(
        AsyncEngine(engine), "kb", mode="hybrid", k=2, filters={"units": 4.0}, rerank_top=1
    )
    assert isinstance(retriever, BaseRetriever)
    (node,) = retriever.retrieve(QueryBundle("Sam's tea"))
    assert isinstance(node, NodeWithScore)
    assert node.node.text == "Sam's tea set"
    assert node.node.metadata["source"] == "products.csv"
    assert node.node.node_id == node.node.metadata["chunk_id"]
    assert node.score == node.node.metadata["score"]
    assert asyncio.run(retriever.aretrieve("Sam's tea")) == [node]


def test_retrieval_query_validates_option_boundaries(engine):
    common = dict(
        mode="similar", k=2, filters=None, rerank_top=None, rerank_model=None, window=None
    )
    with pytest.raises(ValueError, match="identifier"):
        SearchQuery("bad-name", **common)
    with pytest.raises(ValueError, match="no greater"):
        SearchQuery("kb", **{**common, "rerank_top": 3})
    query = SearchQuery("kb", **{**common, "filters": {"future": None, "units": 4.0}})
    assert [r["doc_id"] for r in engine.execute(query("Sam's tea")).rows] == ["products.csv::B"]
