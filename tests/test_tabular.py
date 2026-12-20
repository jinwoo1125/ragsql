import json
from contextlib import closing

import duckdb
import pytest

from ragsql import Engine, PlanError
from ragsql.providers import MockEmbeddingProvider


@pytest.fixture
def engine(tmp_path):
    with closing(Engine(base_dir=tmp_path, embedder=MockEmbeddingProvider(dim=24))) as engine:
        yield engine


def test_csv_sql_and_python_upsert(engine, tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("id,body,qty,tag\n007,water bottle,2,office\n008,lunch box,3,kitchen\n")
    result = engine.ingest_table(path, "items", text_col="body", id_col="id")
    assert (result.files_loaded, result.chunks_inserted) == (1, 2)
    assert engine.execute("SELECT doc_id, metadata FROM items WHERE qty > 2").rows == (
        {"doc_id": "data.csv::008", "metadata": {"qty": 3, "tag": "kitchen"}},
    )

    path.write_text("id,body,qty,tag\n007,changed text,7,office\n008,,3,kitchen\n")
    engine.execute(
        "INGEST FROM 'data.csv' INTO items WITH METADATA (tag = 'override') "
        "WITH (text_col = 'body', id_col = 'id', metadata_cols = 'tag')"
    )
    assert engine.execute("SELECT doc_id, content, metadata FROM items").rows == (
        {"doc_id": "data.csv::007", "content": "changed text", "metadata": {"tag": "override"}},
    )


def test_sync_replaces_rows_and_preserves_other_documents(engine, tmp_path):
    table = tmp_path / "sales"
    table.mkdir()
    (table / "a.csv").write_text("body\nfirst\nsecond\n")
    (table / "b.csv").write_text("body\nremove when missing\n")
    (table / "ignored.csv").write_text("body\nremove when ignored\n")
    (tmp_path / "other.csv").write_text("body\nkeep outside pattern\n")
    for path in ("sales/*.csv", "other.csv"):
        engine.ingest_table(path, "kb", text_col="body")
    engine.execute("INGEST FROM 'sales/a.csv' INTO kb")
    if engine.backend._load_vss():
        engine.execute("CREATE VECTOR INDEX ON kb")

    (table / "a.csv").write_text("body\nupdated\n")
    (table / "b.csv").unlink()
    (tmp_path / ".gitignore").write_text("sales/ignored.csv\n")
    query = "INGEST FROM 'sales/*.csv' INTO kb WITH (text_col = 'body') SYNC"
    explain = engine.execute(f"EXPLAIN {query}")
    assert [step.name for step in explain.steps][:2] == ["LoadRowsAndChunk", "Prune"]
    result = engine.execute(query)
    assert (result.files_loaded, result.files_ignored, result.documents_pruned) == (1, 1, 3)
    rows = engine.execute("SELECT doc_id, content FROM kb").rows
    assert len(rows) == 3
    assert {r["doc_id"] for r in rows if "#row=" in r["doc_id"]} == {
        "sales/a.csv#row=0",
        "other.csv#row=0",
    }
    matches = engine.execute("SELECT content FROM kb WHERE content KEYWORD MATCH 'updated' LIMIT 1")
    assert matches.rows == ({"content": "updated"},)

    # The loaded file still exists, but a header-only snapshot removes its indexed rows.
    (table / "a.csv").write_text("body\n")
    assert engine.execute(query).documents_pruned == 1
    assert len(engine.execute("SELECT * FROM kb").rows) == 2


def test_long_table_cells_use_existing_chunker(engine, tmp_path):
    body = "# Product\n\nDetails about an extended multiline procedure.\n\n## Part\n\nSteps."
    path = tmp_path / "procedures.parquet"
    with duckdb.connect() as con:
        con.execute("CREATE TABLE procedures (id VARCHAR, body VARCHAR)")
        con.execute("INSERT INTO procedures VALUES ('long', ?), ('short', '# Short')", [body])
        con.table("procedures").write_parquet(str(path))
    result = engine.execute(
        "INGEST FROM 'procedures.parquet' INTO docs "
        "CHUNK BY (size = 24, overlap = 3, strategy = 'markdown', prefix = 'path') "
        "WITH (text_col = 'body', id_col = 'id')"
    )
    assert result.chunks_inserted > 3
    short = engine.execute(
        "SELECT content FROM docs WHERE doc_id = 'procedures.parquet::short'"
    ).rows
    assert short == ({"content": "[Short]\n# Short"},)
    long = engine.execute("SELECT content, section FROM docs WHERE section = 'Product > Part'").rows
    assert long == (
        {"content": "[Product > Part]\n## Part\n\nSteps.", "section": "Product > Part"},
    )


def test_duplicate_tabular_id_fails_without_overwriting_existing(engine, tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("id,text\na,original\n")
    engine.ingest_table(path, "kb", text_col="text", id_col="id")
    path.write_text("id,text\na,first\na,second\n")
    with pytest.raises(ValueError, match="repeats an ID"):
        engine.ingest_table(path, "kb", text_col="text", id_col="id", sync=True)
    assert engine.execute("SELECT content FROM kb").rows == ({"content": "original"},)


@pytest.mark.parametrize("library", ["pandas", "polars"])
def test_dataframe_python_and_sql(engine, library):
    module = pytest.importorskip(library)
    if library == "polars":
        pytest.importorskip("pyarrow")
    frame = module.DataFrame({"body": ["a pen", "a pad"], "item": ["pen", "pad"], "price": [1, 2]})
    first = engine.ingest_dataframe(frame, "kb", source="products", text_col="body", id_col="item")
    assert (first.files_loaded, first.chunks_inserted) == (1, 2)
    engine.register_dataframe(
        "products", module.DataFrame({"body": ["two pens"], "item": ["pen"], "price": [3]})
    )
    statement = (
        "INGEST FROM 'products' INTO kb WITH "
        "(format = 'dataframe', text_col = 'body', id_col = 'item') SYNC"
    )
    assert engine.execute(statement).documents_pruned == 1
    assert engine.execute("SELECT doc_id, content, price FROM kb").rows == (
        {"doc_id": "dataframe:products::pen", "content": "two pens", "price": 3},
    )
    engine.unregister_dataframe("products")
    with pytest.raises(PlanError, match="not registered"):
        engine.execute(statement)


def test_parquet_and_jsonl_equivalent(engine, tmp_path):
    texts = [f"handbook policy {i} and budget approval" for i in range(80)]
    (tmp_path / "records.jsonl").write_text(
        "\n".join(json.dumps({"text": text}) for text in texts), encoding="utf-8"
    )
    output = tmp_path / "records.parquet"
    with duckdb.connect() as con:
        con.execute("CREATE TABLE records (body VARCHAR)")
        con.executemany("INSERT INTO records VALUES (?)", [(t,) for t in texts])
        con.table("records").write_parquet(str(output))
    engine.ingest_table(output, "tabular", text_col="body")
    engine.execute("INGEST FROM 'records.jsonl' INTO json")
    for search in ("KEYWORD MATCH", "SIMILAR TO", "HYBRID MATCH"):
        tail = f"WHERE content {search} 'handbook policy 17' LIMIT 7"
        assert (
            engine.execute(f"SELECT content,SCORE() FROM tabular {tail}").rows
            == engine.execute(f"SELECT content,SCORE() FROM json {tail}").rows
        )


@pytest.mark.parametrize(
    "options, message",
    [
        ("id_col = 'id'", "requires a non-empty text_col"),
        ("text_col = 'text', format = 'json'", "format must be"),
        ("text_col = 'text', metadata_cols = 'a,a'", "distinct columns"),
    ],
)
def test_tabular_plan_validation(engine, options, message):
    with pytest.raises(PlanError, match=message):
        engine.execute(f"INGEST FROM 'data.csv' INTO kb WITH ({options})")
