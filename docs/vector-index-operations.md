# Operating the DuckDB vector index

The collection stores embeddings as DOUBLE. `CREATE VECTOR INDEX` keeps a separate FLOAT32 HNSW shadow in memory. RAGSQL records the index setting in the DuckDB file. On reopen it rebuilds the shadow on first indexed search. Schedule that first search before serving traffic if the rebuild would exceed the request latency budget.

## Scaling measurements (#75)

Measured on Apple M6 with 24 GiB RAM, DuckDB 2.0.1 and six DuckDB threads. The fixture used real 768-dimensional embeddinggemma vectors and 60 held-out queries, each repeated three times. Recall@10 uses an exact DOUBLE reference. Peak RSS covers the benchmark process. The DuckDB file includes the collection and BM25 postings.

| Chunks | DB file | HNSW build | Peak RSS | Unfiltered P50 / P95 | Recall@10 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 500,000 | 5 GiB | 72.78 s | 6.50 GiB | 3.01 / 7.39 ms | 0.9967 |
| 1,000,000 | 8 GiB | 172.01 s | 7.29 GiB | 3.26 / 17.83 ms | 0.9967 |

The current CBO uses exact search below 7.5% estimated filter selectivity. At or above that threshold it may use HNSW over-fetch with a default candidate cap of 2,000. Short over-fetches rerun exactly. At 1M rows, the 10% far-cluster fixture came up short on all 180 over-fetch attempts. P95 was 30.69 ms with automatic fallback and 24.59 ms with exact search directly. Budget memory and latency with filters sampled from your own workload. [Scaling results](https://github.com/jinwoo1125/ragsql/issues/75), [CBO calibration](https://github.com/jinwoo1125/ragsql/issues/69), [over-fetch research](https://github.com/jinwoo1125/ragsql/issues/123).

DuckDB's experimental persisted HNSW reduced clean reopen to 0.305 s at 500k and 1.904 s at 1M in a separate indexed-table test. All four indexed recovery attempts aborted after a controlled process crash with both committed and uncommitted writes in the WAL. An unindexed control recovered the committed rows and discarded the uncommitted rows. RAGSQL keeps the HNSW shadow in memory so the graph can be rebuilt from the collection after reopening. [Recovery measurements](https://github.com/jinwoo1125/ragsql/issues/75#issuecomment-7888047785).

## Updates and manual rebuilds (#86)

In 500k rows with mixed deletes and replacements, measured Recall@10 held through 20% churn. At 20%, unfiltered P95 was 2.22 ms before churn, 2.46 ms after churn, 3.33 ms after compaction and 2.29 ms after a full rebuild. Compaction took approximately 6 s and full rebuilds took 63–70 s.

Use cumulative updates and deletes near 20% of the collection as a measurement checkpoint. Compare P95 and Recall@10 against a representative exact reference on the current corpus. If degradation persists across measurements or an index check fails, reserve a maintenance window and rebuild manually. Record another measurement after the rebuild. An in-memory rebuild also occurs on reopen if the collection's vector index is enabled. [Churn measurements](https://github.com/jinwoo1125/ragsql/issues/86#issuecomment-7888214984).

```sql
DROP VECTOR INDEX ON kb;
CREATE VECTOR INDEX ON kb;
```
