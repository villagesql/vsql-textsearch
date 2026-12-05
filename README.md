# vsql_textsearch

BM25 full-text search for VillageSQL, as a VEF extension.

## Requirements

- A VillageSQL server built from the `main` branch. The 0.0.8 release does
  not have the index scan interface (read views and visibility checks)
  that this extension is built against.
- `vsql_allow_preview_extensions=ON`, because the extension uses the
  preview index and storage capabilities. `INSTALL EXTENSION
  vsql_textsearch` fails without it.

## Status

The indexing and the text analysis are meant to be complete:

- Analysis: the `english` analyzer produces the same terms as Lucene's
  English analyzer, and ranking is the same as Lucene's BM25 (checked on
  the BEIR SciFact and NFCorpus datasets, see "Relevance check").
- The index: segments and merging, transactions and MVCC, rollback, purge,
  restart and crash recovery.

The column type and the SQL surface are work in progress:

- Text is indexed only in a `DOC(n)` column, a type of this extension, of
  at most 16303 bytes. VARCHAR and TEXT columns are not supported yet.
- A search is `ORDER BY bm25_distance(column, 'query') LIMIT n`, served by
  the index, and `bm25_distance` works only in a query the index serves. A
  Boolean filter rides along inside the query argument,
  `bm25_query('query', 'filter')`, because the server passes the index only
  one constant argument; and that value must come through a user variable
  or a prepared-statement parameter, because the server converts only a
  literal, a parameter or a variable to the column's type. That transport
  is temporary; the filter itself is not (see "Filters").
- Create the index on an empty table, then insert. `CREATE INDEX` on a
  table that already has rows stops the server with an InnoDB assertion
  (`custom_column.cc: old_index != nullptr`).
- The tests cover the index search on its own and subqueries with the same
  query text. Joins and other query shapes are not tested.
- A bad index option (`WITH (...)`) or a bad filter fails with
  `ERROR HY000: InnoDB: Custom type operation failed. See server error log
  for details.` The reason is only in the server error log.
- A large load can hang a server with a small redo log, such as MTR's 10M
  default, when the redo log fills (villagesql-server#1685). For large
  loads, start the server with `--innodb-redo-log-capacity=2G`.
- The maintenance functions (`bm25_indexes`, `bm25_status`, `bm25_spill`,
  `bm25_merge`) are a temporary interface for testing and inspection. They
  name an index by an internal id (`tablespace:root page`) and check no
  privileges. They will be replaced once the server can resolve an index by
  name.

All of this may change without notice, including the stored format.

```sql
CREATE TABLE docs (id INT PRIMARY KEY, body DOC(4000));
CREATE INDEX idx_body ON docs (body) USING EXTENDED(vsql_textsearch.bm25)
  WITH (analyzer = 'english', k1 = 1.2, b = 0.75,
        memtable_docs = 10000, segments_per_level = 8);
SELECT id, bm25_distance(body, 'lazy fox') AS d
FROM docs ORDER BY bm25_distance(body, 'lazy fox') LIMIT 10;
```

`memtable_docs` is how many row versions the in-memory part holds before
it is written out as a segment; `segments_per_level` (default 8) is how
many segments of one size merge into the next size.

`bm25_distance` is the negated BM25 score, so the best match comes first in
ascending order. It is computed with the statistics of an index scan of the
same query, so it only works in a query that the index serves; elsewhere it
fails with an error. It also fails where scans of two bm25 indexes with
the same query text are open, as for a row of one index scored inside a
subquery ordered on the other: the score cannot tell which index's
statistics to use.

`bm25_score(pk, 'query')` returns the score (`-bm25_distance`) that the
open scan with the same query text gave the row with primary key `pk`,
without reading its document, so selecting the score costs much less than
`bm25_distance` in the select list:

```sql
SELECT id, bm25_score(id, 'lazy fox') AS score
FROM docs ORDER BY bm25_distance(body, 'lazy fox') LIMIT 10;
```

It only works for a table whose primary key is a single signed integer
column, such as `INT` or `BIGINT`. With an `UNSIGNED` key, a key of several
columns or a non-integer key it fails with "found no score". For a row the
scan did not return it fails the same way. An `UNSIGNED` key can also, in
rare cases, return the score of another row (one whose id differs by
2^(bits-1)), so do not use it on such tables.

`DOC(n)` is text of up to `n` bytes of UTF-8, `n` from 1 to 16303. The
extension keeps DOC values in its own column store, in fixed-size records
of `n + 2` bytes, and the row holds a reference to the value. Choose `n`
near the longest expected document: every value takes the full record.

16303 is the largest value that fits in one 16 KB storage page. Split a
longer document into chunks, one row each. A `DOC(n)` with `n` up to 8144
fits at least two values to a page.

The bm25 index keys its documents by those column references (the server
maps a reference to its row) and keeps no copy of the text. The column
store is the one vsql-vector uses for SVECTOR.

## Filters

```sql
SET @q = bm25_query('lazy fox', 'dog & !cat');
SELECT id FROM docs ORDER BY bm25_distance(body, @q) LIMIT 10;

-- or, from an application, the value as a parameter:
--   ... ORDER BY bm25_distance(body, ?) LIMIT 10
```

`bm25_distance(body, bm25_query(...))` directly is refused ("Incorrect DOC
value"): the server converts the query to the column's type only from a
literal, a parameter or a user variable.

The ranked text and the filter read words differently. The ranked text
(the second argument of `bm25_distance`, or the first of `bm25_query`)
matches documents with any of its words, ranked so that documents with more
of them score higher, as in Lucene and Elasticsearch by default and in the
BEIR results above. In the filter, as in PostgreSQL's tsquery, a space means
AND. To require all the words of the ranked text, repeat them in the filter:
`bm25_query('lazy fox', 'lazy fox')`.

The first argument of `bm25_query` is ranked as usual; the second is a
Boolean filter. The scan returns only the rows whose text matches the
filter, still in score order and with the same scores, so `LIMIT` counts
matching rows. A NULL filter is no filter. The filter syntax follows
PostgreSQL's tsquery operators: `a & b`, `a | b`, `!a`, grouping, `a b`
(both), `"a b c"` (phrase), `a <-> b` and `a <3> b` (word distance), and
`datab*` (prefix). It is analyzed with the index's analyzer, like the
indexed text. The filter narrows what the ranked query finds; it does not
add rows the ranked query does not find.

The index decides the whole filter from its postings, for each document
whose score would enter the results, without reading any document: a phrase or word distance from the positions
of its words, which the memtable and the segments keep. Scoring never reads
positions. `bm25_status()` counts the documents a filter considered
(`filter.candidates`) and those it rejected (`filter.rejected_by_postings`).

Only the way the filter reaches the scan is temporary
(src/vef/query_value.h). The filter's evaluation over postings
(src/index/text_index.cc) is meant to stay once the server can pass the
filter as its own argument.

## Maintenance (temporary interface)

Spills and merges happen on their own, as `memtable_docs` and
`segments_per_level` say. These functions are for testing and inspection;
see the status above.

```sql
SELECT bm25_indexes();          -- status of every loaded bm25 index (JSON)
SELECT bm25_status('23:4');     -- one index, by id
SELECT bm25_spill('23:4');      -- memtable to a segment, then merge
SELECT bm25_merge('23:4');      -- merge as the policy asks
```

An index's id is `tablespace:root page`; the tablespace is the table's
`INFORMATION_SCHEMA.INNODB_TABLES.SPACE`. An index is listed once its table
has been opened since the server started.

## Building

The analysis, query, scoring and index libraries and their unit tests need
no server:

```bash
cmake -S . -B build
cmake --build build -j
ctest --test-dir build
```

The extension needs the VillageSQL SDK (a server build tree or an installed
SDK, found as in other VEF extensions) and uses the preview index and
storage capabilities:

```bash
cmake -S . -B build -DVTS_BUILD_EXTENSION=ON -DVillageSQL_BUILD_DIR=$BUILD_HOME
cmake --build build -j
```

## Relevance check

`tools/` checks ranking against other BM25 implementations on BEIR
datasets, without the server. A dataset directory holds `corpus.jsonl`,
`queries.jsonl` and `qrels/test.tsv`.

```bash
build/tools/vts_beir_eval --dataset DIR --run run.txt --remove-query --dump dump/
python3 tools/trec_eval.py DIR/qrels/test.tsv run.txt      # nDCG@10, R@100, R@1000
python3 tools/bm25_reference.py dump/ run.txt --remove-query  # same hits and scores?
```

The defaults (`lucene_english` analyzer, k1 0.9, b 0.4, title + "\n" + text)
match Anserini's BEIR "flat" BM25 regressions. `lucene_english` produces the
same terms as Lucene 10.5's StandardTokenizer + EnglishPossessiveFilter +
LowerCaseFilter + StopFilter + PorterStemFilter for every document of SciFact
and NFCorpus, and the runs rank every query's hits in the same order as
Lucene's BM25Similarity:

| | nDCG@10 | R@100 | R@1000 |
|---|---|---|---|
| SciFact (Anserini 0.6789 / 0.9253 / 0.9767) | 0.6789 | 0.9253 | 0.9767 |
| NFCorpus (Anserini 0.3218 / 0.2457 / 0.3704) | 0.3206 | 0.2457 | 0.3704 |

On NFCorpus, Lucene's own run gives 0.3206 too. Anserini rounds scores to
four decimals and breaks the resulting ties in index order before trec_eval
sees them; with that applied, both give 0.3217.

`tools/sql_check.py` checks the server end to end on the same data: it loads
the documents that fit in `--max-bytes` (default 3000) into a
`DOC(max-bytes)` column with a bm25 index, runs the test queries through
`ORDER BY bm25_distance(...) LIMIT 1000` with the score in the select list,
and compares ids, order and scores with a `vts_beir_eval --max-bytes 3000`
run. Identical on SciFact (5112 documents, 293763 hits) and NFCorpus (3600
documents, 129890 hits), on a server started with
`--innodb-redo-log-capacity=2G`.

## MTR tests

Install the extension into the server build (`cmake --install build`, with
the build configured against that server), then from the server build
directory:

```bash
./mysql-test/mysql-test-run.pl --suite=/path/to/vsql-textsearch/mysql-test
```

To test a build that is not installed, add
`--mysqld=--veb-dir=/path/to/dir-holding-vsql_textsearch.veb`. The suite
turns on `vsql_allow_preview_extensions` (`mysql-test/t/suite.opt`).
