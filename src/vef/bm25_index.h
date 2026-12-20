/* Copyright (c) 2026 VillageSQL Contributors
 *
 * This program is free software; you can redistribute it and/or
 * modify it under the terms of the GNU General Public License
 * as published by the Free Software Foundation; either version 2
 * of the License, or (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program; if not, see <https://www.gnu.org/licenses/>.
 */

// The bm25 index type: the VEF index callbacks over index::TextIndex.
//
//   CREATE INDEX i ON t (body) USING EXTENDED(vsql_textsearch.bm25)
//     WITH (analyzer = 'english', k1 = 1.2, b = 0.75,
//           memtable_docs = 10000, segments_per_level = 8);
//   SELECT ... ORDER BY bm25_distance(body, 'query text') LIMIT k;
//
// The index is on a DOC(n) column, whose values the extension's column store
// keeps (src/storage). It declares HAS_COLUMN_REF: every stored value has its
// own column reference, a new one for each write, and the server's mapping
// B-tree maps a reference to the row's primary key. The index keys its
// documents by column reference (see index/text_index.h, where the key is
// opaque) and keeps no copy of the text. Its storage is a PageStorage in one
// storage segment.

#ifndef VTS_VEF_BM25_INDEX_H
#define VTS_VEF_BM25_INDEX_H

#include <villagesql/preview/index_builder.h>
#include <villagesql/preview/storage_api.h>

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>

#include "analysis/analyzer.h"
#include "index/text_index.h"
#include "storage/data_page.h"
#include "vef/page_storage.h"

namespace vts::vef {

using vsql::preview_index_builder::Index;
using vsql::preview_index_builder::IndexScanDesc;
using vsql::preview_index_builder::IndexScanKey;
using vsql::preview_storage::MtrCtx;

// Profile function id of bm25_distance.
inline constexpr uint32_t kFnBm25Distance = 1;

// A DOC(n) value's payload: a 2-byte little-endian text length, then the
// UTF-8 text, then zero bytes up to n + 2 bytes in all. The column store
// keeps fixed-size records, so every value of a column has the same length.
inline constexpr size_t kDocLengthBytes = 2;

// InnoDB's default page size. The server also allows 4, 8, 32 and 64 KB,
// chosen at --initialize, and the SDK has no constant for the default.
inline constexpr size_t kPageBytes = 16384;

// The largest n: one value fills a 16 KB column store data page. A data
// page that holds one record (DataPage::max_col_len) spends
//   page header and data page fields  DataPage::FREE_BITMAP_OFF    58
//   free bitmap, 2 bits per record    (2 + 7) / 8                    1
//   record header (two trx refs)      DataPage::REC_HEADER_SIZE     12
//   the value                         kDocLengthBytes + n        2 + n
//   page trailer                      Page::TRAILER_SIZE             8
// so n = 16384 - 58 - 1 - 12 - 2 - 8 = 16303.
// TODO(villagesql-indexing): larger values need chained records in the
// column store, and the server keeps a column-store value in the row buffer,
// which limits it to 64 KB.
inline constexpr size_t kMaxDocBytes =
    doc_store::DataPage::max_col_len(kPageBytes) - kDocLengthBytes;

// The text of a stored DOC value; false if it is not one.
inline bool doc_text(const unsigned char *data, size_t length,
                     std::string_view *text) {
  if (data == nullptr || length < kDocLengthBytes) return false;
  const size_t n = data[0] | (size_t{data[1]} << 8);
  if (n > length - kDocLengthBytes) return false;
  *text = std::string_view(
      reinterpret_cast<const char *>(data) + kDocLengthBytes, n);
  return true;
}

// A DOC value as the server handles it (a key value in the index callbacks,
// and the value the type functions get): an 8-byte column reference, then
// the payload.
inline constexpr size_t kColumnRefBytes = 8;

// The text of a DOC value; false if it is not one.
inline bool key_doc_text(const unsigned char *data, size_t length,
                         std::string_view *text) {
  if (data == nullptr || length < kColumnRefBytes) return false;
  return doc_text(data + kColumnRefBytes, length - kColumnRefBytes, text);
}

// WITH (...) options. The server hands parse() raw memory of this size, so
// the struct holds no owning members.
struct Bm25Options {
  static constexpr size_t kMaxAnalyzer = 256;

  static constexpr uint64_t kMaxMemtableDocs = 10000000;
  static constexpr uint64_t kMaxSegmentsPerLevel = 1000;

  char analyzer[kMaxAnalyzer];
  double k1;
  double b;
  // Documents in the memtable that start a spill to a new segment.
  uint64_t memtable_docs;
  // Adjacent segments at one level that merge into one.
  uint64_t segments_per_level;

  static bool parse(const Index::Parameter *params, uint32_t count,
                    Bm25Options *out, char *err, uint32_t err_len);
};

// Per-index state, allocated by the SDK in the index arena. A loaded index
// is listed in a registry for the maintenance functions until it is dropped
// or unloaded.
struct Bm25Index {
  Bm25Index() = default;
  Bm25Index(const Bm25Index &) = delete;
  Bm25Index &operator=(const Bm25Index &) = delete;
  ~Bm25Index();

  Space::Ref space = 0;
  Page::Ref meta_page = Page::INVALID_REF;
  // Shared with scans' standalone scoring entries, which may outlive a scan.
  std::shared_ptr<const analysis::Analyzer> analyzer;
  PageStorage storage;
  std::unique_ptr<index::TextIndex> text;
};

using StorageCtx = Index::StorageCtx<Bm25Index>;

bool create(StorageCtx *ctx, const Index &index, Space::Ref space_ref,
            Segment::TrxRef trx_ref, char *err, uint32_t err_len);

bool drop(StorageCtx *ctx, const Index &index, Segment::TrxRef trx_ref,
          char *err, uint32_t err_len);

bool load(StorageCtx *ctx, const Index &index, Index::StorageRef storage_ref,
          char *err, uint32_t err_len);

bool insert(StorageCtx *ctx, const Index &index, Segment::TrxRef trx_ref,
            IndexScanKey::KeyPartData *key_columns,
            IndexScanKey::KeyPartData *pkey_columns,
            IndexScanKey::KeyPartRef *key_ref, char *err, uint32_t err_len);

bool mark_delete(StorageCtx *ctx, const Index &index, Segment::TrxRef trx_ref,
                 IndexScanKey::KeyPartRef *key_ref,
                 IndexScanKey::KeyPartData *key_columns,
                 IndexScanKey::KeyPartData *pkey_columns, bool delete_mark,
                 char *err, uint32_t err_len);

bool purge(StorageCtx *ctx, const Index &index, Segment::TrxRef trx_ref,
           IndexScanKey::KeyPartRef *key_ref,
           IndexScanKey::KeyPartData *key_columns,
           IndexScanKey::KeyPartData *pkey_columns, char *err,
           uint32_t err_len);

bool begin(StorageCtx *ctx, const Index &index, MtrCtx::Ref mctx,
           const IndexScanDesc &scan_desc, Index::Cursor *cursor, bool *eof,
           char *err, uint32_t err_len);

bool position(Index::Cursor cursor, Index::CursorOp op, bool *eof, char *err,
              uint32_t err_len);

bool fetch(Index::Cursor cursor, IndexScanKey::KeyPartRef *key_ref,
           IndexScanKey::KeyPartRef *key_column_refs,
           IndexScanKey::KeyPartData *key_columns,
           IndexScanKey::KeyPartData *pkey_columns, Segment::TrxRef *trx_ref,
           char *err, uint32_t err_len);

bool validate(Index::Cursor cursor, Segment::TrxRef trx_ref, bool *valid,
              char *err, uint32_t err_len);

bool save(Index::Cursor cursor, char *err, uint32_t err_len);

bool restore(Index::Cursor cursor, MtrCtx::Ref mctx, bool *eof, char *err,
             uint32_t err_len);

void end(Index::Cursor *cursor);

// The BM25 score of doc for query, as an index scan scores it: the server
// evaluates bm25_distance() itself for each row a scan returns (select list,
// ORDER BY), and the score needs the index's analyzer and statistics. These
// come from a scan of the same query that this thread has open; returns
// false and sets *error when there is none, or when scans of two indexes
// with that query are open.
bool standalone_score(std::string_view doc, std::string_view query,
                      double *score, std::string *error);

// doc as HTML, with each word the scan of query ranks by wrapped in <b> and
// </b>, the words found with the index's analyzer, and the text escaped.
// Needs an open scan of the same query, as standalone_score() does.
bool highlight(std::string_view doc, std::string_view query, std::string *out,
               std::string *error);

// The score an open bm25 scan with this query text returned for the row with
// this primary key (an integer key of at most 8 bytes). False, with *error
// set, when no open scan returned it, or scans of two indexes did.
bool score_by_pk(int64_t pk, std::string_view query, double *score,
                 std::string *error);

// Maintenance of loaded indexes, by id: "tablespace:root page", the
// tablespace being INFORMATION_SCHEMA.INNODB_TABLES.SPACE of the table.
// Each returns false and sets *error on failure.
//
// TODO(villagesql-indexing): name indexes by table and index name once the
// index context carries them.

// A JSON array with the status of every loaded index.
std::string all_index_status();
// The JSON status of one index.
bool index_status(std::string_view id, std::string *json, std::string *error);
// Spills the memtable to a segment (and merges as the policy asks), then
// returns the status.
bool spill_index(std::string_view id, std::string *json, std::string *error);
// Merges until the policy asks for no more merges, then returns the status.
bool merge_index(std::string_view id, std::string *json, std::string *error);
// Spills every loaded index, one at a time, then returns their statuses as
// a JSON array. An index dropped meanwhile is left out; one whose spill
// failed has {"id", "error"} in place of its status.
std::string spill_all_indexes();

}  // namespace vts::vef

#endif  // VTS_VEF_BM25_INDEX_H
