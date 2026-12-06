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

// A segment: a set of documents with ascending ids in one blob, immutable
// except for each document's flags and deleting transaction. Documents are
// stored in id order; a document's position is its local id.
//
// Layout (offsets from the blob start, integers little-endian):
//   header       kSegmentHeaderSize bytes (see segment.cc)
//   doc state    n x 17 bytes: flags (bit 0 dead), inserting trx, deleting
//                trx; the same layout as a document record's header, and
//                the only part rewritten in place
//   lengths      n x u32
//   ids          n x u64, ascending
//   pk offsets   (n + 1) x u64, then the document keys
//   postings     per term: a skip table (one entry per block of up to
//                kBlockSize documents: data offset and length, positions
//                length, last local id, max tf, min norm, count), then the
//                blocks: varint deltas of local ids and tfs, followed by
//                the block's positions (per document, tf varints: the
//                first position, then deltas), which scoring never reads
//   dictionary   per term, sorted: u16 size, term, u64 doc freq, u32
//                blocks, u64 offset of its postings
//   sparse index every kSparseEvery-th dictionary entry: u16 size, term,
//                u64 offset of the entry
//
// Dead documents get no postings. Document frequencies count the documents
// that were alive when the segment was written; documents that die later
// stay counted until a merge rewrites the segment (scoring::idf caps the
// frequency at the document count).

#ifndef VTS_INDEX_SEGMENT_H
#define VTS_INDEX_SEGMENT_H

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "analysis/token.h"
#include "index/status.h"
#include "index/storage.h"
#include "index/trx_oracle.h"
#include "scoring/posting_cursor.h"

namespace vts::index {

using scoring::DocId;

inline constexpr size_t kBlockSize = 128;
inline constexpr size_t kSparseEvery = 64;

// The changeable state of one document version.
struct DocMeta {
  TrxId ins_trx = 0;
  TrxId del_trx = 0;
  uint32_t length = 0;
  bool dead = false;
};

// One document for the segment writer.
struct SegmentDoc {
  DocId id = 0;
  DocMeta meta;
  std::string pk;
  // Sorted, distinct terms with their positions, ascending; a term's
  // frequency is the number of its positions.
  std::vector<std::pair<std::string, std::vector<uint32_t>>> terms;
};

// The bytes of a segment holding docs, which must have ascending ids.
std::string build_segment(const std::vector<SegmentDoc> &docs);

// Where a term's postings are.
struct TermInfo {
  uint64_t doc_freq = 0;
  uint32_t blocks = 0;
  uint64_t postings = 0;
};

class Segment : public std::enable_shared_from_this<Segment> {
 public:
  // Opens the segment in blob, which must hold docs documents with ids
  // first .. last.
  static Status open(Storage *storage, BlobId blob, DocId first, DocId last,
                     uint64_t docs, std::shared_ptr<Segment> *segment);

  BlobId blob() const { return blob_; }
  DocId first() const { return ids_.front(); }
  DocId last() const { return ids_.back(); }
  uint64_t docs() const { return ids_.size(); }
  bool contains(DocId doc) const;
  // doc's state, or nullptr if doc is not in the segment.
  const DocMeta *find_meta(DocId doc) const;

  // doc must be in the segment.
  const DocMeta &meta(DocId doc) const { return metas_[local(doc)]; }
  // Every document's state, by local id.
  std::vector<DocMeta> metas() const { return metas_; }
  DocId id_at(size_t local) const { return ids_[local]; }
  Status set_del_trx(DocId doc, TrxId trx);
  Status kill(DocId doc);

  Status read_pk(DocId doc, std::string *pk) const;
  // Calls visit for each document that is not dead, with its key.
  Status for_each_live(
      analysis::FunctionRef<void(DocId, std::string_view)> visit) const;
  // Appends the documents that are not dead in metas (a copy of metas()),
  // with their terms and that state, to out, for a merge. Reads only the
  // parts of the segment that never change, so it needs no latch.
  Status export_live(const std::vector<DocMeta> &metas,
                     std::vector<SegmentDoc> *out) const;

  // Documents not dead, and their total length.
  uint64_t live_docs() const { return live_docs_; }

  // The default size of a segment's term and skip table caches.
  static constexpr size_t kDefaultCacheBudget = 4 << 20;
  // The caches' current size in bytes, and their limit. Set the limit
  // before the segment is shared between threads.
  size_t cache_bytes() const;
  void set_cache_budget(size_t bytes) { cache_budget_ = bytes; }
  uint64_t live_length() const { return live_length_; }

  Status lookup(std::string_view term, bool *found, TermInfo *info) const;
  // Calls visit for every term that starts with prefix, in term order.
  Status lookup_prefix(
      std::string_view prefix,
      analysis::FunctionRef<void(std::string_view, const TermInfo &)> visit)
      const;

  // A cursor over a term's postings, with global document ids. A read
  // error ends the cursor early and sets *error, which must outlive the
  // cursor. The cursor keeps the segment alive.
  std::unique_ptr<scoring::PostingCursor> cursor(const TermInfo &info,
                                                 std::string *error) const;

 private:
  friend class SegmentCursor;

  Segment() = default;
  // The local id of doc, which must be in the segment.
  size_t local(DocId doc) const;
  // The local id of the first document >= doc (docs() if none).
  size_t lower_local(DocId doc) const;
  Status read_key(size_t local, std::string *pk) const;
  Status lookup_uncached(std::string_view term, bool *found,
                         TermInfo *info) const;

  // A term's skip table, decoded and checked, with what a cursor needs
  // before it reads a block. Defined in segment.cc.
  struct SkipTable;
  // The skip table of the postings at info.postings, read once.
  Status skip_table(const TermInfo &info,
                    std::shared_ptr<const SkipTable> *out) const;

  Storage *storage_ = nullptr;
  BlobId blob_ = 0;
  uint64_t meta_offset_ = 0;
  uint64_t pk_offsets_ = 0;
  uint64_t dict_offset_ = 0;
  uint64_t sparse_offset_ = 0;

  std::vector<DocId> ids_;      // immutable after open
  std::vector<DocMeta> metas_;
  std::vector<uint8_t> norms_;  // immutable after open
  // Where each document's key starts in the blob, and where the last ends
  // (docs() + 1 entries). Immutable after open.
  std::vector<uint64_t> key_offsets_;
  uint64_t live_docs_ = 0;
  uint64_t live_length_ = 0;
  // (term, dictionary offset) of every kSparseEvery-th entry.
  std::vector<std::pair<std::string, uint64_t>> sparse_;

  // Adds bytes to the caches' size, first clearing both caches if they
  // would grow past cache_budget_. False if bytes alone exceed the budget,
  // and the entry is not cached. Requires cache_mutex_.
  bool reserve_cache_locked(size_t bytes) const;

  // Segments never change, so what scans read from the dictionary and the
  // skip tables is kept, up to cache_budget_ bytes for both caches together
  // (an estimate that includes the hash table nodes).
  size_t cache_budget_ = kDefaultCacheBudget;
  // Lookups share it; adding an entry, and clearing, take it exclusively.
  mutable std::shared_mutex cache_mutex_;
  mutable size_t cache_bytes_ = 0;
  // nullopt: the term is not in the segment.
  mutable std::unordered_map<std::string, std::optional<TermInfo>>
      term_cache_;
  mutable std::unordered_map<uint64_t, std::shared_ptr<const SkipTable>>
      skip_cache_;
};

}  // namespace vts::index

#endif  // VTS_INDEX_SEGMENT_H
