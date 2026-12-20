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

// A BM25 index over one text column: immutable segments and a memtable.
//
// Every version of every row is a document with an id that never changes.
// New documents go to the memtable: a record log whose postings are kept in
// memory. When the memtable reaches IndexOptions::memtable_max_docs
// documents it is written out as a segment (spill) and a new, empty
// memtable starts; the documents keep their ids. Segments are read from
// storage block by block; only their per-document state, norms and a sparse
// term index are held in memory.
//
// Merges keep the number of segments down and drop dead documents: a
// spilled segment is at level 0, and IndexOptions::segments_per_level
// adjacent segments at one level merge into one segment at the next level.
// A segment with at least half its documents dead is rewritten on its own.
// Only adjacent segments merge, so segments keep ascending, disjoint id
// ranges. A merge holds the latch only to pick its inputs and to switch to
// its result (see merge()). A segment whose documents all die is dropped at
// once. A replaced segment's blob is dropped once no scan uses it.
//
// A document is identified by an opaque key, which the caller chooses (the
// extension passes the column reference of the indexed value), and the index
// keeps each version with its inserting and deleting transaction and applies
// these rules:
//
//   insert(T)             new version, inserted by T
//   mark_delete(T, true)  the version with no delete mark gets deleted by T
//   mark_delete(T, false) clears T's last mark: a version T both inserted
//                         and marked if there is one, else the one T marked
//   purge(T), T active    rollback of T's insert: the version T inserted
//                         with no delete mark dies
//   purge(T), T ended     the version T deleted dies
//
// A dead version is gone for every reader. The document count and total
// length count every version that is not dead, whatever its transactions,
// like InnoDB's own index statistics. Document frequencies count the
// memtable's versions that are not dead and the segments' versions that
// were not dead when the segment was written.

#ifndef VTS_INDEX_TEXT_INDEX_H
#define VTS_INDEX_TEXT_INDEX_H

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "analysis/analyzer.h"
#include "index/blob_record_log.h"
#include "index/doc_record.h"
#include "index/manifest.h"
#include "index/segment.h"
#include "index/status.h"
#include "index/storage.h"
#include "index/trx_oracle.h"
#include "query/query.h"
#include "scoring/bm25.h"
#include "scoring/memory_postings.h"
#include "scoring/posting_cursor.h"
#include "scoring/top_k.h"

namespace vts::index {

// What a segment holds, for maintenance and monitoring.
struct SegmentStatus {
  uint32_t level;
  uint64_t docs;       // documents written to it
  uint64_t live_docs;  // of those, not dead
};

// What filtered scans did since the index was opened. A candidate is a
// document a filtered scan considered; postings decide every one of them,
// phrases and word distances from their positions, without reading a
// document.
struct FilterCounts {
  uint64_t candidates = 0;
  uint64_t rejected_by_postings = 0;
};

struct IndexStatus {
  uint64_t memtable_docs;  // dead ones included
  uint64_t live_versions;
  uint64_t total_length;   // of the live versions
  std::vector<SegmentStatus> segments;  // oldest first
  FilterCounts filter;
};

struct IndexOptions {
  scoring::Bm25Params bm25;
  // Documents in the memtable that start a spill.
  size_t memtable_max_docs = 10000;
  // Adjacent segments at one level that merge into one at the next level.
  size_t segments_per_level = 8;
};

// One result of a scan: a version of a row and its score.
struct Hit {
  DocId doc;
  std::string pk;
  TrxId ins_trx;
  double score;
};

class TextIndex;

// A ranked scan: every version visible to the reader that contains a query
// term, by score descending, then by document ascending. The statistics,
// the memtable's postings and the list of segments are taken when the scan
// begins, so its scores do not change while it runs; it holds no latch
// between calls. Must not outlive its index or its read view.
class Scan {
 public:
  // The next hit; *eof is set instead when there is none.
  Status next(Hit *hit, bool *eof);

  const scoring::CollectionStats &stats() const { return stats_; }
  const std::vector<query::QueryTerm> &terms() const { return terms_; }
  // Document frequency of terms()[i] in the scan's statistics.
  uint64_t doc_freq(size_t i) const { return doc_freq_[i]; }

 private:
  friend class TextIndex;

  // Where one query term's postings are.
  struct TermSources {
    std::vector<std::pair<std::shared_ptr<const Segment>, TermInfo>> segments;
    std::shared_ptr<const scoring::MemoryPostings> memtable;
  };

  // The filter, compiled. A leaf is a term or a prefix, with the postings
  // of every term it stands for. A phrase node holds the leaves of its words.
  struct FilterLeaf {
    std::vector<TermSources> terms;
  };
  struct FilterNode {
    query::Node::Kind kind;
    size_t leaf = 0;                       // kTerm
    std::vector<size_t> phrase_leaves;     // kPhrase
    std::vector<uint32_t> phrase_offsets;  // kPhrase, from the first word
    uint32_t distance = 0;                 // kPhrase: see query::Node
    std::vector<FilterNode> children;      // kAnd, kOr, kNot
  };
  // What the batch's leaf cursors say about one document. Documents are
  // asked about in ascending order.
  struct LeafProbe {
    // Whether a leaf's terms occur in the document.
    std::function<bool(size_t leaf, DocId doc)> contains;
    // Appends the positions of a leaf's terms in the document, ascending;
    // false if they could not be read (the cursor records the error).
    std::function<bool(size_t leaf, DocId doc, std::vector<uint32_t> *out)>
        positions;
  };

  Scan(const TextIndex *index, const TrxOracle *oracle, ReadView read_view,
       size_t batch)
      : index_(index), oracle_(oracle), read_view_(read_view), batch_(batch) {}

  bool visible(const DocMeta &meta) const;
  Status refill();
  // Whether doc matches node, from the batch's leaf cursors.
  bool matches(const FilterNode &node, DocId doc, const LeafProbe &probe) const;

  const TextIndex *index_;
  const TrxOracle *oracle_;
  ReadView read_view_;  // nullptr: locking read
  size_t batch_;
  std::optional<FilterNode> filter_;
  std::vector<FilterLeaf> filter_leaves_;
  // Set if the scan could not be set up; next() returns it.
  Status init_error_;

  std::vector<query::QueryTerm> terms_;
  std::vector<uint64_t> doc_freq_;
  scoring::CollectionStats stats_;
  // For the terms the index has: sources and scorers, in query order.
  std::vector<TermSources> sources_;
  std::vector<scoring::TermScorer> scorers_;
  // The same for the ~ terms, whose scores are below zero. They add no
  // documents: they lower the score of a document the others found.
  std::vector<TermSources> penalty_sources_;
  std::vector<scoring::TermScorer> penalty_scorers_;

  std::unordered_set<DocId> returned_;
  std::vector<scoring::ScoredDoc> hits_;
  size_t pos_ = 0;
  bool exhausted_ = false;
};

class TextIndex {
 public:
  // Opens the index in storage, creating an empty one if storage has no
  // manifest. analyzer, storage and oracle must outlive the index. oracle
  // may be nullptr if every purge() and scan() call passes its own.
  static Status open(const analysis::Analyzer *analyzer,
                     const IndexOptions &options, Storage *storage,
                     const TrxOracle *oracle,
                     std::unique_ptr<TextIndex> *index);

  Status insert(std::string_view text, std::string_view pk, TrxId trx);
  Status mark_delete(std::string_view pk, TrxId trx, bool delete_mark);
  // Calls the oracle; the caller must hold no latch.
  Status purge(std::string_view pk, TrxId trx) {
    return purge(pk, trx, *oracle_);
  }
  Status purge(std::string_view pk, TrxId trx, const TrxOracle &oracle);

  // Writes the memtable out as a segment, then merges as the policy asks.
  // insert() does this by itself at the threshold.
  Status spill();
  // Merges until the policy asks for no more merges. Holds the latch only
  // briefly; DML and scans go on while a merge builds its segment. If
  // another merge is in flight, returns at once.
  Status merge();

  // For tests: called in a merge after it built its segment and before it
  // takes the latch to switch to it.
  void set_merge_hook(std::function<void()> hook) {
    merge_hook_ = std::move(hook);
  }

  // Ranked scan over the terms of query text, with the operators of
  // query::parse_ranked() if operators is set. read_view nullptr is a
  // locking read: it sees every version whose delete has not committed, and
  // each hit must pass validate() once the server has locked the row. Hits are
  // computed batch at a time.
  //
  // With a filter, or a +, -, phrase or group in the query, only documents
  // that match it are returned, still in score order with the same scores.
  // It is decided from postings before scoring, a phrase from the positions
  // of its words.
  std::unique_ptr<Scan> scan(std::string_view query_text, ReadView read_view,
                             size_t batch = 100,
                             const query::BooleanQuery *filter = nullptr,
                             bool operators = false) const {
    return scan(query_text, read_view, *oracle_, batch, filter, operators);
  }
  // oracle must outlive the scan; filter is copied.
  std::unique_ptr<Scan> scan(std::string_view query_text, ReadView read_view,
                             const TrxOracle &oracle, size_t batch,
                             const query::BooleanQuery *filter = nullptr,
                             bool operators = false) const;

  // For a locking read: true if hit is the row's current version, given the
  // transaction that last changed the row (read after locking it).
  bool validate(const Hit &hit, TrxId row_trx) const;

  const analysis::Analyzer &analyzer() const { return *analyzer_; }
  const IndexOptions &options() const { return options_; }
  scoring::CollectionStats stats() const;
  // The document frequency a scan would use for term.
  uint64_t doc_freq(std::string_view term) const;
  // Versions that are not dead.
  size_t live_versions() const;
  IndexStatus status() const;
  size_t segment_count() const;
  // Level of each segment, oldest first.
  std::vector<uint32_t> segment_levels() const;
  size_t memtable_docs() const;

 private:
  friend class Scan;

  // The postings of term in the segments and the memtable, as a scan uses
  // them, the memtable's with positions if asked; *df gets its document
  // frequency. Needs the latch.
  Status term_sources_locked(std::string_view term, bool with_positions,
                             Scan::TermSources *out, uint64_t *df) const;
  // A filter leaf for term, or for every term starting with it; a phrase
  // word's leaf needs positions.
  Status filter_leaf_locked(const std::string &term, bool prefix,
                            bool with_positions, Scan::FilterLeaf *out) const;
  // The terms of the index, other than term, within max_edits of it and
  // starting with the same character, with their edits: the fewest edits
  // first, at most kMaxFuzzyTerms. Needs the latch.
  Status fuzzy_terms_locked(
      const std::string &term, uint32_t max_edits,
      std::vector<std::pair<std::string, uint32_t>> *out) const;
  // The terms of the index that start with prefix, in order; an error if
  // there are more than kMaxPrefixTerms. Needs the latch.
  Status prefix_terms_locked(const std::string &prefix,
                             std::vector<std::string> *out) const;
  // Compiles node into out, adding its leaves to scan.
  Status compile_filter_locked(const query::Node &node, Scan *scan,
                               Scan::FilterNode *out) const;

  struct MemDoc {
    RecordRef ref;
    std::string pk;
    DocMeta meta;
    std::vector<uint32_t> term_ids;
  };

  struct TermState {
    struct Entry {
      DocId doc;
      uint32_t tf;
      size_t first_position;  // the tf positions start here in positions
    };
    std::vector<Entry> postings;  // ascending doc, dead docs included
    std::vector<uint32_t> positions;
    uint64_t live_doc_freq = 0;
    // The postings as scans score them, dead documents included (a scan's
    // visibility filter drops them), built by the first scan that needs
    // them. Postings are only appended, so it is current while its size
    // equals postings.size(). Guarded by scan_postings_mutex_.
    mutable std::shared_ptr<const scoring::MemoryPostings> scan_postings;
  };

  // state's scan postings, built if they are missing or out of date.
  std::shared_ptr<const scoring::MemoryPostings> scan_postings_locked(
      const TermState &state) const;

  TextIndex(const analysis::Analyzer *analyzer, const IndexOptions &options,
            Storage *storage, const TrxOracle *oracle)
      : analyzer_(analyzer),
        options_(options),
        storage_(storage),
        oracle_(oracle) {}

  Status load();
  void add_to_memtable(RecordRef ref, DocRecord record);
  // nullptr if no version has that id.
  const DocMeta *meta(DocId doc) const;
  // The same, using location (from a cursor over doc) when it names the
  // segment that holds doc now, which saves searching the segment.
  const DocMeta *meta(DocId doc, scoring::DocLocation location) const;
  // The segment holding doc now, if location names it; otherwise nullptr.
  const Segment *located(DocId doc, scoring::DocLocation location) const;
  Segment *segment_of(DocId doc) const;
  // The newest live version of pk that satisfies pred, or kNoMoreDocs.
  template <typename Pred>
  DocId find(std::string_view pk, Pred pred) const;
  Status set_del_trx(DocId doc, TrxId trx);
  Status kill(DocId doc, std::string_view pk);
  Status spill_locked();
  // The segments_[from, to) the policy wants merged into one at *level.
  bool pick_merge_locked(size_t *from, size_t *to, uint32_t *level) const;
  // One merge, if the policy wants one and no other is in flight.
  Status merge_once(bool *merged);
  // Drops segment if its documents are all dead.
  void drop_if_all_dead_locked(Segment *segment);
  // Writes docs as a new segment blob and opens it.
  Status write_segment(const std::vector<SegmentDoc> &docs,
                       std::shared_ptr<Segment> *segment);
  // Drops the blobs of replaced segments that no scan uses any more.
  void reclaim_locked();
  uint64_t doc_freq_locked(std::string_view term) const;
  // The key, text and inserting transaction of doc. *found is false
  // if doc is gone (dead and merged away).
  Status describe(DocId doc, scoring::DocLocation location, bool *found,
                  std::string *pk, TrxId *ins_trx) const;

  const analysis::Analyzer *analyzer_;
  const IndexOptions options_;
  Storage *storage_;
  const TrxOracle *oracle_;

  mutable std::shared_mutex mutex_;
  // Taken under a shared mutex_ to fill TermState::scan_postings.
  mutable std::mutex scan_postings_mutex_;
  Manifest manifest_;
  // Ascending by id range; segments_[i] is manifest_.segments[i].
  std::vector<std::shared_ptr<Segment>> segments_;
  // Replaced by a merge, kept until no scan uses them.
  std::vector<std::shared_ptr<Segment>> retired_;
  // A merge is in flight, with these inputs.
  bool merging_ = false;
  std::vector<const Segment *> merge_inputs_;
  std::function<void()> merge_hook_;
  std::unique_ptr<BlobRecordLog> log_;
  DocId mem_base_ = 0;
  std::vector<MemDoc> mem_docs_;  // ids mem_base_ ..
  std::vector<TermState> terms_;  // memtable postings
  std::unordered_map<std::string, uint32_t> term_ids_;
  // Live versions of each key, ascending.
  std::unordered_map<std::string, std::vector<DocId>> versions_;
  uint64_t live_docs_ = 0;
  uint64_t live_length_ = 0;

  // FilterCounts, updated by scans.
  mutable std::atomic<uint64_t> filter_candidates_{0};
  mutable std::atomic<uint64_t> filter_rejected_by_postings_{0};
};

}  // namespace vts::index

#endif  // VTS_INDEX_TEXT_INDEX_H
