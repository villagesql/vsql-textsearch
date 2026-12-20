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

#include "index/text_index.h"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <iterator>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <utility>

#include "analysis/utf8.h"
#include "scoring/wand.h"

namespace vts::index {
namespace {

// Segment bytes go to storage in appends of at most this size.
constexpr size_t kAppendChunk = 1 << 20;

// Most terms one fuzzy word matches, as Lucene's FuzzyQuery default.
constexpr size_t kMaxFuzzyTerms = 50;
// Most terms one word* may match. Each is a term of the search; past this,
// the query fails, so that its rows are never cut short.
constexpr size_t kMaxPrefixTerms = 1024;

query::Node any_of(std::vector<query::Node> nodes) {
  if (nodes.size() == 1) return std::move(nodes[0]);
  query::Node n;
  n.kind = query::Node::Kind::kOr;  // with no children, matches nothing
  n.children = std::move(nodes);
  return n;
}

query::Node all_of(std::vector<query::Node> nodes) {
  if (nodes.size() == 1) return std::move(nodes[0]);
  query::Node n;
  n.kind = query::Node::Kind::kAnd;
  n.children = std::move(nodes);
  return n;
}

query::Node term_node(std::string term) {
  query::Node n;
  n.term = std::move(term);
  return n;
}

}  // namespace

bool Scan::visible(const DocMeta &meta) const {
  if (meta.dead) return false;
  if (read_view_ == nullptr) {
    // A locking read sees every version except one whose delete has
    // committed; the server locks the row and validate() rechecks.
    return meta.del_trx == 0 || oracle_->is_active(meta.del_trx);
  }
  if (meta.del_trx != 0 && oracle_->is_visible(read_view_, meta.del_trx)) {
    return false;
  }
  return oracle_->is_visible(read_view_, meta.ins_trx);
}

Status Scan::refill() {
  std::string error;
  // The parts in ascending document order: each segment, oldest first, with
  // the query terms it holds, then the memtable.
  std::vector<std::pair<const Segment *, Segment::SearchTerm>> segment_terms;
  for (size_t i = 0; i < sources_.size(); i++) {
    for (const auto &[segment, info] : sources_[i].segments) {
      segment_terms.emplace_back(segment.get(),
                                 Segment::SearchTerm{info, &scorers_[i], i});
    }
  }
  std::stable_sort(segment_terms.begin(), segment_terms.end(),
                   [](const auto &a, const auto &b) {
                     return a.first->first() < b.first->first();
                   });
  std::vector<std::unique_ptr<scoring::PostingCursor>> memtable_cursors;
  std::vector<scoring::wand::Term<scoring::PostingCursor>> memtable_terms;
  for (size_t i = 0; i < sources_.size(); i++) {
    if (sources_[i].memtable == nullptr) continue;
    memtable_cursors.push_back(sources_[i].memtable->cursor());
    memtable_terms.push_back(scoring::wand::Term<scoring::PostingCursor>{
        memtable_cursors.back().get(), &scorers_[i], i});
  }

  // One cursor per term a filter leaf stands for. Candidates come in
  // ascending order, so the cursors only move forward.
  std::vector<std::vector<std::unique_ptr<scoring::PostingCursor>>> leaves(
      filter_leaves_.size());
  for (size_t l = 0; l < filter_leaves_.size(); l++) {
    for (const TermSources &t : filter_leaves_[l].terms) {
      for (const auto &[segment, info] : t.segments) {
        leaves[l].push_back(segment->cursor(info, &error));
      }
      if (t.memtable != nullptr) leaves[l].push_back(t.memtable->cursor());
    }
  }
  // The same for the ~ terms.
  std::vector<std::vector<std::unique_ptr<scoring::PostingCursor>>> penalties(
      penalty_sources_.size());
  for (size_t i = 0; i < penalty_sources_.size(); i++) {
    for (const auto &[segment, info] : penalty_sources_[i].segments) {
      penalties[i].push_back(segment->cursor(info, &error));
    }
    if (penalty_sources_[i].memtable != nullptr) {
      penalties[i].push_back(penalty_sources_[i].memtable->cursor());
    }
  }
  // Adds the ~ terms' scores, which are below zero, after the others', in
  // query order, as bm25_distance() adds them.
  const auto penalize = [&](DocId doc, double score) {
    for (size_t i = 0; i < penalties.size(); i++) {
      for (const auto &c : penalties[i]) {
        if (c->doc() < doc) c->advance(doc);
        if (c->doc() == doc) {
          score += penalty_scorers_[i].score(c->tf(), c->norm());
          break;
        }
      }
    }
    return score;
  };

  LeafProbe probe;
  probe.contains = [&leaves](size_t leaf, DocId doc) {
    bool found = false;
    for (const auto &c : leaves[leaf]) {
      if (c->doc() < doc) c->advance(doc);
      if (c->doc() == doc) found = true;
    }
    return found;
  };
  probe.positions = [&leaves](size_t leaf, DocId doc,
                              std::vector<uint32_t> *out) {
    // A prefix leaf has a cursor per term, so its positions interleave.
    for (const auto &c : leaves[leaf]) {
      if (c->doc() < doc) c->advance(doc);
      if (c->doc() == doc && !c->positions(out)) return false;
    }
    std::sort(out->begin(), out->end());
    return true;
  };

  // Visibility reads each document's current state. Skipping what earlier
  // batches returned makes each batch the next best hits: the scores are
  // fixed for the whole scan. The filter is decided only for documents whose
  // score would enter the batch.
  {
    std::shared_lock lock(index_->mutex_);
    const scoring::DocFilter accept = [&](DocId doc,
                                          scoring::DocLocation location) {
      if (returned_.contains(doc)) return false;
      const DocMeta *meta = index_->meta(doc, location);
      if (meta == nullptr || !visible(*meta)) return false;
      if (!filter_) return true;
      index_->filter_candidates_.fetch_add(1, std::memory_order_relaxed);
      if (matches(*filter_, doc, probe)) return true;
      index_->filter_rejected_by_postings_.fetch_add(1,
                                                     std::memory_order_relaxed);
      return false;
    };
    scoring::TopKStats stats;
    scoring::wand::Search search(batch_, sources_.size(), accept, stats);
    if (!penalties.empty()) search.adjust = penalize;
    std::vector<Segment::SearchTerm> part;
    for (size_t i = 0; i < segment_terms.size();) {
      const Segment *segment = segment_terms[i].first;
      part.clear();
      for (; i < segment_terms.size() && segment_terms[i].first == segment;
           i++) {
        part.push_back(segment_terms[i].second);
      }
      segment->search(part, search, &error);
    }
    scoring::wand::search_part(memtable_terms, search);
    hits_ = search.top.take();
  }
  if (!error.empty()) return Status::error(error);
  pos_ = 0;
  exhausted_ = hits_.size() < batch_;
  for (const scoring::ScoredDoc &h : hits_) returned_.insert(h.doc);
  return Status::ok();
}

bool Scan::matches(const FilterNode &node, DocId doc,
                   const LeafProbe &probe) const {
  // A leaf's cursors move only when it is asked about, so skipping a leaf
  // for one document is safe.
  using Kind = query::Node::Kind;
  switch (node.kind) {
    case Kind::kTerm:
      return probe.contains(node.leaf, doc);
    case Kind::kPhrase: {
      // Positions are read only once every word is present. Then, as in
      // query::matches(), each position of the first word is a start, and
      // the other words must sit at their offsets from it.
      for (size_t leaf : node.phrase_leaves) {
        if (!probe.contains(leaf, doc)) return false;
      }
      std::vector<std::vector<uint32_t>> at(node.phrase_leaves.size());
      for (size_t i = 0; i < at.size(); i++) {
        if (!probe.positions(node.phrase_leaves[i], doc, &at[i])) return false;
      }
      if (node.distance > 0) return query::within_distance(at, node.distance);
      for (const uint32_t start : at[0]) {
        bool all = true;
        for (size_t i = 1; i < at.size() && all; i++) {
          all = std::binary_search(at[i].begin(), at[i].end(),
                                   start + node.phrase_offsets[i]);
        }
        if (all) return true;
      }
      return false;
    }
    case Kind::kAnd:
      return std::all_of(
          node.children.begin(), node.children.end(),
          [&](const FilterNode &child) { return matches(child, doc, probe); });
    case Kind::kOr:
      return std::any_of(
          node.children.begin(), node.children.end(),
          [&](const FilterNode &child) { return matches(child, doc, probe); });
    case Kind::kNot:
      return !matches(node.children.front(), doc, probe);
  }
  return false;
}

Status Scan::next(Hit *hit, bool *eof) {
  *eof = true;
  if (!init_error_.is_ok()) return init_error_;
  while (true) {
    if (pos_ >= hits_.size() && !exhausted_) {
      Status s = refill();
      if (!s.is_ok()) return s;
    }
    *eof = pos_ >= hits_.size();
    if (*eof) return Status::ok();
    const scoring::ScoredDoc &h = hits_[pos_++];
    Hit out;
    out.doc = h.doc;
    out.score = h.score;
    bool found;
    Status s =
        index_->describe(h.doc, h.location, &found, &out.pk, &out.ins_trx);
    if (!s.is_ok()) return s;
    // A hit that died and was merged away since this batch was computed is
    // gone for every reader.
    if (!found) continue;
    *hit = std::move(out);
    return Status::ok();
  }
}

Status TextIndex::open(const analysis::Analyzer *analyzer,
                       const IndexOptions &options, Storage *storage,
                       const TrxOracle *oracle,
                       std::unique_ptr<TextIndex> *index) {
  if (!options.bm25.valid()) return Status::error("invalid BM25 parameters");
  if (options.memtable_max_docs == 0) {
    return Status::error("memtable_max_docs must be at least 1");
  }
  if (options.segments_per_level < 2) {
    return Status::error("segments_per_level must be at least 2");
  }
  std::unique_ptr<TextIndex> t(
      new TextIndex(analyzer, options, storage, oracle));
  Status s = t->load();
  if (!s.is_ok()) return s;
  *index = std::move(t);
  return Status::ok();
}

Status TextIndex::load() {
  std::string bytes;
  Status s = storage_->read_manifest(&bytes);
  if (!s.is_ok()) return s;
  if (bytes.empty()) {
    s = storage_->create_blob(&manifest_.log);
    if (!s.is_ok()) return s;
    s = storage_->write_manifest(encode_manifest(manifest_));
    if (!s.is_ok()) return s;
  } else {
    s = decode_manifest(bytes, &manifest_);
    if (!s.is_ok()) return s;
  }

  // Blobs the manifest does not name were left by a spill that a crash
  // interrupted, or replaced by one that finished.
  std::vector<BlobId> blobs;
  s = storage_->list_blobs(&blobs);
  if (!s.is_ok()) return s;
  for (BlobId b : blobs) {
    const bool live =
        b == manifest_.log ||
        std::any_of(manifest_.segments.begin(), manifest_.segments.end(),
                    [b](const Manifest::SegmentEntry &e) {
                      return e.blob == b;
                    });
    if (!live) {
      s = storage_->drop_blob(b);
      if (!s.is_ok()) return s;
    }
  }

  for (const Manifest::SegmentEntry &e : manifest_.segments) {
    std::shared_ptr<Segment> segment;
    s = Segment::open(storage_, e.blob, e.first, e.last, e.docs, &segment);
    if (!s.is_ok()) return s;
    s = segment->for_each_live([&](DocId doc, std::string_view pk) {
      versions_[std::string(pk)].push_back(doc);
    });
    if (!s.is_ok()) return s;
    live_docs_ += segment->live_docs();
    live_length_ += segment->live_length();
    segments_.push_back(std::move(segment));
  }

  mem_base_ = manifest_.memtable_base;
  log_ = std::make_unique<BlobRecordLog>(storage_, manifest_.log);
  return log_->for_each([&](RecordRef ref, std::string_view record_bytes) {
    DocRecord record;
    Status d = decode_doc_record(record_bytes, &record);
    if (!d.is_ok()) return d;
    add_to_memtable(ref, std::move(record));
    return Status::ok();
  });
}

void TextIndex::add_to_memtable(RecordRef ref, DocRecord record) {
  const DocId doc = mem_base_ + mem_docs_.size();
  MemDoc d;
  d.ref = ref;
  d.pk = std::move(record.pk);
  d.meta = DocMeta{record.ins_trx, record.del_trx, record.length, record.dead};
  // A dead version keeps its id, so the memtable's ids stay contiguous, but
  // has no postings.
  if (!record.dead) {
    d.term_ids.reserve(record.terms.size());
    for (RecordTerm &t : record.terms) {
      auto [it, inserted] = term_ids_.try_emplace(
          std::move(t.term), static_cast<uint32_t>(terms_.size()));
      if (inserted) terms_.emplace_back();
      TermState &term = terms_[it->second];
      term.postings.push_back(
          TermState::Entry{doc, static_cast<uint32_t>(t.positions.size()),
                           term.positions.size()});
      term.positions.insert(term.positions.end(), t.positions.begin(),
                            t.positions.end());
      term.live_doc_freq++;
      d.term_ids.push_back(it->second);
    }
    versions_[d.pk].push_back(doc);
    live_docs_++;
    live_length_ += d.meta.length;
  }
  mem_docs_.push_back(std::move(d));
}

const Segment *TextIndex::located(DocId doc,
                                  scoring::DocLocation location) const {
  if (location.owner == nullptr || doc >= mem_base_) return nullptr;
  auto it = std::upper_bound(
      segments_.begin(), segments_.end(), doc,
      [](DocId d, const std::shared_ptr<Segment> &s) {
        return d < s->first();
      });
  if (it == segments_.begin()) return nullptr;
  const Segment *segment = std::prev(it)->get();
  // A segment the scan's cursor read may have been replaced by a merge
  // since; then doc must be looked up in its new segment. The scan keeps
  // the old segment alive, so its address is not reused meanwhile.
  if (segment != location.owner) return nullptr;
  assert(location.local < segment->docs() &&
         segment->id_at(location.local) == doc);
  return segment;
}

const DocMeta *TextIndex::meta(DocId doc,
                               scoring::DocLocation location) const {
  const Segment *segment = located(doc, location);
  if (segment == nullptr) return meta(doc);
  return &segment->meta_at(location.local);
}

Segment *TextIndex::segment_of(DocId doc) const {
  auto it = std::upper_bound(
      segments_.begin(), segments_.end(), doc,
      [](DocId d, const std::shared_ptr<Segment> &s) {
        return d < s->first();
      });
  if (it == segments_.begin()) return nullptr;
  --it;
  return (*it)->contains(doc) ? it->get() : nullptr;
}

const DocMeta *TextIndex::meta(DocId doc) const {
  if (doc >= mem_base_) {
    const DocId i = doc - mem_base_;
    return i < mem_docs_.size() ? &mem_docs_[i].meta : nullptr;
  }
  auto it = std::upper_bound(
      segments_.begin(), segments_.end(), doc,
      [](DocId d, const std::shared_ptr<Segment> &s) {
        return d < s->first();
      });
  if (it == segments_.begin()) return nullptr;
  return (*std::prev(it))->find_meta(doc);
}

template <typename Pred>
DocId TextIndex::find(std::string_view pk, Pred pred) const {
  const auto it = versions_.find(std::string(pk));
  if (it == versions_.end()) return scoring::kNoMoreDocs;
  for (auto d = it->second.rbegin(); d != it->second.rend(); ++d) {
    const DocMeta *m = meta(*d);
    if (m != nullptr && pred(*m)) return *d;
  }
  return scoring::kNoMoreDocs;
}

Status TextIndex::set_del_trx(DocId doc, TrxId trx) {
  if (doc >= mem_base_) {
    MemDoc &d = mem_docs_[doc - mem_base_];
    Status s =
        log_->overwrite(d.ref, kRecordDelTrxOffset, encode_record_trx(trx));
    if (!s.is_ok()) return s;
    d.meta.del_trx = trx;
    return Status::ok();
  }
  return segment_of(doc)->set_del_trx(doc, trx);
}

Status TextIndex::kill(DocId doc, std::string_view pk) {
  uint32_t length;
  if (doc >= mem_base_) {
    MemDoc &d = mem_docs_[doc - mem_base_];
    Status s =
        log_->overwrite(d.ref, kRecordFlagsOffset, encode_record_flags(true));
    if (!s.is_ok()) return s;
    d.meta.dead = true;
    for (uint32_t t : d.term_ids) terms_[t].live_doc_freq--;
    length = d.meta.length;
  } else {
    Segment *segment = segment_of(doc);
    length = segment->meta(doc).length;
    Status s = segment->kill(doc);
    if (!s.is_ok()) return s;
  }
  live_docs_--;
  live_length_ -= length;
  auto it = versions_.find(std::string(pk));
  std::erase(it->second, doc);
  if (it->second.empty()) versions_.erase(it);
  if (doc < mem_base_) drop_if_all_dead_locked(segment_of(doc));
  return Status::ok();
}

void TextIndex::drop_if_all_dead_locked(Segment *segment) {
  if (segment == nullptr || segment->live_docs() > 0) return;
  // A merge in flight replaces it anyway.
  if (std::find(merge_inputs_.begin(), merge_inputs_.end(), segment) !=
      merge_inputs_.end()) {
    return;
  }
  const auto it = std::find_if(
      segments_.begin(), segments_.end(),
      [segment](const auto &s) { return s.get() == segment; });
  const size_t i = static_cast<size_t>(it - segments_.begin());
  Manifest published = manifest_;
  published.segments.erase(published.segments.begin() +
                           static_cast<std::ptrdiff_t>(i));
  // If this fails, the next merge pass removes the segment.
  if (!storage_->write_manifest(encode_manifest(published)).is_ok()) return;
  manifest_ = std::move(published);
  retired_.push_back(std::move(*it));
  segments_.erase(it);
  reclaim_locked();
}

Status TextIndex::insert(std::string_view text, std::string_view pk,
                         TrxId trx) {
  if (trx == 0) return Status::error("transaction id 0 is reserved");
  // Analyzed before taking the latch.
  std::map<std::string, std::vector<uint32_t>, std::less<>> terms;
  uint32_t length = 0;
  analyzer_->analyze(text, [&](const analysis::Token &t) {
    auto it = terms.find(t.term);
    if (it == terms.end()) it = terms.emplace(std::string(t.term), 0).first;
    it->second.push_back(t.position);
    if (length < std::numeric_limits<uint32_t>::max()) length++;
  });
  DocRecord record;
  record.ins_trx = trx;
  record.length = length;
  record.pk = pk;
  record.terms.reserve(terms.size());
  for (auto &[term, positions] : terms) {
    record.terms.push_back(RecordTerm{term, std::move(positions)});
  }
  const std::string bytes = encode_doc_record(record);

  bool spilled = false;
  {
    std::unique_lock lock(mutex_);
    RecordRef ref;
    Status s = log_->append(bytes, &ref);
    if (!s.is_ok()) return s;
    add_to_memtable(ref, std::move(record));
    if (mem_docs_.size() >= options_.memtable_max_docs) {
      // The insert is done either way. A failed spill leaves the memtable
      // as it is, and the next insert tries again.
      spilled = spill_locked().is_ok();
    }
  }
  // Merging happens without the latch; another merge in flight makes this
  // a no-op.
  if (spilled) (void)merge();
  return Status::ok();
}

Status TextIndex::spill() {
  {
    std::unique_lock lock(mutex_);
    Status s = spill_locked();
    if (!s.is_ok()) return s;
  }
  return merge();
}

// The spill takes effect in one manifest write. A crash before it leaves
// the new segment and log unnamed, a crash after it the old log; opening
// the index drops them.
Status TextIndex::spill_locked() {
  if (mem_docs_.empty()) return Status::ok();
  const uint64_t n = mem_docs_.size();

  // Dead documents are left out.
  std::vector<SegmentDoc> docs;
  for (uint64_t i = 0; i < n; i++) {
    const MemDoc &d = mem_docs_[i];
    if (d.meta.dead) continue;
    std::string record_bytes;
    Status s = log_->read(d.ref, &record_bytes);
    if (!s.is_ok()) return s;
    DocRecord record;
    s = decode_doc_record(record_bytes, &record);
    if (!s.is_ok()) return s;
    SegmentDoc sd;
    sd.id = mem_base_ + i;
    sd.meta = d.meta;
    sd.pk = d.pk;
    sd.terms.reserve(record.terms.size());
    for (RecordTerm &t : record.terms) {
      sd.terms.emplace_back(std::move(t.term), std::move(t.positions));
    }
    docs.push_back(std::move(sd));
  }

  std::shared_ptr<Segment> segment;
  if (!docs.empty()) {
    Status s = write_segment(docs, &segment);
    if (!s.is_ok()) return s;
  }
  docs.clear();
  BlobId new_log = 0;
  Status s = storage_->create_blob(&new_log);
  if (!s.is_ok()) {
    if (segment != nullptr) (void)storage_->drop_blob(segment->blob());
    return s;
  }

  Manifest published = manifest_;
  if (segment != nullptr) {
    published.segments.push_back(Manifest::SegmentEntry{
        segment->blob(), segment->first(), segment->last(), segment->docs(),
        0});
  }
  published.log = new_log;
  published.memtable_base = mem_base_ + n;
  s = storage_->write_manifest(encode_manifest(published));
  if (!s.is_ok()) {
    if (segment != nullptr) (void)storage_->drop_blob(segment->blob());
    (void)storage_->drop_blob(new_log);
    return s;
  }

  // The spill has taken effect.
  const BlobId old_log = manifest_.log;
  manifest_ = std::move(published);
  if (segment != nullptr) segments_.push_back(std::move(segment));
  log_ = std::make_unique<BlobRecordLog>(storage_, new_log);
  mem_base_ += n;
  mem_docs_.clear();
  terms_.clear();
  term_ids_.clear();
  // If this fails, the next open drops it.
  (void)storage_->drop_blob(old_log);
  return Status::ok();
}

Status TextIndex::write_segment(const std::vector<SegmentDoc> &docs,
                                std::shared_ptr<Segment> *segment) {
  const std::string bytes = build_segment(docs);
  BlobId blob = 0;
  Status s = storage_->create_blob(&blob);
  if (!s.is_ok()) return s;
  for (size_t at = 0; at < bytes.size(); at += kAppendChunk) {
    s = storage_->append(blob, std::string_view(bytes).substr(at, kAppendChunk));
    if (!s.is_ok()) {
      (void)storage_->drop_blob(blob);
      return s;
    }
  }
  s = Segment::open(storage_, blob, docs.front().id, docs.back().id,
                    docs.size(), segment);
  if (!s.is_ok()) (void)storage_->drop_blob(blob);
  return s;
}

Status TextIndex::merge() {
  while (true) {
    bool merged = false;
    Status s = merge_once(&merged);
    if (!s.is_ok() || !merged) return s;
  }
}

bool TextIndex::pick_merge_locked(size_t *from, size_t *to,
                                  uint32_t *level) const {
  // A segment with at least half its documents dead is rewritten first.
  for (size_t i = 0; i < segments_.size(); i++) {
    if (segments_[i]->live_docs() * 2 <= segments_[i]->docs()) {
      *from = i;
      *to = i + 1;
      *level = manifest_.segments[i].level;
      return true;
    }
  }
  // Then the oldest run of segments_per_level segments at one level.
  const size_t fan = options_.segments_per_level;
  for (size_t i = 0; i + fan <= segments_.size(); i++) {
    const uint32_t l = manifest_.segments[i].level;
    size_t j = i + 1;
    while (j < segments_.size() && j - i < fan &&
           manifest_.segments[j].level == l) {
      j++;
    }
    if (j - i == fan) {
      *from = i;
      *to = j;
      *level = l + 1;
      return true;
    }
  }
  return false;
}

// A merge holds the latch only to pick its inputs and to switch to the
// result. In between it builds the new segment from the inputs' immutable
// postings, keys and texts and from a copy of their document state; DML
// and scans go on. Before switching it applies to the new segment what DML
// changed in the inputs' document state since the copy. Document ids do not
// change, so nothing else needs translating. Like a spill, the merge takes
// effect in one manifest write, and a crash before or after it leaves only
// unnamed blobs behind.
Status TextIndex::merge_once(bool *merged) {
  *merged = false;
  std::vector<std::shared_ptr<Segment>> inputs;
  std::vector<std::vector<DocMeta>> snapshot;
  uint32_t level = 0;
  {
    std::unique_lock lock(mutex_);
    reclaim_locked();
    if (merging_) return Status::ok();
    size_t from;
    size_t to;
    if (!pick_merge_locked(&from, &to, &level)) return Status::ok();
    merging_ = true;
    for (size_t i = from; i < to; i++) {
      inputs.push_back(segments_[i]);
      snapshot.push_back(segments_[i]->metas());
      merge_inputs_.push_back(segments_[i].get());
    }
  }
  // Clears the merge state on every way out.
  struct Done {
    TextIndex *index;
    ~Done() {
      std::unique_lock lock(index->mutex_);
      index->merging_ = false;
      index->merge_inputs_.clear();
    }
  } done{this};

  std::vector<SegmentDoc> docs;
  for (size_t i = 0; i < inputs.size(); i++) {
    Status s = inputs[i]->export_live(snapshot[i], &docs);
    if (!s.is_ok()) return s;
  }
  std::shared_ptr<Segment> segment;
  if (!docs.empty()) {
    Status s = write_segment(docs, &segment);
    if (!s.is_ok()) return s;
  }
  docs.clear();
  if (merge_hook_) merge_hook_();

  std::unique_lock lock(mutex_);
  auto abandon = [&](Status failure) {
    if (segment != nullptr) (void)storage_->drop_blob(segment->blob());
    return failure;
  };
  // Spills only append segments, and only this merge removes inputs, so
  // they are still in place and adjacent.
  const auto first =
      std::find(segments_.begin(), segments_.end(), inputs.front());
  const size_t from = static_cast<size_t>(first - segments_.begin());
  for (size_t i = 0; i < inputs.size(); i++) {
    if (from + i >= segments_.size() || segments_[from + i] != inputs[i]) {
      return abandon(Status::error("merge inputs moved"));
    }
  }
  // Catch up with DML since the copy: documents that died, and delete marks
  // set or cleared. Inserting trx and length never change.
  if (segment != nullptr) {
    for (size_t i = 0; i < inputs.size(); i++) {
      const std::vector<DocMeta> now = inputs[i]->metas();
      for (size_t d = 0; d < now.size(); d++) {
        const DocMeta &was = snapshot[i][d];
        if (was.dead) continue;  // not in the new segment
        const DocId id = inputs[i]->id_at(d);
        Status s;
        if (now[d].dead) {
          s = segment->kill(id);
        } else if (now[d].del_trx != was.del_trx) {
          s = segment->set_del_trx(id, now[d].del_trx);
        }
        if (!s.is_ok()) return abandon(s);
      }
    }
  }

  Manifest published = manifest_;
  const auto entries =
      published.segments.begin() + static_cast<std::ptrdiff_t>(from);
  published.segments.erase(
      entries, entries + static_cast<std::ptrdiff_t>(inputs.size()));
  if (segment != nullptr) {
    published.segments.insert(
        published.segments.begin() + static_cast<std::ptrdiff_t>(from),
        Manifest::SegmentEntry{segment->blob(), segment->first(),
                               segment->last(), segment->docs(), level});
  }
  Status s = storage_->write_manifest(encode_manifest(published));
  if (!s.is_ok()) return abandon(s);

  // The merge has taken effect. Scans that hold the old segments keep
  // reading them; their blobs go when the last scan is done.
  manifest_ = std::move(published);
  const auto old_first = segments_.begin() + static_cast<std::ptrdiff_t>(from);
  segments_.erase(old_first,
                  old_first + static_cast<std::ptrdiff_t>(inputs.size()));
  if (segment != nullptr) {
    segments_.insert(segments_.begin() + static_cast<std::ptrdiff_t>(from),
                     std::move(segment));
  }
  for (auto &input : inputs) retired_.push_back(std::move(input));
  inputs.clear();
  reclaim_locked();
  *merged = true;
  return Status::ok();
}

void TextIndex::reclaim_locked() {
  // Scans copy segments only from segments_, so a retired segment that
  // nothing else holds stays unused. If a drop fails, the next open drops
  // the blob.
  std::erase_if(retired_, [this](const std::shared_ptr<Segment> &segment) {
    if (segment.use_count() > 1) return false;
    (void)storage_->drop_blob(segment->blob());
    return true;
  });
}

Status TextIndex::mark_delete(std::string_view pk, TrxId trx,
                              bool delete_mark) {
  if (trx == 0) return Status::error("transaction id 0 is reserved");
  std::unique_lock lock(mutex_);
  if (delete_mark) {
    // A row has one version with no delete mark: its current one.
    const DocId doc =
        find(pk, [](const DocMeta &m) { return m.del_trx == 0; });
    if (doc == scoring::kNoMoreDocs) {
      return Status::error("no current version of the row to delete-mark");
    }
    return set_del_trx(doc, trx);
  }

  // Rollback of trx's delete mark. Undo runs newest change first, so it must
  // clear the mark trx set last. When trx marked several versions of the row,
  // a version trx inserted itself was marked after the older one (the older
  // one had to be marked before trx could insert the row again), so it is
  // preferred. Rollback cannot fail, so a missing version is not an error.
  DocId doc = find(pk, [trx](const DocMeta &m) {
    return m.ins_trx == trx && m.del_trx == trx;
  });
  if (doc == scoring::kNoMoreDocs) {
    doc = find(pk, [trx](const DocMeta &m) { return m.del_trx == trx; });
  }
  if (doc == scoring::kNoMoreDocs) return Status::ok();
  return set_del_trx(doc, 0);
}

Status TextIndex::purge(std::string_view pk, TrxId trx,
                        const TrxOracle &oracle) {
  if (trx == 0) return Status::error("transaction id 0 is reserved");
  // The server calls purge to roll back trx's insert while trx is active,
  // and to remove the version that the committed trx delete-marked. A row
  // that trx deleted and inserted again has a version of each kind, so the
  // transaction state decides which is meant. Asked before taking the
  // latch.
  const bool rolling_back = oracle.is_active(trx);

  std::unique_lock lock(mutex_);
  const DocId doc =
      rolling_back ? find(pk,
                          [trx](const DocMeta &m) {
                            return m.ins_trx == trx && m.del_trx == 0;
                          })
                   : find(pk, [trx](const DocMeta &m) {
                       return m.del_trx == trx;
                     });
  // Already removed: purge can run again for the same record after a
  // restart.
  if (doc == scoring::kNoMoreDocs) return Status::ok();
  return kill(doc, pk);
}

uint64_t TextIndex::doc_freq_locked(std::string_view term) const {
  uint64_t df = 0;
  for (const auto &segment : segments_) {
    bool found;
    TermInfo info;
    if (segment->lookup(term, &found, &info).is_ok() && found) {
      df += info.doc_freq;
    }
  }
  const auto it = term_ids_.find(std::string(term));
  if (it != term_ids_.end()) df += terms_[it->second].live_doc_freq;
  return df;
}

Status TextIndex::term_sources_locked(std::string_view term,
                                      bool with_positions,
                                      Scan::TermSources *out,
                                      uint64_t *df) const {
  *df = 0;
  for (const auto &segment : segments_) {
    bool found;
    TermInfo info;
    Status s = segment->lookup(term, &found, &info);
    if (!s.is_ok()) return s;
    if (!found) continue;
    *df += info.doc_freq;
    out->segments.emplace_back(segment, info);
  }
  const auto it = term_ids_.find(std::string(term));
  if (it != term_ids_.end()) {
    const TermState &state = terms_[it->second];
    *df += state.live_doc_freq;
    if (!with_positions) {
      if (state.live_doc_freq > 0) out->memtable = scan_postings_locked(state);
      return Status::ok();
    }
    std::vector<scoring::Posting> postings;
    std::vector<std::vector<uint32_t>> positions;
    postings.reserve(state.live_doc_freq);
    for (const TermState::Entry &e : state.postings) {
      const DocMeta &m = mem_docs_[e.doc - mem_base_].meta;
      if (m.dead) continue;
      postings.push_back(
          scoring::Posting{e.doc, e.tf, scoring::encode_length(m.length)});
      if (with_positions) {
        const auto first = state.positions.begin() +
                           static_cast<std::ptrdiff_t>(e.first_position);
        positions.emplace_back(first, first + e.tf);
      }
    }
    if (!postings.empty()) {
      out->memtable = std::make_shared<const scoring::MemoryPostings>(
          std::move(postings), std::move(positions));
    }
  }
  return Status::ok();
}

std::shared_ptr<const scoring::MemoryPostings> TextIndex::scan_postings_locked(
    const TermState &state) const {
  std::lock_guard guard(scan_postings_mutex_);
  if (state.scan_postings != nullptr &&
      state.scan_postings->size() == state.postings.size()) {
    return state.scan_postings;
  }
  std::vector<scoring::Posting> postings;
  postings.reserve(state.postings.size());
  for (const TermState::Entry &e : state.postings) {
    const DocMeta &m = mem_docs_[e.doc - mem_base_].meta;
    postings.push_back(
        scoring::Posting{e.doc, e.tf, scoring::encode_length(m.length)});
  }
  state.scan_postings =
      std::make_shared<const scoring::MemoryPostings>(std::move(postings));
  return state.scan_postings;
}

Status TextIndex::filter_leaf_locked(const std::string &term, bool prefix,
                                     bool with_positions,
                                     Scan::FilterLeaf *out) const {
  uint64_t df;
  if (!prefix) {
    Scan::TermSources sources;
    Status s = term_sources_locked(term, with_positions, &sources, &df);
    if (!s.is_ok()) return s;
    out->terms.push_back(std::move(sources));
    return Status::ok();
  }
  // Every term with the prefix, from the segments' dictionaries and the
  // memtable.
  std::set<std::string, std::less<>> terms;
  for (const auto &segment : segments_) {
    Status s = segment->lookup_prefix(
        term, [&](std::string_view t, const TermInfo &) {
          terms.emplace(t);
        });
    if (!s.is_ok()) return s;
  }
  for (const auto &[t, id] : term_ids_) {
    if (t.starts_with(term)) terms.insert(t);
  }
  for (const std::string &t : terms) {
    Scan::TermSources sources;
    Status s = term_sources_locked(t, with_positions, &sources, &df);
    if (!s.is_ok()) return s;
    out->terms.push_back(std::move(sources));
  }
  return Status::ok();
}

Status TextIndex::compile_filter_locked(const query::Node &node, Scan *scan,
                                        Scan::FilterNode *out) const {
  out->kind = node.kind;
  switch (node.kind) {
    case query::Node::Kind::kTerm: {
      out->leaf = scan->filter_leaves_.size();
      scan->filter_leaves_.emplace_back();
      return filter_leaf_locked(node.term, node.prefix,
                                /*with_positions=*/false,
                                &scan->filter_leaves_.back());
    }
    case query::Node::Kind::kPhrase:
      out->distance = node.distance;
      for (const query::PhraseTerm &pt : node.phrase) {
        out->phrase_leaves.push_back(scan->filter_leaves_.size());
        out->phrase_offsets.push_back(pt.offset);
        scan->filter_leaves_.emplace_back();
        Status s = filter_leaf_locked(pt.term, pt.prefix,
                                      /*with_positions=*/true,
                                      &scan->filter_leaves_.back());
        if (!s.is_ok()) return s;
      }
      return Status::ok();
    case query::Node::Kind::kAnd:
    case query::Node::Kind::kOr:
    case query::Node::Kind::kNot:
      for (const query::Node &child : node.children) {
        out->children.emplace_back();
        Status s = compile_filter_locked(child, scan, &out->children.back());
        if (!s.is_ok()) return s;
      }
      return Status::ok();
  }
  return Status::error("unknown filter node");
}

Status TextIndex::fuzzy_terms_locked(
    const std::string &term, uint32_t max_edits,
    std::vector<std::pair<std::string, uint32_t>> *out) const {
  size_t first = 0;
  analysis::decode_utf8(term, &first);
  const std::string_view prefix = std::string_view(term).substr(0, first);
  std::set<std::pair<uint32_t, std::string>> found;
  // Every term with the first character is a candidate. Most differ too
  // much in length, which is cheap to see, to need the edit distance.
  const size_t length = analysis::count_code_points(term);
  auto consider = [&](std::string_view t) {
    if (t == term) return;
    const size_t n = analysis::count_code_points(t);
    if ((n > length ? n - length : length - n) > max_edits) return;
    const uint32_t edits = query::edit_distance(term, t, max_edits);
    if (edits <= max_edits) found.emplace(edits, std::string(t));
  };
  for (const auto &segment : segments_) {
    Status s = segment->lookup_prefix(
        prefix, [&](std::string_view t, const TermInfo &) { consider(t); });
    if (!s.is_ok()) return s;
  }
  for (const auto &[t, id] : term_ids_) {
    if (t.starts_with(prefix)) consider(t);
  }
  for (const auto &[edits, t] : found) {
    if (out->size() == kMaxFuzzyTerms) break;
    out->emplace_back(t, edits);
  }
  return Status::ok();
}

Status TextIndex::prefix_terms_locked(const std::string &prefix,
                                      std::vector<std::string> *out) const {
  std::set<std::string, std::less<>> terms;
  for (const auto &segment : segments_) {
    Status s = segment->lookup_prefix(
        prefix,
        [&](std::string_view t, const TermInfo &) { terms.emplace(t); });
    if (!s.is_ok()) return s;
  }
  for (const auto &[t, id] : term_ids_) {
    if (t.starts_with(prefix)) terms.insert(t);
  }
  if (terms.size() > kMaxPrefixTerms) {
    return Status::error(prefix + "* matches more than " +
                         std::to_string(kMaxPrefixTerms) +
                         " words of the index; use a longer prefix");
  }
  out->assign(terms.begin(), terms.end());
  return Status::ok();
}

std::unique_ptr<Scan> TextIndex::scan(std::string_view query_text,
                                      ReadView read_view,
                                      const TrxOracle &oracle, size_t batch,
                                      const query::BooleanQuery *filter,
                                      bool operators) const {
  using query::RankedNode;
  std::unique_ptr<Scan> scan(
      new Scan(this, &oracle, read_view, std::max<size_t>(batch, 1)));
  const RankedNode root =
      query::parse_ranked(*analyzer_, query_text, operators);

  std::shared_lock lock(mutex_);
  scan->stats_ = scoring::CollectionStats{live_docs_, live_length_};

  // The terms to score, in query order: those above zero rank documents,
  // those below zero (~) lower their scores. A word that occurs twice
  // counts twice, as in MySQL and Lucene.
  struct Scored {
    std::string term;
    double weight;
    uint64_t df;
    Scan::TermSources sources;
    bool exact;  // a word itself, which a repeat of it merges into
  };
  std::vector<Scored> positive;
  std::vector<Scored> negative;
  auto add_scored = [&](Scored s) {
    std::vector<Scored> &list = s.weight < 0 ? negative : positive;
    if (s.exact) {
      for (Scored &e : list) {
        if (e.exact && e.term == s.term) {
          e.weight += s.weight;
          return;
        }
      }
    }
    list.push_back(std::move(s));
  };

  // What a document must match for node, and its terms to score, with
  // weights multiplied by factor. A - part is matched, not scored.
  Status status;
  std::function<query::Node(const RankedNode &, double, bool)> visit =
      [&](const RankedNode &node, double factor, bool scored) -> query::Node {
    const double weight = factor * node.weight;
    scored = scored && node.presence != RankedNode::Presence::kExcluded;
    switch (node.kind) {
      case RankedNode::Kind::kWord: {
        const query::RankedWord &word = node.word;
        // The terms the word stands for, with their similarity to it.
        std::vector<std::pair<std::string, double>> members;
        if (word.prefix && !scored) {
          // A - prefix only matches, and the filter reads every word with
          // the prefix itself, so it has no limit.
          query::Node n = term_node(word.term);
          n.prefix = true;
          return n;
        }
        if (word.prefix) {
          std::vector<std::string> terms;
          if (status.is_ok()) status = prefix_terms_locked(word.term, &terms);
          for (std::string &t : terms) members.emplace_back(std::move(t), 1.0);
        } else {
          members.emplace_back(word.term, 1.0);
          if (word.max_edits > 0 && status.is_ok()) {
            std::vector<std::pair<std::string, uint32_t>> near;
            status = fuzzy_terms_locked(word.term, word.max_edits, &near);
            // As in Lucene's FuzzyQuery: 1 - edits / the shorter length.
            const size_t length = analysis::count_code_points(word.term);
            for (auto &[t, edits] : near) {
              const size_t shorter =
                  std::min(length, analysis::count_code_points(t));
              if (edits >= shorter) continue;
              members.emplace_back(std::move(t),
                                   1.0 - static_cast<double>(edits) /
                                             static_cast<double>(shorter));
            }
          }
        }
        std::vector<query::Node> match;
        if (scored) {
          std::vector<Scan::TermSources> sources(members.size());
          std::vector<uint64_t> dfs(members.size(), 0);
          uint64_t most = 0;
          for (size_t i = 0; i < members.size() && status.is_ok(); i++) {
            status = term_sources_locked(members[i].first, false, &sources[i],
                                         &dfs[i]);
            most = std::max(most, dfs[i]);
          }
          // The words a fuzzy word finds share its largest document
          // frequency, as Lucene's fuzzy query blends them, so a rare
          // misspelling does not score above the word itself. A prefix's
          // words count as themselves, as in MySQL.
          const bool fuzzy = word.max_edits > 0;
          for (size_t i = 0; i < members.size(); i++) {
            add_scored(Scored{members[i].first, weight * members[i].second,
                              fuzzy ? most : dfs[i], std::move(sources[i]),
                              !fuzzy && !word.prefix});
          }
        }
        for (auto &m : members) match.push_back(term_node(std::move(m.first)));
        return any_of(std::move(match));
      }
      case RankedNode::Kind::kPhrase: {
        if (scored) {
          for (const query::PhraseTerm &pt : node.phrase) {
            Scored s{pt.term, weight, 0, {}, true};
            if (status.is_ok()) {
              status = term_sources_locked(pt.term, false, &s.sources, &s.df);
            }
            add_scored(std::move(s));
          }
        }
        query::Node n;
        n.kind = query::Node::Kind::kPhrase;
        n.phrase = node.phrase;
        n.distance = node.distance;
        return n;
      }
      case RankedNode::Kind::kGroup:
        break;
    }
    // A group matches as MySQL's Boolean mode does: all its + parts, none
    // of its - parts, and one of its other parts if it has no + part. A ~
    // part does not make a document match.
    std::vector<query::Node> required;
    std::vector<query::Node> excluded;
    std::vector<query::Node> optional;
    for (const RankedNode &child : node.children) {
      query::Node m = visit(child, weight, scored);
      switch (child.presence) {
        case RankedNode::Presence::kRequired:
          required.push_back(std::move(m));
          break;
        case RankedNode::Presence::kExcluded:
          excluded.push_back(std::move(m));
          break;
        case RankedNode::Presence::kOptional:
          if (child.weight > 0) optional.push_back(std::move(m));
      }
    }
    std::vector<query::Node> parts = std::move(required);
    if (parts.empty()) parts.push_back(any_of(std::move(optional)));
    if (!excluded.empty()) {
      query::Node n;
      n.kind = query::Node::Kind::kNot;
      n.children.push_back(any_of(std::move(excluded)));
      parts.push_back(std::move(n));
    }
    return all_of(std::move(parts));
  };
  query::Node match = visit(root, 1.0, true);
  if (!status.is_ok()) {
    scan->init_error_ = status;
    return scan;
  }

  // The ranked scan finds the documents with a scored word above zero. Only
  // a query with more than optional words needs its match as a filter.
  const bool needs_match = std::any_of(
      root.children.begin(), root.children.end(), [](const RankedNode &c) {
        return c.presence != RankedNode::Presence::kOptional ||
               c.kind != RankedNode::Kind::kWord;
      });
  for (Scored &s : positive) {
    scan->terms_.push_back(query::QueryTerm{s.term, s.weight});
    scan->doc_freq_.push_back(s.df);
    if (s.sources.segments.empty() && s.sources.memtable == nullptr) continue;
    scan->scorers_.emplace_back(options_.bm25, scan->stats_, s.df, s.weight);
    scan->sources_.push_back(std::move(s.sources));
  }
  for (Scored &s : negative) {
    scan->terms_.push_back(query::QueryTerm{s.term, s.weight});
    scan->doc_freq_.push_back(s.df);
    if (s.sources.segments.empty() && s.sources.memtable == nullptr) continue;
    scan->penalty_scorers_.emplace_back(options_.bm25, scan->stats_, s.df,
                                        s.weight);
    scan->penalty_sources_.push_back(std::move(s.sources));
  }

  // The filter, and the query's match, both of which a document must pass.
  if (filter != nullptr || needs_match) {
    scan->filter_.emplace();
    std::vector<query::Node> parts;
    if (filter != nullptr) {
      if (filter->empty()) {
        // No terms left (only stopwords): an OR of nothing, which matches
        // nothing.
        scan->filter_->kind = query::Node::Kind::kOr;
        return scan;
      }
      parts.push_back(filter->root());
    }
    if (needs_match) parts.push_back(std::move(match));
    const query::Node all = all_of(std::move(parts));
    Status s = compile_filter_locked(all, scan.get(), &*scan->filter_);
    if (!s.is_ok()) scan->init_error_ = s;
  }
  return scan;
}

Status TextIndex::describe(DocId doc, scoring::DocLocation location,
                           bool *found, std::string *pk,
                           TrxId *ins_trx) const {
  std::shared_lock lock(mutex_);
  if (const Segment *segment = located(doc, location)) {
    *found = true;
    *ins_trx = segment->meta_at(location.local).ins_trx;
    return segment->read_pk_at(location.local, pk);
  }
  const DocMeta *m = meta(doc);
  *found = m != nullptr;
  if (m == nullptr) return Status::ok();
  *ins_trx = m->ins_trx;
  if (doc >= mem_base_) {
    *pk = mem_docs_[doc - mem_base_].pk;
    return Status::ok();
  }
  return segment_of(doc)->read_pk(doc, pk);
}

bool TextIndex::validate(const Hit &hit, TrxId row_trx) const {
  std::shared_lock lock(mutex_);
  const DocMeta *m = meta(hit.doc);
  return m != nullptr && !m->dead && m->del_trx == 0 &&
         m->ins_trx == row_trx;
}

scoring::CollectionStats TextIndex::stats() const {
  std::shared_lock lock(mutex_);
  return scoring::CollectionStats{live_docs_, live_length_};
}

uint64_t TextIndex::doc_freq(std::string_view term) const {
  std::shared_lock lock(mutex_);
  return doc_freq_locked(term);
}

size_t TextIndex::live_versions() const {
  std::shared_lock lock(mutex_);
  return live_docs_;
}

size_t TextIndex::segment_count() const {
  std::shared_lock lock(mutex_);
  return segments_.size();
}

IndexStatus TextIndex::status() const {
  std::shared_lock lock(mutex_);
  IndexStatus out{mem_docs_.size(), live_docs_, live_length_, {}, {}};
  out.filter.candidates = filter_candidates_.load(std::memory_order_relaxed);
  out.filter.rejected_by_postings =
      filter_rejected_by_postings_.load(std::memory_order_relaxed);
  for (size_t i = 0; i < segments_.size(); i++) {
    out.segments.push_back(SegmentStatus{manifest_.segments[i].level,
                                         segments_[i]->docs(),
                                         segments_[i]->live_docs()});
  }
  return out;
}

std::vector<uint32_t> TextIndex::segment_levels() const {
  std::shared_lock lock(mutex_);
  std::vector<uint32_t> levels;
  for (const auto &e : manifest_.segments) levels.push_back(e.level);
  return levels;
}

size_t TextIndex::memtable_docs() const {
  std::shared_lock lock(mutex_);
  return mem_docs_.size();
}

}  // namespace vts::index
