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

#include "index/segment.h"

#include <algorithm>
#include <array>
#include <limits>
#include <map>

#include "index/bytes.h"
#include "index/doc_record.h"
#include "scoring/bm25.h"

namespace vts::index {
namespace {

// Header:
//   [0] magic u32  [4] version u8  [8] first id u64  [16] docs u64
//   [24] terms u64  [32] doc state  [40] pk offsets  [48] text offsets
//   [56] dictionary  [64] sparse index  [72] sparse entries u64
//   [80] end of the segment u64  [88] ids
constexpr uint32_t kMagic = 0x47535456;  // "VTSG"
constexpr uint8_t kVersion = 4;
constexpr size_t kHeaderSize = 88;
constexpr size_t kMetaSize = 17;  // flags, inserting trx, deleting trx
constexpr size_t kSkipSize = 26;  // see Skip

static_assert(kRecordFlagsOffset == 0 && kRecordDelTrxOffset == 9,
              "doc state uses the document record header layout");

struct Skip {
  uint64_t data;        // offset of the block's bytes
  uint32_t length;      // their size
  uint32_t pos_length;  // size of the positions that follow them
  uint32_t last;     // last local id in the block
  uint32_t max_tf;
  uint8_t min_norm;
  uint8_t count;     // documents in the block, 1 .. kBlockSize
};

// A cache entry's hash table node and bucket, beyond the key and value.
constexpr size_t kCacheNodeBytes = 48;

// Heap bytes a std::string holding text adds beyond sizeof(std::string): none
// when the text fits in the string object itself (the short string buffer).
size_t string_heap_bytes(std::string_view text) {
  static const size_t inline_capacity = std::string().capacity();
  return text.size() > inline_capacity ? text.size() + 1 : 0;
}

void put_skip(std::string *out, const Skip &s) {
  bytes::put_u64(out, s.data);
  bytes::put_u32(out, s.length);
  bytes::put_u32(out, s.pos_length);
  bytes::put_u32(out, s.last);
  bytes::put_u32(out, s.max_tf);
  bytes::put_u8(out, s.min_norm);
  bytes::put_u8(out, s.count);
}

Skip get_skip(const char *p) {
  Skip s;
  s.data = bytes::get_u64(p);
  s.length = bytes::get_u32(p + 8);
  s.pos_length = bytes::get_u32(p + 12);
  s.last = bytes::get_u32(p + 16);
  s.max_tf = bytes::get_u32(p + 20);
  s.min_norm = static_cast<uint8_t>(p[24]);
  s.count = static_cast<uint8_t>(p[25]);
  return s;
}

Status corrupt(const char *what) {
  return Status::error(std::string("text index segment is corrupt: ") + what);
}

void put_meta(std::string *out, const DocMeta &m) {
  bytes::put_u8(out, m.dead ? kRecordDead : 0);
  bytes::put_u64(out, m.ins_trx);
  bytes::put_u64(out, m.del_trx);
}

// Writes an offset table for values, followed by the values.
void put_strings(std::string *out, const std::vector<const std::string *> &v) {
  uint64_t at = out->size() + 8 * (v.size() + 1);
  for (const std::string *s : v) {
    bytes::put_u64(out, at);
    at += s->size();
  }
  bytes::put_u64(out, at);
  for (const std::string *s : v) out->append(*s);
}

}  // namespace

std::string build_segment(const std::vector<SegmentDoc> &docs) {
  const uint64_t n = docs.size();
  std::string out(kHeaderSize, '\0');

  const uint64_t meta_offset = out.size();
  for (const SegmentDoc &d : docs) put_meta(&out, d.meta);
  for (const SegmentDoc &d : docs) bytes::put_u32(&out, d.meta.length);
  const uint64_t ids_offset = out.size();
  for (const SegmentDoc &d : docs) bytes::put_u64(&out, d.id);

  std::vector<const std::string *> pks;
  for (const SegmentDoc &d : docs)
    pks.push_back(&d.pk);
  const uint64_t pk_offsets = out.size();
  put_strings(&out, pks);

  // Invert the live documents.
  std::map<std::string_view,
           std::vector<std::pair<uint32_t, const std::vector<uint32_t> *>>>
      inverted;
  for (uint64_t i = 0; i < n; i++) {
    if (docs[i].meta.dead) continue;
    for (const auto &[term, positions] : docs[i].terms) {
      inverted[term].emplace_back(static_cast<uint32_t>(i), &positions);
    }
  }

  struct DictEntry {
    std::string_view term;
    uint64_t doc_freq;
    uint32_t blocks;
    uint64_t postings;
  };
  std::vector<DictEntry> dict;
  dict.reserve(inverted.size());
  for (const auto &[term, postings] : inverted) {
    std::vector<Skip> skips;
    std::string data;
    uint32_t prev = 0;
    for (size_t start = 0; start < postings.size(); start += kBlockSize) {
      const size_t end = std::min(postings.size(), start + kBlockSize);
      Skip s{};
      s.data = data.size();  // relative for now
      s.min_norm = 255;
      std::string positions;
      for (size_t j = start; j < end; j++) {
        const auto [local, pos] = postings[j];
        const auto tf = static_cast<uint32_t>(pos->size());
        bytes::put_varint(&data, local - prev);
        bytes::put_varint(&data, tf);
        prev = local;
        s.max_tf = std::max(s.max_tf, tf);
        s.min_norm = std::min(
            s.min_norm, scoring::encode_length(docs[local].meta.length));
        uint32_t last_position = 0;
        for (const uint32_t p : *pos) {
          bytes::put_varint(&positions, p - last_position);
          last_position = p;
        }
      }
      s.length = static_cast<uint32_t>(data.size() - s.data);
      s.pos_length = static_cast<uint32_t>(positions.size());
      data.append(positions);
      s.last = prev;
      s.count = static_cast<uint8_t>(end - start);
      skips.push_back(s);
    }
    const uint64_t postings_offset = out.size();
    const uint64_t data_offset = postings_offset + kSkipSize * skips.size();
    for (Skip &s : skips) {
      s.data += data_offset;
      put_skip(&out, s);
    }
    out.append(data);
    dict.push_back(DictEntry{term, postings.size(),
                             static_cast<uint32_t>(skips.size()),
                             postings_offset});
  }

  const uint64_t dict_offset = out.size();
  std::vector<std::pair<std::string_view, uint64_t>> sparse;
  for (size_t i = 0; i < dict.size(); i++) {
    if (i % kSparseEvery == 0) sparse.emplace_back(dict[i].term, out.size());
    bytes::put_u16(&out, static_cast<uint16_t>(dict[i].term.size()));
    out.append(dict[i].term);
    bytes::put_u64(&out, dict[i].doc_freq);
    bytes::put_u32(&out, dict[i].blocks);
    bytes::put_u64(&out, dict[i].postings);
  }
  const uint64_t sparse_offset = out.size();
  for (const auto &[term, offset] : sparse) {
    bytes::put_u16(&out, static_cast<uint16_t>(term.size()));
    out.append(term);
    bytes::put_u64(&out, offset);
  }
  const uint64_t end = out.size();

  std::string header;
  bytes::put_u32(&header, kMagic);
  bytes::put_u8(&header, kVersion);
  header.append(3, '\0');
  bytes::put_u64(&header, n == 0 ? 0 : docs.front().id);
  bytes::put_u64(&header, n);
  bytes::put_u64(&header, dict.size());
  bytes::put_u64(&header, meta_offset);
  bytes::put_u64(&header, pk_offsets);
  bytes::put_u64(&header, dict_offset);
  bytes::put_u64(&header, sparse_offset);
  bytes::put_u64(&header, sparse.size());
  bytes::put_u64(&header, end);
  bytes::put_u64(&header, ids_offset);
  out.replace(0, kHeaderSize, header);
  return out;
}

Status Segment::open(Storage *storage, BlobId blob, DocId first, DocId last,
                     uint64_t docs, std::shared_ptr<Segment> *segment) {
  std::shared_ptr<Segment> seg(new Segment());
  seg->storage_ = storage;
  seg->blob_ = blob;

  uint64_t size;
  Status s = storage->size(blob, &size);
  if (!s.is_ok()) return s;
  if (size < kHeaderSize) return corrupt("too short");
  std::string header;
  s = storage->read(blob, 0, kHeaderSize, &header);
  if (!s.is_ok()) return s;
  const char *h = header.data();
  if (bytes::get_u32(h) != kMagic) return corrupt("bad magic");
  if (const uint8_t version = static_cast<uint8_t>(h[4]); version != kVersion) {
    return Status::error("text index segment has format version " +
                         std::to_string(version) + ", this build reads " +
                         std::to_string(kVersion) +
                         ": drop the index and create it again");
  }
  const DocId first_id = bytes::get_u64(h + 8);
  const uint64_t n = bytes::get_u64(h + 16);
  seg->meta_offset_ = bytes::get_u64(h + 32);
  seg->pk_offsets_ = bytes::get_u64(h + 40);
  seg->dict_offset_ = bytes::get_u64(h + 48);
  seg->sparse_offset_ = bytes::get_u64(h + 56);
  const uint64_t sparse_count = bytes::get_u64(h + 64);
  const uint64_t end = bytes::get_u64(h + 72);
  const uint64_t ids_offset = bytes::get_u64(h + 80);
  if (n == 0 || n != docs || first_id != first) {
    return corrupt("documents differ from the manifest");
  }
  if (end != size || seg->meta_offset_ != kHeaderSize ||
      n > (size - kHeaderSize) / (kMetaSize + 4 + 8) ||
      ids_offset != seg->meta_offset_ + n * (kMetaSize + 4) ||
      seg->pk_offsets_ != ids_offset + 8 * n ||
      seg->dict_offset_ < seg->pk_offsets_ ||
      seg->sparse_offset_ < seg->dict_offset_ || seg->sparse_offset_ > end) {
    return corrupt("bad section offsets");
  }

  std::string state;
  s = storage->read(blob, seg->meta_offset_, n * (kMetaSize + 4 + 8), &state);
  if (!s.is_ok()) return s;
  seg->ids_.resize(n);
  seg->metas_.resize(n);
  seg->norms_.resize(n);
  for (uint64_t i = 0; i < n; i++) {
    const char *m = state.data() + i * kMetaSize;
    const uint8_t flags = static_cast<uint8_t>(m[0]);
    if ((flags & ~kRecordDead) != 0) return corrupt("unknown flags");
    DocMeta &meta = seg->metas_[i];
    meta.dead = (flags & kRecordDead) != 0;
    meta.ins_trx = bytes::get_u64(m + 1);
    meta.del_trx = bytes::get_u64(m + 9);
    meta.length = bytes::get_u32(state.data() + n * kMetaSize + 4 * i);
    seg->norms_[i] = scoring::encode_length(meta.length);
    seg->ids_[i] = bytes::get_u64(state.data() + n * (kMetaSize + 4) + 8 * i);
    if (i > 0 && seg->ids_[i] <= seg->ids_[i - 1]) {
      return corrupt("document ids out of order");
    }
    if (!meta.dead) {
      seg->live_docs_++;
      seg->live_length_ += meta.length;
    }
  }
  if (seg->ids_.back() != last) return corrupt("last id differs from the manifest");

  std::string sparse;
  s = storage->read(blob, seg->sparse_offset_, end - seg->sparse_offset_,
                    &sparse);
  if (!s.is_ok()) return s;
  bytes::Reader r(sparse);
  for (uint64_t i = 0; i < sparse_count; i++) {
    uint16_t len;
    std::string_view term;
    uint64_t offset;
    if (!r.u16(&len) || !r.bytes(len, &term) || !r.u64(&offset) ||
        offset < seg->dict_offset_ || offset >= seg->sparse_offset_) {
      return corrupt("bad sparse index");
    }
    if (!seg->sparse_.empty() && !(seg->sparse_.back().first < term)) {
      return corrupt("sparse index out of order");
    }
    seg->sparse_.emplace_back(std::string(term), offset);
  }
  if (!r.empty()) return corrupt("trailing bytes after the sparse index");
  *segment = std::move(seg);
  return Status::ok();
}

size_t Segment::lower_local(DocId doc) const {
  return static_cast<size_t>(std::lower_bound(ids_.begin(), ids_.end(), doc) -
                             ids_.begin());
}

bool Segment::contains(DocId doc) const {
  const size_t i = lower_local(doc);
  return i < ids_.size() && ids_[i] == doc;
}

const DocMeta *Segment::find_meta(DocId doc) const {
  const size_t i = lower_local(doc);
  return i < ids_.size() && ids_[i] == doc ? &metas_[i] : nullptr;
}

size_t Segment::local(DocId doc) const { return lower_local(doc); }

Status Segment::set_del_trx(DocId doc, TrxId trx) {
  const size_t i = local(doc);
  const uint64_t at = meta_offset_ + i * kMetaSize + kRecordDelTrxOffset;
  Status s = storage_->overwrite(blob_, at, encode_record_trx(trx));
  if (!s.is_ok()) return s;
  metas_[i].del_trx = trx;
  return Status::ok();
}

Status Segment::kill(DocId doc) {
  const size_t i = local(doc);
  DocMeta &meta = metas_[i];
  if (meta.dead) return Status::ok();
  const uint64_t at = meta_offset_ + i * kMetaSize + kRecordFlagsOffset;
  Status s = storage_->overwrite(blob_, at, encode_record_flags(true));
  if (!s.is_ok()) return s;
  meta.dead = true;
  live_docs_--;
  live_length_ -= meta.length;
  return Status::ok();
}

Status Segment::read_string(uint64_t offsets, size_t i,
                            std::string *out) const {
  std::string range;
  Status s = storage_->read(blob_, offsets + 8 * i, 16, &range);
  if (!s.is_ok()) return s;
  const uint64_t from = bytes::get_u64(range.data());
  const uint64_t to = bytes::get_u64(range.data() + 8);
  if (to < from) return corrupt("bad string offsets");
  return storage_->read(blob_, from, to - from, out);
}

Status Segment::read_pk(DocId doc, std::string *pk) const {
  return read_string(pk_offsets_, local(doc), pk);
}

Status Segment::for_each_live(
    analysis::FunctionRef<void(DocId, std::string_view)> visit) const {
  const uint64_t n = ids_.size();
  std::string table;
  Status s = storage_->read(blob_, pk_offsets_, 8 * (n + 1), &table);
  if (!s.is_ok()) return s;
  const uint64_t first = bytes::get_u64(table.data());
  const uint64_t last = bytes::get_u64(table.data() + 8 * n);
  if (last < first) return corrupt("bad key offsets");
  std::string keys;
  s = storage_->read(blob_, first, last - first, &keys);
  if (!s.is_ok()) return s;
  for (uint64_t i = 0; i < n; i++) {
    const uint64_t from = bytes::get_u64(table.data() + 8 * i);
    const uint64_t to = bytes::get_u64(table.data() + 8 * (i + 1));
    if (from < first || to < from || to > last) {
      return corrupt("bad key offsets");
    }
    if (metas_[i].dead) continue;
    visit(ids_[i], std::string_view(keys).substr(from - first, to - from));
  }
  return Status::ok();
}

Status Segment::export_live(const std::vector<DocMeta> &metas,
                            std::vector<SegmentDoc> *out) const {
  // Rebuild each document's terms from the postings, in dictionary order,
  // so each list comes out sorted.
  const size_t n = ids_.size();
  std::vector<std::vector<std::pair<std::string, std::vector<uint32_t>>>> terms(
      n);
  std::string dict;
  Status s = storage_->read(blob_, dict_offset_, sparse_offset_ - dict_offset_,
                            &dict);
  if (!s.is_ok()) return s;
  bytes::Reader r(dict);
  std::string error;
  while (!r.empty()) {
    uint16_t len;
    std::string_view term;
    TermInfo info;
    if (!r.u16(&len) || !r.bytes(len, &term) || !r.u64(&info.doc_freq) ||
        !r.u32(&info.blocks) || !r.u64(&info.postings)) {
      return corrupt("bad dictionary entry");
    }
    auto c = cursor(info, &error);
    for (; c->doc() != scoring::kNoMoreDocs; c->next()) {
      std::vector<uint32_t> positions;
      if (!c->positions(&positions)) break;  // error set
      terms[local(c->doc())].emplace_back(std::string(term),
                                          std::move(positions));
    }
    if (!error.empty()) return Status::error(error);
  }

  for (size_t i = 0; i < n; i++) {
    if (metas[i].dead) continue;
    SegmentDoc d;
    d.id = ids_[i];
    d.meta = metas[i];
    s = read_string(pk_offsets_, i, &d.pk);
    if (!s.is_ok()) return s;
    d.terms = std::move(terms[i]);
    out->push_back(std::move(d));
  }
  return Status::ok();
}

Status Segment::lookup(std::string_view term, bool *found,
                       TermInfo *info) const {
  {
    std::shared_lock guard(cache_mutex_);
    const auto it = term_cache_.find(std::string(term));
    if (it != term_cache_.end()) {
      *found = it->second.has_value();
      if (*found) *info = *it->second;
      return Status::ok();
    }
  }
  Status s = lookup_uncached(term, found, info);
  if (!s.is_ok()) return s;
  std::lock_guard guard(cache_mutex_);
  if (term_cache_.contains(std::string(term))) return Status::ok();
  if (!reserve_cache_locked(kCacheNodeBytes + sizeof(std::string) +
                            sizeof(std::optional<TermInfo>) +
                            string_heap_bytes(term))) {
    return Status::ok();
  }
  term_cache_.emplace(term, *found ? std::optional<TermInfo>(*info)
                                   : std::nullopt);
  return Status::ok();
}

size_t Segment::cache_bytes() const {
  std::shared_lock guard(cache_mutex_);
  return cache_bytes_;
}

bool Segment::reserve_cache_locked(size_t bytes) const {
  if (bytes > cache_budget_) return false;
  if (cache_bytes_ + bytes > cache_budget_) {
    term_cache_.clear();
    skip_cache_.clear();
    cache_bytes_ = 0;
  }
  cache_bytes_ += bytes;
  return true;
}

Status Segment::lookup_uncached(std::string_view term, bool *found,
                                TermInfo *info) const {
  *found = false;
  // The last sparse entry not after term starts the run that may hold it.
  auto it = std::upper_bound(
      sparse_.begin(), sparse_.end(), term,
      [](std::string_view t, const auto &e) { return t < e.first; });
  if (it == sparse_.begin()) return Status::ok();
  --it;
  const uint64_t from = it->second;
  const uint64_t to =
      std::next(it) == sparse_.end() ? sparse_offset_ : std::next(it)->second;
  std::string run;
  Status s = storage_->read(blob_, from, to - from, &run);
  if (!s.is_ok()) return s;
  bytes::Reader r(run);
  while (!r.empty()) {
    uint16_t len;
    std::string_view t;
    TermInfo e;
    if (!r.u16(&len) || !r.bytes(len, &t) || !r.u64(&e.doc_freq) ||
        !r.u32(&e.blocks) || !r.u64(&e.postings)) {
      return corrupt("bad dictionary entry");
    }
    if (t == term) {
      if (e.blocks == 0 || e.doc_freq == 0) return corrupt("empty postings");
      *found = true;
      *info = e;
      return Status::ok();
    }
    if (term < t) break;
  }
  return Status::ok();
}

Status Segment::lookup_prefix(
    std::string_view prefix,
    analysis::FunctionRef<void(std::string_view, const TermInfo &)> visit)
    const {
  // From the run that may hold the first term >= prefix, read runs until a
  // term past the prefix's range.
  auto it = std::upper_bound(
      sparse_.begin(), sparse_.end(), prefix,
      [](std::string_view t, const auto &e) { return t < e.first; });
  if (it != sparse_.begin()) --it;
  for (; it != sparse_.end(); ++it) {
    const uint64_t from = it->second;
    const uint64_t to =
        std::next(it) == sparse_.end() ? sparse_offset_ : std::next(it)->second;
    std::string run;
    Status s = storage_->read(blob_, from, to - from, &run);
    if (!s.is_ok()) return s;
    bytes::Reader r(run);
    while (!r.empty()) {
      uint16_t len;
      std::string_view t;
      TermInfo e;
      if (!r.u16(&len) || !r.bytes(len, &t) || !r.u64(&e.doc_freq) ||
          !r.u32(&e.blocks) || !r.u64(&e.postings)) {
        return corrupt("bad dictionary entry");
      }
      if (t.starts_with(prefix)) {
        if (e.blocks == 0 || e.doc_freq == 0) return corrupt("empty postings");
        visit(t, e);
      } else if (t > prefix) {
        return Status::ok();
      }
    }
  }
  return Status::ok();
}

struct Segment::SkipTable {
  std::vector<Skip> skips;
  // Global id of each block's last document.
  std::vector<scoring::DocId> last_docs;
  uint32_t max_tf = 0;
  uint8_t min_norm = 255;
};

Status Segment::skip_table(const TermInfo &info,
                           std::shared_ptr<const SkipTable> *out) const {
  {
    std::shared_lock guard(cache_mutex_);
    const auto it = skip_cache_.find(info.postings);
    if (it != skip_cache_.end()) {
      *out = it->second;
      return Status::ok();
    }
  }
  std::string data;
  Status s = storage_->read(blob_, info.postings, kSkipSize * info.blocks,
                            &data);
  if (!s.is_ok()) return s;
  auto table = std::make_shared<SkipTable>();
  table->skips.reserve(info.blocks);
  table->last_docs.reserve(info.blocks);
  for (uint32_t b = 0; b < info.blocks; b++) {
    const Skip skip = get_skip(data.data() + kSkipSize * b);
    if (skip.count == 0 || skip.count > kBlockSize ||
        skip.last >= ids_.size() ||
        (b > 0 && skip.last <= table->skips.back().last)) {
      return corrupt("bad skip entry");
    }
    table->max_tf = std::max(table->max_tf, skip.max_tf);
    table->min_norm = std::min(table->min_norm, skip.min_norm);
    table->skips.push_back(skip);
    table->last_docs.push_back(ids_[skip.last]);
  }

  std::lock_guard guard(cache_mutex_);
  if (!skip_cache_.contains(info.postings) &&
      reserve_cache_locked(kCacheNodeBytes + sizeof(SkipTable) +
                           info.blocks *
                               (sizeof(Skip) + sizeof(scoring::DocId)))) {
    skip_cache_.emplace(info.postings, table);
  }
  *out = std::move(table);
  return Status::ok();
}

// Postings of one term in a segment, read a block at a time. Positions in
// the postings are local ids; doc() maps them to global ids.
class SegmentCursor final : public scoring::PostingCursor {
 public:
  SegmentCursor(std::shared_ptr<const Segment> segment, const TermInfo &info,
                std::string *error)
      : segment_(std::move(segment)), error_(error) {
    Status s = segment_->skip_table(info, &table_);
    if (!s.is_ok()) {
      fail(s.message());
      return;
    }
    // The table is shared and immutable; the hot paths read its arrays
    // directly.
    skips_ = table_->skips.data();
    last_docs_ = table_->last_docs.data();
    blocks_ = table_->skips.size();
    load(0);
  }

  scoring::DocId doc() const override { return doc_; }

  void next() override {
    if (exhausted_) return;
    if (++pos_ < count_) {
      doc_ = docs_[pos_];
      return;
    }
    load(block_ + 1);
  }

  void advance(scoring::DocId target) override {
    if (exhausted_ || doc_ >= target) return;
    if (last_docs_[block_] < target) {
      load(first_block_from(block_ + 1, target));
      if (exhausted_) return;
    }
    while (docs_[pos_] < target) pos_++;
    doc_ = docs_[pos_];
  }

  uint32_t tf() const override { return tfs_[pos_]; }
  uint8_t norm() const override { return segment_->norms_[locals_[pos_]]; }

  bool block_info(scoring::DocId target, BlockInfo *out) const override {
    // Callers ask about targets at or after the current block, so the
    // search usually starts, and ends, there.
    const size_t from =
        block_ > 0 && target > last_docs_[block_ - 1] ? block_ : 0;
    const size_t b = first_block_from(from, target);
    if (b == blocks_) return false;
    const Skip &skip = skips_[b];
    *out = BlockInfo{last_docs_[b], skip.max_tf, skip.min_norm};
    return true;
  }

  uint32_t max_tf() const override {
    return table_ == nullptr ? 0 : table_->max_tf;
  }
  uint8_t min_norm() const override {
    return table_ == nullptr ? 255 : table_->min_norm;
  }

  bool positions(std::vector<uint32_t> *out) override {
    if (exhausted_) return false;
    if (positions_block_ != block_ && !load_positions()) return false;
    out->insert(out->end(),
                positions_.begin() + static_cast<std::ptrdiff_t>(starts_[pos_]),
                positions_.begin() +
                    static_cast<std::ptrdiff_t>(starts_[pos_] + tfs_[pos_]));
    return true;
  }

 private:
  // Reads and decodes the current block's positions, which only phrases
  // need, so scoring never reads them.
  bool load_positions() {
    const Skip &skip = skips_[block_];
    std::string data;
    Status s = segment_->storage_->read(
        segment_->blob_, skip.data + skip.length, skip.pos_length, &data);
    if (!s.is_ok()) {
      fail(s.message());
      return false;
    }
    bytes::Reader r(data);
    positions_.clear();
    starts_.clear();
    for (size_t i = 0; i < count_; i++) {
      const uint32_t tf = tfs_[i];
      starts_.push_back(positions_.size());
      uint64_t position = 0;
      for (uint32_t i = 0; i < tf; i++) {
        uint64_t delta;
        if (!r.varint(&delta) ||
            delta > std::numeric_limits<uint32_t>::max() - position) {
          fail("text index segment is corrupt: bad positions");
          return false;
        }
        position += delta;
        positions_.push_back(static_cast<uint32_t>(position));
      }
    }
    if (!r.empty()) {
      fail("text index segment is corrupt: positions do not match the block");
      return false;
    }
    positions_block_ = block_;
    return true;
  }

  // The first block at or after from whose last document is >= target
  // (blocks_ if none).
  size_t first_block_from(size_t from, scoring::DocId target) const {
    if (from < blocks_ && last_docs_[from] >= target) return from;
    const scoring::DocId *it =
        std::lower_bound(last_docs_ + std::min(from, blocks_),
                         last_docs_ + blocks_, target);
    return static_cast<size_t>(it - last_docs_);
  }

  void exhaust() {
    exhausted_ = true;
    doc_ = scoring::kNoMoreDocs;
  }

  void fail(const std::string &message) {
    if (error_ != nullptr && error_->empty()) *error_ = message;
    exhaust();
  }

  // Decodes block b and moves to its first document.
  void load(size_t b) {
    if (b >= blocks_) {
      exhaust();
      return;
    }
    const Skip &skip = skips_[b];
    Status s = segment_->storage_->read(segment_->blob_, skip.data,
                                        skip.length, &data_);
    if (!s.is_ok()) {
      fail(s.message());
      return;
    }
    bytes::Reader r(data_);
    // The skip table bounds count by kBlockSize and last by the segment's
    // documents. Deltas after the block's first document are nonzero, so
    // locals increase and stay at or below last.
    const uint64_t last = skip.last;
    const scoring::DocId *ids = segment_->ids_.data();
    uint64_t local = b == 0 ? 0 : skips_[b - 1].last;
    uint64_t min_delta = b == 0 ? 0 : 1;
    for (size_t i = 0; i < skip.count; i++) {
      uint64_t delta;
      uint64_t tf;
      const bool read = r.varint(&delta) && r.varint(&tf);
      if (!read || delta < min_delta || delta > last - local || tf == 0 ||
          tf > std::numeric_limits<uint32_t>::max()) {
        fail("text index segment is corrupt: bad block");
        return;
      }
      min_delta = 1;
      local += delta;
      locals_[i] = static_cast<uint32_t>(local);
      docs_[i] = ids[local];
      tfs_[i] = static_cast<uint32_t>(tf);
    }
    if (local != last || !r.empty()) {
      fail("text index segment is corrupt: block does not match its skip");
      return;
    }
    count_ = skip.count;
    block_ = b;
    pos_ = 0;
    doc_ = docs_[0];
  }

  // The fields the loop reads on every step come first, on the cursor's
  // first cache line, ahead of the block arrays.
  scoring::DocId doc_ = scoring::kNoMoreDocs;
  size_t pos_ = 0;
  // Documents in the current block.
  size_t count_ = 0;
  // The current block.
  size_t block_ = 0;
  bool exhausted_ = false;
  // The arrays of the term's skip table, which table_ holds.
  const Skip *skips_ = nullptr;
  const scoring::DocId *last_docs_ = nullptr;
  size_t blocks_ = 0;
  std::shared_ptr<const Segment> segment_;
  std::string *error_;
  std::shared_ptr<const Segment::SkipTable> table_;
  std::string data_;  // the block's bytes, reused between blocks
  // The current block's documents: local ids, global ids, term frequencies.
  std::array<uint32_t, kBlockSize> locals_;
  std::array<scoring::DocId, kBlockSize> docs_;
  std::array<uint32_t, kBlockSize> tfs_;
  // The positions of block positions_block_, and where each document's
  // start.
  size_t positions_block_ = std::numeric_limits<size_t>::max();
  std::vector<uint32_t> positions_;
  std::vector<size_t> starts_;
};

std::unique_ptr<scoring::PostingCursor> Segment::cursor(
    const TermInfo &info, std::string *error) const {
  return std::make_unique<SegmentCursor>(shared_from_this(), info, error);
}

}  // namespace vts::index
