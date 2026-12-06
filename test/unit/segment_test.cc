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

#include <gtest/gtest.h>

#include <algorithm>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "scoring/bm25.h"
#include "scoring/memory_postings.h"
#include "scoring/top_k.h"

namespace vts::index {
namespace {

void ok(const Status &s) { EXPECT_TRUE(s.is_ok()) << s.message(); }

// A random segment and what it must contain.
struct Fixture {
  DocId base = 0;
  std::vector<SegmentDoc> docs;
  std::map<DocId, size_t> index_of;
  std::vector<std::string> vocabulary;
  // Live postings per term: (global id, tf).
  std::map<std::string, std::vector<std::pair<DocId, uint32_t>>> postings;
};

Fixture random_fixture(std::mt19937 &rng, size_t n_docs, size_t n_terms,
                       DocId base, bool gaps = true) {
  Fixture f;
  f.base = base;
  DocId id = base;
  for (size_t i = 0; i < n_terms; i++) {
    // Zero-padded, so terms sort in index order and some share prefixes.
    std::string t = "t" + std::to_string(100000 + i);
    f.vocabulary.push_back(t);
  }
  for (size_t i = 0; i < n_docs; i++) {
    SegmentDoc d;
    if (i > 0) id += gaps ? 1 + rng() % 3 : 1;
    d.id = id;
    f.index_of[id] = i;
    d.meta.ins_trx = 100 + rng() % 1000;
    d.meta.del_trx = rng() % 4 == 0 ? 2000 + rng() % 100 : 0;
    d.meta.dead = rng() % 10 == 0;
    d.pk = "pk" + std::to_string(rng() % 100000) + "/" + std::to_string(i);
    std::set<size_t> chosen;
    const size_t k = rng() % 12;
    for (size_t j = 0; j < k; j++) {
      // Skewed: low term numbers are common.
      chosen.insert(std::min(rng() % n_terms, rng() % n_terms));
    }
    uint32_t length = 0;
    for (size_t t : chosen) {
      const uint32_t tf = rng() % 10 == 0 ? 1 + rng() % 50 : 1 + rng() % 3;
      // Ascending, with large gaps now and then.
      std::vector<uint32_t> positions;
      uint32_t at = rng() % 4;
      for (uint32_t j = 0; j < tf; j++) {
        positions.push_back(at);
        at += rng() % 20 == 0 ? 1 + rng() % 100000 : 1 + rng() % 4;
      }
      d.terms.emplace_back(f.vocabulary[t], std::move(positions));
      length += tf;
    }
    d.meta.length = length + rng() % 5;  // stopwords and the like
    if (!d.meta.dead) {
      for (const auto &[term, positions] : d.terms) {
        f.postings[term].emplace_back(d.id,
                                      static_cast<uint32_t>(positions.size()));
      }
    }
    f.docs.push_back(std::move(d));
  }
  return f;
}

const SegmentDoc &doc_of(const Fixture &f, DocId id) {
  return f.docs[f.index_of.at(id)];
}

std::shared_ptr<Segment> store(MemoryStorage *storage, const Fixture &f,
                               BlobId *blob_out = nullptr) {
  BlobId blob;
  ok(storage->create_blob(&blob));
  ok(storage->append(blob, build_segment(f.docs)));
  std::shared_ptr<Segment> segment;
  ok(Segment::open(storage, blob, f.docs.front().id, f.docs.back().id,
                   f.docs.size(), &segment));
  if (blob_out != nullptr) *blob_out = blob;
  return segment;
}

std::unique_ptr<scoring::PostingCursor> cursor_for(const Segment &segment,
                                                   std::string_view term,
                                                   std::string *error) {
  bool found = false;
  TermInfo info;
  ok(segment.lookup(term, &found, &info));
  EXPECT_TRUE(found) << term;
  return segment.cursor(info, error);
}

TEST(SegmentTest, StoresDocumentStateKeysAndTexts) {
  std::mt19937 rng(7);
  const Fixture f = random_fixture(rng, 500, 50, 1000);
  MemoryStorage storage;
  const auto segment = store(&storage, f);
  EXPECT_EQ(segment->first(), 1000u);
  EXPECT_EQ(segment->last(), f.docs.back().id);
  EXPECT_EQ(segment->docs(), 500u);
  EXPECT_FALSE(segment->contains(999));
  EXPECT_FALSE(segment->contains(f.docs.back().id + 1));
  for (DocId id = 1000; id <= f.docs.back().id; id++) {
    EXPECT_EQ(segment->contains(id), f.index_of.contains(id)) << id;
  }

  uint64_t live = 0;
  uint64_t length = 0;
  for (size_t i = 0; i < f.docs.size(); i++) {
    const DocMeta &m = segment->meta(f.docs[i].id);
    EXPECT_EQ(m.ins_trx, f.docs[i].meta.ins_trx);
    EXPECT_EQ(m.del_trx, f.docs[i].meta.del_trx);
    EXPECT_EQ(m.length, f.docs[i].meta.length);
    EXPECT_EQ(m.dead, f.docs[i].meta.dead);
    std::string pk;
    ok(segment->read_pk(f.docs[i].id, &pk));
    EXPECT_EQ(pk, f.docs[i].pk);
    if (!m.dead) {
      live++;
      length += m.length;
    }
  }
  EXPECT_EQ(segment->live_docs(), live);
  EXPECT_EQ(segment->live_length(), length);

  std::vector<std::pair<DocId, std::string>> seen;
  ok(segment->for_each_live([&](DocId doc, std::string_view pk) {
    seen.emplace_back(doc, std::string(pk));
  }));
  EXPECT_EQ(seen.size(), live);
  for (const auto &[doc, pk] : seen) {
    EXPECT_FALSE(doc_of(f, doc).meta.dead);
    EXPECT_EQ(pk, doc_of(f, doc).pk);
  }
}

TEST(SegmentTest, DocumentStateChangesAreStored) {
  std::mt19937 rng(8);
  Fixture f = random_fixture(rng, 50, 10, 0, /*gaps=*/false);
  for (SegmentDoc &d : f.docs) d.meta.dead = false;
  MemoryStorage storage;
  BlobId blob;
  const auto segment = store(&storage, f, &blob);
  const uint64_t live = segment->live_docs();
  ok(segment->set_del_trx(3, 777));
  ok(segment->set_del_trx(4, 0));
  ok(segment->kill(5));
  ok(segment->kill(5));  // already dead: no change
  EXPECT_EQ(segment->live_docs(), live - 1);

  std::shared_ptr<Segment> reopened;
  ok(Segment::open(&storage, blob, 0, 49, 50, &reopened));
  EXPECT_EQ(reopened->meta(3).del_trx, 777u);
  EXPECT_EQ(reopened->meta(4).del_trx, 0u);
  EXPECT_TRUE(reopened->meta(5).dead);
  EXPECT_EQ(reopened->meta(5).ins_trx, f.docs[5].meta.ins_trx);
  EXPECT_EQ(reopened->live_docs(), live - 1);
  EXPECT_EQ(reopened->live_length(), segment->live_length());
}

TEST(SegmentTest, DictionaryFindsEveryTermAndNoOther) {
  std::mt19937 rng(9);
  // Enough terms for several sparse index runs.
  const Fixture f = random_fixture(rng, 3000, 700, 5);
  MemoryStorage storage;
  const auto segment = store(&storage, f);
  // The second pass answers from the segment's lookup cache.
  for (int pass = 0; pass < 2; pass++) {
    for (const std::string &term : f.vocabulary) {
      bool found = true;
      TermInfo info;
      ok(segment->lookup(term, &found, &info));
      const auto it = f.postings.find(term);
      ASSERT_EQ(found, it != f.postings.end()) << term;
      if (found) EXPECT_EQ(info.doc_freq, it->second.size()) << term;
    }
    for (const char *absent : {"", "a", "t0", "t1000005", "t099999", "zzz",
                               "t100000a", "t10000"}) {
      bool found = true;
      TermInfo info;
      ok(segment->lookup(absent, &found, &info));
      EXPECT_FALSE(found) << absent;
    }
  }
}

TEST(SegmentTest, CachesStayWithinTheirBudget) {
  std::mt19937 rng(21);
  const Fixture f = random_fixture(rng, 3000, 700, 5);
  MemoryStorage storage;
  const auto segment = store(&storage, f);
  const size_t budget = 8 << 10;
  segment->set_cache_budget(budget);
  size_t largest = 0;
  // Terms and misses, each looked up and read through a cursor several
  // times, which fills and clears the caches many times over.
  for (int pass = 0; pass < 3; pass++) {
    for (const std::string &term : f.vocabulary) {
      bool found = false;
      TermInfo info;
      ok(segment->lookup(term, &found, &info));
      const auto it = f.postings.find(term);
      ASSERT_EQ(found, it != f.postings.end()) << term;
      if (found) {
        std::string error;
        auto c = segment->cursor(info, &error);
        for (const auto &[doc, tf] : it->second) {
          ASSERT_EQ(c->doc(), doc) << term;
          EXPECT_EQ(c->tf(), tf);
          c->next();
        }
        EXPECT_EQ(c->doc(), scoring::kNoMoreDocs);
        EXPECT_EQ(error, "");
      }
      ok(segment->lookup("absent" + term, &found, &info));
      EXPECT_FALSE(found);
      largest = std::max(largest, segment->cache_bytes());
    }
  }
  EXPECT_LE(largest, budget);
  EXPECT_GT(largest, 0u);

  // A budget too small for any entry leaves the caches as they are, and
  // lookups and cursors still work.
  segment->set_cache_budget(1);
  const size_t before = segment->cache_bytes();
  const auto &[term, expected] = *f.postings.begin();
  bool found = false;
  TermInfo info;
  ok(segment->lookup("absent", &found, &info));
  EXPECT_FALSE(found);
  ok(segment->lookup("t" + term, &found, &info));
  ok(segment->lookup(term, &found, &info));
  ASSERT_TRUE(found);
  std::string error;
  auto c = segment->cursor(info, &error);
  EXPECT_EQ(c->doc(), expected.front().first);
  EXPECT_EQ(segment->cache_bytes(), before);
}

TEST(SegmentTest, CursorsReturnThePostings) {
  std::mt19937 rng(10);
  const Fixture f = random_fixture(rng, 2000, 40, 300);
  MemoryStorage storage;
  const auto segment = store(&storage, f);
  for (const auto &[term, expected] : f.postings) {
    std::string error;
    auto c = cursor_for(*segment, term, &error);
    uint32_t max_tf = 0;
    uint8_t min_norm = 255;
    for (const auto &[doc, tf] : expected) {
      ASSERT_EQ(c->doc(), doc) << term;
      EXPECT_EQ(c->tf(), tf);
      const uint8_t norm =
          scoring::encode_length(doc_of(f, doc).meta.length);
      EXPECT_EQ(c->norm(), norm);
      max_tf = std::max(max_tf, tf);
      min_norm = std::min(min_norm, norm);
      c->next();
    }
    EXPECT_EQ(c->doc(), scoring::kNoMoreDocs);
    EXPECT_EQ(c->max_tf(), max_tf);
    EXPECT_EQ(c->min_norm(), min_norm);
    EXPECT_EQ(error, "");
  }
}

TEST(SegmentTest, AdvanceAndBlockInfoAgreeWithThePostings) {
  std::mt19937 rng(11);
  const Fixture f = random_fixture(rng, 3000, 6, 10);
  MemoryStorage storage;
  const auto segment = store(&storage, f);
  for (const auto &[term, expected] : f.postings) {
    std::string error;
    for (int round = 0; round < 20; round++) {
      auto c = cursor_for(*segment, term, &error);
      DocId target = 0;
      while (true) {
        target += 1 + rng() % 200;
        // First posting at or after target.
        auto it = std::lower_bound(
            expected.begin(), expected.end(), target,
            [](const auto &p, DocId t) { return p.first < t; });
        scoring::PostingCursor::BlockInfo block;
        const bool has_block = c->block_info(target, &block);
        ASSERT_EQ(has_block, it != expected.end());
        c->advance(target);
        if (it == expected.end()) {
          EXPECT_EQ(c->doc(), scoring::kNoMoreDocs);
          break;
        }
        ASSERT_EQ(c->doc(), it->first);
        EXPECT_EQ(c->tf(), it->second);
        // The block bounds cover the document advance() found.
        EXPECT_GE(block.last_doc, it->first);
        EXPECT_GE(block.max_tf, it->second);
        EXPECT_LE(block.min_norm, c->norm());
      }
    }
    EXPECT_EQ(error, "");
  }
}

// block_info answers for any target, also one before the cursor's block.
TEST(SegmentTest, BlockInfoBehindTheCursor) {
  std::mt19937 rng(12);
  const Fixture f = random_fixture(rng, 3000, 6, 10);
  MemoryStorage storage;
  const auto segment = store(&storage, f);
  for (const auto &[term, expected] : f.postings) {
    std::string error;
    auto c = cursor_for(*segment, term, &error);
    for (size_t i = 0; i < expected.size(); i += 1 + rng() % 300) {
      c->advance(expected[i].first);
      ASSERT_EQ(c->doc(), expected[i].first);
      const DocId target = rng() % (expected[i].first + 1);
      const auto it = std::lower_bound(
          expected.begin(), expected.end(), target,
          [](const auto &p, DocId t) { return p.first < t; });
      scoring::PostingCursor::BlockInfo block;
      ASSERT_TRUE(c->block_info(target, &block));
      EXPECT_GE(block.last_doc, it->first);
      EXPECT_GE(block.max_tf, it->second);
      // A cursor at the start of the list gives the same block.
      auto fresh = cursor_for(*segment, term, &error);
      scoring::PostingCursor::BlockInfo expected_block;
      ASSERT_TRUE(fresh->block_info(target, &expected_block));
      EXPECT_EQ(block.last_doc, expected_block.last_doc);
      EXPECT_EQ(block.max_tf, expected_block.max_tf);
      EXPECT_EQ(block.min_norm, expected_block.min_norm);
      EXPECT_EQ(c->doc(), expected[i].first);
    }
    EXPECT_EQ(error, "");
  }
}

// Block-Max WAND over segment cursors returns what scoring every document
// of in-memory postings returns.
TEST(SegmentTest, TopKOverSegmentsMatchesExhaustiveScoring) {
  std::mt19937 rng(12);
  for (int round = 0; round < 30; round++) {
    const Fixture f =
        random_fixture(rng, 200 + rng() % 4000, 5 + rng() % 30, rng() % 50);
    MemoryStorage storage;
    const auto segment = store(&storage, f);
    const scoring::CollectionStats stats{segment->live_docs(),
                                         segment->live_length()};

    std::vector<std::string> query;
    const size_t query_terms = 1 + rng() % 4;
    for (size_t i = 0; i < query_terms; i++) {
      query.push_back(f.vocabulary[rng() % f.vocabulary.size()]);
    }
    std::vector<scoring::TermScorer> scorers;
    std::vector<std::unique_ptr<scoring::MemoryPostings>> memory;
    std::vector<std::unique_ptr<scoring::PostingCursor>> owners;
    std::vector<scoring::ScoringTerm> expected_terms;
    std::vector<scoring::ScoringTerm> segment_terms;
    std::string error;
    scorers.reserve(query.size());
    for (const std::string &term : query) {
      const auto it = f.postings.find(term);
      if (it == f.postings.end()) continue;
      scorers.emplace_back(scoring::Bm25Params{}, stats, it->second.size());
    }
    size_t s = 0;
    for (const std::string &term : query) {
      const auto it = f.postings.find(term);
      if (it == f.postings.end()) continue;
      std::vector<scoring::Posting> postings;
      for (const auto &[doc, tf] : it->second) {
        postings.push_back(scoring::Posting{
            doc, tf, scoring::encode_length(doc_of(f, doc).meta.length)});
      }
      memory.push_back(
          std::make_unique<scoring::MemoryPostings>(std::move(postings)));
      owners.push_back(memory.back()->cursor());
      expected_terms.push_back(
          scoring::ScoringTerm{owners.back().get(), &scorers[s]});
      owners.push_back(cursor_for(*segment, term, &error));
      segment_terms.push_back(
          scoring::ScoringTerm{owners.back().get(), &scorers[s]});
      s++;
    }
    const size_t k = 1 + rng() % 50;
    ASSERT_EQ(scoring::top_k_block_max_wand(segment_terms, k),
              scoring::top_k_exhaustive(expected_terms, k))
        << "round " << round;
    EXPECT_EQ(error, "");
  }
}

// export_live() gives back the live documents with the terms they were
// written with, so a segment built from them has the same postings.
TEST(SegmentTest, ExportLiveRebuildsTheDocuments) {
  std::mt19937 rng(14);
  const Fixture f = random_fixture(rng, 1500, 80, 77);
  MemoryStorage storage;
  const auto segment = store(&storage, f);
  std::vector<SegmentDoc> exported;
  ok(segment->export_live(segment->metas(), &exported));
  size_t live = 0;
  for (const SegmentDoc &d : f.docs) {
    if (d.meta.dead) continue;
    ASSERT_LT(live, exported.size());
    const SegmentDoc &e = exported[live++];
    EXPECT_EQ(e.id, d.id);
    EXPECT_EQ(e.pk, d.pk);
    EXPECT_EQ(e.meta.ins_trx, d.meta.ins_trx);
    EXPECT_EQ(e.meta.del_trx, d.meta.del_trx);
    EXPECT_EQ(e.meta.length, d.meta.length);
    EXPECT_FALSE(e.meta.dead);
    EXPECT_EQ(e.terms, d.terms) << d.id;
  }
  EXPECT_EQ(exported.size(), live);

  Fixture rebuilt;
  rebuilt.docs = exported;
  const auto copy = store(&storage, rebuilt);
  for (const auto &[term, expected] : f.postings) {
    std::string error;
    auto c = cursor_for(*copy, term, &error);
    for (const auto &[doc, tf] : expected) {
      ASSERT_EQ(c->doc(), doc);
      EXPECT_EQ(c->tf(), tf);
      c->next();
    }
    EXPECT_EQ(c->doc(), scoring::kNoMoreDocs);
  }
}

// A cursor gives each document's positions as written, read in order or
// after a jump, and across blocks.
TEST(SegmentTest, PositionsMatchTheDocuments) {
  std::mt19937 rng(21);
  const Fixture f = random_fixture(rng, 2000, 60, 5);
  MemoryStorage storage;
  const auto segment = store(&storage, f);
  for (const auto &[term, expected] : f.postings) {
    std::string error;
    auto c = cursor_for(*segment, term, &error);
    for (const auto &[doc, tf] : expected) {
      // Skip some documents, so a jump lands in a block whose positions are
      // not read yet.
      if (rng() % 3 == 0) continue;
      c->advance(doc);
      ASSERT_EQ(c->doc(), doc);
      std::vector<uint32_t> positions;
      ASSERT_TRUE(c->positions(&positions));
      const auto &terms = doc_of(f, doc).terms;
      const auto it =
          std::find_if(terms.begin(), terms.end(),
                       [&](const auto &t) { return t.first == term; });
      ASSERT_NE(it, terms.end());
      EXPECT_EQ(positions, it->second) << term << " in " << doc;
      EXPECT_EQ(positions.size(), tf);
    }
    EXPECT_EQ(error, "");
  }
}

TEST(SegmentTest, OpenRejectsCorruptSegments) {
  std::mt19937 rng(13);
  const Fixture f = random_fixture(rng, 100, 10, 0, /*gaps=*/false);
  const std::string good = build_segment(f.docs);
  auto try_open = [](const std::string &bytes, DocId first, DocId last,
                     uint64_t docs) {
    MemoryStorage storage;
    BlobId blob;
    EXPECT_TRUE(storage.create_blob(&blob).is_ok());
    EXPECT_TRUE(storage.append(blob, bytes).is_ok());
    std::shared_ptr<Segment> segment;
    return Segment::open(&storage, blob, first, last, docs, &segment);
  };
  ok(try_open(good, 0, 99, 100));
  EXPECT_FALSE(try_open(good, 1, 99, 100).is_ok());
  EXPECT_FALSE(try_open(good, 0, 98, 100).is_ok());
  EXPECT_FALSE(try_open(good, 0, 99, 99).is_ok());
  EXPECT_FALSE(try_open(good.substr(0, good.size() - 1), 0, 99, 100).is_ok());
  EXPECT_FALSE(try_open(good + "x", 0, 99, 100).is_ok());
  EXPECT_FALSE(try_open(good.substr(0, 50), 0, 99, 100).is_ok());
  std::string bad_magic = good;
  bad_magic[0] ^= 1;
  EXPECT_FALSE(try_open(bad_magic, 0, 99, 100).is_ok());
  std::string old_version = good;
  old_version[4] = 3;
  const Status version = try_open(old_version, 0, 99, 100);
  EXPECT_EQ(version.message(),
            "text index segment has format version 3, this build reads 4: "
            "drop the index and create it again");
  std::string bad_flags = good;
  bad_flags[88] = 0x40; // first document's flags
  EXPECT_FALSE(try_open(bad_flags, 0, 99, 100).is_ok());
  // Key offsets: the first does not follow the table, a pair is out of
  // order, the last passes the dictionary.
  const uint64_t keys_at = 88 + 100 * (17 + 4 + 8);
  auto set_key_offset = [&](size_t i, uint64_t v) {
    std::string bytes = good;
    for (int b = 0; b < 8; b++) bytes[keys_at + 8 * i + b] = char(v >> (8 * b));
    return bytes;
  };
  auto key_offset = [&](size_t i) {
    uint64_t v = 0;
    for (int b = 7; b >= 0; b--) v = v << 8 | uint8_t(good[keys_at + 8 * i + b]);
    return v;
  };
  EXPECT_FALSE(try_open(set_key_offset(0, key_offset(0) + 1), 0, 99, 100).is_ok());
  EXPECT_FALSE(try_open(set_key_offset(5, key_offset(4) - 1), 0, 99, 100).is_ok());
  EXPECT_FALSE(try_open(set_key_offset(100, good.size()), 0, 99, 100).is_ok());
  // Document ids out of order.
  std::vector<SegmentDoc> swapped = f.docs;
  std::swap(swapped[3].id, swapped[4].id);
  EXPECT_FALSE(try_open(build_segment(swapped), 0, 99, 100).is_ok());
}

TEST(SegmentTest, SingleDocumentAndAllDead) {
  MemoryStorage storage;
  std::vector<SegmentDoc> one(1);
  one[0].id = 0;
  one[0].meta = DocMeta{5, 0, 2, false};
  one[0].pk = "k";
  one[0].terms = {{"a", {0}}, {"b", {1}}};
  Fixture f;
  f.docs = one;
  const auto segment = store(&storage, f);
  std::string error;
  auto c = cursor_for(*segment, "b", &error);
  EXPECT_EQ(c->doc(), 0u);
  c->next();
  EXPECT_EQ(c->doc(), scoring::kNoMoreDocs);

  Fixture dead;
  dead.base = 1;
  dead.docs = one;
  dead.docs[0].meta.dead = true;
  dead.docs[0].id = 1;
  const auto empty = store(&storage, dead);
  EXPECT_EQ(empty->live_docs(), 0u);
  bool found = true;
  TermInfo info;
  ok(empty->lookup("a", &found, &info));
  EXPECT_FALSE(found);
}

}  // namespace
}  // namespace vts::index
