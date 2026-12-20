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

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "fake_trx_oracle.h"
#include "index_test_util.h"
#include "query/text_matcher.h"

namespace vts::index {
namespace {

using test::all_hits;
using test::expect_ranked;
using test::FakeTrxOracle;
using test::PkScore;

// The parameter is IndexOptions::memtable_max_docs: every test runs
// without spills, with a spill after every insert, and every third insert.
// With spills, every two segments at a level merge, so merges run often.
class TextIndexTest : public ::testing::TestWithParam<size_t> {
 protected:
  void SetUp() override {
    std::string error;
    analyzer_ = analysis::Analyzer::create("english", &error);
    ASSERT_NE(analyzer_, nullptr) << error;
    open(&storage_, &index_);
  }

  IndexOptions options() const {
    IndexOptions o;
    o.memtable_max_docs = GetParam();
    o.segments_per_level = 2;
    return o;
  }

  // True if nothing is spilled, so document frequencies count only live
  // versions.
  bool memtable_only() const { return GetParam() > 1000; }

  void open(Storage *storage, std::unique_ptr<TextIndex> *index) {
    const Status s =
        TextIndex::open(analyzer_.get(), options(), storage, &oracle_, index);
    ASSERT_TRUE(s.is_ok()) << s.message();
  }

  // Document frequency after deletes: exact without spills, otherwise at
  // least the live count (segments count what was live when written).
  void expect_doc_freq(std::string_view term, uint64_t live) {
    if (memtable_only()) {
      EXPECT_EQ(index_->doc_freq(term), live) << term;
    } else {
      EXPECT_GE(index_->doc_freq(term), live) << term;
    }
  }

  void ok(const Status &s) { EXPECT_TRUE(s.is_ok()) << s.message(); }

  TrxId commit_insert(const std::string &pk, const std::string &text) {
    const TrxId t = oracle_.begin();
    ok(index_->insert(text, pk, t));
    oracle_.end(t);
    return t;
  }

  std::vector<Hit> search(const TextIndex &index, std::string_view query,
                          ReadView view, size_t batch = 100) {
    std::unique_ptr<Scan> scan = index.scan(query, view, batch);
    std::vector<Hit> hits = all_hits(*scan);
    expect_ranked(hits);
    return hits;
  }

  std::vector<Hit> search(std::string_view query, ReadView view,
                          size_t batch = 100) {
    return search(*index_, query, view, batch);
  }

  std::vector<std::string> pks(std::string_view query, ReadView view) {
    std::vector<std::string> out;
    for (const Hit &h : search(query, view)) out.push_back(h.pk);
    return out;
  }

  // The same, with the query's operators.
  std::vector<Hit> search_ops(std::string_view query, ReadView view) {
    std::unique_ptr<Scan> scan = index_->scan(query, view, 100, nullptr, true);
    std::vector<Hit> hits = all_hits(*scan);
    expect_ranked(hits);
    return hits;
  }

  std::vector<std::string> pks_ops(std::string_view query, ReadView view) {
    std::vector<std::string> out;
    for (const Hit &h : search_ops(query, view)) out.push_back(h.pk);
    return out;
  }

  // Under a read view taken now.
  std::vector<std::string> pks_now(std::string_view query) {
    return pks(query, oracle_.read_view().get());
  }

  using Pks = std::vector<std::string>;

  std::unique_ptr<analysis::Analyzer> analyzer_;
  FakeTrxOracle oracle_;
  MemoryStorage storage_;
  std::unique_ptr<TextIndex> index_;
};

TEST_P(TextIndexTest, InsertIsVisibleToOthersOnlyAfterCommit) {
  const TrxId t = oracle_.begin();
  const auto before = oracle_.read_view();
  ok(index_->insert("The red fox", "a", t));

  EXPECT_EQ(pks("fox", before.get()), Pks{});
  EXPECT_EQ(pks("fox", oracle_.read_view().get()), Pks{});
  EXPECT_EQ(pks("fox", oracle_.read_view(t).get()), Pks{"a"});
  const std::vector<Hit> locking = search("fox", nullptr);
  ASSERT_EQ(locking.size(), 1u);
  EXPECT_EQ(locking[0].pk, "a");
  EXPECT_EQ(locking[0].ins_trx, t);

  oracle_.end(t);
  EXPECT_EQ(pks("fox", before.get()), Pks{});
  EXPECT_EQ(pks_now("fox"), Pks{"a"});
  EXPECT_EQ(pks_now("red"), Pks{"a"});
  EXPECT_EQ(pks_now("dog"), Pks{});
}

TEST_P(TextIndexTest, ScoresAreBm25OverTheIndexStatistics) {
  commit_insert("a", "red fox");
  commit_insert("b", "red red fox jumps");
  commit_insert("c", "lazy dog");

  EXPECT_EQ(index_->stats().doc_count, 3u);
  EXPECT_EQ(index_->stats().total_length, 8u);
  EXPECT_EQ(index_->doc_freq("red"), 2u);
  EXPECT_EQ(index_->doc_freq("fox"), 2u);
  EXPECT_EQ(index_->doc_freq("jump"), 1u);
  EXPECT_EQ(index_->doc_freq("the"), 0u);

  const auto view = oracle_.read_view();
  std::unique_ptr<Scan> scan = index_->scan("red fox", view.get());
  const std::vector<Hit> hits = all_hits(*scan);
  ASSERT_EQ(hits.size(), 2u);

  const scoring::CollectionStats stats{3, 8};
  const scoring::TermScorer red(scoring::Bm25Params{}, stats, 2);
  const scoring::TermScorer fox(scoring::Bm25Params{}, stats, 2);
  double a = 0.0;
  a += red.score(1, scoring::encode_length(2));
  a += fox.score(1, scoring::encode_length(2));
  double b = 0.0;
  b += red.score(2, scoring::encode_length(4));
  b += fox.score(1, scoring::encode_length(4));
  const std::vector<PkScore> expected =
      test::canonical({PkScore{"a", a}, PkScore{"b", b}});
  EXPECT_EQ(test::pk_scores(hits), expected);
}

TEST_P(TextIndexTest, RepeatedQueryTermCountsTwice) {
  commit_insert("a", "red fox");
  commit_insert("b", "lazy dog");
  const auto view = oracle_.read_view();
  const std::vector<Hit> once = search("fox", view.get());
  const std::vector<Hit> twice = search("fox Fox", view.get());
  ASSERT_EQ(once.size(), 1u);
  ASSERT_EQ(twice.size(), 1u);
  EXPECT_EQ(twice[0].score, 2 * once[0].score);
}

TEST_P(TextIndexTest, GreaterAndLessWeighAWordAsMySqlDoes) {
  commit_insert("a", "red fox");
  commit_insert("b", "lazy dog");
  const auto view = oracle_.read_view();
  const std::vector<Hit> once = search("fox", view.get());
  const std::vector<Hit> more = search_ops(">fox", view.get());
  const std::vector<Hit> less = search_ops("<fox", view.get());
  ASSERT_EQ(once.size(), 1u);
  ASSERT_EQ(more.size(), 1u);
  ASSERT_EQ(less.size(), 1u);
  EXPECT_DOUBLE_EQ(more[0].score, 1.5 * once[0].score);
  EXPECT_DOUBLE_EQ(less[0].score, once[0].score / 1.5);
}

TEST_P(TextIndexTest, RequiredWordKeepsOnlyDocumentsWithIt) {
  commit_insert("a", "red fox");
  commit_insert("b", "lazy dog");
  commit_insert("c", "red dog");
  const auto view = oracle_.read_view();
  EXPECT_EQ(pks("red dog", view.get()),
            (std::vector<std::string>{"c", "a", "b"}));
  // Same scores, without b.
  std::vector<Hit> all = search("red dog", view.get());
  std::vector<Hit> required = search_ops("+red dog", view.get());
  std::erase_if(all, [](const Hit &h) { return h.pk == "b"; });
  EXPECT_EQ(test::pk_scores(required), test::pk_scores(all));
  // A required word the index lacks leaves nothing.
  EXPECT_TRUE(pks_ops("+zebra dog", view.get()).empty());
  // A required group needs one of its words.
  EXPECT_EQ(pks_ops("+(zebra fox)", view.get()),
            (std::vector<std::string>{"a"}));
  EXPECT_EQ(pks_ops("+red +(fox lazy)", view.get()),
            (std::vector<std::string>{"a"}));
}

TEST_P(TextIndexTest, ExcludedWordRemovesDocumentsWithIt) {
  commit_insert("a", "red fox");
  commit_insert("b", "lazy dog");
  commit_insert("c", "red dog");
  const auto view = oracle_.read_view();
  EXPECT_EQ(pks_ops("red -fox", view.get()), (std::vector<std::string>{"c"}));
  EXPECT_EQ(pks_ops("red dog -(fox lazy)", view.get()),
            (std::vector<std::string>{"c"}));
  // Excluded words alone find nothing, as in MySQL.
  EXPECT_TRUE(pks_ops("-dog", view.get()).empty());
}

TEST_P(TextIndexTest, NegatedWordLowersTheScore) {
  commit_insert("a", "red fox");
  commit_insert("b", "lazy dog");
  commit_insert("c", "red dog");
  commit_insert("d", "red cat");
  const auto view = oracle_.read_view();
  // c ranks last, but stays.
  EXPECT_EQ(pks_ops("red ~dog", view.get()),
            (std::vector<std::string>{"a", "d", "c"}));
  // A ~ word alone finds nothing: it adds no documents.
  EXPECT_TRUE(pks_ops("~dog", view.get()).empty());
  // Each score is red's minus half of dog's, the sum bm25_distance()
  // computes from the scan's terms.
  std::unique_ptr<Scan> scan =
      index_->scan("red ~dog", view.get(), 100, nullptr, true);
  ASSERT_EQ(scan->terms().size(), 2u);
  EXPECT_EQ(scan->terms()[1].weight, -0.5);
  const std::map<std::string, std::string> texts = {
      {"a", "red fox"}, {"c", "red dog"}, {"d", "red cat"}};
  for (const Hit &h : all_hits(*scan)) {
    EXPECT_EQ(test::reference_score(*analyzer_, *scan, texts.at(h.pk)), h.score)
        << h.pk;
  }
}

TEST_P(TextIndexTest, PrefixAndPhraseMatchAsMySqlDoes) {
  commit_insert("a", "red fox");
  commit_insert("b", "folding chairs");
  commit_insert("c", "fox red");
  commit_insert("d", "lazy dog");
  const auto view = oracle_.read_view();
  EXPECT_EQ(pks_ops("fo*", view.get()).size(), 3u);
  EXPECT_EQ(pks_ops("+fold* red", view.get()), (std::vector<std::string>{"b"}));
  EXPECT_EQ(pks_ops("\"red fox\"", view.get()),
            (std::vector<std::string>{"a"}));
  // Next to each other, in any order: a and c.
  EXPECT_EQ(pks_ops("\"red fox\"@2", view.get()).size(), 2u);
  EXPECT_TRUE(pks_ops("\"red fox\"@1", view.get()).empty());
  // c has the words, not the phrase.
  EXPECT_EQ(pks_ops("dog \"red fox\"", view.get()),
            (std::vector<std::string>{"a", "d"}));
}

TEST_P(TextIndexTest, FuzzyWordFindsCloseWordsBelowItself) {
  commit_insert("a", "the colour red");
  commit_insert("b", "the color red");
  commit_insert("c", "the colder night");
  commit_insert("d", "a lazy dog");
  const auto view = oracle_.read_view();
  EXPECT_EQ(pks("color", view.get()), (std::vector<std::string>{"b"}));
  // colour is one edit away, colder two.
  EXPECT_EQ(pks_ops("color@1", view.get()),
            (std::vector<std::string>{"b", "a"}));
  EXPECT_EQ(pks_ops("color@2", view.get()),
            (std::vector<std::string>{"b", "a", "c"}));
  // Close words share the word's document frequency, so a misspelling
  // scores below the word.
  std::unique_ptr<Scan> scan =
      index_->scan("colr@1", view.get(), 100, nullptr, true);
  ASSERT_EQ(scan->terms().size(), 2u);
  EXPECT_EQ(scan->terms()[0].term, "colr");
  EXPECT_EQ(scan->terms()[1].term, "color");
  EXPECT_EQ(scan->doc_freq(0), scan->doc_freq(1));
  EXPECT_EQ(pks_ops("colr@1", view.get()), (std::vector<std::string>{"b"}));
  // The first character must match.
  EXPECT_TRUE(pks_ops("xolor@1", view.get()).empty());
}

TEST_P(TextIndexTest, PrefixOfTooManyWordsFails) {
  std::string text;
  for (int i = 0; i < 1025; i++) text += "zq" + std::to_string(10000 + i) + " ";
  commit_insert("a", text);
  commit_insert("b", "zz top");
  std::string limit;
  for (int i = 0; i < 1024; i++) limit += "zr" + std::to_string(i) + " ";
  commit_insert("c", limit);
  const auto view = oracle_.read_view();
  // 1024 words: the limit itself works.
  EXPECT_EQ(pks_ops("zr*", view.get()), (std::vector<std::string>{"c"}));
  // A - prefix only matches, so it has no limit.
  EXPECT_EQ(pks_ops("zz -zq*", view.get()), (std::vector<std::string>{"b"}));
  // 1025 words: the query fails rather than cut the rows short.
  std::unique_ptr<Scan> scan =
      index_->scan("zq*", view.get(), 100, nullptr, true);
  Hit hit;
  bool eof = false;
  EXPECT_FALSE(scan->next(&hit, &eof).is_ok());
  // Fewer words are fine: zq10000 to zq10099.
  EXPECT_EQ(pks_ops("zq100*", view.get()), (std::vector<std::string>{"a"}));
}

TEST_P(TextIndexTest, PlainTextHasNoOperators) {
  commit_insert("a", "red fox");
  commit_insert("b", "lazy dog");
  const auto view = oracle_.read_view();
  EXPECT_EQ(pks("+zebra dog", view.get()), (std::vector<std::string>{"b"}));
  EXPECT_EQ(pks("-dog", view.get()), (std::vector<std::string>{"b"}));
  EXPECT_EQ(pks("fax@1", view.get()), (std::vector<std::string>{}));
  const std::vector<Hit> plain = search(">fox@", view.get());
  const std::vector<Hit> fox = search("fox", view.get());
  EXPECT_EQ(test::pk_scores(plain), test::pk_scores(fox));
}

TEST_P(TextIndexTest, QueriesWithoutIndexedTermsFindNothing) {
  commit_insert("a", "red fox");
  const auto view = oracle_.read_view();
  for (const char *q : {"", "   ", "the of and", "zebra", "!!"}) {
    std::unique_ptr<Scan> scan = index_->scan(q, view.get());
    EXPECT_TRUE(all_hits(*scan).empty()) << q;
  }
  std::unique_ptr<Scan> scan = index_->scan("zebra fox", view.get());
  ASSERT_EQ(scan->terms().size(), 2u);
  EXPECT_EQ(scan->doc_freq(0), 0u);
  EXPECT_EQ(scan->doc_freq(1), 1u);
  EXPECT_EQ(all_hits(*scan).size(), 1u);
}

TEST_P(TextIndexTest, FilterMatchesTheReference) {
  const std::map<std::string, std::string> texts = {
      {"a", "the quick brown fox jumps over the lazy dog"},
      {"b", "a fox and a dog"},
      {"c", "the lazy fox sleeps"},
      {"d", "fox fox fox"},
      {"e", "a brown dog jumps"},
      {"f", "foxes jumping over dogs"},
      {"g", "the dog is lazy, the fox is quick"},
  };
  for (const auto &[pk, text] : texts) commit_insert(pk, text);
  std::string error;
  const std::shared_ptr<const analysis::Analyzer> english =
      analysis::Analyzer::create("english", &error);
  ASSERT_NE(english, nullptr) << error;
  const auto view = oracle_.read_view();

  for (const char *filter :
       {"dog", "!dog", "lazy & !quick", "(sleep | jump) & lazy", "jum*",
        "!(dog | lazy)", "\"lazy dog\"", "quick <2> fox", "dog & !\"lazy dog\"",
        "fox <-> jum*", "\"the dog\"", "dog <-> lazy", "lazy <2> fox", "the"}) {
    std::optional<query::TextMatcher> matcher =
        query::TextMatcher::parse(english, filter, &error);
    ASSERT_TRUE(matcher.has_value()) << filter << ": " << error;

    // Expected: the unfiltered ranking, keeping the documents whose text
    // matches.
    std::vector<std::string> expected;
    for (const Hit &h : search("fox dog", view.get())) {
      if (matcher->matches(texts.at(h.pk))) expected.push_back(h.pk);
    }

    const IndexStatus before = index_->status();
    // Batches of one, so every rejected hit makes the scan compute another.
    std::unique_ptr<Scan> scan =
        index_->scan("fox dog", view.get(), 1, &matcher->query());
    std::vector<std::string> got;
    for (const Hit &h : all_hits(*scan)) got.push_back(h.pk);
    EXPECT_EQ(got, expected) << filter;
    EXPECT_GT(index_->status().filter.candidates, before.filter.candidates)
        << filter;
  }
}

TEST_P(TextIndexTest, DocumentsWithoutTermsCountInStatistics) {
  commit_insert("a", "");
  commit_insert("b", "the of");
  commit_insert("c", "fox");
  EXPECT_EQ(index_->stats().doc_count, 3u);
  EXPECT_EQ(index_->stats().total_length, 1u);
  EXPECT_EQ(pks_now("fox"), Pks{"c"});

  // They are rows like any other.
  const TrxId t = oracle_.begin();
  ok(index_->mark_delete("a", t, true));
  oracle_.end(t);
  ok(index_->purge("a", t));
  EXPECT_EQ(index_->stats().doc_count, 2u);
}

// The memtable's postings are kept between scans; a scan after an insert
// or a purge sees the change.
TEST_P(TextIndexTest, ScansSeeChangesAfterEarlierScans) {
  commit_insert("a", "fox");
  EXPECT_EQ(pks_now("fox"), Pks{"a"});
  commit_insert("b", "fox");
  EXPECT_EQ(pks_now("fox"), (Pks{"a", "b"}));
  const TrxId t = oracle_.begin();
  ok(index_->mark_delete("b", t, true));
  oracle_.end(t);
  EXPECT_EQ(pks_now("fox"), Pks{"a"});
  ok(index_->purge("b", t));
  EXPECT_EQ(pks_now("fox"), Pks{"a"});
  commit_insert("c", "fox");
  EXPECT_EQ(pks_now("fox"), (Pks{"a", "c"}));
}

TEST_P(TextIndexTest, DeleteHidesTheRowOnceCommitted) {
  const TrxId a = commit_insert("a", "red fox");
  const auto before = oracle_.read_view();
  const TrxId t = oracle_.begin();
  ok(index_->mark_delete("a", t, true));

  EXPECT_EQ(pks("fox", before.get()), Pks{"a"});
  EXPECT_EQ(pks("fox", oracle_.read_view(t).get()), Pks{});
  EXPECT_EQ(pks_now("fox"), Pks{"a"});
  // The delete is not committed: a locking read returns the row and the
  // server waits for the lock.
  const std::vector<Hit> locking = search("fox", nullptr);
  ASSERT_EQ(locking.size(), 1u);

  oracle_.end(t);
  EXPECT_FALSE(index_->validate(locking[0], t));
  EXPECT_FALSE(index_->validate(locking[0], a));
  EXPECT_EQ(pks("fox", before.get()), Pks{"a"});
  EXPECT_EQ(pks_now("fox"), Pks{});
  EXPECT_EQ(pks("fox", nullptr), Pks{});

  // The deleted version still counts until purge.
  EXPECT_EQ(index_->stats().doc_count, 1u);
  EXPECT_EQ(index_->live_versions(), 1u);
  ok(index_->purge("a", t));
  EXPECT_EQ(index_->stats().doc_count, 0u);
  EXPECT_EQ(index_->stats().total_length, 0u);
  expect_doc_freq("fox", 0);
  EXPECT_EQ(index_->live_versions(), 0u);
  // Purge can be repeated (after a restart).
  ok(index_->purge("a", t));
  EXPECT_EQ(index_->live_versions(), 0u);
}

TEST_P(TextIndexTest, UpdateKeepsTheOldVersionForOlderReaders) {
  commit_insert("a", "red fox");
  const auto before = oracle_.read_view();
  const std::vector<Hit> old_hits = search("fox", before.get());

  const TrxId t = oracle_.begin();
  ok(index_->mark_delete("a", t, true));
  ok(index_->insert("blue whale", "a", t));
  oracle_.end(t);

  EXPECT_EQ(pks("fox", before.get()), Pks{"a"});
  EXPECT_EQ(pks("whale", before.get()), Pks{});
  EXPECT_EQ(pks_now("fox"), Pks{});
  EXPECT_EQ(pks_now("whale"), Pks{"a"});
  EXPECT_EQ(index_->live_versions(), 2u);
  EXPECT_EQ(index_->stats().doc_count, 2u);

  ok(index_->purge("a", t));
  EXPECT_EQ(index_->live_versions(), 1u);
  expect_doc_freq("fox", 0);
  expect_doc_freq("whale", 1);
  EXPECT_EQ(pks_now("whale"), Pks{"a"});
  ASSERT_EQ(old_hits.size(), 1u);
}

TEST_P(TextIndexTest, RollbackOfInsertRemovesTheVersion) {
  const TrxId t = oracle_.begin();
  ok(index_->insert("red fox", "a", t));
  EXPECT_EQ(index_->stats().doc_count, 1u);
  ok(index_->purge("a", t));  // t is active: rollback
  oracle_.end(t);
  EXPECT_EQ(index_->live_versions(), 0u);
  EXPECT_EQ(index_->stats().doc_count, 0u);
  expect_doc_freq("fox", 0);
  // An ended, rolled-back transaction counts as visible; its version must
  // be gone.
  EXPECT_EQ(pks_now("fox"), Pks{});
  EXPECT_EQ(pks("fox", nullptr), Pks{});
}

TEST_P(TextIndexTest, RollbackOfDeleteRestoresTheRow) {
  const TrxId a = commit_insert("a", "red fox");
  const TrxId t = oracle_.begin();
  ok(index_->mark_delete("a", t, true));
  ok(index_->mark_delete("a", t, false));
  oracle_.end(t);
  EXPECT_EQ(pks_now("fox"), Pks{"a"});
  const std::vector<Hit> locking = search("fox", nullptr);
  ASSERT_EQ(locking.size(), 1u);
  EXPECT_TRUE(index_->validate(locking[0], a));
  // Nothing for purge to remove: t's mark is gone.
  ok(index_->purge("a", t));
  EXPECT_EQ(index_->live_versions(), 1u);
}

// The R-tree rollback bug: a transaction changes a row several times, and
// undo, running newest change first, must restore each mark in turn.
TEST_P(TextIndexTest, RollbackOfRepeatedUpdatesInOneTransaction) {
  const TrxId a = commit_insert("a", "red fox");
  const TrxId t = oracle_.begin();
  for (const char *text : {"blue whale", "red fox", "green frog"}) {
    ok(index_->mark_delete("a", t, true));
    ok(index_->insert(text, "a", t));
  }
  EXPECT_EQ(index_->live_versions(), 4u);
  EXPECT_EQ(pks("frog", oracle_.read_view(t).get()), Pks{"a"});
  EXPECT_EQ(pks("fox", oracle_.read_view(t).get()), Pks{});

  for (size_t left = 3; left > 0; left--) {
    ok(index_->purge("a", t));
    ok(index_->mark_delete("a", t, false));
    EXPECT_EQ(index_->live_versions(), left);
  }
  oracle_.end(t);

  EXPECT_EQ(pks_now("fox"), Pks{"a"});
  EXPECT_EQ(pks_now("whale"), Pks{});
  EXPECT_EQ(pks_now("frog"), Pks{});
  const std::vector<Hit> locking = search("fox", nullptr);
  ASSERT_EQ(locking.size(), 1u);
  EXPECT_TRUE(index_->validate(locking[0], a));
  EXPECT_EQ(index_->stats().doc_count, 1u);
  EXPECT_EQ(index_->stats().total_length, 2u);
}

TEST_P(TextIndexTest, DeleteAndInsertAgainThenCommitPurgesTheOldVersion) {
  commit_insert("a", "red fox");
  const TrxId t = oracle_.begin();
  ok(index_->mark_delete("a", t, true));
  ok(index_->insert("red fox", "a", t));
  oracle_.end(t);
  ok(index_->purge("a", t));
  EXPECT_EQ(index_->live_versions(), 1u);
  const std::vector<Hit> locking = search("fox", nullptr);
  ASSERT_EQ(locking.size(), 1u);
  EXPECT_EQ(locking[0].ins_trx, t);
  EXPECT_TRUE(index_->validate(locking[0], t));
  EXPECT_EQ(pks_now("fox"), Pks{"a"});
}

TEST_P(TextIndexTest, DeleteAndInsertAgainThenRollbackKeepsTheOldVersion) {
  const TrxId a = commit_insert("a", "red fox");
  const TrxId t = oracle_.begin();
  ok(index_->mark_delete("a", t, true));
  ok(index_->insert("red fox", "a", t));
  ok(index_->purge("a", t));
  ok(index_->mark_delete("a", t, false));
  oracle_.end(t);
  EXPECT_EQ(index_->live_versions(), 1u);
  const std::vector<Hit> locking = search("fox", nullptr);
  ASSERT_EQ(locking.size(), 1u);
  EXPECT_EQ(locking[0].ins_trx, a);
  EXPECT_TRUE(index_->validate(locking[0], a));
}

TEST_P(TextIndexTest, DeleteMarkNeedsACurrentVersion) {
  const TrxId t = oracle_.begin();
  EXPECT_FALSE(index_->mark_delete("none", t, true).is_ok());
  commit_insert("a", "red fox");
  ok(index_->mark_delete("a", t, true));
  EXPECT_FALSE(index_->mark_delete("a", t, true).is_ok());
  // Rollback and purge of something that is not there are no-ops.
  ok(index_->mark_delete("none", t, false));
  ok(index_->purge("none", t));
  EXPECT_EQ(index_->live_versions(), 1u);
}

TEST_P(TextIndexTest, TransactionIdZeroIsRejected) {
  EXPECT_FALSE(index_->insert("fox", "a", 0).is_ok());
  EXPECT_FALSE(index_->mark_delete("a", 0, true).is_ok());
  EXPECT_FALSE(index_->purge("a", 0).is_ok());
  EXPECT_EQ(index_->memtable_docs(), 0u);
  EXPECT_EQ(index_->segment_count(), 0u);
}

TEST_P(TextIndexTest, LockingReadValidatesAgainstTheCommittedChange) {
  commit_insert("a", "red fox");
  const TrxId t = oracle_.begin();
  ok(index_->mark_delete("a", t, true));
  ok(index_->insert("red fox jumps", "a", t));

  // Both versions: the old one's delete and the new one's insert are not
  // committed yet.
  const std::vector<Hit> locking = search("fox", nullptr);
  ASSERT_EQ(locking.size(), 2u);
  oracle_.end(t);
  // The server locks the row and passes the trx of its current version.
  int valid = 0;
  for (const Hit &h : locking) {
    if (index_->validate(h, t)) {
      valid++;
      EXPECT_EQ(h.ins_trx, t);
    }
  }
  EXPECT_EQ(valid, 1);
}

TEST_P(TextIndexTest, LockingReadValidatesAgainstTheRolledBackChange) {
  const TrxId a = commit_insert("a", "red fox");
  const TrxId t = oracle_.begin();
  ok(index_->mark_delete("a", t, true));
  ok(index_->insert("red fox jumps", "a", t));
  const std::vector<Hit> locking = search("fox", nullptr);
  ASSERT_EQ(locking.size(), 2u);
  ok(index_->purge("a", t));
  ok(index_->mark_delete("a", t, false));
  oracle_.end(t);
  int valid = 0;
  for (const Hit &h : locking) {
    if (index_->validate(h, a)) {
      valid++;
      EXPECT_EQ(h.ins_trx, a);
    }
  }
  EXPECT_EQ(valid, 1);
}

// The vsql-cube duplicate: a transaction sets a row to the same text
// several times, leaving versions that look alike. Only the current one may
// pass validate().
TEST_P(TextIndexTest, LockingReadReturnsARowOnceAfterRepeatedUpdates) {
  commit_insert("a", "red fox");
  const TrxId t = oracle_.begin();
  for (int i = 0; i < 3; i++) {
    ok(index_->mark_delete("a", t, true));
    ok(index_->insert("red fox", "a", t));
  }
  const std::vector<Hit> locking = search("fox", nullptr);
  ASSERT_EQ(locking.size(), 4u);
  oracle_.end(t);
  int valid = 0;
  for (const Hit &h : locking) valid += index_->validate(h, t) ? 1 : 0;
  EXPECT_EQ(valid, 1);
  // A scan started after the commit sees only the current version.
  EXPECT_EQ(search("fox", nullptr).size(), 1u);
}

TEST_P(TextIndexTest, BatchesReturnEveryHitOnceInOrder) {
  for (int i = 0; i < 60; i++) {
    std::string text;
    for (int j = 0; j <= i % 7; j++) text += "fox ";
    for (int j = 0; j < i % 5; j++) text += "dog ";
    if (i % 3 == 0) text += "red";
    commit_insert("pk" + std::to_string(i), text);
  }
  const auto view = oracle_.read_view();
  const std::vector<Hit> reference = search("red fox", view.get(), 1000);
  ASSERT_EQ(reference.size(), 60u);
  for (size_t batch : {1, 2, 3, 7, 59, 60, 61}) {
    const std::vector<Hit> hits = search("red fox", view.get(), batch);
    ASSERT_EQ(hits.size(), reference.size()) << batch;
    for (size_t i = 0; i < hits.size(); i++) {
      EXPECT_EQ(hits[i].doc, reference[i].doc) << batch << " " << i;
      EXPECT_EQ(hits[i].score, reference[i].score) << batch << " " << i;
    }
  }
}

TEST_P(TextIndexTest, ScanKeepsTheStatisticsItStartedWith) {
  for (int i = 0; i < 10; i++) commit_insert("old" + std::to_string(i), "fox");
  const auto view = oracle_.read_view();
  const std::unique_ptr<Scan> scan = index_->scan("fox", view.get(), 2);
  Hit first;
  bool eof = true;
  ok(scan->next(&first, &eof));
  ASSERT_FALSE(eof);
  const scoring::CollectionStats stats = scan->stats();

  for (int i = 0; i < 10; i++) {
    commit_insert("new" + std::to_string(i), "fox dog");
  }
  std::vector<Hit> rest = all_hits(*scan);
  EXPECT_EQ(rest.size(), 9u);
  EXPECT_EQ(scan->stats().doc_count, stats.doc_count);
  EXPECT_EQ(scan->stats().total_length, stats.total_length);
  for (const Hit &h : rest) {
    EXPECT_TRUE(h.pk.starts_with("old")) << h.pk;
    EXPECT_EQ(h.score, first.score);
  }
}

TEST_P(TextIndexTest, ReopenRebuildsTheSameIndex) {
  commit_insert("a", "red fox");
  commit_insert("b", "lazy dog");
  commit_insert("c", "the quick brown fox jumps over the lazy dog");
  TrxId t = oracle_.begin();
  ok(index_->mark_delete("b", t, true));
  oracle_.end(t);
  ok(index_->purge("b", t));
  t = oracle_.begin();
  ok(index_->mark_delete("a", t, true));
  ok(index_->insert("red fox red fox", "a", t));
  oracle_.end(t);  // not purged yet

  MemoryStorage copy = storage_;
  std::unique_ptr<TextIndex> reopened;
  open(&copy, &reopened);
  EXPECT_EQ(reopened->live_versions(), index_->live_versions());
  EXPECT_EQ(reopened->stats().doc_count, index_->stats().doc_count);
  EXPECT_EQ(reopened->stats().total_length, index_->stats().total_length);
  for (const char *term : {"red", "fox", "dog", "lazi", "quick"}) {
    EXPECT_EQ(reopened->doc_freq(term), index_->doc_freq(term)) << term;
  }
  const auto view = oracle_.read_view();
  for (const char *q : {"fox", "red fox", "lazy dog", "quick"}) {
    EXPECT_EQ(test::pk_scores(search(*reopened, q, view.get())),
              test::pk_scores(search(*index_, q, view.get())))
        << q;
    EXPECT_EQ(test::pk_scores(search(*reopened, q, nullptr)),
              test::pk_scores(search(*index_, q, nullptr)))
        << q;
  }
  // Purge works on the reopened index.
  ok(reopened->purge("a", t));
  EXPECT_EQ(reopened->live_versions(), 2u);
}

// A crash with a transaction active: recovery opens the index and rolls the
// transaction back through the same calls as a normal rollback.
TEST_P(TextIndexTest, RecoveryRollsBackActiveTransactions) {
  commit_insert("a", "red fox");
  commit_insert("b", "lazy dog");
  const TrxId t = oracle_.begin();
  ok(index_->insert("green frog", "c", t));
  ok(index_->mark_delete("b", t, true));
  ok(index_->mark_delete("a", t, true));
  ok(index_->insert("blue whale", "a", t));

  MemoryStorage crashed = storage_;
  std::unique_ptr<TextIndex> recovered;
  open(&crashed, &recovered);
  EXPECT_EQ(recovered->live_versions(), 4u);
  // Undo, newest change first.
  ok(recovered->purge("a", t));
  ok(recovered->mark_delete("a", t, false));
  ok(recovered->mark_delete("b", t, false));
  ok(recovered->purge("c", t));
  oracle_.end(t);

  EXPECT_EQ(recovered->live_versions(), 2u);
  EXPECT_EQ(recovered->stats().doc_count, 2u);
  EXPECT_EQ(recovered->stats().total_length, 4u);
  const auto view = oracle_.read_view();
  EXPECT_EQ(search(*recovered, "fox", view.get()).size(), 1u);
  EXPECT_EQ(search(*recovered, "dog", view.get()).size(), 1u);
  EXPECT_EQ(search(*recovered, "frog whale", view.get()).size(), 0u);

  // And again after the rollback: dead versions stay dead.
  MemoryStorage again = crashed;
  std::unique_ptr<TextIndex> reopened;
  open(&again, &reopened);
  EXPECT_EQ(reopened->live_versions(), 2u);
  EXPECT_EQ(search(*reopened, "frog whale", view.get()).size(), 0u);
}

TEST_P(TextIndexTest, OpenRejectsACorruptLog) {
  commit_insert("a", "red fox");
  std::string bytes;
  ok(storage_.read_manifest(&bytes));
  Manifest manifest;
  ok(decode_manifest(bytes, &manifest));
  ok(storage_.append(manifest.log, std::string("\x05\0\0\0junk", 9)));
  std::unique_ptr<TextIndex> index;
  const Status s = TextIndex::open(analyzer_.get(), options(), &storage_,
                                   &oracle_, &index);
  EXPECT_FALSE(s.is_ok());
  EXPECT_EQ(index, nullptr);
}

TEST_P(TextIndexTest, OpenRejectsACorruptManifest) {
  commit_insert("a", "red fox");
  ok(storage_.write_manifest("garbage"));
  std::unique_ptr<TextIndex> index;
  EXPECT_FALSE(TextIndex::open(analyzer_.get(), options(), &storage_,
                               &oracle_, &index)
                   .is_ok());
}

TEST_P(TextIndexTest, OpenRejectsInvalidBm25Parameters) {
  IndexOptions bad = options();
  bad.bm25.b = 1.5;
  MemoryStorage storage;
  std::unique_ptr<TextIndex> index;
  EXPECT_FALSE(
      TextIndex::open(analyzer_.get(), bad, &storage, &oracle_, &index)
          .is_ok());
  bad = options();
  bad.memtable_max_docs = 0;
  EXPECT_FALSE(
      TextIndex::open(analyzer_.get(), bad, &storage, &oracle_, &index)
          .is_ok());
}

TEST_P(TextIndexTest, Bm25ParametersAreUsed) {
  IndexOptions custom = options();
  custom.bm25.k1 = 2.0;
  custom.bm25.b = 0.3;
  MemoryStorage storage;
  std::unique_ptr<TextIndex> index;
  ok(TextIndex::open(analyzer_.get(), custom, &storage, &oracle_, &index));
  const TrxId t = oracle_.begin();
  ok(index->insert("red fox fox", "a", t));
  ok(index->insert("fox and a lot of other words here", "b", t));
  oracle_.end(t);
  const auto view = oracle_.read_view();
  std::unique_ptr<Scan> scan = index->scan("fox", view.get());
  for (const Hit &h : all_hits(*scan)) {
    const char *text =
        h.pk == "a" ? "red fox fox" : "fox and a lot of other words here";
    EXPECT_EQ(h.score,
              test::reference_score(*analyzer_, *scan, text, custom.bm25));
  }
}

// The server passes its transaction handle with each call; an index opened
// without an oracle works through the overloads that take one.
TEST_P(TextIndexTest, OracleCanBePassedPerCall) {
  MemoryStorage storage;
  std::unique_ptr<TextIndex> index;
  ok(TextIndex::open(analyzer_.get(), options(), &storage, nullptr, &index));
  const TrxId t = oracle_.begin();
  ok(index->insert("red fox", "a", t));
  ok(index->purge("a", t, oracle_));  // rollback: t is active
  oracle_.end(t);
  const TrxId u = oracle_.begin();
  ok(index->insert("red fox", "b", u));
  oracle_.end(u);
  const auto view = oracle_.read_view();
  std::unique_ptr<Scan> scan = index->scan("fox", view.get(), oracle_, 10);
  const std::vector<Hit> hits = all_hits(*scan);
  ASSERT_EQ(hits.size(), 1u);
  EXPECT_EQ(hits[0].pk, "b");
}

// Readers scan while a writer commits inserts. Every document contains the
// query term, so a reader must find exactly the writer's transactions that
// had ended when its read view was taken.
TEST_P(TextIndexTest, ConcurrentReadersSeeConsistentSnapshots) {
  constexpr int kInserts = 300;
  std::atomic<bool> done{false};
  std::thread writer([&] {
    for (int i = 0; i < kInserts; i++) {
      const TrxId t = oracle_.begin();
      EXPECT_TRUE(
          index_->insert("fox number " + std::to_string(i), std::to_string(i), t)
              .is_ok());
      oracle_.end(t);
    }
    done = true;
  });
  std::vector<std::thread> readers;
  for (int r = 0; r < 3; r++) {
    readers.emplace_back([&, r] {
      while (!done) {
        const auto view = oracle_.read_view();
        std::unique_ptr<Scan> scan = index_->scan("fox", view.get(), 1 + r * 7);
        const std::vector<Hit> hits = all_hits(*scan);
        expect_ranked(hits);
        // Before the writer started, no transaction had ended.
        EXPECT_EQ(hits.size(), view->visible.size());
      }
    });
  }
  writer.join();
  for (std::thread &t : readers) t.join();
  EXPECT_EQ(index_->live_versions(), size_t{kInserts});
}

TEST_P(TextIndexTest, SpilledDocumentsKeepTheirIds) {
  commit_insert("a", "red fox");
  const TrxId t = oracle_.begin();
  ok(index_->insert("fox fox", "b", t));
  const std::vector<Hit> locking = search("fox", nullptr);
  ASSERT_EQ(locking.size(), 2u);
  ok(index_->spill());
  EXPECT_EQ(index_->memtable_docs(), 0u);
  oracle_.end(t);
  // Hits taken before the spill still validate against the same versions.
  for (const Hit &h : locking) EXPECT_TRUE(index_->validate(h, h.ins_trx));
  const std::vector<Hit> again = search("fox", nullptr);
  ASSERT_EQ(again.size(), 2u);
  for (size_t i = 0; i < again.size(); i++) {
    EXPECT_EQ(again[i].doc, locking[i].doc);
    EXPECT_EQ(again[i].pk, locking[i].pk);
  }
}

TEST_P(TextIndexTest, ScanSurvivesASpillWhileItRuns) {
  for (int i = 0; i < 30; i++) {
    commit_insert("k" + std::to_string(i), "fox " + std::string(i % 5, 'x'));
  }
  const auto view = oracle_.read_view();
  const std::vector<Hit> expected = search("fox", view.get(), 1000);
  std::unique_ptr<Scan> scan = index_->scan("fox", view.get(), 4);
  std::vector<Hit> hits;
  for (int i = 0; i < 30; i++) {
    Hit h;
    bool eof = true;
    ok(scan->next(&h, &eof));
    if (eof) break;
    hits.push_back(h);
    if (i % 7 == 0) {
      commit_insert("new" + std::to_string(i), "fox fox fox");
      ok(index_->spill());
    }
  }
  ASSERT_EQ(test::pk_scores(hits), test::pk_scores(expected));
}

INSTANTIATE_TEST_SUITE_P(MemtableSizes, TextIndexTest,
                         ::testing::Values(size_t{1000000}, size_t{1},
                                           size_t{3}),
                         [](const ::testing::TestParamInfo<size_t> &info) {
                           return info.param > 1000
                                      ? std::string("NoSpill")
                                      : "SpillEvery" +
                                            std::to_string(info.param);
                         });

// Merging only regroups documents: with no dead documents, the merged
// index scores every query exactly like an index that never spilled.
TEST(TextIndexMergeTest, MergedIndexScoresLikeAnUnspilledOne) {
  std::string error;
  const auto analyzer = analysis::Analyzer::create("english", &error);
  ASSERT_NE(analyzer, nullptr) << error;
  FakeTrxOracle oracle;
  auto ok = [](const Status &s) { EXPECT_TRUE(s.is_ok()) << s.message(); };
  MemoryStorage plain_storage;
  MemoryStorage merged_storage;
  IndexOptions plain_options;
  IndexOptions merged_options;
  merged_options.memtable_max_docs = 3;
  merged_options.segments_per_level = 3;
  std::unique_ptr<TextIndex> plain;
  std::unique_ptr<TextIndex> merged;
  ok(TextIndex::open(analyzer.get(), plain_options, &plain_storage, &oracle,
                     &plain));
  ok(TextIndex::open(analyzer.get(), merged_options, &merged_storage, &oracle,
                     &merged));
  const std::vector<std::string> words = {"red", "fox", "dog", "lazy", "whale",
                                          "cloud", "river", "stone"};
  for (int i = 0; i < 200; i++) {
    std::string text;
    for (int j = 0; j <= i % 7; j++) text += words[(i * 7 + j * 3) % 8] + " ";
    const TrxId t = oracle.begin();
    ok(plain->insert(text, "k" + std::to_string(i), t));
    ok(merged->insert(text, "k" + std::to_string(i), t));
    oracle.end(t);
  }
  // 200 documents in segments of at most 3 x 3^level: a few levels deep,
  // and never three segments in a row at one level.
  const std::vector<uint32_t> levels = merged->segment_levels();
  EXPECT_LT(levels.size(), 12u);
  for (size_t i = 0; i + 2 < levels.size(); i++) {
    EXPECT_FALSE(levels[i] == levels[i + 1] && levels[i] == levels[i + 2]);
  }
  for (size_t i = 1; i < levels.size(); i++) EXPECT_GE(levels[i - 1], levels[i]);
  EXPECT_EQ(merged_storage.blob_count(), 1 + merged->segment_count());

  const auto view = oracle.read_view();
  for (const char *q : {"fox", "red fox", "lazy dog whale", "stone river"}) {
    std::unique_ptr<Scan> a = plain->scan(q, view.get(), 1000);
    std::unique_ptr<Scan> b = merged->scan(q, view.get(), 7);
    const std::vector<Hit> ha = all_hits(*a);
    const std::vector<Hit> hb = all_hits(*b);
    ASSERT_EQ(ha.size(), hb.size()) << q;
    for (size_t i = 0; i < ha.size(); i++) {
      EXPECT_EQ(ha[i].pk, hb[i].pk) << q << " " << i;
      EXPECT_EQ(ha[i].score, hb[i].score) << q << " " << i;
      EXPECT_EQ(ha[i].doc, hb[i].doc) << q << " " << i;
    }
  }
}

TEST(TextIndexMergeTest, EqualScoresAcrossSegmentsRankLikeOneList) {
  // Each segment is searched on its own, sharing one top k. Documents with
  // equal scores spread over several segments and the memtable must still
  // rank by id, for every batch size.
  std::string error;
  const auto analyzer = analysis::Analyzer::create("english", &error);
  ASSERT_NE(analyzer, nullptr) << error;
  FakeTrxOracle oracle;
  auto ok = [](const Status &s) { EXPECT_TRUE(s.is_ok()) << s.message(); };
  MemoryStorage plain_storage;
  MemoryStorage split_storage;
  IndexOptions plain_options;
  IndexOptions split_options;
  split_options.memtable_max_docs = 4;
  split_options.segments_per_level = 4;
  std::unique_ptr<TextIndex> plain;
  std::unique_ptr<TextIndex> split;
  ok(TextIndex::open(analyzer.get(), plain_options, &plain_storage, &oracle,
                     &plain));
  ok(TextIndex::open(analyzer.get(), split_options, &split_storage, &oracle,
                     &split));
  // Five distinct texts in turn: every text's documents score the same and
  // lie in every segment.
  const std::vector<std::string> texts = {"red fox", "red fox fox", "lazy dog",
                                          "red dog", "fox dog lazy red"};
  for (int i = 0; i < 63; i++) {
    const TrxId t = oracle.begin();
    const std::string &text = texts[static_cast<size_t>(i) % texts.size()];
    ok(plain->insert(text, "k" + std::to_string(i), t));
    ok(split->insert(text, "k" + std::to_string(i), t));
    oracle.end(t);
  }
  EXPECT_GT(split->segment_count(), 2u);
  EXPECT_EQ(plain->segment_count(), 0u);

  const auto view = oracle.read_view();
  for (const char *q : {"fox", "red fox", "lazy dog", "red dog fox"}) {
    const std::vector<Hit> want = all_hits(*plain->scan(q, view.get(), 1000));
    ASSERT_FALSE(want.empty()) << q;
    for (size_t batch : {1u, 3u, 10u, 100u}) {
      const std::vector<Hit> got = all_hits(*split->scan(q, view.get(), batch));
      ASSERT_EQ(got.size(), want.size()) << q << " " << batch;
      for (size_t i = 0; i < want.size(); i++) {
        EXPECT_EQ(got[i].doc, want[i].doc) << q << " " << batch << " " << i;
        EXPECT_EQ(got[i].pk, want[i].pk) << q << " " << batch << " " << i;
        EXPECT_EQ(got[i].score, want[i].score)
            << q << " " << batch << " " << i;
      }
    }
  }
}

TEST(TextIndexMergeTest, MergeDropsDeadDocuments) {
  std::string error;
  const auto analyzer = analysis::Analyzer::create("english", &error);
  FakeTrxOracle oracle;
  auto ok = [](const Status &s) { EXPECT_TRUE(s.is_ok()) << s.message(); };
  MemoryStorage storage;
  IndexOptions options;
  options.memtable_max_docs = 10;
  options.segments_per_level = 100;  // only dead-document rewrites
  std::unique_ptr<TextIndex> index;
  ok(TextIndex::open(analyzer.get(), options, &storage, &oracle, &index));
  for (int i = 0; i < 40; i++) {
    const TrxId t = oracle.begin();
    ok(index->insert(i % 2 ? "red fox" : "lazy dog", "k" + std::to_string(i),
                     t));
    oracle.end(t);
  }
  ASSERT_EQ(index->segment_count(), 4u);
  EXPECT_EQ(index->doc_freq("fox"), 20u);
  // Delete half of each segment: the foxes but one, and one dog. The
  // segments keep counting them.
  for (int i = 0; i < 40; i++) {
    if (i % 2 == 0 ? i % 10 != 0 : i % 10 == 9) continue;
    const TrxId t = oracle.begin();
    ok(index->mark_delete("k" + std::to_string(i), t, true));
    oracle.end(t);
    ok(index->purge("k" + std::to_string(i), t));
  }
  EXPECT_EQ(index->live_versions(), 20u);
  EXPECT_EQ(index->doc_freq("fox"), 20u);
  // Each segment is now 5 of 10 alive: merge() rewrites them all.
  ok(index->merge());
  EXPECT_EQ(index->segment_count(), 4u);
  EXPECT_EQ(index->doc_freq("fox"), 4u);
  EXPECT_EQ(index->doc_freq("dog"), 16u);
  EXPECT_EQ(index->live_versions(), 20u);
  EXPECT_EQ(storage.blob_count(), 1 + index->segment_count());

  // A segment with only dead documents disappears.
  for (int i = 0; i < 10; i++) {
    const std::string pk = "k" + std::to_string(i);
    const TrxId t = oracle.begin();
    if (index->mark_delete(pk, t, true).is_ok()) {
      oracle.end(t);
      ok(index->purge(pk, t));
    } else {
      oracle.end(t);
    }
  }
  ok(index->merge());
  EXPECT_EQ(index->segment_count(), 3u);
  EXPECT_EQ(storage.blob_count(), 1 + index->segment_count());

  // The reopened index agrees.
  MemoryStorage copy = storage;
  std::unique_ptr<TextIndex> reopened;
  ok(TextIndex::open(analyzer.get(), options, &copy, &oracle, &reopened));
  EXPECT_EQ(reopened->live_versions(), index->live_versions());
  EXPECT_EQ(reopened->doc_freq("dog"), index->doc_freq("dog"));
  EXPECT_EQ(reopened->segment_levels(), index->segment_levels());
}

// A scan keeps reading the segments it started with after a merge replaces
// them; their blobs are dropped once it is done.
TEST(TextIndexMergeTest, ScanOutlivesTheSegmentsAMergeReplaces) {
  std::string error;
  const auto analyzer = analysis::Analyzer::create("english", &error);
  FakeTrxOracle oracle;
  auto ok = [](const Status &s) { EXPECT_TRUE(s.is_ok()) << s.message(); };
  MemoryStorage storage;
  IndexOptions options;
  options.memtable_max_docs = 4;
  options.segments_per_level = 1000;
  std::unique_ptr<TextIndex> index;
  ok(TextIndex::open(analyzer.get(), options, &storage, &oracle, &index));
  for (int i = 0; i < 40; i++) {
    const TrxId t = oracle.begin();
    ok(index->insert("fox " + std::string(i % 6, 'x'), "k" + std::to_string(i),
                     t));
    oracle.end(t);
  }
  const auto view = oracle.read_view();
  std::vector<Hit> expected;
  {
    std::unique_ptr<Scan> scan = index->scan("fox", view.get(), 1000);
    expected = all_hits(*scan);
  }
  ASSERT_EQ(expected.size(), 40u);
  const size_t blobs_before = storage.blob_count();

  std::unique_ptr<Scan> scan = index->scan("fox", view.get(), 3);
  std::vector<Hit> hits;
  Hit h;
  bool eof = true;
  ok(scan->next(&h, &eof));
  hits.push_back(h);
  // Kill one of the hits still to come, then merge everything at once.
  const std::string victim = expected[10].pk;
  TrxId t = oracle.begin();
  ok(index->mark_delete(victim, t, true));
  oracle.end(t);
  ok(index->purge(victim, t));
  // Kill half of each segment so merge() rewrites them all.
  for (int i = 0; i < 40; i += 2) {
    const std::string pk = "k" + std::to_string(i);
    if (pk == victim) continue;
    t = oracle.begin();
    ok(index->mark_delete(pk, t, true));
    oracle.end(t);
    ok(index->purge(pk, t));
  }
  ok(index->merge());
  // The scan still holds the old segments.
  EXPECT_GT(storage.blob_count(), 1 + index->segment_count());
  while (true) {
    ok(scan->next(&h, &eof));
    if (eof) break;
    hits.push_back(h);
  }
  // Dead documents are gone for every reader, the scan included; the rest
  // come in the order the scan started with.
  std::vector<std::string> want;
  for (size_t i = 1; i < expected.size(); i++) {
    const int k = std::stoi(expected[i].pk.substr(1));
    if (expected[i].pk == victim || k % 2 == 0) continue;
    want.push_back(expected[i].pk);
  }
  std::vector<std::string> got;
  for (size_t i = 1; i < hits.size(); i++) got.push_back(hits[i].pk);
  EXPECT_EQ(got, want);
  scan.reset();
  ok(index->merge());  // reclaims
  EXPECT_EQ(storage.blob_count(), 1 + index->segment_count());
  EXPECT_LE(storage.blob_count(), blobs_before);
}

// DML that runs while a merge builds its segment (through the merge hook,
// which runs without the latch) reaches the merged segment: deaths, delete
// marks set and cleared, and new documents.
TEST(TextIndexMergeTest, MergeCatchesUpWithDmlDuringTheBuild) {
  std::string error;
  const auto analyzer = analysis::Analyzer::create("english", &error);
  FakeTrxOracle oracle;
  auto ok = [](const Status &s) { EXPECT_TRUE(s.is_ok()) << s.message(); };
  MemoryStorage storage;
  IndexOptions options;
  options.memtable_max_docs = 4;
  options.segments_per_level = 2;
  std::unique_ptr<TextIndex> index;
  ok(TextIndex::open(analyzer.get(), options, &storage, &oracle, &index));
  auto commit_insert = [&](const std::string &pk, const std::string &text) {
    const TrxId t = oracle.begin();
    ok(index->insert(text, pk, t));
    oracle.end(t);
    return t;
  };
  for (int i = 0; i < 4; i++) commit_insert("a" + std::to_string(i), "red fox");
  ASSERT_EQ(index->segment_count(), 1u);

  TrxId open_delete = 0;
  TrxId rolled_back = 0;
  bool hook_ran = false;
  index->set_merge_hook([&] {
    if (hook_ran) return;
    hook_ran = true;
    // a0 dies; a1 gets a delete mark that commits; a2 gets one that is
    // rolled back; b0 (in the inputs) gets one from an open transaction.
    TrxId t = oracle.begin();
    ok(index->mark_delete("a0", t, true));
    oracle.end(t);
    ok(index->purge("a0", t));
    t = oracle.begin();
    ok(index->mark_delete("a1", t, true));
    oracle.end(t);
    rolled_back = oracle.begin();
    ok(index->mark_delete("a2", rolled_back, true));
    ok(index->mark_delete("a2", rolled_back, false));
    oracle.end(rolled_back);
    open_delete = oracle.begin();
    ok(index->mark_delete("b0", open_delete, true));
    // A new document; its spill's merge finds this one in flight.
    commit_insert("c0", "red fox fox");
  });
  // The second spill makes two level-0 segments: the merge runs here.
  for (int i = 0; i < 4; i++) commit_insert("b" + std::to_string(i), "red fox");
  ASSERT_TRUE(hook_ran);
  EXPECT_EQ(index->segment_levels(), std::vector<uint32_t>{1});

  auto pks = [&](ReadView view) {
    std::unique_ptr<Scan> scan = index->scan("fox", view, 100);
    std::vector<std::string> out;
    for (const Hit &h : all_hits(*scan)) out.push_back(h.pk);
    std::sort(out.begin(), out.end());
    return out;
  };
  using Pks = std::vector<std::string>;
  const auto view = oracle.read_view();
  EXPECT_EQ(pks(view.get()),
            (Pks{"a2", "a3", "b0", "b1", "b2", "b3", "c0"}));
  // A locking read sees b0 (its delete is not committed), not a1.
  EXPECT_EQ(pks(nullptr), (Pks{"a2", "a3", "b0", "b1", "b2", "b3", "c0"}));
  // a1 is marked, a0 is gone: 8 + 1 inserted, one dead.
  EXPECT_EQ(index->live_versions(), 8u);

  // The open delete commits and is purged: the merged segment has it.
  oracle.end(open_delete);
  ok(index->purge("b0", open_delete));
  EXPECT_EQ(pks(oracle.read_view().get()),
            (Pks{"a2", "a3", "b1", "b2", "b3", "c0"}));

  // And so does the index reopened from storage.
  MemoryStorage copy = storage;
  std::unique_ptr<TextIndex> reopened;
  ok(TextIndex::open(analyzer.get(), options, &copy, &oracle, &reopened));
  std::unique_ptr<Scan> scan = reopened->scan("fox", nullptr, 100);
  std::vector<std::string> locking;
  for (const Hit &h : all_hits(*scan)) locking.push_back(h.pk);
  std::sort(locking.begin(), locking.end());
  EXPECT_EQ(locking, (Pks{"a2", "a3", "b1", "b2", "b3", "c0"}));
  EXPECT_EQ(reopened->live_versions(), index->live_versions());
  EXPECT_EQ(copy.blob_count(), 1 + reopened->segment_count());
}

TEST(TextIndexMergeTest, AllDeadSegmentIsDroppedWhenItsLastDocumentDies) {
  std::string error;
  const auto analyzer = analysis::Analyzer::create("english", &error);
  FakeTrxOracle oracle;
  auto ok = [](const Status &s) { EXPECT_TRUE(s.is_ok()) << s.message(); };
  MemoryStorage storage;
  IndexOptions options;
  options.memtable_max_docs = 2;
  options.segments_per_level = 100;
  std::unique_ptr<TextIndex> index;
  ok(TextIndex::open(analyzer.get(), options, &storage, &oracle, &index));
  for (const char *pk : {"a", "b", "c", "d"}) {
    const TrxId t = oracle.begin();
    ok(index->insert("fox", pk, t));
    oracle.end(t);
  }
  ASSERT_EQ(index->segment_count(), 2u);
  for (const char *pk : {"a", "b"}) {
    const TrxId t = oracle.begin();
    ok(index->mark_delete(pk, t, true));
    oracle.end(t);
    ok(index->purge(pk, t));
  }
  EXPECT_EQ(index->segment_count(), 1u);
  EXPECT_EQ(storage.blob_count(), 2u);
  // A rolled-back insert empties a segment the same way.
  const TrxId t = oracle.begin();
  ok(index->insert("fox", "e", t));
  ok(index->insert("fox", "f", t));
  ASSERT_EQ(index->segment_count(), 2u);
  ok(index->purge("f", t));
  ok(index->purge("e", t));
  oracle.end(t);
  EXPECT_EQ(index->segment_count(), 1u);
  EXPECT_EQ(index->live_versions(), 2u);
}

// Writers, readers and merges at once, with a tiny memtable so spills and
// merges never stop. Readers check what holds at any moment; the end state
// is checked against what the writers did.
TEST(TextIndexMergeTest, ConcurrentDmlScansAndMerges) {
  std::string error;
  const auto analyzer = analysis::Analyzer::create("english", &error);
  FakeTrxOracle oracle;
  MemoryStorage storage;
  IndexOptions options;
  options.memtable_max_docs = 3;
  options.segments_per_level = 2;
  std::unique_ptr<TextIndex> index;
  ASSERT_TRUE(
      TextIndex::open(analyzer.get(), options, &storage, &oracle, &index)
          .is_ok());

  constexpr int kWriters = 3;
  constexpr int kRowsPerWriter = 150;
  std::atomic<int> writers_left{kWriters};
  std::vector<std::set<std::string>> live(kWriters);
  std::vector<std::thread> threads;
  for (int w = 0; w < kWriters; w++) {
    threads.emplace_back([&, w] {
      std::mt19937 rng(w + 1);
      for (int i = 0; i < kRowsPerWriter; i++) {
        const std::string pk = "w" + std::to_string(w) + "-" +
                               std::to_string(i);
        TrxId t = oracle.begin();
        EXPECT_TRUE(index->insert("fox " + pk, pk, t).is_ok());
        oracle.end(t);
        live[w].insert(pk);
        // Delete an earlier row now and then; roll back some deletes.
        if (rng() % 3 == 0 && !live[w].empty()) {
          auto it = live[w].begin();
          std::advance(it, rng() % live[w].size());
          const std::string victim = *it;
          t = oracle.begin();
          EXPECT_TRUE(index->mark_delete(victim, t, true).is_ok());
          if (rng() % 4 == 0) {
            EXPECT_TRUE(index->mark_delete(victim, t, false).is_ok());
            oracle.end(t);
          } else {
            oracle.end(t);
            EXPECT_TRUE(index->purge(victim, t).is_ok());
            live[w].erase(victim);
          }
        }
      }
      writers_left--;
    });
  }
  for (int r = 0; r < 2; r++) {
    threads.emplace_back([&, r] {
      while (writers_left > 0) {
        if (r == 0) {
          EXPECT_TRUE(index->merge().is_ok());
          continue;
        }
        // A locking read: its hits are all current or delete-marked rows.
        std::unique_ptr<Scan> locking = index->scan("fox", nullptr, 7);
        const std::vector<Hit> hits = all_hits(*locking);
        expect_ranked(hits);
        std::set<std::string> seen;
        for (const Hit &h : hits) EXPECT_TRUE(seen.insert(h.pk).second);
      }
    });
  }
  for (std::thread &t : threads) t.join();

  ASSERT_TRUE(index->merge().is_ok());
  std::set<std::string> expected;
  for (const auto &l : live) expected.insert(l.begin(), l.end());
  const auto view = oracle.read_view();
  std::unique_ptr<Scan> scan = index->scan("fox", view.get(), 50);
  std::set<std::string> got;
  for (const Hit &h : all_hits(*scan)) EXPECT_TRUE(got.insert(h.pk).second);
  EXPECT_EQ(got, expected);
  EXPECT_EQ(index->live_versions(), expected.size());
  EXPECT_EQ(storage.blob_count(), 1 + index->segment_count());
  MemoryStorage copy = storage;
  std::unique_ptr<TextIndex> reopened;
  ASSERT_TRUE(
      TextIndex::open(analyzer.get(), options, &copy, &oracle, &reopened)
          .is_ok());
  EXPECT_EQ(reopened->live_versions(), expected.size());
}

// A crash at any step of a merge leaves an index that opens with the same
// contents and no blob the manifest does not name.
TEST(TextIndexMergeTest, CrashAtEveryStepOfAMerge) {
  std::string error;
  const auto analyzer = analysis::Analyzer::create("english", &error);
  FakeTrxOracle oracle;
  auto ok = [](const Status &s) { EXPECT_TRUE(s.is_ok()) << s.message(); };
  IndexOptions options;
  options.memtable_max_docs = 3;
  options.segments_per_level = 1000;  // merges only when asked
  bool merged_cleanly = false;
  for (uint64_t k = 0; k < 100 && !merged_cleanly; k++) {
    SCOPED_TRACE("crash after " + std::to_string(k) + " changes");
    MemoryStorage storage;
    std::unique_ptr<TextIndex> index;
    ok(TextIndex::open(analyzer.get(), options, &storage, &oracle, &index));
    for (int i = 0; i < 12; i++) {
      const TrxId t = oracle.begin();
      ok(index->insert(i % 3 ? "red fox" : "lazy dog", "k" + std::to_string(i),
                       t));
      oracle.end(t);
    }
    for (int i : {0, 1, 3, 4, 6, 7}) {
      const TrxId t = oracle.begin();
      ok(index->mark_delete("k" + std::to_string(i), t, true));
      oracle.end(t);
      ok(index->purge("k" + std::to_string(i), t));
    }
    const auto view = oracle.read_view();
    std::unique_ptr<Scan> scan = index->scan("fox dog", view.get(), 100);
    const std::vector<test::PkScore> before = test::pk_scores(all_hits(*scan));
    scan.reset();
    const size_t live = index->live_versions();

    storage.crash_after(k);
    const Status merge = index->merge();
    index.reset();
    MemoryStorage durable = storage;
    std::unique_ptr<TextIndex> reopened;
    ok(TextIndex::open(analyzer.get(), options, &durable, &oracle, &reopened));
    ASSERT_NE(reopened, nullptr);
    std::unique_ptr<Scan> after = reopened->scan("fox dog", view.get(), 100);
    // Scores move when a merge drops dead documents from the document
    // frequencies; the documents found do not.
    std::vector<std::string> pks_before;
    std::vector<std::string> pks_after;
    for (const auto &p : before) pks_before.push_back(p.pk);
    for (const auto &p : test::pk_scores(all_hits(*after))) {
      pks_after.push_back(p.pk);
    }
    std::sort(pks_before.begin(), pks_before.end());
    std::sort(pks_after.begin(), pks_after.end());
    EXPECT_EQ(pks_after, pks_before);
    EXPECT_EQ(reopened->live_versions(), live);
    EXPECT_EQ(durable.blob_count(), 1 + reopened->segment_count());
    // Clean: every half-dead segment rewritten, so the frequencies count
    // live documents only (k9 is the one live dog).
    merged_cleanly = merge.is_ok() && reopened->doc_freq("dog") == 1;
  }
  EXPECT_TRUE(merged_cleanly);
}

// A crash at any step of a spill leaves an index that opens with the same
// contents, whether or not the spill took effect, and no blob the manifest
// does not name.
TEST(TextIndexSpillTest, CrashAtEveryStepOfASpill) {
  std::string error;
  const auto analyzer = analysis::Analyzer::create("english", &error);
  ASSERT_NE(analyzer, nullptr) << error;
  FakeTrxOracle oracle;
  const IndexOptions options;  // no spill unless asked
  auto ok = [](const Status &s) { EXPECT_TRUE(s.is_ok()) << s.message(); };
  auto results = [](const TextIndex &index, ReadView view) {
    std::vector<test::PkScore> out;
    for (const char *q : {"fox", "dog", "red fox dog", "whale"}) {
      std::unique_ptr<Scan> scan = index.scan(q, view, 3);
      for (const auto &p : test::pk_scores(all_hits(*scan))) out.push_back(p);
      out.push_back(test::PkScore{"--", 0});
    }
    return out;
  };

  bool spilled_cleanly = false;
  for (uint64_t k = 0; k < 100 && !spilled_cleanly; k++) {
    SCOPED_TRACE("crash after " + std::to_string(k) + " changes");
    MemoryStorage storage;
    std::unique_ptr<TextIndex> index;
    ok(TextIndex::open(analyzer.get(), options, &storage, &oracle, &index));
    // A segment, then a memtable with a dead version, a delete-marked one
    // and one an open transaction inserted.
    TrxId t = oracle.begin();
    ok(index->insert("red fox", "a", t));
    ok(index->insert("lazy dog", "b", t));
    oracle.end(t);
    ok(index->spill());
    t = oracle.begin();
    ok(index->insert("fox and dog", "c", t));
    ok(index->insert("red red fox", "d", t));
    ok(index->insert("whale", "e", t));
    oracle.end(t);
    t = oracle.begin();
    ok(index->mark_delete("e", t, true));
    oracle.end(t);
    ok(index->purge("e", t));
    t = oracle.begin();
    ok(index->mark_delete("a", t, true));
    oracle.end(t);
    const TrxId open_trx = oracle.begin();
    ok(index->insert("dog dog", "f", open_trx));

    const auto view = oracle.read_view();
    const auto before = results(*index, view.get());
    const auto locking_before = results(*index, nullptr);
    const size_t live = index->live_versions();

    storage.crash_after(k);
    const Status spill = index->spill();
    index.reset();
    MemoryStorage durable = storage;
    std::unique_ptr<TextIndex> reopened;
    ok(TextIndex::open(analyzer.get(), options, &durable, &oracle,
                       &reopened));
    ASSERT_NE(reopened, nullptr);
    EXPECT_EQ(results(*reopened, view.get()), before);
    EXPECT_EQ(results(*reopened, nullptr), locking_before);
    EXPECT_EQ(reopened->live_versions(), live);
    EXPECT_EQ(durable.blob_count(), 1 + reopened->segment_count());
    // The open transaction rolls back and its version goes away.
    ok(reopened->purge("f", open_trx));
    oracle.end(open_trx);
    EXPECT_EQ(reopened->live_versions(), live - 1);
    spilled_cleanly = spill.is_ok() && reopened->segment_count() == 2 &&
                      reopened->memtable_docs() == 0;
  }
  EXPECT_TRUE(spilled_cleanly);
}

// Storage whose reads fail once a set number of them has succeeded.
class FailingReads final : public Storage {
 public:
  void fail_after(uint64_t n) {
    armed_ = true;
    reads_left_ = n;
  }
  void disarm() { armed_ = false; }

  Status create_blob(BlobId *id) override { return inner_.create_blob(id); }
  Status drop_blob(BlobId id) override { return inner_.drop_blob(id); }
  Status append(BlobId id, std::string_view bytes) override {
    return inner_.append(id, bytes);
  }
  Status overwrite(BlobId id, uint64_t offset,
                   std::string_view bytes) override {
    return inner_.overwrite(id, offset, bytes);
  }
  Status read(BlobId id, uint64_t offset, size_t length,
              std::string *out) const override {
    if (armed_) {
      if (reads_left_ == 0) return Status::error("read failed");
      reads_left_--;
    }
    return inner_.read(id, offset, length, out);
  }
  Status size(BlobId id, uint64_t *size) const override {
    return inner_.size(id, size);
  }
  Status list_blobs(std::vector<BlobId> *blobs) const override {
    return inner_.list_blobs(blobs);
  }
  Status read_manifest(std::string *manifest) const override {
    return inner_.read_manifest(manifest);
  }
  Status write_manifest(std::string_view manifest) override {
    return inner_.write_manifest(manifest);
  }

 private:
  MemoryStorage inner_;
  bool armed_ = false;
  mutable uint64_t reads_left_ = 0;
};

// An index of several merged segments and a memtable, with posting lists
// longer than one block and words that share a prefix.
class TextIndexFilterTest : public ::testing::Test {
 protected:
  void SetUp() override {
    std::string error;
    analyzer_ = analysis::Analyzer::create("simple", &error);
    ASSERT_NE(analyzer_, nullptr) << error;
    IndexOptions options;
    options.memtable_max_docs = 64;
    options.segments_per_level = 2;
    ASSERT_TRUE(
        TextIndex::open(analyzer_.get(), options, &storage_, &oracle_, &index_)
            .is_ok());
    const std::vector<std::string> words = {"fox",  "jumps", "jumper", "jumped",
                                            "lazy", "dog",   "the"};
    std::mt19937 rng(5);
    for (int i = 0; i < 600; i++) {
      std::string text;
      const int n = 3 + static_cast<int>(rng() % 8);
      for (int w = 0; w < n; w++) {
        if (w > 0) text += " ";
        text += words[rng() % words.size()];
      }
      const std::string pk = "k" + std::to_string(i);
      texts_[pk] = text;
      const TrxId t = oracle_.begin();
      ASSERT_TRUE(index_->insert(text, pk, t).is_ok());
      oracle_.end(t);
    }
    ASSERT_GT(index_->segment_count(), 1u);
    ASSERT_GT(index_->memtable_docs(), 0u);
    // A merged segment whose common words' postings span several blocks.
    uint64_t largest = 0;
    for (const SegmentStatus &seg : index_->status().segments) {
      largest = std::max(largest, seg.docs);
    }
    ASSERT_GT(largest, 2 * kBlockSize);
  }

  // The rows the scan must return: the unfiltered ranking, keeping the rows
  // whose text matches the filter.
  std::vector<std::string> expected(const query::TextMatcher &matcher,
                                    ReadView view) {
    std::vector<std::string> out;
    for (const Hit &h : all_hits(*index_->scan(kQuery, view, 1000))) {
      if (matcher.matches(texts_.at(h.pk))) out.push_back(h.pk);
    }
    return out;
  }

  static constexpr const char *kQuery = "fox dog lazy jumps jumper jumped";

  std::shared_ptr<const analysis::Analyzer> analyzer_;
  FakeTrxOracle oracle_;
  FailingReads storage_;
  std::unique_ptr<TextIndex> index_;
  std::map<std::string, std::string> texts_;
};

TEST_F(TextIndexFilterTest, PhrasesMatchTheReferenceAcrossBlocks) {
  const auto view = oracle_.read_view();
  for (const char *filter :
       {"\"lazy dog\"", "fox <-> jum*", "jum* <-> jum*", "jum* <2> fox",
        "!\"fox jumps\"", "dog & !(jum* <-> jum*)",
        "fox <-> jum* | lazy <-> lazy"}) {
    std::string error;
    std::optional<query::TextMatcher> matcher =
        query::TextMatcher::parse(analyzer_, filter, &error);
    ASSERT_TRUE(matcher.has_value()) << filter << ": " << error;
    const std::vector<std::string> want = expected(*matcher, view.get());
    EXPECT_FALSE(want.empty()) << filter;
    std::unique_ptr<Scan> scan = index_->scan(
        kQuery, view.get(), 1 + want.size() / 7, &matcher->query());
    std::vector<std::string> got;
    for (const Hit &h : all_hits(*scan)) got.push_back(h.pk);
    EXPECT_EQ(got, want) << filter;
  }
}

// A read that fails while a filter is decided ends the scan with an error;
// it never changes which rows the scan returns, also under a NOT.
TEST_F(TextIndexFilterTest, ReadErrorInAFilterNeverReturnsWrongRows) {
  const auto view = oracle_.read_view();
  for (const char *filter :
       {"\"lazy dog\"", "!\"lazy dog\"", "!(fox <-> jum*) & dog"}) {
    std::string error;
    std::optional<query::TextMatcher> matcher =
        query::TextMatcher::parse(analyzer_, filter, &error);
    ASSERT_TRUE(matcher.has_value()) << filter << ": " << error;
    const std::vector<std::string> want = expected(*matcher, view.get());
    bool failed = false;
    bool completed = false;
    for (uint64_t n = 0; !completed; n++) {
      ASSERT_LT(n, 100000u) << filter;
      storage_.fail_after(n);
      std::unique_ptr<Scan> scan =
          index_->scan(kQuery, view.get(), 50, &matcher->query());
      std::vector<std::string> got;
      Status s;
      while (true) {
        Hit hit;
        bool eof = false;
        s = scan->next(&hit, &eof);
        if (!s.is_ok() || eof) break;
        got.push_back(hit.pk);
      }
      storage_.disarm();
      if (!s.is_ok()) {
        failed = true;
        // What came before the error is a prefix of the right answer.
        ASSERT_LE(got.size(), want.size()) << filter << " after " << n;
        EXPECT_TRUE(std::equal(got.begin(), got.end(), want.begin()))
            << filter << " after " << n << " reads";
      } else {
        completed = true;
        EXPECT_EQ(got, want) << filter << " after " << n << " reads";
      }
    }
    EXPECT_TRUE(failed) << filter;
  }
}

}  // namespace
}  // namespace vts::index
