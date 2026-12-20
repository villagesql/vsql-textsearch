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

#include "analysis/analyzer.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "analysis/snowball_stemmer.h"
#include "test_util.h"

namespace vts::analysis {
namespace {

using test::analyze;
using test::terms;
using test::Tok;
using Terms = std::vector<std::string>;

std::unique_ptr<Analyzer> make(std::string_view name_or_spec) {
  std::string error;
  auto analyzer = Analyzer::create(name_or_spec, &error);
  EXPECT_NE(analyzer, nullptr) << name_or_spec << ": " << error;
  return analyzer;
}

// The error from creating an analyzer that must fail.
std::string creation_error(std::string_view name_or_spec) {
  std::string error;
  EXPECT_EQ(Analyzer::create(name_or_spec, &error), nullptr) << name_or_spec;
  return error;
}

// The text each token came from, by its byte offsets.
std::vector<std::string> sources(const Analyzer &analyzer,
                                 std::string_view text) {
  std::vector<std::string> out;
  analyzer.analyze(text, [&](const Token &t) {
    out.emplace_back(text.substr(t.start, t.end - t.start));
  });
  return out;
}

TEST(AnalyzerTest, TokensKnowWhereTheyCameFrom) {
  EXPECT_EQ(sources(*make("english"), "The Quick-brown FOXES' café"),
            (Terms{"Quick", "brown", "FOXES", "café"}));
  EXPECT_EQ(sources(*make("whitespace"), "  a\tbb  ccc "),
            (Terms{"a", "bb", "ccc"}));
  EXPECT_EQ(sources(*make("ngram2"), "abc 中文字"),
            (Terms{"ab", "bc", "中文", "文字"}));
}

// These strings are recorded in every index built with these analyzers; a
// change here means existing indexes no longer match, so each must come with
// a version bump.
TEST(AnalyzerTest, BuiltinSpecsAreStable) {
  const std::pair<const char *, const char *> cases[] = {
      {"simple", "simple@1: unicode@1 | lowercase@1"},
      {"standard",
       "standard@1: unicode@1 | lowercase@1 | length@1(1,255)"},
      {"whitespace", "whitespace@1: whitespace@1"},
      {"ngram2", "ngram2@1: ngram@1(2) | lowercase@1"},
      {"ngram3", "ngram3@1: ngram@1(3) | lowercase@1"},
      {"english",
       "english@1: unicode@1 | lowercase@1 | length@1(1,255) | "
       "stopwords@1(english) | snowball@1(english)"},
      {"german",
       "german@1: unicode@1 | lowercase@1 | length@1(1,255) | "
       "stopwords@1(german) | snowball@1(german)"},
      // No PostgreSQL stopword list for Porter, Greek or Arabic.
      {"porter",
       "porter@1: unicode@1 | lowercase@1 | length@1(1,255) | "
       "snowball@1(porter)"},
      {"greek",
       "greek@1: unicode@1 | lowercase@1 | length@1(1,255) | "
       "snowball@1(greek)"},
  };
  for (const auto &[name, spec] : cases) {
    const auto analyzer = make(name);
    ASSERT_NE(analyzer, nullptr);
    EXPECT_EQ(analyzer->spec().to_string(), spec) << name;
  }
}

TEST(AnalyzerTest, BuiltinNames) {
  const std::vector<std::string> names = Analyzer::builtin_names();
  EXPECT_TRUE(std::is_sorted(names.begin(), names.end()));
  EXPECT_EQ(names.size(), 6u + SnowballStemmer::languages().size());
  for (const char *expected : {"simple", "standard", "english", "ngram2"}) {
    EXPECT_NE(std::find(names.begin(), names.end(), expected), names.end())
        << expected;
  }
}

// Every built-in analyzer can be created, and so can its spec string, giving
// an identical spec: an index can always rebuild its analyzer from what it
// recorded.
TEST(AnalyzerTest, EveryBuiltinRebuildsFromItsSpecString) {
  for (const std::string &name : Analyzer::builtin_names()) {
    const auto by_name = make(name);
    ASSERT_NE(by_name, nullptr);
    const auto by_spec = make(by_name->spec().to_string());
    ASSERT_NE(by_spec, nullptr);
    EXPECT_EQ(by_spec->spec(), by_name->spec()) << name;
    EXPECT_EQ(Analyzer::builtin_spec(name), by_name->spec()) << name;
  }
}

TEST(AnalyzerTest, EnglishPipeline) {
  const auto english = make("english");
  ASSERT_NE(english, nullptr);
  // The, and and THE are stopwords; their positions stay as gaps.
  EXPECT_EQ(analyze(*english, "The Running Dogs' bowls, and THE cats!"),
            (std::vector<Tok>{{"run", 1}, {"dog", 2}, {"bowl", 3}, {"cat", 6}}));
}

TEST(AnalyzerTest, DocumentsAndQueriesMeetOnStems) {
  const auto english = make("english");
  ASSERT_NE(english, nullptr);
  EXPECT_EQ(terms(analyze(*english, "running")), terms(analyze(*english, "runs")));
  EXPECT_EQ(terms(analyze(*english, "Databases")),
            terms(analyze(*english, "database")));
}

TEST(AnalyzerTest, SimpleKeepsStopwords) {
  const auto simple = make("simple");
  ASSERT_NE(simple, nullptr);
  EXPECT_EQ(terms(analyze(*simple, "The Running Dogs")),
            (Terms{"the", "running", "dogs"}));
}

TEST(AnalyzerTest, LanguageChainsUseTheirStemmer) {
  // The chain must hand the lowercased word to the language's own stemmer.
  struct Case {
    const char *language;
    const char *input;
    const char *lowercased;
  };
  const Case cases[] = {
      {"german", "Häuser", "häuser"},
      {"russian", "Красивые", "красивые"},
      {"spanish", "Canciones", "canciones"},
      {"swedish", "Flickorna", "flickorna"},
  };
  for (const Case &c : cases) {
    const auto analyzer = make(c.language);
    ASSERT_NE(analyzer, nullptr);
    std::string expected;
    SnowballStemmer::find(c.language)->stem(c.lowercased, &expected);
    EXPECT_EQ(terms(analyze(*analyzer, c.input)), Terms{expected})
        << c.language;
  }
}

TEST(AnalyzerTest, StandardDropsLongTermsButKeepsPositions) {
  const auto standard = make("standard");
  ASSERT_NE(standard, nullptr);
  const std::string long_word(256, 'x');
  EXPECT_EQ(analyze(*standard, "a " + long_word + " b"),
            (std::vector<Tok>{{"a", 0}, {"b", 2}}));
  EXPECT_EQ(analyze(*standard, std::string(255, 'y')).size(), 1u);
}

TEST(AnalyzerTest, TermsOverMaxBytesAreDropped) {
  const auto raw = make("raw@1: whitespace@1");
  ASSERT_NE(raw, nullptr);
  const std::string fits(kMaxTermBytes, 'a');
  const std::string too_long(kMaxTermBytes + 1, 'b');
  EXPECT_EQ(analyze(*raw, fits + " " + too_long + " c"),
            (std::vector<Tok>{{fits, 0}, {"c", 2}}));
}

TEST(AnalyzerTest, Ngram) {
  const auto ngram2 = make("ngram2");
  ASSERT_NE(ngram2, nullptr);
  EXPECT_EQ(terms(analyze(*ngram2, "ABcd 机器学习")),
            (Terms{"ab", "bc", "cd", "机器", "器学", "学习"}));
}

TEST(AnalyzerTest, CustomSpec) {
  const auto custom = make("mine@7: unicode@1 | length@1(2,3)");
  ASSERT_NE(custom, nullptr);
  EXPECT_EQ(custom->spec().name, "mine");
  EXPECT_EQ(custom->spec().version, 7u);
  EXPECT_EQ(terms(analyze(*custom, "a Bb ccc dddd")), (Terms{"Bb", "ccc"}));
}

TEST(AnalyzerTest, EmptyAndUnanalyzableInput) {
  const auto english = make("english");
  ASSERT_NE(english, nullptr);
  EXPECT_TRUE(analyze(*english, "").empty());
  EXPECT_TRUE(analyze(*english, "!!! ... ---").empty());
  EXPECT_TRUE(analyze(*english, "the and of").empty());
  EXPECT_TRUE(analyze(*english, "\xFF\xFE\xC3").empty());
}

TEST(AnalyzerTest, UnknownNamesAndComponents) {
  EXPECT_NE(creation_error("klingon").find("unknown analyzer"),
            std::string::npos);
  EXPECT_NE(creation_error("x@1: nosuch@1").find("unknown tokenizer"),
            std::string::npos);
  EXPECT_NE(creation_error("x@1: unicode@1 | nosuch@1")
                .find("unknown filter"),
            std::string::npos);
  EXPECT_NE(creation_error("x@1: unicode@1 | stopwords@1(klingon)")
                .find("unknown stopword list"),
            std::string::npos);
  EXPECT_NE(creation_error("x@1: unicode@1 | snowball@1(klingon)")
                .find("unknown Snowball language"),
            std::string::npos);
  EXPECT_FALSE(creation_error("not a spec: !!").empty());
}

TEST(AnalyzerTest, UnsupportedVersionsAreRejected) {
  // An index recorded with a component version this build does not have
  // must not be opened with a different analysis.
  const std::string error = creation_error("x@1: unicode@3 | lowercase@1");
  EXPECT_NE(error.find("unicode@3"), std::string::npos) << error;
  EXPECT_NE(error.find("unicode@2"), std::string::npos) << error;
  EXPECT_FALSE(creation_error("x@1: unicode@0 | lowercase@1").empty());
  EXPECT_FALSE(creation_error("x@1: unicode@1 | lowercase@9").empty());
  EXPECT_FALSE(
      creation_error("x@1: unicode@1 | snowball@2(english)").empty());
}

TEST(AnalyzerTest, InvalidArguments) {
  const char *cases[] = {
      "x@1: unicode@1(1)",                 // takes no arguments
      "x@1: ngram@1",                      // needs n
      "x@1: ngram@1(0)",                   // n out of range
      "x@1: ngram@1(17)",                  // n out of range
      "x@1: ngram@1(two)",                 // not a number
      "x@1: ngram@1(2,3)",                 // too many arguments
      "x@1: unicode@1 | length@1(1)",      // needs min and max
      "x@1: unicode@1 | length@1(0,5)",    // min below 1
      "x@1: unicode@1 | length@1(5,4)",    // max below min
      "x@1: unicode@1 | length@1(1,9999)", // max above kMaxTermBytes
      "x@1: unicode@1 | lowercase@1(x)",   // takes no arguments
      "x@1: unicode@1 | stopwords@1",      // needs a list
      "x@1: unicode@1 | snowball@1",       // needs a language
  };
  for (const char *spec : cases) {
    EXPECT_FALSE(creation_error(spec).empty()) << spec;
  }
}

TEST(AnalyzerTest, ConcurrentUseGivesIdenticalResults) {
  const auto english = make("english");
  ASSERT_NE(english, nullptr);
  std::string text;
  for (int i = 0; i < 200; i++) {
    text += "Running dogs chase the quick foxes over lazy databases ";
  }
  const std::vector<Tok> expected = analyze(*english, text);
  ASSERT_FALSE(expected.empty());

  std::vector<std::thread> threads;
  std::vector<int> mismatches(8, 0);
  for (int t = 0; t < 8; t++) {
    threads.emplace_back([&, t] {
      for (int round = 0; round < 25; round++) {
        if (analyze(*english, text) != expected) mismatches[t]++;
      }
    });
  }
  for (std::thread &thread : threads) thread.join();
  for (int t = 0; t < 8; t++) EXPECT_EQ(mismatches[t], 0) << "thread " << t;
}

// The analyzer Anserini uses by default: possessives removed before
// lowercase, Lucene's 33 stopwords, the original Porter stemmer.
TEST(AnalyzerTest, LuceneEnglish) {
  const auto analyzer = make("lucene_english");
  ASSERT_NE(analyzer, nullptr);
  EXPECT_EQ(analyzer->spec().to_string(),
            "lucene_english@1: unicode@2 | possessive@1 | lowercase@1 | "
            "stopwords@1(lucene_english) | porter_c@1");
  EXPECT_EQ(test::terms(test::analyze(
                *analyzer, "John's dogs AREN'T running in THE garden")),
            (std::vector<std::string>{"john", "dog", "aren't", "run", "garden"}));
  // Curly and fullwidth apostrophes, and an upper-case S.
  EXPECT_EQ(test::terms(test::analyze(
                *analyzer, "Mary\xE2\x80\x99s cat\xEF\xBC\x87s JOHN'S")),
            (std::vector<std::string>{"mari", "cat", "john"}));
  // Only Lucene's 33 words are stopwords: "my" and "from" stay.
  EXPECT_EQ(test::terms(test::analyze(*analyzer, "from my house")),
            (std::vector<std::string>{"from", "my", "hous"}));
  // Porter, not Porter2 (english): "generously" differs.
  EXPECT_EQ(test::terms(test::analyze(*analyzer, "generously")),
            (std::vector<std::string>{"gener"}));
  // Expected outputs below are what Lucene 10.5 (StandardTokenizer,
  // EnglishPossessiveFilter, LowerCaseFilter, StopFilter, PorterStemFilter)
  // produces for the same text.
  EXPECT_EQ(test::terms(test::analyze(
                *analyzer, "LDL:HDL ratio a: b 12:30 \xC2\xA9 2013 "
                           "Elsevier\xE2\x84\xA2 at 3.3 \xE2\x84\xAB")),
            (std::vector<std::string>{"ldl:hdl", "ratio", "b", "12", "30",
                                      "\xC2\xA9", "2013", "elsevi",
                                      "\xE2\x84\xA2", "3.3", "\xC3\xA5"}));
  EXPECT_EQ(test::terms(test::analyze(
                *analyzer, "\xE2\x84\xA6 \xE2\x84\x93 \xE2\x84\xAA")),
            (std::vector<std::string>{"\xCF\x89", "\xE2\x84\x93", "k"}));
}

}  // namespace
}  // namespace vts::analysis
