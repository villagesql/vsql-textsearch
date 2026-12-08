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

#include "query/query.h"

#include <gtest/gtest.h>

#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace vts::query {
namespace {

using analysis::Analyzer;

class QueryTest : public testing::Test {
 protected:
  void SetUp() override {
    std::string error;
    simple_ = Analyzer::create("simple", &error);
    english_ = Analyzer::create("english", &error);
    ASSERT_NE(simple_, nullptr);
    ASSERT_NE(english_, nullptr);
  }

  // Canonical form of text parsed with analyzer; fails the test on error.
  std::string canon(const Analyzer &analyzer, std::string_view text) {
    std::string error;
    const auto q = BooleanQuery::parse(analyzer, text, &error);
    EXPECT_TRUE(q.has_value()) << text << ": " << error;
    return q ? q->to_string() : "<error>";
  }
  std::string simple(std::string_view text) { return canon(*simple_, text); }
  std::string english(std::string_view text) { return canon(*english_, text); }

  // The parse error for text.
  std::string error_of(std::string_view text) {
    std::string error;
    EXPECT_FALSE(BooleanQuery::parse(*simple_, text, &error).has_value())
        << text;
    return error;
  }

  BooleanQuery parse(std::string_view text) {
    std::string error;
    auto q = BooleanQuery::parse(*simple_, text, &error);
    EXPECT_TRUE(q.has_value()) << text << ": " << error;
    return std::move(*q);
  }

  std::unique_ptr<Analyzer> simple_;
  std::unique_ptr<Analyzer> english_;
};

// A parsed ranked query in short form: + or - for presence, *N for a
// weight other than 1, word* and word@N for a word's own operators,
// "a@0 b@1" for a phrase with its offsets, (...) for a group.
std::string ranked(const RankedNode &node) {
  std::string out;
  if (node.presence == RankedNode::Presence::kRequired) out += '+';
  if (node.presence == RankedNode::Presence::kExcluded) out += '-';
  switch (node.kind) {
    case RankedNode::Kind::kWord:
      out += node.word.term;
      if (node.word.prefix) out += '*';
      if (node.word.max_edits > 0) {
        out += '@' + std::to_string(node.word.max_edits);
      }
      break;
    case RankedNode::Kind::kPhrase:
      out += '"';
      for (size_t i = 0; i < node.phrase.size(); i++) {
        if (i > 0) out += ' ';
        out +=
            node.phrase[i].term + '@' + std::to_string(node.phrase[i].offset);
      }
      out += '"';
      if (node.distance > 0) out += '@' + std::to_string(node.distance);
      break;
    case RankedNode::Kind::kGroup:
      out += '(';
      for (size_t i = 0; i < node.children.size(); i++) {
        if (i > 0) out += ' ';
        out += ranked(node.children[i]);
      }
      out += ')';
  }
  if (node.weight != 1.0) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "*%g", node.weight);
    out += buf;
  }
  return out;
}

TEST_F(QueryTest, PlainTextHasNoOperators) {
  EXPECT_EQ(ranked(parse_ranked(*english_, "The running dogs run", false)),
            "(run dog run)");
  EXPECT_EQ(
      ranked(parse_ranked(*simple_, "+fox -dog >cat~1 (a b*) \"c d\"", false)),
      "(fox dog cat 1 a b c d)");
  EXPECT_EQ(ranked(parse_ranked(*english_, "the of and", false)), "()");
}

TEST_F(QueryTest, RankedOperatorsFollowInnoDb) {
  auto q = [&](std::string_view text) {
    return ranked(parse_ranked(*simple_, text, true));
  };
  EXPECT_EQ(q("+fox -dog cat"), "(+fox -dog cat)");
  // > and < weigh by 1.5, ~ by -0.5, MyISAM's factors.
  EXPECT_EQ(q(">fox <cat ~rat"), "(fox*1.5 cat*0.666667 rat*-0.5)");
  // An operator applies to the next word, spaces or not; of two in a row
  // (a syntax error in InnoDB) the last counts.
  EXPECT_EQ(q("+ fox +>dog"), "(+fox dog*1.5)");
  // Operator characters count anywhere, as InnoDB's lexer reads them.
  EXPECT_EQ(q("well-known x>y c++"), "(well -known x y*1.5 c)");
  EXPECT_EQ(q("e-mail*"), "(e -mail*)");
  EXPECT_EQ(q("datab* \"lazy brown dog\" +(car automobile) -(a (b c))"),
            "(datab* \"lazy@0 brown@1 dog@2\" +(car automobile) -(a (b c)))");
  EXPECT_EQ(q("\"red fox\"@3 \"red\"@2"), "(\"red@0 fox@1\"@3 red)");
  // word@N, not in MySQL: close spellings, at most 2 edits.
  EXPECT_EQ(q("color@1 colr @ 2 fox@9 dog@"), "(color@1 colr@2 fox@2 dog)");
  // A missing ) closes the group at the end; a stray ) or * is skipped.
  EXPECT_EQ(q("+(fox dog"), "(+(fox dog))");
  EXPECT_EQ(q("fox) * dog"), "(fox dog)");
  // A one-word phrase is a word; a stopword drops out with its operator.
  EXPECT_EQ(ranked(parse_ranked(*english_, "+\"dogs\" +the", true)), "(+dog)");
}

TEST_F(QueryTest, WithinDistance) {
  EXPECT_TRUE(within_distance({{0}, {3}}, 4));
  EXPECT_FALSE(within_distance({{0}, {3}}, 3));
  EXPECT_FALSE(within_distance({{0}, {1}}, 1));
  EXPECT_TRUE(within_distance({{10, 20}, {1, 17}, {19}}, 4));  // 17..20
  EXPECT_FALSE(within_distance({{1}, {}}, 5));
  // As in InnoDB, "fox fox"@N is found by one fox.
  EXPECT_TRUE(within_distance({{4}, {4}}, 2));
}

TEST_F(QueryTest, EditDistance) {
  EXPECT_EQ(edit_distance("fox", "fox", 2), 0u);
  EXPECT_EQ(edit_distance("fox", "box", 2), 1u);
  EXPECT_EQ(edit_distance("fox", "ofx", 2), 1u);  // a swap is one edit
  EXPECT_EQ(edit_distance("fox", "fx", 2), 1u);
  EXPECT_EQ(edit_distance("fox", "foxes", 2), 2u);
  EXPECT_EQ(edit_distance("fox", "cat", 2), 3u);    // over the limit
  EXPECT_EQ(edit_distance("café", "cafe", 2), 1u);  // code points
}

TEST_F(QueryTest, Operators) {
  EXPECT_EQ(simple("cat & dog"), "'cat' & 'dog'");
  EXPECT_EQ(simple("cat dog"), "'cat' & 'dog'");  // implicit AND
  EXPECT_EQ(simple("cat | dog"), "'cat' | 'dog'");
  EXPECT_EQ(simple("!cat"), "!'cat'");
  EXPECT_EQ(simple("  CAT  "), "'cat'");
}

TEST_F(QueryTest, PrecedenceAndGrouping) {
  EXPECT_EQ(simple("a & b | c"), "'a' & 'b' | 'c'");
  EXPECT_EQ(simple("a | b & c"), "'a' | 'b' & 'c'");
  EXPECT_EQ(simple("a & (b | c)"), "'a' & ('b' | 'c')");
  EXPECT_EQ(simple("!a & b"), "!'a' & 'b'");
  EXPECT_EQ(simple("!(a & b)"), "!('a' & 'b')");
  EXPECT_EQ(simple("!!a"), "'a'");
  EXPECT_EQ(simple("((a))"), "'a'");
}

TEST_F(QueryTest, NestedSameOperatorsFlatten) {
  EXPECT_EQ(simple("a & (b & c)"), "'a' & 'b' & 'c'");
  EXPECT_EQ(simple("(a | b) | c"), "'a' | 'b' | 'c'");
  EXPECT_EQ(parse("a & (b & c)").root().children.size(), 3u);
}

TEST_F(QueryTest, WordsAreAnalyzed) {
  EXPECT_EQ(english("Running & DOGS"), "'run' & 'dog'");
  // A word the analyzer splits becomes a phrase.
  EXPECT_EQ(simple("e-mail"), "'e' <-> 'mail'");
}

TEST_F(QueryTest, StopwordsDropOut) {
  EXPECT_EQ(english("the & cat"), "'cat'");
  EXPECT_EQ(english("cat | the"), "'cat'");
  EXPECT_EQ(english("cat & !the"), "'cat'");
  EXPECT_EQ(english("(the | of) & cat"), "'cat'");
}

TEST_F(QueryTest, EmptyQueries) {
  std::string error;
  for (const char *text : {"", "   ", "the", "the & of", "!the", "\"the of\""}) {
    const auto q = BooleanQuery::parse(*english_, text, &error);
    ASSERT_TRUE(q.has_value()) << text << ": " << error;
    EXPECT_TRUE(q->empty()) << text;
    EXPECT_EQ(q->to_string(), "") << text;
    EXPECT_TRUE(q->ranking_terms().empty()) << text;
    EXPECT_FALSE(q->guarantees_ranking_term()) << text;
  }
}

TEST_F(QueryTest, QuotedPhrases) {
  EXPECT_EQ(simple("\"quick brown fox\""), "'quick' <-> 'brown' <-> 'fox'");
  EXPECT_EQ(simple("\"fox\""), "'fox'");
  // Stopwords inside a phrase keep their positions, as in PostgreSQL.
  EXPECT_EQ(english("\"cat in the box\""), "'cat' <3> 'box'");
  EXPECT_EQ(english("\"the box\""), "'box'");
}

TEST_F(QueryTest, PhraseOperators) {
  EXPECT_EQ(simple("a <-> b"), "'a' <-> 'b'");
  EXPECT_EQ(simple("a <3> b"), "'a' <3> 'b'");
  EXPECT_EQ(simple("a <0> b"), "'a' <0> 'b'");
  EXPECT_EQ(simple("a <-> b <-> c"), "'a' <-> 'b' <-> 'c'");
  EXPECT_EQ(simple("a <2> b <-> c"), "'a' <2> 'b' <-> 'c'");
  // Distances count from the end of a quoted phrase.
  EXPECT_EQ(simple("\"a b\" <-> c"), "'a' <-> 'b' <-> 'c'");
  // A stopword operand still takes a position.
  EXPECT_EQ(english("cat <-> the <-> dog"), "'cat' <2> 'dog'");
  EXPECT_EQ(english("the <-> dog"), "'dog'");
  // Phrases bind tighter than &.
  EXPECT_EQ(simple("a <-> b & c"), "'a' <-> 'b' & 'c'");
}

TEST_F(QueryTest, Prefixes) {
  EXPECT_EQ(simple("datab*"), "'datab':*");
  EXPECT_EQ(simple("datab:*"), "'datab':*");
  EXPECT_EQ(english("running*"), "'run':*");
  EXPECT_EQ(simple("big <-> dat*"), "'big' <-> 'dat':*");
  // On a word split into a phrase, the prefix applies to its last term.
  EXPECT_EQ(simple("e-ma*"), "'e' <-> 'ma':*");
}

TEST_F(QueryTest, MixedQuery) {
  EXPECT_EQ(simple("(cat | dog) & !\"hot dog\""),
            "('cat' | 'dog') & !('hot' <-> 'dog')");
}

// The canonical form parses back to the same query.
TEST_F(QueryTest, CanonicalFormRoundTrips) {
  for (const char *text :
       {"cat & dog", "a | b & c", "a & (b | c)", "!(a & b) | c",
        "\"quick brown fox\" & !lazy", "a <3> b <-> c", "datab* | x",
        "!(a <-> b) & (c | !d)", "it's & o'brien"}) {
    const BooleanQuery q = parse(text);
    const BooleanQuery again = parse(q.to_string());
    EXPECT_EQ(again.root(), q.root()) << text << " -> " << q.to_string();
  }
}

TEST_F(QueryTest, SingleQuotedTerms) {
  EXPECT_EQ(simple("it's"), "'it''s'");
  EXPECT_EQ(simple("'it''s'"), "'it''s'");
  EXPECT_EQ(simple("'Cat' & 'dog':*"), "'cat' & 'dog':*");
  EXPECT_EQ(simple("'dog'*"), "'dog':*");
  // Quoted text still goes through the analyzer.
  EXPECT_EQ(simple("'big dog'"), "'big' <-> 'dog'");
  EXPECT_NE(error_of("'unterminated").find("unterminated"), std::string::npos);
}

TEST_F(QueryTest, SyntaxErrors) {
  const char *cases[] = {
      "(",           "(a",          "a)",           "a &",
      "& a",         "a | | b",     "()",           "\"unterminated",
      "a <-> (b)",   "(a | b) <-> c", "a <x> b",    "a <->",
      "a <20000> b", "*",           "a *",          "!",
      "a <-> !b",    "a <- b",      "a < > b",      "a <3 b",
  };
  for (const char *text : cases) {
    EXPECT_FALSE(error_of(text).empty()) << text;
  }
  EXPECT_NE(error_of("(a").find("missing ')'"), std::string::npos);
  EXPECT_NE(error_of("\"abc").find("unterminated"), std::string::npos);
  EXPECT_NE(error_of("(a|b) <-> c").find("phrase operators"),
            std::string::npos);
}

TEST_F(QueryTest, RankingTerms) {
  EXPECT_EQ(parse("cat & !dog | \"hot fish\" & cat").ranking_terms(),
            (std::vector<RankingTerm>{
                {"cat", false}, {"hot", false}, {"fish", false}}));
  EXPECT_EQ(parse("datab* & data").ranking_terms(),
            (std::vector<RankingTerm>{{"datab", true}, {"data", false}}));
  EXPECT_TRUE(parse("!cat").ranking_terms().empty());
}

TEST_F(QueryTest, GuaranteesRankingTerm) {
  const std::pair<const char *, bool> cases[] = {
      {"a", true},           {"!a", false},         {"a & !b", true},
      {"a | !b", false},     {"!a & !b", false},    {"(a | b) & !c", true},
      {"\"a b\"", true},     {"a <-> b | c", true}, {"!(a | b) | c", false},
      {"x* & !y", true},
  };
  for (const auto &[text, expected] : cases) {
    EXPECT_EQ(parse(text).guarantees_ranking_term(), expected) << text;
  }
}

}  // namespace
}  // namespace vts::query
