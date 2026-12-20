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


#include "query/text_matcher.h"

#include <gtest/gtest.h>

#include <memory>
#include <string>

#include "vef/query_value.h"

namespace vts::query {
namespace {

using analysis::Analyzer;

std::shared_ptr<const Analyzer> make(const char *spec) {
  std::string error;
  std::shared_ptr<const Analyzer> a = Analyzer::create(spec, &error);
  EXPECT_NE(a, nullptr) << error;
  return a;
}

TextMatcher matcher(std::shared_ptr<const Analyzer> analyzer,
                    std::string_view filter) {
  std::string error;
  std::optional<TextMatcher> m =
      TextMatcher::parse(std::move(analyzer), filter, &error);
  EXPECT_TRUE(m.has_value()) << filter << ": " << error;
  return std::move(*m);
}

constexpr std::string_view kFox = "The quick brown fox jumps over the lazy dog";

TEST(TextMatcherTest, Operators) {
  const auto simple = make("simple");
  EXPECT_TRUE(matcher(simple, "fox & dog").matches(kFox));
  EXPECT_FALSE(matcher(simple, "fox & cat").matches(kFox));
  EXPECT_TRUE(matcher(simple, "cat | dog").matches(kFox));
  EXPECT_FALSE(matcher(simple, "fox & !dog").matches(kFox));
  EXPECT_TRUE(matcher(simple, "!cat").matches(kFox));
  EXPECT_TRUE(matcher(simple, "(cat | fox) & lazy").matches(kFox));
  EXPECT_TRUE(matcher(simple, "fox dog").matches(kFox));  // implicit &
}

TEST(TextMatcherTest, PhrasesAndPrefixes) {
  const auto simple = make("simple");
  EXPECT_TRUE(matcher(simple, "\"lazy dog\"").matches(kFox));
  EXPECT_FALSE(matcher(simple, "\"dog lazy\"").matches(kFox));
  EXPECT_TRUE(matcher(simple, "brown <-> fox").matches(kFox));
  EXPECT_TRUE(matcher(simple, "quick <2> fox").matches(kFox));
  EXPECT_FALSE(matcher(simple, "quick <3> fox").matches(kFox));
  EXPECT_TRUE(matcher(simple, "jum*").matches(kFox));
  EXPECT_FALSE(matcher(simple, "jx*").matches(kFox));
}

TEST(TextMatcherTest, UsesTheAnalyzer) {
  // The english analyzer stems and drops stopwords, in the filter and in
  // the text alike.
  const auto english = make("english");
  EXPECT_TRUE(matcher(english, "jumping & foxes").matches(kFox));
  EXPECT_TRUE(matcher(english, "\"over the lazy\"").matches(kFox));
  // A filter of stopwords only matches nothing.
  EXPECT_FALSE(matcher(english, "the").matches(kFox));
}

TEST(TextMatcherTest, SyntaxErrors) {
  std::string error;
  for (const char *bad : {"fox &", "(fox", "fox | | dog", "\"fox"}) {
    error.clear();
    EXPECT_FALSE(TextMatcher::parse(make("simple"), bad, &error).has_value())
        << bad;
    EXPECT_FALSE(error.empty()) << bad;
  }
}

TEST(QueryValueTest, RoundTrip) {
  for (const char *text : {"+lazy -fox", "a:b 12:", ""}) {
    const std::string v = vef::encode_query_value(text);
    const vef::QueryValue parts = vef::decode_query_value(v);
    EXPECT_EQ(parts.text, text);
    EXPECT_TRUE(parts.operators);
  }
}

TEST(QueryValueTest, PlainTextHasNoOperators) {
  const vef::QueryValue parts = vef::decode_query_value("+lazy -fox");
  EXPECT_EQ(parts.text, "+lazy -fox");
  EXPECT_FALSE(parts.operators);
  // The same text scores differently with operators, so its key differs.
  EXPECT_NE(vef::scoring_key(parts),
            vef::scoring_key(vef::decode_query_value(
                vef::encode_query_value("+lazy -fox"))));
}

}  // namespace
}  // namespace vts::query
