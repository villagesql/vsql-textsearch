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

// Queries: the terms of a ranked query, and Boolean queries.
//
// Boolean query syntax (follows PostgreSQL tsquery operators):
//
//   a & b        both                    a | b        either
//   !a           not                     (a | b) & c  grouping
//   a b          both (implicit &)       "a b c"      phrase
//   a <-> b      b right after a         a <3> b      b three positions after a
//   datab*       prefix (also datab:*)
//   'it''s'      a term in single quotes ('' is a quote), as to_string()
//                writes it; 'datab':* is a quoted prefix
//
// Precedence, highest first: !, the phrase operators, &, |. Every word and
// quoted phrase goes through the index's analyzer, so it is case folded,
// stemmed and filtered like the indexed text: a word that is a stopword
// disappears from the query (and its operator with it), and a word the
// analyzer splits into several terms ("e-mail") becomes a phrase. Phrase
// operators only join words and phrases.

#ifndef VTS_QUERY_QUERY_H
#define VTS_QUERY_QUERY_H

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "analysis/analyzer.h"

namespace vts::query {

// One term a ranked query scores, and its weight: how often the query
// text contains it, times its > < ~ weights, times a fuzzy match's
// similarity. A ~ word's weight is below zero.
struct QueryTerm {
  std::string term;
  double weight;
  bool operator==(const QueryTerm &) const = default;
};

// The edit distance between a and b in code points, counting a swap of two
// adjacent characters as one edit; limit + 1 if it is larger than limit.
uint32_t edit_distance(std::string_view a, std::string_view b, uint32_t limit);

// A term at a position within a phrase.
struct PhraseTerm {
  std::string term;
  uint32_t offset;  // position relative to the phrase's first term
  bool prefix;
  bool operator==(const PhraseTerm &) const = default;
};

struct Node {
  enum class Kind { kTerm, kPhrase, kAnd, kOr, kNot };

  Kind kind = Kind::kTerm;
  std::string term;                 // kTerm
  bool prefix = false;              // kTerm: match terms starting with term
  std::vector<PhraseTerm> phrase;   // kPhrase: two or more, by offset
  // kPhrase: if not 0, the words in any order, all within a run of this
  // many positions, as InnoDB's "a b"@N.
  uint32_t distance = 0;
  std::vector<Node> children;       // kAnd, kOr: two or more; kNot: one

  bool operator==(const Node &) const = default;
};

// True if positions, one sorted list for each word, hold one position of
// each word, all within a run of distance positions (the last less than
// distance after the first), as InnoDB's "a b"@N matches. As in InnoDB, a
// word given twice ("fox fox") is found by one position.
bool within_distance(const std::vector<std::vector<uint32_t>> &positions,
                     uint32_t distance);

// Ranked query syntax with operators, after InnoDB's Boolean full-text
// search (MATCH ... AGAINST (... IN BOOLEAN MODE)), read the way InnoDB's
// lexer and grammar read it (fts0blex.l, fts0pars.y):
//
//   word         rows with the word rank higher
//   +word        rows must contain the word
//   -word        rows must not contain the word
//   >word <word  the word counts 1.5 times as much, or 1 / 1.5 times, the
//                factors of MyISAM's weight table
//   ~word        the word counts against a row, -0.5 times as much; it adds
//                no rows
//   word*        every word of the index that starts with word
//   "a b c"      the phrase
//   "a b"@N      the words in any order, all within a run of N words, so
//                "a b"@2 matches the two words next to each other
//   (a b)        a group, which an operator before it applies to; it
//                matches as the whole query does: all its + parts, none of
//                its - parts, and, if it has no + part, one of its others
//   word@1 word@2  (not in MySQL, where it is a syntax error) also the
//                words of the index one or two edits away
//
// The characters * ( ) + - < > ~ @ are operators wherever they are, as in
// InnoDB: well-known is well -known. One operator applies to the next word,
// phrase or group; where InnoDB has a syntax error (two operators in a row,
// an operator with nothing after it, a ) with no group), the last operator
// counts and the rest is skipped. A group with no closing ) ends with the
// text. Each word goes through the index's analyzer: a stopword drops out
// with its operator, a word the analyzer splits gives each term the word's
// operator, and word* matches the words that start with the analyzed
// (for english, stemmed) word.

// A word of a ranked query, as the analyzer produced it.
struct RankedWord {
  std::string term;
  uint32_t max_edits = 0;  // word@N: how many edits a fuzzy match may make
  bool prefix = false;     // word*
  bool operator==(const RankedWord &) const = default;
};

// A word, phrase or group with its operators.
struct RankedNode {
  enum class Kind { kWord, kPhrase, kGroup };
  enum class Presence { kOptional, kRequired, kExcluded };

  Kind kind = Kind::kGroup;
  Presence presence = Presence::kOptional;
  double weight = 1.0;               // from > < and ~; below zero for ~
  RankedWord word;                   // kWord
  std::vector<PhraseTerm> phrase;    // kPhrase: two or more, by offset
  uint32_t distance = 0;             // kPhrase: "a b"@N, see query::Node
  std::vector<RankedNode> children;  // kGroup

  bool operator==(const RankedNode &) const = default;
};

// Ranked query text as a group. Without operators every term of the text
// is an optional word.
RankedNode parse_ranked(const analysis::Analyzer &analyzer,
                        std::string_view text, bool operators);

// A term the score can use, from the non-negated parts of a query.
struct RankingTerm {
  std::string term;
  bool prefix;
  bool operator==(const RankingTerm &) const = default;
};

class BooleanQuery {
 public:
  // Parses text. On a syntax error returns std::nullopt and sets *error. A
  // query whose words are all stopwords parses to an empty query.
  static std::optional<BooleanQuery> parse(const analysis::Analyzer &analyzer,
                                           std::string_view text,
                                           std::string *error);

  // True if no term is left (empty text, or only stopwords); such a query
  // matches nothing.
  bool empty() const { return !root_.has_value(); }
  const Node &root() const { return *root_; }

  // Canonical text, in PostgreSQL tsquery style: 'cat' & !'dog',
  // 'out' <3> 'box', 'datab':*.
  std::string to_string() const;

  // Distinct terms of the non-negated parts, in order of first occurrence.
  std::vector<RankingTerm> ranking_terms() const;

  // True if every matching document contains at least one ranking term, so
  // a ranked scan over the ranking terms' postings finds every match (with a
  // score above zero). False for queries such as !a or a | !b.
  bool guarantees_ranking_term() const;

 private:
  explicit BooleanQuery(std::optional<Node> root) : root_(std::move(root)) {}
  std::optional<Node> root_;
};

}  // namespace vts::query

#endif  // VTS_QUERY_QUERY_H
