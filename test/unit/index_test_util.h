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

#ifndef VTS_TEST_UNIT_INDEX_TEST_UTIL_H
#define VTS_TEST_UNIT_INDEX_TEST_UTIL_H

#include <gtest/gtest.h>

#include <algorithm>
#include <map>
#include <optional>
#include <ostream>
#include <string>
#include <string_view>
#include <vector>

#include "analysis/analyzer.h"
#include "index/text_index.h"
#include "scoring/bm25.h"

namespace vts::index::test {

// Every hit of a scan, in the order returned.
inline std::vector<Hit> all_hits(Scan &scan) {
  std::vector<Hit> out;
  while (true) {
    Hit hit;
    bool eof = false;
    const Status s = scan.next(&hit, &eof);
    EXPECT_TRUE(s.is_ok()) << s.message();
    if (!s.is_ok() || eof) return out;
    out.push_back(hit);
  }
}

// The score a document with this text must get in scan, computed directly
// from the scan's statistics: terms are added in query order like
// scoring::top_k does, so the result is bit-identical. std::nullopt if the
// text contains no query term.
inline std::optional<double> reference_score(const analysis::Analyzer &analyzer,
                                             const Scan &scan,
                                             std::string_view text,
                                             const scoring::Bm25Params &params =
                                                 {}) {
  std::map<std::string, uint32_t, std::less<>> tf;
  uint32_t length = 0;
  analyzer.analyze(text, [&](const analysis::Token &t) {
    tf[std::string(t.term)]++;
    length++;
  });
  double sum = 0.0;
  bool matched = false;
  for (size_t i = 0; i < scan.terms().size(); i++) {
    const auto it = tf.find(scan.terms()[i].term);
    if (it == tf.end()) continue;
    matched = true;
    const scoring::TermScorer scorer(params, scan.stats(), scan.doc_freq(i),
                                     scan.terms()[i].weight);
    sum += scorer.score(it->second, scoring::encode_length(length));
  }
  if (!matched) return std::nullopt;
  return sum;
}

struct PkScore {
  std::string pk;
  double score;
  bool operator==(const PkScore &) const = default;
};

inline std::ostream &operator<<(std::ostream &os, const PkScore &p) {
  return os << "{" << p.pk << ", " << p.score << "}";
}

// Sorted by score descending, then key, so results with equal
// scores compare equal whatever order they came in.
inline std::vector<PkScore> canonical(std::vector<PkScore> v) {
  std::sort(v.begin(), v.end(), [](const PkScore &a, const PkScore &b) {
    return a.score > b.score || (a.score == b.score && a.pk < b.pk);
  });
  return v;
}

inline std::vector<PkScore> pk_scores(const std::vector<Hit> &hits) {
  std::vector<PkScore> out;
  for (const Hit &h : hits) out.push_back(PkScore{h.pk, h.score});
  return out;
}

// What a scan over rows (key to text) must return.
inline std::vector<PkScore> expected_hits(
    const analysis::Analyzer &analyzer, const Scan &scan,
    const std::map<std::string, std::string> &rows) {
  std::vector<PkScore> out;
  for (const auto &[pk, text] : rows) {
    const std::optional<double> s = reference_score(analyzer, scan, text);
    if (s) out.push_back(PkScore{pk, *s});
  }
  return canonical(std::move(out));
}

// Checks the order a scan must return hits in: score descending, then
// document ascending, each document once.
inline void expect_ranked(const std::vector<Hit> &hits) {
  for (size_t i = 1; i < hits.size(); i++) {
    const Hit &a = hits[i - 1];
    const Hit &b = hits[i];
    EXPECT_TRUE(a.score > b.score || (a.score == b.score && a.doc < b.doc))
        << "hit " << i << ": doc " << b.doc << " score " << b.score
        << " after doc " << a.doc << " score " << a.score;
  }
}

}  // namespace vts::index::test

#endif  // VTS_TEST_UNIT_INDEX_TEST_UTIL_H
