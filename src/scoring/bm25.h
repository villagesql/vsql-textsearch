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

// BM25 scoring.
//
//   score(d) = sum over query terms t of
//              count(t) * IDF(t) * tf * (k1 + 1) / (tf + K(d))
//   K(d)     = k1 * (1 - b + b * length(d) / average length)
//   IDF(t)   = ln(1 + (N - df + 0.5) / (df + 0.5))
//
// Document lengths are stored as one byte (encode_length): exact below 24,
// then four significant bits, so a decoded length is at most 1/8 below the
// real one. This is the same encoding as Lucene's "SmallFloat" byte4, so
// scores match Lucene's and Anserini's for the same analysis.

#ifndef VTS_SCORING_BM25_H
#define VTS_SCORING_BM25_H

#include <array>
#include <cstdint>

namespace vts::scoring {

struct Bm25Params {
  static constexpr double kMinK1 = 0.0;
  static constexpr double kMaxK1 = 10.0;
  static constexpr double kMinB = 0.0;
  static constexpr double kMaxB = 1.0;

  double k1 = 1.2;
  double b = 0.75;

  bool valid() const {
    return k1 >= kMinK1 && k1 <= kMaxK1 && b >= kMinB && b <= kMaxB;
  }
};

// Statistics of the indexed documents. These are physical statistics of the
// index (live documents and their total length), not filtered by a reader's
// snapshot.
struct CollectionStats {
  uint64_t doc_count = 0;
  uint64_t total_length = 0;

  // Average document length; 1 for an empty collection.
  double average_length() const;
};

// IDF of a term found in doc_freq of doc_count documents. doc_freq is capped
// at doc_count (the dictionary can count documents deleted but not yet
// merged away), so the result is always positive.
double idf(uint64_t doc_count, uint64_t doc_freq);

// One-byte document length. Lengths above 2^31 - 1 are treated as 2^31 - 1.
uint8_t encode_length(uint64_t length);
uint32_t decode_length(uint8_t norm);

// Scores one query term. score() is increasing in tf and decreasing in norm,
// so score(max tf, min norm) bounds the score of any document in a set.
class TermScorer {
 public:
  // query_weight: how often the query contains the term, or more generally
  // the factor the term's score is multiplied by.
  TermScorer(const Bm25Params &params, const CollectionStats &stats,
             uint64_t doc_freq, double query_weight = 1.0);

  // 0 when tf is 0.
  double score(uint32_t tf, uint8_t norm) const {
    if (tf == 0) return 0.0;
    const double f = static_cast<double>(tf);
    return weight_ * f / (f + length_factor_[norm]);
  }

  double weight() const { return weight_; }

 private:
  double weight_;  // query_weight * IDF * (k1 + 1)
  std::array<double, 256> length_factor_;  // K(d) for each norm byte
};

}  // namespace vts::scoring

#endif  // VTS_SCORING_BM25_H
