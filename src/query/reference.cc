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

#include "query/reference.h"

#include <algorithm>

namespace vts::query {

DocumentTerms DocumentTerms::analyze(const analysis::Analyzer &analyzer,
                                     std::string_view text) {
  DocumentTerms doc;
  analyzer.analyze(text, [&](const analysis::Token &token) {
    doc.add(std::string(token.term), token.position);
  });
  return doc;
}

void DocumentTerms::add(std::string term, uint32_t position) {
  std::vector<uint32_t> &positions = terms_[std::move(term)];
  positions.insert(
      std::upper_bound(positions.begin(), positions.end(), position),
      position);
}

const std::vector<uint32_t> *DocumentTerms::positions(
    std::string_view term) const {
  const auto it = terms_.find(term);
  return it == terms_.end() ? nullptr : &it->second;
}

std::vector<uint32_t> DocumentTerms::all_positions(std::string_view term,
                                                   bool prefix) const {
  if (!prefix) {
    const std::vector<uint32_t> *p = positions(term);
    return p == nullptr ? std::vector<uint32_t>{} : *p;
  }
  std::vector<uint32_t> out;
  for (auto it = terms_.lower_bound(term);
       it != terms_.end() && std::string_view(it->first).starts_with(term);
       ++it) {
    out.insert(out.end(), it->second.begin(), it->second.end());
  }
  std::sort(out.begin(), out.end());
  return out;
}

bool DocumentTerms::has(std::string_view term, bool prefix) const {
  if (!prefix) return positions(term) != nullptr;
  const auto it = terms_.lower_bound(term);
  return it != terms_.end() && std::string_view(it->first).starts_with(term);
}

bool DocumentTerms::has_at(std::string_view term, bool prefix,
                           uint32_t position) const {
  const std::vector<uint32_t> p = all_positions(term, prefix);
  return std::binary_search(p.begin(), p.end(), position);
}

bool matches(const Node &node, const DocumentTerms &document) {
  switch (node.kind) {
    case Node::Kind::kTerm:
      return document.has(node.term, node.prefix);
    case Node::Kind::kPhrase: {
      if (node.distance > 0) {
        std::vector<std::vector<uint32_t>> at;
        for (const PhraseTerm &t : node.phrase) {
          at.push_back(document.all_positions(t.term, t.prefix));
        }
        return within_distance(at, node.distance);
      }
      // Every start position of the first term is a candidate; the others
      // must sit at their offsets from it.
      const PhraseTerm &first = node.phrase.front();
      for (uint32_t start : document.all_positions(first.term, first.prefix)) {
        bool all = true;
        for (size_t i = 1; i < node.phrase.size() && all; i++) {
          const PhraseTerm &t = node.phrase[i];
          all = document.has_at(t.term, t.prefix, start + t.offset);
        }
        if (all) return true;
      }
      return false;
    }
    case Node::Kind::kNot:
      return !matches(node.children[0], document);
    case Node::Kind::kAnd:
      return std::all_of(
          node.children.begin(), node.children.end(),
          [&](const Node &child) { return matches(child, document); });
    case Node::Kind::kOr:
      return std::any_of(
          node.children.begin(), node.children.end(),
          [&](const Node &child) { return matches(child, document); });
  }
  return false;
}

bool matches(const BooleanQuery &query, const DocumentTerms &document) {
  return !query.empty() && matches(query.root(), document);
}

}  // namespace vts::query
