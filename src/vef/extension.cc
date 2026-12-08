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

// Registration of the vsql_textsearch extension: the DOC(n) type with its
// column store, the bm25 index type and its profile, and the functions.

#include <villagesql/preview/index_builder.h>
#include <villagesql/preview/storage_builder.h>
#include <villagesql/vsql.h>

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <string_view>

#include "storage/storage.h"
#include "vef/bm25_index.h"
#include "vef/query_value.h"

namespace {

using namespace ::vsql;

using vts::vef::kColumnRefBytes;
using vts::vef::kDocLengthBytes;
using vts::vef::kMaxDocBytes;
using vts::vef::decode_query_value;
using vts::vef::key_doc_text;
using vts::vef::QueryValue;

// DOC(n): UTF-8 text of up to n bytes, kept in the extension's column store.
struct DocParams {
  int64_t max_bytes;

  static DocParams parse(const std::map<std::string, std::string> &params) {
    auto it = params.find("length");
    return DocParams{it == params.end()
                         ? 0
                         : strtoll(it->second.c_str(), nullptr, 10)};
  }
  static void to_strings(const DocParams &p,
                         std::map<std::string, std::string> &out) {
    out["length"] = std::to_string(p.max_bytes);
  }
};

bool doc_length_valid(int64_t n, char *error_msg) {
  if (n < 1 || n > static_cast<int64_t>(kMaxDocBytes)) {
    snprintf(error_msg, VEF_MAX_ERROR_LEN,
             "DOC length must be in 1..%zu, got %" PRId64
             "; split longer documents into chunks",
             kMaxDocBytes, n);
    return false;
  }
  return true;
}

// DOC(n) is DOC('length=n').
bool doc_int_to_params(int64_t value,
                       std::map<std::string, std::string> &params,
                       char *error_msg) {
  if (!doc_length_valid(value, error_msg)) return true;
  params["length"] = std::to_string(value);
  return false;
}

bool doc_resolve_params(std::map<std::string, std::string> &params,
                        ResolvedTypeParams *result, char *error_msg) {
  auto it = params.find("length");
  if (params.size() != 1 || it == params.end()) {
    snprintf(error_msg, VEF_MAX_ERROR_LEN,
             "DOC: the only parameter is the length, as in DOC(1000)");
    return true;
  }
  char *end = nullptr;
  const int64_t n = strtoll(it->second.c_str(), &end, 10);
  if (end == it->second.c_str() || *end != '\0') {
    snprintf(error_msg, VEF_MAX_ERROR_LEN, "DOC: invalid length '%s'",
             it->second.c_str());
    return true;
  }
  if (!doc_length_valid(n, error_msg)) return true;
  result->persisted_length =
      static_cast<int64_t>(kColumnRefBytes + kDocLengthBytes) + n;
  result->max_decode_buffer_length = n;
  return false;
}

// Text to a DOC value. A value whose column is not known yet (a constant
// string) gets the length of its text.
void doc_from_string(MaybeParams<DocParams> &p, std::string_view from,
                     CustomResult out) {
  int64_t n = static_cast<int64_t>(from.size());
  if (p.is_known()) {
    n = p.value().max_bytes;
    if (from.size() > static_cast<size_t>(n)) {
      out.error("DOC: text longer than the column's length");
      return;
    }
  } else {
    if (n == 0) n = 1;
    if (n > static_cast<int64_t>(kMaxDocBytes)) {
      out.error("DOC: text longer than the largest DOC length");
      return;
    }
    p.set(DocParams{n});
  }
  const size_t total =
      kColumnRefBytes + kDocLengthBytes + static_cast<size_t>(n);
  auto buf = out.buffer();
  if (buf.size() < total) {
    out.error("DOC: buffer too small");
    return;
  }
  // The column store sets the reference; the payload follows it.
  std::memset(buf.data(), 0, total);
  buf.data()[kColumnRefBytes] = static_cast<unsigned char>(from.size() & 0xFF);
  buf.data()[kColumnRefBytes + 1] = static_cast<unsigned char>(from.size() >> 8);
  if (!from.empty()) {
    std::memcpy(buf.data() + kColumnRefBytes + kDocLengthBytes, from.data(),
                from.size());
  }
  out.set_length(total);
}

void doc_to_string(CustomArgWith<DocParams> in, StringResult out) {
  const auto v = in.value();
  std::string_view text;
  if (!key_doc_text(v.data(), v.size(), &text)) {
    out.error("DOC: invalid value");
    return;
  }
  auto buf = out.buffer();
  const size_t n = std::min(text.size(), buf.size());
  if (n > 0) std::memcpy(buf.data(), text.data(), n);
  out.set_length(n);
}

// Orders by the text's bytes.
int doc_compare(CustomArgWith<DocParams> a, CustomArgWith<DocParams> b) {
  const auto va = a.value();
  const auto vb = b.value();
  std::string_view ta;
  std::string_view tb;
  if (!key_doc_text(va.data(), va.size(), &ta) ||
      !key_doc_text(vb.data(), vb.size(), &tb)) {
    return 0;
  }
  const int c = ta.compare(tb);
  return c < 0 ? -1 : (c > 0 ? 1 : 0);
}

// The query as bytes: the text, a bm25_query() value, or either one as a
// DOC value, which is what this call gets when the same call orders an index
// scan (the server converts the scan's query to the column's type). A DOC
// value starts with a zero column reference.
bool query_bytes_text(Span<const unsigned char> bytes, std::string_view *text) {
  const size_t prefix = kColumnRefBytes + kDocLengthBytes;
  bool zero_ref = bytes.size() >= prefix;
  for (size_t i = 0; zero_ref && i < kColumnRefBytes; i++) {
    zero_ref = bytes.data()[i] == 0;
  }
  if (zero_ref) return key_doc_text(bytes.data(), bytes.size(), text);
  *text = std::string_view(reinterpret_cast<const char *>(bytes.data()),
                           bytes.size());
  return true;
}

// The document is a DOC value, which the server passes as it is stored.
void bm25_distance_impl(CustomArg doc, BinaryArg query, RealResult out) {
  if (doc.is_null() || query.is_null()) {
    out.set_null();
    return;
  }
  const auto dv = doc.value();
  std::string_view doc_str;
  std::string_view value;
  QueryValue parts;
  if (!key_doc_text(dv.data(), dv.size(), &doc_str)) {
    out.error("bm25_distance: invalid DOC value");
    return;
  }
  if (!query_bytes_text(query.value(), &value)) {
    out.error("bm25_distance: invalid query");
    return;
  }
  parts = decode_query_value(value);
  double score = 0.0;
  std::string error;
  try {
    if (!vts::vef::standalone_score(doc_str, vts::vef::scoring_key(parts),
                                    &score, &error)) {
      out.error(error);
      return;
    }
  } catch (...) {
    out.error("bm25_distance: internal error");
    return;
  }
  // Ascending distance is descending score.
  out.set(-score);
}

// bm25_highlight(doc, query): the document as HTML, with the words the scan
// of the same query ranks by wrapped in <b> and </b>.
void bm25_highlight_impl(CustomArg doc, BinaryArg query, StringResult out) {
  if (doc.is_null() || query.is_null()) {
    out.set_null();
    return;
  }
  const auto dv = doc.value();
  std::string_view doc_str;
  std::string_view value;
  QueryValue parts;
  if (!key_doc_text(dv.data(), dv.size(), &doc_str)) {
    out.error("bm25_highlight: invalid DOC value");
    return;
  }
  if (!query_bytes_text(query.value(), &value)) {
    out.error("bm25_highlight: invalid query");
    return;
  }
  parts = decode_query_value(value);
  try {
    std::string text;
    std::string error;
    if (!vts::vef::highlight(doc_str, vts::vef::scoring_key(parts), &text,
                             &error)) {
      out.error(error);
      return;
    }
    out.set(text);
  } catch (...) {
    out.error("bm25_highlight: internal error");
  }
}

// bm25_score(pk, query): the score the bm25 scan with this query text ranked
// the row with this primary key by, without reading its document. Higher is
// better (it is -bm25_distance). Supports a primary key of one signed
// integer column only.
void bm25_score_impl(IntArg pk, BinaryArg query, RealResult out) {
  if (pk.is_null() || query.is_null()) {
    out.set_null();
    return;
  }
  std::string_view value;
  QueryValue parts;
  if (!query_bytes_text(query.value(), &value)) {
    out.error("bm25_score: invalid query");
    return;
  }
  parts = decode_query_value(value);
  double score = 0.0;
  std::string error;
  try {
    if (!vts::vef::score_by_pk(pk.value(), vts::vef::scoring_key(parts), &score,
                               &error)) {
      out.error(error);
      return;
    }
  } catch (...) {
    out.error("bm25_score: internal error");
    return;
  }
  out.set(score);
}

// bm25_query(text): ranked text that uses operators, as one value
// (vef/query_value.h).
void bm25_query_impl(StringArg text, StringResult out) {
  if (text.is_null()) {
    out.set_null();
    return;
  }
  out.set(vts::vef::encode_query_value(text.value()));
}

// Maintenance functions. An index is named by its id, "tablespace:root
// page", as bm25_indexes() lists them.
constexpr size_t kMaxStatusBytes = 1 << 20;

void bm25_indexes_impl(StringResult out) {
  try {
    out.set(vts::vef::all_index_status());
  } catch (...) {
    out.error("bm25_indexes: internal error");
  }
}

void bm25_spill_all_impl(StringResult out) {
  try {
    out.set(vts::vef::spill_all_indexes());
  } catch (...) {
    out.error("bm25_spill_all: internal error");
  }
}

template <bool (*Op)(std::string_view, std::string *, std::string *)>
void index_op_impl(StringArg id, StringResult out) {
  if (id.is_null()) {
    out.set_null();
    return;
  }
  try {
    std::string json;
    std::string error;
    if (!Op(id.value(), &json, &error)) {
      out.error(error);
      return;
    }
    out.set(json);
  } catch (...) {
    out.error("bm25 maintenance: internal error");
  }
}

static constexpr const char kDocName[] = "DOC";

constexpr auto DOC =
    make_type<kDocName>()
        .persisted_length(-1)
        .max_decode_buffer_length(static_cast<int64_t>(kMaxDocBytes))
        .max_persisted_length(
            static_cast<int64_t>(kColumnRefBytes + kDocLengthBytes +
                                 kMaxDocBytes))
        .params<DocParams, &DocParams::parse, &DocParams::to_strings>()
        .int_to_params<&doc_int_to_params>()
        .resolve_params<&doc_resolve_params>()
        .from_string<&doc_from_string>()
        .to_string<&doc_to_string>()
        .compare<&doc_compare>()
        .build();

// Named, so the index profile can bind it.
static constexpr auto BM25_DISTANCE_FN =
    make_func<&bm25_distance_impl>("bm25_distance")
        .returns(REAL)
        .param(DOC)
        .param(BINARY)
        .deterministic()
        .build();

using vsql::preview_index_builder::FunctionKind;
using vsql::preview_index_builder::Index;
using vsql::preview_index_builder::IndexProfileCapability;
using vsql::preview_index_builder::IndexTypeCapability;
using vsql::preview_index_builder::make_index_profile;
using vsql::preview_index_builder::make_index_type;
using vsql::preview_storage_builder::ColumnStoreCapability;
using vsql::preview_storage_builder::make_column_store;
using vsql::preview_storage_builder::StorageCapability;

static constexpr const char kBm25Name[] = "bm25";

// clang-format off
static constexpr auto BM25_INDEX =
    make_index_type<kBm25Name, vts::vef::Bm25Index>()
        .lifecycle()
            .create<&vts::vef::create>()
            .load<&vts::vef::load>()
            .drop<&vts::vef::drop>()
        .dml()
            .insert<&vts::vef::insert>()
            .mark_delete<&vts::vef::mark_delete>()
            .purge<&vts::vef::purge>()
        .scan()
            .begin<&vts::vef::begin>()
            .position<&vts::vef::position>()
            .fetch<&vts::vef::fetch>()
            .validate<&vts::vef::validate>()
            .save<&vts::vef::save>()
            .restore<&vts::vef::restore>()
            .end<&vts::vef::end>()
        .global()
            .capabilities(Index::Support::KNN)
            .storage_props(Index::Storage::HAS_COLUMN_REF |
                           Index::Storage::HAS_ROW_REF)
            .options<vts::vef::Bm25Options, &vts::vef::Bm25Options::parse>()
        .build();
// clang-format on

static const auto BM25_PROFILE =
    make_index_profile("bm25_ops")
        .for_type(kDocName)
        .using_index(kBm25Name)
        .with_function<BM25_DISTANCE_FN>(vts::vef::kFnBm25Distance,
                                         FunctionKind::Order)
        .ordering(Index::Ordering::ASC)
        .default_for_type(true)
        .build();

// clang-format off
static constexpr auto DOC_STORE =
    make_column_store<vts::doc_store::MultiColumnStore>(DOC)
        .create<&vts::doc_store::ColumnStorage::create>()
        .drop<&vts::doc_store::ColumnStorage::drop>()
        .load<&vts::doc_store::ColumnStorage::load>()
        .insert<&vts::doc_store::ColumnStorage::insert>()
        .select<&vts::doc_store::ColumnStorage::select>()
        .mark_delete<&vts::doc_store::ColumnStorage::mark_delete>()
        .purge<&vts::doc_store::ColumnStorage::purge>()
        .build();
// clang-format on

static auto STORAGE = StorageCapability{};
static auto INDEX_TYPE = IndexTypeCapability().index_type(BM25_INDEX);
static auto COLUMN_STORE = ColumnStoreCapability().column_store(DOC_STORE);
static auto INDEX_PROFILE =
    IndexProfileCapability().index_profile(BM25_PROFILE);

}  // namespace

VEF_GENERATE_ENTRY_POINTS(
  ::vsql::make_extension()
    .with(STORAGE)
    .with(COLUMN_STORE)
    .with(INDEX_TYPE)
    .with(INDEX_PROFILE)
    .type(DOC)
    .func(BM25_DISTANCE_FN)
    .func(::vsql::make_func<&bm25_score_impl>("bm25_score")
              .returns(::vsql::REAL)
              .param(::vsql::INT)
              .param(::vsql::BINARY)
              .build())
    .func(::vsql::make_func<&bm25_highlight_impl>("bm25_highlight")
              .returns(::vsql::STRING)
              .param(DOC)
              .param(::vsql::BINARY)
              // An escaped byte takes at most 6 bytes, and each match adds
              // 7 around at least one byte.
              .max_result_length(13 * kMaxDocBytes)
              .build())
    .func(::vsql::make_func<&bm25_query_impl>("bm25_query")
              .returns(::vsql::STRING)
              .param(::vsql::STRING)
              .deterministic()
              .max_result_length(kMaxDocBytes)
              .build())
    .func(::vsql::make_func<&bm25_indexes_impl>("bm25_indexes")
              .returns(::vsql::STRING)
              .no_params()
              .max_result_length(kMaxStatusBytes)
              .build())
    .func(::vsql::make_func<&index_op_impl<&vts::vef::index_status>>(
              "bm25_status")
              .returns(::vsql::STRING)
              .param(::vsql::STRING)
              .max_result_length(kMaxStatusBytes)
              .build())
    .func(::vsql::make_func<&index_op_impl<&vts::vef::spill_index>>(
              "bm25_spill")
              .returns(::vsql::STRING)
              .param(::vsql::STRING)
              .max_result_length(kMaxStatusBytes)
              .build())
    .func(::vsql::make_func<&bm25_spill_all_impl>("bm25_spill_all")
              .returns(::vsql::STRING)
              .no_params()
              .max_result_length(kMaxStatusBytes)
              .build())
    .func(::vsql::make_func<&index_op_impl<&vts::vef::merge_index>>(
              "bm25_merge")
              .returns(::vsql::STRING)
              .param(::vsql::STRING)
              .max_result_length(kMaxStatusBytes)
              .build()))
