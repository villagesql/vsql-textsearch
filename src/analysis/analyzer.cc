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

#include <algorithm>
#include <charconv>

#include "analysis/snowball_stemmer.h"
#include "analysis/stopwords.h"
#include "analysis/token_filter.h"
#include "analysis/tokenizer.h"

namespace vts::analysis {

namespace {

// Versions of the components this build provides. A component whose behavior
// changes gets a new version; specs naming another version are rejected, so
// an index never silently analyzes text differently from how it was built.
// unicode@1 is what built-in analyzers record; unicode@2 adds colons and
// pictographic symbols (see UnicodeTokenizer).
constexpr uint32_t kUnicodeVersion = 1;
constexpr uint32_t kUnicodeLatestVersion = 2;
constexpr uint32_t kWhitespaceVersion = 1;
constexpr uint32_t kNgramVersion = 1;
constexpr uint32_t kLowercaseVersion = 1;
constexpr uint32_t kPossessiveVersion = 1;
constexpr uint32_t kPorterCVersion = 1;
constexpr uint32_t kLengthVersion = 1;
constexpr uint32_t kStopwordsVersion = 1;
constexpr uint32_t kSnowballVersion = 1;

// Versions of the built-in analyzers; bumped when their chain changes.
constexpr uint32_t kBuiltinVersion = 1;
constexpr uint32_t kMaxNgram = 16;
constexpr uint32_t kDefaultMaxLength = 255;

bool fail(std::string *error, std::string message) {
  if (error != nullptr) *error = std::move(message);
  return false;
}

bool check_version(const ComponentSpec &c, uint32_t supported,
                   std::string *error) {
  if (c.version == supported) return true;
  return fail(error, c.to_string() + " is not supported (this build has " +
                         c.name + "@" + std::to_string(supported) + ")");
}

bool check_arg_count(const ComponentSpec &c, size_t count,
                     std::string *error) {
  if (c.args.size() == count) return true;
  return fail(error, c.to_string() + " takes " + std::to_string(count) +
                         " argument(s)");
}

bool parse_uint(const ComponentSpec &c, const std::string &arg, uint32_t min,
                uint32_t max, uint32_t *out, std::string *error) {
  uint32_t value = 0;
  const auto [ptr, ec] =
      std::from_chars(arg.data(), arg.data() + arg.size(), value);
  if (ec != std::errc() || ptr != arg.data() + arg.size() || value < min ||
      value > max) {
    return fail(error, c.to_string() + ": '" + arg +
                           "' is not a number in " + std::to_string(min) +
                           ".." + std::to_string(max));
  }
  *out = value;
  return true;
}

std::unique_ptr<Tokenizer> make_tokenizer(const ComponentSpec &c,
                                          std::string *error) {
  if (c.name == "unicode") {
    if (c.version < 1 || c.version > kUnicodeLatestVersion) {
      fail(error, c.to_string() + " is not supported (this build has " +
                      "unicode@1 to unicode@" +
                      std::to_string(kUnicodeLatestVersion) + ")");
      return nullptr;
    }
    if (!check_arg_count(c, 0, error)) return nullptr;
    return std::make_unique<UnicodeTokenizer>(c.version);
  }
  if (c.name == "whitespace") {
    if (!check_version(c, kWhitespaceVersion, error) ||
        !check_arg_count(c, 0, error)) {
      return nullptr;
    }
    return std::make_unique<WhitespaceTokenizer>();
  }
  if (c.name == "ngram") {
    uint32_t n = 0;
    if (!check_version(c, kNgramVersion, error) ||
        !check_arg_count(c, 1, error) ||
        !parse_uint(c, c.args[0], 1, kMaxNgram, &n, error)) {
      return nullptr;
    }
    return std::make_unique<NgramTokenizer>(n);
  }
  fail(error, "unknown tokenizer '" + c.name + "'");
  return nullptr;
}

std::unique_ptr<TokenFilter> make_filter(const ComponentSpec &c,
                                         std::string *error) {
  if (c.name == "lowercase") {
    if (!check_version(c, kLowercaseVersion, error) ||
        !check_arg_count(c, 0, error)) {
      return nullptr;
    }
    return std::make_unique<LowercaseFilter>();
  }
  if (c.name == "possessive") {
    if (!check_version(c, kPossessiveVersion, error) ||
        !check_arg_count(c, 0, error)) {
      return nullptr;
    }
    return std::make_unique<PossessiveFilter>();
  }
  if (c.name == "porter_c") {
    if (!check_version(c, kPorterCVersion, error) ||
        !check_arg_count(c, 0, error)) {
      return nullptr;
    }
    return std::make_unique<PorterCFilter>();
  }
  if (c.name == "length") {
    uint32_t min = 0;
    uint32_t max = 0;
    if (!check_version(c, kLengthVersion, error) ||
        !check_arg_count(c, 2, error) ||
        !parse_uint(c, c.args[0], 1, kMaxTermBytes, &min, error) ||
        !parse_uint(c, c.args[1], min, kMaxTermBytes, &max, error)) {
      return nullptr;
    }
    return std::make_unique<LengthFilter>(min, max);
  }
  if (c.name == "stopwords") {
    if (!check_version(c, kStopwordsVersion, error) ||
        !check_arg_count(c, 1, error)) {
      return nullptr;
    }
    auto list = StopwordList::builtin(c.args[0]);
    if (list == nullptr) {
      fail(error, "unknown stopword list '" + c.args[0] + "'");
      return nullptr;
    }
    return std::make_unique<StopwordFilter>(std::move(list));
  }
  if (c.name == "snowball") {
    if (!check_version(c, kSnowballVersion, error) ||
        !check_arg_count(c, 1, error)) {
      return nullptr;
    }
    const SnowballStemmer *stemmer = SnowballStemmer::find(c.args[0]);
    if (stemmer == nullptr) {
      fail(error, "unknown Snowball language '" + c.args[0] + "'");
      return nullptr;
    }
    return std::make_unique<SnowballFilter>(*stemmer);
  }
  fail(error, "unknown filter '" + c.name + "'");
  return nullptr;
}

ComponentSpec component(std::string name, uint32_t version,
                        std::vector<std::string> args = {}) {
  return ComponentSpec{std::move(name), version, std::move(args)};
}

AnalyzerSpec standard_chain(std::string name) {
  return AnalyzerSpec{
      std::move(name),
      kBuiltinVersion,
      component("unicode", kUnicodeVersion),
      {component("lowercase", kLowercaseVersion),
       component("length", kLengthVersion,
                 {"1", std::to_string(kDefaultMaxLength)})}};
}

}  // namespace

std::optional<AnalyzerSpec> Analyzer::builtin_spec(std::string_view name) {
  if (name == "simple") {
    return AnalyzerSpec{"simple", kBuiltinVersion,
                        component("unicode", kUnicodeVersion),
                        {component("lowercase", kLowercaseVersion)}};
  }
  if (name == "standard") return standard_chain("standard");
  // Lucene's EnglishAnalyzer as Anserini configures it by default
  // (DefaultEnglishAnalyzer): UAX #29 tokens, possessives, lowercase,
  // Lucene's 33 English stopwords, Porter's reference stemmer.
  if (name == "lucene_english") {
    return AnalyzerSpec{
        "lucene_english",
        kBuiltinVersion,
        component("unicode", kUnicodeLatestVersion),
        {component("possessive", kPossessiveVersion),
         component("lowercase", kLowercaseVersion),
         component("stopwords", kStopwordsVersion, {"lucene_english"}),
         component("porter_c", kPorterCVersion)}};
  }
  if (name == "whitespace") {
    return AnalyzerSpec{"whitespace", kBuiltinVersion,
                        component("whitespace", kWhitespaceVersion),
                        {}};
  }
  if (name == "ngram2" || name == "ngram3") {
    return AnalyzerSpec{std::string(name), kBuiltinVersion,
                        component("ngram", kNgramVersion,
                                  {std::string(name.substr(5))}),
                        {component("lowercase", kLowercaseVersion)}};
  }
  // One analyzer per Snowball language: the standard chain, the language's
  // stopwords if there is a list, then its stemmer.
  if (SnowballStemmer::find(name) != nullptr) {
    AnalyzerSpec spec = standard_chain(std::string(name));
    if (StopwordList::builtin(name) != nullptr) {
      spec.filters.push_back(
          component("stopwords", kStopwordsVersion, {std::string(name)}));
    }
    spec.filters.push_back(
        component("snowball", kSnowballVersion, {std::string(name)}));
    return spec;
  }
  return std::nullopt;
}

std::vector<std::string> Analyzer::builtin_names() {
  std::vector<std::string> names = {"lucene_english", "ngram2", "ngram3",
                                    "simple", "standard", "whitespace"};
  for (std::string_view language : SnowballStemmer::languages()) {
    names.emplace_back(language);
  }
  std::sort(names.begin(), names.end());
  return names;
}

std::unique_ptr<Analyzer> Analyzer::create(std::string_view name_or_spec,
                                           std::string *error) {
  if (name_or_spec.find(':') != std::string_view::npos) {
    const std::optional<AnalyzerSpec> spec =
        AnalyzerSpec::parse(name_or_spec, error);
    if (!spec) return nullptr;
    return create(*spec, error);
  }
  const std::optional<AnalyzerSpec> spec = builtin_spec(name_or_spec);
  if (!spec) {
    fail(error, "unknown analyzer '" + std::string(name_or_spec) + "'");
    return nullptr;
  }
  return create(*spec, error);
}

std::unique_ptr<Analyzer> Analyzer::create(const AnalyzerSpec &spec,
                                           std::string *error) {
  std::unique_ptr<Tokenizer> tokenizer = make_tokenizer(spec.tokenizer, error);
  if (tokenizer == nullptr) return nullptr;
  std::vector<std::unique_ptr<TokenFilter>> filters;
  for (const ComponentSpec &c : spec.filters) {
    std::unique_ptr<TokenFilter> filter = make_filter(c, error);
    if (filter == nullptr) return nullptr;
    filters.push_back(std::move(filter));
  }
  return std::unique_ptr<Analyzer>(
      new Analyzer(spec, std::move(tokenizer), std::move(filters)));
}

Analyzer::Analyzer(AnalyzerSpec spec, std::unique_ptr<Tokenizer> tokenizer,
                   std::vector<std::unique_ptr<TokenFilter>> filters)
    : spec_(std::move(spec)),
      tokenizer_(std::move(tokenizer)),
      filters_(std::move(filters)) {}

Analyzer::~Analyzer() = default;

void Analyzer::analyze(std::string_view utf8, TokenSink out) const {
  std::string term;
  tokenizer_->tokenize(utf8, [&](const Token &token) {
    term.assign(token.term);
    for (const auto &filter : filters_) {
      if (!filter->apply(&term)) return;
    }
    if (term.empty() || term.size() > kMaxTermBytes) return;
    out(Token{term, token.position, token.start, token.end});
  });
}

}  // namespace vts::analysis
