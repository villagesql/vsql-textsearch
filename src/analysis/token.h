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

#ifndef VTS_ANALYSIS_TOKEN_H
#define VTS_ANALYSIS_TOKEN_H

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string_view>
#include <type_traits>
#include <utility>

namespace vts::analysis {

// One token of analyzed text. term is UTF-8 and only valid during the callback
// that receives it.
struct Token {
  std::string_view term;
  // Position of the token in the text: 0 for the first token the tokenizer
  // produces, then 1, 2, ... Filters that drop a token leave a gap, so phrase
  // matching never joins words that were separated by a dropped one.
  uint32_t position;
  // Bytes [start, end) of the text the token came from, before any filter
  // changed it.
  size_t start;
  size_t end;
};

// Non-owning reference to a callable, for callbacks that do not outlive the
// call that receives them.
template <typename Signature>
class FunctionRef;

template <typename R, typename... Args>
class FunctionRef<R(Args...)> {
 public:
  template <typename F,
            typename = std::enable_if_t<
                !std::is_same_v<std::decay_t<F>, FunctionRef> &&
                std::is_invocable_r_v<R, F &, Args...>>>
  FunctionRef(F &&f)  // NOLINT(google-explicit-constructor)
      : object_(const_cast<void *>(
            static_cast<const void *>(std::addressof(f)))),
        call_([](void *object, Args... args) -> R {
          return (*static_cast<std::remove_reference_t<F> *>(object))(
              std::forward<Args>(args)...);
        }) {}

  R operator()(Args... args) const {
    return call_(object_, std::forward<Args>(args)...);
  }

 private:
  void *object_;
  R (*call_)(void *, Args...);
};

using TokenSink = FunctionRef<void(const Token &)>;

}  // namespace vts::analysis

#endif  // VTS_ANALYSIS_TOKEN_H
