// SPDX-License-Identifier: MIT

#include "option_parse.h"

#if __has_include(<nlohmann/json.hpp>)
#include <nlohmann/json.hpp>
#elif __has_include("json.hpp")
#include <json.hpp>
#else
#error "nlohmann/json.hpp or json.hpp is required"
#endif

#include <cstdio>
#include <map>
#include <string>

static int failures = 0;

static void check(bool ok, const char * what, const char * in) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s (input \"%s\")\n", what, in);
        failures++;
    }
}

static void int_case(const char * in, std::optional<int> want) {
    check(llama_grpc::parse_non_negative_int(in) == want, "parse_non_negative_int", in);
}

static void budget_case(const char * in, std::optional<int> want) {
    check(llama_grpc::parse_reasoning_budget_tokens(in) == want, "parse_reasoning_budget_tokens", in);
}

static void test_apply_request_reasoning_budget() {
    using json = nlohmann::json;
    using metadata_map = std::map<std::string, std::string>;

    // 1. Primary key: positive, zero, and -1 all forward as integers and strip engine keys.
    {
        const struct {
            const char * raw;
            int want;
        } valid_cases[] = {
            {"256", 256},
            {"0", 0},
            {"-1", -1},
            {" 64", 64},
            {"+64", 64},
        };
        for (const auto & tc : valid_cases) {
            metadata_map meta = {{"reasoning_budget_tokens", tc.raw}};
            json body = {
                {"model", "test"},
                {"chat_template_kwargs", {
                    {"enable_thinking", true},
                    {"reasoning_budget_tokens", tc.raw},
                }},
            };
            llama_grpc::apply_request_reasoning_budget(meta, body);
            check(body.contains("reasoning_budget_tokens") && body["reasoning_budget_tokens"] == tc.want,
                  "apply primary budget value", tc.raw);
            check(!body["chat_template_kwargs"].contains("reasoning_budget_tokens"),
                  "strip primary key from chat_template_kwargs", tc.raw);
            check(body["chat_template_kwargs"]["enable_thinking"] == true,
                  "preserve sibling chat_template_kwargs", tc.raw);
        }
    }

    // 2. Missing key (empty metadata or unrelated keys): body_json untouched.
    {
        const metadata_map metas[] = {
            {},
            {{"enable_thinking", "true"}, {"other", "123"}},
        };
        for (const auto & meta : metas) {
            const json original = {
                {"model", "test"},
                {"chat_template_kwargs", {{"enable_thinking", true}}},
            };
            json body = original;
            llama_grpc::apply_request_reasoning_budget(meta, body);
            check(body == original, "missing key leaves body_json untouched", "missing");
        }
    }

    // 3. Invalid values: body_json and chat_template_kwargs untouched.
    {
        const char * invalid_values[] = {
            "abc",
            "-2",
            "",
            "1.5",
            "64abc",
            "64 ",
            "99999999999999999999",
        };
        for (const char * raw : invalid_values) {
            metadata_map meta = {{"reasoning_budget_tokens", raw}};
            const json original = {
                {"model", "test"},
                {"chat_template_kwargs", {
                    {"enable_thinking", true},
                    {"reasoning_budget_tokens", raw},
                }},
            };
            json body = original;
            llama_grpc::apply_request_reasoning_budget(meta, body);
            check(body == original, "invalid budget leaves body_json untouched", raw);
        }
    }

    // 4. Alias key: thinking_budget_tokens maps to top-level reasoning_budget_tokens.
    {
        metadata_map meta = {{"thinking_budget_tokens", "64"}};
        json body = {
            {"model", "test"},
            {"chat_template_kwargs", {
                {"enable_thinking", true},
                {"thinking_budget_tokens", "64"},
            }},
        };
        llama_grpc::apply_request_reasoning_budget(meta, body);
        check(body.contains("reasoning_budget_tokens") && body["reasoning_budget_tokens"] == 64,
              "alias sets reasoning_budget_tokens", "thinking_budget_tokens=64");
        check(!body["chat_template_kwargs"].contains("thinking_budget_tokens"),
              "alias stripped from chat_template_kwargs", "thinking_budget_tokens=64");
        check(body["chat_template_kwargs"]["enable_thinking"] == true,
              "alias preserves other chat_template_kwargs", "thinking_budget_tokens=64");
    }

    // 5. Precedence: primary wins over alias, and both keys are stripped from chat_template_kwargs.
    {
        metadata_map meta = {
            {"reasoning_budget_tokens", "64"},
            {"thinking_budget_tokens", "4096"},
        };
        json body = {
            {"chat_template_kwargs", {
                {"enable_thinking", true},
                {"reasoning_budget_tokens", "64"},
                {"thinking_budget_tokens", "4096"},
            }},
        };
        llama_grpc::apply_request_reasoning_budget(meta, body);
        check(body["reasoning_budget_tokens"] == 64, "primary wins over alias", "64 vs 4096");
        check(!body["chat_template_kwargs"].contains("reasoning_budget_tokens"),
              "primary stripped when both present", "64 vs 4096");
        check(!body["chat_template_kwargs"].contains("thinking_budget_tokens"),
              "alias stripped when both present", "64 vs 4096");
        check(body["chat_template_kwargs"]["enable_thinking"] == true,
              "other kwargs preserved when both present", "64 vs 4096");
    }

    // 6. Fallback: invalid primary falls back to valid alias, and both keys are stripped.
    {
        metadata_map meta = {
            {"reasoning_budget_tokens", "bad"},
            {"thinking_budget_tokens", "128"},
        };
        json body = {
            {"chat_template_kwargs", {
                {"enable_thinking", true},
                {"reasoning_budget_tokens", "bad"},
                {"thinking_budget_tokens", "128"},
            }},
        };
        llama_grpc::apply_request_reasoning_budget(meta, body);
        check(body["reasoning_budget_tokens"] == 128, "invalid primary falls back to alias", "bad + 128");
        check(!body["chat_template_kwargs"].contains("reasoning_budget_tokens"),
              "invalid primary stripped on fallback", "bad + 128");
        check(!body["chat_template_kwargs"].contains("thinking_budget_tokens"),
              "alias stripped on fallback", "bad + 128");
        check(body["chat_template_kwargs"]["enable_thinking"] == true,
              "other kwargs preserved on fallback", "bad + 128");
    }

    // 7. Edge cases: no chat_template_kwargs created; non-object chat_template_kwargs does not crash;
    //    ordered_json compatibility (as used by llama.cpp server code).
    {
        metadata_map meta = {{"reasoning_budget_tokens", "32"}};
        json body = {{"model", "test"}};
        llama_grpc::apply_request_reasoning_budget(meta, body);
        check(body["reasoning_budget_tokens"] == 32, "budget set without chat_template_kwargs", "32");
        check(!body.contains("chat_template_kwargs"),
              "does not create chat_template_kwargs when absent", "32");
    }
    {
        metadata_map meta = {{"reasoning_budget_tokens", "32"}};
        json body = {{"chat_template_kwargs", nullptr}};
        llama_grpc::apply_request_reasoning_budget(meta, body);
        check(body["reasoning_budget_tokens"] == 32, "budget set with null chat_template_kwargs", "null");
        check(body["chat_template_kwargs"].is_null(), "null chat_template_kwargs preserved", "null");
    }
    {
        metadata_map meta = {{"reasoning_budget_tokens", "512"}};
        nlohmann::ordered_json body = {
            {"chat_template_kwargs", {
                {"enable_thinking", true},
                {"reasoning_budget_tokens", "512"},
            }},
        };
        llama_grpc::apply_request_reasoning_budget(meta, body);
        check(body["reasoning_budget_tokens"] == 512, "ordered_json budget set", "512");
        check(!body["chat_template_kwargs"].contains("reasoning_budget_tokens"),
              "ordered_json strips budget key", "512");
    }
}

static void enable_case(const char * in, std::optional<int> want, bool want_capped) {
    bool capped = true;
    const auto got = llama_grpc::parse_enable_reasoning(in, capped);
    check(got == want, "parse_enable_reasoning value", in);
    check(capped == want_capped, "parse_enable_reasoning capped flag", in);
}

int main() {
    int_case("0", 0);
    int_case("12", 12);
    int_case("-1", std::nullopt);
    int_case("", std::nullopt);
    int_case("4k", std::nullopt);
    int_case("1.5", std::nullopt);
    int_case("99999999999", std::nullopt);

    budget_case("-1", -1);
    budget_case("0", 0);
    budget_case("2048", 2048);
    budget_case(" 64", 64);
    budget_case("+64", 64);
    budget_case("-2", std::nullopt);
    budget_case("on", std::nullopt);
    budget_case("", std::nullopt);
    budget_case("1.5", std::nullopt);
    budget_case("64abc", std::nullopt);
    budget_case("64 ", std::nullopt);
    budget_case("99999999999999999999", std::nullopt);

    // The values that gallery models and old docs use.
    enable_case("0", 0, false);
    enable_case("1", 1, false);
    enable_case("-1", -1, false);
    enable_case("off", 0, false);
    enable_case("ON", 1, false);
    enable_case("auto", -1, false);
    // Written when the option was documented as a token cap: still "on", with a warning.
    enable_case("2048", 1, true);
    enable_case("-2", std::nullopt, false);
    enable_case("maybe", std::nullopt, false);
    enable_case("", std::nullopt, false);

    using llama_grpc::draft_sampling;
    check(llama_grpc::parse_draft_sampling("greedy") == draft_sampling::greedy, "greedy", "greedy");
    check(llama_grpc::parse_draft_sampling("Probabilistic") == draft_sampling::probabilistic, "probabilistic", "Probabilistic");
    check(!llama_grpc::parse_draft_sampling("random"), "unknown sampling", "random");
    check(!llama_grpc::parse_draft_sampling(""), "empty sampling", "");

    check(llama_grpc::parse_switch("true") == true, "switch true", "true");
    check(llama_grpc::parse_switch("On") == true, "switch On", "On");
    check(llama_grpc::parse_switch("disabled") == false, "switch disabled", "disabled");
    check(llama_grpc::parse_switch("0") == false, "switch 0", "0");
    check(!llama_grpc::parse_switch("maybe"), "unknown switch", "maybe");

    test_apply_request_reasoning_budget();

    return failures == 0 ? 0 : 1;
}
