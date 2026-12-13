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
#include <stdexcept>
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

// Contract stub for llama.cpp's common_json (the real request body type in grpc-server.cpp):
// it offers contains/operator[]/is_object/erase, but no find() and no iterator arrow.
struct common_json_stub {
    bool                                    is_obj = true;
    int                                     number = 0;
    std::map<std::string, common_json_stub> members;
    bool             is_object() const { return is_obj; }
    bool             contains(const std::string & key) const { return members.count(key) > 0; }
    common_json_stub & operator[](const char * key) { return members[key]; }
    void               erase(const std::string & key) {
        if (!is_obj) {
            throw std::runtime_error("erase on a non-object");
        }
        members.erase(key);
    }
    common_json_stub & operator=(int value) { number = value; return *this; }
};

static void test_apply_request_reasoning_budget() {
    using json = nlohmann::json;
    using metadata_map = std::map<std::string, std::string>;

    // 1. Valid primary, alias, precedence, and invalid-primary fallback.
    auto apply_case = [](const char * label, const metadata_map & meta, int want) {
        json kwargs = {{"enable_thinking", true}, {"reasoning_budget_tokens", "x"}, {"thinking_budget_tokens", "y"}};
        for (const auto & kv : meta) {
            kwargs[kv.first] = kv.second;
        }
        json body = {{"model", "test"}, {"chat_template_kwargs", kwargs}};
        llama_grpc::apply_request_reasoning_budget(meta, body);
        check(body.contains("reasoning_budget_tokens") && body["reasoning_budget_tokens"] == want, "apply budget value", label);
        check(!body["chat_template_kwargs"].contains("reasoning_budget_tokens"), "strip reasoning_budget_tokens", label);
        check(!body["chat_template_kwargs"].contains("thinking_budget_tokens"), "strip thinking_budget_tokens", label);
        check(body["chat_template_kwargs"]["enable_thinking"] == true, "preserve sibling chat_template_kwargs", label);
    };
    const struct { const char * label; metadata_map meta; int want; } cases[] = {
        {"primary 256", {{"reasoning_budget_tokens", "256"}}, 256},
        {"primary 0", {{"reasoning_budget_tokens", "0"}}, 0},
        {"primary -1", {{"reasoning_budget_tokens", "-1"}}, -1},
        {"alias 64", {{"thinking_budget_tokens", "64"}}, 64},
        {"primary wins", {{"reasoning_budget_tokens", "64"}, {"thinking_budget_tokens", "4096"}}, 64},
        {"primary valid, alias bad", {{"reasoning_budget_tokens", "128"}, {"thinking_budget_tokens", "bad"}}, 128},
        {"fallback alias", {{"reasoning_budget_tokens", "bad"}, {"thinking_budget_tokens", "128"}}, 128},
    };
    for (const auto & tc : cases) {
        apply_case(tc.label, tc.meta, tc.want);
    }

    // 2. No-op metadata combinations (empty, unrelated, missing+invalid alias, both invalid): body_json untouched.
    const metadata_map noop_metas[] = {
        {},
        {{"enable_thinking", "true"}, {"other", "123"}},
        {{"thinking_budget_tokens", "bad"}},
        {{"reasoning_budget_tokens", "bad"}, {"thinking_budget_tokens", "bad"}},
    };
    for (const auto & meta : noop_metas) {
        json kwargs = {{"enable_thinking", true}};
        for (const auto & kv : meta) {
            kwargs[kv.first] = kv.second;
        }
        const json original = {{"model", "test"}, {"chat_template_kwargs", kwargs}};
        json body = original;
        llama_grpc::apply_request_reasoning_budget(meta, body);
        check(body == original, "no-op metadata leaves body_json untouched", "noop");
    }

    // 3. Invalid values: body_json and chat_template_kwargs untouched.
    const char * invalid_values[] = {"abc", "-2", "", "1.5", "64abc", "64 ", "99999999999999999999"};
    for (const char * raw : invalid_values) {
        const metadata_map meta = {{"reasoning_budget_tokens", raw}};
        const json original = {{"model", "test"}, {"chat_template_kwargs", {{"enable_thinking", true}, {"reasoning_budget_tokens", raw}}}};
        json body = original;
        llama_grpc::apply_request_reasoning_budget(meta, body);
        check(body == original, "invalid budget leaves body_json untouched", raw);
    }

    // 4. common_json contract stub: strips keys while keeping siblings, absent kwargs, non-object kwargs.
    const metadata_map meta32 = {{"reasoning_budget_tokens", "32"}};
    {
        common_json_stub body;
        body["chat_template_kwargs"]["enable_thinking"] = 1;
        body["chat_template_kwargs"]["reasoning_budget_tokens"] = 32;
        body["chat_template_kwargs"]["thinking_budget_tokens"] = 64;
        llama_grpc::apply_request_reasoning_budget(meta32, body);
        check(body.contains("reasoning_budget_tokens") && body["reasoning_budget_tokens"].number == 32, "stub budget set", "32");
        check(!body["chat_template_kwargs"].contains("reasoning_budget_tokens") &&
              !body["chat_template_kwargs"].contains("thinking_budget_tokens"), "stub strips engine keys", "32");
        check(body["chat_template_kwargs"].contains("enable_thinking") &&
              body["chat_template_kwargs"]["enable_thinking"].number == 1, "stub preserves sibling key", "32");
    }
    {
        common_json_stub body;
        llama_grpc::apply_request_reasoning_budget(meta32, body);
        check(body["reasoning_budget_tokens"].number == 32, "stub budget set without kwargs", "32");
        check(!body.contains("chat_template_kwargs"), "stub does not create absent kwargs", "32");
    }
    {
        common_json_stub body;
        body["chat_template_kwargs"].is_obj = false;
        body["chat_template_kwargs"].number = 9;
        llama_grpc::apply_request_reasoning_budget(meta32, body);
        check(body["reasoning_budget_tokens"].number == 32, "stub budget set with non-object kwargs", "non-object");
        check(!body["chat_template_kwargs"].is_object() && body["chat_template_kwargs"].number == 9, "stub preserves non-object kwargs", "non-object");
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
