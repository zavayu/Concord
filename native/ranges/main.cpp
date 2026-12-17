#include "stage.hpp"
#include <algorithm>
#include <fstream>
#include <iostream>
#include <numeric>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#else
#include <sys/resource.h>
#endif

using namespace concord;

static uint64_t peak_rss() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS stats{};
    check(GetProcessMemoryInfo(GetCurrentProcess(), &stats, sizeof(stats)),
          "working set unavailable");
    return stats.PeakWorkingSetSize;
#else
    rusage stats{};
    check(getrusage(RUSAGE_SELF, &stats) == 0, "RSS unavailable");
    return uint64_t(stats.ru_maxrss) * 1024;
#endif
}

static json read(const char *path) {
    std::ifstream file(path);
    check(bool(file), std::string("cannot read ") + path);
    return json::parse(file);
}

struct Step {
    Tokens input;
    Rows boundary;
    Floats logits;
    int target = -1;
    int heldout = -1;
};

static std::vector<Step> reference(const std::string &path, const json &gold,
                                   const std::set<int> &cuts) {
    Trace trace;
    trace.cuts = cuts;
    Stage full(path, {0, blocks}, 1024 * MiB, &trace);
    auto prompt = gold.at("prompt_ids").get<Tokens>();
    auto ids = gold.at("generated_ids").get<Tokens>();
    check(!prompt.empty() && !ids.empty() && prompt.size() + ids.size() <= window,
          "context exhausted");
    std::vector<Step> steps;
    auto run = [&](Tokens input, int index) {
        trace.rows.clear();
        auto logits = full.forward(input);
        check(!trace.failed && trace.rows.size() == cuts.size(), "missing full graph trace");
        int target = -1;
        if (index >= 0) {
            target = ids.at(index);
            check(greedy(logits) == target,
                  "monolithic greedy ID differs from M0 at step " + std::to_string(index));
            check(std::abs(logits.at(target) - gold.at("chosen_logits").at(index).get<double>()) <=
                      1e-5,
                  "monolithic target logit differs from M0");
        }
        steps.push_back({std::move(input), std::move(trace.rows), std::move(logits), target});
    };
    for (size_t i = 0; i < prompt.size(); i += 512) {
        size_t end = std::min(prompt.size(), i + 512);
        run(Tokens(prompt.begin() + i, prompt.begin() + end), end == prompt.size() ? 0 : -1);
    }
    for (size_t i = 1; i < ids.size(); ++i)
        run({ids[i - 1]}, int(i));
    // Score independent text conditioned on the complete fixture transcript.
    auto suffix = full.tokenize(" The red boat sailed across the quiet lake.");
    int previous = ids.back();
    for (int token : suffix) {
        run({previous}, -1);
        steps.back().heldout = token;
        previous = token;
    }
    return steps; // Release full weights and KV before loading any stages.
}

static double max_error(const Floats &a, const Floats &b) {
    check(a.size() == b.size(), "wrong output shape");
    double delta = 0;
    for (size_t i = 0; i < a.size(); i++) {
        const double d = std::abs(double(a[i]) - b[i]);
        if (!std::isfinite(d))
            throw std::runtime_error("nonfinite output");
        delta = std::max(delta, d);
    }
    return delta;
}

static std::set<int> top5(const Floats &v) {
    std::vector<int> ids(v.size());
    std::iota(ids.begin(), ids.end(), 0);
    std::partial_sort(ids.begin(), ids.begin() + 5, ids.end(),
                      [&](int a, int b) { return v[a] == v[b] ? a < b : v[a] > v[b]; });
    return {ids.begin(), ids.begin() + 5};
}

static double loss(const Floats &v, int id) {
    double total = 0;
    for (float x : v)
        total += std::exp(double(x) - v.at(id));
    return std::log(total);
}

static json compare(const std::string &path, const std::vector<Step> &steps, int cut,
                    const json &limits) {
    Stage left(path, {0, cut}, 1024 * MiB);
    Stage right(path, {cut, blocks}, 1024 * MiB);
    double hidden = 0, logits = 0, nll = 0, ref_nll = 0, overlap = 1;
    size_t positions = 0, count = 0;
    size_t heldout = 0;
    double held_loss = 0, ref_held_loss = 0;
    for (const auto &step : steps) {
        auto activation = left.forward(step.input);
        hidden = std::max(hidden, max_error(activation, step.boundary.at(cut)));
        auto scores = right.forward({}, activation);
        logits = std::max(logits, max_error(scores, step.logits));
        const auto top = top5(step.logits);
        double matches = 0;
        for (int id : top5(scores))
            matches += top.count(id) ? 1 : 0;
        overlap = std::min(overlap, matches / 5);
        positions += step.input.size();
        if (step.heldout >= 0) {
            held_loss += loss(scores, step.heldout);
            ref_held_loss += loss(step.logits, step.heldout);
            ++heldout;
        }
        if (step.target >= 0) {
            if (limits.at("require_exact_greedy_ids").get<bool>())
                check(greedy(scores) == step.target,
                      "wrong greedy token at " + std::to_string(count));
            nll += loss(scores, step.target);
            ref_nll += loss(step.logits, step.target);
            count++;
        }
    }
    double drift = std::abs(nll - ref_nll) / count;
    check(heldout > 0, "missing held-out suffix");
    double held_drift = std::abs(held_loss - ref_held_loss) / heldout;
    check(hidden <= limits.at("max_abs_boundary").get<double>() &&
              held_drift <= limits.at("max_abs_log_perplexity").get<double>() &&
              logits <= limits.at("max_abs_logit").get<double>() &&
              drift <= limits.at("max_abs_log_perplexity").get<double>() &&
              overlap >= limits.at("min_top5_overlap").get<double>(),
          "comparison failed at cut " + std::to_string(cut) + " hidden=" + std::to_string(hidden) +
              " logits=" + std::to_string(logits));
    return {{"cut", cut},
            {"positions", positions},
            {"batches", steps.size()},
            {"steps", count},
            {"max_abs_boundary", hidden},
            {"max_abs_logit", logits},
            {"min_top5_overlap", overlap},
            {"trajectory_ppl", std::exp(nll / count)},
            {"heldout_tokens", heldout},
            {"heldout_ppl", std::exp(held_loss / heldout)},
            {"heldout_abs_log_ppl_delta", held_drift},
            {"abs_log_ppl_delta", drift},
            {"left", left.telemetry},
            {"right", right.telemetry}};
}

static json verify(const char *name, int requested) {
    auto config = read("fixtures/m1.json");
    auto spec = config.at("cases").at(name);
    auto path = "models/" + spec.at("model").get<std::string>() + ".gguf";
#ifdef _WIN32
    auto gold = read("fixtures/windows.json").at(name);
#else
    auto gold = read("fixtures/linux.json").at(name);
#endif
    std::set<int> cuts;
    if (requested != -1)
        cuts.insert(requested);
    else if (spec.at("cuts") == "all") {
        for (int i = 1; i < blocks; ++i)
            cuts.insert(i);
    } else
        cuts = spec.at("cuts").get<std::set<int>>();
    check(!cuts.empty() && *cuts.begin() > 0 && *cuts.rbegin() < blocks, "invalid cut");
    auto steps = reference(path, gold, cuts);
    json results = json::array();
    for (int cut : cuts) {
        results.push_back(compare(path, steps, cut, config.at("same_build")));
        std::cerr << "passed " << name << " cut " << cut << "\n";
    }
    return {{"case", name}, {"runs", results}, {"peak_rss_bytes", peak_rss()}};
}

static json probe(const std::string &path, Range r, size_t cap) {
    Stage stage(path, r, cap);
    auto out =
        r.input() ? stage.forward({12, 15, 17}) : stage.forward({}, Floats(3 * width, 0.125f));
    max_error(out, out);
    auto peak = peak_rss();
    check(peak <= cap, "measured peak exceeds cap: " + std::to_string(peak));
    stage.telemetry["peak_rss_bytes"] = peak;
    return stage.telemetry;
}

template <class F> static void expect_error(const std::string &why, F operation) {
    try {
        operation();
    } catch (const std::runtime_error &e) {
        check(std::string(e.what()).find(why) != std::string::npos, e.what());
        return;
    }
    throw std::runtime_error("expected rejection: " + why);
}

static json exercise() {
    const std::string path = "models/qwen.gguf";
    // Fail the context factory after real weights have been allocated. Unwind and retry.
    expect_error("context allocation failed", [&] {
        Stage fail(path, {0, 1}, 512 * MiB, nullptr,
                   [](llama_model *, llama_context_params) -> llama_context * { return nullptr; });
    });
    {
        Stage one(path, {0, 1}, 512 * MiB);
        expect_error("invalid token", [&] { one.forward({vocab}); });
        for (int i = 0; i < window / 512; ++i)
            one.forward(Tokens(512, 12));
        expect_error("exhausted context", [&] { one.forward({12}); });
    }

    // A held-out continuation, independent of greedy fixture generation.
    const std::string text = "At low tide the footprints crossed the sand. A flock of birds "
                             "circled above the empty pier.";
    Trace trace;
    trace.cuts = {1, 23};
    Tokens ids;
    Tokens oracle_free;
    std::vector<Floats> expected;
    {
        Stage oracle(path, {0, blocks}, 1024 * MiB, &trace);
        ids = oracle.tokenize(text);
        for (size_t i = 0; i + 1 < ids.size(); ++i)
            expected.push_back(oracle.forward({ids[i]}));
        int token = ids.back();
        for (int i = 0; i < 8; ++i) {
            token = greedy(oracle.forward({token}));
            oracle_free.push_back(token);
        }
    }
    Stage first(path, {0, 1}, 512 * MiB), middle(path, {1, 23}, 512 * MiB),
        last(path, {23, 24}, 512 * MiB);
    expect_error("wrong stage input", [&] { middle.forward({}, Floats(width - 1)); });
    auto step = [&](int id) { return last.forward({}, middle.forward({}, first.forward({id}))); };
    double full = 0, staged = 0, max_delta = 0;
    for (size_t i = 0; i < expected.size(); ++i) {
        const auto scores = step(ids[i]);
        max_delta = std::max(max_delta, max_error(expected[i], scores));
        full += loss(expected[i], ids[i + 1]);
        staged += loss(scores, ids[i + 1]);
    }
    const double n = double(expected.size());
    const auto limits = read("fixtures/m1.json").at("same_build");
    check(n > 0 && max_delta <= limits.at("max_abs_logit").get<double>() &&
              std::abs(full - staged) / n <= limits.at("max_abs_log_perplexity").get<double>(),
          "held-out divergence");
    Tokens free_run;
    auto token = ids.back();
    for (int i = 0; i < 8; ++i) {
        token = greedy(step(token));
        free_run.push_back(token);
    }
    check(free_run == oracle_free, "free generation diverged");
    return {{"heldout_tokens", expected.size()},
            {"oracle_ppl", std::exp(full / n)},
            {"three_stage_ppl", std::exp(staged / n)},
            {"max_abs_logit", max_delta},
            {"free_run", free_run},
            {"middle", middle.telemetry}};
}

#include "accelerator.hpp"
#include "capacity.hpp"
#include "drift.hpp"
#include "middle.hpp"

static int number(const char *arg) {
    std::string value(arg);
    check(!value.empty() && value.find_first_not_of("0123456789") == std::string::npos,
          "expected unsigned integer");
    return std::stoi(value);
}

int main(int argc, char **argv) {
    try {
        llama_log_set(
            [](ggml_log_level level, const char *msg, void *) {
                if (level == GGML_LOG_LEVEL_ERROR)
                    std::cerr << msg;
            },
            nullptr);
        llama_backend_init();
        json result;
        if (argc == 3 && std::string(argv[1]) == "middle-drift")
            result = middle_drift(argv[2]);
        else if (argc == 4 && std::string(argv[1]) == "drift")
            result = drift(argv[2], number(argv[3]));
        else if (argc == 2 && std::string(argv[1]) == "capacity-reference")
            result = capacity_reference();
        else if (argc == 2 && std::string(argv[1]) == "capacity-diagnose")
            result = capacity_reference(true);
        else if ((argc == 3 || argc == 4 || argc == 5) &&
                 (std::string(argv[1]) == "calibrate" || std::string(argv[1]) == "accelerate")) {
            check(argc < 4 || std::string(argv[3]) != "CUDA" ||
                      std::string(argv[1]) == "calibrate" || argc == 5,
                  "CUDA sweep requires independently calibrated limits");
            result = accelerate(argv[2], std::string(argv[1]) == "calibrate",
                                argc >= 4 ? argv[3] : "Vulkan",
                                argc == 5 ? argv[4] : "fixtures/m4.json");
        } else if (argc == 2 && std::string(argv[1]) == "exercise")
            result = exercise();
        else if (argc == 6 && std::string(argv[1]) == "probe")
            result = probe(argv[2], {number(argv[3]), number(argv[4])}, number(argv[5]) * MiB);
        else if ((argc == 3 || argc == 4) && std::string(argv[1]) == "verify")
            result = verify(argv[2], argc == 4 ? number(argv[3]) : -1);
        else
            throw std::runtime_error("usage: concord-ranges verify CASE [CUT] | probe MODEL BEGIN "
                                     "END CAP_MIB | exercise | calibrate CASE [Vulkan|CUDA] | "
                                     "accelerate CASE [Vulkan|CUDA] [LIMITS_JSON]");
        llama_backend_free();
        std::cout << result.dump() << "\n";
        if (result.value("rejected", 0) > 0)
            return 2;
    } catch (const std::exception &e) {
        std::cerr << "ranges: " << e.what() << "\n";
        return 1;
    }
}
