// The M4 harness shares the deterministic M1 oracle, inputs and metric helpers.
struct Variation {
    double boundary = 0, relative = 0, logit = 0, overlap = 0, min_overlap = 1, nll = 0, held = 0;
    void hidden(const Floats &ref, const Floats &values, size_t row_width = width) {
        check(row_width && ref.size() % row_width == 0, "residual shape");
        boundary = std::max(boundary, max_error(ref, values));
        for (size_t p = 0; p < ref.size(); p += row_width) {
            double diff = 0, norm = 0;
            for (size_t i = p; i < p + row_width; ++i) {
                double x = ref[i], d = x - values[i];
                diff += d * d;
                norm += x * x;
            }
            check(norm > 0 && std::isfinite(diff), "invalid residual");
            relative = std::max(relative, std::sqrt(diff / norm));
        }
    }
    size_t calls = 0, targets = 0, differences = 0, held_count = 0;
    void observe(const Step &step, const Floats &v) {
        logit = std::max(logit, max_error(step.logits, v));
        auto expected = top5(step.logits);
        double match = 0;
        for (auto id : top5(v))
            match += expected.count(id);
        min_overlap = std::min(min_overlap, match / 5);
        overlap += match / 5;
        ++calls;
        if (step.target >= 0) {
            differences += greedy(v, step.logits.size()) != step.target;
            nll += loss(v, step.target) - loss(step.logits, step.target);
            ++targets;
        }
        if (step.heldout >= 0) {
            held += loss(v, step.heldout) - loss(step.logits, step.heldout);
            ++held_count;
        }
    }
    json report() const {
        check(targets && held_count && calls && std::isfinite(nll) && std::isfinite(held),
              "invalid observations");
        return {{"boundary", boundary},
                {"relative", relative},
                {"logit", logit},
                {"mean_top5", overlap / calls},
                {"min_top5", min_overlap},
                {"trajectory", std::abs(nll) / targets},
                {"heldout", std::abs(held) / held_count},
                {"different_ids", differences},
                {"targets", targets},
                {"calls", calls}};
    }
};

static json compact_stage(const Stage &stage) {
    auto v = stage.telemetry;
    v["weight_count"] = v.at("weights").size();
    v["kv_count"] = v.at("kv").size();
    v.erase("weights");
    v.erase("kv");
    return v;
}
static void gate(const json &measured, const json &limits) {
    for (auto key : {"boundary", "relative", "logit", "heldout", "trajectory", "different_ids"})
        check(measured.at(key) <= limits.at(key),
              std::string("excess ") + key + " " + measured.dump());
    for (auto key : {"mean_top5", "min_top5"})
        check(measured.at(key) >= limits.at(key),
              std::string("low ") + key + " " + measured.dump());
}

static json accelerate(const std::string &name, bool calibrate,
                       const std::string &backend = "Vulkan",
                       const std::string &limits_path = "fixtures/m4.json") {
    auto device = discrete_accelerator(backend);
    const char gpu = backend == "CUDA" ? 'g' : 'v';
    size_t available, total;
    ggml_backend_dev_memory(device, &available, &total);
    auto spec = read("fixtures/m1.json").at("cases").at(name);
    auto path = "models/" + spec.at("model").get<std::string>() + ".gguf";
#ifdef _WIN32
    auto gold = read("fixtures/windows.json").at(name);
#else
    auto gold = read("fixtures/linux.json").at(name);
#endif
    std::set<int> cuts;
    if (spec.at("cuts") == "all") {
        for (int i = 1; i < blocks; ++i)
            cuts.insert(i);
    } else
        cuts = spec.at("cuts").get<std::set<int>>();
    std::cerr << name << " CPU oracle\n";
    auto steps = reference(path, gold, cuts);
    json report = {
        {"case", name}, {"accelerator", backend}, {"total", total}, {"available", available}};
    json limits;
    if (!calibrate)
        limits = read(limits_path.c_str()).at(name);
    std::vector<Step> vk;
    {
        std::cerr << name << " unsplit " << backend << "\n";
        Trace trace;
        trace.cuts = cuts;
        Stage full(path, {0, blocks}, 1024 * MiB, &trace, llama_init_from_model, device);
        Variation baseline;
        size_t progress = 0;
        for (const auto &step : steps) {
            if (progress % 32 == 0)
                std::cerr << name << " unsplit step " << progress << "\n";
            ++progress;
            trace.rows.clear();
            auto scores = full.forward(step.input);
            check(!trace.failed && trace.rows.size() == cuts.size(), "trace missing");
            for (int cut : cuts)
                baseline.hidden(step.boundary.at(cut), trace.rows.at(cut));
            baseline.observe(step, scores);
            if (!calibrate)
                vk.push_back({{}, std::move(trace.rows), std::move(scores)});
        }
        report["full"] = compact_stage(full);
        report["baseline"] = baseline.report();
        if (!calibrate)
            gate(report["baseline"], limits);
    }
    if (calibrate)
        return report;
    report["rejected"] = 0;
    for (int cut : cuts) {
        for (std::string order :
             {std::string(2, gpu), std::string("c") + gpu, std::string(1, gpu) + "c"}) {
            std::cerr << name << " cut " << cut << " " << order << " loading\n";
            Stage left(path, {0, cut}, 1024 * MiB, nullptr, llama_init_from_model,
                       order[0] == gpu ? device : nullptr);
            Stage right(path, {cut, blocks}, 1024 * MiB, nullptr, llama_init_from_model,
                        order[1] == gpu ? device : nullptr);
            Variation delta;
            std::cerr << name << " cut " << cut << " " << order << " executing\n";
            double same_hidden = 0, same_logits = 0;
            for (const auto &step : steps) {
                if (delta.calls % 32 == 0)
                    std::cerr << name << " " << order << " step " << delta.calls << " left\n";
                auto values = left.forward(step.input);
                delta.hidden(step.boundary.at(cut), values);
                if (delta.calls % 32 == 0)
                    std::cerr << name << " " << order << " step " << delta.calls << " right\n";
                auto scores = right.forward({}, values);
                if (order == std::string(2, gpu)) {
                    auto &ref = vk.at(delta.calls);
                    same_hidden = std::max(same_hidden, max_error(ref.boundary.at(cut), values));
                    same_logits = std::max(same_logits, max_error(ref.logits, scores));
                }
                delta.observe(step, scores);
            }
            auto result = delta.report();
            if (order == std::string(2, gpu)) {
                result["same_hidden"] = same_hidden;
                result["same_logits"] = same_logits;
                check(same_hidden <= 1e-5 && same_logits <= 1e-5,
                      "accelerator split drift: " + result.dump());
            }
            try {
                gate(result, limits);
                result["accepted"] = true;
            } catch (const std::runtime_error &) {
                result["accepted"] = false;
                report["rejected"] = report["rejected"].get<int>() + 1;
            }
            std::cerr << name << " cut " << cut << " " << order << " " << result.dump() << "\n";
            result["left"] = compact_stage(left);
            result["right"] = compact_stage(right);
            result["order"] = order;
            result["cut"] = cut;
            report["runs"].push_back(std::move(result));
        }
    }
    return report;
}
