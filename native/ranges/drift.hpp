// Offline diagnostic. Captured tensors are never fed into a qualified request.
struct Signal {
    std::string op;
    Floats values;
};
using Signals = std::map<std::string, Signal>;

static json compare_signal(const Floats &cpu, const Floats &gpu) {
    check(!cpu.empty() && cpu.size() == gpu.size(), "signal length");
    double error = 0, energy = 0, peak = 0, scale = 0;
    size_t index = 0;
    for (size_t i = 0; i < cpu.size(); ++i) {
        double a = cpu[i], b = gpu[i], d = std::abs(a - b);
        check(std::isfinite(d), "nonfinite signal");
        if (d > peak) {
            peak = d;
            index = i;
        }
        scale = std::max(scale, std::abs(a));
        error += d * d;
        energy += a * a;
    }

    return {{"max_abs", peak},
            {"relative", energy ? json(std::sqrt(error / energy)) : json(nullptr)},
            {"reference_peak", scale},
            {"index", index}};
}

#include "replay.hpp"
static json drift(const std::string &backend, int count) {
    check(count >= 1 && count <= 27, "prefix length");
    auto device = discrete_accelerator(backend);
    const auto g = capacity_geometry;
    auto gold = read("fixtures/m4-capacity-reference.json");
    auto prompt = gold.at("prompt").get<Tokens>();
    const std::string path = "models/qwen32.gguf";
    Range span{0, count, g};
    json report = {{"backend", backend}, {"blocks", count}, {"tokens", prompt.size()}};
    Signals cpu, gpu;
    auto run = [&](ggml_backend_dev_t dev, Signals *signals) {
        Trace trace;
        trace.probe = [&](ggml_tensor *t, bool ask) {
            std::string name = t->name;
            if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) ||
                t->ne[1] != int64_t(prompt.size()) || t->ne[2] != 1 || t->ne[3] != 1)
                return false;
            bool residual = name.rfind("l_out-", 0) == 0;
            if (!residual && name.rfind("ffn_inp-", 0) != 0 && name.rfind("ffn_out-", 0) != 0 &&
                name.rfind("attn_norm-", 0) != 0 && name.rfind("ffn_norm-", 0) != 0 &&
                name.rfind("ffn_up-", 0) != 0 && name.rfind("ffn_gate-", 0) != 0 &&
                name.rfind("ffn_swiglu-", 0) != 0 && name.rfind("Qcur-", 0) != 0 &&
                t->op != GGML_OP_GET_ROWS)
                return false;
            if (ask)
                return true;
            size_t n =
                residual || name == "attn_norm-0" || name == "ffn_norm-5" || name == "ffn_swiglu-5"
                    ? ggml_nelements(t)
                    : t->ne[0];
            auto &s = (*signals)[name];
            s.op = ggml_op_name(t->op);
            s.values.resize(n);
            ggml_backend_tensor_get(t, s.values.data(), n == size_t(t->ne[0]) ? t->nb[1] : 0,
                                    n * sizeof(float));
            return true;
        };
        Stage stage(path, span, 10240 * MiB, signals ? &trace : nullptr, llama_init_from_model,
                    dev);
        auto result = stage.forward(prompt);
        check(!trace.failed && result.size() == prompt.size() * g.hidden, "trace failed");
        return result;
    };
    for (bool accelerated : {false, true}) {
        auto dev = accelerated ? device : nullptr;
        auto &signals = accelerated ? gpu : cpu;
        auto observed = run(dev, &signals);
        auto plain = run(dev, nullptr);
        auto final_key = "l_out-" + std::to_string(count - 1);
        if (!signals.count(final_key))
            signals.emplace(final_key, Signal{"returned", observed});
        check(observed == signals.at(final_key).values, "last trace");
        for (int i = 0; i < count; i++)
            check(signals.count("l_out-" + std::to_string(i)),
                  "missing residual " + std::to_string(i));
        report[accelerated ? "gpu_probe_effect" : "cpu_probe_effect"] =
            compare_signal(plain, observed);
    }
    for (auto &[name, s] : cpu) {
        if (!gpu.count(name))
            continue;
        auto &other = gpu.at(name);
        auto v = compare_signal(s.values, other.values);
        v["op"] = s.op;
        v["elements"] = s.values.size();
        report["signals"][name] = v;
    }
    for (int i = 0; i < count; i++) {
        auto key = "l_out-" + std::to_string(i);
        auto &a = cpu.at(key).values;
        auto &b = gpu.at(key).values;
        check(a.size() == prompt.size() * g.hidden && b.size() == a.size(), "bad residual shape");
        for (size_t j = 0; j < prompt.size(); ++j) {
            auto offset = j * g.hidden;
            auto v = compare_signal(Floats(a.begin() + offset, a.begin() + offset + g.hidden),
                                    Floats(b.begin() + offset, b.begin() + offset + g.hidden));
            report["layers"][i].push_back(v);
        }
    }
    auto test = [&](const std::string &w, const std::string &x, size_t channel) {
        report["replay"][w] = replay(path, device, w, cpu.at(x).values, gpu.at(x).values,
                                     int(prompt.size()), channel);
    };
    test("blk.0.attn_q.weight", "attn_norm-0", 0);
    if (count >= 6) {
        test("blk.5.ffn_up.weight", "ffn_norm-5", 10445);
        test("blk.5.ffn_gate.weight", "ffn_norm-5", 10445);
        test("blk.5.ffn_down.weight", "ffn_swiglu-5", 3094);
    }
    if (count >= 6) {
        // Re-run the block from an identical input to separate local arithmetic
        // from the effects of upstream drift.
        auto &source = cpu.at("l_out-4").values;
        auto &target = cpu.at("l_out-5").values;
        Stage layer(path, {5, 6, g}, 2048 * MiB, nullptr, llama_init_from_model, device);
        auto actual = layer.forward({}, source);
        report["block5_same_input"] = compare_signal(target, actual);
    }
    if (count == 27) {
        const auto &target = cpu.at("l_out-26").values;
        for (int start : {6, 7, 12, 19, 22, 24}) {
            Stage tail(path, {start, 27, g}, 10240 * MiB, nullptr, llama_init_from_model, device);
            auto actual = tail.forward({}, cpu.at("l_out-" + std::to_string(start - 1)).values);
            Variation v;
            v.hidden(target, actual, g.hidden);
            report["prefix_interventions"][std::to_string(start)] = {{"boundary", v.boundary},
                                                                     {"relative", v.relative}};
        }
    }
    return report;
}
