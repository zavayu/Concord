// Select the worst residual coordinate from the isolated prefill, then
// replay the FFN projections at that token using identical inputs.
static json isolated_ffn(const std::string &path, ggml_backend_dev_t device, int block,
                         const Floats &source, const Floats &expected, const Floats &actual) {
    auto g = capacity_geometry;
    auto peak = compare_signal(expected, actual).at("index").get<size_t>();
    size_t row = peak / g.hidden;
    int batch = int(source.size() / g.hidden);
    auto suffix = "-" + std::to_string(block);
    auto capture = [&](ggml_backend_dev_t dev, const Floats &plain) {
        Signals signals;
        Trace trace;
        trace.probe = [&](ggml_tensor *t, bool ask) {
            std::string name = t->name;
            if (name != "ffn_inp" + suffix && name != "ffn_norm" + suffix &&
                name != "ffn_swiglu" + suffix && name != "ffn_out" + suffix)
                return false;
            check(t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
                      ggml_nelements(t) == t->ne[0] * batch,
                  "FFN signal shape");
            if (!ask) {
                auto &v = signals[name].values;
                v.resize(ggml_nelements(t));
                ggml_backend_tensor_get(t, v.data(), 0, ggml_nbytes(t));
            }
            return true;
        };
        Stage layer(path, {block, block + 1, g}, 2048 * MiB, &trace, llama_init_from_model, dev);
        auto observed = layer.forward({}, source);
        check(!trace.failed && observed == plain, "isolated FFN probe changed output");
        return signals;
    };
    auto cpu = capture(nullptr, expected), gpu = capture(device, actual);
    json report = {{"row", row}, {"channel", peak % g.hidden}};
    for (auto &[key, s] : cpu)
        report["signals"][key] = compare_signal(s.values, gpu.at(key).values);
    auto &a = cpu.at("ffn_swiglu" + suffix).values;
    auto &b = gpu.at("ffn_swiglu" + suffix).values;
    size_t ffn_width = a.size() / batch, offset = row * ffn_width, channel = 0;
    for (size_t j = 1; j < ffn_width; ++j)
        if (std::abs(a[offset + j] - b[offset + j]) >
            std::abs(a[offset + channel] - b[offset + channel]))
            channel = j;
    auto test = [&](std::string weight, std::string x, size_t out) {
        auto name = "blk." + std::to_string(block) + "." + weight + ".weight";
        report["replay"][name] = replay(path, device, name, cpu.at(x + suffix).values,
                                        gpu.at(x + suffix).values, batch, out, row);
    };
    test("ffn_up", "ffn_norm", channel);
    test("ffn_gate", "ffn_norm", channel);
    test("ffn_down", "ffn_swiglu", peak % g.hidden);
    return report;
}
// Teacher-force every call, retaining each stage's own KV across calls.
// Load only one stage at a time so the diagnostic also fits the laptop.
static json middle_drift(const std::string &backend) {
    auto device = discrete_accelerator(backend);
    const auto g = capacity_geometry;
    const std::string path = "models/qwen32.gguf";
    auto gold = read("fixtures/m4-capacity-reference.json");
    auto prompt = gold.at("prompt").get<Tokens>();
    auto targets = gold.at("targets").get<Tokens>();
    auto held = gold.at("held").get<Tokens>();
    check(prompt.size() == 39 && targets.size() == 32 && held.size() == 9, "trajectory shape");
    std::vector<Step> steps;
    Tokens input = prompt;
    for (size_t i = 0; i < 41; ++i) {
        int target = i < 32 ? targets[i] : -1, label = i >= 32 ? held[i - 32] : -1;
        steps.push_back({input, {}, {}, target, label});
        input = {i < 32 ? target : label};
    }
    using Series = std::vector<Floats>;
    auto run = [&](int first, int end, ggml_backend_dev_t dev, const Series &source) {
        Stage stage(path, {first, end, g}, 4096 * MiB, nullptr, llama_init_from_model, dev);
        Series result;
        for (size_t i = 0; i < steps.size(); ++i)
            result.push_back(first ? stage.forward({}, source.at(i))
                                   : stage.forward(steps[i].input));
        return result;
    };
    Series rows;
    int begin = 0;
    for (int end : {6, 12, 19}) {
        rows = run(begin, end, nullptr, rows);
        begin = end;
    }
    std::map<int, Series> cpu, tails;
    cpu[19] = std::move(rows);
    json report = {{"backend", backend}, {"calls", steps.size()}};
    auto compare = [&](const Series &expected, const Series &actual) {
        Variation prefill, decode;
        for (size_t i = 0; i < steps.size(); ++i)
            (i ? decode : prefill).hidden(expected.at(i), actual.at(i), g.hidden);
        return json{{"prefill", prefill.boundary},
                    {"decode", decode.boundary},
                    {"relative", std::max(prefill.relative, decode.relative)}};
    };
    for (int i = 19; i < 27; i++) {
        cpu[i + 1] = run(i, i + 1, nullptr, cpu.at(i));
        auto gpu = run(i, i + 1, device, cpu.at(i));
        if (i == 23 || i == 26)
            report["ffn"][std::to_string(i)] =
                isolated_ffn(path, device, i, cpu.at(i)[0], cpu.at(i + 1)[0], gpu[0]);
        report["isolated"][std::to_string(i)] = compare(cpu.at(i + 1), gpu);
    }
    for (int i = 19; i < 27; i++) {
        tails[i] = run(i, 27, device, cpu.at(i));
        report["tails"][std::to_string(i)] = compare(cpu.at(27), tails.at(i));
    }
    if (backend == "Vulkan") {
        std::ifstream file("private/capacity/reference.bin", std::ios::binary);
        file.exceptions(std::ios::badbit | std::ios::failbit);
        auto read_row = [&](size_t n) {
            Floats v(n);
            file.read(reinterpret_cast<char *>(v.data()), n * sizeof(float));
            return v;
        };
        size_t verified = 0;
        for (size_t i = 0; i < steps.size(); ++i) {
            steps[i].logits = read_row(g.tokens);
            for (int cut : gold.at("cuts")) {
                auto v = read_row(steps[i].input.size() * g.hidden);
                if (cpu.count(cut)) {
                    check(v == cpu.at(cut)[i], "CPU reconstruction differs from oracle");
                    ++verified;
                }
            }
        }
        check(verified == 7 * steps.size() && file.peek() == EOF, "reference coverage");
        report["oracle_checks"] = verified;
        Stage head(path, {27, g.layers, g}, 13500 * MiB, nullptr, llama_init_from_model, device);
        auto score = [&](const Series &series, int mode) {
            head.reset_sequence();
            Variation v;
            for (size_t i = 0; i < steps.size(); ++i) {
                bool replace = mode == 0 || (mode == 1 && !i) || (mode == 2 && i);
                auto &x = replace ? series[i] : cpu.at(27)[i];
                v.hidden(cpu.at(27)[i], x, g.hidden);
                v.observe(steps[i], head.forward({}, x));
            }
            return v.report();
        };
        report["control"] = score(cpu.at(27), 0);
        check(report["control"]["logit"] == 0, "head replay differs from oracle");
        for (auto &[start, series] : tails) {
            auto &v = report["scores"][std::to_string(start)];
            v["all"] = score(series, 0);
            v["prefill_only"] = score(series, 1);
            v["decode_only"] = score(series, 2);
        }
    }
    return report;
}
