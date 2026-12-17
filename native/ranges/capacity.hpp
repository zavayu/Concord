// Calibrate on two complete, unsplit llama.cpp graphs. Only the offload count changes.
static json capacity_reference(bool diagnose = false) {
    const auto g = capacity_geometry;
    const std::set<int> cuts{19, 20, 21, 22, 23, 24, 27, 40, 41, 42, 43, 44, 45};
    const std::string path = "models/qwen32.gguf";
    std::vector<Step> gold;
    Tokens prompt, targets, held;
    json result;
    for (int offload : {37, 32}) {
        Trace trace;
        trace.cuts = cuts;
        trace.record_devices = diagnose;
        Stage model(path, {0, g.layers, g}, 22ull * 1024 * MiB, &trace, llama_init_from_model,
                    nullptr, diagnose ? 37 : offload, diagnose && offload == 37);
        Variation metrics;
        Tokens input =
            model.tokenize("<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a "
                           "helpful assistant.<|im_end|>\n<|im_start|>user\nWrite a paragraph "
                           "about the ocean and its wildlife.<|im_end|>\n<|im_start|>assistant\n",
                           true);
        auto suffix = model.tokenize(" The red boat sailed across the quiet lake.");
        if (gold.empty()) {
            prompt = input;
            held = suffix;
        }
        check(prompt == input && held == suffix && prompt.size() == 39 && held.size() == 9,
              "capacity tokenizer");
        for (size_t i = 0; i < 32 + held.size(); ++i) {
            trace.rows.clear();
            auto scores = model.forward(input);
            check(!trace.failed && trace.rows.size() == cuts.size(), "missing reference trace");
            for (auto cut : cuts)
                check(trace.rows.at(cut).size() == input.size() * g.hidden, "reference shape");
            if (offload == 37) {
                int target = -1, label = -1;
                if (i < 32) {
                    target = greedy(scores, g.tokens);
                    check(!model.piece(target).second, "short capacity trajectory");
                    targets.push_back(target);
                } else
                    label = held.at(i - 32);
                gold.push_back({input, std::move(trace.rows), std::move(scores), target, label});
            } else {
                const auto &step = gold.at(i);
                check(step.input == input, "trajectory");
                for (auto cut : cuts)
                    metrics.hidden(step.boundary.at(cut), trace.rows.at(cut), g.hidden);
                metrics.observe(step, scores);
            }
            input = {i < 32 ? targets.at(i) : held.at(i - 32)};
        }
        if (diagnose)
            result[offload == 37 ? "auto_ops" : "fixed_ops"] = trace.operations;
        if (offload == 32)
            result["variation"] = metrics.report();
        result["allocations"][std::to_string(offload)] = model.telemetry.at("allocated_total");
    }
    if (diagnose)
        return result;
    std::filesystem::create_directories("private/capacity");
    std::ofstream file("private/capacity/reference.bin", std::ios::binary);
    file.exceptions(std::ios::badbit | std::ios::failbit);
    auto write = [&](auto &v) {
        file.write(reinterpret_cast<const char *>(v.data()), v.size() * sizeof(v[0]));
    };
    for (const auto &step : gold) {
        write(step.logits);
        for (auto cut : cuts)
            write(step.boundary.at(cut));
    }
    file.close();
    result["cuts"] = cuts;
    result["prompt"] = prompt;
    result["targets"] = targets;
    result["held"] = held;
    return result;
}
