// Replaces examples/eval-callback/eval-callback.cpp in a llama.cpp checkout (build 12375, commit 9d25e0014).
// Greedy-decodes N tokens from one prompt on the CPU and logs the router's top-8 expert ids for every
// generated token and every layer. Prefill routes are not logged.
//
// Output: one text line per (generated token, layer), appended to ROUTE_FILE:
//   <prompt_tag> <gen_index> <layer> <id0> ... <id7>
// The ids are in llama.cpp's order (highest router probability first).
//
// Environment: ROUTE_FILE (output path), PROMPT_TAG (label written on each line).
// Arguments: the usual llama.cpp options, e.g. -m model.gguf -f prompt.txt -n 300 -ngl 0 -t 48 -c 2048.

#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <clocale>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static FILE *       route_out  = nullptr;
static const char * prompt_tag = "";
static int          gen_index  = -1;   // -1 while prefilling, then 0, 1, ... per generated token

static bool wants(const char * name) {
    return strncmp(name, "ffn_moe_topk-", 13) == 0;
}

static bool route_cb(struct ggml_tensor * t, bool ask, void * /*user_data*/) {
    if (ask) {
        return wants(t->name);
    }
    if (!wants(t->name) || gen_index < 0 || t->ne[0] != 8 || t->ne[1] != 1) {
        return true;
    }
    const int layer = atoi(t->name + 13);
    int32_t ids[8];
    ggml_backend_tensor_get(t, ids, 0, sizeof(ids));
    fprintf(route_out, "%s %d %d", prompt_tag, gen_index, layer);
    for (int k = 0; k < 8; ++k) {
        fprintf(route_out, " %d", ids[k]);
    }
    fprintf(route_out, "\n");
    return true;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    const char * route_file = getenv("ROUTE_FILE");
    prompt_tag = getenv("PROMPT_TAG") ? getenv("PROMPT_TAG") : "prompt";
    if (!route_file) {
        fprintf(stderr, "set ROUTE_FILE\n");
        return 1;
    }
    route_out = fopen(route_file, "a");
    if (!route_out) {
        fprintf(stderr, "cannot open %s\n", route_file);
        return 1;
    }
    const int n_gen = params.n_predict > 0 ? params.n_predict : 256;

    llama_backend_init();
    llama_numa_init(params.numa);

    params.cb_eval = route_cb;
    params.cb_eval_user_data = nullptr;
    params.warmup = false;

    auto llama_init = common_init_from_params(params);
    auto * model = llama_init->model();
    auto * ctx   = llama_init->context();
    if (model == nullptr || ctx == nullptr) {
        LOG_ERR("failed to init\n");
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);

    std::vector<llama_token> tokens = common_tokenize(ctx, params.prompt, llama_vocab_get_add_bos(vocab), true);
    if (tokens.empty()) {
        LOG_ERR("no input tokens (use -f prompt.txt)\n");
        return 1;
    }

    // prefill: all prompt tokens in one batch, logits only for the last one
    common_batch batch(ctx);
    for (size_t i = 0; i < tokens.size(); ++i) {
        batch.add(tokens[i], (llama_pos) i, 0, i + 1 == tokens.size());
    }
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        LOG_ERR("prefill failed\n");
        return 1;
    }

    llama_pos pos = (llama_pos) tokens.size();
    int generated = 0;
    for (gen_index = 0; gen_index < n_gen; ++gen_index) {
        const float * logits = llama_get_logits_ith(ctx, -1);
        llama_token best = 0;
        for (int32_t v = 1; v < n_vocab; ++v) {
            if (logits[v] > logits[best]) {
                best = v;
            }
        }
        generated++;
        if (llama_vocab_is_eog(vocab, best)) {
            break;
        }
        common_batch step(ctx);
        step.add(best, pos++, 0, true);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, step.get())) {
            LOG_ERR("decode failed\n");
            return 1;
        }
    }
    fprintf(stderr, "%s: prompt_tokens=%zu generated=%d\n", prompt_tag, tokens.size(), generated);

    fclose(route_out);
    llama_backend_free();
    return 0;
}
