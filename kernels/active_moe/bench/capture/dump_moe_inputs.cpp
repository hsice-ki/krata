// Replaces examples/eval-callback/eval-callback.cpp in a llama.cpp checkout (build 12375, commit 9d25e0014).
// It writes, for every layer, the input of the MoE block and the router's top-8 expert ids for each prompt token:
//   attn_post_norm-<L>.bin  f32, shape [n_tokens, 2048]  (RMS-normed attention output, the MoE block input)
//   ffn_moe_topk-<L>.bin    i32, shape [n_tokens, 8]     (expert ids chosen by the router, in llama.cpp's order)
// Output goes to the directory in the DUMP_DIR environment variable. Run with the whole prompt in one ubatch
// (-b and -ub at least the prompt length), so each tensor is written once.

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

static const char * dump_dir = nullptr;

static bool wants(const char * name) {
    return strncmp(name, "attn_post_norm-", 15) == 0 || strncmp(name, "ffn_moe_topk-", 13) == 0;
}

// Called by ggml's scheduler twice per graph node: with ask = true to ask for the data, then with ask = false.
static bool dump_cb(struct ggml_tensor * t, bool ask, void * /*user_data*/) {
    if (ask) {
        return wants(t->name);
    }
    if (!wants(t->name)) {
        return true;
    }
    const int64_t ne0 = t->ne[0], ne1 = t->ne[1];
    const size_t  esz = ggml_type_size(t->type);
    std::vector<uint8_t> raw(ggml_nbytes(t));
    ggml_backend_tensor_get(t, raw.data(), 0, raw.size());

    // copy row by row so that strided views (the top-k view) come out contiguous
    std::vector<uint8_t> out(ne0 * ne1 * esz);
    for (int64_t i1 = 0; i1 < ne1; ++i1) {
        memcpy(out.data() + i1 * ne0 * esz, raw.data() + i1 * t->nb[1], ne0 * esz);
    }

    char path[1024];
    snprintf(path, sizeof(path), "%s/%s.bin", dump_dir, t->name);
    FILE * f = fopen(path, "wb");
    if (!f) {
        fprintf(stderr, "cannot open %s\n", path);
        return false;
    }
    fwrite(out.data(), 1, out.size(), f);
    fclose(f);
    fprintf(stderr, "dumped %s type=%s shape=[%lld, %lld]\n", t->name, ggml_type_name(t->type),
            (long long) ne1, (long long) ne0);
    return true;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    dump_dir = getenv("DUMP_DIR");
    if (!dump_dir) {
        fprintf(stderr, "set DUMP_DIR\n");
        return 1;
    }

    llama_backend_init();
    llama_numa_init(params.numa);

    params.cb_eval = dump_cb;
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
    std::vector<llama_token> tokens = common_tokenize(ctx, params.prompt, llama_vocab_get_add_bos(vocab), true);
    if (tokens.empty()) {
        LOG_ERR("no input tokens (use -f prompt.txt)\n");
        return 1;
    }
    fprintf(stderr, "n_tokens=%zu\n", tokens.size());

    // Every token must be an output. Otherwise llama.cpp keeps only the last token's rows in the final layer,
    // and layer 39 would be captured for one token only.
    common_batch batch(ctx);
    for (size_t i = 0; i < tokens.size(); ++i) {
        batch.add(tokens[i], (llama_pos) i, 0, true);
    }
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        LOG_ERR("failed to eval\n");
        return 1;
    }

    llama_backend_free();
    return 0;
}
