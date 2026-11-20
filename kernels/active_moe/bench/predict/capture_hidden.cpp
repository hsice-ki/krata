// Extends bench/profile/route_capture.cpp (llama.cpp 9d25e0014) so that every decode token also logs, per layer,
// the layer's input hidden state (fp32, 2048 values), the router logits (256, before softmax) and the top-8 ids.
// The route_capture.cpp file is kept unchanged; this file is the superset used by the expert-prediction study.
//
// Replaces examples/eval-callback/eval-callback.cpp in a llama.cpp checkout (build 12375, commit 9d25e0014).
// Greedy-decodes N tokens from one prompt on the CPU. Prefill is not logged.
//
// Layer input for layer L is the tensor "inp_embd" for L = 0 and "l_out-(L-1)" otherwise (the residual stream before
// attention of layer L). Router logits are "ffn_moe_logits-L", ids are "ffn_moe_topk-L".
//
// Output (binary, one fixed-size record per (generated token, layer), appended to TRACE_FILE):
//   struct Rec { int32 gen; int32 layer; int32 ids[8]; float logits[256]; float hid[2048]; }  // 9256 bytes
// Also written: PROMPT_TAG.tokens (generated token ids, one per line) and PROMPT_TAG.txt (detokenized text).
//
// Environment: TRACE_FILE (output path), PROMPT_TAG (label for the text sidecars).
// Arguments: the usual llama.cpp options, e.g. -m model.gguf -f prompt.txt -n 576 -ngl 0 -t 12 -c 2048.

#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <clocale>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static constexpr int N_EMBD   = 2048;
static constexpr int N_EXPERT = 256;
static constexpr int N_USED   = 8;
static constexpr int MAX_LAYER = 64;

#pragma pack(push, 1)
struct TraceRec {
    int32_t gen;
    int32_t layer;
    int32_t ids[N_USED];
    float   logits[N_EXPERT];
    float   hid[N_EMBD];
};
#pragma pack(pop)
static_assert(sizeof(TraceRec) == 9256, "record layout");

static FILE *       trace_out  = nullptr;
static int          gen_index  = -1;   // -1 while prefilling, then 0, 1, ... per generated token
static int          n_layer_   = 0;

// Per-layer staging: the hidden input and router logits arrive before the top-k of the same layer.
static std::vector<float> hid_in[MAX_LAYER];
static bool               hid_ok[MAX_LAYER];
static std::vector<float> logits_buf[MAX_LAYER];
static bool               logits_ok[MAX_LAYER];

static int layer_of(const char * name, const char * prefix) {
    const size_t n = strlen(prefix);
    if (strncmp(name, prefix, n) != 0) {
        return -2;
    }
    return atoi(name + n);
}

static bool wants(const char * name) {
    if (strcmp(name, "inp_embd") == 0) {
        return true;
    }
    return strncmp(name, "l_out-", 6) == 0 || strncmp(name, "ffn_moe_logits-", 15) == 0 ||
           strncmp(name, "ffn_moe_topk-", 13) == 0;
}

static bool route_cb(struct ggml_tensor * t, bool ask, void * /*user_data*/) {
    if (ask) {
        return wants(t->name);
    }
    if (!wants(t->name) || gen_index < 0) {
        return true;
    }
    if (strcmp(t->name, "inp_embd") == 0) {
        // layer 0 input: [n_embd, 1] for one decode token
        if (t->ne[0] != N_EMBD || t->ne[1] != 1) return true;
        hid_in[0].resize(N_EMBD);
        ggml_backend_tensor_get(t, hid_in[0].data(), 0, N_EMBD * sizeof(float));
        hid_ok[0] = true;
        return true;
    }
    if (strncmp(t->name, "l_out-", 6) == 0) {
        const int L = layer_of(t->name, "l_out-") + 1;   // input of layer L
        if (L < 0 || L >= MAX_LAYER || t->ne[0] != N_EMBD || t->ne[1] != 1) return true;
        hid_in[L].resize(N_EMBD);
        ggml_backend_tensor_get(t, hid_in[L].data(), 0, N_EMBD * sizeof(float));
        hid_ok[L] = true;
        return true;
    }
    if (strncmp(t->name, "ffn_moe_logits-", 15) == 0) {
        const int L = layer_of(t->name, "ffn_moe_logits-");
        if (L < 0 || L >= MAX_LAYER || t->ne[0] != N_EXPERT || t->ne[1] != 1) return true;
        logits_buf[L].resize(N_EXPERT);
        ggml_backend_tensor_get(t, logits_buf[L].data(), 0, N_EXPERT * sizeof(float));
        logits_ok[L] = true;
        return true;
    }
    // ffn_moe_topk-L: the record is complete once the layer's input and logits have been staged
    const int L = layer_of(t->name, "ffn_moe_topk-");
    if (L < 0 || L >= MAX_LAYER || t->ne[0] != N_USED || t->ne[1] != 1) {
        return true;
    }
    if (!hid_ok[L] || !logits_ok[L]) {
        fprintf(stderr, "missing staged tensors for layer %d at gen %d\n", L, gen_index);
        return true;
    }
    TraceRec rec;
    memset(&rec, 0, sizeof(rec));
    rec.gen = gen_index;
    rec.layer = L;
    ggml_backend_tensor_get(t, rec.ids, 0, sizeof(rec.ids));
    memcpy(rec.logits, logits_buf[L].data(), sizeof(rec.logits));
    memcpy(rec.hid, hid_in[L].data(), sizeof(rec.hid));
    fwrite(&rec, sizeof(rec), 1, trace_out);
    hid_ok[L] = false;
    logits_ok[L] = false;
    return true;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    const char * trace_file = getenv("TRACE_FILE");
    const char * tag_env    = getenv("PROMPT_TAG");
    const std::string tag   = tag_env ? tag_env : "prompt";
    if (!trace_file) {
        fprintf(stderr, "set TRACE_FILE\n");
        return 1;
    }
    trace_out = fopen(trace_file, "wb");
    if (!trace_out) {
        fprintf(stderr, "cannot open %s\n", trace_file);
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
    n_layer_ = llama_model_n_layer(model);
    if (n_layer_ > MAX_LAYER) {
        LOG_ERR("too many layers\n");
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    if (llama_model_n_embd(model) != N_EMBD) {
        LOG_ERR("unexpected n_embd\n");
        return 1;
    }

    std::vector<llama_token> tokens = common_tokenize(ctx, params.prompt, llama_vocab_get_add_bos(vocab), true);
    if (tokens.empty()) {
        LOG_ERR("no input tokens (use -f prompt.txt)\n");
        return 1;
    }

    // prefill: all prompt tokens in one batch, logits only for the last one (not traced)
    common_batch batch(ctx);
    for (size_t i = 0; i < tokens.size(); ++i) {
        batch.add(tokens[i], (llama_pos) i, 0, i + 1 == tokens.size());
    }
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        LOG_ERR("prefill failed\n");
        return 1;
    }

    std::vector<llama_token> generated_ids;
    llama_pos pos = (llama_pos) tokens.size();
    for (gen_index = 0; gen_index < n_gen; ++gen_index) {
        const float * logits = llama_get_logits_ith(ctx, -1);
        llama_token best = 0;
        for (int32_t v = 1; v < n_vocab; ++v) {
            if (logits[v] > logits[best]) {
                best = v;
            }
        }
        generated_ids.push_back(best);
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
    // the eog token (if any) was sampled but never fed back: it has no trace record
    const int n_traced = gen_index < n_gen ? gen_index : n_gen;
    fprintf(stderr, "%s: prompt_tokens=%zu traced_tokens=%d generated=%zu\n", tag.c_str(), tokens.size(), n_traced,
            generated_ids.size());

    fclose(trace_out);

    const std::string base = trace_file;
    FILE * fi = fopen((base + ".tokens").c_str(), "w");
    FILE * ft = fopen((base + ".txt").c_str(), "w");
    if (fi && ft) {
        std::string text;
        for (auto id : generated_ids) {
            fprintf(fi, "%d\n", (int) id);
            text += common_token_to_piece(ctx, id, true);
        }
        fwrite(text.data(), 1, text.size(), ft);
    }
    if (fi) fclose(fi);
    if (ft) fclose(ft);

    llama_backend_free();
    return 0;
}
