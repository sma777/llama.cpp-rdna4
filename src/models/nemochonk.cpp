#include "models.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"

#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

int64_t nemochonk_indexer_tile_q() {
    static const int64_t tile = []() -> int64_t {
        const char * env = std::getenv("LLAMA_NEMOCHONK_INDEXER_TILE_Q");
        if (env == nullptr || env[0] == '\0') {
            return 64;
        }
        return std::max<int64_t>(0, std::atoi(env));
    }();
    return tile;
}

bool nemochonk_sparse_fa_rows_enabled() {
    static const bool enabled = []() {
        const char * env = std::getenv("LLAMA_NEMOCHONK_SPARSE_FA_ROWS");
        return env == nullptr || std::atoi(env) != 0;
    }();
    return enabled;
}

bool nemochonk_implicit_mask_enabled() {
    static const bool enabled = []() {
        const char * env = std::getenv("LLAMA_NEMOCHONK_IMPLICIT_MASK");
        return env == nullptr || std::atoi(env) != 0;
    }();
    return enabled;
}

int64_t nemochonk_sparse_fa_group() {
    static const int64_t grp = []() -> int64_t {
        const char * env = std::getenv("LLAMA_NEMOCHONK_SPARSE_FA_GROUP");
        if (env == nullptr || env[0] == '\0') {
            return 4;
        }
        const int v = std::atoi(env);
        return (v == 1 || v == 2 || v == 4 || v == 8 || v == 16) ? v : 4;
    }();
    return grp;
}

bool nemochonk_indexer_has_single_seq_ids(const llama_ubatch & ubatch) {
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        if (ubatch.n_seq_id[i] != 1) {
            return false;
        }
    }
    return true;
}

class llm_graph_input_nemochonk_idx_meta : public llm_graph_input_i {
public:
    llm_graph_input_nemochonk_idx_meta(const llama_kv_cache_context * mctx_idx, bool causal, uint32_t n_kv) :
        mctx_idx(mctx_idx), causal(causal), n_kv(n_kv) {}

    void set_input(const llama_ubatch * ubatch) override {
        mctx_idx->sync_cell_meta();

        const int64_t n_tokens = ubatch->n_tokens;
        std::vector<int32_t> qm(n_tokens * 2);
        for (int64_t i = 0; i < n_tokens; ++i) {
            qm[2*i + 0] = causal ? (int32_t) ubatch->pos[i] : INT32_MAX;
            qm[2*i + 1] = (int32_t) ubatch->seq_id[i][0];
        }
        ggml_backend_tensor_set(query_meta, qm.data(), 0, qm.size() * sizeof(int32_t));
    }

    bool can_reuse(const llm_graph_params & params) override {
        const auto * hyb = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx);
        mctx_idx = hyb->get_idx();
        return query_meta->ne[1] == params.ubatch.n_tokens &&
               n_kv == mctx_idx->get_n_kv() &&
               causal == params.cparams.causal_attn &&
               mctx_idx->has_cell_meta() &&
               !params.ubatch.is_pos_2d() &&
               nemochonk_indexer_has_single_seq_ids(params.ubatch);
    }

    ggml_tensor * query_meta = nullptr; // I32 [2, n_tokens]

private:
    const llama_kv_cache_context * mctx_idx;
    const bool     causal;
    const uint32_t n_kv;
};

bool nemochonk_indexer_compact_idx_enabled() {
    static const bool enabled = []() {
        const char * env = std::getenv("LLAMA_NEMOCHONK_INDEXER_COMPACT_IDX");
        return env == nullptr || std::atoi(env) != 0;
    }();
    return enabled;
}

bool nemochonk_top_k_fused_live_enabled() {
    static const bool enabled = []() {
        const char * env = std::getenv("LLAMA_NEMOCHONK_TOP_K_FUSED_LIVE");
        return env == nullptr || std::atoi(env) != 0;
    }();
    return enabled;
}

ggml_tensor * nemochonk_top_k_live(ggml_context * ctx, ggml_tensor * score, int32_t k) {
    ggml_tensor * args[] = { score };
    return ggml_custom_4d(ctx, GGML_TYPE_I32, k, score->ne[1], score->ne[2], score->ne[3],
            args, 1, nullptr, GGML_N_TASKS_MAX, const_cast<char *>("ggml_internal_top_k_live"));
}

ggml_tensor * nemochonk_top_k_rows_to_mask(ggml_context * ctx, ggml_tensor * sel_rows) {
    ggml_tensor * args[] = { sel_rows };
    return ggml_custom_4d(ctx, GGML_TYPE_F16, sel_rows->ne[0], sel_rows->ne[1], sel_rows->ne[2], sel_rows->ne[3],
            args, 1, nullptr, GGML_N_TASKS_MAX, const_cast<char *>("ggml_internal_top_k_rows_to_mask"));
}

ggml_tensor * nemochonk_top_k_filter_live(ggml_context * ctx, ggml_tensor * top_k, ggml_tensor * score) {
    ggml_tensor * args[] = { top_k, score };
    return ggml_custom_4d(ctx, GGML_TYPE_I32, top_k->ne[0], top_k->ne[1], top_k->ne[2], top_k->ne[3],
            args, 2, nullptr, GGML_N_TASKS_MAX, const_cast<char *>("ggml_internal_top_k_filter_live"));
}

ggml_tensor * concat_dim1_8way(ggml_context * ctx, std::vector<ggml_tensor *> cur) {
    GGML_ASSERT(!cur.empty());
    while (cur.size() > 1) {
        std::vector<ggml_tensor *> next;
        next.reserve((cur.size() + 7) / 8);
        for (size_t i = 0; i < cur.size(); i += 8) {
            const size_t n = std::min<size_t>(8, cur.size() - i);
            if (n == 1) {
                next.push_back(cur[i]);
            } else {
                int64_t ne1_sum = 0;
                for (size_t k = 0; k < n; ++k) {
                    ne1_sum += cur[i + k]->ne[1];
                }
                next.push_back(ggml_custom_4d(ctx, GGML_TYPE_I32, cur[i]->ne[0], ne1_sum, 1, 1,
                        cur.data() + i, (int) n, nullptr, GGML_N_TASKS_MAX,
                        const_cast<char *>("ggml_internal_concat_dim1_n")));
            }
        }
        cur = std::move(next);
    }
    return cur[0];
}

ggml_tensor * nemochonk_top_k_rows(
        ggml_context * ctx,
        ggml_tensor *  top_k,
        ggml_tensor *  score,
        int64_t        n_kv,
        int64_t        n_res,
        int64_t        n_group,
        ggml_type      type) {
    GGML_ASSERT(type == GGML_TYPE_I32 || type == GGML_TYPE_F16 || type == GGML_TYPE_F32);
    GGML_ASSERT(top_k->type == GGML_TYPE_I32);
    GGML_ASSERT(score == nullptr || (score->type == GGML_TYPE_F32 && score->ne[1] == top_k->ne[1] && score->ne[2] == top_k->ne[2] && score->ne[3] == top_k->ne[3]));
    GGML_ASSERT(n_kv > 0 && n_kv <= INT32_MAX);
    GGML_ASSERT(n_group >= 1 && n_group <= 32);

    const int64_t n_grp1 = (top_k->ne[1] + n_group - 1) / n_group;
    const int64_t ne1    = type == GGML_TYPE_I32 ? n_grp1 : n_grp1 * n_group;

    ggml_tensor * args[] = { top_k, score };
    const int n_args = score != nullptr ? 2 : 1;
    ggml_tensor * res = ggml_custom_4d(ctx, type, n_res, ne1, top_k->ne[2], top_k->ne[3], args, n_args,
            nullptr, GGML_N_TASKS_MAX, const_cast<char *>("ggml_internal_top_k_rows"));
    const int32_t params[2] = { (int32_t) n_kv, (int32_t) n_group };
    std::memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], params, sizeof(params));
    return res;
}

ggml_tensor * concat_dim1_balanced(ggml_context * ctx, std::vector<ggml_tensor *> cur) {
    GGML_ASSERT(!cur.empty());
    while (cur.size() > 1) {
        std::vector<ggml_tensor *> next;
        next.reserve((cur.size() + 1) / 2);
        for (size_t i = 0; i < cur.size(); i += 2) {
            if (i + 1 < cur.size()) {
                next.push_back(ggml_concat(ctx, cur[i], cur[i + 1], 1));
            } else {
                next.push_back(cur[i]);
            }
        }
        cur = std::move(next);
    }
    return cur[0];
}

} // namespace

void llama_model_nemochonk::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,  hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_EPS,      hparams.f_norm_eps);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    ml.get_key(LLM_KV_SSM_CONV_KERNEL,              hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,               hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,               hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK,           hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,              hparams.ssm_n_group);
    ml.get_key(LLM_KV_SSM_DECAY_MIN,                hparams.ssm_decay_min, false);
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,       hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_MOE_LATENT_SIZE,              hparams.moe_latent_size);
    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,          hparams.n_expert_shared);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,         hparams.expert_weights_scale);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,          hparams.expert_weights_norm);
    ml.get_key(LLM_KV_EXPERT_GATING_FUNC,           hparams.expert_gating_func);
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);

    hparams.ssm_householder_count = 3;
    hparams.relu_clamp            = 16.0f;

    std::string bias;
    ml.get_key(LLM_KV_ROUTER_BIAS_SPACE, bias);
    if (bias != "score" && bias != "logit") {
        throw std::runtime_error("unsupported NemoChonk router bias space");
    }
    hparams.router_bias_on_logits = bias == "logit";
    if (hparams.ssm_d_state != 128 || hparams.ssm_dt_rank != hparams.ssm_n_group ||
        hparams.ssm_n_group == 0 || hparams.ssm_n_group > 256 ||
        hparams.ssm_d_inner != 64*hparams.ssm_n_group ||
        hparams.ssm_d_conv != 4 || hparams.dsv4_hc_mult != 3 ||
        hparams.expert_gating_func != LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID ||
        hparams.n_expert_shared != 1 || hparams.indexer_top_k == 0) {
        throw std::runtime_error("unsupported NemoChonk configuration");
    }
    if (hparams.n_embd == 0 || hparams.n_embd > INT32_MAX) {
        throw std::runtime_error("invalid NemoChonk embedding length");
    }
    const uint64_t max_elements = INT64_MAX / sizeof(float);
    const uint64_t max_width    = std::min<uint64_t>(INT32_MAX, max_elements / hparams.n_embd);
    if (hparams.indexer_head_size == 0 || hparams.indexer_n_head == 0 ||
            hparams.indexer_n_head > max_width / hparams.indexer_head_size) {
        throw std::runtime_error("invalid NemoChonk indexer dimensions");
    }
    if (hparams.n_head() == 0 || hparams.n_embd_head_k() == 0 ||
            hparams.n_embd_head_k() != hparams.n_embd_head_v() ||
            hparams.n_head() > max_width / hparams.n_embd_head_k()) {
        throw std::runtime_error("invalid NemoChonk attention dimensions");
    }
    if (hparams.n_layer_nextn > 1 || hparams.n_layer() == 0) {
        throw std::runtime_error("invalid NemoChonk layer count");
    }
    for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
        hparams.is_recr_impl[i] = hparams.n_head_kv(i) == 0;
        if (i >= hparams.n_layer() && (hparams.is_recr(i) || !hparams.n_ff_exp(i) || hparams.n_ff(i))) {
            throw std::runtime_error("expected a NemoChonk MTP attention and MoE layer");
        }
        if (!hparams.is_recr(i) && (hparams.n_head_kv(i) != 1 || hparams.n_head(i) != hparams.n_head())) {
            throw std::runtime_error(format("invalid NemoChonk attention head counts in layer %u", i));
        }
        if (hparams.n_ff(i) > max_width) {
            throw std::runtime_error(format("invalid NemoChonk FFN size in layer %u", i));
        }
        if (hparams.n_ff_exp(i) == 0) {
            continue;
        }
        if (hparams.n_expert_used(i) == 0 || hparams.n_expert_used(i) > hparams.n_expert) {
            throw std::runtime_error(format("invalid NemoChonk active expert count in layer %u", i));
        }
        if (hparams.moe_latent_size == 0 || hparams.moe_latent_size > max_width ||
                hparams.n_ff_exp(i) > max_width ||
                hparams.n_ff_exp(i) > max_elements / hparams.moe_latent_size / hparams.n_expert) {
            throw std::runtime_error(format("invalid NemoChonk expert dimensions in layer %u", i));
        }
    }
}

void llama_model_nemochonk::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t n_stream = hparams.dsv4_hc_mult;

    tok_embd     = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,   "weight"), {n_embd, n_vocab}, 0);
    output       = create_tensor(tn(LLM_TENSOR_OUTPUT,       "weight"), {n_embd, n_vocab}, 0);
    const auto nf = nextn_flags(ml);
    if (nf.trunk && !ml.load_mtp) {
        throw std::runtime_error("load the NemoChonk MTP head as a draft model");
    }
    if (!nf.trunk) {
        output_norm  = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,  "weight"), {n_embd}, 0);
        hc_head_read = create_tensor(tn(LLM_TENSOR_HC_HEAD_READ, "weight"), {n_stream}, 0);
    }

    for (int i = nf.trunk ? n_layer : 0; i < n_layer_all; ++i) {
        auto & l = layers[i];
        const bool draft = i >= n_layer;
        const int flags = draft ? nf.mtp : 0;

        l.attn_norm     = create_tensor(tn(LLM_TENSOR_ATTN_NORM,     "weight", i), {n_embd}, flags);
        if (draft) {
            l.nextn.eh_proj          = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,          "weight", i), {2*n_embd, n_embd}, flags);
            l.nextn.enorm            = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,            "weight", i), {n_embd}, flags);
            l.nextn.hnorm            = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,            "weight", i), {n_embd}, flags);
            l.nextn.shared_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_NORM, "weight", i), {n_embd}, flags);
        } else {
            l.hc_attn_read  = create_tensor(tn(LLM_TENSOR_HC_ATTN_READ,  "weight", i), {n_stream}, 0);
            l.hc_attn_write = create_tensor(tn(LLM_TENSOR_HC_ATTN_WRITE, "weight", i), {n_stream}, 0);
            l.hc_attn_mix   = create_tensor(tn(LLM_TENSOR_HC_ATTN_MIX,   "weight", i), {n_stream, n_stream}, 0);
        }

        if (hparams.is_recr(i)) {
            const int64_t h = hparams.ssm_n_group;
            const int64_t d = hparams.ssm_d_state*h;
            const int64_t v = hparams.ssm_d_inner;
            const int64_t r = hparams.ssm_householder_count;
            const int64_t k = hparams.ssm_d_conv;

            l.wq         = create_tensor(tn(LLM_TENSOR_ATTN_Q,       "weight", i), {n_embd, d}, 0);
            l.wk         = create_tensor(tn(LLM_TENSOR_ATTN_K,       "weight", i), {n_embd, d*r}, 0);
            l.wv         = create_tensor(tn(LLM_TENSOR_ATTN_V,       "weight", i), {n_embd, v*r}, 0);
            l.wo         = create_tensor(tn(LLM_TENSOR_ATTN_OUT,     "weight", i), {v, n_embd}, 0);
            l.wg         = create_tensor(tn(LLM_TENSOR_ATTN_GATE,    "weight", i), {n_embd, v}, 0);
            l.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D,   "weight", i), {k, d + r*(d + v)}, 0);
            l.ssm_alpha  = create_tensor(tn(LLM_TENSOR_SSM_ALPHA,    "weight", i), {n_embd, h}, 0);
            l.ssm_beta   = create_tensor(tn(LLM_TENSOR_SSM_BETA,     "weight", i), {n_embd, h*r}, 0);
            l.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN, "weight", i), {h}, 0);
            l.ssm_dt_b   = create_tensor(tn(LLM_TENSOR_SSM_DT,       "bias",   i), {h}, 0);
            l.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,     "weight", i), {v}, 0);
        } else {
            const int64_t h = hparams.indexer_n_head;
            const int64_t d = hparams.indexer_head_size;

            l.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q,   "weight", i), {n_embd, n_embd_head_k*n_head}, flags);
            l.wk = create_tensor(tn(LLM_TENSOR_ATTN_K,   "weight", i), {n_embd, hparams.n_embd_k_gqa(i)}, flags);
            l.wv = create_tensor(tn(LLM_TENSOR_ATTN_V,   "weight", i), {n_embd, hparams.n_embd_v_gqa(i)}, flags);
            l.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head_v*n_head, n_embd}, flags);

            l.indexer_q_norm   = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM,   "weight", i), {n_embd}, flags);
            l.indexer_q_norm_b = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM,   "bias",   i), {n_embd}, flags);
            l.indexer_k_norm   = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "weight", i), {d}, flags);
            l.indexer_k_norm_b = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "bias",   i), {d}, flags);
            l.indexer_attn_q_b = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_Q_B, "weight", i), {n_embd, d*h}, flags);
            l.indexer_attn_k   = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_K,   "weight", i), {n_embd, d}, flags);
            l.indexer_proj     = create_tensor(tn(LLM_TENSOR_INDEXER_PROJ,     "weight", i), {n_embd, h}, flags);
        }

        if (!hparams.n_ff(i) && !hparams.n_ff_exp(i)) {
            continue;
        }

        l.ffn_norm     = create_tensor(tn(LLM_TENSOR_FFN_NORM,     "weight", i), {n_embd}, flags);
        if (!draft) {
            l.hc_ffn_read  = create_tensor(tn(LLM_TENSOR_HC_FFN_READ,  "weight", i), {n_stream}, 0);
            l.hc_ffn_write = create_tensor(tn(LLM_TENSOR_HC_FFN_WRITE, "weight", i), {n_stream}, 0);
            l.hc_ffn_mix   = create_tensor(tn(LLM_TENSOR_HC_FFN_MIX,   "weight", i), {n_stream, n_stream}, 0);
        }

        if (!hparams.n_ff_exp(i)) {
            l.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, hparams.n_ff(i)}, 0);
            l.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {hparams.n_ff(i), n_embd}, 0);
        } else {
            const int64_t d = hparams.moe_latent_size;
            const int64_t f = hparams.n_ff_exp(i);

            if (!draft) {
                l.hc_moe_read = create_tensor(tn(LLM_TENSOR_HC_MOE_READ, "weight", i), {n_stream}, 0);
            }
            l.ffn_pre_exp_norm = create_tensor(tn(LLM_TENSOR_FFN_PRE_EXP_NORM, "weight", i), {n_embd}, draft ? flags | TENSOR_NOT_REQUIRED : 0);
            l.ffn_gate_inp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,     "weight", i), {n_embd, n_expert}, flags);
            l.ffn_exp_probs_b  = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B,  "bias",   i), {n_expert}, flags);
            l.ffn_latent_down  = create_tensor(tn(LLM_TENSOR_FFN_LATENT_DOWN,  "weight", i), {n_embd, d}, flags);
            l.ffn_latent_up    = create_tensor(tn(LLM_TENSOR_FFN_LATENT_UP,    "weight", i), {d, n_embd}, flags);
            l.ffn_routed_norm  = create_tensor(tn(LLM_TENSOR_FFN_ROUTED_NORM,  "weight", i), {d}, flags);
            l.ffn_up_exps      = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,      "weight", i), {d, f, n_expert}, flags);
            l.ffn_down_exps    = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS,    "weight", i), {f, d, n_expert}, flags);
            l.ffn_up_shexp     = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,     "weight", i), {n_embd, f}, flags);
            l.ffn_down_shexp   = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,   "weight", i), {f, n_embd}, flags);
        }
    }
}

llama_model::memory_layers llama_model_nemochonk::get_memory_layers(const llama_memory_params & params, const llama_cparams &) const {
    memory_layers res = get_memory_layers_trunk();

    if (hparams.indexer_head_size > 0) {
        // QSA runs on the dense-attention layers only
        res.idx = [this](uint32_t il) { return il < hparams.n_layer() && !hparams.is_recr(il); };
    }

    // the MTP draft context holds the MTP block alone: its attention and indexer, no recurrent layer
    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
        res.attn = [this](uint32_t il) { return il >= hparams.n_layer(); };
        res.recr = [](uint32_t)        { return false; };
        if (res.idx) {
            res.idx = [this](uint32_t il) { return il >= hparams.n_layer(); };
        }
    }

    // a null idx filter means the GGUF has no indexer tensors
    res.use_idx = true;

    return res;
}

std::unique_ptr<llm_graph_context> llama_model_nemochonk::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

llama_model_nemochonk::graph::graph(const llm_graph_params & params) :
    llm_build_delta_net_base(params) {
    const bool draft = params.gtype == LLM_GRAPH_TYPE_DECODER_MTP;
    if (draft ? !hparams.n_layer_nextn || !model.layers[n_layer].nextn.eh_proj : !model.output_norm) {
        throw std::runtime_error("missing NemoChonk weights for the requested context");
    }
    auto * inp = build_inp_mem_hybrid();
    auto * ids = build_inp_out_ids();
    auto * x = draft ? build_mtp(inp) : build_trunk(inp);
    if (crop_before_nextn(ids)) {
        x = ggml_get_rows(ctx0, x, ids);
    }
    res->t_h_nextn = x;
    if (crop_after_nextn(ids)) {
        x = ggml_get_rows(ctx0, x, ids);
    }
    cb(x, "result_norm", -1);
    res->t_embd = x;
    res->t_logits = build_lora_mm(model.output, x);
    cb(res->t_logits, "result_output", -1);
}

ggml_tensor * llama_model_nemochonk::graph::build_trunk(llm_graph_input_mem_hybrid * inp) {
    auto * x = build_inp_embd(model.tok_embd);

    const int64_t n_stream = hparams.dsv4_hc_mult;
    auto * streams = ggml_repeat_4d(ctx0, ggml_reshape_2d(ctx0, x, 1, n_embd*n_tokens), n_stream, n_embd*n_tokens, 1, 1);
    auto read = [&](ggml_tensor * weights, ggml_tensor * norm, int il) {
        auto * sum = build_lora_mm(weights, streams);
        return build_norm(ggml_reshape_2d(ctx0, sum, n_embd, n_tokens), norm, nullptr, LLM_NORM_RMS, il);
    };
    auto write = [&](ggml_tensor * mix, ggml_tensor * weights, ggml_tensor * update) {
        ggml_build_forward_expand(gf, update);
        auto * w = ggml_reshape_2d(ctx0, weights, 1, n_stream);
        auto * u = ggml_reshape_2d(ctx0, update, 1, n_embd*n_tokens);
        streams = ggml_add(ctx0, build_lora_mm(mix, streams), build_lora_mm(w, u));
    };

    static const bool hoist_moe = []() {
        const char * env = getenv("LLAMA_NEMOCHONK_HOIST_MOE");
        return env == nullptr || atoi(env) != 0;
    }();

    for (int il = 0; il < n_layer; ++il) {
        const auto & l = model.layers[il];
        auto * cur      = read(l.hc_attn_read, l.attn_norm, il);
        auto * shortcut = l.hc_moe_read ? read(l.hc_moe_read, l.ffn_pre_exp_norm, il) : nullptr;

        // NemoChonk's routed MoE branch reads `shortcut` (computed before attention/GDN),
        // so hoist routing + latent_down + MoE cache lookup ahead of build_gdp/build_mqa.
        // This lets async SDMA expert uploads and CPU-share expert execution overlap with
        // GDN / Sparse Attention + Lightning Indexer + Top-K + the BF16 shared expert.
        ggml_tensor * moe_latent = nullptr;
        moe_routing   moe_route  = {};
        if (hoist_moe && shortcut && l.ffn_norm && moe_cache != nullptr) {
            auto * logits = build_lora_mm(l.ffn_gate_inp, shortcut);
            moe_latent = build_lora_mm(l.ffn_latent_down, shortcut);
            moe_route  = build_moe_ffn_route(moe_latent,
                    l.ffn_gate_inp, nullptr,
                    l.ffn_up_exps,  nullptr,
                    nullptr,        nullptr,
                    l.ffn_down_exps,
                    l.ffn_exp_probs_b,
                    hparams.n_expert, hparams.n_expert_used(il),
                    hparams.expert_weights_norm,
                    hparams.expert_weights_scale,
                    (llama_expert_gating_func_type) hparams.expert_gating_func,
                    il, logits, nullptr, nullptr, nullptr);
        }

        cb(cur, "attn_norm", il);
        ggml_build_forward_expand(gf, cur);
        if (hparams.is_recr(il)) {
            cur = build_gdp(inp->get_recr(), cur, il);
        } else {
            cur = build_mqa(inp, cur, il);
        }
        write(l.hc_attn_mix, l.hc_attn_write, cur);
        if (l.ffn_norm) {
            cur = read(l.hc_ffn_read, l.ffn_norm, il);
            if (shortcut) {
                if (moe_route.valid) {
                    cur = build_moe_routed(cur, moe_latent, moe_route, il);
                } else {
                    cur = build_moe(cur, shortcut, il);
                }
            } else {
                cur = build_ffn(cur,
                        l.ffn_up,   nullptr,
                        nullptr,    nullptr,
                        l.ffn_down, nullptr,
                        nullptr,
                        LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
            }
            write(l.hc_ffn_mix, l.hc_ffn_write, cur);
        }
        cb(streams, "l_out", il);
    }
    return read(model.hc_head_read, model.output_norm, -1);
}

ggml_tensor * llama_model_nemochonk::graph::build_mtp(llm_graph_input_mem_hybrid * inp) {
    const int il = hparams.n_layer();
    const auto & l = model.layers[il];
    ggml_build_forward_expand(gf, inp->get_recr()->s_copy);

    ASSERT_EMBD_OR_TOKEN(ubatch);
    auto input = std::make_unique<llm_graph_input_embd_h>(n_embd, n_embd);
    input->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    input->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_set_input(input->tokens);
    ggml_set_input(input->embd);
    input->h = build_inp_embd_state(input.get(), n_embd);
    auto * e = ubatch.token ? ggml_get_rows(ctx0, model.tok_embd, input->tokens) : input->embd;
    auto * h = input->h;
    res->add_input(std::move(input));

    e = build_norm(e, l.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    h = build_norm(h, l.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    auto * x = build_lora_mm(l.nextn.eh_proj, ggml_concat(ctx0, e, h, 0));
    auto * cur = build_norm(x, l.attn_norm, nullptr, LLM_NORM_RMS, il);
    auto * residual = ggml_add(ctx0, x, build_mqa(inp, cur, il));
    cur = build_norm(residual, l.ffn_norm, nullptr, LLM_NORM_RMS, il);
    auto * routed = l.ffn_pre_exp_norm ? build_norm(x, l.ffn_pre_exp_norm, nullptr, LLM_NORM_RMS, il) : cur;
    cur = ggml_add(ctx0, residual, build_moe(cur, routed, il));
    return build_norm(cur, l.nextn.shared_head_norm, nullptr, LLM_NORM_RMS, il);
}

ggml_tensor * llama_model_nemochonk::graph::build_mqa(llm_graph_input_mem_hybrid * inp, ggml_tensor * x, int il) {
    const auto & l = model.layers[il];
    auto * q = ggml_reshape_3d(ctx0, build_lora_mm(l.wq, x), n_embd_head_k, n_head, n_tokens);
    auto * k = ggml_reshape_3d(ctx0, build_lora_mm(l.wk, x), n_embd_head_k, hparams.n_head_kv(il), n_tokens);
    auto * v = ggml_reshape_3d(ctx0, build_lora_mm(l.wv, x), n_embd_head_v, hparams.n_head_kv(il), n_tokens);
    ggml_tensor * sel_rows = nullptr;
    auto * mask = build_indexer_mask(inp, x, il, &sel_rows);
    if (sel_rows == nullptr) {
        return build_attn(inp->get_attn(), l.wo, nullptr, q, k, v, nullptr, nullptr, nullptr, 1.0f/sqrtf(n_embd_head_k), il, nullptr, mask, mask ? hparams.indexer_top_k : 0);
    }

    // Sparse row-list FlashAttention over top-k selected KV cells (avoids 2 GiB dense F16 top-k mask)
    auto * attn = inp->get_attn();
    const auto * mctx_cur = attn->mctx;

    if (attn->self_k_rot[il]) {
        q = llama_mul_mat_hadamard(ctx0, q, attn->self_k_rot[il]);
        k = llama_mul_mat_hadamard(ctx0, k, attn->self_k_rot[il]);
    }
    if (attn->self_v_rot[il]) {
        v = llama_mul_mat_hadamard(ctx0, v, attn->self_v_rot[il]);
    }

    ggml_build_forward_expand(gf, q);
    ggml_build_forward_expand(gf, v);
    ggml_build_forward_expand(gf, k);

    ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k, attn->get_k_idxs(), il));
    ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v, attn->get_v_idxs(), il));

    ggml_tensor * k_cache = mctx_cur->get_k(ctx0, il);
    ggml_tensor * v_cache = mctx_cur->get_v(ctx0, il);

    const int64_t n_group = mask->ne[1] / sel_rows->ne[1];
    GGML_ASSERT(k_cache->ne[3] == 1 && mask->ne[1] == n_group * sel_rows->ne[1]);
    mask = ggml_reshape_4d(ctx0, mask, mask->ne[0], n_group, 1, sel_rows->ne[1]);
    cb(mask, "kq_mask_sparse", il);

    const int64_t n_pad = n_group * sel_rows->ne[1] - n_tokens;
    if (n_pad > 0) {
        q = ggml_pad(ctx0, q, 0, 0, n_pad, 0);
    }

    ggml_tensor * cur = build_attn_mha(q, k_cache, v_cache, mask, sel_rows, nullptr, nullptr, nullptr, nullptr,
            hparams.indexer_top_k, 1.0f/sqrtf(n_embd_head_k), il, mctx_cur->get_k_scale(il), mctx_cur->get_v_scale(il));
    if (n_pad > 0) {
        cur = ggml_view_2d(ctx0, cur, cur->ne[0], n_tokens, cur->nb[1], 0);
    }
    cb(cur, "kqv_out", il);

    if (attn->self_v_rot[il]) {
        cur = llama_mul_mat_hadamard(ctx0, cur, attn->self_v_rot[il]);
    }
    return build_lora_mm(l.wo, cur);
}

ggml_tensor * llama_model_nemochonk::graph::build_moe(ggml_tensor * x, ggml_tensor * routed, int il) {
    const auto & l = model.layers[il];
    auto * logits = build_lora_mm(l.ffn_gate_inp, routed);
    auto * latent = build_lora_mm(l.ffn_latent_down, routed);
    latent = build_moe_ffn(latent,
            l.ffn_gate_inp,
            l.ffn_up_exps,
            nullptr,
            l.ffn_down_exps,
            l.ffn_exp_probs_b,
            hparams.n_expert, hparams.n_expert_used(il),
            LLM_FFN_RELU_SQR, hparams.expert_weights_norm,
            hparams.expert_weights_scale,
            (llama_expert_gating_func_type) hparams.expert_gating_func,
            il, logits);
    latent = build_norm(latent, l.ffn_routed_norm, nullptr, LLM_NORM_RMS, il);
    auto * shared = build_ffn(x,
            l.ffn_up_shexp,   nullptr,
            nullptr,          nullptr,
            l.ffn_down_shexp, nullptr,
            nullptr,
            LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
    return ggml_add(ctx0, shared, build_lora_mm(l.ffn_latent_up, latent));
}

ggml_tensor * llama_model_nemochonk::graph::build_moe_routed(ggml_tensor * x, ggml_tensor * latent, const moe_routing & route, int il) {
    const auto & l = model.layers[il];
    // When MoE cache slots are active (decode/small ubatch), run the BF16 shared expert before the
    // routed experts so it also overlaps with async SDMA expert uploads and CPU-share execution.
    ggml_tensor * shared = nullptr;
    if (route.cache.slots != nullptr) {
        shared = build_ffn(x,
                l.ffn_up_shexp,   nullptr,
                nullptr,          nullptr,
                l.ffn_down_shexp, nullptr,
                nullptr,
                LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
        ggml_build_forward_expand(gf, shared);
    }
    latent = build_moe_ffn(latent,
            l.ffn_gate_inp,
            l.ffn_up_exps,
            nullptr,
            l.ffn_down_exps,
            l.ffn_exp_probs_b,
            hparams.n_expert, hparams.n_expert_used(il),
            LLM_FFN_RELU_SQR, hparams.expert_weights_norm,
            hparams.expert_weights_scale,
            (llama_expert_gating_func_type) hparams.expert_gating_func,
            il, nullptr, nullptr, nullptr, nullptr, 1e-5f, &route);
    latent = build_norm(latent, l.ffn_routed_norm, nullptr, LLM_NORM_RMS, il);
    if (shared == nullptr) {
        shared = build_ffn(x,
                l.ffn_up_shexp,   nullptr,
                nullptr,          nullptr,
                l.ffn_down_shexp, nullptr,
                nullptr,
                LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
    }
    return ggml_add(ctx0, shared, build_lora_mm(l.ffn_latent_up, latent));
}

ggml_tensor * llama_model_nemochonk::graph::build_indexer_mask(llm_graph_input_mem_hybrid * inp, ggml_tensor * x, int il, ggml_tensor ** sel_rows_out) {
    if (sel_rows_out != nullptr) {
        *sel_rows_out = nullptr;
    }

    const auto & l = model.layers[il];
    const auto * cache = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx)->get_idx();
    const auto * attn = inp->get_attn();
    const int64_t dim = hparams.indexer_head_size;
    const int64_t heads = hparams.indexer_n_head;

    auto * k = build_lora_mm(l.indexer_attn_k, x);
    k = build_norm(k, l.indexer_k_norm, l.indexer_k_norm_b, LLM_NORM, il);
    k = ggml_reshape_3d(ctx0, k, dim, 1, n_tokens);
    ggml_build_forward_expand(gf, cache->cpy_k(ctx0, k, attn->get_k_idxs(), il));

    if (cache->get_n_kv() <= hparams.indexer_top_k) {
        return nullptr;
    }

    auto * keys = cache->get_k(ctx0, il);
    const int64_t streams = keys->ne[3];
    const int64_t tokens = n_tokens / streams;
    auto * q = build_norm(x, l.indexer_q_norm, l.indexer_q_norm_b, LLM_NORM, il);
    q = ggml_reshape_4d(ctx0, build_lora_mm(l.indexer_attn_q_b, q), dim, heads, tokens, streams);
    auto * weights = ggml_scale(ctx0, build_lora_mm(l.indexer_proj, x), 1.0f/sqrtf(float(dim*heads)));
    weights = ggml_reshape_4d(ctx0, weights, heads, tokens, 1, streams);

    auto * mask = attn->self_attn_mask.raw;
    auto * mask_f16 = mask->type == GGML_TYPE_F16 ? mask : ggml_cast(ctx0, mask, GGML_TYPE_F16);

    const bool use_sparse_rows =
        sel_rows_out != nullptr &&
        nemochonk_sparse_fa_rows_enabled() &&
        cparams.flash_attn &&
        cparams.fused_top_k_mask &&
        streams == 1 &&
        attn->self_attn_mask.rows == nullptr &&
        mask_f16->ne[0] == keys->ne[2] &&
        !cparams.training &&
        !ubatch.is_mixed() &&
        !hparams.use_alibi &&
        hparams.f_max_alibi_bias == 0.0f &&
        !hparams.attn_soft_cap;

    const bool use_implicit_mask =
        use_sparse_rows &&
        nemochonk_implicit_mask_enabled() &&
        cache->has_cell_meta() &&
        !attn->self_attn_mask.block_uniform &&
        (cparams.causal_attn || hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_ALL) &&
        hparams.swa_type == LLAMA_SWA_TYPE_NONE &&
        !ubatch.is_pos_2d() &&
        nemochonk_indexer_has_single_seq_ids(ubatch);

    if (use_implicit_mask && idx_cell_meta == nullptr) {
        idx_cell_meta = cache->get_cell_meta(ctx0);
        auto inp_meta = std::make_unique<llm_graph_input_nemochonk_idx_meta>(cache, cparams.causal_attn, cache->get_n_kv());
        inp_meta->query_meta = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, 2, n_tokens);
        ggml_set_input(inp_meta->query_meta);
        ggml_set_name(inp_meta->query_meta, "nemochonk_idx_query_meta");
        idx_query_meta = inp_meta->query_meta;
        res->add_input(std::move(inp_meta));
    }

    const int64_t n_group = use_sparse_rows
        ? (tokens <= 8 * (int64_t) ubatch.n_seqs_unq && tokens <= 64 ? 1 : nemochonk_sparse_fa_group())
        : 1;
    const int64_t n_res = use_sparse_rows
        ? n_group * GGML_PAD((int64_t) hparams.indexer_top_k, 256)
        : 0;

    int64_t tile_q = nemochonk_indexer_tile_q();
    if (tile_q > 0 && use_sparse_rows && n_group > 1) {
        tile_q = GGML_PAD(tile_q, n_group);
    }
    const bool use_tiled = tile_q > 0 && streams == 1 && tokens > tile_q;

    if (use_sparse_rows) {
        if (!use_tiled) {
            auto * scores = use_implicit_mask
                ? ggml_lightning_indexer_meta(ctx0, q, keys, weights, idx_cell_meta, idx_query_meta)
                : ggml_lightning_indexer(ctx0, q, keys, weights, mask_f16);
            cb(scores, "indexer_score", il);
            auto * indices = ggml_top_k(ctx0, scores, hparams.indexer_top_k);
            cb(indices, "indexer_top_k", il);
            auto * sel_rows = nemochonk_top_k_rows(ctx0, indices, scores, keys->ne[2], n_res, n_group, GGML_TYPE_I32);
            auto * sel_mask = (n_group == 1)
                ? nemochonk_top_k_rows_to_mask(ctx0, sel_rows)
                : nemochonk_top_k_rows(ctx0, indices, scores, keys->ne[2], n_res, n_group, GGML_TYPE_F16);
            res->add_fused_node({LLM_FUSED_OP_TOP_K_MASK, sel_rows, il});
            if (n_group != 1) {
                res->add_fused_node({LLM_FUSED_OP_TOP_K_MASK, sel_mask, il});
            }
            cb(sel_rows, "indexer_sel_rows", il);
            cb(sel_mask, "indexer_sel", il);
            *sel_rows_out = sel_rows;
            return sel_mask;
        }

        // Tile lightning_indexer -> top_k over query tokens so the [n_kv, tile_q] score buffer
        // (256 MiB @ 1M x 64 vs 4,096 MiB @ 1M x 1024) is reused across every tile.
        if (nemochonk_indexer_compact_idx_enabled()) {
            // Compact path (P8-1 + P12 fused live gather): filter masked picks (-inf -> -1) inside
            // top_k radix gather directly, 8-way concat compact [n_top, tokens] I32 indices, then
            // run top_k_rows ONCE across all groups.
            std::vector<ggml_tensor *> live_tiles;
            live_tiles.reserve((tokens + tile_q - 1) / tile_q);
            const bool use_fused_live = nemochonk_top_k_fused_live_enabled();
            for (int64_t t0 = 0; t0 < tokens; t0 += tile_q) {
                const int64_t chunk = std::min<int64_t>(tile_q, tokens - t0);
                auto * q_t = ggml_view_4d(ctx0, q,        dim,            heads, chunk, 1, q->nb[1],        q->nb[2],        q->nb[3],        t0 * q->nb[2]);
                auto * w_t = ggml_view_4d(ctx0, weights,  heads,          chunk, 1,     1, weights->nb[1],  weights->nb[2],  weights->nb[3],  t0 * weights->nb[1]);
                ggml_tensor * s_t = nullptr;
                if (use_implicit_mask) {
                    auto * qm_t = ggml_view_2d(ctx0, idx_query_meta, 2, chunk, idx_query_meta->nb[1], t0 * idx_query_meta->nb[1]);
                    s_t = ggml_lightning_indexer_meta(ctx0, q_t, keys, w_t, idx_cell_meta, qm_t);
                } else {
                    auto * m_t = ggml_view_4d(ctx0, mask_f16, mask_f16->ne[0], chunk, 1, 1, mask_f16->nb[1], mask_f16->nb[2], mask_f16->nb[3], t0 * mask_f16->nb[1]);
                    s_t = ggml_lightning_indexer(ctx0, q_t, keys, w_t, m_t);
                }
                ggml_tensor * live_t = nullptr;
                if (use_fused_live) {
                    live_t = nemochonk_top_k_live(ctx0, s_t, hparams.indexer_top_k);
                } else {
                    auto * idx_t = ggml_top_k(ctx0, s_t, hparams.indexer_top_k);
                    live_t = nemochonk_top_k_filter_live(ctx0, idx_t, s_t);
                }
                ggml_build_forward_expand(gf, live_t);
                live_tiles.push_back(live_t);
            }

            auto * indices  = concat_dim1_8way(ctx0, std::move(live_tiles));
            auto * sel_rows = nemochonk_top_k_rows(ctx0, indices, nullptr, keys->ne[2], n_res, n_group, GGML_TYPE_I32);
            auto * sel_mask = (n_group == 1)
                ? nemochonk_top_k_rows_to_mask(ctx0, sel_rows)
                : nemochonk_top_k_rows(ctx0, indices, nullptr, keys->ne[2], n_res, n_group, GGML_TYPE_F16);
            res->add_fused_node({LLM_FUSED_OP_TOP_K_MASK, sel_rows, il});
            if (n_group != 1) {
                res->add_fused_node({LLM_FUSED_OP_TOP_K_MASK, sel_mask, il});
            }
            cb(sel_rows, "indexer_sel_rows", il);
            cb(sel_mask, "indexer_sel", il);
            *sel_rows_out = sel_rows;
            return sel_mask;
        }

        std::vector<ggml_tensor *> row_tiles;
        std::vector<ggml_tensor *> mask_tiles;
        row_tiles.reserve((tokens + tile_q - 1) / tile_q);
        mask_tiles.reserve((tokens + tile_q - 1) / tile_q);

        for (int64_t t0 = 0; t0 < tokens; t0 += tile_q) {
            const int64_t chunk = std::min<int64_t>(tile_q, tokens - t0);
            auto * q_t = ggml_view_4d(ctx0, q,        dim,            heads, chunk, 1, q->nb[1],        q->nb[2],        q->nb[3],        t0 * q->nb[2]);
            auto * w_t = ggml_view_4d(ctx0, weights,  heads,          chunk, 1,     1, weights->nb[1],  weights->nb[2],  weights->nb[3],  t0 * weights->nb[1]);
            ggml_tensor * s_t = nullptr;
            if (use_implicit_mask) {
                auto * qm_t = ggml_view_2d(ctx0, idx_query_meta, 2, chunk, idx_query_meta->nb[1], t0 * idx_query_meta->nb[1]);
                s_t = ggml_lightning_indexer_meta(ctx0, q_t, keys, w_t, idx_cell_meta, qm_t);
            } else {
                auto * m_t = ggml_view_4d(ctx0, mask_f16, mask_f16->ne[0], chunk, 1, 1, mask_f16->nb[1], mask_f16->nb[2], mask_f16->nb[3], t0 * mask_f16->nb[1]);
                s_t = ggml_lightning_indexer(ctx0, q_t, keys, w_t, m_t);
            }
            auto * idx_t = ggml_top_k(ctx0, s_t, hparams.indexer_top_k);
            auto * r_t = nemochonk_top_k_rows(ctx0, idx_t, s_t, keys->ne[2], n_res, n_group, GGML_TYPE_I32);
            auto * k_t = nemochonk_top_k_rows(ctx0, idx_t, s_t, keys->ne[2], n_res, n_group, GGML_TYPE_F16);
            if (t0 == 0) {
                res->add_fused_node({LLM_FUSED_OP_TOP_K_MASK, r_t, il});
                res->add_fused_node({LLM_FUSED_OP_TOP_K_MASK, k_t, il});
            }
            ggml_build_forward_expand(gf, r_t);
            ggml_build_forward_expand(gf, k_t);
            row_tiles.push_back(r_t);
            mask_tiles.push_back(k_t);
        }

        auto * sel_rows = concat_dim1_balanced(ctx0, std::move(row_tiles));
        auto * sel_mask = concat_dim1_balanced(ctx0, std::move(mask_tiles));
        cb(sel_rows, "indexer_sel_rows", il);
        cb(sel_mask, "indexer_sel", il);
        *sel_rows_out = sel_rows;
        return sel_mask;
    }

    if (use_tiled) {
        std::vector<ggml_tensor *> idx_tiles;
        idx_tiles.reserve((tokens + tile_q - 1) / tile_q);
        for (int64_t t0 = 0; t0 < tokens; t0 += tile_q) {
            const int64_t chunk = std::min<int64_t>(tile_q, tokens - t0);
            auto * q_t = ggml_view_4d(ctx0, q,        dim,            heads, chunk, 1, q->nb[1],        q->nb[2],        q->nb[3],        t0 * q->nb[2]);
            auto * w_t = ggml_view_4d(ctx0, weights,  heads,          chunk, 1,     1, weights->nb[1],  weights->nb[2],  weights->nb[3],  t0 * weights->nb[1]);
            auto * m_t = ggml_view_4d(ctx0, mask_f16, mask_f16->ne[0], chunk, 1,    1, mask_f16->nb[1], mask_f16->nb[2], mask_f16->nb[3], t0 * mask_f16->nb[1]);
            auto * s_t = ggml_lightning_indexer(ctx0, q_t, keys, w_t, m_t);
            auto * idx_t = ggml_top_k(ctx0, s_t, hparams.indexer_top_k);
            ggml_build_forward_expand(gf, idx_t);
            idx_tiles.push_back(idx_t);
        }
        auto * indices = concat_dim1_balanced(ctx0, std::move(idx_tiles));
        cb(indices, "indexer_top_k", il);
        return indices;
    }

    auto * scores = ggml_lightning_indexer(ctx0, q, keys, weights, mask_f16);
    cb(scores, "indexer_score", il);
    auto * indices = ggml_top_k(ctx0, scores, hparams.indexer_top_k);
    cb(indices, "indexer_top_k", il);
    return indices;
}

ggml_tensor * llama_model_nemochonk::graph::build_gdp(llm_graph_input_rs * inp, ggml_tensor * x, int il) {
    const auto & l = model.layers[il];
    const int64_t h = hparams.ssm_n_group;
    const int64_t d = hparams.ssm_d_state;
    const int64_t v = hparams.ssm_d_inner/h;
    const int64_t r = hparams.ssm_householder_count;
    const int64_t t = ubatch.n_seq_tokens;
    const int64_t s = ubatch.n_seqs;
    const int64_t channels = h*(d + r*(d + v));
    GGML_ASSERT(ubatch.equal_seqs() && t*s == n_tokens);

    auto * qkv = ggml_concat(ctx0, build_lora_mm(l.wq, x), build_lora_mm(l.wk, x), 0);
    qkv = ggml_concat(ctx0, qkv, build_lora_mm(l.wv, x), 0);
    qkv = ggml_reshape_3d(ctx0, qkv, channels, t, s);
    auto * conv  = build_conv_state(inp, inp->mctx->get_r_l(il), qkv, hparams.ssm_d_conv, channels, il);
    auto * mixed = ggml_silu(ctx0, ggml_ssm_conv(ctx0, conv, l.ssm_conv1d));

    auto part = [&](int64_t offset, int64_t width, int64_t steps) {
        return ggml_view_4d(ctx0, mixed, width, h, steps, n_tokens,
                width*mixed->nb[0], width*h*mixed->nb[0], mixed->nb[1], offset*mixed->nb[0]);
    };
    auto * q     = build_gdn_l2_norm(ctx0, part(0,   d, 1), 1e-6f);
    auto * k     = build_gdn_l2_norm(ctx0, part(h*d, d, r), 1e-6f);
    auto * value = part(h*d*(1 + r), v, r);
    auto * beta = ggml_sigmoid(ctx0, build_lora_mm(l.ssm_beta, x));
    auto * g = ggml_softplus(ctx0, ggml_add(ctx0, build_lora_mm(l.ssm_alpha, x), l.ssm_dt_b));
    g = ggml_mul(ctx0, g, l.ssm_a);
    if (hparams.ssm_decay_min < 0.0f) {
        g = ggml_clamp(ctx0, g, hparams.ssm_decay_min, 0.0f);
    }

    // decay on the first update, read on the last one
    // Phase 8-6: skip q and value padding (604 MiB/layer in prefill) when Householder r=3 and v < d.
    static const bool gdn_nopad = []() {
        const char * env = std::getenv("LLAMA_NEMOCHONK_GDN_NOPAD");
        return !env || std::atoi(env) != 0;
    }();
    g = ggml_pad(ctx0, ggml_reshape_3d(ctx0, g, h, 1, n_tokens), 0, r - 1, 0, 0);

    auto * states = inp->mctx->get_s_l(il);
    auto * state = ggml_reshape_4d(ctx0, build_rs(inp, states, hparams.n_embd_s(), s), d, d, h, s);
    ggml_tensor * q_in = nullptr;
    ggml_tensor * v_in = nullptr;
    if (gdn_nopad && r == 3 && v < d && (v % 32 == 0)) {
        q_in = ggml_reshape_4d(ctx0, q, d, h, t, s);
        if (s == 1) {
            // Zero-copy view [v, h, 3, t] directly inside mixed
            v_in = value;
        } else {
            v_in = ggml_reshape_4d(ctx0, ggml_cont(ctx0, value), v, h, t*r, s);
        }
    } else {
        q = ggml_pad_ext(ctx0, q, 0, 0, 0, 0, r - 1, 0, 0, 0);
        value = ggml_pad(ctx0, value, d - v, 0, 0, 0);
        q_in = ggml_reshape_4d(ctx0, q,     d, h, t*r, s);
        v_in = ggml_reshape_4d(ctx0, value, d, h, t*r, s);
    }
    auto * out = build_recurrent_attn(inp, states,
            q_in,
            ggml_reshape_4d(ctx0, k,     d, h, t*r, s),
            v_in,
            ggml_reshape_4d(ctx0, g,     1, h, t*r, s),
            ggml_reshape_4d(ctx0, beta,  1, h, t*r, s), state, il);
    // NemoChonk pads v from 64 -> 128 with zeroes and applies Householder rank r=3
    // (decay only on step 0, q non-zero / output read only on step 2).
    // Hint active value columns and Householder rank in op_params[3..5] so backends
    // can skip mathematically zero columns and dead zero-fill stores (caller slices
    // only col < v and step == r - 1) while keeping the 128x128 state layout.
    ggml_tensor * gdn_node = out->view_src ? out->view_src : out;
    if (gdn_node->op == GGML_OP_GATED_DELTA_NET && v < d) {
        gdn_node->op_params[3] = (int32_t) v;
        gdn_node->op_params[4] = (int32_t) r;
        gdn_node->op_params[5] = 1;
    }
    auto * gate = build_lora_mm(l.wg, x);
    ggml_build_forward_expand(gf, gate);
    out = ggml_view_3d(ctx0, out, v, h, n_tokens, out->nb[1], r*out->nb[2], (r - 1)*out->nb[2]);
    out = ggml_cont_2d(ctx0, out, v*h, n_tokens);
    out = ggml_mul(ctx0, out, ggml_silu(ctx0, gate));
    out = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, out, v, h, n_tokens), hparams.f_norm_rms_eps);
    out = ggml_mul(ctx0, ggml_reshape_2d(ctx0, out, v*h, n_tokens), l.ssm_norm);
    return build_lora_mm(l.wo, out);
}
