#include "arena.h"
#include "ctensor.h"
#include "cgguf.h"
#include "cllama3.h"
#include "cutils.h"

#include <stdbool.h>

#define CLLAMA3_FIELDS_XMACRO(X) \
    X(block_count, i64) \
    X(context_length, i64) \
    X(embedding_length, i64) \
    X(feed_forward_length, i64) \
    X(attention_head_count, i64) \
    X(attention_head_count_kv, i64) \
    X(rope_freq_base, f32) \
    X(attention_layer_norm_rms_epsilon, f32) \
    X(attention_key_length, i64) \
    X(attention_value_length, i64) \
    X(vocab_size, i64) \

#if 0
tensor[blk.0.attn_norm.weight] type=0 dims=[2048,1,1,1]
tensor[blk.0.ffn_down.weight] type=8 dims=[8192,2048,1,1]
tensor[blk.0.ffn_gate.weight] type=8 dims=[2048,8192,1,1]
tensor[blk.0.ffn_up.weight] type=8 dims=[2048,8192,1,1]
tensor[blk.0.ffn_norm.weight] type=0 dims=[2048,1,1,1]
tensor[blk.0.attn_k.weight] type=8 dims=[2048,512,1,1]
tensor[blk.0.attn_output.weight] type=8 dims=[2048,2048,1,1]
tensor[blk.0.attn_q.weight] type=8 dims=[2048,2048,1,1]
tensor[blk.0.attn_v.weight] type=8 dims=[2048,512,1,1]
#endif

typedef struct {
    __fp16 s;
    i8 q[32];
} q80_blk;

#define BLOCK_WEIGHTS_XMACRO(X) \
    X(ffn_down) \
    X(ffn_gate) \
    X(ffn_up) \
    X(attn_k) \
    X(attn_output) \
    X(attn_q) \
    X(attn_v) \

typedef struct block {
    f32 * attn_norm;
    f32 * ffn_norm;
    #define X(WGH) q80_blk * WGH;
    BLOCK_WEIGHTS_XMACRO(X)
    #undef X
} block_s;

typedef struct cllama3 {
    #define X(name, type) type name;
    CLLAMA3_FIELDS_XMACRO(X)
    #undef X
    transformer_s * transformer;
} cllama3_s;

#define DECLARE_VARS(lh) \
    [[maybe_unused]] i64 B = lh->block_count; \
    [[maybe_unused]] i64 V = lh->vocab_size; \

size_t cllama3_vocab_size(cllama3_h lh) { return (size_t)lh->vocab_size; }

static bool starts_with(cgguf_str_s a, const char * b) {
    for (u64 i = 0; *b && i < a.size; ++i)
        if (a.data[i] != *b)
            return 0;
    return 1;
}

static int block_init(block_s * b_, cgguf_h gguf, int idx, arena_t * a) {
    block_s b = { 0 };
    char prefix[16];
    snprintf(prefix, sizeof prefix, "blk.%"PRIi64".", idx);

    for (u64 i = 0; i < gguf->n_tensors; ++i) {
        cgguf_tensor_s t = gguf->tensors[i];
        if (!starts_with(t.name, prefix))
            continue;
        char buf[64];
        snprintf(buf, sizeof buf, "%sattn_norm.weight", prefix);
        if (cgguf_strequal(t.name, buf) && t.dfmt == CGGUF_DFMT_F32)
            b.attn_norm = t.data;
        snprintf(buf, sizeof buf, "%sffn_norm.weight", prefix);
        if (cgguf_strequal(t.name, buf) && t.dfmt == CGGUF_DFMT_F32)
            b.ffn_norm = t.data;

        #define X(WGH) \
            snprintf(buf, sizeof buf, "%s%s.weight", prefix, #WGH); \
            if (cgguf_strequal(t.name, buf) && t.dfmt == CGGUF_DFMT_Q8_0) \
                b.WGH = t.data;
        BLOCK_WEIGHTS_XMACRO(X)
        #undef X
    }
    #define X(WGH) if (ERR_ON(!b.WGH, "missing weight " #WGH)) return -1;
    BLOCK_WEIGHTS_XMACRO(X)
    #undef X

    return 0;
}


        

cllama3_h cllama3_make(cgguf_h gguf, arena_t * a_) {
    AUTO a = *a_;
    AUTO lh = ARENA_ALLOC(&a, cllama3_s);
    *lh = (cllama3_s) { 0 };

    bool is_llama3 = 0;
    for (u64 i = 0; i < gguf->n_keyvals; ++i) {
        cgguf_keyval_s kv = gguf->keyvals[i];
        if (cgguf_strequal(kv.key, "general.architecture") && kv.type == CGGUF_TYPE_STRING)
            is_llama3 = cgguf_strequal(kv.val.str, "llama");
        else if (cgguf_strequal(kv.key, "llama.block_count") && kv.type == CGGUF_TYPE_UINT32)
            lh->block_count = kv.val.u32;
        else if (cgguf_strequal(kv.key, "llama.context_length") && kv.type == CGGUF_TYPE_UINT32)
            lh->context_length = kv.val.u32;
        else if (cgguf_strequal(kv.key, "llama.embedding_length") && kv.type == CGGUF_TYPE_UINT32)
            lh->embedding_length = kv.val.u32;
        else if (cgguf_strequal(kv.key, "llama.block_count") && kv.type == CGGUF_TYPE_UINT32)
            lh->block_count = kv.val.u32;
        else if (cgguf_strequal(kv.key, "llama.feed_forward_length") && kv.type == CGGUF_TYPE_UINT32)
            lh->feed_forward_length = kv.val.u32;
        else if (cgguf_strequal(kv.key, "llama.attention.head_count") && kv.type == CGGUF_TYPE_UINT32)
            lh->attention_head_count = kv.val.u32;
        else if (cgguf_strequal(kv.key, "llama.attention.head_count_kv") && kv.type == CGGUF_TYPE_UINT32)
            lh->attention_head_count_kv = kv.val.u32;
        else if (cgguf_strequal(kv.key, "llama.rope.freq_base") && kv.type == CGGUF_TYPE_FLOAT32)
            lh->rope_freq_base = kv.val.f32;
        else if (cgguf_strequal(kv.key, "llama.attention.layer_norm_rms_epsilon") && kv.type == CGGUF_TYPE_FLOAT32)
            lh->attention_layer_norm_rms_epsilon = kv.val.f32;
        else if (cgguf_strequal(kv.key, "llama.attention.key_length") && kv.type == CGGUF_TYPE_UINT32)
            lh->attention_key_length = kv.val.u32;
        else if (cgguf_strequal(kv.key, "llama.attention.value_length") && kv.type == CGGUF_TYPE_UINT32)
            lh->attention_value_length = kv.val.u32;
        else if (cgguf_strequal(kv.key, "llama.vocab_size") && kv.type == CGGUF_TYPE_UINT32)
            lh->vocab_size = kv.val.u32;
    }
    // sanity checks
    if (ERR_ON(!is_llama3, "Not LLaMa3 model"))
        return 0;

    #define X(NAME,TYPE) printf(#NAME " = "); print(lh->NAME); puts("");
    CLLAMA3_FIELDS_XMACRO(X)
    #undef X

    // Check if zeroed
    #define X(NAME,TYPE) if (ERR_ON(lh->NAME == 0, #NAME " is invalid")) return 0;
    CLLAMA3_FIELDS_XMACRO(X)
    #undef X

    lh->transformers = *ARENA_ALLOC(&a, transformer_s[lh->block_count]);
    for (i64 b = 0; b < lh->block_count; ++b) {
        lh->transformers[b] = transformer_make(gguf, b, &a);
        if (!lh->transformers[b])
            return 0;
    }

    *a_ = a;
    return lh;
}

void cllama3_prefill(cllama3_h lh, int n_toks, int tok[static n_toks], arena_t a);
int cllama3_decode_max(cllama3_h lh);
int cllama3_decode(cllama3_h lh, float logits[static cllama3_vocab_size(lh)]);

