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

typedef struct cllama3 {
#define X(name, type) type name;
CLLAMA3_FIELDS_XMACRO(X)
#undef X
} cllama3_s;

#define DECLARE_VARS(lh) \
    [[maybe_unused]] i64 B = lh->block_count; \
    [[maybe_unused]] i64 V = lh->vocab_size; \

size_t cllama3_vocab_size(cllama3_h lh) { return (size_t)lh->vocab_size; }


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

    *a_ = a;
    return lh;
}

void cllama3_prefill(cllama3_h lh, int n_toks, int tok[static n_toks], arena_t a);
int cllama3_decode_max(cllama3_h lh);
int cllama3_decode(cllama3_h lh, float logits[static cllama3_vocab_size(lh)]);

