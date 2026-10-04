#include "arena.h"
#include "ctensor.h"
#include "cgguf.h"
#include "cllama3.h"
#include "cutils.h"

#include <stdbool.h>

typedef struct cllama3 {
    i64 block_count;
    i64 context_length;
    i64 embedding_length;
    i64 feed_forward_length;
    i64 attention_head_count;
    i64 attention_head_count_kv;
    f32 rope_freq_base;
    f32 attention_layer_norm_rms_epsilon;
    i64 attention_key_length;
    i64 attention_value_length;
    i64 vocab_size;
} cllama3_s;

#define DECLARE_VARS(lh) \
    [[maybe_unused]] i64 B = lh->block_count; \
    [[maybe_unused]] i64 V = lh->vocab_size; \

#define AUTO __auto_type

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
        if (cgguf_strequal(kv.key,    "llama.block_count") && kv.type == CGGUF_TYPE_UINT32)
            lh->block_count = kv.val.u32;
    }
    // sanity checks
    if (ERR_ON(!is_llama3, "Not LLaMa3 model"))
        return 0;

    *a_ = a;
    return lh;
}

void cllama3_prefill(cllama3_h lh, int n_toks, int tok[static n_toks], arena_t a);
int cllama3_decode_max(cllama3_h lh);
int cllama3_decode(cllama3_h lh, float logits[static cllama3_vocab_size(lh)]);

