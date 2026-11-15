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

#define DECLARE_VARS(lh) \
    [[maybe_unused]] const i64 B = lh->block_count; \
    [[maybe_unused]] const i64 V = lh->vocab_size; \
    [[maybe_unused]] const i64 E = lh->attention_key_length; \
    [[maybe_unused]] const i64 H = lh->attention_head_count_kv; \
    [[maybe_unused]] const i64 G = lh->attention_head_count / H; \
    [[maybe_unused]] const i64 D = lh->embedding_length; \
    [[maybe_unused]] const i64 I = lh->feed_forward_length; \

#define BLOCK_WEIGHTS_XMACRO(X) \
    X(attn_norm,   f32,     {D,1,1,1}     ) \
    X(attn_q,      q80_blk, {D,H*G*E,1,1} ) \
    X(attn_k,      q80_blk, {D,H*E,1,1}   ) \
    X(attn_v,      q80_blk, {D,H*E,1,1}   ) \
    X(attn_output, q80_blk, {D,D,1,1}     ) \
    X(ffn_norm,    f32,     {D,1,1,1}     ) \
    X(ffn_down,    q80_blk, {I,D,1,1}     ) \
    X(ffn_gate,    q80_blk, {D,I,1,1}     ) \
    X(ffn_up,      q80_blk, {D,I,1,1}     ) \

#define GLOBAL_WEIGHTS_XMACRO(X) \
    X(token_embd,  q80_blk, {D,V,1,1}     ) \
    X(rope_freqs,  f32,     {E/2,1,1,1}   ) \
    X(output_norm, f32,     {D,1,1,1}     ) \

#define TYPE_TO_DFMT(_type) _Generic((_type){} \
    , f32:     CGGUF_DFMT_F32 \
    , q80_blk: CGGUF_DFMT_Q8_0 \
)

#define DECLARE_WEIGHT(_name, _type, ...) const _type * _name;

typedef struct block {
    BLOCK_WEIGHTS_XMACRO(DECLARE_WEIGHT)
} block_s;

typedef struct cllama3 {
    #define X(name, type) type name;
    CLLAMA3_FIELDS_XMACRO(X)
    #undef X
    GLOBAL_WEIGHTS_XMACRO(DECLARE_WEIGHT)
    block_s block[];
} cllama3_s;


#if 0
        X(attn_norm,   f32,     [D],          {D,1,1,1})     \
        X(attn_q,      q80_blk, [D][H][G][E], {D,H*G*E,1,1}) \
        X(attn_k,      q80_blk, [D][H][E],    {D,H*E,1,1})   \
        X(attn_v,      q80_blk, [D][H][E],    {D,H*E,1,1})   \
        X(attn_output, q80_blk, [D][D],       {D,D,1,1})     \
        X(ffn_norm,    f32,     [D],          {D,1,1,1})     \
        X(ffn_down,    q80_blk, [D][I],       {I,D,1,1})     \
        X(ffn_gate,    q80_blk, [I][D],       {D,I,1,1})     \
        X(ffn_up,      q80_blk, [I][D],       {D,I,1,1})     \

#endif

size_t cllama3_vocab_size(cllama3_h lh) { return (size_t)lh->vocab_size; }

static const cgguf_tensor_s * find_tensor(cgguf_h gguf, const char * fmt, ...) {
    char key[256];

    va_list va;
    va_start(va, fmt);
    vsnprintf(key, sizeof key, fmt, va);
    va_end(va);

    for (u64 i = 0; i < gguf->n_tensors; ++i)
        if (cgguf_strequal(gguf->tensors[i].name, key))
            return &gguf->tensors[i];
    ERR("failed to find '%s' tensor", key);
    return 0;
}

static bool make_block(cllama3_s * cl, cgguf_h gguf, int idx) {
    DECLARE_VARS(cl)

    #define X(_name, _type, ...) { \
        AUTO t = find_tensor(gguf, "blk.%d.%s.weight", idx, #_name); \
        if (!t)                                                      \
            return 0;                                                \
        if (t->dfmt != TYPE_TO_DFMT(_type))                          \
            return ERR("%s: dfmt", #_name), 0;                       \
        i64 dims[] = __VA_ARGS__;                                    \
        if (memcmp(dims, t->dims, sizeof t->dims) != 0)              \
            return ERR("%s: dims", #_name), 0;                       \
        cl->block[idx]._name = t->data;                              \
    }
    BLOCK_WEIGHTS_XMACRO(X)
    #undef X
    #undef BLOCK_WEIGHTS_EXT_XMACRO

    return 1;
}

cllama3_h cllama3_make(cgguf_h gguf, arena_t * a_) {
    cllama3_s cl = { 0 };

    bool is_llama3 = 0;
    for (u64 i = 0; i < gguf->n_keyvals; ++i) {
        cgguf_keyval_s kv = gguf->keyvals[i];
        if (cgguf_strequal(kv.key, "general.architecture") && kv.type == CGGUF_TYPE_STRING)
            is_llama3 = cgguf_strequal(kv.val.str, "llama");
        else if (cgguf_strequal(kv.key, "llama.block_count") && kv.type == CGGUF_TYPE_UINT32)
            cl.block_count = kv.val.u32;
        else if (cgguf_strequal(kv.key, "llama.context_length") && kv.type == CGGUF_TYPE_UINT32)
            cl.context_length = kv.val.u32;
        else if (cgguf_strequal(kv.key, "llama.embedding_length") && kv.type == CGGUF_TYPE_UINT32)
            cl.embedding_length = kv.val.u32;
        else if (cgguf_strequal(kv.key, "llama.block_count") && kv.type == CGGUF_TYPE_UINT32)
            cl.block_count = kv.val.u32;
        else if (cgguf_strequal(kv.key, "llama.feed_forward_length") && kv.type == CGGUF_TYPE_UINT32)
            cl.feed_forward_length = kv.val.u32;
        else if (cgguf_strequal(kv.key, "llama.attention.head_count") && kv.type == CGGUF_TYPE_UINT32)
            cl.attention_head_count = kv.val.u32;
        else if (cgguf_strequal(kv.key, "llama.attention.head_count_kv") && kv.type == CGGUF_TYPE_UINT32)
            cl.attention_head_count_kv = kv.val.u32;
        else if (cgguf_strequal(kv.key, "llama.rope.freq_base") && kv.type == CGGUF_TYPE_FLOAT32)
            cl.rope_freq_base = kv.val.f32;
        else if (cgguf_strequal(kv.key, "llama.attention.layer_norm_rms_epsilon") && kv.type == CGGUF_TYPE_FLOAT32)
            cl.attention_layer_norm_rms_epsilon = kv.val.f32;
        else if (cgguf_strequal(kv.key, "llama.attention.key_length") && kv.type == CGGUF_TYPE_UINT32)
            cl.attention_key_length = kv.val.u32;
        else if (cgguf_strequal(kv.key, "llama.attention.value_length") && kv.type == CGGUF_TYPE_UINT32)
            cl.attention_value_length = kv.val.u32;
        else if (cgguf_strequal(kv.key, "llama.vocab_size") && kv.type == CGGUF_TYPE_UINT32)
            cl.vocab_size = kv.val.u32;
    }
    // sanity checks
    if (ERR_ON(!is_llama3, "Not LLaMa3 model"))
        return 0;

    #define X(NAME,TYPE) printf(#NAME " = "); print(cl.NAME); puts("");
    CLLAMA3_FIELDS_XMACRO(X)
    #undef X

    // Check if zeroed
    #define X(NAME,TYPE) if (ERR_ON(cl.NAME == 0, #NAME " is invalid")) return 0;
    CLLAMA3_FIELDS_XMACRO(X)
    #undef X

    AUTO a = *a_;
    i64 nb = cl.block_count;
    //cllama_s * h = arena_alloc(&a, sizeof h + nb * sizeof *h->transformer, alignof(cllama_s));
    cllama3_s * h = arena_alloc(&a, offsetof(cllama3_s, block[nb]), alignof(cllama3_s));
    *h = cl;
    for (i64 b = 0; b < nb; ++b)
        if (!make_block(h, gguf, b))
            return 0;
    *a_ = a;

    INFO("LLaMa3 model loaded.");

    return h;
}

void cllama3_prefill(cllama3_h lh, int n_toks, int tok[static n_toks], arena_t a);
int cllama3_decode_max(cllama3_h lh);
int cllama3_decode(cllama3_h lh, float logits[static cllama3_vocab_size(lh)]);

