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
    [[maybe_unused]] const i64 C = lh->context_length; \

#define BLOCK_WEIGHTS_XMACRO(X, ...) \
    X(attn_norm,   f32,     (D,1,1,1),     ([D]            ), __VA_ARGS__) \
    X(attn_q,      q80_blk, (D,H*G*E,1,1), ([H][G][E][D/32]), __VA_ARGS__) \
    X(attn_k,      q80_blk, (D,H*E,1,1),   ([H][E][D/32]   ), __VA_ARGS__) \
    X(attn_v,      q80_blk, (D,H*E,1,1),   ([H][E][D/32]   ), __VA_ARGS__) \
    X(attn_output, q80_blk, (D,D,1,1),     ([D][D]         ), __VA_ARGS__) \
    X(ffn_norm,    f32,     (D,1,1,1),     ([D]            ), __VA_ARGS__) \
    X(ffn_gate,    q80_blk, (D,I,1,1),     ([I][D]         ), __VA_ARGS__) \
    X(ffn_up,      q80_blk, (D,I,1,1),     ([I][D]         ), __VA_ARGS__) \
    X(ffn_down,    q80_blk, (I,D,1,1),     ([D][I]         ), __VA_ARGS__) \

#define BLOCK_STATES_XMACRO(X, ...) \
    X(k_cache, f32, ~ , ([C][H][E]), __VA_ARGS__ )  \
    X(v_cache, f32, ~ , ([C][H][E]), __VA_ARGS__ )  \

#define GLOBAL_WEIGHTS_XMACRO(X, ...) \
    X(token_embd,  q80_blk, (D,V,1,1),   ([V][D/32]), __VA_ARGS__ ) \
    X(rope_freqs,  f32,     (E/2,1,1,1), ([E/2]    ), __VA_ARGS__ ) \
    X(output_norm, f32,     (D,1,1,1),   ([D]      ), __VA_ARGS__ ) \

#define TYPE_TO_DFMT(_type) _Generic((_type){} \
    , f32:     CGGUF_DFMT_F32 \
    , q80_blk: CGGUF_DFMT_Q8_0 \
)

#define EXPAND(...) __VA_ARGS__

#define DECLARE_WEIGHT(_name, _type, ...) const void * _name;

typedef struct block {
    BLOCK_WEIGHTS_XMACRO(DECLARE_WEIGHT)
    BLOCK_STATES_XMACRO(DECLARE_WEIGHT)
} block_s;

typedef struct cllama3 {
    #define X(name, type) type name;
    CLLAMA3_FIELDS_XMACRO(X)
    #undef X
    GLOBAL_WEIGHTS_XMACRO(DECLARE_WEIGHT,)
    f32 * tail;
    block_s block[];
} cllama3_s;

#define DECLARE_GLOBAL_TENSOR(_name, _type, _, _shape, _lh) \
    [[maybe_unused]] AUTO _name = *(typeof(_type _shape)*)_lh->_name;

#define DECLARE_GLOBAL_TENSORS(_lh) \
    GLOBAL_WEIGHTS_XMACRO(DECLARE_GLOBAL_TENSOR, _lh)

#if 0
#define DECLARE_GLOBAL_TENSOR(_name, _type, _, ...) \
    AUTO _name = *(typeof(_type __VA_ARGS__)*)
#define DECLARE_GLOBAL_TENSORS(lh) \

#endif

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

#if 0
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
#endif

static char * arr2str(size_t n, char s[n], size_t m, const i64 arr[m]) {
    char * p = s;
    for (size_t i = 0; i < m; ++i)
        p += snprintf(p, n, "%c %" PRId64, i ? ',' : '[', arr[i]);
    p += snprintf(p, n, "]");
    return s;
}

#define dims_to_str(_dims) \
    arr2str(32, (char[32]){0}, CGGUF_MAX_DIMS, _dims)

static const void * parse_weights(
    cgguf_h gguf,
    cgguf_dfmt_e dfmt, const i64 dims[CGGUF_MAX_DIMS],
    const char * fmt, ...
) {
    char name[256];

    va_list va;
    va_start(va, fmt);
    vsnprintf(name, sizeof name, fmt, va);
    va_end(va);

    const cgguf_tensor_s * t = 0;
    for (u64 i = 0; i < gguf->n_tensors; ++i)
        if (cgguf_strequal(gguf->tensors[i].name, name))
            t = &gguf->tensors[i];

    if (ERR_ON(!t, "failed to find '%s' tensor", name))
        return 0;

    // check dfmt
    if (t->dfmt != dfmt) {
        ERR("tensor %s: invalid dfmt (%d), expected (%d)", name, t->dfmt, dfmt);
        return 0;
    }
    for (i64 i = 0; i < CGGUF_MAX_DIMS; ++i) {
        if (t->dims[i] != dims[i]) {
            ERR("tensor %s: invalid dims %s, expected %s",
                name, dims_to_str(t->dims), dims_to_str(dims));
            return 0;
        }
    }

    return t->data;
}

static bool make_block(
    cllama3_s * cl,
    cgguf_h gguf,
    int idx,
    arena_t * a
) {
    DECLARE_VARS(cl)

    // extract block-specific weights
    #define X(_name, _type, _ggml_dims, ...) \
        cl->block[idx]._name = parse_weights(gguf, \
          TYPE_TO_DFMT(_type), (i64[]) { EXPAND _ggml_dims },  \
          "blk.%d.%s.weight", idx, #_name); \
        if (!cl->block[idx]._name) return 0;
    BLOCK_WEIGHTS_XMACRO(X,)
    #undef X

    // allocate block-specific state
    #define X(_name, _type, _, _shape, ...)  \
        cl->block[idx]._name = arena_alloc( \
            a, sizeof(_type _shape), alignof(_type));
    BLOCK_STATES_XMACRO(X,)
    #undef X

    return 1;
}

static void parse_parameter(cllama3_s * h, cgguf_keyval_s kv) {
    if      (cgguf_strequal(kv.key, "llama.block_count") && kv.type == CGGUF_TYPE_UINT32)
        h->block_count = kv.val.u32;
    else if (cgguf_strequal(kv.key, "llama.context_length") && kv.type == CGGUF_TYPE_UINT32)
        h->context_length = kv.val.u32;
    else if (cgguf_strequal(kv.key, "llama.embedding_length") && kv.type == CGGUF_TYPE_UINT32)
        h->embedding_length = kv.val.u32;
    else if (cgguf_strequal(kv.key, "llama.block_count") && kv.type == CGGUF_TYPE_UINT32)
        h->block_count = kv.val.u32;
    else if (cgguf_strequal(kv.key, "llama.feed_forward_length") && kv.type == CGGUF_TYPE_UINT32)
        h->feed_forward_length = kv.val.u32;
    else if (cgguf_strequal(kv.key, "llama.attention.head_count") && kv.type == CGGUF_TYPE_UINT32)
        h->attention_head_count = kv.val.u32;
    else if (cgguf_strequal(kv.key, "llama.attention.head_count_kv") && kv.type == CGGUF_TYPE_UINT32)
        h->attention_head_count_kv = kv.val.u32;
    else if (cgguf_strequal(kv.key, "llama.rope.freq_base") && kv.type == CGGUF_TYPE_FLOAT32)
        h->rope_freq_base = kv.val.f32;
    else if (cgguf_strequal(kv.key, "llama.attention.layer_norm_rms_epsilon") && kv.type == CGGUF_TYPE_FLOAT32)
        h->attention_layer_norm_rms_epsilon = kv.val.f32;
    else if (cgguf_strequal(kv.key, "llama.attention.key_length") && kv.type == CGGUF_TYPE_UINT32)
        h->attention_key_length = kv.val.u32;
    else if (cgguf_strequal(kv.key, "llama.attention.value_length") && kv.type == CGGUF_TYPE_UINT32)
        h->attention_value_length = kv.val.u32;
    else if (cgguf_strequal(kv.key, "llama.vocab_size") && kv.type == CGGUF_TYPE_UINT32)
        h->vocab_size = kv.val.u32;
}

cllama3_h cllama3_make(cgguf_h gguf, arena_t * a_) {
    cllama3_s cl = { 0 };

    bool is_llama3 = 0;
    for (u64 i = 0; i < gguf->n_keyvals; ++i) {
        cgguf_keyval_s kv = gguf->keyvals[i];
        if (cgguf_strequal(kv.key, "general.architecture"))
            is_llama3 = (kv.type == CGGUF_TYPE_STRING && cgguf_strequal(kv.val.str, "llama"));
        parse_parameter(&cl, kv);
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
    cllama3_s * h = arena_alloc(&a, offsetof(cllama3_s, block[nb]), alignof(cllama3_s));
    *h = cl;

    DECLARE_VARS(h)

    #define X(_name, _type, _ggml_dims, ...) \
        h->_name = parse_weights(gguf, TYPE_TO_DFMT(_type),   \
           (i64[]){ EXPAND _ggml_dims },  #_name ".weight"); \
        if (!h->_name) return 0;
    GLOBAL_WEIGHTS_XMACRO(X)
    #undef X

    h->tail = *ARENA_ALLOC(&a, f32[h->embedding_length]);

    for (i64 b = 0; b < nb; ++b)
        if (!make_block(h, gguf, b, &a))
            return 0;

    *a_ = a;

    INFO("LLaMa3 model loaded.");

    return h;
}

void cllama3_prefill(
    cllama3_h lh,
    int N, const int tok[static N],
    arena_t a
) {
    DECLARE_VARS(lh)
    DECLARE_GLOBAL_TENSORS(lh)

    AUTO x = *ARENA_ALLOC(&a, f16[N][E]);
    REP(n, N) REP(e, E)
        x[n][e] = token_embd[tok[n]][e / 32].q[e % 32]
                * token_embd[tok[n]][e / 32].s;

    REP(b, B) {
        
    }
}

int cllama3_decode_max(cllama3_h lh);
int cllama3_decode(cllama3_h lh, float logits[static cllama3_vocab_size(lh)]);

