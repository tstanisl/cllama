#define ARENA_IMPLEMENTATION
#include "arena.h"

#include "cgguf.h"
#include "ctokenizer.h"
#include "cutils.h"

#include <assert.h>
#include <inttypes.h>

//#define LLAMA_PREFIX llama3_1b_
#include "cllama3.h"

ctokenizer_entry_s next_token(void * arr_) {
    cgguf_val_u v;
    cgguf_read_val(arr_, &v);
    return (ctokenizer_entry_s) { v.str.data, v.str.size };
}

void test_tokenizer(cgguf_keyval_s kv) {
    // TODO: add a few asserts
    cgguf_arr_s arr = kv.val.arr;
    ctokenizer_h t = ctokenizer_init(
        CTOKENIZER_TYPE_GPT2,
        arr.left,
        next_token,
        &arr
    );
    if (ERR_ON(!t))
        abort();

    //char txt[] = "zażółć gęślą jaźń"; //hello world";
    char txt[] = "Once upon a time, you'll die. But John is happy.";
    int test[sizeof txt];

    printf("len=%d %s\n", (int)sizeof txt - 1, txt);
    int len = ctokenizer_encode(t, sizeof txt - 1, txt, test);
    printf("len=%d\n", len);
    char dec[1024];
    size_t n_chars = ctokenizer_decode(t, len, test, sizeof dec, dec);
    printf("decoded: %.*s\n", (int)n_chars, dec);

    int gold[] = {12805, 5304, 264, 892, 11, 499, 3358, 2815, 13, 2030, 3842, 374, 6380, 13};
    assert(len == ARRAY_SIZE(gold));
    for (int i = 0; i < len; ++i)
        assert(test[i] == gold[i]);

    ctokenizer_drop(t);
}

int main(int argc, char * argv[argc + 1]) {
    if (ERR_ON(argc != 2, "Missing path to GGUF model"))
        return -1;
    cgguf_h ctx = cgguf_open(argv[1]);
    ASSERT(ctx);

    for (u64 i = 0; i < ctx->n_keyvals; ++i) {
        cgguf_keyval_s kv = ctx->keyvals[i];
        printf("key[%.*s] type=%s val=",
               (int)kv.key.size, kv.key.data,
               cgguf_type_name(kv.type));
        cgguf_print_val(kv.type, kv.val, stdout);
        puts("");
        if (cgguf_strequal(kv.key, "tokenizer.ggml.tokens")) {
            //test_tokenizer(kv);
        }
        #if 1
        static const char* arrays[] = {
            "general.languages",
            "general.tags",
            //"tokenizer.ggml.tokens",
            //"tokenizer.ggml.merges",
            0
        };
        for (int j = 0; arrays[j]; ++j)
            if (cgguf_strequal(kv.key, arrays[j])) {
                printf("\ttype=%d\n", kv.val.arr.type);
                assert(kv.val.arr.type == CGGUF_TYPE_STRING);
                cgguf_val_u v;
                for (int i = 0; cgguf_read_val(&kv.val.arr, &v); ++i)
                    printf("\t[%d] = '%.*s'\n", i, (int)v.str.size, v.str.data);
            }
        #endif
    }
    for (u64 i = 0; i < ctx->n_tensors; ++i) {
        cgguf_tensor_s t = ctx->tensors[i];
        printf("tensor[%.*s] type=%d dims=",
               (int)t.name.size, t.name.data, (int)t.dfmt);
        for (int d = 0; d < CGGUF_MAX_DIMS; ++d)
            printf("%c%d", d ? ',' : '[', (int)t.dims[d]);
        puts("]");
    }

    AUTO a = arena_init(16ull << 30);
    CRIT_ON(!a, "arena_init: failed");
    AUTO lh = cllama3_make(ctx, a);

    (void)lh;

    cgguf_drop(ctx);
}
