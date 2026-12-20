#pragma once

#include "arena.h"
#include "cgguf.h"

typedef struct cllama3 * cllama3_h;

size_t cllama3_vocab_size(cllama3_h lh);
cllama3_h cllama3_make(cgguf_h gguf, arena_t * a);
void cllama3_prefill(cllama3_h lh, int n_toks, const int tok[static n_toks], arena_t a);
int cllama3_decode_max(cllama3_h lh);
int cllama3_decode(cllama3_h lh, float logits[static cllama3_vocab_size(lh)]);

