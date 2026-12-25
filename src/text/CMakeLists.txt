# The tokenizer component: Cascade-3's byte-level BPE as tokenizer.json defines it (the pre-split pattern, merges in
# token-id order, added tokens), decoding and a UTF-8 stream for generated tokens. Standard library and Win32 only.
add_library(fp4_text STATIC
    tokenizer.cpp
    bpe.cpp
    utf8.cpp
    tokenizer.h
    split.h
    utf8.h
    hash.h
    unicode_tables.inc
)
