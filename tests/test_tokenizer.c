#include "scoria_tok.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* same escape set as llama.cpp string_process_escapes (llama-tokenize default) */
static size_t unescape(char *s, size_t n) {
    size_t o = 0;
    for (size_t i = 0; i < n; i++) {
        if (s[i] != '\\' || i + 1 >= n) { s[o++] = s[i]; continue; }
        char c = s[++i];
        if (c == 'n') s[o++] = '\n';
        else if (c == 'r') s[o++] = '\r';
        else if (c == 't') s[o++] = '\t';
        else if (c == '\'' || c == '"' || c == '\\') s[o++] = c;
        else {
            char x[3] = {0}, *e = NULL;
            if (c == 'x' && i + 2 < n) {
                x[0] = s[i + 1]; x[1] = s[i + 2];
                long v = strtol(x, &e, 16);
                if (e == x + 2) { s[o++] = (char)v; i += 2; continue; }
            }
            s[o++] = '\\'; s[o++] = c;
        }
    }
    return o;
}

static int roundtrip(const sc_tok_t *t, const char *name, const char *s, size_t n) {
    static int32_t ids[1 << 16];
    static char buf[1 << 18];
    int k = sc_tok_encode(t, s, n, ids, 1 << 16, true);
    int m = k < 0 ? -1 : sc_tok_decode(t, ids, (size_t)k, buf, sizeof buf);
    int ok = m == (int)n && memcmp(buf, s, n) == 0;
    printf("[%s] %-10s %3d tokens:", ok ? "PASS" : "FAIL", name, k);
    for (int i = 0; i < k && i < 16; i++) printf(" %d", ids[i]);
    printf("%s\n", k > 16 ? " ..." : "");
    return ok;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <shard1_or_header.gguf> [--encode \"<text>\" | --file <path>] "
                        "[--no-parse-special] [--no-escape]\n", argv[0]);
        return 2;
    }
    const char *enc = NULL, *file = NULL;
    int special = 1, esc = 1;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--encode") && i + 1 < argc) enc = argv[++i];
        else if (!strcmp(argv[i], "--file") && i + 1 < argc) file = argv[++i];
        else if (!strcmp(argv[i], "--no-parse-special")) special = 0;
        else if (!strcmp(argv[i], "--no-escape")) esc = 0;
    }
    sc_tok_t t;
    int rc = sc_tok_load(&t, argv[1]);
    if (rc) { fprintf(stderr, "sc_tok_load failed: %d\n", rc); return 1; }
    fprintf(stderr, "vocab=%d merges=%d special=%d pre=%s ignore_merges=%d bos=%d eos=%d pad=%d\n",
            t.n_vocab, t.n_merges, t.n_special, t.pre, t.ignore_merges, t.bos_id, t.eos_id, t.pad_id);

    if (enc || file) {
        char *s;
        size_t n;
        if (file) {
            FILE *f = fopen(file, "rb");
            if (!f) { fprintf(stderr, "cannot open %s\n", file); return 1; }
            fseek(f, 0, SEEK_END);
            n = (size_t)ftell(f);
            fseek(f, 0, SEEK_SET);
            s = malloc(n + 1);
            n = fread(s, 1, n, f);
            fclose(f);
        } else {
            n = strlen(enc);
            s = malloc(n + 1);
            memcpy(s, enc, n);
        }
        if (esc) n = unescape(s, n);
        size_t cap = n + 16;
        int32_t *ids = malloc(cap * sizeof *ids);
        int k = sc_tok_encode(&t, s, n, ids, cap, special != 0);
        if (k < 0) { fprintf(stderr, "encode failed: %d\n", k); return 1; }
        for (int i = 0; i < k; i++) printf(i ? " %d" : "%d", ids[i]);
        printf("\n");
        free(ids); free(s);
        sc_tok_free(&t);
        return 0;
    }

    static const struct { const char *name, *text; } cases[] = {
        {"english", "Hello world! The quick brown fox jumps over the lazy dog. It's 2026, isn't it?"},
        {"indonesia", "Selamat pagi, apa kabar? Saya sedang membangun mesin inferensi LLM dari nol."},
        {"c11", "#include <stdio.h>\nint main(void) {\n    for (int i = 0; i < 10; ++i) printf(\"%d\\n\", i);\n    return 0;\n}\n"},
        {"numbers", "3.14159 + 2,718 = 5.85959; x=-42 && y!=0x1F || z>=1e-6  \t\r\n\n   end"},
        {"utf8", "Caf\xC3\xA9 na\xC3\xAFve \xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E \xD0\x9F\xD1\x80\xD0\xB8\xD0\xB2\xD0\xB5\xD1\x82 "
                 "\xF0\x9F\x98\x80\xF0\x9F\x9A\x80 \xE0\xA4\xA8\xE0\xA4\xAE\xE0\xA4\xB8\xE0\xA5\x8D\xE0\xA4\xA4\xE0\xA5\x87"},
        {"chat", "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nHalo, siapa kamu?"
                 "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nSaya Qwen.<|im_end|>"},
    };
    int fails = 0;
    for (size_t i = 0; i < sizeof cases / sizeof *cases; i++)
        fails += !roundtrip(&t, cases[i].name, cases[i].text, strlen(cases[i].text));

    /* special-token checks */
    int32_t ids[64];
    const char *chat = "<|im_start|>user\nhi<|im_end|>";
    int k = sc_tok_encode(&t, chat, strlen(chat), ids, 64, true);
    int ok = k >= 3 && ids[0] == 248045 && ids[k - 1] == 248046;
    printf("[%s] special    <|im_start|>=248045 <|im_end|>=248046 parsed\n", ok ? "PASS" : "FAIL");
    fails += !ok;
    k = sc_tok_encode(&t, chat, strlen(chat), ids, 64, false);
    ok = k > 3;
    for (int i = 0; i < k; i++) ok &= ids[i] != 248045 && ids[i] != 248046;
    printf("[%s] no-special control text not parsed (%d tokens)\n", ok ? "PASS" : "FAIL", k);
    fails += !ok;
    ok = t.n_vocab == 248320 && t.bos_id == 248044 && t.eos_id == 248046 && t.pad_id == 248044;
    printf("[%s] meta       vocab=248320 bos=248044 eos=248046 pad=248044\n", ok ? "PASS" : "FAIL");
    fails += !ok;

    printf("%s (%d failures)\n", fails ? "FAILED" : "ALL PASSED", fails);
    sc_tok_free(&t);
    return fails != 0;
}
