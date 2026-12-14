#pragma once
// Native zero-Python Qwen2 / LocateAnything Byte-Level BPE Tokenizer.
// Loads weights/tokenizer.labin (packed once from vocab.json, merges.txt, added_tokens).
// Supports exact special-token splitting, Qwen2 pre-tokenization, greedy BPE merges,
// and exact UTF-8 byte decoding.

#include <cstdio>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <stdexcept>
#include <limits>

struct LocateAnythingTokenIDs {
    static constexpr int BOS = 151643;           // <|endoftext|>
    static constexpr int IM_START = 151644;      // <|im_start|>
    static constexpr int IM_END = 151645;        // <|im_end|>
    static constexpr int IMG_CONTEXT = 151665;   // <IMG_CONTEXT>
    static constexpr int IMG_START = 151666;     // <img>
    static constexpr int IMG_END = 151667;       // </img>
    static constexpr int BOX_START = 151668;     // <box>
    static constexpr int BOX_END = 151669;       // </box>
    static constexpr int QUAD_START = 151670;    // <quad>
    static constexpr int QUAD_END = 151671;      // </quad>
    static constexpr int REF_START = 151672;     // <ref>
    static constexpr int REF_END = 151673;       // </ref>
    static constexpr int TEXT_MASK = 151676;     // <text_mask>
    static constexpr int COORD_START = 151677;   // <0>
    static constexpr int COORD_END = 152677;     // <1000>
    static constexpr int NULL_TOK = 152678;      // <null>
    static constexpr int SWITCH_TOK = 152679;    // <switch>
    static constexpr int NONE_TOK = 4064;        // "none"
    static constexpr int VOCAB_SIZE = 152681;
};

class Qwen2Tokenizer {
public:
    int vocab_size = 0;
    std::vector<std::string> id_to_token;                 // raw GPT-2 BPE string (or literal for special)
    std::vector<uint8_t> is_special_id;                   // 1 if added/special token
    std::unordered_map<std::string, int> token_to_id;     // BPE token string -> id
    std::unordered_map<uint64_t, int> merge_rank;         // (idA << 32 | idB) -> rank (actually pair of strings -> rank)
    std::unordered_map<std::string, int> pair_rank;       // "tokA\x01tokB" -> rank

    // Sorted longest-first special tokens for exact literal matching
    std::vector<std::pair<std::string, int>> special_tokens;

    // GPT-2 byte <-> UTF-8 char string mapping
    std::string byte_to_utf8[256];
    std::unordered_map<std::string, uint8_t> utf8_to_byte;

    Qwen2Tokenizer() { init_byte_tables(); }

    void init_byte_tables() {
        bool in_bs[256] = {false};
        std::vector<int> bs, cs;
        for (int b = '!'; b <= '~'; ++b) { bs.push_back(b); cs.push_back(b); in_bs[b] = true; }
        for (int b = 0xA1; b <= 0xAC; ++b) { bs.push_back(b); cs.push_back(b); in_bs[b] = true; }
        for (int b = 0xAE; b <= 0xFF; ++b) { bs.push_back(b); cs.push_back(b); in_bs[b] = true; }
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            if (!in_bs[b]) {
                bs.push_back(b);
                cs.push_back(256 + n);
                ++n;
            }
        }
        for (size_t i = 0; i < bs.size(); ++i) {
            std::string u = encode_utf8(cs[i]);
            byte_to_utf8[bs[i]] = u;
            utf8_to_byte[u] = (uint8_t)bs[i];
        }
    }

    static std::string encode_utf8(int cp) {
        std::string s;
        if (cp < 0x80) {
            s.push_back((char)cp);
        } else if (cp < 0x800) {
            s.push_back((char)(0xC0 | (cp >> 6)));
            s.push_back((char)(0x80 | (cp & 0x3F)));
        } else {
            s.push_back((char)(0xE0 | (cp >> 12)));
            s.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            s.push_back((char)(0x80 | (cp & 0x3F)));
        }
        return s;
    }

    void load(const std::string& path) {
        FILE* fp = fopen(path.c_str(), "rb");
        if (!fp) throw std::runtime_error("Cannot open tokenizer binary: " + path);

        char magic[8] = {0};
        if (fread(magic, 1, 8, fp) != 8 || memcmp(magic, "LATOK001", 8) != 0) {
            fclose(fp);
            throw std::runtime_error("Invalid tokenizer binary magic: " + path);
        }

        uint32_t n_vocab = 0, n_merges = 0, n_special = 0;
        if (fread(&n_vocab, 4, 1, fp) != 1 ||
            fread(&n_merges, 4, 1, fp) != 1 ||
            fread(&n_special, 4, 1, fp) != 1) {
            fclose(fp);
            throw std::runtime_error("Truncated tokenizer header");
        }

        vocab_size = (int)n_vocab;
        id_to_token.assign(n_vocab, "");
        is_special_id.assign(n_vocab, 0);
        token_to_id.reserve(n_vocab * 2);

        for (uint32_t i = 0; i < n_vocab; ++i) {
            uint16_t len = 0;
            uint8_t spec = 0;
            if (fread(&len, 2, 1, fp) != 1 || fread(&spec, 1, 1, fp) != 1) {
                fclose(fp);
                throw std::runtime_error("Truncated vocab entry");
            }
            std::string tok(len, '\0');
            if (len > 0 && fread(&tok[0], 1, len, fp) != len) {
                fclose(fp);
                throw std::runtime_error("Truncated vocab string");
            }
            id_to_token[i] = tok;
            is_special_id[i] = spec;
            if (!spec && !tok.empty()) token_to_id[tok] = (int)i;
            if (spec && !tok.empty()) special_tokens.push_back({tok, (int)i});
        }

        // Sort special tokens longest-first
        std::sort(special_tokens.begin(), special_tokens.end(),
                  [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

        pair_rank.reserve(n_merges * 2);
        std::string key;
        for (uint32_t r = 0; r < n_merges; ++r) {
            uint16_t l1 = 0, l2 = 0;
            if (fread(&l1, 2, 1, fp) != 1 || fread(&l2, 2, 1, fp) != 1) {
                fclose(fp);
                throw std::runtime_error("Truncated merge header");
            }
            key.resize(l1 + 1 + l2);
            if (l1 > 0 && fread(&key[0], 1, l1, fp) != l1) { fclose(fp); throw std::runtime_error("Truncated merge1"); }
            key[l1] = '\x01';
            if (l2 > 0 && fread(&key[l1 + 1], 1, l2, fp) != l2) { fclose(fp); throw std::runtime_error("Truncated merge2"); }
            pair_rank[key] = (int)r;
        }
        fclose(fp);
    }

    // Qwen2 pre-tokenizer (matches (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)
    static bool is_ascii_letter(unsigned char c) {
        return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
    }
    static bool is_ascii_digit(unsigned char c) {
        return (c >= '0' && c <= '9');
    }
    static bool is_ws(unsigned char c) {
        return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
    }
    // Decode 1 UTF-8 codepoint starting at pos, returning byte length
    static int utf8_cp(const std::string& s, size_t pos, uint32_t& cp) {
        unsigned char c = (unsigned char)s[pos];
        if (c < 0x80) { cp = c; return 1; }
        if ((c & 0xE0) == 0xC0 && pos + 1 < s.size()) {
            cp = ((c & 0x1F) << 6) | ((unsigned char)s[pos + 1] & 0x3F);
            return 2;
        }
        if ((c & 0xF0) == 0xE0 && pos + 2 < s.size()) {
            cp = ((c & 0x0F) << 12) | (((unsigned char)s[pos + 1] & 0x3F) << 6) | ((unsigned char)s[pos + 2] & 0x3F);
            return 3;
        }
        if ((c & 0xF8) == 0xF0 && pos + 3 < s.size()) {
            cp = ((c & 0x07) << 18) | (((unsigned char)s[pos + 1] & 0x3F) << 12) |
                 (((unsigned char)s[pos + 2] & 0x3F) << 6) | ((unsigned char)s[pos + 3] & 0x3F);
            return 4;
        }
        cp = c;
        return 1;
    }
    static bool is_unicode_letter(uint32_t cp) {
        if (cp < 0x80) return is_ascii_letter((unsigned char)cp);
        // Latin extended, Greek, Cyrillic, CJK, etc.
        if (cp >= 0xC0 && cp <= 0x02AF && cp != 0xD7 && cp != 0xF7) return true;
        if (cp >= 0x0370 && cp <= 0x1FFF) return true;
        if (cp >= 0x3040 && cp <= 0x9FFF) return true;
        if (cp >= 0xAC00 && cp <= 0xD7AF) return true;
        return false;
    }

    static std::vector<std::string> pretokenize_qwen2(const std::string& s) {
        std::vector<std::string> pieces;
        size_t i = 0, n = s.size();
        while (i < n) {
            // 1. Contractions: (?i:'s|'t|'re|'ve|'m|'ll|'d)
            if (s[i] == '\'' && i + 1 < n) {
                char c1 = (char)tolower((unsigned char)s[i + 1]);
                if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                    pieces.push_back(s.substr(i, 2));
                    i += 2;
                    continue;
                }
                if (i + 2 < n) {
                    char c2 = (char)tolower((unsigned char)s[i + 2]);
                    if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                        pieces.push_back(s.substr(i, 3));
                        i += 3;
                        continue;
                    }
                }
            }

            uint32_t cp = 0;
            int clen = utf8_cp(s, i, cp);

            // 2. [^\r\n\p{L}\p{N}]?\p{L}+
            if (is_unicode_letter(cp)) {
                size_t start = i;
                i += clen;
                while (i < n) {
                    uint32_t ncp = 0; int nlen = utf8_cp(s, i, ncp);
                    if (!is_unicode_letter(ncp)) break;
                    i += nlen;
                }
                pieces.push_back(s.substr(start, i - start));
                continue;
            }
            if (cp != '\r' && cp != '\n' && !(cp < 0x80 && is_ascii_digit((unsigned char)cp))) {
                if (i + clen < n) {
                    uint32_t ncp = 0; int nlen = utf8_cp(s, i + clen, ncp);
                    if (is_unicode_letter(ncp)) {
                        size_t start = i;
                        i += clen + nlen;
                        while (i < n) {
                            uint32_t mpc = 0; int mlen = utf8_cp(s, i, mpc);
                            if (!is_unicode_letter(mpc)) break;
                            i += mlen;
                        }
                        pieces.push_back(s.substr(start, i - start));
                        continue;
                    }
                }
            }

            // 3. Single digit \p{N}
            if (cp < 0x80 && is_ascii_digit((unsigned char)cp)) {
                pieces.push_back(s.substr(i, 1));
                i += 1;
                continue;
            }

            // 4.  ?[^\s\p{L}\p{N}]+[\r\n]*
            {
                size_t j = i;
                if (s[j] == ' ' && j + 1 < n) {
                    uint32_t ncp = 0; utf8_cp(s, j + 1, ncp);
                    bool n_ws = (ncp < 0x80 && is_ws((unsigned char)ncp));
                    bool n_dig = (ncp < 0x80 && is_ascii_digit((unsigned char)ncp));
                    if (!n_ws && !n_dig && !is_unicode_letter(ncp)) {
                        j += 1;
                    }
                }
                size_t pstart = j;
                while (j < n) {
                    uint32_t ncp = 0; int nlen = utf8_cp(s, j, ncp);
                    bool n_ws = (ncp < 0x80 && is_ws((unsigned char)ncp));
                    bool n_dig = (ncp < 0x80 && is_ascii_digit((unsigned char)ncp));
                    if (n_ws || n_dig || is_unicode_letter(ncp)) break;
                    j += nlen;
                }
                if (j > pstart) {
                    while (j < n && (s[j] == '\r' || s[j] == '\n')) ++j;
                    pieces.push_back(s.substr(i, j - i));
                    i = j;
                    continue;
                }
            }

            // 5. \s*[\r\n]+  or  \s+(?!\S)  or  \s+
            if (cp < 0x80 && is_ws((unsigned char)cp)) {
                size_t start = i;
                size_t j = i;
                size_t last_nl = std::string::npos;
                while (j < n && is_ws((unsigned char)s[j])) {
                    if (s[j] == '\r' || s[j] == '\n') last_nl = j;
                    ++j;
                }
                if (last_nl != std::string::npos) {
                    pieces.push_back(s.substr(start, last_nl + 1 - start));
                    i = last_nl + 1;
                } else if (j < n && j - start > 1) {
                    // \s+(?!\S) leaves the final space attached to the next token
                    pieces.push_back(s.substr(start, j - start - 1));
                    i = j - 1;
                } else {
                    pieces.push_back(s.substr(start, j - start));
                    i = j;
                }
                continue;
            }

            // Fallback single byte
            pieces.push_back(s.substr(i, clen));
            i += clen;
        }
        return pieces;
    }

    void encode_piece(const std::string& piece, std::vector<int>& out) const {
        if (piece.empty()) return;
        std::vector<std::string> syms;
        syms.reserve(piece.size());
        for (unsigned char b : piece) syms.push_back(byte_to_utf8[b]);

        // Greedy BPE merge
        while (syms.size() > 1) {
            int best_rank = std::numeric_limits<int>::max();
            size_t best_idx = std::string::npos;
            for (size_t i = 0; i + 1 < syms.size(); ++i) {
                std::string k = syms[i] + "\x01" + syms[i + 1];
                auto it = pair_rank.find(k);
                if (it != pair_rank.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_idx = i;
                }
            }
            if (best_idx == std::string::npos) break;
            std::string merged = syms[best_idx] + syms[best_idx + 1];
            syms[best_idx] = std::move(merged);
            syms.erase(syms.begin() + (ptrdiff_t)best_idx + 1);
        }

        for (const auto& s : syms) {
            auto it = token_to_id.find(s);
            if (it != token_to_id.end()) {
                out.push_back(it->second);
            }
        }
    }

    std::vector<int> encode(const std::string& text) const {
        std::vector<int> out;
        size_t pos = 0;
        const size_t n = text.size();

        while (pos < n) {
            // Check for special token match at current pos (fast check: most start with '<')
            int matched_id = -1;
            size_t matched_len = 0;
            if (text[pos] == '<') {
                for (const auto& sp : special_tokens) {
                    if (pos + sp.first.size() <= n &&
                        memcmp(text.data() + pos, sp.first.data(), sp.first.size()) == 0) {
                        matched_id = sp.second;
                        matched_len = sp.first.size();
                        break;
                    }
                }
            }
            if (matched_id >= 0) {
                out.push_back(matched_id);
                pos += matched_len;
                continue;
            }

            // Scan until next '<' that starts a special token
            size_t next_spec = pos + 1;
            while (next_spec < n) {
                if (text[next_spec] == '<') {
                    bool found = false;
                    for (const auto& sp : special_tokens) {
                        if (next_spec + sp.first.size() <= n &&
                            memcmp(text.data() + next_spec, sp.first.data(), sp.first.size()) == 0) {
                            found = true;
                            break;
                        }
                    }
                    if (found) break;
                }
                ++next_spec;
            }

            auto pieces = pretokenize_qwen2(text.substr(pos, next_spec - pos));
            for (const auto& p : pieces) encode_piece(p, out);
            pos = next_spec;
        }
        return out;
    }

    std::string decode_token(int id, bool skip_special = false) const {
        if (id < 0 || id >= vocab_size) return "";
        if (is_special_id[id]) return skip_special ? "" : id_to_token[id];
        const std::string& tok = id_to_token[id];
        std::string raw;
        raw.reserve(tok.size());
        size_t i = 0;
        while (i < tok.size()) {
            uint32_t cp = 0;
            int clen = utf8_cp(tok, i, cp);
            std::string sub = tok.substr(i, clen);
            auto it = utf8_to_byte.find(sub);
            if (it != utf8_to_byte.end()) raw.push_back((char)it->second);
            else raw.append(sub);
            i += clen;
        }
        return raw;
    }

    std::string decode(const std::vector<int>& ids, bool skip_special = false) const {
        std::string out;
        for (int id : ids) out += decode_token(id, skip_special);
        return out;
    }

    // Build exact LocateAnything chat prompt token IDs:
    // <|im_start|>system\nYou are a helpful assistant.<|im_end|>\n
    // <|im_start|>user\n<image 1><img><IMG_CONTEXT>*N</img>{prompt}<|im_end|>\n
    // <|im_start|>assistant\n
    std::vector<int> build_chat_prompt(const std::string& prompt, int num_img_tokens) const {
        std::string prefix = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
                             "<|im_start|>user\n<image 1><img>";
        std::string suffix = "</img>" + prompt + "<|im_end|>\n<|im_start|>assistant\n";
        std::vector<int> ids = encode(prefix);
        ids.reserve(ids.size() + num_img_tokens + 64);
        for (int i = 0; i < num_img_tokens; ++i) ids.push_back(LocateAnythingTokenIDs::IMG_CONTEXT);
        auto suf_ids = encode(suffix);
        ids.insert(ids.end(), suf_ids.begin(), suf_ids.end());
        return ids;
    }
};
