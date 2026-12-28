#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>

#include <bit>
#include <array>
#include <queue>
#include <format>
#include <string>
#include <vector>
#include <cassert>
#include <cstdint>
#include <utility>
#include <iostream>
#include <optional>
#include <algorithm>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include "architecture.hpp"

using namespace std;

namespace tokenizer{

  struct Parser{
    /*
    desc: segregates an input-text into disjoint pieces [of text], where a piece is:
    - either normal-text (type 1)
    - or control-tokens (types 3, 4)

    {1, 3, 4, 5} = {normal, control, user-defined, unused}

    refer: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md?plain=1
    */
    
    // namespace
    // a. class declarations
    struct Piece{
      string_view text;
      // if it is a control-token, then i store the token ID
      bool control{false};
      uint32_t token_id{UINT32_MAX};
    };

    struct HasherString{
      // enables heterogeneous-lookup, specifically using string_view rather than string (which would create a transient-object, causing an avoidable delay)
      using is_transparent= void;
      size_t operator()(string_view s) const noexcept{
        return hash<string_view>{}(s);
      }
    };

    // members

    /*
    a vector to store the output
    
    utility: i created a member to avoid runtime mallocs; memory is reserved upon instantiation

    this creates 2 constraints: 
    - sequential execution: its data must be consumed, before the next call to Parser::split
    - single-threaded     : only 1 thread may uses this instance
      - todo: rather than a member, make it a thread_local variable, which is global within this namespace
    */
    mutable vector<Piece> pieces;
    // map: control-token -> ID
    unordered_map<string, uint32_t, HasherString, equal_to<>> control_tokens;

    // methods
    Parser(arch::Metadata const& metadata);

    vector<Piece> const& split(string_view s) const noexcept;
    uint32_t match(string_view str, uint32_t i) const noexcept;

    inline bool word(char c) const noexcept {
      return ('a' <= c && c <= 'z') || c == '_';
    }
  };

  class Chunker{
    /*
    desc: used to split text into chunks, using the RegEx
    */

    const string_view pattern;
    pcre2_code * regex;

    string_view choose_regex(arch::Metadata const& metadata) const noexcept;

    public:
    
    /*
    a vector to store the matched chunks
    
    utility: i created a member to avoid runtime mallocs; memory is reserved upon instantiation

    this creates 2 constraints: 
    - sequential execution: its data must be consumed, before the next call to Chunker::split
    - single-threaded     : only 1 thread may uses this instance
      - todo: rather than a member, make it a thread_local variable, which is global within this namespace
    */
    mutable vector<string_view> chunks;

    Chunker(arch::Metadata const& metadata);
    ~Chunker();

    vector<string_view> const& split(string_view) const noexcept;
  };

  class ByteToUnicode{
    /*
    desc: map: utf-8 sequence == bytes <-> Unicode codepoints <-> utf-8 sequence

    objective: given a steam of bytes, map each byte to a [2 byte] Unicode codepoint
    
    reason: A stream can include "problematic" bytes as characters, e.g., null 0x00, space 0x20 (which is a delimiter in 'tokenizer.ggml.merges'), etc.
    By mapping each byte to a non-problematic & printable Unicode codepoint, the tokenizer can guarantee that bytes are not lost.
    */

    array<char16_t, 256> table;              // map: byte -> 2-byte Unicode codepoint
    array<unsigned char, 324> inverse_table; // map: 2-byte Unicode codepoint -> byte

    public:

    /*
    to store the encoded & decoded strings

    utility: i created members to avoid runtime mallocs; memory is reserved upon instantiation

    this creates 2 constraints: 
    - sequential execution: their data must be consumed, before the next [corresponding-] call [is made]
    - single-threaded     : only 1 thread may uses this instance
      - todo: rather than members, make these thread_local variables, which are global within this namespace
    */
    mutable string str_encoded, str_decoded;

    ByteToUnicode(arch::Metadata const& metadata);

    void append_utf8(string& str, char16_t cp) const noexcept;
    string_view encode(string_view) const noexcept;
    string_view decode(string_view) const noexcept;

    // inline methods; methods defined in the header file are implicitly inline
    char16_t map(uint8_t byte) const noexcept {
        // desc: map: byte -> a Unicode codepoint (\in [0, 323])
        return table[byte];
    }

    unsigned char inverse_map(char16_t ch) const noexcept {
        // desc: map: a Unicode codepoint (\in [0, 323]) -> byte
        return inverse_table[ch];
    }
  };

  class Tokenizer{
    public:
    // namespace
    // 1. MinHeap: for fast retrieval in BPE
    struct TupleHeap{
      /*
      (i, j): a tuple of adjacent indices
      tid_* : tokens IDs; used to check whether the tuple (i, j) is stale
      rank  : the rank of their merge
      merge : token ID of their merge
      */
      uint32_t i, j;
      uint32_t tid_i, tid_j;
      uint32_t rank, merge;
    };

    struct ComparatorHeap{
      /*
      desc: comparator, for the heap

      smaller rank on top; upon tie, smaller index at top
      */
      bool operator()(TupleHeap const& a, TupleHeap const& b) const noexcept{
        return a.rank != b.rank ? a.rank > b.rank : a.i > b.i;
      }
    };

    using MinHeap= priority_queue<TupleHeap, vector<TupleHeap>, ComparatorHeap>;
    
    // 2. Cache to aid BPE
    struct HasherString{
      /*
      name  : heterogeneous-lookup marker
      desc  : Functor to enable an unordered_map<string> to accept 'string_view' in .find()
      detail: to permit usage of types compatible to string, such as string_view & const char*
      consequentlty, .find() is not restricted to accepting 'string', which would
      convert string_view to string, causing a transient heap-allocation i.e., a preventable delay
      */
      using is_transparent= void;

      size_t operator()(string_view txt) const noexcept{
        return hash<string_view>{}(txt);
      }
    };

    /*
    map           : {string, string_view, char*} -> {uint32_t, vector<uint32_t}
    Custom hasher : HasherString
    equal_to<>    : enables direct-comparixion b/w string & {string_view, char const*}
    */
    using CacheBPE= unordered_map<string, vector<uint32_t>, HasherString, equal_to<>>;
    using Token2ID= unordered_map<string,        uint32_t,  HasherString, equal_to<>>;

    // 3. hash-map to enable BPE
    uint64_t pack_pair(uint32_t i, uint32_t j) const noexcept {
      /*
      desc: uint64_t pair = {uint32_t i, uint32_t j} 
        
      {i, j} != {j, i} \forall i != j

      i.e., packing is a non-commutative operation; this property enables hashing in the functor HasherPairTokens
      */
      return static_cast<uint64_t>(i) << 32 | j;
    }

    struct RankMerge{
      uint32_t rank, merge;
    };

    struct HasherPairTokens{
      // refer: https://github.com/google/cityhash/blob/master/src/city.cc

      // derived from the fractional part of the golden ratio
      static constexpr uint64_t k= 0x9e3779b97f4a7c15ULL;

      size_t operator()(uint64_t pair) const noexcept{
        uint64_t x= k * pair;
        return static_cast<size_t>(x ^ x >> 32);
      }
    };

    // map: {(uint32_t) token ID 1, (uint32_t) token ID 2} -> RankMerge
    using Pair2Merge= unordered_map<uint64_t, RankMerge, HasherPairTokens>;
    
    // 4. 
    // size of the cache, used to aid BPE
    static constexpr uint32_t MAX_NCACHE_BPE = 2048;
    // sentinel; used in codepoint2id, to denote that a codepoint does not map to a token
    static constexpr uint32_t NO_TOKEN= -1; // == UINT32_MAX;
    
    //member
    const Parser parser;
    const Chunker chunker;
    const ByteToUnicode codec;

    private:
    
    // members

    // references to the LLM's metadata
    vector<string> const& tokens;
    vector<string> const& merges;

    // hash maps
    const Token2ID token2id;
    const Pair2Merge pair2merge;
    mutable CacheBPE cache_bpe; // todo: convert to LRU cache

    // to aid BPE
    const array<uint32_t, 324> codepoint2id;
    mutable vector<uint32_t> prev, next, tokens_bpe;

    // methods used in the constructor's initializer-list
    array<uint32_t, 324> build_codepoint2id(ByteToUnicode const& codec, Token2ID const& token2id) const noexcept;
    Pair2Merge           build_pair2merge(vector<string> const& merges) const noexcept;
    Token2ID             build_token2id(  vector<string> const& tokens) const noexcept;

    // methods
    // map: {(uint32_t) token ID 1, (uint32_t) token ID 2} -> RankMerge
    RankMerge const* find(uint64_t k) const noexcept;

    // byte-pair encoding
    vector<uint32_t> bpe(string_view word) const noexcept;
    vector<uint32_t> const& tokenize_with_bpe(string_view word) const noexcept;
    // to validate that the input is a UTF-8 sequence, which atmost 2 bytes per symbol; used in BPE
    void validate_utf8(string_view stream) const noexcept;

    public:

    /*
    stores the output-tokens

    utility: i created this member to avoid runtime mallocs; memory is reserved upon instantiation

    this creates 2 constraints: 
    - sequential execution: its data must be consumed, before the next call to Tokenize::tokenize()
    - single-threaded     : only 1 thread may uses this instance
      - todo: rather than a member, make it a thread_local variable, which is global within this namespace
    */
    mutable vector<uint32_t> output;

    Tokenizer(arch::Metadata const& metadata);
    ~Tokenizer();

    // map: string (i.e., the user's prompt) -> chunks -> tokens (used by the LLM for autoregressive inference)
    vector<uint32_t> const& tokenize(string_view str, bool parse_control_tokens= true) const noexcept;
    // map: tokens -> chunks -> strings
    string         detokenize(vector<uint32_t> const& token_ids) const noexcept;
    string_view    detokenize(uint32_t const& token_id) const noexcept;
  };
}
