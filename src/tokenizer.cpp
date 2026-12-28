#include "tokenizer.hpp"

using namespace std;

namespace tokenizer{

    Parser::Parser(arch::Metadata const& metadata){
      DEBUG_LOG("tokenizer:: initializing the parser");
      //
      pieces.reserve(64);
      
      // map: control-token -> ID
      vector<string>   const& tokens    = metadata.tokens;
      vector<uint32_t> const& token_type= metadata.token_type;

      for(uint32_t i= 0; i < tokens.size(); ++i){

        if (token_type[i] != 3 && token_type[i] != 4)
          continue;
        
        // to ascertain whether i must update the regex
        DEBUG_ERROR_CHECK(tokens[i][0] == '<' && 0 != match(tokens[i], 0), "tokenizer::Parser:: unexpected-format for control-control. i must update my regex for control-tokens");

        // map: control-token -> ID
        control_tokens.emplace(tokens[i], i);
      }
    }

    uint32_t Parser::match(string_view str, uint32_t i) const noexcept {
      /*
      desc: to check whether the string str matches the regex of a control-token

      args: i = the starting-index of str

      returns: if it matches ? index where the control-token ends : 0;
      */

      uint32_t n= str.size();
      uint32_t j= i+1;

      /*
      let, word= [a-z_]
      
      detect: r"<\|word\|>" ; '|' is the alternation-symbol in regex, thus i escape it

      e.g., <|im_end|>
      */
      if (j < n && str[j] == '|'){
        
        uint32_t w= ++j;
        
        // checks the text b/w "<|" & "|>"
        while( j < n && word(str[j]) )
          j++;

        // check: the text is not empty
        if (j == w)
          return 0;
        
        if (str[j] == '|' && j+1 < n && str[j+1] == '>')
          return j+2;
        else
          return 0;
      }

      /*
      detect r"</?word>"

      e.g., </?tool_call>
      */
      if (j < n && str[j] == '/')
        j++;

      uint32_t w= j;

      // checks the text b/w r"</?" & '>'
      while( j < n && word(str[j]) )
          j++;

      // check: the text is not empty
      if (j == w)
        return 0;
      
      if (j < n && str[j] == '>')
        return j+1;
      else
        return 0;
    }

    vector<Parser::Piece> const& Parser::split(string_view s) const noexcept {
        // desc: split the input string into pieces: of regular-text & control-tokens

        // reset before use
        pieces.clear();

        // segregate
        size_t start= 0, i= 0;
        while( i < s.size() ){

            // 1.a. jump to next occurence of '<'
            char const * p= static_cast<char const *>( memchr(s.data() + i, '<', s.size() - i) );
            // check: if '<' not found
            if (nullptr == p)
                break;
            
            // b.
            i= static_cast<size_t>(p - s.data());

            // 2. does it look like a control-token?
            size_t end= match(s, i);
            // move forth, if it is not
            if (0 == end){
                i++;
                continue;
            }

            // 3. is it a control-token, or an imitation?
            auto it= control_tokens.find( s.substr(i, end-i) );
            if (it == control_tokens.end()){
                i++;
                continue;
            }

            // 4.
            if (i > start)
                pieces.push_back({s.substr(start, i-start)});
            pieces.push_back(  {s.substr(i, end-i), true, it->second});

            i= start= end;
        }

        if (start < s.size())
            pieces.push_back({s.substr(start)});
        
        return pieces;
    }

    Chunker::Chunker(arch::Metadata const& metadata) :
        pattern(choose_regex(metadata)) // 1
    {
        /*
        desc:
            1. retrieve the [hardcoded] RegEx for this LLM ['s architecture]
            2. reserve memory for the member Chunker::chunks
            3. compile the RegEx
        */

        // 2
        chunks.reserve(metadata.context_length);
        
        // 3
        int error_code= 0;
        PCRE2_SIZE error_offset= 0;
        regex= pcre2_compile(
            reinterpret_cast<PCRE2_SPTR>(pattern.data()),
            pattern.length(),
            PCRE2_UTF | PCRE2_UCP, // expect a UTF-8 sequence | extend \p{L} & \p{N} beyond ASCII
            &error_code,
            &error_offset,
            nullptr
        );

        // error check
        if(!regex){
            PCRE2_UCHAR buffer[256];
            pcre2_get_error_message(error_code, buffer, sizeof(buffer));
            DEBUG_UNREACHABLE(format("PCRE2 compilation failed at offset {}: {}\n", error_offset, reinterpret_cast<const char*>(buffer)));
        }
    }

    Chunker::~Chunker(){
        pcre2_code_free(regex);
        //DEBUG_LOG("tokenizer::Chunker:: freed the PCRE2 RegEx");
    }

    string_view Chunker::choose_regex(arch::Metadata const& metadata) const noexcept {
        /*
        desc: retrieves a RegEx, using the LLM's metadata

        refer: RegEx taken from:
            1. https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen2/tokenization_qwen2.py
        */

        switch(metadata.arch){
            case arch::LLM_ARCH::QWEN2:
                return R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
            default:
                DEBUG_UNREACHABLE("tokenizer::Chunker: Unsupported architecture.\n");
        }
    }

    vector<string_view> const& Chunker::split(string_view input) const noexcept{
        // desc: split the input string into chunks, using the RegEx

        // 1. init

        /*
        clear the vector, before usage.
        
        detail: vector::clear() is O(1) 
            true == is_trivially_destructible_v<string_view>
            so std::vector::clear() is O(1)
        
            if chunks were vector<string>
                false == is_trivially_destructible_v<string>
                so std::vector::clear() is O(N)

        refer: https://en.cppreference.com/cpp/types/is_destructible
        */
        chunks.clear();

        // create a PCRE2 block to store results
        pcre2_match_data *match_data= pcre2_match_data_create_from_pattern(regex, nullptr);
        
        // tracks the current offset
        PCRE2_SIZE offset = 0;

        // 2. extract matches
        while(offset < input.length()){
            // match
            int return_code= pcre2_match(
                regex,
                reinterpret_cast<PCRE2_SPTR>(input.data()),
                input.length(),
                offset,     // current offset
                0,          // bitmask
                match_data, // stores matches
                nullptr     // match-context
            );

            // error-check: rc < 0 => error
            if (return_code < 0){
                /*
                handles unmatched bytes.
                if no pattern matches at offset,
                1. store that (single) byte as a chunk
                2. then resume scanning
                */
                chunks.push_back(input.substr(offset, 1));
                offset++;
                continue;
            }

            // returns a pointer to the array of [byte-]offsets
            PCRE2_SIZE *ovector= pcre2_get_ovector_pointer(match_data);
            // indices where this match starts & ends
            PCRE2_SIZE
                start= ovector[0],
                end  = ovector[1];

            // error check: this match consumed 0 bytes; increment offset to prevent an infinite-loop
            // this can occur if '' is part of the RegEx
            if(start == end){
                chunks.push_back(input.substr(start, 1));
                offset++;
            }
            // store the match
            else{
                chunks.push_back(input.substr(start, end-start));
                offset= end;
            }
        }

        // free the block
        pcre2_match_data_free(match_data);
        
        return chunks;
    }

    ByteToUnicode::ByteToUnicode(arch::Metadata const& metadata){
        /*
        desc: 
        1. reserves memory for the members ByteToUnicode::str_*
        2. creates an invertible mapping, from every 8-bit character (\in [0, 255]) onto a specific Unicode codepoint \in [0, 323]
        
        refer: https://github.com/openai/gpt-2/blob/master/src/encoder.py
        */

        // 1. reserve memory;
        str_encoded.reserve(metadata.context_length * 8);
        str_decoded.reserve(256);

        // 2
        // to track 8-bit characters which map to themselves
        array<bool, 256> retain{};

        // pre-specified; view reference
        for(int b= 0x21; b <= 0x7E; ++b) retain[b]= true;
        for(int b= 0xA1; b <= 0xAC; ++b) retain[b]= true;
        for(int b= 0xAE; b <= 0xFF; ++b) retain[b]= true;

        // a. map: byte -> char16_t
        char16_t next_codepoint= 255;
        for(int b= 0; b < 256; ++b){
            if (retain[b])
                table[b]= static_cast<char16_t>(b);
            else // map un-retained values (\in [0, 255]) onto integers \in [256, 323]
                table[b]= ++next_codepoint;
        }
        DEBUG_ERROR_CHECK(next_codepoint == 323, "# of Unicode codepoints != 324");

        // b.i Default-initialize the inverse_table, so that all ASCII characters map to themsolves;
        for(int i = 0; i < 256; ++i)
            inverse_table[i] = i;

        // b.ii. map: char16_t -> byte; Now, Unicode codepoints \in [256, 323] also map to [the un-retained] ASCII characters
        for(int b= 0; b < 256; ++b)
            if (!retain[b])
                inverse_table[ table[b] ]= b;
    }

    void ByteToUnicode::append_utf8(string& str, char16_t cp) const noexcept {
        /*
        desc: encode the input [2-byte] Unicode codepoint 'cp' into a {1, 2}-byte UTF-8 sequence
        & append it to 'str'.
        - The UTF-8 sequence can contain only 1 or 2 bytes, since Unicode codepoint \in [0, 323].
        refer: https://stackoverflow.com/questions/6338944/if-utf-8-is-an-8-bit-encoding-why-does-it-need-1-4-bytes
        */
        if (cp <= 0x7F) [[likely]] // ASCII values \in [0, 127]
            str.push_back( static_cast<char>(cp) );
        else if (cp <= 0x7FF){     // [128, 323]
            str.push_back( static_cast<char>(0xC0 | (cp >> 6)) );   // MSB: upper 5 bits
            str.push_back( static_cast<char>(0x80 | (cp & 0x3F)) ); // LSB: lower 6 bits
        }
        else
            DEBUG_UNREACHABLE("tokenizer::ByteToUnicode: Encoder: .map() failed, since codepoint is out of expected range");
    }
    
    string_view ByteToUnicode::encode(string_view byte_stream) const noexcept {
        /*
        desc: map: utf-8 sequence == bytes -> Unicode codepoints -> utf-8 sequence

        detail: map: 1-byte char -> 2-byte Unicode codepoint -> {1, 2}-byte utf-8 sequence

        objective of the first mapping: A byte-stream can include "problematic" bytes as characters, e.g., null 0x00, space 0x20 (which is a delimiter in 'tokenizer.ggml.merges'), etc.
        By mapping each byte to a non-problematic & printable Unicode codepoint, the tokenizer can guarantee that bytes are not lost.

        e.g.,
            Input : My name is Suchet Bhalla.\n
            Output: MyĠnameĠisĠSuchetĠBhalla.Ċ

        objective of the second mapping: encode the input [2-byte] Unicode codepoint 'cp' into a {1, 2}-byte UTF-8 sequence
        
        output: stores the [output] sequence in ByteToUnicode::str_encoded.

        detail: The OUTPUT utf-8 sequence can contain only 1 or 2 bytes, since Unicode codepoint \in [0, 323].
        refer: https://stackoverflow.com/questions/6338944/if-utf-8-is-an-8-bit-encoding-why-does-it-need-1-4-bytes
        */

        // set worst-case size; does not alter capacity
        str_encoded.resize(byte_stream.size() * 2);

        // i is used to track the final-size of str_encoded
        uint32_t i= 0;
        for(unsigned char b : byte_stream){
            // map: byte -> 2 byte Unicode codepoint
            const char16_t cp= map(b);

            // map: 2 byte Unicode codepoint -> {1, 2} byte UTF-8 sequence

            if (cp <= 0x7F) [[likely]] // ASCII values \in [0, 127]
                str_encoded[i++]  = static_cast<char>(cp);
            else if (cp <= 0x7FF){     // codepoint    \in [128, 323]
                str_encoded[i++]= static_cast<char>(0xC0 | (cp >> 6));   // MSB: upper 5 bits
                str_encoded[i++]= static_cast<char>(0x80 | (cp & 0x3F)); // LSB: lower 6 bits
            }
            else
                DEBUG_UNREACHABLE("tokenizer::ByteToUnicode::encode(): .map() failed, since codepoint is out of expected range");
        }

        // shrink to the exact output-size in O(1)
        str_encoded.resize(i);

        return str_encoded;
    }

    string_view ByteToUnicode::decode(string_view sequence_utf8) const noexcept {
        /*
        desc  : map: utf-8 sequence ->  Unicode codepoints -> bytes == utf-8 sequence
        detail: map: {1, 2}-byte UTF-8 sequence -> 2-byte Unicode codepoint -> 1-byte char
        */

        // set worst-case size; does not alter capacity
        str_decoded.resize(sequence_utf8.size());

        // j is used to track the actual output-length
        uint32_t j= 0;
        for(uint32_t i= 0, n= sequence_utf8.size(); i < n; ++i){
            
            const unsigned char b= sequence_utf8[i];

            if ( (b & 0x80) == 0x00 )       // UTF-8 symbol with 1 byte: 0xxx xxxx
                str_decoded[j++]= inverse_map(b);
            else if ( (b & 0xE0) == 0xC0 ){ // UTF-8 symbol with 2 bytes: 110x xxxx 10xx xxxx
                // bound check: there must exist a subsequent-byte, akin to 10xx xxxx
                if (++i >= n || (sequence_utf8[i] & 0xC0) != 0x80)
                    DEBUG_UNREACHABLE("tokenizer::ByteToUnicode: Decoder: Invalid UTF-8 sequence. Expected 1 more [continuation-]byte to recreate the UTF-8 symbol.\n");
                // else
                char16_t
                    msb= static_cast<char16_t>(b & 0x1F) << 6,
                    lsb= static_cast<unsigned char>(sequence_utf8[i]) & 0x3F;
                str_decoded[j++]= inverse_map( msb | lsb );
            }
            else
                DEBUG_UNREACHABLE("tokenizer::ByteToUnicode: Decoder: UTF-8 symbol > 2 bytes; it is out of the expected range i.e., [1, 2]");
        }

        // shrink to the exact output-length, in O(1)
        str_decoded.resize(j);

        return str_decoded;
    }

    /*
    requirement: that the chunker be constructed in-place

    context: automatic destruction of the rvalue Chunker(), would invoke ~Chunker() freeing 'regex',
    thus chunker.regex would point to an invalid-address.
    - This is called a "shallow copy".

    solution: copy elision (C++17 onwards) ensures that chunker is constructed in-place,
    as opposed to creating a temporary rvalue then moving it to chunker.
    */
    Tokenizer::Tokenizer(const arch::Metadata& metadata) :
        tokens(metadata.tokens),
        merges(metadata.merges),

        parser(Parser(      metadata)),
        chunker(Chunker(    metadata)),
        codec(ByteToUnicode(metadata)),

        token2id(    build_token2id(metadata.tokens)),
        codepoint2id(build_codepoint2id(codec, token2id)),
        pair2merge(  build_pair2merge(metadata.merges))
    {
        // reserve memory
        // tokenizer
        output.reserve(metadata.context_length);
        //cache.reserve(N_CACHE);
        
        // bpe
        cache_bpe.reserve(MAX_NCACHE_BPE);
        tokens_bpe.reserve( 256);
        prev.reserve(256);
        next.reserve(256);

        DEBUG_LOG("Created instance of Tokenizer");
    }

    Tokenizer::~Tokenizer(){}

    array<uint32_t, 324> Tokenizer::build_codepoint2id(ByteToUnicode const& codec, Token2ID const& token2id) const noexcept{
        /*
        desc  : constructs Tokenizer::codepoint2id, which aids BPE
        detail: map: 1-byte char -> 2-byte codepoint -> {1, 2}-byte utf-8 sequence -> token ID
        */

        // init; NO_TOKEN \implies that this codepoint does not map to a token ID
        array<uint32_t, 324> codepoint2id;
        codepoint2id.fill(NO_TOKEN);
        
        // main
        string s;
        s.reserve(2); // worst case size

        for(uint32_t b= 0; b < 256; ++b){
            const char16_t cp= codec.map(b);
            
            // map: 2-byte codepoint -> {1, 2} byte utf-8 sequence
            s.clear();
            codec.append_utf8(s, cp);

            if (s.empty())
                continue;

            // map: {1, 2} byte utf-8 sequence -> token ID
            
            auto it= token2id.find(s);
            DEBUG_ERROR_CHECK(it != token2id.end(), format("tokenizer:: base-token '{}' missing from metadata.tokens", s));

            codepoint2id[cp]= it->second;
        }

        return codepoint2id;
    }

    Tokenizer::Pair2Merge Tokenizer::build_pair2merge(vector<string> const& merges) const noexcept {
        // desc: build the map, from pairs of token IDs in merges -> rank, token ID of the merge
        DEBUG_LOG("tokenizer:: building the map, from pairs of token IDs in merges -> rank, token ID of the merge");
        // init
        Pair2Merge pair2merge;
        pair2merge.reserve(merges.size());

        // build
        string _merge_;
        for(uint32_t rank= 0, n= merges.size(); rank < n; ++rank){
            
            // 1. read a "merge"
            string_view merge= merges[rank];

            // each pair is separated by 1 whitespace
            size_t separator= merge.find(' ');
            DEBUG_ERROR_CHECK(
                separator != string::npos,
                format("tokenizer:: malformed 'merge' at index: {}/{}. It lacks the whitespace, which separates 2 tokens.", rank, n)
            );

            // 2. insert
            string_view left = merge.substr(0, separator);
            string_view right= merge.substr(separator + 1);
            
            // a. build the merge i.e., format("{}{}", left, right), i.e., remove the whitspace
            _merge_.assign(left);
            _merge_.append(right);

            // error-check
            auto
                lt= token2id.find(left), 
                rt= token2id.find(right),
                mt= token2id.find(_merge_);
            
            DEBUG_ERROR_CHECK(
                lt != token2id.end() &&
                rt != token2id.end() &&
                mt != token2id.end(),
                format("tokenizer:: malformed 'merge' at index: {}/{}. It refers to a token \\notin metadata.tokens.", rank, n)
            );

            // b. insert
            auto [itr, inserted]= pair2merge.emplace(
                pack_pair(lt->second, rt->second),  // uint64_t key = {uint32_t i, uint32_t j}
                RankMerge{rank, mt->second}
            );
            DEBUG_ERROR_CHECK(inserted, format("tokenizer:: duplicate merge at index: {}/{}.", rank, n));
        }

        return pair2merge;
    }

    Tokenizer::Token2ID Tokenizer::build_token2id(vector<string> const& tokens) const noexcept {
        // desc: build the map from token -> id
        Token2ID token2id;
        token2id.reserve(tokens.size());
        for(uint32_t i= 0, n= tokens.size(); i < n; ++i){
            auto [itr, inserted]= token2id.emplace(tokens[i], i);
            DEBUG_ERROR_CHECK(inserted, format("tokenizer:: duplicate token at index: {}/{}", i, n));
        }
        return token2id;
    }

    Tokenizer::RankMerge const* Tokenizer::find(uint64_t k) const noexcept {
        auto   it  = pair2merge.find(k);
        return it == pair2merge.end() ? nullptr : &it->second;
    }

    vector<uint32_t> Tokenizer::bpe(string_view word) const noexcept {
        /*
        desc       : perform Byte Pair Encoding
        expectation: that 'word' is a valid UTF-8 sequence
        */

        /*
        1. map: byte -> token ID
        analogue: "qwerty" -> {'q', 'w', 'e', 'r', 't', 'y'} 
        */

        // worst case size
        tokens_bpe.resize(word.size());

        uint32_t j= 0;
        for(uint32_t i= 0, n= word.size(); i < n; ++i){
            // read 1 byte
            const unsigned char c= word[i];

            // map: byte -> 2 byte Unicode point
            char16_t cp;
            // UTF-8 symbol with 1 byte: 0xxx xxxx
            if ( (c & 0x80) == 0x00 )
                cp= c;
            // UTF-8 symbol with 2 bytes: 110x xxxx 10xx xxxx
            else if ( (c & 0xE0) == 0xC0 ){
                // error check
                if (++i >= n || (word[i] & 0xC0) != 0x80)
                    DEBUG_UNREACHABLE("tokenizer::Tokenizer::bpe(): Invalid 2-byte UTF-8 symbol");
                //
                const char16_t
                    msb= static_cast<char16_t>(c & 0x1F) << 6,
                    lsb= static_cast<unsigned char>(word[i]) & 0x3F;
                cp= msb | lsb;
            }
            else
                DEBUG_UNREACHABLE("tokenizer::Tokenizer::bpe(): Did not expect a UTF-8 symbol with > 2 bytes");
            
            // map: codepoint -> token ID
            tokens_bpe[j++]= codepoint2id[cp];
        }

        // shrink to exact size
        tokens_bpe.resize(j);
        
        // 2. BPE

        const uint32_t n= tokens_bpe.size();
        
        // edge case
        if (n < 2)
            return tokens_bpe;
        //else
        
        // for the [token at] index i, which indices precede & succeed it
        prev.resize(n);
        next.resize(n);
        for(uint32_t i= 0; i < n; ++i){
            prev[i]= i-1; // -1 == UINT32_MAX => nothing precedes it
            next[i]= i+1;
        }
        next[n-1]= -1;    // -1 == UINT32_MAX => nothing suceeds it

        // to detect the token-pair with the best-rank, in O(1)
        MinHeap min_heap;

        // lambda: to push a tuple onto this min_heap
        auto push= [&](uint32_t i){
            
            uint32_t j= next[i];

            // is 'i' the last index in 'symbols'?
            if (j == -1) // -1 == UINT32_MAX
                return;
            
            // does this token-pair exist in 'merges'
            if (RankMerge const* rm= find( pack_pair(tokens_bpe[i], tokens_bpe[j]) ))
                min_heap.push(
                    {
                        i, j,                         // indices
                        tokens_bpe[i], tokens_bpe[j], // token IDs
                        rm->rank, rm->merge           // (rank, token ID of their merge)
                    }
                );
        };

        // insert all pairs onto the min_heap
        for(uint32_t i= 0; i < n-1; ++i)
            push(i);

        // bpe
        while(!min_heap.empty()){
            // O(1)
            const TupleHeap e= min_heap.top();
            // O(log(n))
            min_heap.pop();

            // check: is this pair stale i.e., was either token merged away?
            if (tokens_bpe[e.i] != e.tid_i || tokens_bpe[e.j] != e.tid_j)
                continue;

            // demarcate as used
            tokens_bpe[e.i]= e.merge; // update with their merge's token ID
            tokens_bpe[e.j]= -1;      // == UINT32_MAX

            // update next & prev
            const uint32_t k= next[e.j];
            next[e.i]= k;
            if (-1 != k)
                prev[k]= e.i;

            // push
            push(e.i);
            if (-1 != prev[e.i])
                push(prev[e.i]);
        }

        // store
        vector<uint32_t> tokens;
        
        for(uint32_t i= 0; i != -1; i= next[i])
            tokens.push_back( tokens_bpe[i] );

        return tokens;
    }

    void Tokenizer::validate_utf8(string_view stream) const noexcept{
        // desc.: to validate that the input is a UTF-8 sequence, which atmost 2 bytes per symbol; used in BPE

        for(int i= 0, n= stream.size(); i < n; ++i){
            unsigned char c= stream[i];

            // UTF-8 symbol with 1 byte: 0xxx xxxx
            if ( (c & 0x80) == 0x00 ) {}
            // UTF-8 symbol with 2 bytes: 110x xxxx 10xx xxxx
            else if ( (c & 0xE0) == 0xC0 ){
                // error check
                if (++i >= n || (stream[i] & 0xC0) != 0x80)
                    DEBUG_UNREACHABLE("tokenizer::BPE: Invalid UTF-8 sequence. Expected 1 more [continuation-]byte to recreate the UTF-8 symbol");
            }
            else
                DEBUG_UNREACHABLE("tokenizer::BPE: Unexpected UTF-8 sequence. Expected a symbol with atmost 2 bytes.");
        }
    }

    vector<uint32_t> const& Tokenizer::tokenize_with_bpe(string_view word) const noexcept {
        // desc: tokenize the word using BPE

        // 1. check the cache
        auto it= cache_bpe.find(word);
        if (it != cache_bpe.end())
            return it->second;
        // the word \notin the cache. 

        // error check
        //validate_utf8(word);
        
        // 2. is the cache full? then clear it
        if (cache_bpe.size() >= MAX_NCACHE_BPE)
            cache_bpe.clear();

        // 3. tokenize via BPE & encash
        // string(), as the key must outlive the word (which is a view)
        return cache_bpe.emplace(string(word), bpe(word)).first->second;
    }

    vector<uint32_t> const& Tokenizer::tokenize(string_view str, bool parse_control_tokens) const noexcept {
        /*
        desc:
        Given an input-string 'str', which is a valid UTF-8 sequence
        0. segregate it: into pieces of regular-text & control-tokens
        1. chunk each [regular-] text using the chunker
        2. encode: treat each chunk as a stream of bytes, then map: each byte -> 2-byte Unicode codepoint -> {1, 2}-byte UTF-8 sequence
        3. map: token-> id
        - uses BPE if required

        args:
            - str : input string
            - parse_control_tokens : flag, used to treat control-tokens are regular-text (i.e., token_type 1)
        */

        // init
        output.clear();

        // 0. segregate
        const vector<Parser::Piece> pieces= parse_control_tokens ? parser.split(str) : vector<Parser::Piece> {Parser::Piece{str}};

        for(Parser::Piece const& piece : pieces){

            // if this piece of text is a control-token, store the token ID
            if (piece.control){
                output.push_back(piece.token_id);
                continue;
            }
            // else

            // 1. chunking
            const vector<string_view> chunks= chunker.split(piece.text);

            // tokenize
            for(string_view c : chunks){
                // 2. encode the chunk
                string_view chunk= codec.encode(c);
                // 3. map: chunk -> token(s); aka tokenize
                auto it  = token2id.find(chunk);
                if ( it != token2id.end())
                    output.push_back(it->second);
                else{
                    const vector<uint32_t> ids= tokenize_with_bpe(chunk);
                    output.insert(output.end(), ids.begin(), ids.end());
                }
            }
        }
        
        return output;
    }

    string Tokenizer::detokenize(const vector<uint32_t>& token_ids) const noexcept {
        // desc: map: token_id [-> token == UTF-8 sequence ->  Unicode codepoints] -> bytes 
        string decoded;
        decoded.reserve(token_ids.size() * 5); // worst case size

        for(uint32_t i : token_ids)
            decoded+= codec.decode(tokens[i]);

        return decoded;
    }

    string_view Tokenizer::detokenize(uint32_t const& token_id) const noexcept {
        return codec.decode(tokens[token_id]);
    }
}
