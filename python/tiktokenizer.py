# modules
import pathlib
import tiktoken
import regex as re
from gguf_reader import GGUFReader

# definitions
# class
class Tokenizer:
    """
    desc : to tokenize (detokenize) the input-string (token IDs)
    refer:
        1. https://sebastianraschka.com/blog/2025/bpe-from-scratch.html
        2. https://github.com/openai/gpt-2/blob/master/src/encoder.py
        3. https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
    """
    
    def __init__(self, regex_ptrn : str,  tokens : list[str], special_tokens : list[str], merges : list[str]):
        
        # create RegEx to extract special tokens from an input string [encoded in UTF-8]
        self.ptrn= re.compile("(" + '|'.join(special_tokens) + ")")
        
        # to split an input string encoded in UTF-8, into chunks; precedes tokenization
        self.split_pattern= re.compile(regex_ptrn)
        
        # create map: [UTF-8] character -> 8-bit unsigned character(s); precedes BPE
        self.byte_encoder= self.bytes_to_unicode()        
        # error check
        assert set(self.byte_encoder.values()) == set(char for token in tokens for char in list(token)), "The alphabet of 'tokens' differs from 'byte_encoder'"
        # create map: 8-bit unsigned character(s) -> [UTF-8] character
        self.byte_decoder= {v : k for k, v in self.byte_encoder.items()}
        
        # Merges for BPE
        self.pairs2rank  = {pair : rank for rank, pair in enumerate(merges)}
        
        # create 2 maps:
        # 1. map: token -> id
        # 2. map: id    -> token
        self.id2token= tokens
        self.token2id= {token : idx  for idx, token in enumerate(tokens)}
        
    def bytes_to_unicode(self):
        """desc: create an 8-bit alphabet"""
        Bytes=  list(range(ord('!'), ord('~')+1)) +\
                list(range(ord('¡'), ord('¬')+1)) +\
                list(range(ord('®'), ord('ÿ')+1))

        characters= Bytes[:]

        n= 0
        for b in range(256):
            if b not in Bytes:
                Bytes.append(b)
                characters.append(256+n)
                n+=1

        characters= [chr(i) for i in characters]
        return dict(zip(Bytes, characters))
    
    # encoding
    def encode(self, word : str) -> str:
        """
        desc: map: UTF-8 word -> bytes -> 8-bit characters
            - len(output) >= len(input)
        refer: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
        """
        return "".join([self.byte_encoder[b] for b in bytes(word, encoding= "utf-8")] )
            
    def tokenize(self, txt : str, remove_special_tokens= True) -> list[int]:
        """desc: map: string -> chunks -> tokens -> token IDs"""
        token_ids= []
        # 1. map: special token -> token ID
        if remove_special_tokens:
            # use RegEx to detect special-tokens
            start_idx= 0
            for match in re.finditer(self.ptrn, txt):
                prefix= txt[start_idx:match.start()]
                # recursive call to this function
                token_ids.extend(self.tokenize(prefix, False))
                # map: special_token -> uint32_t
                token_ids.append(self.token2id[match.group(0)])
                # update 'start_idx'
                start_idx= match.end()
            
            # next, tokenize the remaining-substring
            txt= txt[start_idx:]
            
        # else
        # 2. chunk, then map: utf-8 word -> stream of 8-bit characters
        chunks= [self.encode(chunk) for chunk in re.findall(self.split_pattern, txt)]
        
        # 3. map: chunk -> token -> token ID 
        for chunk in chunks:    
            # is this chunk a token?
            if chunk in self.token2id:
                token_ids.append(self.token2id[chunk])
            # else: use BPE to tokenize it
            else:
                token_ids.extend(self.tokenize_with_bpe(chunk))
                
        return token_ids
                
    def tokenize_with_bpe(self, word : str) -> list[int]:
        """desc: utilize Byte Pair Encoding to tokenize the input chunk"""
        
        # map: str -> characters
        symbols= list(word)
        
        # bpe
        while True:

            # create pairs
            pairs= list(zip(symbols[:-1], symbols[1:]))
            
            # termination clause: if no more pairs exist
            if not pairs:
                break
            
            # O(N): find the pair with lowest rank (i is lower than i+1 where i \in Z^+)
            bigram= min(pairs, key= lambda pair: self.pairs2rank.get(f"{pair[0]} {pair[1]}", float("inf")))
            
            # termination clause: could not merge the [remaining-]symbols [further]
            if self.pairs2rank.get(f"{bigram[0]} {bigram[1]}") is None:
                break
            
            # merge all occurences of the best-pair in this list of symbols
            new_symbols= []
            i, n = 0, len(symbols)
            # O(N)
            while i < n:
                if symbols[i] == bigram[0] and i < n-1 and symbols[i+1] == bigram[1]:
                    new_symbols.append(bigram[0] + bigram[1])
                    i+=2
                else:
                    new_symbols.append(symbols[i])
                    i+=1
            
            # update list
            symbols= new_symbols
            
            # termination clause: there remains only 1 symbol
            if 1 == len(symbols):
                break
        
        # map: tokens -> IDs   
        return [self.token2id[sym] for sym in symbols]
    
    # decoding
    def detokenize(self, token_ids : list[int]) -> list[str]:
        """map: token ID -> token"""
        return [self.id2token[i] for i in token_ids]
    
    def decode(self, words : list[str]) -> str:
        """desc: map: 8-bit characters -> bytes -> UTF-8 word"""
        return bytearray([self.byte_decoder[ch] for word in words for ch in word]).decode("utf-8")
    
## function
def pip_install(module : str):
    # error check
    assert isinstance(module, str)
    
    import sys
    import subprocess

    x= subprocess.run(f"{sys.executable} -m pip install {module}", capture_output= True, text= True)
    if x.returncode != 0:
        print("Error:", x.stdout.strip())
    else:
        print("Install successful")
        
# main
if __name__ == "__main__":
    # init
    # read the .gguf file
    fpath= pathlib.Path(input("Enter fpath: "))
    with GGUFReader(fpath) as f:
        print(f)
        metadata= f.read_metadata()
    assert metadata is not None, "Failed to read metadata from the .gguf file"

    merges= metadata['metadata']["tokenizer.ggml.merges"]
    print("len(set(merges)):", len(merges))

    tokens= metadata['metadata']["tokenizer.ggml.tokens"]
    print("len(set(tokens)):", len(tokens))

    token_type= metadata['metadata']["tokenizer.ggml.token_type"]
    print("set(token_type):", set(token_type))

    assert len(tokens) == len(token_type)

        
    # Load the RegEx used in "cl100k_base" encoding
    regex_ptrn = tiktoken.get_encoding("cl100k_base")._pat_str

    print("RegEx, used to split a string encoded in UTF-8:", regex_ptrn)

    # instantiate the tokenizer
    special_tokens= [tokens[i] for i, v in enumerate(token_type) if v != 1]
    tokenizer= Tokenizer(regex_ptrn, tokens, special_tokens, merges)

    input_txt= "Hello, こんにちは, 안녕하세요, 你好.\n505 is the closing track on Arctic Monkeys' second studio album\n"
    print("\nInput text: ", input_txt)

    token_ids= tokenizer.tokenize(input_txt)
    #print("\nToken IDs:", len(token_ids), ':', token_ids)

    op_tokens= tokenizer.detokenize(token_ids)
    print("\nOutput tokens:", len(op_tokens), ':', op_tokens)

    output_txt= tokenizer.decode(op_tokens)
    print("\nReconstructed text:", output_txt)
    assert output_txt == input_txt, "output_txt != input_txt"
