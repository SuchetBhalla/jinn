#include "engine.hpp"
//#include "tokenizer.hpp"

using namespace std;

int main(int argc, char* argv[]){
    
    string fpath= "/home/suchet/projects/llama.cpp/models_gguf/Qwen2.5-0.5B-Instruct-f16.gguf";
    
    sampler::Config::Params params;
    auto engine = engine::Engine(fpath, params, true);
    
    engine.arch.print_metadata();

    //engine.start();
    
    // Round-trip a UTF-8 string
    string original= "<|im_start|>Hello! My name is Suchet Bhalla.<|im_end|> Konnichiwa (こんにちは) is from noon until sunset.";
    //original= "Konnichiwa (こんにちは) from noon until sunset.\n안녕하세요 😊\n你好 (Nǐ hǎo): Hello\nArctic Monkeys is a good band.\nAin't nobody... is a double negation.\nCall on 505-505-50505.";

    // tokenize: chunk -> encode
    const vector<uint32_t> tokens= engine.tokenizer.tokenize(original);
    string reconstructed= engine.tokenizer.detokenize(tokens);

    cout << "\n0.a. Original:\n" << original << "\n";

    cout << "\n0.b. Reconstructed:\n" << reconstructed << "\n";

    cout << "\n1. Demo: Direct operation for illustration\n";
    cout << "\na. Parser:\n";
    const vector<tokenizer::Parser::Piece> pieces = engine.tokenizer.parser.split(original);
    for(tokenizer::Parser::Piece const& s : pieces)
        cout << s.text << "\n";
    cout << "\nComment: It retains the control-tokens as units, whereas direct chunking (next) does not.\n";

    cout << "\nb. Chunker:\n";
    for(string_view chunk : engine.tokenizer.chunker.split(original))
        cout << chunk << "\n";
    cout << "\nComment: Without preceding chunking by parsing, splits the control-tokens.\n";

    cout << "\nc. Encoder:\n";
    string_view str= engine.tokenizer.codec.encode(original);
    cout << str << "\n";
    cout << "\n";

    return 0;
}
