#include "engine.hpp"

using namespace std;

int main(int argc, char* argv[]){

    if(argc < 2){
        cout << "require: fpath to a .gguf file\n\n";
        return 0;
    }
    
    // set configuration for the sampler
    sampler::Config::Params params;
    params.temperature= 0.7f;
    params.top_p= 0.7f;
    params.min_p= 0.1f;
    params.presence_penalty= 0.5f;
    params.repetition_penalty= 1.15f;
    params.top_k= 16;

    // start the engine
    auto engine = engine::Engine(argv[1], params, true);
    engine.arch.print_metadata();
    engine.start();
        
    return 0;
}
