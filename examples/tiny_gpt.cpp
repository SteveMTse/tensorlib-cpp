/*
    A small GPT-style character-level language model, trained from scratch
    with this package on the CPU.

        make gpt          (or: g++ -std=c++23 -O3 -fopenmp -I. examples/tiny_gpt.cpp -o gpt && ./gpt)

    Architecture: token + learned position embeddings -> N pre-norm
    transformer blocks (causal multi-head attention + GELU MLP) -> final
    LayerNorm -> logits through the (tied) token embedding matrix.
    Training: AdamW, warm-up + cosine schedule, gradient clipping.
    The run reports train/validation loss and samples text at the end.
*/
#include "tensorlib.hpp"
#include <chrono>
#include <cstdio>

// Training text (written for this example). Repetition of patterns lets a
// small model learn spelling, words and a bit of grammar quickly.
static const char * CORPUS =
    "the cat sat on the mat. the dog sat on the log. "
    "a cat and a dog met on the road. the cat ran to the mat and the dog ran to the log. "
    "the sun is warm and the sky is blue. the moon is cold and the night is dark. "
    "the bird sang in the tree. the fish swam in the sea. the frog sat by the pond. "
    "a small cat saw a big dog. the big dog saw a small bird. the small bird flew to the tree. "
    "in the morning the sun rose over the hill. in the evening the moon rose over the sea. "
    "the dog likes the log and the cat likes the mat. the bird likes the tree and the fish likes the sea. "
    "one cat, two dogs, three birds and four fish lived by the old pond near the hill. "
    "every day the cat sat on the mat, the dog sat on the log and the bird sang in the tree. ";

struct GPTConfig { int vocab, block, dim, heads, layers; double dropout; };

class GPT : public nn::Module {
public:
    GPTConfig cfg;
    nn::Embedding tok, pos;
    std::vector<std::shared_ptr<nn::TransformerBlock>> blocks;
    nn::LayerNorm ln_f;

    explicit GPT(GPTConfig c)
        : cfg(c), tok(c.vocab, c.dim), pos(c.block, c.dim), ln_f(c.dim)
    {
        tok.weight.value() = np::multiply(tok.weight.value(), 0.02);   // GPT-2 style small init
        pos.weight.value() = np::multiply(pos.weight.value(), 0.02);
        register_module("tok", tok); register_module("pos", pos);
        for (int i = 0 ; i < c.layers ; i++)
            blocks.push_back(register_module("block" + std::to_string(i), nn::make<nn::TransformerBlock>(c.dim, c.heads, 4 * c.dim, true, c.dropout)));
        register_module("ln_f", ln_f);
    }

    // idx: (B, T) token ids -> logits (B, T, vocab)
    Variable forward(const Variable & idx) override {
        int B = idx.shape()[0], T = idx.shape()[1];
        TensorXd positions = np::broadcast_to(np::arange(T), {B, T});
        Variable h = tok(idx.value()) + pos(positions);
        for (auto & b : blocks) h = (*b)(h);
        return ag::matmul(ln_f(h), ag::mT(tok.weight));                // weight tying
    }
};

int main() {
    // ---- data ----
    std::string text = CORPUS;
    std::vector<char> chars(text.begin(), text.end());
    std::sort(chars.begin(), chars.end()); chars.erase(std::unique(chars.begin(), chars.end()), chars.end());
    std::map<char, int> stoi; for (size_t i = 0 ; i < chars.size() ; i++) stoi[chars[i]] = (int)i;
    std::vector<int> data; for (char c : text) data.push_back(stoi[c]);
    const int V = (int)chars.size();
    const int n_train = (int)(data.size() * 0.9);

    GPTConfig cfg{ V, 32, 48, 4, 2, 0.0 };
    const int batch = 16, steps = 600;
    ag::manual_seed(42); np::random::seed(42);
    GPT model(cfg);
    printf("vocab %d, corpus %zu chars, parameters %zu\n", V, data.size(), model.num_parameters());

    auto get_batch = [&](bool train, std::vector<int> & targets) {
        int lo = train ? 0 : n_train, hi = train ? n_train : (int)data.size();
        TensorXd x = np::zeros({batch, cfg.block});
        targets.assign(batch * cfg.block, 0);
        std::uniform_int_distribution<int> d(lo, hi - cfg.block - 1);
        for (int b = 0 ; b < batch ; b++) {
            int s = d(ag::rng());
            for (int t = 0 ; t < cfg.block ; t++) { x.at(b, t) = data[s + t]; targets[b * cfg.block + t] = data[s + t + 1]; }
        }
        return x;
    };
    auto loss_on = [&](const TensorXd & x, const std::vector<int> & y) {
        Variable logits = model(Variable(x));
        return ag::cross_entropy(ag::reshape(logits, {batch * cfg.block, V}), y);
    };
    auto eval_loss = [&](bool train) {
        ag::NoGrad ng; model.eval();
        double s = 0; std::vector<int> y;
        for (int i = 0 ; i < 4 ; i++) { TensorXd x = get_batch(train, y); s += loss_on(x, y).value().vec_data()[0]; }
        model.train();
        return s / 4;
    };

    // unigram entropy: the loss of a model that ignores context
    std::vector<double> freq(V, 0); for (int c : data) freq[c]++;
    double unigram = 0; for (double f : freq) if (f) { double p = f / data.size(); unigram -= p * std::log(p); }
    double init_train = eval_loss(true);
    printf("initial loss %.3f (uniform guess = ln V = %.3f, unigram entropy = %.3f)\n", init_train, std::log((double)V), unigram);

    optim::AdamW opt(model.parameters(), 3e-3, 0.9, 0.99, 1e-8, 0.01);
    optim::WarmupCosineLR sched(opt, 30, steps, 3e-4);
    auto t0 = std::chrono::steady_clock::now();
    for (int step = 1 ; step <= steps ; step++) {
        std::vector<int> y;
        TensorXd x = get_batch(true, y);
        opt.zero_grad();
        Variable loss = loss_on(x, y);
        loss.backward();
        optim::clip_grad_norm(model.parameters(), 1.0);
        opt.step(); sched.step();
        if (step % 100 == 0 || step == 1) {
            double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            printf("step %4d  loss %.3f  lr %.2e  (%.1fs)\n", step, loss.value().vec_data()[0], opt.lr, secs);
        }
    }
    double train_loss = eval_loss(true), val_loss = eval_loss(false);
    printf("final train loss %.3f, validation loss %.3f\n", train_loss, val_loss);

    // ---- sample ----
    model.eval();
    std::string prompt = "the cat";
    std::vector<int> ctx; for (char c : prompt) ctx.push_back(stoi[c]);
    std::string out = prompt;
    for (int i = 0 ; i < 120 ; i++) {
        ag::NoGrad ng;
        int T = std::min((int)ctx.size(), cfg.block);
        std::vector<double> win(ctx.end() - T, ctx.end());
        TensorXd x(win, {1, T});
        TensorXd logits = model(Variable(x)).value();                   // (1, T, V)
        std::vector<double> last(logits.vec_data().end() - V, logits.vec_data().end());
        TensorXd p = ag::softmax(Variable(np::multiply(np::array(last), 1.0 / 0.8))).value();   // temperature 0.8
        std::discrete_distribution<int> d(p.vec_data().begin(), p.vec_data().end());
        int next = d(ag::rng());
        ctx.push_back(next); out += chars[next];
    }
    printf("sample: \"%s\"\n", out.c_str());

    // the test passes if the model learned far more than character frequencies
    bool learned = train_loss < 0.5 * unigram && val_loss < 0.75 * unigram;
    printf("%s: train loss %.3f vs unigram entropy %.3f\n", learned ? "PASS" : "FAIL", train_loss, unigram);
    return learned ? 0 : 1;
}
