/*
    API tour: optim::, data::, metrics:: and train::

    Every optimizer, learning-rate scheduler and clipping helper (optim.hpp), every
    dataset, sampler, loader option, splitter, scaler, encoder and CSV helper
    (data.hpp), every metric (metrics.hpp) and every training utility (train.hpp),
    each used once with its result printed or checked.

    Optimizers are checked by minimizing a small quadratic, metrics against values
    computed by hand (the same numbers scikit-learn gives).

    Build: g++ -std=c++20 -O1 -fopenmp -I <repo> 08_optim_data_metrics_train.cpp
*/
#include "tensorlib.hpp"
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <vector>

static int checks = 0, failed = 0;
static void check(bool ok, const char * what) {
    checks++;
    if (!ok) { failed++; printf("FAILED: %s\n", what); }
}
static bool near(double a, double b, double tol = 1e-9) { return std::abs(a - b) <= tol; }
static bool near_vec(const std::vector<double> & a, const std::vector<double> & b, double tol = 1e-9) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0 ; i < a.size() ; i++) if (!near(a[i], b[i], tol)) return false;
    return true;
}
static void section(const char * s) { printf("\n=== %s ===\n", s); }
static std::string str(const TensorXd & t) { return (std::ostringstream() << t).str(); }
// a file in the system's temporary folder
static std::string tmp_path(const char * name) { return (std::filesystem::temp_directory_path() / name).string(); }
static TensorXd vec1(std::vector<double> v) { int n = (int)v.size(); return TensorXd(std::move(v), { n }); }
using Shape = std::vector<int>;

// ---------------------------------------------------------------------------
// The quadratic every optimizer minimizes:
//   f(w) = 1 * (w0 - 1)^2 + 4 * (w1 + 0.5)^2,  minimum at w = (1, -0.5)
// ---------------------------------------------------------------------------
static Variable quadratic(const Variable & w) {
    Variable target(np::array({1.0, -0.5})), scale(np::array({1.0, 4.0}));
    return sum(scale * square(w - target));
}
using MakeOptimizer = std::function<std::unique_ptr<optim::Optimizer>(std::vector<Variable>)>;
// run `steps` optimizer steps from w = (3, 2); return the distance to the minimum
static double minimize(const char * name, const MakeOptimizer & make, int steps) {
    Variable w(np::array({3.0, 2.0}), true);
    std::unique_ptr<optim::Optimizer> opt = make({ w });   // any optimizer through the base class
    double f0 = quadratic(w).value().item();
    for (int i = 0 ; i < steps ; i++) {
        opt->zero_grad();                 // clear the gradients of the last step
        Variable loss = quadratic(w);
        loss.backward();
        opt->step();                      // update every parameter that has a gradient
    }
    const auto & v = w.value().vec_data();
    double d = std::max(std::abs(v[0] - 1.0), std::abs(v[1] + 0.5));
    printf("  %-28s f: %8.4f -> %.2e   w = (%.4f, %.4f)  after %ld steps\n", name, f0, quadratic(w).value().item(),
           v[0], v[1], opt->steps());
    return d;
}

// a custom dataset: sample i is (x = i, y = i^2); get_batch comes from the base class
struct Squares : data::Dataset {
    size_t n;
    explicit Squares(size_t n_) : n(n_) {}
    size_t size() const override { return n; }
    data::Sample get(size_t i) const override { return { vec1({ (double)i }), vec1({ (double)(i * i) }) }; }
};
// a custom sampler: only the even indices, in order
struct EvenSampler : data::Sampler {
    data::Indices indices(size_t n, std::mt19937_64 &) override {
        data::Indices v; for (size_t i = 0 ; i < n ; i += 2) v.push_back(i); return v;
    }
    size_t length(size_t n) const override { return (n + 1) / 2; }
};

int main() {
#ifdef _WIN32
    setvbuf(stdout, nullptr, _IONBF, 0);
#else
    setvbuf(stdout, nullptr, _IOLBF, 0);
#endif
    train::set_seed(1234);   // seeds ag::rng() (initialization, shuffling) and np::random

    // =======================================================================
    section("optim: every optimizer on a quadratic");
    // Each constructor takes the parameters, the learning rate, then the optimizer's
    // own hyperparameters in PyTorch's order.
    {
        using P = std::vector<Variable>;
        using U = std::unique_ptr<optim::Optimizer>;
        struct Case { const char * name; MakeOptimizer make; int steps; };
        std::vector<Case> cases = {
            { "SGD(lr 0.1)", [](P p) -> U { return std::make_unique<optim::SGD>(p, 0.1); }, 200 },
            // lr, momentum, dampening, weight_decay, nesterov
            { "SGD(momentum, Nesterov)",
              [](P p) -> U { return std::make_unique<optim::SGD>(p, 0.02, 0.9, 0.0, 0.0, true); }, 300 },
            { "Adam", [](P p) -> U { return std::make_unique<optim::Adam>(p, 0.05); }, 1000 },
            // lr, beta1, beta2, eps, weight_decay, amsgrad
            { "Adam(amsgrad)",
              [](P p) -> U { return std::make_unique<optim::Adam>(p, 0.05, 0.9, 0.999, 1e-8, 0.0, true); }, 1000 },
            { "AdamW(weight decay 0)",
              [](P p) -> U { return std::make_unique<optim::AdamW>(p, 0.05, 0.9, 0.999, 1e-8, 0.0); }, 1000 },
            { "Adamax", [](P p) -> U { return std::make_unique<optim::Adamax>(p, 0.05); }, 1000 },
            { "NAdam", [](P p) -> U { return std::make_unique<optim::NAdam>(p, 0.05); }, 1000 },
            { "RAdam", [](P p) -> U { return std::make_unique<optim::RAdam>(p, 0.05); }, 1000 },
            { "RMSprop", [](P p) -> U { return std::make_unique<optim::RMSprop>(p, 0.01); }, 1000 },
            // lr, alpha, eps, weight_decay, momentum, centered
            { "RMSprop(centered, momentum)",
              [](P p) -> U { return std::make_unique<optim::RMSprop>(p, 0.005, 0.99, 1e-8, 0.0, 0.5, true); }, 1000 },
            { "Adagrad", [](P p) -> U { return std::make_unique<optim::Adagrad>(p, 0.5); }, 1000 },
            // lr, rho, eps
            { "Adadelta", [](P p) -> U { return std::make_unique<optim::Adadelta>(p, 1.0, 0.9, 1e-3); }, 2000 },
            { "Lion", [](P p) -> U { return std::make_unique<optim::Lion>(p, 0.01); }, 1000 },
        };
        for (auto & c : cases) {
            double d = minimize(c.name, c.make, c.steps);
            check(d < 1e-6, c.name);
        }
    }

    // One step by hand: SGD does w -= lr * grad, Adam's first step is lr * sign(grad).
    {
        Variable w(np::array({3.0, 2.0}), true);
        optim::SGD sgd({ w }, 0.1);
        quadratic(w).backward();                     // grad = (2 * 2, 8 * 2.5) = (4, 20)
        sgd.step();
        check(near_vec(w.value().vec_data(), { 3.0 - 0.4, 2.0 - 2.0 }), "SGD step is w - lr * grad");
        Variable u(np::array({3.0, 2.0}), true);
        optim::Adam adam({ u }, 0.1);
        quadratic(u).backward();
        adam.step();
        check(near_vec(u.value().vec_data(), { 2.9, 1.9 }, 1e-6), "Adam's first step has size lr");
        // L2 weight decay (SGD) vs decoupled weight decay (AdamW): with a zero gradient
        // only the decay moves the weights.
        Variable a(np::array({1.0}), true), b(np::array({1.0}), true);
        optim::SGD decay_sgd({ a }, 0.1, 0.0, 0.0, 0.5);
        optim::AdamW decay_adamw({ b }, 0.1, 0.9, 0.999, 1e-8, 0.5);
        sum(a * 0.0).backward(); sum(b * 0.0).backward();   // gradients present but zero
        decay_sgd.step(); decay_adamw.step();
        check(near(a.value().item(), 1.0 - 0.1 * 0.5), "SGD weight decay adds wd * w to the gradient");
        check(near(b.value().item(), 1.0 - 0.1 * 0.5), "AdamW decays the weights directly");
        printf("hand-checked steps: SGD w = %s", str(w.value()).c_str());
    }

    // =======================================================================
    section("optim: Optimizer state (state_dict, load_state_dict, save, load)");
    {
        // Train 5 steps, take the state, and continue in a second optimizer: both
        // must take exactly the same next step.
        Variable w1(np::array({3.0, 2.0}), true), w2(np::array({0.0, 0.0}), true);
        optim::NAdam a({ w1 }, 0.05);
        for (int i = 0 ; i < 5 ; i++) { a.zero_grad(); quadratic(w1).backward(); a.step(); }
        optim::Optimizer::State st = a.state_dict();     // step count, lr, buffers, scalars
        printf("state: t = %ld, lr = %g, buffers:", st.t, st.lr);
        for (auto & [name, bufs] : st.buffers) printf(" %s[%zu]", name.c_str(), bufs.size());
        printf(", scalars: %zu (NAdam's momentum product ...)\n", st.scalars.size());
        check(st.t == 5 && st.buffers.count("m") && st.buffers.count("v") && st.scalars.count("mu_prod"),
              "State contents");

        w2.value() = w1.value();                         // same weights in a second model
        optim::NAdam b({ w2 }, 0.05);
        b.load_state_dict(st);
        check(b.steps() == 5, "load_state_dict restores the step count");
        a.zero_grad(); quadratic(w1).backward(); a.step();
        b.zero_grad(); quadratic(w2).backward(); b.step();
        check(near_vec(w1.value().vec_data(), w2.value().vec_data(), 1e-15), "resumed optimizer takes the same step");

        // the same through a file
        std::string path = tmp_path("api08_optimizer.bin");
        a.save(path);
        Variable w3(w1.value(), true);
        optim::NAdam c({ w3 }, 0.05);
        c.load(path);
        a.zero_grad(); quadratic(w1).backward(); a.step();
        c.zero_grad(); quadratic(w3).backward(); c.step();
        check(near_vec(w1.value().vec_data(), w3.value().vec_data(), 1e-15) && c.steps() == 7,
              "save / load round trip");
        std::filesystem::remove(path);

        // a state for a different number of parameters is rejected
        Variable p(np::array({1.0}), true), q(np::array({1.0}), true);
        optim::NAdam two({ p, q }, 0.05);
        bool threw = false;
        try { two.load_state_dict(st); } catch (const std::invalid_argument &) { threw = true; }
        check(threw, "load_state_dict checks the parameter count");
        printf("resumed NAdam matches the original after save/load: w = %s", str(w3.value()).c_str());
    }

    // =======================================================================
    section("optim: gradient clipping");
    {
        Variable w(np::array({1.0, 1.0}), true);
        sum(w * Variable(np::array({3.0, 4.0}))).backward();       // grad = (3, 4), norm 5
        double norm = optim::clip_grad_norm({ w }, 1.0);             // rescale to norm 1
        TensorXd g = w.grad();
        printf("norm before %g, gradient after clip_grad_norm(1): %s", norm, str(g).c_str());
        check(near(norm, 5.0) && near(std::hypot(g.vec_data()[0], g.vec_data()[1]), 1.0, 1e-6), "clip_grad_norm");
        w.zero_grad();
        sum(w * Variable(np::array({3.0, -0.2}))).backward();
        optim::clip_grad_value({ w }, 0.5);                          // clamp each entry to [-0.5, 0.5]
        check(near_vec(w.grad().vec_data(), { 0.5, -0.2 }), "clip_grad_value");
        printf("after clip_grad_value(0.5): %s", str(w.grad()).c_str());
    }

    // =======================================================================
    section("optim: learning-rate schedulers");
    {
        // Each scheduler reads the optimizer's lr as its base; step() moves to the next
        // epoch and writes the new lr into the optimizer.
        Variable w(np::array({0.0}), true);
        auto run = [&](optim::LRScheduler & s, int n) {
            std::vector<double> lrs;
            for (int i = 0 ; i < n ; i++) { s.step(); lrs.push_back(s.get_lr()); }
            return lrs;
        };
        auto print = [](const char * name, const std::vector<double> & lrs) {
            printf("%-22s", name);
            for (double v : lrs) printf(" %.4g", v);
            printf("\n");
        };
        {
            optim::SGD opt({ w }, 1.0);
            optim::StepLR s(opt, 2, 0.5);                           // halve every 2 epochs
            auto lrs = run(s, 5);
            check(near_vec(lrs, { 1, 0.5, 0.5, 0.25, 0.25 }), "StepLR");
            check(near(s.lr_at(6), 0.125), "StepLR::lr_at");
            print("StepLR(2, 0.5):", lrs);
        }
        {
            optim::SGD opt({ w }, 1.0);
            optim::MultiStepLR s(opt, { 2, 4 }, 0.1);               // x0.1 at epochs 2 and 4
            auto lrs = run(s, 5);
            check(near_vec(lrs, { 1, 0.1, 0.1, 0.01, 0.01 }), "MultiStepLR");
            check(near(s.lr_at(100), 0.01), "MultiStepLR::lr_at");
            print("MultiStepLR({2,4}):", lrs);
        }
        {
            optim::SGD opt({ w }, 1.0);
            optim::ExponentialLR s(opt, 0.9);
            auto lrs = run(s, 3);
            check(near_vec(lrs, { 0.9, 0.81, 0.729 }) && near(s.lr_at(10), std::pow(0.9, 10)), "ExponentialLR");
            print("ExponentialLR(0.9):", lrs);
        }
        {
            optim::SGD opt({ w }, 1.0);
            optim::CosineAnnealingLR s(opt, 4, 0.1);                // from 1 to 0.1 over 4 epochs
            auto lrs = run(s, 5);
            double mid = 0.1 + 0.9 * (1 + std::cos(M_PI * 2 / 4)) / 2;
            check(near(lrs[1], mid) && near(lrs[3], 0.1) && near(lrs[4], 0.1) && near(s.lr_at(0), 1.0),
                  "CosineAnnealingLR");
            print("CosineAnnealingLR(4):", lrs);
        }
        {
            optim::SGD opt({ w }, 1.0);
            optim::LinearLR s(opt, 0.25, 1.0, 3);                    // ramp 0.25 -> 1 over 3 epochs
            check(near(opt.lr, 0.25), "LinearLR sets the start lr at construction");
            auto lrs = run(s, 4);
            check(near_vec(lrs, { 0.5, 0.75, 1.0, 1.0 }) && near(s.lr_at(0), 0.25), "LinearLR");
            print("LinearLR(0.25 -> 1):", lrs);
        }
        {
            optim::SGD opt({ w }, 1.0);
            optim::WarmupCosineLR s(opt, 4, 8);                     // 4 warm-up epochs, cosine to 0 at 8
            check(near(opt.lr, 0.25), "WarmupCosineLR starts at lr / warmup");
            auto lrs = run(s, 8);
            check(near(lrs[0], 0.5) && near(lrs[2], 1.0) && near(lrs[3], 1.0) && near(lrs[5], 0.5) && near(lrs[7], 0.0),
                  "WarmupCosineLR");
            check(near(s.lr_at(6), 0.5), "WarmupCosineLR::lr_at");
            print("WarmupCosineLR(4, 8):", lrs);
        }
        {
            optim::SGD opt({ w }, 1.0);
            optim::OneCycleLR s(opt, 1.0, 10, 0.3, 25, 1e4);          // up to 1.0 at 30%, down to 1/25/1e4
            check(near(opt.lr, 1.0 / 25), "OneCycleLR starts at max_lr / div_factor");
            auto lrs = run(s, 10);
            check(near(lrs[2], 1.0) && near(lrs[9], 1.0 / 25 / 1e4) && near(s.lr_at(0), 0.04), "OneCycleLR");
            print("OneCycleLR(1.0, 10):", lrs);
        }
        {
            // resume: last_epoch() is the number of step() calls, set_last_epoch jumps there
            optim::SGD opt({ w }, 1.0);
            optim::StepLR s(opt, 2, 0.5);
            optim::LRScheduler & base = s;                          // schedulers share this interface
            for (int i = 0 ; i < 3 ; i++) base.step();
            long e = base.last_epoch();
            optim::SGD opt2({ w }, 1.0);
            optim::StepLR s2(opt2, 2, 0.5);
            s2.set_last_epoch(e);
            check(e == 3 && near(opt2.lr, opt.lr) && near(s2.get_lr(), 0.5), "last_epoch / set_last_epoch");
            printf("resumed StepLR at epoch %ld with lr %g\n", s2.last_epoch(), s2.get_lr());
        }
        {
            // ReduceLROnPlateau: x0.5 once the metric has not improved for more than 2 calls,
            // never below min_lr 0.2
            optim::SGD opt({ w }, 1.0);
            optim::ReduceLROnPlateau plateau(opt, 0.5, 2, 1e-4, 0.2);
            double metric[] = { 1.0, 0.9, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95 };
            std::vector<double> lrs;
            for (double m : metric) { plateau.step(m); lrs.push_back(opt.lr); }
            print("ReduceLROnPlateau:", lrs);
            printf("  best %g, %d bad epochs\n", plateau.best_metric(), plateau.num_bad_epochs());
            check(near(lrs[3], 1.0) && near(lrs[4], 0.5) && near(lrs[7], 0.25) && near(lrs[10], 0.2),
                  "ReduceLROnPlateau");
            check(near(plateau.best_metric(), 0.9), "ReduceLROnPlateau::best_metric");
            optim::SGD opt2({ w }, 1.0);
            optim::ReduceLROnPlateau resumed(opt2, 0.5, 2);
            resumed.set_state(0.9, 2);                              // two bad epochs already
            resumed.step(0.95);
            check(near(opt2.lr, 0.5) && resumed.num_bad_epochs() == 0, "ReduceLROnPlateau::set_state");
        }
    }

    // =======================================================================
    section("data: row helpers and labels");
    {
        TensorXd X = np::array({ 0, 1, 2, 3, 4, 5, 6, 7 }, { 4, 2 });
        data::Indices idx = { 2, 0 };
        TensorXd rows = data::take_rows(X, idx);                  // rows 2 and 0
        TensorXd r1 = data::row(X, 1);                            // shape (2,)
        check(near_vec(rows.vec_data(), { 4, 5, 0, 1 }) && rows.shape() == Shape({ 2, 2 }), "take_rows");
        check(near_vec(r1.vec_data(), { 2, 3 }) && r1.shape() == Shape({ 2 }), "row");
        // collate stacks samples; a (1,) field becomes a (B,) batch
        data::Sample s0 = { vec1({ 1, 2 }), vec1({ 0 }) }, s1 = { vec1({ 3, 4 }), vec1({ 1 }) };
        data::Batch b = data::collate({ s0, s1 });
        check(b[0].shape() == Shape({ 2, 2 }) && b[1].shape() == Shape({ 2 }), "collate shapes");
        std::vector<int> labels = data::to_labels(vec1({ 2, 0, 1 }));
        TensorXd back = data::from_labels(labels);
        check(labels == std::vector<int>({ 2, 0, 1 }) && near_vec(back.vec_data(), { 2, 0, 1 }),
              "to_labels / from_labels");
        bool threw = false;
        try { data::to_labels(vec1({ 0.5 })); } catch (const std::invalid_argument &) { threw = true; }
        check(threw, "to_labels rejects non-integer labels");
        printf("take_rows {2,0}: %scollate x: %s", str(rows).c_str(), str(b[0]).c_str());
    }

    // =======================================================================
    section("data: datasets");
    {
        // TensorDataset: tensors sharing axis 0
        TensorXd X = np::array({ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 }, { 5, 2 }), y = vec1({ 0, 1, 0, 1, 1 });
        data::TensorDataset ds(X, y);                          // also TensorDataset({X, y})
        data::TensorDataset ds2({ X, y });
        data::Sample s = ds.get(2);
        data::Batch b = ds.get_batch({ 4, 1 });
        check(ds.size() == 5 && ds2.size() == 5 && ds.tensors().size() == 2, "TensorDataset size / tensors");
        check(near_vec(s[0].vec_data(), { 4, 5 }) && near(s[1].item(), 0), "TensorDataset::get");
        check(near_vec(b[0].vec_data(), { 8, 9, 2, 3 }) && near_vec(b[1].vec_data(), { 1, 1 }),
              "TensorDataset::get_batch");
        check(near_vec(ds[3][0].vec_data(), { 6, 7 }), "Dataset::operator[]");

        // a custom Dataset: only size() and get() are needed
        Squares sq(6);
        const data::Dataset & base = sq;
        data::Batch sb = base.get_batch({ 1, 2, 3 });          // default get_batch: collate(get(i)...)
        check(base.size() == 6 && near_vec(sb[1].vec_data(), { 1, 4, 9 }), "custom Dataset with default get_batch");
        check(near(base.get(5)[1].item(), 25), "Dataset::get");

        // FunctionDataset: samples from a function
        data::FunctionDataset fd(4, [](size_t i) { return data::Sample{ vec1({ 10.0 * i }) }; });
        check(fd.size() == 4 && near(fd.get(3)[0].item(), 30), "FunctionDataset");

        // MapDataset: transform every sample of another dataset
        data::MapDataset md(sq, [](data::Sample smp) { smp[0] = smp[0] * -1.0; return smp; });
        check(md.size() == 6 && near(md.get(4)[0].item(), -4) && near(md.get(4)[1].item(), 16), "MapDataset");

        // Subset: a view of some samples
        data::Subset sub(ds, { 4, 0 });
        data::Batch subb = sub.get_batch({ 0, 1 });
        check(sub.size() == 2 && near_vec(sub.get(0)[0].vec_data(), { 8, 9 })
              && near_vec(subb[0].vec_data(), { 8, 9, 0, 1 }),
              "Subset get / get_batch");
        check(sub.indices() == data::Indices({ 4, 0 }) && &sub.dataset() == &ds, "Subset indices / dataset");

        // ConcatDataset: datasets one after another (fields must have the same shapes)
        data::TensorDataset a(np::array({ 1, 2 }, { 2, 1 }));                              // a single field
        data::TensorDataset c(std::vector<TensorXd>{ np::array({ 3, 4, 5 }, { 3, 1 }) });
        data::ConcatDataset cat{ a, c };                         // or ConcatDataset({&a, &c})
        data::ConcatDataset cat2(std::vector<const data::Dataset *>{ &a, &c });
        data::Batch cb = cat.get_batch({ 0, 2, 4 });
        check(cat.size() == 5 && cat2.size() == 5 && near(cat.get(3)[0].item(), 4)
              && near_vec(cb[0].vec_data(), { 1, 3, 5 }),
              "ConcatDataset");
        printf("TensorDataset of %zu, Subset {4, 0} x: %sConcatDataset batch {0,2,4}: %s", ds.size(),
               str(subb[0]).c_str(), str(cb[0]).c_str());
    }

    // =======================================================================
    section("data: samplers");
    {
        std::mt19937_64 gen(5);
        data::SequentialSampler seq;
        data::Sampler & sampler = seq;                          // all samplers share this interface
        check(sampler.indices(4, gen) == data::Indices({ 0, 1, 2, 3 }) && sampler.length(4) == 4, "SequentialSampler");

        data::RandomSampler perm;                               // a permutation
        data::Indices p = perm.indices(6, gen);
        check(std::set<size_t>(p.begin(), p.end()).size() == 6 && perm.length(6) == 6, "RandomSampler permutation");
        data::RandomSampler boot(true, 20);                     // with replacement, 20 draws
        data::Indices bi = boot.indices(5, gen);
        check(bi.size() == 20 && boot.length(5) == 20 && *std::max_element(bi.begin(), bi.end()) < 5,
              "RandomSampler(replacement)");

        data::SubsetRandomSampler subs({ 7, 3, 9 });
        data::Indices si = subs.indices(100, gen);
        check(std::set<size_t>(si.begin(), si.end()) == std::set<size_t>({ 3, 7, 9 }) && subs.length(100) == 3,
              "SubsetRandomSampler");

        // WeightedRandomSampler: index i with probability w[i] / sum(w)
        data::WeightedRandomSampler weighted({ 0.0, 1.0, 0.0, 3.0 }, 4000);
        data::Indices wi = weighted.indices(4, gen);
        size_t threes = std::count(wi.begin(), wi.end(), (size_t)3), zeros = std::count(wi.begin(), wi.end(),
        (size_t)0);
        check(weighted.length(4) == 4000 && zeros == 0 && std::abs(threes / 4000.0 - 0.75) < 0.03,
              "WeightedRandomSampler");
        data::WeightedRandomSampler no_repl({ 1, 1, 1, 0, 1 }, 4, false);  // without replacement: distinct, never 3
        data::Indices ni = no_repl.indices(5, gen);
        check(std::set<size_t>(ni.begin(), ni.end()) == std::set<size_t>({ 0, 1, 2, 4 }),
              "WeightedRandomSampler(no replacement)");

        // class_balanced_weights: 1 / count(class), so classes come out equally often
        std::vector<double> cw = data::class_balanced_weights(vec1({ 0, 0, 0, 1 }));
        check(near_vec(cw, { 1.0 / 3, 1.0 / 3, 1.0 / 3, 1.0 }), "class_balanced_weights");
        printf("weighted sampler: share of index 3 = %.3f (expected 0.75); balanced weights %.3f %.3f\n",
               threes / 4000.0, cw[0], cw[3]);
    }

    // =======================================================================
    section("data: DataLoader");
    {
        TensorXd X = np::reshape(np::arange(20.0), { 10, 2 }), y = np::arange(10.0);
        data::TensorDataset ds(X, y);

        // batch size 4, no shuffle: batches of 4, 4, 2
        data::DataLoader plain(ds, 4);
        // batch(i) reads the current epoch's order, so it needs an epoch first
        bool threw = false;
        try { (void)plain.batch(0); } catch (const std::logic_error &) { threw = true; }
        check(threw, "DataLoader::batch before begin() throws std::logic_error");
        check(plain.size() == 3 && plain.batch_size() == 4 && plain.num_samples() == 10 && plain.num_workers() == 0,
              "DataLoader sizes");
        std::vector<double> seen;
        for (auto & batch : plain) seen.insert(seen.end(), batch[1].vec_data().begin(), batch[1].vec_data().end());
        check(near_vec(seen, y.vec_data()), "DataLoader in order without shuffle");
        data::Batch b2 = plain.batch(2);                         // positions 8.. of this epoch's order
        check(near_vec(b2[1].vec_data(), { 8, 9 }) && plain.order().size() == 10, "DataLoader::batch / order");
        threw = false;
        try { (void)plain.batch(3); } catch (const std::out_of_range &) { threw = true; }
        check(threw, "DataLoader::batch past the last batch throws std::out_of_range");

        // drop_last and the explicit iterator
        data::DataLoader dropping(ds, 4, false, true);
        int nb = 0;
        for (data::DataLoader::iterator it = dropping.begin() ; it != dropping.end() ; ++it) {
            check((*it)[0].shape()[0] == 4 && it->size() == 2, "drop_last gives full batches");
            nb++;
        }
        check(nb == 2 && dropping.size() == 2, "drop_last drops the partial batch");

        // shuffle: a new order every epoch, reproducible from the seed
        data::DataLoader shuffled(ds, 3, true, false, 99);
        shuffled.begin();
        data::Indices first = shuffled.order();
        shuffled.begin();
        data::Indices second = shuffled.order();
        data::DataLoader again(ds, 3, true);
        again.seed(99);                                          // same seed, same orders
        again.begin();
        check(first != second && again.order() == first, "shuffle reorders each epoch; seed() reproduces");
        check(std::set<size_t>(first.begin(), first.end()).size() == 10, "shuffled epoch covers every sample");

        // a custom sampler replaces shuffle; a transform runs on every batch
        data::DataLoader evens(ds, 2);
        evens.sampler(std::make_shared<EvenSampler>())
             .transform([](data::Batch b) { b[1] = b[1] * 10.0; return b; });
        seen.clear();
        for (auto & batch : evens) seen.insert(seen.end(), batch[1].vec_data().begin(), batch[1].vec_data().end());
        check(evens.num_samples() == 5 && evens.size() == 3 && near_vec(seen, { 0, 20, 40, 60, 80 }),
              "sampler + transform");

        // background workers: same batches, same order as without workers
        std::mutex mu; std::set<int> init_ids, seen_ids; int seen_workers = 0;
        data::DataLoader threaded(ds, 3, true, false, 7);
        threaded.num_workers(2)
                .prefetch_factor(1)                              // at most 2 * 1 batches ahead
                .timeout(30.0)                                   // throw if a batch takes longer
                .worker_init_fn([&](int id) { std::lock_guard<std::mutex> g(mu); init_ids.insert(id); })
                .transform([&](data::Batch b) {
                    data::WorkerInfo wi = data::get_worker_info();   // which thread makes this batch
                    std::uniform_real_distribution<double> jitter(-0.01, 0.01);
                    // batch_generator() is seeded per batch, so the noise does not depend on the thread
                    for (auto & v : b[0].vec_data()) v += jitter(data::batch_generator());
                    std::lock_guard<std::mutex> g(mu); seen_ids.insert(wi.id); seen_workers = wi.num_workers;
                    return b;
                });
        data::DataLoader serial(ds, 3, true, false, 7);
        serial.transform([](data::Batch b) {
            std::uniform_real_distribution<double> jitter(-0.01, 0.01);
            for (auto & v : b[0].vec_data()) v += jitter(data::batch_generator());
            return b;
        });
        bool same = true; auto it = serial.begin();
        for (auto & batch : threaded) { same = same && batch[0].vec_data() == (*it)[0].vec_data(); ++it; }
        check(same, "2 workers give the same augmented batches as none");
        check(threaded.num_workers() == 2 && init_ids == std::set<int>({ 0, 1 }) && seen_workers == 2
              && !seen_ids.count(-1),
              "worker_init_fn and get_worker_info in workers");
        data::WorkerInfo main_info = data::get_worker_info();   // outside a worker: id -1
        check(main_info.id == -1 && main_info.num_workers == 0, "get_worker_info outside a worker");

        // in_order(false): batches as soon as they are ready; every sample still comes once
        data::DataLoader unordered(ds, 2, true, false, 3);
        unordered.num_workers(3).in_order(false);
        std::multiset<double> got;
        for (auto & batch : unordered) for (double v : batch[1].vec_data()) got.insert(v);
        check(got == std::multiset<double>(y.vec_data().begin(), y.vec_data().end()),
              "in_order(false) covers the epoch once");

        // batch_generator outside a loader: seeded from ag::rng() on first use
        uint64_t r = data::batch_generator()();
        printf("loader: %zu batches of %zu, shuffled order:", shuffled.size(), shuffled.batch_size());
        for (size_t i : first) printf(" %zu", i);
        printf("\nworkers seen: %zu, batch_generator() draw: %llu\n", seen_ids.size(), (unsigned long long)(r % 1000));
    }

    // =======================================================================
    section("data: splitting (random_split, train_test_split, KFold, StratifiedKFold)");
    {
        Squares sq(8);
        auto parts = data::random_split(sq, std::vector<size_t>{ 5, 3 }, 1);         // by lengths
        auto fparts = data::random_split(sq, std::vector<double>{ 0.5, 0.3, 0.2 }, 1);  // by fractions
        std::set<size_t> all;
        for (auto & s : parts) all.insert(s.indices().begin(), s.indices().end());
        check(parts[0].size() == 5 && parts[1].size() == 3 && all.size() == 8, "random_split by lengths");
        // floor(4, 2.4, 1.6) = (4, 2, 1), the remaining sample goes to the first subset
        check(fparts[0].size() == 5 && fparts[1].size() == 2 && fparts[2].size() == 1, "random_split by fractions");

        TensorXd X = np::reshape(np::arange(16.0), { 8, 2 }), y = vec1({ 0, 0, 0, 0, 1, 1, 1, 1 });
        // test_size >= 1 is a count; without shuffling the last 2 rows are the test set
        data::TrainTestSplit tail = data::train_test_split(X, y, 2, 0, false, false);
        check(tail.test_index == data::Indices({ 6, 7 }) && tail.X_train.shape()[0] == 6,
              "train_test_split without shuffle");
        auto strat = data::train_test_split(X, y, 0.5, 42, true);                       // stratified 50/50
        check(near(np::sum(strat.y_test).item(), 2.0) && strat.y_train.shape()[0] == 4, "stratified train_test_split");
        check(near_vec(data::take_rows(X, strat.test_index).vec_data(), strat.X_test.vec_data()),
              "split indices match rows");

        data::KFold kf(3);                                       // folds of 3, 3, 2 (no shuffle)
        std::vector<data::Fold> folds = kf.split(8);
        check(folds.size() == 3 && folds[0].test == data::Indices({ 0, 1, 2 }) && folds[2].test.size() == 2
              && folds[0].train.size() == 5, "KFold");
        data::KFold kfs(4, true, 3);
        auto folds_x = kfs.split(X);                             // same, sized from X's axis 0
        std::set<size_t> covered;
        for (auto & f : folds_x) covered.insert(f.test.begin(), f.test.end());
        check(folds_x.size() == 4 && covered.size() == 8, "KFold(shuffle).split(X)");

        data::StratifiedKFold skf(2);
        auto sfolds = skf.split(y);
        bool balanced = true;
        for (auto & f : sfolds) {
            int ones = 0; for (size_t i : f.test) ones += (int)y.vec_data()[i];
            balanced = balanced && f.test.size() == 4 && ones == 2;
        }
        check(balanced, "StratifiedKFold keeps the class shares");
        printf("KFold(3) test folds: %zu %zu %zu; stratified test labels sum %g\n", folds[0].test.size(),
               folds[1].test.size(), folds[2].test.size(), np::sum(strat.y_test).item());
    }

    // =======================================================================
    section("data: scalers, normalize, encoders");
    {
        TensorXd X = np::array({ 1, -2, 2, 0, 3, 2, 4, 8 }, { 4, 2 });

        data::StandardScaler ss;
        TensorXd z = ss.fit_transform(X);                        // (x - mean) / std, population std
        check(near_vec(ss.mean_, { 2.5, 2.0 }) && near_vec(ss.var_, { 1.25, 14.0 }) && ss.n_samples_seen_ == 4,
              "StandardScaler fit");
        check(near(np::mean(z).item(), 0, 1e-12) && near_vec(ss.inverse_transform(z).vec_data(), X.vec_data(), 1e-12),
              "StandardScaler transform / inverse_transform");
        data::StandardScaler only_center(true, false);
        check(near_vec(only_center.fit(X).transform(X).vec_data(), { -1.5, -4, -0.5, -2, 0.5, 0, 1.5, 6 }),
              "StandardScaler(with_std false)");

        data::MinMaxScaler mm;                                   // to [0, 1]
        TensorXd m01 = mm.fit_transform(X);
        check(near_vec(m01.vec_data(), { 0, 0, 1.0 / 3, 0.2, 2.0 / 3, 0.4, 1, 1 })
              && near_vec(mm.inverse_transform(m01).vec_data(), X.vec_data()), "MinMaxScaler");
        data::MinMaxScaler clipped(-1, 1, true);                 // to [-1, 1], clip new data to the range
        clipped.fit(X);
        check(near_vec(clipped.transform(np::array({ 10, -10 }, { 1, 2 })).vec_data(), { 1, -1 }), "MinMaxScaler clip");

        data::MaxAbsScaler ma;                                   // divide by max |x|
        TensorXd mab = ma.fit_transform(X);
        check(near_vec(ma.max_abs_, { 4, 8 }) && near_vec(data::row(mab, 1).vec_data(), { 0.5, 0 }), "MaxAbsScaler");
        ma.fit(X);
        check(near_vec(ma.inverse_transform(ma.transform(X)).vec_data(), X.vec_data()), "MaxAbsScaler inverse");

        data::RobustScaler rs;                                   // (x - median) / IQR
        TensorXd rz = rs.fit_transform(X);
        check(near_vec(rs.center_, { 2.5, 1.0 }) && near_vec(rs.scale_, { 1.5, 4.0 }), "RobustScaler median and IQR");
        rs.fit(X);
        check(near_vec(rs.inverse_transform(rs.transform(X)).vec_data(), X.vec_data(), 1e-12)
              && near(rz.vec_data()[0], -1.0),
              "RobustScaler transform / inverse");

        TensorXd row = np::array({ 3, 4 }, { 1, 2 });
        check(near_vec(data::normalize(row).vec_data(), { 0.6, 0.8 }), "normalize l2");
        check(near_vec(data::normalize(row, "l1").vec_data(), { 3.0 / 7, 4.0 / 7 }), "normalize l1");
        check(near_vec(data::normalize(row, "max").vec_data(), { 0.75, 1.0 }), "normalize max");

        TensorXd oh = data::one_hot(std::vector<int>{ 0, 2, 1 }, 3);
        TensorXd oh2 = data::one_hot(vec1({ 1, 0 }));             // classes = max label + 1
        check(near_vec(oh.vec_data(), { 1, 0, 0, 0, 0, 1, 0, 1, 0 }) && oh2.shape() == Shape({ 2, 2 }), "one_hot");
        TensorXd smooth = data::label_smoothing(oh, 0.3);          // 0.7 + 0.1 on the true class, 0.1 elsewhere
        check(near(smooth.vec_data()[0], 0.8) && near(smooth.vec_data()[1], 0.1), "label_smoothing");

        data::LabelEncoder<std::string> enc;
        std::vector<int> codes = enc.fit_transform({ "dog", "cat", "bird", "cat" });   // sorted: bird, cat, dog
        check(codes == std::vector<int>({ 2, 1, 0, 1 }) && enc.num_classes() == 3, "LabelEncoder fit_transform");
        check(enc.transform({ "dog" }) == std::vector<int>({ 2 })
              && enc.inverse_transform({ 0, 2 }) == std::vector<std::string>({ "bird", "dog" }),
              "LabelEncoder transform / inverse_transform");
        data::LabelEncoder<int> ienc;
        ienc.fit({ 30, 10, 20 });
        check(ienc.transform({ 20 }) == std::vector<int>({ 1 }), "LabelEncoder<int>");
        printf("standardized:\n%smin-max:\n%slabel_smoothing(0.3):\n%s", str(z).c_str(), str(m01).c_str(),
               str(smooth).c_str());
    }

    // =======================================================================
    section("data: CSV files (write_csv, read_csv, load_csv, Table)");
    {
        std::string path = tmp_path("api08_points.csv");
        TensorXd T = np::array({ 1.5, 2, 0, -3, 0.1, 1 }, { 3, 2 });
        data::write_csv(path, T, { "x", "label" });
        data::Table t = data::read_csv(path);                    // header row -> column names
        check(t.columns == std::vector<std::string>({ "x", "label" }) && near_vec(t.values.vec_data(), T.vec_data()),
              "write_csv / read_csv");
        check(near_vec(t.column("label").vec_data(), { 2, -3, 1 }), "Table::column");
        TensorXd just = data::load_csv(path, true);               // numbers only
        check(just.shape() == Shape({ 3, 2 }), "load_csv");

        // a hand-written file: comment line, quoted field, a text cell (NaN), ';' delimiter
        std::string path2 = tmp_path("api08_semicolon.csv");
        { std::ofstream f(path2); f << "# a comment\n\"a;b\";c\n1;n/a\n\n2.5;7\n"; }
        data::Table t2 = data::read_csv(path2, true, ';');
        check(t2.columns[0] == "a;b" && std::isnan(t2.values.vec_data()[1]) && near(t2.values.vec_data()[2], 2.5),
              "read_csv quoting / NaN / delimiter");
        data::write_csv(path2, vec1({ 4, 5 }));                   // 1-D: one column, no header
        check(near_vec(data::load_csv(path2).vec_data(), { 4, 5 }), "write_csv 1-D");
        std::filesystem::remove(path); std::filesystem::remove(path2);
        printf("read back %zu columns x %d rows: %s", t.columns.size(), t.values.shape()[0], str(t.values).c_str());
    }

    // =======================================================================
    section("metrics: classification (hand-computed)");
    {
        // confusion matrix [[1,1,0],[0,3,0],[1,0,2]]: tp (1,3,2), fp (1,1,0), fn (1,0,1)
        TensorXd yt = vec1({ 0, 0, 1, 1, 2, 2, 2, 1 }), yp = vec1({ 0, 1, 1, 1, 2, 0, 2, 1 });
        TensorXd cm = metrics::confusion_matrix(yt, yp);
        check(near_vec(cm.vec_data(), { 1, 1, 0, 0, 3, 0, 1, 0, 2 }), "confusion_matrix");
        // normalize "true": each row divided by its count (the per-class recall on the diagonal)
        TensorXd cm_true = metrics::confusion_matrix(yt, yp, {}, "true");
        check(near_vec(cm_true.vec_data(), { 0.5, 0.5, 0, 0, 1, 0, 1.0 / 3, 0, 2.0 / 3 }),
              "confusion_matrix normalize true");
        TensorXd cm_all = metrics::confusion_matrix(yt, yp, {}, "all");
        check(near(cm_all.vec_data()[4], 3.0 / 8), "confusion_matrix normalize all");
        check(near_vec(metrics::confusion_matrix(yt, yp, { 2, 0 }).vec_data(), { 2, 1, 0, 1 }),
              "confusion_matrix with labels");
        printf("confusion matrix:\n%s", str(cm).c_str());

        check(near(metrics::accuracy(yt, yp), 0.75), "accuracy");
        check(near(metrics::accuracy(std::vector<int>{ 1, 0 }, np::array({ 0.2, 0.8, 0.9, 0.1 }, { 2, 2 })), 1.0),
              "accuracy from scores");
        check(near(metrics::hamming_loss(yt, yp), 0.25), "hamming_loss");

        metrics::PRFS r = metrics::precision_recall_fscore_support(yt, yp);
        check(near_vec(r.precision.vec_data(), { 0.5, 0.75, 1.0 })
              && near_vec(r.recall.vec_data(), { 0.5, 1.0, 2.0 / 3 })
              && near_vec(r.fscore.vec_data(), { 0.5, 6.0 / 7, 0.8 }) && near_vec(r.support.vec_data(), { 2, 3, 3 })
              && near_vec(r.classes, { 0, 1, 2 }), "precision_recall_fscore_support");
        check(near(metrics::precision(yt, yp, "macro"), 0.75), "precision macro");
        check(near(metrics::recall(yt, yp, "weighted"), 0.75), "recall weighted (= accuracy)");
        check(near(metrics::f1(yt, yp, "macro"), (0.5 + 6.0 / 7 + 0.8) / 3), "f1 macro");
        check(near(metrics::f1(yt, yp, "micro"), 0.75), "f1 micro (= accuracy)");
        check(near(metrics::fbeta(yt, yp, 2.0, "macro"), (0.5 + 15.0 / 16 + 5.0 / 7) / 3), "fbeta(2) macro");
        double bal = (0.5 + 1 + 2.0 / 3) / 3;                      // mean recall
        check(near(metrics::balanced_accuracy(yt, yp), bal), "balanced_accuracy");
        check(near(metrics::balanced_accuracy(yt, yp, true), (bal - 1.0 / 3) / (2.0 / 3)),
              "balanced_accuracy adjusted");
        check(near(metrics::matthews_corrcoef(yt, yp), 26 / std::sqrt(42.0 * 40)), "matthews_corrcoef");
        check(near(metrics::cohen_kappa(yt, yp), 1 - 2 / 5.25), "cohen_kappa");
        check(near(metrics::cohen_kappa(yt, yp, "linear"), 1 - 3 / 6.5), "cohen_kappa linear");
        check(near(metrics::cohen_kappa(yt, yp, "quadratic"), 1 - 5.0 / 9), "cohen_kappa quadratic");
        check(near(metrics::jaccard(yt, yp, "macro"), (1.0 / 3 + 0.75 + 2.0 / 3) / 3), "jaccard macro");
        check(near(metrics::jaccard(yt, yp, "micro"), 0.6), "jaccard micro");

        // binary: positive class 1
        TensorXd bt = vec1({ 0, 1, 1, 0, 1 }), bp = vec1({ 0, 1, 0, 1, 1 });   // tp 2, fp 1, fn 1
        check(near(metrics::precision(bt, bp), 2.0 / 3) && near(metrics::recall(bt, bp), 2.0 / 3)
              && near(metrics::f1(bt, bp), 2.0 / 3), "binary precision / recall / f1");
        check(near(metrics::jaccard(bt, bp), 0.5), "binary jaccard");

        // top-k: row 0 ranks classes 0,1,2 (true 1); row 1 ranks 2 first (true 2); row 2 ranks 0,1,2 (true 2)
        TensorXd scores = np::array({ 0.5, 0.3, 0.2, 0.1, 0.2, 0.7, 0.6, 0.3, 0.1 }, { 3, 3 });
        TensorXd ytk = vec1({ 1, 2, 2 });
        check(near(metrics::top_k_accuracy(ytk, scores, 1), 1.0 / 3)
              && near(metrics::top_k_accuracy(ytk, scores, 2), 2.0 / 3)
              && near(metrics::top_k_accuracy(ytk, scores, 3), 1.0), "top_k_accuracy");

        std::string report = metrics::classification_report(yt, yp, { "cat", "dog", "bird" }, 3);
        check(report.find("macro avg") != std::string::npos && report.find("0.857") != std::string::npos,
              "classification_report");
        printf("%s", report.c_str());
    }

    // =======================================================================
    section("metrics: probabilities and ranking (hand-computed)");
    {
        TensorXd y = vec1({ 0, 0, 1, 1 }), s = vec1({ 0.1, 0.4, 0.35, 0.8 });
        double ll = -(std::log(0.9) + std::log(0.6) + std::log(0.35) + std::log(0.8)) / 4;
        check(near(metrics::log_loss(y, s), ll), "log_loss binary");
        check(near(metrics::log_loss(y, s, {}, false), 4 * ll), "log_loss sum");
        TensorXd probs = np::array({ 0.7, 0.2, 0.1, 0.1, 0.8, 0.1 }, { 2, 3 });
        check(near(metrics::log_loss(vec1({ 0, 2 }), probs, { 0, 1, 2 }), -(std::log(0.7) + std::log(0.1)) / 2),
              "log_loss multiclass");
        check(near(metrics::brier_score(y, s), (0.01 + 0.16 + 0.4225 + 0.04) / 4), "brier_score");

        metrics::RocCurve roc = metrics::roc_curve(y, s);
        check(near_vec(roc.fpr.vec_data(), { 0, 0, 0.5, 0.5, 1 }) && near_vec(roc.tpr.vec_data(), { 0, 0.5, 0.5, 1, 1 })
              && std::isinf(roc.thresholds.vec_data()[0]) && near(roc.thresholds.vec_data()[1], 0.8), "roc_curve");
        check(near(metrics::auc(roc.fpr, roc.tpr), 0.75) && near(metrics::roc_auc(y, s), 0.75), "auc / roc_auc");
        metrics::RocCurve all = metrics::roc_curve(y, s, 1, false);
        check(all.fpr.vec_data().size() == 5, "roc_curve without drop_intermediate");

        metrics::PrCurve pr = metrics::precision_recall_curve(y, s);
        check(near_vec(pr.precision.vec_data(), { 0.5, 2.0 / 3, 0.5, 1, 1 })
              && near_vec(pr.recall.vec_data(), { 1, 1, 0.5, 0.5, 0 })
              && near_vec(pr.thresholds.vec_data(), { 0.1, 0.35, 0.4, 0.8 }), "precision_recall_curve");
        check(near(metrics::average_precision(y, s), 0.5 * 1 + 0.5 * 2.0 / 3), "average_precision");

        // multiclass ROC AUC: scores that rank every sample correctly give 1
        TensorXd ym = vec1({ 0, 1, 2, 0, 1, 2 });
        TensorXd sm = np::array({ 0.8, 0.1, 0.1, 0.2, 0.7, 0.1, 0.1, 0.2, 0.7,
                                  0.6, 0.3, 0.1, 0.3, 0.5, 0.2, 0.2, 0.2, 0.6 }, { 6, 3 });
        check(near(metrics::roc_auc(ym, sm), 1.0) && near(metrics::roc_auc(ym, sm, "ovo"), 1.0)
              && near(metrics::roc_auc(ym, sm, "ovr", "weighted"), 1.0), "roc_auc multiclass ovr / ovo / weighted");
        printf("ROC points %zu, AUC %.3f, average precision %.4f, log loss %.4f, Brier %.6f\n",
               roc.fpr.vec_data().size(), metrics::roc_auc(y, s), metrics::average_precision(y, s),
               metrics::log_loss(y, s), metrics::brier_score(y, s));
    }

    // =======================================================================
    section("metrics: regression (hand-computed)");
    {
        TensorXd t = vec1({ 3, -0.5, 2, 7 }), p = vec1({ 2.5, 0.0, 2, 8 });   // errors 0.5, 0.5, 0, 1
        double mse = metrics::mean_squared_error(t, p), rmse = metrics::root_mean_squared_error(t, p);
        double mae = metrics::mean_absolute_error(t, p), mape = metrics::mean_absolute_percentage_error(t, p);
        double medae = metrics::median_absolute_error(t, p), maxe = metrics::max_error(t, p);
        double r2 = metrics::r2(t, p), ev = metrics::explained_variance(t, p);
        check(near(mse, 0.375), "mean_squared_error");
        check(near(rmse, std::sqrt(0.375)), "root_mean_squared_error");
        check(near(mae, 0.5), "mean_absolute_error");
        check(near(mape, (0.5 / 3 + 1 + 0 + 1.0 / 7) / 4), "mean_absolute_percentage_error");
        check(near(medae, 0.5), "median_absolute_error");
        check(near(maxe, 1.0), "max_error");
        // mean 2.875, total sum of squares 29.1875, residual sum of squares 1.5
        check(near(r2, 1 - 1.5 / 29.1875), "r2");
        // residuals (0.5, -0.5, 0, -1): mean -0.25, variance 0.3125; var(t) 7.296875
        check(near(ev, 1 - 0.3125 / 7.296875), "explained_variance");
        // (N, K): each output separately, then the mean
        TensorXd t2 = np::array({ 1, 10, 2, 20 }, { 2, 2 }), p2 = np::array({ 1, 12, 2, 20 }, { 2, 2 });
        check(near(metrics::mean_absolute_error(t2, p2), (0 + 1) / 2.0), "multi-output metrics are averaged");
        printf("MSE %.4f RMSE %.4f MAE %.4f MAPE %.4f MedAE %.2f max %.1f R^2 %.6f EV %.6f\n",
               mse, rmse, mae, mape, medae, maxe, r2, ev);
    }

    // =======================================================================
    section("train: AverageMeter, snapshot / restore, EarlyStopping");
    {
        train::AverageMeter meter;                               // mean weighted by batch size
        meter.update(0.5, 32); meter.update(0.3, 32); meter.update(0.2, 16);
        check(near(meter.avg(), (0.5 * 32 + 0.3 * 32 + 0.2 * 16) / 80) && near(meter.last, 0.2), "AverageMeter");
        meter.reset();
        check(meter.avg() == 0 && meter.count == 0, "AverageMeter::reset");

        train::set_seed(3);
        nn::Linear model(2, 1);
        train::Snapshot snap = train::snapshot(model);           // copies of weight and bias
        std::vector<double> w0 = model.weight.value().vec_data();
        model.weight.value().vec_data()[0] += 1.0;
        train::restore(model, snap);
        check(snap.size() == 2 && near_vec(model.weight.value().vec_data(), w0), "snapshot / restore");

        train::EarlyStopping stop(2);                            // lower is better, patience 2
        double val[] = { 1.0, 0.8, 0.85, 0.82, 0.9 };
        int stopped_at = -1;
        for (int e = 0 ; e < 5 ; e++) {
            model.weight.value().vec_data()[0] = 10.0 + e;       // pretend training changed the weights
            if (stop.step(val[e], model)) { stopped_at = e; break; }
        }
        check(stopped_at == 3 && near(stop.best, 0.8) && stop.best_epoch == 1 && stop.stopped, "EarlyStopping");
        check(stop.improved(0.7) && !stop.improved(0.8), "EarlyStopping::improved");
        stop.restore(model);                                     // weights from epoch 1
        check(near(model.weight.value().vec_data()[0], 11.0), "EarlyStopping::restore");

        train::EarlyStopping acc_stop(1, 0.01, "max");           // higher is better, must gain > 0.01
        acc_stop.step(0.90, &model);
        check(!acc_stop.step(0.95) && acc_stop.step(0.955), "EarlyStopping max mode with min_delta");
        printf("early stopping after epoch %d, best %.2f at epoch %d; meter reset\n", stopped_at, stop.best,
               stop.best_epoch);
    }

    // =======================================================================
    section("train: ModelEMA");
    {
        train::set_seed(4);
        nn::Linear model(2, 1);
        std::vector<double> w0 = model.weight.value().vec_data();
        train::ModelEMA ema(model, 0.5);                          // ema = 0.5 * ema + 0.5 * w
        for (auto & v : model.weight.value().vec_data()) v += 2.0;
        ema.update(model);
        check(ema.updates() == 1 && near(ema.current_decay(), 0.5), "ModelEMA updates / current_decay");
        check(near(ema.shadow()[0].vec_data()[0], w0[0] + 1.0), "ModelEMA average");
        ema.swap(model);                                          // evaluate with the averaged weights ...
        check(near(model.weight.value().vec_data()[0], w0[0] + 1.0), "ModelEMA::swap");
        ema.swap(model);                                          // ... and back
        check(near(model.weight.value().vec_data()[0], w0[0] + 2.0), "ModelEMA::swap twice undoes");
        nn::Linear eval_model(2, 1);
        ema.copy_to(eval_model);
        check(near(eval_model.weight.value().vec_data()[0], w0[0] + 1.0), "ModelEMA::copy_to");
        train::ModelEMA warm(model, 0.999, true);                 // warm-up: min(decay, (1 + n) / (10 + n))
        check(near(warm.current_decay(), 0.1), "ModelEMA warm-up decay");
        printf("EMA decay %.2f, warm-up decay at start %.2f, shadow weight[0] %.4f\n", ema.current_decay(),
               warm.current_decay(), ema.shadow()[0].vec_data()[0]);
    }

    // =======================================================================
    section("train: gradcheck");
    {
        np::random::seed(5);
        auto f = [](const std::vector<Variable> & in) { return sum(tanh(matmul(in[0], in[1]))); };
        train::GradcheckResult good = train::gradcheck(f, { np::random::randn({ 3, 4 }), np::random::randn({ 4, 2 }) });
        check(good.ok && good.max_abs_error < 1e-6, "gradcheck passes for built-in ops");
        // a custom op with a wrong gradient (x instead of 2x) is caught
        auto bad_square = [](const std::vector<Variable> & in) {
            TensorXd x = in[0].value();
            return ag::make_op("bad_square", np::square(x), { in[0] },
                               [x](const TensorXd & g) { return ag::grads(np::multiply(g, x)); });
        };
        // eps, atol, rtol
        train::GradcheckResult bad = train::gradcheck(bad_square, { np::array({ 1.0, 2.0 }) }, 1e-6, 1e-5, 1e-3);
        check(!bad.ok && !bad.message.empty() && bad.max_rel_error > 0.4, "gradcheck catches a wrong gradient");
        printf("good: ok %d, max abs error %.2e; bad: ok %d, max rel error %.2f\n  %s\n", (int)good.ok,
               good.max_abs_error, (int)bad.ok, bad.max_rel_error, bad.message.c_str());
    }

    // =======================================================================
    section("train: fit, evaluate, predict (linear regression)");
    {
        train::set_seed(6);
        // y = 2 x0 - x1 + 0.5
        TensorXd X = np::random::randn({ 64, 2 });
        std::vector<double> yv(64);
        for (int i = 0 ; i < 64 ; i++) yv[i] = 2 * X.vec_data()[2 * i] - X.vec_data()[2 * i + 1] + 0.5;
        TensorXd y(std::move(yv), { 64, 1 });
        auto sp = data::train_test_split(X, y, 0.25, 9);
        data::TensorDataset tr(sp.X_train, sp.y_train), va(sp.X_test, sp.y_test);
        data::DataLoader tr_loader(tr, 16, true), va_loader(va, 16);

        nn::Linear model(2, 1);
        optim::SGD opt(model.parameters(), 0.1, 0.5);          // momentum 0.5
        optim::StepLR sched(opt, 1, 0.995);                        // stepped once per batch below
        optim::ReduceLROnPlateau plateau(opt, 0.5, 3);
        train::EarlyStopping stop(10, 1e-12);
        train::ModelEMA ema(model, 0.5);
        train::LossFn loss_fn = [](nn::Module & m, const data::Batch & b) {
            return mse_loss(m(Variable(b[0])), Variable(b[1]));
        };
        train::MetricFn abs_err = [](nn::Module & m, const data::Batch & b) -> std::pair<double, double> {
            TensorXd out = m(Variable(b[0])).value();               // sum of |error| and the sample count
            return { np::sum(np::abs(np::subtract(out, b[1]))).item(), (double)b[0].shape()[0] };
        };
        int callbacks = 0;
        train::FitOptions o;
        o.epochs = 60;
        o.scheduler = &sched;
        o.scheduler_per_batch = true;
        o.plateau = &plateau;                                     // stepped with the validation loss
        o.clip_grad_norm = 10.0;
        o.early_stopping = &stop;
        o.ema = &ema;                                             // validation uses the averaged weights
        o.metric = abs_err;
        o.verbose = false;                                        // true prints one line per epoch
        o.on_epoch_end = [&](int epoch, double tl, double vl) {
            callbacks++;
            if (epoch % 10 == 0) printf("  epoch %2d  train loss %.3e  val loss %.3e\n", epoch, tl, vl);
        };
        train::History h = train::fit(model, opt, tr_loader, loss_fn, o, &va_loader);
        printf("epochs run %d (stopped early %d), train loss %.2e -> %.2e, final lr %.3g\n", h.epochs_run,
               (int)h.stopped_early, h.train_loss.front(), h.train_loss.back(), h.lr.back());
        size_t n = (size_t)h.epochs_run;
        check(h.train_loss.size() == n && h.val_loss.size() == n && h.val_metric.size() == n && h.lr.size() == n
              && callbacks == h.epochs_run, "History");
        check(h.train_loss.back() < 1e-4 * h.train_loss.front(), "fit drives the training loss down");
        double val_loss = train::evaluate(model, va_loader, loss_fn);
        double val_mae = train::evaluate_metric(model, va_loader, abs_err);
        check(val_loss < 1e-4 && val_mae < 1e-2, "evaluate / evaluate_metric");
        TensorXd pred = train::predict(model, sp.X_test, 5);       // batches of 5, stacked
        check(pred.shape() == Shape({ 16, 1 }) && near(metrics::r2(sp.y_test, pred), 1.0, 1e-4), "predict");
        printf("learned w = (%.4f, %.4f), b = %.4f; validation MSE %.2e, MAE %.2e\n",
               model.weight.value().vec_data()[0], model.weight.value().vec_data()[1],
               model.bias->value().item(), val_loss, val_mae);
    }

    // =======================================================================
    section("train: fit with accuracy_metric (classification)");
    {
        train::set_seed(8);
        // two Gaussian blobs at (-2, -2) and (2, 2)
        TensorXd X = np::concatenate({ np::subtract(np::random::randn({ 40, 2 }), 2.0),
                                       np::add(np::random::randn({ 40, 2 }), 2.0) }, 0);
        std::vector<double> lab(80, 0.0); for (int i = 40 ; i < 80 ; i++) lab[i] = 1;
        TensorXd y = vec1(lab);
        auto sp = data::train_test_split(X, y, 0.25, 2, true);
        data::TensorDataset tr(sp.X_train, sp.y_train), va(sp.X_test, sp.y_test);
        data::DataLoader tr_loader(tr, 20, true), va_loader(va, 20);
        nn::Sequential model;
        model.add<nn::Linear>(2, 8).add<nn::Tanh>().add<nn::Linear>(8, 2);
        optim::Adam opt(model.parameters(), 0.05);
        optim::CosineAnnealingLR cosine(opt, 30);
        train::EarlyStopping stop(10, 0.0, "max");                // watches the validation metric
        train::FitOptions o;
        o.epochs = 30; o.scheduler = &cosine; o.early_stopping = &stop; o.verbose = false;
        o.metric = train::accuracy_metric();                      // argmax of the (N, C) outputs vs batch[1]
        auto loss_fn = [](nn::Module & m, const data::Batch & b) {
            return cross_entropy(m(Variable(b[0])), data::to_labels(b[1]));
        };
        train::History h = train::fit(model, opt, tr_loader, loss_fn, o, &va_loader);
        TensorXd logits = train::predict(model, sp.X_test);
        double acc = metrics::accuracy(sp.y_test, logits);
        check(acc >= 0.95 && near(acc, train::evaluate_metric(model, va_loader, train::accuracy_metric())),
              "classification fit");
        printf("%d epochs, best val accuracy %.3f at epoch %d, test accuracy %.3f\n", h.epochs_run, stop.best,
               stop.best_epoch, acc);
    }

    printf("\n%d/%d checks passed\n", checks - failed, checks);
    return failed ? 1 : 0;
}
