/*
    API example: nn.hpp -- nn::Module, hooks, nn::Parameter, Sequential / Lambda, the layers and
    activations defined in nn.hpp, nn::init, and the attention helpers.

    Every public name of nn.hpp is used at least once, and results are checked against closed
    forms or hand-written reference code (plain loops over the raw data).
*/
#include "tensorlib.hpp"
#include <cstdio>
#include <cmath>
#include <filesystem>
#include <functional>
#include <map>
#include <string>
#include <vector>

static int checks = 0, failed = 0;
static void check(bool ok, const char * what) {
    checks++;
    if (!ok) { failed++; printf("FAILED: %s\n", what); }
}
static void section(const char * s) { printf("\n=== %s ===\n", s); }

// ---- small reference helpers (independent of the library's own ops) ----------------------
static bool close(const TensorXd & a, const TensorXd & b, double tol = 1e-9) {
    if (a.shape() != b.shape()) return false;
    for (size_t i = 0 ; i < a.vec_data().size() ; i++)
        if (std::fabs(a.vec_data()[i] - b.vec_data()[i]) > tol * (1 + std::fabs(b.vec_data()[i]))) return false;
    return true;
}
static double mean_of(const std::vector<double> & v) { double s = 0; for (double x : v) s += x; return s / v.size(); }
static double std_of(const std::vector<double> & v) {
    double m = mean_of(v), s = 0; for (double x : v) s += (x - m) * (x - m); return std::sqrt(s / v.size());
}
static double max_abs(const std::vector<double> & v) { double m = 0; for (double x : v) m = std::max(m, std::fabs(x)); return m; }
// (n, k) x (k, m), row-major
static TensorXd mm(const TensorXd & A, const TensorXd & B) {
    int n = A.shape()[0], k = A.shape()[1], m = B.shape()[1];
    std::vector<double> out((size_t)n * m, 0.0);
    for (int i = 0 ; i < n ; i++) for (int j = 0 ; j < m ; j++) {
        double s = 0; for (int t = 0 ; t < k ; t++) s += A.vec_data()[(size_t)i * k + t] * B.vec_data()[(size_t)t * m + j];
        out[(size_t)i * m + j] = s;
    }
    return TensorXd(std::move(out), {n, m});
}
static TensorXd transpose2(const TensorXd & A) {
    int n = A.shape()[0], m = A.shape()[1];
    std::vector<double> out((size_t)n * m);
    for (int i = 0 ; i < n ; i++) for (int j = 0 ; j < m ; j++) out[(size_t)j * n + i] = A.vec_data()[(size_t)i * m + j];
    return TensorXd(std::move(out), {m, n});
}
static double sigm(double x) { return 1.0 / (1.0 + std::exp(-x)); }
static std::string tmp_path(const char * name) { return (std::filesystem::temp_directory_path() / name).string(); }

// ---- models used in the Module sections ---------------------------------------------------
// A block with its own parameter and buffer plus two sub-modules
struct Block : nn::Module {
    nn::Linear fc{3, 4};
    nn::BatchNorm1d bn{4};
    Variable & scale;                       // registered through the protected register_parameter
    TensorXd counter;                       // a buffer: saved in state_dict, not trained
    Block() : scale(register_parameter("scale", nn::init::ones({4}))), counter(nn::init::zeros({1})) {
        register_module("fc", fc);
        register_module("bn", bn);
        register_buffer("counter", counter);
    }
    Variable forward(const Variable & x) override { return bn(fc(x)) * scale; }
};
struct Net : nn::Module {
    Block block;
    nn::Linear head{4, 2};
    Net() { register_module("block", block); register_module("head", head); }
    Variable forward(const Variable & x) override { return head(ag::relu(block(x))); }
};

int main() {
#ifdef _WIN32
    setvbuf(stdout, nullptr, _IONBF, 0);
#else
    setvbuf(stdout, nullptr, _IOLBF, 0);
#endif
    ag::manual_seed(42);
    np::random::seed(42);

    // =========================================================================================
    section("nn::Parameter and the Module tree");
    {
        // nn::Parameter: a leaf Variable that requires a gradient (torch.nn.Parameter)
        Variable p = nn::Parameter(nn::init::ones({2, 2}));
        Variable q = nn::Parameter(nn::init::ones({2}), false);
        check(p.requires_grad() && !q.requires_grad(), "Parameter: requires_grad flag");

        Net net;
        // parameters / named_parameters: own parameters first, then sub-modules in registration order
        auto np_ = net.named_parameters();
        std::vector<std::string> pnames;
        for (auto & [n, v] : np_) pnames.push_back(n);
        std::vector<std::string> expect = { "block.scale", "block.fc.weight", "block.fc.bias", "block.bn.weight",
                                            "block.bn.bias", "head.weight", "head.bias" };
        check(pnames == expect, "named_parameters: names and order");
        check(net.parameters().size() == 7, "parameters(): 7 tensors");
        // num_parameters = 3*4+4 (fc) + 4+4 (bn) + 4 (scale) + 4*2+2 (head) = 38
        printf("num_parameters = %zu\n", net.num_parameters());
        check(net.num_parameters() == 38, "num_parameters == 38");
        // a prefix is prepended to every name
        check(net.block.named_parameters("m.")[0].first == "m.scale", "named_parameters(prefix)");

        // buffers / named_buffers
        std::vector<std::string> bnames;
        for (auto & [n, b] : net.named_buffers()) bnames.push_back(n);
        check((bnames == std::vector<std::string>{ "block.counter", "block.bn.running_mean", "block.bn.running_var" }),
              "named_buffers: names");
        check(net.buffers().size() == 3 && net.buffers()[1] == &net.block.bn.running_mean, "buffers(): pointers");

        // children / named_children: direct sub-modules only
        auto nc = net.named_children();
        check(nc.size() == 2 && nc[0].first == "block" && nc[1].second == &net.head, "named_children");
        check(net.children().size() == 2 && net.children()[0] == &net.block, "children");
        // modules / named_modules: the whole tree, this module first (with an empty name)
        std::vector<std::string> mnames;
        for (auto & [n, m] : net.named_modules()) mnames.push_back(n);
        check((mnames == std::vector<std::string>{ "", "block", "block.fc", "block.bn", "head" }), "named_modules");
        check(net.modules().size() == 5 && net.modules()[0] == &net, "modules()");

        // name(): the class name as PyTorch prints it
        printf("names: %s %s %s %s\n", net.name().c_str(), net.block.name().c_str(), net.head.name().c_str(),
               net.block.bn.name().c_str());
        check(net.name() == "Net" && net.head.name() == "Linear" && net.block.bn.name() == "BatchNorm", "name()");

        // apply: children first (post-order), then the module itself
        std::vector<std::string> visited;
        net.apply([&](nn::Module & m) { visited.push_back(m.name()); });
        check((visited == std::vector<std::string>{ "Linear", "BatchNorm", "Block", "Linear", "Net" }), "apply order");
        // a typical use: re-initialize every Linear layer
        net.apply([](nn::Module & m) {
            if (auto * l = dynamic_cast<nn::Linear *>(&m)) { nn::init::xavier_uniform_(l->weight); nn::init::zeros_(*l->bias); }
        });
        check(max_abs(net.head.bias->value().vec_data()) == 0.0, "apply: re-initialized biases");

        // get_submodule / get_parameter / get_buffer take dotted paths
        check(&net.get_submodule("block.fc") == &net.block.fc, "get_submodule");
        check(&net.get_parameter("block.fc.weight").value() == &net.block.fc.weight.value(), "get_parameter");
        check(&net.get_buffer("block.bn.running_mean") == &net.block.bn.running_mean, "get_buffer");
        bool threw = false;
        try { net.get_submodule("block.nope"); } catch (const std::invalid_argument &) { threw = true; }
        check(threw, "get_submodule: unknown path throws");

        // find_parameter / find_buffer / find_child: local name lookup, nullptr when absent
        check(net.block.find_parameter("scale") != nullptr && net.block.find_parameter("nope") == nullptr, "find_parameter");
        check(net.block.find_buffer("counter") == &net.block.counter, "find_buffer");
        check(net.find_child("head") == &net.head && net.find_child("x") == nullptr, "find_child");

        // forward vs operator(): operator() runs hooks, then forward
        Variable x(np::random::randn({5, 3}));
        net.eval();
        check(close(net(x).value(), net.forward(x).value()) && close(net.operator()(x).value(), net(x).value()),
              "operator() == forward without hooks");
    }

    // =========================================================================================
    section("Module: adding and removing parameters, buffers and sub-modules");
    {
        nn::Module bag;                                     // a plain container module
        Variable & w = bag.add_parameter("w", nn::init::constant({2, 3}, 0.5));
        Variable & frozen = bag.add_parameter("frozen", nn::init::ones({3}), false);
        check(w.requires_grad() && !frozen.requires_grad(), "add_parameter(requires_grad)");
        TensorXd stats = nn::init::zeros({4});
        bag.add_buffer("stats", stats);                     // the module keeps a pointer: stats must outlive it
        TensorXd & owned = bag.add_owned_buffer("steps", nn::init::constant({1}, 7.0));   // storage owned by bag
        auto lin = bag.add_module("lin", nn::make<nn::Linear>(3, 2));                    // shared ownership
        check(bag.find_buffer("stats") == &stats && owned.item() == 7.0, "add_buffer / add_owned_buffer");
        check(bag.find_child("lin") == lin.get(), "add_module");
        printf("bag: %zu parameters in %zu tensors, %zu buffers, %zu children\n", bag.num_parameters(),
               bag.parameters().size(), bag.buffers().size(), bag.children().size());
        check(bag.num_parameters() == 6 + 3 + 6 + 2, "bag num_parameters");

        check(bag.remove_parameter("frozen") && !bag.remove_parameter("frozen"), "remove_parameter (once)");
        check(bag.remove_buffer("stats") && bag.find_buffer("stats") == nullptr, "remove_buffer");
        check(bag.remove_module("lin") && bag.children().empty(), "remove_module");
        check(bag.parameters().size() == 1 && bag.state_dict().size() == 2, "after removal: w and steps remain");
        check(bag.find_parameter("w") == &w, "references to remaining slots stay valid");
    }

    // =========================================================================================
    section("Module: state_dict, load_state_dict, save / load");
    {
        ag::manual_seed(1);
        Net a;
        ag::manual_seed(2);
        Net b;
        // state_dict: parameters then buffers of each module, then its children
        auto sd = a.state_dict();
        std::vector<std::string> keys;
        for (auto & [n, t] : sd) keys.push_back(n);
        check(sd.size() == 10 && keys[0] == "block.scale" && keys[1] == "block.counter" && keys.back() == "head.bias",
              "state_dict: keys and order");
        a.block.counter.vec_data()[0] = 3.0;                // buffers round-trip too
        std::map<std::string, TensorXd> copy;
        for (auto & [n, t] : a.state_dict()) copy[n] = *t;

        Variable x(np::random::randn({6, 3}));
        a.eval(); b.eval();
        check(!close(a(x).value(), b(x).value()), "different seeds give different nets");
        nn::Module::IncompatibleKeys r = b.load_state_dict(copy);   // strict by default
        check(r.missing_keys.empty() && r.unexpected_keys.empty(), "strict load: no incompatible keys");
        check(close(a(x).value(), b(x).value()) && b.block.counter.item() == 3.0, "state_dict round trip");

        // non-strict: report what does not match instead of throwing
        auto partial = copy;
        partial.erase("head.bias");
        partial["extra.weight"] = nn::init::ones({1});
        auto r2 = b.load_state_dict(partial, false);
        printf("non-strict: missing %s, unexpected %s\n", r2.missing_keys[0].c_str(), r2.unexpected_keys[0].c_str());
        check(r2.missing_keys == std::vector<std::string>{ "head.bias" } &&
              r2.unexpected_keys == std::vector<std::string>{ "extra.weight" }, "IncompatibleKeys contents");
        bool threw = false;
        try { b.load_state_dict(partial); } catch (const std::invalid_argument & e) { threw = true; printf("strict: %s\n", e.what()); }
        check(threw, "strict load_state_dict throws on mismatched keys");
        threw = false;
        auto bad = copy; bad["head.bias"] = nn::init::ones({3});
        try { b.load_state_dict(bad); } catch (const std::invalid_argument &) { threw = true; }
        check(threw, "load_state_dict throws on a shape mismatch");

        // save / load: a binary checkpoint of the state_dict
        std::string path = tmp_path("tensor_api_06_module.ckpt");
        a.save(path);
        ag::manual_seed(3);
        Net c; c.eval();
        c.load(path);
        std::filesystem::remove(path);
        check(close(a(x).value(), c(x).value()) && c.block.counter.item() == 3.0, "save / load round trip");
        // load throws, like load_state_dict, instead of aborting
        threw = false;
        try { c.load(tmp_path("tensor_api_06_no_such_file.ckpt")); } catch (const std::runtime_error &) { threw = true; }
        check(threw, "load of a missing file throws std::runtime_error");
    }

    // =========================================================================================
    section("Module: train / eval, zero_grad, requires_grad_");
    {
        Net net;
        check(net.is_training() && net.block.bn.is_training(), "modules start in training mode");
        net.eval();                                         // recursive
        check(!net.is_training() && !net.block.bn.is_training(), "eval() reaches sub-modules");
        net.train();
        check(net.block.fc.is_training(), "train() reaches sub-modules");
        net.train(false);
        check(!net.head.is_training(), "train(false) == eval()");

        Variable x(np::random::randn({4, 3}));
        ag::sum(net(x)).backward();
        check(net.head.weight.has_grad(), "backward fills parameter gradients");
        net.zero_grad();
        bool none = true; for (auto & p : net.parameters()) none = none && !p.has_grad();
        check(none, "zero_grad clears every gradient");

        net.requires_grad_(false);                          // freeze everything
        bool all_off = true; for (auto & p : net.parameters()) all_off = all_off && !p.requires_grad();
        check(all_off && !net(x).requires_grad(), "requires_grad_(false) freezes the model");
        net.requires_grad_();
        check(net.head.weight.requires_grad(), "requires_grad_() unfreezes");
    }

    // =========================================================================================
    section("Module hooks: forward pre / forward, order, prepend, removal");
    {
        nn::Linear fc(3, 2);
        Variable x(np::random::randn({4, 3}));
        std::vector<std::string> log;

        // a pre-hook with no arguments runs before every call (used by weight_norm and friends)
        int plain = 0;
        nn::RemovableHandle h0 = fc.register_forward_pre_hook([&] { plain++; });
        // a pre-hook (Module &, input) may return a replacement input
        nn::RemovableHandle h1 = fc.register_forward_pre_hook([&](nn::Module &, const Variable & in) {
            log.push_back("pre"); return in * 2.0;
        });
        // forward hooks run in registration order; prepend = true puts one in front
        auto h2 = fc.register_forward_hook([&](nn::Module &, const Variable &, const Variable &) { log.push_back("fwd A"); });
        auto h3 = fc.register_forward_hook([&](nn::Module &, const Variable &, const Variable &) { log.push_back("fwd B"); },
                                           true);
        // a forward hook may return a replacement output
        auto h4 = fc.register_forward_hook([&](nn::Module &, const Variable &, const Variable & out) {
            log.push_back("fwd C"); return out + 1.0;
        });
        // a global hook runs before the module's own hooks
        auto g1 = nn::register_module_forward_hook([&](nn::Module & m, const Variable &, const Variable &) {
            log.push_back("global " + m.name());
        });
        auto g0 = nn::register_module_forward_pre_hook([&](nn::Module &, const Variable &) { log.push_back("global pre"); });

        Variable y = fc(x);
        std::string joined; for (auto & s : log) joined += s + "; ";
        printf("hook order: %s\n", joined.c_str());
        check((log == std::vector<std::string>{ "global pre", "pre", "global Linear", "fwd B", "fwd A", "fwd C" }),
              "hook order: global first, prepend honored");
        check(plain == 1, "plain pre-hook ran once");
        check(close(y.value(), (fc.forward(x * 2.0) + 1.0).value()), "pre-hook input and forward-hook output replaced");

        // remove(): the hook is gone; a second remove() does nothing
        for (auto * h : { &h0, &h1, &h2, &h3, &h4, &g0, &g1 }) h->remove();
        h1.remove();
        nn::RemovableHandle empty; empty.remove();          // a default handle is a no-op
        log.clear();
        check(close(fc(x).value(), fc.forward(x).value()) && log.empty() && plain == 1, "removed hooks do not run");

        // global pre-hook on a Sequential: it runs for the container and for every layer inside
        nn::Sequential ids{ nn::make<nn::Identity>(), nn::make<nn::Identity>() };
        auto add1 = nn::register_module_forward_pre_hook([](nn::Module &, const Variable & in) { return in + 1.0; });
        Variable z = ids(x);
        add1.remove();
        check(close(z.value(), (x + 3.0).value()), "global pre-hook: Sequential + 2 layers -> x + 3");
    }

    // =========================================================================================
    section("Module hooks: backward");
    {
        nn::Linear fc(3, 2);
        Variable x(np::random::randn({4, 3}), true);
        TensorXd seen_go, seen_gi;
        // full backward pre-hook: sees grad_output and may replace it (here: doubled)
        auto hb0 = fc.register_full_backward_pre_hook([&](nn::Module &, const TensorXd & go) {
            return np::multiply(go, 2.0);
        });
        // full backward hook: sees grad_input (gradient w.r.t. the module input) and grad_output
        auto hb1 = fc.register_full_backward_hook([&](nn::Module &, const TensorXd & gi, const TensorXd & go) {
            seen_gi = gi; seen_go = go;
        });
        ag::sum(fc(x)).backward();
        // d sum(x W + b) / dx = ones (4,2) @ W^T; doubled by the pre-hook
        TensorXd expect_gi = np::multiply(mm(nn::init::ones({4, 2}), transpose2(fc.weight.value())), 2.0);
        check(close(seen_go, nn::init::constant({4, 2}, 2.0)), "backward hook sees the replaced grad_output");
        check(close(seen_gi, expect_gi) && close(x.grad(), expect_gi), "grad_input == 2 * ones @ W^T == x.grad");

        // input that needs no gradient: the backward hook gets an empty grad_input
        Variable xc(np::random::randn({4, 3}));
        seen_gi = nn::init::ones({1});
        ag::sum(fc(xc)).backward();
        check(seen_gi.vec_data().empty(), "grad_input is empty when the input needs no gradient");
        hb0.remove(); hb1.remove();

        // the deprecated register_backward_hook behaves like the full hook
        int bw = 0;
        auto hb2 = fc.register_backward_hook([&](nn::Module &, const TensorXd &, const TensorXd &) { bw++; });
        // global backward hooks
        int gpre = 0, gfull = 0, gold = 0;
        auto gb0 = nn::register_module_full_backward_pre_hook([&](nn::Module &, const TensorXd &) { gpre++; });
        auto gb1 = nn::register_module_full_backward_hook([&](nn::Module &, const TensorXd &, const TensorXd &) { gfull++; });
        auto gb2 = nn::register_module_backward_hook([&](nn::Module &, const TensorXd &, const TensorXd &) { gold++; });
        x.zero_grad();
        ag::sum(fc(x)).backward();
        check(bw == 1 && gpre == 1 && gfull == 1 && gold == 1, "every backward hook ran once");
        // a backward hook may replace grad_input
        auto hz = fc.register_full_backward_hook([](nn::Module &, const TensorXd & gi, const TensorXd &) {
            return np::multiply(gi, 0.0);
        });
        x.zero_grad();
        ag::sum(fc(x)).backward();
        check(max_abs(x.grad().vec_data()) == 0.0, "backward hook replaced grad_input with zeros");
        for (auto * h : { &hb2, &gb0, &gb1, &gb2, &hz }) h->remove();
    }

    // =========================================================================================
    section("Global registration hooks and nn::hooks types");
    {
        std::vector<std::string> regs;
        // parameter registration hooks may change the new parameter in place: zero every bias
        nn::hooks::ParameterReg on_param = [&](nn::Module & m, const std::string & n, Variable & p) {
            regs.push_back(m.name() + "." + n);
            if (n == "bias") nn::init::zeros_(p);
        };
        nn::hooks::BufferReg on_buffer = [&](nn::Module &, const std::string & n, TensorXd &) { regs.push_back("buf " + n); };
        nn::hooks::ModuleReg on_module = [&](nn::Module &, const std::string & n, nn::Module & child) {
            regs.push_back("mod " + n + ":" + child.name());
        };
        auto r1 = nn::register_module_parameter_registration_hook(on_param);
        auto r2 = nn::register_module_buffer_registration_hook(on_buffer);
        nn::Linear l(3, 2);
        nn::BatchNorm bn(2);
        r1.remove();
        auto r3 = nn::register_module_module_registration_hook(on_module);
        nn::FeedForward ff(4, 8);
        r2.remove(); r3.remove();
        std::string joined; for (auto & s : regs) joined += s + "; ";
        printf("registrations: %s\n", joined.c_str());
        check((regs == std::vector<std::string>{ "Linear.weight", "Linear.bias", "BatchNorm.weight", "BatchNorm.bias",
                                                 "buf running_mean", "buf running_var", "mod fc1:Linear", "mod fc2:Linear" }),
              "registration hooks: names and order");
        check(max_abs(l.bias->value().vec_data()) == 0.0, "parameter registration hook zeroed the bias");

        // nn::hooks::forward_pre / forward / backward_pre / backward wrap callables that return void, the
        // value or std::optional of it into the std::function types ForwardPre / Forward / BackwardPre / Backward
        Variable v(np::array({1.0, 2.0}));
        nn::hooks::ForwardPre fp = nn::hooks::forward_pre([](nn::Module &, const Variable & in) { return in * 3.0; });
        nn::hooks::Forward fw = nn::hooks::forward([](nn::Module &, const Variable &, const Variable &) {});
        nn::hooks::BackwardPre bp = nn::hooks::backward_pre([](nn::Module &, const TensorXd & g) {
            return std::optional<TensorXd>(np::multiply(g, -1.0));
        });
        nn::hooks::Backward bk = nn::hooks::backward([](nn::Module &, const TensorXd &, const TensorXd &) {
            return std::optional<TensorXd>();
        });
        auto o1 = fp(l, v); auto o2 = fw(l, v, v); auto o3 = bp(l, v.value()); auto o4 = bk(l, v.value(), v.value());
        check(o1 && o1->value().vec_data()[1] == 6.0, "hooks::forward_pre: value -> optional with value");
        check(!o2 && !o4, "hooks::forward / backward: void or nullopt -> no replacement");
        check(o3 && o3->vec_data()[0] == -1.0, "hooks::backward_pre: optional passed through");

        // nn::hooks::add: the low-level registration used by every register_*_hook, on any hooks::Set
        auto set = std::make_shared<nn::hooks::Set>();
        nn::RemovableHandle ha = nn::hooks::add(set, &nn::hooks::Set::forward, fw);
        nn::RemovableHandle hb = nn::hooks::add(set, &nn::hooks::Set::forward, fw, true);
        check(set->forward.items.size() == 2 && set->forward.items.front().first == 1, "hooks::add (prepend)");
        ha.remove();
        check(set->forward.items.size() == 1, "handle from hooks::add removes its hook");
        set.reset();
        hb.remove();                                        // the set is gone: remove() is a safe no-op
    }

    // =========================================================================================
    section("make, Sequential, Lambda");
    {
        auto lin = nn::make<nn::Linear>(3, 4);              // std::shared_ptr<nn::Linear>
        check(lin->in_features == 3 && lin->out_features == 4, "make<Linear>");
        // brace-initialized from shared_ptrs, then extended with add() / add<T>(args...)
        nn::Sequential seq{ lin, nn::make<nn::Tanh>() };
        seq.add(nn::make<nn::Lambda>([](const Variable & x) { return x * x; }))
           .add<nn::Linear>(4, 2);
        printf("Sequential: %zu layers, %zu parameters\n", seq.size(), seq.num_parameters());
        check(seq.size() == 4 && seq.num_parameters() == 16 + 10, "Sequential size / parameters");
        // layers are named "0", "1", ...
        check(seq.named_parameters()[2].first == "3.weight", "Sequential parameter names");
        auto & last = dynamic_cast<nn::Linear &>(seq[3]);
        Variable x(np::random::randn({5, 3}));
        Variable t = ag::tanh((*lin)(x));
        check(close(seq(x).value(), last(t * t).value()) && close(seq.forward(x).value(), seq(x).value()),
              "Sequential == layers applied in order");
        nn::Lambda cube([](const Variable & v) { return v * v * v; });
        check(close(cube(x).value(), cube.forward(x).value()) && std::fabs(cube(x).value().vec_data()[0] -
              std::pow(x.value().vec_data()[0], 3)) < 1e-12, "Lambda wraps a function");
    }

    // =========================================================================================
    section("Activation modules");
    {
        TensorXd xs = np::array({-6.5, -2.7, -1.3, -0.4, 0.2, 0.9, 2.2, 3.1, 6.5});
        Variable x(xs);
        auto act = [&](nn::Module & m, const std::function<double(double)> & f, const char * what, double tol = 1e-12) {
            std::vector<double> ref; for (double v : xs.vec_data()) ref.push_back(f(v));
            check(close(m(x).value(), TensorXd(ref, xs.shape()), tol), what);
        };
        const double sa = 1.6732632423543772, ss = 1.0507009873554805;
        auto hsig = [](double v) { return std::min(1.0, std::max(0.0, v / 6 + 0.5)); };
        auto sp = [](double v) { return std::log1p(std::exp(v)); };
        nn::Identity id; nn::ReLU relu; nn::ReLU6 relu6; nn::Sigmoid sig; nn::Tanh th; nn::SELU selu;
        nn::GELU gelu; nn::GELUTanh gelut; nn::SiLU silu; nn::Swish swish; nn::Mish mish; nn::Softsign softsign;
        nn::Hardsigmoid hsigm; nn::Hardswish hswish; nn::LogSigmoid logsig; nn::Tanhshrink tshrink;
        act(id, [](double v) { return v; }, "Identity");
        act(relu, [](double v) { return std::max(0.0, v); }, "ReLU");
        act(relu6, [](double v) { return std::min(6.0, std::max(0.0, v)); }, "ReLU6");
        act(sig, sigm, "Sigmoid", 1e-10);
        act(th, [](double v) { return std::tanh(v); }, "Tanh", 1e-10);
        act(selu, [&](double v) { return ss * (v > 0 ? v : sa * (std::exp(v) - 1)); }, "SELU", 1e-10);
        act(gelu, [](double v) { return 0.5 * v * (1 + std::erf(v / std::sqrt(2.0))); }, "GELU (erf)", 1e-10);
        act(gelut, [](double v) { return 0.5 * v * (1 + std::tanh(std::sqrt(2 / M_PI) * (v + 0.044715 * v * v * v))); },
            "GELUTanh", 1e-10);
        act(silu, [](double v) { return v * sigm(v); }, "SiLU", 1e-10);
        act(swish, [](double v) { return v * sigm(v); }, "Swish == SiLU", 1e-10);
        act(mish, [&](double v) { return v * std::tanh(sp(v)); }, "Mish", 1e-10);
        act(softsign, [](double v) { return v / (1 + std::fabs(v)); }, "Softsign", 1e-10);
        act(hsigm, hsig, "Hardsigmoid", 1e-10);
        act(hswish, [&](double v) { return v * hsig(v); }, "Hardswish", 1e-10);
        act(logsig, [](double v) { return std::log(sigm(v)); }, "LogSigmoid", 1e-10);
        act(tshrink, [](double v) { return v - std::tanh(v); }, "Tanhshrink", 1e-10);

        // activations with parameters
        nn::LeakyReLU leaky(0.1); nn::ELU elu(0.7); nn::CELU celu(2.0); nn::Softplus softplus(2.0);
        nn::Hardtanh htanh(-2.0, 2.5); nn::Softshrink sshrink(0.5); nn::Hardshrink hshrink(1.0); nn::Threshold thr(0.5, -9.0);
        act(leaky, [](double v) { return v > 0 ? v : 0.1 * v; }, "LeakyReLU(0.1)");
        act(elu, [](double v) { return v > 0 ? v : 0.7 * (std::exp(v) - 1); }, "ELU(0.7)", 1e-10);
        act(celu, [](double v) { return std::max(0.0, v) + std::min(0.0, 2.0 * (std::exp(v / 2.0) - 1)); }, "CELU(2)", 1e-10);
        act(softplus, [](double v) { return std::log1p(std::exp(2.0 * v)) / 2.0; }, "Softplus(beta=2)", 1e-10);
        act(htanh, [](double v) { return std::min(2.5, std::max(-2.0, v)); }, "Hardtanh(-2, 2.5)");
        act(sshrink, [](double v) { return v > 0.5 ? v - 0.5 : (v < -0.5 ? v + 0.5 : 0.0); }, "Softshrink(0.5)");
        act(hshrink, [](double v) { return std::fabs(v) > 1.0 ? v : 0.0; }, "Hardshrink(1)");
        act(thr, [](double v) { return v > 0.5 ? v : -9.0; }, "Threshold(0.5, -9)");
        // forward() gives the same result as operator()
        check(close(leaky.forward(x).value(), leaky(x).value()) && close(elu.forward(x).value(), elu(x).value()) &&
              close(celu.forward(x).value(), celu(x).value()) && close(softplus.forward(x).value(), softplus(x).value()) &&
              close(htanh.forward(x).value(), htanh(x).value()) && close(sshrink.forward(x).value(), sshrink(x).value()) &&
              close(hshrink.forward(x).value(), hshrink(x).value()) && close(thr.forward(x).value(), thr(x).value()),
              "parametrized activations: forward == operator()");

        // softmax family over an axis
        Variable m(np::array({1.0, 2.0, 3.0, -1.0, 0.0, 4.0}, {2, 3}));
        nn::Softmax smax(1); nn::LogSoftmax lsmax(-1); nn::Softmin smin(1);
        TensorXd s = smax(m).value(), ls = lsmax.forward(m).value(), sm = smin.forward(m).value();
        bool ok = true;
        for (int r = 0 ; r < 2 ; r++) {
            double z = 0, zm = 0;
            for (int c = 0 ; c < 3 ; c++) { z += std::exp(m.value().at(r, c)); zm += std::exp(-m.value().at(r, c)); }
            for (int c = 0 ; c < 3 ; c++) {
                ok = ok && std::fabs(s.at(r, c) - std::exp(m.value().at(r, c)) / z) < 1e-12;
                ok = ok && std::fabs(ls.at(r, c) - (m.value().at(r, c) - std::log(z))) < 1e-12;
                ok = ok && std::fabs(sm.at(r, c) - std::exp(-m.value().at(r, c)) / zm) < 1e-12;
            }
        }
        check(ok && close(smax.forward(m).value(), s), "Softmax / LogSoftmax / Softmin rows");

        // PReLU: learnable negative slope, shared or one per channel (axis 1)
        nn::PReLU pr;                                       // one slope, 0.25
        act(pr, [](double v) { return v > 0 ? v : 0.25 * v; }, "PReLU (shared 0.25)");
        nn::PReLU prc(3, 0.1);
        prc.weight.value().vec_data() = { 0.1, 0.2, 0.3 };
        Variable xc(nn::init::constant({2, 3, 2}, -1.0));
        TensorXd yc = prc.forward(xc).value();
        check(yc.vec_data()[0] == -0.1 && yc.vec_data()[2] == -0.2 && yc.vec_data()[5] == -0.3, "PReLU per channel");
        ag::sum(prc(xc)).backward();
        // dy/dslope = x for x < 0: -1 times 4 elements per channel
        check(close(prc.weight.grad(), nn::init::constant({3}, -4.0)), "PReLU slope gradient");
    }

    // =========================================================================================
    section("Linear, Bilinear, Flatten, Dropout, Embedding, GlobalAvgPool2d");
    {
        nn::Linear fc(3, 2), nobias(3, 2, false);
        Variable x(np::random::randn({4, 3}));
        TensorXd ref = mm(x.value(), fc.weight.value());
        for (int i = 0 ; i < 4 ; i++) for (int j = 0 ; j < 2 ; j++) ref.at(i, j) += fc.bias->value().vec_data()[j];
        check(close(fc.forward(x).value(), ref), "Linear: x W + b, W stored (in, out)");
        check(nobias.bias == nullptr && nobias.parameters().size() == 1, "Linear(use_bias = false)");
        // any number of leading axes
        Variable x3(np::random::randn({2, 5, 3}));
        check((fc(x3).shape() == std::vector<int>{ 2, 5, 2 }), "Linear on (..., in)");

        // Bilinear: y_k = x1^T W_k x2 + b_k
        nn::Bilinear bil(2, 3, 4);
        Variable a(np::random::randn({5, 2})), b(np::random::randn({5, 3}));
        TensorXd y = bil(a, b).value();
        bool ok = y.shape() == std::vector<int>{ 5, 4 };
        for (int n = 0 ; n < 5 && ok ; n++) for (int k = 0 ; k < 4 ; k++) {
            double s = bil.bias->value().vec_data()[k];
            for (int i = 0 ; i < 2 ; i++) for (int j = 0 ; j < 3 ; j++)
                s += a.value().at(n, i) * bil.weight.value().vec_data()[((size_t)k * 2 + i) * 3 + j] * b.value().at(n, j);
            ok = ok && std::fabs(y.at(n, k) - s) < 1e-10;
        }
        check(ok && close(bil.forward2(a, b).value(), y), "Bilinear == x1^T W_k x2 + b_k");

        // Flatten from start_dim
        nn::Flatten flat, flat2(2);
        Variable img(np::random::randn({2, 3, 4, 5}));
        check((flat(img).shape() == std::vector<int>{ 2, 60 }) && (flat2.forward(img).shape() == std::vector<int>{ 2, 3, 20 }) &&
              flat.start_dim() == 1 && flat2.start_dim() == 2, "Flatten(start_dim)");

        // Dropout: zeros a fraction p and scales the rest by 1 / (1 - p) in training; identity in eval
        nn::Dropout drop(0.25);
        Variable ones(nn::init::ones({200, 50}));
        TensorXd d = drop(ones).value();
        int zeros = 0; bool scaled = true;
        for (double v : d.vec_data()) { if (v == 0) zeros++; else scaled = scaled && std::fabs(v - 1 / 0.75) < 1e-12; }
        printf("Dropout(p=%.2f): %.4f of the values zeroed\n", drop.probability(), zeros / 10000.0);
        check(scaled && std::fabs(zeros / 10000.0 - 0.25) < 0.02, "Dropout in training");
        drop.eval();
        check(close(drop.forward(ones).value(), ones.value()), "Dropout in eval is the identity");

        // Embedding: integer indices (any shape) -> rows of weight
        nn::Embedding emb(5, 3);
        TensorXd idx = np::array({1.0, 1.0, 3.0, 0.0}, {2, 2});
        Variable e = emb(idx);                              // TensorXd overload
        check((e.shape() == std::vector<int>{ 2, 2, 3 }) && e.value().vec_data()[9] == emb.weight.value().at(0, 0),
              "Embedding lookup");
        check(close(emb.forward(Variable(idx)).value(), e.value()) && close(emb(Variable(idx)).value(), e.value()),
              "Embedding: forward(Variable) == operator()(TensorXd)");
        // the TensorXd overload runs hooks too, like every other call of a module
        int emb_calls = 0;
        auto eh = emb.register_forward_hook([&](nn::Module &, const Variable &, const Variable &) { emb_calls++; });
        emb(idx); emb(Variable(idx));
        eh.remove();
        check(emb_calls == 2, "Embedding: forward hooks run for TensorXd and Variable input");
        ag::sum(e).backward();
        // row 1 is looked up twice, rows 0 and 3 once, rows 2 and 4 never
        check(emb.weight.grad().at(1, 0) == 2 && emb.weight.grad().at(3, 2) == 1 && emb.weight.grad().at(4, 1) == 0 &&
              emb.num_embeddings == 5 && emb.dim == 3, "Embedding gradient counts lookups");

        // GlobalAvgPool2d: (N, C, H, W) -> (N, C)
        nn::GlobalAvgPool2d gap;
        TensorXd g = gap(img).value();
        double s = 0; for (int i = 0 ; i < 20 ; i++) s += img.value().vec_data()[20 + i];   // n = 0, c = 1
        check((g.shape() == std::vector<int>{ 2, 3 }) && std::fabs(g.at(0, 1) - s / 20) < 1e-12 &&
              close(gap.forward(img).value(), g), "GlobalAvgPool2d");
    }

    // =========================================================================================
    section("Normalization: BatchNorm, LayerNorm, RMSNorm, GroupNorm");
    {
        // BatchNorm1d on (N, C): batch statistics in training, running statistics in eval
        nn::BatchNorm1d bn(3);
        TensorXd xv = np::random::randn({8, 3});
        for (auto & v : xv.vec_data()) v = 2 * v + 5;
        Variable x(xv);
        TensorXd y = bn(x).value();
        bool ok = true;
        std::vector<double> mu(3), var(3);
        for (int c = 0 ; c < 3 ; c++) {
            std::vector<double> col, out;
            for (int n = 0 ; n < 8 ; n++) { col.push_back(xv.at(n, c)); out.push_back(y.at(n, c)); }
            mu[c] = mean_of(col); var[c] = std::pow(std_of(col), 2);
            ok = ok && std::fabs(mean_of(out)) < 1e-10 && std::fabs(std_of(out) - 1) < 1e-4;
            // running stats: momentum 0.1, unbiased variance
            ok = ok && std::fabs(bn.running_mean.vec_data()[c] - 0.1 * mu[c]) < 1e-12;
            ok = ok && std::fabs(bn.running_var.vec_data()[c] - (0.9 + 0.1 * var[c] * 8 / 7)) < 1e-12;
        }
        check(ok, "BatchNorm training: zero mean, unit variance, running stats updated");
        bn.eval();
        TensorXd ye = bn.forward(x).value();
        double expect = (xv.at(2, 1) - bn.running_mean.vec_data()[1]) / std::sqrt(bn.running_var.vec_data()[1] + bn.eps);
        check(std::fabs(ye.at(2, 1) - expect) < 1e-12, "BatchNorm eval uses running statistics");

        // BatchNorm2d on (N, C, H, W): statistics over N, H, W
        nn::BatchNorm2d bn2(2);
        TensorXd y2 = bn2(Variable(np::random::randn({3, 2, 4, 4}))).value();
        std::vector<double> ch0;
        for (int n = 0 ; n < 3 ; n++) for (int i = 0 ; i < 16 ; i++) ch0.push_back(y2.vec_data()[(size_t)n * 32 + i]);
        check(std::fabs(mean_of(ch0)) < 1e-10 && std::fabs(std_of(ch0) - 1) < 1e-3 && bn2.C == 2, "BatchNorm2d per channel");

        // LayerNorm over the last axis, with affine weight and bias
        nn::LayerNorm ln(4);
        nn::init::constant_(ln.weight, 2.0); nn::init::constant_(ln.bias, 1.0);
        TensorXd l = ln(Variable(np::random::randn({2, 3, 4}))).value();
        std::vector<double> row(l.vec_data().begin() + 4, l.vec_data().begin() + 8);
        check(std::fabs(mean_of(row) - 1) < 1e-10 && std::fabs(std_of(row) - 2) < 1e-3, "LayerNorm: mean = bias, std = weight");
        // LayerNorm over the last two axes (12 values per sample)
        nn::LayerNorm ln2(4, 1e-5, 2);
        TensorXd l2 = ln2.forward(Variable(np::random::randn({2, 3, 4}))).value();
        std::vector<double> s1(l2.vec_data().begin() + 12, l2.vec_data().end());
        check(std::fabs(mean_of(s1)) < 1e-10 && std::fabs(std_of(s1) - 1) < 1e-3, "LayerNorm(normalized_dims = 2)");

        // RMSNorm: x / sqrt(mean(x^2) + eps) * weight
        nn::RMSNorm rms(4);
        TensorXd xr = np::array({1.0, 2.0, 3.0, 4.0, -2.0, 0.0, 2.0, 0.0}, {2, 4});
        TensorXd r = rms(Variable(xr)).value();
        double d0 = std::sqrt((1 + 4 + 9 + 16) / 4.0 + rms.eps);
        check(std::fabs(r.at(0, 2) - 3 / d0) < 1e-12 && close(rms.forward(Variable(xr)).value(), r), "RMSNorm");

        // GroupNorm: channels split into groups, each normalized over (channels in group, spatial)
        nn::GroupNorm gn(2, 4);
        TensorXd gy = gn(Variable(np::random::randn({2, 4, 3}))).value();
        std::vector<double> grp(gy.vec_data().begin() + 6, gy.vec_data().begin() + 12);   // n = 0, channels 2-3
        check(std::fabs(mean_of(grp)) < 1e-10 && std::fabs(std_of(grp) - 1) < 1e-3 && gn.G == 2 &&
              gn.forward(Variable(gy)).shape() == gy.shape(), "GroupNorm per group");
    }

    // =========================================================================================
    section("Recurrent cells: RNNCell, LSTMCell, GRUCell");
    {
        const int N = 2, D = 3, H = 4;
        TensorXd xv = np::random::randn({N, D}), hv = np::random::randn({N, H}), cv = np::random::randn({N, H});
        Variable x(xv), h(hv), c(cv);

        // RNNCell: h' = tanh(x W_ih + h W_hh + b)  (or relu)
        nn::RNNCell rnn(D, H), rnn_relu(D, H, false);
        for (auto * cell : { &rnn, &rnn_relu }) {
            TensorXd a = mm(xv, cell->w_ih.value()), b2 = mm(hv, cell->w_hh.value());
            for (size_t i = 0 ; i < a.vec_data().size() ; i++) {
                double v = a.vec_data()[i] + b2.vec_data()[i] + cell->b.value().vec_data()[i % H];
                a.vec_data()[i] = cell->use_tanh ? std::tanh(v) : std::max(0.0, v);
            }
            check(close(cell->step(x, h).value(), a, 1e-10), cell->use_tanh ? "RNNCell (tanh)" : "RNNCell (relu)");
        }

        // LSTMCell: gates i, f, g, o in chunks of H; c' = f c + i g, h' = o tanh(c')
        nn::LSTMCell lstm(D, H);
        TensorXd g = mm(xv, lstm.w_ih.value()), gh = mm(hv, lstm.w_hh.value());
        TensorXd hr = nn::init::zeros({N, H}), cr = nn::init::zeros({N, H});
        for (int n = 0 ; n < N ; n++) for (int j = 0 ; j < H ; j++) {
            auto gate = [&](int k) { int col = k * H + j; return g.at(n, col) + gh.at(n, col) + lstm.b.value().vec_data()[col]; };
            double i = sigm(gate(0)), f = sigm(gate(1)), gg = std::tanh(gate(2)), o = sigm(gate(3));
            cr.at(n, j) = f * cv.at(n, j) + i * gg;
            hr.at(n, j) = o * std::tanh(cr.at(n, j));
        }
        auto [h2, c2] = lstm.step(x, h, c);
        check(close(h2.value(), hr, 1e-10) && close(c2.value(), cr, 1e-10) && lstm.H == H, "LSTMCell step");

        // GRUCell: r, z, n; h' = (1 - z) n + z h
        nn::GRUCell gru(D, H);
        TensorXd gi = mm(xv, gru.w_ih.value()), gg2 = mm(hv, gru.w_hh.value()), hg = nn::init::zeros({N, H});
        for (int n = 0 ; n < N ; n++) for (int j = 0 ; j < H ; j++) {
            auto I = [&](int k) { return gi.at(n, k * H + j) + gru.b_ih.value().vec_data()[k * H + j]; };
            auto Hh = [&](int k) { return gg2.at(n, k * H + j) + gru.b_hh.value().vec_data()[k * H + j]; };
            double r = sigm(I(0) + Hh(0)), z = sigm(I(1) + Hh(1)), nn_ = std::tanh(I(2) + r * Hh(2));
            hg.at(n, j) = (1 - z) * nn_ + z * hv.at(n, j);
        }
        check(close(gru.step(x, h).value(), hg, 1e-10), "GRUCell step");

        // unroll an LSTMCell over a short sequence and backpropagate through time
        Variable hh(nn::init::zeros({N, H})), cc(nn::init::zeros({N, H}));
        for (int t = 0 ; t < 5 ; t++) std::tie(hh, cc) = lstm.step(x, hh, cc);
        ag::sum(hh).backward();
        check(lstm.w_hh.has_grad() && max_abs(lstm.w_hh.grad().vec_data()) > 0, "BPTT reaches w_hh");
    }

    // =========================================================================================
    section("Attention: causal_mask, scaled_dot_product_attention, MultiheadAttention");
    {
        // causal_mask(T): 1 above the diagonal = blocked
        TensorXd cm = nn::causal_mask(3);
        check(close(cm, np::array({0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0}, {3, 3})), "causal_mask(3)");

        // scaled_dot_product_attention against a hand-written softmax(q k^T / sqrt(d)) v
        const int T = 3, d = 2;
        TensorXd qv = np::random::randn({T, d}), kv = np::random::randn({T, d}), vv = np::random::randn({T, d});
        Variable q(qv), k(kv), v(vv);
        auto reference = [&](bool causal) {
            TensorXd s = mm(qv, transpose2(kv)), out = nn::init::zeros({T, d});
            for (int i = 0 ; i < T ; i++) {
                double mx = -1e300, z = 0; std::vector<double> w(T);
                for (int j = 0 ; j < T ; j++) mx = std::max(mx, s.at(i, j));
                for (int j = 0 ; j < T ; j++) { w[j] = (causal && j > i) ? 0.0 : std::exp((s.at(i, j) - mx) / std::sqrt((double)d)); z += w[j]; }
                for (int j = 0 ; j < T ; j++) for (int c = 0 ; c < d ; c++) out.at(i, c) += w[j] / z * vv.at(j, c);
            }
            return out;
        };
        check(close(nn::scaled_dot_product_attention(q, k, v).value(), reference(false), 1e-10), "sdpa without mask");
        Variable att = nn::scaled_dot_product_attention(q, k, v, &cm, 0.5, false);   // dropout off outside training
        check(close(att.value(), reference(true), 1e-10), "sdpa with causal mask");
        check(close(TensorXd(std::vector<double>(vv.vec_data().begin(), vv.vec_data().begin() + d), {d}),
                    TensorXd(std::vector<double>(att.value().vec_data().begin(), att.value().vec_data().begin() + d), {d})),
              "causal: the first query only sees the first value");

        // MultiheadAttention: self-attention on (N, T, E)
        const int N = 2, E = 8, heads = 2;
        nn::MultiheadAttention mha(E, heads);
        Variable xs(np::random::randn({N, 4, E}));
        Variable o1 = mha(xs);
        check((o1.shape() == std::vector<int>{ N, 4, E }), "MultiheadAttention output shape");
        // torch-style (query, key, value, attn_mask) with the same input equals self-attention
        check(close(mha.forward(xs, xs, xs, nullptr).value(), o1.value(), 1e-10), "forward(q, k, v) == forward(x)");
        // cross-attention: queries from one sequence, keys / values from another of different length
        Variable mem(np::random::randn({N, 6, E}));
        check((mha.forward(xs, mem).shape() == std::vector<int>{ N, 4, E }), "forward(q, kv): cross-attention");
        // attention weights (head-averaged) are kept when need_weights is set; key_padding_mask blocks keys
        mha.need_weights = true;
        TensorXd pad = nn::init::zeros({N, 6}); pad.at(1, 5) = 1.0; pad.at(1, 4) = 1.0;   // sample 1: last 2 keys padded
        mha.forward(xs, mem, mem, nullptr, &pad);
        TensorXd w = mha.attn_weights;                      // (N, T, S)
        double rowsum = 0; for (int j = 0 ; j < 6 ; j++) rowsum += w.vec_data()[j];
        check((w.shape() == std::vector<int>{ N, 4, 6 }) && std::fabs(rowsum - 1) < 1e-12, "attn_weights rows sum to 1");
        check(w.vec_data()[(size_t)(1 * 4 + 2) * 6 + 5] < 1e-12 && w.vec_data()[(size_t)(0 * 4 + 2) * 6 + 5] > 1e-6,
              "key_padding_mask blocks padded keys");
        // a causal MultiheadAttention: changing a later token does not change earlier outputs
        nn::MultiheadAttention causal(E, heads, true);
        TensorXd xb = xs.value(); xb.vec_data()[(size_t)3 * E] += 5.0;   // sample 0, token 3
        TensorXd y1 = causal(xs).value(), y2 = causal(Variable(xb)).value();
        bool same = true, changed = false;
        for (int t = 0 ; t < 4 ; t++) for (int e = 0 ; e < E ; e++) {
            double diff = std::fabs(y1.vec_data()[(size_t)t * E + e] - y2.vec_data()[(size_t)t * E + e]);
            if (t < 3) same = same && diff < 1e-12; else changed = changed || diff > 1e-6;
        }
        check(same && changed && causal.causal, "causal MultiheadAttention ignores the future");
        // gradients flow to the projections
        mha.need_weights = false;
        ag::sum(mha(xs)).backward();
        check(mha.qkv.weight.has_grad() && mha.proj.weight.has_grad(), "MultiheadAttention backward");
    }

    // =========================================================================================
    section("FeedForward and TransformerBlock");
    {
        nn::FeedForward ff(8, 16);
        Variable x(np::random::randn({2, 5, 8}));
        check(close(ff(x).value(), ff.fc2(ag::gelu(ff.fc1(x))).value()) && close(ff.forward(x).value(), ff(x).value()),
              "FeedForward == fc2(gelu(fc1(x)))");

        nn::TransformerBlock blk(8, 2, 16);                 // dim, heads, mlp hidden, causal by default
        // layer norms 2 * 16, attention (8*24+24) + (8*8+8), MLP (8*16+16) + (16*8+8)
        printf("TransformerBlock(8, 2, 16): %zu parameters\n", blk.num_parameters());
        check(blk.num_parameters() == 32 + 288 + 280, "TransformerBlock parameter count");
        nn::TransformerBlock wide(8, 2);                    // mlp hidden defaults to 4 * dim
        check(wide.mlp.fc1.out_features == 32, "TransformerBlock default mlp hidden = 4 * dim");
        // pre-norm residual structure: x + attn(ln1(x)), then h + mlp(ln2(h))
        Variable h = x + blk.attn(blk.ln1(x));
        check(close(blk(x).value(), (h + blk.mlp(blk.ln2(h))).value(), 1e-12) && close(blk.forward(x).value(), blk(x).value()),
              "TransformerBlock pre-norm residuals");
        // causal: the first position does not depend on later ones
        TensorXd xb = x.value(); xb.vec_data()[(size_t)4 * 8] += 3.0;
        TensorXd y1 = blk(x).value(), y2 = blk(Variable(xb)).value();
        double diff = 0; for (int e = 0 ; e < 8 ; e++) diff = std::max(diff, std::fabs(y1.vec_data()[e] - y2.vec_data()[e]));
        check(diff < 1e-12, "TransformerBlock is causal by default");
        nn::TransformerBlock bidir(8, 2, 16, false);
        check(!bidir.attn.causal, "TransformerBlock(causal = false)");
    }

    // =========================================================================================
    section("nn::init: shape-taking initializers");
    {
        ag::manual_seed(7);
        const std::vector<int> S = { 200, 200 };          // 40000 samples for the statistics
        auto u = nn::init::uniform(S, -1.0, 3.0).vec_data();
        check(std::fabs(mean_of(u) - 1.0) < 0.03 && std::fabs(std_of(u) - 4 / std::sqrt(12.0)) < 0.02, "uniform: mean, std");
        auto n = nn::init::normal(S, 2.0, 0.5).vec_data();
        check(std::fabs(mean_of(n) - 2.0) < 0.01 && std::fabs(std_of(n) - 0.5) < 0.01, "normal: mean, std");
        check(max_abs(nn::init::zeros({3, 4}).vec_data()) == 0 && nn::init::ones({2}).vec_data()[1] == 1 &&
              nn::init::constant({2, 2}, -3.5).vec_data()[3] == -3.5, "constant / zeros / ones");
        // the layers' default: U(-1/sqrt(fan_in), 1/sqrt(fan_in))
        auto ku = nn::init::kaiming_uniform(S, 25).vec_data();
        check(max_abs(ku) <= 0.2 && std::fabs(std_of(ku) - 0.2 / std::sqrt(3.0)) < 0.003, "kaiming_uniform(shape, fan_in)");
        auto kn = nn::init::kaiming_normal(S, 50).vec_data();
        check(std::fabs(std_of(kn) - 0.2) < 0.004, "kaiming_normal: std = sqrt(2 / fan_in)");
        auto xu = nn::init::xavier_uniform(S, 100, 200).vec_data();
        double bx = std::sqrt(6.0 / 300);
        check(max_abs(xu) <= bx && std::fabs(std_of(xu) - bx / std::sqrt(3.0)) < 0.002, "xavier_uniform bound");
        auto xn = nn::init::xavier_normal(S, 100, 200).vec_data();
        check(std::fabs(std_of(xn) - std::sqrt(2.0 / 300)) < 0.002, "xavier_normal: std = sqrt(2 / (fan_in + fan_out))");

        // fans: 2-D (in, out); 3+ axes (out, in, *kernel)
        auto [fi, fo] = nn::init::calculate_fan_in_and_fan_out({3, 5});
        auto [ci, co] = nn::init::calculate_fan_in_and_fan_out({8, 4, 3, 3});
        printf("fans: (3, 5) -> %d, %d; (8, 4, 3, 3) -> %d, %d\n", fi, fo, ci, co);
        check(fi == 3 && fo == 5 && ci == 36 && co == 72, "calculate_fan_in_and_fan_out");
        bool threw = false;
        try { nn::init::calculate_fan_in_and_fan_out({5}); } catch (const std::invalid_argument &) { threw = true; }
        check(threw, "fans of a 1-D shape throw");

        // gains (torch.nn.init.calculate_gain)
        using nn::init::calculate_gain;
        check(calculate_gain("linear") == 1 && calculate_gain("conv2d") == 1 && calculate_gain("sigmoid") == 1 &&
              std::fabs(calculate_gain("tanh") - 5.0 / 3) < 1e-15 && std::fabs(calculate_gain("relu") - std::sqrt(2.0)) < 1e-15 &&
              std::fabs(calculate_gain("leaky_relu") - std::sqrt(2 / (1 + 1e-4))) < 1e-15 &&
              std::fabs(calculate_gain("leaky_relu", 0.2) - std::sqrt(2 / 1.04)) < 1e-15 && calculate_gain("selu") == 0.75,
              "calculate_gain values");
        threw = false;
        try { calculate_gain("bogus"); } catch (const std::invalid_argument &) { threw = true; }
        check(threw, "calculate_gain: unknown nonlinearity throws");

        // eye: identity in the leading square
        TensorXd e = nn::init::eye({3, 5});
        check(e.at(2, 2) == 1 && e.at(0, 1) == 0 && np::sum(e).item() == 3, "init::eye");
        // dirac: (out, in, *kernel) with 1 at the kernel center for matching channels (per group)
        TensorXd dr = nn::init::dirac({4, 2, 3}, 2);
        check(np::sum(dr).item() == 4 && dr.vec_data()[(0 * 2 + 0) * 3 + 1] == 1 && dr.vec_data()[(3 * 2 + 1) * 3 + 1] == 1,
              "init::dirac(groups = 2)");
        // orthogonal: rows orthonormal when wide, columns orthonormal when tall, times gain
        TensorXd ow = nn::init::orthogonal({3, 5}, 2.0);
        check(close(mm(ow, transpose2(ow)), np::multiply(np::eye(3), 4.0), 1e-10), "orthogonal (wide): W W^T = gain^2 I");
        TensorXd ot = nn::init::orthogonal({6, 4});
        check(close(mm(transpose2(ot), ot), np::eye(4), 1e-10), "orthogonal (tall): W^T W = I");
        // truncated normal on [a, b]: compare the mean with the closed form
        double a = -1.0, b = 1.5;
        auto tn = nn::init::trunc_normal(S, 0.0, 1.0, a, b).vec_data();
        auto phi = [](double z) { return std::exp(-z * z / 2) / std::sqrt(2 * M_PI); };
        auto Phi = [](double z) { return (1 + std::erf(z / std::sqrt(2.0))) / 2; };
        double tmean = (phi(a) - phi(b)) / (Phi(b) - Phi(a));
        double lo = 1e9, hi = -1e9; for (double v : tn) { lo = std::min(lo, v); hi = std::max(hi, v); }
        printf("trunc_normal on [-1, 1.5]: mean %.4f (closed form %.4f), range [%.3f, %.3f]\n", mean_of(tn), tmean, lo, hi);
        check(lo >= a && hi <= b && std::fabs(mean_of(tn) - tmean) < 0.01, "trunc_normal: bounds and mean");
        // sparse: exactly ceil(sparsity * rows) zeros in each column
        TensorXd sp = nn::init::sparse({10, 50}, 0.3, 0.05);
        bool cols_ok = true; std::vector<double> nz;
        for (int j = 0 ; j < 50 ; j++) {
            int z = 0; for (int i = 0 ; i < 10 ; i++) { double v = sp.at(i, j); if (v == 0) z++; else nz.push_back(v); }
            cols_ok = cols_ok && z == 3;
        }
        check(cols_ok && std::fabs(std_of(nz) - 0.05) < 0.008, "sparse: 3 zeros per column, std of the rest");
    }

    // =========================================================================================
    section("nn::init: in-place initializers (torch.nn.init semantics)");
    {
        ag::manual_seed(8);
        nn::Linear big(200, 300);                           // weight (in, out) = (200, 300): fan_in 200, fan_out 300
        Variable & W = big.weight;
        nn::init::fill_(W, nn::init::constant({200, 300}, 0.25));
        check(W.value().vec_data()[123] == 0.25, "fill_");
        bool threw = false;
        try { nn::init::fill_(W, nn::init::ones({2, 2})); } catch (const std::invalid_argument &) { threw = true; }
        check(threw, "fill_: shape mismatch throws");
        nn::init::uniform_(W, -2.0, 2.0);
        check(max_abs(W.value().vec_data()) <= 2 && std::fabs(std_of(W.value().vec_data()) - 4 / std::sqrt(12.0)) < 0.01,
              "uniform_");
        nn::init::normal_(W, 1.0, 0.1);
        check(std::fabs(mean_of(W.value().vec_data()) - 1) < 0.002 && std::fabs(std_of(W.value().vec_data()) - 0.1) < 0.002,
              "normal_");
        nn::init::constant_(W, 4.0);
        nn::init::zeros_(*big.bias);
        check(W.value().vec_data()[0] == 4 && max_abs(big.bias->value().vec_data()) == 0, "constant_ / zeros_");
        nn::init::ones_(*big.bias);
        check(big.bias->value().vec_data()[299] == 1, "ones_");

        // xavier_uniform_: U(-a, a), a = gain * sqrt(6 / (fan_in + fan_out))
        nn::init::xavier_uniform_(W, 2.0);
        double a = 2 * std::sqrt(6.0 / 500);
        check(max_abs(W.value().vec_data()) <= a && std::fabs(std_of(W.value().vec_data()) - a / std::sqrt(3.0)) < 0.003,
              "xavier_uniform_(gain)");
        nn::init::xavier_normal_(W);
        check(std::fabs(std_of(W.value().vec_data()) - std::sqrt(2.0 / 500)) < 0.001, "xavier_normal_");
        // kaiming_uniform_: U(-b, b), b = gain * sqrt(3 / fan); default leaky_relu with a = 0 -> gain sqrt(2)
        nn::init::kaiming_uniform_(W);
        double bk = std::sqrt(2.0) * std::sqrt(3.0 / 200);
        check(max_abs(W.value().vec_data()) <= bk && std::fabs(std_of(W.value().vec_data()) - bk / std::sqrt(3.0)) < 0.002,
              "kaiming_uniform_ (fan_in, leaky_relu a = 0)");
        // kaiming_normal_ for ReLU, fan_out mode: std = sqrt(2) / sqrt(fan_out)
        nn::init::kaiming_normal_(W, 0.0, "fan_out", "relu");
        check(std::fabs(std_of(W.value().vec_data()) - std::sqrt(2.0 / 300)) < 0.002, "kaiming_normal_ (fan_out, relu)");
        threw = false;
        try { nn::init::kaiming_normal_(W, 0.0, "fan_avg"); } catch (const std::invalid_argument &) { threw = true; }
        check(threw, "kaiming_*: unknown mode throws");

        nn::init::trunc_normal_(W, 0.0, 0.02, -0.04, 0.04);
        check(max_abs(W.value().vec_data()) <= 0.04, "trunc_normal_ bounds");
        nn::init::sparse_(W, 0.5);
        int zeros = 0; for (double v : W.value().vec_data()) zeros += v == 0;
        check(zeros == 100 * 300, "sparse_: half of each column zero");

        nn::Linear sq(4, 4);
        nn::init::eye_(sq.weight);
        nn::init::zeros_(*sq.bias);
        Variable x(np::random::randn({3, 4}));
        check(close(sq(x).value(), x.value()), "eye_: Linear passes its input through");
        nn::init::orthogonal_(sq.weight, nn::init::calculate_gain("tanh"));
        double g = 5.0 / 3;
        check(close(mm(transpose2(sq.weight.value()), sq.weight.value()), np::multiply(np::eye(4), g * g), 1e-10),
              "orthogonal_(gain)");

        // dirac_: a 3x3 convolution with 'same' padding that is the identity
        nn::Conv2d conv(3, 3, 3, 1, 1);
        nn::init::dirac_(conv.weight);
        nn::init::zeros_(*conv.bias);
        Variable img(np::random::randn({2, 3, 5, 5}));
        check(close(conv(img).value(), img.value(), 1e-12), "dirac_: Conv2d becomes the identity");
    }

    printf("\n%d/%d checks passed\n", checks - failed, checks);
    return failed ? 1 : 0;
}
