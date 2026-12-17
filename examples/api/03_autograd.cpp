/*
    API example: reverse-mode autodiff (variable.hpp, functional.hpp).

    Covers ag::Variable and every one of its methods, ag::NoGrad, and every
    differentiable function in namespace ag: element-wise math, activations,
    reductions, shape and indexing ops, matmul, softmax family, convolution,
    pooling, resampling, normalization, dropout variants, every loss function
    and the plain SGD step.

    At least one function per group has its gradient checked against central
    finite differences in float64; the others print or check forward values.
*/
#include "tensorlib.hpp"
#include <cstdio>
#include <cmath>
#include <functional>
#include <string>
#include <vector>

static int checks = 0, failed = 0;
static void check(bool ok, const char * what) {
    checks++;
    if (!ok) { failed++; printf("FAILED: %s\n", what); }
}
static void section(const char * s) { printf("\n=== %s ===\n", s); }

// first element of a tensor / Variable
static double item(const Variable & v) { return v.value().vec_data()[0]; }
static double at(const Variable & v, size_t i) { return v.value().vec_data()[i]; }
static bool near(double a, double b, double tol = 1e-9) { return std::abs(a - b) <= tol * (1.0 + std::abs(b)); }
// same shape and same values
static bool same(const TensorXd & a, const TensorXd & b, double tol = 1e-9) {
    return a.shape() == b.shape() && np::allclose(a, b, tol, tol);
}
static std::string shape_str(const std::vector<int> & s) {
    std::string r = "(";
    for (size_t i = 0 ; i < s.size() ; i++) r += (i ? ", " : "") + std::to_string(s[i]);
    return r + ")";
}
// print a name, the shape and the first few values
static void show(const char * name, const Variable & v, size_t n = 8) {
    const auto & d = v.value().vec_data();
    printf("  %-26s %-14s [", name, shape_str(v.shape()).c_str());
    for (size_t i = 0 ; i < d.size() && i < n ; i++) printf("%s%.4f", i ? " " : "", d[i]);
    printf("%s]\n", d.size() > n ? " ..." : "");
}

/*
    Gradient check: the scalar L(x) = sum(f(x) * w) with fixed random weights w
    (so every output element matters), its gradient by backward() and by central
    differences (L(x + h e_i) - L(x - h e_i)) / 2h, compared element by element.
*/
static void gradcheck(const char * what, const TensorXd & x0, const std::function<Variable(const Variable &)> & f,
                      double tol = 1e-6) {
    TensorXd w;
    {
        NoGrad ng;                                        // shape probe: no graph is recorded
        w = np::random::uniform(0.5, 1.5, f(Variable(x0)).shape());
    }
    auto L = [&](const Variable & x) { return ag::sum(f(x) * Variable(w)); };
    Variable x(x0, true);
    L(x).backward();
    TensorXd g = x.grad();
    const double h = 1e-5;
    double err = 0;
    for (size_t i = 0 ; i < x0.vec_data().size() ; i++) {
        TensorXd xp = x0, xm = x0;
        xp.vec_data()[i] += h;
        xm.vec_data()[i] -= h;
        double num = (item(L(Variable(xp))) - item(L(Variable(xm)))) / (2 * h);
        err = std::max(err, std::abs(num - g.vec_data()[i]) / (1.0 + std::abs(num)));
    }
    printf("  gradcheck %-34s max rel err %.1e\n", what, err);
    check(err < tol, what);
}

int main() {
#ifdef _WIN32
    setvbuf(stdout, nullptr, _IONBF, 0);
#endif
    np::random::seed(0);
    ag::manual_seed(0);

    // ---------------------------------------------------------------------
    section("ag::Variable: construction, gradients, backward");
    {
        Variable empty;                                       // an empty leaf
        Variable w(np::array({1.0, -2.0, 3.0}), true);        // a parameter: requires_grad = true
        Variable xin(np::array({0.5, 0.1, -0.3}));            // a constant input
        printf("  w: requires_grad %d, is_leaf %d, shape %s; xin requires_grad %d; empty has %d elements\n",
            (int)w.requires_grad(), (int)w.is_leaf(), shape_str(w.shape()).c_str(), (int)xin.requires_grad(),
            (int)empty.value().vec_data().size());
        check(w.requires_grad() && w.is_leaf() && !xin.requires_grad(), "Variable flags");

        // y = sum(w * x + w^2): dy/dw = x + 2w
        Variable y = ag::sum(w * xin + ag::square(w));
        check(!y.is_leaf() && y.requires_grad() && !w.has_grad(), "result is an interior node, no gradient yet");
        y.backward(true);                                     // retain_graph = true: may run backward again
        TensorXd expect = np::array({2.5, -3.9, 5.7});
        show("dy/dw", Variable(w.grad()));
        check(w.has_grad() && same(w.grad(), expect), "backward: dy/dw = x + 2w");
        y.backward();                                         // leaf gradients accumulate across calls
        check(same(w.grad(), expect * 2.0), "gradients accumulate");
        w.zero_grad();                                        // clear: grad() then returns zeros
        check(!w.has_grad() && same(w.grad(), np::zeros({3})), "zero_grad");

        // a non-scalar output needs a seed gradient (the vector in a vector-Jacobian product)
        Variable v = w * 3.0;
        v.backward(np::array({1.0, 10.0, 100.0}));
        check(same(w.grad(), np::array({3.0, 30.0, 300.0})), "backward(seed)");
        w.zero_grad();

        // detach(): same value, cut from the graph (treated as a constant)
        Variable d = w.detach();
        check(!d.requires_grad() && same(d.value(), w.value()), "detach keeps the value, drops requires_grad");
        ag::sum(d * w).backward();                            // d/dw (d * w) = d only
        check(same(w.grad(), w.value()), "detached factor is a constant");
        w.zero_grad();

        // requires_grad_(false) freezes a leaf: no gradient flows to it
        Variable a(np::array({2.0}), true), b(np::array({5.0}), true);
        b.requires_grad_(false);
        ag::sum(a * b).backward();
        check(near(a.grad().vec_data()[0], 5.0) && !b.has_grad(), "requires_grad_(false) freezes a leaf");
        b.requires_grad_();                                   // unfreeze (default argument true)
        check(b.requires_grad(), "requires_grad_() unfreezes");

        // value() is writable: in-place parameter updates
        w.value().vec_data()[0] = 10.0;
        check(near(item(w), 10.0), "value() is writable");

        // NoGrad: nothing is recorded while the guard is alive
        {
            NoGrad ng;
            Variable z = w * 2.0;
            check(!z.requires_grad(), "NoGrad: no graph inside the guard");
        }
        check((w * 2.0).requires_grad(), "graph recording resumes after NoGrad");

        // constant(c): a shape-(1) tensor without gradient (used by the scalar operators)
        Variable c = ag::constant(2.5);
        check(c.shape() == std::vector<int>{1} && !c.requires_grad() && near(item(c), 2.5), "constant");
    }

    section("operators + - * / (with broadcasting), unary minus, scalar overloads");
    {
        Variable A(np::reshape(np::arange(1.0, 7.0), {2, 3}), true);
        Variable r(np::array({10.0, 20.0, 30.0}), true);
        Variable s = A + r;                                   // (2, 3) + (3) -> (2, 3)
        show("A + r", s);
        ag::sum(s).backward();
        check(same(r.grad(), np::array({2.0, 2.0, 2.0})), "broadcast gradient is summed over the broadcast axis");
        Variable e = (2.0 + A) * 3.0 - A / 2.0 + 1.0 / A - (-A) - 4.0 * A / r + (1.0 - A) * (A - 1.0) / (A + 1.0);
        show("scalar/operator mix", e);
        TensorXd x0 = np::random::uniform(0.5, 2.0, {2, 3});
        TensorXd r0 = np::random::uniform(0.5, 2.0, {3});
        gradcheck("(x + c) * x / r - x", x0, [&](const Variable & x) { return (x + 1.0) * x / Variable(r0) - x; });
        gradcheck("r / x  (gradient of the divisor)", x0, [&](const Variable & x) { return Variable(r0) / x - (-x); });
    }

    // ---------------------------------------------------------------------
    section("element-wise math (forward against <cmath>, all gradients checked)");
    {
        struct U {
            const char * name;
            std::function<Variable(const Variable &)> f;
            std::function<double(double)> ref;
            bool pos;                                           // needs a positive input
        };
        std::vector<U> fns = {
            {"exp",        [](const Variable & x) { return ag::exp(x); }, [](double x) { return std::exp(x); }, false},
            {"log",        [](const Variable & x) { return ag::log(x); }, [](double x) { return std::log(x); }, true},
            {"sqrt",       [](const Variable & x) { return ag::sqrt(x); }, [](double x) { return std::sqrt(x); }, true},
            {"square",     [](const Variable & x) { return ag::square(x); }, [](double x) { return x * x; }, false},
            {"pow(x,2.5)", [](const Variable & x) { return ag::pow(x, 2.5); }, [](double x) { return std::pow(x, 2.5); }, true},
            {"abs",        [](const Variable & x) { return ag::abs(x); }, [](double x) { return std::abs(x); }, false},
            {"sin",        [](const Variable & x) { return ag::sin(x); }, [](double x) { return std::sin(x); }, false},
            {"cos",        [](const Variable & x) { return ag::cos(x); }, [](double x) { return std::cos(x); }, false},
            {"tanh",       [](const Variable & x) { return ag::tanh(x); }, [](double x) { return std::tanh(x); }, false},
            {"sigmoid",    [](const Variable & x) { return ag::sigmoid(x); },
                           [](double x) { return 1 / (1 + std::exp(-x)); }, false},
            {"relu",       [](const Variable & x) { return ag::relu(x); }, [](double x) { return x > 0 ? x : 0.0; }, false},
            {"log1p",      [](const Variable & x) { return ag::log1p(x); }, [](double x) { return std::log1p(x); }, true},
            {"expm1",      [](const Variable & x) { return ag::expm1(x); }, [](double x) { return std::expm1(x); }, false},
            {"reciprocal", [](const Variable & x) { return ag::reciprocal(x); }, [](double x) { return 1 / x; }, true},
            {"rsqrt",      [](const Variable & x) { return ag::rsqrt(x); }, [](double x) { return 1 / std::sqrt(x); }, true},
            {"clamp(-1,2)",[](const Variable & x) { return ag::clamp(x, -1.0, 2.0); },
                           [](double x) { return std::min(std::max(x, -1.0), 2.0); }, false},
        };
        TensorXd xs = np::arange(-2.03, 2.5, 0.37), xp = np::arange(0.2, 3.0, 0.35);
        for (auto & u : fns) {
            const TensorXd & x0 = u.pos ? xp : xs;
            Variable y = u.f(Variable(x0));
            bool ok = true;
            for (size_t i = 0 ; i < x0.vec_data().size() ; i++) ok &= near(at(y, i), u.ref(x0.vec_data()[i]), 1e-12);
            check(ok, u.name);
            gradcheck(u.name, x0, u.f);
        }
    }

    // ---------------------------------------------------------------------
    section("activations (forward against formulas, gradients checked)");
    {
        auto sig = [](double x) { return 1 / (1 + std::exp(-x)); };
        auto sp = [](double x) { return std::log1p(std::exp(x)); };
        struct U {
            const char * name;
            std::function<Variable(const Variable &)> f;
            std::function<double(double)> ref;
        };
        std::vector<U> fns = {
            {"relu6",        [](const Variable & x) { return ag::relu6(x * 2.0); },
                             [](double x) { return std::min(std::max(2 * x, 0.0), 6.0); }},
            {"hardtanh",     [](const Variable & x) { return ag::hardtanh(x); },
                             [](double x) { return std::min(std::max(x, -1.0), 1.0); }},
            {"leaky_relu",   [](const Variable & x) { return ag::leaky_relu(x, 0.1); },
                             [](double x) { return x > 0 ? x : 0.1 * x; }},
            {"elu",          [](const Variable & x) { return ag::elu(x, 1.5); },
                             [](double x) { return x > 0 ? x : 1.5 * std::expm1(x); }},
            {"selu",         [](const Variable & x) { return ag::selu(x); },
                             [](double x) {
                                 return 1.0507009873554805 * (x > 0 ? x : 1.6732632423543772 * std::expm1(x)); }},
            {"celu",         [](const Variable & x) { return ag::celu(x, 2.0); },
                             [](double x) { return x > 0 ? x : 2 * std::expm1(x / 2); }},
            {"softplus",     [](const Variable & x) { return ag::softplus(x); }, sp},
            {"logsigmoid",   [](const Variable & x) { return ag::logsigmoid(x); },
                             [&](double x) { return std::log(sig(x)); }},
            {"softsign",     [](const Variable & x) { return ag::softsign(x); },
                             [](double x) { return x / (1 + std::abs(x)); }},
            {"silu",         [](const Variable & x) { return ag::silu(x); }, [&](double x) { return x * sig(x); }},
            {"swish",        [](const Variable & x) { return ag::swish(x); }, [&](double x) { return x * sig(x); }},
            {"mish",         [](const Variable & x) { return ag::mish(x); },
                             [&](double x) { return x * std::tanh(sp(x)); }},
            {"gelu",         [](const Variable & x) { return ag::gelu(x); },
                             [](double x) { return 0.5 * x * (1 + std::erf(x / std::sqrt(2.0))); }},
            {"gelu_tanh",    [](const Variable & x) { return ag::gelu_tanh(x); },
                             [](double x) {
                                 return 0.5 * x * (1 + std::tanh(std::sqrt(2 / M_PI) * (x + 0.044715 * x * x * x))); }},
            {"hardsigmoid",  [](const Variable & x) { return ag::hardsigmoid(x); },
                             [](double x) { return std::min(std::max(x / 6 + 0.5, 0.0), 1.0); }},
            {"hardswish",    [](const Variable & x) { return ag::hardswish(x); },
                             [](double x) { return x * std::min(std::max(x / 6 + 0.5, 0.0), 1.0); }},
            {"tanhshrink",   [](const Variable & x) { return ag::tanhshrink(x); },
                             [](double x) { return x - std::tanh(x); }},
            {"softshrink",   [](const Variable & x) { return ag::softshrink(x, 0.5); },
                             [](double x) { return x > 0.5 ? x - 0.5 : (x < -0.5 ? x + 0.5 : 0.0); }},
            {"hardshrink",   [](const Variable & x) { return ag::hardshrink(x, 0.5); },
                             [](double x) { return std::abs(x) > 0.5 ? x : 0.0; }},
            {"threshold",    [](const Variable & x) { return ag::threshold(x, 0.25, -1.0); },
                             [](double x) { return x > 0.25 ? x : -1.0; }},
        };
        TensorXd x0 = np::arange(-4.03, 4.0, 0.47);         // avoids the kinks at 0, +-0.5, +-1, +-3, 0.25
        for (auto & u : fns) {
            Variable y = u.f(Variable(x0));
            bool ok = true;
            for (size_t i = 0 ; i < x0.vec_data().size() ; i++) ok &= near(at(y, i), u.ref(x0.vec_data()[i]), 1e-12);
            check(ok, u.name);
            gradcheck(u.name, x0, u.f);
        }

        // prelu: a learnable negative slope, here one per channel (broadcast over the last axis)
        TensorXd xm = np::random::randn({4, 3});
        Variable slope(np::array({0.1, 0.2, 0.3}), true);
        Variable pr = ag::prelu(Variable(xm), slope);
        show("prelu", pr);
        gradcheck("prelu (w.r.t. x)", xm, [&](const Variable & x) { return ag::prelu(x, slope); });
        gradcheck("prelu (w.r.t. the slope)", slope.value(), [&](const Variable & s) {
            return ag::prelu(Variable(xm), s); });

        // maximum / minimum of two Variables (element-wise, gradient to the larger / smaller)
        TensorXd ym = np::random::randn({4, 3});
        Variable mx = ag::maximum(Variable(xm), Variable(ym)), mn = ag::minimum(Variable(xm), Variable(ym));
        check(same(mx.value(), np::maximum(xm, ym)) && same(mn.value(), np::minimum(xm, ym)), "maximum / minimum");
        gradcheck("maximum", xm, [&](const Variable & x) { return ag::maximum(x, Variable(ym)); });
        gradcheck("minimum", xm, [&](const Variable & x) { return ag::minimum(x, Variable(ym)); });

        // softmin = softmax(-x)
        Variable smin = ag::softmin(Variable(xm), 1);
        check(same(smin.value(), ag::softmax(Variable(xm * -1.0), 1).value()), "softmin = softmax(-x)");
        gradcheck("softmin", xm, [](const Variable & x) { return ag::softmin(x, 1); });

        // glu: first half * sigmoid(second half) along an axis
        TensorXd xg = np::random::randn({2, 4});
        Variable gl = ag::glu(Variable(xg), -1);
        double g00 = xg.vec_data()[0] * sig(xg.vec_data()[2]);
        check(gl.shape() == std::vector<int>({2, 2}) && near(at(gl, 0), g00), "glu");
        gradcheck("glu", xg, [](const Variable & x) { return ag::glu(x, 1); });

        // rrelu: random negative slope in [lower, upper] when training, the mean slope in evaluation
        Variable rr_eval = ag::rrelu(Variable(x0), 0.1, 0.3, false);
        check(near(at(rr_eval, 0), x0.vec_data()[0] * 0.2), "rrelu (evaluation) uses the mean slope");
        Variable rr = ag::rrelu(Variable(x0), 0.1, 0.3, true);
        bool in_range = true;
        for (size_t i = 0 ; i < x0.vec_data().size() ; i++) {
            double xi = x0.vec_data()[i], yi = at(rr, i);
            in_range &= xi >= 0 ? near(yi, xi) : (yi / xi >= 0.1 - 1e-12 && yi / xi <= 0.3 + 1e-12);
        }
        check(in_range, "rrelu (training) slopes in [lower, upper]");
        show("rrelu (training)", rr);

        // softmax2d: softmax over the channel axis of (N, C, H, W)
        Variable s2 = ag::softmax2d(Variable(np::random::randn({1, 3, 2, 2})));
        check(near(at(s2, 0) + at(s2, 4) + at(s2, 8), 1.0), "softmax2d sums to 1 over channels");
    }

    // ---------------------------------------------------------------------
    section("reductions: sum, mean, max, min, var, stddev, logsumexp, cumsum");
    {
        TensorXd x0 = np::random::randn({3, 4});
        Variable x(x0);
        show("sum (all)", ag::sum(x));
        show("sum axis 1 keepdim", ag::sum(x, {1}, true));
        show("mean axis 0", ag::mean(x, {0}));
        show("max axis 1", ag::max(x, {1}));
        show("min axis -1", ag::min(x, {-1}));
        show("var axis 1 (ddof 1)", ag::var(x, {1}, false, 1));
        show("stddev (all)", ag::stddev(x));
        show("logsumexp axis 1", ag::logsumexp(x, 1));
        show("cumsum axis 1", ag::cumsum(x, 1));
        check(near(item(ag::sum(x)), x0.sum().item()), "sum");
        check(same(ag::mean(x, {0}).value(), np::mean(x0, 0)), "mean");
        check(same(ag::max(x, {1}).value(), np::max(x0, 1)) && same(ag::min(x, {-1}).value(), np::min(x0, 1)), "max / min");
        check(same(ag::var(x, {1}, false, 1).value(), np::var(x0, 1, false, 1)), "var (ddof = 1)");
        check(near(item(ag::stddev(x)), np::std(x0).item()), "stddev");
        check(same(ag::logsumexp(x, 1).value(), np::log(np::sum(np::exp(x0), 1))), "logsumexp");
        check(ag::logsumexp(x, 1, true).shape() == std::vector<int>({3, 1}), "logsumexp keepdim");
        check(same(ag::cumsum(x, 1).value(), np::cumsum(x0, 1)), "cumsum");
        gradcheck("sum axes {0} keepdim", x0, [](const Variable & v) { return ag::sum(v, {0}, true); });
        gradcheck("mean axis 1", x0, [](const Variable & v) { return ag::mean(v, {1}); });
        gradcheck("max axis 1", x0, [](const Variable & v) { return ag::max(v, {1}); });
        gradcheck("min (all)", x0, [](const Variable & v) { return ag::min(v); });
        gradcheck("var axis 0", x0, [](const Variable & v) { return ag::var(v, {0}); });
        gradcheck("stddev axis 1 keepdim", x0, [](const Variable & v) { return ag::stddev(v, {1}, true); });
        gradcheck("logsumexp axis 0", x0, [](const Variable & v) { return ag::logsumexp(v, 0); });
        gradcheck("cumsum axis 0", x0, [](const Variable & v) { return ag::cumsum(v, 0); });
    }

    // ---------------------------------------------------------------------
    section("shape and structural ops");
    {
        TensorXd x0 = np::reshape(np::arange(24.0), {2, 3, 4});
        Variable x(x0);
        check(ag::reshape(x, {6, 4}).shape() == std::vector<int>({6, 4}), "reshape");
        check(same(ag::swapaxes(x, 0, 2).value(), np::swapaxes(x0, 0, 2)), "swapaxes");
        check(same(ag::mT(x).value(), np::swapaxes(x0, -1, -2)), "mT (batched transpose)");
        check(same(ag::permute(x, {2, 0, 1}).value(), np::transpose(x0, {2, 0, 1})), "permute");
        Variable sl = ag::slice(x, 2, 1, 3);                  // x[:, :, 1:3]
        check(sl.shape() == std::vector<int>({2, 3, 2}) && near(at(sl, 0), 1.0), "slice");
        Variable ct = ag::concat({x, x}, 1);
        check(ct.shape() == std::vector<int>({2, 6, 4}), "concat");
        auto ch = ag::chunk(x, 2, -1);                        // two (2, 3, 2) pieces
        check(ch.size() == 2 && ch[1].shape() == std::vector<int>({2, 3, 2}) && near(at(ch[1], 0), 2.0), "chunk");
        Variable st = ag::stack({x, x, x}, 0);
        check(st.shape() == std::vector<int>({3, 2, 3, 4}), "stack");
        check(ag::flatten(x).shape() == std::vector<int>({2, 12}), "flatten (from axis 1)");
        check(ag::flatten(x, 0).shape() == std::vector<int>({24}), "flatten (all)");
        Variable us = ag::unsqueeze(x, 1);
        check(us.shape() == std::vector<int>({2, 1, 3, 4}) && ag::squeeze(us, 1).shape() == x.shape(), "unsqueeze / squeeze");
        Variable tl = ag::tile(Variable(np::array({1.0, 2.0})), {2, 3});
        check(same(tl.value(), np::array({1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2}, {2, 6})), "tile");
        Variable ri = ag::repeat_interleave(Variable(np::array({1.0, 2.0, 3.0})), 2, 0);
        check(same(ri.value(), np::array({1, 1, 2, 2, 3, 3})), "repeat_interleave");

        // numpy-style indexing: x[0:2, [2, 0]] and a boolean mask
        Variable ix = ag::index(x, {np::slice(0, 2), std::vector<long>{2, 0}});
        check(same(ix.value(), x0[{np::slice(0, 2), std::vector<long>{2, 0}}]), "index (slice + integer array)");
        TensorXd m = np::greater(x0, 20.0);
        Variable im = ag::index(x, {np::mask(m)});
        check(same(im.value(), np::array({21.0, 22.0, 23.0})), "index (boolean mask)");

        // padding modes on the last axis: pads = {left, right}
        Variable row(np::array({1.0, 2.0, 3.0}, {1, 3}));
        check(same(ag::pad(row, {2, 1}, "constant", 9.0).value(), np::array({9, 9, 1, 2, 3, 9}, {1, 6})), "pad constant");
        check(same(ag::pad(row, {2, 1}, "reflect").value(), np::array({3, 2, 1, 2, 3, 2}, {1, 6})), "pad reflect");
        check(same(ag::pad(row, {2, 1}, "replicate").value(), np::array({1, 1, 1, 2, 3, 3}, {1, 6})), "pad replicate");
        check(same(ag::pad(row, {2, 1}, "circular").value(), np::array({2, 3, 1, 2, 3, 1}, {1, 6})), "pad circular");
        check(ag::pad(x, {1, 1, 2, 0}).shape() == std::vector<int>({2, 5, 6}), "pad two axes");

        // embedding: rows of a table picked by integer ids (any id shape)
        Variable table(np::reshape(np::arange(10.0), {5, 2}), true);
        TensorXd ids = np::array({4, 0, 4}, {3});
        Variable emb = ag::embedding(table, ids);
        check(same(emb.value(), np::array({8, 9, 0, 1, 8, 9}, {3, 2})), "embedding");
        ag::sum(emb).backward();                               // row 4 is used twice
        check(same(table.grad(), np::array({1, 1, 0, 0, 0, 0, 0, 0, 2, 2}, {5, 2})), "embedding gradient scatter-adds");

        // masked_fill and where
        TensorXd mask = np::array({0, 1, 0, 1}, {4});         // broadcasts over (2, 3, 4)
        Variable mf = ag::masked_fill(x, mask, -1.0);
        check(near(at(mf, 0), 0.0) && near(at(mf, 1), -1.0), "masked_fill");
        Variable wh = ag::where(mask, x, ag::constant(100.0));
        check(near(at(wh, 0), 100.0) && near(at(wh, 1), 1.0), "where");

        TensorXd r0 = np::random::randn({2, 3, 4});
        gradcheck("reshape + swapaxes + mT", r0, [](const Variable & v) {
            return ag::mT(ag::swapaxes(ag::reshape(v, {3, 2, 4}), 0, 1)); });
        gradcheck("permute", r0, [](const Variable & v) { return ag::permute(v, {1, 2, 0}); });
        gradcheck("slice + concat + stack", r0, [](const Variable & v) {
            Variable c = ag::concat({ag::slice(v, 2, 0, 2), ag::slice(v, 2, 1, 3)}, 1);   // (2, 6, 2)
            return ag::stack({c, c * c}, 1); });
        gradcheck("chunk", r0, [](const Variable & v) { auto c = ag::chunk(v, 2, -1); return c[0] * c[1]; });
        gradcheck("flatten/unsqueeze/squeeze", r0, [](const Variable & v) {
            return ag::squeeze(ag::unsqueeze(ag::flatten(v), 0), 0); });
        gradcheck("tile + repeat_interleave", r0, [](const Variable & v) {
            return ag::repeat_interleave(ag::tile(v, {1, 2, 1}), 2, 2); });
        gradcheck("index", r0, [](const Variable & v) { return ag::index(v, {1, std::vector<long>{2, 0, 2}}); });
        gradcheck("pad reflect", r0, [](const Variable & v) { return ag::pad(v, {2, 1, 1, 1}, "reflect"); });
        gradcheck("masked_fill + where", r0, [&](const Variable & v) {
            return ag::where(mask, ag::masked_fill(v, mask, 0.0), v * v); });
        gradcheck("embedding (w.r.t. the table)", np::random::randn({5, 2}), [&](const Variable & t) {
            return ag::embedding(t, ids); });
    }

    // ---------------------------------------------------------------------
    section("matmul (batched, broadcast, 1-D)");
    {
        TensorXd a0 = np::random::randn({2, 3}), b0 = np::random::randn({3, 4});
        TensorXd A0 = np::random::randn({2, 2, 3}), v0 = np::random::randn({3});
        check(same(ag::matmul(Variable(a0), Variable(b0)).value(), np::matmul(a0, b0)), "matmul 2-D");
        Variable bm = ag::matmul(Variable(A0), Variable(b0));  // (2, 2, 3) x (3, 4) -> (2, 2, 4)
        check(same(bm.value(), np::matmul(A0, b0)), "matmul batched, broadcast");
        Variable mv = ag::matmul(Variable(a0), Variable(v0));  // (2, 3) x (3) -> (2)
        check(mv.shape() == std::vector<int>{2} && same(mv.value(), np::matmul(a0, v0)), "matmul matrix-vector");
        show("matmul (2,3)x(3)", mv);
        gradcheck("matmul w.r.t. A (batched)", A0, [&](const Variable & A) { return ag::matmul(A, Variable(b0)); });
        gradcheck("matmul w.r.t. B (broadcast)", b0, [&](const Variable & B) { return ag::matmul(Variable(A0), B); });
        gradcheck("matmul vector . vector", v0, [&](const Variable & v) { return ag::matmul(v, v); });
    }

    // ---------------------------------------------------------------------
    section("softmax, log_softmax, cross_entropy");
    {
        TensorXd z0 = np::random::randn({3, 4});
        std::vector<int> labels = {1, 3, 0};
        Variable sm = ag::softmax(Variable(z0), 1), lsm = ag::log_softmax(Variable(z0));
        check(same(ag::sum(sm, {1}).value(), np::ones({3})), "softmax rows sum to 1");
        check(same(lsm.value(), np::log(sm.value())), "log_softmax = log(softmax)");
        double ce = 0;
        for (int i = 0 ; i < 3 ; i++) ce -= lsm.value().vec_data()[i * 4 + labels[i]];
        ce /= 3;
        Variable CE = ag::cross_entropy(Variable(z0), labels);
        printf("  cross_entropy = %.6f (by hand %.6f)\n", item(CE), ce);
        check(near(item(CE), ce), "cross_entropy");
        check(near(item(ag::cross_entropy(Variable(z0), labels, 0.0)), ce), "cross_entropy, label_smoothing 0");
        Variable CEs = ag::cross_entropy(Variable(z0), labels, 0.1);
        double smooth = 0.9 * ce - 0.1 * np::mean(np::sum(lsm.value(), 1)).item() / 4;
        check(near(item(CEs), smooth), "cross_entropy with label smoothing");
        gradcheck("softmax axis 0", z0, [](const Variable & z) { return ag::softmax(z, 0); });
        gradcheck("log_softmax", z0, [](const Variable & z) { return ag::log_softmax(z, -1); });
        gradcheck("cross_entropy", z0, [&](const Variable & z) { return ag::cross_entropy(z, labels); });
        gradcheck("cross_entropy, label_smoothing 0.1", z0, [&](const Variable & z) {
            return ag::cross_entropy(z, labels, 0.1); });
    }

    // ---------------------------------------------------------------------
    section("convolution: im2col, conv2d, conv_nd, conv_transpose_nd, unfold, fold");
    {
        TensorXd x0 = np::random::randn({1, 2, 5, 5}), w0 = np::random::randn({3, 2, 3, 3}), b0 = np::random::randn({3});
        Variable X(x0), W(w0), B(b0);
        // im2col: (N, C, H, W) -> (N, OH*OW, C*KH*KW) patches
        Variable cols = ag::im2col(X, 3, 3, 1, 1, 0, 0);
        check(cols.shape() == std::vector<int>({1, 9, 18}) && near(at(cols, 1), x0.vec_data()[1]), "im2col");
        Variable y = ag::conv2d(X, W, &B, 1, 1);              // stride 1, padding 1 -> (1, 3, 5, 5)
        show("conv2d", y);
        // one output by hand: y[0, f, 2, 2] = b[f] + sum_{c,i,j} w[f, c, i, j] x[0, c, 1 + i, 1 + j]
        double by_hand = b0.vec_data()[1];
        for (int c = 0 ; c < 2 ; c++) for (int i = 0 ; i < 3 ; i++) for (int j = 0 ; j < 3 ; j++)
            by_hand += w0.vec_data()[((1 * 2 + c) * 3 + i) * 3 + j] * x0.vec_data()[(c * 5 + 1 + i) * 5 + 1 + j];
        check(near(at(y, (1 * 5 + 2) * 5 + 2), by_hand), "conv2d against a direct sum");
        // conv_nd is the N-d version (same result for 2-D)
        Variable ynd = ag::conv_nd(X, W, &B, {1}, {1}, {1});
        check(same(ynd.value(), y.value()), "conv_nd = conv2d");
        check(ag::conv2d(X, W, nullptr, 2, 2, 2).shape() == std::vector<int>({1, 3, 3, 3}), "conv2d stride 2, dilation 2");
        // grouped 1-D and plain 3-D convolution
        TensorXd x1 = np::random::randn({2, 4, 6}), w1 = np::random::randn({4, 2, 3});
        Variable g1 = ag::conv_nd(Variable(x1), Variable(w1), nullptr, {1}, {0}, {1}, 2);
        check(g1.shape() == std::vector<int>({2, 4, 4}), "conv_nd 1-D, groups 2");
        Variable c3 = ag::conv_nd(Variable(np::random::randn({1, 1, 4, 4, 4})), Variable(np::random::randn({2, 1, 2, 2, 2})),
                                  nullptr, {2}, {0}, {1});
        check(c3.shape() == std::vector<int>({1, 2, 2, 2, 2}), "conv_nd 3-D");

        // the transposed convolution is the adjoint of the convolution: <conv(x), y> = <x, conv_T(y)>
        TensorXd xa = np::random::randn({1, 2, 6, 6});
        Variable cx = ag::conv_nd(Variable(xa), W, nullptr, {2}, {1}, {1});              // (1, 3, 3, 3)
        TensorXd ya = np::random::randn(cx.shape());
        Variable ty = ag::conv_transpose_nd(Variable(ya), W, nullptr, {2}, {1}, {1});   // (1, 2, 6, 6)
        double lhs = (cx.value() * ya).sum().item(), rhs = (xa * ty.value()).sum().item();
        printf("  <conv(x), y> = %.6f, <x, conv_transpose(y)> = %.6f\n", lhs, rhs);
        check(ty.shape() == xa.shape() && near(lhs, rhs), "conv_transpose_nd is the adjoint of conv_nd");
        // grouped transposed convolution with a bias: x (1, 4, 3), weight (4, 1, 3), groups 2 -> (1, 2, 7)
        Variable B2(np::random::randn({2}));
        Variable tg = ag::conv_transpose_nd(Variable(np::random::randn({1, 4, 3})), Variable(np::random::randn({4, 1, 3})),
                                            &B2, {2}, {0}, {0}, 2, {1});
        check(tg.shape() == std::vector<int>({1, 2, 7}), "conv_transpose_nd 1-D, groups 2, bias");

        // unfold / fold (torch.nn.functional): non-overlapping blocks round-trip exactly
        TensorXd xf = np::random::randn({1, 2, 4, 4});
        Variable U = ag::unfold(Variable(xf), {2}, {1}, {0}, {2});                          // (1, 2*2*2, 4)
        check(U.shape() == std::vector<int>({1, 8, 4}), "unfold shape");
        check(same(ag::fold(U, {4, 4}, {2}, {1}, {0}, {2}).value(), xf), "fold(unfold(x)) = x for non-overlapping blocks");
        Variable Un = ag::unfold_nd(Variable(xf), {2}, {2});                                // (1, 4, 8): rows are patches
        check(same(ag::mT(Un).value(), U.value()), "unfold_nd = unfold transposed");
        // overlapping blocks: fold sums them, so fold(unfold(ones)) counts the windows covering each pixel
        Variable cnt = ag::fold(ag::unfold(Variable(np::ones({1, 1, 3, 3})), {2}), {3, 3}, {2});
        check(same(cnt.value(), np::array({1, 2, 1, 2, 4, 2, 1, 2, 1}, {1, 1, 3, 3})), "fold sums overlapping blocks");

        gradcheck("im2col (stride 2, pad 1, dil 2)", x0, [](const Variable & v) {
            return ag::im2col(v, 2, 2, 2, 2, 1, 1, 2, 2); });
        gradcheck("conv2d w.r.t. x", x0, [&](const Variable & v) { return ag::conv2d(v, W, &B, 1, 1); });
        gradcheck("conv2d w.r.t. weight", w0, [&](const Variable & w) { return ag::conv2d(X, w, nullptr, 2, 1); });
        gradcheck("conv2d w.r.t. bias", b0, [&](const Variable & b) { return ag::conv2d(X, W, &b, 1, 0); });
        gradcheck("conv_nd 1-D groups 2 (x)", x1, [&](const Variable & v) {
            return ag::conv_nd(v, Variable(w1), nullptr, {2}, {1}, {1}, 2); });
        gradcheck("conv_transpose_nd (x)", ya, [&](const Variable & v) {
            return ag::conv_transpose_nd(v, W, &B2, {2}, {1}, {1}); });
        gradcheck("conv_transpose_nd (weight)", w0, [&](const Variable & w) {
            return ag::conv_transpose_nd(Variable(ya), w, nullptr, {2}, {1}, {1}); });
        gradcheck("unfold_nd", xf, [](const Variable & v) { return ag::unfold_nd(v, {3}, {1}, {1}, {1}); });
        gradcheck("fold (overlapping)", np::random::randn({1, 4, 4}), [](const Variable & c) {
            return ag::fold(c, {3, 3}, {2}); });
    }

    // ---------------------------------------------------------------------
    section("pooling: max / avg / lp / adaptive / fractional pooling, max_unpool");
    {
        TensorXd p0 = np::random::randn({1, 2, 4, 4});
        Variable P(p0);
        Variable mp = ag::max_pool2d(P, 2);                    // kernel 2, stride = kernel -> (1, 2, 2, 2)
        show("max_pool2d", mp);
        check(same(ag::max_pool_nd(P, {2}).value(), mp.value()), "max_pool_nd = max_pool2d");
        // PoolResult: the pooled Variable and the argmax index (flat, within each input plane)
        ag::PoolResult pr = ag::max_pool_nd_with_indices(P, {2});
        bool idx_ok = same(pr.out.value(), mp.value());
        for (int r = 0 ; r < 8 ; r++)
            idx_ok &= p0.vec_data()[(r / 4) * 16 + (int)pr.indices.vec_data()[r]] == mp.value().vec_data()[r];
        check(idx_ok, "max_pool_nd_with_indices: indices point at the maxima");
        // max_unpool puts each max back at its position, zeros elsewhere
        Variable un = ag::max_unpool_nd(pr.out, pr.indices, {4, 4});
        check(un.shape() == p0.shape() && same(ag::max_pool2d(un, 2).value(), mp.value())
              && near(item(ag::sum(un)), item(ag::sum(mp))), "max_unpool_nd inverts max pooling");
        check(ag::max_pool_nd(Variable(np::random::randn({1, 1, 5, 5})), {2}, {}, {0}, {1}, true).shape()
              == std::vector<int>({1, 1, 3, 3}), "max_pool_nd ceil_mode");

        Variable ap = ag::avg_pool2d(P, 2);
        check(same(ag::avg_pool_nd(P, {2}).value(), ap.value()), "avg_pool_nd = avg_pool2d");
        const auto & pv = p0.vec_data();
        check(near(at(ap, 0), (pv[0] + pv[1] + pv[4] + pv[5]) / 4), "avg_pool2d value");
        // with padding: count_include_pad true divides by 9 everywhere, false only by the real elements
        double corner = p0.vec_data()[0] + p0.vec_data()[1] + p0.vec_data()[4] + p0.vec_data()[5];
        check(near(at(ag::avg_pool2d(P, 3, 1, 1), 0), corner / 9), "avg_pool2d counts the padding");
        check(near(at(ag::avg_pool_nd(P, {3}, {1}, {1}, false, false), 0), corner / 4), "avg_pool_nd count_include_pad false");
        check(same(ag::avg_pool_nd(P, {2}, {}, {0}, false, true, 1).value(), ap.value() * 4.0), "avg_pool_nd divisor_override");
        // Lp pooling with p = 2: the Euclidean norm of each window
        check(same(ag::lp_pool_nd(P, 2.0, {2}).value(), np::sqrt(ag::avg_pool2d(Variable(p0 * p0), 2).value() * 4.0)),
              "lp_pool_nd (p = 2)");
        // adaptive pooling: give the output size, the windows follow
        check(same(ag::adaptive_avg_pool2d_1(P).value(), ag::mean(P, {2, 3}).value()), "adaptive_avg_pool2d_1 = global mean");
        check(same(ag::adaptive_avg_pool_nd(P, {2}).value(), ap.value()), "adaptive_avg_pool_nd {2} = avg_pool2d(2)");
        check(ag::adaptive_avg_pool_nd(P, {3, 0}).shape() == std::vector<int>({1, 2, 3, 4}),
              "adaptive_avg_pool_nd (0 keeps a size)");
        check(same(ag::adaptive_max_pool_nd(P, {2}).value(), mp.value()), "adaptive_max_pool_nd {2} = max_pool2d(2)");
        ag::PoolResult apr = ag::adaptive_max_pool_nd_with_indices(P, {2});
        check(same(apr.indices, pr.indices), "adaptive_max_pool_nd_with_indices");
        show("adaptive_max_pool_nd {3}", ag::adaptive_max_pool_nd(P, {3}));
        // fractional max pooling: pseudo-random window starts, given by u in [0, 1) per spatial dim (or drawn from ag::rng)
        ag::PoolResult fr = ag::fractional_max_pool_nd(P, {2}, {3}, {0.3, 0.7});
        check(fr.out.shape() == std::vector<int>({1, 2, 3, 3}), "fractional_max_pool_nd");
        show("fractional_max_pool_nd", fr.out);
        ag::manual_seed(3);
        ag::PoolResult fr2 = ag::fractional_max_pool_nd(P, {2}, {3});
        show("fractional (random u)", fr2.out);

        gradcheck("max_pool2d (stride 1, pad 1)", p0, [](const Variable & v) { return ag::max_pool2d(v, 3, 1, 1); });
        gradcheck("max_pool_nd 1-D dilation 2", np::random::randn({2, 2, 7}), [](const Variable & v) {
            return ag::max_pool_nd(v, {2}, {1}, {0}, {2}); });
        gradcheck("avg_pool2d (stride 1)", p0, [](const Variable & v) { return ag::avg_pool2d(v, 2, 1); });
        gradcheck("avg_pool_nd (no pad count, ceil)", p0, [](const Variable & v) {
            return ag::avg_pool_nd(v, {3}, {2}, {1}, true, false); });
        gradcheck("lp_pool_nd (p = 2)", p0, [](const Variable & v) { return ag::lp_pool_nd(v, 2.0, {2}, {1}); });
        gradcheck("adaptive_avg_pool2d_1", p0, [](const Variable & v) { return ag::adaptive_avg_pool2d_1(v); });
        gradcheck("adaptive_avg_pool_nd {3}", p0, [](const Variable & v) { return ag::adaptive_avg_pool_nd(v, {3}); });
        gradcheck("adaptive_max_pool_nd {3}", p0, [](const Variable & v) { return ag::adaptive_max_pool_nd(v, {3}); });
        gradcheck("fractional_max_pool_nd", p0, [](const Variable & v) {
            return ag::fractional_max_pool_nd(v, {2}, {3}, {0.3, 0.7}).out; });
        gradcheck("max_unpool_nd", pr.out.value(), [&](const Variable & v) {
            return ag::max_unpool_nd(v, pr.indices, {4, 4}); });
    }

    // ---------------------------------------------------------------------
    section("resampling: interpolate, pixel_shuffle, pixel_unshuffle, channel_shuffle");
    {
        Variable Q(np::reshape(np::arange(4.0), {1, 1, 2, 2}));
        Variable nn4 = ag::interpolate(Q, std::vector<int>{4, 4});          // default mode "nearest"
        check(same(nn4.value(), np::array({0, 0, 1, 1, 0, 0, 1, 1, 2, 2, 3, 3, 2, 2, 3, 3}, {1, 1, 4, 4})),
              "interpolate nearest");
        check(same(ag::interpolate(Q, 2.0).value(), nn4.value()), "interpolate by scale_factor");
        check(same(ag::interpolate(Q, std::vector<int>{4, 4}, "nearest-exact").value(), nn4.value()),
              "interpolate nearest-exact");
        // bilinear with align_corners reproduces a linear ramp exactly: r(i, j) = i + 2 j
        TensorXd ramp(std::vector<double>{0, 2, 4, 1, 3, 5, 2, 4, 6}, {1, 1, 3, 3});
        Variable bl = ag::interpolate(Variable(ramp), std::vector<int>{5, 5}, "bilinear", true);
        bool lin = true;
        for (int a = 0 ; a < 5 ; a++) for (int b = 0 ; b < 5 ; b++) lin &= near(at(bl, a * 5 + b), a / 2.0 + b);
        check(lin, "interpolate bilinear align_corners keeps linear functions");
        show("bilinear (half-pixel)", ag::interpolate(Q, std::vector<int>{3, 3}, "bilinear"));
        show("bicubic", ag::interpolate(Q, std::vector<int>{3, 3}, "bicubic"));
        Variable lin1 = ag::interpolate(Variable(np::array({0.0, 1.0}, {1, 1, 2})), std::vector<int>{3}, "linear", true);
        check(same(lin1.value(), np::array({0.0, 0.5, 1.0}, {1, 1, 3})), "interpolate linear 1-D");
        check(ag::interpolate(Variable(np::random::randn({1, 1, 2, 2, 2})), std::vector<int>{4, 3, 2}, "trilinear").shape()
              == std::vector<int>({1, 1, 4, 3, 2}), "interpolate trilinear 3-D");
        TensorXd q0 = np::random::randn({1, 2, 4, 4});
        check(same(ag::interpolate(Variable(q0), std::vector<int>{2, 2}, "area").value(),
                   ag::adaptive_avg_pool_nd(Variable(q0), {2}).value()), "interpolate area = adaptive average pooling");

        TensorXd s0 = np::reshape(np::arange(16.0), {1, 4, 2, 2});
        Variable ps = ag::pixel_shuffle(Variable(s0), 2);    // (1, 4, 2, 2) -> (1, 1, 4, 4)
        check(ps.shape() == std::vector<int>({1, 1, 4, 4}) && near(at(ps, 1), 4.0), "pixel_shuffle");
        check(same(ag::pixel_unshuffle(ps, 2).value(), s0), "pixel_unshuffle inverts pixel_shuffle");
        Variable cs = ag::channel_shuffle(Variable(np::reshape(np::arange(4.0), {1, 4, 1, 1})), 2);
        check(same(cs.value(), np::array({0, 2, 1, 3}, {1, 4, 1, 1})), "channel_shuffle");

        gradcheck("interpolate bilinear", q0, [](const Variable & v) {
            return ag::interpolate(v, std::vector<int>{3, 5}, "bilinear"); });
        gradcheck("interpolate bicubic", q0, [](const Variable & v) {
            return ag::interpolate(v, std::vector<int>{6, 6}, "bicubic", true); });
        gradcheck("interpolate nearest x1.5", q0, [](const Variable & v) { return ag::interpolate(v, 1.5); });
        gradcheck("pixel_shuffle", s0, [](const Variable & v) { return ag::pixel_shuffle(v, 2); });
        gradcheck("pixel_unshuffle", q0, [](const Variable & v) { return ag::pixel_unshuffle(v, 2); });
        gradcheck("channel_shuffle", s0, [](const Variable & v) { return ag::channel_shuffle(v, 2); });
    }

    // ---------------------------------------------------------------------
    section("normalization: layer_norm, rms_norm, normalize, cosine_similarity, LRN, pairwise_distance, instance_norm");
    {
        TensorXd n0 = np::random::randn({2, 3, 4});
        Variable N(n0);
        Variable ln = ag::layer_norm(N);                       // over the last axis
        check(np::allclose(np::mean(ln.value(), 2), np::zeros({2, 3}), 0, 1e-12)
              && np::allclose(np::var(ln.value(), 2), np::ones({2, 3}), 0, 1e-3), "layer_norm: mean 0, variance 1");
        Variable gam(np::array({1.0, 2.0, 3.0, 4.0})), bet(np::array({0.5, 0.0, -0.5, 1.0}));
        check(same(ag::layer_norm(N, 1, &gam, &bet).value(), (ln * gam + bet).value()), "layer_norm with gamma and beta");
        Variable ln2 = ag::layer_norm(N, 2, nullptr, nullptr, 1e-8); // over the last two axes
        check(near(np::var(np::reshape(ln2.value(), {2, 12}), 1).vec_data()[0], 1.0, 1e-6), "layer_norm over two axes");
        Variable rn = ag::rms_norm(N);
        check(np::allclose(np::mean(np::square(rn.value()), 2), np::ones({2, 3}), 0, 1e-4), "rms_norm: mean square 1");
        check(same(ag::rms_norm(N, &gam).value(), (rn * gam).value()), "rms_norm with gamma");
        Variable nz = ag::normalize(N, -1);
        check(np::allclose(np::sum(np::square(nz.value()), 2), np::ones({2, 3}), 0, 1e-10), "normalize: unit L2 norm");
        check(np::allclose(ag::cosine_similarity(N, N * 2.0).value(), np::ones({2, 3}), 0, 1e-6)
              && np::allclose(ag::cosine_similarity(N, -N, 1).value(), np::full({2, 4}, -1.0), 0, 1e-6), "cosine_similarity");
        // local response norm with size 1: x / (k + alpha x^2)^beta
        TensorXd l0 = np::random::randn({1, 4, 2, 2});
        TensorXd lrn1 = l0 / np::power(np::square(l0) * 0.5 + 2.0, 0.75);
        check(same(ag::local_response_norm(Variable(l0), 1, 0.5, 0.75, 2.0).value(), lrn1), "local_response_norm (size 1)");
        show("local_response_norm size 3", ag::local_response_norm(Variable(l0), 3));
        TensorXd a0 = np::random::randn({3, 5}), b0 = np::random::randn({3, 5});
        Variable pd = ag::pairwise_distance(Variable(a0), Variable(b0));
        check(same(pd.value(), np::sqrt(np::sum(np::square(a0 - b0 + 1e-6), 1))), "pairwise_distance (p = 2)");
        check(same(ag::pairwise_distance(Variable(a0), Variable(b0), 1.0, 0.0, true).value(),
                   np::sum(np::abs(a0 - b0), 1, true)), "pairwise_distance (p = 1, keepdim)");
        TensorXd i0 = np::random::randn({2, 3, 4, 4});
        Variable in = ag::instance_norm(Variable(i0));
        check(np::allclose(np::mean(np::reshape(in.value(), {6, 16}), 1), np::zeros({6}), 0, 1e-12), "instance_norm: mean 0");

        gradcheck("layer_norm with gamma, beta", n0, [&](const Variable & v) {
            return ag::layer_norm(v, 1, &gam, &bet); });
        gradcheck("layer_norm (w.r.t. gamma)", gam.value(), [&](const Variable & g) {
            return ag::layer_norm(N, 1, &g, &bet); });
        gradcheck("rms_norm", n0, [&](const Variable & v) { return ag::rms_norm(v, &gam); });
        gradcheck("normalize", n0, [](const Variable & v) { return ag::normalize(v, 1); });
        gradcheck("cosine_similarity", a0, [&](const Variable & v) { return ag::cosine_similarity(v, Variable(b0)); });
        gradcheck("local_response_norm size 3", l0, [](const Variable & v) {
            return ag::local_response_norm(v, 3, 0.1); });
        gradcheck("pairwise_distance p = 2", a0, [&](const Variable & v) {
            return ag::pairwise_distance(v, Variable(b0)); });
        gradcheck("pairwise_distance p = 3", a0, [&](const Variable & v) {
            return ag::pairwise_distance(v, Variable(b0), 3.0); });
        gradcheck("instance_norm", i0, [](const Variable & v) { return ag::instance_norm(v); });
    }

    // ---------------------------------------------------------------------
    section("dropout variants (ag::manual_seed makes the masks reproducible)");
    {
        TensorXd ones = np::ones({1000});
        ag::manual_seed(42);
        Variable d1 = ag::dropout(Variable(ones), 0.25);       // zero with p = 0.25, scale survivors by 1 / 0.75
        ag::manual_seed(42);
        Variable d2 = ag::dropout(Variable(ones), 0.25);
        int kept = 0; bool vals = true;
        for (double v : d1.value().vec_data()) { kept += v != 0; vals &= v == 0 || near(v, 1 / 0.75); }
        printf("  dropout p = 0.25 kept %d of 1000\n", kept);
        check(vals && kept > 700 && kept < 800, "dropout scales survivors by 1 / (1 - p)");
        check(same(d1.value(), d2.value()), "same seed, same mask");
        check(same(ag::dropout(Variable(ones), 0.5, false).value(), ones), "dropout in evaluation is the identity");

        // dropout_nd zeros whole channels of (N, C, *spatial)
        Variable dn = ag::dropout_nd(Variable(np::ones({4, 6, 3, 3})), 0.5);
        bool planes = true;
        for (int r = 0 ; r < 24 ; r++) for (int k = 1 ; k < 9 ; k++) planes &= at(dn, r * 9 + k) == at(dn, r * 9);
        check(planes, "dropout_nd: each channel is all kept or all dropped");
        check(same(ag::dropout_nd(Variable(ones), 0.5, false).value(), ones), "dropout_nd in evaluation");

        // alpha_dropout: dropped units take SELU's saturation value, then an affine map keeps mean 0 and variance 1
        TensorXd z0 = np::random::randn({4000});
        Variable ad = ag::alpha_dropout(Variable(z0), 0.2);
        double mean = np::mean(ad.value()).item(), var = np::var(ad.value()).item();
        printf("  alpha_dropout of N(0, 1): mean %.3f, variance %.3f\n", mean, var);
        check(std::abs(mean) < 0.1 && std::abs(var - 1) < 0.15, "alpha_dropout keeps mean and variance");
        Variable af = ag::alpha_dropout(Variable(np::ones({2, 3, 4})), 0.5, true, true);   // feature (channel) mode
        bool chan = true;
        for (int r = 0 ; r < 6 ; r++) for (int k = 1 ; k < 4 ; k++) chan &= at(af, r * 4 + k) == at(af, r * 4);
        check(chan, "alpha_dropout feature mode drops whole channels");
        check(same(ag::alpha_dropout(Variable(z0), 0.2, false).value(), z0), "alpha_dropout in evaluation");

        // the gradient goes through the kept units only: reseed inside f so every call draws the same mask
        TensorXd g0 = np::random::randn({3, 4, 2});
        gradcheck("dropout (fixed seed)", g0, [](const Variable & v) {
            ag::manual_seed(5); return ag::dropout(v, 0.3); });
        gradcheck("dropout_nd (fixed seed)", g0, [](const Variable & v) {
            ag::manual_seed(5); return ag::dropout_nd(v, 0.3); });
        gradcheck("alpha_dropout (fixed seed)", g0, [](const Variable & v) {
            ag::manual_seed(5); return ag::alpha_dropout(v, 0.3); });
        gradcheck("rrelu training (fixed seed)", g0, [](const Variable & v) {
            ag::manual_seed(5); return ag::rrelu(v, 0.1, 0.3, true); });
    }

    // ---------------------------------------------------------------------
    section("loss functions (values against formulas, gradients checked)");
    {
        auto avg = [](size_t n, const std::function<double(size_t)> & f) {   // mean of f(i), i < n
            double s = 0;
            for (size_t i = 0 ; i < n ; i++) s += f(i);
            return s / n;
        };
        auto sig = [](double x) { return 1 / (1 + std::exp(-x)); };
        TensorXd p0 = np::random::randn({4, 3}), t0 = np::random::randn({4, 3});
        const auto & p = p0.vec_data(); const auto & t = t0.vec_data();
        Variable P(p0), T(t0);
        const size_t n = 12;

        // regression losses
        check(near(item(ag::mse_loss(P, T)), avg(n, [&](size_t i) { return (p[i] - t[i]) * (p[i] - t[i]); })), "mse_loss");
        check(near(item(ag::l1_loss(P, T)), avg(n, [&](size_t i) { return std::abs(p[i] - t[i]); })), "l1_loss");
        auto huber = [&](double d, double delta) {
            d = std::abs(d);
            return d <= delta ? 0.5 * d * d : delta * (d - 0.5 * delta);
        };
        check(near(item(ag::huber_loss(P, T, 0.7)), avg(n, [&](size_t i) { return huber(p[i] - t[i], 0.7); })), "huber_loss");
        check(near(item(ag::smooth_l1_loss(P, T, 0.5)), avg(n, [&](size_t i) { return huber(p[i] - t[i], 0.5) / 0.5; })),
              "smooth_l1_loss");
        check(near(item(ag::log_cosh_loss(P, T)), avg(n, [&](size_t i) { return std::log(std::cosh(p[i] - t[i])); })),
              "log_cosh_loss");

        // binary classification: probabilities, logits, targets in [0, 1]
        TensorXd y01 = np::array({1, 0, 1, 1, 0, 0, 1, 0, 0, 1, 1, 0}, {4, 3});
        const auto & y = y01.vec_data();
        Variable Y(y01);
        double bce = avg(n, [&](size_t i) { return -(y[i] * std::log(sig(p[i])) + (1 - y[i]) * std::log(1 - sig(p[i]))); });
        check(near(item(ag::binary_cross_entropy(ag::sigmoid(P), Y)), bce), "binary_cross_entropy");
        check(near(item(ag::bce_with_logits(P, Y)), bce), "bce_with_logits");
        check(near(item(ag::multilabel_soft_margin_loss(P, Y)), bce), "multilabel_soft_margin_loss");
        check(near(item(ag::focal_loss(P, Y, 0.0, 0.5)), 0.5 * bce), "focal_loss (gamma 0, alpha 0.5) = BCE / 2");
        double focal = avg(n, [&](size_t i) {
            double pt = y[i] ? sig(p[i]) : 1 - sig(p[i]), at_ = y[i] ? 0.25 : 0.75;
            return -at_ * std::pow(1 - pt, 2.0) * std::log(pt); });
        check(near(item(ag::focal_loss(P, Y)), focal, 1e-9), "focal_loss (gamma 2, alpha 0.25)");
        check(near(item(ag::dice_loss(Y, Y)), 0.0), "dice_loss of a perfect prediction is 0");
        show("dice_loss(sigmoid(p), y)", ag::dice_loss(ag::sigmoid(P), Y));

        // multi-class: logits (N, C), integer labels
        std::vector<int> labels = {2, 0, 1, 2};
        TensorXd onehot = np::zeros({4, 3});
        for (int i = 0 ; i < 4 ; i++) onehot.vec_data()[i * 3 + labels[i]] = 1.0;
        double ce = item(ag::cross_entropy(P, labels));
        check(near(item(ag::nll_loss(ag::log_softmax(P), labels)), ce), "nll_loss(log_softmax) = cross_entropy");
        check(near(item(ag::soft_cross_entropy(P, Variable(onehot))), ce), "soft_cross_entropy with one-hot targets");
        Variable q = ag::softmax(P), r = ag::softmax(T);
        check(near(item(ag::kl_div(ag::log(q), q)), 0.0, 1e-12), "kl_div(p || p) = 0");
        double kl = 0;
        for (size_t i = 0 ; i < n ; i++) kl += at(r, i) * (std::log(at(r, i)) - std::log(at(q, i)));
        check(near(item(ag::kl_div(ag::log(q), r)), kl / 4), "kl_div (batchmean)");
        double mm = 0;
        for (int i = 0 ; i < 4 ; i++) for (int c = 0 ; c < 3 ; c++)
            if (c != labels[i]) mm += std::max(0.0, 1 - p[i * 3 + labels[i]] + p[i * 3 + c]);
        check(near(item(ag::multi_margin_loss(P, labels)), mm / 12), "multi_margin_loss");

        // margin losses with labels in {-1, +1}
        TensorXd pm = y01 * 2.0 - 1.0;
        const auto & s = pm.vec_data();
        Variable S(pm);
        check(near(item(ag::hinge_loss(P, S)), avg(n, [&](size_t i) { return std::max(0.0, 1 - s[i] * p[i]); })), "hinge_loss");
        check(near(item(ag::squared_hinge_loss(P, S, 0.5)),
                   avg(n, [&](size_t i) { double h = std::max(0.0, 0.5 - s[i] * p[i]); return h * h; })), "squared_hinge_loss");
        check(near(item(ag::soft_margin_loss(P, S)), avg(n, [&](size_t i) { return std::log1p(std::exp(-s[i] * p[i])); })),
              "soft_margin_loss");
        check(near(item(ag::margin_ranking_loss(P, T, S, 0.1)),
                   avg(n, [&](size_t i) { return std::max(0.0, -s[i] * (p[i] - t[i]) + 0.1); })), "margin_ranking_loss");
        check(near(item(ag::hinge_embedding_loss(P, pm, 1.0)),
                   avg(n, [&](size_t i) { return s[i] > 0 ? p[i] : std::max(0.0, 1 - p[i]); })), "hinge_embedding_loss");

        // count / distribution losses
        TensorXd cnt = np::array({0, 1, 2, 3, 1, 0, 2, 5, 1, 1, 0, 4}, {4, 3});
        check(near(item(ag::poisson_nll_loss(P, Variable(cnt))),
                   avg(n, [&](size_t i) { return std::exp(p[i]) - cnt.vec_data()[i] * p[i]; })), "poisson_nll_loss");
        TensorXd var0 = np::random::uniform(0.5, 2.0, {4, 3});
        check(near(item(ag::gaussian_nll_loss(P, T, Variable(var0))), avg(n, [&](size_t i) {
            double v = var0.vec_data()[i];
            return 0.5 * (std::log(v) + (p[i] - t[i]) * (p[i] - t[i]) / v); })), "gaussian_nll_loss");

        // embedding losses on rows (N, D)
        TensorXd e0 = np::random::randn({4, 3}), yy = np::array({1, -1, 1, -1});
        Variable cosr = ag::cosine_similarity(P, Variable(e0));
        double cel = 0;
        for (int i = 0 ; i < 4 ; i++) cel += yy.vec_data()[i] > 0 ? 1 - at(cosr, i) : std::max(0.0, at(cosr, i) - 0.2);
        check(near(item(ag::cosine_embedding_loss(P, Variable(e0), yy, 0.2)), cel / 4), "cosine_embedding_loss");
        Variable dpos = ag::sqrt(ag::sum(ag::square(P - T), {-1}) + 1e-6);
        Variable dneg = ag::sqrt(ag::sum(ag::square(P - Variable(e0)), {-1}) + 1e-6);
        check(near(item(ag::triplet_margin_loss(P, T, Variable(e0))), item(ag::mean(ag::relu(dpos - dneg + 1.0)))),
              "triplet_margin_loss");

        // gradients of every loss with respect to its first input
        gradcheck("mse_loss", p0, [&](const Variable & v) { return ag::mse_loss(v, T); });
        gradcheck("l1_loss", p0, [&](const Variable & v) { return ag::l1_loss(v, T); });
        gradcheck("huber_loss", p0, [&](const Variable & v) { return ag::huber_loss(v, T, 0.7); });
        gradcheck("smooth_l1_loss", p0, [&](const Variable & v) { return ag::smooth_l1_loss(v, T, 0.5); });
        gradcheck("log_cosh_loss", p0, [&](const Variable & v) { return ag::log_cosh_loss(v, T); });
        gradcheck("binary_cross_entropy", p0, [&](const Variable & v) {
            return ag::binary_cross_entropy(ag::sigmoid(v), Y); });
        gradcheck("bce_with_logits", p0, [&](const Variable & v) { return ag::bce_with_logits(v, Y); });
        gradcheck("multilabel_soft_margin_loss", p0, [&](const Variable & v) {
            return ag::multilabel_soft_margin_loss(v, Y); });
        gradcheck("focal_loss", p0, [&](const Variable & v) { return ag::focal_loss(v, Y); });
        gradcheck("dice_loss", p0, [&](const Variable & v) { return ag::dice_loss(ag::sigmoid(v), Y); });
        gradcheck("nll_loss", p0, [&](const Variable & v) { return ag::nll_loss(ag::log_softmax(v), labels); });
        gradcheck("soft_cross_entropy", p0, [&](const Variable & v) { return ag::soft_cross_entropy(v, r); });
        gradcheck("kl_div", p0, [&](const Variable & v) { return ag::kl_div(ag::log_softmax(v), r); });
        gradcheck("multi_margin_loss", p0, [&](const Variable & v) { return ag::multi_margin_loss(v, labels, 0.5); });
        gradcheck("hinge_loss", p0, [&](const Variable & v) { return ag::hinge_loss(v, S, 0.5); });
        gradcheck("squared_hinge_loss", p0, [&](const Variable & v) { return ag::squared_hinge_loss(v, S); });
        gradcheck("soft_margin_loss", p0, [&](const Variable & v) { return ag::soft_margin_loss(v, S); });
        gradcheck("margin_ranking_loss", p0, [&](const Variable & v) { return ag::margin_ranking_loss(v, T, S, 0.1); });
        gradcheck("hinge_embedding_loss", p0, [&](const Variable & v) { return ag::hinge_embedding_loss(v, pm, 1.0); });
        gradcheck("poisson_nll_loss", p0, [&](const Variable & v) { return ag::poisson_nll_loss(v, Variable(cnt)); });
        gradcheck("gaussian_nll_loss (mean)", p0, [&](const Variable & v) {
            return ag::gaussian_nll_loss(v, T, Variable(var0)); });
        gradcheck("gaussian_nll_loss (variance)", var0, [&](const Variable & v) {
            return ag::gaussian_nll_loss(P, T, v); });
        gradcheck("cosine_embedding_loss", p0, [&](const Variable & v) {
            return ag::cosine_embedding_loss(v, Variable(e0), yy, 0.2); });
        gradcheck("triplet_margin_loss", p0, [&](const Variable & v) {
            return ag::triplet_margin_loss(v, T, Variable(e0)); });
    }

    // ---------------------------------------------------------------------
    section("sgd_step: fit y = 2x + 1 with plain gradient descent");
    {
        TensorXd X = np::reshape(np::linspace(-1, 1, 20), {20, 1});
        TensorXd Yt = X * 2.0 + 1.0;
        Variable w(np::zeros({1, 1}), true), b(np::zeros({1}), true);
        std::vector<Variable> params = {w, b};               // handles share the parameters' nodes
        double loss0 = 0, loss = 0;
        for (int it = 0 ; it < 300 ; it++) {
            Variable l = ag::mse_loss(ag::matmul(Variable(X), w) + b, Variable(Yt));
            if (it == 0) loss0 = item(l);
            loss = item(l);
            l.backward();
            ag::sgd_step(params, 0.5);                         // w -= lr * grad, then the gradients are cleared
        }
        printf("  loss %.4f -> %.2e, w = %.6f, b = %.6f\n", loss0, loss, item(w), item(b));
        check(near(item(w), 2.0, 1e-4) && near(item(b), 1.0, 1e-4) && !w.has_grad(), "sgd_step converges and clears gradients");
    }

    printf("\n%d/%d checks passed\n", checks - failed, checks);
    return failed ? 1 : 0;
}
