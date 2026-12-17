/*
    API example: nn_utils.hpp and nn_llm.hpp

      nn::utils                  gradient clipping, Conv/Linear + BatchNorm fusion, old-style
                                 weight_norm / spectral_norm removal, skip_init, memory formats
      nn::utils::rnn             PackedSequence and every pack / pad / unpad function
      nn::utils::parametrize     register_parametrization and friends
      nn::utils::parametrizations orthogonal, weight_norm, spectral_norm (and their classes)
      nn::utils::stateless       functional_call
      nn::DataParallel, nn::DistributedDataParallel
      ag::matrix_exp, ag::solve  differentiable matrix exponential and linear solve
      nn_llm.hpp                 RoPE, ALiBi, positional encodings, KV cache, grouped-query
                                 attention, gated feed-forward, mixture of experts, LoRA,
                                 LLaMA decoder blocks and model, token sampling

    Every call is checked against a closed form or another API where one exists.
*/
#include "tensorlib.hpp"
#include <cstdio>
#include <cmath>
#include <limits>
#include <random>
#include <set>
#include <string>
#include <vector>

static int checks = 0, failed = 0;
static void check(bool ok, const char * what) { checks++; if (!ok) { failed++; printf("FAILED: %s\n", what); } }
static void section(const char * s) { printf("\n=== %s ===\n", s); }

// largest absolute difference between two tensors of the same size
static double maxdiff(const TensorXd & a, const TensorXd & b) {
    if (a.vec_data().size() != b.vec_data().size()) return 1e300;
    double m = 0;
    for (size_t i = 0 ; i < a.vec_data().size() ; i++) m = std::max(m, std::abs(a.vec_data()[i] - b.vec_data()[i]));
    return m;
}
static bool close(const TensorXd & a, const TensorXd & b, double tol = 1e-9) { return maxdiff(a, b) <= tol; }
static double sumsq(const TensorXd & a) { double s = 0; for (auto v : a.vec_data()) s += v * v; return s; }
// || Q^T Q - I || (columns orthonormal)
static double ortho_error(const TensorXd & Q) {
    const int k = Q.shape()[1];
    return maxdiff(Q.transpose() & Q, np::eye(k));
}
// rows [t0, t1) of a (1, T, D) tensor as a (t1 - t0, D) tensor
static TensorXd rows_of(const TensorXd & x, int t0, int t1) {
    const int D = x.shape()[2];
    std::vector<input_t> v(x.vec_data().begin() + (size_t)t0 * D, x.vec_data().begin() + (size_t)t1 * D);
    return TensorXd(v, {t1 - t0, D});
}
static TensorXd tokens(const std::vector<int> & ids) {
    std::vector<input_t> v(ids.begin(), ids.end());
    return TensorXd(v, {1, (int)ids.size()});
}

int main() {
#ifdef _WIN32
    setvbuf(stdout, nullptr, _IONBF, 0);
#else
    setvbuf(stdout, nullptr, _IOLBF, 0);
#endif
    np::random::seed(0);
    ag::manual_seed(0);
    const double inf = std::numeric_limits<double>::infinity();

    // ------------------------------------------------------------------
    section("ag::matrix_exp and ag::solve (with gradients)");
    {
        // exp of a diagonal matrix is the exp of the diagonal
        Variable D(np::array({1.0, 0.0, 0.0, -2.0}, {2, 2}), true);
        Variable E = ag::matrix_exp(D);
        check(close(E.value(), np::array({std::exp(1.0), 0.0, 0.0, std::exp(-2.0)}, {2, 2}), 1e-10), "matrix_exp(diag)");
        // exp of a skew-symmetric matrix is a rotation
        Variable S(np::array({0.0, -0.7, 0.7, 0.0}, {2, 2}));
        check(close(ag::matrix_exp(S).value(), np::array({std::cos(0.7), -std::sin(0.7), std::sin(0.7), std::cos(0.7)}, {2, 2}), 1e-10),
              "matrix_exp(skew) is a rotation");
        // gradient of sum(W * expm(A)) against central finite differences
        TensorXd A0 = np::random::randn({3, 3}) * 0.5, Wt = np::random::randn({3, 3});
        Variable A(A0, true);
        ag::sum(ag::matrix_exp(A) * Variable(Wt)).backward();
        double worst = 0, h = 1e-5;
        for (int i = 0 ; i < 9 ; i++) {
            TensorXd Ap = A0, Am = A0; Ap.vec_data()[i] += h; Am.vec_data()[i] -= h;
            double fp = np::sum(np::linalg::expm(Ap) * Wt).item(), fm = np::sum(np::linalg::expm(Am) * Wt).item();
            worst = std::max(worst, std::abs((fp - fm) / (2 * h) - A.grad().vec_data()[i]));
        }
        printf("matrix_exp: gradient vs finite differences, max error %.2e\n", worst);
        check(worst < 1e-6, "matrix_exp gradient");

        // X = A^-1 B; check A X = B and the gradients of sum(X)
        TensorXd M0 = np::random::randn({3, 3}) + np::eye(3) * 3.0, B0 = np::random::randn({3, 2});
        Variable M(M0, true), B(B0, true);
        Variable X = ag::solve(M, B);
        check(close(M0 & X.value(), B0, 1e-10), "solve: A X = B");
        ag::sum(X).backward();
        worst = 0;
        for (int i = 0 ; i < 9 ; i++) {
            TensorXd Mp = M0, Mm = M0; Mp.vec_data()[i] += h; Mm.vec_data()[i] -= h;
            double fp = np::sum(np::linalg::solve(Mp, B0)).item(), fm = np::sum(np::linalg::solve(Mm, B0)).item();
            worst = std::max(worst, std::abs((fp - fm) / (2 * h) - M.grad().vec_data()[i]));
        }
        for (int i = 0 ; i < 6 ; i++) {
            TensorXd Bp = B0, Bm = B0; Bp.vec_data()[i] += h; Bm.vec_data()[i] -= h;
            double fp = np::sum(np::linalg::solve(M0, Bp)).item(), fm = np::sum(np::linalg::solve(M0, Bm)).item();
            worst = std::max(worst, std::abs((fp - fm) / (2 * h) - B.grad().vec_data()[i]));
        }
        printf("solve: gradient vs finite differences, max error %.2e\n", worst);
        check(worst < 1e-6, "solve gradient");
    }

    // ------------------------------------------------------------------
    section("nn::utils: gradient clipping");
    {
        // two parameters whose gradients are exactly (3, 4) and (12): total 2-norm 13
        Variable a(np::array({1.0, 1.0}, {2}), true), b(np::array({1.0}, {1}), true);
        std::vector<Variable> params = { a, b };
        auto make_grads = [&] {
            a.zero_grad(); b.zero_grad();
            (ag::sum(a * Variable(np::array({3.0, 4.0}, {2}))) + ag::sum(b * Variable(np::array({12.0}, {1})))).backward();
        };
        // get_total_norm: the p-norm of several tensors taken as one long vector
        std::vector<TensorXd> ts = { np::array({3.0, -4.0}, {2}), np::array({0.0, 12.0}, {2}) };
        check(std::abs(nn::utils::get_total_norm(ts) - 13.0) < 1e-12, "get_total_norm 2-norm");
        check(std::abs(nn::utils::get_total_norm(ts, 1.0) - 19.0) < 1e-12, "get_total_norm 1-norm");
        check(nn::utils::get_total_norm(ts, inf) == 12.0, "get_total_norm inf-norm");
        check(nn::utils::get_total_norm(ts, 0.0) == 3.0, "get_total_norm 0-norm counts non-zeros");
        bool threw = false;
        try { nn::utils::get_total_norm({ np::array({inf}, {1}) }, 2.0, true); } catch (const std::runtime_error &) { threw = true; }
        check(threw, "get_total_norm error_if_nonfinite throws");

        // clip_grad_norm_: returns the norm before clipping and scales by max_norm / norm
        make_grads();
        double n = nn::utils::clip_grad_norm_(params, 6.5);
        printf("clip_grad_norm_: norm before %.3f, grads after (%.4f, %.4f) (%.4f)\n", n,
               a.grad().vec_data()[0], a.grad().vec_data()[1], b.grad().vec_data()[0]);
        check(std::abs(n - 13.0) < 1e-12 && std::abs(a.grad().vec_data()[1] - 2.0) < 1e-6 && std::abs(b.grad().vec_data()[0] - 6.0) < 1e-6,
              "clip_grad_norm_ halves the gradients");
        // a norm that is already small is left alone
        make_grads();
        nn::utils::clip_grad_norm_(params, 100.0);
        check(a.grad().vec_data()[0] == 3.0, "clip_grad_norm_ does nothing below max_norm");
        // clip_grad_norm (same, without the trailing underscore) with the inf-norm
        make_grads();
        double ninf = nn::utils::clip_grad_norm(params, 1.2, inf);
        check(ninf == 12.0 && std::abs(b.grad().vec_data()[0] - 1.2) < 1e-6, "clip_grad_norm inf-norm");
        // clip_grads_with_norm_: scale by a norm computed elsewhere (e.g. with get_total_norm)
        make_grads();
        double total = nn::utils::get_total_norm({ a.grad(), b.grad() });
        nn::utils::clip_grads_with_norm_(params, 1.3, total);
        check(std::abs(std::sqrt(sumsq(a.grad()) + sumsq(b.grad())) - 1.3) < 1e-6, "clip_grads_with_norm_");
        // clip_grad_value_: clamp each element
        make_grads();
        nn::utils::clip_grad_value_(params, 3.5);
        check(a.grad().vec_data()[0] == 3.0 && a.grad().vec_data()[1] == 3.5 && b.grad().vec_data()[0] == 3.5, "clip_grad_value_");
    }

    // ------------------------------------------------------------------
    section("nn::utils: parameter vectors, freezing and summaries (nn_layers.hpp)");
    {
        nn::Sequential net;
        net.add<nn::Linear>(3, 4).add<nn::ReLU>().add<nn::Linear>(4, 2);
        auto ps = net.parameters();
        TensorXd flat = nn::utils::parameters_to_vector(ps);
        check((size_t)flat.vec_data().size() == net.num_parameters(), "parameters_to_vector length");
        TensorXd twice = flat * 2.0;
        nn::utils::vector_to_parameters(twice, ps);
        check(close(nn::utils::parameters_to_vector(net.parameters()), twice), "vector_to_parameters round trip");
        nn::utils::freeze(net);
        check(nn::utils::trainable_parameters(net).empty(), "freeze");
        nn::utils::unfreeze(net);
        check(nn::utils::trainable_parameters(net).size() == ps.size(), "unfreeze");
        printf("%s", nn::utils::summary(net).c_str());
    }

    // ------------------------------------------------------------------
    section("nn::utils: Conv / Linear + BatchNorm fusion");
    {
        // a BatchNorm with non-trivial statistics and affine parameters, in eval mode
        auto randomize = [](nn::BatchNorm & bn) {
            bn.running_mean = np::random::randn({bn.C});
            bn.running_var = np::random::uniform(0.5, 2.0, {bn.C});
            bn.weight.value() = np::random::randn({bn.C});
            bn.bias.value() = np::random::randn({bn.C});
            bn.eval();
        };
        // Conv2d + BatchNorm2d
        nn::Conv2d conv(3, 6, 3, 1, 1);
        nn::BatchNorm2d bn(6); randomize(bn);
        conv.eval();
        Variable x(np::random::randn({2, 3, 5, 5}));
        TensorXd ref = bn(conv(x)).value();
        nn::utils::fuse_conv_bn_eval(conv, bn);
        check(close(conv(x).value(), ref, 1e-10), "fuse_conv_bn_eval");

        // ConvTranspose2d (groups = 2) + BatchNorm2d: output channels are axis 1, pass transpose = true
        nn::ConvTranspose2d ct(4, 6, 3, 1, 0, 0, 2);
        nn::BatchNorm2d bn2(6); randomize(bn2);
        ct.eval();
        Variable xt(np::random::randn({1, 4, 3, 3}));
        TensorXd ref2 = bn2(ct(xt)).value();
        nn::utils::fuse_conv_bn_eval(ct, bn2, true);
        check(close(ct(xt).value(), ref2, 1e-10), "fuse_conv_bn_eval transpose");

        // a convolution without a bias gets one
        nn::Conv1d nb(2, 3, 3, 1, 0, 1, 1, false);
        nn::BatchNorm1d bn3(3); randomize(bn3);
        nb.eval();
        Variable x1(np::random::randn({2, 2, 7}));
        TensorXd ref3 = bn3(nb(x1)).value();
        nn::utils::fuse_conv_bn_eval(nb, bn3);
        check(nb.bias != nullptr && close(nb(x1).value(), ref3, 1e-10), "fuse_conv_bn_eval adds a bias");

        // Linear + BatchNorm1d
        nn::Linear lin(5, 4);
        nn::BatchNorm1d bn4(4); randomize(bn4);
        lin.eval();
        Variable xl(np::random::randn({3, 5}));
        TensorXd ref4 = bn4(lin(xl)).value();
        nn::utils::fuse_linear_bn_eval(lin, bn4);
        check(close(lin(xl).value(), ref4, 1e-10), "fuse_linear_bn_eval");

        // the weight-level functions; an empty conv bias means "no bias"
        TensorXd w = np::random::randn({2, 1, 1, 1});
        auto [fw, fb] = nn::utils::fuse_conv_bn_weights(w, TensorXd(), np::array({1.0, 2.0}, {2}), np::array({3.0, 0.0}, {2}),
                                                        1.0, np::array({2.0, 1.0}, {2}), np::array({0.5, 0.0}, {2}));
        // scale = gamma / sqrt(var + eps) = (1, 1); b = (0 - mean) * scale + beta = (-0.5, -2)
        check(close(fw, w) && close(fb, np::array({-0.5, -2.0}, {2})), "fuse_conv_bn_weights");
        auto [lw, lb] = nn::utils::fuse_linear_bn_weights(np::ones({2, 1}), np::array({1.0}, {1}), np::array({0.0}, {1}),
                                                          np::array({3.0}, {1}), 1.0, np::array({4.0}, {1}), np::array({1.0}, {1}));
        // scale = 4 / 2 = 2: w = 2, b = 1 * 2 + 1 = 3
        check(close(lw, np::array({2.0, 2.0}, {2, 1})) && close(lb, np::array({3.0}, {1})), "fuse_linear_bn_weights");

        // memory formats: tensors here have one layout, so these return the module unchanged
        nn::Conv2d c2(1, 1, 1);
        nn::Conv3d c3(1, 1, 1);
        check(&nn::utils::convert_conv2d_weight_memory_format(c2) == &c2, "convert_conv2d_weight_memory_format");
        check(&nn::utils::convert_conv3d_weight_memory_format(c3, "channels_last_3d") == &c3, "convert_conv3d_weight_memory_format");
    }

    // ------------------------------------------------------------------
    section("nn::utils: remove_weight_norm, remove_spectral_norm, skip_init");
    {
        // old hook-based weight_norm (nn_layers.hpp) and its removal
        nn::Linear lin(4, 3);
        TensorXd w0 = lin.weight.value();
        nn::utils::weight_norm(lin);
        check(lin.find_parameter("weight_g") != nullptr, "weight_norm adds weight_g");
        nn::utils::remove_weight_norm(lin);
        check(close(lin.weight.value(), w0, 1e-12) && !lin.find_parameter("weight_g") && lin.parameters().size() == 2,
              "remove_weight_norm keeps the weight");
        bool threw = false;
        try { nn::utils::remove_weight_norm(lin); } catch (const std::invalid_argument &) { threw = true; }
        check(threw, "remove_weight_norm without weight_norm throws");

        // old spectral_norm and its removal: the weight keeps its normalized value
        nn::Linear sl(6, 5);
        nn::utils::spectral_norm(sl, "weight", 1, 1e-12, 0);   // (name, n_power_iterations, eps, dim), as in torch
        for (int i = 0 ; i < 30 ; i++) sl(Variable(np::ones({1, 6})));   // more power iterations
        TensorXd wn = sl.weight.value();
        nn::utils::remove_spectral_norm(sl);
        auto [U, Sv, Vt] = np::linalg::svd(sl.weight.value());
        printf("remove_spectral_norm: top singular value %.6f\n", Sv.vec_data()[0]);
        check(close(sl.weight.value(), wn) && std::abs(Sv.vec_data()[0] - 1.0) < 1e-4 && !sl.find_parameter("weight_orig"),
              "remove_spectral_norm");

        // skip_init: random initializers give zeros, constant ones still apply
        auto zl = nn::utils::skip_init<nn::Linear>(8, 4);
        auto zb = nn::utils::skip_init<nn::BatchNorm>(4);
        check(np::sum(np::abs(zl->weight.value())).item() == 0 && close(zb->weight.value(), np::ones({4})), "skip_init");
        // every random initializer honours skip_init, trunc_normal included
        struct TruncInit : nn::Module {
            Variable & w;
            TruncInit() : w(register_parameter("w", nn::init::trunc_normal({4, 4}, 0.0, 1.0, -2.0, 2.0))) {}
        };
        auto zt = nn::utils::skip_init<TruncInit>();
        check(np::sum(np::abs(zt->w.value())).item() == 0, "skip_init: trunc_normal gives zeros too");
        nn::Linear normal(8, 4);   // initialization is back to normal afterwards
        check(np::sum(np::abs(normal.weight.value())).item() > 0, "skip_init restores initialization");
    }

    // ------------------------------------------------------------------
    section("nn::utils::rnn: packed and padded sequences");
    {
        namespace R = nn::utils::rnn;
        const int D = 2;
        std::vector<Variable> seqs = { Variable(np::random::randn({4, D})), Variable(np::random::randn({2, D})),
                                       Variable(np::random::randn({3, D})) };
        std::vector<long> lengths = { 4, 2, 3 };

        // pad_sequence: (N, T_max, D), right padding with zeros by default
        Variable padded = R::pad_sequence(seqs);
        check(padded.shape() == std::vector<int>({3, 4, D}), "pad_sequence shape");
        check(padded.value().vec_data()[(1 * 4 + 3) * D] == 0.0, "pad_sequence pads with 0");
        // left padding with -1, time-first, TensorXd overload
        TensorXd left = R::pad_sequence(std::vector<TensorXd>{ seqs[0].value(), seqs[1].value() }, false, -1.0, "left");
        check(left.shape() == std::vector<int>({4, 2, D}), "pad_sequence time-first shape");
        // sequence 1 (length 2) occupies steps 2 and 3; steps 0 and 1 are -1
        check(left.vec_data()[(0 * 2 + 1) * D] == -1.0 && left.vec_data()[(2 * 2 + 1) * D] == seqs[1].value().vec_data()[0],
              "pad_sequence left padding");

        // pack_padded_sequence with unsorted lengths: sorted by length, laid out step by step
        R::PackedSequence p = R::pack_padded_sequence(padded, lengths, true, false);
        printf("batch_sizes:"); for (long v : p.batch_sizes) printf(" %ld", v);
        printf("  sorted_indices:"); for (long v : p.sorted_indices) printf(" %ld", v); printf("\n");
        check(p.batch_sizes == std::vector<long>({3, 3, 2, 1}), "PackedSequence batch_sizes");
        check(p.sorted_indices == std::vector<long>({0, 2, 1}) && p.unsorted_indices == R::invert_permutation(p.sorted_indices),
              "PackedSequence sorted / unsorted indices");
        check(p.data.shape() == std::vector<int>({9, D}), "PackedSequence data holds every valid step");
        check(R::invert_permutation({2, 0, 1}) == std::vector<long>({1, 2, 0}), "invert_permutation");
        check(R::packed_lengths(p) == lengths, "packed_lengths in batch order");
        // enforce_sorted = true rejects unsorted lengths
        bool threw = false;
        try { R::pack_padded_sequence(padded, lengths); } catch (const std::invalid_argument &) { threw = true; }
        check(threw, "pack_padded_sequence enforce_sorted throws");
        // int lengths, already sorted: no index lists
        R::PackedSequence ps = R::pack_padded_sequence(R::pad_sequence({ seqs[0], seqs[2], seqs[1] }), std::vector<int>{4, 3, 2});
        check(ps.sorted_indices.empty() && ps.batch_sizes == p.batch_sizes && close(ps.data.value(), p.data.value()),
              "pack_padded_sequence sorted, int lengths");

        // pad_packed_sequence: back to padded form, original order; total_length and padding_value
        auto [back, back_len] = R::pad_packed_sequence(p);
        check(close(back.value(), padded.value()) && back_len == lengths, "pad_packed_sequence round trip");
        auto [longer, l2] = R::pad_packed_sequence(p, true, -5.0, 6);
        check(longer.shape() == std::vector<int>({3, 6, D}) && longer.value().vec_data()[(1 * 6 + 2) * D] == -5.0,
              "pad_packed_sequence total_length / padding_value");
        // time-first input and output
        Variable tf = R::pad_sequence(seqs, false);
        auto [tf_back, tf_len] = R::pad_packed_sequence(R::pack_padded_sequence(tf, lengths, false, false), false);
        check(close(tf_back.value(), tf.value()), "pack / pad time-first");

        // unpad_sequence, pack_sequence, unpack_sequence
        auto un = R::unpad_sequence(padded, lengths);
        bool same = un.size() == 3;
        for (int b = 0 ; b < 3 && same ; b++) same = close(un[b].value(), seqs[b].value());
        check(same, "unpad_sequence");
        R::PackedSequence p2 = R::pack_sequence(seqs, false);
        auto unpacked = R::unpack_sequence(p2);
        same = unpacked.size() == 3;
        for (int b = 0 ; b < 3 && same ; b++) same = close(unpacked[b].value(), seqs[b].value());
        check(same && close(p2.data.value(), p.data.value()), "pack_sequence / unpack_sequence");

        // gradients flow through packing: d sum(packed.data) / d padded = 1 on valid steps
        Variable pv(padded.value(), true);
        ag::sum(R::pack_padded_sequence(pv, lengths, true, false).data).backward();
        check(np::sum(pv.grad()).item() == 9.0 * D, "pack_padded_sequence gradient");

        // an LSTM on a PackedSequence equals running each sequence on its own
        ag::manual_seed(1);
        nn::LSTM lstm(D, 3);
        R::PackedSequence out = lstm(p);
        TensorXd hn = lstm.h_n.value();
        auto outs = R::unpack_sequence(out);
        bool ok = true;
        for (int b = 0 ; b < 3 ; b++) {
            Variable one = ag::reshape(seqs[b], {1, (int)lengths[b], D});
            Variable y = lstm(one);
            ok = ok && close(ag::reshape(y, {(int)lengths[b], 3}).value(), outs[b].value(), 1e-12);
            for (int k = 0 ; k < 3 ; k++) ok = ok && std::abs(lstm.h_n.value().vec_data()[k] - hn.vec_data()[b * 3 + k]) < 1e-12;
        }
        check(ok, "LSTM on PackedSequence = per-sequence LSTM");
    }

    // ------------------------------------------------------------------
    section("nn::utils::parametrize");
    {
        namespace P = nn::utils::parametrize;
        // a symmetric-matrix parametrization; right_inverse gives the stored value for a given weight
        struct Symmetric : P::Parametrization {
            int calls = 0;
            Variable forward(const Variable & X) override {
                calls++;
                const int n = X.shape()[0];
                Variable upper(np::triu(np::ones({n, n}))), strict(np::triu(np::ones({n, n}), 1));
                return X * upper + ag::swapaxes(X * strict, 0, 1);
            }
            std::vector<TensorXd> right_inverse(const TensorXd & W) override { return { np::triu(W) }; }
        };
        struct Scale : nn::Module {   // any Module works as a (second) parametrization
            Variable forward(const Variable & X) override { return X * 2.0; }
        };
        nn::Linear m(4, 4);
        check(!P::is_parametrized(m), "is_parametrized before");
        auto sym = std::make_shared<Symmetric>();
        P::register_parametrization(m, "weight", sym);
        TensorXd W = m.weight.value();
        check(close(W, W.transpose()), "parametrized weight is symmetric");
        check(P::is_parametrized(m) && P::is_parametrized(m, "weight") && !P::is_parametrized(m, "bias"), "is_parametrized");
        bool has_key = false;
        for (auto & [n, t] : m.state_dict()) if (n == "parametrizations.weight.original") has_key = true;
        check(has_key, "original stored as parametrizations.weight.original");
        check(P::type_before_parametrizations(m) == "Linear", "type_before_parametrizations");

        // the base Parametrization: right_inverse is the identity, forward_multi calls forward
        struct Plain : P::Parametrization { Variable forward(const Variable & X) override { return X + 1.0; } } plain;
        TensorXd t = np::ones({2, 2});
        check(close(plain.right_inverse(t)[0], t) && close(plain.forward_multi({ Variable(t) }).value(), t + 1.0),
              "Parametrization defaults");

        // the weight is recomputed at every call; refresh() recomputes it by hand
        Variable * orig = m.find_parameter("parametrizations.weight.original");
        orig->value() = np::eye(4) * 3.0;
        P::refresh(m);
        check(close(m.weight.value(), np::eye(4) * 3.0), "refresh");

        // cached: each parametrized tensor is computed once while a cached object is alive
        Variable x(np::random::randn({2, 4}));
        int before = sym->calls;
        m(x); m(x);
        int uncached = sym->calls - before;
        before = sym->calls;
        { P::cached c; m(x); m(x); m(x); }
        printf("parametrization evaluations: 2 calls -> %d, 3 cached calls -> %d\n", uncached, sym->calls - before);
        check(uncached == 2 && sym->calls - before == 1, "cached");

        // a second parametrization is applied after the first
        P::register_parametrization(m, "weight", std::make_shared<Scale>());
        check(P::parametrizations_of(m, "weight").size() == 2 && close(m.weight.value(), np::eye(4) * 6.0), "chained parametrizations");
        check(P::parametrizations_of(m, "bias").empty(), "parametrizations_of unparametrized");

        // gradients reach the original
        m.zero_grad();
        ag::sum(m(x)).backward();
        check(orig->has_grad(), "gradient reaches the original");

        // transfer to another module: shares the original parameters
        nn::Linear m2(4, 4);
        P::transfer_parametrizations_and_params(m, m2);
        check(close(m2.weight.value(), m.weight.value()) && P::parametrizations_of(m2, "weight").size() == 2,
              "transfer_parametrizations_and_params");
        orig->value() = np::eye(4);
        P::refresh(m); P::refresh(m2);
        check(close(m2.weight.value(), np::eye(4) * 2.0), "transferred module shares the original");

        // remove: keep the parametrized value, or restore the original
        P::remove_parametrizations(m, "weight");
        check(!P::is_parametrized(m) && close(m.weight.value(), np::eye(4) * 2.0) && m.parameters().size() == 2,
              "remove_parametrizations leave_parametrized");
        TensorXd o2 = m2.find_parameter("parametrizations.weight.original")->value();
        P::remove_parametrizations(m2, "weight", false);
        check(close(m2.weight.value(), o2), "remove_parametrizations restores the original");

        // a parametrization with two stored tensors: forward_multi(xs) and right_inverse -> {g, d}
        struct ScaledDirection : P::Parametrization {
            std::vector<TensorXd> right_inverse(const TensorXd & W) override {
                double n = std::sqrt(sumsq(W));
                return { np::array({n}, {1}), W * (1.0 / n) };
            }
            Variable forward_multi(const std::vector<Variable> & xs) override { return xs[1] * xs[0]; }
        };
        nn::Linear m3(3, 2);
        TensorXd w3 = m3.weight.value();
        P::register_parametrization(m3, "weight", std::make_shared<ScaledDirection>());
        check(m3.find_parameter("parametrizations.weight.original0") && m3.find_parameter("parametrizations.weight.original1") &&
              close(m3.weight.value(), w3, 1e-12), "two originals (forward_multi)");
        bool threw = false;
        try { P::remove_parametrizations(m3, "weight", false); } catch (const std::invalid_argument &) { threw = true; }
        check(threw, "remove_parametrizations(leave_parametrized=false) needs a single original");
    }

    // ------------------------------------------------------------------
    section("nn::utils::parametrizations: orthogonal");
    {
        namespace PZ = nn::utils::parametrizations;
        namespace P = nn::utils::parametrize;
        // square weight: matrix_exp by default; tall and wide weights: householder
        nn::Linear sq(5, 5), tall(6, 3), wide(3, 6);
        PZ::orthogonal(sq); PZ::orthogonal(tall); PZ::orthogonal(wide);
        TensorXd Ww = wide.weight.value();
        printf("orthogonal: |W^T W - I| square %.1e, tall %.1e, |W W^T - I| wide %.1e\n",
               ortho_error(sq.weight.value()), ortho_error(tall.weight.value()), ortho_error(Ww.transpose()));
        check(ortho_error(sq.weight.value()) < 1e-10 && ortho_error(tall.weight.value()) < 1e-10 && ortho_error(Ww.transpose()) < 1e-10,
              "orthogonal weights satisfy W^T W = I");
        check(P::parametrizations_of(sq, "weight")[0]->name() == "_Orthogonal", "Orthogonal::name");
        // with use_trivialization the parameter starts at -I and the weight is the starting weight made orthogonal
        nn::Linear keep(4, 4);
        nn::init::orthogonal_(keep.weight);
        TensorXd start = keep.weight.value();
        PZ::orthogonal(keep, "weight", "cayley");
        check(close(keep.weight.value(), start, 1e-10), "orthogonal keeps an orthogonal starting weight");
        check(close(keep.find_parameter("parametrizations.weight.original")->value(), np::eye(4) * -1.0), "original starts at -I");

        // training keeps the weight orthogonal: fit a rotation
        nn::Linear rot(3, 3, false);
        PZ::orthogonal(rot, "weight", "matrix_exp");
        TensorXd target = np::linalg::expm(np::array({0, 0.3, -0.2, -0.3, 0, 0.5, 0.2, -0.5, 0}, {3, 3}));
        TensorXd X = np::random::randn({16, 3}), Y = X & target;
        optim::Adam opt(rot.parameters(), 0.05);
        double first = 0, last = 0;
        for (int s = 0 ; s < 150 ; s++) {
            opt.zero_grad();
            Variable loss = ag::mean(ag::square(rot(Variable(X)) - Variable(Y)));
            loss.backward(); opt.step();
            (s == 0 ? first : last) = loss.value().item();
        }
        P::refresh(rot);
        printf("orthogonal training: loss %.4f -> %.2e, |W^T W - I| = %.1e\n", first, last, ortho_error(rot.weight.value()));
        check(last < 1e-3 * first && ortho_error(rot.weight.value()) < 1e-10, "orthogonal stays orthogonal while training");

        // householder without trivialization stores the reflectors (geqrf) of the starting weight
        nn::Linear hh(5, 3);
        nn::init::orthogonal_(hh.weight);
        TensorXd q0 = hh.weight.value();
        PZ::orthogonal(hh, "weight", "householder", false);
        printf("householder (no trivialization): |W^T W - I| %.1e, |W - W0| %.1e\n", ortho_error(hh.weight.value()), maxdiff(hh.weight.value(), q0));
        check(ortho_error(hh.weight.value()) < 1e-10 && close(hh.weight.value(), q0, 1e-10), "householder right_inverse reproduces W");
        // matrix_exp / cayley cannot start from a given weight without trivialization
        bool threw = false;
        nn::Linear bad(3, 3);
        try { PZ::orthogonal(bad, "weight", "matrix_exp", false); } catch (const std::invalid_argument &) { threw = true; }
        check(threw, "orthogonal matrix_exp without trivialization throws");

        // the Orthogonal class on its own: forward maps any matrix to an orthogonal one
        PZ::Orthogonal cay({4, 4}, "cayley", false);
        check(ortho_error(cay.forward(Variable(np::random::randn({4, 4}))).value()) < 1e-10, "Orthogonal::forward cayley");
        PZ::Orthogonal hq({5, 3}, "householder", false);
        auto [Q, Rr] = np::linalg::qr(np::random::randn({5, 3}));
        TensorXd A = hq.right_inverse(Q)[0];
        check(close(hq.forward(Variable(A)).value(), Q, 1e-10), "Orthogonal::right_inverse / forward round trip");
        PZ::Orthogonal triv({3, 3}, "matrix_exp", true);
        TensorXd neg = triv.right_inverse(np::eye(3))[0];
        check(close(neg, np::eye(3) * -1.0) && close(triv.forward(Variable(neg)).value(), np::eye(3), 1e-12) && triv.name() == "_Orthogonal",
              "Orthogonal trivialization: base * expm(0)");
    }

    // ------------------------------------------------------------------
    section("nn::utils::parametrizations: weight_norm and spectral_norm");
    {
        namespace PZ = nn::utils::parametrizations;
        namespace P = nn::utils::parametrize;
        // weight_norm: w = g v / ||v||, g = original0 and v = original1
        nn::Conv2d conv(2, 3, 3);
        Variable x(np::random::randn({1, 2, 5, 5}));
        TensorXd y0 = conv(x).value();
        PZ::weight_norm(conv);
        check(close(conv(x).value(), y0, 1e-12), "weight_norm keeps the output");
        TensorXd & g = conv.find_parameter("parametrizations.weight.original0")->value();
        check(g.shape() == std::vector<int>({3, 1, 1, 1}), "weight_norm g has one norm per output channel");
        g = g * 2.0;            // doubling g doubles the weight
        P::refresh(conv);
        TensorXd v = conv.find_parameter("parametrizations.weight.original1")->value();
        // every output channel of the weight now has norm g
        bool norms_ok = true;
        for (int c = 0 ; c < 3 ; c++) {
            double s = 0; for (int k = 0 ; k < 18 ; k++) s += std::pow(conv.weight.value().vec_data()[c * 18 + k], 2);
            norms_ok = norms_ok && std::abs(std::sqrt(s) - g.vec_data()[c]) < 1e-10;
        }
        check(norms_ok && v.shape() == conv.weight.shape(), "weight_norm: ||w_c|| = g_c");
        // Linear: the default dim is 1 (output features of the (in, out) weight)
        nn::Linear lin(4, 3);
        PZ::weight_norm(lin);
        check(lin.find_parameter("parametrizations.weight.original0")->value().shape() == std::vector<int>({1, 3}), "weight_norm Linear dim");

        // the WeightNorm class
        PZ::WeightNorm wn(0);
        check(wn.axes(3) == std::vector<int>({1, 2}) && PZ::WeightNorm(-1).axes(2) == std::vector<int>({0, 1}), "WeightNorm::axes");
        TensorXd W = np::random::randn({2, 3});
        auto gv = wn.right_inverse(W);
        check(gv.size() == 2 && close(wn.forward_multi({ Variable(gv[0]), Variable(gv[1]) }).value(), W, 1e-12) && wn.name() == "_WeightNorm",
              "WeightNorm::right_inverse / forward_multi");

        // spectral_norm: largest singular value of the weight becomes 1
        nn::Linear sn(8, 5);
        PZ::spectral_norm(sn);
        for (int i = 0 ; i < 100 ; i++) sn(Variable(np::ones({1, 8})));   // one power iteration per training call
        auto [U, S, Vt] = np::linalg::svd(sn.weight.value());
        printf("spectral_norm: top singular value %.8f\n", S.vec_data()[0]);
        check(std::abs(S.vec_data()[0] - 1.0) < 1e-6, "spectral_norm sigma_max = 1");
        bool has_u = false;
        for (auto & [n, t] : sn.state_dict()) if (n.ends_with("_u")) has_u = true;
        check(has_u, "spectral_norm keeps _u as a buffer");

        // the SpectralNorm class: dim 1 of a 3-D tensor as rows
        TensorXd T3 = np::random::randn({2, 3, 4});
        PZ::SpectralNorm s3(T3, 1, 1, 1e-12);
        check(s3.perm(3) == std::vector<int>({1, 0, 2}), "SpectralNorm::perm");
        TensorXd M = s3.matrix(T3);
        check(M.shape() == std::vector<int>({3, 8}) && M.vec_data()[4] == T3.vec_data()[12], "SpectralNorm::matrix");
        check(std::abs(sumsq(s3.normalize(np::array({3.0, 4.0}, {2}))) - 1.0) < 1e-12, "SpectralNorm::normalize");
        s3.power_method(M, 200);
        auto [U3, S3, V3] = np::linalg::svd(M);
        double sigma = 0;
        for (int i = 0 ; i < 3 ; i++) for (int j = 0 ; j < 8 ; j++) sigma += s3._u.vec_data()[i] * M.vec_data()[i * 8 + j] * s3._v.vec_data()[j];
        check(std::abs(sigma - S3.vec_data()[0]) < 1e-8, "SpectralNorm::power_method finds sigma_max");
        s3.eval();
        TensorXd Wn = s3.forward(Variable(T3)).value();
        auto [U4, S4, V4] = np::linalg::svd(s3.matrix(Wn));
        check(std::abs(S4.vec_data()[0] - 1.0) < 1e-8 && s3.name() == "_SpectralNorm", "SpectralNorm::forward");
        // a 1-D tensor is divided by its norm
        PZ::SpectralNorm s1(np::array({3.0, 4.0}, {2}), 1, 0, 1e-12);
        check(close(s1.forward(Variable(np::array({3.0, 4.0}, {2}))).value(), np::array({0.6, 0.8}, {2}), 1e-12), "SpectralNorm 1-D");
    }

    // ------------------------------------------------------------------
    section("nn::utils::stateless::functional_call");
    {
        nn::Linear lin(3, 2);
        TensorXd w0 = lin.weight.value();
        Variable W(np::random::randn({3, 2}), true), b(np::array({1.0, -1.0}, {2}), true);
        TensorXd X = np::random::randn({4, 3});
        Variable y = nn::utils::stateless::functional_call(lin, {{"weight", W}, {"bias", b}}, Variable(X), true);
        TensorXd expect = X & W.value();
        for (int i = 0 ; i < 4 ; i++) { expect.vec_data()[i * 2] += 1.0; expect.vec_data()[i * 2 + 1] -= 1.0; }
        check(close(y.value(), expect, 1e-12), "functional_call uses the given tensors");
        check(close(lin.weight.value(), w0), "functional_call restores the module's own weight");
        ag::sum(y).backward();
        check(W.has_grad() && b.has_grad() && close(b.grad(), np::array({4.0, 4.0}, {2})), "functional_call gradients reach the given tensors");
        bool threw = false;
        try { nn::utils::stateless::functional_call(lin, {{"weight", W}}, Variable(X), true); } catch (const std::invalid_argument &) { threw = true; }
        check(threw, "functional_call strict: missing key throws");
        threw = false;
        try { nn::utils::stateless::functional_call(lin, {{"nope", W}}, Variable(X)); } catch (const std::invalid_argument &) { threw = true; }
        check(threw && close(lin.weight.value(), w0), "functional_call unexpected key throws, module unchanged");
        // buffers too: BatchNorm running_mean in eval mode
        nn::BatchNorm1d bn(2); bn.eval();
        Variable xb(np::array({1.0, 2.0}, {1, 2}));
        Variable yb = nn::utils::stateless::functional_call(bn, {{"running_mean", Variable(np::array({1.0, 2.0}, {2}))}}, xb);
        check(close(yb.value(), np::zeros({1, 2}), 1e-12) && close(bn.running_mean, np::zeros({2})), "functional_call with a buffer");
    }

    // ------------------------------------------------------------------
    section("nn::DataParallel and nn::DistributedDataParallel");
    {
        auto inner = std::make_shared<nn::Linear>(4, 2);
        nn::DataParallel dp(inner, {0, 1});
        Variable x(np::random::randn({3, 4}));
        check(close(dp.forward(x).value(), (*inner)(x).value()) && close(dp(x).value(), (*inner)(x).value()), "DataParallel::forward");
        dp.train(false);
        check(!inner->is_training() && dp.name() == "DataParallel", "DataParallel::train / name");
        check(dp.state_dict()[0].first == "module.weight", "DataParallel state_dict keys start with module.");
        nn::DistributedDataParallel ddp(inner);
        printf("DDP world_size %d, rank %d, name %s\n", ddp.world_size(), ddp.rank(), ddp.name().c_str());
        check(ddp.world_size() == 1 && ddp.rank() == 0 && ddp.name() == "DistributedDataParallel", "DistributedDataParallel info");
        check(close(ddp.forward(x).value(), (*inner)(x).value()), "DistributedDataParallel::forward");
    }

    // ------------------------------------------------------------------
    section("nn_llm: positions (RoPE, ALiBi, sinusoidal, learned)");
    {
        // RoPE rotates pairs (x_i, x_{i + d/2}): norms are kept and q.k depends only on the offset
        nn::RotaryEmbedding rope(8, 64);
        Variable q(np::random::randn({1, 1, 8})), k(np::random::randn({1, 1, 8}));
        auto dot = [](const Variable & a, const Variable & b) { return np::sum(a.value() * b.value()).item(); };
        check(std::abs(sumsq(rope.apply(q, 5).value()) - sumsq(q.value())) < 1e-10, "RoPE keeps norms");
        double d1 = dot(rope.apply(q, 7), rope.apply(k, 3)), d2 = dot(rope.apply(q, 20), rope.apply(k, 16));
        printf("RoPE: q.k at positions (7, 3) %.6f, at (20, 16) %.6f\n", d1, d2);
        check(std::abs(d1 - d2) < 1e-10, "RoPE: relative positions");
        check(close(rope.apply(q, 0).value(), q.value(), 1e-15), "RoPE at position 0 is the identity");
        // a whole (N, H, T, d) tensor equals each step on its own
        Variable seq(np::random::randn({1, 2, 3, 8}));
        Variable rs = rope.apply(seq, 4);
        Variable step = rope.apply(ag::slice(seq, 2, 1, 2), 5);
        check(close(ag::slice(rs, 2, 1, 2).value(), step.value(), 1e-12), "RoPE start offset");

        // ALiBi: -m_h |i - j| with m_h = 2^(-8 (h+1) / H)
        TensorXd al = nn::alibi_bias(2, 3, 3);
        check(al.shape() == std::vector<int>({2, 3, 3}) && std::abs(al.vec_data()[2 * 3 + 0] + 2 * std::pow(2.0, -4.0)) < 1e-15 &&
              std::abs(al.vec_data()[9 + 2 * 3 + 0] + 2 * std::pow(2.0, -8.0)) < 1e-15, "alibi_bias");
        check(nn::alibi_bias(1, 1, 3, 2).vec_data()[2] == 0.0, "alibi_bias start");

        // sinusoidal: pe[t] = (sin t, cos t, sin t/100, cos t/100) for dim 4
        nn::SinusoidalPositionalEncoding spe(4, 16);
        Variable zeros(np::zeros({1, 3, 4}));
        TensorXd e = spe(zeros).value();
        check(std::abs(e.vec_data()[4 * 2 + 0] - std::sin(2.0)) < 1e-12 && std::abs(e.vec_data()[4 * 2 + 3] - std::cos(0.02)) < 1e-12,
              "SinusoidalPositionalEncoding values");
        check(close(rows_of(spe.forward(zeros, 2).value(), 0, 1), rows_of(e, 2, 3)), "SinusoidalPositionalEncoding start");
        check(close(spe.forward(zeros).value(), e), "SinusoidalPositionalEncoding::forward");

        // learned: x + table[start .. start + T - 1]
        nn::LearnedPositionalEmbedding lpe(10, 4);
        TensorXd le = lpe.forward(zeros, 2).value();
        std::vector<input_t> rows(lpe.table.weight.value().vec_data().begin() + 8, lpe.table.weight.value().vec_data().begin() + 20);
        check(close(le, TensorXd(rows, {1, 3, 4})), "LearnedPositionalEmbedding::forward(start)");
        std::vector<input_t> rows0(lpe.table.weight.value().vec_data().begin(), lpe.table.weight.value().vec_data().begin() + 12);
        check(close(lpe(zeros).value(), TensorXd(rows0, {1, 3, 4})), "LearnedPositionalEmbedding::forward");
    }

    // ------------------------------------------------------------------
    section("nn_llm: GroupedQueryAttention and KVCache");
    {
        ag::manual_seed(2);
        const int dim = 16;
        Variable x(np::random::randn({1, 6, dim}));
        // 4 query heads sharing 2 key/value heads, RoPE, causal
        nn::GroupedQueryAttention gqa(dim, 4, 2, true, 32);
        gqa.eval();
        TensorXd full = gqa(x).value();
        check(full.shape() == std::vector<int>({1, 6, dim}), "GQA output shape");
        // causal: the first 3 outputs do not depend on later tokens
        TensorXd first3 = gqa(ag::slice(x, 1, 0, 3)).value();
        check(close(first3, rows_of(full, 0, 3), 1e-12), "GQA is causal");
        // KV cache: prompt of 4, then 1 + 1 tokens, equals the full recomputation
        nn::KVCache cache;
        check(cache.length() == 0, "KVCache starts empty");
        TensorXd a = gqa.forward(ag::slice(x, 1, 0, 4), &cache, 0).value();
        TensorXd b = gqa.forward(ag::slice(x, 1, 4, 5), &cache, 4).value();
        TensorXd c = gqa.forward(ag::slice(x, 1, 5, 6), &cache, 5).value();
        printf("KVCache length %d, cached keys (%d,%d,%d,%d)\n", cache.length(), cache.k.shape()[0], cache.k.shape()[1], cache.k.shape()[2], cache.k.shape()[3]);
        check(cache.length() == 6 && cache.k.shape()[1] == 2, "KVCache length / kv heads");
        check(close(rows_of(a, 0, 4), rows_of(full, 0, 4), 1e-12) && close(rows_of(b, 0, 1), rows_of(full, 4, 5), 1e-12) &&
              close(rows_of(c, 0, 1), rows_of(full, 5, 6), 1e-12), "KV-cache attention equals full recomputation");
        cache.clear();
        check(cache.length() == 0, "KVCache::clear");

        // sliding window 1: each token attends only to itself, so out = o_proj(v_proj(x)) (MHA, no bias)
        nn::GroupedQueryAttention win(dim, 4, -1, true, 32, 10000.0, true, 0.0, 1);
        TensorXd self = win.o_proj(win.v_proj(x)).value();
        check(close(win(x).value(), self, 1e-12), "sliding window");
        // extra mask: allow only key 0, so every output equals the first one
        TensorXd mask = np::ones({6, 6});
        for (int i = 0 ; i < 6 ; i++) mask.vec_data()[i * 6] = 0;
        nn::GroupedQueryAttention mha(dim, 4, 4, false, 32, 10000.0, true, 0.0, 0, true, false);   // MHA with biases, no RoPE
        TensorXd m2 = mha.forward(x, nullptr, 0, &mask).value();
        TensorXd v0 = rows_of(mha.o_proj(mha.v_proj(ag::slice(x, 1, 0, 1))).value(), 0, 1);
        bool all_v0 = true;
        for (int t = 0 ; t < 6 ; t++) all_v0 = all_v0 && close(rows_of(m2, t, t + 1), v0, 1e-12);
        check(all_v0, "extra mask: every query reads key 0 only");
        // multi-query (1 kv head) with ALiBi instead of RoPE, non-causal
        nn::GroupedQueryAttention mqa(dim, 4, 1, false, 32, 10000.0, false, 0.0, 0, false, true);
        TensorXd yq = mqa(x).value();
        check(yq.shape() == std::vector<int>({1, 6, dim}) && mqa.k_proj.weight.shape()[1] == 4 && std::isfinite(sumsq(yq)), "multi-query + ALiBi");
        // gradients flow to every projection
        gqa.train();
        ag::sum(gqa(x)).backward();
        check(gqa.q_proj.weight.has_grad() && gqa.v_proj.weight.has_grad(), "GQA backward");
    }

    // ------------------------------------------------------------------
    section("nn_llm: gated feed-forward, mixture of experts, LoRA");
    {
        ag::manual_seed(3);
        Variable x(np::random::randn({2, 3, 4}));
        nn::SwiGLU sw(4, 8);
        check(close(sw(x).value(), sw.down(ag::silu(sw.gate(x)) * sw.up(x)).value(), 1e-12), "SwiGLU = down(silu(gate) * up)");
        nn::GeGLU ge(4, 8, true);
        check(close(ge(x).value(), ge.down(ag::gelu(ge.gate(x)) * ge.up(x)).value(), 1e-12) && ge.gate.bias, "GeGLU = down(gelu(gate) * up)");
        nn::GatedFeedForward rg(4, 6, "relu");
        check(close(rg.forward(x).value(), rg.down(ag::relu(rg.gate(x)) * rg.up(x)).value(), 1e-12), "GatedFeedForward relu");

        // MoE with top_k = num_experts: a softmax-weighted sum of every expert, aux loss = 1
        nn::MixtureOfExperts all(4, 8, 3, 3);
        TensorXd y = all(x).value();
        Variable xf = ag::reshape(x, {6, 4});
        Variable gates = ag::softmax(all.router(xf), -1);
        Variable ref;
        for (int e = 0 ; e < 3 ; e++) {
            Variable term = (*all.experts[e])(xf) * ag::slice(gates, 1, e, e + 1);
            ref = e == 0 ? term : ref + term;
        }
        check(close(y, ag::reshape(ref, {2, 3, 4}).value(), 1e-12), "MoE top_k = E is a soft mixture");
        check(std::abs(all.aux_loss.value().item() - 1.0) < 1e-12, "MoE aux_loss with every expert chosen = 1");
        // top-2 of 4: shape kept, gradients reach the router and some experts
        nn::MixtureOfExperts moe(4, 8, 4, 2);
        Variable ym = moe.forward(x);
        (ag::sum(ym) + moe.aux_loss).backward();
        printf("MoE top-2 of 4: output (%d,%d,%d), aux_loss %.4f\n", ym.shape()[0], ym.shape()[1], ym.shape()[2], moe.aux_loss.value().item());
        check(ym.shape() == x.shape() && moe.router.weight.has_grad() && moe.aux_loss.value().item() >= 1.0 - 1e-12, "MoE top-2");

        // LoRA: base frozen, B = 0 at init (output = base), merge / unmerge keep the output
        nn::LoRALinear lora(4, 5, 2, 4.0);
        Variable xl(np::random::randn({3, 4}));
        check(close(lora(xl).value(), lora.base(xl).value()), "LoRA starts as the base layer");
        check(!lora.base.weight.requires_grad() && nn::utils::trainable_parameters(lora).size() == 2, "LoRA trains only A and B");
        lora.B.value() = np::random::randn({2, 5});
        TensorXd w0 = lora.base.weight.value();
        TensorXd before = lora.forward(xl).value();
        check(close(before, lora.base(xl).value() + (xl.value() & lora.A.value() & lora.B.value()) * 2.0, 1e-12), "LoRA forward = xW + b + (alpha/r) xAB");
        lora.merge();
        check(lora.merged && close(lora(xl).value(), before, 1e-12), "LoRA merge gives the same output");
        lora.merge();   // a second merge does nothing
        check(close(lora(xl).value(), before, 1e-12), "LoRA merge is idempotent");
        lora.unmerge();
        check(!lora.merged && close(lora.base.weight.value(), w0, 1e-12) && close(lora(xl).value(), before, 1e-12), "LoRA unmerge");
    }

    // ------------------------------------------------------------------
    section("nn_llm: sample_token");
    {
        std::vector<input_t> logits = { 1.0, 3.0, 2.0, 0.0 };
        std::mt19937_64 gen(5);
        check(nn::sample_token(logits.data(), 4, 0.0) == 1, "sample_token greedy");
        check(nn::sample_token(logits.data(), 4, 1.0, 1, 1.0, &gen) == 1, "sample_token top_k = 1");
        check(nn::sample_token(logits.data(), 4, 1.0, 0, 0.1, &gen) == 1, "sample_token small top_p");
        int counts[4] = {0, 0, 0, 0};
        for (int i = 0 ; i < 2000 ; i++) counts[nn::sample_token(logits.data(), 4, 1.0, 2, 1.0, &gen)]++;
        // top-2 at temperature 1: p(1) = e^3 / (e^3 + e^2) = 0.731
        printf("top_k = 2 sampling counts: %d %d %d %d\n", counts[0], counts[1], counts[2], counts[3]);
        check(counts[0] == 0 && counts[3] == 0 && std::abs(counts[1] / 2000.0 - 0.731) < 0.04, "sample_token top_k = 2 frequencies");
        int hot = 0;
        for (int i = 0 ; i < 500 ; i++) hot += nn::sample_token(logits.data(), 4, 100.0, 0, 1.0, &gen) == 3;
        check(hot > 60, "sample_token high temperature is near uniform");
    }

    // ------------------------------------------------------------------
    section("nn_llm: DecoderBlock, LlamaConfig, LlamaModel");
    {
        nn::LlamaConfig cfg;
        cfg.vocab_size = 12; cfg.dim = 16; cfg.n_layers = 2; cfg.n_heads = 4; cfg.n_kv_heads = 2; cfg.max_seq_len = 32;
        ag::manual_seed(4);

        // one block: pre-norm attention + SwiGLU, with and without a cache
        nn::DecoderBlock block(cfg);
        Variable h(np::random::randn({1, 5, 16}));
        TensorXd hb = block(h).value();
        nn::KVCache bc;
        TensorXd p1 = block.forward(ag::slice(h, 1, 0, 3), &bc, 0).value();
        TensorXd p2 = block.forward(ag::slice(h, 1, 3, 5), &bc, 3).value();
        check(close(rows_of(p1, 0, 3), rows_of(hb, 0, 3), 1e-12) && close(rows_of(p2, 0, 2), rows_of(hb, 3, 5), 1e-12), "DecoderBlock with KV cache");
        check(std::dynamic_pointer_cast<nn::SwiGLU>(block.ffn) != nullptr, "DecoderBlock uses SwiGLU");

        nn::LlamaModel model(cfg);
        TensorXd toks = tokens({1, 2, 3, 4, 5, 6});
        TensorXd lg = model.logits(toks).value();
        check(lg.shape() == std::vector<int>({1, 6, 12}) && close(model.forward(Variable(toks)).value(), lg), "LlamaModel::forward / logits");
        // logits with KV caches: prompt of 4, then 2 more tokens
        model.eval();
        std::vector<nn::KVCache> caches(cfg.n_layers);
        TensorXd l1 = model.logits(tokens({1, 2, 3, 4}), &caches, 0).value();
        TensorXd l2 = model.logits(tokens({5, 6}), &caches, 4).value();
        check(caches[1].length() == 6 && close(rows_of(l1, 0, 4), rows_of(lg, 0, 4), 1e-11) && close(rows_of(l2, 0, 2), rows_of(lg, 4, 6), 1e-11),
              "LlamaModel::logits with KV caches");

        // train on a repeating pattern: next-token loss goes down
        model.train();
        std::vector<input_t> pattern; for (int i = 0 ; i < 22 ; i++) pattern.push_back("1234560"[i % 7] - '0');
        TensorXd batch(pattern, {2, 11});
        optim::AdamW opt(model.parameters(), 1e-2);
        double first = 0, last = 0;
        for (int s = 0 ; s < 60 ; s++) {
            Variable loss = model.loss(batch);
            (s == 0 ? first : last) = loss.value().item();
            opt.zero_grad(); loss.backward(); opt.step();
        }
        printf("LlamaModel: %zu parameters, loss %.3f -> %.4f\n", model.num_parameters(), first, last);
        check(last < 0.2 * first, "LlamaModel::loss decreases");

        // generation: KV-cache decoding equals full recomputation (greedy); it learned the pattern
        std::vector<int> g_cache = model.generate({1, 2, 3}, 8, 0.0);
        std::vector<int> g_full = model.generate({1, 2, 3}, 8, 0.0, 0, 1.0, false);
        printf("greedy continuation of 1 2 3:"); for (size_t i = 3 ; i < g_cache.size() ; i++) printf(" %d", g_cache[i]); printf("\n");
        check(g_cache == g_full, "generate: KV-cache generation equals full recomputation");
        check(g_cache.size() == 11 && g_cache[3] == 4 && g_cache[4] == 5, "generate continues the pattern");
        check(model.is_training(), "generate restores training mode");
        // sampling with a seeded generator is reproducible
        std::mt19937_64 ga(11), gb(11);
        check(model.generate({1}, 6, 0.8, 5, 0.9, true, &ga) == model.generate({1}, 6, 0.8, 5, 0.9, true, &gb), "generate with a seeded generator");

        // variants: untied output head, Mixtral-style MoE feed-forward, sliding window
        nn::LlamaConfig moe_cfg = cfg;
        moe_cfg.tie_embeddings = false; moe_cfg.num_experts = 4; moe_cfg.experts_top_k = 2; moe_cfg.sliding_window = 3; moe_cfg.hidden_dim = 24;
        nn::LlamaModel moe_model(moe_cfg);
        Variable ml = moe_model.loss(batch);
        ml.backward();
        check(moe_model.lm_head != nullptr && std::dynamic_pointer_cast<nn::MixtureOfExperts>(moe_model.layers[0]->ffn) != nullptr &&
              moe_model.lm_head->weight.has_grad(), "LlamaModel MoE / untied head");
        check(moe_model.generate({1, 2}, 4, 0.0) == moe_model.generate({1, 2}, 4, 0.0, 0, 1.0, false), "MoE + sliding window: cache = full");
    }

    printf("\n%d/%d checks passed\n", checks - failed, checks);
    return failed ? 1 : 0;
}
