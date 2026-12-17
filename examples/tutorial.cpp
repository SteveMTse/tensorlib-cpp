/*
    Every code snippet from TUTORIAL.md, compiled and run:  make tutorial
    The section numbers match the tutorial.
*/
#include "tensorlib.hpp"
#include "float32.hpp"   // section 7: training in float32
#include <cstdio>
#include <sstream>
#include <filesystem>
// a file in the system's temporary folder (/tmp on Linux and macOS, %TEMP% on Windows)
static std::string tmp_path(const char * name) { return (std::filesystem::temp_directory_path() / name).string(); }

void section(const char * s) { printf("\n=== %s ===\n", s); }
std::string str(const TensorXd & t) { return (std::ostringstream() << t).str(); }

// custom differentiable op (TUTORIAL.md section 5)
Variable cube(const Variable & a) {
    TensorXd x = a.value();
    TensorXd y = np::power(x, 3.0);
    return ag::make_op("cube", y, {a}, [x](const TensorXd & g) {
        return ag::grads(np::multiply(g, np::multiply(np::square(x), 3.0)));   // 3x^2 * g
    });
}

int main() {
#ifdef _WIN32
    setvbuf(stdout, nullptr, _IONBF, 0);   // MSVC has no line buffering and rejects _IOLBF with size 0
#else
    setvbuf(stdout, nullptr, _IOLBF, 0);   // line-buffered, so output and errors interleave
#endif
    // ---------------------------------------------------------------- 2
    section("2. Tensor");
    TensorXd a(2, 3);                         // 2x3 zeros
    a.at(0, 1) = 5.0;                         // element access
    TensorXd b({1.0, 2.0, 3.0, 4.0, 5.0, 6.0}, {2, 3});
    TensorXd c = a + b * 2.0;                 // element-wise, broadcasting
    TensorXd row({10.0, 20.0, 30.0}, {3});
    TensorXd d = b + row;                     // (2,3) + (3) -> (2,3)
    TensorXd m = b & b.transpose();           // matrix product (2,3)x(3,2)
    std::cout << c << d << m;
    printf("shape of m: %d x %d, sum of b: %g\n", m.shape()[0], m.shape()[1], b.sum().item());

    TensorXd rr(10); rr.linspace(0, 1);
    TensorXd b2 = b;                 // deep copy
    TensorXd b3 = std::move(b2);     // no copy
    a.reshape(3, 2);
    printf("rank %d, reshaped a: %d x %d, b3 sum %g, b.sum({1}, true) shape (%d,%d)\n", a.dim(), a.shape()[0], a.shape()[1],
        b3.sum().item(), b.sum({1}, true).shape()[0], b.sum({1}, true).shape()[1]);

    // batched matmul
    TensorXd X(8, 4, 5), W(5, 3);
    X.randn(0, 1); W.randn(0, 1);
    TensorXd Y = X & W;                       // (8,4,5) x (5,3) -> (8,4,3)
    TensorXd G = X.swapaxes(-1, -2) & X;      // (8,5,5) per-sample Gram matrices
    printf("Y: (%d,%d,%d)  G: (%d,%d,%d)\n", Y.shape()[0], Y.shape()[1], Y.shape()[2], G.shape()[0], G.shape()[1], G.shape()[2]);

    // dtypes
    TensorXi counts({1, 2, 3, 4}, {2, 2});             // int32
    TensorXf halves({0.5f, 1.5f, 2.5f, 3.5f}, {2, 2}); // float32
    auto promoted = counts + halves;                   // int32 + float32 -> float32, like numpy
    TensorXd as_double = counts.astype<double>();      // numpy's astype
    TensorXi halved = counts / 2;                      // integer division stays integer: [0 1 1 2]
    using cplx = std::complex<double>;
    TensorXcd z({cplx(1, 2), cplx(3, -4)}, {2});       // complex128
    TensorXd mag = np::absolute(z);                    // |z| = [2.236, 5]
    printf("dtypes: %s + %s -> %s, astype -> %s, %s; |z| = %g %g, counts/2 = %d %d %d %d\n",
        counts.dtype(), halves.dtype(), promoted.dtype(), as_double.dtype(), z.dtype(), mag.vec_data()[0], mag.vec_data()[1],
        halved.vec_data()[0], halved.vec_data()[1], halved.vec_data()[2], halved.vec_data()[3]);

    // indexing
    TensorXd v = np::reshape(np::arange(24), {2, 3, 4});
    TensorXd first = v[{0}];                                   // (3, 4): an integer drops the axis
    TensorXd block = v[{_, np::slice(0, 2), -1}];              // (2, 2): v[:, 0:2, -1]
    TensorXd strided = v[{np::ellipsis, np::slice(0, 4, 2)}];  // (2, 3, 2): v[..., ::2]
    TensorXd lifted = v[{np::newaxis, 1}];                     // (1, 3, 4): v[None, 1]
    TensorXd picked = v[{TensorXl({1, 0, 1}, {3})}];           // (3, 3, 4): v[[1, 0, 1]]
    TensorXd big = v[{np::mask(v > 20.0)}];                    // (3,): v[v > 20] = [21 22 23]
    v[{np::mask(v > 20.0)}] = 0.0;                             // v[v > 20] = 0
    v[{0, _, 0}] += 100.0;                                     // v[0, :, 0] += 100
    printf("indexing: first (%d,%d) block (%d,%d) strided (%d,%d,%d) lifted (%d,%d,%d) picked (%d,%d,%d) big %s",
        first.shape()[0], first.shape()[1], block.shape()[0], block.shape()[1],
        strided.shape()[0], strided.shape()[1], strided.shape()[2], lifted.shape()[0], lifted.shape()[1], lifted.shape()[2],
        picked.shape()[0], picked.shape()[1], picked.shape()[2], str(big).c_str());
    printf("after assignments: v[0, 1, 0] = %g, v[1, 2, 3] = %g\n", v[{0, 1, 0}].item(), v[{1, 2, 3}].item());

    {
        // views
        auto row = v[{1}];                                         // a view of v[1]: nothing is copied
        row[{0}] = -1.0;                                           // writes v[1, 0, :]
        v.at(1, 2, 0) = 50;                                        // a later change to v ...
        printf("views: row(2, 0) = %g", row(2, 0));               // ... is seen through the view: 50
        auto col = row[{_, 1}];                                    // a view of a view: v[1, :, 1]
        col *= 10.0;                                               // v[1, :, 1] *= 10
        TensorXd snapshot = v[{1}];                                // TensorXd copies (so does row.copy())
        snapshot.at(0, 0) = 123;                                   // v is unchanged
        printf(", v[1, 1, 1] = %g, v[1, 0, 0] = %g, row + 1 has shape (%d, %d)\n", v[{1, 1, 1}].item(), v[{1, 0, 0}].item(),
               (row + 1.0).shape()[0], (row + 1.0).shape()[1]);
    }

    // ---------------------------------------------------------------- 3
    section("3. numpy-style API");
    TensorXd t = np::reshape(np::arange(12), {3, 4});
    TensorXd col_mean = np::mean(t, 0);                       // (4)
    TensorXd centered = np::subtract(t, col_mean);            // broadcast
    TensorXd idx = np::argmax(t, 1);                          // (3)
    TensorXd soft = np::divide(np::exp(t), np::sum(np::exp(t), 1, true));
    printf("col mean %s", str(col_mean).c_str());
    printf("argmax rows: %g %g %g\n", idx.vec_data()[0], idx.vec_data()[1], idx.vec_data()[2]);
    np::random::seed(0);
    TensorXd r = np::random::normal(0.0, 1.0, {1000});
    printf("random normal: mean %.3f std %.3f; centered row 0 starts at %g; softmax row sums to %g\n",
        np::mean(r).item(), np::std(r).item(), centered.at(0, 0), np::sum(soft, 1).vec_data()[0]);

    TensorXd s3 = np::einsum("bij,bkj->bik", X, X);      // (8,4,4) batched X X^T
    TensorXd sorted = np::sort(np::array({3, 1, 2}));
    printf("einsum (%d,%d,%d), sorted %s", s3.shape()[0], s3.shape()[1], s3.shape()[2], str(sorted).c_str());

    // FFT
    const int n = 64;
    TensorXd time = np::arange(n) / (double)n;                         // one second, 64 samples
    TensorXd signal = np::sin(time * (2 * M_PI * 5.0)) + np::sin(time * (2 * M_PI * 12.0)) * 0.5;
    TensorXcd spectrum = np::fft::rfft(signal);                        // 33 bins
    TensorXd amplitude = np::absolute(spectrum) * (2.0 / n);
    TensorXd freqs = np::fft::rfftfreq(n, 1.0 / n);                    // 0, 1, ..., 32 Hz
    TensorXd back = np::fft::irfft(spectrum, n);                       // round trip
    printf("fft: amplitude at %g Hz = %.3f, at %g Hz = %.3f, round trip ok %d\n",
        freqs.vec_data()[5], amplitude.vec_data()[5], freqs.vec_data()[12], amplitude.vec_data()[12], (int)np::allclose(back, signal));

    // ---------------------------------------------------------------- 4
    section("4. Linear algebra");
    TensorXd A = np::array({4, 7, 2, 6}, {2, 2});
    TensorXd x = np::linalg::solve(A, np::array({1, 2}));     // [-0.8, 0.6]
    double det = np::linalg::det(A).item();                    // 10: det returns one value per matrix
    TensorXd Ainv = np::linalg::inv(A);
    printf("solve -> [%g, %g], det %g, inv(A)[0,0] %g\n", x.vec_data()[0], x.vec_data()[1], det, Ainv.at(0, 0));

    np::random::seed(1);
    TensorXd M = np::random::randn({5, 3});
    auto [U, S, Vt] = np::linalg::svd(M);                  // thin SVD: U (5,3), S (3), Vt (3,3)
    auto [Q, R] = np::linalg::qr(M);                       // Q (5,3), R (3,3)
    TensorXd SPD = (M.transpose() & M) + np::eye(3);       // symmetric positive definite
    auto [evals, evecs] = np::linalg::eigh(SPD);           // ascending eigenvalues, eigenvectors in columns
    TensorXd L = np::linalg::cholesky(SPD);                // SPD = L L^T
    printf("svd S = %s", str(S).c_str());
    printf("qr ok %d, eigh ok %d, cholesky ok %d\n",
        (int)np::allclose(Q & R, M), (int)np::allclose(SPD & evecs, evecs * evals), (int)np::allclose(L & L.transpose(), SPD));

    TensorXd rot = np::array({0, -1, 1, 0}, {2, 2});       // a 90-degree rotation
    auto [lam, vecs] = np::linalg::eig(rot);               // complex: +i and -i
    printf("eig of a rotation: %g%+gi, %g%+gi\n", lam.vec_data()[0].real(), lam.vec_data()[0].imag(),
        lam.vec_data()[1].real(), lam.vec_data()[1].imag());

    TensorXd xs = np::array({0, 1, 2, 3}), ys = np::array({1.1, 2.9, 5.2, 6.8});
    TensorXd design = np::stack({np::ones({4}), xs}, 1);  // fit y = c0 + c1 x
    auto fit = np::linalg::lstsq(design, ys);
    printf("least squares: intercept %.3f slope %.3f, rank %d\n", fit.x.vec_data()[0], fit.x.vec_data()[1], fit.rank);

    printf("norms: fro %.4f, 2-norm %.4f, cond %.4f, rank %g, ||pinv(M) M - I|| %.2e\n",
        np::linalg::norm(M), np::linalg::norm(M, 2), np::linalg::cond(M).item(), np::linalg::matrix_rank(M).item(),
        np::linalg::norm(np::subtract(np::linalg::pinv(M) & M, np::eye(3))));

    auto lu = np::linalg::lu_factor(SPD);                  // factor once ...
    TensorXd x1 = np::linalg::lu_solve(lu, np::array({1, 0, 0}));   // ... solve many times
    TensorXd E = np::linalg::expm(np::array({0, 1, -1, 0}, {2, 2}));   // [[cos 1, sin 1], [-sin 1, cos 1]]
    TensorXd root = np::linalg::sqrtm(SPD);
    printf("lu_solve ok %d, expm[0,1] = %.4f (sin 1 = %.4f), sqrtm ok %d\n", (int)np::allclose(SPD & x1, np::array({1, 0, 0})),
        E.at(0, 1), std::sin(1.0), (int)np::allclose(root & root, SPD));

    TensorXd As = np::random::randn({10, 3, 3}), bs = np::random::randn({10, 3, 1});
    TensorXd xsol = np::linalg::solve(As, bs);             // ten 3x3 systems at once: (10, 3, 1)
    TensorXd dets = np::linalg::det(As);                   // (10,)
    printf("batched: solve -> (%d,%d,%d), det -> (%d)\n", xsol.shape()[0], xsol.shape()[1], xsol.shape()[2], dets.shape()[0]);

    try {
        np::linalg::inv(np::array({1, 2, 2, 4}, {2, 2}));
    } catch (const np::linalg::LinAlgError & e) {
        printf("LinAlgError: %s\n", e.what());
    }

    // ---------------------------------------------------------------- 5
    section("5. Variable and autodiff");
    Variable w(np::array({1.0, -2.0, 3.0}), true);        // requires_grad = true
    Variable xin(np::array({0.5, 0.1, -0.3}));           // constant input
    Variable y = sum(tanh(w * xin) + square(w));          // any expression
    y.backward();                                         // dy/dw for every element
    printf("y = %g, dy/dw = %s", y.value().item(), str(w.grad()).c_str());

    Variable cu(np::array({1.0, 2.0}), true);
    sum(cube(cu)).backward();
    printf("custom op cube: d/dx = %g %g (expect 3 12)\n", cu.grad().vec_data()[0], cu.grad().vec_data()[1]);

    {
        NoGrad no_grad;                                   // inference: no graph recorded
        Variable zz = w * 2.0;
        printf("inside NoGrad: requires_grad = %d\n", (int)zz.requires_grad());
    }

    // ---------------------------------------------------------------- 6
    section("6. Scalar forward-mode AD (Double)");
    Double s = 0.7, q = 1.3;
    s.set_variable(true); q.set_variable(true);
    Double f = VariableMath::gelu(s) * pow(q, s) + VariableMath::Loss::mse({s, q}, {1.0, 1.0});
    printf("f = %g, df/ds = %g, df/dq = %g\n", f.val(), f.grad(s), f.grad(q));

    // ---------------------------------------------------------------- 7
    section("7. Layers and models");
    struct MLP : nn::Module {
        nn::Linear fc1{2, 16}, fc2{16, 2};
        MLP() { register_module("fc1", fc1); register_module("fc2", fc2); }
        Variable forward(const Variable & x) override { return fc2(relu(fc1(x))); }
    };
    ag::manual_seed(0);
    MLP net;
    // XOR
    TensorXd XX = np::array({0, 0, 0, 1, 1, 0, 1, 1}, {4, 2});
    std::vector<int> yy = {0, 1, 1, 0};
    optim::Adam opt(net.parameters(), 0.05);
    for (int epoch = 0 ; epoch < 200 ; epoch++) {
        opt.zero_grad();
        Variable loss = cross_entropy(net(Variable(XX)), yy);
        loss.backward();
        opt.step();
        if (epoch % 50 == 0) printf("epoch %3d loss %.4f\n", epoch, loss.value().item());
    }
    TensorXd pred = np::argmax(net(Variable(XX)).value(), 1);
    printf("XOR predictions: %g %g %g %g\n", pred.vec_data()[0], pred.vec_data()[1], pred.vec_data()[2], pred.vec_data()[3]);

    // Sequential
    nn::Sequential cnn;
    cnn.add<nn::Conv2d>(1, 8, 3, 1, 1).add<nn::BatchNorm2d>(8).add<nn::ReLU>().add<nn::MaxPool2d>(2)
       .add<nn::Flatten>().add<nn::Linear>(8 * 4 * 4, 10);
    Variable img(np::random::randn({2, 1, 8, 8}));
    printf("CNN output shape: (%d, %d), %zu parameters\n", cnn(img).shape()[0], cnn(img).shape()[1], cnn.num_parameters());

    // save / load
    net.save(tmp_path("mlp.ckpt"));
    MLP net2; net2.load(tmp_path("mlp.ckpt"));
    printf("reloaded model agrees: %d\n", (int)np::allclose(net2(Variable(XX)).value(), net(Variable(XX)).value()));

    // recurrent layers
    nn::LSTM lstm(8, 32, 2, true);                             // input 8, hidden 32, 2 layers, bidirectional
    Variable seq(np::random::randn({4, 10, 8}));               // (N, T, features)
    Variable out = lstm(seq);                                  // (4, 10, 64): both directions concatenated
    printf("LSTM: out (%d,%d,%d), h_n (%d,%d,%d)\n", out.shape()[0], out.shape()[1], out.shape()[2],
        lstm.h_n.shape()[0], lstm.h_n.shape()[1], lstm.h_n.shape()[2]);   // h_n: (layers * 2, N, hidden)

    // a transformer encoder
    nn::TransformerEncoderLayer enc(32, 4, 64, 0.0);           // d_model, heads, feed-forward size, dropout
    Variable tokens(np::random::randn({2, 6, 32}));
    TensorXd pad = np::zeros({2, 6}); pad.at(1, 5) = 1.0;      // 1 = padding (the last token of sample 1)
    Variable encoded = enc.forward(tokens, nullptr, &pad);
    printf("encoder output (%d,%d,%d)\n", encoded.shape()[0], encoded.shape()[1], encoded.shape()[2]);

    // containers, freezing and a summary
    nn::ModuleList heads;
    for (int i = 0 ; i < 3 ; i++) heads.emplace<nn::Linear>(32, 4);
    nn::utils::freeze(heads[0]);                              // requires_grad = false for head 0
    printf("ModuleList: %zu parameters, head 0 frozen: %d\n", heads.num_parameters(), (int)!heads[0].parameters()[0].requires_grad());
    printf("%s", nn::utils::summary(cnn).c_str());

    // initialization
    nn::Linear layer(64, 64);
    nn::init::orthogonal_(layer.weight);                      // W^T W = I
    nn::init::zeros_(*layer.bias);       // bias is optional, so a pointer
    nn::Conv2d conv(16, 32, 3);
    nn::init::kaiming_normal_(conv.weight, 0.0, "fan_out", "relu");   // He initialization for ReLU networks
    auto [fan_in, fan_out] = nn::init::calculate_fan_in_and_fan_out(conv.weight.value().shape());
    TensorXd WtW = layer.weight.value().transpose() & layer.weight.value();
    printf("orthogonal: W^T W = I: %d; conv fans: in %d out %d, gain(relu) = %.4f\n",
        (int)np::allclose(WtW, np::eye(64), 1e-6, 1e-9), fan_in, fan_out, nn::init::calculate_gain("relu"));
    for (auto & [name, p] : cnn.named_parameters())
        if (name.ends_with("weight") && p.value().dim() > 1) nn::init::xavier_uniform_(p);
    auto lazy_big = nn::utils::skip_init<nn::Linear>(1024, 1024);
    printf("skip_init: weight all zeros: %d\n", (int)(np::sum(np::abs(lazy_big->weight.value())).item() == 0));

    // hooks
    {
        nn::Linear fc(4, 2);
        auto h1 = fc.register_forward_pre_hook([](nn::Module &, const Variable & x) { return x * 0.5; });
        auto h2 = fc.register_forward_hook([](nn::Module & m, const Variable &, const Variable & out) {
            printf("%s: output (%d, %d)\n", m.name().c_str(), out.shape()[0], out.shape()[1]);
        });
        fc.register_full_backward_pre_hook([](nn::Module &, const TensorXd & grad_out) { return grad_out; });
        fc.register_full_backward_hook([](nn::Module &, const TensorXd & grad_in, const TensorXd &) {
            printf("grad_input norm %.3f\n", np::linalg::norm(grad_in));
        });
        Variable x(np::random::randn({3, 4}), true);
        ag::sum(fc(x)).backward();
        h1.remove(); h2.remove();
        auto shapes = nn::register_module_forward_hook([](nn::Module & m, const Variable &, const Variable & out) {
            printf("%-10s -> %d values per sample\n", m.name().c_str(), (int)(out.value().vec_data().size() / out.shape()[0]));
        });
        cnn(img);
        shapes.remove();
    }

    // variable-length sequences
    {
        namespace R = nn::utils::rnn;
        std::vector<Variable> sentences = { Variable(np::random::randn({5, 8})),
                                            Variable(np::random::randn({2, 8})),
                                            Variable(np::random::randn({4, 8})) };
        Variable padded = R::pad_sequence(sentences);
        std::vector<long> lengths = { 5, 2, 4 };
        R::PackedSequence packed = R::pack_padded_sequence(padded, lengths, true, false);
        nn::GRU gru(8, 16, 1, true);
        R::PackedSequence out_packed = gru(packed);
        auto [outp, out_lengths] = R::pad_packed_sequence(out_packed);
        printf("packed GRU: output (%d,%d,%d), h_n (%d,%d,%d), lengths %ld %ld %ld\n", outp.shape()[0], outp.shape()[1], outp.shape()[2],
            gru.h_n.shape()[0], gru.h_n.shape()[1], gru.h_n.shape()[2], out_lengths[0], out_lengths[1], out_lengths[2]);
    }

    // parametrizations
    {
        namespace PZ = nn::utils::parametrizations;
        nn::Linear rot(6, 6);
        PZ::orthogonal(rot);
        nn::Linear sn(32, 16);
        PZ::spectral_norm(sn);
        nn::Conv2d wn(3, 8, 3);
        PZ::weight_norm(wn);
        TensorXd R = rot.weight.value();
        printf("orthogonal weight: W^T W = I: %d; spectral_norm keys: %s\n",
            (int)np::allclose(R.transpose() & R, np::eye(6), 1e-6, 1e-9), sn.state_dict()[1].first.c_str());
        struct Symmetric : nn::Module {
            Variable forward(const Variable & X) override {
                const int n = X.shape()[0];
                Variable upper(np::triu(np::ones({n, n}))), strict(np::triu(np::ones({n, n}), 1));
                return X * upper + ag::swapaxes(X * strict, 0, 1);
            }
        };
        nn::Linear sym(5, 5);
        nn::utils::parametrize::register_parametrization(sym, "weight", std::make_shared<Symmetric>());
        TensorXd Sw = sym.weight.value();
        printf("symmetric weight: %d\n", (int)np::allclose(Sw, Sw.transpose()));
    }

    // gradient clipping and fusion
    {
        opt.zero_grad();
        cross_entropy(net(Variable(XX)), yy).backward();
        double total = nn::utils::clip_grad_norm_(net.parameters(), 1.0);
        nn::utils::clip_grad_norm_(net.parameters(), 1.0, INFINITY);
        nn::utils::clip_grad_value_(net.parameters(), 0.5);
        printf("gradient norm before clipping %.4f\n", total);
        nn::Conv2d c(3, 16, 3, 1, 1);
        nn::BatchNorm2d b(16);
        c.eval(); b.eval();
        b.running_mean = np::random::randn({16});
        Variable xi(np::random::randn({1, 3, 8, 8}));
        TensorXd two = b(c(xi)).value();
        nn::utils::fuse_conv_bn_eval(c, b);
        printf("fused conv equals conv + batch norm: %d\n", (int)np::allclose(c(xi).value(), two, 1e-9, 1e-12));
    }

    // calling a model with other parameters
    {
        Variable W(np::random::randn({16, 2}), true);
        Variable y = nn::utils::stateless::functional_call(net, {{"fc2.weight", W}}, Variable(XX));
        ag::sum(y).backward();
        printf("functional_call: gradient reached W: %d\n", (int)W.has_grad());
        nn::DataParallel dp(std::make_shared<nn::Linear>(4, 2));
        printf("DataParallel keys: %s\n", dp.state_dict()[0].first.c_str());
    }

    // training in float32
    {
        f32::nn::Sequential m32;                                   // float32 weights
        m32.add(std::make_shared<f32::nn::Linear>(2, 16));
        m32.add(std::make_shared<f32::nn::ReLU>());
        m32.add(std::make_shared<f32::nn::Linear>(16, 2));
        f32::optim::Adam opt(m32.parameters(), 0.01f);
        TensorXf X32 = XX.astype<float>();                         // float32 inputs
        float first = 0, last = 0;
        for (int step = 0 ; step < 200 ; step++) {
            opt.zero_grad();
            f32::Variable loss = f32::ag::cross_entropy(m32(f32::Variable(X32)), yy);
            loss.backward();                                       // float32 gradients
            opt.step();
            (step == 0 ? first : last) = loss.value().item();
        }
        printf("float32 training: loss %.3f -> %.3f, weights are float32: %d\n", first, last,
               (int)std::is_same_v<decltype(m32.parameters()[0].value().vec_data()[0]), float &>);

        nn::Sequential m64;                                        // the same model in float64
        m64.add(std::make_shared<nn::Linear>(2, 16));
        m64.add(std::make_shared<nn::ReLU>());
        m64.add(std::make_shared<nn::Linear>(16, 2));
        nn::utils::copy_parameters(m64, m32);                      // float32 -> float64, by name
        TensorXd p64 = m64(Variable(XX)).value();
        TensorXd p32 = m32(f32::Variable(X32)).value().astype<double>();
        printf("float64 copy gives the same outputs: %d\n", (int)np::allclose(p64, p32, 1e-4, 1e-4));
        m32.save(tmp_path("tutorial_f32.ckpt"));                        // checkpoints are stored as float64
        m64.load(tmp_path("tutorial_f32.ckpt"));                        // so either precision loads them
    }

    // ---------------------------------------------------------------- 8
    section("8. Language models");
    nn::LlamaConfig cfg;
    cfg.vocab_size = 16; cfg.dim = 32; cfg.n_layers = 2; cfg.n_heads = 4; cfg.n_kv_heads = 2; cfg.max_seq_len = 64;
    ag::manual_seed(0);
    nn::LlamaModel llm(cfg);                                  // RMSNorm, RoPE, grouped-query attention, SwiGLU
    optim::AdamW llm_opt(llm.parameters(), 1e-2);
    std::vector<double> pattern; for (int i = 0 ; i < 26 ; i++) pattern.push_back("1234560"[i % 7] - '0');
    TensorXd batch(std::vector<double>(pattern), {2, 13});   // two sequences of 13 tokens
    double first_loss = 0, last_loss = 0;
    for (int step = 0 ; step < 100 ; step++) {
        Variable loss = llm.loss(batch);                      // next-token cross entropy
        if (step == 0) first_loss = loss.value().item();
        last_loss = loss.value().item();
        llm_opt.zero_grad(); loss.backward(); llm_opt.step();
    }
    std::vector<int> generated = llm.generate({1, 2, 3}, 8, 0.0);   // greedy decoding with a KV cache
    printf("tiny LLaMA: loss %.3f -> %.4f, %zu parameters, continues 1 2 3 with:", first_loss, last_loss, llm.num_parameters());
    for (size_t i = 3 ; i < generated.size() ; i++) printf(" %d", generated[i]);
    printf("\n");

    nn::GroupedQueryAttention gqa(32, 8, 2);                  // 8 query heads share 2 key/value heads
    Variable hid(np::random::randn({2, 5, 32}));
    nn::LoRALinear adapter(32, 32, 4);                        // frozen Linear + trainable rank-4 update
    Variable before = adapter(hid);
    adapter.merge();                                          // fold the adapter into the weight for inference
    printf("GQA output (%d,%d,%d); LoRA trainable %zu of %zu, merge keeps output: %d\n",
        gqa(hid).shape()[0], gqa(hid).shape()[1], gqa(hid).shape()[2], (size_t)(4 * 32 * 2), adapter.num_parameters(),
        (int)np::allclose(adapter(hid).value(), before.value()));

    // ---------------------------------------------------------------- 10
    section("10. Optimizers, schedules and checkpoints");
    optim::AdamW adamw(net.parameters(), 1e-3, 0.9, 0.999, 1e-8, 0.01);
    optim::WarmupCosineLR sched(adamw, 10, 100);
    for (int i = 0 ; i < 20 ; i++) sched.step();
    printf("lr after 20 steps of warm-up + cosine: %.6f\n", adamw.lr);

    // checkpoint: model, optimizer state and the scheduler position
    net.save(tmp_path("run.model"));
    adamw.save(tmp_path("run.optim"));
    long resume_step = sched.last_epoch();
    // ... later, in a new process:
    MLP resumed;
    resumed.load(tmp_path("run.model"));
    optim::AdamW adamw2(resumed.parameters(), 1e-3, 0.9, 0.999, 1e-8, 0.01);
    optim::WarmupCosineLR sched2(adamw2, 10, 100);
    adamw2.load(tmp_path("run.optim"));          // moments, step count and learning rate
    sched2.set_last_epoch(resume_step);     // continue the schedule where it stopped
    printf("resumed at step %ld with lr %.6f\n", sched2.last_epoch(), adamw2.lr);

    // ---------------------------------------------------------------- 11
    section("11. Data");
    // a toy problem: label = 1 when x0 + x1 > 0
    np::random::seed(3);
    TensorXd features = np::random::randn({200, 2}) * 3.0 + 1.0;
    TensorXd labels = np::greater(np::sum(features, 1), 2.0);           // (200,) of 0 / 1
    auto split = data::train_test_split(features, labels, 0.25, 42, true);   // stratified 75 / 25
    data::StandardScaler scaler;
    TensorXd Xtr = scaler.fit_transform(split.X_train);
    TensorXd Xte = scaler.transform(split.X_test);                         // the training statistics
    printf("split: %d train, %d test; scaled train mean %.2e std %.3f\n", Xtr.shape()[0], Xte.shape()[0],
        np::mean(Xtr).item(), np::std(Xtr).item());

    data::TensorDataset train_set({Xtr, split.y_train});
    data::TensorDataset test_set({Xte, split.y_test});
    data::DataLoader loader(train_set, 32, true);                          // batch 32, reshuffled each epoch
    data::DataLoader test_loader(test_set, 64);
    int nb = 0; size_t seen = 0;
    for (auto & bt : loader) { nb++; seen += bt[0].shape()[0]; }
    data::Batch bt0 = loader.batch(0);
    printf("loader: %d batches covering %zu samples, batch 0: x (%d,%d) y (%d)\n", nb, seen,
        bt0[0].shape()[0], bt0[0].shape()[1], bt0[1].shape()[0]);

    // background workers
    {
        data::DataLoader fast(train_set, 32, true, false, 11);
        fast.num_workers(4)                                                  // 4 threads make batches ahead
            .transform([](data::Batch b) {                                   // random augmentation per batch
                std::normal_distribution<double> jitter(0.0, 0.01);
                for (auto & v : b[0].vec_data()) v += jitter(data::batch_generator());
                return b;
            });
        data::DataLoader same(train_set, 32, true, false, 11);               // no workers, same seed
        same.transform([](data::Batch b) {
            std::normal_distribution<double> jitter(0.0, 0.01);
            for (auto & v : b[0].vec_data()) v += jitter(data::batch_generator());
            return b;
        });
        bool equal = true; auto it = same.begin();
        for (auto & b : fast) { equal = equal && b[0].vec_data() == (*it)[0].vec_data(); ++it; }
        printf("4 workers give the same batches as none: %d\n", (int)equal);
    }

    auto parts = data::random_split(train_set, std::vector<double>{0.8, 0.2}, 7);           // Subsets of 120 and 30
    data::StratifiedKFold kfold(5, true, 0);
    auto folds = kfold.split(split.y_train);
    printf("random_split: %zu + %zu, 5-fold CV: fold 0 trains on %zu, tests on %zu\n",
        parts[0].size(), parts[1].size(), folds[0].train.size(), folds[0].test.size());

    data::WeightedRandomSampler balanced(data::class_balanced_weights(split.y_train), train_set.size());
    data::DataLoader balanced_loader(train_set, 32);
    balanced_loader.sampler(std::make_shared<data::WeightedRandomSampler>(balanced));
    TensorXd onehot = data::one_hot(std::vector<int>{0, 2, 1}, 3);       // (3, 3)
    data::MinMaxScaler unit;                                             // to [0, 1]
    TensorXd scaled01 = unit.fit_transform(features);
    printf("one_hot row 1: %s", str(onehot[{1}]).c_str());
    printf("min-max range [%g, %g]\n", np::min(scaled01).item(), np::max(scaled01).item());

    data::write_csv(tmp_path("points.csv"), np::concatenate({features, np::reshape(labels, {-1, 1})}, 1), {"x0", "x1", "label"});
    data::Table table = data::read_csv(tmp_path("points.csv"));
    TensorXd label_col = table.column("label");
    printf("csv: %zu columns, %d rows, label column sum %g\n", table.columns.size(), table.values.shape()[0], np::sum(label_col).item());

    // ---------------------------------------------------------------- 12
    section("12. Metrics");
    TensorXd y_true = np::array({0, 0, 1, 1, 2, 2, 2, 1});
    TensorXd y_pred = np::array({0, 1, 1, 1, 2, 0, 2, 1});
    printf("accuracy %.3f, macro F1 %.3f, weighted precision %.3f, MCC %.3f\n",
        metrics::accuracy(y_true, y_pred), metrics::f1(y_true, y_pred, "macro"),
        metrics::precision(y_true, y_pred, "weighted"), metrics::matthews_corrcoef(y_true, y_pred));
    TensorXd cm = metrics::confusion_matrix(y_true, y_pred);            // rows: true class, columns: predicted
    printf("confusion matrix:\n%s", str(cm).c_str());
    printf("%s", metrics::classification_report(y_true, y_pred, {"cat", "dog", "bird"}).c_str());

    TensorXd yb = np::array({0, 0, 1, 1}), scores = np::array({0.1, 0.4, 0.35, 0.8});
    auto roc = metrics::roc_curve(yb, scores);
    printf("binary: ROC AUC %.3f, average precision %.3f, log loss %.4f, %zu ROC points\n",
        metrics::roc_auc(yb, scores), metrics::average_precision(yb, scores), metrics::log_loss(yb, scores),
        roc.fpr.vec_data().size());
    TensorXd target = np::array({3, -0.5, 2, 7}), estimate = np::array({2.5, 0.0, 2, 8});
    printf("regression: MSE %.4f, MAE %.4f, R^2 %.4f\n", metrics::mean_squared_error(target, estimate),
        metrics::mean_absolute_error(target, estimate), metrics::r2(target, estimate));

    // ---------------------------------------------------------------- 13
    section("13. Training utilities");
    train::set_seed(42);                                     // ag::rng() and np::random
    train::AverageMeter meter;
    meter.update(0.5, 32); meter.update(0.3, 32); meter.update(0.2, 16);
    printf("running mean of batch losses: %.3f\n", meter.avg());

    train::EarlyStopping stopper(2);                         // stop after 2 epochs without improvement
    double val_losses[] = {1.0, 0.8, 0.85, 0.82, 0.9};
    for (int e = 0 ; e < 5 ; e++)
        if (stopper.step(val_losses[e], net)) { printf("stopped after epoch %d; best %.2f at epoch %d\n", e, stopper.best, stopper.best_epoch); break; }
    stopper.restore(net);                                    // weights from the best epoch

    train::ModelEMA ema(net, 0.99);                          // shadow copy of the weights
    // after every opt.step(): ema.update(net);  for evaluation: ema.copy_to(eval_model)
    ema.update(net);

    auto my_fn = [](const std::vector<Variable> & in) { return sum(tanh(matmul(in[0], in[1]))); };
    auto check = train::gradcheck(my_fn, {np::random::randn({3, 4}), np::random::randn({4, 2})});
    printf("gradcheck: ok %d, max abs error %.2e\n", (int)check.ok, check.max_abs_error);

    // ---------------------------------------------------------------- 14
    section("14. Worked example: two spirals");
    {
        train::set_seed(7);
        const int per_class = 150;
        std::vector<double> pts, cls;
        std::mt19937_64 gen(3); std::normal_distribution<double> noise(0, 0.05);
        for (int k = 0 ; k < 2 ; k++) for (int i = 0 ; i < per_class ; i++) {
            double radius = 0.3 + 2.7 * i / per_class, angle = 3.5 * M_PI * i / per_class + k * M_PI;
            pts.push_back(radius * std::cos(angle) + noise(gen));
            pts.push_back(radius * std::sin(angle) + noise(gen));
            cls.push_back(k);
        }
        TensorXd Xs(std::move(pts), {2 * per_class, 2}), ys2(std::move(cls), {2 * per_class});

        auto sp = data::train_test_split(Xs, ys2, 0.2, 5, true);
        data::StandardScaler sc;
        TensorXd tr_x = sc.fit_transform(sp.X_train), te_x = sc.transform(sp.X_test);
        data::TensorDataset tr({tr_x, sp.y_train}), te({te_x, sp.y_test});
        data::DataLoader tr_loader(tr, 32, true), te_loader(te, 64);

        nn::Sequential model;
        model.add<nn::Linear>(2, 64).add<nn::Tanh>().add<nn::Linear>(64, 64).add<nn::Tanh>().add<nn::Linear>(64, 2);
        optim::Adam adam(model.parameters(), 0.01);
        optim::CosineAnnealingLR cosine(adam, 300);
        train::EarlyStopping stop(40, 0.0, "max");              // watch validation accuracy

        train::FitOptions o;
        o.epochs = 300;
        o.scheduler = &cosine;
        o.early_stopping = &stop;
        o.metric = train::accuracy_metric();
        o.clip_grad_norm = 5.0;
        o.verbose = false;
        auto loss_fn = [](nn::Module & mdl, const data::Batch & bb) {
            return cross_entropy(mdl(Variable(bb[0])), data::to_labels(bb[1]));
        };
        train::History h = train::fit(model, adam, tr_loader, loss_fn, o, &te_loader);

        TensorXd logits = train::predict(model, te_x);
        printf("%d epochs, train loss %.3f -> %.3f, test accuracy %.3f, ROC AUC %.3f\n", h.epochs_run,
            h.train_loss.front(), h.train_loss.back(), metrics::accuracy(sp.y_test, logits), metrics::roc_auc(sp.y_test, logits));
    }

    // ---------------------------------------------------------------- 16
    section("16. Device tensors");
    {
        namespace cu = tensorlib::cuda;
        using cu::DeviceTensor;
        TensorXd host_x = np::random::randn({4, 8}), host_W = np::random::randn({8, 3}), host_b = np::random::randn({3});
        DeviceTensor dx = DeviceTensor::from(host_x), dW = DeviceTensor::from(host_W), db = DeviceTensor::from(host_b);
        DeviceTensor probs = softmax(relu(matmul(dx, dW) + db));   // on the GPU when there is one, else on the CPU
        TensorXd host_probs = probs.to_host();
        printf("on GPU: %d (%s), rows sum to 1: %d\n", (int)probs.on_gpu(), probs.device().c_str(),
               (int)np::allclose(np::sum(host_probs, 1), np::ones({4})));

        // autodiff on the device gives the same gradient as Variable on the host
        DeviceTensor W = DeviceTensor::from(host_W).requires_grad_();
        DeviceTensor y = DeviceTensor::from(TensorXd(np::random::randn({4, 3})));
        DeviceTensor loss = cu::mse_loss(cu::relu(cu::matmul(dx, W)), y);
        loss.backward();
        Variable hW(host_W, true);
        ag::mse_loss(ag::relu(ag::matmul(Variable(host_x), hW)), Variable(y.to_host())).backward();
        printf("device gradient = host gradient: %d\n", (int)np::allclose(W.grad().to_host(), hW.grad(), 1e-6, 1e-4));

        // a host model trained on the device, then copied back
        nn::Sequential host; host.add<nn::Linear>(8, 16).add<nn::ReLU>().add<nn::Linear>(16, 3);
        auto model = cu::nn::to_device(host);
        cu::optim::AdamW opt(model->parameters(), 1e-2);
        std::vector<int> labels = { 0, 1, 2, 1 };
        double first = 0, last = 0;
        for (int step = 0 ; step < 50 ; step++) {
            DeviceTensor l = cu::cross_entropy((*model)(dx), labels);
            opt.zero_grad(); l.backward(); opt.step();
            (step == 0 ? first : last) = l.item();
        }
        cu::nn::copy_to_host(*model, host);
        printf("device training: loss %.3f -> %.3f\n", first, last);
    }
    return 0;
}
