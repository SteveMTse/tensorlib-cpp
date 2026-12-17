/*
    examples/api/10_device_layers.cpp: the layer catalog on the GPU.

    tensorlib::cuda has differentiable shape operations (permute, narrow, cat, pad, ...),
    convolutions, transposed convolutions, pooling, batch / group / RMS normalization,
    embeddings, attention and RNN / LSTM / GRU, plus device versions of the matching
    nn:: layers (built directly or copied from a host model with to_device). Every result
    here is compared with the host (Variable / nn::) computation, so the program checks
    the same numbers on a GPU, on the CPU fallback and in a build without a GPU.

    Build (CPU):  g++ -std=c++20 -O2 -fopenmp -I<tensorlib> 10_device_layers.cpp
    Build (CUDA): see TUTORIAL.md section 16, or CMake (target api_10_device_layers).
*/
#include "tensorlib.hpp"
#include <cstdio>
#include <string>

namespace cu = tensorlib::cuda;
using cu::DeviceTensor;

static int passed = 0, total = 0;
static void check(bool ok, const std::string & what) {
    total++;
    if (ok) passed++;
    std::printf("  [%s] %s\n", ok ? "ok" : "FAIL", what.c_str());
}
static double max_rel(const TensorXd & a, const TensorXd & b) {
    if (a.shape() != b.shape()) return 1e30;
    double m = 0;
    for (size_t i = 0 ; i < a.vec_data().size() ; i++)
        m = std::max(m, std::abs(a.vec_data()[i] - b.vec_data()[i]) / (1.0 + std::abs(b.vec_data()[i])));
    return m;
}
static const double tol = 1e-9;   // the examples run in float64
static DeviceTensor dev(const TensorXd & t) { return DeviceTensor::from(t); }

// ---------------------------------------------------------------------------
static void shape_operations() {
    std::printf("1. shape operations (differentiable copies)\n");
    TensorXd a = np::random::randn({2, 3, 4});
    DeviceTensor x = dev(a).requires_grad_();

    DeviceTensor p = cu::permute(x, {2, 0, 1});                    // (4, 2, 3)
    check(max_rel(p.to_host(), np::transpose(a, {2, 0, 1})) == 0, "permute({2, 0, 1}) matches np::transpose");
    check(cu::swapaxes(x, 0, 2).shape() == std::vector<int>({4, 3, 2}), "swapaxes(x, 0, 2) has shape (4, 3, 2)");
    check(cu::unsqueeze(x, 1).shape() == std::vector<int>({2, 1, 3, 4}), "unsqueeze(x, 1) inserts an axis");
    check(cu::squeeze(cu::unsqueeze(x, -1), -1).shape() == a.shape(), "squeeze undoes unsqueeze");

    DeviceTensor n = cu::narrow(x, 2, 1, 2);                       // x[:, :, 1:3]
    check(max_rel(n.to_host(), ag::slice(Variable(a), 2, 1, 3).value()) == 0, "narrow(x, 2, 1, 2) = x[:, :, 1:3]");
    check(max_rel(cu::slice(x, 2, -3, -1).to_host(), n.to_host()) == 0, "slice(x, 2, -3, -1) counts from the end");

    auto parts = cu::chunk(x, 2, -1);                              // two (2, 3, 2) halves
    check(parts.size() == 2 && parts[0].shape() == std::vector<int>({2, 3, 2}), "chunk(x, 2, -1) gives two halves");
    check(max_rel(cu::cat(parts, -1).to_host(), a) == 0, "cat(chunk(x)) gives x back");
    DeviceTensor st = cu::stack({ x, x * 2.0 }, 0);
    check(st.shape() == std::vector<int>({2, 2, 3, 4}), "stack({x, 2x}, 0) adds a leading axis");

    DeviceTensor padded = cu::pad(x, {1, 2}, -1.0);                // last axis: 1 before, 2 after
    check(padded.shape() == std::vector<int>({2, 3, 7}) && padded.to_host().vec_data()[0] == -1.0, "pad(x, {1, 2}, -1) fills with -1");

    // gradients: every use of an element sends 1 * its weight back
    cu::sum(p) .backward();
    DeviceTensor g1 = x.grad();
    x.zero_grad();
    cu::sum(cu::cat({ n, n }, 0) * 3.0).backward();               // the two middle columns, used twice, weight 3
    TensorXd g = x.grad().to_host();
    check(g1.to_host().vec_data()[5] == 1.0 && g.vec_data()[1] == 6.0 && g.vec_data()[0] == 0.0, "gradients flow through permute, narrow and cat");
}

// ---------------------------------------------------------------------------
static void convolution_and_pooling() {
    std::printf("2. convolution, transposed convolution, unfold / fold and pooling\n");
    TensorXd xv = np::random::randn({2, 4, 7, 6}), wv = np::random::randn({6, 2, 3, 3}), bv = np::random::randn({6});
    Variable hx(xv, true), hw(wv, true), hb(bv, true);
    // groups 2, stride (1, 2), padding 1, dilation (2, 1)
    Variable hy = ag::conv_nd(hx, hw, &hb, {1, 2}, {1, 1}, {2, 1}, 2);
    DeviceTensor x = dev(xv).requires_grad_(), w = dev(wv).requires_grad_(), b = dev(bv).requires_grad_();
    DeviceTensor y = cu::conv2d(x, w, b, {1, 2}, {1}, {2, 1}, 2);
    check(max_rel(y.to_host(), hy.value()) < tol, "conv2d (groups, stride, padding, dilation) = ag::conv_nd");
    TensorXd R = np::random::randn(hy.shape());
    ag::sum(hy * Variable(R)).backward();
    cu::sum(y * dev(R)).backward();
    check(max_rel(x.grad().to_host(), hx.grad()) < tol && max_rel(w.grad().to_host(), hw.grad()) < tol && max_rel(b.grad().to_host(), hb.grad()) < tol,
          "conv2d gradients for input, weight and bias match");

    TensorXd x1 = np::random::randn({2, 3, 9}), w1 = np::random::randn({4, 3, 3});
    check(max_rel(cu::conv1d(dev(x1), dev(w1), DeviceTensor(), 2, 1).to_host(), ag::conv_nd(Variable(x1), Variable(w1), nullptr, {2}, {1}, {1}, 1).value()) < tol,
          "conv1d, stride 2, padding 1");
    TensorXd x3 = np::random::randn({1, 2, 4, 3, 5}), w3 = np::random::randn({3, 2, 2, 2, 2});
    check(max_rel(cu::conv3d(dev(x3), dev(w3)).to_host(), ag::conv_nd(Variable(x3), Variable(w3), nullptr, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}, 1).value()) < tol,
          "conv3d");
    check(max_rel(cu::conv(dev(x1), dev(w1)).to_host(), ag::conv_nd(Variable(x1), Variable(w1), nullptr, {1}, {0}, {1}, 1).value()) < tol,
          "conv: the general form (rank picked from the input)");

    TensorXd xt = np::random::randn({2, 4, 3, 3}), wt = np::random::randn({4, 3, 3, 2});
    Variable ht = ag::conv_transpose_nd(Variable(xt), Variable(wt), nullptr, {2, 1}, {1, 0}, {1, 0}, 2, {1, 2});
    check(max_rel(cu::conv_transpose(dev(xt), dev(wt), DeviceTensor(), {2, 1}, {1, 0}, {1, 0}, 2, {1, 2}).to_host(), ht.value()) < tol,
          "conv_transpose (stride, padding, output_padding, groups, dilation) = ag::conv_transpose_nd");

    TensorXd xu = np::random::randn({1, 2, 5, 4});
    DeviceTensor cols = cu::unfold(dev(xu), {2, 3}, {1}, {1, 0}, {2, 1});
    Variable hcols = ag::unfold(Variable(xu), {2, 3}, {1, 1}, {1, 0}, {2, 1});
    check(max_rel(cols.to_host(), hcols.value()) == 0, "unfold = ag::unfold (N, C * kh * kw, L)");
    check(max_rel(cu::fold(cols, {5, 4}, {2, 3}, {1}, {1, 0}, {2, 1}).to_host(), ag::fold(hcols, {5, 4}, {2, 3}, {1, 1}, {1, 0}, {2, 1}).value()) == 0,
          "fold = ag::fold (overlaps summed)");

    TensorXd xp = np::random::randn({2, 3, 7, 6});
    check(max_rel(cu::max_pool(dev(xp), {3}, {2}, {1}).to_host(), ag::max_pool_nd_with_indices(Variable(xp), {3, 3}, {2, 2}, {1, 1}, {1, 1}, false).out.value()) == 0,
          "max_pool 3x3, stride 2, padding 1");
    check(max_rel(cu::avg_pool(dev(xp), {3}, {2}, {1}, false).to_host(), ag::avg_pool_nd(Variable(xp), {3, 3}, {2, 2}, {1, 1}, false, false, 0).value()) < tol,
          "avg_pool with count_include_pad = false");
    check(max_rel(cu::global_avg_pool(dev(xp)).to_host(), ag::mean(Variable(xp), {2, 3}).value()) < tol, "global_avg_pool = mean over H, W");
}

// ---------------------------------------------------------------------------
static void normalization_embedding_attention() {
    std::printf("3. normalization, embedding and attention\n");
    TensorXd xv = np::random::randn({4, 3, 2, 2});
    nn::BatchNorm2d hbn(3);
    Variable hy = hbn(Variable(xv));                                // training: batch statistics, running stats updated
    DeviceTensor rm = DeviceTensor::zeros({3}), rv = DeviceTensor::ones({3});
    DeviceTensor y = cu::batch_norm(dev(xv), rm, rv, DeviceTensor::ones({3}), DeviceTensor::zeros({3}), true, 0.1, 1e-5);
    check(max_rel(y.to_host(), hy.value()) < tol, "batch_norm (training) = nn::BatchNorm2d");
    check(max_rel(rm.to_host(), hbn.running_mean) < tol && max_rel(rv.to_host(), hbn.running_var) < tol, "running mean and (unbiased) variance updated in place");
    hbn.eval();
    check(max_rel(cu::batch_norm(dev(xv), rm, rv, DeviceTensor(), DeviceTensor(), false).to_host(), hbn(Variable(xv)).value()) < tol, "batch_norm (eval) uses the running statistics");

    nn::GroupNorm hg(2, 4);
    TensorXd xg = np::random::randn({2, 4, 3});
    check(max_rel(cu::group_norm(dev(xg), 2).to_host(), hg(Variable(xg)).value()) < tol, "group_norm, 2 groups");
    nn::RMSNorm hr(5);
    TensorXd xr = np::random::randn({3, 5});
    check(max_rel(cu::rms_norm(dev(xr)).to_host(), hr(Variable(xr)).value()) < tol, "rms_norm over the last axis");

    TensorXd table = np::random::randn({10, 4});
    DeviceTensor e = cu::embedding(dev(table), {3, 0, 7, 3, 1, 9}, {2, 3});
    check(e.shape() == std::vector<int>({2, 3, 4}) && e.to_host().vec_data()[0] == table.vec_data()[12], "embedding picks rows: ids (2, 3) -> (2, 3, 4)");

    TensorXd q = np::random::randn({2, 2, 5, 4}), k = np::random::randn({2, 2, 5, 4}), v = np::random::randn({2, 2, 5, 4});
    TensorXd cm = nn::causal_mask(5);
    DeviceTensor m = cu::causal_mask(5, dev(q));
    check(max_rel(m.to_host(), cm) == 0, "causal_mask(5) = nn::causal_mask(5)");
    Variable ha = nn::scaled_dot_product_attention(Variable(q), Variable(k), Variable(v), &cm);
    check(max_rel(cu::scaled_dot_product_attention(dev(q), dev(k), dev(v), m).to_host(), ha.value()) < tol, "scaled_dot_product_attention with a mask");
    check(max_rel(cu::scaled_dot_product_attention(dev(q), dev(k), dev(v), DeviceTensor(), 0.0, false, true).to_host(), ha.value()) < tol,
          "is_causal = true is the same as the causal mask");
}

// ---------------------------------------------------------------------------
// a host layer and its device copy: output, input gradient and parameter gradients
static void same_layer(const char * name, nn::Module & host, cu::nn::Module & devm, const std::vector<int> & xs) {
    TensorXd xv = np::random::randn(xs);
    Variable hx(xv, true);
    Variable hy = host(hx);
    TensorXd R = np::random::randn(hy.shape());
    host.zero_grad();
    ag::sum(hy * Variable(R)).backward();
    DeviceTensor x = dev(xv).requires_grad_();
    DeviceTensor y = devm(x);
    cu::sum(y * dev(R)).backward();
    bool ok = max_rel(y.to_host(), hy.value()) < tol && max_rel(x.grad().to_host(), hx.grad()) < tol;
    auto hp = host.parameters(); auto dp = devm.parameters();
    ok = ok && hp.size() == dp.size();
    for (size_t i = 0 ; ok && i < hp.size() ; i++) ok = max_rel(dp[i].grad().to_host(), hp[i].grad()) < tol;
    check(ok, std::string(name) + ": output and all gradients match the host layer");
}

static void device_layers() {
    std::printf("4. device layers, built from a host layer\n");
    { nn::Conv1d h(3, 4, 3, 1, 1); cu::nn::Conv1d d(h); same_layer("Conv1d", h, d, {2, 3, 8}); }
    { nn::Conv2d h(2, 4, 3, 1, 1, 1, 2); cu::nn::Conv2d d(h); same_layer("Conv2d (groups 2)", h, d, {2, 2, 5, 5}); }
    { nn::Conv3d h(2, 2, 2); cu::nn::Conv3d d(h); same_layer("Conv3d", h, d, {1, 2, 3, 3, 3}); }
    { nn::ConvTranspose1d h(3, 2, 3, 2); cu::nn::ConvTranspose1d d(h); same_layer("ConvTranspose1d", h, d, {2, 3, 4}); }
    { nn::ConvTranspose2d h(2, 3, 2, 2); cu::nn::ConvTranspose2d d(h); same_layer("ConvTranspose2d", h, d, {1, 2, 3, 3}); }
    { nn::ConvTranspose3d h(2, 2, 2, 2); cu::nn::ConvTranspose3d d(h); same_layer("ConvTranspose3d", h, d, {1, 2, 2, 2, 2}); }
    { nn::MaxPool1d h(2); cu::nn::MaxPool1d d(h); same_layer("MaxPool1d", h, d, {2, 3, 8}); }
    { nn::MaxPool2d h(3, 2, 1); cu::nn::MaxPool2d d(h); same_layer("MaxPool2d", h, d, {2, 3, 7, 6}); }
    { nn::MaxPool3d h(2); cu::nn::MaxPool3d d(h); same_layer("MaxPool3d", h, d, {1, 2, 4, 4, 4}); }
    { nn::AvgPool1d h(2); cu::nn::AvgPool1d d(h); same_layer("AvgPool1d", h, d, {2, 3, 8}); }
    { nn::AvgPool2d h(3, 2, 1); cu::nn::AvgPool2d d(h); same_layer("AvgPool2d", h, d, {2, 3, 7, 6}); }
    { nn::AvgPool3d h(2); cu::nn::AvgPool3d d(h); same_layer("AvgPool3d", h, d, {1, 2, 4, 4, 2}); }
    { nn::GlobalAvgPool2d h; cu::nn::GlobalAvgPool2d d; same_layer("GlobalAvgPool2d", h, d, {2, 3, 4, 5}); }
    { nn::BatchNorm1d h(3); cu::nn::BatchNorm1d d(h); same_layer("BatchNorm1d", h, d, {5, 3});
      auto hb = h.buffers(); auto db = d.buffers();
      check(max_rel(db[0].to_host(), *hb[0]) < tol && max_rel(db[1].to_host(), *hb[1]) < tol, "BatchNorm buffers() hold the same running statistics"); }
    { nn::BatchNorm2d h(3); cu::nn::BatchNorm2d d(h); same_layer("BatchNorm2d", h, d, {4, 3, 2, 2}); }
    { nn::BatchNorm3d h(2); cu::nn::BatchNorm3d d(h); same_layer("BatchNorm3d", h, d, {2, 2, 2, 2, 2}); }
    { nn::GroupNorm h(2, 4); cu::nn::GroupNorm d(h); same_layer("GroupNorm", h, d, {2, 4, 3, 3}); }
    { nn::RMSNorm h(6); cu::nn::RMSNorm d(h); same_layer("RMSNorm", h, d, {3, 6}); }
    { nn::MultiheadAttention h(8, 2); cu::nn::MultiheadAttention d(h); same_layer("MultiheadAttention", h, d, {2, 5, 8}); }
    { nn::FeedForward h(8, 16); cu::nn::FeedForward d(h); same_layer("FeedForward", h, d, {2, 3, 8}); }
    { nn::TransformerBlock h(8, 2); cu::nn::TransformerBlock d(h); same_layer("TransformerBlock (causal)", h, d, {2, 4, 8}); }
    { nn::RNN h(3, 5, 2, true, true); cu::nn::RNN d(h); same_layer("RNN (tanh, 2 layers, bidirectional)", h, d, {2, 4, 3}); }
    { nn::LSTM h(3, 4); cu::nn::LSTM d(h); same_layer("LSTM", h, d, {2, 5, 3}); }
    { nn::GRU h(3, 4, 1, true); cu::nn::GRU d(h); same_layer("GRU (bidirectional)", h, d, {3, 4, 3}); }

    // RNNBase: initial states and the final states h_n / c_n
    nn::LSTM hl(3, 4, 2);
    auto dl_owner = std::make_shared<cu::nn::LSTM>(hl);
    cu::nn::RNNBase & dl = *dl_owner;                                // used through the base class
    nn::RNNBase::Config cfg = hl.config();
    check(cfg.mode == "LSTM" && cfg.num_layers == 2 && dl.dirs() == 1 && dl.cells.size() == 2, "RNNBase::config() and the device cells agree");
    TensorXd xs = np::random::randn({2, 4, 3}), h0 = np::random::randn({2, 2, 4}), c0 = np::random::randn({2, 2, 4});
    Variable ho = hl.forward(Variable(xs), Variable(h0), Variable(c0));
    DeviceTensor dout = dl.forward(dev(xs), dev(h0), dev(c0));
    check(max_rel(dout.to_host(), ho.value()) < tol && max_rel(dl.h_n.to_host(), hl.h_n.value()) < tol && max_rel(dl.c_n.to_host(), hl.c_n.value()) < tol,
          "LSTM with h0 / c0: output, h_n and c_n match");
    const cu::nn::RNNBase::Cell & cell = dl.cells[0];
    check(cell.w_ih.shape() == std::vector<int>({3, 16}) && cell.w_hh.shape() == std::vector<int>({4, 16}), "a Cell holds (in, 4H) and (H, 4H) LSTM weights");

    // the layer's own constructor arguments (initialized like the host layer)
    cu::nn::Conv2d c(3, 8, 3, 1, 1);
    cu::nn::ConvTransposeNd<2> ct(8, 3, 2, 2);
    cu::nn::MaxPoolNd<2> mp(2);
    cu::nn::AvgPoolNd<1> ap(2);
    cu::nn::Embedding emb(20, 6);
    cu::nn::BatchNorm bn(8); cu::nn::GroupNorm gn(2, 8); cu::nn::RMSNorm rn(6);
    cu::nn::MultiheadAttention mha(6, 3, true); cu::nn::FeedForward ff(6, 12); cu::nn::TransformerBlock tb(6, 2);
    cu::nn::RNN r(6, 4); cu::nn::GRU gr(6, 4); cu::nn::LSTM ls(6, 4, 1, true);
    DeviceTensor img = DeviceTensor::randn({2, 3, 8, 8});
    check(ct(mp(c(img))).shape() == std::vector<int>({2, 3, 8, 8}), "Conv2d -> MaxPool2d -> ConvTranspose2d restores 8x8");
    check(gn(bn(c(img))).shape() == std::vector<int>({2, 8, 8, 8}), "BatchNorm and GroupNorm keep the shape");
    check(ap(DeviceTensor::randn({2, 3, 8})).shape() == std::vector<int>({2, 3, 4}), "AvgPool1d halves the length");
    DeviceTensor tok = emb({1, 2, 3, 4, 5, 6}, {2, 3});
    DeviceTensor tok2 = emb(DeviceTensor::from(std::vector<double>{1, 2, 3, 4, 5, 6}, {2, 3}));
    check(max_rel(tok.to_host(), tok2.to_host()) == 0, "Embedding: ids as a list or as a tensor");
    DeviceTensor s = tb(ff(mha(rn(tok))));
    check(s.shape() == std::vector<int>({2, 3, 6}), "RMSNorm -> MultiheadAttention -> FeedForward -> TransformerBlock");
    check(r(s).shape() == std::vector<int>({2, 3, 4}) && gr(s).shape() == std::vector<int>({2, 3, 4}) && ls(s).shape() == std::vector<int>({2, 3, 8}),
          "RNN, GRU and bidirectional LSTM outputs");
    DeviceTensor mq = DeviceTensor::randn({2, 3, 6}), mkv = DeviceTensor::randn({2, 5, 6});
    check(mha.forward(mq, mkv, mkv).shape() == std::vector<int>({2, 3, 6}), "MultiheadAttention cross-attention (query 3, keys 5)");
}

// ---------------------------------------------------------------------------
static void train_a_cnn() {
    std::printf("5. a CNN trained on the device, then copied back to the host model\n");
    // 8x8 images: class 0 has a bright upper half, class 1 a bright lower half
    const int N = 32;
    std::vector<double> img((size_t)N * 64);
    std::vector<int> labels(N);
    for (int i = 0 ; i < N ; i++) {
        labels[i] = i % 2;
        for (int r = 0 ; r < 8 ; r++) for (int c = 0 ; c < 8 ; c++)
            img[(size_t)i * 64 + r * 8 + c] = ((r < 4) == (labels[i] == 0) ? 1.0 : 0.0) + 0.3 * std::sin(i * 7.0 + r * 3.0 + c);
    }
    TensorXd X(img, {N, 1, 8, 8});
    nn::Sequential host;
    host.add<nn::Conv2d>(1, 4, 3, 1, 1).add<nn::BatchNorm2d>(4).add<nn::ReLU>().add<nn::MaxPool2d>(2)
        .add<nn::Conv2d>(4, 4, 3, 1, 1).add<nn::ReLU>().add<nn::GlobalAvgPool2d>().add<nn::Linear>(4, 2);
    auto net = cu::nn::to_device(host);
    cu::optim::Adam opt(net->parameters(), 0.05);
    DeviceTensor dx = dev(X);
    double first = 0, last = 0;
    for (int step = 0 ; step < 40 ; step++) {
        opt.zero_grad();
        DeviceTensor loss = cu::cross_entropy((*net)(dx), labels);
        loss.backward();
        opt.step();
        if (step == 0) first = loss.item();
        last = loss.item();
    }
    std::printf("  loss %.4f -> %.4f\n", first, last);
    check(last < 0.25 * first, "the loss drops by 4x in 40 Adam steps");
    cu::nn::copy_to_host(*net, host);                              // parameters and BatchNorm running statistics
    host.eval(); net->eval();
    check(max_rel((*net)(dx).to_host(), host(Variable(X)).value()) < tol, "copy_to_host: the host model gives the device model's output (eval mode)");
}

int main() {
    np::random::seed(10); ag::manual_seed(10); cu::manual_seed(10);
    std::printf("device: %s\n", cu::default_gpu() ? cu::device_name().c_str() : "CPU (no GPU, or TENSORLIB_BACKEND=cpu)");
    shape_operations();
    convolution_and_pooling();
    normalization_embedding_attention();
    device_layers();
    train_a_cnn();
    std::printf("%d/%d checks passed\n", passed, total);
    return passed == total ? 0 : 1;
}
