/*
    API example: the torch.nn layer catalog of nn_layers.hpp.

    Every container, convolution, pooling, padding, normalization, recurrent, transformer,
    dropout, embedding, distance, vision and loss module, plus nn::utils helpers, called on
    small tensors. Shapes are printed and checked against the usual shape arithmetic, and
    known values (hand-set kernels, closed-form losses) are checked too.

    Build (from the repository root):
        g++ -std=c++20 -O1 -fopenmp -I . examples/api/05_layers.cpp -o layers
*/
#include "tensorlib.hpp"
#include <cstdio>
#include <cmath>
#include <string>
#include <type_traits>
#include <set>
#include <algorithm>

static int checks = 0, failed = 0;
static void check(bool ok, const char * what) { checks++; if (!ok) { failed++; printf("FAILED: %s\n", what); } }
static bool near(double a, double b, double tol = 1e-9) { return std::fabs(a - b) <= tol; }
static void section(const char * s) { printf("\n=== %s ===\n", s); }

static std::string shp(const std::vector<int> & s) {
    std::string r = "(";
    for (size_t i = 0 ; i < s.size() ; i++) r += std::to_string(s[i]) + (i + 1 < s.size() ? ", " : "");
    return r + ")";
}
// print a shape and check it against the expected one
static void show(const char * what, const Variable & v, const std::vector<int> & expect) {
    printf("  %-44s %s\n", what, shp(v.shape()).c_str());
    check(v.shape() == expect, what);
}
static double at(const Variable & v, size_t i) { return v.value().vec_data()[i]; }
// element-wise comparison of the flat data (shapes may differ by size-1 axes)
static bool same_data(const TensorXd & a, const TensorXd & b, double tol = 1e-9) {
    if (a.vec_data().size() != b.vec_data().size()) return false;
    for (size_t i = 0 ; i < a.vec_data().size() ; i++)
        if (std::fabs(a.vec_data()[i] - b.vec_data()[i]) > tol) return false;
    return true;
}
// whole-tensor reductions as plain numbers
static double total(const TensorXd & t) { double s = 0; for (double v : t.vec_data()) s += v; return s; }
static double avg(const TensorXd & t) { return total(t) / (double)t.vec_data().size(); }
static double mn(const TensorXd & t) { return *std::min_element(t.vec_data().begin(), t.vec_data().end()); }
static double mx(const TensorXd & t) { return *std::max_element(t.vec_data().begin(), t.vec_data().end()); }
static double variance(const TensorXd & t) {
    double m = avg(t), s = 0;
    for (double v : t.vec_data()) s += (v - m) * (v - m);
    return s / (double)t.vec_data().size();
}
// 0, 1, 2, ... in the given shape
static TensorXd ar(const std::vector<int> & s) {
    int n = 1; for (int d : s) n *= d;
    TensorXd t = np::arange((double)n); t.reshape(s); return t;
}
static TensorXd randn(const std::vector<int> & s) { return np::random::randn(s); }
// output length of a convolution / pooling window along one axis
static int conv_out(int L, int k, int s = 1, int p = 0, int d = 1) { return (L + 2 * p - d * (k - 1) - 1) / s + 1; }
static int convT_out(int L, int k, int s = 1, int p = 0, int op = 0, int d = 1) {
    return (L - 1) * s - 2 * p + d * (k - 1) + op + 1;
}

// the *Nd templates are the real classes; Conv2d, MaxPool1d, ... are aliases of them
template <int D> void describe(nn::ConvNd<D> & c) {
    printf("  %s: in %d out %d kernel %s stride %s padding %s dilation %s groups %d mode %s\n", c.name().c_str(),
        c.in_channels, c.out_channels, shp(c.kernel_size).c_str(), shp(c.stride).c_str(), shp(c.padding).c_str(),
        shp(c.dilation).c_str(), c.groups, c.padding_mode.c_str());
}
template <int D> void describe(nn::ConvTransposeNd<D> & c) {
    printf("  %s: in %d out %d kernel %s stride %s padding %s output_padding %s\n", c.name().c_str(), c.in_channels,
        c.out_channels, shp(c.kernel_size).c_str(), shp(c.stride).c_str(), shp(c.padding).c_str(),
        shp(c.output_padding).c_str());
}
// a Lazy* layer builds its inner module at the first call; in_channels comes from the input
template <int D> int inferred_in(nn::LazyConvNd<D> & l) { return l.module->in_channels; }
template <int D> int inferred_in(nn::LazyConvTransposeNd<D> & l) { return l.module->in_channels; }
// every recurrent layer derives from RNNBase, which holds h_n (and c_n for LSTM)
static void show_state(const char * what, nn::RNNBase & r) {
    printf("  %-44s h_n %s\n", what, shp(r.h_n.shape()).c_str());
}
// every loss derives from LossBase, which holds the reduction
static void show_loss(const char * what, nn::LossBase & l, const Variable & v) {
    printf("  %-34s reduction %-9s = %.6f\n", what, l.reduction.c_str(), at(v, 0));
}

// aliases and the templates behind them
static_assert(std::is_same_v<nn::Conv2d, nn::ConvNd<2>>);
static_assert(std::is_same_v<nn::ConvTranspose3d, nn::ConvTransposeNd<3>>);
static_assert(std::is_same_v<nn::LazyConv2d, nn::LazyConvNd<2>>);
static_assert(std::is_same_v<nn::LazyConvTranspose1d, nn::LazyConvTransposeNd<1>>);
static_assert(std::is_same_v<nn::MaxPool2d, nn::MaxPoolNd<2>>);
static_assert(std::is_same_v<nn::MaxUnpool2d, nn::MaxUnpoolNd<2>>);
static_assert(std::is_same_v<nn::AvgPool3d, nn::AvgPoolNd<3>>);
static_assert(std::is_same_v<nn::LPPool1d, nn::LPPoolNd<1>>);
static_assert(std::is_same_v<nn::AdaptiveAvgPool2d, nn::AdaptiveAvgPoolNd<2>>);
static_assert(std::is_same_v<nn::AdaptiveMaxPool1d, nn::AdaptiveMaxPoolNd<1>>);
static_assert(std::is_same_v<nn::FractionalMaxPool2d, nn::FractionalMaxPoolNd<2>>);
static_assert(std::is_same_v<nn::ReflectionPad2d, nn::ReflectionPadNd<2>>);
static_assert(std::is_same_v<nn::ReplicationPad1d, nn::ReplicationPadNd<1>>);
static_assert(std::is_same_v<nn::ZeroPad3d, nn::ZeroPadNd<3>>);
static_assert(std::is_same_v<nn::ConstantPad2d, nn::ConstantPadNd<2>>);
static_assert(std::is_same_v<nn::CircularPad1d, nn::CircularPadNd<1>>);
static_assert(std::is_same_v<nn::InstanceNorm2d, nn::InstanceNorm>);
static_assert(std::is_same_v<nn::LazyInstanceNorm3d, nn::LazyInstanceNorm>);
static_assert(std::is_same_v<nn::LazyBatchNorm2d, nn::LazyBatchNorm>);
static_assert(std::is_same_v<nn::Dropout2d, nn::DropoutNd>);
// and the base classes
static_assert(std::is_base_of_v<nn::PadNd<2>, nn::ReflectionPadNd<2>>);
static_assert(std::is_base_of_v<nn::Lazy<nn::Linear>, nn::LazyLinear>);
static_assert(std::is_base_of_v<nn::Upsample, nn::UpsamplingBilinear2d>);

int main() {
#ifdef _WIN32
    setvbuf(stdout, nullptr, _IONBF, 0);
#endif
    ag::manual_seed(0);            // parameter initialization, dropout
    np::random::seed(0);           // np::random::randn inputs

    // ------------------------------------------------------------------
    section("Ints: an int or a list of ints (kernel sizes, strides, ...)");
    {
        nn::Ints one = 3, two = {2, 5};
        auto e1 = one.expand(3), e2 = two.expand(2);              // a single value is repeated D times
        printf("  Ints(3).expand(3) = %s, Ints{2, 5}.expand(2) = %s\n", shp(e1).c_str(), shp(e2).c_str());
        check(e1 == std::vector<int>({3, 3, 3}) && e2 == std::vector<int>({2, 5}), "Ints::expand");
    }

    // ------------------------------------------------------------------
    section("Containers: ModuleList, ModuleDict, ParameterList, ParameterDict");
    {
        nn::ModuleList list{ nn::make<nn::Linear>(4, 8) };        // from an initializer list
        list.append(nn::make<nn::ReLU>());                        // add a built module
        list.emplace<nn::Linear>(8, 2);                           // build it in place
        printf("  ModuleList: %zu modules, %zu parameters\n", list.size(), list.num_parameters());
        check(list.size() == 3 && list.num_parameters() == 4 * 8 + 8 + 8 * 2 + 2, "ModuleList size / parameters");
        check(list.at<nn::Linear>(2).weight.shape() == std::vector<int>({8, 2}), "ModuleList::at<Linear>");
        Variable x(randn({5, 4}));
        for (auto it = list.begin() ; it != list.end() ; ++it) x = (**it)(x);   // run them in order
        show("ModuleList chain (5, 4) -> ", x, {5, 2});
        Variable y = list[1](Variable(np::array({-1.0, 2.0})));   // operator[] gives a Module &
        check(at(y, 0) == 0.0 && at(y, 1) == 2.0, "ModuleList operator[] (ReLU)");

        nn::ModuleDict dict;
        dict.insert("encoder", nn::make<nn::Linear>(4, 3)).insert("act", nn::make<nn::Tanh>());
        printf("  ModuleDict: %zu entries, keys:", dict.size());
        for (auto & k : dict.keys()) printf(" %s", k.c_str());
        printf(", contains(\"act\") %d, contains(\"decoder\") %d\n", dict.contains("act"), dict.contains("decoder"));
        check(dict.size() == 2 && dict.contains("act") && !dict.contains("decoder"), "ModuleDict contains");
        show("dict[\"act\"](dict[\"encoder\"](x))", dict["act"](dict["encoder"](Variable(randn({5, 4})))), {5, 3});
        check(dict.get_parameter("encoder.weight").shape() == std::vector<int>({4, 3}),
            "ModuleDict registers sub-modules by key");

        nn::ParameterList plist;
        plist.append(np::ones({3})).append(np::zeros({2, 2}));      // trainable tensors
        printf("  ParameterList: %zu tensors, %zu scalars, [1] shape %s\n", plist.size(), plist.num_parameters(),
            shp(plist[1].shape()).c_str());
        check(plist.size() == 2 && plist.num_parameters() == 7 && plist[0].requires_grad(), "ParameterList");

        nn::ParameterDict pdict;
        pdict.insert("scale", np::ones({4})).insert("shift", np::zeros({4}));
        Variable z = Variable(ar({2, 4})) * pdict["scale"] + pdict["shift"];
        printf("  ParameterDict: %zu tensors, z sum %g\n", pdict.size(), total(z.value()));
        check(pdict.size() == 2 && near(total(z.value()), 28.0), "ParameterDict");
    }

    // ------------------------------------------------------------------
    section("Lazy modules, LazyLinear, Unflatten, Bilinear");
    {
        // Lazy<M> builds the module at the first call, from the size of the given input axis
        nn::Lazy<nn::Linear> lazy([](int in) { return nn::make<nn::Linear>(in, 3); }, -1);
        printf("  before the first call: initialized() = %d\n", lazy.initialized());
        check(!lazy.initialized(), "Lazy not initialized");
        Variable y = lazy.forward(Variable(randn({2, 7})));
        printf("  after (2, 7): initialized() = %d, inner weight %s\n", lazy.initialized(),
            shp(lazy.module->weight.shape()).c_str());
        check(lazy.initialized() && lazy.module->weight.shape() == std::vector<int>({7, 3}),
            "Lazy builds Linear(7, 3)");

        nn::LazyLinear ll(5);                                      // Linear(?, 5)
        show("LazyLinear(5) on (3, 11)", ll(Variable(randn({3, 11}))), {3, 5});
        check(ll.module->weight.shape() == std::vector<int>({11, 5}), "LazyLinear in_features = 11");

        nn::Unflatten unf(1, {2, 3});                              // (N, 6) -> (N, 2, 3)
        Variable u = unf(Variable(ar({4, 6})));
        show("Unflatten(1, {2, 3}) on (4, 6)", u, {4, 2, 3});
        check(at(u, 7) == 7.0, "Unflatten keeps the data order");
        show("Unflatten(-1, {2, 2}) on (3, 5, 4)", nn::Unflatten(-1, {2, 2})(Variable(randn({3, 5, 4}))), {3, 5, 2, 2});

        nn::Bilinear bl(3, 4, 2);                                  // y_k = x1^T W_k x2 + b_k
        show("Bilinear(3, 4, 2) on (5, 3), (5, 4)", bl(Variable(randn({5, 3})), Variable(randn({5, 4}))), {5, 2});
    }

    // ------------------------------------------------------------------
    section("Convolution: Conv1d / Conv2d / Conv3d");
    {
        // a hand-set 3x3 box kernel: each output is the sum of a 3x3 neighborhood (zero padding 1)
        // in, out, kernel, stride, padding, dilation, groups, bias
        nn::Conv2d box(1, 1, 3, 1, 1, 1, 1, false);
        box.weight.value() = np::ones({1, 1, 3, 3});
        Variable y = box(Variable(ar({1, 1, 4, 4})));              // input 0..15
        show("box Conv2d on (1, 1, 4, 4)", y, {1, 1, 4, 4});
        printf("  y[0, 0] = %g (0+1+4+5), y[1, 1] = %g (0+1+2+4+5+6+8+9+10)\n", at(y, 0), at(y, 5));
        check(at(y, 0) == 10.0 && at(y, 5) == 45.0, "box kernel values");
        describe(box);

        // Conv1d with kernel [1, -1]: cross-correlation, y[i] = x[i] - x[i + 1]
        nn::Conv1d diff(1, 1, 2, 1, 0, 1, 1, false);
        diff.weight.value() = TensorXd({1.0, -1.0}, {1, 1, 2});
        Variable d = diff(Variable(TensorXd({1.0, 4.0, 9.0, 16.0}, {1, 1, 4})));
        printf("  Conv1d [1, -1] on [1, 4, 9, 16] = [%g, %g, %g]\n", at(d, 0), at(d, 1), at(d, 2));
        check(d.shape() == std::vector<int>({1, 1, 3}) && at(d, 0) == -3 && at(d, 1) == -5 && at(d, 2) == -7,
            "Conv1d difference kernel");

        // shape arithmetic: out = floor((L + 2p - d(k-1) - 1) / s) + 1
        nn::Conv2d c2(3, 8, 3, 2, 1);                              // stride 2, padding 1
        show("Conv2d(3, 8, 3, stride 2, pad 1) on (2, 3, 9, 9)", c2(Variable(randn({2, 3, 9, 9}))),
             {2, 8, conv_out(9, 3, 2, 1), conv_out(9, 3, 2, 1)});
        nn::Conv2d rect(2, 4, nn::Ints{3, 1}, nn::Ints{1, 2});    // per-axis kernel and stride
        show("Conv2d(2, 4, {3, 1}, stride {1, 2}) on (1, 2, 6, 7)", rect(Variable(randn({1, 2, 6, 7}))),
             {1, 4, conv_out(6, 3), conv_out(7, 1, 2)});
        nn::Conv1d same(4, 6, 5, "same");                          // padding = "same" keeps the length
        show("Conv1d(4, 6, 5, \"same\") on (2, 4, 10)", same(Variable(randn({2, 4, 10}))), {2, 6, 10});
        nn::Conv1d valid(4, 6, 5, "valid");
        show("Conv1d(4, 6, 5, \"valid\") on (2, 4, 10)", valid(Variable(randn({2, 4, 10}))), {2, 6, 6});
        nn::Conv3d c3(2, 4, 3);
        show("Conv3d(2, 4, 3) on (1, 2, 5, 6, 7)", c3(Variable(randn({1, 2, 5, 6, 7}))), {1, 4, 3, 4, 5});
        describe(c3);
        // groups 2, dilation 2, padding 2 with reflect padding: the size is kept
        nn::Conv2d g(4, 4, 3, 1, 2, 2, 2, true, "reflect");
        show("grouped dilated reflect Conv2d on (1, 4, 8, 8)", g(Variable(randn({1, 4, 8, 8}))), {1, 4, 8, 8});
        check(g.weight.shape() == std::vector<int>({4, 2, 3, 3}), "grouped weight (out, in / groups, k, k)");
        describe(g);
        // circular padding: a box kernel over a constant image stays constant everywhere
        nn::Conv2d circ(1, 1, 3, 1, 1, 1, 1, false, "circular");
        circ.weight.value() = np::ones({1, 1, 3, 3});
        Variable cy = circ(Variable(np::ones({1, 1, 4, 4})));
        check(near(mn(cy.value()), 9.0) && near(mx(cy.value()), 9.0), "circular padding wraps around");
    }

    // ------------------------------------------------------------------
    section("Transposed convolution: ConvTranspose1d / 2d / 3d");
    {
        // stride 2, kernel [1, 1]: every input value is written twice
        // in, out, kernel, stride, padding, output_padding, groups, bias
        nn::ConvTranspose1d up(1, 1, 2, 2, 0, 0, 1, false);
        up.weight.value() = TensorXd({1.0, 1.0}, {1, 1, 2});       // weight (in, out / groups, k)
        Variable y = up(Variable(TensorXd({1.0, 2.0, 3.0}, {1, 1, 3})));
        printf("  ConvTranspose1d [1, 1] stride 2 on [1, 2, 3] = [%g %g %g %g %g %g]\n",
            at(y, 0), at(y, 1), at(y, 2), at(y, 3), at(y, 4), at(y, 5));
        check(y.shape() == std::vector<int>({1, 1, 6}) && at(y, 0) == 1 && at(y, 3) == 2 && at(y, 5) == 3,
            "ConvTranspose1d values");
        describe(up);

        // out = (L - 1) s - 2p + d(k - 1) + output_padding + 1
        nn::ConvTranspose2d t2(8, 3, 4, 2, 1);
        show("ConvTranspose2d(8, 3, 4, 2, 1) on (2, 8, 5, 5)", t2(Variable(randn({2, 8, 5, 5}))),
             {2, 3, convT_out(5, 4, 2, 1), convT_out(5, 4, 2, 1)});
        nn::ConvTranspose1d t1(2, 1, 3, 2, 1, 1);                  // output_padding 1
        show("ConvTranspose1d(2, 1, 3, 2, 1, op 1) on (1, 2, 4)", t1(Variable(randn({1, 2, 4}))),
             {1, 1, convT_out(4, 3, 2, 1, 1)});
        nn::ConvTranspose3d t3(2, 2, 2, 2);
        show("ConvTranspose3d(2, 2, 2, 2) on (1, 2, 2, 2, 2)", t3(Variable(randn({1, 2, 2, 2, 2}))), {1, 2, 4, 4, 4});
        nn::ConvTranspose2d tg(4, 6, 3, 1, 0, 0, 2, true, 2);      // groups 2, dilation 2
        show("ConvTranspose2d groups 2 dilation 2 on (1, 4, 5, 5)", tg(Variable(randn({1, 4, 5, 5}))),
             {1, 6, convT_out(5, 3, 1, 0, 0, 2), convT_out(5, 3, 1, 0, 0, 2)});
        describe(t3);

        // a transposed convolution undoes the shape change of the matching convolution
        nn::Conv2d down(3, 3, 4, 2, 1);
        Variable h = down(Variable(randn({1, 3, 8, 8})));
        show("Conv2d(4, 2, 1) then ConvTranspose2d(4, 2, 1)", nn::ConvTranspose2d(3, 3, 4, 2, 1)(h), {1, 3, 8, 8});
    }

    // ------------------------------------------------------------------
    section("Lazy convolutions: in_channels from the first input");
    {
        nn::LazyConv1d l1(4, 3);
        show("LazyConv1d(4, 3) on (2, 5, 10)", l1(Variable(randn({2, 5, 10}))), {2, 4, 8});
        nn::LazyConv2d l2(6, 3, 1, 1);
        show("LazyConv2d(6, 3, 1, 1) on (1, 3, 7, 7)", l2(Variable(randn({1, 3, 7, 7}))), {1, 6, 7, 7});
        nn::LazyConv3d l3(2, 3);
        show("LazyConv3d(2, 3) on (1, 4, 4, 4, 4)", l3(Variable(randn({1, 4, 4, 4, 4}))), {1, 2, 2, 2, 2});
        nn::LazyConvTranspose1d lt1(3, 2, 2);
        show("LazyConvTranspose1d(3, 2, 2) on (1, 5, 4)", lt1(Variable(randn({1, 5, 4}))), {1, 3, 8});
        nn::LazyConvTranspose2d lt2(2, 3);
        show("LazyConvTranspose2d(2, 3) on (1, 7, 3, 3)", lt2(Variable(randn({1, 7, 3, 3}))), {1, 2, 5, 5});
        nn::LazyConvTranspose3d lt3(1, 2, 2);
        show("LazyConvTranspose3d(1, 2, 2) on (1, 2, 2, 2, 2)", lt3(Variable(randn({1, 2, 2, 2, 2}))), {1, 1, 4, 4, 4});
        printf("  inferred in_channels: %d %d %d / %d %d %d\n", inferred_in(l1), inferred_in(l2), inferred_in(l3),
            inferred_in(lt1), inferred_in(lt2), inferred_in(lt3));
        check(inferred_in(l1) == 5 && inferred_in(l2) == 3 && inferred_in(l3) == 4 && inferred_in(lt1) == 5 &&
              inferred_in(lt2) == 7 && inferred_in(lt3) == 2, "Lazy conv in_channels");
        check(l2.num_parameters() == 6 * 3 * 9 + 6, "LazyConv2d parameters registered after the first call");
    }

    // ------------------------------------------------------------------
    section("Unfold / Fold (sliding windows to columns and back)");
    {
        nn::Unfold unfold(2, 1, 0, 2);                             // kernel 2, dilation 1, padding 0, stride 2
        Variable cols = unfold(Variable(ar({1, 1, 4, 4})));
        show("Unfold(2, stride 2) on (1, 1, 4, 4)", cols, {1, 4, 4});  // (N, C k k, L)
        // column 0 is the top-left 2x2 patch: 0 1 4 5 (rows of cols are strided by L = 4)
        check(at(cols, 0) == 0 && at(cols, 4) == 1 && at(cols, 8) == 4 && at(cols, 12) == 5, "Unfold first patch");
        nn::Fold fold(4, 2, 1, 0, 2);                             // output size 4 means (4, 4), as in torch
        Variable back = fold(cols);
        show("Fold(4, 2, stride 2) back", back, {1, 1, 4, 4});
        check(same_data(back.value(), ar({1, 1, 4, 4})), "Fold(Unfold(x)) == x for non-overlapping windows");
        // overlapping windows: Fold adds up, so fold(unfold(ones)) counts the windows covering each pixel
        Variable cnt = nn::Fold(nn::Ints{4, 4}, 3, 1, 1, 1)(nn::Unfold(3, 1, 1, 1)(Variable(np::ones({1, 1, 4, 4}))));
        printf("  overlap counts: corner %g, edge %g, center %g\n", at(cnt, 0), at(cnt, 1), at(cnt, 5));
        check(at(cnt, 0) == 4 && at(cnt, 1) == 6 && at(cnt, 5) == 9, "Fold overlap counts");
    }

    // ------------------------------------------------------------------
    section("Max pooling and unpooling");
    {
        Variable x(ar({1, 1, 4, 4}));
        nn::MaxPool2d mp(2);                                       // stride defaults to the kernel
        Variable y = mp(x);
        printf("  MaxPool2d(2) on 0..15 = [%g %g; %g %g]\n", at(y, 0), at(y, 1), at(y, 2), at(y, 3));
        check(at(y, 0) == 5 && at(y, 1) == 7 && at(y, 2) == 13 && at(y, 3) == 15, "MaxPool2d values");
        check(mp.indices.vec_data()[3] == 15, "MaxPool2d keeps the argmax indices");
        ag::PoolResult r = mp.forward_with_indices(x);             // output and indices without storing
        check(same_data(r.out.value(), y.value()) && r.indices.vec_data()[1] == 7, "forward_with_indices");

        nn::MaxUnpool2d unpool(2);
        Variable u = unpool(y, mp.indices);                        // maxima back in place, zeros elsewhere
        show("MaxUnpool2d(2)", u, {1, 1, 4, 4});
        check(near(total(u.value()), 5 + 7 + 13 + 15) && at(u, 15) == 15 && at(u, 0) == 0, "MaxUnpool2d values");
        Variable u5 = unpool.operator()(y, mp.indices, {5, 5});    // explicit output size
        show("MaxUnpool2d with output_size {5, 5}", u5, {1, 1, 5, 5});

        nn::MaxPool1d m1(3, 2, 1);                                 // kernel 3, stride 2, padding 1
        Variable x1(TensorXd({1.0, 5.0, 2.0, 0.0, 3.0, 4.0, 1.0}, {1, 1, 7}));
        Variable y1 = m1(x1);
        show("MaxPool1d(3, 2, 1) on (1, 1, 7)", y1, {1, 1, conv_out(7, 3, 2, 1)});
        check(at(y1, 0) == 5 && at(y1, 1) == 5 && at(y1, 2) == 4 && at(y1, 3) == 4, "MaxPool1d values");
        nn::MaxUnpool1d un1(3, 2, 1);
        show("MaxUnpool1d(3, 2, 1) back", un1(y1, m1.indices, {7}), {1, 1, 7});
        nn::MaxPool2d dil(2, 1, 0, 2);                             // dilation 2
        show("MaxPool2d(2, 1, 0, dilation 2) on (1, 1, 5, 5)", dil(Variable(randn({1, 1, 5, 5}))), {1, 1, 3, 3});
        nn::MaxPool2d ceil(2, 2, 0, 1, true);                      // ceil_mode keeps the partial window
        show("MaxPool2d(2, ceil_mode) on (1, 1, 5, 5)", ceil(Variable(randn({1, 1, 5, 5}))), {1, 1, 3, 3});
        nn::MaxPool3d m3(2);
        Variable x3(randn({1, 2, 4, 4, 4}));
        Variable y3 = m3(x3);
        show("MaxPool3d(2) on (1, 2, 4, 4, 4)", y3, {1, 2, 2, 2, 2});
        nn::MaxUnpool3d un3(2);
        Variable u3 = un3(y3, m3.indices);
        show("MaxUnpool3d(2) back", u3, {1, 2, 4, 4, 4});
        check(near(total(u3.value()), total(y3.value())), "MaxUnpool3d keeps the maxima");
    }

    // ------------------------------------------------------------------
    section("Average and power-average pooling");
    {
        Variable x(ar({1, 1, 4, 4}));
        Variable a = nn::AvgPool2d(2)(x);
        printf("  AvgPool2d(2) on 0..15 = [%g %g; %g %g]\n", at(a, 0), at(a, 1), at(a, 2), at(a, 3));
        check(at(a, 0) == 2.5 && at(a, 3) == 12.5, "AvgPool2d values");
        Variable x1(TensorXd({1.0, 2.0, 3.0}, {1, 1, 3}));
        Variable inc = nn::AvgPool1d(3, 1, 1)(x1);                 // count_include_pad: (0 + 1 + 2) / 3
        Variable exc = nn::AvgPool1d(3, 1, 1, false, false)(x1);   // only real values: (1 + 2) / 2
        printf("  AvgPool1d(3, 1, 1) first value: with padding %g, without %g\n", at(inc, 0), at(exc, 0));
        check(near(at(inc, 0), 1.0) && near(at(exc, 0), 1.5), "AvgPool1d count_include_pad");
        Variable div = nn::AvgPool2d(2, 2, 0, false, true, 1)(x);  // divisor_override 1: window sums
        check(at(div, 0) == 10.0, "AvgPool2d divisor_override");
        show("AvgPool3d(2) on (1, 1, 4, 4, 2)", nn::AvgPool3d(2)(Variable(randn({1, 1, 4, 4, 2}))), {1, 1, 2, 2, 1});

        // LPPool: (sum x^p)^(1/p) over each window
        Variable lp2 = nn::LPPool2d(2, 2)(x);
        printf("  LPPool2d(2, 2) first window: %g = sqrt(0 + 1 + 16 + 25)\n", at(lp2, 0));
        check(near(at(lp2, 0), std::sqrt(42.0)), "LPPool2d value");
        Variable lp1 = nn::LPPool1d(1, 2)(Variable(TensorXd({1.0, 2.0, 3.0, 4.0}, {1, 1, 4})));   // p = 1: window sums
        check(near(at(lp1, 0), 3.0) && near(at(lp1, 1), 7.0), "LPPool1d p = 1");
        show("LPPool3d(2, 2) on (1, 1, 4, 4, 4)", nn::LPPool3d(2, 2)(Variable(np::ones({1, 1, 4, 4, 4}))),
             {1, 1, 2, 2, 2});
        check(near(at(nn::LPPool3d(2, 2)(Variable(np::ones({1, 1, 2, 2, 2}))), 0), std::sqrt(8.0)), "LPPool3d value");
    }

    // ------------------------------------------------------------------
    section("Adaptive and fractional pooling");
    {
        Variable x(ar({1, 1, 4, 4}));
        Variable g = nn::AdaptiveAvgPool2d(1)(x);                  // global average
        check(g.shape() == std::vector<int>({1, 1, 1, 1}) && near(at(g, 0), 7.5), "AdaptiveAvgPool2d(1) = mean");
        show("AdaptiveAvgPool2d({2, 3}) on (2, 3, 7, 9)",
             nn::AdaptiveAvgPool2d(nn::Ints{2, 3})(Variable(randn({2, 3, 7, 9}))), {2, 3, 2, 3});
        show("AdaptiveAvgPool2d({0, 1}) keeps H", nn::AdaptiveAvgPool2d(nn::Ints{0, 1})(x), {1, 1, 4, 1});
        show("AdaptiveAvgPool1d(3) on (2, 4, 7)", nn::AdaptiveAvgPool1d(3)(Variable(randn({2, 4, 7}))), {2, 4, 3});
        show("AdaptiveAvgPool3d({1, 2, 2}) on (1, 2, 3, 4, 5)",
             nn::AdaptiveAvgPool3d(nn::Ints{1, 2, 2})(Variable(randn({1, 2, 3, 4, 5}))), {1, 2, 1, 2, 2});
        nn::AdaptiveMaxPool2d amp(2);
        Variable m = amp(x);
        check(at(m, 0) == 5 && at(m, 3) == 15 && amp.indices.vec_data()[3] == 15,
            "AdaptiveMaxPool2d values and indices");
        show("AdaptiveMaxPool1d(2) on (1, 3, 5)", nn::AdaptiveMaxPool1d(2)(Variable(randn({1, 3, 5}))), {1, 3, 2});
        show("AdaptiveMaxPool3d(1) on (1, 2, 3, 3, 3)", nn::AdaptiveMaxPool3d(1)(Variable(randn({1, 2, 3, 3, 3}))),
             {1, 2, 1, 1, 1});

        // fractional max pooling: pseudo-random window positions; give output_size or output_ratio
        Variable xf(randn({1, 2, 8, 8}));
        nn::FractionalMaxPool2d fm(2, 0.5);                        // output_ratio 0.5
        Variable yf = fm(xf);
        show("FractionalMaxPool2d(2, ratio 0.5) on (1, 2, 8, 8)", yf, {1, 2, 4, 4});
        bool ok = true;                                            // each output is the input at its index
        for (int c = 0 ; c < 2 ; c++) for (int i = 0 ; i < 16 ; i++)
            ok = ok && at(yf, c * 16 + i) == xf.value().vec_data()[c * 64 + (int)fm.indices.vec_data()[c * 16 + i]];
        check(ok, "FractionalMaxPool2d indices point at the maxima");
        nn::FractionalMaxPool2d fs(3, nn::Ints{5, 5});
        show("FractionalMaxPool2d(3, {5, 5}) on (1, 2, 8, 8)", fs(xf), {1, 2, 5, 5});
        nn::FractionalMaxPool3d f3(2, nn::Ints{2, 3, 2});
        show("FractionalMaxPool3d(2, {2, 3, 2}) on (1, 1, 5, 6, 5)", f3(Variable(randn({1, 1, 5, 6, 5}))),
             {1, 1, 2, 3, 2});
    }

    // ------------------------------------------------------------------
    section("Padding layers");
    {
        Variable x(TensorXd({1.0, 2.0, 3.0}, {1, 1, 3}));
        auto row = [](const Variable & v) {
            std::vector<double> r(v.value().vec_data().begin(), v.value().vec_data().end());
            std::string s; for (double d : r) s += (s.empty() ? "" : " ") + std::to_string((int)d); return s;
        };
        Variable r1 = nn::ReflectionPad1d(1)(x), p1 = nn::ReplicationPad1d(2)(x), z1 = nn::ZeroPad1d(nn::Ints{1, 0})(x);
        Variable c1 = nn::ConstantPad1d(1, 9.0)(x), w1 = nn::CircularPad1d(1)(x);
        printf("  [1 2 3]: reflect [%s], replicate [%s], zero {1, 0} [%s], constant 9 [%s], circular [%s]\n",
            row(r1).c_str(), row(p1).c_str(), row(z1).c_str(), row(c1).c_str(), row(w1).c_str());
        check(row(r1) == "2 1 2 3 2" && row(p1) == "1 1 1 2 3 3 3" && row(z1) == "0 1 2 3",
            "1-d reflect / replicate / zero");
        check(row(c1) == "9 1 2 3 9" && row(w1) == "3 1 2 3 1", "1-d constant / circular");
        nn::PadNd<1> generic(nn::Ints{1, 2}, "constant", 7.0);     // the base class: any mode, explicit sides
        check(row(generic(x)) == "7 1 2 3 7 7", "PadNd<1> with {left, right}");

        Variable x2(TensorXd({1.0, 2.0, 3.0, 4.0, 5.0, 6.0}, {1, 1, 2, 3}));
        Variable r2 = nn::ReflectionPad2d(1)(x2);
        show("ReflectionPad2d(1) on (1, 1, 2, 3)", r2, {1, 1, 4, 5});
        check(at(r2, 0) == 5.0, "ReflectionPad2d corner = x[1][1]");
        show("ReplicationPad2d({1, 1, 0, 0})", nn::ReplicationPad2d(nn::Ints{1, 1, 0, 0})(x2), {1, 1, 2, 5});
        Variable z2 = nn::ZeroPad2d(1)(x2);
        check(near(total(z2.value()), 21.0), "ZeroPad2d keeps the sum");
        Variable k2 = nn::ConstantPad2d(1, -1.0)(x2);
        check(near(total(k2.value()), 21.0 - 14.0), "ConstantPad2d(-1): 14 padded cells");
        Variable w2 = nn::CircularPad2d(1)(x2);
        check(at(w2, 0) == 6.0, "CircularPad2d corner wraps to the opposite corner");

        Variable x3(ar({1, 1, 2, 2, 2}));
        show("ReflectionPad3d(1)", nn::ReflectionPad3d(1)(x3), {1, 1, 4, 4, 4});
        show("ReplicationPad3d(1)", nn::ReplicationPad3d(1)(x3), {1, 1, 4, 4, 4});
        show("ZeroPad3d({1, 0, 0, 0, 0, 2})", nn::ZeroPad3d(nn::Ints{1, 0, 0, 0, 0, 2})(x3), {1, 1, 4, 2, 3});
        show("ConstantPad3d(1, 0.5)", nn::ConstantPad3d(1, 0.5)(x3), {1, 1, 4, 4, 4});
        Variable w3 = nn::CircularPad3d(1)(x3);
        show("CircularPad3d(1)", w3, {1, 1, 4, 4, 4});
        check(near(total(nn::ReplicationPad3d(1)(Variable(np::ones({1, 1, 2, 2, 2}))).value()), 64.0),
            "ReplicationPad3d of ones");
    }

    // ------------------------------------------------------------------
    section("Activations: RReLU, GLU, Softmax2d, AdaptiveLogSoftmaxWithLoss");
    {
        nn::RReLU rrelu;                                           // slopes in [1/8, 1/3]
        rrelu.eval();                                              // eval: the mean slope
        Variable e = rrelu(Variable(np::array({-1.0, 2.0})));
        printf("  RReLU eval on [-1, 2] = [%g, %g]\n", at(e, 0), at(e, 1));
        check(near(at(e, 0), -(1.0 / 8 + 1.0 / 3) / 2) && at(e, 1) == 2.0, "RReLU eval slope");
        rrelu.train();                                             // training: a random slope per element
        Variable t = rrelu(Variable(np::full({100}, -1.0)));
        check(mn(t.value()) >= -1.0 / 3 - 1e-12 && mx(t.value()) <= -1.0 / 8 + 1e-12 &&
              mn(t.value()) != mx(t.value()), "RReLU training slopes in [lower, upper]");

        // a * sigmoid(b), halves of the last axis
        Variable g = nn::GLU()(Variable(TensorXd({1.0, 3.0, 0.0, -100.0}, {1, 4})));
        printf("  GLU on [1, 3 | 0, -100] = [%g, %g]\n", at(g, 0), at(g, 1));
        check(near(at(g, 0), 0.5) && near(at(g, 1), 0.0, 1e-12), "GLU values");
        show("GLU(1) on (2, 6, 3)", nn::GLU(1)(Variable(randn({2, 6, 3}))), {2, 3, 3});

        Variable s = nn::Softmax2d()(Variable(randn({1, 3, 2, 2})));   // softmax over channels at each pixel
        check(near(at(s, 0) + at(s, 4) + at(s, 8), 1.0, 1e-12), "Softmax2d sums to 1 over channels");

        // 10 classes: head = classes 0..3 plus 2 cluster tokens, tails {4..7} and {8, 9}
        nn::AdaptiveLogSoftmaxWithLoss als(16, 10, {4, 8}, 2.0);
        Variable xa(randn({32, 16}));
        TensorXd target = np::floor(np::random::uniform(0.0, 10.0, {32}));
        Variable lp = als.log_prob(xa);                            // (N, n_classes) log-probabilities
        show("AdaptiveLogSoftmaxWithLoss log_prob", lp, {32, 10});
        double row0 = 0; for (int c = 0 ; c < 10 ; c++) row0 += std::exp(at(lp, c));
        check(near(row0, 1.0, 1e-9), "log_prob rows are distributions");
        nn::AdaptiveLogSoftmaxWithLoss::Output out = als(xa, target);   // target log-probs and the loss
        show("Output.output", out.output, {32});
        check(near(at(out.output, 0), at(lp, (int)target.vec_data()[0])), "output = log_prob at the target");
        TensorXd pred = als.predict(xa);
        check(pred.vec_data()[0] == np::argmax(lp.value(), 1).vec_data()[0], "predict = argmax of log_prob");
        optim::Adam opt(als.parameters(), 0.02);
        double first = at(out.loss, 0), last = first;
        for (int step = 0 ; step < 40 ; step++) {
            opt.zero_grad();
            Variable loss = als(xa, target).loss;
            loss.backward();
            opt.step();
            last = at(loss, 0);
        }
        printf("  adaptive softmax loss %.4f -> %.4f after 40 Adam steps\n", first, last);
        check(last < first, "AdaptiveLogSoftmaxWithLoss trains");
    }

    // ------------------------------------------------------------------
    section("Normalization");
    {
        // BatchNorm3d / SyncBatchNorm are BatchNorm: per channel over (N, *spatial)
        nn::BatchNorm3d bn3(2);
        Variable y = bn3(Variable(randn({2, 2, 2, 3, 3}) * 3.0 + 1.0));
        TensorXd mu = ag::mean(y, {0, 2, 3, 4}).value();
        printf("  BatchNorm3d channel means after: %.2e %.2e\n", mu.vec_data()[0], mu.vec_data()[1]);
        check(near(mu.vec_data()[0], 0.0, 1e-9) && near(variance(y.value()), 1.0, 1e-3), "BatchNorm3d normalizes");
        nn::SyncBatchNorm sbn(4);                                  // one process: plain BatchNorm
        show("SyncBatchNorm(4) on (8, 4)", sbn(Variable(randn({8, 4}))), {8, 4});

        nn::LazyBatchNorm1d lb1; nn::LazyBatchNorm2d lb2; nn::LazyBatchNorm3d lb3;   // num_features from axis 1
        lb1(Variable(randn({4, 3, 5}))); lb2(Variable(randn({2, 6, 3, 3}))); lb3(Variable(randn({2, 2, 2, 2, 2})));
        nn::LazyBatchNorm & base = lb2;
        printf("  LazyBatchNorm1d/2d/3d features: %d %d %d\n", lb1.module->C, base.module->C, lb3.module->C);
        check(lb1.module->C == 3 && lb2.module->C == 6 && lb3.module->C == 2, "LazyBatchNorm num_features");

        // InstanceNorm: per sample and channel over the spatial axes
        nn::InstanceNorm1d in1(3);
        Variable xi(randn({2, 3, 8}) * 2.0 + 5.0);
        Variable yi = in1(xi);
        TensorXd m1 = ag::mean(yi, {2}).value();
        check(near(mx(np::abs(m1)), 0.0, 1e-9), "InstanceNorm1d: zero mean per (sample, channel)");
        nn::InstanceNorm2d in2(3, 1e-5, 0.1, true, true);          // affine weights, running statistics
        Variable x2(randn({2, 3, 4, 4}) + 2.0);
        in2.train(); in2(x2);
        TensorXd cm = ag::mean(x2, {0, 2, 3}).value();
        printf("  InstanceNorm2d running_mean after one step: %.4f (0.1 x channel mean %.4f)\n",
            in2.running_mean.vec_data()[0], cm.vec_data()[0]);
        check(near(in2.running_mean.vec_data()[0], 0.1 * cm.vec_data()[0], 1e-12), "InstanceNorm running_mean");
        in2.eval();                                                // eval: uses the running statistics
        Variable ye = in2(x2);
        double expect = (x2.value().vec_data()[0] - in2.running_mean.vec_data()[0]) /
                        std::sqrt(in2.running_var.vec_data()[0] + 1e-5);
        check(near(at(ye, 0), expect, 1e-9), "InstanceNorm2d eval with running stats");
        show("InstanceNorm3d(2) on (1, 2, 3, 3, 3)", nn::InstanceNorm3d(2)(Variable(randn({1, 2, 3, 3, 3}))),
             {1, 2, 3, 3, 3});
        nn::LazyInstanceNorm1d li1; nn::LazyInstanceNorm2d li2(1e-5, 0.1, true); nn::LazyInstanceNorm3d li3;
        li1(Variable(randn({2, 5, 6}))); li2(Variable(randn({1, 4, 3, 3}))); li3(Variable(randn({1, 3, 2, 2, 2})));
        nn::LazyInstanceNorm & lbase = li2;
        check(li1.module->C == 5 && lbase.module->C == 4 && li3.module->C == 3 && li2.num_parameters() == 8,
            "LazyInstanceNorm");

        // LocalResponseNorm: b_c = a_c / (k + alpha / n * sum over n neighbor channels a^2)^beta
        Variable l = nn::LocalResponseNorm(1, 1.0, 1.0, 1.0)(Variable(TensorXd({2.0}, {1, 1, 1, 1})));
        printf("  LocalResponseNorm(1, 1, 1, 1) of 2 = %g (2 / (1 + 4))\n", at(l, 0));
        check(near(at(l, 0), 0.4), "LocalResponseNorm value");
        Variable c3 = nn::CrossMapLRN2d(3, 1.0, 1.0, 1.0)(Variable(np::ones({1, 3, 1, 1})));
        printf("  CrossMapLRN2d(3) on ones: edge %g, middle %g\n", at(c3, 0), at(c3, 1));
        check(near(at(c3, 1), 0.5) && near(at(c3, 0), 0.6), "CrossMapLRN2d values (zero-padded channel window)");
    }

    // ------------------------------------------------------------------
    section("Recurrent layers: RNN, LSTM, GRU");
    {
        Variable x(randn({2, 5, 4}));                              // (N, T, features), batch first
        nn::RNN rnn(4, 8);
        Variable o = rnn(x);
        show("RNN(4, 8) output", o, {2, 5, 8});
        show_state("RNN(4, 8)", rnn);
        check(same_data(ag::slice(o, 1, 4, 5).value(), rnn.h_n.value()), "RNN: last output = h_n");

        nn::RNN deep(4, 8, 2, false, true);                        // 2 layers, ReLU, bidirectional
        Variable od = deep(x);
        show("RNN(4, 8, 2 layers, relu, bidirectional)", od, {2, 5, 16});
        show("  h_n", deep.h_n, {4, 2, 8});
        check(mn(od.value()) >= 0.0, "ReLU RNN outputs are non-negative");

        nn::LSTM lstm(4, 6, 2, true, 0.0, 3);                      // bidirectional, proj_size 3
        Variable ol = lstm(x);
        show("LSTM(4, 6, 2, bidir, proj 3) output", ol, {2, 5, 6});
        show("  h_n (projected)", lstm.h_n, {4, 2, 3});
        show("  c_n", lstm.c_n, {4, 2, 6});

        nn::GRU gru(4, 8);
        Variable h0(randn({1, 2, 8}));                             // (layers * dirs, N, H)
        Variable og0 = gru(x), og = gru.forward(x, h0);
        show("GRU(4, 8) from h0", og, {2, 5, 8});
        check(!same_data(og0.value(), og.value()), "GRU initial state changes the output");
        nn::LSTM l1(4, 6);
        Variable c0(randn({1, 2, 6}));
        show("LSTM forward(x, h0, c0)", l1.forward(x, Variable(randn({1, 2, 6})), c0), {2, 5, 6});

        // variable lengths: sequence 1 has 3 valid steps out of 5
        TensorXd xp = randn({2, 5, 4});
        for (int t = 3 ; t < 5 ; t++) for (int f = 0 ; f < 4 ; f++) xp.vec_data()[(5 + t) * 4 + f] = 0.0;
        nn::GRU bg(4, 6, 1, true);                                 // bidirectional
        Variable ob = bg.forward_lengths(Variable(xp), {5, 3});
        Variable hb = bg.h_n;
        Variable x1 = ag::slice(ag::slice(Variable(xp), 0, 1, 2), 1, 0, 3);   // sequence 1 alone, (1, 3, 4)
        Variable o1 = bg(x1);
        show("GRU bidir forward_lengths {5, 3}", ob, {2, 5, 12});
        check(same_data(ag::slice(ag::slice(ob, 0, 1, 2), 1, 0, 3).value(), o1.value(), 1e-12),
              "forward_lengths = running the short sequence alone (both directions)");
        check(near(mx(np::abs(ag::slice(ag::slice(ob, 0, 1, 2), 1, 3, 5).value())), 0.0), "padded outputs are zero");
        check(same_data(ag::slice(hb, 1, 1, 2).value(), bg.h_n.value(), 1e-12),
            "h_n is the state at each sequence's end");

        // PackedSequence in, PackedSequence out (nn_utils.hpp has pack / pad helpers)
        namespace R = nn::utils::rnn;
        nn::LSTM pl(4, 6);
        R::PackedSequence packed = R::pack_padded_sequence(Variable(xp), std::vector<long>{5, 3});
        R::PackedSequence po = pl(packed);
        auto [padded, lens] = R::pad_packed_sequence(po);
        Variable ref = pl.forward_lengths(Variable(xp), {5, 3});
        show("LSTM on a PackedSequence, padded back", padded, {2, 5, 6});
        printf("  packed batch_sizes:"); for (long b : packed.batch_sizes) printf(" %ld", b); printf("\n");
        check(same_data(padded.value(), ref.value(), 1e-12) && lens[1] == 3, "PackedSequence = forward_lengths");
        show_state("LSTM on a PackedSequence", pl);
    }

    // ------------------------------------------------------------------
    section("Transformer family");
    {
        TensorXd mask = nn::generate_square_subsequent_mask(4);    // 1 = blocked (future positions)
        printf("  generate_square_subsequent_mask(4) row 1: %g %g %g %g\n",
            mask.at(1, 0), mask.at(1, 1), mask.at(1, 2), mask.at(1, 3));
        check(mask.at(0, 1) == 1 && mask.at(1, 0) == 0 && mask.at(3, 3) == 0, "causal mask");

        Variable src(randn({2, 4, 16}));
        nn::TransformerEncoderLayer enc(16, 4, 32, 0.0);           // d_model, heads, feed-forward size, dropout
        show("TransformerEncoderLayer(16, 4, 32)", enc(src), {2, 4, 16});
        Variable a = enc.forward(src, &mask), b = enc.forward(src, nullptr, nullptr, true);   // is_causal
        check(same_data(a.value(), b.value(), 1e-12), "encoder: explicit causal mask = is_causal");
        nn::TransformerEncoderLayer pre(16, 4, 32, 0.0, "gelu", 1e-5, true);   // GELU, pre-norm
        show("TransformerEncoderLayer gelu, norm_first", pre(src), {2, 4, 16});

        // key padding mask: what sits at padded positions must not change the valid outputs
        TensorXd kpm = nn::utils::lengths_to_padding_mask({4, 2});  // (2, 4), 1 = padding
        TensorXd s2 = src.value();
        for (int j = 0 ; j < 16 ; j++) s2.vec_data()[(4 + 3) * 16 + j] += 10.0;   // sample 1, step 3 (padding)
        Variable p1 = enc.forward(src, nullptr, &kpm), p2 = enc.forward(Variable(s2), nullptr, &kpm);
        check(same_data(ag::slice(ag::slice(p1, 0, 1, 2), 1, 0, 2).value(),
                        ag::slice(ag::slice(p2, 0, 1, 2), 1, 0, 2).value(), 1e-9),
              "key padding mask hides padded steps");

        Variable tgt(randn({2, 3, 16}));
        TensorXd tmask = nn::generate_square_subsequent_mask(3);
        nn::TransformerDecoderLayer dec(16, 4, 32, 0.0);
        Variable d1 = dec(tgt, src, &tmask);                       // self-attention mask, then cross-attention
        show("TransformerDecoderLayer(tgt, memory)", d1, {2, 3, 16});
        Variable d2 = dec(tgt, src, nullptr, nullptr, nullptr, nullptr, true);   // tgt_is_causal
        check(same_data(d1.value(), d2.value(), 1e-12), "decoder: tgt_mask = tgt_is_causal");

        nn::TransformerEncoder stack([] { return nn::make<nn::TransformerEncoderLayer>(16, 4, 32, 0.0); }, 2,
                                     nn::make<nn::LayerNorm>(16));
        show("TransformerEncoder (2 layers + final norm)", stack(src), {2, 4, 16});
        check(stack.layers.size() == 2 && stack.layers[0] != stack.layers[1], "each layer has its own weights");
        nn::TransformerDecoder dstack([] { return nn::make<nn::TransformerDecoderLayer>(16, 4, 32, 0.0); }, 2);
        show("TransformerDecoder (2 layers)", dstack(tgt, stack(src), &tmask), {2, 3, 16});

        // d_model, heads, enc layers, dec layers, ff, dropout
        nn::Transformer tr(16, 4, 2, 2, 32, 0.0);
        Variable y = tr(src, tgt, nullptr, &tmask);
        show("Transformer(src (2, 4, 16), tgt (2, 3, 16))", y, {2, 3, 16});
        // causality: changing the last target token leaves earlier positions unchanged
        TensorXd t2 = tgt.value();
        for (int j = 0 ; j < 16 ; j++) t2.vec_data()[2 * 16 + j] += 1.0;   // sample 0, step 2
        Variable y2 = tr(src, Variable(t2), nullptr, &tmask);
        check(same_data(ag::slice(ag::slice(y, 0, 0, 1), 1, 0, 2).value(),
                        ag::slice(ag::slice(y2, 0, 0, 1), 1, 0, 2).value(), 1e-9) &&
              !same_data(y.value(), y2.value()), "Transformer with a causal tgt mask");
        printf("  Transformer parameters: %zu\n", tr.num_parameters());
    }

    // ------------------------------------------------------------------
    section("Dropout variants");
    {
        Variable ones(np::ones({4, 8, 3, 3}));
        nn::Dropout1d d1(0.5); nn::Dropout2d d2(0.5); nn::Dropout3d d3(0.5);   // DropoutNd: whole channels
        d2.train();
        Variable y = d2(ones);
        bool whole = true; int dropped = 0;
        for (int nc = 0 ; nc < 32 ; nc++) {
            double v0 = at(y, nc * 9);
            for (int i = 0 ; i < 9 ; i++) whole = whole && at(y, nc * 9 + i) == v0;
            whole = whole && (v0 == 0.0 || v0 == 2.0);             // kept channels are scaled by 1 / (1 - p)
            dropped += v0 == 0.0;
        }
        printf("  Dropout2d(0.5): %d of 32 channels dropped\n", dropped);
        check(whole && dropped > 0 && dropped < 32, "Dropout2d drops whole channels");
        show("Dropout1d on (2, 3, 7)", d1(Variable(np::ones({2, 3, 7}))), {2, 3, 7});
        show("Dropout3d on (1, 2, 2, 2, 2)", d3(Variable(np::ones({1, 2, 2, 2, 2}))), {1, 2, 2, 2, 2});
        d2.eval();
        check(same_data(d2(ones).value(), ones.value()), "Dropout2d is the identity in eval mode");

        // AlphaDropout keeps zero mean and unit variance (for SELU networks)
        nn::AlphaDropout ad(0.2);
        Variable z(randn({200, 100}));
        Variable az = ad(z);
        printf("  AlphaDropout(0.2) on N(0, 1): mean %.3f, std %.3f\n", avg(az.value()),
            std::sqrt(variance(az.value())));
        check(near(avg(az.value()), 0.0, 0.05) && near(std::sqrt(variance(az.value())), 1.0, 0.05),
            "AlphaDropout keeps the moments");
        nn::FeatureAlphaDropout fad(0.5);                          // same, but whole channels
        Variable fy = fad(ones);
        bool constant = true; std::set<double> values;
        for (int nc = 0 ; nc < 32 ; nc++) {
            for (int i = 0 ; i < 9 ; i++) constant = constant && at(fy, nc * 9 + i) == at(fy, nc * 9);
            values.insert(at(fy, nc * 9));
        }
        check(constant && values.size() == 2, "FeatureAlphaDropout acts per channel");
        ad.eval(); fad.eval();
        check(same_data(ad(z).value(), z.value()) && same_data(fad(ones).value(), ones.value()),
            "alpha dropouts: identity in eval");
    }

    // ------------------------------------------------------------------
    section("EmbeddingBag");
    {
        nn::EmbeddingBag sum_bag(10, 3, "sum");
        const TensorXd & W = sum_bag.weight.value();
        auto w = [&](int r, int c) { return W.vec_data()[r * 3 + c]; };
        Variable s = sum_bag(TensorXd({1.0, 2.0, 4.0, 0.0, 3.0, 3.0}, {2, 3}));   // 2-D input: one bag per row
        show("EmbeddingBag sum, input (2, 3)", s, {2, 3});
        check(near(at(s, 0), w(1, 0) + w(2, 0) + w(4, 0), 1e-12) && near(at(s, 5), w(0, 2) + 2 * w(3, 2), 1e-12),
            "sum bags");

        nn::EmbeddingBag mean_bag(10, 3);                          // "mean" is the default
        mean_bag.weight.value() = W;
        TensorXd flat({1.0, 2.0, 4.0, 0.0, 3.0, 3.0}, {6});
        // 1-D input with bag offsets: {1, 2} and {4, 0, 3, 3}
        Variable m = mean_bag(flat, {0, 2});
        check(near(at(m, 0), (w(1, 0) + w(2, 0)) / 2, 1e-12) &&
              near(at(m, 3), (w(4, 0) + w(0, 0) + 2 * w(3, 0)) / 4, 1e-12), "mean bags");

        nn::EmbeddingBag max_bag(10, 3, "max");
        max_bag.weight.value() = W;
        Variable mx = max_bag(flat, {0, 2});
        check(near(at(mx, 1), std::max(w(1, 1), w(2, 1))), "max bags");

        TensorXd psw({1.0, 2.0, 0.5, 0.5, 0.5, 0.5}, {6});          // per_sample_weights ("sum" mode)
        Variable ws = sum_bag(flat, {0, 2}, &psw);
        check(near(at(ws, 0), w(1, 0) + 2 * w(2, 0), 1e-12), "per_sample_weights");

        nn::EmbeddingBag pad_bag(10, 3, "mean", 0);                // index 0 is padding: skipped
        pad_bag.weight.value() = W;
        Variable pb = pad_bag(flat, {0, 2});
        check(near(at(pb, 3), (w(4, 0) + 2 * w(3, 0)) / 3, 1e-12), "padding_idx is skipped");
        ag::sum(pb).backward();
        printf("  gradient of weight row 3 (used twice of 3 in bag 1): %g\n", pad_bag.weight.grad().vec_data()[9]);
        check(near(pad_bag.weight.grad().vec_data()[9], 2.0 / 3, 1e-12), "EmbeddingBag gradient");
    }

    // ------------------------------------------------------------------
    section("Distances: CosineSimilarity, PairwiseDistance");
    {
        Variable a(TensorXd({1.0, 0.0, 1.0, 1.0}, {2, 2})), b(TensorXd({0.0, 1.0, 2.0, 2.0}, {2, 2}));
        Variable c = nn::CosineSimilarity()(a, b);                 // along dim 1
        printf("  cosine([1, 0], [0, 1]) = %g, cosine([1, 1], [2, 2]) = %g\n", at(c, 0), at(c, 1));
        // eps is added to the norm product
        check(near(at(c, 0), 0.0, 1e-12) && near(at(c, 1), 1.0, 1e-7), "CosineSimilarity");
        show("CosineSimilarity(0) on (3, 5)",
             nn::CosineSimilarity(0)(Variable(randn({3, 5})), Variable(randn({3, 5}))), {5});
        Variable d = nn::PairwiseDistance()(Variable(TensorXd({0.0, 0.0}, {1, 2})),
                                            Variable(TensorXd({3.0, 4.0}, {1, 2})));
        printf("  PairwiseDistance([0, 0], [3, 4]) = %.6f\n", at(d, 0));
        check(near(at(d, 0), 5.0, 1e-5), "PairwiseDistance L2");
        Variable d1 = nn::PairwiseDistance(1.0, 0.0, true)(Variable(TensorXd({0.0, 0.0}, {1, 2})),
            Variable(TensorXd({3.0, 4.0}, {1, 2})));
        show("PairwiseDistance(p = 1, keepdim)", d1, {1, 1});
        check(near(at(d1, 0), 7.0, 1e-9), "PairwiseDistance L1");
    }

    // ------------------------------------------------------------------
    section("Vision: PixelShuffle, PixelUnshuffle, ChannelShuffle, Upsample");
    {
        Variable x(ar({1, 8, 3, 3}));
        Variable up = nn::PixelShuffle(2)(x);                      // (N, C r^2, H, W) -> (N, C, H r, W r)
        show("PixelShuffle(2) on (1, 8, 3, 3)", up, {1, 2, 6, 6});
        check(at(up, 1) == 9.0, "PixelShuffle puts channel 1 next to channel 0");
        Variable down = nn::PixelUnshuffle(2)(up);
        show("PixelUnshuffle(2) back", down, {1, 8, 3, 3});
        check(same_data(down.value(), x.value()), "PixelUnshuffle inverts PixelShuffle");

        Variable cs = nn::ChannelShuffle(2)(Variable(ar({1, 4, 1, 1})));
        printf("  ChannelShuffle(2) on channels 0 1 2 3 = %g %g %g %g\n", at(cs, 0), at(cs, 1), at(cs, 2), at(cs, 3));
        check(at(cs, 1) == 2.0 && at(cs, 2) == 1.0, "ChannelShuffle order");

        Variable img(ar({1, 1, 2, 2}));                            // [[0, 1], [2, 3]]
        Variable n = nn::Upsample(2.0)(img);                       // nearest by default
        show("Upsample(2.0) nearest", n, {1, 1, 4, 4});
        check(at(n, 1) == 0 && at(n, 2) == 1 && at(n, 15) == 3, "nearest upsampling");
        show("Upsample({3, 5}, bilinear)", nn::Upsample(nn::Ints{3, 5}, "bilinear")(img), {1, 1, 3, 5});
        show("Upsample(2.0, linear) on (1, 2, 3)", nn::Upsample(2.0, "linear")(Variable(randn({1, 2, 3}))), {1, 2, 6});
        Variable un = nn::UpsamplingNearest2d(2.0)(img);
        check(same_data(un.value(), n.value()), "UpsamplingNearest2d = Upsample nearest");
        show("UpsamplingNearest2d({3, 3})", nn::UpsamplingNearest2d(nn::Ints{3, 3})(img), {1, 1, 3, 3});
        Variable bl = nn::UpsamplingBilinear2d(2.0)(img);          // align_corners = true
        printf("  UpsamplingBilinear2d first row: %.4f %.4f %.4f %.4f\n", at(bl, 0), at(bl, 1), at(bl, 2), at(bl, 3));
        check(near(at(bl, 1), 1.0 / 3, 1e-12) && near(at(bl, 15), 3.0, 1e-12), "bilinear with aligned corners");
        show("UpsamplingBilinear2d({3, 3})", nn::UpsamplingBilinear2d(nn::Ints{3, 3})(img), {1, 1, 3, 3});
    }

    // ------------------------------------------------------------------
    section("Losses (reduction = mean | sum | none)");
    {
        const double ln2 = std::log(2.0);
        Variable x(np::array({1.0, 2.0, 3.0})), y(np::array({1.0, 0.0, 5.0}));
        nn::L1Loss l1; nn::L1Loss l1s("sum"); nn::L1Loss l1n("none");
        show_loss("L1Loss |[0, 2, 2]|", l1, l1(x, y));
        check(near(at(l1(x, y), 0), 4.0 / 3) && near(at(l1s(x, y), 0), 4.0) &&
              l1n(x, y).shape() == std::vector<int>({3}), "L1Loss");
        nn::MSELoss mse;
        show_loss("MSELoss", mse, mse(x, y));
        check(near(at(mse(x, y), 0), 8.0 / 3), "MSELoss");
        nn::HuberLoss huber;                                       // delta 1: 0.5 d^2 below, d - 0.5 above
        check(near(at(huber(x, y), 0), 1.0), "HuberLoss");
        nn::SmoothL1Loss sl1, sl2("mean", 2.0);                    // = Huber / beta
        check(near(at(sl1(x, y), 0), 1.0) && near(at(sl2(x, y), 0), 2.0 / 3), "SmoothL1Loss");
        nn::SoftMarginLoss soft;                                   // log(1 + exp(-y x))
        check(near(at(soft(Variable(np::array({0.0})), Variable(np::array({1.0}))), 0), ln2), "SoftMarginLoss");

        // NLLLoss takes log-probabilities, CrossEntropyLoss takes logits
        Variable lp(TensorXd({-1.0, -2.0, -3.0, -4.0, -5.0, -6.0}, {2, 3}));
        TensorXd tg({0.0, 2.0}, {2});
        nn::NLLLoss nll;
        show_loss("NLLLoss", nll, nll(lp, tg));
        check(near(at(nll(lp, tg), 0), 3.5), "NLLLoss mean");
        nn::NLLLoss nllw(TensorXd({1.0, 1.0, 2.0}, {3}));          // class weights: weighted mean
        check(near(at(nllw(lp, tg), 0), 13.0 / 3), "NLLLoss class weights");
        nn::NLLLoss nlli(TensorXd(), 2);                           // ignore_index 2
        check(near(at(nlli(lp, tg), 0), 1.0), "NLLLoss ignore_index");
        Variable lp3(TensorXd({-1.0, -4.0, -2.0, -5.0, -3.0, -6.0}, {1, 3, 2}));   // (N, C, d): the same values
        nn::NLLLoss nlln(TensorXd(), -100, "none");
        check(near(at(nll(lp3, TensorXd({0.0, 2.0}, {1, 2})), 0), 3.5) &&
              nlln(lp3, TensorXd({0.0, 2.0}, {1, 2})).shape() == std::vector<int>({1, 2}), "NLLLoss on (N, C, d)");

        nn::CrossEntropyLoss ce;
        check(near(at(ce(Variable(np::zeros({2, 4})), TensorXd({1.0, 3.0}, {2})), 0), std::log(4.0)),
            "CrossEntropyLoss uniform = log C");
        Variable logits(randn({3, 4}));
        TensorXd cls({2.0, 0.0, 3.0}, {3}), onehot = np::zeros({3, 4});
        onehot.at(0, 2) = 1; onehot.at(1, 0) = 1; onehot.at(2, 3) = 1;
        double c_idx = at(ce(logits, cls), 0), c_prob = at(ce(logits, onehot), 0);
        printf("  CrossEntropyLoss: class targets %.6f, one-hot probability targets %.6f\n", c_idx, c_prob);
        check(near(c_idx, c_prob, 1e-12), "CrossEntropyLoss: indices = one-hot probabilities");
        check(near(c_idx, at(nll(ag::log_softmax(logits, -1), cls), 0), 1e-12),
            "CrossEntropyLoss = NLLLoss(log_softmax)");
        nn::CrossEntropyLoss smooth(TensorXd(), -100, "mean", 0.1);    // label smoothing
        check(at(smooth(logits, cls), 0) != c_idx, "label smoothing changes the loss");

        nn::BCELoss bce;
        check(near(at(bce(Variable(np::array({0.5})), Variable(np::array({1.0}))), 0), ln2), "BCELoss");
        nn::BCEWithLogitsLoss bcel, bpos(TensorXd(), "mean", np::array({3.0}));   // pos_weight 3
        check(near(at(bcel(Variable(np::array({0.0})), Variable(np::array({1.0}))), 0), ln2) &&
              near(at(bpos(Variable(np::array({0.0})), Variable(np::array({1.0}))), 0), 3 * ln2), "BCEWithLogitsLoss");

        Variable logq(TensorXd({std::log(0.5), std::log(0.5)}, {1, 2}));
        nn::KLDivLoss kl("batchmean"), kll("sum", true);           // log_target: the target is log-probabilities too
        check(near(at(kl(logq, Variable(TensorXd({1.0, 0.0}, {1, 2}))), 0), ln2) &&
              near(at(kll(logq, logq), 0), 0.0, 1e-12), "KLDivLoss");
        nn::PoissonNLLLoss pois, pfull(true, true);                // log_input; full adds Stirling's term
        check(near(at(pois(Variable(np::array({0.0})), Variable(np::array({1.0}))), 0), 1.0), "PoissonNLLLoss");
        check(near(at(pfull(Variable(np::array({ln2})), Variable(np::array({2.0}))), 0),
                   0.5 * std::log(4 * M_PI), 1e-12), "PoissonNLLLoss full");
        nn::GaussianNLLLoss gnll, gfull(true);
        Variable mu(np::array({1.0, 2.0})), var(np::array({1.0, 1.0}));
        check(near(at(gnll(mu, mu, var), 0), 0.0) &&
              near(at(gfull(mu, mu, var), 0), 0.5 * std::log(2 * M_PI), 1e-12), "GaussianNLLLoss");

        nn::MarginRankingLoss rank(0.5);                           // max(0, -y (a - b) + margin)
        Variable rk = rank(Variable(np::array({1.0})), Variable(np::array({2.0})), Variable(np::array({1.0})));
        check(near(at(rk, 0), 1.5), "MarginRankingLoss");
        nn::HingeEmbeddingLoss hinge;                              // x for y = 1, max(0, margin - x) for y = -1
        check(near(at(hinge(Variable(np::array({0.3, 0.3})), np::array({1.0, -1.0})), 0), 0.5), "HingeEmbeddingLoss");
        nn::CosineEmbeddingLoss cosl;
        Variable e1(TensorXd({1.0, 0.0}, {1, 2}));
        check(near(at(cosl(e1, e1, np::array({1.0})), 0), 0.0, 1e-7) &&
              near(at(cosl(e1, e1, np::array({-1.0})), 0), 1.0, 1e-7), "CosineEmbeddingLoss");
        Variable sc(TensorXd({0.1, 0.2, 0.4, 0.8}, {1, 4}));       // PyTorch's documentation examples
        nn::MultiMarginLoss mm;
        nn::MultiLabelMarginLoss mlm;
        printf("  MultiMarginLoss %.4f (0.325), MultiLabelMarginLoss %.4f (0.85)\n", at(mm(sc, np::array({3.0})), 0),
            at(mlm(sc, TensorXd({3.0, 0.0, -1.0, 1.0}, {1, 4})), 0));
        check(near(at(mm(sc, np::array({3.0})), 0), 0.325, 1e-12), "MultiMarginLoss");
        check(near(at(mlm(sc, TensorXd({3.0, 0.0, -1.0, 1.0}, {1, 4})), 0), 0.85, 1e-12), "MultiLabelMarginLoss");
        nn::MultiLabelSoftMarginLoss mls;
        check(near(at(mls(Variable(np::zeros({2, 3})), Variable(np::ones({2, 3}))), 0), ln2),
            "MultiLabelSoftMarginLoss");

        Variable anc(TensorXd({0.0, 0.0}, {1, 2})), pos(TensorXd({0.0, 1.0}, {1, 2}));
        Variable neg(TensorXd({0.0, 1.5}, {1, 2}));
        nn::TripletMarginLoss trip;                                // max(0, d(a, p) - d(a, n) + margin)
        check(near(at(trip(anc, pos, neg), 0), 0.5, 1e-5), "TripletMarginLoss");
        auto l1_distance = [](const Variable & p, const Variable & q) { return ag::sum(ag::abs(p - q), {-1}); };
        nn::TripletMarginWithDistanceLoss tdist(l1_distance, 0.2);
        Variable far(TensorXd({3.0, 0.0}, {1, 2}));
        check(near(at(tdist(anc, pos, far), 0), 0.0) && near(at(tdist(anc, pos, neg), 0), 0.0, 1e-12),
            "TripletMarginWithDistanceLoss");
        check(near(at(nn::TripletMarginWithDistanceLoss()(anc, pos, neg), 0), 0.5, 1e-5),
            "default distance = pairwise L2");

        // CTC with 2 steps, uniform probabilities, target "1": paths 11, 1-, -1 -> p = 3/4
        nn::CTCLoss ctc;                                           // blank 0
        Variable lpc(np::full({2, 1, 2}, std::log(0.5)));          // (T, N, C)
        Variable lc = ctc(lpc, TensorXd({1.0}, {1, 1}), {2}, {1});
        show_loss("CTCLoss", ctc, lc);
        check(near(at(lc, 0), -std::log(0.75), 1e-12), "CTCLoss value");
    }

    // ------------------------------------------------------------------
    section("nn::utils: parameter vectors, freezing, weight / spectral norm, padding, summary");
    {
        nn::Linear pl(3, 2);
        std::vector<Variable> params = pl.parameters();
        TensorXd vec = nn::utils::parameters_to_vector(params);
        printf("  parameters_to_vector: %zu values\n", vec.vec_data().size());
        check(vec.vec_data().size() == pl.num_parameters(), "parameters_to_vector size");
        nn::utils::vector_to_parameters(np::ones({8}), params);    // writes into the layer's own tensors
        Variable o = pl(Variable(TensorXd({1.0, 2.0, 3.0}, {1, 3})));
        check(near(at(o, 0), 7.0) && near(at(o, 1), 7.0), "vector_to_parameters (all ones: sum(x) + 1)");

        nn::utils::freeze(pl);
        size_t frozen = nn::utils::trainable_parameters(pl).size();
        nn::utils::unfreeze(pl);
        printf("  trainable tensors: frozen %zu, unfrozen %zu\n", frozen, nn::utils::trainable_parameters(pl).size());
        check(frozen == 0 && nn::utils::trainable_parameters(pl).size() == 2, "freeze / unfreeze");

        nn::Linear wl(3, 4);
        TensorXd w_before = wl.weight.value();
        nn::utils::weight_norm(wl);                                // weight = g * v / ||v||, per output unit
        check(np::allclose(wl.weight.value(), w_before, 1e-12, 1e-12), "weight_norm starts from the same weight");
        check(wl.find_parameter("weight_g")->shape() == std::vector<int>({1, 4}), "weight_g: one norm per output");
        wl.find_parameter("weight_g")->value() = np::full({1, 4}, 2.0);
        wl(Variable(randn({1, 3})));                               // the hook recomputes the weight
        TensorXd colnorm = np::sqrt(ag::sum(ag::square(wl.weight), {0}).value());
        printf("  weight_norm with g = 2: column norms %g %g %g %g\n", colnorm.vec_data()[0], colnorm.vec_data()[1],
            colnorm.vec_data()[2], colnorm.vec_data()[3]);
        check(near(colnorm.vec_data()[0], 2.0, 1e-12) && near(colnorm.vec_data()[3], 2.0, 1e-12),
            "weight_norm g sets the norms");

        nn::Linear sn(6, 4);
        nn::utils::spectral_norm(sn);                              // weight / sigma(weight), power iteration per call
        for (int i = 0 ; i < 30 ; i++) sn(Variable(randn({1, 6})));
        double sigma = np::linalg::svdvals(sn.weight.value()).vec_data()[0];
        printf("  spectral_norm: largest singular value %.6f\n", sigma);
        check(near(sigma, 1.0, 1e-6), "spectral_norm makes sigma = 1");
        nn::utils::SpectralState st{ np::ones({4, 1}), np::ones({6, 1}) };   // the u, v vectors it keeps per weight
        check(st.u.shape()[0] == 4 && st.v.shape()[0] == 6, "SpectralState holds u (rows) and v (cols)");

        std::vector<TensorXd> seqs = { randn({5, 2}), randn({2, 2}), randn({4, 2}) };
        TensorXd padded = nn::utils::pad_sequence(seqs, -1.0);     // (N, T_max, *), batch first
        printf("  pad_sequence: %s, padded value %g\n", shp(padded.shape()).c_str(), padded.vec_data()[(5 + 2) * 2]);
        check(padded.shape() == std::vector<int>({3, 5, 2}) && padded.vec_data()[(5 + 2) * 2] == -1.0 &&
              padded.vec_data()[5 * 2] == seqs[1].vec_data()[0], "pad_sequence");
        TensorXd pm = nn::utils::lengths_to_padding_mask({5, 2, 4});
        printf("  lengths_to_padding_mask({5, 2, 4}) row 1: %g %g %g %g %g\n",
            pm.at(1, 0), pm.at(1, 1), pm.at(1, 2), pm.at(1, 3), pm.at(1, 4));
        check(pm.shape() == std::vector<int>({3, 5}) && pm.at(1, 1) == 0 && pm.at(1, 2) == 1 &&
              pm.at(0, 4) == 0 && pm.at(2, 4) == 1, "lengths_to_padding_mask");
        check(nn::utils::lengths_to_padding_mask({2}, 4).at(0, 3) == 1, "lengths_to_padding_mask with T");

        nn::Sequential model;
        model.add<nn::Conv2d>(1, 4, 3, 1, 1).add<nn::BatchNorm2d>(4).add<nn::ReLU>()
             .add<nn::Flatten>().add<nn::Linear>(64, 3);
        nn::utils::freeze(*model.children()[1]);                   // freeze the BatchNorm
        std::string table = nn::utils::summary(model);
        printf("%s", table.c_str());
        check(table.find("Total parameters: 243, trainable: 235") != std::string::npos, "summary totals");
    }

    printf("\n%d/%d checks passed\n", checks - failed, checks);
    return failed ? 1 : 0;
}
