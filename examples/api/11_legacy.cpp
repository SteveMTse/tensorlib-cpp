/*
    API example: the legacy layer / network API (layers.hpp, functions.hpp, network.hpp).

    This is the original, CS231n-style API of the library. It is kept for compatibility only:
    tensorlib.hpp does not include it, and new code should use nn:: (layers and models, with
    automatic differentiation) and optim:: (optimizers) instead.

    The legacy API works on TensorXd with hand-written backward passes:
      - Layers::Forward::<op>(..., cache) computes an output and stores what the backward pass needs;
      - Layers::Backward::<op>(dout, ..., cache, dx, ...) returns the gradients;
      - Layer / FullyConnected / ReLU wrap them as objects, and Network collects their parameters;
      - Libs::numerical_gradient / numerical_gradient_array and Libs::rel_error check backward passes.
    Every backward pass below is checked against a central finite difference.

    Include the headers from one source file per program: functions.hpp defines non-inline functions.
*/
#include "tensorlib.hpp"

#include "functions.hpp"
#include "layers.hpp"
#include "network.hpp"
#include <cstdio>
#include <cmath>
#include <functional>
#include <random>
#include <string>

static int checks = 0, failed = 0;
static void check(bool ok, const char * what) {
    checks++;
    if (!ok) { failed++; printf("FAILED: %s\n", what); }
}
static void section(const char * s) { printf("\n=== %s ===\n", s); }

// Deterministic normal fill (TensorXd::randn draws from a shared generator inside an OpenMP loop).
static std::mt19937 rng(231);
static void fill_normal(TensorXd & t, double mean = 0.0, double sd = 1.0) {
    std::normal_distribution<double> nd(mean, sd);
    for (int i = 0; i < t.len(); i++) t.vec_data()[i] = nd(rng);
}
static double dot_all(TensorXd & a, TensorXd & b) {
    double s = 0;
    for (int i = 0; i < a.len(); i++) s += a.vec_data()[i] * b.vec_data()[i];
    return s;
}
static void report(const char * what, double err) { printf("  %-34s relative error %.2e\n", what, err); }

// The two-layer network of main.cpp: affine - relu - affine - softmax loss.
class TwoLayerNet : public Network {
    FullyConnected fc1, fc2;
    ReLU relu;

public:
    TwoLayerNet(int input_dim, int hidden_dim, int num_classes, double weight_scale = 1e-3)
        : Network({{"input_dim", input_dim}, {"hidden_dim", hidden_dim}, {"num_classes", num_classes},
                   {"weight_scale", weight_scale}})
    {
        // add_layer calls layer.init(hyper_params) and registers its parameters under "<name>-<layer id>"
        add_layer(fc1, {{"input_dim", input_dim}, {"output_dim", hidden_dim}, {"bias", true},
                        {"weight_scale", weight_scale}});
        add_layer(relu, {});
        add_layer(fc2, {{"input_dim", hidden_dim}, {"output_dim", num_classes}, {"bias", true},
                        {"weight_scale", weight_scale}});
    }

    // Forward pass, loss and backward pass; fills loss() and the gradients.
    void evaluate(TensorXd & x, TensorXd & y) override {
        fc1.forward(x);
        relu.forward(fc1.output());
        fc2.forward(relu.output());
        Loss::softmax(fc2.output(), y, this->_loss, this->dy);
        fc2.backward(dy);
        relu.backward(fc2.df());
        fc1.backward(relu.df());
    }

    TensorXd & scores() { return fc2.output(); }
};

int main() {
#ifdef _WIN32
    setvbuf(stdout, nullptr, _IONBF, 0);
#else
    setvbuf(stdout, nullptr, _IOLBF, 0);
#endif
    std::map<std::string, TensorXd> cache;   // filled by forward passes, read by backward passes

    // ------------------------------------------------------------------------------------------
    section("1. Libs::as_strided, col2im, col2im_inner (im2col and its adjoint)");
    {
        // as_strided: out(i0, i1, ...) = in.data[sum_k i_k * strides[k]]. Here: the four 3x3 windows of a
        // 5x5 matrix taken with step 2.
        TensorXd t(5, 5);
        t.arange(1, 26);
        TensorXd w = Libs::as_strided(t, {2, 2, 3, 3}, {10, 2, 5, 1});
        std::cout << "3x3 windows of a 5x5 matrix, step 2:\n" << w << "\n";
        check(w.shape() == std::vector<int>({2, 2, 3, 3}), "as_strided shape");
        check(w(0, 0, 0, 0) == 1 && w(0, 1, 0, 0) == 3 && w(1, 0, 0, 0) == 11 && w(1, 1, 2, 2) == 25,
            "as_strided window corners");
        // stride 0 repeats data
        TensorXd v(3);
        v.arange(1, 4);
        TensorXd rep = Libs::as_strided(v, {2, 3}, {0, 1});
        check(rep(1, 0) == 1 && rep(1, 2) == 3, "as_strided with stride 0 repeats rows");

        // col2im_inner scatters-and-adds columns (C, HH, WW, N, out_h, out_w) into a padded image.
        // With all-ones columns, each pixel receives the number of 2x2 windows that cover it.
        TensorXd cols(1, 2, 2, 1, 2, 2), img(1, 1, 3, 3);
        cols.ones();
        Libs::col2im_inner(cols, img, {1, 1, 3, 3}, {2, 2}, {2, 2}, {0, 0}, {1, 1});
        std::cout << "window counts of a 3x3 image, 2x2 kernel:\n" << img << "\n";
        check(img(0, 0, 0, 0) == 1 && img(0, 0, 0, 1) == 2 && img(0, 0, 1, 1) == 4 && img(0, 0, 2, 2) == 1,
            "col2im_inner window counts");

        // col2im is the adjoint of im2col: <im2col(x), c> == <x, col2im(c)>.
        // im2col here is the column matrix the convolution builds (cache "Conv_x_cols").
        for (int pad : {0, 1}) {
            for (int stride : {1, 2}) {
                TensorXd x(2, 2, 5, 5), k(3, 2, 3, 3), b(3);
                fill_normal(x);
                std::map<std::string, std::any> p = {{"stride", std::vector<int>{stride, stride}},
                    {"pad", std::vector<int>{pad, pad}}, {"perm", std::vector<int>{1, 0, 2, 3}},
                    {"axes", std::vector<int>{0, 2, 3}}};
                Layers::Forward::convolution(x, k, b, p, cache);
                TensorXd xc = cache["Conv_x_cols"];
                TensorXd c(xc.shape());
                fill_normal(c);
                double lhs = dot_all(xc, c);
                c.reshape(std::any_cast<std::vector<int>>(p["x_cols_shape"]));
                TensorXd back = Libs::col2im(c, x.shape(), {3, 3}, {pad, pad}, {stride, stride});
                double rhs = dot_all(x, back);
                printf("  col2im adjoint test pad %d stride %d: <im2col x, c> = %.10f, <x, col2im c> = %.10f\n",
                    pad, stride, lhs, rhs);
                check(back.shape() == x.shape() && std::abs(lhs - rhs) < 1e-9 * (1 + std::abs(lhs)),
                    "col2im is the adjoint of im2col");
            }
        }
    }

    // ------------------------------------------------------------------------------------------
    section("2. Libs::numerical_gradient, numerical_gradient_array, rel_error");
    {
        // f(X) = sum X^3 has gradient 3 X^2
        TensorXd X({1.0, -2.0, 0.5, 3.0}, {2, 2});
        std::function<double(TensorXd &)> f = [](TensorXd & t) { return (t * t * t).sum()(0); };
        TensorXd g = Libs::numerical_gradient(f, &X, 1e-5);
        TensorXd exact = X * X * 3.0;
        double e = Libs::rel_error(g, exact, 1e-8);
        report("numerical_gradient of sum(X^3)", e);
        check(e < 1e-8, "numerical_gradient");

        // numerical_gradient_array: gradient of <F(X), dF> for an array-valued F (F = 2X + X^2)
        TensorXd dF({1.0, 0.5, -1.0, 2.0}, {2, 2});
        std::function<TensorXd(TensorXd &)> F = [](TensorXd & t) { return t * 2.0 + t * t; };
        TensorXd ga = Libs::numerical_gradient_array(F, &X, &dF, 1e-5);
        TensorXd exact_a = dF * (X * 2.0 + 2.0);
        double ea = Libs::rel_error(ga, exact_a, 1e-8, true);   // verbose = true lists entries with error > 0.5
        report("numerical_gradient_array", ea);
        check(ea < 1e-8, "numerical_gradient_array");

        // rel_error = max_i |x_i - y_i| / max(tol, |x_i| + |y_i|)
        TensorXd a({1.0, 2.0}, {2}), b({1.0, 2.2}, {2});
        check(std::abs(Libs::rel_error(a, b, 1e-8) - 0.2 / 4.2) < 1e-12, "rel_error formula");
    }

    // ------------------------------------------------------------------------------------------
    section("3. Layers::Forward / Backward: affine and relu");
    {
        // affine: out = x.reshape(N, D) & w + b
        TensorXd x(4, 2, 3), w(6, 5), b(5), dout(4, 5);
        fill_normal(x); fill_normal(w); fill_normal(b); fill_normal(dout);
        TensorXd out = Layers::Forward::affine(x, w, b, cache);
        TensorXd xf = x; xf.reshape(4, 6);
        TensorXd ref = (xf & w) + b;
        check(out.shape() == std::vector<int>({4, 5}) && Libs::rel_error(out, ref, 1e-8) < 1e-12, "affine forward");
        check(x.shape() == std::vector<int>({4, 2, 3}), "affine restores the input shape");

        TensorXd dx, dw, db;
        Layers::Backward::affine(dout, cache, dx, dw, db);
        std::function<TensorXd(TensorXd &)> fx = [&](TensorXd & t) { return Layers::Forward::affine(t, w, b, cache); };
        std::function<TensorXd(TensorXd &)> fw = [&](TensorXd & t) { return Layers::Forward::affine(x, t, b, cache); };
        std::function<TensorXd(TensorXd &)> fb = [&](TensorXd & t) { return Layers::Forward::affine(x, w, t, cache); };
        TensorXd dx_num = Libs::numerical_gradient_array(fx, &x, &dout, 1e-5);
        TensorXd dw_num = Libs::numerical_gradient_array(fw, &w, &dout, 1e-5);
        TensorXd db_num = Libs::numerical_gradient_array(fb, &b, &dout, 1e-5);
        double ex = Libs::rel_error(dx, dx_num, 1e-8), ew = Libs::rel_error(dw, dw_num, 1e-8);
        double eb = Libs::rel_error(db, db_num, 1e-8);
        report("affine dx", ex); report("affine dw", ew); report("affine db", eb);
        check(ex < 1e-7 && ew < 1e-7 && eb < 1e-7, "affine backward");
        check(dx.shape() == x.shape() && dw.shape() == w.shape(), "affine gradient shapes");
        check(db.shape() == b.shape(), "affine db has the shape of b");

        // relu
        TensorXd r(3, 4), dr(3, 4), drx;
        fill_normal(r); fill_normal(dr);
        TensorXd ro = Layers::Forward::relu(r, cache);
        bool ok = true;
        for (int i = 0; i < r.len(); i++) ok = ok && ro.vec_data()[i] == std::max(0.0, r.vec_data()[i]);
        check(ok, "relu forward");
        Layers::Backward::relu(dr, cache, drx);
        std::function<TensorXd(TensorXd &)> fr = [&](TensorXd & t) { return Layers::Forward::relu(t, cache); };
        TensorXd drx_num = Libs::numerical_gradient_array(fr, &r, &dr, 1e-5);
        double er = Libs::rel_error(drx, drx_num, 1e-8);
        report("relu dx", er);
        check(er < 1e-7, "relu backward");
    }

    // ------------------------------------------------------------------------------------------
    section("4. Layers::Forward / Backward: convolution");
    {
        // Parameters: stride and pad per spatial axis; perm and axes are bookkeeping for the 2D case.
        std::map<std::string, std::any> p = {{"stride", std::vector<int>{2, 2}}, {"pad", std::vector<int>{1, 1}},
            {"perm", std::vector<int>{1, 0, 2, 3}}, {"axes", std::vector<int>{0, 2, 3}}};
        TensorXd x(2, 3, 4, 4), w(3, 3, 4, 4), b(3);
        x.linspace(-0.1, 0.5); w.linspace(-0.2, 0.3); b.linspace(-0.1, 0.2);
        // reference values (from main.cpp / the CS231n assignment)
        TensorXd true_out({-0.08759809, -0.10987781, -0.18387192, -0.2109216, 0.21027089, 0.21661097,
            0.22847626, 0.23004637, 0.50813986, 0.54309974, 0.64082444, 0.67101435,
            -0.98053589, -1.03143541, -1.19128892, -1.24695841, 0.69108355, 0.66880383,
            0.59480972, 0.56776003, 2.36270298, 2.36904306, 2.38090835, 2.38247847}, {2, 3, 2, 2});
        TensorXd out = Layers::Forward::convolution(x, w, b, p, cache);
        double e = Libs::rel_error(out, true_out, 1e-8);
        report("convolution forward vs reference", e);
        check(out.shape() == std::vector<int>({2, 3, 2, 2}) && e < 1e-6, "convolution forward");

        for (int stride : {1, 2}) {
            std::map<std::string, std::any> q = {{"stride", std::vector<int>{stride, stride}},
                {"pad", std::vector<int>{1, 1}}, {"perm", std::vector<int>{1, 0, 2, 3}},
                {"axes", std::vector<int>{0, 2, 3}}};
            int o = (5 + 2 - 3) / stride + 1;
            TensorXd cx(2, 3, 5, 5), cw(2, 3, 3, 3), cb(2), dout(2, 2, o, o), dx, dw, db;
            fill_normal(cx); fill_normal(cw); fill_normal(cb); fill_normal(dout);
            std::function<TensorXd(TensorXd &)> fx = [&](TensorXd & t) {
                return Layers::Forward::convolution(t, cw, cb, q, cache); };
            std::function<TensorXd(TensorXd &)> fw = [&](TensorXd & t) {
                return Layers::Forward::convolution(cx, t, cb, q, cache); };
            std::function<TensorXd(TensorXd &)> fb = [&](TensorXd & t) {
                return Layers::Forward::convolution(cx, cw, t, q, cache); };
            TensorXd dx_num = Libs::numerical_gradient_array(fx, &cx, &dout, 1e-5);
            TensorXd dw_num = Libs::numerical_gradient_array(fw, &cw, &dout, 1e-5);
            TensorXd db_num = Libs::numerical_gradient_array(fb, &cb, &dout, 1e-5);
            Layers::Forward::convolution(cx, cw, cb, q, cache);   // the backward pass reads this cache
            Layers::Backward::convolution(dout, q, cache, dx, dw, db);
            double ex = Libs::rel_error(dx, dx_num, 1e-8), ew = Libs::rel_error(dw, dw_num, 1e-8);
            double eb = Libs::rel_error(db, db_num, 1e-8);
            printf("  stride %d, pad 1:\n", stride);
            report("convolution dx", ex); report("convolution dw", ew); report("convolution db", eb);
            check(ex < 1e-6 && ew < 1e-6 && eb < 1e-6, "convolution backward");
        }
    }

    // ------------------------------------------------------------------------------------------
    section("5. Layers::Forward / Backward: max_pool and max_pool_reshape");
    {
        TensorXd true_out({-0.26315789, -0.24842105, -0.20421053, -0.18947368, -0.14526316, -0.13052632,
            -0.08631579, -0.07157895, -0.02736842, -0.01263158, 0.03157895, 0.04631579,
            0.09052632, 0.10526316, 0.14947368, 0.16421053, 0.20842105, 0.22315789,
            0.26736842, 0.28210526, 0.32631579, 0.34105263, 0.38526316, 0.4}, {2, 3, 2, 2});

        // max_pool (general, naive): dim, pool_shape, stride, and their 3D forms _pool_shape / _stride
        std::map<std::string, std::any> pp = {{"dim", 2}, {"pool_shape", std::vector<int>{2, 2}},
            {"_pool_shape", std::vector<int>{1, 2, 2}}, {"stride", std::vector<int>{2, 2}},
            {"_stride", std::vector<int>{0, 2, 2}}};
        TensorXd x(2, 3, 4, 4);
        x.linspace(-0.3, 0.4);
        TensorXd out = Layers::Forward::max_pool(x, pp, cache);
        double e = Libs::rel_error(out, true_out, 1e-8);
        report("max_pool forward vs reference", e);
        check(e < 1e-6, "max_pool forward");

        TensorXd mx(2, 2, 4, 4), dout(2, 2, 2, 2), dx;
        fill_normal(mx); fill_normal(dout);   // distinct values: no ties inside a window
        std::function<TensorXd(TensorXd &)> fm = [&](TensorXd & t) { return Layers::Forward::max_pool(t, pp, cache); };
        TensorXd dx_num = Libs::numerical_gradient_array(fm, &mx, &dout, 1e-5);
        Layers::Forward::max_pool(mx, pp, cache);
        Layers::Backward::max_pool(dout, pp, cache, dx);
        double eb = Libs::rel_error(dx, dx_num, 1e-8);
        report("max_pool dx", eb);
        check(eb < 1e-7, "max_pool backward");

        // max_pool_reshape: fast path for square windows with stride == window size
        std::map<std::string, std::any> pr = {{"pool_shape", std::vector<int>{2, 2}},
            {"stride", std::vector<int>{2, 2}}};
        TensorXd out2 = Layers::Forward::max_pool_reshape(x, pr, cache);
        double e2 = Libs::rel_error(out2, true_out, 1e-8);
        report("max_pool_reshape forward vs reference", e2);
        check(e2 < 1e-6, "max_pool_reshape forward");
        std::function<TensorXd(TensorXd &)> fr = [&](TensorXd & t) {
            return Layers::Forward::max_pool_reshape(t, pr, cache); };
        TensorXd dx2, dx2_num = Libs::numerical_gradient_array(fr, &mx, &dout, 1e-5);
        Layers::Forward::max_pool_reshape(mx, pr, cache);
        Layers::Backward::max_pool_reshape(dout, cache, dx2);
        double eb2 = Libs::rel_error(dx2, dx2_num, 1e-8);
        report("max_pool_reshape dx", eb2);
        check(eb2 < 1e-7, "max_pool_reshape backward");
    }

    // ------------------------------------------------------------------------------------------
    section("6. Layers::Forward / Backward: dropout");
    {
        // "p" is the probability of KEEPING a unit. The mask (cache "Dropout_mask") is 1/p where kept.
        TensorXd x(100, 100), dout(100, 100), dx;
        fill_normal(x, 10.0, 1.0); fill_normal(dout);
        std::map<std::string, std::any> p = {{"train_mode", true}, {"p", 0.7}, {"seed", 231}};
        TensorXd out = Layers::Forward::dropout(x, p, cache);
        TensorXd mask = cache["Dropout_mask"];
        int zeros = 0;
        bool consistent = true;
        for (int i = 0; i < x.len(); i++) {
            bool kept = out.vec_data()[i] != 0.0;
            zeros += !kept;
            consistent = consistent && kept == (mask.vec_data()[i] != 0.0);
        }
        double frac = zeros / (double)x.len();
        printf("  train mode, p = 0.7: fraction dropped %.4f, mean in %.4f, mean out %.4f\n", frac,
            x.mean()(0), out.mean()(0));
        check(std::abs(frac - 0.3) < 0.03, "dropout drops about 1 - p of the units");
        check(consistent, "dropout output and mask agree");
        Layers::Backward::dropout(dout, p, cache, dx);
        int k = 0;
        while (mask.vec_data()[k] == 0.0) k++;   // first kept unit
        printf("  kept units: out/x = %.4f, dx/dout = %.4f (both 1/p)\n",
            out.vec_data()[k] / x.vec_data()[k], dx.vec_data()[k] / dout.vec_data()[k]);
        check(std::abs(out.vec_data()[k] / x.vec_data()[k] - 1 / 0.7) < 1e-12
              && std::abs(dx.vec_data()[k] / dout.vec_data()[k] - 1 / 0.7) < 1e-12, "dropout scales by 1/p forward and backward");
        TensorXd out2 = Layers::Forward::dropout(x, p, cache);   // same seed, same mask
        check(Libs::rel_error(out2, out, 1e-8) == 0.0, "dropout: the same seed gives the same mask");

        // test mode: identity in both directions
        p["train_mode"] = false;
        TensorXd t_out = Layers::Forward::dropout(x, p, cache), t_dx;
        Layers::Backward::dropout(dout, p, cache, t_dx);
        check(Libs::rel_error(t_out, x, 1e-8) == 0.0 && Libs::rel_error(t_dx, dout, 1e-8) == 0.0,
            "dropout test mode is the identity");
    }

    // ------------------------------------------------------------------------------------------
    section("7. Layers::Forward / Backward: batchnorm");
    {
        int N = 8, D = 5;
        TensorXd x(N, D), gamma(D), beta(D), dout(N, D);
        fill_normal(x, 12.0, 5.0); fill_normal(gamma); fill_normal(beta); fill_normal(dout);
        TensorXd running_mean(D), running_var(D);
        running_mean.zeros(); running_var.zeros();
        std::map<std::string, std::any> p = {{"train_mode", true}, {"eps", 1e-5}, {"momentum", 0.9},
            {"running_mean", &running_mean}, {"running_var", &running_var}};

        TensorXd ones(D), zeros(D);
        ones.ones(); zeros.zeros();
        TensorXd y = Layers::Forward::batchnorm(x, ones, zeros, p, cache);   // gamma = 1, beta = 0
        TensorXd m = y.mean({0}), s = y.std({0});
        bool ok = true;
        for (int j = 0; j < D; j++) ok = ok && std::abs(m(j)) < 1e-10 && std::abs(s(j) - 1.0) < 1e-4;
        std::cout << "  per-feature mean after batchnorm: " << m << "  std: " << s << "\n";
        check(ok, "batchnorm normalizes each feature");
        TensorXd xm = x.mean({0});
        bool rm_ok = true;
        for (int j = 0; j < D; j++) rm_ok = rm_ok && std::abs(running_mean.vec_data()[j] - 0.1 * xm(j)) < 1e-10;
        check(rm_ok, "running_mean = momentum * running_mean + (1 - momentum) * batch mean");
        TensorXd xv = (x - x.mean({0}, true)).square().mean({0});
        bool rv_ok = true;
        for (int j = 0; j < D; j++) rv_ok = rv_ok && std::abs(running_var.vec_data()[j] - 0.1 * xv(j)) < 1e-9;
        check(rv_ok, "running_var = momentum * running_var + (1 - momentum) * batch variance");

        std::function<TensorXd(TensorXd &)> fx = [&](TensorXd & t) {
            return Layers::Forward::batchnorm(t, gamma, beta, p, cache); };
        std::function<TensorXd(TensorXd &)> fg = [&](TensorXd & t) {
            return Layers::Forward::batchnorm(x, t, beta, p, cache); };
        std::function<TensorXd(TensorXd &)> fb = [&](TensorXd & t) {
            return Layers::Forward::batchnorm(x, gamma, t, p, cache); };
        TensorXd dx_num = Libs::numerical_gradient_array(fx, &x, &dout, 1e-5);
        TensorXd dg_num = Libs::numerical_gradient_array(fg, &gamma, &dout, 1e-5);
        TensorXd db_num = Libs::numerical_gradient_array(fb, &beta, &dout, 1e-5);
        TensorXd dx, dgamma, dbeta;
        Layers::Forward::batchnorm(x, gamma, beta, p, cache);
        Layers::Backward::batchnorm(dout, p, cache, dx, dgamma, dbeta);
        double ex = Libs::rel_error(dx, dx_num, 1e-8), eg = Libs::rel_error(dgamma, dg_num, 1e-8);
        double eb = Libs::rel_error(dbeta, db_num, 1e-8);
        report("batchnorm dx", ex); report("batchnorm dgamma", eg); report("batchnorm dbeta", eb);
        check(ex < 1e-5 && eg < 1e-7 && eb < 1e-7, "batchnorm backward");

        // test mode (train_mode = false)
        p["train_mode"] = false;
        TensorXd x2(N, D);
        fill_normal(x2, -3.0, 2.0);
        TensorXd yt = Layers::Forward::batchnorm(x2, ones, zeros, p, cache);
        TensorXd yref = (x2 - running_mean) / (running_var + 1e-5).sqrt();
        check(Libs::rel_error(yt, yref, 1e-8) < 1e-12, "batchnorm test mode uses running_mean / running_var");
    }

    // ------------------------------------------------------------------------------------------
    section("8. Loss::softmax (softmax cross-entropy: loss and gradient)");
    {
        TensorXd s(3, 4), y({0.0, 3.0, 1.0}, {3}), ds;
        s.zeros();
        double loss = 0;
        Loss::softmax(s, y, loss, ds);   // all-zero scores: loss = log(C)
        check(std::abs(loss - std::log(4.0)) < 1e-12, "softmax loss of zero scores is log(C)");
        fill_normal(s);
        Loss::softmax(s, y, loss, ds);
        std::function<double(TensorXd &)> f = [&](TensorXd & t) {
            double l; TensorXd d; Loss::softmax(t, y, l, d); return l; };
        TensorXd ds_num = Libs::numerical_gradient(f, &s, 1e-5);
        double e = Libs::rel_error(ds, ds_num, 1e-8);
        printf("  loss %.6f\n", loss);
        report("softmax dscores", e);
        check(e < 1e-7, "softmax gradient");
    }

    // ------------------------------------------------------------------------------------------
    section("9. Layer, FullyConnected, ReLU objects");
    {
        // A FullyConnected layer is configured by a map of hyper-parameters (constructor or init()).
        std::map<std::string, std::any> hp = {{"input_dim", 6}, {"output_dim", 4}, {"bias", true},
            {"weight_scale", 0.1}};
        FullyConnected fc(hp);
        FullyConnected fc_late;
        fc_late.init(hp);   // the same, after default construction
        ReLU relu({});                  // an empty hyper-parameter map
        ReLU relu_late;
        relu_late.init({});
        std::cout << fc.info() << relu.info();
        check(fc.info().find("(Input Dim, Output Dim) = (6, 4)") != std::string::npos, "FullyConnected::info");
        check(relu.info().find("ReLU") != std::string::npos, "ReLU::info");

        // delegate() exposes the parameters and gradients to a container (this is what Network uses).
        std::map<std::string, TensorXd *> params, grads;
        std::vector<str_pair> names;
        fc.delegate(params, grads, names, 0);
        relu.delegate(params, grads, names, 1);
        check(params.size() == 2 && grads.size() == 4 && names.size() == 2, "delegate registers names");
        // with bias = false the bias stays zero: it is not handed to the optimizer
        FullyConnected fc_nb({{"input_dim", 6}, {"output_dim", 4}, {"bias", false}, {"weight_scale", 0.1}});
        std::map<std::string, TensorXd *> nb_params, nb_grads;
        std::vector<str_pair> nb_names;
        fc_nb.delegate(nb_params, nb_grads, nb_names, 0);
        check(nb_names.size() == 1 && nb_params["FC-b-0"]->sum().item() == 0.0, "FullyConnected bias = false");
        printf("  registered: %s / %s, %s / %s, gradients %zu\n", names[0].str1.c_str(), names[0].str2.c_str(),
            names[1].str1.c_str(), names[1].str2.c_str(), grads.size());
        double bsum = 0;
        for (double v : params["FC-b-0"]->vec_data()) bsum += std::abs(v);
        check(bsum == 0.0, "FullyConnected bias starts at zero");
        fill_normal(*params["FC-W-0"], 0.0, 0.5);
        fill_normal(*params["FC-b-0"]);
        fc.debug(false);   // debug(true) prints every parameter tensor

        // Forward / backward through base-class pointers: each layer reads the previous output()
        // and the next layer's df().
        std::vector<Layer *> stack = {&fc, &relu};
        TensorXd x(3, 6), dout(3, 4);
        fill_normal(x); fill_normal(dout);
        auto forward = [&](TensorXd & in) {
            stack[0]->forward(in);
            stack[1]->forward(stack[0]->output());
            return stack[1]->output();
        };
        TensorXd out = forward(x);
        stack[1]->backward(dout);
        stack[0]->backward(stack[1]->df());
        TensorXd dx = fc.df(), dw = *grads["FC-dw-0"], db = *grads["FC-db-0"];
        std::function<TensorXd(TensorXd &)> fx = [&](TensorXd & t) { return forward(t); };
        std::function<TensorXd(TensorXd &)> fw = [&](TensorXd &) { return forward(x); };
        TensorXd dx_num = Libs::numerical_gradient_array(fx, &x, &dout, 1e-5);
        TensorXd dw_num = Libs::numerical_gradient_array(fw, params["FC-W-0"], &dout, 1e-5);
        TensorXd db_num = Libs::numerical_gradient_array(fw, params["FC-b-0"], &dout, 1e-5);
        double ex = Libs::rel_error(dx, dx_num, 1e-8), ew = Libs::rel_error(dw, dw_num, 1e-8);
        double eb = Libs::rel_error(db, db_num, 1e-8);
        report("FullyConnected + ReLU dx", ex); report("FullyConnected dw", ew); report("FullyConnected db", eb);
        check(ex < 1e-7 && ew < 1e-7 && eb < 1e-7, "layer objects backward");
        check(out.shape() == std::vector<int>({3, 4}) && relu.df().shape() == dout.shape(), "layer shapes");

        // The base Layer does nothing: forward/backward/init/delegate are no-ops, info() is empty,
        // and df() returns output().
        Layer base;
        base.init({});
        base.forward(x);
        base.backward(dout);
        std::map<std::string, TensorXd *> p2, g2;
        std::vector<str_pair> n2;
        base.delegate(p2, g2, n2, 0);
        base.debug();
        check(base.info().empty() && p2.empty() && n2.empty() && &base.df() == &base.output(), "base Layer");
    }

    // ------------------------------------------------------------------------------------------
    section("10. Network: a two-layer net with numerical gradient checks (main.cpp)");
    {
        const int N = 3, D = 5, H = 50, C = 7;
        TwoLayerNet model(D, H, C, 1e-3);
        model.print();            // the info() of every layer
        model.params_print();     // shape of every parameter and gradient
        check(std::any_cast<int>(model.get_hyper_param("hidden_dim")) == H, "get_hyper_param");
        check(model.get_params_name().size() == 4 && model.get_grads_name().size() == 7, "parameter / gradient names");
        for (auto & n : model.get_params_grads_name()) printf("  parameter %-7s gradient %s\n", n.str1.c_str(),
            n.str2.c_str());

        // Deterministic parameters and inputs (the reference scores below come from the CS231n notebook).
        model.get_param("FC-W-0")->linspace(-0.7, 0.3);
        model.get_param("FC-W-2")->linspace(-0.3, 0.4);
        model.get_param("FC-b-0")->linspace(-0.1, 0.9);
        model.get_param("FC-b-2")->linspace(-0.9, 0.1);
        TensorXd x(N * D);
        x.linspace(-5.5, 4.5);
        x.reshape(D, N);
        x = x.transpose();
        TensorXd y({0.0, 5.0, 1.0}, {N});
        TensorXd true_scores({11.53165108, 12.2917344, 13.05181771, 13.81190102, 14.57198434, 15.33206765,
            16.09215096, 12.05769098, 12.74614105, 13.43459113, 14.1230412, 14.81149128, 15.49994135, 16.18839143,
            12.58373087, 13.20054771, 13.81736455, 14.43418138, 15.05099822, 15.66781506, 16.2846319}, {3, 7});
        model.evaluate(x, y);
        double es = Libs::rel_error(true_scores, model.scores(), 1e-8);
        printf("  loss %.8f\n", model.loss());
        report("scores vs reference", es);
        check(es < 1e-6, "network scores");
        TensorXd & dscores = model.grad_loss();   // d loss / d scores
        TensorXd row_sums = dscores.sum({1});
        check(dscores.shape() == std::vector<int>({N, C}) && std::abs(row_sums.vec_data()[0]) < 1e-12,
            "grad_loss rows sum to 0");

        // check every parameter gradient with numerical_gradient
        std::function<double(TensorXd &)> f = [&](TensorXd &) { model.evaluate(x, y); return model.loss(); };
        for (auto & n : model.get_params_grads_name()) {
            TensorXd num = Libs::numerical_gradient(f, model.get_param(n.str1), 1e-5);
            model.evaluate(x, y);   // restore the analytic gradients at the unperturbed parameters
            double e = Libs::rel_error(num, *model.get_grad(n.str2), 1e-8);
            report((n.str2 + " (" + n.str1 + ")").c_str(), e);
            check(e < 1e-6, "network parameter gradient");
        }

        // a few steps of plain gradient descent
        double first = model.loss();
        for (int step = 0; step < 50; step++) {
            model.evaluate(x, y);
            for (auto & n : model.get_params_grads_name()) {
                std::vector<double> & pv = model.get_param(n.str1)->vec_data();
                std::vector<double> & gv = model.get_grad(n.str2)->vec_data();
                for (size_t i = 0; i < pv.size(); i++) pv[i] -= 0.05 * gv[i];
            }
        }
        model.evaluate(x, y);
        printf("  gradient descent: loss %.6f -> %.6f\n", first, model.loss());
        check(model.loss() < 0.5 * first, "gradient descent lowers the loss");

        // The base Network::evaluate does nothing; subclasses override it.
        Network empty({{"name", std::string("empty")}});
        empty.evaluate(x, y);
        check(empty.loss() == 0.0 && empty.get_params_name().empty(), "base Network");
    }

    printf("\n%d/%d checks passed\n", checks - failed, checks);
    return failed ? 1 : 0;
}
