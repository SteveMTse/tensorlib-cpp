/*
    API example: GPU tensors (device.hpp), the GPU backend switches (cuda_backend.hpp) and
    the float32 package (float32.hpp).

    tensorlib::cuda::DeviceTensor keeps its data in GPU memory when a GPU backend is compiled
    in (-DTENSORLIB_CUDA / -DTENSORLIB_HIP / -DTENSORLIB_METAL) and finds a device; otherwise
    in host memory, where the same operations run on the CPU. Every section below computes
    the same values with the host classes (Variable, nn::, optim::, np) and compares them, so
    the program checks the same numbers with and without a GPU.

    Build without a GPU:   g++ -std=c++20 -O1 -fopenmp -I . examples/api/09_device.cpp
    Build with CUDA:       add -DTENSORLIB_CUDA and link tensorlib_gpu.lib (cuda_backend.cu), cudart, cublas
    TENSORLIB_BACKEND=cpu in the environment makes a GPU build use the CPU.
*/
#include "tensorlib.hpp"
#include "float32.hpp"   // section 13: the f32:: namespace (float32 autodiff, layers and optimizers)
#include <cstdio>
#include <cmath>
#include <functional>
#include <memory>
#include <sstream>
#include <type_traits>

namespace cu = tensorlib::cuda;
using cu::DeviceTensor;
using cu::Dtype;

static int checks = 0, failed = 0;
static void check(bool ok, const char * what) { checks++; if (!ok) { failed++; printf("FAILED: %s\n", what); } }
static void section(const char * s) { printf("\n=== %s ===\n", s); }

// deterministic test data: values in [-0.9, 0.9], or in [0.2, 1.7] when positive
static TensorXd make(const std::vector<int> & shape, double phase, bool positive = false) {
    size_t n = 1; for (int d : shape) n *= (size_t)d;
    std::vector<double> v(n);
    for (size_t i = 0 ; i < n ; i++) {
        const double s = std::sin(0.7 * (double)i + phase);
        v[i] = positive ? 0.2 + 1.5 * (0.5 + 0.5 * s) : 0.9 * s;
    }
    return TensorXd(std::move(v), shape);
}
// largest |a - b| relative to the size of the values (1e300 if the sizes differ)
template <class T>
static double rel_diff(const Tensor<T> & a, const Tensor<T> & b) {
    const auto & x = a.vec_data(); const auto & y = b.vec_data();
    if (x.size() != y.size()) return 1e300;
    double d = 0, m = 0;
    for (size_t i = 0 ; i < x.size() ; i++) {
        d = std::max(d, std::fabs((double)x[i] - (double)y[i]));
        m = std::max(m, std::fabs((double)y[i]));
    }
    return d / (1.0 + m);
}
// the same values with another shape
static TensorXd reshaped(const TensorXd & t, const std::vector<int> & shape) { return TensorXd(t.vec_data(), shape); }
static TensorXd filled(const std::vector<int> & shape, double v) {
    size_t n = 1; for (int d : shape) n *= (size_t)d;
    return TensorXd(std::vector<double>(n, v), shape);
}
static bool close(const TensorXd & a, const TensorXd & b, double tol = 1e-9) { return rel_diff(a, b) <= tol; }
static bool closef(const TensorXf & a, const TensorXf & b, double tol = 1e-5) { return rel_diff(a, b) <= tol; }
static std::string shape_str(const std::vector<int> & s) {
    std::string r = "(";
    for (size_t i = 0 ; i < s.size() ; i++) r += (i ? "," : "") + std::to_string(s[i]);
    return r + ")";
}
// one parameter step of a training loop, the same on the device and on the host
static DeviceTensor dev_loss(const DeviceTensor & X, const DeviceTensor & W, const DeviceTensor & Y) {
    return cu::mse_loss(cu::matmul(X, W), Y);
}
static Variable host_loss(const TensorXd & X, const Variable & W, const TensorXd & Y) {
    return ag::mse_loss(ag::matmul(Variable(X), W), Variable(Y));
}

// A user-defined device layer: override forward (and parameters, if it has any).
struct Scale : cu::nn::Module {
    DeviceTensor s;
    explicit Scale(double v) { s = DeviceTensor::full({1}, v).requires_grad_(); }
    DeviceTensor forward(const DeviceTensor & x) override { return x * s; }
    std::vector<DeviceTensor> parameters() override { return { s }; }
};

int main() {
#ifdef _WIN32
    setvbuf(stdout, nullptr, _IONBF, 0);
#else
    setvbuf(stdout, nullptr, _IOLBF, 0);
#endif
    ag::manual_seed(7);       // host initialization (nn::Linear weights)
    cu::manual_seed(7);       // device random numbers (rand, randn, dropout)

    // ------------------------------------------------------------------
    section("1. Backend: which device is used (cuda_backend.hpp)");
    // is_available(): a GPU backend is compiled in and found a device. enabled(): new
    // DeviceTensors and host products may use it. default_gpu() = both.
    const bool gpu = cu::is_available();
    printf("is_available %d, device_count %d, device_name \"%s\", enabled %d, default_gpu %d\n",
           (int)gpu, cu::device_count(), cu::device_name().c_str(), (int)cu::enabled(), (int)cu::default_gpu());
    check(gpu ? cu::device_count() >= 1 : cu::device_count() == 0, "device_count matches is_available");
    check(cu::default_gpu() == (gpu && cu::enabled()), "default_gpu = is_available && enabled");
    {
        cu::set_enabled(false);                          // new tensors stay in host memory
        DeviceTensor h = DeviceTensor::zeros({2, 2});
        check(!cu::enabled() && !cu::default_gpu() && !h.on_gpu() && h.device() == "cpu", "set_enabled(false): host memory");
        cu::set_enabled(true);
        DeviceTensor d = DeviceTensor::zeros({2, 2});
        check(d.on_gpu() == gpu, "set_enabled(true): on the GPU when there is one");
        printf("with set_enabled(false): %s;  with set_enabled(true): %s\n", h.device().c_str(), d.device().c_str());
    }
    // Offloading host matrix products (CUDA / ROCm builds): products of TensorXd with
    // M*N*K >= min_flops() run through cuBLAS; offloaded_calls() counts them.
    {
        const long old = cu::min_flops();
        cu::set_min_flops(1 << 12);
        const long before = cu::offloaded_calls();
        TensorXd A = make({32, 32}, 0.1), B = make({32, 32}, 0.2);
        TensorXd C = A & B;                              // 32*32*32 = 32768 multiply-adds
        const long after = cu::offloaded_calls();
        TensorXd ref(32, 32);                            // the same product as plain loops
        for (int i = 0 ; i < 32 ; i++) for (int j = 0 ; j < 32 ; j++) {
            double s = 0; for (int k = 0 ; k < 32 ; k++) s += A.at(i, k) * B.at(k, j);
            ref.at(i, j) = s;
        }
        printf("min_flops %ld -> %ld, offloaded calls for one product: %ld\n", old, cu::min_flops(), after - before);
#if defined(TENSORLIB_CUDA) || defined(TENSORLIB_HIP)
        check(cu::min_flops() == (1 << 12), "set_min_flops / min_flops");
        check(gpu ? after == before + 1 : after == before, "offloaded_calls counts GPU products");
#else
        check(cu::min_flops() == 0 && after == 0, "no offload without a GPU backend");
#endif
        check(close(C, ref, 1e-12), "offloaded product = CPU product");
        cu::set_min_flops(old);
    }
    // How float32 DeviceTensor products run (CUDA only; elsewhere they stay fp32)
    printf("matmul precisions: %s %s %s, current %s\n", cu::matmul_precision_name(cu::MatmulPrecision::fp32),
           cu::matmul_precision_name(cu::MatmulPrecision::tf32), cu::matmul_precision_name(cu::MatmulPrecision::bf16),
           cu::matmul_precision_name(cu::matmul_precision()));
    check(std::string(cu::matmul_precision_name(cu::MatmulPrecision::bf16)) == "bf16", "matmul_precision_name");
    check(cu::matmul_precision() == cu::MatmulPrecision::fp32, "default matmul precision is fp32");

    // ------------------------------------------------------------------
    section("2. Creating DeviceTensors and copying them back");
    // default element type and placement of new tensors
    check(cu::default_dtype() == Dtype::f64, "default_dtype is float64");
    const TensorXd A = make({2, 3}, 0.3);
    DeviceTensor a = DeviceTensor::from(A);                       // host -> device (default place, float64)
    check(close(a.to_host(), A, 0) && a.on_gpu() == cu::default_gpu(), "from(TensorXd) / to_host round trip");
    DeviceTensor av = DeviceTensor::from(std::vector<double>{1, 2, 3, 4, 5, 6}, {3, 2});   // from values + shape
    check(av.item() == 1.0 && av.shape() == std::vector<int>({3, 2}), "from(vector, shape), item");
    DeviceTensor af = DeviceTensor::from(A.astype<float>());     // a TensorXf gives a float32 tensor
    check(af.dtype() == Dtype::f32 && closef(af.to_host_f32(), A.astype<float>(), 0), "from(TensorXf) / to_host_f32");
    DeviceTensor ah = DeviceTensor::from(A, false);               // explicitly in host memory
    check(!ah.on_gpu() && ah.device() == "cpu", "from(t, on_gpu = false)");
    std::cout << "a = " << a << "\n";                                     // prints the values, the device and the dtype

    DeviceTensor z0(std::vector<int>{2, 3});                      // the constructor makes zeros
    DeviceTensor z = DeviceTensor::zeros({2, 3}), o = DeviceTensor::ones({2, 3}), f = DeviceTensor::full({2, 3}, 2.5);
    check(cu::sum(z0).item() == 0 && cu::sum(z).item() == 0 && cu::sum(o).item() == 6 && cu::sum(f).item() == 15,
          "DeviceTensor(shape), zeros, ones, full");
    check(cu::sum(a.zeros_like()).item() == 0 && cu::sum(a.ones_like()).item() == 6 && a.ones_like().dtype() == a.dtype(),
          "zeros_like / ones_like");
    // empty: uninitialized memory on a given backend (here the backend of `a`), then filled
    DeviceTensor e = DeviceTensor::empty({4}, a.be(), Dtype::f64);
    e.fill_(3.0);
    check(cu::sum(e).item() == 12.0 && e.on_gpu() == a.on_gpu(), "empty + fill_");

    // random numbers are generated on the device; manual_seed makes them reproducible
    cu::manual_seed(42);
    TensorXd r1 = DeviceTensor::rand({1000}).to_host();
    TensorXd n1 = DeviceTensor::randn({1000}).to_host();
    cu::manual_seed(42);
    TensorXd r2 = DeviceTensor::rand({1000}).to_host();
    TensorXd n2 = DeviceTensor::random({1000}, true, a.be(), Dtype::f64).to_host();   // randn on a chosen backend
    double rmin = 1, rmax = 0, nmean = 0, nvar = 0;
    for (double v : r1.vec_data()) { rmin = std::min(rmin, v); rmax = std::max(rmax, v); }
    for (double v : n1.vec_data()) nmean += v / 1000;
    for (double v : n1.vec_data()) nvar += (v - nmean) * (v - nmean) / 1000;
    printf("rand in [%.4f, %.4f], randn mean %.3f variance %.3f\n", rmin, rmax, nmean, nvar);
    check(rmin >= 0 && rmax < 1 && std::fabs(nmean) < 0.15 && std::fabs(nvar - 1) < 0.2, "rand / randn distributions");
    check(close(r1, r2, 0) && close(n1, n2, 0), "manual_seed: same seed, same numbers");

    // info
    printf("a: shape %s, dim %d, size %zu, bytes %zu, dtype %s, device %s, on_gpu %d, defined %d\n",
           shape_str(a.shape()).c_str(), a.dim(), a.size(), a.bytes(), cu::dtype_name(a.dtype()),
           a.device().c_str(), (int)a.on_gpu(), (int)a.defined());
    check(a.dim() == 2 && a.size() == 6 && a.bytes() == 48 && af.bytes() == 24, "dim / size / bytes");
    check(!DeviceTensor().defined(), "a default DeviceTensor is undefined");

    // transfers between devices and dtypes
    DeviceTensor ac = a.cpu();                                    // a copy in host memory (itself if already there)
    DeviceTensor ag_ = ac.gpu();                                  // a copy on the GPU (itself if there is no GPU)
    check(!ac.on_gpu() && ag_.on_gpu() == gpu && close(ag_.to_host(), A, 0), "cpu() / gpu()");
    check(ac.data()[1] == A.vec_data()[1], "data(): host pointer of a float64 host tensor");
    DeviceTensor a32 = a.to(Dtype::f32);                          // a float32 copy
    check(a32.dtype() == Dtype::f32 && a.to(Dtype::f64).same_storage(a), "to(Dtype); to the same dtype is a no-op");
    check(close(a32.to_host(), A, 1e-7), "float32 copy keeps the values to float32 precision");

    // copies, views and in-place updates
    DeviceTensor c = a.clone();                                   // new memory
    DeviceTensor d = a.detach();                                  // the same memory, no autodiff history
    DeviceTensor rs = a.reshape({3, -1});                         // the same memory, new shape (-1 is inferred)
    DeviceTensor fl = DeviceTensor::zeros({2, 3, 4}).flatten();   // (2, 12): flatten from dim 1 by default
    check(!c.same_storage(a) && d.same_storage(a) && rs.same_storage(a), "clone / detach / reshape storage");
    check(rs.shape() == std::vector<int>({3, 2}) && fl.shape() == std::vector<int>({2, 12}) &&
          DeviceTensor::zeros({2, 3, 4}).flatten(0).shape() == std::vector<int>({24}), "reshape / flatten shapes");
    c.fill_(0.0);
    check(close(a.to_host(), A, 0), "a clone is independent");
    c.copy_(a);                                                   // copy values in place
    check(close(c.to_host(), A, 0), "copy_ from the same device");
    DeviceTensor hc = DeviceTensor::zeros({2, 3}, false);
    hc.copy_(a);                                                  // also across devices and dtypes
    check(close(hc.to_host(), A, 0), "copy_ across devices");

    // ------------------------------------------------------------------
    section("3. Element-wise operations and their gradients (against Variable)");
    {
        const TensorXd X = make({3, 4}, 0.3), P = make({3, 4}, 0.5, true), Wt = make({3, 4}, 1.1);
        struct Case { const char * name; bool positive;
                      std::function<DeviceTensor(const DeviceTensor &)> dev; std::function<Variable(const Variable &)> host; };
        // The same expression on both types: unqualified calls find cu::exp for a DeviceTensor
        // and ag::exp for a Variable (argument-dependent lookup).
#define SAME_OP(name, positive, expr) \
        Case{ name, positive, [](const DeviceTensor & x) { return expr; }, [](const Variable & x) { return expr; } }
        std::vector<Case> cases = {
            SAME_OP("exp", false, exp(x)), SAME_OP("log", true, log(x)), SAME_OP("sqrt", true, sqrt(x)),
            SAME_OP("tanh", false, tanh(x)), SAME_OP("sigmoid", false, sigmoid(x)), SAME_OP("relu", false, relu(x)),
            SAME_OP("gelu", false, gelu(x)), SAME_OP("silu", false, silu(x)), SAME_OP("abs", false, abs(x)),
            SAME_OP("square", false, square(x)), SAME_OP("sin", false, sin(x)), SAME_OP("cos", false, cos(x)),
            SAME_OP("pow(x, 3)", false, pow(x, 3.0)), SAME_OP("-x", false, -x),
            SAME_OP("x + 2", false, x + 2.0), SAME_OP("2 + x", false, 2.0 + x),
            SAME_OP("x - 1.5", false, x - 1.5), SAME_OP("1.5 - x", false, 1.5 - x),
            SAME_OP("x * 3", false, x * 3.0), SAME_OP("3 * x", false, 3.0 * x),
            SAME_OP("x / 4", false, x / 4.0), SAME_OP("2 / x", true, 2.0 / x),
            // the same calls, qualified
            Case{ "cu::exp", false, [](const DeviceTensor & x) { return cu::exp(x); },
                                      [](const Variable & x) { return ag::exp(x); } },
        };
#undef SAME_OP
        int ok = 0;
        for (auto & cs : cases) {
            const TensorXd & in = cs.positive ? P : X;
            DeviceTensor x = DeviceTensor::from(in).requires_grad_();
            DeviceTensor y = cs.dev(x);
            cu::sum(y * DeviceTensor::from(Wt)).backward();          // weighted sum: a non-trivial gradient
            Variable xv(in, true);
            Variable yv = cs.host(xv);
            ag::sum(yv * Variable(Wt)).backward();
            const bool good = close(y.to_host(), yv.value()) && close(x.grad().to_host(), xv.grad());
            ok += good;
            if (!good) printf("  mismatch in %s\n", cs.name);
            check(good, cs.name);
        }
        printf("%d of %zu unary / scalar operations match Variable in value and gradient\n", ok, cases.size());

        // binary operations with broadcasting: (3, 4) op (4); the gradient of b is summed back to (4)
        const TensorXd Pa = make({3, 4}, 0.2, true), Pb = make({4}, 2.0, true);
        struct Case2 { const char * name;
                       std::function<DeviceTensor(const DeviceTensor &, const DeviceTensor &)> dev;
                       std::function<Variable(const Variable &, const Variable &)> host; };
#define SAME_OP2(name, expr) \
        Case2{ name, [](const DeviceTensor & p, const DeviceTensor & q) { return expr; }, \
                     [](const Variable & p, const Variable & q) { return expr; } }
        std::vector<Case2> cases2 = {
            SAME_OP2("a + b", p + q), SAME_OP2("a - b", p - q), SAME_OP2("a * b", p * q), SAME_OP2("a / b", p / q),
            SAME_OP2("maximum", maximum(p, q)), SAME_OP2("minimum", minimum(p, q)),
            // pow(a, b) on the device against exp(b log a) on the host (a > 0)
            Case2{ "pow(a, b)", [](const DeviceTensor & p, const DeviceTensor & q) { return cu::pow(p, q); },
                                [](const Variable & p, const Variable & q) { return ag::exp(q * ag::log(p)); } },
        };
#undef SAME_OP2
        for (auto & cs : cases2) {
            DeviceTensor p = DeviceTensor::from(Pa).requires_grad_(), q = DeviceTensor::from(Pb).requires_grad_();
            DeviceTensor y = cs.dev(p, q);
            cu::sum(y * DeviceTensor::from(Wt)).backward();
            Variable pv(Pa, true), qv(Pb, true);
            Variable yv = cs.host(pv, qv);
            ag::sum(yv * Variable(Wt)).backward();
            check(y.shape() == std::vector<int>({3, 4}) && q.grad().shape() == std::vector<int>({4}), "broadcast shapes");
            check(close(y.to_host(), yv.value()) && close(p.grad().to_host(), pv.grad()) &&
                  close(q.grad().to_host(), qv.grad()), cs.name);
        }
        // compound assignment (records the operation like a = a op b)
        DeviceTensor u = DeviceTensor::from(X);
        u += DeviceTensor::from(P); u -= DeviceTensor::ones({4}); u *= DeviceTensor::from(Wt); u *= 0.5;
        check(close(u.to_host(), (X + P - 1.0) * Wt * 0.5), "+= -= *= with tensors and *= with a scalar");
    }

    // ------------------------------------------------------------------
    section("4. Reductions and softmax (against Variable)");
    {
        const TensorXd X = make({2, 3, 4}, 0.4);
        auto run = [&](const char * name, auto dev, auto host) {
            DeviceTensor x = DeviceTensor::from(X).requires_grad_();
            DeviceTensor y = dev(x);
            // weight the output so every element gets a different gradient
            DeviceTensor w = DeviceTensor::from(make(y.shape(), 1.3));
            cu::sum(y * w).backward();
            Variable xv(X, true);
            Variable yv = host(xv);
            ag::sum(yv * Variable(reshaped(make(y.shape(), 1.3), yv.value().shape()))).backward();
            const bool good = close(reshaped(y.to_host(), yv.value().shape()), yv.value()) &&
                              close(x.grad().to_host(), xv.grad());
            printf("  %-28s -> %-9s %s\n", name, shape_str(y.shape()).c_str(), good ? "ok" : "MISMATCH");
            check(good, name);
        };
        run("sum()", [](const DeviceTensor & x) { return cu::sum(x); }, [](const Variable & x) { return ag::sum(x); });
        run("sum(x, 1)", [](const DeviceTensor & x) { return cu::sum(x, 1); },
            [](const Variable & x) { return ag::sum(x, std::vector<int>{1}); });
        run("sum(x, {0, 2}, keepdim)", [](const DeviceTensor & x) { return cu::sum(x, std::vector<int>{0, 2}, true); },
            [](const Variable & x) { return ag::sum(x, std::vector<int>{0, 2}, true); });
        run("mean()", [](const DeviceTensor & x) { return cu::mean(x); }, [](const Variable & x) { return ag::mean(x); });
        run("mean(x, -1, keepdim)", [](const DeviceTensor & x) { return cu::mean(x, -1, true); },
            [](const Variable & x) { return ag::mean(x, std::vector<int>{-1}, true); });
        run("mean(x, {0, 1})", [](const DeviceTensor & x) { return cu::mean(x, std::vector<int>{0, 1}); },
            [](const Variable & x) { return ag::mean(x, std::vector<int>{0, 1}); });
        run("max(x, -1)", [](const DeviceTensor & x) { return cu::max(x, -1); },
            [](const Variable & x) { return ag::max(x, std::vector<int>{-1}); });
        run("min(x, -1, keepdim)", [](const DeviceTensor & x) { return cu::min(x, -1, true); },
            [](const Variable & x) { return ag::min(x, std::vector<int>{-1}, true); });
        run("max()", [](const DeviceTensor & x) { return cu::max(x); }, [](const Variable & x) { return ag::max(x); });
        run("min()", [](const DeviceTensor & x) { return cu::min(x); }, [](const Variable & x) { return ag::min(x); });
        run("softmax(x, -1)", [](const DeviceTensor & x) { return cu::softmax(x, -1); },
            [](const Variable & x) { return ag::softmax(x, -1); });
        run("softmax(x, log = true)", [](const DeviceTensor & x) { return cu::softmax(x, true); },
            [](const Variable & x) { return ag::log_softmax(x, -1); });
        run("log_softmax(x)", [](const DeviceTensor & x) { return cu::log_softmax(x); },
            [](const Variable & x) { return ag::log_softmax(x, -1); });
        DeviceTensor sm = cu::softmax(DeviceTensor::from(X), -1);
        check(close(cu::sum(sm, -1).to_host(), filled({2, 3}, 1.0), 1e-12), "softmax rows sum to 1");
    }

    // ------------------------------------------------------------------
    section("5. Matrix products and transpose (against Variable)");
    {
        const TensorXd A2 = make({4, 5}, 0.1), B2 = make({5, 3}, 0.6);
        const TensorXd A3 = make({2, 4, 5}, 0.2), B3 = make({2, 5, 3}, 0.7);
        auto run = [&](const char * name, const TensorXd & Ah, const TensorXd & Bh) {
            DeviceTensor x = DeviceTensor::from(Ah).requires_grad_(), w = DeviceTensor::from(Bh).requires_grad_();
            DeviceTensor y = cu::matmul(x, w);
            cu::sum(cu::square(y)).backward();
            Variable xv(Ah, true), wv(Bh, true);
            Variable yv = ag::matmul(xv, wv);
            ag::sum(ag::square(yv)).backward();
            const bool good = close(y.to_host(), yv.value()) && close(x.grad().to_host(), xv.grad()) &&
                              close(w.grad().to_host(), wv.grad());
            printf("  %-34s %s x %s -> %s %s\n", name, shape_str(Ah.shape()).c_str(), shape_str(Bh.shape()).c_str(),
                   shape_str(y.shape()).c_str(), good ? "ok" : "MISMATCH");
            check(good, name);
        };
        run("matrix x matrix", A2, B2);
        run("batch x matrix (one big GEMM)", A3, B2);
        run("batch x batch (equal batch dims)", A3, B3);
        // transpose swaps the last two axes; its gradient is the transpose back
        DeviceTensor x = DeviceTensor::from(A3).requires_grad_();
        DeviceTensor t = cu::transpose(x);
        cu::sum(t * DeviceTensor::from(make({2, 5, 4}, 0.8))).backward();
        Variable xv(A3, true);
        ag::sum(ag::mT(xv) * Variable(make({2, 5, 4}, 0.8))).backward();
        check(t.shape() == std::vector<int>({2, 5, 4}) && close(t.to_host(), ag::mT(Variable(A3)).value()) &&
              close(x.grad().to_host(), xv.grad()), "transpose and its gradient");
    }

    // ------------------------------------------------------------------
    section("6. Losses and layer functions (against Variable)");
    {
        const TensorXd L = make({4, 3}, 0.25), T = make({4, 3}, 0.75);
        const std::vector<int> labels{2, 0, 1, 2};
        // mse_loss
        DeviceTensor p = DeviceTensor::from(L).requires_grad_();
        DeviceTensor mse = cu::mse_loss(p, DeviceTensor::from(T));
        mse.backward();
        Variable pv(L, true);
        Variable msev = ag::mse_loss(pv, Variable(T));
        msev.backward();
        printf("mse_loss %.6f (Variable %.6f)\n", mse.item(), msev.value().item());
        check(std::fabs(mse.item() - msev.value().item()) < 1e-12 && close(p.grad().to_host(), pv.grad()), "mse_loss");
        // one_hot: rows of a (N, C) matrix, in the place and dtype of `like`
        DeviceTensor oh = cu::one_hot(labels, 3, p);
        check(oh.shape() == std::vector<int>({4, 3}) && oh.to_host().at(0, 2) == 1 && cu::sum(oh).item() == 4 &&
              oh.on_gpu() == p.on_gpu(), "one_hot");
        // cross_entropy with class labels
        DeviceTensor lg = DeviceTensor::from(L).requires_grad_();
        DeviceTensor ce = cu::cross_entropy(lg, labels);
        ce.backward();
        Variable lv(L, true);
        Variable cev = ag::cross_entropy(lv, labels);
        cev.backward();
        printf("cross_entropy %.6f (Variable %.6f)\n", ce.item(), cev.value().item());
        check(std::fabs(ce.item() - cev.value().item()) < 1e-12 && close(lg.grad().to_host(), lv.grad()), "cross_entropy(labels)");
        // cross_entropy with target probabilities: a one-hot target gives the same loss
        DeviceTensor ce2 = cu::cross_entropy(DeviceTensor::from(L), cu::one_hot(labels, 3, p));
        check(std::fabs(ce2.item() - ce.item()) < 1e-12, "cross_entropy(probabilities) with one-hot targets");
        DeviceTensor soft = cu::softmax(DeviceTensor::from(T), -1);   // soft targets
        Variable cesoft = -ag::sum(ag::log_softmax(Variable(L), -1) * Variable(soft.to_host())) * 0.25;
        check(std::fabs(cu::cross_entropy(DeviceTensor::from(L), soft).item() - cesoft.value().item()) < 1e-12,
              "cross_entropy with soft targets");

        // linear: x W + b with W (in, out), like nn::Linear
        const TensorXd Xl = make({4, 5}, 0.15), Wl = make({5, 3}, 0.45), bl = make({3}, 0.95);
        DeviceTensor y1 = cu::linear(DeviceTensor::from(Xl), DeviceTensor::from(Wl), DeviceTensor::from(bl));
        DeviceTensor y0 = cu::linear(DeviceTensor::from(Xl), DeviceTensor::from(Wl));   // no bias
        check(close(y1.to_host(), (Xl & Wl) + bl) && close(y0.to_host(), Xl & Wl), "linear with and without bias");

        // layer_norm over the last axis, with and without gamma / beta
        const TensorXd g = make({5}, 0.5, true), b = make({5}, 1.5);
        DeviceTensor xd = DeviceTensor::from(Xl).requires_grad_();
        DeviceTensor gd = DeviceTensor::from(g).requires_grad_(), bd = DeviceTensor::from(b).requires_grad_();
        DeviceTensor ln = cu::layer_norm(xd, gd, bd, 1e-5);
        cu::sum(ln * DeviceTensor::from(make({4, 5}, 2.2))).backward();
        Variable xv(Xl, true), gv(g, true), bv(b, true);
        Variable lnv = ag::layer_norm(xv, 1, &gv, &bv, 1e-5);
        ag::sum(lnv * Variable(make({4, 5}, 2.2))).backward();
        check(close(ln.to_host(), lnv.value()) && close(xd.grad().to_host(), xv.grad()) &&
              close(gd.grad().to_host(), gv.grad()) && close(bd.grad().to_host(), bv.grad()), "layer_norm and its gradients");
        DeviceTensor ln0 = cu::layer_norm(DeviceTensor::from(Xl));
        check(close(cu::mean(ln0, -1).to_host(), filled({4}, 0.0), 1e-12), "layer_norm without affine: zero-mean rows");

        // dropout: zeroes elements with probability p and scales the rest by 1 / (1 - p)
        DeviceTensor ones = DeviceTensor::ones({100, 100});
        TensorXd dr = cu::dropout(ones, 0.25).to_host();
        int zeros = 0; bool scaled = true;
        for (double v : dr.vec_data()) { if (v == 0) zeros++; else scaled = scaled && std::fabs(v - 1.0 / 0.75) < 1e-12; }
        printf("dropout(p = 0.25): %.3f of the elements are zero\n", zeros / 10000.0);
        check(scaled && std::fabs(zeros / 10000.0 - 0.25) < 0.03, "dropout zeroes ~p and rescales");
        check(cu::dropout(ones, 0.25, false).same_storage(ones) && cu::dropout(ones, 0.0).same_storage(ones),
              "dropout in eval mode / with p = 0 is the identity");
    }

    // ------------------------------------------------------------------
    section("7. Autodiff: leaves, retained gradients, set_grad, backward options");
    {
        DeviceTensor x = DeviceTensor::from(make({3}, 0.3));
        check(!x.requires_grad() && x.is_leaf(), "a new tensor is a leaf without grad");
        x.requires_grad_();                                         // a parameter: gradients are kept
        DeviceTensor h = cu::square(x);
        h.retain_grad();                                            // also keep the gradient of an intermediate
        DeviceTensor y = cu::sum(h * 3.0);
        check(h.requires_grad() && !h.is_leaf(), "results of operations are non-leaves");
        y.backward(DeviceTensor(), true);                           // default seed (ones), keep the graph
        TensorXd gx = x.grad().to_host(), gh = h.grad().to_host();
        check(close(gx, x.to_host() * 6.0) && close(gh, filled({3}, 3.0)), "dy/dx = 6x, dy/dh = 3 (retain_grad)");
        y.backward();                                               // a second backward on the kept graph: gradients add up
        check(close(x.grad().to_host(), gx * 2.0), "gradients accumulate over backward calls");
        x.zero_grad();                                              // drops the gradient (like set_to_none)
        check(!x.grad().defined(), "zero_grad drops the gradient");
        // backward of a non-scalar output with an explicit seed
        DeviceTensor v = cu::sin(x);
        v.backward(DeviceTensor::from(std::vector<double>{1, 0, 2}, {3}));
        TensorXd xh = x.to_host();
        check(close(x.grad().to_host(), TensorXd({std::cos(xh.vec_data()[0]), 0.0, 2 * std::cos(xh.vec_data()[2])}, {3})),
              "backward(grad_output)");
        // set_grad writes a gradient directly (e.g. gradients computed elsewhere)
        x.set_grad(DeviceTensor::full({3}, 0.5));
        check(close(x.grad().to_host(), filled({3}, 0.5)), "set_grad");
        // detach / NoGrad stop recording
        DeviceTensor dt = (x * 2.0).detach();
        {
            ag::NoGrad no_grad;                                     // nothing inside is recorded
            DeviceTensor q = x * 2.0;
            check(!q.requires_grad(), "NoGrad: no history");
        }
        check(!dt.requires_grad() && dt.is_leaf(), "detach: no history");
        x.requires_grad_(false);
        check(!x.requires_grad(), "requires_grad_(false)");
        // clone and reshape are differentiable
        DeviceTensor w = DeviceTensor::from(make({2, 3}, 0.6)).requires_grad_();
        cu::sum(cu::square(w.clone().reshape({3, 2}))).backward();
        check(close(w.grad().to_host(), w.to_host() * 2.0), "clone + reshape pass gradients through");
    }

    // ------------------------------------------------------------------
    section("8. float32 tensors and matrix-product precision");
    {
        const TensorXd X = make({8, 16}, 0.2), Wm = make({16, 4}, 0.4);
        // float32 on request: per tensor, or for every new tensor with set_default_dtype
        cu::set_default_dtype(Dtype::f32);
        DeviceTensor x = DeviceTensor::from(X), w = DeviceTensor::from(Wm).requires_grad_();
        check(cu::default_dtype() == Dtype::f32 && x.dtype() == Dtype::f32 && x.bytes() == 8 * 16 * 4, "set_default_dtype(f32)");
        DeviceTensor y = cu::tanh(cu::matmul(x, w));
        cu::sum(y).backward();
        Variable wv(Wm, true);
        Variable yv = ag::tanh(ag::matmul(Variable(X), wv));
        ag::sum(yv).backward();
        check(close(y.to_host(), yv.value(), 1e-5) && close(w.grad().to_host(), wv.grad(), 1e-5), "float32 values and gradients");
        check(closef(y.to_host_f32(), yv.value().astype<float>(), 1e-5), "to_host_f32");
        cu::set_default_dtype(Dtype::f64);

        // reduced-precision float32 products (tensor cores on NVIDIA GPUs)
        const TensorXd Am = make({64, 64}, 0.1), Bm = make({64, 64}, 0.3);
        const TensorXd ref = Am.astype<float>().astype<double>() & Bm.astype<float>().astype<double>();
        DeviceTensor a32 = DeviceTensor::from(Am, cu::default_gpu(), Dtype::f32);
        DeviceTensor b32 = DeviceTensor::from(Bm, cu::default_gpu(), Dtype::f32);
        const cu::MatmulPrecision precs[] = { cu::MatmulPrecision::fp32, cu::MatmulPrecision::tf32, cu::MatmulPrecision::bf16 };
        const double tols[] = { 1e-5, 5e-3, 3e-2 };
        for (int i = 0 ; i < 3 ; i++) {
            cu::set_matmul_precision(precs[i]);
            const double err = rel_diff(cu::matmul(a32, b32).to_host(), ref);
            printf("  float32 matmul with %s: relative error %.2e\n", cu::matmul_precision_name(cu::matmul_precision()), err);
            check(err < tols[i], "matmul precision error bound");
#if defined(TENSORLIB_CUDA) || defined(TENSORLIB_HIP)
            check(cu::matmul_precision() == precs[i], "set_matmul_precision / matmul_precision");
#endif
        }
        cu::set_matmul_precision(cu::MatmulPrecision::fp32);
        // float64 products are never affected by the setting
        check(close(cu::matmul(DeviceTensor::from(Am), DeviceTensor::from(Bm)).to_host(), Am & Bm, 1e-12),
              "float64 products are exact");
    }

    // ------------------------------------------------------------------
    section("9. GPU memory: caching allocator statistics");
    {
        cu::synchronize();                                          // wait for queued GPU work (no-op on the CPU)
        check(cu::caching(), "caching is on by default");
        cu::MemoryStats s0 = cu::memory_stats();
        size_t big_bytes = 0;
        {
            DeviceTensor big = DeviceTensor::zeros({256, 256});    // 512 KiB in float64
            big_bytes = big.bytes();
            cu::MemoryStats s1 = cu::memory_stats();
            printf("with a 512 KiB tensor: allocated %zu, reserved %zu, peak %zu, allocations %lld, cache hits %lld\n",
                   s1.allocated, s1.reserved, s1.peak_allocated, s1.allocations, s1.cache_hits);
            if (big.on_gpu()) check(s1.allocated >= s0.allocated + big_bytes && s1.peak_allocated >= s1.allocated,
                                    "allocated counts live tensors");
            else check(s1.allocated == 0 && s1.reserved == 0, "host memory is not tracked");
        }
        cu::MemoryStats s2 = cu::memory_stats();
        if (cu::default_gpu()) {
            check(s2.allocated == s0.allocated && s2.reserved >= s2.allocated + big_bytes, "a freed block stays cached (reserved)");
            { DeviceTensor again = DeviceTensor::zeros({256, 256}); }
            check(cu::memory_stats().cache_hits > s2.cache_hits, "the next tensor of that size reuses the cached block");
            cu::empty_cache();                                      // give cached blocks back to the device
            cu::MemoryStats s3 = cu::memory_stats();
            check(s3.reserved == s3.allocated, "empty_cache: reserved = allocated");
            cu::reset_peak_memory_stats();
            check(cu::memory_stats().peak_allocated == s3.allocated, "reset_peak_memory_stats");
            cu::set_caching(false);                                 // allocate and free every time
            const long long frees = cu::memory_stats().device_frees;
            { DeviceTensor t = DeviceTensor::zeros({1000}); }
            check(!cu::caching() && cu::memory_stats().device_frees == frees + 1, "set_caching(false): blocks go straight back");
            cu::set_caching(true);
            printf("device allocs %lld, device frees %lld\n", cu::memory_stats().device_allocs, cu::memory_stats().device_frees);
        } else {
            cu::empty_cache(); cu::reset_peak_memory_stats();       // harmless without a GPU
            cu::set_caching(false); check(!cu::caching(), "set_caching(false)");
            cu::set_caching(true);
            check(s2.allocated == 0 && cu::memory_stats().reserved == 0, "no GPU: empty statistics");
        }
        check(cu::caching(), "set_caching(true)");
    }

    // ------------------------------------------------------------------
    section("10. cu::nn layers, built by hand");
    {
        cu::nn::Sequential seq;
        seq.add<cu::nn::Flatten>()                                  // (N, 2, 3) -> (N, 6)
           .add<cu::nn::Linear>(6, 8)                               // weights like nn::Linear (kaiming uniform)
           .add<cu::nn::LayerNorm>(8)
           .add<cu::nn::ReLU>()
           .add(std::make_shared<cu::nn::Dropout>(0.5))             // add(shared_ptr<Module>)
           .add<cu::nn::Linear>(8, 4, false)                        // no bias
           .add<cu::nn::GELU>().add<cu::nn::SiLU>().add<cu::nn::Tanh>().add<cu::nn::Sigmoid>()
           .add<cu::nn::Identity>()
           .add<Scale>(2.0);                                        // a user-defined module
        printf("Sequential with %zu layers, %zu parameter tensors\n", seq.size(), seq.parameters().size());
        // Linear 2 + LayerNorm 2 + Linear (no bias) 1 + Scale 1
        check(seq.size() == 12 && seq.parameters().size() == 6, "size / parameters");
        check(seq[1].parameters().size() == 2 && seq.is_training(), "operator[] and training mode");
        DeviceTensor x = DeviceTensor::from(make({5, 2, 3}, 0.35));
        seq.eval();                                                 // dropout off (eval() = train(false), for every layer)
        check(!seq.is_training() && !seq[4].is_training(), "eval reaches every layer");
        DeviceTensor y1 = seq(x), y2 = seq.forward(x), y3 = seq.operator()(x);
        check(y1.shape() == std::vector<int>({5, 4}) && close(y1.to_host(), y2.to_host(), 0) &&
              close(y1.to_host(), y3.to_host(), 0),
              "eval: forward is deterministic");
        seq.train();
        DeviceTensor y4 = seq(x);
        check(seq.is_training() && !close(y4.to_host(), y1.to_host(), 1e-6), "train: dropout is active");
        // gradients reach every parameter; zero_grad drops them
        cu::sum(y4).backward();
        int with_grad = 0; for (auto & p : seq.parameters()) with_grad += p.grad().defined();
        check(with_grad == 6, "backward fills every parameter's gradient");
        seq.zero_grad();
        with_grad = 0; for (auto & p : seq.parameters()) with_grad += p.grad().defined();
        check(with_grad == 0, "Module::zero_grad");

        // the device layers against the host layers with the same weights
        ::nn::Linear hl(6, 3);
        ::nn::LayerNorm hn(3);
        cu::nn::Linear dl(hl);                                      // from a host layer
        cu::nn::LayerNorm dn(hn);
        cu::nn::Linear dl2(6, 3, true, false, Dtype::f64);          // a new one, in host memory
        cu::nn::LayerNorm dn2(6, 1e-5, false);         // normalizes rows of 6
        cu::nn::Dropout dd(0.3);
        cu::nn::Flatten df(0);                                      // flatten everything
        const TensorXd Xh = make({4, 6}, 0.55);
        DeviceTensor yd = dn(dl(DeviceTensor::from(Xh)));
        Variable yh = hn(hl(Variable(Xh)));
        check(close(yd.to_host(), yh.value()), "cu::nn::Linear / LayerNorm match nn::Linear / LayerNorm");
        check(dl.parameters().size() == 2 && dn.parameters().size() == 2 &&
              !dl2.weight.on_gpu() && !dn2.weight.on_gpu() &&
              dd.p == 0.3 && df(DeviceTensor::from(Xh)).shape() == std::vector<int>({24}), "layer constructors");
        check(close(dl2(DeviceTensor::from(Xh, false)).to_host(), (Xh & dl2.weight.to_host()) + dl2.bias.to_host()) &&
              close(dn2.forward(DeviceTensor::from(Xh, false)).to_host(),
                    cu::layer_norm(DeviceTensor::from(Xh)).to_host()),
              "Linear / LayerNorm forward");
        cu::nn::Identity id;
        check(id.forward(x).same_storage(x) && cu::nn::Flatten().forward(x).shape() == std::vector<int>({5, 6}), "Identity / Flatten");
        dd.eval();
        check(dd.forward(x).same_storage(x), "Dropout::forward in eval mode");
    }

    // ------------------------------------------------------------------
    section("11. Moving host models to the device and back (to_device / copy_to_host)");
    {
        ag::manual_seed(11);
        ::nn::Sequential host;
        host.add<::nn::Flatten>().add<::nn::Linear>(6, 8).add<::nn::LayerNorm>(8).add<::nn::ReLU>()
            .add<::nn::Dropout>(0.1).add<::nn::Linear>(8, 8).add<::nn::GELU>().add<::nn::SiLU>()
            .add<::nn::Identity>().add<::nn::Linear>(8, 3).add<::nn::Tanh>().add<::nn::Sigmoid>();
        host.eval();
        auto model = cu::nn::to_device(host);                       // the same weights, on the GPU (if any)
        const TensorXd X = make({6, 2, 3}, 0.45);
        const std::vector<int> labels{0, 1, 2, 0, 1, 2};
        DeviceTensor dx = DeviceTensor::from(X);
        check(close((*model)(dx).to_host(), host(Variable(X)).value()), "to_device: same outputs as the host model");
        check(!model->is_training() && model->parameters().size() == host.parameters().size(), "training mode and parameters copied");
        // train on the device, then copy the weights back
        model->train();
        cu::optim::AdamW opt(model->parameters(), 1e-2);
        double first = 0, last = 0;
        for (int step = 0 ; step < 20 ; step++) {
            DeviceTensor loss = cu::cross_entropy((*model)(dx), labels);
            opt.zero_grad(); loss.backward(); opt.step();
            if (step == 0) first = loss.item();
            last = loss.item();
        }
        printf("device training: cross-entropy %.4f -> %.4f in %d AdamW steps\n", first, last, opt.steps());
        check(last < first && opt.steps() == 20, "the device model trains");
        model->eval(); host.eval();
        cu::nn::copy_to_host(*model, host);                         // trained weights back into the host model
        check(close((*model)(dx).to_host(), host(Variable(X)).value()), "copy_to_host: host model = device model");
        // a float32 device copy on the host CPU backend
        auto m32 = cu::nn::to_device(host, false, Dtype::f32);
        check(close((*m32)(DeviceTensor::from(X, false, Dtype::f32)).to_host(), host(Variable(X)).value(), 1e-5),
              "to_device(model, on_gpu = false, f32)");
    }

    // ------------------------------------------------------------------
    section("12. cu::optim: SGD, Adam, AdamW against optim:: (same start, same steps)");
    {
        const TensorXd X = make({8, 4}, 0.15), Y = make({8, 2}, 0.65), W0 = make({4, 2}, 1.05);
        DeviceTensor dX = DeviceTensor::from(X), dY = DeviceTensor::from(Y);
        auto compare = [&](const char * name, auto make_dev, auto make_host) {
            DeviceTensor W = DeviceTensor::from(W0).requires_grad_();
            Variable Wh(W0, true);
            std::unique_ptr<cu::optim::Optimizer> od = make_dev(std::vector<DeviceTensor>{ W });   // through the base class
            std::unique_ptr<optim::Optimizer> oh = make_host(std::vector<Variable>{ Wh });
            for (int step = 0 ; step < 5 ; step++) {
                od->zero_grad(); dev_loss(dX, W, dY).backward(); od->step();
                oh->zero_grad(); host_loss(X, Wh, Y).backward(); oh->step();
            }
            const double err = rel_diff(W.to_host(), Wh.value());
            printf("  %-40s after %d steps: lr %.3g, weights differ by %.1e\n", name, od->steps(), od->lr, err);
            check(err < 1e-9 && od->steps() == 5, name);
        };
        compare("SGD(lr 0.1)",
            [](std::vector<DeviceTensor> p) { return std::make_unique<cu::optim::SGD>(p, 0.1); },
            [](std::vector<Variable> p) { return std::make_unique<optim::SGD>(p, 0.1); });
        compare("SGD(momentum, dampening, decay, Nesterov)",
            [](std::vector<DeviceTensor> p) { return std::make_unique<cu::optim::SGD>(p, 0.1, 0.9, 0.0, 0.01, true); },
            [](std::vector<Variable> p) { return std::make_unique<optim::SGD>(p, 0.1, 0.9, 0.0, 0.01, true); });
        compare("SGD(momentum 0.9, dampening 0.1)",
            [](std::vector<DeviceTensor> p) { return std::make_unique<cu::optim::SGD>(p, 0.05, 0.9, 0.1); },
            [](std::vector<Variable> p) { return std::make_unique<optim::SGD>(p, 0.05, 0.9, 0.1); });
        compare("Adam(lr 0.05)",
            [](std::vector<DeviceTensor> p) { return std::make_unique<cu::optim::Adam>(p, 0.05); },
            [](std::vector<Variable> p) { return std::make_unique<optim::Adam>(p, 0.05); });
        compare("Adam(L2 decay 0.01, AMSGrad)",
            [](std::vector<DeviceTensor> p) {
                return std::make_unique<cu::optim::Adam>(p, 0.05, 0.9, 0.999, 1e-8, 0.01, true); },
            [](std::vector<Variable> p) { return std::make_unique<optim::Adam>(p, 0.05, 0.9, 0.999, 1e-8, 0.01, true); });
        compare("AdamW(decoupled decay 0.01)",
            [](std::vector<DeviceTensor> p) { return std::make_unique<cu::optim::AdamW>(p, 0.05); },
            [](std::vector<Variable> p) { return std::make_unique<optim::AdamW>(p, 0.05); });
        // the concrete classes, with their public hyperparameters
        DeviceTensor W = DeviceTensor::from(W0).requires_grad_();
        cu::optim::SGD sgd({ W }, 0.1, 0.5);
        cu::optim::Adam adam({ W }, 1e-3);
        cu::optim::AdamW adamw({ W }, 1e-3);
        check(sgd.momentum == 0.5 && adam.beta2 == 0.999 && adamw.weight_decay == 0.01 && !adam.amsgrad,
              "optimizer hyperparameters");
        dev_loss(dX, W, dY).backward();
        sgd.step();                                                 // SGD::step
        adam.step();                                                // Adam::step (AdamW uses it with decoupled decay)
        check(sgd.steps() == 1 && adam.steps() == 1 && adamw.steps() == 0, "steps()");
    }

    // ------------------------------------------------------------------
    section("13. float32.hpp: f32::Variable, f32::nn, f32::optim (TUTORIAL.md section 7)");
    {
        static_assert(std::is_same_v<f32::TensorXd, TensorXf>, "inside f32, TensorXd is float32");
        // the two-spirals-style toy problem: 2 inputs, 2 classes
        TensorXd XX = make({16, 2}, 0.3);
        std::vector<int> yy(16);
        for (int i = 0 ; i < 16 ; i++) yy[i] = XX.at(i, 0) * XX.at(i, 1) > 0 ? 1 : 0;
        ag::manual_seed(3);
        f32::nn::Sequential m32;                                    // float32 weights
        m32.add(std::make_shared<f32::nn::Linear>(2, 16));
        m32.add(std::make_shared<f32::nn::ReLU>());
        m32.add(std::make_shared<f32::nn::Linear>(16, 2));
        f32::optim::Adam opt(m32.parameters(), 0.01f);
        f32::TensorXd X32 = XX.astype<float>();                     // float32 inputs
        float first = 0, last = 0;
        for (int step = 0 ; step < 100 ; step++) {
            opt.zero_grad();
            f32::Variable loss = f32::ag::cross_entropy(m32(f32::Variable(X32)), yy);
            loss.backward();                                        // float32 gradients
            opt.step();
            if (step == 0) first = loss.value().item();
            last = loss.value().item();
        }
        printf("float32 training: cross-entropy %.4f -> %.4f\n", first, last);
        check(last < first, "the float32 model trains");

        ::nn::Sequential m64;                                       // the same model in float64
        m64.add(std::make_shared<::nn::Linear>(2, 16));
        m64.add(std::make_shared<::nn::ReLU>());
        m64.add(std::make_shared<::nn::Linear>(16, 2));
        f32::nn::utils::copy_parameters(m64, m32);                  // float32 -> float64, by name
        f32::TensorXd out32 = m32(f32::Variable(X32)).value();
        TensorXd out64 = m64(Variable(XX)).value();
        check(close(out64, out32.astype<double>(), 1e-5), "copy_parameters(float64 <- float32): same outputs");
        // and back: change the float64 model, copy into the float32 one
        for (auto & p : m64.parameters()) { Variable q = p; q.value() = q.value() * 0.5; }
        nn::utils::copy_parameters(m32, m64);                       // float64 -> float32 (also as nn::utils::)
        check(close(m64(Variable(XX)).value(), m32(f32::Variable(X32)).value().astype<double>(), 1e-5),
              "copy_parameters(float32 <- float64)");
        // the float64 model on the device in float32 gives the float32 model's numbers
        auto dev = cu::nn::to_device(m64, cu::default_gpu(), Dtype::f32);
        check(closef((*dev)(DeviceTensor::from(X32)).to_host_f32(), m32(f32::Variable(X32)).value(), 1e-5),
              "DeviceTensor float32 model = f32:: model");
        // a mismatch in strict mode is reported
        ::nn::Sequential other; other.add(std::make_shared<::nn::Linear>(2, 3));
        bool threw = false;
        try { f32::nn::utils::copy_parameters(m32, other); } catch (const std::invalid_argument &) { threw = true; }
        check(threw, "copy_parameters: architectures must match");
    }

    printf("\n%d/%d checks passed\n", checks - failed, checks);
    return failed ? 1 : 0;
}
