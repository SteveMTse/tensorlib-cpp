/*
    API example: Double / ScalarVariable (scalar.hpp) -- scalar forward-mode automatic differentiation.

    A Double is one number that carries its partial derivatives with respect to every "leaf"
    (a value marked with set_variable(true)). Every operator and math function applies the chain
    rule, so any expression built from Doubles knows its full gradient. This program uses every
    method of ScalarVariable and every free function in VariableMath and VariableMath::Loss, and
    checks each value and derivative against a closed form or a central finite difference.

    Build:  g++ -std=c++20 -O1 -fopenmp -I . examples/api/04_double.cpp -o double
*/
#include "tensorlib.hpp"   // includes scalar.hpp (through variable.hpp)
#include <cstdio>
#include <cmath>
#include <functional>
#include <limits>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

static int checks = 0, failed = 0;
static void check(bool ok, const char * what) {
    checks++;
    if (!ok) { failed++; printf("FAILED: %s\n", what); }
}
static void check(bool ok, const std::string & what) { check(ok, what.c_str()); }
static bool approx(double a, double b, double tol = 1e-9) { return std::abs(a - b) <= tol * (1.0 + std::abs(b)); }
static void section(const char * s) { printf("\n=== %s ===\n", s); }

static const double PI = std::acos(-1.0);

// A new leaf: a value we differentiate with respect to.
static Double leaf(double v) { Double x = v; x.set_variable(true); return x; }
static std::vector<Double> leaves(const std::vector<double> & v) {
    std::vector<Double> out;
    for (double d : v) out.push_back(leaf(d));
    return out;
}
// Plain constants (no gradient): used to evaluate f at perturbed points.
static std::vector<Double> consts(const std::vector<double> & v) { return std::vector<Double>(v.begin(), v.end()); }

using VecFn = std::function<Double(const std::vector<Double> &)>;

// Largest relative difference between the forward-mode gradient of f at x0 and a central
// finite difference of f's value.
static double fd_error(const VecFn & f, const std::vector<double> & x0, double h = 1e-6) {
    std::vector<Double> x = leaves(x0);
    Double y = f(x);
    double worst = 0.0;
    for (size_t i = 0; i < x0.size(); i++) {
        std::vector<double> xp = x0, xm = x0;
        xp[i] += h; xm[i] -= h;
        double num = (f(consts(xp)).val() - f(consts(xm)).val()) / (2 * h);
        worst = std::max(worst, std::abs(num - y.grad(x[i])) / std::max(1.0, std::abs(num)));
    }
    return worst;
}

static double sigm(double x) { return 1.0 / (1.0 + std::exp(-x)); }
static double softplus_d(double x) { return std::log1p(std::exp(x)); }

struct Unary {
    const char * name;
    double x0;
    std::function<Double(const Double &)> method;    // x.name()
    std::function<Double(const Double &)> free_fn;   // VariableMath::name(x)
    std::function<double(double)> f, df;             // closed forms of the value and the derivative
};

int main() {
#ifdef _WIN32
    setvbuf(stdout, nullptr, _IONBF, 0);
#else
    setvbuf(stdout, nullptr, _IOLBF, 0);
#endif

    // ------------------------------------------------------------------------------------------
    section("1. ScalarVariable and Double: leaves, values, gradient vectors");
    // Double is ScalarVariable<double, +inf, 0.0, 1.0>; ScalarVariable can be instantiated for other types.
    static_assert(std::is_same_v<Double, ScalarVariable<double, std::numeric_limits<double>::infinity(), 0.0, 1.0>>);
    check(Double::infinity == std::numeric_limits<double>::infinity(), "Double::infinity is +inf");

    Double c = 2.5;                       // a constant: no gradient
    check(!c.is_variable(), "a constant is not a variable");
    check(c.get_grad().empty(), "a constant has an empty gradient vector");

    size_t pool_before = Double::ID_POOL; // number of leaves created so far
    Double x = 3.0, y = 4.0;
    x.set_variable(true);                 // leaf with a new ID
    y.set_variable(true);
    printf("x: ID %zu, y: ID %zu, ID_POOL %zu -> %zu\n", x.ID(), y.ID(), pool_before, Double::ID_POOL);
    check(x.is_variable() && y.is_variable(), "set_variable(true) makes a leaf");
    check(y.ID() == x.ID() + 1 && Double::ID_POOL == pool_before + 2, "leaf IDs are consecutive");
    check(x.get_grad().size() == x.ID() + 1 && x.get_grad()[x.ID()] == 1.0, "a leaf's gradient is a unit vector");

    Double f = x * y + c;                 // f = xy + 2.5
    std::ostringstream os; os << f;       // operator<< prints the value
    printf("f = x*y + c = %s, df/dx = %g, df/dy = %g\n", os.str().c_str(), f.grad(x), f.grad(y));
    check(f.val() == 14.5 && os.str() == "14.5", "val() and operator<<");
    check(f.grad(x) == 4.0 && f.grad(y) == 3.0, "grad(leaf)");
    check(f.grad(y.ID()) == 3.0 && f.grad(size_t(100000)) == 0.0, "grad(id); unknown IDs give 0");
    check(f.get_grad().size() == Double::ID_POOL, "get_grad() has one entry per leaf so far");
    // grad(v) needs a leaf: anything else (a constant, the result of an operation) throws
    check(x.is_leaf() && !f.is_leaf() && !c.is_leaf(), "is_leaf()");
    bool threw = false;
    try { (void)f.grad(c); } catch (const std::invalid_argument &) { threw = true; }
    check(threw, "grad(non-leaf) throws std::invalid_argument");

    // set_grad: seed the tangent by hand. On a variable, setting d(u)/dx = 10 gives directional derivatives.
    Double u = x;                          // a copy of x (still a variable)
    std::vector<double> seed(Double::ID_POOL, 0.0);
    seed[x.ID()] = 10.0;
    u.set_grad(seed);
    Double u2 = u * u;                     // d(u^2) = 2u du = 2*3*10
    check(u2.grad(x) == 60.0, "set_grad seeds the tangent");
    // set_grad on a constant makes it a variable with that tangent
    Double k = 2.0;
    k.set_grad(seed);
    check(k.is_variable() && (k * k).grad(x) == 40.0, "set_grad on a constant");

    // no_grad: such a value acts as a constant in every operation (its gradient is not carried on)
    Double ng(1.0, true), g_default(1.0);
    check(ng.no_gradient() && !g_default.no_gradient(), "no_gradient() reports the constructor flag");
    Double xd = x;                         // a copy of the leaf x ...
    xd.set_no_grad(true);                  // ... detached
    check(xd.no_gradient() && (xd * y).grad(x) == 0.0 && (xd * y).grad(y) == 3.0, "set_no_grad(true) detaches");

    // set_variable(false) turns a value back into a constant and drops its gradient.
    Double x_const = x;
    x_const.set_variable(false);
    check(!x_const.is_variable() && x_const.get_grad().empty() && x_const.val() == 3.0, "set_variable(false)");

    // Another instantiation: float. Its ID pool is separate from Double's.
    using Float = ScalarVariable<float, std::numeric_limits<float>::infinity(), 0.0f, 1.0f>;
    Float fu = 0.5f;
    fu.set_variable(true);
    Float fv = fu.tanh() * fu;             // d/du (u tanh u) = tanh u + u (1 - tanh^2 u)
    double tu = std::tanh(0.5);
    printf("float ScalarVariable: ID %zu, value %g, grad %g\n", fu.ID(), fv.val(), fv.grad(fu));
    check(fu.ID() == 0 && Float::ID_POOL == 1, "Float has its own ID pool");
    check(approx(fv.grad(fu), tu + 0.5 * (1 - tu * tu), 1e-6), "float gradient");

    // ------------------------------------------------------------------------------------------
    section("2. Operators");
    {
        Double a = leaf(2.0), b = leaf(5.0);
        Double s = a + b, d = a - b, p = a * b, q = a / b, n = -a;
        check(s.val() == 7 && s.grad(a) == 1 && s.grad(b) == 1, "operator+");
        check(d.val() == -3 && d.grad(a) == 1 && d.grad(b) == -1, "operator-");
        check(p.val() == 10 && p.grad(a) == 5 && p.grad(b) == 2, "operator*");
        check(approx(q.val(), 0.4) && approx(q.grad(a), 0.2) && approx(q.grad(b), -2.0 / 25), "operator/");
        check(n.val() == -2 && n.grad(a) == -1, "unary minus");
        // doubles convert to constant Doubles
        Double m = 3.0 * a - 1.0;
        check(m.val() == 5 && m.grad(a) == 3, "mixed Double / double arithmetic");

        // compound assignment: acc = ((a + b) * a - b) / b
        Double acc = a;
        acc += b; acc *= a; acc -= b; acc /= b;
        check(approx(acc.val(), ((2.0 + 5) * 2 - 5) / 5), "compound assignment value");
        double e = fd_error([](const std::vector<Double> & v) {
            Double t = v[0]; t += v[1]; t *= v[0]; t -= v[1]; t /= v[1]; return t;
        }, {2.0, 5.0});
        check(e < 1e-7, "compound assignment gradient");

        // power with a constant exponent: d(x^p) = p x^(p-1)
        Double c3 = a ^ 3.0;
        check(c3.val() == 8 && c3.grad(a) == 12, "operator^");

        // comparisons use the value only; == has an absolute tolerance of 1e-8
        check(a < b && b > a && a <= a && (a <=> b) < 0, "operator<=>");
        check(a == Double(2.0 + 1e-10) && a != b, "operator== / operator!=");
        printf("a=%g b=%g: a+b=%g a-b=%g a*b=%g a/b=%g -a=%g a^3=%g\n", a.val(), b.val(), s.val(), d.val(),
            p.val(), q.val(), n.val(), c3.val());
    }

    // ------------------------------------------------------------------------------------------
    section("3. Unary math: methods and VariableMath free functions");
    using namespace std;  // for the closed forms below (std::exp, std::log, ...)
    const double SQ2 = std::sqrt(2.0), L2 = std::log(2.0), L10 = std::log(10.0);
    const double SELU_S = 1.0507009873554805, SELU_A = 1.6732632423543772;
    std::vector<Unary> table = {
        {"exp", 0.3, [](const Double & v) { return v.exp(); }, [](const Double & v) { return VariableMath::exp(v); },
            [](double t) { return exp(t); }, [](double t) { return exp(t); }},
        {"ln", 1.7, [](const Double & v) { return v.ln(); }, [](const Double & v) { return VariableMath::ln(v); },
            [](double t) { return log(t); }, [](double t) { return 1 / t; }},
        {"log", 1.7, [](const Double & v) { return v.log(); }, [](const Double & v) { return VariableMath::log(v); },
            [](double t) { return log(t); }, [](double t) { return 1 / t; }},
        {"log1p", 0.4, [](const Double & v) { return v.log1p(); },
            [](const Double & v) { return VariableMath::log1p(v); },
            [](double t) { return log1p(t); }, [](double t) { return 1 / (1 + t); }},
        {"expm1", 0.4, [](const Double & v) { return v.expm1(); },
            [](const Double & v) { return VariableMath::expm1(v); },
            [](double t) { return expm1(t); }, [](double t) { return exp(t); }},
        {"log2", 3.0, [](const Double & v) { return v.log2(); }, [](const Double & v) { return VariableMath::log2(v); },
            [](double t) { return log2(t); }, [L2](double t) { return 1 / (t * L2); }},
        {"log10", 3.0, [](const Double & v) { return v.log10(); },
            [](const Double & v) { return VariableMath::log10(v); },
            [](double t) { return log10(t); }, [L10](double t) { return 1 / (t * L10); }},
        {"exp2", 1.5, [](const Double & v) { return v.exp2(); }, [](const Double & v) { return VariableMath::exp2(v); },
            [](double t) { return exp2(t); }, [L2](double t) { return exp2(t) * L2; }},
        {"sqrt", 2.0, [](const Double & v) { return v.sqrt(); }, [](const Double & v) { return VariableMath::sqrt(v); },
            [](double t) { return sqrt(t); }, [](double t) { return 0.5 / sqrt(t); }},
        {"cbrt", 2.0, [](const Double & v) { return v.cbrt(); }, [](const Double & v) { return VariableMath::cbrt(v); },
            [](double t) { return cbrt(t); }, [](double t) { return 1 / (3 * cbrt(t) * cbrt(t)); }},
        {"rsqrt", 2.0, [](const Double & v) { return v.rsqrt(); },
            [](const Double & v) { return VariableMath::rsqrt(v); },
            [](double t) { return 1 / sqrt(t); }, [](double t) { return -0.5 * pow(t, -1.5); }},
        {"reciprocal", 2.0, [](const Double & v) { return v.reciprocal(); },
            [](const Double & v) { return VariableMath::reciprocal(v); },
            [](double t) { return 1 / t; }, [](double t) { return -1 / (t * t); }},
        {"square", -1.5, [](const Double & v) { return v.square(); },
            [](const Double & v) { return VariableMath::square(v); },
            [](double t) { return t * t; }, [](double t) { return 2 * t; }},
        {"abs", -1.3, [](const Double & v) { return v.abs(); }, [](const Double & v) { return VariableMath::abs(v); },
            [](double t) { return fabs(t); }, [](double t) { return t > 0 ? 1.0 : -1.0; }},
        {"sin", 0.7, [](const Double & v) { return v.sin(); }, [](const Double & v) { return VariableMath::sin(v); },
            [](double t) { return sin(t); }, [](double t) { return cos(t); }},
        {"cos", 0.7, [](const Double & v) { return v.cos(); }, [](const Double & v) { return VariableMath::cos(v); },
            [](double t) { return cos(t); }, [](double t) { return -sin(t); }},
        {"tan", 0.7, [](const Double & v) { return v.tan(); }, [](const Double & v) { return VariableMath::tan(v); },
            [](double t) { return tan(t); }, [](double t) { return 1 / (cos(t) * cos(t)); }},
        {"asin", 0.4, [](const Double & v) { return v.asin(); }, [](const Double & v) { return VariableMath::asin(v); },
            [](double t) { return asin(t); }, [](double t) { return 1 / sqrt(1 - t * t); }},
        {"acos", 0.4, [](const Double & v) { return v.acos(); }, [](const Double & v) { return VariableMath::acos(v); },
            [](double t) { return acos(t); }, [](double t) { return -1 / sqrt(1 - t * t); }},
        {"atan", 0.4, [](const Double & v) { return v.atan(); }, [](const Double & v) { return VariableMath::atan(v); },
            [](double t) { return atan(t); }, [](double t) { return 1 / (1 + t * t); }},
        {"sinh", 0.6, [](const Double & v) { return v.sinh(); }, [](const Double & v) { return VariableMath::sinh(v); },
            [](double t) { return sinh(t); }, [](double t) { return cosh(t); }},
        {"cosh", 0.6, [](const Double & v) { return v.cosh(); }, [](const Double & v) { return VariableMath::cosh(v); },
            [](double t) { return cosh(t); }, [](double t) { return sinh(t); }},
        {"tanh", 0.6, [](const Double & v) { return v.tanh(); }, [](const Double & v) { return VariableMath::tanh(v); },
            [](double t) { return tanh(t); }, [](double t) { return 1 - tanh(t) * tanh(t); }},
        {"asinh", 0.6, [](const Double & v) { return v.asinh(); },
            [](const Double & v) { return VariableMath::asinh(v); },
            [](double t) { return asinh(t); }, [](double t) { return 1 / sqrt(t * t + 1); }},
        {"acosh", 1.8, [](const Double & v) { return v.acosh(); },
            [](const Double & v) { return VariableMath::acosh(v); },
            [](double t) { return acosh(t); }, [](double t) { return 1 / sqrt(t * t - 1); }},
        {"atanh", 0.4, [](const Double & v) { return v.atanh(); },
            [](const Double & v) { return VariableMath::atanh(v); },
            [](double t) { return atanh(t); }, [](double t) { return 1 / (1 - t * t); }},
        {"erf", 0.5, [](const Double & v) { return v.erf(); }, [](const Double & v) { return VariableMath::erf(v); },
            [](double t) { return erf(t); }, [](double t) { return 2 / sqrt(PI) * exp(-t * t); }},
        {"erfc", 0.5, [](const Double & v) { return v.erfc(); }, [](const Double & v) { return VariableMath::erfc(v); },
            [](double t) { return erfc(t); }, [](double t) { return -2 / sqrt(PI) * exp(-t * t); }},
        // piecewise-constant functions: derivative 0
        {"sign", -2.0, [](const Double & v) { return v.sign(); }, [](const Double & v) { return VariableMath::sign(v); },
            [](double) { return -1.0; }, [](double) { return 0.0; }},
        {"floor", 2.6, [](const Double & v) { return v.floor(); },
            [](const Double & v) { return VariableMath::floor(v); },
            [](double t) { return floor(t); }, [](double) { return 0.0; }},
        {"ceil", 2.6, [](const Double & v) { return v.ceil(); }, [](const Double & v) { return VariableMath::ceil(v); },
            [](double t) { return ceil(t); }, [](double) { return 0.0; }},
        {"round", 2.6, [](const Double & v) { return v.round(); },
            [](const Double & v) { return VariableMath::round(v); },
            [](double t) { return round(t); }, [](double) { return 0.0; }},
        // activations
        {"relu(+)", 0.8, [](const Double & v) { return v.relu(); }, [](const Double & v) { return VariableMath::relu(v); },
            [](double t) { return t; }, [](double) { return 1.0; }},
        {"relu(-)", -0.8, [](const Double & v) { return v.relu(); },
            [](const Double & v) { return VariableMath::relu(v); },
            [](double) { return 0.0; }, [](double) { return 0.0; }},
        {"relu6(in)", 3.0, [](const Double & v) { return v.relu6(); },
            [](const Double & v) { return VariableMath::relu6(v); },
            [](double t) { return t; }, [](double) { return 1.0; }},
        {"relu6(top)", 7.0, [](const Double & v) { return v.relu6(); },
            [](const Double & v) { return VariableMath::relu6(v); },
            [](double) { return 6.0; }, [](double) { return 0.0; }},
        {"selu", -0.5, [](const Double & v) { return v.selu(); }, [](const Double & v) { return VariableMath::selu(v); },
            [=](double t) { return SELU_S * SELU_A * (exp(t) - 1); }, [=](double t) { return SELU_S * SELU_A * exp(t); }},
        {"sigmoid", 0.3, [](const Double & v) { return v.sigmoid(); },
            [](const Double & v) { return VariableMath::sigmoid(v); },
            [](double t) { return sigm(t); }, [](double t) { return sigm(t) * (1 - sigm(t)); }},
        {"logsigmoid", -0.9, [](const Double & v) { return v.logsigmoid(); },
            [](const Double & v) { return VariableMath::logsigmoid(v); },
            [](double t) { return log(sigm(t)); }, [](double t) { return 1 - sigm(t); }},
        {"softsign", -1.5, [](const Double & v) { return v.softsign(); },
            [](const Double & v) { return VariableMath::softsign(v); },
            [](double t) { return t / (1 + fabs(t)); }, [](double t) { return 1 / ((1 + fabs(t)) * (1 + fabs(t))); }},
        {"silu", 0.7, [](const Double & v) { return v.silu(); }, [](const Double & v) { return VariableMath::silu(v); },
            [](double t) { return t * sigm(t); }, [](double t) { return sigm(t) * (1 + t * (1 - sigm(t))); }},
        {"swish", 0.7, [](const Double & v) { return v.swish(); },
            [](const Double & v) { return VariableMath::swish(v); },
            [](double t) { return t * sigm(t); }, [](double t) { return sigm(t) * (1 + t * (1 - sigm(t))); }},
        {"mish", 0.7, [](const Double & v) { return v.mish(); }, [](const Double & v) { return VariableMath::mish(v); },
            [](double t) { return t * tanh(softplus_d(t)); },
            [](double t) { double h = tanh(softplus_d(t)); return h + t * (1 - h * h) * sigm(t); }},
        {"gelu", 0.7, [](const Double & v) { return v.gelu(); }, [](const Double & v) { return VariableMath::gelu(v); },
            [=](double t) { return t * 0.5 * (1 + erf(t / SQ2)); },
            [=](double t) { return 0.5 * (1 + erf(t / SQ2)) + t * exp(-t * t / 2) / sqrt(2 * PI); }},
        {"gelu_tanh", 0.7, [](const Double & v) { return v.gelu_tanh(); },
            [](const Double & v) { return VariableMath::gelu_tanh(v); },
            [](double t) { double k = sqrt(2 / PI); return 0.5 * t * (1 + tanh(k * (t + 0.044715 * t * t * t))); },
            [](double t) {
                double k = sqrt(2 / PI), h = tanh(k * (t + 0.044715 * t * t * t));
                return 0.5 * (1 + h) + 0.5 * t * (1 - h * h) * k * (1 + 3 * 0.044715 * t * t);
            }},
        {"hardsigmoid", 1.0, [](const Double & v) { return v.hardsigmoid(); },
            [](const Double & v) { return VariableMath::hardsigmoid(v); },
            [](double t) { return t / 6 + 0.5; }, [](double) { return 1.0 / 6; }},
        {"hardswish", 1.0, [](const Double & v) { return v.hardswish(); },
            [](const Double & v) { return VariableMath::hardswish(v); },
            [](double t) { return t * (t + 3) / 6; }, [](double t) { return (2 * t + 3) / 6; }},
        {"tanhshrink", 0.8, [](const Double & v) { return v.tanhshrink(); },
            [](const Double & v) { return VariableMath::tanhshrink(v); },
            [](double t) { return t - tanh(t); }, [](double t) { return tanh(t) * tanh(t); }},
    };
    for (auto & t : table) {
        Double v = leaf(t.x0);
        Double r = t.method(v);
        Double r2 = t.free_fn(v);
        double fd = (t.f(t.x0 + 1e-6) - t.f(t.x0 - 1e-6)) / 2e-6;   // validates the closed-form derivative
        printf("  %-12s x=%5.2f  value %+.8f  derivative %+.8f\n", t.name, t.x0, r.val(), r.grad(v));
        std::string nm = t.name;
        check(approx(r.val(), t.f(t.x0), 1e-12), nm + ": value");
        check(approx(r.grad(v), t.df(t.x0), 1e-9), nm + ": derivative vs closed form");
        check(approx(fd, t.df(t.x0), 1e-6), nm + ": closed form vs finite difference");
        check(r2.val() == r.val() && r2.grad(v) == r.grad(v), nm + ": VariableMath:: matches the method");
    }

    // ------------------------------------------------------------------------------------------
    section("4. Activations with parameters");
    {
        Double a = leaf(-2.0);
        check(approx(a.leaky_relu().val(), -0.02) && approx(a.leaky_relu().grad(a), 0.01), "leaky_relu default slope");
        check(approx(a.leaky_relu(0.1).val(), -0.2) && approx(VariableMath::leaky_relu(a, 0.1).grad(a), 0.1),
            "leaky_relu(0.1)");

        Double e = leaf(-0.7);
        check(approx(e.elu(1.5).val(), 1.5 * (exp(-0.7) - 1)) && approx(e.elu(1.5).grad(e), 1.5 * exp(-0.7)), "elu");
        check(approx(VariableMath::elu(e).val(), exp(-0.7) - 1), "VariableMath::elu default alpha 1");
        check(approx(e.celu(2.0).val(), 2 * (exp(-0.35) - 1)) && approx(e.celu(2.0).grad(e), exp(-0.35)), "celu");
        check(VariableMath::celu(e, 2.0).grad(e) == e.celu(2.0).grad(e), "VariableMath::celu");

        Double s = leaf(0.3);
        check(approx(s.softplus(2.0).val(), log1p(exp(0.6)) / 2) && approx(s.softplus(2.0).grad(s), sigm(0.6)),
            "softplus(beta = 2)");
        check(approx(VariableMath::softplus(s).val(), softplus_d(0.3)), "VariableMath::softplus default beta");
        check(VariableMath::softplus(leaf(5.0), 1.0, 4.0).val() == 5.0, "VariableMath::softplus threshold");
        Double big = leaf(25.0);   // beta * x above the threshold (20): linear, softplus(x) = x
        check(big.softplus(1.0, 20.0).val() == 25.0 && big.softplus(1.0, 20.0).grad(big) == 1.0,
            "softplus threshold");

        Double k = leaf(0.4), lo = leaf(-3.0);
        check(k.clamp(-1, 1).val() == 0.4 && k.clamp(-1, 1).grad(k) == 1, "clamp inside");
        check(lo.clamp(-1, 1).val() == -1 && lo.clamp(-1, 1).grad(lo) == 0, "clamp below");
        check(VariableMath::clamp(k, 0.0, 0.2).val() == 0.2, "VariableMath::clamp above");
        check(lo.hardtanh().val() == -1 && lo.hardtanh(-2.0, 2.0).val() == -2, "hardtanh");
        check(VariableMath::hardtanh(k).grad(k) == 1 && VariableMath::hardtanh(lo, -5.0, 5.0).val() == -3,
            "VariableMath::hardtanh");

        // prelu: the negative slope is itself a Double, so it gets a gradient too
        Double xn = leaf(-1.5), slope = leaf(0.25);
        Double pr = xn.prelu(slope);
        check(approx(pr.val(), -0.375) && pr.grad(xn) == 0.25 && pr.grad(slope) == -1.5, "prelu x < 0");
        Double xp = leaf(1.5);
        check(xp.prelu(slope).val() == 1.5 && xp.prelu(slope).grad(slope) == 0.0, "prelu x > 0");

        Double s1 = leaf(1.2), s2 = leaf(0.3), s3 = leaf(-1.2);
        check(approx(s1.softshrink().val(), 0.7) && s1.softshrink().grad(s1) == 1, "softshrink x > lambda");
        check(s2.softshrink().val() == 0 && s2.softshrink().grad(s2) == 0, "softshrink |x| <= lambda");
        check(approx(s3.softshrink(1.0).val(), -0.2), "softshrink(1.0) x < -lambda");
        check(s2.hardshrink().val() == 0 && s1.hardshrink().val() == 1.2 && s1.hardshrink(2.0).val() == 0,
            "hardshrink");
        check(s2.threshold(1.0, -5.0).val() == -5 && s2.threshold(1.0, -5.0).grad(s2) == 0, "threshold below");
        check(s1.threshold(1.0, -5.0).val() == 1.2 && s1.threshold(1.0, -5.0).grad(s1) == 1, "threshold above");
        printf("leaky_relu(-2)=%g elu(-0.7)=%g prelu(-1.5; 0.25)=%g softshrink(1.2)=%g\n",
            a.leaky_relu().val(), e.elu().val(), pr.val(), s1.softshrink().val());
    }

    // ------------------------------------------------------------------------------------------
    section("5. Binary functions: pow, max, min, atan2, hypot, fmod");
    {
        Double a = leaf(1.5), b = leaf(2.5);
        Double p = pow(a, b);                // both sides differentiable
        check(approx(p.val(), pow(1.5, 2.5)) && approx(p.grad(a), 2.5 * pow(1.5, 1.5)) &&
            approx(p.grad(b), pow(1.5, 2.5) * log(1.5)), "pow(Double, Double)");
        Double p2 = pow(a, 3.0);             // constant exponent
        check(approx(p2.val(), 3.375) && approx(p2.grad(a), 3 * 2.25), "pow(Double, double)");
        Double mx = max(a, b), mn = min(a, b);   // gradient of the selected argument
        check(mx.val() == 2.5 && mx.grad(b) == 1 && mx.grad(a) == 0, "max");
        check(mn.val() == 1.5 && mn.grad(a) == 1 && mn.grad(b) == 0, "min");
        Double at = atan2(a, b);             // d/dy = x/(x^2+y^2), d/dx = -y/(x^2+y^2)
        check(approx(at.val(), atan2(1.5, 2.5)) && approx(at.grad(a), 2.5 / 8.5) && approx(at.grad(b), -1.5 / 8.5),
            "atan2");
        Double hy = hypot(a, b);
        check(approx(hy.val(), sqrt(8.5)) && approx(hy.grad(a), 1.5 / sqrt(8.5)), "hypot");
        Double fm = fmod(leaf(7.5), b);      // 7.5 - 3 * 2.5 = 0; d/db = -trunc(7.5 / 2.5) = -3
        check(approx(fm.val(), 0.0) && fm.grad(b) == -3, "fmod");
        printf("pow(1.5, 2.5)=%g atan2=%g hypot=%g\n", p.val(), at.val(), hy.val());
    }

    // ------------------------------------------------------------------------------------------
    section("6. Custom functions: apply and apply2 (generic chain rule)");
    {
        // cube(x) = x^3: give the value and the local derivative, apply() chains it.
        auto cube = [](const Double & v) { double t = v.val(); return v.apply(t * t * t, 3 * t * t); };
        // g(a, b) = a sin(b): two operands, two partial derivatives.
        auto asinb = [](const Double & a, const Double & b) {
            return Double::apply2(a.val() * std::sin(b.val()), a, std::sin(b.val()), b, a.val() * std::cos(b.val()));
        };
        Double x = leaf(0.9);
        Double c3 = cube(x.sin());           // d/dx sin^3 x = 3 sin^2 x cos x
        check(approx(c3.grad(x), 3 * sin(0.9) * sin(0.9) * cos(0.9)), "apply: composed derivative");
        double e = fd_error([&](const std::vector<Double> & v) { return asinb(cube(v[0]), v[1]); }, {0.9, 1.3});
        check(e < 1e-7, "apply2: gradient vs finite difference");
        printf("d/dx sin^3(x) at 0.9 = %g, apply2 finite-difference error %.2e\n", c3.grad(x), e);
    }

    // ------------------------------------------------------------------------------------------
    section("7. Vector helpers: inner_product, dot, sum, mean, max, min, logsumexp, softmax, norm");
    {
        std::vector<Double> w = leaves({1.0, -2.0, 0.5}), v = leaves({3.0, 1.0, 4.0});
        Double ip = Double::inner_product(w, v);   // sum w_i v_i, d/dw_i = v_i, d/dv_i = w_i
        check(ip.val() == 3.0 && ip.grad(w[2]) == 4.0 && ip.grad(v[1]) == -2.0, "inner_product");
        Double dt = VariableMath::dot(w, v);
        check(dt.val() == ip.val() && dt.grad(w[0]) == 3.0, "dot");
        Double sm = VariableMath::sum(v), mean = VariableMath::mean(v);
        check(sm.val() == 8.0 && sm.grad(v[0]) == 1.0, "sum");
        check(approx(mean.val(), 8.0 / 3) && approx(mean.grad(v[2]), 1.0 / 3), "mean");
        Double vmax = VariableMath::max(v), vmin = VariableMath::min(v);
        check(vmax.val() == 4.0 && vmax.grad(v[2]) == 1.0 && vmax.grad(v[0]) == 0.0, "VariableMath::max");
        check(vmin.val() == 1.0 && vmin.grad(v[1]) == 1.0, "VariableMath::min");

        std::vector<Double> z = leaves({1.0, 2.0, 3.0});
        double Z = exp(1.0) + exp(2.0) + exp(3.0);
        Double lse = VariableMath::logsumexp(z);   // gradient is softmax(z)
        check(approx(lse.val(), log(Z)) && approx(lse.grad(z[0]), exp(1.0) / Z), "logsumexp");
        std::vector<Double> ls = VariableMath::log_softmax(z);
        check(approx(ls[2].val(), 3.0 - log(Z)) && approx(ls[2].grad(z[0]), -exp(1.0) / Z), "log_softmax");
        std::vector<Double> s = VariableMath::softmax(z);
        double s0 = exp(1.0) / Z, s1 = exp(2.0) / Z;
        check(approx(s[0].val() + s[1].val() + s[2].val(), 1.0), "softmax sums to 1");
        check(approx(s[0].grad(z[0]), s0 * (1 - s0)) && approx(s[0].grad(z[1]), -s0 * s1), "softmax Jacobian");

        std::vector<Double> q = leaves({3.0, -4.0});
        Double n2 = VariableMath::norm(q), n1 = VariableMath::norm(q, 1.0), n3 = VariableMath::norm(q, 3.0);
        double r3 = cbrt(27.0 + 64.0);
        check(n2.val() == 5.0 && approx(n2.grad(q[1]), -0.8), "norm p = 2");
        check(n1.val() == 7.0 && n1.grad(q[1]) == -1.0, "norm p = 1");
        check(approx(n3.val(), r3) && approx(n3.grad(q[0]), 9.0 / (r3 * r3)), "norm p = 3");

        std::vector<Double> a = leaves({1.0, 2.0, 0.0}), b = leaves({2.0, 1.0, 1.0});
        Double cs = VariableMath::cosine_similarity(a, b);
        check(approx(cs.val(), 4.0 / (sqrt(5.0) * sqrt(6.0))), "cosine_similarity value");
        double e = fd_error([](const std::vector<Double> & t) {
            return VariableMath::cosine_similarity({t[0], t[1], t[2]}, {t[3], t[4], t[5]});
        }, {1.0, 2.0, 0.0, 2.0, 1.0, 1.0});
        check(e < 1e-7, "cosine_similarity gradient");
        printf("dot=%g logsumexp=%g softmax=[%.4f %.4f %.4f] norm=%g cos=%.6f\n", dt.val(), lse.val(),
            s[0].val(), s[1].val(), s[2].val(), n2.val(), cs.val());
    }

    // ------------------------------------------------------------------------------------------
    section("8. VariableMath::Loss");
    {
        namespace L = VariableMath::Loss;
        auto report = [](const char * name, double value, double fd_err) {
            if (fd_err < 0) printf("  %-22s %.8f   gradient checked against its closed form\n", name, value);
            else printf("  %-22s %.8f   gradient vs finite difference %.1e\n", name, value, fd_err);
        };
        auto split = [](const std::vector<Double> & t, size_t from, size_t n) {
            return std::vector<Double>(t.begin() + from, t.begin() + from + n);
        };
        const std::vector<double> pred = {0.5, -1.0, 2.0}, target = {0.0, -0.5, 1.0};

        // mse: mean (p - t)^2, d/dp_i = 2 (p_i - t_i) / n
        {
            std::vector<Double> p = leaves(pred);
            Double l = L::mse(p, consts(target));
            check(approx(l.val(), 0.5) && approx(l.grad(p[2]), 2.0 / 3), "Loss::mse");
            report("mse", l.val(), -1);
        }
        // l1: mean |p - t|, d/dp_i = sign / n
        {
            std::vector<Double> p = leaves(pred);
            Double l = L::l1(p, consts(target));
            check(approx(l.val(), 2.0 / 3) && approx(l.grad(p[1]), -1.0 / 3), "Loss::l1");
            report("l1", l.val(), -1);
        }
        // huber / smooth_l1: quadratic for |d| <= delta, linear beyond
        auto huber_ref = [&](double delta) {
            double s = 0;
            for (int i = 0; i < 3; i++) {
                double d = fabs(pred[i] - target[i]);
                s += d <= delta ? 0.5 * d * d : delta * (d - 0.5 * delta);
            }
            return s / 3;
        };
        {
            Double l = L::huber(consts(pred), consts(target), 0.6), l1 = L::huber(consts(pred), consts(target));
            double e = fd_error([&](const std::vector<Double> & p) { return L::huber(p, consts(target), 0.6); }, pred);
            check(approx(l.val(), huber_ref(0.6)) && approx(l1.val(), huber_ref(1.0)) && e < 1e-7, "Loss::huber");
            report("huber(delta 0.6)", l.val(), e);
            Double s = L::smooth_l1(consts(pred), consts(target), 0.6);
            check(approx(s.val(), huber_ref(0.6) / 0.6), "Loss::smooth_l1 = huber / beta");
            report("smooth_l1(beta 0.6)", s.val(), -1);
        }
        // log_cosh: mean log cosh(p - t), d/dp_i = tanh(d_i) / n
        {
            std::vector<Double> p = leaves(pred);
            Double l = L::log_cosh(p, consts(target));
            double ref = (log(cosh(0.5)) + log(cosh(-0.5)) + log(cosh(1.0))) / 3;
            check(approx(l.val(), ref) && approx(l.grad(p[2]), tanh(1.0) / 3), "Loss::log_cosh");
            report("log_cosh", l.val(), -1);
        }
        // binary_cross_entropy on probabilities, d/dp = (p - t) / (p (1 - p)) / n
        const std::vector<double> prob = {0.2, 0.7, 0.9}, bt = {0.0, 1.0, 1.0};
        {
            std::vector<Double> p = leaves(prob);
            Double l = L::binary_cross_entropy(p, consts(bt));
            double ref = -(log(0.8) + log(0.7) + log(0.9)) / 3;
            check(approx(l.val(), ref) && approx(l.grad(p[0]), 0.2 / (0.2 * 0.8) / 3), "Loss::binary_cross_entropy");
            report("binary_cross_entropy", l.val(), -1);
        }
        // bce_with_logits: the same loss on raw logits, d/dz = (sigmoid(z) - t) / n
        {
            const std::vector<double> logits = {-1.0, 0.5, 2.0};
            std::vector<Double> z = leaves(logits);
            Double l = L::bce_with_logits(z, consts(bt));
            std::vector<double> pz; for (double t : logits) pz.push_back(sigm(t));
            Double same = L::binary_cross_entropy(consts(pz), consts(bt));
            check(approx(l.val(), same.val()) && approx(l.grad(z[1]), (sigm(0.5) - 1) / 3), "Loss::bce_with_logits");
            report("bce_with_logits", l.val(), -1);
        }
        // cross_entropy (one sample, integer label), d/dz = softmax(z) - onehot
        {
            const std::vector<double> logits = {1.0, 2.0, 0.5};
            double Z = exp(1.0) + exp(2.0) + exp(0.5);
            std::vector<Double> z = leaves(logits);
            Double l = L::cross_entropy(z, 1);
            check(approx(l.val(), -(2.0 - log(Z))) && approx(l.grad(z[1]), exp(2.0) / Z - 1) &&
                approx(l.grad(z[0]), exp(1.0) / Z), "Loss::cross_entropy");
            report("cross_entropy", l.val(), -1);
            // label smoothing 0.1: target = 0.9 onehot + 0.1 / 3 uniform
            Double ls = L::cross_entropy(z, 1, 0.1);
            double lp[3] = {1.0 - log(Z), 2.0 - log(Z), 0.5 - log(Z)};
            double ref = -0.9 * lp[1] - 0.1 / 3 * (lp[0] + lp[1] + lp[2]);
            check(approx(ls.val(), ref) && approx(ls.grad(z[0]), exp(1.0) / Z - 0.1 / 3), "cross_entropy label_smoothing");
            report("cross_entropy(ls 0.1)", ls.val(), -1);
            // nll takes log-probabilities: nll(log_softmax(z)) == cross_entropy(z)
            Double nl = L::nll(VariableMath::log_softmax(z), 1);
            check(approx(nl.val(), l.val()) && approx(nl.grad(z[1]), l.grad(z[1])), "Loss::nll");
            report("nll", nl.val(), -1);
        }
        // kl_div(log_pred, target) = sum t (log t - log_pred), terms with t = 0 skipped; d/dlog_pred = -t
        {
            std::vector<Double> lp = leaves({log(0.3), log(0.3), log(0.4)});
            Double l = L::kl_div(lp, consts({0.2, 0.0, 0.8}));
            check(approx(l.val(), 0.2 * log(0.2 / 0.3) + 0.8 * log(0.8 / 0.4)) && approx(l.grad(lp[2]), -0.8),
                "Loss::kl_div");
            report("kl_div", l.val(), -1);
        }
        // hinge / squared_hinge with labels in {-1, +1}
        {
            const std::vector<double> score = {0.3, -2.0, 1.5}, lab = {1.0, -1.0, -1.0};   // margins 0.7, 0, 2.5
            std::vector<Double> s = leaves(score);
            Double h = L::hinge(s, consts(lab)), sh = L::squared_hinge(s, consts(lab));
            check(approx(h.val(), 3.2 / 3) && approx(h.grad(s[2]), 1.0 / 3) && h.grad(s[1]) == 0, "Loss::hinge");
            check(approx(sh.val(), (0.49 + 6.25) / 3) && approx(sh.grad(s[0]), -2 * 0.7 / 3), "Loss::squared_hinge");
            report("hinge", h.val(), -1);
            report("squared_hinge", sh.val(), -1);
        }
        // multi_margin: sum_{j != y} relu(margin - s_y + s_j) / n
        {
            std::vector<Double> s = leaves({1.0, 0.5, 2.5});
            Double l = L::multi_margin(s, 0);
            check(approx(l.val(), 1.0) && approx(l.grad(s[0]), -2.0 / 3) && approx(l.grad(s[2]), 1.0 / 3),
                "Loss::multi_margin");
            report("multi_margin", l.val(), -1);
        }
        // poisson_nll on log-rates: mean exp(r) - t r, d/dr = (exp(r) - t) / n
        {
            std::vector<Double> r = leaves({0.1, -0.5});
            Double l = L::poisson_nll(r, consts({1.0, 2.0}));
            check(approx(l.val(), (exp(0.1) - 0.1 + exp(-0.5) + 1.0) / 2) && approx(l.grad(r[1]), (exp(-0.5) - 2) / 2),
                "Loss::poisson_nll");
            report("poisson_nll", l.val(), -1);
        }
        // gaussian_nll: mean 0.5 (log var + (mu - t)^2 / var); gradients w.r.t. mean and variance
        {
            auto f = [&](const std::vector<Double> & t) {
                return L::gaussian_nll(split(t, 0, 2), consts({0.0, 1.5}), split(t, 2, 2));
            };
            Double l = f(consts({0.5, 1.0, 0.5, 2.0}));
            double ref = 0.5 * ((log(0.5) + 0.25 / 0.5) + (log(2.0) + 0.25 / 2.0)) / 2;
            double e = fd_error(f, {0.5, 1.0, 0.5, 2.0});
            check(approx(l.val(), ref) && e < 1e-7, "Loss::gaussian_nll");
            report("gaussian_nll", l.val(), e);
        }
        // focal loss on logits (gamma 2, alpha 0.25)
        {
            const std::vector<double> logits = {-1.0, 2.0}, ft = {0.0, 1.0};
            double ref = 0;
            for (int i = 0; i < 2; i++) {
                double p = sigm(logits[i]), pt = ft[i] * p + (1 - ft[i]) * (1 - p);
                double at = ft[i] * 0.25 + (1 - ft[i]) * 0.75;
                ref += at * (1 - pt) * (1 - pt) * -log(pt);
            }
            ref /= 2;
            Double l = L::focal(consts(logits), consts(ft));
            double e = fd_error([&](const std::vector<Double> & z) { return L::focal(z, consts(ft), 2.0, 0.25); },
                logits);
            check(approx(l.val(), ref) && e < 1e-7, "Loss::focal");
            report("focal", l.val(), e);
        }
        // cosine_embedding: y = 1 pulls together (1 - cos), y = -1 pushes apart (relu(cos - margin))
        {
            const std::vector<double> va = {1.0, 2.0, 0.0}, vb = {2.0, 1.0, 1.0};
            double cs = 4.0 / (sqrt(5.0) * sqrt(6.0));
            Double pos = L::cosine_embedding(consts(va), consts(vb), 1);
            Double neg = L::cosine_embedding(consts(va), consts(vb), -1, 0.1);
            double e = fd_error([](const std::vector<Double> & t) {
                return VariableMath::Loss::cosine_embedding({t[0], t[1], t[2]}, {t[3], t[4], t[5]}, -1, 0.1);
            }, {1.0, 2.0, 0.0, 2.0, 1.0, 1.0});
            check(approx(pos.val(), 1 - cs) && approx(neg.val(), cs - 0.1) && e < 1e-7, "Loss::cosine_embedding");
            report("cosine_embedding(-1)", neg.val(), e);
        }
        // margin_ranking: relu(-y (x1 - x2) + margin)
        {
            Double x1 = leaf(0.3), x2 = leaf(0.8);
            Double l = L::margin_ranking(x1, x2, 1, 0.2);
            check(approx(l.val(), 0.7) && l.grad(x1) == -1 && l.grad(x2) == 1, "Loss::margin_ranking");
            check(L::margin_ranking(x1, x2, -1).val() == 0, "margin_ranking satisfied ranking gives 0");
            report("margin_ranking", l.val(), -1);
        }
        // triplet_margin: relu(|a - p| - |a - n| + margin)
        {
            auto f = [&](const std::vector<Double> & t) {
                return L::triplet_margin(split(t, 0, 2), split(t, 2, 2), split(t, 4, 2));
            };
            const std::vector<double> x0 = {0.1, 0.0, 1.0, 0.0, 0.0, 1.5};
            Double l = f(consts(x0));
            double ref = std::hypot(0.9, 0.0) - std::hypot(0.1, 1.5) + 1.0;
            double e = fd_error(f, x0);
            check(approx(l.val(), ref) && e < 1e-7, "Loss::triplet_margin");
            report("triplet_margin", l.val(), e);
        }
    }

    // ------------------------------------------------------------------------------------------
    section("9. transpose and matrix_multiplication (row-major data + shape vectors)");
    {
        // transpose: permute a (2, 3) array into (3, 2)
        std::vector<Double> src = consts({0, 1, 2, 3, 4, 5}), t;
        std::vector<int> shape = {2, 3}, t_shape;
        VariableMath::transpose(t, t_shape, src, shape, {1, 0});
        bool ok = t_shape == std::vector<int>({3, 2});
        for (int i = 0; i < 2; i++) for (int j = 0; j < 3; j++) ok = ok && t[j * 2 + i].val() == src[i * 3 + j].val();
        check(ok, "transpose (2,3) -> (3,2)");

        // C = alpha * A^T B + beta * C, with A stored as (3, 2) and transposed by {1, 0}.
        // tensor_t bundles references to the data and the shape.
        const std::vector<double> a0 = {1, 2, 3, 4, 5, 6}, b0 = {1, -2, 3, 0.5, 5, 6}, c0 = {1, 0, -1, 2};
        auto mm = [](const std::vector<Double> & in) {
            std::vector<Double> A(in.begin(), in.begin() + 6), B(in.begin() + 6, in.begin() + 12);
            std::vector<Double> C(in.begin() + 12, in.begin() + 16);
            std::vector<int> As = {3, 2}, Bs = {3, 2}, Cs = {2, 2};
            VariableMath::tensor_t tA{A, As}, tB{B, Bs}, tC{C, Cs};
            VariableMath::matrix_multiplication(tC, tA, tB, {1, 0}, {}, in[16], in[17]);
            // reduce to a scalar with distinct weights so every entry of C matters
            return C[0] * 1.0 + C[1] * 2.0 + C[2] * 3.0 + C[3] * 4.0;
        };
        std::vector<double> in0;
        for (auto * v : {&a0, &b0, &c0}) in0.insert(in0.end(), v->begin(), v->end());
        in0.push_back(0.5);   // alpha
        in0.push_back(2.0);   // beta
        double ref = 0;
        for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) {
            double s = 0;
            for (int k = 0; k < 3; k++) s += a0[k * 2 + i] * b0[k * 2 + j];   // (A^T)_{ik} = A_{ki}
            ref += (i * 2 + j + 1) * (0.5 * s + 2.0 * c0[i * 2 + j]);
        }
        Double r = mm(consts(in0));
        double e = fd_error(mm, in0);
        check(approx(r.val(), ref), "matrix_multiplication value");
        check(e < 1e-7, "matrix_multiplication gradient w.r.t. A, B, C, alpha, beta");
        printf("weighted sum of C = %g (expected %g), gradient error %.1e\n", r.val(), ref, e);

        // plain C = A B, (2,3) x (3,2), alpha = 1, beta = 0
        std::vector<Double> A = leaves({1, 2, 3, 4, 5, 6}), B = consts({1, 0, 0, 1, 1, 1}), C(4, 0.0);
        std::vector<int> As = {2, 3}, Bs = {3, 2}, Cs = {2, 2};
        VariableMath::matrix_multiplication({C, Cs}, {A, As}, {B, Bs}, {}, {}, 1.0, 0.0);
        check(C[0].val() == 4 && C[1].val() == 5 && C[2].val() == 10 && C[3].val() == 11, "A B values");
        check(C[1].grad(A[1]) == 1.0 && C[1].grad(A[0]) == 0.0 && C[2].grad(A[0]) == 0.0, "A B gradient");
    }

    // ------------------------------------------------------------------------------------------
    section("10. Putting it together: gradient descent on a line fit");
    {
        const std::vector<double> xs = {0, 1, 2, 3}, ys = {1, 3, 5, 7};   // y = 2x + 1
        double w = 0, b = 0, first = 0, last = 0;
        for (int step = 0; step < 300; step++) {
            Double W = leaf(w), B = leaf(b);   // fresh leaves each step
            std::vector<Double> pred;
            for (double xv : xs) pred.push_back(W * xv + B);
            Double loss = VariableMath::Loss::mse(pred, consts(ys));
            if (step == 0) first = loss.val();
            last = loss.val();
            w -= 0.05 * loss.grad(W);
            b -= 0.05 * loss.grad(B);
        }
        printf("loss %.4f -> %.2e, w = %.4f, b = %.4f\n", first, last, w, b);
        check(last < 1e-4 && approx(w, 2.0, 1e-2) && approx(b, 1.0, 1e-2), "gradient descent recovers y = 2x + 1");
    }

    printf("\n%d/%d checks passed\n", checks - failed, checks);
    return failed ? 1 : 0;
}
