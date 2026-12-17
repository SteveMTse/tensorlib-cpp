/*
    np:: - the NumPy-style function API (numpy.hpp), one call per public name.

    Sections follow the NumPy reference: array creation, random sampling, shape
    manipulation, mathematical functions (ufuncs), logic and comparison, statistics
    and reductions, sorting / searching / counting, indexing helpers, linear algebra
    products, complex numbers and dtype conversion. Every result is checked against a
    hand-computed value.

    Conventions (see the header of numpy.hpp): functions take tensors by const reference
    and return new tensors, axis may be negative, np::None means "all axes", integer
    results (argmax, argsort, ...) are stored as doubles, and binary functions broadcast.
*/
#include "tensorlib.hpp"
#include <cstdio>
#include <cmath>
#include <sstream>
#include <limits>

static int checks = 0, failed = 0;
static void check(bool ok, const char * what) { checks++; if (!ok) { failed++; printf("FAILED: %s\n", what); } }
static void section(const char * s) { printf("\n=== %s ===\n", s); }
static std::string str(const TensorXd & t) { return (std::ostringstream() << t).str(); }

// values equal to `e` (flat, row-major) within `tol`
static bool near(const TensorXd & t, const std::vector<double> & e, double tol = 1e-9) {
    const auto & v = t.vec_data();
    if (v.size() != e.size()) return false;
    for (size_t i = 0 ; i < v.size() ; i++) if (!(std::abs(v[i] - e[i]) <= tol)) return false;
    return true;
}
static bool has_shape(const TensorXd & t, const np::shape_t & s) { return t.shape() == s; }
static double item(const TensorXd & t) { return t.vec_data()[0]; }

static const double NaN = std::numeric_limits<double>::quiet_NaN();
static const double Inf = std::numeric_limits<double>::infinity();
// a = [[0 1 2 3], [4 5 6 7], [8 9 10 11]] is used throughout
static const TensorXd a = np::reshape(np::arange(12), {3, 4});

static void creation_basic() {
    section("Array creation: from data, constants, *_like");
    TensorXd v = np::array({1, 2, 3});                    // 1-D, shape inferred
    TensorXd m = np::array({1, 2, 3, 4, 5, 6}, {2, 3});   // explicit shape
    check(has_shape(v, {3}) && near(v, {1, 2, 3}), "array 1-D");
    check(has_shape(m, {2, 3}) && near(m, {1, 2, 3, 4, 5, 6}), "array with shape");

    check(near(np::full({2, 2}, 7.0), {7, 7, 7, 7}), "full");
    check(has_shape(np::zeros({2, 3}), {2, 3}) && item(np::sum(np::zeros({2, 3}))) == 0, "zeros");
    check(item(np::sum(np::ones({2, 3}))) == 6, "ones");
    check(has_shape(np::empty({4}), {4}), "empty (zero-filled here)");
    check(has_shape(np::full_like(m, 2.5), {2, 3}) && near(np::full_like(m, 2.5), std::vector<double>(6, 2.5)),
          "full_like");
    check(near(np::zeros_like(m), std::vector<double>(6, 0.0)), "zeros_like");
    check(near(np::ones_like(m), std::vector<double>(6, 1.0)), "ones_like");
    check(has_shape(np::empty_like(m), {2, 3}), "empty_like");
    std::cout << "array({1..6}, {2,3}):\n" << m;
}

static void creation_ranges() {
    section("Array creation: identity matrices and numerical ranges");
    check(near(np::eye(2), {1, 0, 0, 1}), "eye(2)");
    // eye(n, m, k): ones on diagonal k of an n x m matrix
    check(near(np::eye(2, 3, 1), {0, 1, 0, 0, 0, 1}), "eye(2, 3, k=1)");
    check(near(np::identity(3), {1, 0, 0, 0, 1, 0, 0, 0, 1}), "identity");

    check(near(np::arange(5), {0, 1, 2, 3, 4}), "arange(stop)");
    check(near(np::arange(1, 2, 0.25), {1, 1.25, 1.5, 1.75}), "arange(start, stop, step)");
    check(near(np::arange(3, 0, -1), {3, 2, 1}), "arange with negative step");
    check(near(np::linspace(0, 1, 5), {0, 0.25, 0.5, 0.75, 1}), "linspace");
    check(near(np::linspace(0, 1, 4, false), {0, 0.25, 0.5, 0.75}), "linspace endpoint=false");
    check(near(np::logspace(0, 3, 4), {1, 10, 100, 1000}, 1e-9), "logspace base 10");
    check(near(np::logspace(0, 3, 4, true, 2.0), {1, 2, 4, 8}, 1e-12), "logspace base 2");
    check(near(np::geomspace(1, 1000, 4), {1, 10, 100, 1000}, 1e-9), "geomspace");
    std::cout << "linspace(0, 1, 5): " << np::linspace(0, 1, 5);
}

static void creation_matrices() {
    section("Array creation: building matrices (diag, tri, tril, triu, meshgrid)");
    // 1-D input builds a matrix with the values on diagonal k
    check(near(np::diag(np::array({1, 2}), 1), {0, 1, 0, 0, 0, 2, 0, 0, 0}), "diag(v, 1) builds");
    // 2-D input extracts diagonal k
    check(near(np::diag(a), {0, 5, 10}), "diag(a) extracts");
    check(near(np::diag(a, 1), {1, 6, 11}), "diag(a, 1)");
    check(near(np::diag(a, -1), {4, 9}), "diag(a, -1)");
    check(np::diag(a, 7).vec_data().empty() && np::trace(a, 7) == 0, "diag(a, k) outside the matrix is empty");

    check(near(np::tri(3), {1, 0, 0, 1, 1, 0, 1, 1, 1}), "tri(3)");
    check(near(np::tri(2, 3, 1), {1, 1, 0, 1, 1, 1}), "tri(2, 3, k=1)");
    check(near(np::tril(a), {0, 0, 0, 0, 4, 5, 0, 0, 8, 9, 10, 0}), "tril");
    check(near(np::triu(a, 1), {0, 1, 2, 3, 0, 0, 6, 7, 0, 0, 0, 11}), "triu(k=1)");

    // 'xy' indexing: X varies along columns, Y along rows; both (len(y), len(x))
    auto g = np::meshgrid(np::array({1, 2, 3}), np::array({10, 20}));
    check(g.size() == 2 && has_shape(g[0], {2, 3}), "meshgrid shape");
    check(near(g[0], {1, 2, 3, 1, 2, 3}) && near(g[1], {10, 10, 10, 20, 20, 20}), "meshgrid values");
}

static void random_sampling() {
    section("Random sampling (np::random)");
    np::random::seed(42);                                  // reproducible stream
    TensorXd u1 = np::random::uniform(-1, 1, {2, 3});
    np::random::seed(42);
    TensorXd u2 = np::random::uniform(-1, 1, {2, 3});
    check(np::array_equal(u1, u2), "seed makes the stream reproducible");
    check(item(np::min(u1)) >= -1 && item(np::max(u1)) < 1, "uniform range");

    TensorXd r = np::random::rand({1000});                 // U[0, 1)
    check(item(np::min(r)) >= 0 && item(np::max(r)) < 1 && std::abs(item(np::mean(r)) - 0.5) < 0.05, "rand");

    TensorXd n = np::random::normal(3.0, 2.0, {20000});    // N(3, 2^2)
    check(std::abs(item(np::mean(n)) - 3.0) < 0.06 && std::abs(item(np::std(n)) - 2.0) < 0.06, "normal moments");
    TensorXd z = np::random::randn({20000});               // N(0, 1)
    check(std::abs(item(np::mean(z))) < 0.03 && std::abs(item(np::var(z)) - 1.0) < 0.05, "randn moments");

    TensorXd k = np::random::randint(2, 5, {500});         // integers in [2, 5)
    check(np::array_equal(np::unique(k), np::array({2, 3, 4})), "randint values in [low, high)");

    TensorXd p = np::random::permutation(6);               // shuffled 0..5
    check(np::array_equal(np::sort(p), np::arange(6)), "permutation is a permutation");

    // shuffle permutes rows (the first axis), each row stays intact
    TensorXd s = np::random::shuffle(a);
    check(has_shape(s, {3, 4}) && np::array_equal(np::sort(np::ravel(s)), np::arange(12)), "shuffle keeps values");
    check(np::array_equal(np::diff(s, 1), np::ones({3, 3})), "shuffle keeps rows intact");

    TensorXd pop = np::array({10, 20, 30, 40});
    TensorXd c1 = np::random::choice(pop, 8);              // with replacement
    TensorXd c2 = np::random::choice(pop, 4, false);       // without replacement
    // every draw equals some population entry: compare (8,1) with (1,4) by broadcasting
    TensorXd hit = np::any(np::equal(np::reshape(c1, {8, 1}), np::reshape(pop, {1, 4})), 1);
    check(has_shape(c1, {8}) && item(np::all(hit)) == 1, "choice draws from the population");
    check(np::array_equal(np::sort(c2), pop), "choice without replacement");
    std::cout << "seeded uniform(-1, 1, {2,3}):\n" << u1;
}

static void shape_basic() {
    section("Shape manipulation: shape, size, ndim, reshape, ravel, flatten");
    np::shape_t sh = np::shape(a);
    check(sh == np::shape_t({3, 4}) && np::size(a) == 12 && np::ndim(a) == 2, "shape / size / ndim");
    check(has_shape(np::reshape(np::arange(12), {2, -1}), {2, 6}), "reshape with -1");
    check(has_shape(np::ravel(a), {12}) && near(np::ravel(a), np::arange(12).vec_data()), "ravel");
    check(np::array_equal(np::flatten(a), np::ravel(a)), "flatten");
}

static void shape_dims() {
    section("Shape manipulation: changing dimensions (squeeze, expand_dims, atleast_2d, broadcast_to)");
    TensorXd t = np::reshape(np::arange(3), {1, 3, 1});
    check(has_shape(np::squeeze(t), {3}), "squeeze all");
    check(has_shape(np::squeeze(t, 0), {3, 1}), "squeeze axis 0");
    check(has_shape(np::expand_dims(np::arange(3), 0), {1, 3}), "expand_dims 0");
    check(has_shape(np::expand_dims(np::arange(3), -1), {3, 1}), "expand_dims -1");
    check(has_shape(np::atleast_2d(np::arange(3)), {1, 3}) && has_shape(np::atleast_2d(a), {3, 4}), "atleast_2d");
    TensorXd b = np::broadcast_to(np::array({1, 2, 3}), {2, 3});
    check(near(b, {1, 2, 3, 1, 2, 3}), "broadcast_to");
}

static void shape_transpose() {
    section("Shape manipulation: transpose-like (transpose, swapaxes, moveaxis)");
    TensorXd at = np::transpose(a);
    check(has_shape(at, {4, 3}) && near(at, {0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11}), "transpose 2-D");
    TensorXd c = np::reshape(np::arange(24), {2, 3, 4});
    TensorXd ct = np::transpose(c, {1, 0, 2});              // result axis i = input axis axes[i]
    check(has_shape(ct, {3, 2, 4}) && ct.vec_data()[4] == 12, "transpose with axes");
    check(has_shape(np::transpose(c), {4, 3, 2}), "transpose reverses axes by default");
    check(has_shape(np::swapaxes(c, 0, 2), {4, 3, 2}), "swapaxes");
    TensorXd mv = np::moveaxis(c, 0, -1);
    check(has_shape(mv, {3, 4, 2}) && mv.vec_data()[1] == 12, "moveaxis");
}

static void shape_join_split() {
    section("Shape manipulation: joining and splitting");
    TensorXd p = np::array({1, 2, 3, 4}, {2, 2}), q = np::array({5, 6, 7, 8}, {2, 2});
    check(near(np::concatenate({p, q}), {1, 2, 3, 4, 5, 6, 7, 8}), "concatenate axis 0");
    check(near(np::concatenate({p, q}, 1), {1, 2, 5, 6, 3, 4, 7, 8}), "concatenate axis 1");
    TensorXd st = np::stack({p, q});
    check(has_shape(st, {2, 2, 2}) && near(st, {1, 2, 3, 4, 5, 6, 7, 8}), "stack axis 0");
    check(has_shape(np::stack({p, q}, 2), {2, 2, 2}) && np::stack({p, q}, 2).vec_data()[1] == 5, "stack axis 2");
    check(near(np::vstack({np::array({1, 2}), np::array({3, 4})}), {1, 2, 3, 4})
          && has_shape(np::vstack({np::array({1, 2}), np::array({3, 4})}), {2, 2}), "vstack of 1-D");
    check(near(np::hstack({np::array({1, 2}), np::array({3})}), {1, 2, 3}), "hstack 1-D");
    check(has_shape(np::hstack({p, q}), {2, 4}), "hstack 2-D");

    auto parts = np::split_at(np::arange(6), {2, 5});      // [0 1] [2 3 4] [5]
    check(parts.size() == 3 && near(parts[0], {0, 1}) && near(parts[1], {2, 3, 4}) && near(parts[2], {5}), "split_at");
    auto cols = np::split(a, 2, 1);                         // two 3x2 halves
    check(cols.size() == 2 && near(cols[1], {2, 3, 6, 7, 10, 11}), "split into equal sections");
}

static void shape_tile_pad() {
    section("Shape manipulation: tiling, rearranging, padding");
    check(near(np::tile(np::array({1, 2}), {2, 2}), {1, 2, 1, 2, 1, 2, 1, 2})
          && has_shape(np::tile(np::array({1, 2}), {2, 2}), {2, 4}), "tile");
    check(near(np::repeat(np::array({1, 2}), 2), {1, 1, 2, 2}), "repeat flat");
    check(near(np::repeat(np::array({1, 2, 3, 4}, {2, 2}), 2, 0), {1, 2, 1, 2, 3, 4, 3, 4}), "repeat axis 0");
    check(near(np::flip(np::array({1, 2, 3})), {3, 2, 1}), "flip all");
    check(near(np::flip(a, 1), {3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8}), "flip axis 1");
    check(near(np::roll(np::array({1, 2, 3, 4}), 1), {4, 1, 2, 3}), "roll flat");
    check(has_shape(np::roll(a, 1), {3, 4}) && np::roll(a, 1).vec_data()[0] == 11, "roll flat keeps the shape");
    check(near(np::roll(a, -1, 0), {4, 5, 6, 7, 8, 9, 10, 11, 0, 1, 2, 3}), "roll axis 0");
    // pad_width = one {before, after} pair per axis, constant value
    TensorXd pd = np::pad(np::array({1, 2, 3, 4}, {2, 2}), {{1, 0}, {0, 1}}, 9.0);
    check(has_shape(pd, {3, 3}) && near(pd, {9, 9, 9, 1, 2, 9, 3, 4, 9}), "pad");
    std::cout << "pad:\n" << pd;
}

static void math_arithmetic() {
    section("Mathematical functions: arithmetic ufuncs");
    TensorXd x = np::array({-2, -0.5, 0.5, 3});
    check(near(np::negative(x), {2, 0.5, -0.5, -3}), "negative");
    check(near(np::positive(x), {-2, -0.5, 0.5, 3}), "positive");
    check(near(np::abs(x), {2, 0.5, 0.5, 3}), "abs");
    check(near(np::absolute(x), {2, 0.5, 0.5, 3}), "absolute");
    check(near(np::fabs(x), {2, 0.5, 0.5, 3}), "fabs");
    check(near(np::sign(np::array({-3, 0, 2})), {-1, 0, 1}), "sign");
    check(near(np::sqrt(np::array({4, 9})), {2, 3}), "sqrt");
    check(near(np::cbrt(np::array({-8, 27})), {-2, 3}, 1e-12), "cbrt");
    check(near(np::square(x), {4, 0.25, 0.25, 9}), "square");
    check(near(np::reciprocal(x), {-0.5, -2, 2, 1.0 / 3}), "reciprocal");

    TensorXd p = np::array({7, -7}), q = np::array({2, 2});
    check(near(np::add(p, q), {9, -5}), "add");
    check(near(np::add(p, 1.0), {8, -6}) && near(np::add(1.0, p), {8, -6}), "add with a scalar (both sides)");
    check(near(np::subtract(p, q), {5, -9}), "subtract");
    check(near(np::multiply(p, q), {14, -14}), "multiply");
    check(near(np::divide(p, q), {3.5, -3.5}), "divide");
    check(near(np::true_divide(p, 2.0), {3.5, -3.5}), "true_divide");
    check(near(np::floor_divide(p, q), {3, -4}), "floor_divide rounds toward -inf");
    check(near(np::power(q, np::array({3, 0.5})), {8, std::sqrt(2.0)}), "power");
    check(near(np::power(2.0, np::array({0, 1, 10})), {1, 2, 1024}), "power scalar base");
    check(near(np::mod(p, 3.0), {1, 2}), "mod takes the sign of the divisor");
    check(near(np::remainder(p, -3.0), {-2, -1}), "remainder");
    check(near(np::fmod(p, 3.0), {1, -1}), "fmod takes the sign of the dividend");
    // a broadcasting example: (2,1) op (1,3) -> (2,3)
    TensorXd outer_sum = np::add(np::array({0, 10}, {2, 1}), np::array({1, 2, 3}, {1, 3}));
    check(has_shape(outer_sum, {2, 3}) && near(outer_sum, {1, 2, 3, 11, 12, 13}), "binary ufuncs broadcast");
}

static void math_exp_log() {
    section("Mathematical functions: exponents and logarithms");
    check(near(np::exp(np::array({0, 1})), {1, M_E}), "exp");
    check(near(np::exp2(np::array({3, -1})), {8, 0.5}), "exp2");
    check(near(np::expm1(np::array({1e-10})), {1e-10}, 1e-20), "expm1 is accurate near 0");
    check(near(np::log(np::array({1, M_E})), {0, 1}), "log");
    check(near(np::log2(np::array({8, 0.5})), {3, -1}), "log2");
    check(near(np::log10(np::array({1000, 0.01})), {3, -2}, 1e-12), "log10");
    check(near(np::log1p(np::array({1e-10})), {1e-10}, 1e-20), "log1p is accurate near 0");
    // logaddexp(x, y) = log(exp(x) + exp(y)) without overflow
    check(near(np::logaddexp(np::array({1000, 0}), np::array({1000, std::log(3.0)})),
               {1000 + std::log(2.0), std::log(4.0)}, 1e-9), "logaddexp");
}

static void math_trig() {
    section("Mathematical functions: trigonometric and hyperbolic");
    TensorXd t = np::array({0, M_PI / 6, M_PI / 4});
    check(near(np::sin(t), {0, 0.5, std::sqrt(0.5)}, 1e-12), "sin");
    check(near(np::cos(t), {1, std::sqrt(3.0) / 2, std::sqrt(0.5)}, 1e-12), "cos");
    check(near(np::tan(t), {0, 1 / std::sqrt(3.0), 1}, 1e-12), "tan");
    check(near(np::arcsin(np::array({0.5})), {M_PI / 6}, 1e-12), "arcsin");
    check(near(np::arccos(np::array({0.5})), {M_PI / 3}, 1e-12), "arccos");
    check(near(np::arctan(np::array({1})), {M_PI / 4}, 1e-12), "arctan");
    // arctan2(y, x) picks the quadrant
    check(near(np::arctan2(np::array({1, 1}), np::array({1, -1})), {M_PI / 4, 3 * M_PI / 4}, 1e-12), "arctan2");
    check(near(np::hypot(np::array({3, 5}), np::array({4, 12})), {5, 13}), "hypot");
    check(near(np::deg2rad(np::array({180, 90})), {M_PI, M_PI / 2}), "deg2rad");
    check(near(np::rad2deg(np::array({M_PI})), {180}), "rad2deg");
    // sinc(x) = sin(pi x) / (pi x), sinc(0) = 1
    check(near(np::sinc(np::array({0, 0.5, 1})), {1, 2 / M_PI, 0}, 1e-12), "sinc");

    TensorXd h = np::array({0, 1});
    double e = M_E;
    check(near(np::sinh(h), {0, (e - 1 / e) / 2}, 1e-12), "sinh");
    check(near(np::cosh(h), {1, (e + 1 / e) / 2}, 1e-12), "cosh");
    check(near(np::tanh(h), {0, (e * e - 1) / (e * e + 1)}, 1e-12), "tanh");
    check(near(np::arcsinh(np::sinh(h)), {0, 1}, 1e-12), "arcsinh inverts sinh");
    check(near(np::arccosh(np::array({1, (e + 1 / e) / 2})), {0, 1}, 1e-12), "arccosh");
    check(near(np::arctanh(np::array({0, 0.5})), {0, 0.5 * std::log(3.0)}, 1e-12), "arctanh");
}

static void math_rounding() {
    section("Mathematical functions: rounding");
    TensorXd r = np::array({-1.5, -0.5, 0.5, 1.5, 2.7});
    check(near(np::floor(r), {-2, -1, 0, 1, 2}), "floor");
    check(near(np::ceil(r), {-1, -0, 1, 2, 3}), "ceil");
    check(near(np::trunc(r), {-1, 0, 0, 1, 2}), "trunc");
    check(near(np::fix(r), {-1, 0, 0, 1, 2}), "fix (round toward zero)");
    check(near(np::rint(r), {-2, -0, 0, 2, 3}), "rint rounds half to even");
    check(near(np::round(r), {-2, -0, 0, 2, 3}), "round");
    check(near(np::round(np::array({3.14159, 2.71828}), 2), {3.14, 2.72}, 1e-12), "round to 2 decimals");
    check(near(np::around(np::array({1234.5}), -2), {1200}), "around to -2 decimals");
}

static void math_misc() {
    section("Mathematical functions: miscellaneous (clip, maximum/minimum, fmax/fmin, copysign, nan_to_num)");
    check(near(np::clip(np::array({-5, 0.5, 5}), 0, 1), {0, 0.5, 1}), "clip");
    TensorXd x = np::array({1, NaN, 3}), y = np::array({2, 2, NaN});
    // maximum / minimum propagate a NaN from either argument, as NumPy does; fmax / fmin ignore NaN
    TensorXd mx = np::maximum(x, y), mn = np::minimum(x, y);
    check(mx.vec_data()[0] == 2 && std::isnan(mx.vec_data()[1]) && std::isnan(mx.vec_data()[2]), "maximum");
    check(mn.vec_data()[0] == 1 && std::isnan(mn.vec_data()[1]) && std::isnan(mn.vec_data()[2]), "minimum");
    check(near(np::fmax(x, y), {2, 2, 3}), "fmax ignores NaN");
    check(near(np::fmin(x, y), {1, 2, 3}), "fmin ignores NaN");
    check(near(np::copysign(np::array({1, 2}), np::array({-0.0, 3})), {-1, 2}), "copysign");
    check(near(np::nan_to_num(np::array({NaN, Inf, -Inf, 4})), {0, 1e308, -1e308, 4}, 0), "nan_to_num defaults");
    check(near(np::nan_to_num(np::array({NaN, Inf, -Inf}), -1, 99, -99), {-1, 99, -99}), "nan_to_num custom");
}

static void logic_tests() {
    section("Logic functions: value tests (isnan, isinf, isfinite, signbit)");
    TensorXd v = np::array({1, NaN, Inf, -Inf, -0.0});
    check(near(np::isnan(v), {0, 1, 0, 0, 0}), "isnan");
    check(near(np::isinf(v), {0, 0, 1, 1, 0}), "isinf");
    check(near(np::isfinite(v), {1, 0, 0, 0, 1}), "isfinite");
    check(near(np::signbit(v), {0, 0, 0, 1, 1}), "signbit sees -0.0");
}

static void logic_compare() {
    section("Logic functions: comparison and logical operations (results are 0/1)");
    TensorXd x = np::array({1, 2, 3}), y = np::array({3, 2, 1});
    check(near(np::greater(x, y), {0, 0, 1}), "greater");
    check(near(np::greater_equal(x, y), {0, 1, 1}), "greater_equal");
    check(near(np::less(x, y), {1, 0, 0}), "less");
    check(near(np::less_equal(x, 2.0), {1, 1, 0}), "less_equal with a scalar");
    check(near(np::equal(x, y), {0, 1, 0}), "equal");
    check(near(np::not_equal(x, y), {1, 0, 1}), "not_equal");
    TensorXd p = np::array({0, 0, 1, 1}), q = np::array({0, 1, 0, 1});
    check(near(np::logical_and(p, q), {0, 0, 0, 1}), "logical_and");
    check(near(np::logical_or(p, q), {0, 1, 1, 1}), "logical_or");
    check(near(np::logical_xor(p, q), {0, 1, 1, 0}), "logical_xor");
    check(near(np::logical_not(np::array({0, 2})), {1, 0}), "logical_not");

    // isclose: |a - b| <= atol + rtol * |b|; allclose: all of them; array_equal: exact
    TensorXd b = np::array({1 + 1e-7, 2, 3.1});
    check(near(np::isclose(x, b), {1, 1, 0}), "isclose");
    check(near(np::isclose(x, b, 0.05), {1, 1, 1}), "isclose with rtol");
    check(!np::allclose(x, b) && np::allclose(x, b, 0.05), "allclose");
    check(np::array_equal(x, np::array({1, 2, 3})) && !np::array_equal(x, np::array({1, 2, 3}, {1, 3})),
          "array_equal compares shape and values");
    // truth tests over axes
    TensorXd m = np::array({1, 0, 1, 1}, {2, 2});
    check(item(np::any(m)) == 1 && item(np::all(m)) == 0, "any / all");
    check(near(np::all(m, 1), {0, 1}) && near(np::any(np::zeros({2, 2}), 0), {0, 0}), "all / any along an axis");
}

static void logic_where() {
    section("Logic functions: where (element-wise select)");
    TensorXd c = np::greater(a, 5.0);
    TensorXd w = np::where(c, a, np::negative(a));          // a > 5 ? a : -a
    check(near(w, {0, -1, -2, -3, -4, -5, 6, 7, 8, 9, 10, 11}), "where(cond, a, b)");
    check(near(np::where(np::array({1, 0, 1}), 1.0, -1.0), {1, -1, 1}), "where(cond, scalar, scalar)");
}

static void reduce_sums() {
    section("Statistics and reductions: sums, products, extremes");
    check(item(np::sum(a)) == 66 && has_shape(np::sum(a), {1}), "sum all");
    check(near(np::sum(a, 0), {12, 15, 18, 21}), "sum axis 0");
    check(near(np::sum(a, -1), {6, 22, 38}), "sum axis -1");
    check(has_shape(np::sum(a, 1, true), {3, 1}), "sum keepdims");
    check(has_shape(np::sum(a, np::None, true), {1, 1}), "sum all, keepdims");
    check(item(np::prod(np::array({1, 2, 3, 4}))) == 24 && near(np::prod(a, 1), {0, 840, 7920}), "prod");
    check(item(np::max(a)) == 11 && near(np::max(a, 0), {8, 9, 10, 11}), "max");
    check(item(np::min(a)) == 0 && near(np::min(a, 1), {0, 4, 8}), "min");
    check(near(np::amax(a, 1), {3, 7, 11}) && near(np::amin(a, 0), {0, 1, 2, 3}), "amax / amin");
    check(near(np::ptp(a, 1), {3, 3, 3}) && item(np::ptp(a)) == 11, "ptp (peak to peak)");
    check(near(np::count_nonzero(a, 1), {3, 4, 4}) && item(np::count_nonzero(a)) == 11, "count_nonzero");
    // NaN-ignoring variants
    TensorXd x = np::array({1, NaN, 2});
    check(item(np::nansum(x)) == 3 && item(np::nanmean(x)) == 1.5, "nansum / nanmean");
    check(near(np::nansum(np::array({NaN, 1, 2, 3}, {2, 2}), 0), {2, 4}), "nansum axis 0");
    check(near(np::nanmean(np::array({NaN, 1, 2, 3}, {2, 2}), 1), {1, 2.5}), "nanmean axis 1");
    // logsumexp = log(sum(exp(x))), stable for large x
    check(near(np::logsumexp(np::array({0, std::log(3.0)})), {std::log(4.0)}, 1e-12), "logsumexp");
    check(near(np::logsumexp(np::array({1000, 1000}, {1, 2}), 1), {1000 + std::log(2.0)}, 1e-9), "logsumexp axis");
}

static void reduce_stats() {
    section("Statistics and reductions: averages, variances, order statistics");
    TensorXd v = np::array({1, 2, 3, 4});
    check(near(np::mean(a, 1), {1.5, 5.5, 9.5}) && item(np::mean(v)) == 2.5, "mean");
    check(near(np::var(v), {1.25}) && near(np::var(v, np::None, false, 1), {5.0 / 3}, 1e-12), "var (ddof 0 and 1)");
    check(near(np::std(v), {std::sqrt(1.25)}, 1e-12), "std");
    check(near(np::std(a, 0, false, 1), {4, 4, 4, 4}, 1e-12), "std axis 0, ddof 1");
    // weighted average: (1*3 + 2*1 + 3*0) / (3 + 1 + 0)
    check(near(np::average(np::array({1, 2, 3}), np::array({3, 1, 0})), {1.25}), "average with weights");
    check(near(np::average(a, np::array({1, 0, 0, 1}), 1), {1.5, 5.5, 9.5}), "average along an axis");
    // quantile uses linear interpolation (NumPy's default)
    check(near(np::quantile(v, 0.25), {1.75}), "quantile");
    check(near(np::quantile(a, 0.5, 1), {1.5, 5.5, 9.5}), "quantile axis 1");
    check(near(np::percentile(v, 50), {2.5}) && near(np::percentile(v, 100), {4}), "percentile");
    check(near(np::median(np::array({3, 1, 2})), {2}) && near(np::median(a, 0), {4, 5, 6, 7}), "median");
}

static void reduce_cumulative() {
    section("Statistics and reductions: cumulative and differences");
    TensorXd v = np::array({1, 2, 3, 4});
    check(near(np::cumsum(v), {1, 3, 6, 10}), "cumsum");
    check(near(np::cumsum(a, 0), {0, 1, 2, 3, 4, 6, 8, 10, 12, 15, 18, 21}), "cumsum axis 0");
    check(has_shape(np::cumsum(a), {12}) && np::cumsum(a).vec_data()[11] == 66, "cumsum flattens with None");
    check(near(np::cumprod(v), {1, 2, 6, 24}), "cumprod");
    check(near(np::cumprod(np::array({1, 2, 3, 4}, {2, 2}), 1), {1, 2, 3, 12}), "cumprod axis 1");
    check(near(np::diff(np::array({1, 4, 9, 16})), {3, 5, 7}), "diff");
    check(near(np::diff(a, 0), std::vector<double>(8, 4.0)) && has_shape(np::diff(a, 0), {2, 4}), "diff axis 0");
}

static void histograms() {
    section("Statistics: histograms (bincount, histogram)");
    check(near(np::bincount(np::array({0, 1, 1, 3})), {1, 2, 0, 1}), "bincount");
    check(near(np::bincount(np::array({1}), 4), {0, 1, 0, 0}), "bincount minlength");
    // 2 bins over [0, 2]: [0, 1) and [1, 2] (the last bin is closed); 2.5 is outside
    check(near(np::histogram(np::array({0, 0.5, 1, 1.5, 2, 2.5}), 2, 0, 2), {2, 3}), "histogram");
}

static void sorting_searching() {
    section("Sorting, searching, counting");
    TensorXd v = np::array({3, 1, 4, 1, 5, 9, 2, 6});
    check(near(np::sort(v), {1, 1, 2, 3, 4, 5, 6, 9}), "sort");
    TensorXd m = np::array({3, 1, 2, 9, 7, 8}, {2, 3});
    check(near(np::sort(m, 0), {3, 1, 2, 9, 7, 8}) && near(np::sort(m), {1, 2, 3, 7, 8, 9}), "sort along axes");
    check(near(np::argsort(v), {1, 3, 6, 0, 2, 4, 7, 5}), "argsort (stable)");
    check(near(np::argsort(m, 1), {1, 2, 0, 1, 2, 0}), "argsort axis 1");
    check(item(np::argmax(v)) == 5 && item(np::argmin(v)) == 1, "argmax / argmin (first occurrence)");
    check(near(np::argmax(m, 1), {0, 0}) && near(np::argmin(m, 0), {0, 0, 0}), "argmax / argmin along an axis");
    check(has_shape(np::argmax(m, 1, true), {2, 1}), "argmax keepdims");
    check(near(np::unique(np::array({3, 1, 3, 2, 1})), {1, 2, 3}), "unique (sorted)");
    // insertion points into a sorted array (side = left)
    check(near(np::searchsorted(np::array({1, 3, 5, 7}), np::array({0, 3, 4, 8})), {0, 1, 2, 4}), "searchsorted");
    check(near(np::flatnonzero(np::array({0, 2, 0, 5})), {1, 3}), "flatnonzero");
    check(has_shape(np::flatnonzero(np::zeros({3})), {0}), "flatnonzero of zeros is empty");
    TensorXd aw = np::argwhere(np::array({0, 1, 2, 0}, {2, 2}));   // (N, ndim) coordinates
    check(has_shape(aw, {2, 2}) && near(aw, {0, 1, 1, 0}), "argwhere");
}

static void indexing() {
    section("Indexing routines: take, take_along_axis (plus getitem / setitem / slice / mask)");
    check(near(np::take(a, np::array({0, 5, 11})), {0, 5, 11}), "take flat");
    TensorXd tk = np::take(a, np::array({2, 0}), 1);
    check(has_shape(tk, {3, 2}) && near(tk, {2, 0, 6, 4, 10, 8}), "take along axis 1");
    check(near(np::take(a, np::array({-1}), 0), {8, 9, 10, 11}), "take with a negative index");
    // take_along_axis with argsort gives the sorted array
    TensorXd m = np::array({3, 1, 2, 9, 7, 8}, {2, 3});
    check(near(np::take_along_axis(m, np::argsort(m, 1), 1), {1, 2, 3, 7, 8, 9}), "take_along_axis");
    // top-1 per row via argmax keepdims
    check(near(np::take_along_axis(m, np::argmax(m, 1, true), 1), {3, 9}), "take_along_axis with argmax");

    // functional indexing (indexing.hpp): a[1:3, ::2] and a[a > 8] = 0
    TensorXd sub = np::getitem(a, {np::slice(1, 3), np::slice(0, 4, 2)});
    check(has_shape(sub, {2, 2}) && near(sub, {4, 6, 8, 10}), "getitem with slices");
    TensorXd b = a;
    np::setitem(b, {np::mask(np::greater(b, 8.0))}, 0.0);
    check(item(np::sum(b)) == 66 - 9 - 10 - 11, "setitem with a mask");
}

static void linear_algebra() {
    section("Linear algebra: matrix and vector products");
    TensorXd A = np::array({1, 2, 3, 4}, {2, 2}), B = np::array({5, 6, 7, 8}, {2, 2});
    check(near(np::matmul(A, B), {19, 22, 43, 50}), "matmul");
    check(near(np::dot(A, B), {19, 22, 43, 50}), "dot (2-D)");
    check(np::vdot(np::array({1, 2, 3}), np::array({4, 5, 6})) == 32, "vdot");
    check(near(np::inner(A, A), {5, 11, 11, 25}), "inner = A B^T");
    TensorXd o = np::outer(np::array({1, 2}), np::array({3, 4, 5}));
    check(has_shape(o, {2, 3}) && near(o, {3, 4, 5, 6, 8, 10}), "outer");
    TensorXd k = np::kron(A, np::eye(2));
    check(has_shape(k, {4, 4}) && near(k, {1, 0, 2, 0, 0, 1, 0, 2, 3, 0, 4, 0, 0, 3, 0, 4}), "kron");
    check(np::trace(A) == 5 && np::trace(A, 1) == 2, "trace");
    // tensordot: contract the last `axes` dims of a with the first `axes` dims of b
    TensorXd x = np::reshape(np::arange(6), {2, 3});
    check(near(np::tensordot(x, np::ones({2, 3})), {15}), "tensordot axes=2 (full contraction)");
    TensorXd td = np::tensordot(x, np::ones({3, 4}), 1);
    check(has_shape(td, {2, 4}) && near(td, {3, 3, 3, 3, 12, 12, 12, 12}), "tensordot axes=1 (matmul)");
    // np::einsum (linalg.hpp) expresses the same products
    check(np::allclose(np::einsum("ij,jk->ik", A, B), np::matmul(A, B)), "einsum matches matmul");
}

static void complex_dtype() {
    section("Complex numbers and dtype conversion");
    TensorXcd z = np::complex(np::array({1, 0, -1}), np::array({0, 2, -1}));   // [1, 2i, -1-i]
    check(near(np::real(z), {1, 0, -1}) && near(np::imag(z), {0, 2, -1}), "complex / real / imag");
    check(near(np::angle(z), {0, M_PI / 2, -3 * M_PI / 4}, 1e-12), "angle");
    check(near(np::absolute(z), {1, 2, std::sqrt(2.0)}, 1e-12), "absolute of complex");
    check(near(np::imag(np::conj(z)), {0, -2, 1}), "conj");

    TensorXf f = np::astype<float>(np::array({0.5, 1.5}));
    TensorXi i = np::astype<int>(np::array({2.9, -2.9}));                      // truncates like C++
    check(std::string(f.dtype()) == std::string(TensorXf().dtype()) && f.vec_data()[1] == 1.5f, "astype<float>");
    check(i.vec_data()[0] == 2 && i.vec_data()[1] == -2, "astype<int>");
    printf("dtypes: %s -> %s, %s; z = ", np::array({1}).dtype(), f.dtype(), i.dtype());
    std::cout << z;

    // np::line_t is the 1-D buffer type the reductions work on (std::vector<double>)
    np::line_t line = np::ravel(a).vec_data();
    check(line.size() == 12 && line[11] == 11, "line_t");
}

int main() {
#ifdef _WIN32
    setvbuf(stdout, nullptr, _IONBF, 0);
#else
    setvbuf(stdout, nullptr, _IOLBF, 0);
#endif
    creation_basic();
    creation_ranges();
    creation_matrices();
    random_sampling();
    shape_basic();
    shape_dims();
    shape_transpose();
    shape_join_split();
    shape_tile_pad();
    math_arithmetic();
    math_exp_log();
    math_trig();
    math_rounding();
    math_misc();
    logic_tests();
    logic_compare();
    logic_where();
    reduce_sums();
    reduce_stats();
    reduce_cumulative();
    histograms();
    sorting_searching();
    indexing();
    linear_algebra();
    complex_dtype();

    printf("\nsum(a, 0) = %s", str(np::sum(a, 0)).c_str());
    printf("%d/%d checks passed\n", checks - failed, checks);
    return failed ? 1 : 0;
}
