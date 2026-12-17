/*
    API example 01: Tensor<T>, numpy-style indexing, np::linalg and np::fft.

    Every public class, alias, method and function declared in tensor.hpp, indexing.hpp,
    linalg.hpp and fft.hpp is used below at least once, with its result printed or checked.
    The program is self-checking: it prints "N/N checks passed" and exits with 0 on success.

        g++ -std=c++20 -O1 -fopenmp -I <repo> examples/api/01_tensor_linalg_fft.cpp
*/
#include "tensorlib.hpp"
#include <cstdio>
#include <cmath>
#include <complex>
#include <iostream>
#include <limits>
#include <numbers>
#include <random>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

using cd = std::complex<double>;

static int checks = 0, failed = 0;
static void check(bool ok, const char * what) {
    checks++;
    if (!ok) { failed++; printf("FAILED: %s\n", what); }
}
static void section(const char * s) { printf("\n=== %s ===\n", s); }

static std::string shape_str(const std::vector<int> & s) {
    std::string out = "(";
    for (size_t i = 0 ; i < s.size() ; i++) out += std::to_string(s[i]) + (i + 1 < s.size() ? ", " : "");
    return out + ")";
}

// largest |a - b| over all elements (infinity if the shapes differ)
template <class A, class B>
static double maxdiff(const Tensor<A> & a, const Tensor<B> & b) {
    if (a.shape() != b.shape()) return std::numeric_limits<double>::infinity();
    double m = 0;
    for (size_t i = 0 ; i < a.vec_data().size() ; i++) {
        double d;
        if constexpr (tensor_detail::is_complex_v<A> || tensor_detail::is_complex_v<B>)
            d = std::abs(cd(a.vec_data()[i]) - cd(b.vec_data()[i]));
        else d = std::abs((double)a.vec_data()[i] - (double)b.vec_data()[i]);
        m = std::max(m, d);
    }
    return m;
}
template <class A, class B>
static bool close(const Tensor<A> & a, const Tensor<B> & b, double tol = 1e-9) { return maxdiff(a, b) < tol; }
static bool close(double a, double b, double tol = 1e-9) { return std::abs(a - b) < tol; }
static bool close(cd a, cd b, double tol = 1e-9) { return std::abs(a - b) < tol; }

// n x n identity of element type T
template <class T = double>
static Tensor<T> eye(int n) {
    Tensor<T> I(n, n);
    for (int i = 0 ; i < n ; i++) I(i, i) = T(1);
    return I;
}
// conjugate transpose of a matrix (plain transpose for real types)
template <class T>
static Tensor<T> adj(const Tensor<T> & x) {
    Tensor<T> t = x.transpose();
    if constexpr (tensor_detail::is_complex_v<T>) for (auto & v : t.vec_data()) v = std::conj(v);
    return t;
}

int main() {
#ifdef _WIN32
    setvbuf(stdout, nullptr, _IONBF, 0);
#else
    setvbuf(stdout, nullptr, _IOLBF, 0);
#endif

    // =====================================================================================
    section("Tensor: dtypes and aliases");
    // =====================================================================================
    // Tensor<T> is the n-d array; the aliases name the numpy dtypes.
    static_assert(std::is_same_v<TensorXd, Tensor<double>>);
    static_assert(std::is_same_v<TensorXd::value_type, double>);    // element type
    TensorXd  td({1.5, -2.0}, {2});                                  // float64 (default dtype)
    TensorXf  tf({1.5f, -2.0f}, {2});                                // float32
    TensorXi  ti({1, 2, 3, 4}, {2, 2});                              // int32
    TensorXl  tl({10, 20}, {2});                                     // int64
    TensorXu8 tu({0, 1, 1}, {3});                                    // uint8 (masks)
    TensorXcd tc({cd(1, 2), cd(3, -1)}, {2});                        // complex128
    TensorXcf tcf({std::complex<float>(1, 1)}, {1});                 // complex64
    printf("dtypes: %s %s %s %s %s %s %s\n", TensorXd::dtype(), TensorXf::dtype(), TensorXi::dtype(),
        TensorXl::dtype(), TensorXu8::dtype(), TensorXcd::dtype(), TensorXcf::dtype());
    check(std::string(TensorXd::dtype()) == "float64" && std::string(TensorXf::dtype()) == "float32", "dtype float");
    check(std::string(TensorXi::dtype()) == "int32" && std::string(TensorXl::dtype()) == "int64", "dtype int");
    check(std::string(TensorXu8::dtype()) == "uint8", "dtype uint8");
    check(std::string(TensorXcd::dtype()) == "complex128" && std::string(TensorXcf::dtype()) == "complex64",
        "dtype complex");
    std::cout << "complex128: " << tc << "complex64: " << tcf << "uint8: " << tu;

    // astype converts the element type (complex -> real keeps the real part, like numpy)
    TensorXi td_as_int = td.astype<std::int32_t>();              // 1.5 -> 1, -2.0 -> -2 (truncation)
    TensorXd tc_real = tc.astype<double>();
    TensorXcd ti_cplx = ti.astype<cd>();
    check(td_as_int(0) == 1 && td_as_int(1) == -2, "astype float64 -> int32 truncates");
    check(tc_real(0) == 1.0 && tc_real(1) == 3.0, "astype complex -> real takes the real part");
    check(ti_cplx(1, 1) == cd(4, 0), "astype int -> complex");
    check(tf.astype<double>()(0) == 1.5 && tl.astype<float>()(1) == 20.0f, "astype float32 / int64");

    // mixed-dtype arithmetic promotes like numpy: int + float -> float, real * complex -> complex
    auto promoted = ti + ti.astype<float>();                     // Tensor<float>
    auto cmix = td * tc;                                         // Tensor<complex<double>>
    static_assert(std::is_same_v<decltype(promoted), TensorXf>);
    static_assert(std::is_same_v<decltype(cmix), TensorXcd>);
    check(promoted(1, 0) == 6.0f && cmix(0) == cd(1.5, 3.0), "mixed-dtype promotion");
    auto mixsub = tl - td.astype<std::int64_t>();                // same dtype: plain int64
    auto mixdiv = ti / ti.astype<double>();                      // int32 / float64 -> float64
    check(mixsub(0) == 9 && mixdiv(1, 1) == 1.0, "mixed - and /");

    // =====================================================================================
    section("Tensor: construction");
    // =====================================================================================
    TensorXd empty;                                              // rank 0, no elements
    TensorXd z23(2, 3);                                          // zeros of shape (2, 3)
    TensorXd zv(std::vector<int>{3, 2});                         // shape given as a vector
    TensorXd fromvec({1, 2, 3, 4, 5, 6}, {2, 3});                // data (row-major) + shape
    std::vector<double> buffer = {7, 8, 9, 10};
    TensorXd moved(std::move(buffer), {2, 2});                   // takes the buffer without a copy
    const double raw[] = {1, 0, 0, 1};
    const double * rawp = raw;
    TensorXd fromptr(rawp, {2, 2});                              // copies from a raw pointer
    TensorXd copy = fromvec;                                     // deep copy
    TensorXd stolen = std::move(copy);                           // move
    printf("empty dim %d len %d, z23 %s, zv %s\n", empty.dim(), empty.len(), shape_str(z23.shape()).c_str(),
        shape_str(zv.shape()).c_str());
    check(empty.dim() == 0 && empty.len() == 0, "default tensor is empty");
    check(z23.shape() == std::vector<int>({2, 3}) && z23.len() == 6 && z23.dim() == 2, "shape/len/dim");
    check(zv.shape() == std::vector<int>({3, 2}), "shape from a vector");
    check(moved(1, 1) == 10 && fromptr(1, 1) == 1 && stolen(1, 2) == 6, "data constructors");

    // =====================================================================================
    section("Tensor: filling and generators");
    // =====================================================================================
    TensorXd f(2, 2);
    f.init_val(3.5);                                             // every element = 3.5
    check(f.sum().item() == 14.0, "init_val");
    f.ones();                                                    // every element = 1
    check(f.sum().item() == 4.0, "ones");
    f.zeros();                                                   // every element = 0
    check(f.sum().item() == 0.0, "zeros");

    TensorXd ar(5);
    ar.arange(5);                                                // 0, 1, 2, 3, 4 (the tensor's size is the count)
    TensorXd ar2(4);
    ar2.arange(2, 6);                                            // 2, 3, 4, 5: (lower, upper)
    TensorXd ls(5);
    ls.linspace(0.0, 1.0);                                       // 0, .25, .5, .75, 1 (endpoint included)
    TensorXd ls2(4);
    ls2.linspace(0.0, 1.0, false);                               // 0, .25, .5, .75 (endpoint excluded)
    std::cout << "arange(5): " << ar << "linspace(0, 1, 5): " << ls;
    check(ar(4) == 4.0 && ar2(0) == 2.0 && ar2(3) == 5.0, "arange");
    check(close(ls(1), 0.25) && close(ls(4), 1.0) && close(ls2(3), 0.75), "linspace");

    // randn / random fill from Math::mt (std::mt19937_64, seeded from std::random_device, so the values
    // change from run to run: use np::random with a seed for reproducible data). Only properties are checked.
    TensorXd rn(3, 4);
    rn.randn(0.0, 1.0);                                          // normal(mean, std)
    bool finite = true;
    for (double v : rn.vec_data()) finite = finite && std::isfinite(v);
    check(finite && rn.shape() == std::vector<int>({3, 4}), "randn fills every element");
    TensorXd ru(3, 4);
    ru.random(std::uniform_real_distribution<double>(10.0, 11.0)); // any <random> distribution
    // note: random() adds a small uniform offset in [-1, 1] to each draw (see the report), so the values
    // lie in [9, 12] here rather than [10, 11]
    check(ru.min().item() >= 9.0 && ru.max().item() <= 12.0, "random with a distribution");

    // =====================================================================================
    section("Tensor: element access, reshape, clear");
    // =====================================================================================
    TensorXd e(2, 3);
    e(0, 1) = 5.0;                                               // operator(): writable reference
    e.operator()(1, 2) = 7.0;                                    // the same call written out
    e({1, 0}) = -1.0;                                            // coordinates as a vector
    e.at(0, 0) = 2.0;                                            // at(): also works on a const tensor
    e.assign({0, 2}, 9.0);                                       // assign(coords, value)
    const TensorXd & ce = e;
    printf("e(0,1)=%g e.at(1,2)=%g e.at({1,0})=%g\n", ce.at(0, 1), ce.at(1, 2), ce.at({1, 0}));
    check(ce.at(0, 1) == 5.0 && ce.at(1, 2) == 7.0 && ce.at({1, 0}) == -1.0 && ce.at(0, 2) == 9.0, "element access");

    // vec_data(): the underlying std::vector; c_data(): a raw pointer to it
    check(e.vec_data().size() == 6 && e.c_data()[1] == 5.0, "vec_data / c_data");
    e.c_data()[3] = -4.0;                                        // writes element (1, 0)
    check(e(1, 0) == -4.0, "write through c_data");

    // item(): the value of a one-element tensor
    TensorXd one({42.0}, {1});
    check(one.item() == 42.0, "item");
    bool threw = false;
    try { (void)e.item(); } catch (const std::invalid_argument &) { threw = true; }
    check(threw, "item on a multi-element tensor throws");

    // reshape keeps the data (no copy); variadic or vector form
    TensorXd r(6);
    r.arange(6);
    r.reshape(2, 3);
    check(r.shape() == std::vector<int>({2, 3}) && r(1, 0) == 3.0, "reshape(2, 3)");
    r.reshape(std::vector<int>{3, 2});
    check(r.shape() == std::vector<int>({3, 2}) && r(1, 0) == 2.0, "reshape({3, 2})");
    r.info("  ");                                                // prints rank and shape

    // assigning a scalar makes a one-element tensor of shape (1)
    TensorXd s;
    s = 3.0;
    check(s.shape() == std::vector<int>({1}) && s.item() == 3.0, "operator=(scalar)");

    TensorXd big(100, 100);
    big.clear();                                                 // releases the memory
    check(big.vec_data().empty() && big.shape().empty(), "clear");

    // test(): a debugging helper that prints the slicing bounds of
    // (1, Range(begin, 3), Range(-3, end), _) for a tensor of rank >= 4
    TensorXd r4(2, 4, 5, 6);
    r4.test();

    // =====================================================================================
    section("Tensor: arithmetic and comparison operators");
    // =====================================================================================
    TensorXd A({1, 2, 3, 4, 5, 6}, {2, 3});
    TensorXd row({10, 20, 30}, {3});
    TensorXd col({100, 200}, {2, 1});
    TensorXd sum1 = A + row;                                     // broadcasting (2,3) + (3)
    TensorXd sum2 = A + col;                                     // (2,3) + (2,1)
    TensorXd diff = A - 1.0, rdiff = 10.0 - A;                   // tensor-scalar and scalar-tensor
    TensorXd prod = 2.0 * A, quot = A / 2.0, rquot = 12.0 / A;
    TensorXd chain = A * A + A - A / A;                          // temporaries reuse their buffers
    std::cout << "A + row:\n" << sum1 << "A + col:\n" << sum2;
    check(sum1(1, 2) == 36.0 && sum2(1, 0) == 204.0, "broadcast +");
    check(diff(0, 0) == 0.0 && rdiff(1, 2) == 4.0 && prod(1, 1) == 10.0, "scalar - and *");
    check(quot(0, 1) == 1.0 && rquot(0, 2) == 4.0, "scalar /");
    check(chain(1, 2) == 36.0 + 6.0 - 1.0, "chained expression");
    check(((A + 1.0) - (A * 1.0))(0, 0) == 1.0 && (1.0 + A)(0, 0) == 2.0 && (A * A)(1, 2) == 36.0,
        "rvalue operators");
    check(((A + 0.0) / (A + 0.0))(1, 1) == 1.0 && (2.0 - (A + 0.0))(0, 0) == 1.0, "rvalue / and -");
    check(((A + 0.0) * 3.0)(0, 1) == 6.0 && (3.0 * (A + 0.0))(0, 1) == 6.0, "rvalue * scalar");

    // compound assignment, with a scalar or a broadcast tensor
    TensorXd c = A;
    c += 1.0; c -= 2.0; c *= 3.0; c /= 3.0;                      // c = A - 1
    check(close(c, A - 1.0), "compound with scalars");
    c += row; c -= row; c *= row; c /= row;
    check(close(c, A - 1.0), "compound with tensors");

    // comparisons give 0/1 tensors of the same dtype (== uses a 1e-8 tolerance for floats)
    TensorXd gt = A > 3.0, ge = A >= 3.0, lt = A < 3.0, le = A <= 3.0, eqs = A == 3.0;
    TensorXd eqt = A == A, gtt = A > row, ltt = A < row, get = A >= A, let = A <= A;
    check(gt.sum().item() == 3 && ge.sum().item() == 4 && lt.sum().item() == 2 && le.sum().item() == 3, "cmp scalar");
    check(eqs.sum().item() == 1 && eqt.sum().item() == 6, "== scalar and tensor");
    check(gtt.sum().item() == 0 && ltt.sum().item() == 6 && get.sum().item() == 6 && let.sum().item() == 6,
        "cmp tensor");

    // integer and complex tensors support the same operators
    TensorXi ia({7, 8, 9}, {3});
    TensorXi iq = ia / 2;                                        // integer division
    check(iq(0) == 3 && iq(2) == 4 && (ia > 7).sum().item() == 2, "int32 arithmetic");
    TensorXcd zc = tc * tc;                                      // (1+2i)^2 = -3+4i
    check(zc(0) == cd(-3, 4), "complex arithmetic");

    // =====================================================================================
    section("Tensor: reductions and math");
    // =====================================================================================
    TensorXd R({1, 2, 3, 4, 5, 6}, {2, 3});
    check(R.sum().item() == 21 && close(R.mean().item(), 3.5), "sum / mean");
    check(close(R.var().item(), 35.0 / 12.0) && close(R.std().item(), std::sqrt(35.0 / 12.0)), "var / std (ddof=0)");
    check(R.max().item() == 6 && R.min().item() == 1, "max / min");
    TensorXd sum_ax0 = R.sum({0});                               // (3): column sums
    TensorXd mean_ax1 = R.mean({1}, true);                       // (2, 1): keepdims
    TensorXd var_ax0 = R.var({0}), std_ax1 = R.std({1});
    TensorXd max_ax1 = R.max({1}), min_ax0 = R.min({0}, true);
    std::cout << "R.sum({0}): " << sum_ax0 << "R.mean({1}, true):\n" << mean_ax1;
    check(close(sum_ax0, TensorXd({5, 7, 9}, {3})), "sum axis 0");
    check(close(mean_ax1, TensorXd({2, 5}, {2, 1})), "mean axis 1 keepdims");
    check(close(var_ax0, TensorXd({2.25, 2.25, 2.25}, {3})), "var axis 0");
    check(close(std_ax1, TensorXd({std::sqrt(2.0 / 3), std::sqrt(2.0 / 3)}, {2})), "std axis 1");
    check(close(max_ax1, TensorXd({3, 6}, {2})) && close(min_ax0, TensorXd({1, 2, 3}, {1, 3})), "max / min axis");

    TensorXd P({1, 4, 9}, {3});
    check(close(P.sqrt(), TensorXd({1, 2, 3}, {3})), "sqrt");
    check(close(P.square(), TensorXd({1, 16, 81}, {3})), "square");
    check(close(P.power(0.5), P.sqrt()), "power");
    check(close(P.log().exp(), P), "exp(log(x)) = x");
    check(close((P * -1.0).abs(), P), "abs");

    // =====================================================================================
    section("Tensor: shape operations, matmul, stack, pad, where");
    // =====================================================================================
    TensorXd M({1, 2, 3, 4, 5, 6}, {2, 3});
    TensorXd Mt = M.transpose();                                 // default permutation {1, 0}
    check(Mt.shape() == std::vector<int>({3, 2}) && Mt(2, 1) == 6.0, "transpose");
    TensorXd T3(2, 3, 4);
    T3.arange(24);
    // Tensor::transpose(axes) follows numpy: axis i of the result is axis axes[i] of the input.
    // Here (2, 3, 4) -> (4, 2, 3), and T3p(k, i, j) == T3(i, j, k).
    TensorXd T3p = T3.transpose({2, 0, 1});
    check(T3p.shape() == std::vector<int>({4, 2, 3}) && T3p(1, 0, 0) == T3(0, 0, 1) && T3p(3, 1, 2) == T3(1, 2, 3),
          "transpose with a permutation");
    check(close(T3p, np::transpose(T3, {2, 0, 1})), "Tensor::transpose(axes) = np::transpose(axes)");
    TensorXd T3s = T3.swapaxes(-1, -2);                          // (2, 4, 3)
    check(T3s.shape() == std::vector<int>({2, 4, 3}), "swapaxes");

    TensorXd MMt = TensorXd::matmul(M, Mt);                      // (2,3) x (3,2)
    TensorXd MMt2 = M & Mt;                                      // operator& is matmul
    check(close(MMt, TensorXd({14, 32, 32, 77}, {2, 2})) && close(MMt, MMt2), "matmul");
    TensorXd vecmat = TensorXd({1, 1}, {2}) & M;                 // 1-D lhs: (2) x (2,3) -> (3)
    check(close(vecmat, TensorXd({5, 7, 9}, {3})), "vector-matrix matmul");
    TensorXd batch(4, 2, 3);
    batch.init_val(1.0);
    TensorXd bmm = batch & Mt;                                   // (4,2,3) x (3,2) -> (4,2,2)
    check(bmm.shape() == std::vector<int>({4, 2, 2}) && bmm(3, 1, 1) == 15.0, "batched matmul");

    TensorXd st = TensorXd::stack({M, M * 2.0});                 // new axis 0: (2, 2, 3)
    TensorXd st1 = TensorXd::stack({M, M * 2.0}, 1);             // new axis 1: (2, 2, 3)
    check(st.shape() == std::vector<int>({2, 2, 3}) && st(1, 0, 0) == 2.0 && st1(0, 1, 0) == 2.0, "stack");

    TensorXd padded = TensorXd::pad(M, {{1, 1}, {0, 2}});        // zeros: 1 row above/below, 2 cols right
    std::cout << "pad(M):\n" << padded;
    check(padded.shape() == std::vector<int>({4, 5}) && padded(1, 0) == 1.0 && padded(0, 0) == 0.0, "pad");

    TensorXd mask_gt3 = M > 3.0;
    Container::coord_t where = TensorXd::where(mask_gt3);        // coordinates of the 1 entries
    printf("where(M > 3): %d hits, first at index %d = %s\n", where.size, where.index(0),
        shape_str(where.coordinate(0)).c_str());
    check(where.size == 3 && where.index(0) == 3 && where.coordinate(2) == std::vector<int>({1, 2}), "where");

    // legacy slicing with Math::Range (start, stop, step); a plain int picks one index (axis kept)
    TensorXd L(4, 5);
    L.arange(20);
    TensorXd sl = L.slice(Math::Range(1, 3), 2);                 // rows 1..2, column 2 -> (2, 1)
    TensorXd slc = L.slice(Math::Range(0, 3, 2));                // rows 0 and 2: ceil(3 / 2) = 2 rows
    check(slc.shape()[0] == 2 && slc(1, 0) == L(2, 0), "slice with a step that does not divide the length");
    TensorXd slv = L.slice(std::vector<Math::Range>{Math::Range(0, 4, 2), Math::Range(-2, Math::Range::end)});
    std::cout << "L.slice(Range(1,3), 2):\n" << sl;
    check(sl.shape() == std::vector<int>({2, 1}) && sl(1, 0) == 12.0, "slice (variadic)");
    check(slv.shape() == std::vector<int>({2, 2}) && slv(1, 0) == 13.0, "slice (vector of ranges)");

    // =====================================================================================
    section("numpy indexing: basic indices (views)");
    // =====================================================================================
    TensorXd a(2, 3, 4);
    a.arange(24);                                                // a[i, j, k] = 12 i + 4 j + k
    TensorXd a1 = a[{1}];                                        // integer: drops the axis -> (3, 4)
    TensorXd a2 = a[{_, np::slice(1, 3), -1}];                   // ":" , 1:3, -1 -> (2, 2)
    TensorXd a3 = a[{np::ellipsis, np::slice(0, 4, 2)}];         // "...", ::2 -> (2, 3, 2)
    TensorXd a4 = a[{np::newaxis, 0}];                           // None, 0 -> (1, 3, 4)
    TensorXd a5 = a[{np::colon, np::slice(2)}];                  // :, :2 -> (2, 2, 4)
    TensorXd a6 = a[{0, 0, np::slice(3, np::kSliceNone, -1)}];   // 3::-1 -> (4) reversed
    printf("a[1] %s  a[:,1:3,-1] %s  a[...,::2] %s  a[None,0] %s  a[:,:2] %s\n", shape_str(a1.shape()).c_str(),
        shape_str(a2.shape()).c_str(), shape_str(a3.shape()).c_str(), shape_str(a4.shape()).c_str(),
        shape_str(a5.shape()).c_str());
    check(a1.shape() == std::vector<int>({3, 4}) && a1(0, 0) == 12.0, "integer index");
    check(close(a2, TensorXd({7, 11, 19, 23}, {2, 2})), "slices and -1");
    check(a3.shape() == std::vector<int>({2, 3, 2}) && a3(1, 2, 1) == 22.0, "ellipsis and step");
    check(a4.shape() == std::vector<int>({1, 3, 4}), "newaxis");
    check(a5.shape() == std::vector<int>({2, 2, 4}), "colon and slice(stop)");
    check(close(a6, TensorXd({3, 2, 1, 0}, {4})), "negative step");

    // The building blocks, spelled out: Slice{start, stop, step}, NewAxis, EllipsisT, Index
    np::Slice every_other;                                       // defaults: start/stop = kSliceNone, step 1
    every_other.step = 2;
    np::NewAxis na{};
    np::EllipsisT ell{};
    std::vector<np::Index> idx = {np::Index(ell), np::Index(na), np::Index(every_other)};
    TensorXd a7 = a[idx];                                        // a[..., None, ::2] -> (2, 3, 1, 2)
    check(a7.shape() == std::vector<int>({2, 3, 1, 2}), "Slice / NewAxis / EllipsisT / Index");

    // Assigning through a basic index writes into a (a TensorIndexView is returned for lvalues)
    TensorXd w(3, 4);
    w.arange(12);
    TensorIndexView<double> v = w[{np::slice(0, 2), np::slice(1, 3)}];   // view: rows 0..1, cols 1..2
    printf("view: shape %s, dim %d, size %ld, strided %d, offset %ld, strides (%ld, %ld)\n",
        shape_str(v.shape()).c_str(), v.dim(), v.size(), (int)v.is_strided(), v.offset(), v.strides()[0],
        v.strides()[1]);
    check(v.shape() == std::vector<int>({2, 2}) && v.dim() == 2 && v.size() == 4, "view shape/dim/size");
    check(v.is_strided() && v.offset() == 1 && v.strides() == std::vector<long>({4, 1}), "view strides/offset");
    check(&v.base() == &w && np::shares_memory(w, v), "view base / shares_memory");
    check(v.at(1, 1) == 6.0 && v(0, 1) == 2.0 && v.at({-1, 0}) == 5.0, "view at / operator()");
    v.at(0, 0) = 100.0;                                          // element write goes to w(0, 1)
    check(w(0, 1) == 100.0, "write through view.at");
    v = 0.0;                                                     // fill
    check(w(0, 1) == 0.0 && w(1, 2) == 0.0 && w(2, 1) == 9.0, "view = scalar");
    v += 1.0; v *= 4.0; v -= 2.0; v /= 2.0;                      // (0 + 1) * 4 - 2, / 2 -> 1
    check(w(1, 1) == 1.0, "view compound scalar ops");
    TensorXd rowvals({10, 20}, {2});
    v = rowvals;                                                 // broadcast (2) over (2, 2)
    v += rowvals; v -= rowvals; v *= rowvals; v /= rowvals;      // back to 10, 20
    check(w(0, 1) == 10.0 && w(1, 2) == 20.0, "view = / op= tensor (broadcast)");
    TensorXd vcopy = v.get(), vcopy2 = v.copy(), vcopy3(v);      // copies, not views
    TensorXi vint = v.astype<std::int32_t>();
    vcopy(0, 0) = -1.0;
    check(w(0, 1) == 10.0 && close(vcopy2, vcopy3) && vint(1, 1) == 20, "get / copy / astype");
    TensorView<double> rv = w[{2}];                              // TensorView is an alias of TensorIndexView
    check(rv.shape() == std::vector<int>({4}) && rv[{np::slice(1, 2)}].item() == 9.0, "TensorView, view[], item");
    auto sub = v[{1}];                                           // indexing a view again keeps pointing at w
    sub = -5.0;
    check(w(1, 1) == -5.0 && w(1, 2) == -5.0, "nested view writes base");

    // overlapping assignment copies first, like numpy: x[1:] = x[:-1]
    TensorXd sh(5);
    sh.arange(5);
    sh[{np::slice(1, 5)}] = sh[{np::slice(0, 4)}];
    check(close(sh, TensorXd({0, 0, 1, 2, 3}, {5})), "overlapping view assignment");

    // arithmetic on views reads them into new tensors
    TensorXd va = v + 1.0, vb = 1.0 + v, vc = v * v, vd = v - rowvals, ve = rowvals / v, vm = v & v;
    // (view == view and tensor == view do not compile with MSVC: see the note on A == A above)
    TensorXd vcmp = v > 0.0, vcmp2 = v == 10.0, vlt = v < 0.0, vle = v <= rowvals, vge = v >= rowvals;
    std::cout << "view v:\n" << v;
    check(va(0, 0) == 11.0 && vb(0, 0) == 11.0 && vc(0, 0) == 100.0 && vd(0, 0) == 0.0, "view arithmetic");
    check(ve(0, 0) == 1.0 && vm.shape() == std::vector<int>({2, 2}), "view / and matmul");
    check(vcmp(0, 0) == 1.0 && vcmp2.sum().item() == 1 && vlt.sum().item() == 2, "view comparisons");
    check(vle(0, 0) == 1.0 && vge(0, 0) == 1.0, "view <= / >=");
    TensorXd vmat = v & eye(2), vmat2 = eye(2) & v;
    check(close(vmat, vmat2), "view & tensor");

    // On a const tensor (or a temporary), [] returns a copy instead of a view
    const TensorXd & cw = w;
    TensorXd cw_row = cw[{0}];
    TensorXd tmp_row = TensorXd(w)[{0}];
    check(close(cw_row, tmp_row), "indexing const / temporary tensors copies");

    // =====================================================================================
    section("numpy indexing: index arrays, masks, ix_, getitem / setitem");
    // =====================================================================================
    TensorXd b(4, 3);
    b.arange(12);                                                // b[i, j] = 3 i + j
    TensorXd fancy = b[{TensorXl({0, 0, 3}, {3})}];              // rows 0, 0, 3 -> (3, 3)
    TensorXd fancy2 = b[{{2, 1}, {0, 2}}];                       // pairs (2,0), (1,2) -> (2)
    TensorXd fancy3 = b[{_, std::vector<int>{2, 0}}];            // all rows, cols 2 and 0 -> (4, 2)
    TensorXd fancy4 = b[{TensorXd({-1.0}, {1}), 1}];             // float indices are rounded; -1 = last
    check(fancy.shape() == std::vector<int>({3, 3}) && fancy(2, 2) == 11.0, "integer array index");
    check(close(fancy2, TensorXd({6, 5}, {2})), "paired index lists");
    check(fancy3.shape() == std::vector<int>({4, 2}) && fancy3(3, 0) == 11.0, "vector<int> index");
    check(fancy4.shape() == std::vector<int>({1}) && fancy4.item() == 10.0, "float index array");

    np::IndexArray ia_rows;                                      // an index array built by hand
    ia_rows.values = {3, 1};
    ia_rows.shape = {2};
    TensorXd byhand = b[{np::Index(ia_rows)}];
    check(byhand.shape() == std::vector<int>({2, 3}) && byhand(0, 0) == 9.0, "IndexArray");

    np::IndexArray m = np::mask(b > 7.0);                        // boolean mask: non-zero = selected
    TensorXd picked = b[{m}];                                    // 1-D: 8, 9, 10, 11
    check(m.is_mask && close(picked, TensorXd({8, 9, 10, 11}, {4})), "mask read");
    TensorXu8 m8 = (b < 2.0).astype<std::uint8_t>();             // a uint8 mask works the same
    b[{np::mask(m8)}] = -1.0;                                    // masked assignment
    check(b(0, 0) == -1.0 && b(0, 1) == -1.0 && b(0, 2) == 2.0, "mask write");
    auto adv = b[{np::mask(b < 0.0)}];
    check(!adv.is_strided() && adv.size() == 2, "advanced view is not strided");
    adv *= -1.0;                                                 // compound assignment through a mask
    check(b(0, 0) == 1.0, "mask compound assignment");

    TensorXd mesh = b[np::ix_({{0, 3}, {0, 2}})];                // np.ix_: rows {0,3} x cols {0,2} -> (2, 2)
    check(close(mesh, TensorXd({1, 2, 9, 11}, {2, 2})), "ix_");

    TensorXd got = np::getitem(b, {np::slice(1, 3), 0});         // functional b[1:3, 0]
    np::setitem(b, {3, _}, 0.0);                                 // functional b[3, :] = 0
    check(close(got, TensorXd({3, 6}, {2})) && b[{3}].get().sum().item() == 0.0, "getitem / setitem");

    // =====================================================================================
    section("np::linalg: products and structure");
    // =====================================================================================
    using namespace np;
    static_assert(std::is_same_v<linalg::result_t<int>, double>);       // integers compute in float64
    static_assert(std::is_same_v<linalg::result_t<float>, float>);      // float32 stays float32
    static_assert(std::is_same_v<linalg::cplx, std::complex<double>>);
    TensorXd S3({4, 1, 2, 1, 3, 0, 2, 0, 5}, {3, 3});            // symmetric positive definite
    TensorXd G3({2, -1, 0, 1, 3, 1, 0, 1, 4}, {3, 3});           // general, invertible
    TensorXd x3({1, 2, 3}, {3});

    TensorXd mm = linalg::matmul(S3, G3);
    TensorXd mm_mixed = linalg::matmul(TensorXi({1, 0, 0, 1}, {2, 2}), TensorXd({1, 2, 3, 4}, {2, 2}));
    check(close(mm, S3 & G3) && mm_mixed(1, 1) == 4.0, "linalg::matmul (also mixed dtypes)");
    check(close(linalg::matrix_transpose(G3), G3.transpose()), "matrix_transpose");
    check(close(linalg::diagonal(G3), TensorXd({2, 3, 4}, {3})), "diagonal");
    check(close(linalg::diagonal(G3, 1), TensorXd({-1, 1}, {2})), "diagonal offset 1");
    check(linalg::trace(G3).item() == 9.0 && linalg::trace(G3, -1).item() == 2.0, "trace");
    TensorXd outer = linalg::outer(x3, TensorXd({1, -1}, {2}));
    check(outer.shape() == std::vector<int>({3, 2}) && outer(2, 1) == -3.0, "outer");
    check(linalg::vecdot(x3, x3).item() == 14.0, "vecdot");
    TensorXcd zz({cd(1, 1), cd(0, 2)}, {2});
    check(close(linalg::vecdot(zz, zz).item().real(), 6.0), "vecdot conjugates the first argument");
    TensorXd rows2({1, 2, 3, 4, 5, 6}, {2, 3});
    check(close(linalg::vecdot(rows2, x3), TensorXd({14, 32}, {2})), "vecdot broadcast along rows");
    check(close(linalg::tensordot(G3, S3).vec_data()[0], (G3 * S3).sum().item()), "tensordot axes=2: sum(a * b)");
    check(close(linalg::tensordot(G3, S3, 1), G3 & S3), "tensordot axes=1 is matmul");
    TensorXd md = linalg::multi_dot({G3, S3, G3});
    TensorXd md2 = linalg::multi_dot(std::vector<TensorXd>{x3, S3, x3});   // 1-D ends: x^T S x
    check(close(md, G3 & S3 & G3, 1e-9) && close(md2.vec_data()[0], (x3 & (S3 & x3)).vec_data()[0]), "multi_dot");
    TensorXd ex({1, 0, 0}, {3}), ey({0, 1, 0}, {3});
    check(close(linalg::cross(ex, ey), TensorXd({0, 0, 1}, {3})), "linalg::cross");
    check(close(np::cross(ey, ex), TensorXd({0, 0, -1}, {3})), "np::cross");
    // einsum: explicit output, implicit output, a list of operands, ellipsis
    check(close(np::einsum("ij,jk->ik", G3, S3), G3 & S3), "einsum matmul");
    check(close(np::einsum("ii", std::vector<TensorXd>{G3}).vec_data()[0], 9.0), "einsum trace");
    check(close(np::einsum("i,i->", x3, x3).vec_data()[0], 14.0), "einsum dot");
    check(close(np::einsum("...ij->...ji", a), a.swapaxes(-1, -2)), "einsum ellipsis transpose");

    // =====================================================================================
    section("np::linalg: determinants, solving, inverses");
    // =====================================================================================
    double dS = linalg::det(S3).item();                          // det returns shape (1); item() is the number
    printf("det(S3) = %g, det(G3) = %g\n", dS, linalg::det(G3).item());
    check(close(dS, 4 * 15 - 1 * 5 + 2 * (-6)), "det");          // = 43
    TensorXd stackdet = linalg::det(TensorXd::stack({S3, G3}));  // batched: shape (2)
    check(stackdet.shape() == std::vector<int>({2}) && close(stackdet(1), linalg::det(G3).item()), "batched det");
    check(close(linalg::det(TensorXi({2, 0, 0, 3}, {2, 2})).item(), 6.0), "det of an int32 matrix (float64)");
    Tensor<float> detf = linalg::det(TensorXf({2, 0, 0, 3}, {2, 2}));
    check(std::abs(detf.item() - 6.0f) < 1e-5f, "det of float32 stays float32");
    linalg::SlogdetResult<double> sl3 = linalg::slogdet(G3);
    check(close(sl3.sign.item() * std::exp(sl3.logabsdet.item()), linalg::det(G3).item()), "slogdet");

    TensorXd xs = linalg::solve(S3, x3);                         // S3 x = b
    check(close(S3 & xs, x3), "solve vector rhs");
    TensorXd Xs = linalg::solve(S3, G3);                         // several right-hand sides
    check(close(S3 & Xs, G3), "solve matrix rhs");
    TensorXd Si = linalg::inv(S3);
    check(close(S3 & Si, eye(3)), "inv");
    check(close(linalg::matrix_power(G3, 3), G3 & G3 & G3), "matrix_power 3");
    check(close(linalg::matrix_power(G3, 0), eye(3)), "matrix_power 0");
    check(close(linalg::matrix_power(G3, -2), linalg::inv(G3) & linalg::inv(G3)), "matrix_power -2");

    TensorXd Lc = linalg::cholesky(S3);                          // lower: S3 = L L^T
    TensorXd Uc = linalg::cholesky(S3, true);                    // upper: S3 = U^T U
    check(close(Lc & Lc.transpose(), S3) && Lc(0, 2) == 0.0, "cholesky lower");
    check(close(Uc.transpose() & Uc, S3), "cholesky upper");

    // LinAlgError on singular / non-definite input
    TensorXd sing({1, 2, 2, 4}, {2, 2});
    bool linerr = false;
    try { (void)linalg::inv(sing); }
    catch (const linalg::LinAlgError & err) { linerr = true; printf("inv: %s\n", err.what()); }
    check(linerr, "inv of a singular matrix throws LinAlgError");
    linerr = false;
    try { (void)linalg::cholesky(TensorXd({1, 2, 2, 1}, {2, 2})); }
    catch (const linalg::LinAlgError &) { linerr = true; }
    check(linerr, "cholesky of an indefinite matrix throws LinAlgError");

    // =====================================================================================
    section("np::linalg: factorizations");
    // =====================================================================================
    TensorXd A43({1, 2, 0, 3, -1, 4, 2, 2, 1, 0, 5, -2}, {4, 3});
    linalg::QRResult<double> qr = linalg::qr(A43);               // reduced: Q (4,3), R (3,3)
    check(close(qr.Q & qr.R, A43) && close(qr.Q.transpose() & qr.Q, eye(3)), "qr: A = QR, Q^T Q = I");
    check(std::abs(qr.R(2, 0)) < 1e-12, "qr: R upper triangular");
    auto qrc = linalg::qr(A43, "complete");                      // Q (4,4), R (4,3)
    check(qrc.Q.shape() == std::vector<int>({4, 4}) && close(qrc.Q & qrc.R, A43), "qr complete");
    auto qrr = linalg::qr(A43, "r");                             // R only
    check(close(qrr.R.abs(), qr.R.abs()), "qr mode r");

    linalg::SVDResult<double> sv = linalg::svd(A43);             // thin: U (4,3), S (3), Vt (3,3)
    std::cout << "singular values: " << sv.S;
    check(close((sv.U * sv.S) & sv.Vt, A43), "svd: A = U diag(S) Vt");
    check(sv.S(0) >= sv.S(1) && sv.S(1) >= sv.S(2), "svd: S descending");
    auto svf = linalg::svd(A43, true);                           // full_matrices: U (4,4), Vt (3,3)
    check(svf.U.shape() == std::vector<int>({4, 4}) && close(svf.U.transpose() & svf.U, eye(4)), "svd full");
    auto svn = linalg::svd(A43, false, false);                   // compute_uv = false
    check(close(svn.S, sv.S) && close(linalg::svdvals(A43), sv.S), "svd values only / svdvals");

    linalg::EighResult<double> eh = linalg::eigh(S3);            // ascending eigenvalues, eigenvector columns
    check(close(S3 & eh.eigenvectors, eh.eigenvectors * eh.eigenvalues), "eigh: A V = V diag(w)");
    check(close(linalg::eigvalsh(S3), eh.eigenvalues) && eh.eigenvalues(0) <= eh.eigenvalues(2), "eigvalsh");
    check(close(linalg::eigh(S3, "U").eigenvalues, eh.eigenvalues), "eigh UPLO=U");
    TensorXcd Hm({cd(2, 0), cd(1, -1), cd(1, 1), cd(3, 0)}, {2, 2});   // Hermitian, eigenvalues 1 and 4
    auto ehc = linalg::eigh(Hm);
    check(close(ehc.eigenvalues, TensorXd({1, 4}, {2})), "eigh complex Hermitian");
    check(close(Hm & ehc.eigenvectors, ehc.eigenvectors * ehc.eigenvalues.astype<cd>()), "eigh complex vectors");

    TensorXd B3({1, 2, 0, -2, 1, 0, 0, 0, 3}, {3, 3});           // eigenvalues 1 +- 2i and 3
    linalg::EigResult<cd> eg = linalg::eig(B3);                  // always complex
    TensorXcd B3c = B3.astype<cd>();
    check(close(B3c & eg.eigenvectors, eg.eigenvectors * eg.eigenvalues), "eig: A v = w v");
    TensorXcd ev = linalg::eigvals(B3);
    cd evsum = 0, evprod = 1;
    for (auto z : ev.vec_data()) { evsum += z; evprod *= z; }
    std::cout << "eigvals(B3): " << ev;
    check(close(evsum.real(), 5.0) && close(evprod.real(), linalg::det(B3).item()) && close(evprod.imag(), 0.0),
        "eigvals: sum = trace, product = det");
    linalg::SchurResult<cd> sc = linalg::schur(B3);              // B = Q T Q^H
    check(close(sc.Q & sc.T & adj(sc.Q), B3c) && std::abs(sc.T(2, 0)) < 1e-12, "schur");

    linalg::LUResult<double> lu = linalg::lu(G3);                // A = P L U
    check(close(lu.P & lu.L & lu.U, G3) && lu.L(0, 0) == 1.0 && lu.U(2, 0) == 0.0, "lu");
    auto lu_pl = linalg::lu(A43.transpose(), true);              // permute_l: L holds P L, P empty
    check(lu_pl.P.len() <= 0 && close(lu_pl.L & lu_pl.U, A43.transpose()), "lu permute_l (3x4)");
    linalg::LUFactor<double> luf = linalg::lu_factor(G3);        // factor once ...
    TensorXd xl = linalg::lu_solve(luf, x3);                     // ... solve many times
    TensorXd xlT = linalg::lu_solve(luf, x3, 1);                 // A^T x = b
    check(close(G3 & xl, x3) && close(G3.transpose() & xlT, x3) && luf.piv.size() == 3, "lu_factor / lu_solve");

    TensorXd xt = linalg::solve_triangular(Lc, x3, 0, true);     // L x = b (lower)
    TensorXd xtu = linalg::solve_triangular(Uc, x3);             // U x = b (upper, default)
    TensorXd xtt = linalg::solve_triangular(Lc, x3, 1, true);    // L^T x = b
    check(close(Lc & xt, x3) && close(Uc & xtu, x3) && close(Lc.transpose() & xtt, x3), "solve_triangular");
    TensorXd tri({7, 0, 5, 7}, {2, 2});                          // unit_diagonal: the 7s are read as 1
    check(close(linalg::solve_triangular(tri, TensorXd({7, 12}, {2}), 0, true, true), TensorXd({7, -23}, {2})),
        "solve_triangular unit_diagonal");
    linalg::ChoFactor<double> cf = linalg::cho_factor(S3);       // upper by default
    TensorXd xc = linalg::cho_solve(cf, x3);
    check(!cf.lower && close(S3 & xc, x3), "cho_factor / cho_solve");
    check(close(S3 & linalg::cho_solve(linalg::cho_factor(S3, true), G3), G3), "cho_factor lower, matrix rhs");

    TensorXd G4({4, 1, -2, 2, 1, 2, 0, 1, -2, 0, 3, -2, 2, 1, -2, -1}, {4, 4});
    linalg::HessenbergResult<double> hs = linalg::hessenberg(G4);
    check(close(hs.Q & hs.H & hs.Q.transpose(), G4) && std::abs(hs.H(3, 0)) < 1e-12 && std::abs(hs.H(2, 0)) < 1e-12,
        "hessenberg: A = Q H Q^T, H upper Hessenberg");
    check(linalg::hessenberg(G4, false).Q.len() <= 0, "hessenberg without Q");

    linalg::PolarResult<double> pr = linalg::polar(G3);          // A = U P
    check(close(pr.U & pr.P, G3) && close(pr.U.transpose() & pr.U, eye(3)) && close(pr.P, pr.P.transpose()),
        "polar right");
    auto prl = linalg::polar(G3, "left");                        // A = P U
    check(close(prl.P & prl.U, G3), "polar left");

    // =====================================================================================
    section("np::linalg: rank, pinv, lstsq, null space");
    // =====================================================================================
    TensorXd D3({1, 2, 3, 2, 4, 6, 1, 0, 1}, {3, 3});            // rank 2
    check(linalg::matrix_rank(D3).item() == 2 && linalg::matrix_rank(S3).item() == 3, "matrix_rank");
    check(linalg::matrix_rank(S3, -1, true).item() == 3 && linalg::matrix_rank(D3, 1e3).item() == 0,
        "matrix_rank hermitian / tol");
    TensorXd Dp = linalg::pinv(D3);
    check(close(D3 & Dp & D3, D3, 1e-9) && close(Dp & D3 & Dp, Dp, 1e-9), "pinv: Moore-Penrose conditions");
    check(close(linalg::pinv(S3, -1, true), linalg::inv(S3)), "pinv hermitian = inv for SPD");

    // fit y = 2 + 3 t exactly through 5 points
    TensorXd At({1, 0, 1, 1, 1, 2, 1, 3, 1, 4}, {5, 2});
    TensorXd yt({2, 5, 8, 11, 14}, {5});
    linalg::LstsqResult<double> ls_res = linalg::lstsq(At, yt);
    std::cout << "lstsq x: " << ls_res.x;
    check(close(ls_res.x, TensorXd({2, 3}, {2})) && ls_res.rank == 2 && ls_res.s.len() == 2, "lstsq");
    check(ls_res.residuals.len() == 1 && ls_res.residuals(0) < 1e-16, "lstsq residuals");
    auto ls_def = linalg::lstsq(D3, x3, 1e-10);                  // rank deficient: minimum-norm solution
    check(ls_def.rank == 2 && close(ls_def.x, Dp & x3, 1e-9), "lstsq rank deficient = pinv b");

    TensorXd ns = linalg::null_space(D3);                        // (3, 1)
    TensorXd on = linalg::orth(D3);                              // (3, 2)
    check(ns.shape() == std::vector<int>({3, 1}) && close(D3 & ns, TensorXd(3, 1), 1e-12), "null_space");
    check(on.shape() == std::vector<int>({3, 2}) && close(on.transpose() & on, eye(2)), "orth");

    // =====================================================================================
    section("np::linalg: norms and condition numbers");
    // =====================================================================================
    TensorXd vn({3, -4, 0}, {3});
    check(linalg::vector_norm(vn).item() == 5.0, "vector_norm 2");
    check(linalg::vector_norm(vn, 1).item() == 7.0 && linalg::vector_norm(vn, linalg::inf).item() == 4.0,
        "vector_norm 1 / inf");
    check(linalg::vector_norm(vn, -linalg::inf).item() == 0.0 && linalg::vector_norm(vn, 0).item() == 2.0,
        "vector_norm -inf / 0");
    TensorXd rows_norm = linalg::vector_norm(rows2, 2.0, 1);     // per row
    TensorXd rows_keep = linalg::vector_norm(rows2, 2.0, 1, true);
    check(close(rows_norm, TensorXd({std::sqrt(14.0), std::sqrt(77.0)}, {2})) &&
          rows_keep.shape() == std::vector<int>({2, 1}), "vector_norm along an axis");

    double fro = linalg::matrix_norm(G3).item();                 // "fro" by default
    check(close(fro, std::sqrt((G3 * G3).sum().item())), "matrix_norm fro");
    TensorXd svG = linalg::svdvals(G3);
    check(close(linalg::matrix_norm(G3, "nuc").item(), svG.sum().item()), "matrix_norm nuc");
    check(close(linalg::matrix_norm(G3, 2).item(), svG(0)) && close(linalg::matrix_norm(G3, -2).item(), svG(2)),
        "matrix_norm 2 / -2");
    check(close(linalg::matrix_norm(A43, 1).item(), 10.0) && close(linalg::matrix_norm(A43, linalg::inf).item(), 8.0),
        "matrix_norm 1 / inf (max column / row sum)");
    check(linalg::matrix_norm(TensorXd::stack({G3, S3}), "fro", true).shape() == std::vector<int>({2, 1, 1}),
        "matrix_norm batched keepdims");

    check(close(linalg::norm(vn), 5.0) && close(linalg::norm(G3), fro), "norm (no axis)");
    check(close(linalg::norm(G3, "nuc"), svG.sum().item()) && close(linalg::norm(vn, 1), 7.0), "norm with ord");
    check(close(linalg::norm(rows2, linalg::Ord(), 1), rows_norm), "norm along an axis");
    check(close(linalg::norm(rows2, "fro", std::vector<int>{0, 1}).vec_data()[0], linalg::norm(rows2)),
        "norm over two axes");

    // Ord: a number, "fro" or "nuc"; default-constructed = numpy's ord=None
    linalg::Ord ord_default, ord_p(3.0), ord_fro("fro"), ord_nuc("nuc");
    linalg::Ord::Kind k = ord_fro.kind;
    check(ord_default.kind == linalg::Ord::Default && ord_p.kind == linalg::Ord::P && ord_p.p == 3.0 &&
          k == linalg::Ord::Fro && ord_nuc.kind == linalg::Ord::Nuc, "Ord kinds");
    check(close(linalg::vector_norm(vn, ord_p).item(), std::cbrt(27.0 + 64.0)), "vector_norm p = 3");
    bool bad_ord = false;
    try { linalg::Ord bad("max"); (void)bad; } catch (const std::invalid_argument &) { bad_ord = true; }
    check(bad_ord, "invalid Ord string throws");

    check(close(linalg::cond(G3).item(), svG(0) / svG(2)), "cond (2-norm)");
    check(close(linalg::cond(G3, "fro").item(), linalg::norm(G3) * linalg::norm(linalg::inv(G3))), "cond fro");
    check(close(linalg::cond(G3, 1).item(), linalg::matrix_norm(G3, 1).item() *
          linalg::matrix_norm(linalg::inv(G3), 1).item()), "cond 1");

    // =====================================================================================
    section("np::linalg: tensor equations");
    // =====================================================================================
    TensorXd W6(6, 6);
    for (int i = 0 ; i < 6 ; i++) for (int j = 0 ; j < 6 ; j++) W6(i, j) = (i == j ? 5.0 : 0.0) + 1.0 / (1 + i + j);
    TensorXd W236 = W6;
    W236.reshape(2, 3, 6);                                       // a: (2, 3, 6)
    TensorXd bt({1, 2, 3, 4, 5, 6}, {2, 3});                     // b: (2, 3)
    TensorXd xt6 = linalg::tensorsolve(W236, bt);                // x: (6), tensordot(a, x, 1) = b
    check(xt6.shape() == std::vector<int>({6}) && close(linalg::tensordot(W236, xt6, 1), bt), "tensorsolve");
    // `axes` lists axes of a that are moved to the end first
    TensorXd W263 = W236.swapaxes(1, 2);                         // (2, 6, 3)
    TensorXd xt6c = linalg::tensorsolve(W263, bt, {1});          // axis 1 moved to the end: (2, 3, 6) again
    check(close(xt6c, xt6), "tensorsolve with axes");
    TensorXd W623 = W236.transpose({2, 0, 1});                   // (6, 2, 3): a 3-cycle, not a swap
    TensorXd xt6d = linalg::tensorsolve(W623, bt, {0});          // axis 0 moved to the end: (2, 3, 6) again
    check(close(xt6d, xt6), "tensorsolve with a cyclic axes move");
    TensorXd W6x = W6;
    W6x.reshape(6, 2, 3);
    TensorXd W6inv = linalg::tensorinv(W6x, 1);                  // shape a.shape[1:] + a.shape[:1] = (2, 3, 6)
    TensorXd W6inv_m = W6inv;
    W6inv_m.reshape(6, 6);
    check(W6inv.shape() == std::vector<int>({2, 3, 6}) && close(W6inv_m, linalg::inv(W6)), "tensorinv");
    TensorXd W2233 = W6;                                          // default ind = 2
    W2233.reshape(2, 3, 2, 3);
    check(linalg::tensorinv(W2233).shape() == std::vector<int>({2, 3, 2, 3}), "tensorinv ind=2");

    // =====================================================================================
    section("np::linalg: matrix functions");
    // =====================================================================================
    TensorXd Ssm = S3 * 0.2;                                     // keep the functions well scaled
    TensorXd E = linalg::expm(Ssm);
    check(close(linalg::logm(E), Ssm, 1e-9), "logm(expm(A)) = A");
    check(close(linalg::expm(TensorXd(3, 3)), eye(3)), "expm(0) = I");
    TensorXd diagA({1, 0, 0, 2}, {2, 2});
    check(close(linalg::expm(diagA), TensorXd({std::exp(1.0), 0, 0, std::exp(2.0)}, {2, 2})), "expm of a diagonal");
    TensorXd Sq = linalg::sqrtm(S3);
    check(close(Sq & Sq, S3, 1e-9), "sqrtm(A)^2 = A");
    check(close(linalg::fractional_matrix_power(S3, 0.5), Sq, 1e-9), "fractional_matrix_power 0.5 = sqrtm");
    check(close(linalg::fractional_matrix_power(S3, 2.0), S3 & S3, 1e-8), "fractional_matrix_power 2");
    TensorXd C = linalg::cosm(Ssm), Sn = linalg::sinm(Ssm);
    check(close((C & C) + (Sn & Sn), eye(3), 1e-9), "cosm^2 + sinm^2 = I");
    TensorXd Ch = linalg::coshm(Ssm), Sh = linalg::sinhm(Ssm);
    check(close((Ch & Ch) - (Sh & Sh), eye(3), 1e-9), "coshm^2 - sinhm^2 = I");
    check(close(Ch + Sh, E, 1e-9), "coshm + sinhm = expm");
    check(close(linalg::cosm(Ssm) & linalg::tanm(Ssm), Sn, 1e-9), "tanm = cosm^-1 sinm");
    check(close(Ch & linalg::tanhm(Ssm), Sh, 1e-9), "tanhm = coshm^-1 sinhm");
    // a real matrix with a negative eigenvalue has no real log: pass it as complex
    TensorXcd negI = eye<cd>(2) * cd(-1, 0);
    TensorXcd logneg = linalg::logm(negI);                       // i pi I
    check(close(logneg, eye<cd>(2) * cd(0, std::numbers::pi), 1e-9) && close(linalg::expm(logneg), negI, 1e-9),
        "complex logm / expm");

    // =====================================================================================
    section("np::fft: 1-D transforms");
    // =====================================================================================
    static_assert(std::is_same_v<fft::cplx, std::complex<double>>);
    TensorXd sig({1, 2, 0, -1, 3, 0.5, -2, 4}, {8});
    TensorXcd X = fft::fft(sig);
    // compare with the direct DFT X[k] = sum x[n] exp(-2 pi i k n / N)
    TensorXcd Xd(8);
    for (int kk = 0 ; kk < 8 ; kk++)
        for (int n = 0 ; n < 8 ; n++) Xd(kk) += sig(n) * std::polar(1.0, -2 * std::numbers::pi * kk * n / 8);
    std::cout << "fft(sig): " << X;
    check(close(X, Xd, 1e-12), "fft = direct DFT");
    check(close(fft::ifft(X), sig.astype<cd>(), 1e-12), "ifft(fft(x)) = x");
    TensorXcd Xpad = fft::fft(sig, 12);                          // zero-pad to 12
    TensorXcd Xcrop = fft::fft(sig, 4);                          // crop to 4
    check(Xpad.shape() == std::vector<int>({12}) && close(Xpad(0), cd(sig.sum().item(), 0)), "fft n (pad)");
    check(Xcrop.shape() == std::vector<int>({4}) && close(Xcrop(0), cd(2.0, 0)), "fft n (crop)");
    TensorXcd Xo = fft::fft(sig, -1, -1, "ortho");               // unitary: Parseval holds
    double e_t = (sig * sig).sum().item(), e_f = 0;
    for (auto z : Xo.vec_data()) e_f += std::norm(z);
    check(close(e_t, e_f, 1e-10), "ortho norm: Parseval");
    check(close(fft::ifft(fft::fft(sig, -1, -1, "forward"), -1, -1, "forward"), sig.astype<cd>(), 1e-12),
        "forward norm round trip");
    // any length works: 37 is prime (Bluestein's algorithm)
    TensorXd s37(37);
    for (int n = 0 ; n < 37 ; n++) s37(n) = std::sin(0.3 * n * n) + 0.1 * n;
    TensorXcd X37 = fft::fft(s37);
    cd direct = 0;
    for (int n = 0 ; n < 37 ; n++) direct += s37(n) * std::polar(1.0, -2 * std::numbers::pi * 5 * n / 37);
    check(std::abs(X37(5) - direct) < 1e-10 && close(fft::ifft(X37), s37.astype<cd>(), 1e-12), "fft prime length");
    // integer input works too (computed as complex128)
    check(close(fft::fft(TensorXi({1, 1, 1, 1}, {4})), TensorXcd({cd(4, 0), cd(0), cd(0), cd(0)}, {4})), "fft int32");

    // real-input transforms: n/2 + 1 bins
    TensorXcd Rx = fft::rfft(sig);
    check(Rx.shape() == std::vector<int>({5}) && close(Rx, X[{np::slice(0, 5)}].get(), 1e-12),
        "rfft = first half of fft");
    check(close(fft::irfft(Rx), sig, 1e-12), "irfft(rfft(x)) = x");
    TensorXd s7({1, -1, 2, 0, 3, 1, -2}, {7});                   // odd length: give n back to irfft
    check(close(fft::irfft(fft::rfft(s7), 7), s7, 1e-12), "irfft odd length");
    // Hermitian transforms: ihfft(x) = conj(rfft(x)) / n, hfft inverts it
    TensorXcd hx = fft::ihfft(sig);
    TensorXcd rconj = fft::rfft(sig);
    for (auto & z : rconj.vec_data()) z = std::conj(z) / 8.0;
    check(close(hx, rconj, 1e-12) && close(fft::hfft(hx, 8), sig, 1e-12), "hfft / ihfft");
    check(fft::swap_norm("backward") == "forward" && fft::swap_norm("forward") == "backward" &&
          fft::swap_norm("ortho") == "ortho", "swap_norm");

    // transforms along another axis of a 2-D array
    TensorXd sig2 = TensorXd::stack({sig, sig * 2.0}, 1);        // (8, 2): signals in columns
    TensorXcd X0 = fft::fft(sig2, -1, 0);
    check(close(X0[{_, 1}].get(), X * cd(2, 0), 1e-12), "fft along axis 0");

    // =====================================================================================
    section("np::fft: n-d transforms and helpers");
    // =====================================================================================
    TensorXd img({1, 2, 3, 4, 0, -1, 2, 5, 3, 3, -2, 1}, {3, 4});
    TensorXcd F2 = fft::fft2(img);
    TensorXcd Fn = fft::fftn(img);
    TensorXcd Frows = fft::fft(fft::fft(img, -1, 1), -1, 0);     // separable: rows then columns
    check(close(F2, Fn, 1e-12) && close(F2, Frows, 1e-12), "fft2 = fftn = fft per axis");
    check(close(F2(0, 0), cd(img.sum().item(), 0)), "fft2 DC term = sum");
    check(close(fft::ifft2(F2), img.astype<cd>(), 1e-12) && close(fft::ifftn(Fn), img.astype<cd>(), 1e-12),
        "ifft2 / ifftn round trip");
    TensorXcd Fs = fft::fftn(img, {4, 6});                       // zero-padded to (4, 6)
    check(Fs.shape() == std::vector<int>({4, 6}), "fftn with s");
    TensorXcd Fax = fft::fftn(img, {}, {0});                     // only axis 0
    check(close(Fax, fft::fft(img, -1, 0), 1e-12), "fftn with axes");
    TensorXcd R2 = fft::rfft2(img);                              // (3, 3): last axis halved
    TensorXcd Rn = fft::rfftn(img);
    check(R2.shape() == std::vector<int>({3, 3}) && close(R2, Rn, 1e-12), "rfft2 = rfftn");
    check(close(R2, F2[{_, np::slice(0, 3)}].get(), 1e-12), "rfft2 = first half of fft2");
    check(close(fft::irfft2(R2, {3, 4}), img, 1e-12) && close(fft::irfftn(Rn, {3, 4}), img, 1e-12),
        "irfft2 / irfftn round trip");

    TensorXd fq = fft::fftfreq(8, 0.1);                          // sample spacing 0.1 s
    TensorXd rfq = fft::rfftfreq(8, 0.1);
    std::cout << "fftfreq(8, 0.1): " << fq << "rfftfreq(8, 0.1): " << rfq;
    check(close(fq, TensorXd({0, 1.25, 2.5, 3.75, -5, -3.75, -2.5, -1.25}, {8})), "fftfreq");
    check(close(rfq, TensorXd({0, 1.25, 2.5, 3.75, 5}, {5})), "rfftfreq");
    TensorXd fsh = fft::fftshift(fq);                            // zero frequency moved to the center
    check(close(fsh, TensorXd({-5, -3.75, -2.5, -1.25, 0, 1.25, 2.5, 3.75}, {8})), "fftshift");
    check(close(fft::ifftshift(fsh), fq), "ifftshift undoes fftshift");
    TensorXd odd = fft::fftfreq(5);
    check(close(fft::ifftshift(fft::fftshift(odd)), odd), "fftshift odd length");
    TensorXd img_sh = fft::fftshift(img, {1});                   // only along axis 1
    check(img_sh(0, 0) == 3.0 && img_sh(0, 2) == 1.0, "fftshift along given axes");

    printf("\n%d/%d checks passed\n", checks - failed, checks);
    return failed ? 1 : 0;
}
