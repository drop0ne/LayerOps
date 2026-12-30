#ifndef LAYEROPS_HPP
#define LAYEROPS_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace layerops {
using std::size_t;
using std::uint64_t;
struct Matrix {
    size_t rows, cols;
    std::vector<double> data;
};
struct NormGrad { Matrix dx, dgamma, dbeta; };
struct Dropout { Matrix output, mask; };
enum class Init { xavier, he };
inline constexpr size_t max_elements = 65536;

namespace detail {
inline void require(bool ok) {
    if (!ok) throw std::invalid_argument("invalid shape, parameter or mask");
}

inline size_t count(size_t n, size_t d) {
    require(n && d && n <= max_elements/d);
    return n*d;
}

inline Matrix zeros(size_t n, size_t d) {
    return {n,d,std::vector<double>(count(n,d))};
}

inline void input(const Matrix& x) {
    require(count(x.rows,x.cols) == x.data.size());
    for (double v : x.data) require(std::isfinite(v));
}

inline void shape(const Matrix& x, size_t n, size_t d) {
    require(x.rows == n && x.cols == d);
    input(x);
}

inline double finite(double x) {
    if (!std::isfinite(x)) throw std::overflow_error("arithmetic out of range");
    return x;
}

inline double draw(uint64_t& seed) {
    seed += UINT64_C(0x9e3779b97f4a7c15);
    uint64_t z = seed;
    z = (z ^ (z >> 30))*UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27))*UINT64_C(0x94d049bb133111eb);
    return static_cast<double>((z ^ (z >> 31)) >> 11)*0x1p-53;
}

// Normalize into z while retaining the inverse standard deviation for backward.
inline double normalize(const double* x, size_t d, double eps, double* z) {
    require(std::isfinite(eps) && eps > 0);
    const double width = static_cast<double>(d);
    double mean = 0, scale = std::sqrt(eps);
    for (size_t j = 0; j < d; ++j) {
        z[j] = finite(x[j]-x[0]);
        mean += z[j]/width;
    }
    for (size_t j = 0; j < d; ++j) {
        z[j] = finite(z[j]-mean);
        scale = std::max(scale,std::abs(z[j]));
    }
    double variance = 0, t = std::sqrt(eps)/scale;
    for (size_t j = 0; j < d; ++j) {
        z[j] /= scale;
        variance += z[j]*z[j];
    }
    const double factor = 1/std::sqrt(variance/width+t*t);
    for (size_t j = 0; j < d; ++j) z[j] *= factor;
    return factor/scale;
}
} // namespace detail

inline Matrix initialize(size_t inputs, size_t outputs, Init kind, uint64_t seed) {
    detail::require(kind == Init::xavier || kind == Init::he);
    auto w = detail::zeros(inputs,outputs);
    const auto fan = kind == Init::he ? inputs : inputs+outputs;
    const double limit = std::sqrt(6/static_cast<double>(fan));
    for (double& v : w.data) v = (2*detail::draw(seed)-1)*limit;
    return w;
}

inline Matrix layer_norm(const Matrix& x, const Matrix& gamma, const Matrix& beta,
                         double eps = 1e-5) {
    detail::input(x);
    size_t d = x.cols;
    detail::shape(gamma,1,d);
    detail::shape(beta,1,d);
    Matrix y = detail::zeros(x.rows,d);
    for (size_t i = 0; i < x.data.size(); i += d) {
        detail::normalize(x.data.data()+i,d,eps,y.data.data()+i);
        for (size_t j = 0; j < d; ++j)
            y.data[i+j] = detail::finite(y.data[i+j]*gamma.data[j]+beta.data[j]);
    }
    return y;
}

inline NormGrad layer_norm_backward(const Matrix& x, const Matrix& gamma,
                                    const Matrix& dy, double eps = 1e-5) {
    detail::input(x);
    size_t d = x.cols;
    detail::shape(gamma,1,d);
    detail::shape(dy,x.rows,d);
    NormGrad out{detail::zeros(x.rows,d),detail::zeros(1,d),detail::zeros(1,d)};
    for (size_t i = 0; i < x.data.size(); i += d) {
        double* z = out.dx.data.data()+i;
        double inv = detail::normalize(x.data.data()+i,d,eps,z);
        double m = 0, mz = 0;
        for (size_t j = 0; j < d; ++j) {
            const double up = dy.data[i+j];
            const double g = detail::finite(up*gamma.data[j])/static_cast<double>(d);
            m += g;
            mz += g*z[j];
            out.dgamma.data[j] = detail::finite(out.dgamma.data[j]+up*z[j]);
            out.dbeta.data[j] = detail::finite(out.dbeta.data[j]+up);
        }
        for (size_t j = 0; j < d; ++j)
            z[j] = detail::finite((dy.data[i+j]*gamma.data[j]-m-z[j]*mz)*inv);
    }
    return out;
}

inline Dropout dropout(const Matrix& x, double p, uint64_t seed, bool training = true) {
    detail::input(x);
    detail::require(p >= 0 && p < 1);
    Dropout out{x,detail::zeros(x.rows,x.cols)};
    double scale = training ? 1/(1-p) : 1;
    for (size_t i = 0; i < x.data.size(); ++i) {
        double v = training && detail::draw(seed) < p ? 0 : scale;
        out.mask.data[i] = v;
        out.output.data[i] = detail::finite(x.data[i]*v);
    }
    return out;
}

inline Matrix dropout_backward(const Matrix& dy, const Matrix& mask) {
    detail::input(dy);
    detail::shape(mask,dy.rows,dy.cols);
    Matrix dx = dy;
    double scale = 0;
    for (size_t i = 0; i < dy.data.size(); ++i) {
        double v = mask.data[i];
        if (v != 0) {
            detail::require(v >= 1 && v <= 0x1p53 && (scale == 0 || v == scale));
            scale = v;
        }
        dx.data[i] = detail::finite(dy.data[i]*v);
    }
    return dx;
}

inline Matrix residual(const Matrix& x, const Matrix& branch) {
    detail::input(x);
    detail::shape(branch,x.rows,x.cols);
    Matrix out = x;
    for (size_t i = 0; i < x.data.size(); ++i)
        out.data[i] = detail::finite(x.data[i]+branch.data[i]);
    return out;
}

inline std::pair<Matrix,Matrix> residual_backward(const Matrix& dy) {
    detail::input(dy);
    return {dy,dy};
}
} // namespace layerops
#endif
