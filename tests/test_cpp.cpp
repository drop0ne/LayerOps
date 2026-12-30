#include "layerops.hpp"
#include <cstdlib>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>

using namespace layerops;
#define CHECK(expr) do { if (!(expr)) { \
    std::cerr << "C++ failure line " << __LINE__ << " " << #expr << '\n'; std::exit(1); } } while (false)

template<class Error = std::invalid_argument, class F>
void rejects(F test) {
    try { test(); }
    catch (const Error&) { return; }
    CHECK(false);
}

static void unit() {
    Matrix a{1,2,{1,2}}, b{1,1,{1}};
    rejects([] { initialize(0,1,Init::he,0); });
    rejects([] { initialize(SIZE_MAX,2,Init::he,0); });
    rejects([] { initialize(1,1,static_cast<Init>(8),0); });
    rejects([] { residual_backward({1,2,{1}}); });
    rejects([&] { residual(a,b); });
    rejects([&] { dropout(a,-1,0); });
    rejects([&] { dropout(a,NAN,0); });
    rejects([&] { dropout_backward(a,a); });
    rejects([&] { layer_norm(a,b,a); });
    rejects([&] { layer_norm(a,a,a,0); });
    rejects([&] { layer_norm_backward(a,a,b); });
    rejects([] { residual_backward({1,1,{INFINITY}}); });
    const double big = std::numeric_limits<double>::max();
    Matrix x{1,2,{big,-big}};
    rejects<std::overflow_error>([&] { dropout(x,0.5,0); });
    rejects<std::overflow_error>([&] { residual(x,x); });
    rejects<std::overflow_error>([&] { layer_norm(x,a,a); });
    CHECK(std::abs(layer_norm({1,2,{1e200,-1e200}},a,a).data[0]-2)<1e-12);
    CHECK(initialize(256,256,Init::xavier,UINT64_MAX).data.size() == max_elements);
}

static void emit(const Matrix& a) {
    for (double v : a.data) std::cout << ' ' << v;
}

static void bench() {
    Matrix x{2,3,{-1,0,1,0,0,0}}, g{1,3,{0,0,1}}, b{1,3,{0,0,0}};
    double sum = 0;
    auto start = std::clock();
    for (size_t i = 0; i < 10000; ++i) sum += layer_norm(x,g,b).data[2];
    CHECK(std::abs(sum-10000/std::sqrt(2.0/3+1e-5)) < 1e-6);
    std::cout << "C++ 10000 layer norms "
              << static_cast<double>(std::clock()-start)/CLOCKS_PER_SEC
              << " CPU seconds checksum " << std::setprecision(10) << sum << '\n';
}

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--bench") {
        bench();
        return 0;
    }
    unit();
    uint64_t seed;
    double p;
    bool training;
    std::cout << std::setprecision(17);
    while (std::cin >> seed >> p >> training) {
        Matrix x{2,3,std::vector<double>(6)}, g{1,3,std::vector<double>(3)}, b = g, dy = x;
        for (auto* m : {&x,&g,&b,&dy})
            for (double& v : m->data) CHECK(std::cin >> v);
        emit(initialize(2,3,Init::xavier,seed));
        emit(initialize(2,3,Init::he,seed));
        emit(layer_norm(x,g,b));
        auto grad = layer_norm_backward(x,g,dy);
        emit(grad.dx); emit(grad.dgamma); emit(grad.dbeta);
        auto d = dropout(x,p,seed,training);
        emit(d.output); emit(d.mask); emit(dropout_backward(dy,d.mask));
        emit(residual(x,dy));
        auto pair = residual_backward(dy);
        emit(pair.first); emit(pair.second);
        std::cout << '\n';
    }
    return std::cin.eof() ? 0 : 1;
}
