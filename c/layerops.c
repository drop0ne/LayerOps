#include "layerops.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(SIZE_MAX/sizeof(double) >= 3u*LO_MAX_ELEMENTS, "size_t too small");

static int shape(lo_matrix a, size_t n, size_t d) {
    return a.data && n && d && a.rows == n && a.cols == d &&
           n <= LO_MAX_ELEMENTS/d && a.count == n*d;
}

static int valid(const double *v, size_t count) {
    for (size_t i = 0; i < count; ++i)
        if (!isfinite(v[i])) return 0;
    return 1;
}

static int input(lo_matrix a) {
    return shape(a,a.rows,a.cols) && valid(a.data,a.count);
}

static void copy(lo_matrix dst, const double *v) {
    memcpy(dst.data,v,dst.count*sizeof(double));
}

/* SplitMix64, high 53 bits. All arithmetic on the state wraps modulo 2^64. */
static double draw(uint64_t *state) {
    *state += UINT64_C(0x9e3779b97f4a7c15);
    uint64_t z = *state;
    z = (z ^ (z >> 30))*UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27))*UINT64_C(0x94d049bb133111eb);
    return (double)((z ^ (z >> 31)) >> 11)*0x1p-53;
}

lo_status lo_initialize(lo_matrix w, lo_init kind, uint64_t seed) {
    if (!shape(w,w.rows,w.cols) || (kind != LO_XAVIER && kind != LO_HE))
        return LO_INVALID;
    double limit = sqrt(6.0/(double)(kind == LO_HE ? w.rows : w.rows+w.cols));
    for (size_t i = 0; i < w.count; ++i) w.data[i] = (2*draw(&seed)-1)*limit;
    return LO_OK;
}

static int norm_args(lo_matrix x, lo_matrix gamma, double eps) {
    return input(x) && shape(gamma,1,x.cols) && input(gamma) &&
           isfinite(eps) && eps > 0;
}

/* Use shifted differences and scale before squaring, so large rows stay finite. */
static int normalize(const double *x, size_t d, double eps, double *z, double *inv) {
    double mean = 0, scale = sqrt(eps);
    for (size_t j = 0; j < d; ++j) {
        z[j] = x[j]-x[0];
        mean += z[j]/(double)d;
    }
    for (size_t j = 0; j < d; ++j) {
        z[j] -= mean;
        if (!isfinite(z[j])) return 0;
        scale = fmax(scale,fabs(z[j]));
    }
    double variance = 0, t = sqrt(eps)/scale;
    for (size_t j = 0; j < d; ++j) {
        z[j] /= scale;
        variance += z[j]*z[j];
    }
    const double factor = 1/sqrt(variance/(double)d+t*t);
    *inv = factor/scale;
    for (size_t j = 0; j < d; ++j) z[j] *= factor;
    return 1;
}

lo_status lo_layer_norm(lo_matrix x, lo_matrix gamma, lo_matrix beta, double eps,
                        lo_matrix out) {
    size_t d = x.cols;
    if (!norm_args(x,gamma,eps) || !shape(beta,1,d) || !input(beta) ||
        !shape(out,x.rows,d)) return LO_INVALID;
    double *y = malloc(x.count*sizeof(double));
    if (!y) return LO_ALLOC;
    for (size_t i = 0; i < x.count; i += d) {
        double inv;
        if (!normalize(x.data+i,d,eps,y+i,&inv)) {
            free(y);
            return LO_RANGE;
        }
        for (size_t j = 0; j < d; ++j)
            y[i+j] = y[i+j]*gamma.data[j]+beta.data[j];
    }
    int ok = valid(y,x.count);
    if (ok) copy(out,y);
    free(y);
    return ok ? LO_OK : LO_RANGE;
}

lo_status lo_layer_norm_backward(lo_matrix x, lo_matrix gamma, lo_matrix dy, double eps,
                                 lo_matrix dx, lo_matrix dgamma, lo_matrix dbeta) {
    size_t d = x.cols;
    if (!norm_args(x,gamma,eps) || !shape(dy,x.rows,d) || !input(dy) ||
        !shape(dx,x.rows,d) || !shape(dgamma,1,d) || !shape(dbeta,1,d))
        return LO_INVALID;
    const size_t count = x.count+2*d;
    double *a = calloc(count,sizeof(double));
    if (!a) return LO_ALLOC;
    double *dg = a+x.count, *db = dg+d;
    for (size_t i = 0; i < x.count; i += d) {
        double inv, m = 0, mz = 0;
        if (!normalize(x.data+i,d,eps,a+i,&inv)) {
            free(a);
            return LO_RANGE;
        }
        for (size_t j = 0; j < d; ++j) {
            double up = dy.data[i+j], g = up*gamma.data[j];
            m += g/(double)d;
            mz += g/(double)d*a[i+j];
            dg[j] += up*a[i+j];
            db[j] += up;
        }
        for (size_t j = 0; j < d; ++j)
            a[i+j] = (dy.data[i+j]*gamma.data[j]-m-a[i+j]*mz)*inv;
    }
    int ok = valid(a,count);
    if (ok) {
        copy(dx,a);
        copy(dgamma,dg);
        copy(dbeta,db);
    }
    free(a);
    return ok ? LO_OK : LO_RANGE;
}

lo_status lo_dropout(lo_matrix x, double p, uint64_t seed, int training,
                     lo_matrix out, lo_matrix mask) {
    if (!input(x) || !(p >= 0 && p < 1) || (training != 0 && training != 1) ||
        !shape(out,x.rows,x.cols) || !shape(mask,x.rows,x.cols)) return LO_INVALID;
    double *y = malloc(2*x.count*sizeof(double));
    if (!y) return LO_ALLOC;
    double *m = y+x.count;
    double scale = training ? 1/(1-p) : 1;
    for (size_t i = 0; i < x.count; ++i) {
        m[i] = training && draw(&seed) < p ? 0 : scale;
        y[i] = x.data[i]*m[i];
    }
    int ok = valid(y,x.count);
    if (ok) {
        copy(out,y);
        copy(mask,m);
    }
    free(y);
    return ok ? LO_OK : LO_RANGE;
}

static lo_status combine(lo_matrix x, lo_matrix b, lo_matrix out, int multiply) {
    if (!input(x) || !shape(b,x.rows,x.cols) || !input(b) || !shape(out,x.rows,x.cols))
        return LO_INVALID;
    double scale = 0;
    for (size_t i = 0; i < x.count; ++i) {
        double v = b.data[i];
        if (multiply && v != 0) {
            if (v < 1 || v > 0x1p53 || (scale && v != scale)) return LO_INVALID;
            scale = v;
        }
        if (!isfinite(multiply ? x.data[i]*v : x.data[i]+v)) return LO_RANGE;
    }
    for (size_t i = 0; i < x.count; ++i)
        out.data[i] = multiply ? x.data[i]*b.data[i] : x.data[i]+b.data[i];
    return LO_OK;
}

lo_status lo_dropout_backward(lo_matrix dy, lo_matrix mask, lo_matrix dx) {
    return combine(dy,mask,dx,1);
}

lo_status lo_residual(lo_matrix x, lo_matrix branch, lo_matrix out) {
    return combine(x,branch,out,0);
}

lo_status lo_residual_backward(lo_matrix dy, lo_matrix dx, lo_matrix dbranch) {
    if (!input(dy) || !shape(dx,dy.rows,dy.cols) || !shape(dbranch,dy.rows,dy.cols))
        return LO_INVALID;
    copy(dx,dy.data);
    copy(dbranch,dy.data);
    return LO_OK;
}
