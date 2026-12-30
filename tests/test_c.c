#include "layerops.h"
#include <float.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define CHECK(expr) do { if (!(expr)) { \
    fprintf(stderr,"C failure line %d: %s\n",__LINE__,#expr); exit(1); } } while (0)
#define MAT(name,n,d) double name##_v[(n)*(d)] = {0}; \
    lo_matrix name = {(n),(d),(n)*(d),name##_v}

static void unit(void) {
    MAT(x,1,2); MAT(y,1,2); MAT(m,1,2); MAT(one,1,1);
    lo_matrix huge = {SIZE_MAX,2,2,x.data}, bad = {1,2,1,x.data};
    CHECK(lo_initialize(huge,LO_HE,0) == LO_INVALID);
    CHECK(lo_initialize(bad,LO_HE,0) == LO_INVALID);
    CHECK(lo_initialize(x,(lo_init)9,0) == LO_INVALID);
    CHECK(lo_initialize((lo_matrix){1,1,1,NULL},LO_HE,0) == LO_INVALID);
    CHECK(lo_residual(x,one,y) == LO_INVALID);
    CHECK(lo_residual_backward(x,one,y) == LO_INVALID);
    CHECK(lo_dropout(x,1,0,1,y,m) == LO_INVALID);
    CHECK(lo_dropout(x,NAN,0,1,y,m) == LO_INVALID);
    CHECK(lo_dropout(x,0.5,0,2,y,m) == LO_INVALID);
    m.data[0] = 1; m.data[1] = 2;
    CHECK(lo_dropout_backward(x,m,y) == LO_INVALID);
    CHECK(lo_layer_norm(x,m,m,0,y) == LO_INVALID);
    CHECK(lo_layer_norm(x,one,m,LO_EPS,y) == LO_INVALID);
    CHECK(lo_layer_norm_backward(x,m,one,LO_EPS,y,m,x) == LO_INVALID);
    x.data[0] = INFINITY;
    CHECK(lo_residual(x,m,y) == LO_INVALID);
    x.data[0] = DBL_MAX; y.data[0] = 42;
    CHECK(lo_dropout(x,0.5,0,1,y,m) == LO_RANGE && y.data[0] == 42);
    CHECK(lo_residual(x,x,y) == LO_RANGE && y.data[0] == 42);
    x.data[1] = -DBL_MAX;
    CHECK(lo_layer_norm(x,m,m,LO_EPS,y) == LO_RANGE && y.data[0] == 42);
    x.data[0] = 1e200; x.data[1] = -1e200;
    CHECK(lo_layer_norm(x,m,m,LO_EPS,y) == LO_OK && fabs(y.data[0]-2)<1e-12);
    static double data[LO_MAX_ELEMENTS];
    lo_matrix large = {256,256,LO_MAX_ELEMENTS,data};
    CHECK(lo_initialize(large,LO_XAVIER,UINT64_MAX) == LO_OK);
}

static void emit(lo_matrix a) {
    for (size_t i = 0; i < a.count; ++i) printf(" %.17g",a.data[i]);
}

static void bench(void) {
    MAT(x,2,3); MAT(g,1,3); MAT(b,1,3); MAT(y,2,3);
    x.data[0] = -1; x.data[2] = 1; g.data[2] = 1;
    double sum = 0;
    clock_t start = clock();
    for (size_t i = 0; i < 10000; ++i) {
        CHECK(lo_layer_norm(x,g,b,LO_EPS,y) == LO_OK);
        sum += y.data[2];
    }
    CHECK(fabs(sum-10000/sqrt(2.0/3+LO_EPS)) < 1e-6);
    printf("C 10000 layer norms %.6f CPU seconds checksum %.10g\n",
           (double)(clock()-start)/CLOCKS_PER_SEC,sum);
}

int main(int argc, char **argv) {
    if (argc == 2 && strcmp(argv[1],"--bench") == 0) {
        bench();
        return 0;
    }
    unit();
    uint64_t seed;
    double p, v[18];
    int train;
    while (scanf("%" SCNu64 " %lf %d",&seed,&p,&train) == 3) {
        for (size_t i = 0; i < 18; ++i) CHECK(scanf("%lf",v+i) == 1);
        lo_matrix x = {2,3,6,v}, g = {1,3,3,v+6}, b = {1,3,3,v+9}, dy = {2,3,6,v+12};
        MAT(y,2,3); MAT(dx,2,3); MAT(dg,1,3); MAT(db,1,3); MAT(mask,2,3);
        CHECK(lo_initialize(y,LO_XAVIER,seed) == LO_OK);
        emit(y);
        CHECK(lo_initialize(y,LO_HE,seed) == LO_OK);
        emit(y);
        CHECK(lo_layer_norm(x,g,b,LO_EPS,y) == LO_OK);
        CHECK(lo_layer_norm_backward(x,g,dy,LO_EPS,dx,dg,db) == LO_OK);
        emit(y); emit(dx); emit(dg); emit(db);
        CHECK(lo_dropout(x,p,seed,train,y,mask) == LO_OK);
        CHECK(lo_dropout_backward(dy,mask,dx) == LO_OK);
        emit(y); emit(mask); emit(dx);
        CHECK(lo_residual(x,dy,y) == LO_OK);
        CHECK(lo_residual_backward(dy,dx,mask) == LO_OK);
        emit(y); emit(dx); emit(mask);
        putchar('\n');
    }
    return feof(stdin) ? 0 : 1;
}
