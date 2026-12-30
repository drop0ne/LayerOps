#ifndef LAYEROPS_H
#define LAYEROPS_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

#define LO_MAX_ELEMENTS 65536u
#define LO_EPS 1e-5
/* Caller-owned non-overlapping row-major buffers. Use 1 x width for vectors. */
typedef struct {
    size_t rows, cols, count;
    double *data;
} lo_matrix;
typedef enum { LO_OK, LO_INVALID, LO_RANGE, LO_ALLOC } lo_status;
typedef enum { LO_XAVIER, LO_HE } lo_init;

lo_status lo_initialize(lo_matrix weights, lo_init kind, uint64_t seed);
lo_status lo_layer_norm(lo_matrix x, lo_matrix gamma, lo_matrix beta, double eps,
                        lo_matrix out);
lo_status lo_layer_norm_backward(lo_matrix x, lo_matrix gamma, lo_matrix dy, double eps,
                                 lo_matrix dx, lo_matrix dgamma, lo_matrix dbeta);
lo_status lo_dropout(lo_matrix x, double p, uint64_t seed, int training,
                     lo_matrix out, lo_matrix mask);
lo_status lo_dropout_backward(lo_matrix dy, lo_matrix mask, lo_matrix dx);
lo_status lo_residual(lo_matrix x, lo_matrix branch, lo_matrix out);
lo_status lo_residual_backward(lo_matrix dy, lo_matrix dx, lo_matrix dbranch);
#ifdef __cplusplus
}
#endif
#endif
