# LayerOps 0.1.0

**Copyright © 2026 Jacob Dougherty. All rights reserved.**

This code is public for researchers and testers. For licensing and permissions,
contact [drop0ne@outlook.com](mailto:drop0ne@outlook.com). I’m open to fair,
good-faith proposals. [Read the full notice](LICENSE).

LayerOps provides seeded Xavier and He initialization, feature-wise layer normalization, inverted dropout and residual addition. Each operation with a backward pass returns fresh gradients. The C11, C++17 and Python 3.9+ implementations are independent and use only their own language's standard library.

## Python

Add the `python` directory to your import path. Pass rectangular sequences of rows for matrices and one-dimensional sequences for scale and bias. Outputs are immutable tuples of floats or rows of floats.

```python
import layerops as lo

weights = lo.initialize(3, 4, "he", seed=7)
x = [[-1, 0, 1]]
gamma, beta = [1, 1, 1], [0, 0, 0]
z = lo.layer_norm(x, gamma, beta)
branch, mask = lo.dropout(z, 0.5, seed=0, training=True)
y = lo.residual(x, branch)
print(y)

skip_grad, branch_grad = lo.residual_backward([[1, 1, 1]])
dz = lo.dropout_backward(branch_grad, mask)
dx, dgamma, dbeta = lo.layer_norm_backward(x, gamma, dz)
total_dx = lo.residual(skip_grad, dx)
```

Use `"xavier"` or `"he"` for initialization. The optional final argument `eps` defaults to 1e-5 in both layer normalization calls. `training` defaults to `True`. Inputs accept finite integers and floats, excluding booleans. Dimensions and seeds must be integers. Bad arguments raise `ValueError` or `TypeError`. Arithmetic outside the representable range raises `OverflowError`.

## C11

Compile this snippet from the project root with `cc -std=c11 -Ic example.c c/layerops.c -lm`. The header `c/layerops.h` declares the full API, including initialization with `lo_initialize(weights, LO_XAVIER, seed)` or `LO_HE`.

```c
#include "layerops.h"
#include <stdio.h>

int main(void) {
    double xv[] = {-1,0,1}, gv[] = {1,1,1}, bv[] = {0,0,0};
    double zv[3], mv[3], branchv[3], yv[3];
    lo_matrix x = {1,3,3,xv}, g = {1,3,3,gv}, b = {1,3,3,bv};
    lo_matrix z = {1,3,3,zv}, m = {1,3,3,mv}, branch = {1,3,3,branchv}, y = {1,3,3,yv};
    if (lo_layer_norm(x,g,b,LO_EPS,z) != LO_OK) return 1;
    if (lo_dropout(z,0.5,0,1,branch,m) != LO_OK) return 2;
    if (lo_residual(x,branch,y) != LO_OK) return 3;
    printf("%.9g %.9g %.9g\n",yv[0],yv[1],yv[2]);
    return 0;
}
```

Each `lo_matrix` has `{rows, cols, count, data}`. Provide exactly `rows * cols` contiguous doubles in row-major order. Store vectors as one-row matrices. Inputs are read-only during calls. Provide distinct writable output buffers that do not overlap any inputs or one another. The library checks declared lengths. Actual buffer sizes remain the caller's responsibility.

Use 1 for training and 0 for evaluation. `LO_OK` signals success. `LO_INVALID` signals bad shapes, nonfinite inputs or invalid parameters. `LO_RANGE` signals out-of-range arithmetic and `LO_ALLOC` signals failed temporary allocation. Failed calls leave outputs untouched. A normalization backward pass uses temporary storage for the three output arrays.

## C++17

The header-only API is in `cpp/layerops.hpp`. Compile with `c++ -std=c++17 -Icpp example.cpp`.

```cpp
#include "layerops.hpp"
#include <iostream>

int main() {
    namespace lo = layerops;
    lo::Matrix x{1,3,{-1,0,1}}, g{1,3,{1,1,1}}, b{1,3,{0,0,0}};
    auto z = lo::layer_norm(x,g,b);
    auto [branch,mask] = lo::dropout(z,0.5,0,true);
    auto y = lo::residual(x,branch);
    for (double v : y.data) std::cout << v << ' ';
    std::cout << '\n';
}
```

A `Matrix` owns `{rows, cols, data}` with flat row-major `std::vector<double>` storage. Scale and bias each occupy one row. Functions use the Python argument order, with `Init::xavier` and `Init::he` selecting the initializer. Use structured bindings to unpack `NormGrad{dx, dgamma, dbeta}`, `Dropout{output, mask}` and the pair of residual gradients. Invalid arguments raise `std::invalid_argument`. Range failures raise `std::overflow_error` and allocation exceptions propagate.

## Operation contracts

- **Initialization** produces an inputs × outputs matrix. Each value equals `(2*u-1)*limit`. Xavier uses `sqrt(6/(inputs+outputs))` and He uses `sqrt(6/inputs)`. Only uniform initializers are provided.
- **Layer normalization** subtracts each row's mean and divides by the square root of its population variance plus positive finite `eps`. The result `z` is then scaled by gamma and shifted by beta. Both parameters have one value per feature. Backward recomputes the normalization using the same input and epsilon. For `g = dy * gamma`, the input gradient equals `(g - mean(g) - z * mean(g*z)) / sqrt(variance + eps)`. Parameter gradients sum `dy*z` and `dy` over rows.
- **Dropout** requires a finite drop probability `0 <= p < 1`. Training drops an element when `u < p` and scales retained elements by `1/(1-p)`. Evaluation returns the input values with an all-ones mask. Save the exact forward mask for backward, which multiplies it by the incoming gradient. Nonzero mask entries must share a scale between 1 and 2⁵³. Shape and scale checks cannot establish mask provenance.
- **Residual addition** requires identical row and column counts. It adds corresponding elements without broadcasting. Backward sends the full upstream gradient down each path. If both paths share inputs, add their gradients after propagating through the branch.

Every seeded call starts a fresh SplitMix64 stream from an unsigned 64-bit seed. The upper 53 bits of each generated word divided by 2⁵³ give a uniform draw in [0, 1). Consumption follows row-major order. Reusing a seed repeats the same stream, so choose separate seeds for different layers and training steps. This generator serves reproducible numerical experiments only.

Dimensions must be positive and each matrix is limited to 65,536 elements. Use binary64 arithmetic with conventional nontrapping IEEE behavior and no fast-math flags. Normalization shifts by the first feature and rescales centered values before squaring. Opposite extreme finite values can still overflow during subtraction. Very small differences can disappear through rounding. These routines hold no persistent parameters or optimizer state.

## Verification

Run `make -j2 test` with GNU Make, GCC/G++ or compatible compilers and Python 3.9+. This runs the optimized suite (`make check`) and native AddressSanitizer plus UndefinedBehaviorSanitizer suite (`make sanitize`, leak detection disabled). Use `make bench` for the optimized benchmark alone. All executables go in `build/`. Remove them with `make clean`.

The shared specification in `tests/test.py` feeds 50 fixed and seeded cases to all three implementations. Each record contains a seed, drop probability, training flag, 2 × 3 input, two three-feature parameter vectors and a 2 × 3 upstream gradient. The drivers produce 66 values per record covering both initializers, layer normalization, dropout, residual addition and their gradients. A directly indexed random-stream reference checks draws against a known zero-seed sequence. Independent formulas and central differences at step 1e-7 check 30 derivatives per case with the dropout mask held fixed. Absolute or relative tolerances are 2e-7 against the reference and 1e-12 across languages. Separate tests cover invalid inputs, overflow, constant rows and matrix limits.

The benchmark reports CPU time for 10,000 normalization calls on a 2 × 3 matrix and verifies a checksum near 12,247.35686. Timings depend on compiler settings and hardware.

## History

**0.1.0** adds both initializers and three forward and backward operations with offline cross-language verification.
