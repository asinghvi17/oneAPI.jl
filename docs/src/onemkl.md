# oneMKL Integration

oneAPI.jl provides bindings to the Intel oneMKL library, enabling high-performance linear algebra operations on Intel GPUs.

## Dense Linear Algebra (BLAS/LAPACK)

Standard BLAS and LAPACK operations are automatically accelerated when using `oneArray`.

```julia
using oneAPI, LinearAlgebra

A = oneArray(rand(Float32, 100, 100))
B = oneArray(rand(Float32, 100, 100))

# Matrix multiplication (GEMM)
C = A * B

# Linear solve (AX = B)
X = A \ B
```

Like kernels, most dense oneMKL calls return as soon as their work is submitted, and later
operations wait for it as needed. Calls that produce a value on the host wait for it: `dot`,
`norm` and the factorizations whose `info` `cholesky`, `lu` and `bunchkaufman` check. The
sparse and FFT functions also wait. An error that oneMKL reports after a call returned is
thrown as a `SYCLError` by the task's next oneMKL call, or by the next operation that waits
for the call's work, such as `synchronize()` or copying its result to the host.

## Sparse Linear Algebra

oneAPI.jl supports sparse matrix operations via oneMKL's sparse BLAS functionality. These integrate with Julia's `SparseArrays` standard library.

```julia
using oneAPI, oneAPI.oneMKL, SparseArrays, LinearAlgebra

# Create a sparse matrix on CPU
A = sprand(Float32, 100, 100, 0.1)

# Move to GPU (converts to oneMKL format)
dA = oneMKL.oneSparseMatrixCSR(A)

# Create a dense vector
x = oneArray(rand(Float32, 100))

# Sparse matrix-vector multiplication
y = dA * x

# Product of two CSR or CSC matrices with the same element and index types,
# returning a sparse matrix in the format of the left operand
dB = dA' * dA
```

Three matrix formats are available, `oneSparseMatrixCSR`, `oneSparseMatrixCSC` and
`oneSparseMatrixCOO`, plus `oneSparseVector`. They are aliases of GPUArrays.jl's sparse types with
`oneVector` storage (e.g. `oneSparseMatrixCSR{Tv,Ti}` is a `GPUSparseMatrixCSR` whose buffers are
`oneVector`s, with pointers and indices of the same type `Ti`), so the generic sparse functionality
of GPUArrays.jl is available: broadcasting
(zero-preserving functions return a sparse matrix, others a dense `oneArray`), `sum`/`mapreduce`
(also along a dimension), `norm`/`opnorm`, `findnz`, `triu`/`tril`/`kron`, `iszero`, indexing with
ranges, and scalar indexing under `GPUArrays.@allowscalar`. Matrices can be converted between the
three formats, transposed and added on the device, and `adapt(oneArray, A)` of a `SparseMatrixCSC`
yields a `oneSparseMatrixCSC` with the same element and index types. Constructing a matrix from its
buffers, with `oneSparseMatrixCSR(rowPtr, colVal, nzVal, dims)`, borrows them; the GPUArrays.jl
documentation has the rules on sharing and changing buffers. With pointers and indices of different
types, it returns a `GPUSparseMatrixCSR` that isn't a `oneSparseMatrixCSR`, for which GPUArrays.jl's
generic implementations are used instead of oneMKL.

`sparse(I, J, V, [m, n]; fmt=:csc)` builds a matrix in any of the three formats from row indices,
column indices and values that are stored in `oneVector`s, and sums the values of duplicate entries
like `SparseArrays.sparse`.

```julia
dA = oneSparseMatrixCSR(sprand(Float32, 100, 100, 0.1))
dB = dA .* 2f0                      # oneSparseMatrixCSR
dC = dA .+ 1f0                      # dense oneMatrix
sum(dA; dims=1)                     # row vector
dAt = oneSparseMatrixCSC(dA)        # format conversion, on the device
dS = dA + transpose(dA)             # sparse addition
dT = sparse(oneVector([1, 2, 2]), oneVector([1, 1, 1]), oneVector([1f0, 2f0, 3f0]); fmt=:csr)
```

Any element type can be stored in these matrices. Products (`*`, `mul!`) use oneMKL for `Float32`,
`Float64`, `ComplexF32` and `ComplexF64` values with `Int32` or `Int64` indices where it supports the
operation, and GPUArrays.jl's generic implementation otherwise (e.g. for other element types,
transposed dense operands, or products of a dense and a sparse matrix). The triangular solves and
the `sparse_*!` wrappers require these types.

A matrix keeps the oneMKL handle that describes it, which is created when such an operation is
first invoked. You can change the values of the matrix afterwards, with a broadcast like `A .*= 2` or
through `nonzeros(A)`. After writing to its index buffers directly, call
`GPUArrays.reset_sparse_cache!(A)`. The `oneMKL.sparse_optimize_*!` functions prepare a matrix for
repeated operations:

```julia
oneMKL.sparse_optimize_trsv!('U', 'N', 'N', dA)
for x in xs
    y = UpperTriangular(dA) \ x
end
```

Except for `sparse_optimize_gemm!`, they can make oneMKL copy the values, so also call
`GPUArrays.reset_sparse_cache!(A)` after changing those of a matrix that you optimized.

oneMKL's sparse back-end is CSR-based, and a `oneSparseMatrixCSC` is therefore handed to oneMKL as
the CSR representation of its transpose (this requires oneMKL 2025.3 or later). As a consequence
the triangular operations (`sparse_trmv!`, `sparse_trsv!`, `sparse_trsm!`) cannot be expressed
for CSC matrices and throw an `ArgumentError`. Prefer CSR when you have the choice.

## FFTs

Fast Fourier Transforms are supported through `AbstractFFTs.jl` interface integration with oneMKL DFTs. oneAPI.jl depends on AbstractFFTs.jl, so no separate FFT package is required.

```julia
using oneAPI, AbstractFFTs

a = oneArray(rand(ComplexF32, 1024))

# Forward FFT
b = fft(a)

# Inverse FFT
c = ifft(b)
```

