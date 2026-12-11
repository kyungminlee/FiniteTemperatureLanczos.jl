# FiniteTemperatureLanczos.jl

| **Documentation** | **Build Status** | **Code Coverage** |
|:-----------------:|:----------------:|:-----------------:|
| [![**STABLE**][docs-stable-img]][docs-stable-url] [![**DEV**][docs-dev-img]][docs-dev-url] | [![Build][githubaction-img]][githubaction-url] | [![Code Coverage][codecov-img]][codecov-url] |


[docs-stable-img]: https://img.shields.io/badge/docs-stable-blue.svg
[docs-stable-url]: https://kyungminlee.org/FiniteTemperatureLanczos.jl/stable
[docs-dev-img]: https://img.shields.io/badge/docs-dev-blue.svg
[docs-dev-url]: https://kyungminlee.org/FiniteTemperatureLanczos.jl/dev

[githubaction-img]: https://github.com/kyungminlee/FiniteTemperatureLanczos.jl/actions/workflows/CI.yml/badge.svg?branch=main
[githubaction-url]: https://github.com/kyungminlee/FiniteTemperatureLanczos.jl/actions/workflows/CI.yml

[codecov-img]: https://codecov.io/gh/kyungminlee/FiniteTemperatureLanczos.jl/branch/main/graph/badge.svg
[codecov-url]: https://codecov.io/gh/kyungminlee/FiniteTemperatureLanczos.jl

Finite-temperature Lanczos method (Jaklič and Prelovšek) for thermal expectation values of quantum many-body Hamiltonians,
built on the Lanczos iterator of [KrylovKit.jl](https://github.com/Jutho/KrylovKit.jl).

## Installation

The package is registered in [KyungminLeeRegistry](https://github.com/kyungminlee/KyungminLeeRegistry.jl).

```julia-repl
pkg> registry add https://github.com/kyungminlee/KyungminLeeRegistry.jl.git
pkg> add FiniteTemperatureLanczos
```

## Usage

```julia
using FiniteTemperatureLanczos, KrylovKit, LinearAlgebra

D, R, M = 100, 200, 30
H = Hermitian(randn(ComplexF64, D, D))
A = Hermitian(randn(ComplexF64, D, D))
T = 0.5

zs, as = zeros(R), zeros(ComplexF64, R)
for r in 1:R
    iterator = LanczosIterator(H, randn(ComplexF64, D))
    factorization = initialize(iterator)
    for _ in 2:M
        expand!(iterator, factorization)
    end
    pm = premeasure(factorization)
    zs[r] = measure(premeasure(pm), pm.eigen.values, T)
    as[r] = measure(premeasure(pm, Observable(A)), pm.eigen.values, T)
end
Z = sum(zs) * (D / R)   # partition function
sum(as) / sum(zs)       # thermal expectation value of A
```

See [examples](examples) for a comparison with exact diagonalization.
