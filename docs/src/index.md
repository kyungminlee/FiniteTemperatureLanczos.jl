# FiniteTemperatureLanczos


```math
\langle A \rangle = \sum_{n=1}^{N_{st}} e^{-\beta E_n} \langle \Psi_{n} \vert A \vert \Psi_{n} \rangle \Big/ \sum_{n=1}^{N_{st}} e^{-\beta E_n}
```

For a general orthonormal basis $\vert n \rangle$,
```math
\langle A \rangle = \sum_{n=1}^{N_{st}} \langle n \vert e^{-\beta H} A \vert n \rangle \Big/ \sum_{n=1}^{N_{st}} \langle n \vert e^{-\beta H} \vert n \rangle
```

High temperature expansion

```math
\begin{aligned}
\langle A \rangle &= Z^{-1} \sum_{n=1}^{N_{st}} \sum_{k=0}^{\infty} \frac{ (-\beta)^k }{k!} \langle n \vert H^k A \vert n \rangle \\
Z &= \sum_{n=1}^{N_{st}} \sum_{k=0}^{\infty} \frac{ (-\beta)^k }{k!} \langle n \vert H^k \vert n \rangle 
\end{aligned}
```

Terms in the expansion $\langle n \vert H^{k} A \vert n \rangle$ can be calculated exactly using the Lanczos procedure with $M \ge k$ steps.
We get
```math
\langle n \vert H^{k} A \vert n \rangle = \sum_{i=0}^{M} \langle n \vert \psi_{i}^{n} \rangle \langle \psi_{i}^{n} \vert A \vert n \rangle (\epsilon_{i}^{n})^{k}
```
where $\psi_{i}^{n}$ is the $i$th basis state of the Krylov space of $\vert n \rangle$.

## Usage

Each sample is a Lanczos run (using [KrylovKit.jl](https://github.com/Jutho/KrylovKit.jl)) started from a random vector.
[`premeasure`](@ref) computes the temperature-independent tensors of the sample,
and [`measure`](@ref) contracts them with the Boltzmann weights.
The values returned by [`measure`](@ref) are unnormalized; sum them over samples, and then divide by the sum of the partition function.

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

At low temperatures, pass the same reference energy to every call of [`measure`](@ref) with the keyword argument `shift`
to avoid overflow of the Boltzmann weights.
