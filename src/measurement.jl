using LinearAlgebra
using KrylovKit

export Premeasurement
# export ObservableMemspace
# export SusceptibilityMemspace

export premeasure, premeasure!
export premeasureenergy, premeasureenergy!
export measure


"""
    Premeasurement

Ritz decomposition of a Lanczos run started from a (normalized) vector `|r⟩`.

# Fields
- `eigen`: eigenvalues `εⱼ` (Ritz values) and eigenvectors `u` of the tridiagonal matrix.
  The Ritz vectors are `|ψⱼ⟩ = Σₚ |vₚ⟩ u[p, j]`, and `⟨r|ψⱼ⟩ = u[1, j]`.
- `basis`: orthonormal Krylov basis `|vₚ⟩`, with `|v₁⟩ = |r⟩`.
"""
struct Premeasurement{
        S<:Number, R<:Real, B<:Number,
        MS<:AbstractMatrix{S},
        MR<:AbstractVector{R},
        MB<:KrylovKit.OrthonormalBasis{<:AbstractVector{B}}
    }
    eigen::Eigen{S, R, MS, MR}
    basis::MB
    function Premeasurement(eigen::Eigen{S, R, MS, MR}, basis::MB) where {
            S<:Number, R<:Real, B<:Number,
            MS<:AbstractMatrix{S},
            MR<:AbstractVector{R},
            MB<:KrylovKit.OrthonormalBasis{<:AbstractVector{B}}
        }
        d = length(eigen.values)
        iszero(d) && throw(ArgumentError("Number of eigenvalues cannot be zero"))
        size(eigen.vectors, 1) == d || throw(ArgumentError("number of eigenvalues $d does not match the size of eigenvectors $(size(eigen.vectors, 1))"))
        size(eigen.vectors, 2) == d || throw(ArgumentError("number of eigenvalues $d does not match the number of eigenvectors $(size(eigen.vectors, 2))"))
        length(basis) == d || throw(ArgumentError("number of basis states $(length(basis)) does not match the size of eigenvectors $d"))
        D = length(first(basis))
        D >= d || throw(ArgumentError("size of basis vectors cannot be smaller than the number of eigenvalues"))
        return new{S, R, B, MS, MR, MB}(eigen, basis)
    end
end


"""
    premeasure(factorization::KrylovKit.LanczosFactorization)

Return the [`Premeasurement`](@ref) object which contains the eigen system and basis of `factorization`.
"""
function premeasure(factorization::KrylovKit.LanczosFactorization{T, R}) where {T, R}
    h = SymTridiagonal(factorization.αs, factorization.βs)
    return Premeasurement(eigen(h), basis(factorization))
end


# aij = ( u† ⋅ V† ⋅ A ⋅ V ⋅ u )
# Hamiltonian:
#   h = V† H V = u e u†   (s.t. H = V h V† within Krylov space)
# Observable:
#   a = V† A V = u ae u†   => ae = u† V† A V u
function _project!(
    aij::AbstractMatrix{Q},
    A::AbstractMatrix{S1},                                # (D, D)
    Vb::KrylovKit.OrthonormalBasis{<:AbstractVector{S2}}, # (D, d). d of vectors of length D
    u::AbstractMatrix{S3},                                # (d, d)
    work::AbstractVector{Q},
) where {Q<:Number, S1<:Number, S2<:Number, S3<:Number}
    V = Vb.basis
    d, D = length(V), length(first(V))
    size(A)   == (D, D) || throw(DimensionMismatch("$(size(A)), $D"))
    size(u)   == (d, d) || throw(DimensionMismatch("$(size(u)), $d"))
    size(aij) == (d, d) || throw(DimensionMismatch("$(size(aij)), $d"))
    length(work) < d*d + D && resize!(work, d*d + D)    
    aq = view(work, 1:D)
    apq = reshape(view(work, D+1:D+d*d), d, d)
    for q in 1:d
        @inbounds LinearAlgebra.mul!(aq, A, V[q])
        for p in 1:d
            @inbounds aij[p, q] = dot(V[p], aq)
        end
    end
    mul!(apq, adjoint(u), aij)
    mul!(aij, apq, u)
    return aij
end


# For Hermitian matrix A, ⟨u|A|v⟩ = ⟨v|A|u⟩*
# The resulting projected matrix should also be Hermitian, BUT NOT OF TYPE Hermitian.
function _project!(
    aij::AbstractMatrix{Q},
    A::Hermitian{S1, <:AbstractMatrix{S1}},               # (D, D)
    Vb::KrylovKit.OrthonormalBasis{<:AbstractVector{S2}}, # (D, d)
    u::AbstractMatrix{S3},                                # (d, d)
    work::AbstractVector{Q},
) where {Q<:Number, S1<:Number, S2<:Number, S3<:Number}
    V = Vb.basis
    d, D = length(V), length(first(V))
    length(work) < d*d + D && resize!(work, d*d + D)
    aq = view(work, 1:D)
    apq = reshape(view(work, D+1:D+d*d), d, d)
    @boundscheck size(A) == (D, D) || throw(DimensionMismatch("$(size(A)), $D"))
    @boundscheck size(u) == (d, d) || throw(DimensionMismatch("$(size(u)), $d"))
    @boundscheck size(aij) == (d, d) || throw(DimensionMismatch("$(size(aij)), $d"))
    for q in 1:d
        @inbounds LinearAlgebra.mul!(aq, A, V[q])
        for p in 1:q-1
            @inbounds val = dot(V[p], aq)
            @inbounds aij[p, q] = val
            @inbounds aij[q, p] = conj(val)
        end
        @inbounds aij[q, q] = dot(V[q], aq)
    end
    mul!(apq, adjoint(u), aij)
    mul!(aij, apq, u)
    return aij
end

"""
    premeasure(pm::Premeasurement)
    premeasure(pm::Premeasurement, pow::Integer)

Premeasure partition function (or the `pow`th moment of energy).
Return the vector with elements `|⟨r|ψⱼ⟩|² εⱼ^pow` (`pow = 0` if omitted),
which [`measure`](@ref) contracts to `⟨r| H^pow exp(-βH) |r⟩`.
"""
premeasure(pm::Premeasurement) = abs2.(view(pm.eigen.vectors, 1, :))
premeasure(pm::Premeasurement, pow::Integer) = map((x,y) -> abs2(x) * y^pow, view(pm.eigen.vectors, 1, :), pm.eigen.values)

"""
    premeasure!(out::AbstractVector, pm::Premeasurement)
    premeasure!(out::AbstractVector, pm::Premeasurement, pow::Integer)

In-place version of [`premeasure`](@ref) for the partition function and the moments of energy.
"""
premeasure!(out::AbstractVector, pm::Premeasurement) = map!(abs2, out, view(pm.eigen.vectors, 1, :))
premeasure!(out::AbstractVector, pm::Premeasurement, pow::Integer) = map!((x,y) -> abs2(x) * y^pow, out, view(pm.eigen.vectors, 1, :), pm.eigen.values)


"""
    premeasureenergy(pm::Premeasurement, pow::Integer=1)

Premeasure energy. Return the vector with elements `|⟨r|ψⱼ⟩|² εⱼ^pow`.
Same as `premeasure(pm, pow)`.
"""
premeasureenergy(pm::Premeasurement, pow::Integer=1) = map((x,y) -> abs2(x) * y^pow, view(pm.eigen.vectors, 1, :), pm.eigen.values)

"""
    premeasureenergy!(out::AbstractVector, pm::Premeasurement, pow::Integer=1)

In-place version of [`premeasureenergy`](@ref).
"""
premeasureenergy!(out::AbstractVector, pm::Premeasurement, pow::Integer=1) = map!((x,y) -> abs2(x) * y^pow, out, view(pm.eigen.vectors, 1, :), pm.eigen.values)


# Element type of the premeasured tensors of `obs`.
function _premeasuretype(::Premeasurement{S, R, B}, obs::AbstractObservable) where {S, R, B}
    return promote_type(S, B, eltype(obs))
end


"""
    premeasure(pm::Premeasurement, obs::Observable)
    premeasure(pm::Premeasurement, obs::Observable, work::AbstractVector)

Premeasure observable. Return the matrix with elements `⟨r|ψᵢ⟩⟨ψᵢ|A|ψⱼ⟩⟨ψⱼ|r⟩`,
which [`measure`](@ref) contracts to `⟨r| exp(-βH/2) A exp(-βH/2) |r⟩`.

# Arguments
- `pm`: premeasurement
- `obs`: observable `A`
- `work`: work space, resized to D + d² if shorter (D: dimension of the Hilbert space, d: number of Ritz values).
  Its element type is the element type of the result. Allocated if omitted.
"""
function premeasure(pm::Premeasurement, obs::Observable, work::AbstractVector{Q}) where {Q}
    d = length(pm.eigen.values)
    aij = Matrix{Q}(undef, (d, d))
    premeasure!(aij, pm, obs, work)
    return aij
end

function premeasure(pm::Premeasurement, obs::Observable)
    d = length(pm.eigen.values)
    D = length(first(pm.basis))
    Q = _premeasuretype(pm, obs)
    return premeasure(pm, obs, Vector{Q}(undef, D + d*d))
end


"""
    premeasure!(aij::AbstractMatrix, pm::Premeasurement, obs::Observable)
    premeasure!(aij::AbstractMatrix, pm::Premeasurement, obs::Observable, work::AbstractVector)

In-place version of [`premeasure`](@ref) for an observable.
`aij` is a d × d matrix, and `work` has the same element type as `aij`.
"""
function premeasure!(aij::AbstractMatrix{Q}, pm::Premeasurement, obs::Observable, work::AbstractVector{Q}) where {Q<:Number}
    V = pm.basis
    d = length(pm.eigen.values)
    u = pm.eigen.vectors
    A = obs.observable
    @boundscheck size(aij) == (d, d) || throw(DimensionMismatch("$(size(aij)), $d"))
    _project!(aij, A, V, u, work)
    for i in 1:d
        @inbounds view(aij, i, :) .*= u[1, i]
        @inbounds view(aij, :, i) .*= conj(u[1, i])
    end
    return aij
end

function premeasure!(aij::AbstractMatrix{Q}, pm::Premeasurement, obs::Observable) where {Q<:Number}
    d = length(pm.eigen.values)
    D = length(first(pm.basis))
    return premeasure!(aij, pm, obs, Vector{Q}(undef, D + d*d))
end


"""
    premeasure(pm::Premeasurement, obs::Susceptibility)
    premeasure(pm::Premeasurement, obs::Susceptibility, work::AbstractVector)

Premeasure static susceptibility. Return the rank-3 tensor with elements
`⟨r|ψᵢ⟩⟨ψᵢ|A|ψⱼ⟩⟨ψⱼ|B|ψₖ⟩⟨ψₖ|r⟩`, where `A` is the observable and `B` is the field
of `obs` (see [`Susceptibility`](@ref)).

# Arguments
- `pm`: premeasurement
- `obs`: susceptibility
- `work`: work space, resized to D + 2d² if shorter (D: dimension of the Hilbert space, d: number of Ritz values).
  Its element type is the element type of the result. Allocated if omitted.
"""
function premeasure(pm::Premeasurement, obs::Susceptibility, work::AbstractVector{Q}) where {Q}
    d = length(pm.eigen.values)
    m = Array{Q}(undef, (d, d, d))
    premeasure!(m, pm, obs, work)
    return m
end

function premeasure(pm::Premeasurement, obs::Susceptibility)
    d = length(pm.eigen.values)
    D = length(first(pm.basis))
    Q = _premeasuretype(pm, obs)
    return premeasure(pm, obs, Vector{Q}(undef, D + 2*d*d))
end


"""
    premeasure!(m::AbstractArray{<:Any, 3}, pm::Premeasurement, obs::Susceptibility)
    premeasure!(m::AbstractArray{<:Any, 3}, pm::Premeasurement, obs::Susceptibility, work::AbstractVector)

In-place version of [`premeasure`](@ref) for a susceptibility.
`m` is a d × d × d array, and `work` has the same element type as `m`.

# Arguments
- `work::AbstractVector`: should have at least size D + 2*d² (D+d² for projection, and d² for caching one of the results)
"""
function premeasure!(
    m::AbstractArray{Q, 3},
    pm::Premeasurement,
    obs::Susceptibility,
    work::AbstractVector{Q},
) where {Q}
    V = pm.basis
    u = pm.eigen.vectors
    d = length(pm.eigen.values)
    D = length(first(V))
    A = obs.observable
    B = obs.field

    size(m) == (d, d, d) || throw(DimensionMismatch("$(size(m)), $d"))
    length(work) < D + d*d*2 && resize!(work, D + d*d*2)

    # work[1:D+d*d] is used by _project!. work[D+d*d+1:D+d*d*2] holds the projected matrix,
    # first of A, and then (after A has been stored in m) of B.
    aij = reshape(view(work, D+d*d+1:D+d*d*2), d, d)
    _project!(aij, A, V, u, work)
    for k in 1:d, j in 1:d, i in 1:d
        @inbounds m[i, j, k] = u[1, i] * aij[i, j]
    end

    bjk = aij
    _project!(bjk, B, V, u, work)
    for k in 1:d, j in 1:d
        @inbounds bval = bjk[j, k] * conj(u[1, k])
        for i in 1:d
            @inbounds m[i, j, k] *= bval
        end
    end
    return m
end

function premeasure!(m::AbstractArray{Q, 3}, pm::Premeasurement, obs::Susceptibility) where {Q}
    d = length(pm.eigen.values)
    D = length(first(pm.basis))
    return premeasure!(m, pm, obs, Vector{Q}(undef, D + 2*d*d))
end


"""
    measure(obs, E, temperature; tol=Base.rtoldefault(eltype(E)), shift=0)

Measure observable of a single sample (a single Lanczos run started from a normalized vector `|r⟩`),
using the Boltzmann weights `exp(-(E - shift) / temperature)`.

The return value is the *unnormalized* thermal sum of the sample, depending on the rank of `obs`:
- vector from `premeasure(pm, pow)`: `⟨r| H^pow exp(-β(H-E₀)) |r⟩` (partition function for `pow = 0`)
- matrix from `premeasure(pm, Observable(A))`: `⟨r| exp(-β(H-E₀)/2) A exp(-β(H-E₀)/2) |r⟩`
- rank-3 tensor from `premeasure(pm, Susceptibility(A, B))`:
  `∫₀^β dτ ⟨r| exp(-(β-τ)(H-E₀)/2) A exp(-τ(H-E₀)) B exp(-(β-τ)(H-E₀)/2) |r⟩`

where `β = 1/temperature`, `E₀ = shift`, and `H` is restricted to the Krylov space of the sample.
Thermal expectation values are ratios of the sums of these over samples, e.g.
`⟨A⟩ ≈ Σᵣ measure(aᵣ, Eᵣ, T) / Σᵣ measure(zᵣ, Eᵣ, T)`, and the partition function is
`Z ≈ (D/R) Σᵣ measure(zᵣ, Eᵣ, T)` for `R` samples in a `D`-dimensional Hilbert space.

Since the return values are meant to be summed over samples before taking the ratio, no shift of energy is
applied implicitly. At low temperatures `exp(-E/temperature)` overflows for negative `E`;
supply the same `shift` (e.g. a lower bound of the energies, or the lowest Ritz value of all samples)
for all samples and all quantities that enter the ratio. Every return value is multiplied by `exp(shift/temperature)`
relative to the unshifted one, which cancels in the ratio.

# Arguments
- `obs`: tensor elements
- `E`: Ritz eigenvalues
- `temperature`: temperature

# Keyword Arguments
- `tol`: `temperature` is considered zero if its magnitude is not greater than `tol`.
  In that case, only the Ritz values within `tol` of the lowest one are kept with weight 1, and `shift` is ignored.
  A susceptibility diverges in this limit.
- `shift`: reference energy `E₀`
"""
function measure(obs::AbstractArray, E::AbstractVector{R}, temperature::Real; tol::Real=Base.rtoldefault(R), shift::Real=0) where {R}
    @boundscheck let
        d = length(E)
        size(obs, 1) == d || throw(DimensionMismatch("$(size(obs)), $d"))
    end
    if abs(temperature) <= tol
        @warn "it is recommended that you do not use FTLM for zero temperature property" maxlog=1
        # assume that E contains the ground state
        halfboltzmann = (abs.(E .- minimum(E)) .<= tol)
        beta = oftype(float(temperature), Inf)
    else
        halfboltzmann = exp.( -(0.5/temperature) .* (E .- shift) )
        beta = inv(temperature)
    end
    return _measure(obs, E, halfboltzmann, beta)
end

_measure(obs::AbstractArray, E::AbstractVector, halfboltzmann::AbstractVector, beta::Real) = measure(obs, E, halfboltzmann)
_measure(obs::AbstractArray{<:Number, 3}, E::AbstractVector, halfboltzmann::AbstractVector, beta::Real) = measure(obs, E, halfboltzmann; beta=beta)


"""
    measure(obs, E, halfboltzmann)
    measure(obs, E, halfboltzmann; beta)

Measure observable of a single sample, given the square roots of the Boltzmann weights.
See `measure(obs, E, temperature)` for the definition of the return value.

# Arguments
- `obs`: tensor elements. A tensor of rank 1, 2, or 3 supported.
- `E`: Ritz eigenvalues
- `halfboltzmann`: exp(-E/2T), or exp(-(E-E₀)/2T) with a reference energy E₀ common to all samples

# Keyword Arguments
- `beta`: inverse temperature 1/T. Required for, and only accepted by, `obs` of rank 3 (susceptibility),
  whose weight `(exp(-βa) - exp(-βb)) / (b - a)` with `a = (E[i] + E[k])/2` and `b = E[j]`
  becomes `β exp(-βa)` for `a = b`, which cannot be computed from `halfboltzmann` alone.
"""
function measure(obs::AbstractVector{S1}, E::AbstractVector{S2}, halfboltzmann::AbstractVector{S3}) where {S1<:Number, S2<:Real, S3<:Real}
    d = length(E)
    @boundscheck let
        d == length(halfboltzmann) || throw(DimensionMismatch("eigenvalues has length $d, half boltzmann has length $(length(halfboltzmann))"))
        size(obs) == (d,) || throw(DimensionMismatch("eigenvalues has length $d, observable has size $(size(obs))"))
    end
    out = zero(promote_type(S1, S2, S3))
    for i in 1:d
        @inbounds out += halfboltzmann[i] * halfboltzmann[i] * obs[i]
    end
    return out
end


function measure(obs::AbstractMatrix{S1}, E::AbstractVector{S2}, halfboltzmann::AbstractVector{S3}) where {S1<:Number, S2<:Real, S3<:Real}
    d = length(E)
    @boundscheck let
        d == length(halfboltzmann) || throw(DimensionMismatch("eigenvalues has length $d, half boltzmann has length $(length(halfboltzmann))"))
        size(obs) == (d, d) || throw(DimensionMismatch("eigenvalues has length $d, observable has size $(size(obs))"))
    end
    out = zero(promote_type(S1, S2, S3))
    for i in 1:d, j in 1:d
        @inbounds out += halfboltzmann[i] * obs[i, j] * halfboltzmann[j]
    end
    return out
end


# ∫₀^β dτ exp(-(β-τ) a) exp(-τ b) = (exp(-βa) - exp(-βb)) / (b - a), given wa = exp(-βa) and wb = exp(-βb).
# The limit b → a is β exp(-βa). Note that a = b for every i = j = k in the sum over (i, j, k).
# For a < b, it is evaluated as exp(-βa) (1 - exp(-β(b-a))) / (b - a), which is free from cancellation.
function _susceptibilityweight(a::Real, b::Real, wa::Real, wb::Real, beta::Real)
    if a > b
        a, b, wa, wb = b, a, wb, wa
    end
    delta = b - a
    iszero(wa) && return zero(wa * beta)
    (iszero(delta) || iszero(beta * delta)) && return wa * beta
    return wa * (-expm1(-beta * delta) / delta)
end


function measure(
    obs::AbstractArray{S1, 3}, E::AbstractVector{S2}, halfboltzmann::AbstractVector{S3};
    beta::Real
) where {S1<:Number, S2<:Real, S3<:Real}
    d = length(E)
    @boundscheck let
        d == length(halfboltzmann) || throw(DimensionMismatch("eigenvalues has length $d, half boltzmann has length $(length(halfboltzmann))"))
        size(obs) == (d, d, d) || throw(DimensionMismatch("eigenvalues has length $d, observable has size $(size(obs))"))
    end
    B = halfboltzmann
    out = zero(float(promote_type(S1, S2, S3)))
    for i in 1:d, j in 1:d, k in 1:d
        @inbounds out += obs[i, j, k] * _susceptibilityweight(0.5 * (E[i] + E[k]), E[j], B[i] * B[k], B[j] * B[j], beta)
    end
    return out
end
