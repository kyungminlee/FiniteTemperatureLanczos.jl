export AbstractObservable
export Observable
export Susceptibility

import LinearAlgebra

"""
    AbstractObservable{S<:Number}

Abstract type of quantities that can be premeasured, with element type `S`.
Concrete types are [`Observable`](@ref) and [`Susceptibility`](@ref).
"""
abstract type AbstractObservable{S<:Number} end

"""
    Observable(A::AbstractMatrix)

Observable represented by a square matrix `A`, whose thermal expectation value is
```math
\\langle A \\rangle = \\mathrm{Tr} \\left[ e^{-\\beta H} A \\right] / Z.
```
"""
struct Observable{S<:Number, M<:AbstractMatrix{<:Number}} <: AbstractObservable{S}
    observable::M
    function Observable(obs::M) where {M<:AbstractMatrix{<:Number}} 
        S = eltype(M)
        LinearAlgebra.checksquare(obs)
        return new{S, M}(obs)
    end
end

"""
    Susceptibility(A::AbstractMatrix, B::AbstractMatrix)

Static susceptibility of observable `A` (field `observable`) with respect to the field
which couples to `B` (field `field`), defined as the imaginary-time integral
```math
\\chi_{AB} = \\int_{0}^{\\beta} d\\tau \\langle A(\\tau) B \\rangle
= \\frac{1}{Z} \\int_{0}^{\\beta} d\\tau \\mathrm{Tr} \\left[ e^{-(\\beta - \\tau) H} A e^{-\\tau H} B \\right]
= \\frac{1}{Z} \\sum_{m,n} \\frac{e^{-\\beta E_m} - e^{-\\beta E_n}}{E_n - E_m} \\langle m \\vert A \\vert n \\rangle \\langle n \\vert B \\vert m \\rangle,
```
where ``A(\\tau) = e^{\\tau H} A e^{-\\tau H}``, and the fraction is ``\\beta e^{-\\beta E_m}`` for ``E_n = E_m``.
The disconnected part ``\\beta \\langle A \\rangle \\langle B \\rangle`` is not subtracted.
`A` and `B` must be square matrices of the same size.

The intermediate states between `A` and `B` are restricted to the Krylov space of each sample (see [`premeasure`](@ref)).
The result is thus exact only if the Krylov space is closed under `A` and `B`, e.g. when it is the whole Hilbert space.
"""
struct Susceptibility{S<:Number, Mo<:AbstractMatrix{<:Number}, Mf<:AbstractMatrix{<:Number}} <: AbstractObservable{S}
    observable::Mo
    field::Mf
    function Susceptibility(o::Mo, f::Mf) where {Mo<:AbstractMatrix{<:Number}, Mf<:AbstractMatrix{<:Number}}
        S = promote_type(eltype(Mo), eltype(Mf))
        if LinearAlgebra.checksquare(o) != LinearAlgebra.checksquare(f)
            throw(DimensionMismatch("observable has dimensions $(size(o)), field has dimensions $(size(f))"))
        end
        return new{S, Mo, Mf}(o, f)
    end
end

Base.eltype(::AbstractObservable{S}) where S = S
Base.eltype(::Type{<:AbstractObservable{S}}) where S = S
Base.size(obs::Observable, i...) = size(obs.observable, i...)
Base.size(obs::Susceptibility, i...) = size(obs.observable, i...)
