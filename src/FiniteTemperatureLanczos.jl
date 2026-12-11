"""
    FiniteTemperatureLanczos

Finite-temperature Lanczos method for thermal expectation values.

For each random vector, run the Lanczos iteration of KrylovKit, and pass the factorization to
[`premeasure`](@ref) to get a [`Premeasurement`](@ref). The temperature-independent tensors of
the partition function, the powers of energy, an [`Observable`](@ref), or a [`Susceptibility`](@ref)
are then computed by [`premeasure`](@ref), and contracted with the Boltzmann weights by [`measure`](@ref).
"""
module FiniteTemperatureLanczos

include("observable.jl")
include("measurement.jl")

end # module
