# Finite-temperature Lanczos method for a random Hermitian matrix,
# compared with exact diagonalization.

using FiniteTemperatureLanczos

using LinearAlgebra
using KrylovKit
using Printf
using Random

function main()
    D = 100         # dimension of the Hilbert space
    R = 1000        # number of random vectors
    krylovdim = 40  # number of Lanczos steps
    rng = MersenneTwister(0)

    # Hamiltonian: ring with random complex hopping amplitudes
    h = zeros(ComplexF64, (D, D))
    for i in 1:D
        j = mod(i, D) + 1
        v = rand(rng, ComplexF64)
        h[i, j] = v
        h[j, i] = conj(v)
    end
    hamiltonian = Hermitian(h)

    # Observable: random Hermitian matrix
    o = rand(rng, ComplexF64, (D, D))
    observable = Hermitian(o + o')

    temperatures = [0.1, 0.2, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0]

    # FTLM
    zs = zeros(Float64, length(temperatures))     # partition function
    es = zeros(Float64, length(temperatures))     # energy
    as = zeros(ComplexF64, length(temperatures))  # observable
    work = Vector{ComplexF64}(undef, D + krylovdim^2)
    shift = 0.0 # reference energy, which must be the same for all samples
    for r in 1:R
        v = randn(rng, ComplexF64, D)

        iterator = LanczosIterator(hamiltonian, v)
        factorization = initialize(iterator)
        for _ in 2:krylovdim
            expand!(iterator, factorization)
        end

        pm = premeasure(factorization)
        energies = pm.eigen.values
        if r == 1
            shift = minimum(energies)
        end
        pre_z = premeasure(pm)
        pre_e = premeasureenergy(pm)
        pre_a = premeasure(pm, Observable(observable), work)
        for (it, t) in enumerate(temperatures)
            zs[it] += measure(pre_z, energies, t; shift=shift)
            es[it] += measure(pre_e, energies, t; shift=shift)
            as[it] += measure(pre_a, energies, t; shift=shift)
        end
    end
    ftlm_free_energy = shift .- temperatures .* log.(zs .* (D / R))
    ftlm_energy = es ./ zs
    ftlm_observable = real.(as ./ zs)

    # Exact diagonalization
    eigenvalues, eigenvectors = eigen(hamiltonian)
    oe = eigenvectors' * observable * eigenvectors
    exact_free_energy = zeros(Float64, length(temperatures))
    exact_energy = zeros(Float64, length(temperatures))
    exact_observable = zeros(Float64, length(temperatures))
    for (it, t) in enumerate(temperatures)
        e0 = eigenvalues[1]
        weights = exp.(-(eigenvalues .- e0) ./ t)
        z = sum(weights)
        exact_free_energy[it] = e0 - t * log(z)
        exact_energy[it] = sum(weights .* eigenvalues) / z
        exact_observable[it] = sum(weights .* real.(diag(oe))) / z
    end

    println("Free energy")
    println("     T        FTLM       exact")
    for (it, t) in enumerate(temperatures)
        @printf("%6.2f  %10.5f  %10.5f\n", t, ftlm_free_energy[it], exact_free_energy[it])
    end
    println("Energy")
    println("     T        FTLM       exact")
    for (it, t) in enumerate(temperatures)
        @printf("%6.2f  %10.5f  %10.5f\n", t, ftlm_energy[it], exact_energy[it])
    end
    println("Observable")
    println("     T        FTLM       exact")
    for (it, t) in enumerate(temperatures)
        @printf("%6.2f  %10.5f  %10.5f\n", t, ftlm_observable[it], exact_observable[it])
    end
end

main()
