using QuantumHamiltonian
using ProgressMeter
using LinearAlgebra
using KrylovKit
using Plots

using FiniteTemperatureLanczos

function main()
    global temperatures = 0.1:0.1:4
    n = 8
    (hs, spin) = QuantumHamiltonian.Toolkit.spin_system(n, 1//2)
    hamiltonian = NullOperator()
    for i in 1:n
        j = mod(i, n) + 1
        for μ in [:x, :y, :z]
            hamiltonian += spin(i, μ) * spin(j, μ)
        end
    end
    hamiltonian = simplify(hamiltonian)

    hsr = represent(hs)
    hamiltonian_rep = represent(hsr, hamiltonian)

    R = 1000
    D = dimension(hsr)
    krylovdim = min(D, 50)
    zs = zeros(Float64, (R, length(temperatures)))
    Es = zeros(Float64, (R, length(temperatures)))
    E2s = zeros(Float64, (R, length(temperatures)))
    @showprogress for r in 1:R
        v = rand(ComplexF64, D) * 2 .- (1 + im)
        normalize!(v)

        iterator = LanczosIterator(x -> hamiltonian_rep*x, v)
        factorization = initialize(iterator)
        for _ in 1:krylovdim
            expand!(iterator, factorization)
        end
        pm = premeasure(factorization)
        pre_z  = premeasure(pm, 0)
        pre_E  = premeasure(pm, 1)
        pre_E2 = premeasure(pm, 2)

        for (it, t) in enumerate(temperatures)
            zs[r, it]  = measure(pre_z,  pm.eigen.values, t)
            Es[r, it]  = measure(pre_E,  pm.eigen.values, t)
            E2s[r, it] = measure(pre_E2, pm.eigen.values, t)
        end
    end

    global Eavgs = vcat(collect(transpose(sum(Es, dims=1) ./ sum(zs, dims=1)))...)
    global E2avgs = vcat(collect(transpose(sum(E2s, dims=1) ./ sum(zs, dims=1)))...)

    # Specific heat per site from full diagonalization, for comparison
    energies = eigvals(Hermitian(Matrix(hamiltonian_rep)))
    exact_specific_heat = map(temperatures) do t
        weights = exp.(-(energies .- minimum(energies)) ./ t)
        z = sum(weights)
        E = sum(weights .* energies) / z
        E2 = sum(weights .* energies.^2) / z
        return (E2 - E^2) / t^2 / n
    end

    plot(temperatures, (E2avgs - Eavgs.^2) ./ temperatures.^2 ./ n, label="FTLM", xlims=(0, 2))
    plot!(temperatures, exact_specific_heat, label="Exact")
end

main()