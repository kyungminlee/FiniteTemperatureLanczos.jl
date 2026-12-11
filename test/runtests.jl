using Test
using FiniteTemperatureLanczos
using KrylovKit
using QuantumHamiltonian
using Random
using LinearAlgebra

@testset "exports" begin
    for name in names(FiniteTemperatureLanczos)
        @test isdefined(FiniteTemperatureLanczos, name)
    end
end

@testset "observable" begin
    let obs = Observable([1 2; 3 4])
        @test eltype(obs) == Int
        @test size(obs) == (2,2)
        @test size(obs, 1) == 2
    end
    let obs = Observable([1.0 2.0; 3.0 4.0])
        @test eltype(obs) == Float64
        @test size(obs) == (2,2)
        @test size(obs, 1) == 2
    end
    # Hermitian
    let obs = Observable(Hermitian([1.0 0.1im; -0.1im 2.0]))
        @test eltype(obs) == ComplexF64
        @test size(obs) == (2,2)
        @test size(obs, 1) == 2
    end
    @test_throws DimensionMismatch Observable([1 2; 3 4; 5 6])
end

@testset "susceptibility" begin
    let susc = Susceptibility([1 2; 3 4], [5 6; 7 8])
        @test eltype(susc) == Int
        @test size(susc) == (2,2)
        @test size(susc, 1) == 2
    end
    let susc = Susceptibility([1 2; 3 4], [5.0 6.0; 7.0 8.0])
        @test eltype(susc) == Float64
        @test size(susc) == (2,2)
        @test size(susc, 1) == 2
    end
    @test_throws DimensionMismatch Susceptibility([1 2 3; 4 5 6], [7 8 9; 10 11 12])    
    @test_throws DimensionMismatch Susceptibility([1 2; 4 5], [7 8 9; 10 11 12; 13 14 15])
end

# Spin Half Problem
# H = -σz
# measure σx, σy, σz
@testset "measurement-single spin-half" begin
    σx = [0 1; 1 0]
    σy = [0 -im; im 0]
    σz = [1 0; 0 -1]
    Hσx = Hermitian(σx)
    Hσy = Hermitian(σy)
    Hσz = Hermitian(σz)
    
    H = -σz
    temperatures = [0.1, 0.5, 1.0]
    obs_z = zeros(Float64, length(temperatures))
    obs_zp = zeros(Float64, length(temperatures))
    obs_E = zeros(Float64, length(temperatures))
    obs_E2 = zeros(Float64, length(temperatures))
    obs_σz = zeros(ComplexF64, length(temperatures))
    obs_σx = zeros(ComplexF64, length(temperatures))
    obs_σy = zeros(ComplexF64, length(temperatures))
    obs_Hσz = zeros(ComplexF64, length(temperatures))
    obs_Hσx = zeros(ComplexF64, length(temperatures))
    obs_Hσy = zeros(ComplexF64, length(temperatures))

    R = 10000
    rng = Random.MersenneTwister(1)
    for r in 1:R
        iterator = LanczosIterator(H, randn(rng, ComplexF64, 2))
        factorization = initialize(iterator)
        expand!(iterator, factorization) # single expansion since D = 2

        pm = premeasure(factorization)
        d = length(pm.basis)
        D = length(first(pm.basis))

        pre_z = premeasure(pm)
        pre_zp = premeasure(pm, 0)
        pre_E = premeasure(pm, 1)
        pre_E2 = premeasure(pm, 2)

        work = Vector{ComplexF64}(undef, D+d*d)
        pre_σx = premeasure(pm, Observable(σx), work)
        pre_σy = premeasure(pm, Observable(σy), work)
        pre_σz = premeasure(pm, Observable(σz), work)
        pre_Hσx = premeasure(pm, Observable(Hσx), work)
        pre_Hσy = premeasure(pm, Observable(Hσy), work)
        pre_Hσz = premeasure(pm, Observable(Hσz), work)
        for (iT, T) in enumerate(temperatures)
            # @show T
            obs_z[iT]  += measure(pre_z, pm.eigen.values, T)
            obs_zp[iT] += measure(pre_zp, pm.eigen.values, T)
            obs_E[iT]  += measure(pre_E, pm.eigen.values, T)
            obs_E2[iT] += measure(pre_E2, pm.eigen.values, T)
            obs_σx[iT] += measure(pre_σx, pm.eigen.values, T)
            obs_σy[iT] += measure(pre_σy, pm.eigen.values, T)
            obs_σz[iT] += measure(pre_σz, pm.eigen.values, T)
            obs_Hσx[iT] += measure(pre_Hσx, pm.eigen.values, T)
            obs_Hσy[iT] += measure(pre_Hσy, pm.eigen.values, T)
            obs_Hσz[iT] += measure(pre_Hσz, pm.eigen.values, T)
        end
    end
    @test obs_zp == obs_z

    meas_σx = obs_σx ./ obs_z
    meas_σy = obs_σy ./ obs_z
    meas_σz = obs_σz ./ obs_z
    meas_Hσx = obs_Hσx ./ obs_z
    meas_Hσy = obs_Hσy ./ obs_z
    meas_Hσz = obs_Hσz ./ obs_z
    meas_E  = obs_E ./ obs_z
    meas_Cv = ((obs_E2./obs_z) - (obs_E./obs_z).^2) ./ temperatures.^2

    # Z  = 2 cosh(1/T)
    # σz = tanh(1/T)
    # E  = -tanh(1/T)
    # Cv = sech(1/T)² / T²

    true_z = cosh.(1 ./ temperatures) .* 2
    true_σx = zeros(Float64, length(temperatures))
    true_σy = zeros(Float64, length(temperatures))
    true_σz = tanh.(1 ./ temperatures)
    true_E = -tanh.(1 ./ temperatures)
    true_Cv = sech.(1 ./ temperatures).^2 ./ temperatures.^2

    @test isapprox(obs_z * (2 / R), true_z; rtol=1E-2, atol=1E-2)
    @test isapprox(true_σx, meas_σx; atol=1E-2)
    @test isapprox(true_σy, meas_σy; atol=1E-2)
    @test isapprox(true_σz, meas_σz; rtol=1E-2)
    @test isapprox(true_σx, meas_Hσx; atol=1E-2)
    @test isapprox(true_σy, meas_Hσy; atol=1E-2)
    @test isapprox(true_σz, meas_Hσz; rtol=1E-2)
    @test isapprox(true_E, meas_E; rtol=1E-2)
    @test isapprox(true_Cv, meas_Cv; rtol=1E-2, atol=1E-2, nans=true)
end

@testset "measure-spin chain" begin
    nsites = 6
    hs, pauli = QuantumHamiltonian.Toolkit.spin_half_system(nsites)
    hsr = represent(hs)
    hamiltonian = - simplify(sum(pauli(i, μ) * pauli(mod(i, nsites)+1, μ) for i in 1:nsites for μ in [:x, :y, :z])) - simplify(sum(pauli(i, :z) for i in 1:nsites))
    hamiltonian_rep = represent(hsr, hamiltonian)
    hamiltonian_mat = Matrix(hamiltonian_rep)

    spin_corr = simplify(sum(pauli(1, μ) * pauli(2, μ) for μ in [:x, :y, :z]))
    spin_corr_rep = represent(hsr, spin_corr)
    spin_corr_mat = Matrix(spin_corr_rep)

    temperatures = [0.1, 0.2, 0.5, 1.0, 2.0, 5.0]
    obs_z1 = zeros(Float64, length(temperatures))
    obs_z2 = zeros(Float64, length(temperatures))
    obs_E1 = zeros(Float64, length(temperatures))
    obs_E2 = zeros(Float64, length(temperatures))
    obs_sc1 = zeros(ComplexF64, length(temperatures))
    obs_sc2 = zeros(ComplexF64, length(temperatures))
    rng = MersenneTwister(0)
    v0 = randn(rng, ComplexF64, dimension(hsr))
    normalize!(v0)
    pm1 = let
        iterator = LanczosIterator(hamiltonian_rep, v0)
        factorization = initialize(iterator)
        for i in 2:6
            expand!(iterator, factorization) # single expansion since D = 2
        end
        premeasure(factorization)
    end
    pm2 = let
        iterator = LanczosIterator(hamiltonian_mat, v0)
        factorization = initialize(iterator)
        for i in 2:6
            expand!(iterator, factorization) # single expansion since D = 2
        end
        premeasure(factorization)
    end
    @test all(isapprox.(pm1.basis, pm2.basis))
    @test isapprox(pm1.eigen.values, pm2.eigen.values)

    work = let d=6, D=dimension(hsr)
        Vector{ComplexF64}(undef, D + d*d)
    end

    pre_z1 = premeasure(pm1)
    pre_z2 = premeasure(pm2)
    pre_E1 = premeasure(pm1, 1)
    pre_E2 = premeasure(pm2, 1)
    pre_sc1 = premeasure(pm1, Observable(spin_corr_rep), work)
    pre_sc2 = premeasure(pm2, Observable(spin_corr_mat), work)
    for (iT, T) in enumerate(temperatures)
        # @show T
        obs_z1[iT]  += measure(pre_z1, pm1.eigen.values, T)
        obs_z2[iT]  += measure(pre_z2, pm2.eigen.values, T)
        obs_E1[iT]  += measure(pre_E1, pm1.eigen.values, T)
        obs_E2[iT]  += measure(pre_E2, pm2.eigen.values, T)
        obs_sc1[iT] += measure(pre_sc1, pm1.eigen.values, T)
        obs_sc2[iT] += measure(pre_sc2, pm2.eigen.values, T)
    end
    @test isapprox(obs_z1, obs_z2)
    @test isapprox(obs_E1, obs_E2)
    @test isapprox(obs_sc1, obs_sc2)
end

# Reference values for a single normalized start vector r, from the full diagonalization of H.
#   z = ⟨r| exp(-β(H-E₀)) |r⟩
#   a = ⟨r| exp(-β(H-E₀)/2) A exp(-β(H-E₀)/2) |r⟩
#   χ = ∫₀^β dτ ⟨r| exp(-(β-τ)(H-E₀)/2) A exp(-τ(H-E₀)) B exp(-(β-τ)(H-E₀)/2) |r⟩
function exact_sample(H::AbstractMatrix, A::AbstractMatrix, B::AbstractMatrix, r::AbstractVector, T::Real; shift::Real=0)
    β = 1 / T
    e, U = eigen(Hermitian(Matrix(H)))
    e = e .- shift
    c = U' * normalize(r)
    Ae = U' * A * U
    Be = U' * B * U
    w = exp.(-β .* e)
    hw = exp.(-0.5 * β .* e)
    z = sum(abs2.(c) .* w)
    a = dot(hw .* c, Ae * (hw .* c))
    χ = zero(ComplexF64)
    D = length(e)
    for l in 1:D, m in 1:D, n in 1:D
        x = 0.5 * (e[l] + e[n])
        y = e[m]
        weight = if abs(x - y) <= 1E-10 * max(1, abs(x), abs(y))
            β * exp(-β * x)
        else
            (exp(-β * x) - exp(-β * y)) / (y - x)
        end
        χ += conj(c[l]) * Ae[l, m] * Be[m, n] * c[n] * weight
    end
    return (z, a, χ)
end

function lanczos_premeasurement(H, r::AbstractVector, steps::Integer)
    iterator = LanczosIterator(H, r)
    factorization = initialize(iterator)
    for _ in 2:steps
        expand!(iterator, factorization)
    end
    return premeasure(factorization)
end

@testset "exact diagonalization" begin
    rng = MersenneTwister(1)
    D = 12
    for S in [Float64, ComplexF64]
        H = Hermitian(randn(rng, S, D, D))
        A = Hermitian(randn(rng, S, D, D))
        B = Hermitian(randn(rng, S, D, D))
        G = randn(rng, S, D, D) # not Hermitian
        r = randn(rng, S, D)
        pm = lanczos_premeasurement(H, r, D)
        @test length(pm.eigen.values) == D
        E = pm.eigen.values
        @test isapprox(E, eigvals(H); rtol=1E-8)

        pre_z = premeasure(pm)
        pre_E = premeasure(pm, 1)
        pre_E2 = premeasure(pm, 2)
        @test premeasure(pm, 0) == pre_z
        @test premeasureenergy(pm) == pre_E
        @test premeasureenergy(pm, 2) == pre_E2
        @test premeasure!(zeros(D), pm) == pre_z
        @test premeasure!(zeros(D), pm, 2) == pre_E2
        @test premeasureenergy!(zeros(D), pm) == pre_E
        @test premeasureenergy!(zeros(D), pm, 2) == pre_E2

        # without work space
        pre_A = premeasure(pm, Observable(A))
        pre_G = premeasure(pm, Observable(G))
        pre_H = premeasure(pm, Observable(H))
        pre_AB = premeasure(pm, Susceptibility(A, B))
        pre_GB = premeasure(pm, Susceptibility(G, B))
        @test eltype(pre_A) == S
        @test eltype(pre_AB) == S
        @test size(pre_A) == (D, D)
        @test size(pre_AB) == (D, D, D)

        # with work space (too short one is resized)
        let work = Vector{S}(undef, D + D*D)
            @test premeasure(pm, Observable(A), work) ≈ pre_A
            @test premeasure(pm, Observable(G), work) ≈ pre_G
            @test premeasure(pm, Susceptibility(A, B), work) ≈ pre_AB
            @test length(work) == D + 2*D*D
            @test premeasure(pm, Susceptibility(G, B), work) ≈ pre_GB
            @test premeasure!(zeros(S, D, D), pm, Observable(A), work) ≈ pre_A
            @test premeasure!(zeros(S, D, D, D), pm, Susceptibility(A, B), work) ≈ pre_AB
        end
        @test premeasure!(zeros(S, D, D), pm, Observable(A)) ≈ pre_A
        @test premeasure!(zeros(S, D, D, D), pm, Susceptibility(A, B)) ≈ pre_AB
        @test_throws DimensionMismatch premeasure!(zeros(S, D, D, D+1), pm, Susceptibility(A, B))

        for T in [0.3, 1.0, 5.0]
            z, a, χ = exact_sample(H, A, B, r, T)
            _, g, χg = exact_sample(H, G, B, r, T)
            _, h, _ = exact_sample(H, H, B, r, T)
            _, h2, _ = exact_sample(H, H*H, B, r, T)
            @test measure(pre_z, E, T) ≈ z
            @test measure(pre_E, E, T) ≈ h
            @test measure(pre_E2, E, T) ≈ h2
            @test measure(pre_H, E, T) ≈ h
            @test measure(pre_A, E, T) ≈ a
            @test measure(pre_G, E, T) ≈ g
            @test measure(pre_AB, E, T) ≈ χ
            @test measure(pre_GB, E, T) ≈ χg

            # half boltzmann
            hb = exp.(-0.5 / T .* E)
            @test measure(pre_z, E, hb) ≈ z
            @test measure(pre_A, E, hb) ≈ a
            @test measure(pre_AB, E, hb; beta=1/T) ≈ χ
        end
    end

    # Susceptibility is the imaginary-time integral ∫₀^β dτ ⟨A(τ) B⟩ (times partition function)
    let H = Hermitian(randn(rng, ComplexF64, D, D)),
        A = Hermitian(randn(rng, ComplexF64, D, D)),
        B = Hermitian(randn(rng, ComplexF64, D, D)),
        r = normalize(randn(rng, ComplexF64, D)),
        T = 0.7
        β = 1 / T
        pm = lanczos_premeasurement(H, r, D)
        integrand(τ) = let half = exp(-0.5 * (β - τ) * H) * r
            dot(half, A * (exp(-τ * H) * (B * half)))
        end
        n = 400 # Simpson's rule
        integral = (β / n / 3) * sum((i == 0 || i == n ? 1 : isodd(i) ? 4 : 2) * integrand(β * i / n) for i in 0:n)
        @test isapprox(measure(premeasure(pm, Susceptibility(A, B)), pm.eigen.values, T), integral; rtol=1E-6)
    end
end

@testset "degenerate spectrum" begin
    # weights for degenerate energies
    @test measure(ones(2, 2, 2), [1.0, 1.0], 2.0) ≈ 8 * 0.5 * exp(-0.5)
    @test measure(ones(1, 1, 1), [-3.0], 0.5) ≈ 2.0 * exp(6.0)
    @test measure(ones(2, 2, 2), [1.0, 1.0], exp.(-0.25 .* [1.0, 1.0]); beta=0.5) ≈ 8 * 0.5 * exp(-0.5)
    @test_throws UndefKeywordError measure(ones(2, 2, 2), [1.0, 1.0], exp.(-0.25 .* [1.0, 1.0]))
    # nearly degenerate
    @test measure(ones(2, 2, 2), [1.0, 1.0 + 1E-12], 2.0) ≈ 8 * 0.5 * exp(-0.5)
    # non-degenerate
    let obs = zeros(2, 2, 2)
        obs[1, 2, 1] = 1.0
        @test measure(obs, [0.0, 1.0], [1.0, exp(-0.5)]; beta=1.0) ≈ 1 - exp(-1)
        @test measure(obs, [0.0, 1.0], 1.0) ≈ 1 - exp(-1)
    end

    # degenerate and equally spaced eigenvalues
    rng = MersenneTwister(2)
    eigenvalues = [-1.0, -1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0]
    D = length(eigenvalues)
    U = Matrix(qr(randn(rng, ComplexF64, D, D)).Q)
    H = Hermitian(U * Diagonal(eigenvalues) * U')
    A = Hermitian(randn(rng, ComplexF64, D, D))
    B = Hermitian(randn(rng, ComplexF64, D, D))
    r = randn(rng, ComplexF64, D)

    # The Krylov space of a single Lanczos run contains one state per distinct eigenvalue.
    # It is closed under H, which makes the partition function and the observable exact.
    let pm = lanczos_premeasurement(H, r, 4), E = pm.eigen.values
        @test isapprox(E, [-1.0, 0.0, 1.0, 2.0]; atol=1E-8)
        pre_z = premeasure(pm)
        pre_A = premeasure(pm, Observable(A))
        pre_AB = premeasure(pm, Susceptibility(A, B))
        for T in [0.3, 1.0, 5.0]
            z, a, _ = exact_sample(H, A, B, r, T)
            @test measure(pre_z, E, T) ≈ z
            @test measure(pre_A, E, T) ≈ a
            @test isfinite(measure(pre_AB, E, T))
        end
    end

    # Premeasurement of the full space, with exactly degenerate eigenvalues
    let Q = Matrix(qr(hcat(r, randn(rng, ComplexF64, D, D-1))).Q)
        Q[:, 1] .= normalize(r)
        @test Q' * Q ≈ I
        basis = KrylovKit.OrthonormalBasis([Q[:, i] for i in 1:D])
        pm = Premeasurement(Eigen(eigenvalues, Q' * U), basis)
        E = pm.eigen.values
        @test E == eigenvalues
        pre_z = premeasure(pm)
        pre_A = premeasure(pm, Observable(A))
        pre_AB = premeasure(pm, Susceptibility(A, B))
        for T in [0.3, 1.0, 5.0]
            z, a, χ = exact_sample(H, A, B, r, T)
            @test measure(pre_z, E, T) ≈ z
            @test measure(pre_A, E, T) ≈ a
            @test isfinite(measure(pre_AB, E, T))
            @test measure(pre_AB, E, T) ≈ χ
        end
    end
end

@testset "low temperature" begin
    rng = MersenneTwister(3)
    D = 12
    H = Hermitian(100 * randn(rng, ComplexF64, D, D))
    A = Hermitian(randn(rng, ComplexF64, D, D))
    B = Hermitian(randn(rng, ComplexF64, D, D))
    E0 = minimum(eigvals(H))
    @test E0 < -100
    rs = [randn(rng, ComplexF64, D) for _ in 1:3]
    pms = [lanczos_premeasurement(H, r, D) for r in rs]
    pre_zs = [premeasure(pm) for pm in pms]
    pre_Es = [premeasure(pm, 1) for pm in pms]
    pre_As = [premeasure(pm, Observable(A)) for pm in pms]
    pre_ABs = [premeasure(pm, Susceptibility(A, B)) for pm in pms]

    # Without shift, the Boltzmann weights overflow
    let T = 0.01
        @test !isfinite(measure(pre_zs[1], pms[1].eigen.values, T))
    end

    for T in [0.01, 0.1, 1.0]
        z = sum(measure(pre, pm.eigen.values, T; shift=E0) for (pre, pm) in zip(pre_zs, pms))
        e = sum(measure(pre, pm.eigen.values, T; shift=E0) for (pre, pm) in zip(pre_Es, pms))
        a = sum(measure(pre, pm.eigen.values, T; shift=E0) for (pre, pm) in zip(pre_As, pms))
        χ = sum(measure(pre, pm.eigen.values, T; shift=E0) for (pre, pm) in zip(pre_ABs, pms))
        @test isfinite(z) && z > 0
        @test isfinite(e) && isfinite(a) && isfinite(χ)
        exact = [exact_sample(H, A, B, r, T; shift=E0) for r in rs]
        exact_z = sum(x[1] for x in exact)
        exact_a = sum(x[2] for x in exact)
        exact_χ = sum(x[3] for x in exact)
        exact_e = sum(exact_sample(H, H, B, r, T; shift=E0)[2] for r in rs)
        @test z ≈ exact_z
        @test a / z ≈ exact_a / exact_z
        @test e / z ≈ exact_e / exact_z
        @test χ / z ≈ exact_χ / exact_z
    end
    @test isapprox(
        sum(measure(pre, pm.eigen.values, 0.01; shift=E0) for (pre, pm) in zip(pre_Es, pms))
        / sum(measure(pre, pm.eigen.values, 0.01; shift=E0) for (pre, pm) in zip(pre_zs, pms)),
        E0; rtol=1E-6
    )

    # shift multiplies every quantity by exp(shift/T)
    let T = 50.0, pm = pms[1], E = pms[1].eigen.values, factor = exp(E0 / T)
        @test measure(pre_zs[1], E, T; shift=E0) ≈ factor * measure(pre_zs[1], E, T)
        @test measure(pre_Es[1], E, T; shift=E0) ≈ factor * measure(pre_Es[1], E, T)
        @test measure(pre_As[1], E, T; shift=E0) ≈ factor * measure(pre_As[1], E, T)
        @test measure(pre_ABs[1], E, T; shift=E0) ≈ factor * measure(pre_ABs[1], E, T)
    end
end

@testset "zero temperature" begin
    # only the lowest Ritz value contributes
    @test (@test_logs (:warn,) match_mode=:any measure([0.25, 0.75], [-1.0, 1.0], 0.0)) == 0.25
    @test (@test_logs (:warn,) match_mode=:any measure([1.0 2.0; 3.0 4.0], [1.0, -1.0], 0.0; shift=-1.0)) == 4.0
end
