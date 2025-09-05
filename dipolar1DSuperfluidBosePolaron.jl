using Optim, Optimization, OptimizationOptimJL
using SpecialFunctions
using QuadGK
using FastGaussQuadrature
using Roots
using FiniteDifferences

# Note that the impurity-boson potential implementation is only valid for nu > 1 (always the case here)

struct Impurity
    aIB::Float64
    ϵIB::Float64
    mI::Float64
end

struct ChargedImpurity
    c4::Float64
    b::Float64
    c::Float64
    mI::Float64
end

struct Superfluid
    ρ::Float64
    a::Float64
    ϵ::Float64
    σ::Float64
    ν::Float64
    μ::Float64
    γ::Float64

    function Superfluid(ρ::Float64, a::Float64, ϵ::Float64)
        σ, ν = orderparameters(ρ, a, ϵ)
        q5(u) = @. real(sqrt(1-ϵ+3*ϵ*u^2+0im)^5)
        γ = 256/(15*π*σ^3)*a^(5/2)*quadgk(q5, 0, 1)[1]
        μ = 1/4*(1/ν+ν)*(1/σ^2+σ^2) + ρ*2*a/σ^2*(1+ϵ*(3/(1+ν)-1)) + γ*ρ^(3/2)
        return new(ρ, a, ϵ, σ, ν, μ, γ)
    end
end

function orderparameters(ρ::Float64, a::Float64, ϵ::Float64)
    """Superfluid order parameters"""
    function energy(varparams, params::Vector{Float64})
        ρ = params[1]
        a = params[2]
        ϵ = params[3]
        σ = varparams[1]
        ν = varparams[2]

        q5(u) = @. real(sqrt(1-ϵ+3*ϵ*u^2+0im)^5)
        γ = 256/(15*π*σ^3)*a^(5/2)*quadgk(q5, 0, 1)[1]
        E = 1/4*(1/ν+ν)*(1/σ^2+σ^2) + ρ*a/σ^2*(1+ϵ*(3/(1+ν)-1)) + 2/5*γ*ρ^(3/2)
        return E
    end

    initial_conditions = ones(2)
    lower_bounds = zeros(2)
    upper_bounds = Inf.*ones(2)
    f = OptimizationFunction(energy, Optimization.AutoForwardDiff())
    p = [ρ, a, ϵ]
    problem = Optimization.OptimizationProblem(f, initial_conditions, p, lb = lower_bounds,
                                                                        ub = upper_bounds)
    solution = solve(problem, Optim.IPNewton())
    varparams = solution.u
    σ = varparams[1]
    ν = varparams[2]
    return σ, ν
end

function BdGSolver(q::Union{Float64, Vector{Float64}}, superfluid::Superfluid)
    """Superfluid excitations"""
    ρ = superfluid.ρ
    a = superfluid.a
    ϵ = superfluid.ϵ
    σ = superfluid.σ
    ν = superfluid.ν
    μ = superfluid.μ
    γ = superfluid.γ

    Q = @. sqrt(ν)*σ^2*q^2/2
    Vq = @. ifelse(Q > 7e2, 2*a/σ^2*(1-ϵ), ifelse(Q==0, 2*a/σ^2*(1+ϵ*(3/(1+ν)-1)),
                                    2*a/σ^2*(1+ϵ*(3*(1+Q*exp(Q)*expinti(-Q))/(1+ν)-1))))

    ω = @. sqrt(q^2/2*(q^2/2+2*ρ*Vq+3*γ*ρ^(3/2)))

    v = @. (1-2*ω/q^2)/(2*sqrt(2*ω)/q)
    u = @. sqrt(2*ω)/q+v

    return ω, u, v
end

function polaronenergy(impurity::Impurity, superfluid::Superfluid,
                            nGL::Int64 = 20, mGL::Int64 = 100, tol::Float64 = 1e-3)
    """GMK Feynman Fröhlich polaronic energy"""

    ρ = superfluid.ρ
    a = superfluid.a
    ϵ = superfluid.ϵ
    σ = superfluid.σ
    ν = superfluid.ν
    μ = superfluid.μ
    γ = superfluid.γ

    aIB = impurity.aIB
    ϵIB = impurity.ϵIB
    mI = impurity.mI

    roots, weights = gausslegendre(nGL)

    kernel = zeros(Float64, nGL*mGL)
    reshaped_kernel = reshape(kernel, (1, 1, nGL, mGL))

    au = @. π/(2*mGL)*$reshape($LinRange(0, mGL-1, mGL), (1,mGL))
    bu = @. π/(2*mGL)*$reshape($LinRange(1, mGL, mGL), (1,mGL))
    thetau = @. 1/2*(bu+au)+1/2*(bu-au)*roots
    u = @. tan(thetau)^2
    jacobian_u = @. 2*tan(thetau)/cos(thetau)^2

    av = @. π/(2*mGL)*$reshape($LinRange(0, mGL-1, mGL), (1,1,1,mGL))
    bv = @. π/(2*mGL)*$reshape($LinRange(1, mGL, mGL), (1,1,1,mGL))
    thetav = @. 1/2*(bv+av)+1/2*(bv-av)*$reshape(roots, (1,1,nGL,1))
    v = @. tan(thetav)^2
    jacobian_v = @. 2*tan(thetav)/cos(thetav)^2
    reshaped_v = reshape(v, (1,1,nGL*mGL))

    aq = @. π/(2*mGL)*$reshape($LinRange(0, mGL-1, mGL), (1,1,1,mGL))
    bq = @. π/(2*mGL)*$reshape($LinRange(1, mGL, mGL), (1,1,1,mGL))
    thetaq = @. 1/2*(bq+aq)+1/2*(bq-aq)*$reshape(roots, (1,1,nGL,1))
    q = @. tan(thetaq)^2
    jacobian_q = @. 2*tan(thetaq)/cos(thetaq)^2

    mr = 1/(1/mI+1)
    gIB = 2*pi*aIB/mr

    function VIB(q)
        first_term  = gIB*(1-ϵIB)*mI/pi*sqrt(ν/((ν+mI*σ^2)*(1+mI*ν*σ^2)))
        integrand_func = k -> @. k^3/(k^2+q^2)*exp(-k^2*(ν+mI*σ^2)/(4*mI*ν))*(besselix(0, k^2*σ^2*(ν^2-1)/(8*ν))-besselix(1, k^2*σ^2*(ν^2-1)/(8*ν)))
        second_term = @. 3*gIB*ϵIB/(4*pi)*quadgk(integrand_func, 0, Inf)[1]
        return @. first_term + second_term
    end

    ω, ucoeff, vcoeff = BdGSolver(reshape(q, nGL*mGL), superfluid)
    Vcoeff = @. ucoeff + vcoeff

    convergence = false
    energies = Float64[]
    energy = 0.0
    @views while !convergence
        integrand_1 = @. (log(1+reshaped_kernel/v^2)-reshaped_kernel/(reshaped_kernel+v^2))
        integral_1 = @. $sum(1/2*(bv-av)*$sum($reshape(weights,(1,1,nGL,1))*
                                            jacobian_v*integrand_1, dims=3), dims=4)[1]
        energy_1 = 1/(2*π)*integral_1

        integrand_2 = @. (1-cos(v*u))/(reshaped_kernel+v^2)
        integral_2 = @. $reshape($sum(1/2*(bv-av)*$sum($reshape(weights,(1,1,nGL,1))*
                                jacobian_v*integrand_2, dims=3), dims=4),(nGL,mGL))
        integrand_3 = @. $VIB(q)^2*$reshape(Vcoeff^2,(1,1,nGL,mGL))*
                            exp(-$reshape(ω, (1,1,nGL,mGL))*u-q^2/(mI*π)*integral_2)
        integral_3 = @. $reshape($sum(1/2*(bq-aq)*$sum(jacobian_q*
                    $reshape(weights,(1,1,nGL,1))*integrand_3, dims=3), dims=4),(nGL,mGL))
        energy_2 = @. -ρ/π*$sum(1/2*(bu-au)*$sum(jacobian_u*weights*
                                                        integral_3,dims=1),dims=2)[1]

        energy = energy_1 + energy_2

        integrand_2 = @. (1-cos(v*u))/(reshaped_kernel+v^2)
        integral_2 = @. $reshape($sum(1/2*(bv-av)*$sum($reshape(weights,(1,1,nGL,1))*
                                jacobian_v*integrand_2, dims=3), dims=4),(nGL,mGL))
        integrand_3 = @. q^2*$VIB(q)^2*$reshape(Vcoeff^2,(1,1,nGL,mGL))*
                            exp(-$reshape(ω, (1,1,nGL,mGL))*u-q^2/(mI*π)*integral_2)
        integral_3 = @. $reshape($sum(1/2*(bq-aq)*$sum(jacobian_q*
                    $reshape(weights,(1,1,nGL,1))*integrand_3, dims=3), dims=4),(nGL,mGL))
        kernel = @. 4*ρ/(π*mI)*$sum(1/2*(bu-au)*$sum(jacobian_u*weights*
                                    integral_3*sin(reshaped_v*u/2)^2,dims=1),dims=2)
        reshaped_kernel = reshape(kernel, (1, 1, nGL, mGL))

        if length(energies) > 0
            error = abs((energies[end]-energy)/energy)
            convergence = (error < tol)
        end
        push!(energies, energy)
    end

    return energy, kernel
end

function polaronenergy_perturbation(impurity::Impurity, superfluid::Superfluid)
    """Perturbation theory Fröhlich polaronic energy"""

    ρ = superfluid.ρ
    a = superfluid.a
    ϵ = superfluid.ϵ
    σ = superfluid.σ
    ν = superfluid.ν
    μ = superfluid.μ
    γ = superfluid.γ

    aIB = impurity.aIB
    ϵIB = impurity.ϵIB
    mI = impurity.mI

    mr = 1/(1/mI+1)
    gIB = 2*pi*aIB/mr

    function VIB(q)
        first_term  = gIB*(1-ϵIB)*mI/pi*sqrt(ν/((ν+mI*σ^2)*(1+mI*ν*σ^2)))
        integrand_func = k -> @. k^3/(k^2+q^2)*exp(-k^2*(ν+mI*σ^2)/(4*mI*ν))*(besselix(0, k^2*σ^2*(ν^2-1)/(8*ν))-besselix(1, k^2*σ^2*(ν^2-1)/(8*ν)))
        second_term = @. 3*gIB*ϵIB/(4*pi)*quadgk(integrand_func, 0, Inf)[1]
        return @. first_term + second_term
    end

    function integrand(q)
        omega, ucoeff, vcoeff = BdGSolver(q, superfluid)
        return -ρ/pi*VIB(q)^2*(ucoeff+vcoeff)^2/(omega+q^2/(2*mI))
    end

    return quadgk(integrand, 0, Inf)[1]
end

function polaronradius(impurity::Impurity, superfluid::Superfluid,
                            nGL::Int64 = 20, mGL::Int64 = 100, tol::Float64 = 1e-3)
    """Polaron radius"""

    ρ = superfluid.ρ
    a = superfluid.a
    ϵ = superfluid.ϵ
    σ = superfluid.σ
    ν = superfluid.ν
    μ = superfluid.μ
    γ = superfluid.γ

    aIB = impurity.aIB
    ϵIB = impurity.ϵIB
    mI = impurity.mI

    roots, weights = gausslegendre(nGL)

    av = @. π/(2*mGL)*$reshape($LinRange(0, mGL-1, mGL), (1,mGL))
    bv = @. π/(2*mGL)*$reshape($LinRange(1, mGL, mGL), (1,mGL))
    thetav = @. 1/2*(bv+av)+1/2*(bv-av)*roots
    v = @. tan(thetav)^2
    jacobian_v = @. 2*tan(thetav)/cos(thetav)^2

    energy, kernel = polaronenergy(impurity, superfluid, nGL, mGL, tol)
    kernel = reshape(kernel, (nGL, mGL))

    integrand = @. kernel/(kernel+v^2)
    integral = @. $sum(1/2*(bv-av)*$sum(weights*jacobian_v*integrand, dims=1), dims=2)[1]
    rpolaron = sqrt(pi/(4*mI*integral))

    return rpolaron
end

function absorption(omega, impurity::ChargedImpurity, superfluid::Superfluid)
    """Weak-coupling optical absorption"""
    ρ = superfluid.ρ
    a = superfluid.a
    ϵ = superfluid.ϵ
    σ = superfluid.σ
    ν = superfluid.ν
    μ = superfluid.μ
    γ = superfluid.γ

    c4 = impurity.c4
    b = impurity.b
    c = impurity.c
    mI = impurity.mI

    function V3D(q)
        return c4*pi^2/b*(4*b*c^2*(exp(-c*q)-exp(-b*q))-q*(b^4-c^4)*exp(-b*q))/((b^2-c^2)^2*q)
    end
    function VIB(q)
        integrand_func = k -> k*V3D(sqrt(q^2+k^2))*exp(-k^2*(ν+mI*σ^2)/(4*mI*ν))*besselix(0, k^2*σ^2*(ν^2-1)/(8*ν))
        return 1/(2*pi)*quadgk(integrand_func, 0, Inf)[1]
    end
    
    res = 0
    func = k -> omega - k^2/(2*mI)-BdGSolver(k, superfluid)[1]
    roots = find_zeros(func, 0, 100)
    for root in roots
        diff = abs(FiniteDifferences.forward_fdm(5, 1)(func, root))
        res += root^2*ρ*VIB(root)^2/diff*(BdGSolver(root, superfluid)[2]+BdGSolver(root, superfluid)[3])^2
    end
    return res/(omega^3*mI^2)
end

function impurity_density(x::Vector{Float64}, impurity::Impurity, superfluid::Superfluid)
    """Change in density due to heavy polaron (Fröhlich)"""

    ρ = superfluid.ρ
    a = superfluid.a
    ϵ = superfluid.ϵ
    σ = superfluid.σ
    ν = superfluid.ν
    μ = superfluid.μ
    γ = superfluid.γ

    aIB = impurity.aIB
    ϵIB = impurity.ϵIB
    mI = impurity.mI

    psi_bg = sqrt(ρ)*ones(Float64, size(x))

    gIB = 2*pi*aIB
    function VIB(q)
        first_term  = gIB*(1-ϵIB)/(pi*σ^2)
        integrand_func = k -> @. k^3/(k^2+q^2)*exp(-k^2*σ^2/(4*ν))*(besselix(0, k^2*σ^2*(ν^2-1)/(8*ν))-besselix(1, k^2*σ^2*(ν^2-1)/(8*ν)))
        second_term = @. 3*gIB*ϵIB/(4*pi)*quadgk(integrand_func, 0, Inf)[1]
        return @. first_term + second_term
    end

    function integrand(k)
        omega, u, v = BdGSolver(k, superfluid)
        res = 2*cos.(k*x)*VIB(k)*(u+v)^2/omega
        return res
    end

    return -sqrt(ρ)/pi*psi_bg.*quadgk(integrand, 0, Inf)[1]
end

function polaronenergy_heavy(impurity::Impurity, superfluid::Superfluid)
    """Fröhlich heavy polaronic energy"""

    ρ = superfluid.ρ
    σ = superfluid.σ
    ν = superfluid.ν

    aIB = impurity.aIB
    ϵIB = impurity.ϵIB

    gIB = 2*pi*aIB

    function VIB(q)
        first_term  = gIB*(1-ϵIB)/(pi*σ^2)
        integrand_func = k -> @. k^3/(k^2+q^2)*exp(-k^2*σ^2/(4*ν))*(besselix(0, k^2*σ^2*(ν^2-1)/(8*ν))-besselix(1, k^2*σ^2*(ν^2-1)/(8*ν)))
        second_term = @. 3*gIB*ϵIB/(4*pi)*quadgk(integrand_func, 0, Inf)[1]
        return @. first_term + second_term
    end

    function integrand(q)
        omega, u, v = BdGSolver(q, superfluid)
        return -ρ/pi*VIB(q)^2*(u+v)^2/omega
    end

    return quadgk(integrand, 0.0, Inf)[1]
end