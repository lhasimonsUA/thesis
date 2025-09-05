using LinearAlgebra
using Optimization, Optim, OptimizationOptimJL
using SpecialFunctions
using QuadGK
using FastGaussQuadrature
using FiniteDifferences
using Roots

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

struct Supersolid
    ρ::Float64
    ρ0::Float64
    a::Float64
    ϵ::Float64
    N::Int64
    Δ::Vector{Float64}
    Δ0::Vector{Float64}
    ks::Float64
    σ::Float64
    ν::Float64
    μ::Float64
    γ::Float64

    function Supersolid(ρ::Float64, a::Float64, ϵ::Float64, N::Int64)
        Δ, ks, σ, ν = orderparameters(ρ, a, ϵ, N)
        q5(u) = @. real(sqrt(1-ϵ+3*ϵ*u^2+0im)^5)
        γ = 256/(15*π*σ^3)*a^(5/2)*quadgk(q5, 0, 1)[1]
        μ = chemicalpotential(ρ, a, ϵ, N, Δ, ks, σ, ν, γ)
        ρ0 = ρ/(1+1/2*sum(Δ.^2))
        Δ0 = copy(Δ); pushfirst!(Δ0, 2)
        return new(ρ, ρ0, a, ϵ, N, Δ, Δ0, ks, σ, ν, μ, γ)
    end
end

function chemicalpotential(ρ::Float64, a::Float64, ϵ::Float64, N::Int64,
                            Δ::Vector{Float64}, ks::Float64, σ::Float64, ν::Float64,
                            γ::Float64)
    """Supersolid chemical potential"""
    function V(q)
        Q = sqrt(ν)*σ^2*q^2/2
        if Q == 0
            return 2*a/σ^2*(1+ϵ*(3/(1+ν)-1))
        elseif Q > 7e2
            return 2*a/σ^2*(1-ϵ)
        else
            return 2*a/σ^2*(1+ϵ*(3*(1+Q*exp(Q)*expinti(-Q))/(1+ν)-1))
        end
    end

    μKin = ks^2/4*sum(LinRange(1, N, N).^2 .* Δ.^2)/(1+1/2*sum(Δ.^2))
    μt = 1/4*(1/ν+ν)*(1/σ^2+σ^2)
    Δ0 = copy(Δ); pushfirst!(Δ0, 2)
    summation = 0
    for i = -N:N
        for j = -N:N
            for k = -N:N
                if (abs(i+j+k) >= 0) && (abs(i+j+k) <= N)
                    summation += Δ0[abs(i)+1]*Δ0[abs(j)+1]*Δ0[abs(k)+1]*Δ0[abs(i+j+k)+1]*V((i+j)*ks)
                end
            end
        end
    end
    μd = ρ/2^4*summation/(1+1/2*sum(Δ.^2))^2
    summation = 0
    for i = -N:N
        for j = -N:N
            for k = -N:N
                for l = -N:N
                    if (abs(i+j+k+l) >= 0) && (abs(i+j+k+l) <= N)
                        summation += Δ0[abs(i)+1]*Δ0[abs(j)+1]*Δ0[abs(k)+1]*Δ0[abs(l)+1]*Δ0[abs(i+j+k+l)+1]
                    end
                end
            end
        end
    end
    μLHY = γ*ρ^(3/2)/2^5*summation/(1+1/2*sum(Δ.^2))^(5/2)

    μ = μKin + μt + μd + μLHY
    return μ
end

function energy(varparams, params)
    """Supersolid ground-state energy"""
    ρ = params[1]
    a = params[2]
    ϵ = params[3]
    N = Int64(params[4])
    Δ = varparams[1:N]
    ks = varparams[N+1]
    σ = varparams[N+2]
    ν = varparams[N+3]

    function V(q)
        Q = sqrt(ν)*σ^2*q^2/2
        if Q == 0
            return 2*a/σ^2*(1+ϵ*(3/(1+ν)-1))
        elseif Q > 7e2
            return 2*a/σ^2*(1-ϵ)
        else
            return 2*a/σ^2*(1+ϵ*(3*(1+Q*exp(Q)*expinti(-Q))/(1+ν)-1))
        end
    end

    EKin = ks^2/4*sum(LinRange(1, N, N).^2 .* Δ.^2)/(1+1/2*sum(Δ.^2))
    Et = 1/4*(1/ν+ν)*(1/σ^2+σ^2)
    Δ0 = copy(Δ); pushfirst!(Δ0, 2)
    summation = 0
    for i = -N:N
        for j = -N:N
            for k = -N:N
                if (abs(i+j+k) >= 0) && (abs(i+j+k) <= N)
                    summation += Δ0[abs(i)+1]*Δ0[abs(j)+1]*Δ0[abs(k)+1]*Δ0[abs(i+j+k)+1]*V((i+j)*ks)
                end
            end
        end
    end
    Ed = ρ/2^5*summation/(1+1/2*sum(Δ.^2))^2
    summation = 0
    for i = -N:N
        for j = -N:N
            for k = -N:N
                for l = -N:N
                    if (abs(i+j+k+l) >= 0) && (abs(i+j+k+l) <= N)
                        summation += Δ0[abs(i)+1]*Δ0[abs(j)+1]*Δ0[abs(k)+1]*Δ0[abs(l)+1]*Δ0[abs(i+j+k+l)+1]
                    end
                end
            end
        end
    end
    q5(u) = @. real(sqrt(1-ϵ+3*ϵ*u^2+0im)^5)
    γ = 256/(15*π*σ^3)*a^(5/2)*quadgk(q5, 0, 1)[1]
    ELHY = 2/5*γ*ρ^(3/2)/2^5*summation/(1+1/2*sum(Δ.^2))^(5/2)

    E = EKin + Et + Ed + ELHY
    return E
end

function orderparameters(ρ::Float64, a::Float64, ϵ::Float64, N::Int64)
    """Supersolid order parameters"""
    initial_conditions = ones(N) 
    push!(initial_conditions,1)
    push!(initial_conditions,1)
    push!(initial_conditions,3)
    lower_bounds = zeros(N+3)
    upper_bounds = Inf.*ones(N+3)
    f = OptimizationFunction(energy, Optimization.AutoForwardDiff())
    p = [ρ, a, ϵ, N]
    problem = Optimization.OptimizationProblem(f, initial_conditions, p, lb = lower_bounds,
                                                                        ub = upper_bounds)
    solution = solve(problem, Optim.IPNewton())

    varparams = solution.u
    Δ = varparams[1:N]
    ks = varparams[N+1]
    σ = varparams[N+2]
    ν = varparams[N+3]

    return Δ, ks, σ, ν
end

function BdGSolver(q::Float64, supersolid::Supersolid)
    """Supersolid excitations"""
    ρ = supersolid.ρ
    ρ0 = supersolid.ρ0
    a = supersolid.a
    ϵ = supersolid.ϵ
    N = supersolid.N
    Δ = supersolid.Δ
    Δ0 = supersolid.Δ0
    ks = supersolid.ks
    σ = supersolid.σ
    ν = supersolid.ν
    μ = supersolid.μ
    γ = supersolid.γ

    function V(q)
        Q = sqrt(ν)*σ^2*q^2/2
        if Q == 0
            return 2*a/σ^2*(1+ϵ*(3/(1+ν)-1))
        elseif Q > 7e2
            return 2*a/σ^2*(1-ϵ)
        else
            return 2*a/σ^2*(1+ϵ*(3*(1+Q*exp(Q)*expinti(-Q))/(1+ν)-1))
        end
    end

    Et = 1/4*(1/ν+ν)*(1/σ^2+σ^2)

    h = Matrix{Float64}(undef, 2*N+1, 2*N+1)
    h2 = Matrix{Float64}(undef, 2*N+1, 2*N+1)
    for j = 1:size(h)[2]
        for i = 1:size(h)[1]
            l = i-N-1
            l′ = j-N-1

            summation1 = 0
            for s = -2*N:2*N
                if (abs(l-s) >= 0) && (abs(l-s) <= N) &&
                    (abs(l′-s) >= 0) && (abs(l′-s) <= N)
                    summation1 += V(q+s*ks)*Δ0[abs(l-s)+1]*Δ0[abs(l′-s)+1]
                end
            end
            for s = -N:N
                if (abs(s-(l-l′)) >= 0) && (abs(s-(l-l′)) <= N)
                    summation1 += V((l-l′)*ks)*Δ0[abs(s)+1]*Δ0[abs(s-(l-l′))+1]
                end
            end
            summation2 = 0
            for s = -N:N
                for s′ = -N:N
                    if (abs(l-l′+s+s′) >= 0) && (abs(l-l′+s+s′) <= N)
                        summation2 += Δ0[abs(s)+1]*Δ0[abs(s′)+1]*Δ0[abs(l-l′+s+s′)+1]
                    end
                end
            end

            h[i, j] = ((q+l*ks)^2/2-μ+Et)*(l == l′) + ρ0*summation1/4 +
                        5/16*γ*ρ0^(3/2)*summation2

            summation1 = 0
            for s = -2*N:2*N
                if (abs(l-s) >= 0) && (abs(l-s) <= N) &&
                    (abs(l′-s) >= 0) && (abs(l′-s) <= N)
                    summation1 += V(-q+s*ks)*Δ0[abs(l-s)+1]*Δ0[abs(l′-s)+1]
                end
            end
            for s = -N:N
                if (abs(s-(l-l′)) >= 0) && (abs(s-(l-l′)) <= N)
                    summation1 += V((l-l′)*ks)*Δ0[abs(s)+1]*Δ0[abs(s-(l-l′))+1]
                end
            end

            h2[i, j] = ((-q+l*ks)^2/2-μ+Et)*(l == l′) + ρ0*summation1/4 +
                        5/16*γ*ρ0^(3/2)*summation2
        end
    end

    g = Matrix{Float64}(undef, 2*N+1, 2*N+1)
    for j = 1:size(h)[2]
        for i = 1:size(h)[1]
            l = i-N-1
            l′ = j-N-1

            summation1 = 0
            for s = -2*N:2*N
                if (abs(l-s) >= 0) && (abs(l-s) <= N) &&
                    (abs(l′+s) >= 0) && (abs(l′+s) <= N)
                    summation1 += V(q+s*ks)*Δ0[abs(l-s)+1]*Δ0[abs(l′+s)+1]
                end
            end
            summation2 = 0
            for s = -N:N
                for s′ = -N:N
                    if (abs(l+l′+s+s′) >= 0) && (abs(l+l′+s+s′) <= N)
                        summation2 += Δ0[abs(s)+1]*Δ0[abs(s′)+1]*Δ0[abs(l+l′+s+s′)+1]
                    end
                end
            end

            g[i, j] = ρ0*summation1/4 + 3/16*γ*ρ0^(3/2)*summation2
        end
    end

    M = vcat(hcat(h, g), hcat(-transpose(g), -transpose(h2)))
    eigval, eigvec_ = eigen(M)
    identity = Matrix(1.0I, N*2+1, N*2+1)
    zerom = zeros(N*2+1, N*2+1)
    bogoliubovnorm = vcat(hcat(-identity, zerom), hcat(zerom, identity))
    eigvec = Matrix{Float64}(undef, (2*N+1)*2, (2*N+1)*2)
    for i = 1: (N*2+1)*2
        eigvec[:, i] = eigvec_[:, i]/sqrt(abs((transpose(eigvec_)*bogoliubovnorm*eigvec_)[i, i]))
    end
    omega_ = real.(eigval[N*2+2:(N*2+1)*2])
    omega = zeros(N*2+1, 1)
    for i = 1: N*2+1
        l = (rem(i, 2)==0) ? div(i, 2) : -div(i, 2)
        omega[l+N+1] = omega_[i]
    end
    eigvec_ = eigvec[:, N*2+2:(N*2+1)*2]
    for i = 1: N*2+1
        if eigvec_[argmax(abs.(eigvec_[1:N*2+1, i])), i] < 0
            eigvec_[:, i] = -eigvec_[:, i]
        end
    end
    u_ = transpose(eigvec_[1:N*2+1, :])
    v_ = transpose(eigvec_[N*2+2:(N*2+1)*2, :])
    u = zeros(N*2+1, N*2+1)
    v = zeros(N*2+1, N*2+1)
    for i = 1: N*2+1
        for j = 1: N*2+1
            l = (rem(i, 2)==0) ? div(i, 2) : -div(i, 2)
            lp = (rem(j, 2)==0) ? div(j, 2) : -div(j, 2)
            u[l+N+1, lp+N+1] = u_[i, lp+N+1]
            v[l+N+1, lp+N+1] = v_[i, lp+N+1]
        end
    end

    return omega, u, v
end

function BlochBands(qs, impurity::Impurity, supersolid::Supersolid, n::Int64)
    """Impurity Bloch bands"""

    ρ = supersolid.ρ
    ρ0 = supersolid.ρ0
    a = supersolid.a
    ϵ = supersolid.ϵ
    N = supersolid.N
    Δ = supersolid.Δ
    Δ0 = supersolid.Δ0
    ks = supersolid.ks
    σ = supersolid.σ
    ν = supersolid.ν
    μ = supersolid.μ
    γ = supersolid.γ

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

    U = Vector{Float64}(undef, 2*n+1)
    for i = 1:size(U)[1]
        is = i - 1
        sum = 0
        for j = -N:N
            if (abs(is-j)+1 > 0) && (abs(is-j)+1 <= N+1)
                sum += Δ0[abs(j)+1]*Δ0[abs(is-j)+1]
            end
        end
        U[i] = ρ0*VIB(is*ks)/4*sum
    end
    
    bands = Matrix{Float64}(undef, size(qs)[1], 2*n+1)
    for (iq, q) in enumerate(qs)
        blochmatrix = Matrix{Float64}(undef, 2*n+1, 2*n+1)
        for j = 1:size(blochmatrix)[2]
            for i = 1:size(blochmatrix)[1]
                is = i - (n+1)
                js = j - (n+1)
                blochmatrix[i, j] = (q+is*ks)^2/(2*mI)*(i==j)+U[abs(is-js)+1]
            end
        end
        bands_q = eigvals(blochmatrix)
        bands[iq, :] = bands_q
    end
    
    return bands
end

function BlochMass(impurity::Impurity, supersolid::Supersolid)
    """Impurity Bloch mass"""
    fband = q -> BlochBands([q], impurity, supersolid, 20)[1, 1]
    mbloch = 1/forward_fdm(5, 2, max_range=supersolid.ks/2-1e-5)(fband, 0.0)[1]
    return mbloch
end

function polaronenergy(impurity::Impurity, supersolid::Supersolid, blochmass::Float64 = 1.0,
                                    nGL::Int64 = 20, mGL::Int64 = 100, tol::Float64 = 1e-3)
    """GMK Feynman Fröhlich polaronic energy"""

    ρ = supersolid.ρ
    ρ0 = supersolid.ρ0
    a = supersolid.a
    ϵ = supersolid.ϵ
    N = supersolid.N
    Δ = supersolid.Δ
    Δ0 = supersolid.Δ0
    ks = supersolid.ks
    σ = supersolid.σ
    ν = supersolid.ν
    μ = supersolid.μ
    γ = supersolid.γ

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

    aq = @. ks/(2*mGL)*$reshape($LinRange(0, mGL-1, mGL), (1,1,1,mGL))
    bq = @. ks/(2*mGL)*$reshape($LinRange(1, mGL, mGL), (1,1,1,mGL))
    q = @. 1/2*(bq+aq)+1/2*(bq-aq)*$reshape(roots, (1,1,nGL,1))
    jacobian_q = 1

    omega = Array{Float64}(undef, (nGL*mGL, 2*N+1))
    ucoeff = Array{Float64}(undef, (nGL*mGL, 2*N+1, 2*N+1))
    vcoeff = Array{Float64}(undef, (nGL*mGL, 2*N+1, 2*N+1))
    for (i, qi) in enumerate(reshape(q, nGL*mGL))
        omega[i, :], ucoeff[i, :, :], vcoeff[i, :, :] = BdGSolver(qi, supersolid)
    end
    Vcoeff = Array{Float64}(undef, (nGL*mGL, 2*N+1, 2*N+1))
    for l = -N:N
        for p = -N:N
            Vcoeff[:, l+N+1, p+N+1] = @. ucoeff[:, l+N+1, p+N+1] + vcoeff[:, l+N+1, -p+N+1]
        end
    end

    convergence = false
    energies = Float64[]
    energy = 0.0
    @views while !convergence
        integrand_1 = @. (log(1+reshaped_kernel/v^2)-reshaped_kernel/(reshaped_kernel+v^2))
        integral_1 = @. $sum(1/2*(bv-av)*$sum($reshape(weights,(1,1,nGL,1))*
                                            jacobian_v*integrand_1, dims=3), dims=4)[1]
        energy_1 = 1/(2*π)*integral_1

        integrand_3 = @. sin(v*u/2)^2/(reshaped_kernel+v^2)
        integral_3 = @. 4/pi*$reshape($sum(1/2*(bv-av)*$sum($reshape(weights,(1,1,nGL,1))*
                                jacobian_v*integrand_3, dims=3), dims=4),(nGL,mGL))
        integrand_4 = zeros(nGL, mGL, nGL, mGL)
        p=0
        for l = -N:N
            integrand_5 = zeros(1, 1, nGL, mGL)
            for pp = -N:N
                for sp = -N:N
                    if (p-pp+N+1 > 0) && (p-pp+N+1 <= 2*N+1) &&
                        (p-sp+N+1 > 0) && (p-sp+N+1 <= 2*N+1)
                        integrand_5 .+= @. Δ0[abs(pp)+1]*Δ0[abs(sp)+1]*
                                    $reshape(Vcoeff[:,l+N+1,p-pp+N+1]*
                                    Vcoeff[:,l+N+1,p-sp+N+1], (1,1,nGL,mGL))
                    end
                end
            end
            integrand_4 .+= @. integrand_5*$VIB(q+p*ks)*$VIB(q+p*ks)*
                            exp(-$reshape(omega[:, l+N+1], (1,1,nGL,mGL))*u-
                                1/(2*mI*blochmass)*(q+p*ks)^2*integral_3)
        end
        integral_4 = @. $reshape($sum(1/2*(bq-aq)*$sum(jacobian_q*
                    $reshape(weights,(1,1,nGL,1))*integrand_4, dims=3), dims=4),(nGL,mGL))
        energy_3 = @. -ρ0/(4*π)*$sum(1/2*(bu-au)*$sum(jacobian_u*weights*
                                                        integral_4,dims=1),dims=2)[1]

        energy = energy_1 + energy_3

        integrand_3 = @. sin(v*u/2)^2/(reshaped_kernel+v^2)
        integral_3 = @. 4/pi*$reshape($sum(1/2*(bv-av)*$sum($reshape(weights,(1,1,nGL,1))*
                                jacobian_v*integrand_3, dims=3), dims=4),(nGL,mGL))
        integrand_4 = zeros(nGL, mGL, nGL, mGL)
        p=0
        for l = -N:N
            integrand_5 = zeros(1, 1, nGL, mGL)
            for pp = -N:N
                for sp = -N:N
                    if (p-pp+N+1 > 0) && (p-pp+N+1 <= 2*N+1) &&
                        (p-sp+N+1 > 0) && (p-sp+N+1 <= 2*N+1)
                        integrand_5 .+= @. Δ0[abs(pp)+1]*Δ0[abs(sp)+1]*
                                    $reshape(Vcoeff[:,l+N+1,p-pp+N+1]*
                                    Vcoeff[:,l+N+1,p-sp+N+1], (1,1,nGL,mGL))
                    end
                end
            end
            integrand_4 .+= @. integrand_5*$VIB(q+p*ks)*$VIB(q+p*ks)*
                            exp(-$reshape(omega[:, l+N+1], (1,1,nGL,mGL))*u-
                                1/(2*mI*blochmass)*(q+p*ks)^2*integral_3)*(q+p*ks)^2
        end
        integral_4 = @. $reshape($sum(1/2*(bq-aq)*$sum(jacobian_q*
                    $reshape(weights,(1,1,nGL,1))*integrand_4, dims=3), dims=4),(nGL,mGL))
        kernel = @. $reshape(ρ0/(π*mI*blochmass)*$sum(1/2*(bu-au)*$sum(jacobian_u*weights*
                            integral_4*sin(reshaped_v*u/2)^2,dims=1),dims=2), nGL*mGL)

        reshaped_kernel = reshape(kernel, (1, 1, nGL, mGL))

        if length(energies) > 0
            error = abs((energies[end]-energy)/energy)
            convergence = (error < tol)
        end

        push!(energies, energy)
    end

    return energy, kernel
end

function polaronenergy_perturbation(impurity::Impurity, supersolid::Supersolid, blochmass::Float64=1.0)
    """Perturbation theory Fröhlich polaronic energy"""

    ρ = supersolid.ρ
    ρ0 = supersolid.ρ0
    a = supersolid.a
    ϵ = supersolid.ϵ
    N = supersolid.N
    Δ = supersolid.Δ
    Δ0 = supersolid.Δ0
    ks = supersolid.ks
    σ = supersolid.σ
    ν = supersolid.ν
    μ = supersolid.μ
    γ = supersolid.γ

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
        omega, ucoeff, vcoeff = BdGSolver(q, supersolid)
        Vcoeff = Array{Float64}(undef, (2*N+1, 2*N+1))
        for l = -N:N
            for p = -N:N
                Vcoeff[l+N+1, p+N+1] = ucoeff[l+N+1, p+N+1] + vcoeff[l+N+1, -p+N+1]
            end
        end
        res = 0
        p=0
        for l = -N:N
            for pp = -N:N
                for sp = -N:N
                    if (p-pp+N+1 > 0) && (p-pp+N+1 <= 2*N+1) &&
                        (p-sp+N+1 > 0) && (p-sp+N+1 <= 2*N+1)
                        res += VIB(q+p*ks)^2*Δ0[abs(pp)+1]*Δ0[abs(sp)+1]*
                                    Vcoeff[l+N+1,p-pp+N+1]*Vcoeff[l+N+1,p-sp+N+1]/(omega[l+N+1]+(q+p*ks)^2/(2*mI*blochmass))
                    end
                end
            end
        end
        return -ρ0/(4*pi)*res
    end

    return quadgk(integrand, 0, supersolid.ks/2)[1]
end

function polaronradius(impurity::Impurity, supersolid::Supersolid, blochmass::Float64 = 1.0,
                            nGL::Int64 = 20, mGL::Int64 = 100, tol::Float64 = 1e-3)
    """Polaron radius"""

    ρ = supersolid.ρ
    ρ0 = supersolid.ρ0
    a = supersolid.a
    ϵ = supersolid.ϵ
    N = supersolid.N
    Δ = supersolid.Δ
    Δ0 = supersolid.Δ0
    ks = supersolid.ks
    σ = supersolid.σ
    ν = supersolid.ν
    μ = supersolid.μ
    γ = supersolid.γ

    aIB = impurity.aIB
    ϵIB = impurity.ϵIB
    mI = impurity.mI

    roots, weights = gausslegendre(nGL)

    av = @. π/(2*mGL)*$reshape($LinRange(0, mGL-1, mGL), (1,mGL))
    bv = @. π/(2*mGL)*$reshape($LinRange(1, mGL, mGL), (1,mGL))
    thetav = @. 1/2*(bv+av)+1/2*(bv-av)*roots
    v = @. tan(thetav)^2
    jacobian_v = @. 2*tan(thetav)/cos(thetav)^2

    energy, kernel = polaronenergy(impurity, supersolid, blochmass, nGL, mGL, tol)
    kernel = reshape(kernel, (nGL, mGL))

    integrand = @. kernel/(kernel+v^2)
    integral = @. $sum(1/2*(bv-av)*$sum(weights*jacobian_v*integrand, dims=1), dims=2)[1]
    rpolaron = sqrt(pi/(4*mI*blochmass*integral))

    return rpolaron
end

function absorption(omega, impurity::ChargedImpurity, supersolid::Supersolid, mBloch)
    """Weak-coupling optical absorption"""

    ρ = supersolid.ρ
    ρ0 = supersolid.ρ0
    a = supersolid.a
    ϵ = supersolid.ϵ
    N = supersolid.N
    Δ = supersolid.Δ
    Δ0 = supersolid.Δ0
    ks = supersolid.ks
    σ = supersolid.σ
    ν = supersolid.ν
    μ = supersolid.μ
    γ = supersolid.γ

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
    for l = -N:N
        m = 0
        func = k -> omega - (k+m*ks)^2/(2*mI*mBloch)-BdGSolver(k, supersolid)[1][l+N+1]
        roots = find_zeros(func, 0, supersolid.ks/2)
        for root in roots
            if root < supersolid.ks/4
                diff = abs((root+m*ks)/(mI*mBloch)+FiniteDifferences.forward_fdm(5, 1)(k -> BdGSolver(k, supersolid)[1][l+N+1], root))
            else
                diff = abs((root+m*ks)/(mI*mBloch)+FiniteDifferences.backward_fdm(5, 1)(k -> BdGSolver(k, supersolid)[1][l+N+1], root))
            end
            disp, ucoeff, vcoeff = BdGSolver(root, supersolid)
            Vcoeff = ucoeff .+ vcoeff
            prefactor = (root+m*ks)^2*ρ0/4*VIB(root+m*ks)^2/diff
            res_ = 0
            for s = -N:N
                for sp = -N:N
                    if (m-s+N+1 > 0) && (m-s+N+1 <= 2*N+1) &&
                        (m-sp+N+1 > 0) && (m-sp+N+1 <= 2*N+1)
                        res_ += Δ0[abs(s)+1]*Δ0[abs(sp)+1]*Vcoeff[l+N+1, m-s+N+1]*Vcoeff[l+N+1, m-sp+N+1]
                    end
                end
            end
            res += prefactor*res_
        end
    end

    return 1/(omega^3*(mI*mBloch)^2)*res
end

function absorption(omega, impurity::ChargedImpurity, supersolid::Supersolid, mBloch, l::Int64)
    """Contribution of mode l to the weak-coupling optical absorption"""

    ρ = supersolid.ρ
    ρ0 = supersolid.ρ0
    a = supersolid.a
    ϵ = supersolid.ϵ
    N = supersolid.N
    Δ = supersolid.Δ
    Δ0 = supersolid.Δ0
    ks = supersolid.ks
    σ = supersolid.σ
    ν = supersolid.ν
    μ = supersolid.μ
    γ = supersolid.γ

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
    m = 0
    func = k -> omega - (k+m*ks)^2/(2*mI*mBloch)-BdGSolver(k, supersolid)[1][l+N+1]
    roots = find_zeros(func, 0, supersolid.ks/2)
    for root in roots
        if root < supersolid.ks/4
            diff = abs((root+m*ks)/(mI*mBloch)+FiniteDifferences.forward_fdm(5, 1)(k -> BdGSolver(k, supersolid)[1][l+N+1], root))
        else
            diff = abs((root+m*ks)/(mI*mBloch)+FiniteDifferences.backward_fdm(5, 1)(k -> BdGSolver(k, supersolid)[1][l+N+1], root))
        end
        disp, ucoeff, vcoeff = BdGSolver(root, supersolid)
        Vcoeff = ucoeff .+ vcoeff
        prefactor = (root+m*ks)^2*ρ0/4*VIB(root+m*ks)^2/diff
        res_ = 0
        for s = -N:N
            for sp = -N:N
                if (m-s+N+1 > 0) && (m-s+N+1 <= 2*N+1) &&
                    (m-sp+N+1 > 0) && (m-sp+N+1 <= 2*N+1)
                    res_ += Δ0[abs(s)+1]*Δ0[abs(sp)+1]*Vcoeff[l+N+1, m-s+N+1]*Vcoeff[l+N+1, m-sp+N+1]
                end
            end
        end
        res += prefactor*res_
    end

    return 1/(omega^3*(mI*mBloch)^2)*res
end

function absorption(omega, impurity::Impurity, supersolid::Supersolid, mBloch)
    """Weak-coupling "Optical absorption" using the dipole-dipole interaction potential"""
    
    ρ = supersolid.ρ
    ρ0 = supersolid.ρ0
    a = supersolid.a
    ϵ = supersolid.ϵ
    N = supersolid.N
    Δ = supersolid.Δ
    Δ0 = supersolid.Δ0
    ks = supersolid.ks
    σ = supersolid.σ
    ν = supersolid.ν
    μ = supersolid.μ
    γ = supersolid.γ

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
    
    res = 0
    for l = -N:N
        m = 0
        func = k -> omega - (k+m*ks)^2/(2*mI*mBloch)-BdGSolver(k, supersolid)[1][l+N+1]
        roots = find_zeros(func, 0, supersolid.ks/2)
        for root in roots
            if root < supersolid.ks/4
                diff = abs((root+m*ks)/(mI*mBloch)+FiniteDifferences.forward_fdm(5, 1)(k -> BdGSolver(k, supersolid)[1][l+N+1], root))
            else
                diff = abs((root+m*ks)/(mI*mBloch)+FiniteDifferences.backward_fdm(5, 1)(k -> BdGSolver(k, supersolid)[1][l+N+1], root))
            end
            disp, ucoeff, vcoeff = BdGSolver(root, supersolid)
            Vcoeff = ucoeff .+ vcoeff
            prefactor = (root+m*ks)^2*ρ0/4*VIB(root+m*ks)^2/diff
            res_ = 0
            for s = -N:N
                for sp = -N:N
                    if (m-s+N+1 > 0) && (m-s+N+1 <= 2*N+1) &&
                        (m-sp+N+1 > 0) && (m-sp+N+1 <= 2*N+1)
                        res_ += Δ0[abs(s)+1]*Δ0[abs(sp)+1]*Vcoeff[l+N+1, m-s+N+1]*Vcoeff[l+N+1, m-sp+N+1]
                    end
                end
            end
            res += prefactor*res_
        end
    end

    return 1/(omega^3*(mI*mBloch)^2)*res
end

function absorption(omega, impurity::Impurity, supersolid::Supersolid, mBloch, l::Int64)
    """Contribution of mode l to the weak-coupling "Optical absorption" using the dipole-dipole interaction potential"""
    
    ρ = supersolid.ρ
    ρ0 = supersolid.ρ0
    a = supersolid.a
    ϵ = supersolid.ϵ
    N = supersolid.N
    Δ = supersolid.Δ
    Δ0 = supersolid.Δ0
    ks = supersolid.ks
    σ = supersolid.σ
    ν = supersolid.ν
    μ = supersolid.μ
    γ = supersolid.γ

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
    
    res = 0
    m = 0
    func = k -> omega - (k+m*ks)^2/(2*mI*mBloch)-BdGSolver(k, supersolid)[1][l+N+1]
    roots = find_zeros(func, 0, supersolid.ks/2)
    for root in roots
        if root < supersolid.ks/4
            diff = abs((root+m*ks)/(mI*mBloch)+FiniteDifferences.forward_fdm(5, 1)(k -> BdGSolver(k, supersolid)[1][l+N+1], root))
        else
            diff = abs((root+m*ks)/(mI*mBloch)+FiniteDifferences.backward_fdm(5, 1)(k -> BdGSolver(k, supersolid)[1][l+N+1], root))
        end
        disp, ucoeff, vcoeff = BdGSolver(root, supersolid)
        Vcoeff = ucoeff .+ vcoeff
        prefactor = (root+m*ks)^2*ρ0/4*VIB(root+m*ks)^2/diff
        res_ = 0
        for s = -N:N
            for sp = -N:N
                if (m-s+N+1 > 0) && (m-s+N+1 <= 2*N+1) &&
                    (m-sp+N+1 > 0) && (m-sp+N+1 <= 2*N+1)
                    res_ += Δ0[abs(s)+1]*Δ0[abs(sp)+1]*Vcoeff[l+N+1, m-s+N+1]*Vcoeff[l+N+1, m-sp+N+1]
                end
            end
        end
        res += prefactor*res_
    end

    return 1/(omega^3*(mI*mBloch)^2)*res
end

function DOS(energy, supersolid::Supersolid)
    """Supersolid density of states"""

    ρ = supersolid.ρ
    ρ0 = supersolid.ρ0
    a = supersolid.a
    ϵ = supersolid.ϵ
    N = supersolid.N
    Δ = supersolid.Δ
    Δ0 = supersolid.Δ0
    ks = supersolid.ks
    σ = supersolid.σ
    ν = supersolid.ν
    μ = supersolid.μ
    γ = supersolid.γ

    dos = 0
    for l = -N:N
        func = k -> energy-BdGSolver(k, supersolid)[1][l+N+1]
        roots = find_zeros(func, 0, supersolid.ks/2)
        for root in roots
            if root < supersolid.ks/4
                diff = FiniteDifferences.forward_fdm(5, 1)(k -> BdGSolver(k, supersolid)[1][l+N+1], root)
            else
                diff = FiniteDifferences.backward_fdm(5, 1)(k -> BdGSolver(k, supersolid)[1][l+N+1], root)
            end
            dos += 1/(pi*abs(diff))
        end
    end
    return dos
end

function DOS(energy, supersolid::Supersolid, l::Int64)
    """Contribution of mode l to the supersolid density of states"""

    ρ = supersolid.ρ
    ρ0 = supersolid.ρ0
    a = supersolid.a
    ϵ = supersolid.ϵ
    N = supersolid.N
    Δ = supersolid.Δ
    Δ0 = supersolid.Δ0
    ks = supersolid.ks
    σ = supersolid.σ
    ν = supersolid.ν
    μ = supersolid.μ
    γ = supersolid.γ

    dos = 0
    func = k -> energy-BdGSolver(k, supersolid)[1][l+N+1]
    roots = find_zeros(func, 0, supersolid.ks/2)
    for root in roots
        if root < supersolid.ks/4
            diff = FiniteDifferences.forward_fdm(5, 1)(k -> BdGSolver(k, supersolid)[1][l+N+1], root)
        else
            diff = FiniteDifferences.backward_fdm(5, 1)(k -> BdGSolver(k, supersolid)[1][l+N+1], root)
        end
        dos += 1/(pi*abs(diff))
    end
    return dos
end


function impurity_density(x::Vector{Float64}, impurity::Impurity, supersolid::Supersolid)
    """Change in density due to heavy polaron (Fröhlich)"""

    ρ = supersolid.ρ
    ρ0 = supersolid.ρ0
    a = supersolid.a
    ϵ = supersolid.ϵ
    N = supersolid.N
    Δ = supersolid.Δ
    Δ0 = supersolid.Δ0
    ks = supersolid.ks
    σ = supersolid.σ
    ν = supersolid.ν
    μ = supersolid.μ
    γ = supersolid.γ

    aIB = impurity.aIB
    ϵIB = impurity.ϵIB
    mI = impurity.mI

    psi_bg = sqrt(ρ0)*ones(Float64, size(x))
    for i = 1:N
        psi_bg .+= sqrt(ρ0)*Δ[i]*cos.(i*ks*x)
    end

    gIB = 2*pi*aIB
    function VIB(q)
        first_term  = gIB*(1-ϵIB)/(pi*σ^2)
        integrand_func = k -> @. k^3/(k^2+q^2)*exp(-k^2*σ^2/(4*ν))*(besselix(0, k^2*σ^2*(ν^2-1)/(8*ν))-besselix(1, k^2*σ^2*(ν^2-1)/(8*ν)))
        second_term = @. 3*gIB*ϵIB/(4*pi)*quadgk(integrand_func, 0, Inf)[1]
        return @. first_term + second_term
    end

    function integrand(k)
        omega, ucoeff, vcoeffm = BdGSolver(k, supersolid)
        _, ucoeffm, vcoeff = BdGSolver(-k, supersolid)
        Vcoeff = @. ucoeff + vcoeff
        Vcoeff2 = @. ucoeff + vcoeff + ucoeffm + vcoeffm
        res = zeros(Float64, size(x))
        for l = -N:N
            for m = -N:N
                for s = -2*N:2*N
                    for p = -N:N
                        if (s-p+N+1 > 0) && (s-p+N+1 <= 2*N+1)
                            res .+= 1/2*cos.((k+l*ks)*x)*VIB(k+s*ks)*Δ0[abs(p)+1]*Vcoeff2[m+N+1, l+N+1]*Vcoeff[m+N+1, s-p+N+1]/omega[m+N+1]
                        end
                    end
                end
            end
        end
        return res
    end

    return -sqrt(ρ0)/pi*psi_bg.*quadgk(integrand, 0.0, supersolid.ks/2, rtol=1e-6)[1]
end

function polaronenergy_heavy(impurity::Impurity, supersolid::Supersolid)
    """Fröhlich heavy polaron(ic) energy"""

    ρ = supersolid.ρ
    ρ0 = supersolid.ρ0
    a = supersolid.a
    ϵ = supersolid.ϵ
    N = supersolid.N
    Δ = supersolid.Δ
    Δ0 = supersolid.Δ0
    ks =  supersolid.ks
    σ = supersolid.σ
    ν = supersolid.ν
    μ = supersolid.μ
    γ = supersolid.γ

    aIB = impurity.aIB
    ϵIB = impurity.ϵIB
    mI = impurity.mI

    gIB = 2*pi*aIB

    function VIB(q)
        first_term  = gIB*(1-ϵIB)/(pi*σ^2)
        integrand_func = k -> @. k^3/(k^2+q^2)*exp(-k^2*σ^2/(4*ν))*(besselix(0, k^2*σ^2*(ν^2-1)/(8*ν))-besselix(1, k^2*σ^2*(ν^2-1)/(8*ν)))
        second_term = @. 3*gIB*ϵIB/(4*pi)*quadgk(integrand_func, 0, Inf)[1]
        return @. first_term + second_term
    end

    function integrand(q)
        omega, ucoeff, vcoeffm = BdGSolver(q, supersolid)
        omega, ucoeffm, vcoeff = BdGSolver(-q, supersolid)
        Vcoeff = Array{Float64}(undef, (2*N+1, 2*N+1))
        for l = -N:N
            for p = -N:N
                Vcoeff[l+N+1, p+N+1] = ucoeff[l+N+1, p+N+1] + vcoeff[l+N+1, p+N+1]
            end
        end
        res = 0
        for p = -2*N:2*N
            for s = -2*N:2*N
                for l = -N:N
                    for pp = -N:N
                        for sp = -N:N
                            if (p-pp+N+1 > 0) && (p-pp+N+1 <= 2*N+1) &&
                                (s-sp+N+1 > 0) && (s-sp+N+1 <= 2*N+1)
                                res += VIB(q+p*ks)*VIB(q+s*ks)*Δ0[abs(pp)+1]*Δ0[abs(sp)+1]*
                                            Vcoeff[l+N+1,p-pp+N+1]*Vcoeff[l+N+1,s-sp+N+1]/omega[l+N+1]
                            end
                        end
                    end
                end
            end
        end
        return -ρ0/(4*pi)*res
    end

    return quadgk(integrand, 0.0, supersolid.ks/2)[1]
end