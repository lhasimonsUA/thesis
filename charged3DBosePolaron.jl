using Optim, Optimization, OptimizationOptimJL
using QuadGK
using FastGaussQuadrature
using Roots

function potIB(q, b, c)
    """VIB(q) excluding the prefactor C4*π^2/b"""
    return @. (4*b*c^2*(exp(-c*q)-exp(-b*q))-q*(b^4-c^4)*exp(-b*q))/((b^2-c^2)^2*q)
end

function LLP(alpha, b, c, mI)
    """Lee-Low-Pines Fröhlich polaronic energy"""

    mu = 1/(1/mI+1)
    return -alpha*pi/(64*mu^2)*quadgk(q -> potIB(q, b, c)^2*q/sqrt(2+q^2)*q^2/(q^2/(2*mI)+q*sqrt(q^2+2)/2), 0, Inf)[1]
end

function Feynman(alpha, b, c, mI)
    """Original Feynman Fröhlich polaronic energy"""

    mu = 1/(1/mI+1)
    function energy_function(params, p)
        omega, M = params
        return 3/2*omega*(1-1/sqrt(1+M/mI))-3/4*omega*M/(mI+M)-alpha*pi/(64*mu^2)*quadgk(q -> q^3/sqrt(2+q^2)*potIB(q, b, c)^2
                * quadgk(u -> exp(-q/2*sqrt(2+q^2)*u-q^2/(2*(mI+M))*(u+M/(mI*omega)*(1-exp(-omega*u)))), 0, Inf)[1], 0, Inf)[1]
    end
    f = OptimizationFunction(energy_function, Optimization.AutoForwardDiff())
    prob = Optimization.OptimizationProblem(f, ones(2), lb = zeros(2), ub = Inf.*ones(2))
    sol = solve(prob, Optim.IPNewton())
    energy = sol.original.minimum
    optimize_params = sol.original.minimizer
    return energy, optimize_params[1], optimize_params[2]
end

function GMK(alpha, b, c, mI, n, m, tol)
    """GMK Feynman Fröhlich polaronic energy"""

    mu = 1/(1/mI+1)
    roots, weights = gausslegendre(n)
    kernel = zeros(Float64, n*m)
    av = @. pi/(2*m)*$reshape($LinRange(0, m-1, m), (1,m))
    bv = @. pi/(2*m)*$reshape($LinRange(1, m, m), (1,m))
    thetav = @. 1/2*(bv+av)+1/2*(bv-av)*roots
    v = @. tan(thetav)^2
    av_ = reshape(av, (1, 1, 1, m))
    bv_ = reshape(bv, (1, 1, 1, m))
    thetav_ = reshape(thetav, (1, 1, n, m))
    v_ = reshape(v, (1, 1, n, m))
    v_array = reshape(v, (1,1,n*m))
    au = @. pi/(2*m)*$reshape($LinRange(0, m-1, m), (1,m))
    bu = @. pi/(2*m)*$reshape($LinRange(1, m, m), (1,m))
    thetau = @. 1/2*(bu+au)+1/2*(bu-au)*roots
    u = @. tan(thetau)^2
    aq = @. pi/(2*m)*$reshape($LinRange(0, m-1, m), (1,1,1,m))
    bq = @. pi/(2*m)*$reshape($LinRange(1, m, m), (1,1,1,m))
    thetaq = @. 1/2*(bq+aq)+1/2*(bq-aq)*$reshape(roots, (1,1,n,1))
    q = @. tan(thetaq)^2

    convergence = false
    energies = Float64[]
    energy = 0.0
    while !convergence
        x = reshape(kernel, (n, m))
        integrand = @. 2*tan(thetav)/cos(thetav)^2*(log(1+x/v^2)-x/(x+v^2))
        energy_1 = @. 3/(2*pi)*$sum(1/2*(bv-av)*$sum(weights*integrand, dims=1), dims=2)[1]
        integrand = @. 2*tan(thetav_)/cos(thetav_)^2*(1-cos(v_*u))/($reshape(x,(1,1,n,m))+v_^2)
        int_v = @. $reshape($sum(1/2*(bv_-av_)*$sum($reshape(weights,(1,1,n,1))*integrand, dims=3), dims=4),(n,m))
        integrand = @. 2*tan(thetaq)/cos(thetaq)^2*q^2*$potIB(q, b, c)^2*q/sqrt(2+q^2)*exp(-q/2*sqrt(q^2+2)*u-q^2/(pi*mI)*int_v)
        int_q = @. $reshape($sum(1/2*(bq-aq)*$sum($reshape(weights,(1,1,n,1))*integrand, dims=3), dims=4),(n,m))
        energy_2 = @. -alpha*pi/(64*mu^2)*$sum(1/2*(bu-au)*$sum(weights*2*tan(thetau)/cos(thetau)^2*int_q,dims=1),dims=2)[1]

        integrand = @. 2*tan(thetav_)/cos(thetav_)^2*(1-cos(v_*u))/($reshape(x,(1,1,n,m))+v_^2)
        int_v = @. $reshape($sum(1/2*(bv_-av_)*$sum($reshape(weights,(1,1,n,1))*integrand, dims=3), dims=4),(n,m))
        integrand = @. 2*tan(thetaq)/cos(thetaq)^2*q^4*$potIB(q, b, c)^2*q/sqrt(2+q^2)*exp(-q/2*sqrt(q^2+2)*u-q^2/(pi*mI)*int_v)
        int_q = @. $reshape($sum(1/2*(bq-aq)*$sum($reshape(weights,(1,1,n,1))*integrand, dims=3), dims=4),(n,m))
        kernel = @. alpha*pi/(48*mI*mu^2)*$reshape($sum(1/2*(bu-au)*$sum(weights*2*tan(thetau)/cos(thetau)^2*int_q*sin(v_array*u/2)^2,dims=1),dims=2),(n*m))

        energy = energy_1 + energy_2
        if length(energies) > 0
            error = abs((energies[end]-energy)/energy)
            convergence = (error < tol)
        end
        push!(energies, energy)
    end

    return energy, kernel
end

function GMKBeyondFrohlich(a, b, density, mI, n, m, tol)
    """GMK Feynman Beyond-Fröhlich polaron energy"""

    roots, weights = gausslegendre(n)
    kernel = zeros(Float64, n*m)
    av = @. pi/(2*m)*$reshape($LinRange(0, m-1, m), (1,m))
    bv = @. pi/(2*m)*$reshape($LinRange(1, m, m), (1,m))
    thetav = @. 1/2*(bv+av)+1/2*(bv-av)*roots
    v = @. tan(thetav)^2
    av_ = reshape(av, (1, 1, 1, m))
    bv_ = reshape(bv, (1, 1, 1, m))
    thetav_ = reshape(thetav, (1, 1, n, m))
    v_ = reshape(v, (1, 1, n, m))
    v_array = reshape(v, (1,1,n*m))
    au = @. pi/(2*m)*$reshape($LinRange(0, m-1, m), (1,m))
    bu = @. pi/(2*m)*$reshape($LinRange(1, m, m), (1,m))
    thetau = @. 1/2*(bu+au)+1/2*(bu-au)*roots
    u = @. tan(thetau)^2
    aq = @. pi/(2*m)*$reshape($LinRange(0, m-1, m), (1,1,1,m))
    bq = @. pi/(2*m)*$reshape($LinRange(1, m, m), (1,1,1,m))
    thetaq = @. 1/2*(bq+aq)+1/2*(bq-aq)*$reshape(roots, (1,1,n,1))
    q = @. tan(thetaq)^2

    convergence = false
    energies = Float64[]
    energy = 0.0
    while !convergence
        x = reshape(kernel, (n, m))
        integrand = @. 2*tan(thetav)/cos(thetav)^2*(log(1+x/v^2)-x/(x+v^2))
        energy_1 = @. 3/(2*pi)*$sum(1/2*(bv-av)*$sum(weights*integrand, dims=1), dims=2)[1]
        integrand = @. 2*tan(thetav_)/cos(thetav_)^2*(1-cos(v_*u))/($reshape(x,(1,1,n,m))+v_^2)
        int_v = @. $reshape($sum(1/2*(bv_-av_)*$sum($reshape(weights,(1,1,n,1))*integrand, dims=3), dims=4),(n,m))
        integrand = @. 2*tan(thetaq)/cos(thetaq)^2*q^2*exp(-2*q*b)*q/sqrt(2+q^2)*exp(-q/2*sqrt(q^2+2)*u-q^2/(pi*mI)*int_v)
        int_q = @. $reshape($sum(1/2*(bq-aq)*$sum($reshape(weights,(1,1,n,1))*integrand, dims=3), dims=4),(n,m))
        integral_energy = @. a/(2*b)*$sum(1/2*(bu-au)*$sum(weights*2*tan(thetau)/cos(thetau)^2*int_q,dims=1),dims=2)[1]
        energy_2 = @. -pi^2*a*density/b*1/(1-integral_energy)

        integrand = @. 2*tan(thetav_)/cos(thetav_)^2*(1-cos(v_*u))/($reshape(x,(1,1,n,m))+v_^2)
        int_v = @. $reshape($sum(1/2*(bv_-av_)*$sum($reshape(weights,(1,1,n,1))*integrand, dims=3), dims=4),(n,m))
        integrand = @. 2*tan(thetaq)/cos(thetaq)^2*q^4*exp(-2*q*b)*q/sqrt(2+q^2)*exp(-q/2*sqrt(q^2+2)*u-q^2/(pi*mI)*int_v)
        int_q = @. $reshape($sum(1/2*(bq-aq)*$sum($reshape(weights,(1,1,n,1))*integrand, dims=3), dims=4),(n,m))
        kernel = @. 2/3*pi^2*a^2*density/(b^2*mI)*$reshape($sum(1/2*(bu-au)*$sum(weights*2*tan(thetau)/cos(thetau)^2*int_q*sin(v_array*u/2)^2,dims=1),dims=2),(n*m))/(1-integral_energy)^2

        energy = energy_1 + energy_2
        if length(energies) > 0
            error = abs((energies[end]-energy)/energy)
            convergence = (error < tol)
        end
        push!(energies, energy)
    end

    return energy, kernel
end

function phononNumber(a, b, density, mI, n, m, tol)
    """Number of phonons"""

    energy, kernel = GMKBeyondFrohlich(a, b, density, mI, n, m, tol)
    roots, weights = gausslegendre(n)
    au = @. pi/(2*m)*$reshape($LinRange(0, m-1, m), (1,m))
    bu = @. pi/(2*m)*$reshape($LinRange(1, m, m), (1,m))
    thetau = @. 1/2*(bu+au)+1/2*(bu-au)*roots
    u = @. tan(thetau)^2
    av = @. pi/(2*m)*$reshape($LinRange(0, m-1, m), (1,1,1,m))
    bv = @. pi/(2*m)*$reshape($LinRange(1, m, m), (1,1,1,m))
    thetav = @. 1/2*(bv+av)+1/2*(bv-av)*$reshape(roots, (1,1,n,1))
    v = @. tan(thetav)^2
    aq = @. pi/(2*m)*$reshape($LinRange(0, m-1, m), (1,1,1,m))
    bq = @. pi/(2*m)*$reshape($LinRange(1, m, m), (1,1,1,m))
    thetaq = @. 1/2*(bq+aq)+1/2*(bq-aq)*$reshape(roots, (1,1,n,1))
    q = @. tan(thetaq)^2

    integrand = @. 2*tan(thetav)/cos(thetav)^2*(1-cos(v*u))/($reshape(kernel,(1,1,n,m))+v^2)
    int_v = @. $reshape($sum(1/2*(bv-av)*$sum($reshape(weights,(1,1,n,1))*integrand, dims=3), dims=4),(n,m))
    integrand = @. 2*tan(thetaq)/cos(thetaq)^2*q^2*exp(-2*q*b)*q/sqrt(2+q^2)*exp(-q/2*sqrt(q^2+2)*u-q^2/(pi*mI)*int_v)
    int_q = @. $reshape($sum(1/2*(bq-aq)*$sum($reshape(weights,(1,1,n,1))*integrand, dims=3), dims=4),(n,m))
    integral_1 = @. a/(2*b)*$sum(1/2*(bu-au)*$sum(weights*2*tan(thetau)/cos(thetau)^2*int_q,dims=1),dims=2)[1]

    integrand = @. 2*tan(thetav)/cos(thetav)^2*(1-cos(v*u))/($reshape(kernel,(1,1,n,m))+v^2)
    int_v = @. $reshape($sum(1/2*(bv-av)*$sum($reshape(weights,(1,1,n,1))*integrand, dims=3), dims=4),(n,m))
    integrand = @. 2*tan(thetaq)/cos(thetaq)^2*q^2*exp(-2*q*b)*q/sqrt(2+q^2)*exp(-q/2*sqrt(q^2+2)*u-q^2/(pi*mI)*int_v)
    int_q = @. $reshape($sum(1/2*(bq-aq)*$sum($reshape(weights,(1,1,n,1))*integrand, dims=3), dims=4),(n,m))
    integral_2 = @. pi^2*a^2*density/(2*b^2)*$sum(1/2*(bu-au)*$sum(weights*2*tan(thetau)/cos(thetau)^2*int_q*u,dims=1),dims=2)[1]

    nphonon = @. integral_2/(1-integral_1)^2
    return nphonon
end

function polaronRadius(a, b, density, mI, n, m, tol)
    """Polaron radius"""

    energy, kernel = GMKBeyondFrohlich(a, b, density, mI, n, m, tol)
    roots, weights = gausslegendre(n)
    av = @. pi/(2*m)*$reshape($LinRange(0, m-1, m), (1,m))
    bv = @. pi/(2*m)*$reshape($LinRange(1, m, m), (1,m))
    thetav = @. 1/2*(bv+av)+1/2*(bv-av)*roots
    v = @. tan(thetav)^2
    x = reshape(kernel, (n, m))
    integrand = @. 2*tan(thetav)/cos(thetav)^2*x/(x+v^2)
    integral = @. $sum(1/2*(bv-av)*$sum(weights*integrand, dims=1), dims=2)[1]

    return sqrt(3*pi/(4*mI)*1/integral)
end

function BoseEinstein(omega, beta)
    """Bose-Einstein distribution"""
    return @. Float64(1/(exp(BigFloat(omega*beta))-1))
end
function approxMemoryFuncReal(omega, alpha, b, c, mI, beta)
    """Real part of the approximate memory function"""
    return 2*omega/pi*quadgk(omegap -> (approxMemoryFuncImag(omegap, alpha, b, c, mI, beta)-approxMemoryFuncImag(omega, alpha, b, c, mI, beta))/(omegap^2-omega^2), 1e-10, Inf)[1]
end

function approxMemoryFuncImag(omega, alpha, b, c, mI, beta)
    """Imaginary part of the approximate memory function"""

    mu = 1/(1/mI+1)
    roots_ = find_zeros(k -> omega-k^2/(2*mI)-k/2*sqrt(2+k^2), 0, 100000)
    roots_2_ = find_zeros(k -> omega-k^2/(2*mI)+k/2*sqrt(2+k^2), 0, 100000)
    roots_ = roots_[imag(roots_) .== 0]
    roots_ = real.(roots_)
    roots_ = roots_[roots_ .> 0]
    roots_2_ = roots_2_[imag(roots_2_) .== 0]
    roots_2_ = real.(roots_2_)
    roots_2_ = roots_2_[roots_2_ .> 0]
    temp = 0
    for roots in roots_
        temp += (1+BoseEinstein(1/2*roots*sqrt(2+roots^2), beta)+BoseEinstein(omega-1/2*roots*sqrt(2+roots^2), beta))/abs(-roots/mI-(1+roots^2)/sqrt(2+roots^2))*alpha*pi^3/(32*mu^2)*potIB(roots, b, c)^2*roots/sqrt(2+roots^2)*roots^4
    end
    for roots_2 in roots_2_
        temp -= (1+BoseEinstein(-1/2*roots_2*sqrt(2+roots_2^2), beta)+BoseEinstein(omega+1/2*roots_2*sqrt(2+roots_2^2), beta))/abs(-roots_2/mI+(1+roots_2^2)/sqrt(2+roots_2^2))*alpha*pi^3/(32*mu^2)*potIB(roots_2, b, c)^2*roots_2/sqrt(2+roots_2^2)*roots_2^4
    end
    return -1/(6*pi*omega*mI)*temp
end

function opticalAbsorption(omega, alpha, b, c, mI, beta)
    """Weak-coupling optical absorption"""

    approxmemoryfunc = approxMemoryFuncReal(omega, alpha, b, c, mI, beta)+im*approxMemoryFuncImag(omega, alpha, b, c, mI, beta)
    approxmemoryfunc0 = approxMemoryFuncReal(1e-10, alpha, b, c, mI, beta)+im*approxMemoryFuncImag(1e-10, alpha, b, c, mI, beta)
    memoryfunc = approxmemoryfunc/(1+(approxmemoryfunc-approxmemoryfunc0)/omega)
    optabs = real(im/(omega-memoryfunc))*1/mI
    return optabs
end