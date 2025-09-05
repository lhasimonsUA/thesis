import math
import numpy as np
import scipy
import torch
device = "cuda"
type_real = torch.float64
type_complex = torch.complex128

# Input parameters: aBB, epsdd, n, Lx, Nx, dt(_background), tol(_background)

# Transverse parameters
Nvar = 3
def variational_energy(params):
    sigma = params[0]
    nu = params[1]
    ks = params[2]
    delta = params[3: Nvar+3]
    delta0 = np.insert(delta, 0, 2)

    g1D = 2*aBB/sigma**2
    def V(q):
        Q = math.sqrt(nu)*(q*sigma)**2/2
        if Q == 0:
            return g1D + g1D*epsdd*(3/(1+nu)-1)
        elif Q > 700:
            return g1D - g1D*epsdd
        else:
            return g1D + g1D*epsdd*(3*(1+Q*np.exp(Q)*scipy.special.expi(-Q))/(1+nu) - 1)
        
    Ekin = ks**2/4*sum(np.linspace(1, Nvar, Nvar)**2*delta**2)/(1+1/2*sum(delta**2))
    Et = 1/4*(1/nu+nu)*(1/sigma**2+sigma**2)
    summation = 0
    for i in range(-Nvar, Nvar+1):
        for j in range(-Nvar, Nvar+1):
            for k in range(-Nvar, Nvar+1):
                if (abs(i+j+k) >= 0) and (abs(i+j+k) <= Nvar):
                    summation += delta0[abs(i)]*delta0[abs(j)]*delta0[abs(k)]*delta0[abs(i+j+k)]*V((i+j)*ks)
    Ed = n/2**5*summation/(1+1/2*sum(delta**2))**2
    summation = 0
    for i in range(-Nvar, Nvar+1):
        for j in range(-Nvar, Nvar+1):
            for k in range(-Nvar, Nvar+1):
                for l in range(-Nvar, Nvar+1):
                    if (abs(i+j+k+l) >= 0) and (abs(i+j+k+l) <= Nvar):
                        summation += delta0[abs(i)]*delta0[abs(j)]*delta0[abs(k)]*delta0[abs(l)]*delta0[abs(i+j+k+l)]
    q5 = lambda u: np.real((1-epsdd+3*epsdd*u**2)**(5/2))
    gamma = 256/(15*math.pi*sigma**3)*aBB**(5/2)*scipy.integrate.quad(q5, 0, 1)[0]
    ELHY = 2/5*gamma*n**(3/2)/2**5*summation/(1+1/2*sum(delta**2))**(5/2)

    return Ekin + Et + Ed + ELHY
bounds = tuple((0, None) for i in range(Nvar+3))
optim = scipy.optimize.minimize(variational_energy, np.ones(Nvar+3), bounds=bounds, method='L-BFGS-B', tol=0)
sigma = optim.x[0]
nu = optim.x[1]
ks = optim.x[2]
delta = optim.x[3: Nvar+3]

# Simulation parameters
dx = Lx/Nx
dkx = 2*math.pi/Lx

x = torch.linspace(-Nx/2*dx, (Nx/2-1)*dx, Nx, device=device, dtype=type_real)
kx = torch.linspace(-Nx/2*dkx, (Nx/2-1)*dkx, Nx, device=device, dtype=type_real)

N = n*Lx
g = 4*math.pi*aBB
gIB = 2*math.pi*aIB
g1D = 2*aBB/sigma**2
gIB1D = gIB/(math.pi*sigma**2)
q5 = lambda u: np.real((1-epsdd+3*epsdd*u**2)**(5/2))
gamma = 256/(15*math.pi*sigma**3)*aBB**(5/2)*scipy.integrate.quad(q5, 0, 1)[0]
n0 = n/(1+1/2*sum(delta**2))

# Dipole-dipole interaction
Q = math.sqrt(nu)*(kx*sigma)**2/2
exponential_integral = torch.from_numpy(scipy.special.expi(-Q.detach().cpu().numpy())).to(device)
dipolar_potential = g1D*epsdd*(3*(1+Q*torch.exp(Q)*exponential_integral)/(1+nu)-1)
dipolar_potential[Q == 0] = g1D*epsdd*(3/(1+nu)-1)
dipolar_potential[Q > 700] = -g1D*epsdd

# Initial wavefunction
psi = math.sqrt(n0)*torch.ones(Nx, device=device, dtype=type_complex)
for i in range(Nvar):
    psi += math.sqrt(n0)*delta[i]*torch.cos((i+1)*ks*x)
psi_analytical = psi
dipolar_term = torch.real(torch.fft.ifftn(torch.fft.fftn(torch.abs(psi)**2)*torch.fft.ifftshift(dipolar_potential)))
mu0 = float(torch.real(torch.trapezoid(1/2*torch.conj(psi)*torch.fft.ifftn(torch.fft.ifftshift(kx)**2*torch.fft.fftn(psi))
                                     + g1D*torch.abs(psi)**4 + dipolar_term*torch.abs(psi)**2 + gamma*torch.abs(psi)**5, x)))/N

# Solving the background GPE
kinetic_operator = torch.exp(-dt_background*(kx**2/2))
psi_old = psi
wavefunction_error = 1.0
iteration = 0
while wavefunction_error > tol_background:
    dipolar_term = torch.real(torch.fft.ifftn(torch.fft.fftn(torch.abs(psi)**2)*torch.fft.ifftshift(dipolar_potential)))
    psi = torch.exp(-dt_background*(g1D*torch.abs(psi)**2 + dipolar_term + gamma*torch.abs(psi)**3)/2)*psi
    fft_psi = torch.fft.fftshift(torch.fft.fftn(torch.fft.ifftshift(psi)))
    fft_psi = kinetic_operator*fft_psi
    psi = torch.fft.fftshift(torch.fft.ifftn(torch.fft.ifftshift(fft_psi)))
    dipolar_term = torch.real(torch.fft.ifftn(torch.fft.fftn(torch.abs(psi)**2)*torch.fft.ifftshift(dipolar_potential)))
    psi = torch.exp(-dt_background*(g1D*torch.abs(psi)**2 + dipolar_term + gamma*torch.abs(psi)**3)/2)*psi

    psi = psi*math.sqrt(N)/math.sqrt(torch.trapezoid(torch.abs(psi)**2, x))
    
    wavefunction_error = float(torch.max(torch.abs((psi-psi_old)/psi)))
    psi_old = psi
    iteration += 1
psi_background = psi
dipolar_term = torch.real(torch.fft.ifftn(torch.fft.fftn(torch.abs(psi)**2)*torch.fft.ifftshift(dipolar_potential)))
mu0 = float(torch.real(torch.trapezoid(1/2*torch.conj(psi)*torch.fft.ifftn(torch.fft.ifftshift(kx)**2*torch.fft.fftn(psi))
                                     + g1D*torch.abs(psi)**4 + dipolar_term*torch.abs(psi)**2 + gamma*torch.abs(psi)**5, x)))/N
background_energy = float(torch.real(torch.trapezoid(1/2*torch.abs(torch.fft.ifftn(1j*torch.fft.ifftshift(kx)*torch.fft.fftn(psi))**2)
                                     + g1D/2*torch.abs(psi)**4 + dipolar_term/2*torch.abs(psi)**2 
                                     + 2/5*gamma*torch.abs(psi)**5 - mu0*torch.abs(psi)**2, x)))

# Solving the modified GPE
half_kinetic_operator = torch.exp(-dt*(kx**2/4))
def delta_operator(fft_psi):
    return fft_psi + (math.exp(-dt*gIB1D/dx)-1)/Nx*torch.sum(fft_psi)
psi_old = psi
wavefunction_error = 1.0
iteration = 0
while wavefunction_error > tol:
    dipolar_term = torch.real(torch.fft.ifftn(torch.fft.fftn(torch.abs(psi)**2)*torch.fft.ifftshift(dipolar_potential)))
    psi = torch.exp(-dt*(g1D*torch.abs(psi)**2 + dipolar_term + gamma*torch.abs(psi)**3 - mu0)/2)*psi
    fft_psi = torch.fft.fftshift(torch.fft.fftn(torch.fft.ifftshift(psi)))
    fft_psi = half_kinetic_operator*delta_operator(half_kinetic_operator*fft_psi)
    psi = torch.fft.fftshift(torch.fft.ifftn(torch.fft.ifftshift(fft_psi)))
    dipolar_term = torch.real(torch.fft.ifftn(torch.fft.fftn(torch.abs(psi)**2)*torch.fft.ifftshift(dipolar_potential)))
    psi = torch.exp(-dt*(g1D*torch.abs(psi)**2 + dipolar_term + gamma*torch.abs(psi)**3 - mu0)/2)*psi

    psi = psi*math.sqrt(N)/math.sqrt(torch.trapezoid(torch.abs(psi)**2, x))
    
    wavefunction_error = float(torch.max(torch.abs((psi-psi_old)/psi)))
    psi_old = psi
    iteration += 1

# Calculate energies
mean_field_energy = gIB1D*float(torch.abs(psi_background[int(Nx/2)])**2)
dipolar_term = torch.real(torch.fft.ifftn(torch.fft.fftn(torch.abs(psi)**2)*torch.fft.ifftshift(dipolar_potential)))
energy = float(torch.real(torch.trapezoid(1/2*torch.abs(torch.fft.ifftn(1j*torch.fft.ifftshift(kx)*torch.fft.fftn(psi))**2)
                                     + g1D/2*torch.abs(psi)**4 + dipolar_term/2*torch.abs(psi)**2 
                                     + 2/5*gamma*torch.abs(psi)**5 - mu0*torch.abs(psi)**2, x)) + gIB1D*torch.abs(psi[int(Nx/2)])**2)
polaron_energy = energy - background_energy
polaronic_energy = polaron_energy - mean_field_energy