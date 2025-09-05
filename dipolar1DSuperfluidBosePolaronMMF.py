import math
import numpy as np
import scipy
import torch
device = "cuda"
type_real = torch.float64
type_complex = torch.complex128

# Input parameters: aBB, epsdd, n, mI, Lx, Nx, dt, tol

# Transverse parameters
def variational_energy(params):
    sigma = params[0]
    nu = params[1]

    g1D = 2*aBB/sigma**2
    q5 = lambda u: np.real((1-epsdd+3*epsdd*u**2)**(5/2))
    gamma = 256/(15*math.pi*sigma**3)*aBB**(5/2)*scipy.integrate.quad(q5, 0, 1)[0]
    return 1/4*(1/nu+nu)*(1/sigma**2+sigma**2) + n*(g1D + g1D*epsdd*(3/(1+nu)-1))/2 + 2/5*gamma*n**(3/2)
bounds = ((0, None), (0, None))
optim = scipy.optimize.minimize(variational_energy, np.ones(2), bounds=bounds, method='L-BFGS-B', tol=0)
sigma = optim.x[0]
nu = optim.x[1]

# Simulation parameters
dx = Lx/Nx
dkx = 2*math.pi/Lx

x = torch.linspace(-Nx/2*dx, (Nx/2-1)*dx, Nx, device=device, dtype=type_real)
kx = torch.linspace(-Nx/2*dkx, (Nx/2-1)*dkx, Nx, device=device, dtype=type_real)

N = n*Lx
mr = 1/(1/mI+1)
g = 4*math.pi*aBB
gIB = 2*math.pi*aIB/mr
g1D = 2*aBB/sigma**2
gIB1D = gIB*mI/math.pi*math.sqrt(nu/((nu+mI*sigma**2)*(1+mI*nu*sigma**2)))
q5 = lambda u: np.real((1-epsdd+3*epsdd*u**2)**(5/2))
gamma = 256/(15*math.pi*sigma**3)*aBB**(5/2)*scipy.integrate.quad(q5, 0, 1)[0]

# Dipole-dipole interaction
Q = math.sqrt(nu)*(kx*sigma)**2/2
exponential_integral = torch.from_numpy(scipy.special.expi(-Q.detach().cpu().numpy())).to(device)
dipolar_potential = g1D*epsdd*(3*(1+Q*torch.exp(Q)*exponential_integral)/(1+nu)-1)
dipolar_potential[Q == 0] = g1D*epsdd*(3/(1+nu)-1)
dipolar_potential[Q > 700] = -g1D*epsdd

# Initial wavefunction
psi = math.sqrt(n)*torch.ones(Nx, device=device, dtype=type_complex)
dipolar_term = torch.real(torch.fft.ifftn(torch.fft.fftn(torch.abs(psi)**2)*torch.fft.fftshift(dipolar_potential)))
mu0 = float(torch.real(torch.trapezoid(1/2*torch.conj(psi)*torch.fft.ifftn(torch.fft.fftshift(kx)**2*torch.fft.fftn(psi))
                                     + g1D*torch.abs(psi)**4 + dipolar_term*torch.abs(psi)**2 + gamma*torch.abs(psi)**5, x)))/N
background_energy = float(torch.real(torch.trapezoid(1/2*torch.abs(torch.fft.ifftn(1j*torch.fft.fftshift(kx)*torch.fft.fftn(psi))**2)
                                     + g1D/2*torch.abs(psi)**4 + dipolar_term/2*torch.abs(psi)**2 
                                     + 2/5*gamma*torch.abs(psi)**5 - mu0*torch.abs(psi)**2, x)))

# Solving the modified GPE
half_kinetic_operator = torch.exp(-dt*(kx**2/(4*mr)))
def delta_operator(fft_psi):
    return fft_psi + (math.exp(-dt*gIB1D/dx)-1)/Nx*torch.sum(fft_psi)
psi_old = psi
wavefunction_error = 1.0
iteration = 0
while wavefunction_error > tol:
    dipolar_term = torch.real(torch.fft.ifftn(torch.fft.fftn(torch.abs(psi)**2)*torch.fft.fftshift(dipolar_potential)))
    psi = torch.exp(-dt*(g1D*torch.abs(psi)**2 + dipolar_term + gamma*torch.abs(psi)**3 - mu0)/2)*psi
    fft_psi = torch.fft.fftshift(torch.fft.fftn(torch.fft.fftshift(psi)))
    fft_psi = half_kinetic_operator*delta_operator(half_kinetic_operator*fft_psi)
    psi = torch.fft.fftshift(torch.fft.ifftn(torch.fft.fftshift(fft_psi)))
    dipolar_term = torch.real(torch.fft.ifftn(torch.fft.fftn(torch.abs(psi)**2)*torch.fft.fftshift(dipolar_potential)))
    psi = torch.exp(-dt*(g1D*torch.abs(psi)**2 + dipolar_term + gamma*torch.abs(psi)**3 - mu0)/2)*psi
    
    psi = psi*math.sqrt(n)/psi[-1]

    wavefunction_error = float(torch.max(torch.abs((psi-psi_old)/psi)))
    psi_old = psi
    iteration += 1

# Calculate energies
mean_field_energy = gIB1D*n
dipolar_term = torch.real(torch.fft.ifftn(torch.fft.fftn(torch.abs(psi)**2)*torch.fft.fftshift(dipolar_potential)))
energy = float(torch.real(torch.trapezoid(1/(2*mr)*torch.abs(torch.fft.ifftn(1j*torch.fft.fftshift(kx)*torch.fft.fftn(psi))**2)
                                     + g1D/2*torch.abs(psi)**4 + dipolar_term/2*torch.abs(psi)**2 
                                     + 2/5*gamma*torch.abs(psi)**5 - mu0*torch.abs(psi)**2, x)) + gIB1D*torch.abs(psi[int(Nx/2)])**2)
polaron_energy = energy - background_energy
polaronic_energy = polaron_energy - mean_field_energy