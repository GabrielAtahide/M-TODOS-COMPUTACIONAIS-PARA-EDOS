
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import matplotlib.pyplot as plt

# --- parâmetros da malha ---
Lx = np.pi
Ly = 1.0
Nx = 61         # pontos em x (inclui bordas)
Ny = 51         # pontos em y (inclui bordas)
hx = Lx / (Nx - 1)
hy = Ly / (Ny - 1)

x = np.linspace(0, Lx, Nx)
y = np.linspace(0, Ly, Ny)
X, Y = np.meshgrid(x, y, indexing='ij')  # X.shape = (Nx,Ny)

# --- fonte f(x,y)
def f_rhs(x, y):
    return np.exp(-y) * (2.0 * (np.sin(x)**2) - (np.cos(x)**2))

# --- funções de contorno Neumann (derivadas prescritas) ---
def gx_left(y):   # u_x(0,y) = -e^{-y}
    return -np.exp(-y)
def gx_right(y):  # u_x(pi,y) = e^{-y}
    return np.exp(-y)
def gy_bottom(x): # u_y(x,0) = -cos^2(x)
    return - (np.cos(x)**2)
def gy_top(x):    # u_y(x,1) = e^{-1} cos^2(x)
    return np.exp(-1.0) * (np.cos(x)**2)

# --- número total de incógnitas (incluindo fronteira) ---
# vamos montar sistema para todos os N = Nx*Ny pontos, usando ghost-point
Ntot = Nx * Ny

# mapeamento 2D -> 1D
def id(i, j):
    return i + j * Nx  # i=0..Nx-1, j=0..Ny-1

inv_hx2 = 1.0 / hx**2
inv_hy2 = 1.0 / hy**2

data = []
rows = []
cols = []
b = np.zeros(Ntot)

# construir A e b ponto a ponto
for j in range(Ny):
    for i in range(Nx):
        k = id(i, j)
        # valor da fonte no ponto (i,j)
        fval = f_rhs(x[i], y[j])

        # acumuladores para este ponto
        center = 0.0

        # ----- x-direção -----
        if 0 < i < Nx-1:
            # ponto interior em x: contribuem u_{i-1}, u_i, u_{i+1}
            center += 2.0 * inv_hx2
            # sub-diagonal (i-1)
            rows.append(k); cols.append(id(i-1,j)); data.append(-inv_hx2)
            # super-diagonal (i+1)
            rows.append(k); cols.append(id(i+1,j)); data.append(-inv_hx2)
        else:
            # fronteira em x: usar condição de Neumann via ghost point
            if i == 0:
                # left boundary: u_{-1} = u_{1} - 2 hx * g_left
                # substituição implica: u_xx ≈ (2 u_{1} - 2 u_0)/hx^2 - 2 g_left / hx
                center += -2.0 * inv_hx2
                rows.append(k); cols.append(id(i+1,j)); data.append(2.0 * inv_hx2)
                # termo de neumann para RHS: + 2 * g_left / hx
                b[k] += 2.0 * gx_left(y[j]) / hx
            else:  # i == Nx-1 (right)
                # right boundary: u_{Nx} = u_{Nx-2} + 2 hx * g_right
                # u_xx ≈ (2 u_{i-1} - 2 u_i)/hx^2 + 2 g_right / hx
                center += -2.0 * inv_hx2
                rows.append(k); cols.append(id(i-1,j)); data.append(2.0 * inv_hx2)
                # termo neumann para RHS: - 2 * g_right / hx  (veja derivação)
                b[k] += -2.0 * gx_right(y[j]) / hx

        # ----- y-direção -----
        if 0 < j < Ny-1:
            center += 2.0 * inv_hy2
            rows.append(k); cols.append(id(i,j-1)); data.append(-inv_hy2)
            rows.append(k); cols.append(id(i,j+1)); data.append(-inv_hy2)
        else:
            if j == 0:
                # bottom: u_{j-1} = u_{j+1} - 2 hy * g_bottom
                # u_yy ≈ (2 u_{j+1} - 2 u_j)/hy^2 - 2 g_bottom / hy
                center += -2.0 * inv_hy2
                rows.append(k); cols.append(id(i,j+1)); data.append(2.0 * inv_hy2)
                b[k] += 2.0 * gy_bottom(x[i]) / hy
            else:  # j == Ny-1 top
                # top: u_{j+1} = u_{j-1} + 2 hy * g_top
                # u_yy ≈ (2 u_{j-1} - 2 u_j)/hy^2 + 2 g_top / hy
                center += -2.0 * inv_hy2
                rows.append(k); cols.append(id(i,j-1)); data.append(2.0 * inv_hy2)
                b[k] += -2.0 * gy_top(x[i]) / hy

        # Montar termo central e RHS
        # A * u = rhs. Aqui colocamos center coef e RHS = fval (note sinais)
        # Para o esquema usado, a equação discreta ficou:
        # center * u_ij + sum(neighbors coef * u_neighbor) = fval + contrib_neumann
        # Então b[k] foi iniciado com neumann contrib; agora somamos fval:
        b[k] += fval
        # adicionar coeficiente central na matriz
        rows.append(k); cols.append(k); data.append(center)

# construir matriz esparsa
A = sp.csr_matrix((data, (rows, cols)), shape=(Ntot, Ntot))

print("Matriz montada. Tamanho:", A.shape)
# resolver (sistema pode ser indefinido até constante, mas aqui Neumann compatível com f; solução única up to const — however BC are pure Neumann: but problem as given has unique solution because specific Neumann data consistent with exact solution)
u_vec = spla.spsolve(A, b)

# reconstruir U em 2D
U = u_vec.reshape((Nx, Ny), order='F')  # define U como matriz 2D que guarda a solução em cada ponto (i,j)
# solução exata
U_exact = np.exp(-Y) * (np.cos(X)**2)

# erro
err = U - U_exact
max_err = np.max(np.abs(err))
l2_err = np.sqrt(np.sum(err**2) * hx * hy)
print(f"Erro máximo (abs): {max_err:.3e}, L2 (discreto): {l2_err:.3e}")

# plots
fig = plt.figure(figsize=(12,5))
ax1 = fig.add_subplot(121, projection='3d')
ax1.plot_surface(X, Y, U, cmap='viridis', edgecolor='none')
ax1.set_title("Solução numérica U(x,y)")

ax2 = fig.add_subplot(122)
cs = ax2.contourf(X, Y, U, 30, cmap='viridis')
fig.colorbar(cs, ax=ax2)
ax2.set_title("Contornos U(x,y)")

plt.tight_layout()
plt.savefig('solucao_neumann.png', dpi=200)
plt.show()
