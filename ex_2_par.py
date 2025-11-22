

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import matplotlib.pyplot as plt

# --- parâmetros da malha ---
Lx = np.pi
Ly = np.pi/2
Nx = 60          # pontos no x (inclui bordas)
Ny = 40          # pontos no y (inclui bordas)
hx = Lx / (Nx - 1)
hy = Ly / (Ny - 1)

# índices dos pontos interiores: i=1..Nx-2, j=1..Ny-2
Nx_i = Nx - 2    # número de incógnitas na direção x
Ny_i = Ny - 2    # número de incógnitas na direção y
N_unknowns = Nx_i * Ny_i

# --- malha de pontos (inclui bordas) ---
x = np.linspace(0, Lx, Nx)
y = np.linspace(0, Ly, Ny)
X, Y = np.meshgrid(x, y, indexing='ij')  # X[i,j], Y[i,j]

# --- função fonte f(x,y) = -cos(x+y) - cos(x-y) ---
def f_rhs(x, y):
    return -np.cos(x + y) - np.cos(x - y)

# --- condições de contorno (Dirichlet) ---
# u(0,y) = cos(y)
u_left = np.cos(y)          # vetor size Ny
# u(pi,y) = -cos(y)
u_right = -np.cos(y)
# u(x,0) = cos(x)
u_bottom = np.cos(x)
# u(x,pi/2) = 0
u_top = np.zeros_like(x)

# --- montar matriz esparsa A e RHS b para incógnitas internas ---
# convenção de indexação: unknown index k = i_interior + j_interior * Nx_i
# onde i_interior = 0..Nx_i-1 corresponde a x indices 1..Nx-2

data = []
rows = []
cols = []
b = np.zeros(N_unknowns)

inv_hx2 = 1.0 / hx**2
inv_hy2 = 1.0 / hy**2
diag_coeff = 2.0 * (inv_hx2 + inv_hy2)

def idx(i_in, j_in):
    return i_in + j_in * Nx_i

for j_in in range(Ny_i):
    j = j_in + 1  # índice na malha completa
    for i_in in range(Nx_i):
        i = i_in + 1
        k = idx(i_in, j_in)

        # montar diagonal
        rows.append(k); cols.append(k); data.append(diag_coeff)

        # RHS f no ponto (i,j)
        b[k] = - f_rhs(x[i], y[j])

        # vizinho i-1 (x-)
        if i_in > 0:
            rows.append(k); cols.append(idx(i_in-1, j_in)); data.append(-inv_hx2)
        else:
            # vizinho é border x=0 -> conhecido u_left[j]
            b[k] += inv_hx2 * u_left[j]

        # vizinho i+1 (x+)
        if i_in < Nx_i - 1:
            rows.append(k); cols.append(idx(i_in+1, j_in)); data.append(-inv_hx2)
        else:
            # vizinho é border x=pi -> conhecido u_right[j]
            b[k] += inv_hx2 * u_right[j]

        # vizinho j-1 (y-)
        if j_in > 0:
            rows.append(k); cols.append(idx(i_in, j_in-1)); data.append(-inv_hy2)
        else:
            # vizinho é border y=0 -> conhecido u_bottom[i]
            b[k] += inv_hy2 * u_bottom[i]

        # vizinho j+1 (y+)
        if j_in < Ny_i - 1:
            rows.append(k); cols.append(idx(i_in, j_in+1)); data.append(-inv_hy2)
        else:
            # vizinho é border y=Ly -> conhecido u_top[i]
            b[k] += inv_hy2 * u_top[i]

# construir matriz esparsa
A = sp.csr_matrix((data, (rows, cols)), shape=(N_unknowns, N_unknowns))

# --- resolver o sistema linear A u_interior = b ---
print("Tamanho do sistema:", N_unknowns)
# spsolve é confiável para tamanho moderado; para muito grande usar um solver iterativo
u_interior = spla.spsolve(A, b)

# --- reconstruir solução completa (inclui bordas) ---
U = np.zeros((Nx, Ny))
# bordas
U[0, :] = u_left
U[-1, :] = u_right
U[:, 0] = u_bottom
U[:, -1] = u_top

# preencher incógnitas internas
for j_in in range(Ny_i):
    for i_in in range(Nx_i):
        k = idx(i_in, j_in)
        i = i_in + 1
        j = j_in + 1
        U[i, j] = u_interior[k]

# --- Plot 3D da solução e contornos ---
from mpl_toolkits.mplot3d import Axes3D  # necessário para projeção 3D

fig = plt.figure(figsize=(10,6))
ax = fig.add_subplot(121, projection='3d')
ax.plot_surface(X, Y, U, cmap='viridis', edgecolor='none')
ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_zlabel('u(x,y)')
ax.set_title('Solução numérica u(x,y)')

ax2 = fig.add_subplot(122)
cs = ax2.contourf(X, Y, U, 30, cmap='viridis')

fig.colorbar(cs, ax=ax2)
ax2.set_xlabel('x'); ax2.set_ylabel('y'); ax2.set_title('Contornos de u(x,y)')

plt.tight_layout()
plt.savefig('solucao_poisson_2d.png', dpi=200)
plt.show()
