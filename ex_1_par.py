

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import matplotlib.pyplot as plt

# --- parâmetros da malha ---
Lx = 2.0       # comprimento em x (de -1 a 1)
Ly = 2.0       # comprimento em y (de -1 a 1)
Nx = 81        # pontos em x (inclui bordas) 
Ny = 81        # pontos em y (inclui bordas)
hx = Lx / (Nx - 1)
hy = Ly / (Ny - 1)

# coordenadas (malha incluindo fronteiras)
x = np.linspace(-1.0, 1.0, Nx) #cria uma lista de pontos de -1 a 1 com Nx pontos
y = np.linspace(-1.0, 1.0, Ny) #cria uma lista de pontos de -1 a 1 com Ny pontos
X, Y = np.meshgrid(x, y, indexing='ij')  # cria uma malha 2D de pontos X[i,j], Y[i,j]

# --- fonte f(x,y) = 2 (constante) ---
def f_rhs(x, y):
    return 2.0 + 0*x  # define a função fonte (2 em todos os pontos)

# --- condições de contorno (Dirichlet nula) ---
u_left = np.zeros(Ny)    # cria vetor de zeros para a borda esquerda x = -1 
u_right = np.zeros(Ny)   # cria vetor de zeros para a borda direita x =  1 
u_bottom = np.zeros(Nx)  # cria vetor de zeros para a borda inferior y = -1
u_top = np.zeros(Nx)     # cria vetor de zeros para a borda superior y =  1

# --- índices internos ---
Nx_i = Nx - 2   # define Nx_i como o número de incógnitas na direção x (excluindo bordas)
Ny_i = Ny - 2   # define Ny_i como o número de incógnitas na direção y (excluindo bordas)
N_unknowns = Nx_i * Ny_i #define N_unknowns como o número total de incógnitas internas

# --- funções auxiliares de indexação ---
def idx(i_in, j_in):
   #define uma função para mapear índices 2D internos para índice 1D
   # i_in corresponde ao índice interno na direção x (0 a Nx_i-1)
   # j_in corresponde ao índice interno na direção y (0 a Ny_i-1)
    return i_in + j_in * Nx_i

# --- montar matriz esparsa A e vetor b ---
data = [] # lista para armazenar os valores não nulos da matriz A
rows = [] # lista para armazenar os índices das linhas correspondentes aos valores em data
cols = [] # lista para armazenar os índices das colunas correspondentes aos valores em data
b = np.zeros(N_unknowns) # vetor do lado direito do sistema linear

inv_hx2 = 1.0 / hx**2
inv_hy2 = 1.0 / hy**2
diag = 2.0 * (inv_hx2 + inv_hy2)

for j_in in range(Ny_i):
    j = j_in + 1
    for i_in in range(Nx_i):
        i = i_in + 1
        k = idx(i_in, j_in)

        # diag
        rows.append(k); cols.append(k); data.append(diag)

        # RHS: -f (note: discretização usada leva a A u = -f)
        b[k] = - f_rhs(x[i], y[j])

        # vizinho x- (i-1)
        if i_in > 0:
            rows.append(k); cols.append(idx(i_in-1, j_in)); data.append(-inv_hx2)
        else:
            # borda x=-1 (u_left[j] = 0)
            b[k] += inv_hx2 * u_left[j]

        # vizinho x+ (i+1)
        if i_in < Nx_i - 1:
            rows.append(k); cols.append(idx(i_in+1, j_in)); data.append(-inv_hx2)
        else:
            # borda x=1 (u_right[j] = 0)
            b[k] += inv_hx2 * u_right[j]

        # vizinho y- (j-1)
        if j_in > 0:
            rows.append(k); cols.append(idx(i_in, j_in-1)); data.append(-inv_hy2)
        else:
            # borda y=-1 (u_bottom[i] = 0)
            b[k] += inv_hy2 * u_bottom[i]

        # vizinho y+ (j+1)
        if j_in < Ny_i - 1:
            rows.append(k); cols.append(idx(i_in, j_in+1)); data.append(-inv_hy2)
        else:
            # borda y=1 (u_top[i] = 0)
            b[k] += inv_hy2 * u_top[i]

# construir matriz esparsa CSR
A = sp.csr_matrix((data, (rows, cols)), shape=(N_unknowns, N_unknowns))

print("Tamanho do sistema:", N_unknowns)

# --- resolver (direct solver) ---
u_interior = spla.spsolve(A, b) # resolve o sistema linear A u_interior = b

# --- reconstruir solução completa (com bordas) ---
U = np.zeros((Nx, Ny))
# bordas (são zeros já, mas setamos para clareza)
U[0, :] = u_left
U[-1, :] = u_right
U[:, 0] = u_bottom
U[:, -1] = u_top

# preenche incógnitas internas
for j_in in range(Ny_i):
    for i_in in range(Nx_i):
        k = idx(i_in, j_in)
        i = i_in + 1
        j = j_in + 1
        U[i, j] = u_interior[k]

# --- plots ---
fig = plt.figure(figsize=(11,5))

ax = fig.add_subplot(121, projection='3d')
ax.plot_surface(X, Y, U, cmap='viridis', edgecolor='none')
ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_zlabel('u(x,y)')
ax.set_title('Solução numérica u(x,y)')

ax2 = fig.add_subplot(122)
cs = ax2.contourf(X, Y, U, 30, cmap='viridis')
fig.colorbar(cs, ax=ax2)
ax2.set_xlabel('x'); ax2.set_ylabel('y'); ax2.set_title('Contornos de u(x,y)')

plt.tight_layout()
plt.savefig('solucao_poisson_const2.png', dpi=200)
plt.show()

# salvar resultado
np.savez('resultado_poisson_const2.npz', x=x, y=y, U=U)
print("Solução salva em 'solucao_poisson_const2.png' e 'resultado_poisson_const2.npz'")
