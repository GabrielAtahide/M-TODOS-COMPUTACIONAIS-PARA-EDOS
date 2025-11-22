

import numpy as np
import matplotlib.pyplot as plt

# Parâmetros físicos e numéricos
L = 0.5                # comprimento da barra (m)
N = 100                # número de divisões espaciais
dx = L / (N - 1)       # passo espacial
alpha = 1.1e-5         # difusividade térmica (m²/s)
T_inicial = 20.0       # temperatura inicial (°C)
T_borda = 0.0          # temperatura nas extremidades (°C)
T_final = 3600         # tempo total de simulação (s)


# MÉTODO EXPLÍCITO (FTCS)

dt_ftcs = 0.9 * dx**2 / (2 * alpha)   # isolando dt do numero de Fourier r<= 1/2 isso garante que dt_ftcs seja 90% do valor máximo permitido
r = alpha * dt_ftcs / dx**2           # número de Fourier
print(f"h = {dx:.4e} m, dt (FTCS) = {dt_ftcs:.4e} s, r = {r:.4f}")

x = np.linspace(0, L, N) #divide o comprimento da barra em N pontos igualmente espaçados comprimento L iniciando em 0
u = np.ones(N) * T_inicial # u é um array que representa a temperatura inicial em cada ponto da barra np.ones(N) cria um array de tamanho N preenchido com 1 [1,1,1..] 
#e multiplicar por T_inicial define a temperatura inicial em todos os pontos da barra como T_inicial

u[0] = T_borda # define a temperatura na extremidade esquerda da barra
u[-1] = T_borda # define a temperatura na extremidade direita da barra

tempos = np.arange(0, T_final + dt_ftcs, dt_ftcs) # cria um array de tempos de 0 até T_final com incrementos de dt_ftcs
u_meio = []

for t in tempos:
    u_meio.append(u[N//2]) # N//2 pega o indice do ponto médio da barra e armazena a temperatura nesse ponto ao longo do tempo faz isso todos os intervalos de tempo
    #u[N//2] acessa o valor da temperatura no ponto médio da barra para o tempo atual t append adiciona esse valor ao array u_meio 
    u_new = u.copy() # cria uma cópia do vetor u para armazenar os novos valores de temperatura após a atualização 
    for i in range(1, N - 1): # loop que percorre todos os pontos internos da barra (excluindo as bordas) calcula a nova temperatura em cada ponto com base na fórmula FTCS
        u_new[i] = u[i] + r * (u[i+1] - 2*u[i] + u[i-1])
    u = u_new # atualiza o vetor u com os novos valores calculados

plt.figure(figsize=(8, 4))
plt.plot(x, u, label=f"t = {T_final}s")
plt.title("Distribuição de Temperatura - Método FTCS")
plt.xlabel("Posição (m)")
plt.ylabel("Temperatura (°C)")
plt.grid(True)
plt.legend()
plt.show()

plt.figure(figsize=(8, 4))
plt.plot(tempos, u_meio)
plt.title("Evolução da Temperatura no Meio da Barra")
plt.xlabel("Tempo (s)")
plt.ylabel("Temperatura (°C)")
plt.grid(True)
plt.show()

''''
# -------------------------------
# MÉTODO IMPLÍCITO (Crank–Nicolson)
# -------------------------------
def crank_nicolson(alpha, dx, dt, L, T_inicial, T_borda, T_final):
    N = int(L / dx) + 1
    r = alpha * dt / dx**2
    u = np.ones(N) * T_inicial
    u[0] = T_borda
    u[-1] = T_borda

    A = np.zeros((N, N))
    for i in range(1, N-1):
        A[i, i-1] = -r/2
        A[i, i] = 1 + r
        A[i, i+1] = -r/2
    A[0, 0] = A[-1, -1] = 1

    tempos = np.arange(0, T_final + dt, dt)
    for t in tempos:
        b = u.copy()
        for i in range(1, N-1):
            b[i] = (r/2)*u[i-1] + (1 - r)*u[i] + (r/2)*u[i+1]
        b[0] = b[-1] = T_borda
        u = np.linalg.solve(A, b)

    return np.linspace(0, L, N), u

dt_cn = 5.0  # pode ser maior que o dt do FTCS (estável)
x_cn, u_cn = crank_nicolson(alpha, dx, dt_cn, L, T_inicial, T_borda, T_final)

plt.figure(figsize=(8, 4))
plt.plot(x_cn, u_cn, label=f"t = {T_final}s")
plt.title("Distribuição de Temperatura - Crank–Nicolson")
plt.xlabel("Posição (m)")
plt.ylabel("Temperatura (°C)")
plt.grid(True)
plt.legend()
plt.show()'''
