from mpi4py import MPI
import random
import time

N = 1000

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

if rank == 0:
    A = [[random.random() for _ in range(N)] for _ in range(N)]
    B = [[random.random() for _ in range(N)] for _ in range(N)]
else:
    A = None
    B = None

A = comm.bcast(A, root=0)
B = comm.bcast(B, root=0)

linhas_base = N // size
resto = N % size

if rank < resto:
    quantidade_linhas = linhas_base + 1
    inicio_linha = rank * quantidade_linhas
else:
    quantidade_linhas = linhas_base
    inicio_linha = resto * (linhas_base + 1) + (rank - resto) * linhas_base

fim_linha = inicio_linha + quantidade_linhas

comm.Barrier()

if rank == 0:
    inicio = time.time()

C_local = []

for i in range(inicio_linha, fim_linha):
    linha = []
    for j in range(N):
        valor = 0
        for k in range(N):
            valor += A[i][k] * B[k][j]
        linha.append(valor)
    C_local.append(linha)
resultados = comm.gather(C_local, root=0)

if rank == 0:
    C = []
    for parte in resultados:
        C.extend(parte)

    fim = time.time()

    print("Tempo distribuído:", (fim - inicio) * 1000, "ms")