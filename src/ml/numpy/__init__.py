# ======================================================================
# LISTA DE EXERCICIOS: DOMINANDO NUMPY
# ======================================================================
#
# OBJETIVO
#   Treinar o uso idiomatico de NumPy, do basico (criacao e indexacao de
#   arrays) ate operacoes tipicas de Machine Learning (padronizacao,
#   softmax, K-means, minimos quadrados).
#
# COMO USAR
#   1. Implemente o corpo de cada funcao no lugar de `pass`.
#   2. Abaixo de cada funcao ha asserts comentados, um por exemplo.
#      Descomente-os e execute o arquivo: python exercicios_numpy.py
#      Se nenhum erro aparecer, os exemplos passaram.
#   3. Use operacoes vetorizadas. Evite loops explicitos sobre elementos,
#      a menos que o enunciado permita.
#   4. Descomente apenas os asserts dos exercicios ja resolvidos, pois as
#      funcoes com `pass` retornam None e falham nos testes.
#
# CONVENCOES
#   - Entradas dadas como listas devem ser convertidas com np.asarray.
#   - Saidas sao arrays NumPy, salvo indicacao contraria.
#   - Inteiros sao comparados com np.array_equal e valores em ponto
#     flutuante com np.allclose.
#   - Nos asserts, matrizes sao escritas uma linha por linha de texto.
#
# NIVEIS
#   1. Criacao de arrays                          (exercicios 1 a 5)
#   2. Indexacao, fatiamento e mascaras           (exercicios 6 a 10)
#   3. Vetorizacao e broadcasting                 (exercicios 11 a 15)
#   4. Forma, empilhamento e divisao              (exercicios 16 a 19)
#   5. Agregacoes e estatistica                   (exercicios 20 a 26)
#   6. Algebra linear                             (exercicios 27 a 30)
#   7. Desafios orientados a Machine Learning     (exercicios 31 a 34)
#
# FONTES
#   [1] Harris, C. R. et al. Array programming with NumPy. Nature, 585,
#       357-362, 2020. https://doi.org/10.1038/s41586-020-2649-2
#   [2] van der Walt, S.; Colbert, S. C.; Varoquaux, G. The NumPy array: a
#       structure for efficient numerical computation. Computing in Science
#       & Engineering, 13(2), 22-30, 2011.
#       https://doi.org/10.1109/MCSE.2011.37
#   [3] Deisenroth, M. P.; Faisal, A. A.; Ong, C. S. Mathematics for Machine
#       Learning. Cambridge University Press, 2020. https://mml-book.com
#   [4] Golub, G. H.; Van Loan, C. F. Matrix Computations. 4a ed. Johns
#       Hopkins University Press, 2013. (minimos quadrados, exercicio 30)
#   [5] Documentacao oficial do NumPy. https://numpy.org/doc/stable/
#   [6] Rougier, N. P. 100 NumPy exercises.
#       https://github.com/rougier/numpy-100
#
# MAPA DE REFERENCIAS POR NIVEL
#   Niveis 1 a 4: [1], [2], [5]
#   Nivel 5:      [1], [5]
#   Nivel 6:      [3], [4], [5]
#   Nivel 7:      [3], [5]
# ======================================================================

import numpy as np


# ======================================================================
# NIVEL 1: CRIACAO DE ARRAYS
# ======================================================================

# 1. Primeiros pares
# Retorne um array com os n primeiros numeros pares, comecando em 0.
def first_evens(n):
    return np.arange(0, 2 * n, 2)


assert np.array_equal(first_evens(5), [0, 2, 4, 6, 8])
assert np.array_equal(first_evens(1), [0])


# 2. Tabuleiro
# Retorne uma matriz n x n de 0s e 1s alternados, com 0 no canto superior
# esquerdo.
def checkerboard(n):
    i = np.arange(n)
    return (i[:, None] + i[None, :]) % 2

assert np.array_equal(
    checkerboard(3),
    [[0, 1, 0],
     [1, 0, 1],
     [0, 1, 0]],
)
assert np.array_equal(
    checkerboard(2),
    [[0, 1],
     [1, 0]],
)


# 3. Pontos igualmente espacados
# Retorne n pontos igualmente espacados entre a e b, incluindo os extremos.
def evenly_spaced(a, b, n):
    return np.linspace(a, b, n)


assert np.allclose(evenly_spaced(0, 1, 5), [0.0, 0.25, 0.5, 0.75, 1.0])
assert np.allclose(evenly_spaced(2, 4, 3), [2.0, 3.0, 4.0])


# 4. Inverter vetor
# Retorne o vetor com os elementos em ordem inversa, sem loops.
def reverse_vector(v):
    return np.asarray(v)[::-1]


assert np.array_equal(reverse_vector([1, 2, 3]), [3, 2, 1])
assert np.array_equal(reverse_vector([7, 0, 4, 4]), [4, 4, 0, 7])


# 5. Matriz diagonal
# Retorne uma matriz quadrada cuja diagonal principal e o vetor v e cujos
# demais elementos sao zero.
def diagonal_matrix(v):
    return np.diag(v)


assert np.array_equal(
    diagonal_matrix([1, 2, 3]),
    [[1, 0, 0],
     [0, 2, 0],
     [0, 0, 3]],
)
assert np.array_equal(
    diagonal_matrix([5, 6]),
    [[5, 0],
     [0, 6]],
)


# ======================================================================
# NIVEL 2: INDEXACAO, FATIAMENTO E MASCARAS
# ======================================================================

# 6. Zerar a borda
# Retorne uma copia da matriz m com todos os elementos da borda iguais a 0.
def zero_border(m):
    # Não utilizar mais a classe <matrix>
    a = np.array(m)
    a[0,:] = 0
    a[-1,:] = 0
    a[:,0] = 0
    a[:,-1] = 0
    return a


assert np.array_equal(
    zero_border([[1, 2, 3],
                 [4, 5, 6],
                 [7, 8, 9]]),
    [[0, 0, 0],
     [0, 5, 0],
     [0, 0, 0]],
)
assert np.array_equal(
    zero_border(np.ones((4, 4), dtype=int)),
    [[0, 0, 0, 0],
     [0, 1, 1, 0],
     [0, 1, 1, 0],
     [0, 0, 0, 0]],
)


# 7. Submatriz alternada
# Retorne os elementos das linhas de indice par e colunas de indice impar.
def alternate_submatrix(m):
    # Numpy index syntax v[start:stop:step]
    return np.asarray(m[::2, 1::2])


assert np.array_equal(
    alternate_submatrix(np.arange(16).reshape(4, 4)),
    [[1, 3],
     [9, 11]],
)
assert np.array_equal(
    alternate_submatrix(np.arange(9).reshape(3, 3)),
    [[1],
     [7]],
)


# 8. Zerar negativos
# Retorne uma copia de v com os valores negativos substituidos por 0.
def clip_negatives(v):
    return np.clip(v, 0, None)


assert np.array_equal(clip_negatives([3, -1, 4, -5]), [3, 0, 4, 0])
assert np.allclose(clip_negatives([-2.5, 1.5]), [0.0, 1.5])


# 9. Indices acima do limiar
# Retorne os indices dos elementos de v estritamente maiores que t.
def indices_above(v, t):
    v = np.asarray(v)
    return np.where(v > t)[0]


assert np.array_equal(indices_above([5, 1, 8, 3, 9], 4), [0, 2, 4])
assert np.array_equal(indices_above([1, 2, 3], 10), [])


# 10. Trocar linhas
# Retorne uma copia de m com as linhas i e j trocadas de lugar.
def swap_rows(m, i, j):
    m = np.asarray(m)
    m[[i, j]] = m[[j, i]]
    return m


assert np.array_equal(
    swap_rows([[1, 2],
               [3, 4],
               [5, 6]], 0, 2),
    [[5, 6],
     [3, 4],
     [1, 2]],
)
assert np.array_equal(
    swap_rows([[1, 2],
               [3, 4]], 0, 1),
    [[3, 4],
     [1, 2]],
)


# ======================================================================
# NIVEL 3: VETORIZACAO E BROADCASTING
# ======================================================================

# 11. Padronizar colunas (z-score)
# Subtraia a media e divida pelo desvio padrao populacional (ddof=0) de cada
# coluna. Assuma que nenhuma coluna tem desvio padrao zero.
def standardize_columns(m):
    m = np.asarray(m)
    avg = m.mean(axis=0)
    std = m.std(axis=0)
    return (m - avg) / std


s = np.sqrt(1.5)
assert np.allclose(
    standardize_columns([[1, 2],
                         [3, 4],
                         [5, 6]]),
    [[-s, -s],
     [0, 0],
     [s, s]],
)
assert np.allclose(
    standardize_columns([[0, 0],
                         [2, 4]]),
    [[-1, -1],
     [1, 1]],
)


# 12. Tabuada
# Retorne a matriz n x n em que o elemento (i, j) vale (i + 1) * (j + 1),
# sem loops.
def multiplication_table(n):
    xs = np.arange(1, n+1)
    return xs[None, :] * xs[:, None]

assert np.array_equal(
    multiplication_table(3),
    [[1, 2, 3],
     [2, 4, 6],
     [3, 6, 9]],
)
assert np.array_equal(
    multiplication_table(2),
    [[1, 2],
     [2, 4]],
)


# 13. Distancias entre pares de pontos
# Dada uma matriz (n, d) de pontos, retorne a matriz (n, n) de distancias
# euclidianas entre todos os pares, sem loops explicitos.
def pairwise_distances(points):
    pass


# assert np.allclose(
#     pairwise_distances([[0, 0],
#                         [3, 4]]),
#     [[0, 5],
#      [5, 0]],
# )
# assert np.allclose(
#     pairwise_distances([[0],
#                         [1],
#                         [3]]),
#     [[0, 1, 3],
#      [1, 0, 2],
#      [3, 2, 0]],
# )


# 14. Escalonamento min-max
# Leve os valores de v para o intervalo [0, 1]. Assuma max(v) > min(v).
def min_max_scale(v):
    pass


# assert np.allclose(min_max_scale([2, 4, 6]), [0.0, 0.5, 1.0])
# assert np.allclose(min_max_scale([10, 0, 5]), [1.0, 0.0, 0.5])


# 15. Centralizar linhas
# Subtraia de cada linha de m a sua propria media.
def center_rows(m):
    pass


# assert np.allclose(
#     center_rows([[1, 2, 3],
#                  [4, 5, 6]]),
#     [[-1, 0, 1],
#      [-1, 0, 1]],
# )
# assert np.allclose(
#     center_rows([[2, 4],
#                  [10, 20]]),
#     [[-1, 1],
#      [-5, 5]],
# )


# ======================================================================
# NIVEL 4: FORMA, EMPILHAMENTO E DIVISAO
# ======================================================================

# 16. Unir como colunas
# Dados dois vetores de mesmo tamanho, retorne a matriz que os tem como
# colunas.
def stack_as_columns(a, b):
    pass


# assert np.array_equal(
#     stack_as_columns([1, 2, 3], [4, 5, 6]),
#     [[1, 4],
#      [2, 5],
#      [3, 6]],
# )
# assert np.array_equal(
#     stack_as_columns([1, 2], [3, 4]),
#     [[1, 3],
#      [2, 4]],
# )


# 17. Remodelar em linhas
# Remodele o vetor v em uma matriz com o numero de linhas informado; o
# numero de colunas deve ser inferido (use -1).
def reshape_rows(v, rows):
    pass


# assert np.array_equal(
#     reshape_rows(np.arange(6), 2),
#     [[0, 1, 2],
#      [3, 4, 5]],
# )
# assert np.array_equal(
#     reshape_rows(np.arange(6), 3),
#     [[0, 1],
#      [2, 3],
#      [4, 5]],
# )


# 18. Rotacionar 90 graus
# Rotacione a matriz 90 graus no sentido anti-horario.
def rotate_90_ccw(m):
    pass


# assert np.array_equal(
#     rotate_90_ccw([[1, 2],
#                    [3, 4]]),
#     [[2, 4],
#      [1, 3]],
# )
# assert np.array_equal(
#     rotate_90_ccw([[1, 2, 3]]),
#     [[3],
#      [2],
#      [1]],
# )


# 19. Dividir em blocos
# Divida o vetor v em k blocos de mesmo tamanho (len(v) e divisivel por k).
# Retorne uma lista de arrays.
def split_into_blocks(v, k):
    pass


# r = split_into_blocks(np.arange(6), 3)
# esperado = [[0, 1],
#             [2, 3],
#             [4, 5]]
# assert len(r) == 3 and all(np.array_equal(a, b) for a, b in zip(r, esperado))
#
# r = split_into_blocks(np.arange(4), 2)
# esperado = [[0, 1],
#             [2, 3]]
# assert len(r) == 2 and all(np.array_equal(a, b) for a, b in zip(r, esperado))


# ======================================================================
# NIVEL 5: AGREGACOES E ESTATISTICA
# ======================================================================

# 20. Valores unicos e contagens
# Retorne a tupla (valores unicos ordenados, contagem de cada um).
def unique_with_counts(v):
    pass


# vals, counts = unique_with_counts([1, 2, 2, 3, 3, 3])
# assert np.array_equal(vals, [1, 2, 3]) and np.array_equal(counts, [1, 2, 3])
# vals, counts = unique_with_counts([5, 5, 1])
# assert np.array_equal(vals, [1, 5]) and np.array_equal(counts, [1, 2])


# 21. Moda
# Retorne o valor mais frequente de v. Assuma que nao ha empate.
def mode(v):
    pass


# assert mode([1, 2, 2, 3]) == 2
# assert mode([7, 7, 7, 1]) == 7


# 22. Media movel
# Retorne a media de cada janela de tamanho k (apenas janelas completas).
def moving_average(v, k):
    pass


# assert np.allclose(moving_average([1, 2, 3, 4, 5], 3), [2, 3, 4])
# assert np.allclose(moving_average([2, 4, 6, 8], 2), [3, 5, 7])


# 23. Posicao do maximo por linha
# Retorne, para cada linha de m, o indice da coluna que contem o maior valor.
def row_argmax(m):
    pass


# assert np.array_equal(
#     row_argmax([[1, 9, 3],
#                 [7, 2, 5]]),
#     [1, 0],
# )
# assert np.array_equal(
#     row_argmax([[0, 0, 5],
#                 [3, 1, 2]]),
#     [2, 0],
# )


# 24. Correlacao de Pearson
# Calcule o coeficiente de correlacao de Pearson entre x e y.
def pearson_correlation(x, y):
    pass


# assert np.isclose(pearson_correlation([1, 2, 3], [2, 4, 6]), 1.0)
# assert np.isclose(pearson_correlation([1, 2, 3], [3, 2, 1]), -1.0)


# 25. Ordenar linhas por coluna
# Ordene as linhas de m em ordem crescente pelos valores da coluna c.
def sort_rows_by_column(m, c):
    pass


# assert np.array_equal(
#     sort_rows_by_column([[3, 1],
#                          [1, 2],
#                          [2, 0]], 0),
#     [[1, 2],
#      [2, 0],
#      [3, 1]],
# )
# assert np.array_equal(
#     sort_rows_by_column([[3, 1],
#                          [1, 2],
#                          [2, 0]], 1),
#     [[2, 0],
#      [3, 1],
#      [1, 2]],
# )


# 26. k maiores valores
# Retorne os k maiores valores de v em ordem decrescente.
def top_k(v, k):
    pass


# assert np.array_equal(top_k([4, 9, 1, 7], 2), [9, 7])
# assert np.array_equal(top_k([1, 2, 3], 3), [3, 2, 1])


# ======================================================================
# NIVEL 6: ALGEBRA LINEAR
# ======================================================================

# 27. Sistema linear
# Resolva A x = b para x, com A quadrada e invertivel.
def solve_linear_system(A, b):
    pass


# assert np.allclose(
#     solve_linear_system([[2, 1],
#                          [1, 3]], [3, 5]),
#     [0.8, 1.4],
# )
# assert np.allclose(
#     solve_linear_system([[1, 0],
#                          [0, 2]], [4, 6]),
#     [4, 3],
# )


# 28. Projecao ortogonal
# Retorne a projecao ortogonal do vetor u sobre o vetor v (v diferente de 0).
def orthogonal_projection(u, v):
    pass


# assert np.allclose(orthogonal_projection([3, 4], [1, 0]), [3, 0])
# assert np.allclose(orthogonal_projection([2, 2], [0, 3]), [0, 2])


# 29. Autovalores de matriz simetrica
# Retorne os autovalores de uma matriz simetrica A em ordem crescente.
def symmetric_eigenvalues(A):
    pass


# assert np.allclose(
#     symmetric_eigenvalues([[2, 1],
#                            [1, 2]]),
#     [1, 3],
# )
# assert np.allclose(
#     symmetric_eigenvalues([[5, 0],
#                            [0, -1]]),
#     [-1, 5],
# )


# 30. Minimos quadrados com intercepto
# Dada a matriz de atributos X (n, d) e o alvo y (n,), ajuste y = b0 + X w
# por minimos quadrados. Retorne o vetor [b0, w1, ..., wd].
def least_squares_fit(X, y):
    pass


# assert np.allclose(
#     least_squares_fit([[1],
#                        [2],
#                        [3]], [2, 4, 6]),
#     [0, 2],
#     atol=1e-6,
# )
# assert np.allclose(
#     least_squares_fit([[1],
#                        [2],
#                        [3]], [1, 3, 5]),
#     [-1, 2],
#     atol=1e-6,
# )


# ======================================================================
# NIVEL 7: DESAFIOS ORIENTADOS A MACHINE LEARNING
# ======================================================================

# 31. One-hot encoding
# Converta um vetor de rotulos inteiros em uma matriz one-hot, sem loops.
def one_hot(labels, n_classes):
    pass


# assert np.array_equal(
#     one_hot([0, 2, 1], 3),
#     [[1, 0, 0],
#      [0, 0, 1],
#      [0, 1, 0]],
# )
# assert np.array_equal(
#     one_hot([1, 1], 2),
#     [[0, 1],
#      [0, 1]],
# )


# 32. Softmax por linha (numericamente estavel)
# Aplique softmax a cada linha de m. Subtraia o maximo da linha antes de
# exponenciar para evitar overflow.
def softmax(m):
    pass


# assert np.allclose(
#     softmax([[1, 2, 3]]),
#     [[0.0900306, 0.2447285, 0.6652410]],
#     atol=1e-4,
# )
# assert np.allclose(
#     softmax([[1000, 1000]]),
#     [[0.5, 0.5]],
# )


# 33. Correlacao cruzada 1D (modo valido)
# Retorne out[i] = soma(x[i : i + len(k)] * k), sem inverter o kernel e sem
# preenchimento nas bordas.
def cross_correlation_1d(x, k):
    pass


# assert np.array_equal(cross_correlation_1d([1, 2, 3, 4], [1, 0, -1]), [-2, -2])
# assert np.array_equal(cross_correlation_1d([1, 1, 1], [1, 1]), [2, 2])


# 34. Atribuicao de clusters (passo do K-means)
# Para cada ponto de X (n, d), retorne o indice do centroide mais proximo
# em C (k, d), usando distancia euclidiana.
def assign_clusters(X, C):
    pass


# assert np.array_equal(
#     assign_clusters([[0, 0],
#                      [10, 10],
#                      [1, 1]],
#                     [[0, 0],
#                      [10, 10]]),
#     [0, 1, 0],
# )
# assert np.array_equal(
#     assign_clusters([[4],
#                      [1]],
#                     [[0],
#                      [5]]),
#     [1, 0],
# )
