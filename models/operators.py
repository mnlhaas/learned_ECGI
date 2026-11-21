import ctypes
import os
import sys

import numpy as np
import scipy.sparse as sp
import torch


def to_torch_sparse(M, device):
    M = sp.coo_matrix(M)
    idx = torch.as_tensor(np.vstack([M.row, M.col]), dtype=torch.int64)
    return torch.sparse_coo_tensor(idx, torch.as_tensor(M.data, dtype=torch.float64), M.shape, device=device).coalesce()


class PaddedRows:
    """Sparse matrix: rows sorted by length, padded per bucket and summed in a fixed order."""

    def __init__(self, K, device, max_nnz=2e6):
        K = sp.csr_matrix(K)
        self.m, self.buckets = K.shape[0], []
        L = np.diff(K.indptr)
        order = np.argsort(L, kind="stable")

        # buckets of rows with at most max_nnz entries after padding
        i = 0
        while i < len(order):
            j = i + 1
            while j < len(order) and (j - i + 1) * L[order[j]] <= max_nnz:
                j += 1
            rows = order[i:j]

            # columns and values of every row, padded with zeros
            width = max(int(L[rows].max()), 1)
            C, V = np.zeros((len(rows), width), np.int64), np.zeros((len(rows), width))
            for a, r in enumerate(rows):
                p, q = K.indptr[r], K.indptr[r + 1]
                C[a, :q - p], V[a, :q - p] = K.indices[p:q], K.data[p:q]

            self.buckets.append(tuple(torch.as_tensor(x, device=device) for x in (rows, C, V)))
            i = j

    def __matmul__(self, u):
        out = torch.zeros(self.m, u.shape[1], device=u.device, dtype=u.dtype)
        for rows, C, V in self.buckets:
            out = out.index_copy(0, rows, (V[..., None] * u[C]).sum(1))
        return out


class ReproducibleCSR:
    """CSR matrix on the GPU with deterministic products (the order of the sums is fixed)."""
    lib, handle = None, None

    def __init__(self, K, device):
        # cuSPARSE of the environment, loaded once
        if ReproducibleCSR.lib is None:
            ReproducibleCSR.lib = ctypes.CDLL(os.path.join(sys.prefix, "lib", "libcusparse.so.12"))
            ReproducibleCSR.handle = ctypes.c_void_p()
            assert self.lib.cusparseCreate(ctypes.byref(ReproducibleCSR.handle)) == 0

        K = sp.csr_matrix(K)
        self.shape = K.shape
        self.ptr = torch.as_tensor(K.indptr.astype(np.int32), device=device)
        self.ind = torch.as_tensor(K.indices.astype(np.int32), device=device)
        self.val = torch.as_tensor(K.data.astype(np.float64), device=device)

        self.A, self.buffers = ctypes.c_void_p(), {}
        pointers = (ctypes.c_void_p(x.data_ptr()) for x in (self.ptr, self.ind, self.val))
        assert self.lib.cusparseCreateCsr(ctypes.byref(self.A), ctypes.c_int64(K.shape[0]), ctypes.c_int64(K.shape[1]),
                                          ctypes.c_int64(K.nnz), *pointers, 2, 2, 0, 1) == 0

    def dense(self, x):
        d = ctypes.c_void_p()
        assert self.lib.cusparseCreateDnMat(ctypes.byref(d), ctypes.c_int64(x.shape[0]), ctypes.c_int64(x.shape[1]), ctypes.c_int64(x.shape[1]),
                                            ctypes.c_void_p(x.data_ptr()), 1, 2) == 0
        return d

    def __matmul__(self, u):
        u = u.contiguous()
        out = torch.zeros(self.shape[0], u.shape[1], device=u.device, dtype=u.dtype)
        B, C = self.dense(u), self.dense(out)

        # SpMM with the algorithm CSR_ALG3 (12), which is deterministic
        args = (self.handle, 0, 0, ctypes.byref(ctypes.c_double(1.0)), self.A, B, ctypes.byref(ctypes.c_double(0.0)), C, 1, 12)

        # one preprocessed work buffer per number of columns
        if u.shape[1] not in self.buffers:
            size = ctypes.c_size_t()
            assert self.lib.cusparseSpMM_bufferSize(*args, ctypes.byref(size)) == 0
            self.buffers[u.shape[1]] = torch.empty(max(size.value, 1), dtype=torch.uint8, device=u.device)
            assert self.lib.cusparseSpMM_preprocess(*args, ctypes.c_void_p(self.buffers[u.shape[1]].data_ptr())) == 0

        assert self.lib.cusparseSpMM(*args, ctypes.c_void_p(self.buffers[u.shape[1]].data_ptr())) == 0
        self.lib.cusparseDestroyDnMat(B)
        self.lib.cusparseDestroyDnMat(C)
        return out

    def __del__(self):
        if self.lib is not None and getattr(self, "A", None):
            self.lib.cusparseDestroySpMat(self.A)


class CSRProduct(torch.autograd.Function):
    """K u, differentiable any number of times (the backward pass is the product with the stored transpose)."""

    @staticmethod
    def forward(ctx, u, K, KT):
        ctx.K, ctx.KT = K, KT
        return K @ u

    @staticmethod
    def backward(ctx, g):
        return CSRProduct.apply(g, ctx.KT, ctx.K), None, None


class SparseOperator:
    """Sparse operator K(u) = K @ u on the device with its transpose; deterministic products on the GPU if requested."""

    def __init__(self, K, device, deterministic=False):
        K = sp.csr_matrix(K)
        if deterministic and torch.device(device).type == "cuda":
            self.K, self.KT = ReproducibleCSR(K, device), ReproducibleCSR(K.T.tocsr(), device)
        else:
            self.K, self.KT = self.torch_csr(K, device), self.torch_csr(K.T.tocsr(), device)

    @staticmethod
    def torch_csr(A, device):
        return torch.sparse_csr_tensor(torch.as_tensor(A.indptr, dtype=torch.int32), torch.as_tensor(A.indices, dtype=torch.int32),
                                       torch.as_tensor(A.data, dtype=torch.float64), A.shape, device=device)

    def __call__(self, u):
        return CSRProduct.apply(u, self.K, self.KT)
