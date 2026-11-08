"""NumPy multilayer perceptron whose weights are a flat genome (SPEC 4). Evaluates a whole population at once."""

from __future__ import annotations

import numpy as np


class MLP:
    def __init__(self, layers: list[int] | tuple[int, ...], activation: str = "tanh"):
        if activation not in ("tanh", "relu"):
            raise ValueError(f"unknown activation {activation}")
        self.layers = list(layers)
        self.activation = activation
        # layout per layer: (w_start, b_start, n_in, n_out); genes are W (in, out) row-major then b (out,)
        self.layout: list[tuple[int, int, int, int]] = []
        off = 0
        for n_in, n_out in zip(self.layers[:-1], self.layers[1:]):
            self.layout.append((off, off + n_in * n_out, n_in, n_out))
            off += n_in * n_out + n_out
        self.n_genes = off

    @staticmethod
    def count_genes(layers: list[int] | tuple[int, ...]) -> int:
        return sum(a * b + b for a, b in zip(layers[:-1], layers[1:]))

    def init_population(self, size: int, rng: np.random.Generator, init_scale: float = 0.5) -> np.ndarray:
        return rng.normal(0.0, init_scale, size=(size, self.n_genes))

    def unpack(self, genomes: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        p = genomes.shape[0]
        out = []
        for w0, b0, n_in, n_out in self.layout:
            w = genomes[:, w0:b0].reshape(p, n_in, n_out)
            b = genomes[:, b0:b0 + n_out]
            out.append((w, b))
        return out

    def _act(self, z: np.ndarray) -> np.ndarray:
        return np.tanh(z) if self.activation == "tanh" else np.maximum(z, 0.0)

    def forward(self, genomes: np.ndarray, x: np.ndarray, return_activations: bool = False):
        """genomes (P, n_genes), x (P, n_in) -> output (P, n_out) [, list of activations per layer incl. input]."""
        genomes = np.atleast_2d(genomes)
        h = np.asarray(x, dtype=np.float64)
        acts = [h]
        layers = self.unpack(genomes)
        for i, (w, b) in enumerate(layers):
            h = np.einsum("pi,pio->po", h, w) + b
            if i < len(layers) - 1:
                h = self._act(h)
            acts.append(h)
        return (h, acts) if return_activations else h

    def act(self, genomes: np.ndarray, x: np.ndarray) -> np.ndarray:
        return np.argmax(self.forward(genomes, x), axis=1)

    def gene_groups(self) -> list[np.ndarray]:
        """One group per non-input neuron: its incoming weights (a column of W) plus its bias."""
        groups = []
        for w0, b0, n_in, n_out in self.layout:
            for j in range(n_out):
                groups.append(np.concatenate([w0 + np.arange(n_in) * n_out + j, [b0 + j]]).astype(np.int64))
        return groups
