"""Word2Vec skip-gram với lấy mẫu âm (SGNS), tự cài đặt bằng PyTorch + numpy (đề không cho dùng `gensim`).

Các thành phần giữ đúng ý tưởng của bài báo gốc (Mikolov và cộng sự, 2013):
  * bỏ từ xuất hiện ít hơn `min_count` lần;
  * lấy mẫu con (subsampling) các từ phổ biến để giảm ảnh hưởng của "the", "movie"...;
  * cửa sổ ngữ cảnh có kích thước ngẫu nhiên từ 1 đến `window` quanh từ giữa;
  * `negative` mẫu âm cho mỗi cặp (từ giữa, từ ngữ cảnh), rút theo tần suất^0.75.
Cập nhật bằng SGD với đạo hàm tính tay, gộp theo lô (batch) để chạy nhanh trên CPU bằng PyTorch; vì gộp theo lô và
dùng bộ sinh số ngẫu nhiên khác nên kết quả không trùng từng chữ số với bản của gensim.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import torch


class SkipGramNS:
    def __init__(self, vector_size: int = 100, window: int = 5, min_count: int = 5, negative: int = 5,
                 epochs: int = 5, sample: float = 1e-3, lr: float = 0.025, batch_size: int = 1024, seed: int = 42):
        self.vector_size, self.window, self.min_count, self.negative = vector_size, window, min_count, negative
        self.epochs, self.sample, self.lr, self.batch_size, self.seed = epochs, sample, lr, batch_size, seed
        self.index_to_key: list[str] = []
        self.key_to_index: dict[str, int] = {}
        self.vectors = np.zeros((0, vector_size), dtype=np.float32)
        self.loss_history: list[float] = []

    # ---- giao diện đọc kết quả ----
    def __len__(self) -> int:
        return len(self.index_to_key)

    def __contains__(self, word: str) -> bool:
        return word in self.key_to_index

    def vector(self, word: str) -> np.ndarray:
        return self.vectors[self.key_to_index[word]]

    def most_similar(self, word: str, topn: int = 5) -> list[tuple[str, float]]:
        """Láng giềng gần nhất theo cosine trong không gian vector từ."""
        unit = self.vectors / np.maximum(np.linalg.norm(self.vectors, axis=1, keepdims=True), 1e-12)
        sims = unit @ unit[self.key_to_index[word]]
        sims[self.key_to_index[word]] = -np.inf
        top = np.argsort(-sims)[:topn]
        return [(self.index_to_key[i], float(sims[i])) for i in top]

    # ---- huấn luyện ----
    def _build_vocab(self, sentences: list[list[str]]):
        counts = Counter(w for s in sentences for w in s)
        kept = [(w, c) for w, c in counts.items() if c >= self.min_count]
        kept.sort(key=lambda wc: (-wc[1], wc[0]))  # sắp theo tần suất rồi theo chữ cái để thứ tự xác định
        self.index_to_key = [w for w, _ in kept]
        self.key_to_index = {w: i for i, w in enumerate(self.index_to_key)}
        return np.array([c for _, c in kept], dtype=np.float64)

    def _encode(self, sentences: list[list[str]]):
        ids, sid = [], []
        for n, s in enumerate(sentences):
            idx = [self.key_to_index[w] for w in s if w in self.key_to_index]
            ids.extend(idx)
            sid.extend([n] * len(idx))
        return np.array(ids, dtype=np.int64), np.array(sid, dtype=np.int64)

    def _epoch_pairs(self, tok: np.ndarray, sid: np.ndarray, keep_prob: np.ndarray, rng: np.random.Generator):
        """Tạo mọi cặp (từ giữa, từ ngữ cảnh) của một epoch sau khi lấy mẫu con và chọn cửa sổ ngẫu nhiên."""
        keep = rng.random(len(tok)) < keep_prob[tok]
        t, s = tok[keep], sid[keep]
        b = rng.integers(1, self.window + 1, size=len(t))  # bán kính cửa sổ của từng từ giữa
        centers, contexts = [], []
        for o in range(1, self.window + 1):
            same = s[o:] == s[:-o]  # không nối ngữ cảnh qua ranh giới giữa hai review
            fwd = same & (b[:-o] >= o)  # từ giữa là t[i], ngữ cảnh là t[i + o]
            bwd = same & (b[o:] >= o)  # từ giữa là t[i + o], ngữ cảnh là t[i]
            centers += [t[:-o][fwd], t[o:][bwd]]
            contexts += [t[o:][fwd], t[:-o][bwd]]
        c, x = np.concatenate(centers), np.concatenate(contexts)
        perm = rng.permutation(len(c))
        return c[perm], x[perm]

    def fit(self, sentences: list[list[str]]) -> "SkipGramNS":
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        counts = self._build_vocab(sentences)
        tok, sid = self._encode(sentences)
        v, dim, total = len(self.index_to_key), self.vector_size, counts.sum()
        thr = self.sample * total
        keep_prob = np.minimum(1.0, (np.sqrt(counts / thr) + 1.0) * thr / counts)  # công thức lấy mẫu con của word2vec
        neg_p = counts ** 0.75
        neg_cdf = torch.tensor(np.cumsum(neg_p / neg_p.sum()), dtype=torch.float32)

        # Hai bảng vector: w_in (vector từ giữa, là kết quả cuối) và w_out (vector từ ngữ cảnh / mẫu âm)
        w_in = (torch.rand(v, dim) - 0.5) / dim
        w_out = torch.zeros(v, dim)
        sigmoid = torch.sigmoid

        n_steps_total, step = None, 0
        with torch.no_grad():
            for epoch in range(self.epochs):
                c_all, x_all = self._epoch_pairs(tok, sid, keep_prob, rng)
                if n_steps_total is None:  # ước lượng tổng số bước để giảm learning rate tuyến tính
                    n_steps_total = int(np.ceil(len(c_all) / self.batch_size)) * self.epochs
                running, nb = 0.0, 0
                for start in range(0, len(c_all), self.batch_size):
                    lr = max(self.lr * (1 - step / n_steps_total), self.lr * 1e-3)
                    c = torch.from_numpy(c_all[start:start + self.batch_size])
                    x = torch.from_numpy(x_all[start:start + self.batch_size])
                    neg = torch.searchsorted(neg_cdf, torch.rand(len(c), self.negative)).clamp_(max=v - 1)
                    u, o_pos, o_neg = w_in[c], w_out[x], w_out[neg]  # (B,d), (B,d), (B,k,d)
                    s_pos = (u * o_pos).sum(-1)
                    s_neg = torch.einsum("bd,bkd->bk", u, o_neg)
                    # Đạo hàm của -log s(s_pos) - sum log s(-s_neg): g_pos = s(s_pos) - 1, g_neg = s(s_neg)
                    g_pos, g_neg = sigmoid(s_pos) - 1.0, sigmoid(s_neg)
                    grad_u = g_pos[:, None] * o_pos + torch.einsum("bk,bkd->bd", g_neg, o_neg)
                    w_out.index_add_(0, x, -lr * g_pos[:, None] * u)
                    w_out.index_add_(0, neg.reshape(-1), (-lr * g_neg[:, :, None] * u[:, None, :]).reshape(-1, dim))
                    w_in.index_add_(0, c, -lr * grad_u)
                    running += float(-(torch.nn.functional.logsigmoid(s_pos).mean() + torch.nn.functional.logsigmoid(-s_neg).sum(-1).mean()))
                    nb += 1
                    step += 1
                self.loss_history.append(running / nb)
        self.vectors = w_in.numpy().astype(np.float32)
        return self
