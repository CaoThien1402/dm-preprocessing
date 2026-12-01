"""Hàm vẽ tự cài đặt bằng matplotlib/numpy (đề chỉ cho phép các thư viện trong danh sách)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch


def draw_wordcloud(ax, freq: dict[str, float], seed: int, max_words: int = 120, width: float = 800,
                   height: float = 450, min_size: float = 8, max_size: float = 48,
                   cmap: str = "viridis") -> int:
    """Vẽ word cloud: cỡ chữ tăng theo căn bậc hai của tần suất, các từ đặt theo đường xoắn ốc từ tâm ra
    và bỏ qua vị trí nếu hộp chữ chồng lên từ đã đặt. Trả về số từ đã đặt được.

    Hộp chữ được đo bằng bộ vẽ thật của matplotlib nên không bị chồng dù đổi kích thước hình.
    """
    rng = np.random.default_rng(seed)
    words = sorted(freq.items(), key=lambda kv: -kv[1])[:max_words]
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.figure.canvas.draw()  # chốt bố cục để phép đổi tọa độ khi đo hộp chữ là chính xác
    renderer = ax.figure.canvas.get_renderer()
    to_data = ax.transData.inverted()
    fmin, fmax = words[-1][1], words[0][1]
    colors = plt.get_cmap(cmap)
    placed: list[tuple[float, float, float, float]] = []  # (x0, y0, x1, y1) trong tọa độ dữ liệu
    pad = 3.0
    for word, f in words:
        scale = 0.0 if fmax == fmin else np.sqrt((f - fmin) / (fmax - fmin))
        txt = ax.text(width / 2, height / 2, word, ha="center", va="center", fontsize=min_size + (max_size - min_size) * scale,
                      color=colors(float(rng.uniform(0.0, 0.85))), fontweight="bold")
        bb = txt.get_window_extent(renderer)
        (x0, y0), (x1, y1) = to_data.transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
        w, h = x1 - x0, y1 - y0
        theta0 = rng.uniform(0, 2 * np.pi)
        spot = None
        for k in range(4000):
            t = 0.12 * k
            cx = width / 2 + 0.9 * t * np.cos(t + theta0) * 2  # x giãn gấp đôi vì khung rộng hơn cao
            cy = height / 2 + 0.9 * t * np.sin(t + theta0)
            box = (cx - w / 2 - pad, cy - h / 2 - pad, cx + w / 2 + pad, cy + h / 2 + pad)
            inside = box[0] >= 0 and box[1] >= 0 and box[2] <= width and box[3] <= height
            if inside and all(box[2] <= p[0] or box[0] >= p[2] or box[3] <= p[1] or box[1] >= p[3] for p in placed):
                spot = (cx, cy, box)
                break
        if spot is None:
            txt.remove()
            continue
        txt.set_position((spot[0], spot[1]))
        placed.append(spot[2])
    return len(placed)


def draw_digraph(ax, nodes: list[str], edges: list[tuple[str, str, float]], rad: float = 0.12,
                 node_r: float = 0.17, node_color: str = "lightsteelblue") -> None:
    """Vẽ đồ thị có hướng: nút xếp trên đường tròn, cạnh là mũi tên cong, độ dày theo trọng số.

    edges: danh sách (nguồn, đích, trọng số). Nút nằm trên đường tròn bán kính 1 theo thứ tự `nodes`
    (bắt đầu từ góc 0, ngược chiều kim đồng hồ).
    """
    angles = 2 * np.pi * np.arange(len(nodes)) / len(nodes)
    pos = {n: (float(np.cos(a)), float(np.sin(a))) for n, a in zip(nodes, angles)}
    for u, v, w in edges:
        # shrinkA/B (đơn vị điểm ảnh) để mũi tên dừng ở mép nút thay vì đâm vào tâm
        ax.add_patch(FancyArrowPatch(pos[u], pos[v], arrowstyle="-|>", mutation_scale=18,
                                     connectionstyle=f"arc3,rad={rad}", linewidth=0.8 + 0.4 * w,
                                     color="0.25", shrinkA=26, shrinkB=26, zorder=1))
    for n, (x, y) in pos.items():
        ax.add_patch(Circle((x, y), node_r, facecolor=node_color, edgecolor="0.3", zorder=2))
        ax.text(x, y, n, ha="center", va="center", fontsize=10, zorder=3)
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.5, 1.5)
    ax.set_aspect("equal")
    ax.axis("off")
