"""Hàm vẽ tự cài đặt bằng matplotlib/numpy (đề chỉ cho phép các thư viện trong danh sách)."""

from __future__ import annotations

import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch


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
