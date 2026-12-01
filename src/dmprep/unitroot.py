"""Kiểm định Phillips-Perron tự cài đặt bằng statsmodels + numpy (đề không cho dùng thư viện `arch`)."""

from __future__ import annotations

import numpy as np
import statsmodels.api as sm
from statsmodels.tsa.adfvalues import mackinnonp
from statsmodels.tsa.tsatools import add_trend


def phillips_perron(y, trend: str = "c", lags: int | None = None) -> tuple[float, float]:
    """Phillips-Perron (dạng Z-tau). H0: chuỗi có nghiệm đơn vị. Trả về (thống kê, p-value).

    Chạy hồi quy y_t = c [+ b t] + rho * y_{t-1} + u_t rồi hiệu chỉnh thống kê t của rho cho tự tương quan và
    phương sai thay đổi của u_t bằng ước lượng phương sai dài hạn Newey-West, thay cho các hạng sai phân trễ
    của ADF. Mặc định lags = ceil(12 (n/100)^(1/4)), cùng quy tắc với bản cài đặt tham chiếu.
    p-value tra theo bảng MacKinnon (`statsmodels.tsa.adfvalues.mackinnonp`), cùng bảng ADF dùng.
    """
    y = np.asarray(y, dtype=float)
    n_obs = y.shape[0]
    if lags is None:
        lags = int(np.ceil(12.0 * (n_obs / 100.0) ** 0.25))
    rhs = y[:-1, None]
    if trend != "n":
        rhs = add_trend(rhs, trend, prepend=False)  # cột đầu vẫn là y_{t-1}, hằng số/xu hướng nối sau
    fit = sm.OLS(y[1:], rhs).fit()
    n, k, u = int(fit.nobs), rhs.shape[1], fit.resid
    # phương sai dài hạn Newey-West với trọng số Bartlett (không trừ trung bình vì u đã có trung bình 0)
    lam2 = u @ u / n
    for i in range(1, lags + 1):
        lam2 += 2.0 * (1.0 - i / (lags + 1.0)) * (u[i:] @ u[:-i]) / n
    lam = np.sqrt(lam2)
    s2 = u @ u / (n - k)
    gamma0 = s2 * (n - k) / n
    rho, se = fit.params[0], fit.bse[0]
    stat = np.sqrt(gamma0 / lam2) * (rho - 1.0) / se - 0.5 * ((lam2 - gamma0) / lam) * (n * se / np.sqrt(s2))
    return float(stat), float(mackinnonp(stat, regression=trend, N=1))
