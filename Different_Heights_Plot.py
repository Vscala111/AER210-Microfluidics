import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

def linear_model(x, m, b):
  return m * x + b

scale = 0.1010
scale_u = 0.004
exp_time = 0.0359
exp_time_u = 4 * (10 ** (-6))

x_data = np.array([215, 220, 225, 230], dtype=float)

y_data_og = np.array([18.4, 23.9, 28, 31.2], dtype=float)
y_data = y_data_og * scale / exp_time

x_err = np.array([0.5, 0.5, 0.5, 0.5], dtype=float)

y_err_raw = np.array([5, 5, 5, 5], dtype=float)
y_err = y_data * np.sqrt((y_err_raw / y_data_og) ** 2+ (scale_u / scale) ** 2+ (exp_time_u / exp_time) ** 2)

popt, pcov = curve_fit(linear_model, x_data, y_data, sigma=y_err, absolute_sigma=True)
m_fit, b_fit = popt

sigma_tot = np.sqrt(y_err**2 + (m_fit * x_err) ** 2)

popt, pcov = curve_fit(linear_model, x_data, y_data, sigma=sigma_tot, absolute_sigma=True)
m_fit, b_fit = popt
m_err, b_err = np.sqrt(np.diag(pcov))

y_fit = linear_model(x_data, m_fit, b_fit)
residuals = y_data - y_fit

chi2 = np.sum((residuals / sigma_tot) ** 2)
dof = len(x_data) - 2
chi2_red = chi2 / dof

print(f"Fit Results: m = ({m_fit:.3g} ± {m_err:.3g}) (μm/s)/μm")
print(f"b = ({b_fit:.3g} ± {b_err:.3g}) μm/s")
print(f"Chi-squared: {chi2:.2f} (Reduced Chi-squared: {chi2_red:.2f})")

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
fig.subplots_adjust(hspace=0.05)

ax1.errorbar(x_data, y_data, xerr=x_err, yerr=y_err, fmt="o", color="black", ecolor="gray", capsize=3, label="Data with Errors (μm/s)",)

x_fit = np.linspace(min(x_data), max(x_data), 100)
fit_label = ("Fit (μm/s): $V =" f" ({m_fit:.3g} \\pm {m_err:.3g}) x + ({b_fit:.3g} \\pm {b_err:.3g})$\n" f"$\\chi^2 = {chi2:.3g}$ (red $\\chi^2$ = {chi2_red:.3g})")
ax1.plot(x_fit, linear_model(x_fit, m_fit, b_fit), color="blue", linewidth=2, label=fit_label,)

ax1.set_ylabel("Centreline Velocity (μm/s)", fontsize=24)
ax1.set_title("Centreline Velocity vs Free Surface Height", fontsize=28)
ax1.legend(loc="upper left", fontsize=12)
ax1.grid(True, linestyle="--", alpha=0.5)

ax2.errorbar(x_data, residuals,yerr=sigma_tot, fmt="o", color="black", ecolor="black",capsize=3,)
ax2.axhline(0, color="blue", linestyle="--", linewidth=1.5)

ax2.set_xlabel("Free Surface Height (μm)", fontsize=24)
ax2.set_ylabel("Residuals (μm/s)", fontsize=24)
ax2.grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()
plt.show()