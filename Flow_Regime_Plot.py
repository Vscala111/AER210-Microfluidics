import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

def parabola_model(x, a, b, c):
  return a * (x**2) + b * x + c

def parabola_derivative(x, a, b):
  return 2.0 * a * x + b

scale = 0.1010
scale_u = 0.004
exp_time = 0.0359
exp_time_u = 4 * (10 ** (-6)) 

x_data_og = np.array([-473.25, -370.85, -187.55, -144.85, -3.45, 153.65, 247.25, 355.45, 441.85], dtype=float)
x_data = x_data_og * scale

y_data_og = np.array([10.2, 13.3, 15.2, 25.2, 31.2, 26.6, 22.2, 20.1, 13.7], dtype=float)
y_data = y_data_og * scale / exp_time

x_err_raw = np.array([5, 5, 5, 5, 5, 5, 5, 5, 5], dtype=float)
x_err = np.abs(x_data) * np.sqrt((x_err_raw / x_data_og) ** 2 + (scale_u / scale) ** 2)

y_err_raw = np.array([5, 5, 5, 5, 5, 5, 5, 5, 5], dtype=float)
y_err = y_data * np.sqrt((y_err_raw / y_data_og) ** 2 + (scale_u / scale) ** 2 + (exp_time_u / exp_time) ** 2)

popt, _ = curve_fit(parabola_model, x_data, y_data, sigma=y_err, absolute_sigma=True)
a_fit, b_fit, c_fit = popt

slope_est = parabola_derivative(x_data, a_fit, b_fit)
sigma_tot = np.sqrt(y_err**2 + (slope_est * x_err) ** 2)

popt, pcov = curve_fit(parabola_model, x_data, y_data, sigma=sigma_tot, absolute_sigma=True)
a_fit, b_fit, c_fit = popt
a_err, b_err, c_err = np.sqrt(np.diag(pcov))

y_fit = parabola_model(x_data, a_fit, b_fit, c_fit)
residuals = y_data - y_fit

chi2 = np.sum((residuals / sigma_tot) ** 2)
dof = len(x_data) - 3
chi2_red = chi2 / dof

print(f"Fit Results: a = ({a_fit:.3e} ± {a_err:.3e})"" (μm/s)/μm²")
print(f"b = ({b_fit:.3e} ± {b_err:.3e}) 1/s")
print(f"c = ({c_fit:.3f} ± {c_err:.3f}) μm/s")
print(f"Chi-squared: {chi2:.2f} (Reduced Chi-squared: {chi2_red:.2f}, dof ="f" {dof})")

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
fig.subplots_adjust(hspace=0.05)

ax1.errorbar(x_data,y_data,xerr=x_err,yerr=y_err,fmt="o",color="black",ecolor="gray",capsize=3,label="Data with Errors (μm/s)",)

x_fit = np.linspace(min(x_data), max(x_data), 200)
fit_label = ("Parabola Fit (μm/s): $V ="f" ({a_fit:.3g} \\pm {a_err:.3g}) x^2$\n"f"$+ ({b_fit:.3g} \\pm {b_err:.3g}) x + ({c_fit:.3g} \\pm {c_err:.3g})$\n"f"$\\chi^2 = {chi2:.3g}$ (red $\\chi^2$ = {chi2_red:.3g})")
ax1.plot(x_fit,parabola_model(x_fit, a_fit, b_fit, c_fit),color="blue",linewidth=2,label=fit_label,)
ax1.set_ylabel("Flow Velocity (μm/s)", fontsize=24)
ax1.set_title("Flow Velocity vs Distance from Centre", fontsize=28)
ax1.legend(loc="upper left", fontsize=12)
ax1.grid(True, linestyle="--", alpha=0.5)
ax2.errorbar(x_data,residuals,yerr=sigma_tot,fmt="o",color="black",ecolor="black",capsize=3,)
ax2.axhline(0, color="blue", linestyle="--", linewidth=1.5)
ax2.set_xlabel("Distance from Centre (μm)", fontsize=24)
ax2.set_ylabel("Residuals (μm/s)", fontsize=24)
ax2.grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()
plt.show()