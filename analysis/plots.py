import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from stats import tau_vs_smax, tau_vs_level

def plot_y_over_x(filename, out_png, y1=0, y2=0):
    df = pd.read_csv(filename)
    x, y = df.columns[0], df.columns[1]
    plt.plot(df[x], df[y], color="darkorchid", marker="o", label="acceptance rate")
    plt.axhspan(y1, y2, color="limegreen", alpha=0.2, label="ideal acceptance range")
    plt.xlabel(x); plt.ylabel(y)
    plt.tight_layout(); plt.legend()
    plt.savefig(out_png)
    plt.close()

def plot_series(run_file, out_png, title="",show_mean=True):
    sweep, epot, pres = np.loadtxt(run_file, skiprows=1, unpack=True)
    fig, ax = plt.subplots(2, 1, sharex=True)
    ones = np.ones_like(sweep)
    ax[0].plot(sweep, epot, c="navy"); ax[0].set_ylabel("U/N")
    ax[1].plot(sweep, pres,c="crimson"); ax[1].set_ylabel("P")
    if show_mean: 
        ax[0].plot(sweep, np.mean(epot)*ones, "--", label=f"{np.mean(epot):.4f}")
        ax[1].plot(sweep, np.mean(pres)*ones, "--", c="orange", label=f"{np.mean(pres):.4f}")
        fig.legend()
    ax[1].set_xlabel("sweep")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def plot_tune(tune_file, out_png, n_traj=500):
    dt, acc = np.loadtxt(tune_file, skiprows=1, unpack=True)
    fig, ax = plt.subplots()
    ax.errorbar(dt, acc, yerr=np.sqrt(acc*(1-acc)/n_traj), marker=".", capsize=3)
    ax.set_ylabel("Accepted ratio"); ax.set_xlabel("dt")
    fig.savefig(out_png, dpi=150)
    fig.tight_layout()
    plt.close(fig)


def plot_tau_vs_smax(epot, pres, out_png, title, xlim=None):
    fig, ax = plt.subplots()
    for A, label, c in [(epot, r"$\tau_{u}$", "navy"), (pres, r"$\tau_{p}$", "crimson")]:
        s, tau_series, s6, delta_tau = tau_vs_smax(A)
        ax.plot(s, tau_series, c=c, label=label)
        ax.errorbar(s6, tau_series[s6-1],yerr=delta_tau, marker="o", capsize=3, c=c, alpha=0.5, label=rf"$(S_{{max}}$,{label})=({s6}, {tau_series[s6-1]:.3f}±{delta_tau:.3f})")
    if xlim is None: ax.set_xscale("log")
    else: ax.set_xlim(0,xlim)
    ax.set_xlabel(r"$S_{max}$"); ax.set_ylabel("τ"); ax.legend()
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def plot_tau_vs_l(epot, pres, tau_u, tau_p, out_png, title):
    fig, ax = plt.subplots()
    handles = []
    for A, tau_ref, label, c in [(epot, tau_u, r"$\tau_{u}$", "navy"), (pres, tau_p, r"$\tau_{p}$", "crimson")]:
        ls, taus, errs, l_lim = tau_vs_level(A, tau_ref)
        h1=ax.errorbar(ls, taus, yerr=errs, fmt="o-", capsize=3, c=c, label=label+"(l)")
        h2=ax.axhline(tau_ref, linestyle="--", c=c, alpha=0.5, label=label+r"$^{(ACF)}$")
        h3,=ax.plot(l_lim, taus[l_lim-1], "o", markersize=5, mfc=c, mec="limegreen", mew=1, zorder=4, c=c, label=f"(l,{label}"+r"$^{(bin)})$="+f"({l_lim}, {taus[l_lim-1]:.3f}±{errs[l_lim-1]:.3f})")
        handles.extend([h1, h2, h3])
    ax.set_xlabel(r"$l$"); ax.set_ylabel("τ"); ax.legend(handles=handles, ncols=2, frameon=True)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)

def plot_tau_vs_n(n, out_png, taus_u, taus_p, tau_u_errs, tau_p_errs, teff_u, teff_p, teff_u_errs, teff_p_errs):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].errorbar(n, taus_u, yerr=tau_u_errs, capsize=3, color="navy", label=r"$\tau_{u}$")
    ax[0].errorbar(n, taus_p, yerr=tau_p_errs, capsize=3, color="crimson", label=r"$\tau_{p}$")
    ax[0].set_xlabel("Time steps per trajectory, n"); 
    ax[0].set_ylabel(r"$\tau$"); ax[0].legend()
    ax[1].errorbar(n, teff_u, yerr=teff_u_errs, capsize=3, color="navy", label=r"$2\tau_{u}t_{CPU}$")
    ax[1].errorbar(n, teff_p, yerr=teff_p_errs, capsize=3, color="crimson", label=r"$2\tau_{p}t_{CPU}$")
    ax[1].set_xlabel("Time steps per trajectory, n"); 
    ax[1].set_ylabel("CPU time per independent sample [ms]"); ax[1].legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)

def plot_gr(r, g, N, rho, out_png, title):
    plt.plot(r, g, "darkorchid", label=r"$g_{Ar}(r)$")
    plt.axhline(1, color="limegreen", linestyle="--", linewidth=1, label=r"$g_{IdealGas}(r)$ = 1")
    plt.xlabel(r"Distance $r$")
    plt.ylabel(r"$g(r)$")
    plt.title(rf"Radial Distribution Function {title} ($N={N}$, $\rho={rho}$)")
    plt.xlim(0, r.max())
    plt.ylim(bottom=0)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()
