import stats
import plots
import numpy as np
import pandas as pd
from pathlib import Path

def read_gr_header(gr_file):
    with open(gr_file) as f:
        words = f.readline().lstrip("# ").split()
    h = dict(zip(words[::2], words[1::2]))
    return int(h["N"]), float(h["rho"]), float(h["dr"]), int(h["n_configs"])


def normalise_and_plot_gr(gr_file, img_name, title):
    N, rho, dr, n_configs = read_gr_header(gr_file) 
    r_lo, count = np.loadtxt(gr_file, delimiter=',', skiprows=2, unpack=True)
    factor = 4*rho*np.pi/3
    r_hi = r_lo + dr
    h_id = factor*(r_hi**3-r_lo**3)
    g = count/(h_id*N*n_configs)

    r = r_lo + dr*0.5

    plots.plot_gr(r,g,N,rho, img_name, title)

def main():
    # ----------- prep -----------
    # ----------- check system is prepared, tune acceptance -----------
    plots.plot_series("equilibration.dat", "fig_equilibration.png", "Equilibration (seed 12345)", False)
    plots.plot_y_over_x("mc_acceptance_dmax.csv", "fig_acc_mc.png", 0.25, 0.5) #ändra till cvs
    plots.plot_y_over_x("hmc_acceptance_dt.csv", "fig_acc_hmc.png", 0.65, 0.8) #ändra till cvs


    # ----------- test different n -----------
    # dt determined from "fig_hmc_acc.png" and stored in the dt column of the csv
    cvs = pd.read_csv("summary_hmc_t_over_n.csv")
    ns = np.array(cvs["n"])
    ms_traj = np.array(cvs["ms_traj"])
    taus_u_n = []
    taus_p_n = []
    delta_taus_u_n = []
    delta_taus_p_n = []
    for n in ns:
        _, epot_n, pres_n = np.loadtxt(f"hmc_n_{n}.dat", skiprows=1, unpack=True)
        for A, taus_A, errs_A in [(epot_n,taus_u_n, delta_taus_u_n), (pres_n, taus_p_n,delta_taus_p_n)]:
            tau_n,_,_,delta_tau_n = stats.tau_ACF(A)
            taus_A.append(tau_n); errs_A.append(delta_tau_n)
    plots.plot_tau_vs_n(ns, "fig_tau_vs_n.png", taus_u_n, taus_p_n, delta_taus_u_n, delta_taus_p_n, 2*ms_traj*taus_u_n, 2*ms_traj*taus_p_n, 2*ms_traj*delta_taus_u_n, 2*ms_traj*delta_taus_p_n)

          
    # ----------- production -----------
    # ----------- check runs look good -----------
    plots.plot_series("mc_seed_0.dat", "fig_seed_0_mc.png", "MC run (seed 0)")
    plots.plot_series("hmc_seed_0.dat", "fig_seed_0_hmc.png", "HMC run (seed 0)")


    # ----------- test tau estimations -----------
    _, epot, pres = np.loadtxt("mc_seed_0.dat", skiprows=1, unpack=True)
    plots.plot_tau_vs_smax(epot, pres, "fig_tau_vs_smax_mc.png", "MC log-scale")
    plots.plot_tau_vs_smax(epot, pres, "fig_tau_vs_smax_zoom_mc.png", "MC zoomed in", 300)
    _, taus_u, smax_u, _ = stats.tau_vs_smax(epot)
    _, taus_p, smax_p, _ = stats.tau_vs_smax(pres)
    plots.plot_tau_vs_l(epot, pres, taus_u[smax_u-1], taus_p[smax_p-1], "fig_tau_vs_l_mc.png", "MC")

    _, epot, pres = np.loadtxt("hmc_seed_0.dat", skiprows=1, unpack=True)
    plots.plot_tau_vs_smax(epot,pres, "fig_tau_vs_smax_hmc.png", "HMC log-scale")
    plots.plot_tau_vs_smax(epot,pres, "fig_tau_vs_smax_zoom_hmc.png", "HMC zoomed in", 50)
    _, taus_u, smax_u, _ = stats.tau_vs_smax(epot)
    _, taus_p, smax_p, _ = stats.tau_vs_smax(pres)
    plots.plot_tau_vs_l(epot, pres, taus_u[smax_u-1], taus_p[smax_p-1], "fig_tau_vs_l_hmc.png", "HMC")


    # ----------- stats of all seeds ----------- 
    n=10; i=0
    files_mc, files_hmc = [], []
    while Path("mc_seed_"+str(i)+".dat").exists():
        print(f"Fetching runs with seed {i}...")
        files_mc.append("mc_seed_"+str(i)+".dat")
        files_hmc.append("hmc_seed_"+str(i)+".dat")
        i+=1

    mc_csv = pd.read_csv("summary_mc.csv")
    hmc_csv = pd.read_csv("summary_hmc.csv")

    mc_time = mc_csv["ms_sweep"].mean()
    mc_timep = mc_csv["ms_force"].mean()
    hmc_time = hmc_csv["ms_traj"].mean()

    stats.analyze_seeds(files_mc, mc_time, mc_timep, label="MC")
    stats.analyze_seeds(files_hmc, hmc_time, label="HMC")


    # ----------- g(r) -----------
    normalise_and_plot_gr("gr_mc.dat", "fig_gr_mc.png", "MC")
    normalise_and_plot_gr("gr_hmc.dat", "fig_gr_hmc.png", "HMC")


if __name__=="__main__":
    main()