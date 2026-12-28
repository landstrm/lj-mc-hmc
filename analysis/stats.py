import numpy as np
import pandas as pd


def tau_ACF(A):
    M = len(A)
    dA = A - A.mean()  # δA_t = A_t - <A>
    C0 = np.sum(dA*dA)/M  # C(0) = <δA^2> = VarA
    tau = 1/2
    for s in range(1, M):
        Cs = np.sum(dA[s:] * dA[:M-s])/M  # C(s) = ∑_t(δA_{t+s} δA_t)/M
        tau += Cs/C0
        if s > 6*tau and tau > 0:
            break
    else:
        raise ValueError("Never reached 6*tau: Series too short")
    delta_A = np.sqrt(C0/M*2*tau)  # Delta_A, error in <A>
    delta_tau = np.sqrt(2*(2*s+1)/M)*tau
    return tau, delta_A, s, delta_tau


def binning(A, tau_ref):
    M = len(A)
    A_0 = np.asarray(A, dtype=float)
    var_0 = (np.mean(A_0**2)-np.mean(A_0)**2)/(M-1)
    for l in range(1, M):
        M_l = int(M/2**l)
        if M_l < 2:
            break
        A_l = (A_0[:2*M_l:2] + A_0[1:2*M_l:2])/2
        var_l = np.sum((A_l-np.mean(A_l))**2)/(M_l*(M_l-1))
        tau = (var_l/var_0)/2
        delta_A = np.sqrt(var_l)
        if 2**l > 6*tau_ref:
            break
        A_0 = A_l
    return tau, delta_A, l


def tau_vs_smax(A):
    M = len(A)
    dA = A - A.mean()
    C0 = np.sum(dA*dA)/M
    tau = 1/2
    tau_series = []
    s6 = None
    for s in range(1, M):
        Cs = np.sum(dA[s:] * dA[:M-s])/M
        tau += Cs/C0
        tau_series.append(tau)
        if s > 6*tau and s6 is None:
            s6 = s
    delta_tau = np.sqrt(2*(2*s6+1)/M)*tau_series[s6-1]
    return np.arange(1, M), np.array(tau_series), s6, delta_tau


def tau_vs_level(A, tau_ref):
    M = len(A)
    A_0 = np.asarray(A, dtype=float)
    delta_sem2 = (np.mean(A_0**2)-np.mean(A_0)**2)/(M-1)
    taus, delta_taus, ls = [], [], []
    l_lim = None
    for l in range(1, M):
        Ml = int(M/(2**l))
        if Ml < 2:
            break
        Al_i = (A_0[:2*Ml:2] + A_0[1:2*Ml:2])/2
        var_Al = np.sum((Al_i-np.mean(Al_i))**2)/(Ml*(Ml-1))
        taul = (var_Al/delta_sem2)/2
        taus.append(taul)
        delta_taus.append(taul*np.sqrt(2/(Ml-1)))
        ls.append(l)
        if l_lim is None and 2**l > tau_ref*6:
            l_lim = l
        A_0 = Al_i
    return np.array(ls), np.array(taus), np.array(delta_taus), l_lim


def analyze_seeds(files, ms_time, ms_force=None, label=""):
    tau_u = 0; err_u = 0; s_u = []; err_tau_u = 0
    tau_p = 0; err_p = 0; s_p = []; err_tau_p = 0
    
    tau_ub = 0; err_ub = 0; l_u = []
    tau_pb = 0; err_pb = 0; l_p = []
    
    avrg_epot = 0; avrg_pres = 0

    for file in files:
        _, epot, pres = np.loadtxt(file, skiprows=1, unpack=True)
        
        tu, eu, su, etu = tau_ACF(epot)
        tp, ep, sp, etp = tau_ACF(pres)
        tau_u += tu; err_u += eu**2; s_u.append(su); err_tau_u += etu**2
        tau_p += tp; err_p += ep**2; s_p.append(sp); err_tau_p += etp**2
        
        tub, eub, lu = binning(epot, tu)
        tpb, epb, lp = binning(pres, tp)
        tau_ub += tub; err_ub += eub**2; l_u.append(lu)
        tau_pb += tpb; err_pb += epb**2; l_p.append(lp)
        
        avrg_epot += np.mean(epot)
        avrg_pres += np.mean(pres)

    norm = len(files)
    tau_u/=norm; tau_p/=norm
    tau_ub/=norm; tau_pb/=norm
    avrg_epot/=norm; avrg_pres/=norm
    
    err_u = np.sqrt(err_u)/norm
    err_p = np.sqrt(err_p)/norm
    err_ub = np.sqrt(err_ub)/norm
    err_pb = np.sqrt(err_pb)/norm

    err_tau_u = np.sqrt(err_tau_u)/norm
    err_tau_p = np.sqrt(err_tau_p)/norm

    eff_u = ms_time*tau_u*2
    eff_ub = ms_time*tau_ub*2
    eff_err_u = 2*err_tau_u*ms_time
    if ms_force is None:
        eff_p = ms_time*tau_p*2
        eff_pb = ms_time*tau_pb*2
        eff_err_p = 2*(ms_time)*err_tau_p
    else:
        eff_p = (ms_force+ms_time)*tau_p*2
        eff_pb = (ms_force+ms_time)*tau_pb*2
        eff_err_p = 2*(ms_force+ms_time)*err_tau_p

    print(f"\n--- {label} ({norm} seeds) ---")
    print("A    ⟨A⟩         C(s)            eff (ms)  δ⟨A⟩          Binning   eff (ms)  δ⟨A⟩")
    print(f"epot {avrg_epot:.4f}\t Smax ∈[{min(s_u)}, {max(s_u)}]: {eff_u:.4f}±{eff_err_u:.4f} ms {err_u:.4f} \t l ∈[{min(l_u)}, {max(l_u)}]: {eff_ub:.4f} ms {err_ub:.4f}")
    print(f"pres {avrg_pres:.4f}\t Smax ∈[{min(s_p)}, {max(s_p)}]: {eff_p:.4f}±{eff_err_p:.4f} ms {err_p:.4f} \t l ∈[{min(l_p)}, {max(l_p)}]: {eff_pb:.4f} ms {err_pb:.4f}")

    return tau_u, tau_p, eff_u, eff_p