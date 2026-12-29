//g++ -std=c++17 -O2 lj.cpp -o lj
//caffeinate ./lj
#include <algorithm> // stuff like max
#include <cmath> //abs
#include <cstdio> //normal c functions like printf
#include <cstdlib> //exit(1)
#include <vector>
#include <iostream>
#include <random>
#include <ctime>
#include <string>

using Rng = std::mt19937_64;
using Vec = std::vector<double>; 
using VecInts = std::vector<int>;
constexpr double PI = 3.14159265358979323846;

struct Params {
    int cells;
    double rho;
    double T;
    double rc;
    int N;
    double L;
};

struct Fout {
    double epot;
    double vir;
};

Params make_params(int cells, double rho, double T, double rc);
Vec init_positions(const Params& params);
Fout forces(const Vec& pos, Vec& f, double L, double rc);
double pressure(double virial, const Params& params);
int metropolis_sweep(const Params& params, Vec& pos, const double dmax, double& epot, const double T, Rng& rng);
void test_different_dmax(const Params& params, const Vec& pos, const int M, const Vec dmaxs, const double epot_equil, Rng& rng);
void mc_production(const Params& params, const Vec& pos, const int M, Vec& f, const double dmax, const double epot_equil, VecInts seeds);
void test_different_dt(const Params& params, const Vec& pos, Vec& f, Vec& p, const int M, Rng& rng, const Vec& dts, const int n);
void test_different_n(const Params& params, const Vec& pos, Vec& f, Vec& p, const int M, Rng& rng, const double dt, const VecInts ns);
void hmc_production(const Params& params, const Vec& pos, Vec& f, Vec& p, const int M, const VecInts& seeds, const double dt, const int n);
void gr_accumulate_histogram(const Params& params, const Vec& pos, VecInts& histogram, const double dr);

int main(int argc, char * argv[]) {
    std::clock_t main_start = std::clock();
    if (argc < 2) {
        std::printf("Usage: %s <tune_mc|tune_hmc|tune_n|production|all>\n", argv[0]);
        return 1;
    }
    const std::string stage = argv[1];
    const bool known = stage == "tune_mc" || stage == "tune_hmc" || stage == "tune_n" || stage == "production" || stage == "all";

        if (!known) {
        std::printf("Unknown stage '%s'. Use tune_mc, tune_hmc, tune_n, production or all.\n", stage.c_str());
        return 1;
    }
    auto run = [&](const char* name){return stage == "all" || stage == name;};
    const int cells = 5;
    //const double rho = 0.799, temp= 0.835, rc = 3;
    const double rho = 0.83, temp = 0.71, rc = 3;
    const Params params = make_params(cells,rho,temp,rc);

    Vec pos = init_positions(params);
    Vec f;
    Vec p(3*params.N,0);
    const Fout fout = forces(pos, f, params.L, params.rc);
    
    const int M_tau = 10000;
    const int M_acc = 500;
    double epot_mc = fout.epot;
    const double dmax = 0.25; // maximum displacement selected from python analysis
    const double dt = 0.014; // trajectory step length selected from python analysis
    const int n = 10; // trajectory length selected from python analysis
    
    Rng rng_prep(12345);

    //---------------Prepare System---------------------
    // TODO: could add a function to save a state as initization state to start the program from and if no such file exists, then prep system
    const int M_melt=500; const int M_equil=500; const double T_melt=2;

    std::FILE *file_equil = fopen("equilibration.dat", "w");
    if (file_equil == NULL){
        std::printf("Error opening file\n");
        return 1;
    }
    std::fprintf(file_equil, "#Melting iterations: %d, Melting temp: %.2f, Equilibration iterations: %d, Equilibration temp: %.2f\n",M_melt, T_melt, M_equil, params.T);
    std::fprintf(file_equil, "#SWEEP\tEPOT\t\tPRES\n");

    std::printf("Meltning...\n");
    Params params_melt = params; params_melt.T=T_melt;
    for (int sweep=0; sweep<M_melt; sweep++) {
        metropolis_sweep(params_melt, pos, dmax, epot_mc, T_melt, rng_prep);
        Fout out_melt = forces(pos, f, params.L, params_melt.rc);
        std::fprintf(file_equil, "%d\t%.6f\t%.6f\n", sweep+1, out_melt.epot/params_melt.N, pressure(out_melt.vir, params_melt));
    }

    std::printf("Equilibrating...\n");
    Fout out_equil;
    for (int sweep=M_melt; sweep<M_equil+M_melt; sweep++) {
        metropolis_sweep(params, pos, dmax, epot_mc, params.T, rng_prep);
        out_equil = forces(pos, f, params.L, params.rc);
        std::fprintf(file_equil, "%d\t%.6f\t%.6f\n", sweep+1, out_equil.epot/params.N, pressure(out_equil.vir, params));
    }
    std::fclose(file_equil);
    
    //---------------Metropolis Tuning-------------------
    if (run("tune_mc")) {
        const Vec dmaxs{0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95};
        Rng rng1(111);
        test_different_dmax(params, pos, M_acc, dmaxs, out_equil.epot, rng1);
    }
    //---------------HMC Tuning--------------------------
    if (run("tune_hmc")) {
        Vec dts{0.02, 0.018, 0.016, 0.014, 0.012, 0.01, 0.008, 0.006, 0.004, 0.002};//dts{0.02, 0.0175, 0.015, 0.0125, 0.01, 0.0075, 0.005, 0.0025};
        int n_tune = 20;
        Rng rng2(222);
        test_different_dt(params, pos, f, p, M_acc, rng2, dts, n_tune);
    }
    if (run("tune_n")) {
        const std::vector<int> ns{5,6,7,8,9,10,11,12,13,14,15,20,40};
        Rng rng3(333);
        test_different_n(params, pos, f, p, M_tau, rng3, dt, ns);
    }
    //---------------Production---------------------------
    if (run("production")) {
        const std::vector<int> seeds{0,1,2,3,4,5,6,7,8,9};
        mc_production(params, pos, M_tau, f, dmax, out_equil.epot, seeds);
        hmc_production(params, pos, f, p, M_tau, seeds, dt, n);
    }
    //---------------------------------------------------
    std::clock_t main_end = std::clock();
    std::printf("Time to run program: %.3f", double(main_end-main_start)/CLOCKS_PER_SEC);
}

Params make_params(int cells, double rho, double T, double rc) {
    Params P;
    P.cells = cells;
    P.rho = rho;
    P.T = T;
    P.rc = rc;
    P.N = 4*cells*cells*cells;
    P.L = std::cbrt(P.N/rho);
    if (P.L < 2*rc){
        std::fprintf(stderr, "Box too small/cutoff too large: L = %.3f < 2*rc = %.3f\n", P.L, 2 * rc);
        std::exit(1);
    }
    return P;
} 

///fcc
Vec init_positions(const Params& P) {
    Vec pos(3 * P.N);
    const double a = P.L / P.cells;
    const double basis[4][3] = {{0, 0, 0}, {0.5, 0.5, 0}, {0.5, 0, 0.5}, {0, 0.5, 0.5}};
    int k = 0; 
    for (int x=0; x<P.cells; x++)
        for (int y=0; y<P.cells; y++)
            for (int z=0; z<P.cells; z++)
                for (int b=0; b<4; b++) {
                    pos[3*k] = (x + basis[b][0])*a;
                    pos[3*k + 1] = (y + basis[b][1])*a;
                    pos[3*k + 2] = (z + basis[b][2])*a;
                    k++;
                }
    return pos;
}

///Returns energy and virial and updates the particles forces
Fout forces(const Vec& pos, Vec& f, double L, double rc) {
    int N = (int)(pos.size()/3);
    f.assign(3*N, 0.0); 
    double epot = 0, virial = 0;
    double rc2 = rc * rc;
    double invL = 1/L;
    for (int i=0; i<N-1; i++) { //calculating all N(N-1)/2 ~O(N^2) nearest image distances since N is small
        for (int j=i+1; j<N; j++) {

            double dx = pos[3*i] - pos[3*j];
            double dy = pos[3*i + 1] - pos[3*j + 1];
            double dz = pos[3*i + 2] - pos[3*j + 2];
            dx -= L*std::round(dx*invL);
            dy -= L*std::round(dy*invL);
            dz -= L*std::round(dz*invL);

            double r2 = dx*dx + dy*dy + dz*dz;
            if (r2 < rc2){
                double term2 = 1/r2;
                double term6 = term2*term2*term2;
                double term12 = term6*term6;
                epot += 4*(term12 - term6);
                double fr = 24*term2*(2*term12 - term6); //fr=force/r
                virial += fr*r2; //w=force*r
                f[3*i] += fr*dx;
                f[3*i + 1] += fr*dy;
                f[3*i + 2] += fr*dz;
                f[3*j] -= fr*dx; //NIII: +force on i is -force on j
                f[3*j + 1] -= fr*dy;
                f[3*j + 2] -= fr*dz;
            }
        }
    }
    return {epot, virial};
}

/// returns pressure: P = P_kin + P_vir + P_corr (eq. 2, 3 & 5b)
double pressure(double virial, const Params& p) {
    double V = p.L*p.L*p.L;
    double pkin = p.N*p.T/V;
    double pvir = virial/3/V;
    double pcorr = -16*PI*p.rho*p.rho/(3*p.rc*p.rc*p.rc); //ignored the first term as in the lab
    return pkin+pvir+pcorr;
}

//----------- Rabdom number generators -----
void generateMomenta(Rng& rng, double mu, double sigma, Vec&p){
    std::normal_distribution<double> distr(mu, sigma);
    for (double&x : p) x=distr(rng);
}
double rndDouble(Rng& rng, double size=1){ 
    std::uniform_real_distribution<double> distr(0,size);
    return distr(rng);
}
int rndInt(Rng& rng, int size){
    std::uniform_int_distribution<int> distr(0,size);
    return distr(rng);
}

//----------- MC implementation ------------
double energy_particle(int i, const Vec& pos, const Params& params){
    double u = 0, rc2 = params.rc*params.rc;
    double inv_L = 1/params.L;
    for (int j=0; j<params.N; j++) {
        if (j == i) continue;
        double dx = pos[3*i] - pos[3*j];
        double dy = pos[3*i + 1] - pos[3*j + 1];
        double dz = pos[3*i + 2] - pos[3*j + 2];
        dx -= params.L*std::round(dx*inv_L);
        dy -= params.L*std::round(dy*inv_L);
        dz -= params.L*std::round(dz*inv_L);

        double r2 = dx*dx + dy*dy + dz*dz;
        if (r2 < rc2){
            double r6 = r2*r2*r2, r12 = r6*r6;
            u += 4*(1/r12-1/r6);
        }
    }
    return u;
}

/// Updates potential energy and positions and returns #accepted steps
int metropolis_sweep(const Params& params, Vec& pos, const double dmax, double& epot, const double T, Rng& rng){
    int accepted = 0;
    double beta=1/T;

    for (int step=0; step<params.N; step++){
        int i = rndInt(rng, params.N-1);
        double u = energy_particle(i, pos, params);
        double dx = rndDouble(rng); double dy = rndDouble(rng); double dz = rndDouble(rng);
        double x = pos[3*i], y = pos[3*i + 1], z = pos[3*i + 2];

        pos[3*i] += dmax*(dx-0.5);
        pos[3*i + 1] += dmax*(dy-0.5); 
        pos[3*i + 2] += dmax*(dz-0.5);     

        double u_trial = energy_particle(i, pos, params);
        double du = u_trial - u;

        if (du<0 || exp(-du*beta)>rndDouble(rng)){
            epot += du;
            accepted++;
        } else {
            pos[3*i] = x; pos[3*i + 1] = y; pos[3*i + 2] = z;
        }
    }

    return accepted;
}

void test_different_dmax(const Params& params, const Vec& pos, const int M, const Vec dmaxs, const double epot_equil, Rng& rng){
    std::string str = "mc_acceptance_dmax.csv";
    std::FILE *file = fopen(str.c_str(), "w");
    if (file == NULL){
        std::printf("Error opening file\n");
        std::exit(1);
    }
    std::fprintf(file,"dmax,acceptance,trials\n");
    std::printf("Testing different dmax for MC\n");
    std::printf("dmax  Acceptance\n");

    double per_trial = 1.0/(params.N*M);
    for (double dmax: dmaxs){

        int accepted = 0;
        Fout fout;
        Vec pos_mc = pos;
        fout.epot = epot_equil;

        for (int sweep=0; sweep<M; sweep++){
            accepted += metropolis_sweep(params, pos_mc, dmax, fout.epot, params.T, rng);
        }
        double acc = accepted*per_trial;
        std::fprintf(file, "%.6f,%.6f,%d\n", dmax, acc, M*params.N);
        std::printf("%.2f  %.4f\n", dmax, acc);
    }
    std::fclose(file);
}

//make MC inputs struct, takes pos, f, params, epot_equil
void mc_production(const Params& params, const Vec& pos, const int M, Vec& f, const double dmax, const double epot_equil, VecInts seeds){
    std::FILE *sum_mc = fopen("summary_mc.csv", "w");
    std::fprintf(sum_mc, "seed,M,acc,ms_sweep,ms_force\n");

    const double dr = 0.02;
    VecInts histogram((int)std::floor(params.L/(2*dr)), 0);
    int n_configs = 0;

    for (int seed: seeds){
        std::string str = "mc_seed_"+std::to_string(seed)+".dat";
        std::FILE *file = fopen(str.c_str(), "w");
        if (file == NULL){
            std::printf("Error opening file\n");
            std::exit(1);
        }

        Rng rng(seed);
        int accepted = 0;
        Fout fout_metro;
        Vec pos_mc = pos;
        double t_epot = 0;
        double t_forces = 0;
        fout_metro.epot = epot_equil;

        std::fprintf(file, "SWEEP\tEPOT\t\tPRES\n");
        for (int sweep=0; sweep<M; sweep++){

            std::clock_t c_mc1 = std::clock();
            accepted += metropolis_sweep(params, pos_mc, dmax, fout_metro.epot, params.T, rng);
            std::clock_t c_mc2 = std::clock();
            fout_metro = forces(pos_mc, f, params.L, params.rc);
            std::clock_t c_mc3 = std::clock();
            t_epot += double(c_mc2 - c_mc1)/CLOCKS_PER_SEC;
            t_forces += double(c_mc3 - c_mc2)/CLOCKS_PER_SEC;

            double pres = pressure(fout_metro.vir, params);

            if ((sweep+1) % 100 == 0) { gr_accumulate_histogram(params, pos_mc, histogram, dr); n_configs++; }

            std::fprintf(file, "%d\t%.6f\t%.6f\n", sweep+1, fout_metro.epot/params.N, pres);
        }
        std::FILE *fg = fopen("gr_mc.dat", "w");
        std::fprintf(fg, "# n_configs %d dr %.4f N %d rho %.4f\n", n_configs, dr, params.N, params.rho);
        std::fprintf(fg, "r_lo,count\n");
        for (size_t k=0; k<histogram.size(); k++) std::fprintf(fg, "%.4f,%d\n", k*dr, histogram[k]);
        std::fclose(fg);

        std::fclose(file);
        std::fprintf(sum_mc, "%d,%d,%.4f,%.4f,%.4f\n", seed, M, (double)accepted/params.N/M, 1000*t_epot/M, 1000*t_forces/M);
        std::fflush(sum_mc);
        std::printf("Acceptance: %.4f\n", (double)accepted/params.N/M);
        std::printf("MC Epot time: %.3fs, time per iteration: %.3fms\n",t_epot, 1000*t_epot/M);
        std::printf("MC Force time: %.3fs, time per iteration: %.3fms\n",t_forces, 1000*t_forces/M);

    }
    fclose(sum_mc);
}

//------------------HMC-------------------------
Fout verlet(Vec& pos, Vec& p, Vec& f, const Params& params, double dt, int n) {
    Fout out{0, 0};
    for (int k=0; k<n; k++){
        for(int i=0; i<params.N*3; i++){
            p[i] += 0.5*dt*f[i];
            pos[i] += dt*p[i];
        }
        out = forces(pos, f, params.L, params.rc);
        for(int i=0; i<params.N*3; i++) p[i] += 0.5*dt*f[i];
    }
    return out;
}

/// Updates current potential energy and virial, forces, momenta and positions and returns if the step was accepted
bool hmc_step(const double T, const double dt, const int n_steps, Vec& f, Vec& pos, Vec& p, Fout& cur, const Params& params, Rng& rng){
    generateMomenta(rng, 0, std::sqrt(T), p); 
    double beta = 1/T;
    Vec pos_old = pos, f_old = f;

    double ekin_old = 0; 
    for (double pi: p) ekin_old += pi*pi; ekin_old *= 0.5;
    double etot_old = cur.epot + ekin_old;

    Fout out = verlet(pos, p, f, params, dt, n_steps);

    double ekin_new = 0; 
    for (double pi: p) ekin_new += pi*pi; ekin_new *= 0.5;
    double dEtot = (out.epot + ekin_new) - etot_old;

    if (dEtot<0 || std::exp(-dEtot*beta)>rndDouble(rng)){ 
        cur = out; 
        return true; 
    }
    pos = pos_old; f = f_old;
    return false;
}

void test_different_dt(const Params& params, const Vec& pos, Vec& f, Vec& p, const int M, Rng& rng, const Vec& dts, const int n){
    std::string str = "hmc_acceptance_dt.csv";
    std::FILE *file = fopen(str.c_str(), "w");
    if (file == NULL){
        std::printf("Error opening file\n");
        std::exit(1);
    }
    std::fprintf(file,"dt,acceptance,trials\n");
    std::printf("Testing different dt for HMC\n");
    
    Fout fout_hmc = forces(pos, f, params.L, params.rc);
    std::printf("dt     Acceptance\n");

    double per_trial = 1.0/M;
    for (double dt: dts){
        Vec pos_tune = pos;
        Vec f_tune = f;
        Fout fout_tune = fout_hmc;

        int accepted = 0;
        
        for (int sweep=0; sweep<M; sweep++){
            accepted += hmc_step(params.T, dt, n, f_tune, pos_tune, p, fout_tune, params, rng);
        }
        double acc=accepted*per_trial;
        std::printf("%.4f %.4f\n",dt, acc);
        std::fprintf(file,"%.6f,%.6f,%d\n",dt, acc, M);
    }
    std::fclose(file);
}
    
void test_different_n(const Params& params, const Vec& pos, Vec& f, Vec& p, const int M, Rng& rng, const double dt, const VecInts ns){
    std::FILE *sum_hmc = fopen("summary_hmc_t_over_n.csv", "w");
    std::fprintf(sum_hmc, "n,M,acc,ms_traj\n");
    
    for (int n: ns){
        std::string str = "hmc_n_"+std::to_string(n)+".dat";
        std::FILE *hmc_file = fopen(str.c_str(), "w");

        if (hmc_file == NULL){
            std::printf("Error opening file\n");
            std::exit(1);
        }
        Vec pos_hmc = pos;
        Fout fout_hmc = forces(pos_hmc, f, params.L, params.rc);
        int accepted = 0;
        double t_hmc = 0;
        
        std::fprintf(hmc_file, "SWEEP\tEPOT\t\tPRES\n");
        for (int sweep=0; sweep<M; sweep++){

            std::clock_t c_hmc1 = std::clock(); 
            accepted += hmc_step(params.T, dt, n, f, pos_hmc, p, fout_hmc, params, rng);
            std::clock_t c_hmc2 = std::clock();
            t_hmc += double(c_hmc2 - c_hmc1)/CLOCKS_PER_SEC;

            double pres = pressure(fout_hmc.vir, params);

            std::fprintf(hmc_file, "%d\t%.6f\t%.6f\n", sweep+1, fout_hmc.epot/params.N, pres);
        }
        std::fclose(hmc_file);
        std::fprintf(sum_hmc, "%d,%d,%.4f,%.4f\n", n, M, (double)accepted/M, 1000*t_hmc/M);
        std::fflush(sum_hmc);
        std::printf("Acceptance: %.4f\n",(double)accepted/M);
        std::printf("HMC time: %.3fs, time per iteration: %.3fms\n",t_hmc, 1000*t_hmc/M);
    }
    std::fclose(sum_hmc);
}

void hmc_production(const Params& params, const Vec& pos, Vec& f, Vec& p, const int M, const VecInts& seeds, const double dt, const int n){
    //---------------HMC Production--------------------
    std::FILE *sum_hmc = fopen("summary_hmc.csv", "w");
    std::fprintf(sum_hmc, "seed,n,M,acc,ms_traj\n");

    const double dr = 0.02; 
    VecInts histogram((int)std::floor(params.L/(2*dr)), 0);
    int n_configs = 0;

    for (int seed: seeds){
        std::string str = "hmc_seed_"+std::to_string(seed)+".dat";
        std::FILE *hmc_file = fopen(str.c_str(), "w");

        if (hmc_file == NULL){
            std::printf("Error opening file\n");
            std::exit(1);
        }
        Rng rng(seed);
        Vec pos_hmc = pos;
        Fout fout_hmc = forces(pos_hmc, f, params.L, params.rc);
        int accepted = 0;
        double t_hmc = 0;

        
        std::fprintf(hmc_file, "SWEEP\tEPOT\t\tPRES\n");
        for (int sweep=0; sweep<M; sweep++){

            std::clock_t c_hmc1 = std::clock(); 
            accepted += hmc_step(params.T, dt, n, f, pos_hmc, p, fout_hmc, params, rng);
            std::clock_t c_hmc2 = std::clock();
            t_hmc += double(c_hmc2 - c_hmc1)/CLOCKS_PER_SEC;

            double pres = pressure(fout_hmc.vir, params);
            
            if (((sweep+1) % 100)==0) { gr_accumulate_histogram(params, pos_hmc, histogram, dr); n_configs++; }

            std::fprintf(hmc_file, "%d\t%.6f\t%.6f\n", sweep+1, fout_hmc.epot/params.N, pres);
        }
        std::FILE *fg = fopen("gr_hmc.dat", "w");
        std::fprintf(fg, "# n_configs %d dr %.4f N %d rho %.4f\n", n_configs, dr, params.N, params.rho);
        std::fprintf(fg, "r_lo,count\n");
        for (size_t k=0; k<histogram.size(); k++) std::fprintf(fg, "%.4f,%d\n", k*dr, histogram[k]);
        std::fclose(fg);

        std::fclose(hmc_file);
        std::fprintf(sum_hmc, "%d,%d,%d,%.4f,%.4f\n", seed, n, M, (double)accepted/M, 1000*t_hmc/M);
        std::fflush(sum_hmc);
        std::printf("Acceptance: %.4f\n",(double)accepted/M);
        std::printf("HMC time: %.3fs, time per iteration: %.3fms\n",t_hmc, 1000*t_hmc/M);  
    }
}

//------------g(r)------------
//(Allen & Tildesley Code 8.1, but only histogram part, normalization is done in python)
void gr_accumulate_histogram(const Params& params, const Vec& pos, VecInts& histogram, const double dr){
    double inv_dr = 1.0/dr;
    
    const int nk = histogram.size();
    const double L = params.L;
    const double L_inverse = 1.0/L;
    for (int i=0; i<params.N-1; i++){
        for (int j=i+1; j<params.N; j++){
            double dx = pos[3*i] - pos[3*j];
            double dy = pos[3*i + 1] - pos[3*j + 1];
            double dz = pos[3*i + 2] - pos[3*j + 2];
            dx -= L*std::round(dx*L_inverse);
            dy -= L*std::round(dy*L_inverse);
            dz -= L*std::round(dz*L_inverse);

            double r2 = dx*dx + dy*dy +dz*dz;
            int k = floor(std::sqrt(r2)*inv_dr);
            if (k < nk) histogram[k] +=2;
        }
    }   
}