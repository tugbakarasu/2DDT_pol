// Diagnostics.cpp
#include <AMReX_MultiFab.H>
#include <AMReX_Reduce.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_Math.H>
#include <AMReX_Utility.H>   // Concatenate
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>

#include "Diagnostics.H"
#include "CNS_index_macros.H"
#include "FCT_advance_box.H"   // calculatePhi, calculateYReact

using namespace amrex;
using namespace amrex::literals;

struct PatchCell {
  int  i, j;
  Real x, y;
  Real rho, T, p_state, p_eos, yF, yO, yP, ysum, prog;
};

AMREX_GPU_DEVICE AMREX_FORCE_INLINE
bool cell_is_bad(const PatchCell& c)
{
  using amrex::Math::isfinite;
  using amrex::Math::abs;
  if (!isfinite(c.rho) || !isfinite(c.T) || !isfinite(c.p_state)) return true;
  if (c.rho <= 1e-12_rt || c.T <= 1e-3_rt) return true;
  if (c.yF < -1e-12_rt || c.yF > 1.0_rt+1e-12_rt) return true;
  if (c.yO < -1e-12_rt || c.yO > 1.0_rt+1e-12_rt) return true;
  if (c.yP < -1e-12_rt || c.yP > 1.0_rt+1e-12_rt) return true;
  if (abs(c.ysum-1.0_rt) > 1.0e-5_rt) return true;
  if (abs(c.p_state - c.p_eos) > 5.0e3_rt) return true; // |dp| eþiði
  return false;
}

AMREX_GPU_DEVICE AMREX_FORCE_INLINE
bool y_out_of_bounds(const PatchCell& c)
{
  using amrex::Math::abs;
  return (c.yF<0 || c.yO<0 || c.yP<0 || c.yF>1 || c.yO>1 || c.yP>1
          || abs(c.ysum-1.0_rt) > 1.0e-5_rt);
}

// ProbParm sadece pointer olarak geliyor.
struct ProbParm;

void HealthCheckAndDumpPatchDat(const MultiFab& S,
                                Real Rsp,
                                int press_comp,   // ayrý basýnç bileþeni yoksa -1
                                int step, Real time,
                                GpuArray<Real,AMREX_SPACEDIM> prob_lo,
                                GpuArray<Real,AMREX_SPACEDIM> dx,
                                const ProbParm* d_prob_parm)
{
  // ---------- 1) Kutu genelinde “en þüpheli” merkezi seç ----------
  Real best_score = -1.0_rt;
  int  ib = 0, jb = 0, best_grid = -1;

  for (MFIter mfi(S, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
    const Box bxg = grow(mfi.validbox(), 2);     // kenarlar dâhil tara
    auto a = S.const_array(mfi);

    const int i_lo = bxg.smallEnd(0), i_hi = bxg.bigEnd(0);
    const int j_lo = bxg.smallEnd(1), j_hi = bxg.bigEnd(1);

    ReduceOps<ReduceOpMax> rops;
    ReduceData<Real,int,int> rdata(rops);
    using RTuple = decltype(rdata)::Type;

    rops.eval(bxg, rdata, [=] AMREX_GPU_DEVICE (int i,int j,int k) -> RTuple {
      using amrex::Math::abs;

      // güvenli komþu indeksleri (kenar klampleme)
      int ip = amrex::min(i_hi, i+1), im = amrex::max(i_lo, i-1);
      int jp = amrex::min(j_hi, j+1), jm = amrex::max(j_lo, j-1);

      Real rho = a(i,j,k,URHO);
      Real T   = a(i,j,k,UTEMP);
      Real pe  = rho * Rsp * T;
      Real ps  = (press_comp >= 0) ? a(i,j,k,press_comp) : pe;

      // gradyanlar (merkez fark)
      Real pe_x  = 0.5_rt*(a(ip,j ,k,URHO)*Rsp*a(ip,j ,k,UTEMP)
                         - a(im,j ,k,URHO)*Rsp*a(im,j ,k,UTEMP))/dx[0];
      Real pe_y  = 0.5_rt*(a(i ,jp,k,URHO)*Rsp*a(i ,jp,k,UTEMP)
                         - a(i ,jm,k,URHO)*Rsp*a(i ,jm,k,UTEMP))/dx[1];
      Real T_x   = 0.5_rt*(a(ip,j ,k,UTEMP) - a(im,j ,k,UTEMP))/dx[0];
      Real T_y   = 0.5_rt*(a(i ,jp,k,UTEMP) - a(i ,jm,k,UTEMP))/dx[1];
      Real rho_x = 0.5_rt*(a(ip,j ,k,URHO ) - a(im,j ,k,URHO ))/dx[0];
      Real rho_y = 0.5_rt*(a(i ,jp,k,URHO ) - a(i ,jm,k,URHO ))/dx[1];

      Real gpe  = std::sqrt(pe_x*pe_x + pe_y*pe_y);
      Real gT   = std::sqrt(T_x*T_x   + T_y*T_y);
      Real grho = std::sqrt(rho_x*rho_x + rho_y*rho_y);

      // 4-komþu ortalamasýna göre iðne/uç farký (dimensionless)
      Real Tbar = 0.25_rt*(a(im,j,k,UTEMP)+a(ip,j,k,UTEMP)+a(i,jm,k,UTEMP)+a(i,jp,k,UTEMP));
      Real Pbar = 0.25_rt*( a(im,j,k,URHO)*Rsp*a(im,j,k,UTEMP)
                          + a(ip,j,k,URHO)*Rsp*a(ip,j,k,UTEMP)
                          + a(i,jm,k,URHO)*Rsp*a(i,jm,k,UTEMP)
                          + a(i,jp,k,URHO)*Rsp*a(i,jp,k,UTEMP) );
      Real Tout = std::abs(T  - Tbar) / (std::abs(Tbar)+1e-30_rt);
      Real Pout = std::abs(pe - Pbar) / (std::abs(Pbar)+1e-30_rt);

      // ölçekte gradyan + iðne metrikleri
      Real score = gpe;
      score = amrex::max(score, 150.0_rt*gT);
      score = amrex::max(score, 5.0e4_rt*grho);
      score = amrex::max(score, 1.0e5_rt*Pout);
      score = amrex::max(score, 200.0_rt*Tout);

      // patolojiye aðýr öncelik
      bool bad = (!(rho==rho) || !(T==T) || !(ps==ps) ||
                 rho <= 0.0_rt || T <= 0.0_rt || ps < 0.0_rt);
      if (bad) score = 1.0e12_rt + score;

      Real yF = a(i,j,k,URHOY_F) / amrex::max(rho, 1.0e-99_rt);
      Real yO = a(i,j,k,URHOY_O) / amrex::max(rho, 1.0e-99_rt);
      Real yP = a(i,j,k,URHOY_P) / amrex::max(rho, 1.0e-99_rt);
      if (yF<0||yO<0||yP<0||yF>1||yO>1||yP>1) score = 1.0e9_rt + score;
      if (abs((yF+yO+yP) - 1.0_rt) > 1.0e-5_rt) score = 1.0e6_rt + score;

      return RTuple{score, i, j};
    });

    auto hv = rdata.value();
    Real sc = amrex::get<0>(hv);
    if (sc > best_score) {
      best_score = sc;
      ib = amrex::get<1>(hv);
      jb = amrex::get<2>(hv);
      best_grid = mfi.index();
    }
  }

  if (best_grid < 0) return;

  // ---------- 2) Kazanan kutudan 5×5 patch’i topla ----------
  const FArrayBox* fab_ptr = nullptr;
  Box bxg_win;
  for (MFIter mfi(S, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
    if (mfi.index() == best_grid) {
      fab_ptr = S.fabPtr(mfi);
      bxg_win = grow(mfi.validbox(), 2);
      break;
    }
  }
  if (!fab_ptr) return;

  auto a = fab_ptr->const_array();
  constexpr int PATCH_SIDE = 5;
  constexpr int PATCH_MAX  = PATCH_SIDE * PATCH_SIDE;

  Gpu::DeviceVector<PatchCell> dvec(PATCH_MAX);
  PatchCell* dptr = dvec.dataPtr();

  const int i_lo = bxg_win.smallEnd(0), i_hi = bxg_win.bigEnd(0);
  const int j_lo = bxg_win.smallEnd(1), j_hi = bxg_win.bigEnd(1);

  ParallelFor(PATCH_MAX, [=] AMREX_GPU_DEVICE (int n) noexcept {
    int di = n % PATCH_SIDE - 2;
    int dj = n / PATCH_SIDE - 2;

    int i_raw = ib + di;
    int j_raw = jb + dj;

    int i = amrex::max(i_lo, amrex::min(i_hi, i_raw));
    int j = amrex::max(j_lo, amrex::min(j_hi, j_raw));
    int k = 0;

    PatchCell c;
    c.i = i_raw; c.j = j_raw;
    c.x = prob_lo[0] + (i_raw + 0.5_rt) * dx[0];
    c.y = prob_lo[1] + (j_raw + 0.5_rt) * dx[1];

    Real rho = a(i,j,k,URHO);
    Real T   = a(i,j,k,UTEMP);
    c.rho = rho; c.T = T;

    c.yF = a(i,j,k,URHOY_F) / amrex::max(rho, 1.0e-99_rt);
    c.yO = a(i,j,k,URHOY_O) / amrex::max(rho, 1.0e-99_rt);
    c.yP = a(i,j,k,URHOY_P) / amrex::max(rho, 1.0e-99_rt);
    c.ysum = c.yF + c.yO + c.yP;

    Real phi    = calculatePhi(c.yO, c.yF, c.yP, d_prob_parm);
    Real Yreact = calculateYReact(phi, c.yO, c.yF, c.yP, d_prob_parm);
    c.prog = Yreact;

    c.p_eos   = rho * Rsp * T;
    c.p_state = (press_comp >= 0) ? a(i,j,k,press_comp) : c.p_eos;

    dptr[n] = c;
  });
  Gpu::synchronize();

  // Device -> Host
  Vector<PatchCell> h(PATCH_MAX);
  Gpu::copy(Gpu::deviceToHost, dvec.begin(), dvec.end(), h.begin());

  // ---------- 3) Patch istatistikleri & spike testleri ----------
  auto stats = [&](auto getter){
    Real mean=0, mn=1e99_rt, mx=-1e99_rt;
    for (auto& c: h){ Real v=getter(c); mean+=v; mn=std::min(mn,v); mx=std::max(mx,v); }
    mean /= Real(h.size());
    Real var=0; for (auto& c: h){ Real d=getter(c)-mean; var+=d*d; }
    Real st = std::sqrt(var / Real(std::max(1,(int)h.size()-1)));
    struct { Real mean, st, mn, mx; } S{mean,st,mn,mx}; return S;
  };

  auto Sp = stats([](auto& c){ return c.p_eos; });
  auto St = stats([](auto& c){ return c.T;     });
  auto Sr = stats([](auto& c){ return c.rho;   });

  // hassas eþikler
  constexpr Real REL  = 0.01_rt;   // %1
  constexpr Real NSTD = 0.75_rt;   // 0.75 sigma

  auto p_spike = [&](const PatchCell& c){
    bool rel = (Sp.mean>0 && c.p_eos > Sp.mean*(1+REL));
    bool sig = (Sp.st>0   && c.p_eos > Sp.mean + NSTD*Sp.st);
    return rel || sig;
  };
  auto t_spike = [&](const PatchCell& c){
    bool rel = (St.mean>0 && c.T     > St.mean*(1+REL));
    bool sig = (St.st>0   && c.T     > St.mean + NSTD*St.st);
    return rel || sig;
  };
  auto rho_spike = [&](const PatchCell& c){
    bool low  = (Sr.mean>0 && c.rho < Sr.mean*(1-REL));
    bool high = (Sr.st>0   && c.rho > Sr.mean + NSTD*Sr.st);
    return low || high;
  };

  auto reason_of = [&](const PatchCell& c, bool forced){
    using amrex::Math::isfinite; using amrex::Math::abs;
    std::string r;
    if (!isfinite(c.rho) || !isfinite(c.T) || !isfinite(c.p_state)) r += "NaN;";
    if (c.rho <= 1e-12_rt) r += "rho<=0;";
    if (c.T   <= 1e-3_rt ) r += "T<=0;";
    if (y_out_of_bounds(c)) r += "Yi_out;";
    if (abs(c.p_state - c.p_eos) > 5.0e3_rt) r += "|dp|;";
    if (p_spike(c))  r += "p_spike;";
    if (t_spike(c))  r += "T_spike;";
    if (rho_spike(c))r += "rho_spike;";
    if (forced)      r += "forced_max;";
    if (r.empty())   r = "ok";
    return r;
  };

  // ---------- 4) Yazýlacak satýrlarý seç ----------
  int wrote = 0;
  for (auto& c : h){
    bool bad   = cell_is_bad(c) || y_out_of_bounds(c);
    bool spike = p_spike(c) || t_spike(c) || rho_spike(c);
    if (bad || spike) ++wrote;
  }

  // fallback: yine de yoksa en uç T/p hücresini zorla
  bool forced = false; int forced_idx = -1;
  if (wrote == 0) {
    Real best = -1e99_rt;
    for (int n=0; n<PATCH_MAX; ++n) {
      Real zT = (St.st>0 ? (h[n].T     - St.mean)/St.st : 0.0_rt);
      Real zP = (Sp.st>0 ? (h[n].p_eos - Sp.mean)/Sp.st : 0.0_rt);
      Real met = std::max(zT, zP);
      if (met > best) { best = met; forced_idx = n; }
    }
    if (best > 1.0_rt) { wrote = 1; forced = true; } // >1? ise yaz
  }

  if (wrote == 0 && !forced) return;  // gerçekten hiçbir þey yoksa

  if (ParallelDescriptor::IOProcessor()){
    std::string fname = Concatenate("health_patch_step_", step, 6) + ".dat";
    std::ofstream f(fname, std::ios::out);

    f << "# step " << step << "  time " << std::scientific << time
      << "  center=("<<ib<<","<<jb<<")  worst="<< best_score
      << "  bx=["<<bxg_win.smallEnd(0)<<","<<bxg_win.smallEnd(1)
      << "] -> ["<<bxg_win.bigEnd(0)<<","<<bxg_win.bigEnd(1)<<"]\n";
    f << "# pmean="<<Sp.mean<<" pstd="<<Sp.st<<" pmax="<<Sp.mx
      << "  tmean="<<St.mean<<" tstd="<<St.st<<" tmax="<<St.mx
      << "  rhomean="<<Sr.mean<<" rhostd="<<Sr.st<<" rhomax="<<Sr.mx<<"\n";
    f << "# i  j   x(m)         y(m)         rho       T         p_state     p_EOS       |dp|       "
         "yF        yO        yP        Ysum      prog     reason\n";

    auto dump_row = [&](const PatchCell& c, bool forced_flag){
      f << std::setw(6)<<c.i<<" "<<std::setw(6)<<c.j<<" "
        << std::scientific << std::setprecision(8)
        << c.x<<" "<<c.y<<" "
        << c.rho<<" "<<c.T<<" "
        << c.p_state<<" "<<c.p_eos<<" "
        << amrex::Math::abs(c.p_state - c.p_eos) << " "
        << c.yF<<" "<<c.yO<<" "<<c.yP<<" "
        << c.ysum<<" "<<c.prog<<"  "
        << reason_of(c, forced_flag) << "\n";
    };

    if (forced) {
      dump_row(h[forced_idx], true);
    } else {
      for (auto& c : h){
        bool bad   = cell_is_bad(c) || y_out_of_bounds(c);
        bool spike = p_spike(c) || t_spike(c) || rho_spike(c);
        if (!(bad || spike)) continue;
        dump_row(c, false);
      }
    }

    f.close();
    amrex::Print() << "[HEALTH] wrote "
                   << (forced ? 1 : wrote)
                   << " rows (bad/spike) -> " << fname << "\n";
  }
}
