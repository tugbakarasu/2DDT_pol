#ifndef CNS_PROB_H_
#define CNS_PROB_H_

#include <AMReX_Geometry.H>
#include <AMReX_FArrayBox.H>

#include <AMReX_TagBox.H>
#include <AMReX_EBFArrayBox.H>

#include <AMReX_PROB_AMR_F.H>
#include <AMReX_ParmParse.H>

#include <AMReX_EB2.H>
#include <AMReX_EB2_IF.H>

#include "CNS_index_macros.H"
#include "CNS_parm.H"
#include "CNS.H"
#include "cns_prob_parm.H"
#include "FCT_advance_box.H"

#include <cmath>
#include <algorithm>

#define PI 3.141592653589793238
#define PREATM 101325

using namespace amrex;

AMREX_GPU_DEVICE
inline
void
cns_initdata (int i, int j, int k, amrex::Array4<amrex::Real> const& state,
              amrex::GeometryData const& geomdata, Parm const& parm, ProbParm const& prob_parm)
{
    using amrex::Real;

    const Real* prob_lo = geomdata.ProbLo();
    const Real* prob_hi = geomdata.ProbHi();
    const Real* dx = geomdata.CellSize();

    Real x = prob_lo[0] + (i+Real(0.5))*dx[0];
    Real y = prob_lo[1] + (j+Real(0.5))*dx[1];
    Real ly = prob_hi[1] - prob_lo[1];
    Real angle = atan( (y - prob_hi[1]) / x );

    Real rad = (x-prob_parm.xcm)*(x-prob_parm.xcm) + (y - prob_parm.ycm)*(y - prob_parm.ycm) 
             - prob_parm.radhitemp*prob_parm.radhitemp;

    Real r = std::sqrt((x-prob_parm.xcm)*(x-prob_parm.xcm) + (y - prob_parm.ycm)*(y - prob_parm.ycm)); 

    Real thetac = Real(1.0) - (Real(1.0) / prob_parm.beta);

    Real rhot = 0.0, uxt = 0.0, uyt = 0.0, theta = 0.0;    
    Real Y_f, Y_ox, Y_p;

    if(r - prob_parm.radhitemp >= 0.0){
        // FRESH GASES (PREHEAT ZONE)
        theta = (prob_parm.init_blast == 1) ? Real(0.0) :
                  thetac * std::exp( -(r-prob_parm.radhitemp) / prob_parm.xft );

        state(i,j,k,UTEMP) = prob_parm.T0 + theta * ( prob_parm.Tad - prob_parm.T0 );
        rhot       = prob_parm.p0 / (parm.Rsp * state(i,j,k,UTEMP)); 

        Y_f  = prob_parm.rich_Yf;
        Y_ox = prob_parm.rich_Yox;
        Y_p  = prob_parm.rich_Yp;

    }else{
        // BURNT GASES (REACTION ZONE)
        Real rr = prob_parm.beta * (prob_parm.beta - Real(1.0)) * prob_parm.sl / prob_parm.xft;
        Real gamma  = ( Real(0.5) / prob_parm.xft ) 
                    * ( Real(1.) - std::sqrt(1. + (Real(4.)*rr*prob_parm.xft/prob_parm.sl)) );

        theta = (prob_parm.init_blast == 1) ? Real(1.0) :
                 Real(1.) - ( (Real(1.) - thetac) * std::exp(-gamma * (r - prob_parm.radhitemp)) );

        state(i,j,k,UTEMP) = prob_parm.T0 + theta * ( prob_parm.Tad - prob_parm.T0 );
        rhot = prob_parm.p0 / (parm.Rsp * state(i,j,k,UTEMP)); 
        Y_f  = 0.0;
        Y_ox = 0.0;
        Y_p  = 1.0 - Y_f - Y_ox;
    }

    if (amrex::Gpu::isnan(rhot)) {
        amrex::Print() << "WARNING: NaN rhot at i=" << i << " j=" << j 
                       << " x=" << x << " y=" << y
                       << " r=" << r << " theta=" << theta << "\n";
    }

    
    // umod : velocity in lab frame of reference
    if(prob_parm.init_blast == 0){

        Real umod  = prob_parm.sl * (Real(1.) - (prob_parm.rho0 / rhot) );
        uxt = umod * cos(angle); 
        uyt = umod * sin(angle);

        if (amrex::Gpu::isnan(umod) || std::abs(umod) > 1.e+5) {
            amrex::Print() << "WARNING: umod out of range at i=" << i << " j=" << j 
                           << " umod=" << umod << " rho0=" << prob_parm.rho0 << " rhot=" << rhot << "\n";
        }
    }else{

        uxt = 0.0; uyt = 0.0; 
    }

    if (Y_f < 0.0 || Y_ox < 0.0 || Y_p < 0.0) {
        amrex::Print() << "WARNING: Negative species at i=" << i << " j=" << j
                       << " Y_f=" << Y_f << " Y_ox=" << Y_ox << " Y_p=" << Y_p << "\n";
    }
   
    Real phi = 1.0;
    Real Y_react = 1.0;

    Real pre_exp_tmp, Ea_nd_tmp, q_nd_tmp, kappa_0_tmp;
    Parm::Calculate_CDM_Parameters(phi,
                                   Y_react,
                                   pre_exp_tmp,       
                                   Ea_nd_tmp,
                                   q_nd_tmp,
                                   kappa_0_tmp,
                                   prob_parm.phi_min,
                                   prob_parm.phi_max,
                                   prob_parm.penalty_slope
    );

    pre_exp_tmp *= 1.e-3;

    Real q_dim  = q_nd_tmp  * parm.Rsp * prob_parm.T0;
    Real Ea_dim = Ea_nd_tmp * parm.Ru  * prob_parm.T0;
    
    state(i,j,k,URHO ) = rhot;
    state(i,j,k,UMX  ) = rhot * uxt;
    state(i,j,k,UMY  ) = rhot * uyt;
    state(i,j,k,URHOY_F) = rhot * Y_f;
    state(i,j,k,URHOY_O) = rhot * Y_ox;
    state(i,j,k,URHOY_P) = rhot * Y_p;
    
    Real et =  prob_parm.p0/(parm.eos_gamma-Real(1.0));
    Real kineng = Real(0.5) * rhot * (uxt*uxt + uyt*uyt);
    state(i,j,k,UEINT) = et;
    state(i,j,k,UEDEN) = et + kineng;
    state(i,j,k,SFOIL) = prob_parm.p0;
}


AMREX_GPU_HOST
AMREX_FORCE_INLINE
void
init_probparams (amrex::GeometryData const& geomdata, Parm const& parm, ProbParm& prob_parm, ProbParm& dprob_parm)
{
    using amrex::Real;
    Real phi_ref = 1.0;

    Real Y_f_ref = prob_parm.rich_Yf;  
    Real Y_ox_ref = prob_parm.rich_Yox;
    Real Y_p_ref  = 1.0 - Y_f_ref - Y_ox_ref;

    Real Y_react_ref = calculateYReact(phi_ref, Y_ox_ref, Y_f_ref, Y_p_ref, &prob_parm);

    Real pre_exp_tmp, Ea_nd_tmp, q_nd_tmp, kappa_0_tmp;
    Parm::Calculate_CDM_Parameters(phi_ref,
                                   Y_react_ref,
                                   pre_exp_tmp,       
                                   Ea_nd_tmp,
                                   q_nd_tmp,
                                   kappa_0_tmp,
                                   prob_parm.phi_min,
                                   prob_parm.phi_max,
                                   prob_parm.penalty_slope);

    Real q_dim_phi  = q_nd_tmp  * parm.Rsp * prob_parm.T0;  
    Real Ea_dim_phi = Ea_nd_tmp * parm.Ru  * prob_parm.T0;  


    prob_parm.rho0 = prob_parm.p0 / (parm.Rsp * prob_parm.T0);
    Real a0 = std::sqrt(parm.eos_gamma * parm.Rsp * prob_parm.T0);
    
    Real t1 = Real(0.5) * q_dim_phi * prob_parm.rho0 * (parm.eos_gamma*parm.eos_gamma-1.0) 
            / (prob_parm.p0 * parm.eos_gamma);

    prob_parm.Dcj = a0 * (std::sqrt(1.+t1) + std::sqrt(t1));
    prob_parm.Mcj = prob_parm.Dcj / a0;                                                                                             

    Real od = std::sqrt(prob_parm.od_factor);
    Real mach = od * prob_parm.Mcj;

    Real eta = 1.0 / (mach * mach);

    Real dvnd0 = (parm.eos_gamma+1.0) / (parm.eos_gamma - 1.0 + 2.0*eta);
    prob_parm.rhovn = prob_parm.rho0 * dvnd0;
    
    Real pvnp0 = 1. + (((2.0*parm.eos_gamma)/(parm.eos_gamma+1.0))*((1.0/eta) - 1.0));
    prob_parm.pvn = prob_parm.p0 * pvnp0;

    prob_parm.Tvn = prob_parm.pvn / (parm.Rsp * prob_parm.rhovn);

    Real u0 = prob_parm.Mobj * a0;
    prob_parm.upvn = (od * prob_parm.Dcj * (1. - (1.0/dvnd0))) + (u0 / dvnd0);
    prob_parm.uwvn = (od*prob_parm.Dcj) - prob_parm.upvn;

    const Real* prob_lo = geomdata.ProbLo();
    const Real* prob_hi = geomdata.ProbHi();
    const Real* dx      = geomdata.CellSize();

    Real d0d1 = (Real(1.0) + (parm.eos_gamma*mach*mach)) / ((parm.eos_gamma + Real(1.0))*(mach*mach));
    prob_parm.rhocj = prob_parm.rho0 / d0d1;

    Real p1p0 = (Real(1.0) + (parm.eos_gamma*mach*mach)) / (parm.eos_gamma + Real(1.0));
    prob_parm.pcj = prob_parm.p0 * p1p0;

    prob_parm.Tad   = prob_parm.T0 + (q_dim_phi / parm.cp);
    prob_parm.alpha = (prob_parm.Tad - prob_parm.T0) / prob_parm.Tad;
    prob_parm.beta  = prob_parm.alpha * (Ea_dim_phi / parm.Ru) / prob_parm.Tad;

    dprob_parm.Tad   = prob_parm.Tad; 
    dprob_parm.alpha = prob_parm.alpha;  
    dprob_parm.beta  = prob_parm.beta;

    prob_parm.Tcj = prob_parm.pcj / (parm.Rsp * prob_parm.rhocj);
    prob_parm.upcj = od * prob_parm.Dcj * (1. - d0d1) + (d0d1 * u0);

    prob_parm.shloc = 0.0; prob_parm.flameloc = 0.0;
    dprob_parm.shloc = 0.0; dprob_parm.flameloc = 0.0;
}

AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
void
cns_probspecific_bc(
  const amrex::Real x[AMREX_SPACEDIM],
  const amrex::Real s_int[NGROW][NUM_STATE],
  amrex::Real s_ext[NUM_STATE],
  const int idir,
  const int i,
  const int j,
#if AMREX_SPACEDIM==3
  const int k,
#endif
  const int sgn,
  const amrex::Real time,
  amrex::GeometryData const& geomdata,
  ProbParm const& prob_parm,
  Parm const& parm,
  amrex::Array4<amrex::Real> const& dat)
{  
}

AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
void
cns_tag_probspecific(int i, int j, int k, amrex::Array4<char> const& tag, 
                    amrex::Array4<amrex::Real > const& sarr, 
                    amrex::GeometryData const& geomdata, 
                    char tagval, 
                    amrex::Array4<amrex::EBCellFlag const> const& flag,
                    Parm const& parm, ProbParm const& prob_parm, amrex::Real time,
                    int level)
{
    using amrex::Real;

    if(flag(i,j,k).isRegular() && flag(i+1,j,k).isRegular() && flag(i-1,j,k).isRegular() && level < prob_parm.refuptolev) {

        const Real* prob_lo = geomdata.ProbLo();
        const Real* dx      = geomdata.CellSize();
        Real x = prob_lo[0] + (i+Real(0.5))*dx[0];

        Real axY_f = 0.0, axY_o = 0.0, axY_p = 0.0, axT = 0.0, axP = 0.0;

        for (int d = -1; d <= 1; d += 2) {
            if (flag(i+d, j, k).isConnected(d, 0, 0) && sarr(i+d, j, k, URHO) > 1.0e-12 && sarr(i, j, k, URHO) > 1.0e-12) {
                axY_f = amrex::max(axY_f, amrex::Math::abs((sarr(i+d, j, k, URHOY_F) / sarr(i+d, j, k, URHO)) 
                                                          - (sarr(i, j, k, URHOY_F) / sarr(i, j, k, URHO))));
                axY_o = amrex::max(axY_o, amrex::Math::abs((sarr(i+d, j, k, URHOY_O) / sarr(i+d, j, k, URHO)) 
                                                          - (sarr(i, j, k, URHOY_O) / sarr(i, j, k, URHO))));
                axY_p = amrex::max(axY_p, amrex::Math::abs((sarr(i+d, j, k, URHOY_P) / sarr(i+d, j, k, URHO)) 
                                                          - (sarr(i, j, k, URHOY_P) / sarr(i, j, k, URHO))));
                axT = amrex::max(axT, amrex::Math::abs(sarr(i+d, j, k, UTEMP) - sarr(i, j, k, UTEMP)));
                axP = amrex::max(axP, (parm.eos_gamma - 1.0) * amrex::Math::abs(sarr(i+d, j, k, UEINT) - sarr(i, j, k, UEINT)));
            }
        }

        Real gymag = std::sqrt(axY_f * axY_f + axY_o * axY_o + axY_p * axY_p);
        Real gTmag = std::sqrt(axT * axT);
        Real gPmag = std::sqrt(axP * axP);

        Real minloc = prob_parm.flameloc - prob_parm.xreflo;
        Real maxloc = prob_parm.flameloc + prob_parm.xrefhi;

        if (!flag(i, j, k).isCovered()) {
            if (gymag >= prob_parm.deltaY || gTmag >= prob_parm.deltaT || gPmag >= prob_parm.deltaP * PREATM
                || (x >= minloc && x <= maxloc)) {
                tag(i, j, k) = tagval;
            }
        }
    }
}

AMREX_GPU_DEVICE AMREX_FORCE_INLINE
amrex::Real get_shock_location (int i, int j, int k, 
    amrex::GeometryData const& geomdata, 
    amrex::Array4<Real const> const& state,
    Parm const& parm) noexcept      
{
    Real shloc = geomdata.ProbLo(0);
    Real pressure = (parm.eos_gamma - 1.0) * state(i, j, k, UEINT);

    // Shock location is the largest x where pressure is greater than threshold
    if (pressure > 1.5 * PREATM) {
        shloc = geomdata.ProbLo(0) + (i + 0.5) * geomdata.CellSize(0);
        
    }
    return shloc;
}

AMREX_GPU_DEVICE AMREX_FORCE_INLINE
amrex::Real get_flame_location (int i, int j, int k, 
    amrex::GeometryData const& geomdata, 
    amrex::Array4<amrex::Real const> const& state,
    Parm const& parm,
    const ProbParm* prob_parm) noexcept      
{
    using amrex::Real; 
    Real flamelocate = geomdata.ProbLo(0);  
    
    const Real rho = state(i,j,k,URHO);
    if (rho <= 1e-20 || !amrex::Math::isfinite(rho)) {
        return flamelocate; 
    }

    // Retrieve mass fractions
    Real yF = state(i, j, k, URHOY_F) / rho;
    Real yO = state(i, j, k, URHOY_O) / rho;
    Real yP = state(i, j, k, URHOY_P) / rho;

    //normalizeMassFractions(yF, yO, yP);

    Real phi = calculatePhi(yO, yF, yP, prob_parm);
    Real Y_react = calculateYReact(phi, yO, yF, yP, prob_parm);

    if (amrex::Math::isfinite(Y_react) && Y_react < 0.5) {
        flamelocate = geomdata.ProbLo(0) + (i + 0.5) * geomdata.CellSize(0);
    }

    return flamelocate;
}

AMREX_GPU_DEVICE AMREX_FORCE_INLINE
amrex::Real global_energy_release_rate (int i, int j, int k, 
    amrex::GeometryData const& geomdata, 
    amrex::Array4<amrex::Real const> const& state,
    Parm const& parm,
    const ProbParm* prob_parm,
    amrex::Real& ign_delay_out) noexcept      
{
    using amrex::Real;
    const Real rho = state(i,j,k,URHO);

    if (rho <= 1e-20 || !amrex::Math::isfinite(rho)) {
        return 0.0; 
    }

    Real yF = state(i,j,k,URHOY_F)/rho;
    Real yO = state(i,j,k,URHOY_O)/rho;
    Real yP = state(i,j,k,URHOY_P)/rho;
    Real phi = calculatePhi(yO, yF, yP, prob_parm);
    Real Y_react = calculateYReact(phi, yO, yF, yP, prob_parm);

    // Compute CDM parameters based on phi_unburnt
    Real pre_exp_tmp, Ea_nd_tmp, q_nd_tmp, kappa_0_tmp;
    Parm::Calculate_CDM_Parameters(phi,
                                   Y_react,
                                   pre_exp_tmp,       
                                   Ea_nd_tmp,
                                   q_nd_tmp,
                                   kappa_0_tmp,
                                   prob_parm->phi_min,
                                   prob_parm->phi_max,
                                   prob_parm->penalty_slope
    );

    pre_exp_tmp *= 1.e-3;
    Real Ea_dim = Ea_nd_tmp * parm.Ru * prob_parm->Tref;
    Real q_dim  = q_nd_tmp  * parm.Rsp * prob_parm->Tref;

    Real Cv     = parm.Rsp / (parm.eos_gamma- 1.0);         

    Real tau1 = (Cv * state(i, j, k, UTEMP)) / (pre_exp_tmp * q_dim * state(i, j, k, URHO) * Y_react);
    Real tau2 = (parm.Ru * state(i, j, k, UTEMP)) / Ea_dim;
    Real tau3 = std::exp(Ea_dim / (parm.Ru * state(i, j, k, UTEMP)));

    ign_delay_out = tau1 * tau2 * tau3; 
    
    Real omegarhoq = state(i, j, k, URHO) * pre_exp_tmp * state(i, j, k, URHO) * Y_react 
                    * std::exp(-Ea_dim / (parm.Ru * state(i, j, k, UTEMP))) * q_dim;
    
    if (!amrex::Math::isfinite(omegarhoq) || omegarhoq < 0.0_rt) omegarhoq = 0.0_rt;
    return omegarhoq;
}

// THIS FUNCTION IS CALLED BY THE CPU AT THE END OF EVERY TIMESTEP
// (IE) TIMESTEP AT LEVEL ZERO
// THIS FUNCTION CAN BE USED TO COMPUTE THE LOCAL SHOCK AND REACTION FRONT 
// LOCATION, REACTION FRONT SPEED ETC. THESE QUANTITIES MUST BE DEFINED 
// IN prob_parm

AMREX_GPU_HOST
AMREX_FORCE_INLINE
void
cns_probspecific_func (amrex::MultiFab& State, 
                       amrex::GeometryData const& geomdata, 
                       int write_data, Parm const& parm, 
                       ProbParm* hprob_parm,   // host copy
                       ProbParm* dprob_parm,   // device copy
                       amrex::Real time, amrex::Real dt, 
                       int level)
{
    using amrex::Real;

    Real shloc = 0.0, flameloc = 0.0;
    Real energy_grr = 0.0, ign_delay = 1.0e20;

    auto const& fact  = dynamic_cast<EBFArrayBoxFactory const&>(State.Factory());
    auto const& flags = fact.getMultiEBCellFlagFab();

    for (int ii = 0; ii < hprob_parm->nzones; ++ii) {

        amrex::ReduceOps<amrex::ReduceOpMax> reduce_op_flame;
        amrex::ReduceData<Real> reduce_data_flame(reduce_op_flame);
        using ReduceTupleFlame = typename decltype(reduce_data_flame)::Type;

        amrex::ReduceOps<amrex::ReduceOpMax> reduce_op_shock;
        amrex::ReduceData<Real> reduce_data_shock(reduce_op_shock);
        using ReduceTupleShock = typename decltype(reduce_data_shock)::Type;

        #ifdef AMREX_USE_OMP
        #pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
        #endif
        for (amrex::MFIter mfi(State, false); mfi.isValid(); ++mfi) {
            const amrex::Box& bx = mfi.tilebox();
            const auto& flag = flags[mfi];
            auto const& s_arr = State.array(mfi);

            if (flag.getType(bx) != amrex::FabType::covered) {
                reduce_op_flame.eval(bx, reduce_data_flame, [=]
                AMREX_GPU_DEVICE (int i, int j, int k) -> ReduceTupleFlame {
                
                    return get_flame_location(i, j, k, geomdata, s_arr, parm, dprob_parm);
                });

                reduce_op_shock.eval(bx, reduce_data_shock, [=]
                AMREX_GPU_DEVICE (int i, int j, int k) -> ReduceTupleShock {
                    return get_shock_location(i, j, k, geomdata, s_arr, parm);
                });            
            }
        }

        Real zone_flameloc = amrex::get<0>(reduce_data_flame.value());
        Real zone_shloc    = amrex::get<0>(reduce_data_shock.value());

        amrex::ParallelDescriptor::ReduceRealMax(zone_flameloc);
        amrex::ParallelDescriptor::ReduceRealMax(zone_shloc);


        if (amrex::ParallelDescriptor::IOProcessor()) {
            hprob_parm->flamel[ii] = amrex::max(zone_flameloc, hprob_parm->flamel[ii]); 
            hprob_parm->shl[ii]    = amrex::max(zone_shloc,    hprob_parm->shl[ii]); 
        }

        flameloc = amrex::max(flameloc, zone_flameloc);
        shloc    = amrex::max(shloc,    zone_shloc);
    }

    amrex::ParallelDescriptor::Barrier();

    // Integral büyüklükler: sadece level==0'da topla
    if (level == 0) {
        amrex::ReduceOps<amrex::ReduceOpSum, amrex::ReduceOpMin> rop;
        amrex::ReduceData<Real, Real> rdat(rop); // {sum(qdot), min(idt)}
        using RT = typename decltype(rdat)::Type;

        #ifdef AMREX_USE_OMP
        #pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
        #endif
        for (amrex::MFIter mfi(State, false); mfi.isValid(); ++mfi) {
            const amrex::Box& bx = mfi.tilebox();
            const auto& flag = flags[mfi];
            auto const& s_arr = State.array(mfi);

            if (flag.getType(bx) != amrex::FabType::covered) {
                rop.eval(bx, rdat, [=] AMREX_GPU_DEVICE (int i,int j,int k)->RT {
                    Real idt_tmp = 1.0e20;
                    // DEVICE tarafý: dprob_parm kullan
                    Real qdot = global_energy_release_rate(i,j,k,geomdata,s_arr,parm,dprob_parm, idt_tmp);
                    return amrex::GpuTuple<Real,Real>{ qdot, idt_tmp };
                });
            }
        }

        auto host_tuple = rdat.value();
        energy_grr = amrex::get<0>(host_tuple);
        ign_delay  = amrex::get<1>(host_tuple);

        amrex::ParallelDescriptor::ReduceRealSum(energy_grr);
        amrex::ParallelDescriptor::ReduceRealMin(ign_delay);
    } else {
        energy_grr = 0.0;
        ign_delay  = 1.0e20;
    }

    // Rank 0: host paramlarý güncelle
    if (amrex::ParallelDescriptor::IOProcessor()) {
        hprob_parm->flameloc = flameloc;
        hprob_parm->shloc    = shloc;
    }

    // Yazým (level==0 & rank0)
    if (level == 0 &&
        amrex::ParallelDescriptor::IOProcessor() &&
        hprob_parm->write_to_file == 1 && write_data == 1)
    {
        std::ofstream ofs(hprob_parm->data_file, std::ios::app);
        if (!ofs) amrex::Abort("Failed to open data file for writing.");
        ofs << std::left << std::setprecision(8)
            << std::setw(12) << time         << "\t"
            << std::setw(12) << flameloc*100 << "\t"  
            << std::setw(12) << shloc*100    << "\t"
            << std::setw(12) << energy_grr   << "\t"
            << std::setw(12) << ign_delay    << "\n";
        ofs.close();
    }

    // Host › Device kopyasýný en sonda tek seferde yap
    #ifdef AMREX_USE_GPU
    amrex::Gpu::htod_memcpy_async(dprob_parm, hprob_parm, sizeof(ProbParm));
    amrex::Gpu::streamSynchronize();
    #else
    std::memcpy(dprob_parm, hprob_parm, sizeof(ProbParm));
    #endif

    amrex::ParallelDescriptor::Barrier();
}


AMREX_GPU_HOST
AMREX_FORCE_INLINE
void
init_eb_geometry (const amrex::Geometry& geom, const int max_coarsening_level)
{

    const Real* prob_lo = geom.ProbLo();
    const Real* prob_hi = geom.ProbHi();
    const Real* dx      = geom.CellSize();

    ParmParse pp("ddt");

    // br : Blockage ratio, D : Width of channel (twice of domain height)
    Real br, D, obsw, obshgt, init_xlo, eps = 0.01;
    pp.get("br", br);
    pp.get("D", D);
    pp.get("obsw", obsw);
    pp.get("obshgt", obshgt);
    pp.get("xlo", init_xlo);

    Real xlo = init_xlo - obsw;
    Real ylo = prob_lo[1]-eps; 
    Real yhi = prob_lo[1]+obshgt;

    // Helper function to create a box and advance xlo
    auto createBox = [&xlo, ylo, yhi, obsw, D]() -> EB2::BoxIF {
        Real xhi = xlo + obsw;
        EB2::BoxIF box({xlo, ylo}, {xhi, yhi}, false);
        xlo = xlo + D; // Update xlo for the next box
        return box;
    };

    // Create groups of boxes using the helper function
    
    // Group 0 (boxes 0-9)
    auto bu0 = EB2::makeUnion(
        createBox(), createBox(), createBox(), createBox(), createBox(),
        createBox(), createBox(), createBox(), createBox(), createBox()
    );
    
    // Group 1 (boxes 10-19)
    auto bu1 = EB2::makeUnion(
        createBox(), createBox(), createBox(), createBox(), createBox(),
        createBox(), createBox(), createBox(), createBox(), createBox()
    );
    
    // Group 2 (boxes 20-29)
    auto bu2 = EB2::makeUnion(
        createBox(), createBox(), createBox(), createBox(), createBox(),
        createBox(), createBox(), createBox(), createBox(), createBox()
    );
    
    // Group 3 (boxes 30-39)
    auto bu3 = EB2::makeUnion(
        createBox(), createBox(), createBox(), createBox(), createBox(),
        createBox(), createBox(), createBox(), createBox(), createBox()
    );
    
    // Group 4 (boxes 40-49)
    auto bu4 = EB2::makeUnion(
        createBox(), createBox(), createBox(), createBox(), createBox(),
        createBox(), createBox(), createBox(), createBox(), createBox()
    );
    
    // Group 5 (boxes 50-59)
    auto bu5 = EB2::makeUnion(
        createBox(), createBox(), createBox(), createBox(), createBox(),
        createBox(), createBox(), createBox(), createBox(), createBox()
    );
    
    // Group 6 (boxes 60-69)
    auto bu6 = EB2::makeUnion(
        createBox(), createBox(), createBox(), createBox(), createBox(),
        createBox(), createBox(), createBox(), createBox(), createBox()
    );
    
    // Group 7 (boxes 70-79)
    auto bu7 = EB2::makeUnion(
        createBox(), createBox(), createBox(), createBox(), createBox(),
        createBox(), createBox(), createBox(), createBox(), createBox()
    );
    
    // Group 8 (boxes 80-89)
    auto bu8 = EB2::makeUnion(
        createBox(), createBox(), createBox(), createBox(), createBox(),
        createBox(), createBox(), createBox(), createBox(), createBox()
    );
    
    // Group 9 (boxes 90-123) - remaining boxes
    auto bu9 = EB2::makeUnion(
        createBox(), createBox(), createBox(), createBox(), createBox(),
        createBox(), createBox(), createBox(), createBox(), createBox(),
        createBox(), createBox(), createBox(), createBox(), createBox(),
        createBox(), createBox(), createBox(), createBox(), createBox(),
        createBox(), createBox(), createBox(), createBox(), createBox(),
        createBox(), createBox(), createBox(), createBox(), createBox(),
        createBox(), createBox(), createBox(), createBox()
    );

    // Create the final union of all groups
    auto box_union = EB2::makeUnion(bu0, bu1, bu2, bu3, bu4, bu5, bu6, bu7, bu8, bu9);

#ifdef AMREX_USE_GPU
    using IF_t = decltype(box_union);
    IF_t* dp = (IF_t*)The_Arena()->alloc(sizeof(box_union));
    Gpu::htod_memcpy_async(dp, &box_union, sizeof(IF_t));
    Gpu::streamSynchronize();
    EB2::DevicePtrIF<IF_t> dp_box_union{dp};
    auto gshop = EB2::makeShop(dp_box_union);
#else
    auto gshop = EB2::makeShop(box_union);
#endif

    EB2::Build(gshop, geom, max_coarsening_level, max_coarsening_level, 8);

}           
#endif
