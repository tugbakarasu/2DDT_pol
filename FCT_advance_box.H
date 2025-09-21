#ifndef FCT_ADVANCE_BOX_H
#define FCT_ADVANCE_BOX_H

#include "AMReX.H"
#include "cns_prob_parm.H"
#include <AMReX_REAL.H>
#include <AMReX_Math.H>
using namespace amrex;
using amrex::Real;

// Normalize mass fractions
AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
void normalizeMassFractions(Real& yF, Real& yO, Real& yP) {
    Real total_mass_fraction = yF + yO + yP;
    Real eps = 1.e-12;

    if (total_mass_fraction < eps) {
        
        yF = 0.0;
        yO = 0.0;
        yP = 0.0;
    } else {
        
        yF = amrex::max(0.0, yF / total_mass_fraction);
        yO = amrex::max(0.0, yO / total_mass_fraction);
        yP = amrex::max(0.0, yP / total_mass_fraction);
    }
}

AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
Real calculatePhi(Real yO, Real yF, Real yP, const ProbParm* prob_parm) {

    Real eps = 1.e-12;

    if (prob_parm == nullptr) {
        amrex::Abort("ERROR: prob_parm is nullptr in calculatePhi");
    }

    Real yO0 = amrex::max(eps, yO + (prob_parm->OF_st / (1.0 + prob_parm->OF_st)) * yP);
    Real yF0 = amrex::max(eps, yF + (1.0 / (1.0 + prob_parm->OF_st)) * yP);

    Real phi_raw = prob_parm->OF_st * yF0 / yO0;

    Real phi = amrex::max(0.0, amrex::min(prob_parm->phi_max, phi_raw));

    return phi;
}

// Calculate reaction progress variable
AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
Real calculateYReact(Real phi, Real yO, Real yF, Real yP, const ProbParm* prob_parm) {

    Real eps = 1.e-12;

    Real yO0 = amrex::max(eps, yO + (prob_parm->OF_st / (1.0 + prob_parm->OF_st)) * yP);
    Real yF0 = amrex::max(eps, yF + (1.0 / (1.0 + prob_parm->OF_st)) * yP);

    if (phi < 1.0) {
        return amrex::min(1.0, yF / yF0);
    } else {
        return amrex::min(1.0, yO / yO0);
    }
}

// Calculate species reaction rates
AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
void calculateSpeciesRates(Real phi, Real omegarho, Real& omega_F, Real& omega_Ox, Real& omega_Pr,const ProbParm* prob_parm){

	if (phi < 1.0) {
    	omega_F  =  (phi / (prob_parm->OF_st+ phi)) * omegarho;
    	omega_Ox =  (prob_parm->OF_st* phi / (prob_parm->OF_st + phi)) * omegarho;
    	omega_Pr = -((prob_parm->OF_st + 1.0) * phi / (prob_parm->OF_st + phi)) * omegarho;
	} 
	else {
    	omega_F  = (1.0 / (prob_parm->OF_st + phi)) * omegarho;
    	omega_Ox = (prob_parm->OF_st / (prob_parm->OF_st + phi)) * omegarho;
    	omega_Pr = -((prob_parm->OF_st + 1.0) / (prob_parm->OF_st + phi)) * omegarho;
	}

}

// CDM Parameter Calculation
AMREX_GPU_DEVICE
void Calculate_CDM_Parameters(Real phi,
                              Real Y_react,
                              Real& pre_exp_out,
                              Real& Ea_nd_out,
                              Real& q_nd_out,
                              Real& kappa_0_out,
                              const Real phi_min,
                              const Real phi_max,
                              const Real penalty_slope);
#endif // FCT_ADVANCE_BOX_H