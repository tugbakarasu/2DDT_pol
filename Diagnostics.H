#pragma once
#include <AMReX_MultiFab.H>
#include <AMReX_Array.H>

struct ProbParm;  

void HealthCheckAndDumpPatchDat(const amrex::MultiFab& S,
                                amrex::Real Rsp,
                                int press_comp,   // basýnç alanýn yoksa -1
                                int step, amrex::Real time,
                                amrex::GpuArray<amrex::Real,AMREX_SPACEDIM> prob_lo,
                                amrex::GpuArray<amrex::Real,AMREX_SPACEDIM> dx,
                                const ProbParm* d_prob_parm);
