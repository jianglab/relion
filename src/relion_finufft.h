#ifndef SRC_RELION_FINUFFT_H_
#define SRC_RELION_FINUFFT_H_

#include <vector>
#include <complex>
#include <string>
#include <map>

#include "src/macros.h"
#include "src/complex.h"
#include "src/multidim_array.h"

#ifdef RELION_USE_FINUFFT
#include <finufft.h>

#ifdef RELION_SINGLE_PRECISION
typedef finufftf_plan FinufftPlanHandle;
#define FINUFFT_MAKEPLAN finufftf_makeplan
#define FINUFFT_SETPTS   finufftf_setpts
#define FINUFFT_EXECUTE  finufftf_execute
#define FINUFFT_DESTROY  finufftf_destroy
#else
typedef finufft_plan FinufftPlanHandle;
#define FINUFFT_MAKEPLAN finufft_makeplan
#define FINUFFT_SETPTS   finufft_setpts
#define FINUFFT_EXECUTE  finufft_execute
#define FINUFFT_DESTROY  finufft_destroy
#endif

// FFTW's planner is not thread-safe. FINUFFT creates FFTW plans inside makeplan (and, for type 3, inside
// setpts) and destroys them in destroy, under a mutex of its own that does not cover the plans that
// FourierTransformer creates in other threads. Every such call therefore runs in the named critical
// section that all of RELION's own FFTW plan creation uses.
// Types 1 and 2 plan in makeplan only if opts.upsampfac is set: FINUFFT >= 2.4 otherwise picks it from
// the point density in setpts and plans there (again whenever the density changes), outside that
// section. Make their options with relionFinufftOpts() below so setpts never plans.
struct FinufftPlanGuard
{
        FinufftPlanHandle plan;
        FinufftPlanGuard() : plan(nullptr) {}
        ~FinufftPlanGuard() { /* defer to explicit clear() to avoid FFTW teardown race */ }
        void clear()
        {
                if (plan)
                {
                        #pragma omp critical(FourierTransformer_fftw_plan)
                        {
                                FINUFFT_DESTROY(plan);
                        }
                        plan = nullptr;
                }
        }
        FinufftPlanGuard(const FinufftPlanGuard&) = delete;
        FinufftPlanGuard& operator=(const FinufftPlanGuard&) = delete;
        FinufftPlanGuard(FinufftPlanGuard&& other) : plan(other.plan) { other.plan = nullptr; }
        FinufftPlanGuard& operator=(FinufftPlanGuard&& other)
        {
                clear();
                plan = other.plan;
                other.plan = nullptr;
                return *this;
        }
};

// FINUFFT defaults for a type 1 or 2 plan, with the upsampling factor fixed so that the FFTW plan is
// made in makeplan (see above). upsampfac <= 0 means 2.0, FINUFFT's standard factor, which reaches any
// tolerance; 1.25 is cheaper but only reaches about 1e-9.
inline void relionFinufftOpts(finufft_opts* opts, double upsampfac = 0.0)
{
	finufft_default_opts(opts);
	opts->upsampfac = (upsampfac > 0.0) ? upsampfac : 2.0;
}

void handleFinufftError(int status, const std::string& context);

void setFinufftThreadCount(int nthreads);

#endif // RELION_USE_FINUFFT

#include "src/finufft_central_slice.h"


#ifndef RELION_USE_FINUFFT
inline void setFinufftThreadCount(int) {}
#endif

#endif // SRC_RELION_FINUFFT_H_
