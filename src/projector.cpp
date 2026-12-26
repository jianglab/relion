/***************************************************************************
 *
 * Author: "Sjors H.W. Scheres"
 * MRC Laboratory of Molecular Biology
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 2 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * This complete copyright notice must be included in any revised version of the
 * source code. Additional authorship citations may be added, but existing
 * author citations must be preserved.
 ***************************************************************************/
#include "src/projector.h"
#include <chrono>
#include <vector>
#include "src/finufft_central_slice.h"
#include "src/strings.h"
#include <cstdlib>
#include <cstring>
#include <cctype>
#include <sstream>
#include <iomanip>
#include <src/jaz/gravis/t3Vector.h>
#include <src/time.h>
#include <src/jaz/image/buffered_image.h>
#ifdef _CUDA_ENABLED
	#include <cufft.h>
	#include "src/acc/cuda/gpu_mem_trace.h"
	#include "src/acc/gpu_pool_plan.h"
	#include <sys/types.h>
	#include <sys/ipc.h>
	#include <sys/sem.h>
#elif _HIP_ENABLED
	#include <hipfft/hipfft.h>
	#include <sys/types.h>
	#include <sys/ipc.h>
	#include <sys/sem.h>
#endif
#if defined _CUDA_ENABLED || defined _HIP_ENABLED
	#define SEMKEY 826976737978L /* key value for semget() */
	#define PERMS 0666
#endif

#ifdef _CUDA_ENABLED
namespace
{
struct GpuTransformCacheState
{
	int semid = -1;
	bool sem_locked = false;
	int devid = -1;
	CudaCustomAllocator *allocator = nullptr;
	size_t alloc_bytes = 0;

	bool has_plan = false;
	int ref_dim = 0;
	int padoridim = 0;
	cufftType cufft_type = CUFFT_D2Z;
	bool have_lean_plan = false;
	bool inplace_ft = false;
	bool slab_ft = false;
	int slab_dchunks = 1;
	size_t ws_sz = 0;
	cufftHandle lean_plan = 0;
	cufftHandle slab_plan2d = 0;
	cufftHandle slab_plan1d = 0;

	void destroyPlans()
	{
		if (lean_plan) { cufftDestroy(lean_plan); lean_plan = 0; }
		if (slab_plan2d) { cufftDestroy(slab_plan2d); slab_plan2d = 0; }
		if (slab_plan1d) { cufftDestroy(slab_plan1d); slab_plan1d = 0; }
		has_plan = have_lean_plan = inplace_ft = slab_ft = false;
		slab_dchunks = 1;
		ws_sz = 0;
	}

	void releaseAllocator()
	{
		if (allocator != nullptr)
		{
			delete allocator;
			allocator = nullptr;
			gpuMemTrace("reference transform cache: block given back");
		}
		alloc_bytes = 0;
	}

	void unlockSemaphore()
	{
		if (sem_locked && semid >= 0)
		{
			struct sembuf op_unlock[1] = { { 0, -1, (IPC_NOWAIT | SEM_UNDO) } };
			semop(semid, &op_unlock[0], 1);
			sem_locked = false;
		}
	}

	void releaseAll()
	{
		destroyPlans();
		releaseAllocator();
		unlockSemaphore();
	}

	~GpuTransformCacheState() { releaseAll(); }
};

thread_local GpuTransformCacheState *tl_cft_cache = nullptr;
} // anonymous namespace

Projector::ScopedGpuTransformCache::ScopedGpuTransformCache(bool enable) : active_(false)
{
	if (enable && tl_cft_cache == nullptr)
	{
		tl_cft_cache = new GpuTransformCacheState();
		active_ = true;
	}
}

Projector::ScopedGpuTransformCache::~ScopedGpuTransformCache()
{
	if (active_ && tl_cft_cache != nullptr)
	{
		GpuTransformCacheState *c = tl_cft_cache;
		tl_cft_cache = nullptr;
		delete c;
	}
}
#else
Projector::ScopedGpuTransformCache::ScopedGpuTransformCache(bool) : active_(false) {}
Projector::ScopedGpuTransformCache::~ScopedGpuTransformCache() {}
#endif
//#define DEBUG

//#define PROJ_TIMING
#ifdef PROJ_TIMING
	Timer proj_timer;
	int TIMING_TOP = proj_timer.setNew("PROJECTOR - computeFourierTransformMap");
	int TIMING_GRID = proj_timer.setNew("PROJECTOR - gridCorr");
	int TIMING_PAD = proj_timer.setNew("PROJECTOR - padTransMap");
	int TIMING_CENTER = proj_timer.setNew("PROJECTOR - centerFFT");
	int TIMING_TRANS = proj_timer.setNew("PROJECTOR - transform");
	int TIMING_FAUX = proj_timer.setNew("PROJECTOR - Faux");
	int TIMING_POW = proj_timer.setNew("PROJECTOR - power_spectrum");
	int TIMING_INIT1 = proj_timer.setNew("PROJECTOR - init1");
	int TIMING_INIT2 = proj_timer.setNew("PROJECTOR - init2");
#define TIMING_TIC(id) proj_timer.tic(id)
#define TIMING_TOC(id) proj_timer.toc(id)
#else
#define TIMING_TIC(id)
#define TIMING_TOC(id)
#endif

using namespace gravis;

// Static configuration of the FINUFFT projector; overridden from the environment
// and then from the command line.
float Projector::finufft_mode_crop = 1.0f;
double Projector::finufft_tol = 1e-4;
double Projector::finufft_upsampfac = 1.25;

void Projector::applyFinufftEnvDefaults()
{
	const char *crop = getenv("RELION_FINUFFT_MODE_CROP");
	if (crop != NULL && strlen(crop) > 0)
	{
		const float v = textToFloat(crop);
		if (v <= 0.)
			REPORT_ERROR("RELION_FINUFFT_MODE_CROP must be positive.");
		finufft_mode_crop = v;
	}

	const char *ups = getenv("RELION_FINUFFT_UPSAMPFAC");
	if (ups != NULL && strlen(ups) > 0)
	{
		const double v = textToDouble(ups);
		if (v != 0. && (v < 1.06 || v > 4.))
			REPORT_ERROR("RELION_FINUFFT_UPSAMPFAC must be 0 (let FINUFFT choose) or between 1.06 and 4.");
		finufft_upsampfac = v;
	}

	const char *tol = getenv("RELION_FINUFFT_TOL");
	if (tol != NULL && strlen(tol) > 0)
	{
		const double v = textToDouble(tol);
		if (v <= 0. || v >= 1.)
			REPORT_ERROR("RELION_FINUFFT_TOL must lie strictly between 0 and 1.");
		finufft_tol = v;
	}
}

std::string Projector::finufftModeCropAsString()
{
	std::ostringstream os;
	os << std::setprecision(10) << finufft_mode_crop;
	return os.str();
}

std::string Projector::finufftTolAsString()
{
	std::ostringstream os;
	os << std::setprecision(12) << finufft_tol;
	return os.str();
}

int Projector::resolveForwardInterpolator(bool accelerator_in_use, int verb)
{
	const char *env = getenv("RELION_INTERPOLATION");

	std::string want = (env != NULL) ? std::string(env) : std::string("");
	for (size_t i = 0; i < want.size(); i++)
		want[i] = (char)tolower((unsigned char)want[i]);

	// The default is deliberately the classic interpolation.  The NUFFT projector
	// is much more accurate but is new, CPU-only, and considerably slower, so it
	// stays opt-in until it has been validated on real projects; the intention is
	// to make it the default once that has happened.
	if (want.empty() || want == "linear" || want == "trilinear" || want == "bilinear")
		return TRILINEAR;

	if (want != "nufft" && want != "finufft")
		REPORT_ERROR("RELION_INTERPOLATION=\"" + want + "\" is not understood. Use \"linear\" (the default) or \"nufft\".");

	// From here on NUFFT was asked for explicitly, so anything that prevents it is
	// an error rather than a silent fallback.
	if (!haveFinufftSupport())
		REPORT_ERROR("RELION_INTERPOLATION asked for NUFFT reference interpolation, but this RELION was built without FINUFFT support. Re-configure with -DRELION_USE_FINUFFT=ON, or unset RELION_INTERPOLATION.");

	if (accelerator_in_use)
		REPORT_ERROR("RELION_INTERPOLATION asked for NUFFT reference interpolation, which is a CPU-only code path and cannot be combined with --gpu, --sycl or --cpu. Unset RELION_INTERPOLATION, or drop the accelerator option.");

	if (verb > 0)
	{
		std::cout << " Using exact NUFFT central-slice extraction for the reference projections"
		          << " (mode crop " << finufft_mode_crop << ", tolerance " << finufft_tol
		          << ", upsampfac " << finufft_upsampfac << ")." << std::endl;
	}
	return FINUFFT;
}

void Projector::initialiseData(int current_size, bool zero_new)
{
	if (rect)
	{
		initialiseDataRect(current_size);
		return;
	}
	// By default r_max is half ori_size
	if (current_size < 0)
		r_max = ori_size / 2;
	else
		r_max = current_size / 2;

	// Never allow r_max beyond Nyquist...
	r_max = XMIPP_MIN(r_max, ori_size / 2);

	// Set pad_size
	pad_size = 2 * (ROUND(padding_factor * r_max) + 1) + 1;

	// Short side of data array
	switch (ref_dim)
	{
	case 2:
		data.resize(pad_size, pad_size / 2 + 1);
		break;
	case 3:
		if (!zero_new && (data.data == NULL || (long int) pad_size * pad_size * (pad_size / 2 + 1) != data.nzyxdimAlloc))
		{
			data.clear();
			data.setDimensions(pad_size / 2 + 1, pad_size, pad_size, 1);
			data.coreAllocate();
		}
		else
			data.resize(pad_size, pad_size, pad_size / 2 + 1);
		break;
	default:
		REPORT_ERROR("Projector::resizeData%%ERROR: Dimension of the data array should be 2 or 3");
	}

	// Set origin in the y.z-center, but on the left side for x.
	data.setXmippOrigin();
	data.xinit=0;

}
void Projector::initZeros(int current_size)
{
	initialiseData(current_size);
	data.initZeros();
}

long int Projector::getSize()
{
	if (rect)
		return (long int)MULTIDIM_SIZE(data);
	// Short side of data array
	switch (ref_dim)
	{
		case 2:
			return pad_size * (pad_size / 2 + 1);
			break;
		case 3:
			return pad_size * pad_size * (pad_size / 2 + 1);
			break;
		default:
			REPORT_ERROR("Projector::resizeData%%ERROR: Dimension of the data array should be 2 or 3");
	}

}


// Fill data array with oversampled Fourier transform, and calculate its power spectrum
void Projector::computeFourierTransformMap(
		MultidimArray<RFLOAT> &vol_in, MultidimArray<RFLOAT> &power_spectrum,
		int current_size, int nr_threads, bool do_gridding, bool do_heavy, int min_ires,
		const MultidimArray<RFLOAT>* fourier_mask, bool do_gpu)
{
	if (rect)
	{
		if (do_gpu)
			REPORT_ERROR("Projector::computeFourierTransformMap: rectangular boxes are not supported on the GPU yet.");
		computeFourierTransformMapRect(vol_in, power_spectrum, current_size, do_gridding, do_heavy, min_ires, fourier_mask);
		return;
	}
	const long int orig_vol_xinit = vol_in.xinit, orig_vol_yinit = vol_in.yinit, orig_vol_zinit = vol_in.zinit;

	static const bool cft_tm = getenv("RELION_ITER_TIMING") != NULL;
	std::vector<std::pair<const char*, double> > cft_laps;
	auto cft_t = std::chrono::steady_clock::now();
	auto cft_lap = [&](const char *what)
	{
		if (!cft_tm) return;
		auto now = std::chrono::steady_clock::now();
		cft_laps.push_back(std::make_pair(what, 1e3 * std::chrono::duration<double>(now - cft_t).count()));
		cft_t = now;
	};
	TIMING_TIC(TIMING_TOP);

	TIMING_TIC(TIMING_INIT1);
	MultidimArray<RFLOAT> Mpad;
	MultidimArray<Complex > Faux;
	FourierTransformer transformer;
	RFLOAT normfft;

	// Size of padded real-space volume
	int padoridim = ROUND(padding_factor * ori_size);
	// make sure padoridim is even
	padoridim += padoridim%2;
	// Re-calculate padding factor
	padding_factor = (float)padoridim/(float)ori_size;
	// Remember the size of the periodic real-space box that `data` samples; the
	// FINUFFT interpolator needs it to scale its query positions.
	padded_real_size = padoridim;

	// Initialize data array of the oversampled transform
	ref_dim = vol_in.getDim();

	bool do_fourier_mask = (fourier_mask != NULL);

	// Make Mpad
	switch (ref_dim)
	{
	case 2:
		// (zeroed below only when the CPU pads the map: the GPU never reads the host's Mpad)
		Mpad.reshape(padoridim, padoridim);
		if (data_dim == 2)
			normfft = (RFLOAT)(padding_factor * padding_factor);
		else
			normfft = (RFLOAT)(padding_factor * padding_factor * ori_size);
		break;
	case 3:
		Mpad.reshape(padoridim, padoridim, padoridim);
		if (data_dim == 3)
			normfft = (RFLOAT)(padding_factor * padding_factor * padding_factor);
		else
			normfft = (RFLOAT)(padding_factor * padding_factor * padding_factor * ori_size);
		break;
	default:
		REPORT_ERROR("Projector::computeFourierTransformMap%%ERROR: Dimension of the data array should be 2 or 3");
	}
	// A small 2D map (a 2D class average at box sizes up to about 512) is transformed
	// faster on the CPU than by the GPU path below, which for every map locks the
	// device semaphore, allocates device memory, creates a cuFFT plan and waits for the
	// copy back: for 100 classes per iteration this was over a tenth of a second.
	// RELION_GPU_SMALL_FT=1 keeps the GPU path for these too.
	if (do_gpu && ref_dim == 2 && (size_t) MULTIDIM_SIZE(Mpad) < ((size_t) 1 << 20))
	{
		static const bool keep_gpu = getenv("RELION_GPU_SMALL_FT") != NULL;
		if (!keep_gpu)
			do_gpu = false; // change local copy of do_gpu variable
	}
#ifdef _CUDA_ENABLED
	static int semid = -1;
	struct sembuf op_lock[2]=  { 0, 0, 0, /* wait for sem #0 to become 0 */
	     						 0, 1, SEM_UNDO /* then increment sem #0 by 1 */ };
	struct sembuf op_unlock[1]= { 0, -1, (IPC_NOWAIT | SEM_UNDO) /* decrement sem #0 by 1 (sets it to 0) */ };

	size_t mem_req, ws_sz;
	int Faux_sz = padoridim*(padoridim/2+1);
	int n[3] = {padoridim, padoridim, padoridim};
	cufftType cufft_type = CUFFT_R2C;
	if(sizeof(RFLOAT) == sizeof(double))
		cufft_type = CUFFT_D2Z;

	if(ref_dim == 3)
		Faux_sz *= padoridim;

	mem_req =  (size_t)1024;
	// RELION_GPU_LEAN_MEMORY: plan the transform first, which tells the work area it really needs (the
	// estimate below is an upper bound), and take only what the buffers add up to. The plan, and so
	// the result, is the same; the block is about a third smaller than the one of the default way.
	cufftHandle lean_plan = 0;
	bool have_lean_plan = false;
	bool inplace_ft = false;
	// Slab transform (a 2D real-to-complex transform of every z-slice, then 1D complex transforms along z,
	// all in place): used only when the plan of the whole 3D transform does not fit in the free GPU memory,
	// whose work area is as large as the map itself; the slabs need almost none. It is the same
	// transform up to the order of the additions. RELION_GPU_SLAB_FT=1 forces it (for tests).
	bool slab_ft = false;
	int slab_dchunks = 1; // slab mode: the data array is read out of the device in this many planes-at-a-time chunks
	cufftHandle slab_plan2d = 0, slab_plan1d = 0;

	GpuTransformCacheState *cache = tl_cft_cache;
	const bool using_cache = (cache != nullptr && do_heavy && do_gpu);
	bool reused_plan = false;
	const char *slab_env = getenv("RELION_GPU_SLAB_FT"); // 1: always, 0: never
	const char *chunk_env = getenv("RELION_GPU_DATA_CHUNK_MB"); // for tests
	const int rmax_d = std::min(current_size < 0 ? ori_size / 2 : current_size / 2, ori_size / 2);
	const size_t pad_d = 2 * (ROUND(padding_factor * rmax_d) + 1) + 1;
	const size_t plane_bytes = (size_t)sizeof(Complex) * pad_d * (pad_d / 2 + 1);
	const size_t chunk_bytes = ((chunk_env && atoi(chunk_env) > 0) ? (size_t)atoi(chunk_env) : (size_t)512) << 20;
	const int dchunks = (int)std::max((size_t)1, ((size_t)plane_bytes * pad_d + chunk_bytes - 1) / chunk_bytes);
	const size_t dplanes = (pad_d + dchunks - 1) / dchunks;
	const size_t slab_read_out = plane_bytes * (dchunks > 1 ? dplanes : pad_d) +
			(do_fourier_mask ? (size_t)sizeof(RFLOAT) * MULTIDIM_SIZE(*fourier_mask) : (size_t)0) + (size_t)sizeof(RFLOAT) * (ori_size + 2) * 2 + 65536;
	auto computeSlabReq = [&](size_t s_ws) -> size_t {
		const size_t N = (size_t)padoridim, Nh = (size_t)(padoridim / 2 + 1);
		size_t sr = (size_t)sizeof(RFLOAT) * N * N * (2 * Nh) +
				(size_t)sizeof(RFLOAT) * MULTIDIM_SIZE(vol_in) + std::max(s_ws, slab_read_out) + 4096;
		return gpupool::transformPoolBytes(sr);
	};

	if (using_cache && cache->has_plan && cache->ref_dim == ref_dim && cache->padoridim == padoridim && cache->cufft_type == cufft_type)
	{
		int cur_dev = 0;
		HANDLE_ERROR(cudaGetDevice(&cur_dev));
		if (cache->devid != cur_dev)
			cache->releaseAll();
		else
		{
			reused_plan = true;
			have_lean_plan = cache->have_lean_plan;
			lean_plan = cache->lean_plan;
			inplace_ft = cache->inplace_ft;
			slab_ft = cache->slab_ft;
			slab_dchunks = cache->slab_ft ? dchunks : 1;
			slab_plan2d = cache->slab_plan2d;
			slab_plan1d = cache->slab_plan1d;
			ws_sz = cache->ws_sz;
		}
	}

	if (!reused_plan && do_heavy && do_gpu && gpupool::leanMemoryMode() > 0)
	{
		if (cufftCreate(&lean_plan) == CUFFT_SUCCESS)
		{
			cufftSetAutoAllocation(lean_plan, 0);
			if (cufftMakePlanMany(lean_plan, ref_dim, n, NULL, 0, 0, NULL, 0, 0, cufft_type, 1, &ws_sz) == CUFFT_SUCCESS)
				have_lean_plan = true;
			else
				cufftDestroy(lean_plan);
		}
		cudaGetLastError();
	}
	if(do_heavy && do_gpu)
	{
		if (slab_ft)
		{
			mem_req = computeSlabReq(ws_sz);
		}
		else
		{
			if (!reused_plan && !have_lean_plan)
				cufftEstimateMany(ref_dim, n, NULL, 0, 0, NULL, 0, 0, cufft_type, 1, &ws_sz);

			// In-place transform (lean mode, 3D): the padded map is written with rows of 2*(N/2+1) numbers and
			// the transform replaces it by its N*N*(N/2+1) complex numbers in the same memory, so the output
			// array (as big as the input) is not needed. cuFFT gives the same numbers in place.
			if (!reused_plan)
			{
				const char *inpl_env = getenv("RELION_GPU_LEAN_INPLACE_TRANSFORM");
				inplace_ft = have_lean_plan && ref_dim == 3 && !(inpl_env && atoi(inpl_env) == 0);
			}
			const size_t Mpad_sz = inplace_ft ? (size_t)padoridim*(size_t)padoridim*(size_t)(2*(padoridim/2+1))
			                                  : (size_t)MULTIDIM_SIZE(Mpad);
			mem_req = (size_t)sizeof(RFLOAT)*MULTIDIM_SIZE(vol_in) +                   // dvol
					  (inplace_ft ? (size_t)0 : (size_t)sizeof(Complex)*Faux_sz) +     // dFaux
					  (size_t)sizeof(RFLOAT)*Mpad_sz +                                 // dMpad
					  ws_sz + 4096;                                                    // workspace for cuFFT + extra space for alingment
			if (have_lean_plan)
				mem_req = gpupool::transformPoolBytes(mem_req);
			else
				mem_req = mem_req * 1.5;
		}
	}

	CudaCustomAllocator *allocator = NULL;
	if(do_gpu && do_heavy)
	{
		int devid;
		size_t mem_free, mem_tot;
		cudaDeviceProp devProp;
		if (using_cache)
		{
			HANDLE_ERROR(cudaGetDevice(&devid));
			if (cache->semid >= 0 && cache->devid == devid)
				semid = cache->semid;
			else
			{
				cache->unlockSemaphore();
				if (semid < 0 || cache->devid != devid)
				{
					if ( ( semid=semget(SEMKEY+devid, 1, IPC_CREAT | PERMS )) < 0 )
						REPORT_ERROR("semget error");
				}
				cache->semid = semid;
				cache->devid = devid;
			}
			if (!cache->sem_locked)
			{
				if (semop(semid, &op_lock[0], 2) < 0)
					REPORT_ERROR("semop lock error");
				cache->sem_locked = true;
			}
			if (cache->allocator != nullptr && cache->devid == devid && cache->alloc_bytes >= mem_req && cache->allocator->getNumberOfAllocs() == 0)
			{
				allocator = cache->allocator;
			}
			else if (cache->allocator != nullptr)
			{
				cache->releaseAllocator();
			}
		}
		else
		{
			if (semid <0)
			{
				HANDLE_ERROR(cudaGetDevice(&devid));
				if ( ( semid=semget(SEMKEY+devid, 1, IPC_CREAT | PERMS )) < 0 )
					REPORT_ERROR("semget error");
			}
			if (semop(semid, &op_lock[0], 2) < 0)
				REPORT_ERROR("semop lock error");
		}

		if (allocator == NULL)
		{
			HANDLE_ERROR(cudaMemGetInfo(&mem_free, &mem_tot));
			gpuMemTrace("reference transform: before its buffers", (double) mem_req);
			if(!slab_ft && inplace_ft && !(slab_env && atoi(slab_env) == 0) && (mem_free <= mem_req || slab_env != NULL))
			{
				const int N = padoridim, Nh = padoridim/2 + 1;
				int n2[2] = {N, N};
				int inembed[2] = {N, 2*Nh}, onembed[2] = {N, Nh};
				int n1[1] = {N};
				cufftType t2 = (sizeof(RFLOAT) == sizeof(double)) ? CUFFT_D2Z : CUFFT_R2C;
				cufftType t1 = (sizeof(RFLOAT) == sizeof(double)) ? CUFFT_Z2Z : CUFFT_C2C;
				size_t ws2 = 0, ws1 = 0;
				bool ok = cufftCreate(&slab_plan2d) == CUFFT_SUCCESS && cufftCreate(&slab_plan1d) == CUFFT_SUCCESS;
				if (ok)
				{
					cufftSetAutoAllocation(slab_plan2d, 0);
					cufftSetAutoAllocation(slab_plan1d, 0);
					ok = cufftMakePlanMany(slab_plan2d, 2, n2, inembed, 1, N*2*Nh, onembed, 1, N*Nh, t2, 1, &ws2) == CUFFT_SUCCESS &&
					     cufftMakePlanMany(slab_plan1d, 1, n1, n1, N*Nh, 1, n1, N*Nh, 1, t1, Nh, &ws1) == CUFFT_SUCCESS;
				}
				cudaGetLastError();
				size_t slab_req = computeSlabReq(std::max(ws1, ws2));
				if (ok && mem_free > slab_req && (slab_req < mem_req || slab_env != NULL))
				{
					slab_ft = true;
					slab_dchunks = dchunks;
					mem_req = slab_req;
					ws_sz = std::max(ws1, ws2);
					if (reused_plan && using_cache)
						cache->destroyPlans();
					else if (lean_plan)
						cufftDestroy(lean_plan);
					lean_plan = 0;
					have_lean_plan = false;
					reused_plan = false;
				}
				else
				{
					if (slab_plan2d) cufftDestroy(slab_plan2d);
					if (slab_plan1d) cufftDestroy(slab_plan1d);
					slab_plan2d = slab_plan1d = 0;
				}
			}
			if(mem_free > mem_req)
			{
				allocator = new CudaCustomAllocator(mem_req, (size_t)16);
				gpuMemTrace("reference transform: block taken", (double) mem_req);
				if (using_cache)
				{
					cache->allocator = allocator;
					cache->alloc_bytes = mem_req;
					cache->devid = devid;
				}
			}
			else
			{
				if (reused_plan && using_cache)
					cache->destroyPlans();
				else if (have_lean_plan && lean_plan)
					cufftDestroy(lean_plan);
				// Say so once: the transform then runs on the CPU, much slower for large boxes
				static bool reported = false;
				if (!reported)
				{
					reported = true;
					std::cout << " Reference Fourier transforms run on the CPU: the GPU has "
					          << mem_free / (1024 * 1024) << " MB free and they need "
					          << mem_req / (1024 * 1024) << " MB." << std::endl;
				}
				do_gpu = false; // change local copy of do_gpu variable
				if (using_cache)
					cache->unlockSemaphore();
				else if (semop(semid, &op_unlock[0], 1) < 0)
					REPORT_ERROR("semop unlock error");
			}
		}
		if (using_cache && do_gpu && slab_ft && !reused_plan)
		{
			cache->has_plan = true;
			cache->devid = devid;
			cache->ref_dim = ref_dim;
			cache->padoridim = padoridim;
			cache->cufft_type = cufft_type;
			cache->have_lean_plan = false;
			cache->inplace_ft = inplace_ft;
			cache->slab_ft = true;
			cache->slab_dchunks = slab_dchunks;
			cache->ws_sz = ws_sz;
			cache->slab_plan2d = slab_plan2d;
			cache->slab_plan1d = slab_plan1d;
		}
		else if (using_cache && do_gpu && have_lean_plan && !reused_plan)
		{
			cache->has_plan = true;
			cache->devid = devid;
			cache->ref_dim = ref_dim;
			cache->padoridim = padoridim;
			cache->cufft_type = cufft_type;
			cache->have_lean_plan = true;
			cache->inplace_ft = inplace_ft;
			cache->slab_ft = false;
			cache->ws_sz = ws_sz;
			cache->lean_plan = lean_plan;
		}
	}
	AccPtrFactory ptrFactory(allocator);
	AccPtr<RFLOAT> dMpad = ptrFactory.make<RFLOAT>(inplace_ft ? (size_t)padoridim*(size_t)padoridim*(size_t)(2*(padoridim/2+1)) : (size_t)MULTIDIM_SIZE(Mpad));
	AccPtr<Complex> dFaux = ptrFactory.make<Complex>(Faux_sz);
	AccPtr<RFLOAT> dvol = ptrFactory.make<RFLOAT>(MULTIDIM_SIZE(vol_in));
	if(do_heavy && do_gpu)
	{
		dvol.setHostPtr(MULTIDIM_ARRAY(vol_in));
		dvol.accAlloc();
		HANDLE_ERROR(pinnedBigUpload(~dvol, MULTIDIM_ARRAY(vol_in), dvol.getSize() * sizeof(RFLOAT)));
	}
#elif _HIP_ENABLED
	static int semid = -1;
	struct sembuf op_lock[2]=  { 0, 0, 0, /* wait for sem #0 to become 0 */
							 0, 1, SEM_UNDO /* then increment sem #0 by 1 */ };
	struct sembuf op_unlock[1]= { 0, -1, (IPC_NOWAIT | SEM_UNDO) /* decrement sem #0 by 1 (sets it to 0) */ };

	size_t mem_req, ws_sz;
	int Faux_sz = padoridim*(padoridim/2+1);
	int n[3] = {padoridim, padoridim, padoridim};
	hipfftType hipfft_type = HIPFFT_R2C;
	if(sizeof(RFLOAT) == sizeof(double))
		hipfft_type = HIPFFT_D2Z;

	if(ref_dim == 3)
		Faux_sz *= padoridim;

	mem_req =  (size_t)1024;
	if(do_heavy && do_gpu)
	{
		hipfftEstimateMany(ref_dim, n, NULL, 0, 0, NULL, 0, 0, hipfft_type, 1, &ws_sz);

		mem_req = (size_t)sizeof(RFLOAT)*MULTIDIM_SIZE(vol_in) +                   // dvol
			  (size_t)sizeof(Complex)*Faux_sz +                                // dFaux
			  (size_t)sizeof(RFLOAT)*MULTIDIM_SIZE(Mpad) +                     // dMpad
			  ws_sz + 4096;                                                    // workspace for hipFFT + extra space for alingment
	}

	HipCustomAllocator *allocator = NULL;
	if(do_gpu && do_heavy)
	{
		int devid;
		size_t mem_free, mem_tot;
		hipDeviceProp_t devProp;
		if (semid <0)
		{
			HANDLE_ERROR(hipGetDevice(&devid));
			if ( ( semid=semget(SEMKEY+devid, 1, IPC_CREAT | PERMS )) < 0 )
				REPORT_ERROR("semget error");
		}
		if (semop(semid, &op_lock[0], 2) < 0)
			REPORT_ERROR("semop lock error");

		HANDLE_ERROR(hipMemGetInfo(&mem_free, &mem_tot));
		if(mem_free > mem_req)
			allocator = new HipCustomAllocator(mem_req, (size_t)16);
		else
		{
			do_gpu = false; // change local copy of do_gpu variable
			if (semop(semid, &op_unlock[0], 1) < 0)
				REPORT_ERROR("semop unlock error");
		}
	}
	AccPtrFactory ptrFactory(allocator);
	AccPtr<RFLOAT> dMpad = ptrFactory.make<RFLOAT>(MULTIDIM_SIZE(Mpad));
	AccPtr<Complex> dFaux = ptrFactory.make<Complex>(Faux_sz);
	AccPtr<RFLOAT> dvol = ptrFactory.make<RFLOAT>(MULTIDIM_SIZE(vol_in));
	if(do_heavy && do_gpu)
	{
		dvol.setHostPtr(MULTIDIM_ARRAY(vol_in));
		dvol.accAlloc();
		HANDLE_ERROR(pinnedBigUpload(~dvol, MULTIDIM_ARRAY(vol_in), dvol.getSize() * sizeof(RFLOAT)));
	}
#endif
	TIMING_TOC(TIMING_INIT1);
	cft_lap("init_and_lock");

	TIMING_TIC(TIMING_GRID);
	// First do a gridding pre-correction on the real-space map:
	// Divide by the inverse Fourier transform of the interpolator in Fourier-space
	// 10feb11: at least in 2D case, this seems to be the wrong thing to do!!!
	// TODO: check what is best for subtomo!
	// The FINUFFT interpolator evaluates the exact band-limited interpolant, so it
	// convolves the map with nothing and there is no interpolator transfer function
	// to divide out.  Applying the trilinear sinc^2 pre-correction here would be an
	// unmatched sharpening of the reference.
	MultidimArray<RFLOAT> vol_gridded;
	const MultidimArray<RFLOAT> *vol_src = &vol_in;
	if (do_gridding && interpolator != FINUFFT)// && data_dim != 3)
	{
		if(do_heavy)
#if defined _CUDA_ENABLED || defined _HIP_ENABLED
			if(do_gpu)
			{
				vol_in.setXmippOrigin();
				run_griddingCorrect(~dvol, interpolator, (RFLOAT)(ori_size * padding_factor), r_min_nn,
							    XSIZE(vol_in), YSIZE(vol_in), ZSIZE(vol_in));
			}
			else
#endif
			{
				vol_gridded = vol_in;
				griddingCorrect(vol_gridded);
				vol_src = &vol_gridded;
			}
		else
			vol_in.setXmippOrigin();
	}
	else
	{
		vol_in.setXmippOrigin();
	}

	TIMING_TOC(TIMING_GRID);
	cft_lap("grid");

	TIMING_TIC(TIMING_PAD);

	// Pad translated map with zeros
	vol_in.setXmippOrigin();
	Mpad.setXmippOrigin();
	// 3D maps on the CPU: the padded map is mostly zeros and only a sphere of its transform is kept, so transform
	// the lines that matter one by one (prunedTransform) and never touch Mpad and Faux, two arrays of several GB.
	// RELION_PRUNED_FT=0 goes back to the transform of the whole padded map.
	const bool pruned = relionPrunedFt() && do_heavy && !do_gpu && ref_dim == 3 &&
	                    STARTINGZ(*vol_src) >= STARTINGZ(Mpad) && FINISHINGZ(*vol_src) <= FINISHINGZ(Mpad) &&
	                    STARTINGY(*vol_src) >= STARTINGY(Mpad) && FINISHINGY(*vol_src) <= FINISHINGY(Mpad) &&
	                    STARTINGX(*vol_src) >= STARTINGX(Mpad) && FINISHINGX(*vol_src) <= FINISHINGX(Mpad);
	if(do_heavy && !pruned)
	{
#if defined _CUDA_ENABLED || defined _HIP_ENABLED
		if(do_gpu)
		{
			dMpad.accAlloc();
#ifdef _CUDA_ENABLED
			if (inplace_ft)
				run_padTranslatedMapPitched(~dvol, ~dMpad,
					STARTINGX(vol_in),FINISHINGX(vol_in),STARTINGY(vol_in),FINISHINGY(vol_in),STARTINGZ(vol_in),FINISHINGZ(vol_in),
					STARTINGX(Mpad),  FINISHINGX(Mpad),  STARTINGY(Mpad),  FINISHINGY(Mpad),  STARTINGZ(Mpad),  FINISHINGZ(Mpad),
					(size_t)(2*(padoridim/2+1)));
			else
#endif
			run_padTranslatedMap(~dvol, ~dMpad,
				STARTINGX(vol_in),FINISHINGX(vol_in),STARTINGY(vol_in),FINISHINGY(vol_in),STARTINGZ(vol_in),FINISHINGZ(vol_in),   //Input dimensions
				STARTINGX(Mpad),  FINISHINGX(Mpad),  STARTINGY(Mpad),  FINISHINGY(Mpad),  STARTINGZ(Mpad),  FINISHINGZ(Mpad)      //Output dimensions
				);
			dvol.freeDevice();
		}
		else
#endif
		{
			// This will also work for 2D; every element is copied independently
			const int nt = relionBulkThreads(MULTIDIM_SIZE(Mpad));
			{
				// Mpad was only reshaped above: zero it here, over threads
				const long int nyx = YXSIZE(Mpad);
				#pragma omp parallel for num_threads(nt) if(nt > 1)
				for (long int k = 0; k < ZSIZE(Mpad); k++)
					memset(&DIRECT_A3D_ELEM(Mpad, k, 0, 0), 0, nyx * sizeof(RFLOAT));
			}
			#pragma omp parallel for num_threads(nt) if(nt > 1)
			for (long int k = STARTINGZ(*vol_src); k <= FINISHINGZ(*vol_src); k++)
			for (long int i = STARTINGY(*vol_src); i <= FINISHINGY(*vol_src); i++)
			for (long int j = STARTINGX(*vol_src); j <= FINISHINGX(*vol_src); j++)
				A3D_ELEM(Mpad, k, i, j) = A3D_ELEM(*vol_src, k, i, j);
		}
	}
	TIMING_TOC(TIMING_PAD);
	cft_lap("pad");

	TIMING_TIC(TIMING_TRANS);
	// Calculate the oversampled Fourier transform
	if(do_heavy)
#ifdef _CUDA_ENABLED
		if(do_gpu)
		{
			if (inplace_ft)
				dFaux.setDevicePtr((Complex*)~dMpad); // the transform of dMpad lands in its own memory
			else
				dFaux.accAlloc();
			cufftResult err = CUFFT_SUCCESS;
			cufftHandle plan = 0;

			if (slab_ft)
			{
				AccPtr<char> slab_ws = ptrFactory.make<char>(std::max(ws_sz, (size_t) 1));
				slab_ws.accAlloc();
				cufftSetWorkArea(slab_plan2d, ~slab_ws);
				cufftSetWorkArea(slab_plan1d, ~slab_ws);
				gpuMemTrace("reference transform: slab buffers and work area in place", (double) ws_sz);
				if(sizeof(RFLOAT) == sizeof(double))
				{
					for (int k = 0; k < padoridim && err == CUFFT_SUCCESS; k++) // one z-slice at a time: the work area of a batch grows with it
						err = cufftExecD2Z(slab_plan2d, (cufftDoubleReal*)~dMpad + (size_t)k*padoridim*(2*(padoridim/2+1)),
						                   (cufftDoubleComplex*)~dFaux + (size_t)k*padoridim*(padoridim/2+1));
					if(err == CUFFT_SUCCESS)
						for (int j = 0; j < padoridim && err == CUFFT_SUCCESS; j++) // the columns of one row (of x) at a time, for the same reason
							err = cufftExecZ2Z(slab_plan1d, (cufftDoubleComplex*)~dFaux + (size_t)j*(padoridim/2+1),
							                   (cufftDoubleComplex*)~dFaux + (size_t)j*(padoridim/2+1), CUFFT_FORWARD);
				}
				else
				{
					for (int k = 0; k < padoridim && err == CUFFT_SUCCESS; k++)
						err = cufftExecR2C(slab_plan2d, (cufftReal*)~dMpad + (size_t)k*padoridim*(2*(padoridim/2+1)),
						                   (cufftComplex*)~dFaux + (size_t)k*padoridim*(padoridim/2+1));
					if(err == CUFFT_SUCCESS)
						for (int j = 0; j < padoridim && err == CUFFT_SUCCESS; j++)
							err = cufftExecC2C(slab_plan1d, (cufftComplex*)~dFaux + (size_t)j*(padoridim/2+1),
							                   (cufftComplex*)~dFaux + (size_t)j*(padoridim/2+1), CUFFT_FORWARD);
				}
				if(err != CUFFT_SUCCESS)
					REPORT_ERROR("failed to exec slab fft");
				HANDLE_ERROR(cudaDeviceSynchronize());
				if (!(using_cache && cache->slab_plan2d == slab_plan2d))
				{
					cufftDestroy(slab_plan2d);
					cufftDestroy(slab_plan1d);
				}
				slab_ws.freeIfSet();
			}
			else
			{

			// Work area from the pool, the plan made before when the lean way is on
			AccPtr<char> fft_ws = ptrFactory.make<char>(std::max(ws_sz, (size_t) 1));
			if (have_lean_plan)
			{
				plan = lean_plan;
				fft_ws.accAlloc();
				cufftSetWorkArea(plan, ~fft_ws);
			}
			else
			{
				err = cufftCreate(&plan);
				if(err != CUFFT_SUCCESS)
					REPORT_ERROR("failed to create cufft plan");
				cufftSetAutoAllocation(plan, 0); // do not allocate work area
				//Allocate space with smart allocator
				fft_ws.accAlloc();
				cufftSetWorkArea(plan, ~fft_ws);
				err = cufftMakePlanMany(plan, ref_dim, n, NULL, 0, 0, NULL, 0, 0, cufft_type, 1, &ws_sz);
				if(err != CUFFT_SUCCESS)
					REPORT_ERROR("failed to create cufft plan");
			}
			gpuMemTrace("reference transform: buffers and work area in place", (double) ws_sz);

			// do inverse FFT (dMpad->dFaux)
			if(sizeof(RFLOAT) == sizeof(double))
				err = cufftExecD2Z(plan,(cufftDoubleReal*)~dMpad, (cufftDoubleComplex*)~dFaux);
			else
				err = cufftExecR2C(plan,(cufftReal*)~dMpad, (cufftComplex*)~dFaux);
			if(err != CUFFT_SUCCESS)
				REPORT_ERROR("failed to exec fft");
			// deallocate plan, free mem (or retain in cache across classes)
			if (using_cache && !have_lean_plan && !cache->has_plan)
			{
				cache->has_plan = true;
				cache->ref_dim = ref_dim;
				cache->padoridim = padoridim;
				cache->cufft_type = cufft_type;
				cache->have_lean_plan = true;
				cache->inplace_ft = inplace_ft;
				cache->slab_ft = false;
				cache->ws_sz = std::max(ws_sz, fft_ws.getSize());
				cache->lean_plan = plan;
			}
			else if (!(using_cache && cache->lean_plan == plan))
			{
				cufftDestroy(plan);
			}
			fft_ws.freeIfSet();
			}

			size_t normfft = (size_t)padoridim*(size_t)padoridim;
			if(ref_dim == 3) normfft *= (size_t)padoridim;

			if(ref_dim == 2) Faux.reshape(padoridim,(padoridim/2+1));
			if(ref_dim == 3) Faux.reshape(padoridim,padoridim,(padoridim/2+1));

			scale((RFLOAT*)~dFaux, 2*dFaux.getSize(), 1./(RFLOAT)normfft);
		}
		else
#elif _HIP_ENABLED
		if(do_gpu)
		{
			dFaux.accAlloc();
			hipfftResult err;
			hipfftHandle plan;

			err = hipfftCreate(&plan);
			if(err != HIPFFT_SUCCESS)
				REPORT_ERROR("failed to create hipfft plan");
			hipfftSetAutoAllocation(plan, 0); // do not allocate work area
			//Allocate space with smart allocator
			// AccPtr<char> fft_ws = ptrFactory.make<char>(ws_sz);
			// fft_ws.accAlloc();
			// hipfftSetWorkArea(plan, ~fft_ws);
			err = hipfftMakePlanMany(plan, ref_dim, n, NULL, 0, 0, NULL, 0, 0, hipfft_type, 1, &ws_sz);
			if(err != HIPFFT_SUCCESS)
				REPORT_ERROR("failed to create hipfft plan");

			// do inverse FFT (dMpad->dFaux)
			if(sizeof(RFLOAT) == sizeof(double))
				err = hipfftExecD2Z(plan,(hipfftDoubleReal*)~dMpad, (hipfftDoubleComplex*)~dFaux);
			else
				err = hipfftExecR2C(plan,(hipfftReal*)~dMpad, (hipfftComplex*)~dFaux);
			if(err != HIPFFT_SUCCESS)
				REPORT_ERROR("failed to exec fft");
			// deallocate plan, free mem
			hipfftDestroy(plan);
			// fft_ws.freeIfSet();

			size_t normfft = (size_t)padoridim*(size_t)padoridim;
			if(ref_dim == 3) normfft *= (size_t)padoridim;

			if(ref_dim == 2) Faux.reshape(padoridim,(padoridim/2+1));
			if(ref_dim == 3) Faux.reshape(padoridim,padoridim,(padoridim/2+1));

			scale((RFLOAT*)~dFaux, 2*dFaux.getSize(), 1./(RFLOAT)normfft);
		}
		else
#endif
		if (!pruned)
			transformer.FourierTransform(Mpad, Faux, false);
	TIMING_TOC(TIMING_TRANS);
	cft_lap("fft");

	TIMING_TIC(TIMING_CENTER);
	// Translate padded map to put origin of FT in the center
	if(do_heavy)
#if defined _CUDA_ENABLED || defined _HIP_ENABLED
		if(do_gpu)
		{
			run_CenterFFTbySign(~dFaux, XSIZE(Faux), YSIZE(Faux), ZSIZE(Faux));
		}
		else
#endif
		if (!pruned)
			CenterFFTbySign(Faux);
	TIMING_TOC(TIMING_CENTER);
	cft_lap("center");

	TIMING_TIC(TIMING_INIT2);
	// Free memory: Mpad no longer needed
#if defined _CUDA_ENABLED || defined _HIP_ENABLED
	if (!inplace_ft) // in place, dMpad is dFaux
		dMpad.freeIfSet();
#endif
	Mpad.clear();

	// Resize data array to the right size and initialise to zero. On the GPU path the device
	// array is zeroed and copied back over every element of data, so zeroing the host array
	// first (a fresh allocation page-faults about a third of a second per reference) is wasted.
#if defined _CUDA_ENABLED || defined _HIP_ENABLED
	if (do_heavy && do_gpu && !rect)
		initialiseData(current_size, false);
	else
#endif
		initZeros(current_size);
	cft_lap("init2a_host_data");

	// Fill data only for those points with distance to origin less than max_r
	// (other points will be zero because of initZeros() call above
	// Also calculate radial power spectrum
#if defined _CUDA_ENABLED || defined _HIP_ENABLED
	int fourier_mask_sz = (do_fourier_mask)?MULTIDIM_SIZE(*fourier_mask):16;
	int fmXsz, fmYsz, fmZsz;
	const bool data_chunked = do_heavy && do_gpu && ref_dim == 3 && slab_dchunks > 1;
	const size_t data_planes = (size_t)ZSIZE(data), data_plane_n = (size_t)YSIZE(data)*(size_t)(YSIZE(data)/2 + 1);
	const size_t data_chunk_planes = data_chunked ? (data_planes + slab_dchunks - 1) / slab_dchunks : data_planes;
	AccPtr<Complex> ddata = ptrFactory.make<Complex>(data_chunked ? data_chunk_planes * data_plane_n : (size_t)MULTIDIM_SIZE(data));
	AccPtr<RFLOAT> dfourier_mask = ptrFactory.make<RFLOAT>(fourier_mask_sz);
	AccPtr<RFLOAT> dpower_spectrum = ptrFactory.make<RFLOAT>(ori_size / 2 + 1);
	AccPtr<RFLOAT> dcounter = ptrFactory.make<RFLOAT>(ori_size / 2 + 1);

	if(do_heavy && do_gpu){
		ddata.accAlloc();
		cft_lap("init2b_dev_alloc");
		dpower_spectrum.accAlloc();
		dcounter.accAlloc();
		ddata.deviceInit(0);
		cft_lap("init2c_dev_memset");
		dpower_spectrum.deviceInit(0);
		dcounter.deviceInit(0);
		dfourier_mask.accAlloc();
		fmXsz = fmYsz = fmZsz = 0;
		if(do_fourier_mask)
		{
			dfourier_mask.setHostPtr(MULTIDIM_ARRAY(*fourier_mask));
			dfourier_mask.cpToDevice();
			fmXsz = XSIZE(*fourier_mask);
			fmYsz = YSIZE(*fourier_mask);
			fmZsz = ZSIZE(*fourier_mask);
		}
	}
#endif
	power_spectrum.initZeros(ori_size / 2 + 1);
	MultidimArray<RFLOAT> counter(power_spectrum);
	counter.initZeros();
	TIMING_TOC(TIMING_INIT2);
	cft_lap("init2_initZeros");

	TIMING_TIC(TIMING_FAUX);
	int max_r2 = ROUND(r_max * padding_factor) * ROUND(r_max * padding_factor);
	int min_r2 = -1;
	if (min_ires > 0)
	{
		min_r2 = ROUND(min_ires * padding_factor) * ROUND(min_ires * padding_factor);
	}

	if(do_heavy)
	{
		RFLOAT weight = 1.;
#if defined _CUDA_ENABLED || defined _HIP_ENABLED
		if(do_gpu)
		{
			if (data_chunked)
			{
#ifdef _CUDA_ENABLED
				for (size_t z0 = 0; z0 < data_planes; z0 += data_chunk_planes)
				{
					const size_t z1 = std::min(data_planes, z0 + data_chunk_planes);
					if (z0 > 0)
						HANDLE_ERROR(cudaMemset(~ddata, 0, data_chunk_planes * data_plane_n * sizeof(Complex)));
					run_calcPowerSpectrum(~dFaux, padoridim, ~ddata, YSIZE(data), ~dpower_spectrum, ~dcounter,
										  max_r2, min_r2, normfft, padding_factor, weight,
										  ~dfourier_mask, fmXsz, fmYsz, fmZsz, do_fourier_mask, ref_dim == 3, (int) z0, (int) z1);
					HANDLE_ERROR(cudaStreamSynchronize(cudaStreamPerThread));
					HANDLE_ERROR(pinnedBigDownload(MULTIDIM_ARRAY(data) + z0 * data_plane_n, ~ddata, (z1 - z0) * data_plane_n * sizeof(Complex)));
				}
#endif
			}
			else
			{
			run_calcPowerSpectrum(~dFaux, padoridim, ~ddata, YSIZE(data), ~dpower_spectrum, ~dcounter,
								  max_r2, min_r2, normfft, padding_factor, weight,
								  ~dfourier_mask, fmXsz, fmYsz, fmZsz, do_fourier_mask, ref_dim == 3);
#ifdef _CUDA_ENABLED
			HANDLE_ERROR(cudaStreamSynchronize(cudaStreamPerThread));
			HANDLE_ERROR(pinnedBigDownload(MULTIDIM_ARRAY(data), ~ddata, ddata.getSize() * sizeof(Complex)));
#else
			ddata.setHostPtr(MULTIDIM_ARRAY(data));
			ddata.cpToHost();
#endif
			}
			dfourier_mask.freeIfSet();
		}
		else
#endif
		if (pruned)
			prunedTransform(*vol_src, padoridim, max_r2, min_r2, normfft, fourier_mask, power_spectrum, counter);
		else
		{
		// Three passes, with the same result as the original single loop: (1) set the data array, every
		// element independently, over threads; (2) the power spectrum, a sum, in the original order on
		// one thread; (3) the high-pass filter, applied only after the power spectrum.
		const int nt = relionBulkThreads(MULTIDIM_SIZE(Faux));
		#pragma omp parallel for num_threads(nt) if(nt > 1)
		for (long int k = 0; k < ZSIZE(Faux); k++)
		{
			const long int kp = (k < XSIZE(Faux)) ? k : k - ZSIZE(Faux);
			for (long int i = 0; i < YSIZE(Faux); i++)
			{
				const long int ip = (i < XSIZE(Faux)) ? i : i - YSIZE(Faux);
				for (long int j = 0, jp = 0; j < XSIZE(Faux); j++, jp = j)
				{
					const int r2 = kp*kp + ip*ip + jp*jp;
					// The Fourier Transforms are all "normalised" for 2D transforms of size = ori_size x ori_size
					if (r2 <= max_r2)
					{
						const RFLOAT w = (do_fourier_mask) ? FFTW_ELEM(*fourier_mask, ROUND(kp/padding_factor), ROUND(ip/padding_factor), ROUND(jp/padding_factor)) : weight;
						A3D_ELEM(data, kp, ip, jp) = w * DIRECT_A3D_ELEM(Faux, k, i, j) * normfft;
					}
				}
			}
		}
		FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM(Faux) // This will also work for 2D
		{
			int r2 = kp*kp + ip*ip + jp*jp;
			if (r2 <= max_r2)
			{
				if (do_fourier_mask) weight = FFTW_ELEM(*fourier_mask, ROUND(kp/padding_factor), ROUND(ip/padding_factor), ROUND(jp/padding_factor));
				// Calculate power spectrum
				int ires = ROUND( sqrt((RFLOAT)r2) / padding_factor );
				// Factor two because of two-dimensionality of the complex plane
				DIRECT_A1D_ELEM(power_spectrum, ires) += norm(A3D_ELEM(data, kp, ip, jp)) / 2.;
				DIRECT_A1D_ELEM(counter, ires) += weight;
			}
		}
		// Apply high pass filter of the reference only after calculating the power spectrum
		// (only the box around that small sphere needs to be visited)
		if (min_r2 >= 0)
		{
			const long int rmin = (long int)sqrt((double)min_r2) + 1;
			FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM(Faux) // This will also work for 2D
			{
				if (ABS(kp) > rmin || ABS(ip) > rmin || jp > rmin)
					break;   // the rest of this row is outside as well
				int r2 = kp*kp + ip*ip + jp*jp;
				if (r2 <= max_r2 && r2 <= min_r2)
					A3D_ELEM(data, kp, ip, jp) = 0;
			}
		}
		}
	}
	TIMING_TOC(TIMING_FAUX);
	cft_lap("fill_data_and_copy");

	/*
	FourierTransformer ft2;
	MultidimArray<Complex> Faux2(padding_factor * ori_size, (padding_factor * ori_size)/2+1);
	Image<RFLOAT> tt2(padding_factor * ori_size, padding_factor * ori_size);
	decenter(data, Faux2, max_r2);
	CenterFFTbySign(Faux2);
	windowFourierTransform(Faux2, padding_factor * ori_size);
	ft2.inverseFourierTransform(Faux2, tt2());
	tt2().setXmippOrigin();
	tt2().window(FIRST_XMIPP_INDEX(ori_size), FIRST_XMIPP_INDEX(ori_size), LAST_XMIPP_INDEX(ori_size), LAST_XMIPP_INDEX(ori_size));
	tt2.write("Fdata_proj.spi");
	std::cerr << "written Fdata_proj.spi" << std::endl;
	REPORT_ERROR("STOP");
	*/

	TIMING_TIC(TIMING_POW);
	// Calculate radial average of power spectrum
	if(do_heavy)
	{
#if defined _CUDA_ENABLED || defined _HIP_ENABLED
		if(do_gpu)
		{
			run_updatePowerSpectrum(~dcounter, dcounter.getSize(), ~dpower_spectrum);
			dpower_spectrum.setHostPtr(MULTIDIM_ARRAY(power_spectrum));
			dpower_spectrum.cpToHost();
		}
		else
#endif
		FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY1D(power_spectrum)
		{
			if (DIRECT_A1D_ELEM(counter, i) < 1.)
				DIRECT_A1D_ELEM(power_spectrum, i) = 0.;
			else
				DIRECT_A1D_ELEM(power_spectrum, i) /= DIRECT_A1D_ELEM(counter, i);
		}
	}
	TIMING_TOC(TIMING_POW);
	cft_lap("power");

	TIMING_TOC(TIMING_TOP);
#if defined _CUDA_ENABLED || defined _HIP_ENABLED
	ddata.freeIfSet();
	dpower_spectrum.freeIfSet();
	dcounter.freeIfSet();
	dvol.freeIfSet();
	dMpad.freeIfSet();
	dFaux.freeIfSet();

	if(allocator != NULL)
	{
#ifdef _CUDA_ENABLED
		if (using_cache && cache->allocator == allocator)
		{
			HANDLE_ERROR(cudaStreamSynchronize(0));
			allocator->syncReadyEvents();
		}
		else
#endif
		{
			delete allocator;
#ifdef _CUDA_ENABLED
			gpuMemTrace("reference transform: block given back");
#endif
			if (semop(semid, &op_unlock[0], 1) < 0)
				REPORT_ERROR("semop unlock error");
		}
	}
#endif
	cft_lap("free_unlock");
	if (cft_tm && do_heavy)
	{
		fprintf(stderr, "CFT_TIMING gpu=%d", (int) do_gpu);
		for (auto &l : cft_laps) fprintf(stderr, " %s=%.0f", l.first, l.second);
		fprintf(stderr, " ms\n");
	}

	// Build the conjugate-domain mode array that the FINUFFT interpolator evaluates: from the map
	// (vol_in is not changed above when interpolator == FINUFFT), unless a Fourier mask or a minimum
	// resolution made `data` differ from the map's transform
	if (do_heavy && interpolator == FINUFFT)
	{
		if (!do_fourier_mask && min_ires <= 0)
			prepareFinufft(&vol_in, normfft);
		else
			prepareFinufft();
	}

	vol_in.xinit = orig_vol_xinit;
	vol_in.yinit = orig_vol_yinit;
	vol_in.zinit = orig_vol_zinit;

#ifdef PROJ_TIMING
	proj_timer.printTimes(false);
#endif

}

// The transform is separable: lines along x, then y, then z. The lines through the padding only are zero and are
// not transformed, and neither is anything that ends outside the sphere. With padding 2 that leaves about a
// fifth of the work. The idea is that of the pruned reference transform of RELION-5 Neon (LabBMH/relion-5-neon,
// after moritztng/tt-cryo); here the result of the x and y transforms waits in the output array itself where it
// fits, so that no other large array is needed.
void Projector::prunedTransform(const MultidimArray<RFLOAT> &vol, long int N, long int max_r2, long int min_r2, RFLOAT normfft,
                                const MultidimArray<RFLOAT> *fourier_mask, MultidimArray<RFLOAT> &power_spectrum,
                                MultidimArray<RFLOAT> &counter)
{
	const long int nz = ZSIZE(vol), ny = YSIZE(vol), nx = XSIZE(vol);
	const long int first = FIRST_XMIPP_INDEX(N); // the origin of the padded map
	const long int offz = STARTINGZ(vol) - first, offy = STARTINGY(vol) - first, offx = STARTINGX(vol) - first;

	// The frequencies of the padded transform that reach into the sphere, in FFTW's order (N/2 has the positive sign)
	std::vector<long int> freq;
	for (long int m = 0; m < N; m++)
	{
		const long int f = (m <= N / 2) ? m : m - N;
		if (f * f <= max_r2) freq.push_back(f);
	}
	const long int M = freq.size();
	auto index = [N](long int f) { return (f < 0) ? f + N : f; };
	// For each y frequency: how many x frequencies are inside
	std::vector<long int> row_len(M);
	long int longest = 0;
	for (long int m = 0; m < M; m++)
	{
		long int l = 0;
		while (l <= N / 2 && l * l + freq[m] * freq[m] <= max_r2) l++;
		row_len[m] = l;
		longest = std::max(longest, l);
	}
	// The shell of every squared radius
	std::vector<int> shell(max_r2 + 1);
	for (long int r2 = 0; r2 <= max_r2; r2++)
		shell[r2] = ROUND(sqrt((RFLOAT)r2) / padding_factor);
	const long int nshell = XSIZE(power_spectrum);

	// Between the y and the z transforms: slice z of the map, at the y and x frequencies. In `data` where it has enough planes
	const bool in_place = (nz <= ZSIZE(data));
	MultidimArray<Complex> own;
	if (!in_place) own.resizeNoCp(nz, YSIZE(data), XSIZE(data));
	MultidimArray<Complex> &mid = in_place ? data : own;
	const long int plane = YXSIZE(data), width = XSIZE(data);
	auto row = [&](long int m) { return (freq[m] - STARTINGY(data)) * width; };

	const FftLine line_x(N, FftLine::REAL_TO_COMPLEX), line_yz(N, FftLine::FORWARD);
	const RFLOAT scale = (RFLOAT)1. / ((RFLOAT)N * (RFLOAT)N * (RFLOAT)N);

	const int block = 16;               // lines gathered and scattered together, for the cache
	const long int stride = N + 8;      // the lines of a block are not a multiple of the page size apart
	std::vector<RFLOAT> row_power(M * nshell, 0.), row_count(M * nshell, 0.);

	const int nt = relionBulkThreads((size_t)N * N * N);
	#pragma omp parallel num_threads(nt) if(nt > 1)
	{
		std::vector<Complex> space(2 * block * stride + ny * longest + 2 * stride + 16);
		Complex *in = (Complex*)(((uintptr_t)space.data() + 63) / 64 * 64);
		Complex *out = in + block * stride, *slice = out + block * stride, *line = slice + (ny * longest + 1) / 2 * 2;
		RFLOAT *real_line = (RFLOAT*)line;
		Complex *line_out = line + (N / 2 + 1 + 1) / 2 * 2;

		// x and y, slice by slice
		#pragma omp for schedule(static)
		for (long int z = 0; z < nz; z++)
		{
			for (long int i = 0; i < N; i++) real_line[i] = 0.;
			for (long int y = 0; y < ny; y++)
			{
				memcpy(real_line + offx, &DIRECT_A3D_ELEM(vol, z, y, 0), nx * sizeof(RFLOAT));
				line_x.execute(real_line, line_out);
				memcpy((void*)(slice + y * longest), (const void*)line_out, longest * sizeof(Complex));
			}
			memset((void*)in, 0, block * stride * sizeof(Complex));
			for (long int j0 = 0; j0 < longest; j0 += block)
			{
				const int nb = std::min((long int)block, longest - j0);
				for (long int y = 0; y < ny; y++)
					for (int b = 0; b < nb; b++)
						in[b * stride + offy + y] = slice[y * longest + j0 + b];
				for (int b = 0; b < nb; b++)
					line_yz.execute(in + b * stride, out + b * stride);
				for (long int m = 0; m < M; m++)
				{
					Complex *to = MULTIDIM_ARRAY(mid) + z * plane + row(m) + j0;
					const long int i = index(freq[m]);
					const int nb_in = std::min((long int)nb, row_len[m] - j0);
					for (int b = 0; b < nb_in; b++)
						to[b] = out[b * stride + i];
				}
			}
		}

		// z, all lines with the same y frequency together
		memset((void*)in, 0, block * stride * sizeof(Complex));
		#pragma omp for schedule(dynamic, 4)
		for (long int m = 0; m < M; m++)
		{
			const long int ip = freq[m];
			RFLOAT *power = &row_power[m * nshell], *count = &row_count[m * nshell];
			for (long int j0 = 0; j0 < row_len[m]; j0 += block)
			{
				const int nb = std::min((long int)block, row_len[m] - j0);
				for (long int z = 0; z < nz; z++)
				{
					Complex *from = MULTIDIM_ARRAY(mid) + z * plane + row(m) + j0;
					for (int b = 0; b < nb; b++)
					{
						in[b * stride + offz + z] = from[b];
						if (in_place) from[b] = 0.;
					}
				}
				for (int b = 0; b < nb; b++)
					line_yz.execute(in + b * stride, out + b * stride);
				for (long int k = 0; k < M; k++)
				{
					const long int kp = freq[k], kz = index(kp), r2_ki = kp * kp + ip * ip;
					Complex *to = MULTIDIM_ARRAY(data) + (kp - STARTINGZ(data)) * plane + row(m) + j0;
					for (int b = 0; b < nb; b++)
					{
						const long int jp = j0 + b, r2 = r2_ki + jp * jp;
						if (r2 > max_r2) break;
						const RFLOAT w = (fourier_mask != NULL) ? FFTW_ELEM(*fourier_mask, ROUND(kp/padding_factor), ROUND(ip/padding_factor), ROUND(jp/padding_factor)) : (RFLOAT)1.;
						// The origin of the map is the middle of the padded box: the sign alternates (CenterFFTbySign)
						const RFLOAT f = ((kp ^ ip ^ jp) & 1) ? -scale : scale;
						const Complex v = w * (f * out[b * stride + kz]) * normfft;
						// Factor two because of two-dimensionality of the complex plane
						power[shell[r2]] += norm(v) / 2.;
						count[shell[r2]] += w;
						// The high-pass filter does not affect the power spectrum
						to[b] = (r2 <= min_r2) ? Complex(0., 0.) : v;
					}
				}
			}
		}
	}

	// Summed per y frequency and in their order: the same for any number of threads
	for (long int m = 0; m < M; m++)
		for (long int s = 0; s < nshell; s++)
		{
			DIRECT_A1D_ELEM(power_spectrum, s) += row_power[m * nshell + s];
			DIRECT_A1D_ELEM(counter, s) += row_count[m * nshell + s];
		}
}

void Projector::griddingCorrect(MultidimArray<RFLOAT> &vol_in)
{
	// Correct real-space map by dividing it by the Fourier transform of the interpolator(s)
	vol_in.setXmippOrigin();

	// FINUFFT has no interpolation kernel to correct for; see computeFourierTransformMap()
	if (interpolator == FINUFFT)
		return;

	const bool use_sinc = (interpolator==NEAREST_NEIGHBOUR && r_min_nn == 0);
	if (!use_sinc && !(interpolator==TRILINEAR || (interpolator==NEAREST_NEIGHBOUR && r_min_nn > 0)))
		REPORT_ERROR("BUG Projector::griddingCorrect: unrecognised interpolator scheme.");

	// Every voxel is corrected independently, so the result does not depend on the threads
	const int nt = relionBulkThreads(MULTIDIM_SIZE(vol_in));
	#pragma omp parallel for num_threads(nt) if(nt > 1)
	for (long int k = STARTINGZ(vol_in); k <= FINISHINGZ(vol_in); k++)
	for (long int i = STARTINGY(vol_in); i <= FINISHINGY(vol_in); i++)
	for (long int j = STARTINGX(vol_in); j <= FINISHINGX(vol_in); j++)
	{
		RFLOAT r = sqrt((RFLOAT)(k*k+i*i+j*j));
		// if r==0: do nothing (i.e. divide by 1)
		if (r > 0.)
		{
			RFLOAT rval = r / (ori_size * padding_factor);
			RFLOAT sinc = sin(PI * rval) / ( PI * rval);
			//RFLOAT ftblob = blob_Fourier_val(rval, blob) / blob_Fourier_val(0., blob);
			// Interpolation (goes with "interpolator") to go from arbitrary to fine grid
			if (use_sinc)
			{
				// NN interpolation is convolution with a rectangular pulse, which FT is a sinc function
				A3D_ELEM(vol_in, k, i, j) /= sinc;
			}
			else
			{
				// trilinear interpolation is convolution with a triangular pulse, which FT is a sinc^2 function
				A3D_ELEM(vol_in, k, i, j) /= sinc * sinc;
			}
//#define DEBUG_GRIDDING_CORRECT
#ifdef DEBUG_GRIDDING_CORRECT
			if (k==0 && i==0 && j > 0)
				std::cerr << " j= " << j << " sinc= " << sinc << std::endl;
#endif
		}
	}
}


// ===========================================================================
//  FINUFFT central-slice extraction
// ===========================================================================
//
// The trilinear branches below approximate the value of `data` at the rotated,
// non-integer position (xp, yp, zp) with an 8-point stencil.  The FINUFFT
// branches instead evaluate the exact band-limited interpolant of `data`, using
// the real-space mode array built by prepareFinufft().  See src/relion_finufft.h
// for the derivation; the short version is that the mode array is the *inverse*
// DFT of `data`, so the half-Hermitian storage of `data` needs no sign-splitting
// of the query points.
//
// Because a FINUFFT type-2 call costs one FFT of its internal upsampled grid
// regardless of how many points it evaluates, the query points are collected
// first and evaluated in a single call.  get2DFourierTransformMany() extends
// that over many orientations at once, which is where the real saving is.

namespace
{

struct FinufftQueryPoints
{
	std::vector<RFLOAT> qx, qy, qz;
	// Where each evaluated sample goes.  The output arrays must not be resized
	// between collection and scattering.
	std::vector<Complex*> dst;

	size_t size() const { return dst.size(); }
};

void collectProjectPoints(const Projector& proj, MultidimArray<Complex>& f2d,
		Matrix2D<RFLOAT>& A, FinufftQueryPoints& pts)
{
	Matrix2D<RFLOAT> Ainv = A.inv();
	Ainv *= (RFLOAT)proj.padding_factor;

	const int r_max_out = XSIZE(f2d) - 1;
	const int r_max_out_2 = r_max_out * r_max_out;

	const int r_max_ref = proj.r_max * proj.padding_factor;
	const int r_max_ref_2 = r_max_ref * r_max_ref;

	for (int i = 0; i < YSIZE(f2d); i++)
	{
		const int y = (i <= r_max_out) ? i : i - YSIZE(f2d);
		const int y2 = y * y;

		const int x_max = FLOOR(sqrt((RFLOAT)(r_max_out_2 - y2)));

		for (int x = 0; x <= x_max; x++)
		{
			const RFLOAT xp = Ainv(0,0) * x + Ainv(0,1) * y;
			const RFLOAT yp = Ainv(1,0) * x + Ainv(1,1) * y;
			const RFLOAT zp = Ainv(2,0) * x + Ainv(2,1) * y;

			const RFLOAT r_ref_2 = xp*xp + yp*yp + zp*zp;
			if (r_ref_2 > r_max_ref_2) continue;

			pts.qx.push_back(xp);
			pts.qy.push_back(yp);
			pts.qz.push_back(zp);
			pts.dst.push_back(&DIRECT_A2D_ELEM(f2d, i, x));
		}
	}
}

void collectRotate2DPoints(const Projector& proj, MultidimArray<Complex>& f2d,
		Matrix2D<RFLOAT>& A, FinufftQueryPoints& pts)
{
	Matrix2D<RFLOAT> Ainv = A.inv();
	Ainv *= (RFLOAT)proj.padding_factor;

	const int r_max_out = XSIZE(f2d) - 1;
	const int r_max_out_2 = r_max_out * r_max_out;

	const int r_max_ref = proj.r_max * proj.padding_factor;
	const int r_max_ref_2 = r_max_ref * r_max_ref;

	for (int i = 0; i < YSIZE(f2d); i++)
	{
		const int y = (i <= r_max_out) ? i : i - YSIZE(f2d);
		const int y2 = y * y;

		const int x_max = FLOOR(sqrt((RFLOAT)(r_max_out_2 - y2)));

		for (int x = 0; x <= x_max; x++)
		{
			const RFLOAT xp = Ainv(0,0) * x + Ainv(0,1) * y;
			const RFLOAT yp = Ainv(1,0) * x + Ainv(1,1) * y;

			const int r_ref_2 = xp*xp + yp*yp;
			if (r_ref_2 > r_max_ref_2) continue;

			pts.qx.push_back(xp);
			pts.qy.push_back(yp);
			pts.dst.push_back(&DIRECT_A2D_ELEM(f2d, i, x));
		}
	}
}

void collectRotate3DPoints(const Projector& proj, MultidimArray<Complex>& f3d,
		Matrix2D<RFLOAT>& A, FinufftQueryPoints& pts)
{
	Matrix2D<RFLOAT> Ainv = A.inv();
	Ainv *= (RFLOAT)proj.padding_factor;

	const int r_max_out = XSIZE(f3d) - 1;
	const int r_max_out_2 = r_max_out * r_max_out;

	const int r_max_ref = proj.r_max * proj.padding_factor;
	const int r_max_ref_2 = r_max_ref * r_max_ref;

	for (int k = 0; k < ZSIZE(f3d); k++)
	{
		const int z = (k <= r_max_out) ? k : k - ZSIZE(f3d);
		const int z2 = z * z;

		for (int i = 0; i < YSIZE(f3d); i++)
		{
			const int y = (i <= r_max_out) ? i : i - YSIZE(f3d);
			const int yz2 = y * y + z2;

			if (yz2 > r_max_out_2) continue;

			const int x_max = FLOOR(sqrt((RFLOAT)(r_max_out_2 - yz2)));

			for (int x = 0; x <= x_max; x++)
			{
				const RFLOAT xp = Ainv(0,0) * x + Ainv(0,1) * y + Ainv(0,2) * z;
				const RFLOAT yp = Ainv(1,0) * x + Ainv(1,1) * y + Ainv(1,2) * z;
				const RFLOAT zp = Ainv(2,0) * x + Ainv(2,1) * y + Ainv(2,2) * z;

				const int r_ref_2 = xp*xp + yp*yp + zp*zp;
				if (r_ref_2 > r_max_ref_2) continue;

				pts.qx.push_back(xp);
				pts.qy.push_back(yp);
				pts.qz.push_back(zp);
				pts.dst.push_back(&DIRECT_A3D_ELEM(f3d, k, i, x));
			}
		}
	}
}

void collectProject2Dto1DPoints(const Projector& proj, MultidimArray<Complex>& f1d,
		Matrix2D<RFLOAT>& A, FinufftQueryPoints& pts)
{
	Matrix2D<RFLOAT> Ainv = A.inv();
	Ainv *= (RFLOAT)proj.padding_factor;

	const int r_max_out = XSIZE(f1d) - 1;

	const int r_max_ref = proj.r_max * proj.padding_factor;
	const int r_max_ref_2 = r_max_ref * r_max_ref;

	for (int x = 0; x <= r_max_out; x++)
	{
		const RFLOAT xp = Ainv(0,0) * x;
		const RFLOAT yp = Ainv(1,0) * x;

		const RFLOAT r_ref_2 = xp*xp + yp*yp;
		if (r_ref_2 > r_max_ref_2) continue;

		pts.qx.push_back(xp);
		pts.qy.push_back(yp);
		pts.dst.push_back(&DIRECT_A1D_ELEM(f1d, x));
	}
}

// Mirrors the dispatch in Projector::get2DFourierTransform()
void collectFinufftPoints(const Projector& proj, MultidimArray<Complex>& img_out,
		Matrix2D<RFLOAT>& A, FinufftQueryPoints& pts)
{
	if (proj.data_dim == 3)
		collectRotate3DPoints(proj, img_out, A, pts);
	else if (proj.data_dim == 1)
		collectProject2Dto1DPoints(proj, img_out, A, pts);
	else if (proj.ref_dim == 2)
		collectRotate2DPoints(proj, img_out, A, pts);
	else
		collectProjectPoints(proj, img_out, A, pts);
}

void evaluateAndScatter(const Projector& proj, FinufftQueryPoints& pts)
{
	const size_t n = pts.size();
	if (n == 0) return;

	if (!proj.finufft_modes.isPrepared())
	{
		REPORT_ERROR("Projector: interpolator == FINUFFT but the mode array has not been built. "
		             "computeFourierTransformMap() (or prepareFinufft()) must be called first.");
	}

	std::vector<Complex> samples(n);
	evaluateNonuniformFourierSamplesFromFourierVolume3D(
		proj.finufft_modes,
		pts.qx.data(), pts.qy.data(),
		(proj.finufft_modes.dim == 3) ? pts.qz.data() : NULL,
		n, samples.data(), Projector::finufft_tol, Projector::finufft_upsampfac);

	for (size_t i = 0; i < n; i++)
		*(pts.dst[i]) = samples[i];
}

} // anonymous namespace

void Projector::prepareFinufft(const MultidimArray<RFLOAT> *map, RFLOAT map_scale)
{
	if (rect && interpolator == FINUFFT)
		REPORT_ERROR("RELION_INTERPOLATION=nufft is not supported for rectangular boxes yet.");
	finufft_modes.clear();

	if (interpolator != FINUFFT) return;

	if (!haveFinufftSupport())
		REPORT_ERROR("Projector::prepareFinufft: this RELION was built without FINUFFT support. Re-configure with -DRELION_USE_FINUFFT=ON.");

	if (ref_dim != 2 && ref_dim != 3)
		REPORT_ERROR("Projector::prepareFinufft: the reference dimension must be 2 or 3.");
	if (NZYXSIZE(data) == 0)
		REPORT_ERROR("Projector::prepareFinufft: the data array is empty.");

	// Size of the periodic real-space box that `data` samples
	int P = padded_real_size;
	if (P <= 0)
	{
		P = ROUND(padding_factor * ori_size);
		P += P % 2;
		padded_real_size = P;
	}

	// How much of that box to keep.  The real-space volume is supported inside
	// the original unpadded box (up to the ringing of the spherical band-limit
	// applied to `data`), so cropping costs very little accuracy but shrinks both
	// the mode array and FINUFFT's internal FFT by (P/mode_size)^dim.
	int M = ROUND(finufft_mode_crop * ori_size);
	M += M % 2;
	if (M > P) M = P;
	if (M < 4) M = 4;

	const int R = ROUND(r_max * padding_factor);
	const int my_rmax2 = R * R;

	finufft_modes.dim = ref_dim;
	finufft_modes.mode_size = M;
	finufft_modes.padded_size = P;

	if (map != NULL)
	{
		// V = map_scale * map: the inverse DFT of `data` before its cut to the sphere of r_max, so the
		// slices are the exact transform of the map (the cut to r_max is made per pixel when projecting)
		if (map->getDim() != ref_dim)
			REPORT_ERROR("Projector::prepareFinufft: the map does not have the dimension of the reference.");
		const MultidimArray<RFLOAT> &V = *map;
		finufft_modes.modes.assign((size_t)M * M * (ref_dim == 3 ? M : 1), std::complex<RFLOAT>(0, 0));
		const int M3 = (ref_dim == 3) ? M : 1;
		for (int t3 = 0; t3 < M3; t3++)
		{
			const int r3 = (ref_dim == 3) ? t3 - M/2 : 0;
			if (ref_dim == 3 && (r3 < STARTINGZ(V) || r3 > FINISHINGZ(V))) continue;
			for (int t2 = 0; t2 < M; t2++)
			{
				const int r2 = t2 - M/2;
				if (r2 < STARTINGY(V) || r2 > FINISHINGY(V)) continue;
				for (int t1 = 0; t1 < M; t1++)
				{
					const int r1 = t1 - M/2;
					if (r1 < STARTINGX(V) || r1 > FINISHINGX(V)) continue;
					const RFLOAT v = (ref_dim == 3) ? A3D_ELEM(V, r3, r2, r1) : A2D_ELEM(V, r2, r1);
					finufft_modes.modes[((size_t)t3 * M + t2) * M + t1] = std::complex<RFLOAT>(map_scale * v, (RFLOAT)0);
				}
			}
		}
		return;
	}

	FourierTransformer transformer;

	if (ref_dim == 3)
	{
		MultidimArray<RFLOAT> V(P, P, P);
		transformer.setReal(V);
		MultidimArray<Complex>& Faux = transformer.getFourierReference();

		// Projector-centered half volume -> FFTW-ordered half volume
		decenter(data, Faux, my_rmax2);

		// Unnormalised inverse DFT: V[r] = sum_n data[n] exp(+2 pi i n.r / P)
		transformer.inverseFourierTransform();

		finufft_modes.modes.resize((size_t)M * (size_t)M * (size_t)M);
		for (int t3 = 0; t3 < M; t3++)
		{
			const int r3 = t3 - M/2;
			const int m3 = (r3 < 0) ? r3 + P : r3;
			for (int t2 = 0; t2 < M; t2++)
			{
				const int r2 = t2 - M/2;
				const int m2 = (r2 < 0) ? r2 + P : r2;
				for (int t1 = 0; t1 < M; t1++)
				{
					const int r1 = t1 - M/2;
					const int m1 = (r1 < 0) ? r1 + P : r1;
					finufft_modes.modes[((size_t)t3 * M + t2) * M + t1] =
						std::complex<RFLOAT>(DIRECT_A3D_ELEM(V, m3, m2, m1), (RFLOAT)0);
				}
			}
		}
	}
	else // ref_dim == 2
	{
		MultidimArray<RFLOAT> V(P, P);
		transformer.setReal(V);
		MultidimArray<Complex>& Faux = transformer.getFourierReference();

		decenter(data, Faux, my_rmax2);
		transformer.inverseFourierTransform();

		finufft_modes.modes.resize((size_t)M * (size_t)M);
		for (int t2 = 0; t2 < M; t2++)
		{
			const int r2 = t2 - M/2;
			const int m2 = (r2 < 0) ? r2 + P : r2;
			for (int t1 = 0; t1 < M; t1++)
			{
				const int r1 = t1 - M/2;
				const int m1 = (r1 < 0) ? r1 + P : r1;
				finufft_modes.modes[(size_t)t2 * M + t1] =
					std::complex<RFLOAT>(DIRECT_A2D_ELEM(V, m2, m1), (RFLOAT)0);
			}
		}
	}
}

void Projector::get2DFourierTransformMany(std::vector<MultidimArray<Complex > > &img_out,
                                          std::vector<Matrix2D<RFLOAT> > &A)
{
	std::vector<MultidimArray<Complex > *> ptrs(img_out.size());
	for (size_t i = 0; i < img_out.size(); i++)
		ptrs[i] = &img_out[i];

	get2DFourierTransformMany(ptrs, A);
}

void Projector::get2DFourierTransformMany(std::vector<MultidimArray<Complex > *> &img_out,
                                          std::vector<Matrix2D<RFLOAT> > &A)
{
	if (img_out.size() != A.size())
		REPORT_ERROR("Projector::get2DFourierTransformMany: img_out and A must have the same length.");

	if (interpolator != FINUFFT)
	{
		for (size_t i = 0; i < A.size(); i++)
			get2DFourierTransform(*img_out[i], A[i]);
		return;
	}

	FinufftQueryPoints pts;
	for (size_t i = 0; i < A.size(); i++)
		collectFinufftPoints(*this, *img_out[i], A[i], pts);

	evaluateAndScatter(*this, pts);
}

void Projector::project(MultidimArray<Complex > &f2d, Matrix2D<RFLOAT> &A)
{
	if (rect)
	{
		projectRect(f2d, A);
		return;
	}
	// f2d should already be in the right size (ori_size,orihalfdim)
	// AND the points outside r_max should already be zero...
	// f2d.initZeros();

	if (interpolator == FINUFFT)
	{
		FinufftQueryPoints pts;
		collectProjectPoints(*this, f2d, A, pts);
		evaluateAndScatter(*this, pts);
		return;
	}

	// Use the inverse matrix

	Matrix2D<RFLOAT> Ainv = A.inv();
	Ainv *= (RFLOAT)padding_factor;  // take scaling into account directly

	// The f2d image may be smaller than r_max, in that case also make sure not to fill the corners!
	const int r_max_out = XSIZE(f2d) - 1;
	const int r_max_out_2 = r_max_out * r_max_out;

	const int r_max_ref = r_max * padding_factor;
	const int r_max_ref_2 = r_max_ref * r_max_ref;

	const int r_min_NN_ref_2 = r_min_nn * r_min_nn * padding_factor * padding_factor;

//#define DEBUG
#ifdef DEBUG
	std::cerr << " XSIZE(f2d)= "<< XSIZE(f2d) << std::endl;
	std::cerr << " YSIZE(f2d)= "<< YSIZE(f2d) << std::endl;
	std::cerr << " XSIZE(data)= "<< XSIZE(data) << std::endl;
	std::cerr << " YSIZE(data)= "<< YSIZE(data) << std::endl;
	std::cerr << " STARTINGX(data)= "<< STARTINGX(data) << std::endl;
	std::cerr << " STARTINGY(data)= "<< STARTINGY(data) << std::endl;
	std::cerr << " STARTINGZ(data)= "<< STARTINGZ(data) << std::endl;
	std::cerr << " max_r= "<< r_max << std::endl;
	std::cerr << " Ainv= " << Ainv << std::endl;
#endif

	for (int i = 0; i < YSIZE(f2d); i++)
	{
		const int y = (i <= r_max_out)? i : i - YSIZE(f2d);
		const int y2 = y * y;

		const int x_max = FLOOR(sqrt(r_max_out_2 - y2));

		for (int x = 0; x <= x_max; x++)
		{
			// sqrt(x*x + y*y) guaranteed to be < r_max_out

			// Get logical coordinates in the 3D map
			RFLOAT xp = Ainv(0,0) * x + Ainv(0,1) * y;
			RFLOAT yp = Ainv(1,0) * x + Ainv(1,1) * y;
			RFLOAT zp = Ainv(2,0) * x + Ainv(2,1) * y;

			const RFLOAT r_ref_2 = xp*xp + yp*yp + zp*zp;

			if (r_ref_2 > r_max_ref_2) continue;

			if (interpolator == TRILINEAR || r_ref_2 < r_min_NN_ref_2)
			{
				// Only asymmetric half is stored

				bool is_neg_x = (xp < 0);

				if (is_neg_x)
				{
					// Get complex conjugated hermitian symmetry pair
					xp = -xp;
					yp = -yp;
					zp = -zp;
				}

				// Trilinear interpolation (with physical coords)
				// Subtract STARTINGY and STARTINGZ to accelerate access to data (STARTINGX=0)
				// In that way use DIRECT_A3D_ELEM, rather than A3D_ELEM
				const int x0 = FLOOR(xp);
				const RFLOAT fx = xp - x0;
				const int x1 = x0 + 1;

				int y0 = FLOOR(yp);
				const RFLOAT fy = yp - y0;
				y0 -=  STARTINGY(data);
				const int y1 = y0 + 1;

				int z0 = FLOOR(zp);
				const RFLOAT fz = zp - z0;
				z0 -= STARTINGZ(data);
				const int z1 = z0 + 1;

				// Avoid reading outside the box
				if (x0 < 0 || x0+1 >= data.xdim
				 || y0 < 0 || y0+1 >= data.ydim
				 || z0 < 0 || z0+1 >= data.zdim)
				{
					continue;
				}

				// Matrix access can be accelerated through pre-calculation of z0*xydim etc.
				const Complex d000 = DIRECT_A3D_ELEM(data, z0, y0, x0);
				const Complex d001 = DIRECT_A3D_ELEM(data, z0, y0, x1);
				const Complex d010 = DIRECT_A3D_ELEM(data, z0, y1, x0);
				const Complex d011 = DIRECT_A3D_ELEM(data, z0, y1, x1);
				const Complex d100 = DIRECT_A3D_ELEM(data, z1, y0, x0);
				const Complex d101 = DIRECT_A3D_ELEM(data, z1, y0, x1);
				const Complex d110 = DIRECT_A3D_ELEM(data, z1, y1, x0);
				const Complex d111 = DIRECT_A3D_ELEM(data, z1, y1, x1);

				// Set the interpolated value in the 2D output array
				const Complex dx00 = LIN_INTERP(fx, d000, d001);
				const Complex dx01 = LIN_INTERP(fx, d100, d101);
				const Complex dx10 = LIN_INTERP(fx, d010, d011);
				const Complex dx11 = LIN_INTERP(fx, d110, d111);
				const Complex dxy0 = LIN_INTERP(fy, dx00, dx10);
				const Complex dxy1 = LIN_INTERP(fy, dx01, dx11);

				DIRECT_A2D_ELEM(f2d, i, x) = LIN_INTERP(fz, dxy0, dxy1);

				// Take complex conjugated for half with negative x
				if (is_neg_x)
				{
					DIRECT_A2D_ELEM(f2d, i, x) = conj(DIRECT_A2D_ELEM(f2d, i, x));
				}

			} // endif TRILINEAR
			else if (interpolator == NEAREST_NEIGHBOUR ) // never actually used
			{
				int x0 = ROUND(xp);
				int y0 = ROUND(yp);
				int z0 = ROUND(zp);

				const bool is_neg_x = (x0 < 0);

				if (is_neg_x)
				{
					// Get complex conjugated hermitian symmetry pair
					x0 = -x0;
					y0 = -y0;
					z0 = -z0;
				}

				const int xr = x0 - STARTINGX(data);
				const int yr = y0 - STARTINGY(data);
				const int zr = z0 - STARTINGZ(data);

				if (xr < 0 || xr >= data.xdim
				 || yr < 0 || yr >= data.ydim
				 || zr < 0 || zr >= data.zdim)
				{
					continue;
				}

				if (is_neg_x)
				{
					DIRECT_A2D_ELEM(f2d, i, x) = conj(DIRECT_A3D_ELEM(data, zr, yr, xr));
				}
				else
				{
					DIRECT_A2D_ELEM(f2d, i, x) = A3D_ELEM(data, zr, yr, xr);
				}

			} // endif NEAREST_NEIGHBOUR
			else
			{
				REPORT_ERROR("Unrecognized interpolator in Projector::project");
			}

		} // endif x-loop
	} // endif y-loop

#ifdef DEBUG
    std::cerr << "done with project..." << std::endl;
#endif
}

void Projector::projectGradient(Volume<t2Vector<Complex>>& img_out, Matrix2D<RFLOAT>& At)
{
	if (rect)
		REPORT_ERROR("Projector::projectGradient: rectangular boxes are not supported.");
	const int s = img_out.dimy;
	const int sh = img_out.dimx;

	Matrix2D<RFLOAT> Ainv = At.inv();

	// Go from the 2D slice coordinates to the 3D coordinates
	Ainv *= (RFLOAT)padding_factor;  // take scaling into account directly

	const RFLOAT a00 = Ainv(0,0), a01 = Ainv(0,1);
	const RFLOAT a10 = Ainv(1,0), a11 = Ainv(1,1);
	const RFLOAT a20 = Ainv(2,0), a21 = Ainv(2,1);
	const long int sy = STARTINGY(data), sz = STARTINGZ(data);
	const long int dx = data.xdim, dy = data.ydim, dz = data.zdim;
	const long int yxdim = YXSIZE(data);
	const Complex* __restrict dptr = MULTIDIM_ARRAY(data);

	for (int yy = 0; yy < s; yy++)
	{
		const double y = yy < sh? yy : yy - s;
		const double y2 = y * y;

		for (int xx = 0; xx < sh; xx++)
		{
			const double x = xx;

			if (x*x + y2 > sh*sh) continue;

			// Get logical coordinates in the 3D map
			double xp = a00 * x + a01 * y;
			double yp = a10 * x + a11 * y;
			double zp = a20 * x + a21 * y;

			bool is_neg_x;

			// Only asymmetric half is stored
			if (xp < 0)
			{
				// Get complex conjugated hermitian symmetry pair
				xp = -xp;
				yp = -yp;
				zp = -zp;
				is_neg_x = true;
			}
			else
			{
				is_neg_x = false;
			}

			// Trilinear interpolation (with physical coords)
			// Subtract STARTINGY and STARTINGZ to accelerate access to data (STARTINGX=0)

			int x0 = FLOOR(xp);
			double fx = xp - x0;

			int y0 = FLOOR(yp);
			double fy = yp - y0;
			y0 -= sy;

			int z0 = FLOOR(zp);
			double fz = zp - z0;
			z0 -= sz;

			if (x0 < 0 || x0+1 >= dx
			 || y0 < 0 || y0+1 >= dy
			 || z0 < 0 || z0+1 >= dz)
			{
				img_out(xx, yy, 0) = t2Vector<Complex>(Complex(0.0, 0.0), Complex(0.0, 0.0));
				continue;
			}

			const long int base = z0 * yxdim + y0 * dx + x0;
			const Complex v000 = dptr[base];
			const Complex v001 = dptr[base + 1];
			const Complex v010 = dptr[base + dx];
			const Complex v011 = dptr[base + dx + 1];
			const Complex v100 = dptr[base + yxdim];
			const Complex v101 = dptr[base + yxdim + 1];
			const Complex v110 = dptr[base + yxdim + dx];
			const Complex v111 = dptr[base + yxdim + dx + 1];

			Complex v00 = LIN_INTERP(fx, v000, v001);
			Complex v10 = LIN_INTERP(fx, v100, v101);
			Complex v01 = LIN_INTERP(fx, v010, v011);
			Complex v11 = LIN_INTERP(fx, v110, v111);

			Complex v0 = LIN_INTERP(fy, v00, v01);
			Complex v1 = LIN_INTERP(fy, v10, v11);

			// Complex v = LIN_INTERP(fz, v0, v1);

			Complex v00_dx = v001 - v000;
			Complex v10_dx = v101 - v100;
			Complex v01_dx = v011 - v010;
			Complex v11_dx = v111 - v110;
			Complex v0_dx = LIN_INTERP(fy, v00_dx, v01_dx);
			Complex v1_dx = LIN_INTERP(fy, v10_dx, v11_dx);
			Complex v_dx = LIN_INTERP(fz, v0_dx, v1_dx);

			Complex v0_dy = v01 - v00;
			Complex v1_dy = v11 - v10;
			Complex v_dy = LIN_INTERP(fz, v0_dy, v1_dy);

			Complex v_dz = v1 - v0;

			t3Vector<Complex> grad3D(v_dx, v_dy, v_dz);

			// Take complex conjugated for half with negative x
			if (is_neg_x)
			{
				grad3D.x = -(grad3D.x).conj();
				grad3D.y = -(grad3D.y).conj();
				grad3D.z = -(grad3D.z).conj();
			}

			img_out(xx, yy, 0).x = a00 * grad3D.x + a10 * grad3D.y + a20 * grad3D.z;
			img_out(xx, yy, 0).y = a01 * grad3D.x + a11 * grad3D.y + a21 * grad3D.z;
		} // endif x-loop
	} // endif y-loop
}

// Never actually used:
void Projector::project2Dto1D(MultidimArray<Complex > &f1d, Matrix2D<RFLOAT> &A)
{
	if (rect)
		REPORT_ERROR("Projector::project2Dto1D: rectangular boxes are not supported.");
	// f1d should already be in the right size (ori_size,orihalfdim)
	// AND the points outside r_max should already be zero...
	// f1d.initZeros();

	if (interpolator == FINUFFT)
	{
		FinufftQueryPoints pts;
		collectProject2Dto1DPoints(*this, f1d, A, pts);
		evaluateAndScatter(*this, pts);
		return;
	}

	Matrix2D<RFLOAT> Ainv = A.inv();
	Ainv *= (RFLOAT)padding_factor;  // take scaling into account directly

	// The f2d image may be smaller than r_max, in that case also make sure not to fill the corners!
	const int r_max_out = XSIZE(f1d) - 1;

	const int r_max_ref = r_max * padding_factor;
	const int r_max_ref_2 = r_max_ref * r_max_ref;

	const int r_min_NN_ref_2 = r_min_nn * r_min_nn * padding_factor * padding_factor;


	for (int x = 0; x <= r_max_out; x++)
	{
		// Get logical coordinates in the 2D map
		RFLOAT xp = Ainv(0,0) * x;
		RFLOAT yp = Ainv(1,0) * x;

		const RFLOAT r_ref_2 = xp*xp + yp*yp;

		if (r_ref_2 > r_max_ref_2) continue;

		if (interpolator == TRILINEAR || r_ref_2 < r_min_NN_ref_2)
		{
			// Only asymmetric half is stored
			const bool is_neg_x = xp < 0;

			if (is_neg_x)
			{
				// Get complex conjugated hermitian symmetry pair
				xp = -xp;
				yp = -yp;
			}

			// Trilinear interpolation (with physical coords)
			// Subtract STARTINGY to accelerate access to data (STARTINGX=0)
			// In that way use DIRECT_A3D_ELEM, rather than A3D_ELEM
			const int x0 = FLOOR(xp);
			const RFLOAT fx = xp - x0;
			const int x1 = x0 + 1;

			int y0 = FLOOR(yp);
			const RFLOAT fy = yp - y0;
			y0 -=  STARTINGY(data);
			const int y1 = y0 + 1;

			// Matrix access can be accelerated through pre-calculation of z0*xydim etc.
			const Complex d00 = DIRECT_A2D_ELEM(data, y0, x0);
			const Complex d01 = DIRECT_A2D_ELEM(data, y0, x1);
			const Complex d10 = DIRECT_A2D_ELEM(data, y1, x0);
			const Complex d11 = DIRECT_A2D_ELEM(data, y1, x1);

			// Set the interpolated value in the 2D output array
			const Complex dx0 = LIN_INTERP(fx, d00, d01);
			const Complex dx1 = LIN_INTERP(fx, d10, d11);

			DIRECT_A1D_ELEM(f1d, x) = LIN_INTERP(fy, dx0, dx1);

			// Take complex conjugated for half with negative x
			if (is_neg_x)
			{
				DIRECT_A1D_ELEM(f1d, x) = conj(DIRECT_A1D_ELEM(f1d, x));
			}

		} // endif TRILINEAR
		else if (interpolator == NEAREST_NEIGHBOUR )
		{
			const int x0 = ROUND(xp);
			const int y0 = ROUND(yp);

			if (x0 < 0)
			{
				DIRECT_A1D_ELEM(f1d, x) = conj(A2D_ELEM(data, -y0, -x0));
			}
			else
			{
				DIRECT_A1D_ELEM(f1d, x) = A2D_ELEM(data, y0, x0);
			}

		} // endif NEAREST_NEIGHBOUR
		else
		{
			REPORT_ERROR("Unrecognized interpolator in Projector::project2Dto1D");
		}
	} // endif x-loop
}

void Projector::rotate2D(MultidimArray<Complex > &f2d, Matrix2D<RFLOAT> &A)
{
	if (rect)
	{
		rotate2DRect(f2d, A);
		return;
	}
	// f2d should already be in the right size (ori_size,orihalfdim)
	// AND the points outside max_r should already be zero...
	// f2d.initZeros();

	if (interpolator == FINUFFT)
	{
		FinufftQueryPoints pts;
		collectRotate2DPoints(*this, f2d, A, pts);
		evaluateAndScatter(*this, pts);
		return;
	}

	// Use the inverse matrix
	Matrix2D<RFLOAT> Ainv = A.inv();
	Ainv *= (RFLOAT)padding_factor;  // take scaling into account directly

	// The f2d image may be smaller than r_max, in that case also make sure not to fill the corners!
	const int r_max_out = XSIZE(f2d) - 1;
	const int r_max_out_2 = r_max_out * r_max_out;

	const int r_max_ref = r_max * padding_factor;
	const int r_max_ref_2 = r_max_ref * r_max_ref;

	const int r_min_NN_ref_2 = r_min_nn * r_min_nn * padding_factor * padding_factor;

#ifdef DEBUG
	std::cerr << " XSIZE(f2d)= "<< XSIZE(f2d) << std::endl;
	std::cerr << " YSIZE(f2d)= "<< YSIZE(f2d) << std::endl;
	std::cerr << " XSIZE(data)= "<< XSIZE(data) << std::endl;
	std::cerr << " YSIZE(data)= "<< YSIZE(data) << std::endl;
	std::cerr << " STARTINGX(data)= "<< STARTINGX(data) << std::endl;
	std::cerr << " STARTINGY(data)= "<< STARTINGY(data) << std::endl;
	std::cerr << " STARTINGZ(data)= "<< STARTINGZ(data) << std::endl;
	std::cerr << " max_r= "<< r_max << std::endl;
	std::cerr << " Ainv= " << Ainv << std::endl;
#endif

	for (int i=0; i < YSIZE(f2d); i++)
	{
		const int y = (i <= r_max_out)? i : i - YSIZE(f2d);
		const int y2 = y * y;

		const int x_max = FLOOR(sqrt(r_max_out_2 - y2));

		for (int x = 0; x <= x_max; x++)
		{
			// sqrt(x*x + y*y) guaranteed to be < r_max_out

			RFLOAT xp = Ainv(0,0) * x + Ainv(0,1) * y;
			RFLOAT yp = Ainv(1,0) * x + Ainv(1,1) * y;

			const int r_ref_2 = xp*xp + yp*yp;

			if (r_ref_2 > r_max_ref_2) continue;

			if (interpolator == TRILINEAR || r_ref_2 < r_min_NN_ref_2)
			{
				const bool is_neg_x = xp < 0;

				// Only asymmetric half is stored
				if (is_neg_x)
				{
					// Get complex conjugated hermitian symmetry pair
					xp = -xp;
					yp = -yp;
				}

				// Trilinear interpolation (with physical coords)
				// Subtract STARTINGY to accelerate access to data (STARTINGX=0)
				// In that way use DIRECT_A3D_ELEM, rather than A3D_ELEM
    			const int x0 = FLOOR(xp);
				const RFLOAT fx = xp - x0;
				const int x1 = x0 + 1;

				int y0 = FLOOR(yp);
				const RFLOAT fy = yp - y0;
				y0 -=  STARTINGY(data);
				const int y1 = y0 + 1;

				// Matrix access can be accelerated through pre-calculation of z0*xydim etc.
				const Complex d00 = DIRECT_A2D_ELEM(data, y0, x0);
				const Complex d01 = DIRECT_A2D_ELEM(data, y0, x1);
				const Complex d10 = DIRECT_A2D_ELEM(data, y1, x0);
				const Complex d11 = DIRECT_A2D_ELEM(data, y1, x1);

				// Set the interpolated value in the 2D output array
				const Complex dx0 = LIN_INTERP(fx, d00, d01);
				const Complex dx1 = LIN_INTERP(fx, d10, d11);

				DIRECT_A2D_ELEM(f2d, i, x) = LIN_INTERP(fy, dx0, dx1);

				// Take complex conjugated for half with negative x
				if (is_neg_x)
				{
					DIRECT_A2D_ELEM(f2d, i, x) = conj(DIRECT_A2D_ELEM(f2d, i, x));
				}
			} // endif TRILINEAR
			else if (interpolator == NEAREST_NEIGHBOUR ) // never used
			{
				const int x0 = ROUND(xp);
				const int y0 = ROUND(yp);

				if (x0 < 0)
				{
					DIRECT_A2D_ELEM(f2d, i, x) = conj(A2D_ELEM(data, -y0, -x0));
				}
				else
				{
					DIRECT_A2D_ELEM(f2d, i, x) = A2D_ELEM(data, y0, x0);
				}
			} // endif NEAREST_NEIGHBOUR
			else
			{
				REPORT_ERROR("Unrecognized interpolator in Projector::project");
			}
		} // endif x-loop
	} // endif y-loop
}


void Projector::rotate3D(MultidimArray<Complex > &f3d, Matrix2D<RFLOAT> &A)
{
	if (rect)
		REPORT_ERROR("Projector::rotate3D: rectangular boxes are not supported for 3D rotation yet.");
	// f3d should already be in the right size (ori_size,orihalfdim)
	// AND the points outside max_r should already be zero
	// f3d.initZeros();

	if (interpolator == FINUFFT)
	{
		FinufftQueryPoints pts;
		collectRotate3DPoints(*this, f3d, A, pts);
		evaluateAndScatter(*this, pts);
		return;
	}

	// Use the inverse matrix
	Matrix2D<RFLOAT> Ainv = A.inv();
	Ainv *= (RFLOAT)padding_factor;  // take scaling into account directly

	const int r_max_out = XSIZE(f3d) - 1;
	const int r_max_out_2 = r_max_out * r_max_out;

	const int r_max_ref = r_max * padding_factor;
	const int r_max_ref_2 = r_max_ref * r_max_ref;

	const int r_min_NN_ref_2 = r_min_nn * r_min_nn * padding_factor * padding_factor;

#ifdef DEBUG
	std::cerr << " XSIZE(f3d)= "<< XSIZE(f3d) << std::endl;
	std::cerr << " YSIZE(f3d)= "<< YSIZE(f3d) << std::endl;
	std::cerr << " XSIZE(data)= "<< XSIZE(data) << std::endl;
	std::cerr << " YSIZE(data)= "<< YSIZE(data) << std::endl;
	std::cerr << " STARTINGX(data)= "<< STARTINGX(data) << std::endl;
	std::cerr << " STARTINGY(data)= "<< STARTINGY(data) << std::endl;
	std::cerr << " STARTINGZ(data)= "<< STARTINGZ(data) << std::endl;
	std::cerr << " max_r= "<< r_max << std::endl;
	std::cerr << " Ainv= " << Ainv << std::endl;
#endif

	for (int k = 0; k < ZSIZE(f3d); k++)
	{
		const int z = (k <= r_max_out)? k : k - ZSIZE(f3d);
		const int z2 = z * z;

		for (int i = 0; i < YSIZE(f3d); i++)
		{
			const int y = (i <= r_max_out)? i : i - YSIZE(f3d);
			const int y2 = y * y;

			const RFLOAT yz2 = y2 + z2;

			// avoid negative square root
			if (yz2 > r_max_out_2) continue;

			const int x_max = FLOOR(sqrt(r_max_out_2 - yz2));

			for (int x = 0; x <= x_max; x++)
			{
				// Get logical coordinates in the 3D map
				RFLOAT xp = Ainv(0,0) * x + Ainv(0,1) * y + Ainv(0,2) * z;
				RFLOAT yp = Ainv(1,0) * x + Ainv(1,1) * y + Ainv(1,2) * z;
				RFLOAT zp = Ainv(2,0) * x + Ainv(2,1) * y + Ainv(2,2) * z;

				const int r_ref_2 = xp*xp + yp*yp + zp*zp;

				if (r_ref_2 > r_max_ref_2) continue;

				if (interpolator == TRILINEAR || r_ref_2 < r_min_NN_ref_2)
				{
					// Only asymmetric half is stored
					const bool is_neg_x = (xp < 0);

					if (is_neg_x)
					{
						// Get complex conjugated hermitian symmetry pair
						xp = -xp;
						yp = -yp;
						zp = -zp;
					}

					// Trilinear interpolation (with physical coords)
					// Subtract STARTINGY to accelerate access to data (STARTINGX=0)
					// In that way use DIRECT_A3D_ELEM, rather than A3D_ELEM
					const int x0 = FLOOR(xp);
					const RFLOAT fx = xp - x0;
					const int x1 = x0 + 1;

					int y0 = FLOOR(yp);
					const RFLOAT fy = yp - y0;
					y0 -=  STARTINGY(data);
					const int y1 = y0 + 1;

					int z0 = FLOOR(zp);
					const RFLOAT fz = zp - z0;
					z0 -=  STARTINGZ(data);
					const int z1 = z0 + 1;

					// Matrix access can be accelerated through pre-calculation of z0*xydim etc.
					const Complex d000 = DIRECT_A3D_ELEM(data, z0, y0, x0);
					const Complex d001 = DIRECT_A3D_ELEM(data, z0, y0, x1);
					const Complex d010 = DIRECT_A3D_ELEM(data, z0, y1, x0);
					const Complex d011 = DIRECT_A3D_ELEM(data, z0, y1, x1);
					const Complex d100 = DIRECT_A3D_ELEM(data, z1, y0, x0);
					const Complex d101 = DIRECT_A3D_ELEM(data, z1, y0, x1);
					const Complex d110 = DIRECT_A3D_ELEM(data, z1, y1, x0);
					const Complex d111 = DIRECT_A3D_ELEM(data, z1, y1, x1);

					// Set the interpolated value in the 2D output array
					// interpolate in x
					const Complex dx00 = LIN_INTERP(fx, d000, d001);
					const Complex dx01 = LIN_INTERP(fx, d100, d101);
					const Complex dx10 = LIN_INTERP(fx, d010, d011);
					const Complex dx11 = LIN_INTERP(fx, d110, d111);
					// interpolate in y
					const Complex dxy0 = LIN_INTERP(fy, dx00, dx10);
					const Complex dxy1 = LIN_INTERP(fy, dx01, dx11);
					//interpolate in z
					DIRECT_A3D_ELEM(f3d, k, i, x) = LIN_INTERP(fz, dxy0, dxy1);

					// Take complex conjugated for half with negative x
					if (is_neg_x)
					{
						DIRECT_A3D_ELEM(f3d, k, i, x) = conj(DIRECT_A3D_ELEM(f3d, k, i, x));
					}

				} // endif TRILINEAR
				else if (interpolator == NEAREST_NEIGHBOUR )
				{
					const int x0 = ROUND(xp);
					const int y0 = ROUND(yp);
					const int z0 = ROUND(zp);

					if (x0 < 0)
					{
						DIRECT_A3D_ELEM(f3d, k, i, x) = conj(A3D_ELEM(data, -z0, -y0, -x0));
					}
					else
					{
						DIRECT_A3D_ELEM(f3d, k, i, x) = A3D_ELEM(data, z0, y0, x0);
					}

				} // endif NEAREST_NEIGHBOUR
				else
				{
					REPORT_ERROR("Unrecognized interpolator in Projector::project");
				}
			} // endif x-loop
		} // endif y-loop
	} // endif z-loop
}
