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

//#define DEBUG_CHECKSIZES
//#define DEBUG_HELICAL_ORIENTATIONAL_SEARCH
//#define PRINT_GPU_MEM_INFO
//#define DEBUG_BODIES

//#define TIMING
#ifdef TIMING
        #define RCTIC(timer,label) (timer.tic(label))
        #define RCTOC(timer,label) (timer.toc(label))
#else
        #define RCTIC(timer,label)
        #define RCTOC(timer,label)
#endif

#include <sys/time.h>
#include <stdio.h>
#include <time.h>
#include <math.h>
#include <ctime>
#include <iostream>
#include <string>
#include <fstream>
#include <unistd.h>
#include <omp.h>
#include "src/rank_launcher.h"
#include "src/macros.h"
#include "src/error.h"
#include <dirent.h>
#include <sys/stat.h>
#include <memory>
#include "src/ml_optimiser.h"
#include "src/exact_map3d.h"
#include "src/helix_report.h"
#include "src/parallel_hint.h"
#include <thread>
#include <mutex>
#include <exception>
#ifdef __linux__
#include <sched.h>
#endif
#include "src/gpu_reconstruct.h"
#include "src/gpu_switch.h"
#include "src/async_serial.h"
#include "src/helical_class_align.h"
#include "src/fixed_class_initialisation.h"
#include "src/class2d_consensus_metadata.h"
#include "src/cache_manager.h"
#include "src/cache_init.h"
#include "src/align_map_to_map.h"
#include "src/symmetries.h"
#include <map>
#include <set>
#include <iomanip>
#ifdef _CUDA_ENABLED
#include "src/acc/cuda/cuda_ml_optimiser.h"
#ifdef CUDA_PROFILING
#include <nvtx3/nvToolsExt.h>
#include <cuda_profiler_api.h>
#endif
#elif _HIP_ENABLED
#include "src/acc/hip/hip_ml_optimiser.h"
#include <roctracer/roctx.h>
#elif _SYCL_ENABLED
	#include <cstdlib>
	#include <cstring>
	#include <tuple>
	#include <algorithm>
    #include "src/acc/sycl/sycl_ml_optimiser.h"
#elif ALTCPU
    #include <atomic>
    #include <tbb/tbb.h>
    #include <tbb/parallel_for.h>
    #define TBB_PREVIEW_GLOBAL_CONTROL 1
    #include <tbb/global_control.h>
    #include "src/acc/cpu/cpu_ml_optimiser.h"
#endif

#define NR_CLASS_MUTEXES 5
#include "src/async_file_writer.h"
#include "src/acc/stage_timer.h"

// RELION_ITER_TIMING=1 prints the wall time of each stage of every iteration to stderr
#include <chrono>
#include "src/virtual_particles.h"
static double itNow() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static double itMarks[12];
static bool itTimingOn() { static const bool on = getenv("RELION_ITER_TIMING") != NULL; return on; }
#define IT_MARK(i) do { if (itTimingOn()) itMarks[i] = itNow(); } while (0)
#define IT_REPORT() do { if (itTimingOn()) fprintf(stderr, "ITER_TIMING it%d ms: pre %.0f expsetup %.0f memchk %.0f gpusetup %.0f estep %.0f gpupost %.0f tail %.0f sym %.0f max %.0f post %.0f write %.0f\n", iter, \
    1e3*(itMarks[1]-itMarks[0]), 1e3*(itMarks[2]-itMarks[1]), 1e3*(itMarks[3]-itMarks[2]), 1e3*(itMarks[4]-itMarks[3]), 1e3*(itMarks[5]-itMarks[4]), 1e3*(itMarks[6]-itMarks[5]), 1e3*(itMarks[7]-itMarks[6]), \
    1e3*(itMarks[8]-itMarks[7]), 1e3*(itMarks[9]-itMarks[8]), 1e3*(itMarks[10]-itMarks[9]), 1e3*(itMarks[11]-itMarks[10])); } while (0)

//Some global threads management variables
static omp_lock_t global_mutex2[NR_CLASS_MUTEXES] = {};
static omp_lock_t global_mutex;

/** ========================== Threaded parallelization of expectation === */

void globalThreadExpectationSomeParticles(void *self, int thread_id)
{
    MlOptimiser *MLO = (MlOptimiser*)self;

    try
    {
#if defined _CUDA_ENABLED || defined _HIP_ENABLED || defined _SYCL_ENABLED
        if (MLO->do_gpu || MLO->do_sycl)
            ((MlOptimiserAccGPU*) MLO->gpuOptimisers[thread_id])->doThreadExpectationSomeParticles(thread_id);
        else
#endif
            MLO->doThreadExpectationSomeParticles(thread_id);
    }
    catch (RelionError XE)
    {
        RelionError *gE = new RelionError(XE.msg, XE.file, XE.line);
        gE->msg = XE.msg;
        MLO->threadException = gE;
    }
}

#ifdef _SYCL_ENABLED
MlOptimiser::~MlOptimiser()
{
	for (int i = 0; i < syclDeviceList.size(); i++)
	{
		syclDeviceList[i]->destroyMemoryPool();
		delete syclDeviceList[i];
	}

	syclDeviceList.clear();
}
#endif

/** ========================== I/O operations  =========================== */

static bool isEnvFlagOff(const char *name)
{
	const char *env = getenv(name);
	if (!env || !env[0])
		return false;
	std::string v(env);
	for (size_t i = 0; i < v.size(); i++)
		v[i] = tolower(v[i]);
	return v == "0" || v == "no" || v == "off" || v == "false";
}

static bool hasMultiSegmentHelicalTracks(const MetaDataTable &MD)
{
	if (!MD.containsLabel(EMDL_MICROGRAPH_NAME) ||
	    !MD.containsLabel(EMDL_PARTICLE_HELICAL_TUBE_ID) ||
	    !MD.containsLabel(EMDL_PARTICLE_HELICAL_TRACK_LENGTH_ANGSTROM))
		return false;
	std::map<std::string, std::pair<RFLOAT, RFLOAT> > span;
	const long int n = MD.numberOfObjects();
	for (long int i = 0; i < n; i++)
	{
		FileName mic;
		int tube = 0;
		RFLOAT track = 0.;
		if (!MD.getValue(EMDL_MICROGRAPH_NAME, mic, i) ||
		    !MD.getValue(EMDL_PARTICLE_HELICAL_TUBE_ID, tube, i) ||
		    !MD.getValue(EMDL_PARTICLE_HELICAL_TRACK_LENGTH_ANGSTROM, track, i))
			continue;
		const std::string key = mic + ":" + integerToString(tube);
		auto it = span.find(key);
		if (it == span.end())
			span[key] = std::make_pair(track, track);
		else
		{
			if (track < it->second.first) it->second.first = track;
			if (track > it->second.second) it->second.second = track;
			if (it->second.second - it->second.first > 0.)
				return true;
		}
	}
	return false;
}

void MlOptimiser::usage()
{
    parser.writeUsage(std::cout);
}

int MlOptimiser::fixedClassFromMetadata(long int metadata_offset) const
{
	if (metadata_offset < 0 || metadata_offset >= YSIZE(exp_metadata))
		REPORT_ERROR("BUG: fixed class metadata offset is outside the current expectation pool");
	const int class_number = ROUND(DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_CLASS));
	if (class_number < 1 || class_number > mymodel.nr_classes)
		REPORT_ERROR("ERROR: fixed rlnClassNumber is outside the input reference range");
	return class_number - 1;
}

void MlOptimiser::read(int argc, char **argv, int rank)
{
//#define DEBUG_READ

    parser.setCommandLine(argc, argv);

    if (checkParameter(argc, argv, "--continue"))
    {
        // Do this before reading in the data.star file below!
        do_preread_images   = checkParameter(argc, argv, "--preread_images");
        do_parallel_disc_io = !checkParameter(argc, argv, "--no_parallel_disc_io");

        parser.addSection("Continue options");
        FileName fn_in = parser.getOption("--continue", "_optimiser.star file of the iteration after which to continue");
        // Read in previously calculated parameters
        if (fn_in != "")
            read(fn_in, rank);

        // And look for additional command-line options...
        parseContinue(argc, argv);
    }
    else
    {
        // Start a new run from scratch
        parseInitial(argc, argv);
    }
}

// Default for --finufft_batch_mb, overridable with RELION_FINUFFT_BATCH_MB
// --j: a number, or "auto" (the default) for a thread per CPU core, resolved in initialise()
static int threadsOption(const std::string &value)
{
	if (value == "auto") return 0;
	const int n = textToInteger(value);
	if (n < 1) REPORT_ERROR("--j must be a positive number of threads, or auto");
	return n;
}

static std::string getFinufftBatchBudgetDefault()
{
    const char *env = getenv("RELION_FINUFFT_BATCH_MB");
    if (env != NULL && strlen(env) > 0) return std::string(env);
    return std::string("512");
}

// Default for --finufft_cache_mb, overridable with RELION_FINUFFT_CACHE_MB
static std::string getFinufftCacheBudgetDefault()
{
    const char *env = getenv("RELION_FINUFFT_CACHE_MB");
    if (env != NULL && strlen(env) > 0) return std::string(env);
    return std::string("4096");
}

void MlOptimiser::parseContinue(int argc, char **argv)
{
    continued_from_star = true;
    // A continued run never deletes it000: whatever exists belongs to the
    // original run, which already applied its own rule to it (MultiBody, which
    // continues a Refine3D, keeps the refinement's)
    keep_first_iteration = true;

#ifdef DEBUG
    std::cerr << "Entering parseContinue" << std::endl;
#endif

    int general_section = parser.addSection("General options");
    // Not all parameters are accessible here...
    FileName fn_out_new = parser.getOption("--o", "Output rootname", "OLD_ctX");
    if (fn_out_new == "OLD_ctX" || fn_out_new == fn_out )
        fn_out += "_ct" + integerToString(iter);
    else
        fn_out = fn_out_new;

    do_force_converge =  parser.checkOption("--force_converge", "Force an auto-refinement run to converge immediately upon continuation.");

    // For multi-body refinement
    bool fn_body_masks_was_empty = (fn_body_masks == "None");
    std::string fnt;
    fnt = parser.getOption("--multibody_masks", "STAR file with masks and metadata for multi-body refinement", "OLD");
    if (fnt != "OLD")
        fn_body_masks = fnt;
    // Don't use _ctXX at start of a multibody refinement
    if (fn_body_masks_was_empty && fn_body_masks != "")
        fn_out = parser.getOption("--o", "Output rootname", "run");

    // Also allow change of padding...
    fnt = parser.getOption("--pad", "Oversampling factor for the Fourier transforms of the references", "OLD");
    if (fnt != "OLD")
    {
        if (textToInteger(fnt) != mymodel.padding_factor)
        {
            if (mymodel.nr_bodies > 1)
                REPORT_ERROR("ERROR: cannot change padding factor in a continuation of a multi-body refinement...");
            mymodel.padding_factor = textToInteger(fnt);
            // Re-initialise the model to get the right padding factors in the PPref vectors
            mymodel.initialise();
        }
    }

    // Is this a new multi-body refinement?
    if (fn_body_masks_was_empty && fn_body_masks != "None")
        do_initialise_bodies = true;
    else
        do_initialise_bodies = false;

    if (do_initialise_bodies)
    {
        ini_high = textToFloat(parser.getOption("--ini_high", "Resolution (in Angstroms) to which to limit refinement in the first iteration ", "-1"));

        mymodel.norm_body_mask_overlap = parser.checkOption("--multibody_norm_overlap", "Overlapping regions between bodies are normalized. This reduces memory requirements.");
    }
    do_reconstruct_subtracted_bodies = parser.checkOption("--reconstruct_subtracted_bodies", "Use this flag to perform reconstructions with the subtracted images in multi-body refinement");

    fnt = parser.getOption("--iter", "Maximum number of iterations to perform", "OLD");
    if (fnt != "OLD")
        nr_iter = textToInteger(fnt);

    fnt = parser.getOption("--tau2_fudge", "Regularisation parameter (values higher than 1 give more weight to the data)", "OLD");
    if (fnt != "OLD")
    {
        mymodel.tau2_fudge_factor = textToFloat(fnt);
        tau2_fudge_arg = mymodel.tau2_fudge_factor;
    }

    fnt = parser.getOption("--tau2_fudge_scheme", "Tau2 fudge factor updates scheme. Valid values are plain or <deflate>-step. Where <deflate> is the deflate factor during initial stage.", "OLD");
    if (fnt != "OLD")
        tau2_fudge_scheme = fnt;

    auto_ignore_angle_changes = parser.checkOption("--auto_ignore_angles", "In auto-refinement, update angular sampling regardless of changes in orientations for convergence. This makes convergence faster.");
    auto_resolution_based_angles= parser.checkOption("--auto_resol_angles", "In auto-refinement, update angular sampling based on resolution-based required sampling. This makes convergence faster.");
    allow_coarser_samplings = parser.checkOption("--allow_coarser_sampling", "In 2D/3D classification, allow coarser angular and translational samplings if accuracies are bad (typically in earlier iterations.");

    // Solvent flattening
    if (parser.checkOption("--flatten_solvent", "Switch on masking on the references?", "OLD"))
        do_solvent = true;

    // Check whether the mask has changed
    fnt = parser.getOption("--solvent_mask", "User-provided mask for the references", "OLD");
    if (fnt != "OLD")
        fn_mask = fnt;

    // Check whether the secondary mask has changed
    fnt = parser.getOption("--solvent_mask2", "User-provided secondary mask", "OLD");
    if (fnt != "OLD")
        fn_mask2 = fnt;

    // Automatic masks: switched on or off, or their settings changed
    if (parser.checkOption("--auto_mask", "Mask the references with automatic masks made from them", "OLD"))
        do_auto_mask = true;
    if (parser.checkOption("--dont_auto_mask", "Stop masking the references with automatic masks", "OLD"))
    {
        do_auto_mask = false;
        explicit_dont_auto_mask = true;
    }
    fnt = parser.getOption("--auto_mask_start_res", "Make automatic masks only once the resolution is better than this (in A)", "OLD");
    if (fnt != "OLD")
        auto_mask_start_res = textToFloat(fnt);
    fnt = parser.getOption("--auto_mask_soft", "Width of the soft edge of the automatic masks (in A)", "OLD");
    if (fnt != "OLD")
        auto_mask_soft_edge = textToFloat(fnt);
    fnt = parser.getOption("--auto_mask_mass", "Binarise the automatic masks at the threshold that encloses this mass (in kDa)", "OLD");
    if (fnt != "OLD")
        auto_mask_mass = textToFloat(fnt);

    // These are still experimental; so not in the optimiser.star yet.
    fn_lowpass_mask = parser.getOption("--lowpass_mask", "User-provided mask for low-pass filtering", "None");
    lowpass = textToFloat(parser.getOption("--lowpass", "User-provided cutoff for region specified above", "0"));

    // Not in the optimiser.star: give it again when continuing
    do_write_unmasked_maps = parser.checkOption("--write_unmasked_maps", "3D classification and auto-refinement: at every iteration also write the maps before the solvent mask (rootname_itNNN[_halfN]_classNNN_unmasked.mrc), next to the masked ones");

    // Check whether tau2-spectrum has changed
    fnt = parser.getOption("--tau", "STAR file with input tau2-spectrum (to be kept constant)", "OLD");
    if (fnt != "OLD")
        fn_tau = fnt;

    // Check whether particle diameter has changed
    fnt = parser.getOption("--particle_diameter", "Diameter of the circular mask that will be applied to the experimental images (in Angstroms)", "OLD");
    if (fnt != "OLD")
        particle_diameter = textToFloat(fnt);
    // Masks of rectangular images along the box length (only switched on, as --flatten_solvent)
    if (parser.checkOption("--rect_mask_length", "Rectangular images: masks are ellipses along the box whose long axis is the mask diameter", "OLD"))
        do_rect_mask_length = true;

    // Gradient related
    fnt = parser.getOption("--grad_em_iters", "Number of iterations at the end of a gradient refinement using Expectation-Maximization", "OLD");
    if (fnt != "OLD")
        grad_em_iters = textToInteger(fnt);

    fnt = parser.getOption("--grad_stepsize", "Step size parameter for gradient optimisation.", "OLD");
    if (fnt != "OLD")
        grad_stepsize = textToFloat(fnt);

    fnt = parser.getOption("--grad_stepsize_scheme", "Gradient step size updates scheme. Valid values are plain or <initial>-step. Where <initial> is the initial factor during initial stage.", "OLD");
    if (fnt != "OLD")
        grad_stepsize_scheme = fnt;

    fnt = parser.getOption("--grad_ini_frac", "Fraction of iterations in the initial phase of refinement", "OLD");
    if (fnt != "OLD")
        grad_ini_frac = textToFloat(fnt);

    fnt = parser.getOption("--grad_fin_frac", "Fraction of iterations in the final phase of refinement", "OLD");
    if (fnt != "OLD")
        grad_fin_frac = textToFloat(fnt);

    if (grad_ini_frac <= 0 || 1 <= grad_ini_frac)
        REPORT_ERROR("Invalid value for --grad_ini_frac.");
    if (grad_fin_frac <= 0 || 1 <= grad_fin_frac)
        REPORT_ERROR("Invalid value for --grad_fin_frac.");

    if (grad_ini_frac + grad_fin_frac > 0.9) {
        RFLOAT sum = grad_ini_frac + grad_fin_frac + 0.1;
        grad_ini_frac /= sum;
        grad_fin_frac /= sum;
    }

    grad_ini_iter = nr_iter * grad_ini_frac;
    grad_fin_iter = nr_iter * grad_fin_frac;
    grad_inbetween_iter = nr_iter - grad_ini_iter - grad_fin_iter;
    if (grad_inbetween_iter < 0)
        grad_inbetween_iter = 0;

    fnt = parser.getOption("--grad_ini_resol", "Resolution cutoff during the initial SGD iterations (A)", "OLD");
    if (fnt != "OLD")
        grad_ini_resol = textToFloat(fnt);

    fnt = parser.getOption("--grad_fin_resol", "Resolution cutoff during the final SGD iterations (A)", "OLD");
    if (fnt != "OLD")
        grad_fin_resol = textToFloat(fnt);

    fnt = parser.getOption("--grad_ini_subset", "Mini-batch size during the initial SGD iterations", "OLD");
    if (fnt != "OLD")
        grad_ini_subset_size = textToInteger(fnt);

    fnt = parser.getOption("--grad_fin_subset", "Mini-batch size during the final SGD iterations", "OLD");
    if (fnt != "OLD")
        grad_fin_subset_size = textToInteger(fnt);

    fnt = parser.getOption("--mu", "Momentum parameter for SGD updates", "OLD");
    if (fnt != "OLD")
        mu = textToFloat(fnt);

    fnt = parser.getOption("--grad_write_iter", "Write out model every so many iterations in SGD", "OLD");
    if (fnt != "OLD")
        write_every_grad_iter = textToInteger(fnt);

    fnt = parser.getOption("--class_inactivity_threshold", "Replace classes with little activity during gradient based classification.", "OLD");
    if (fnt != "OLD")
        class_inactivity_threshold = textToFloat(fnt);

    fnt = parser.getOption("--maxsig", "Maximum number of poses & translations to consider", "OLD");
    if (fnt != "OLD")
        maximum_significants_arg = textToInteger(fnt);

    do_join_random_halves = parser.checkOption("--join_random_halves", "Join previously split random halves again (typically to perform a final reconstruction).");

    // ORIENTATIONS
    int orientations_section = parser.addSection("Orientations");

    fnt = parser.getOption("--oversampling", "Adaptive oversampling order to speed-up calculations (0=no oversampling, 1=2x, 2=4x, etc)", "OLD");
    if (fnt != "OLD")
        adaptive_oversampling = textToInteger(fnt);

    // Check whether angular sampling has changed
    // Do not do this for auto_refine, but make sure to do this when initialising multi-body refinement!
    if (!(do_auto_refine || do_auto_sampling) || do_initialise_bodies)
    {
        directions_have_changed = false;
        fnt = parser.getOption("--healpix_order", "Healpix order for the angular sampling rate on the sphere (before oversampling): hp2=15deg, hp3=7.5deg, etc", "OLD");
        if (fnt != "OLD")
        {
            int _order = textToInteger(fnt);
            if (_order != sampling.healpix_order)
            {
                directions_have_changed = true;
                sampling.healpix_order = _order;
            }
        }

        fnt = parser.getOption("--psi_step", "Angular sampling (before oversampling) for the in-plane angle (default=10deg for 2D, hp sampling for 3D)", "OLD");
        if (fnt != "OLD")
            sampling.psi_step = textToFloat(fnt);

        fnt = parser.getOption("--offset_range", "Search range for origin offsets (in pixels)", "OLD");
        if (fnt != "OLD")
        {
            sampling.offset_range = textToFloat(fnt);
            sampling.offset_range *= mymodel.pixel_size; // sampling.offset_range is in Angstroms, but command line in pixels!
        }

        fnt = parser.getOption("--offset_step", "Sampling rate for origin offsets (in pixels)", "OLD");
        if (fnt != "OLD")
        {
            sampling.offset_step = textToFloat(fnt);
            sampling.offset_step *= mymodel.pixel_size; // sampling.offset_step is in Angstroms, but command line in pixels!
        }
    }

    fnt = parser.getOption("--auto_local_healpix_order", "Minimum healpix order (before oversampling) from which auto-refine procedure will use local searches", "OLD");
    if (fnt != "OLD")
        autosampling_hporder_local_searches = textToInteger(fnt);

    // Check whether the prior mode changes
    RFLOAT _sigma_rot, _sigma_tilt, _sigma_psi, _sigma_off;
    int _mode;
    fnt = parser.getOption("--sigma_ang", "Stddev on all three Euler angles for local angular searches (of +/- 3 stddev)", "OLD");
    if (fnt != "OLD")
    {
        mymodel.orientational_prior_mode = PRIOR_ROTTILT_PSI;
        mymodel.sigma2_rot = mymodel.sigma2_tilt = mymodel.sigma2_psi = textToFloat(fnt) * textToFloat(fnt);
    }
    fnt = parser.getOption("--sigma_rot", "Stddev on the first Euler angle for local angular searches (of +/- 3 stddev)", "OLD");
    if (fnt != "OLD")
    {
        mymodel.orientational_prior_mode = PRIOR_ROTTILT_PSI;
        mymodel.sigma2_rot = textToFloat(fnt) * textToFloat(fnt);
    }
    fnt = parser.getOption("--sigma_tilt", "Stddev on the first Euler angle for local angular searches (of +/- 3 stddev)", "OLD");
    if (fnt != "OLD")
    {
        mymodel.orientational_prior_mode = PRIOR_ROTTILT_PSI;
        mymodel.sigma2_tilt = textToFloat(fnt) * textToFloat(fnt);
    }
    fnt = parser.getOption("--sigma_psi", "Stddev on the in-plane angle for local angular searches (of +/- 3 stddev)", "OLD");
    if (fnt != "OLD")
    {
        mymodel.orientational_prior_mode = PRIOR_ROTTILT_PSI;
        mymodel.sigma2_psi = textToFloat(fnt) * textToFloat(fnt);
    }
    fnt = parser.getOption("--offset", "Stddev. on the translations", "OLD");
    if (fnt != "OLD")
    {
        mymodel.sigma2_offset = textToFloat(fnt) * textToFloat(fnt);
    }
    fnt = parser.getOption("--helical_inner_diameter", "Inner diameter of helical tubes in Angstroms (for masks of helical references and particles)", "OLD");
    if (fnt != "OLD")
    {
        helical_tube_inner_diameter = textToFloat(fnt);
    }
    // Same options as parseInitial; a value given here replaces the one of the run being continued
    fnt = parser.getOption("--helical_sigma_distance_A", "Sigma of distance along the helical tracks (Angstroms)", "OLD");
    std::string fnt_old_sigma = parser.getOption("--helical_sigma_distance", "OLD: sigma of distance along the helical tracks as a fraction of the box size (use --helical_sigma_distance_A)", "OLD");
    if (fnt != "OLD")
    {
        helical_sigma_distance_A = textToFloat(fnt);
        helical_sigma_distance = -1.;
    }
    else if (fnt_old_sigma != "OLD")
    {
        helical_sigma_distance = textToFloat(fnt_old_sigma);
        helical_sigma_distance_A = -1.;
    }
    fnt = parser.getOption("--helical_outer_diameter", "Outer diameter of helical tubes in Angstroms (for masks of helical references and particles)", "OLD");
    if (fnt != "OLD")
    {
        helical_tube_outer_diameter = textToFloat(fnt);
    }
    // Without either, the mask of the run that is continued
    if (parser.checkOption("--helical_cylindrical_mask", "Mask helical segments with a cylinder as wide as the tube and as long as the mask diameter"))
        helical_cylindrical_mask = true;
    if (parser.checkOption("--dont_helical_cylindrical_mask", "Mask helical segments with the tube within a sphere of the mask diameter"))
        helical_cylindrical_mask = false;
    // Without either, the setting of the run that is continued
    if (parser.checkOption("--helical_auto_diameter", "2D classes of helical segments: mask each class's reference with a tube as wide as its own average, measured every iteration; the tube of the job is then the mask diameter"))
        helical_auto_diameter = true;
    if (parser.checkOption("--dont_helical_auto_diameter", "Mask all classes with the tube of the job"))
        helical_auto_diameter = false;
    parseKeepFullFilaments(true);
    fnt = parser.getOption("--perturb", "Perturbation factor for the angular sampling (0=no perturb; 0.5=perturb)", "OLD");
    if (fnt != "OLD")
    {
        sampling.perturbation_factor = textToFloat(fnt);
    }

    // A model refined with --skip_align has no orientational distributions, so it cannot
    // be continued with alignment (it crashed in the weighted sums): keep skipping it
    bool was_skip_align = do_skip_align;
    do_skip_align = parser.checkOption("--skip_align", "Skip orientational assignment (only classify)?");
    if (was_skip_align && !do_skip_align)
    {
        if (verb > 0)
            std::cout << " WARNING: the run being continued used --skip_align; continuing with --skip_align" << std::endl;
        do_skip_align = true;
    }

	if (parser.checkOption("--fix_classes", "Keep every particle in its input class while refining orientations and translations?"))
		do_fix_classes = true;

    if (parser.checkOption("--skip_rotate", "Skip rotational assignment (only translate and classify)?"))
        do_skip_rotate = true;
    else
        do_skip_rotate = false; // do_skip_rotate should normally be false...

    if (parser.checkOption("--bimodal_psi", "Do bimodal searches of psi angle?")) // Oct07,2015 - Shaoda, bimodal psi
        do_bimodal_psi = true;
    if (parser.checkOption("--dont_bimodal_psi", "Do not do bimodal searches of psi angle"))
        do_bimodal_psi = false;
    if (parser.checkOption("--fix_gpu_bimodal_psi", "Also do the bimodal psi searches of --bimodal_psi on the GPU (2D)?"))
        do_fix_gpu_bimodal_psi = true;
    if (parser.checkOption("--dont_fix_gpu_bimodal_psi", "Do not use the fixed GPU bimodal psi search"))
        do_fix_gpu_bimodal_psi = false;

    if (parser.checkOption("--center_classes", "Re-center classes based on their center-of-mass?"))
        do_center_classes = true;
    if (parser.checkOption("--dont_center_classes", "Do not re-center classes based on their center-of-mass"))
        do_center_classes = false;

    // Aligning all classes to the largest class is ON by default.  --align_classes
    // is still accepted - the GUI emits it, and it now simply asks for the default -
    // so existing job.star files and scripts keep working; --dont_align_classes is
    // what turns it off.  Parsed identically here and in the other parse path, so
    // that --continue behaves the same as a fresh run.
    parser.checkOption("--align_classes", "Align all classes to the largest class at the last iteration (Class3D only; this is the default)");
    do_align_classes = !parser.checkOption("--dont_align_classes", "Do not align all classes to the largest class at the last iteration");
    // Only the last iteration's files are kept by default (plus it000 of a run
    // that started from an initial reference); see pruneOldIterations().
    parseKeepAllIterations();
    parseSortClassesAndRefLowpass(true);
    parseCoarseEarly();
    parseFilamentContext();
    parseHelicalContextOptions(true);
    parseHelicalTiltWeight(true);
    parseHelicalEndWeight();

    // Aligning the two half-maps to each other is ON by default.  --align_halves is
    // still accepted - the GUI emits it, and it now simply asks for the default -
    // so existing job.star files and scripts keep working; --dont_align_halves is
    // what turns it off.  Parsed identically here and in the other parse path, so
    // that --continue behaves the same as a fresh run.
    parser.checkOption("--align_halves", "Align half-maps to each other at every iteration (auto-refine only; this is the default)");
    do_align_halves = !parser.checkOption("--dont_align_halves", "Do not align the two half-maps to each other at every iteration");

    if (parser.checkOption("--keep_priors_fixed", "Keep priors fixed, even for local angular searches?"))
        keep_angular_priors_fixed = true;
    else
        keep_angular_priors_fixed = false;

    do_skip_maximization = parser.checkOption("--skip_maximize", "Skip maximization step (only write out data.star file)?");

    int corrections_section = parser.addSection("Corrections");

    do_ctf_padding = parser.checkOption("--pad_ctf", "Perform CTF padding to treat CTF aliaising better?");
    if (do_ctf_padding)
        REPORT_ERROR("--pad_ctf currently disabled.");

    // Can also switch the following option OFF
    if (parser.checkOption("--scale", "Switch on intensity-scale corrections on image groups", "OLD"))
        do_scale_correction = true;
    if (parser.checkOption("--no_scale", "Switch off intensity-scale corrections on image groups", "OLD"))
        do_scale_correction = false;

    // Can also switch the following option OFF
    if (parser.checkOption("--norm", "Switch on normalisation-error correction","OLD"))
        do_norm_correction = true;
    if (parser.checkOption("--no_norm", "Switch off normalisation-error correction","OLD"))
        do_norm_correction = false;

    //Check for relax_symmetry option
    std::string sym_relax_ =  parser.getOption("--relax_sym", "Symmetry to be relaxed", "");
    sampling.fn_sym_relax = sym_relax_;

    int subtomogram_section = parser.addSection("Subtomogram averaging");
    normalised_subtomos = parser.checkOption("--normalised_subtomo", "Have subtomograms been multiplicity normalised? (Default=False)");
    do_skip_subtomo_correction = parser.checkOption("--skip_subtomo_multi", "Skip subtomo multiplicity correction");
    ctf3d_squared = !parser.checkOption("--ctf3d_not_squared", "CTF3D files contain sqrt(CTF^2) patterns");
    subtomo_multi_thr = textToFloat(parser.getOption("--subtomo_multi_thr", "Threshold to remove marginal voxels during expectation", "0.01"));

    int computation_section = parser.addSection("Computation");

    x_pool = textToInteger(parser.getOption("--pool", "Number of images to pool for each thread task", "1"));
    nr_threads = threadsOption(parser.getOption("--j", "Number of threads to run in parallel (default: one per CPU core the process may use)", "auto"));
    do_parallel_disc_io = !parser.checkOption("--no_parallel_disc_io", "Do NOT let parallel (MPI) processes access the disc simultaneously (use this option with NFS)");
    combine_weights_thru_disc = !parser.checkOption("--dont_combine_weights_via_disc", "Send the large arrays of summed weights through the MPI network, instead of writing large files to disc");
    do_shifts_onthefly = parser.checkOption("--onthefly_shifts", "Calculate shifted images on-the-fly, do not store precalculated ones in memory");
    do_preread_images  = parser.checkOption("--preread_images", "Use this to let the leader process read all particles into memory. Be careful you have enough RAM for large data sets!");
    fn_scratch = parser.getOption("--scratch_dir", "If provided, particle stacks will be copied to this local scratch disk prior to refinement.", "");
    keep_free_scratch_Gb = textToFloat(parser.getOption("--keep_free_scratch", "Space available for copying particle stacks (in Gb)", "10"));
    do_reuse_scratch = parser.checkOption("--reuse_scratch", "Re-use data on scratchdir, instead of wiping it and re-copying all data. This works only when ALL particles have already been cached.");
    keep_scratch = parser.checkOption("--keep_scratch", "Don't remove scratch after convergence. Following jobs that use EXACTLY the same particles should use --reuse_scratch.");
    fn_cache = parser.getOption("--cache_dir", "Local SSD cache directory for persistent particle stack caching", "");
    cache_copy_threads = textToInteger(parser.getOption("--cache_copy_threads", "Number of parallel threads for cache file copy (default 4)", "4"));
    do_prefetch = !parser.checkOption("--no_prefetch", "Disable background prefetching of the next pool's particle images");

#ifdef ALTCPU
	do_cpu = parser.checkOption("--cpu", "Use intel vectorisation implementation for CPU");
#else
	do_cpu = false;
#endif

    failsafe_threshold = textToInteger(parser.getOption("--failsafe_threshold", "Maximum number of particles permitted to be drop, due to zero sum of weights, before exiting with an error (GPU only).", "40"));

#ifdef _SYCL_ENABLED
	char* pEnvSyclCuda = std::getenv("relionSyclUseCuda");
	std::string strSyclCuda = (pEnvSyclCuda == nullptr) ? "0" : pEnvSyclCuda;
	std::transform(strSyclCuda.begin(), strSyclCuda.end(), strSyclCuda.begin(), [](unsigned char c){return static_cast<char>(std::tolower(c));});
	const bool isSyclCuda = (strSyclCuda == "1" || strSyclCuda == "on") ? true : false;

	char* pEnvSyclHip = std::getenv("relionSyclUseHip");
	std::string strSyclHip = (pEnvSyclHip == nullptr) ? "0" : pEnvSyclHip;
	std::transform(strSyclHip.begin(), strSyclHip.end(), strSyclHip.begin(), [](unsigned char c){return static_cast<char>(std::tolower(c));});
	const bool isSyclHip = (strSyclHip == "1" || strSyclHip == "on") ? true : false;

	do_sycl = parser.checkOption("--gpu", "Use available SYCL Level Zero GPU resources for some calculations");
	if(! do_sycl) do_sycl = parser.checkOption("--sycl", "Use available SYCL Level Zero GPU resources for some calculations");
	do_sycl_levelzero = parser.checkOption("--sycl-levelzero", "Use available SYCL Level Zero GPU resources for some calculations");
	do_sycl_cuda = parser.checkOption("--sycl-cuda", "Use available SYCL CUDA GPU resources for some calculations");
	do_sycl_hip = parser.checkOption("--sycl-hip", "Use available SYCL HIP GPU resources for some calculations");
	do_sycl_opencl = parser.checkOption("--sycl-opencl", "Use available SYCL OpenCL GPU resources for some calculations");
	do_sycl_cpu = parser.checkOption("--sycl-cpu", "Use available SYCL OpenCL CPU resources for some calculations");

	if(do_sycl_levelzero)
		gpu_ids = parser.getOption("--sycl-levelzero", "Device ids for each MPI-thread","default");
	else if(do_sycl_cuda)
		gpu_ids = parser.getOption("--sycl-cuda", "Device ids for each MPI-thread","default");
	else if(do_sycl_hip)
		gpu_ids = parser.getOption("--sycl-hip", "Device ids for each MPI-thread","default");
	else if(do_sycl_opencl)
		gpu_ids = parser.getOption("--sycl-opencl", "Device ids for each MPI-thread","default");
	else if(do_sycl_cpu)
		gpu_ids = parser.getOption("--sycl-cpu", "Device ids for each MPI-thread","default");
	else if (do_sycl)
	{
		gpu_ids = parser.getOption("--gpu", "Device ids for each MPI-thread","default");
		if (gpu_ids == "default")
			gpu_ids = parser.getOption("--sycl", "Device ids for each MPI-thread","default");
	}

	if (isSyclCuda && do_sycl)
		do_sycl_cuda = true;
	else if (isSyclHip && do_sycl)
		do_sycl_hip = true;
	else if (do_sycl)
		do_sycl_levelzero = true;
	if (do_sycl_levelzero || do_sycl_cuda || do_sycl_hip || do_sycl_opencl || do_sycl_cpu)
		do_sycl = true;
#else
	do_sycl = false;
	do_sycl_levelzero = do_sycl_cuda = do_sycl_hip = do_sycl_opencl = do_sycl_cpu = false;

    do_gpu = parser.checkOption("--gpu", "Use available gpu resources for some calculations");
    gpu_ids = parser.getOption("--gpu", "Device ids for each MPI-thread","default");
#endif
#if !defined _CUDA_ENABLED && !defined _HIP_ENABLED
    if(do_gpu)
    {
        std::cerr << "+ WARNING : Relion was compiled without CUDA >= 7.0 or HIP with ROCm >= 4.0 - you do NOT have support for GPUs" << std::endl;
        do_gpu = false;
    }
#endif
    double temp_reqSize = textToDouble(parser.getOption("--free_gpu_memory", "GPU device memory (in Mb) to leave free after allocation.", "0"));
    if(!do_zero_mask)
        temp_reqSize += 100;
    temp_reqSize *= 1000*1000;
    if(temp_reqSize<0)
        REPORT_ERROR("Invalid free_gpu_memory value.");
    else
        requested_free_gpu_memory =  temp_reqSize;

    // only allow switching ON solvent_fsc, not off
    if (parser.checkOption("--solvent_correct_fsc", "Correct FSC curve for the effects of the solvent mask?"))
        do_phase_random_fsc = true;
    verb = textToInteger(parser.getOption("--verb", "Verbosity (1=normal, 0=silent)", "1"));

    int expert_section = parser.addSection("Expert options");

    fnt = parser.getOption("--strict_highres_exp", "Resolution limit (in Angstrom) to restrict probability calculations in the expectation step", "OLD");
    if (fnt != "OLD")
        strict_highres_exp = textToFloat(fnt);

    do_trust_ref_size = parser.checkOption("--trust_ref_size", "Trust the pixel and box size of the input reference; by default the program will die if these are different from the first optics group of the data");

    // Debugging/analysis/hidden stuff
    do_map = !checkParameter(argc, argv, "--no_map");
    minres_map = textToInteger(getParameter(argc, argv, "--minres_map", "5"));
    abort_at_resolution = textToFloat(parser.getOption("--abort_at_resolution", "Abort when resolution reaches beyond this value", "-1", true));
    gridding_nr_iter = textToInteger(getParameter(argc, argv, "--gridding_iter", "10"));
    debug1 = textToFloat(getParameter(argc, argv, "--debug1", "0."));
    debug2 = textToFloat(getParameter(argc, argv, "--debug2", "0."));
    debug3 = textToFloat(getParameter(argc, argv, "--debug3", "0."));
    do_bfactor = checkParameter(argc, argv, "--bfactor");
    // Read in initial sigmaNoise spectrum
    fn_sigma = getParameter(argc, argv, "--sigma","");
    sigma2_fudge = textToFloat(getParameter(argc, argv, "--sigma2_fudge", "1."));
    do_acc_currentsize_despite_highres_exp = checkParameter(argc, argv, "--accuracy_current_size");
    do_sequential_halves_recons  = checkParameter(argc, argv, "--sequential_halves_recons");
    do_always_join_random_halves = checkParameter(argc, argv, "--always_join_random_halves");
    do_use_all_data = checkParameter(argc, argv, "--use_all_data");
    do_always_cc  = checkParameter(argc, argv, "--always_cc");
    do_only_sample_tilt  = checkParameter(argc, argv, "--only_sample_tilt");
    // Not stored in the model star file, so these have to be given again on --continue
    Projector::applyFinufftEnvDefaults();
    Projector::finufft_mode_crop = textToFloat(getParameter(argc, argv, "--finufft_mode_crop", Projector::finufftModeCropAsString()));
    Projector::finufft_tol = textToDouble(getParameter(argc, argv, "--finufft_tol", Projector::finufftTolAsString()));
    finufft_batch_budget_mb = textToInteger(getParameter(argc, argv, "--finufft_batch_mb", getFinufftBatchBudgetDefault()));
    refproj_cache_budget_mb = textToInteger(getParameter(argc, argv, "--finufft_cache_mb", getFinufftCacheBudgetDefault()));
    minimum_angular_sampling = textToFloat(getParameter(argc, argv, "--minimum_angular_sampling", "0"));
    maximum_angular_sampling = textToFloat(getParameter(argc, argv, "--maximum_angular_sampling", "0"));
    asymmetric_padding = parser.checkOption("--asymmetric_padding", "", "false", true);
    skip_gridding = !parser.checkOption("--dont_skip_gridding", "Perform gridding in the reconstruction step (obsolete?)");
    nr_iter_max = textToInteger(parser.getOption("--auto_iter_max", "In auto-refinement, stop at this iteration.", "999"));
    debug_split_random_half = textToInteger(getParameter(argc, argv, "--debug_split_random_half", "0"));
    skip_realspace_helical_sym = parser.checkOption("--skip_realspace_helical_sym", "", "false", true);
    // (the groups are kept in model.star until they have been seeded: a run continued after the --firstiter_cc
    // iteration seeds them in its first iteration)
    do_shared_ref_seeds = !parser.checkOption("--no_shared_ref_seeds", "Do not seed randomly among classes that start from the same map");
    parser.checkOption("--no_init_blobs", "Ignored when continuing (random-Gaussian initialisation only applies at iteration 0)");
    parser.checkOption("--init_blobs", "Ignored when continuing (random-Gaussian initialisation only applies at iteration 0)");

    do_blush = parser.checkOption("--blush", "Perform the reconstruction with the Blush algorithm.");
    blush_model = parser.getOption("--blush_model", "File location of a non-standard blush model", "");
    skip_spectral_trailing = parser.checkOption("--blush_skip_spectral_trailing", "Skip spectral trailing during Blush reconstruction (WARNING: This may inflate resolution estimates)");

	do_external_reconstruct = parser.checkOption("--external_reconstruct", "Perform the reconstruction step outside relion_refine, e.g. for learned priors?)");

	min_sigma2_offset = textToFloat(parser.getOption("--min_sigma2_offset", "Lower bound for sigma2 for offset", "2.", true));

    // We read input optimiser set to create the output one
    fn_OS = parser.getOption("--ios", "Input tomo optimiser set file. It is used to set --i, --ref or --solvent_mask if they are not provided. Updated output optimiser set is created.", "");
    if (fn_OS != "")
    {
        optimisationSet.read(fn_OS);
    }

    do_print_metadata_labels = false;
    do_print_symmetry_ops = false;
#ifdef DEBUG
    std::cerr << "Leaving parseContinue" << std::endl;
#endif

}

void MlOptimiser::parseInitial(int argc, char **argv)
{
#ifdef DEBUG_READ
    std::cerr<<"MlOptimiser::parseInitial Entering "<<std::endl;
#endif

    // Read/initialise mymodel and sampling from a STAR file
    FileName fn_model = getParameter(argc, argv, "--model", "None");
    if (fn_model != "None")
    {
        // passing the number of optics_groups is only for backwards compatibility with pre-relion-4.0 model.star files.
        // As this option isn't used anyway, just use 1 here
        mymodel.read(fn_model, 1);
    }
    // Read in the sampling information from a _sampling.star file
    FileName fn_sampling = getParameter(argc, argv, "--sampling", "None");
    if (fn_sampling != "None")
    {
        sampling.read(fn_sampling);
    }

    // General optimiser I/O stuff
    int general_section = parser.addSection("General options");
    fn_data = parser.getOption("--i", "Input particles (in a star-file)", "");
    fn_tomo = parser.getOption("--tomograms", "Star file with the tomograms, in case subtomos are handled as 2D stacks", "");
    fn_motion = parser.getOption("--trajectories", "Star file with the tomogram motion trajectories", "");
    fn_OS = parser.getOption("--ios", "Input tomo optimisation set file. It is used to set --i, --tomograms, --ref or --solvent_mask if they are not provided. Updated output optimiser set is created.", "");
    fn_out = parser.getOption("--o", "Output rootname", "");
    nr_iter = textToInteger(parser.getOption("--iter", "Maximum number of iterations to perform", "-1"));
    tau2_fudge_arg = textToFloat(parser.getOption("--tau2_fudge", "Regularisation parameter (values higher than 1 give more weight to the data)", "-1"));
    mymodel.tau2_fudge_factor = tau2_fudge_arg > 0 ? tau2_fudge_arg : 1;
    tau2_fudge_scheme = parser.getOption("--tau2_fudge_scheme", "Tau2 fudge factor updates scheme. Valid values are plain or <deflate>-step. Where <deflate> is the deflate factor during initial stage.","");
    mymodel.nr_classes = textToInteger(parser.getOption("--K", "Number of references to be refined", "1"));
    particle_diameter = textToFloat(parser.getOption("--particle_diameter", "Diameter of the circular mask that will be applied to the experimental images (in Angstroms)", "-1"));
    do_rect_mask_length = parser.checkOption("--rect_mask_length", "Rectangular images: the masks are ellipses (ellipsoids) along the box whose long axis is the mask diameter, for helical segments combined with the tube mask, so that alignment uses the whole segment length. By default the mask diameter applies to the box width (helical masks are circles/spheres that fit the width)");
    do_zero_mask = parser.checkOption("--zero_mask","Mask surrounding background in particles to zero (by default the solvent area is filled with random noise)");
    do_solvent = parser.checkOption("--flatten_solvent", "Perform masking on the references as well?");
    fn_mask = parser.getOption("--solvent_mask", "User-provided mask for the references (default is to use spherical mask with particle_diameter)", "None");
    fn_mask2 = parser.getOption("--solvent_mask2", "User-provided secondary mask (with its own average density)", "None");
    do_write_unmasked_maps = parser.checkOption("--write_unmasked_maps", "3D classification and auto-refinement: at every iteration also write the maps before the solvent mask (rootname_itNNN[_halfN]_classNNN_unmasked.mrc), next to the masked ones");
    do_auto_mask = parser.checkOption("--auto_mask", "Mask the 2D/3D references at every iteration with masks made from them automatically, as trueFSC in helicon: low-pass filtered, thresholded (Otsu), the regions with the brightest voxels kept and a soft edge added (in auto-refinement made from the two half-maps, with the soft edge that best separates signal from noise). Needs --flatten_solvent; not with --solvent_mask (default on for helical Class2D/Class3D with --flatten_solvent)");
    explicit_dont_auto_mask = parser.checkOption("--dont_auto_mask", "Do not mask the references with automatic masks");
    if (explicit_dont_auto_mask)
        do_auto_mask = false;
    explicit_auto_mask_opt = (do_auto_mask || explicit_dont_auto_mask);
    const std::string s_am_res = parser.getOption("--auto_mask_start_res", "Make the automatic masks only once the resolution is better than this (in A; default 12, or 15 for helical Class2D/Class3D); spherical/tube masks until then", "AUTO");
    if (s_am_res != "AUTO")
    {
        explicit_auto_mask_start_res_opt = true;
        auto_mask_start_res = textToFloat(s_am_res);
    }
    else
        auto_mask_start_res = 12.;
    auto_mask_soft_edge = textToFloat(parser.getOption("--auto_mask_soft", "Width of the soft edge of the automatic masks (in A). Default: optimised from the half-maps in auto-refinement, 3 times the resolution of the class in classification", "-1"));
    auto_mask_mass = textToFloat(parser.getOption("--auto_mask_mass", "Binarise the automatic masks at the threshold that encloses this mass (in kDa) instead of at Otsu's threshold", "-1"));
    fn_lowpass_mask = parser.getOption("--lowpass_mask", "User-provided mask for low-pass filtering", "None");
    lowpass = textToFloat(parser.getOption("--lowpass", "User-provided cutoff for region specified above", "0"));
    fn_tau = parser.getOption("--tau", "STAR file with input tau2-spectrum (to be kept constant)", "None");
    fn_local_symmetry = parser.getOption("--local_symmetry", "Local symmetry description file containing list of masks and their operators", "None");
    do_split_random_halves = parser.checkOption("--split_random_halves", "Refine two random halves of the data completely separately");
    do_halves_by_micrograph = parser.checkOption("--halves_by_micrograph", "With --split_random_halves: never put particles from the same micrograph (or tomogram) in both halves, and make the halves as equal in size as whole micrographs allow");
    low_resol_join_halves = textToFloat(parser.getOption("--low_resol_join_halves", "Resolution (in Angstrom) up to which the two random half-reconstructions will not be independent to prevent diverging orientations","-1"));
    do_center_classes = parser.checkOption("--center_classes", "Re-center classes based on their center-of-mass?");
    if (parser.checkOption("--dont_center_classes", "Do not re-center classes based on their center-of-mass"))
        do_center_classes = false;
    // Aligning all classes to the largest class is ON by default.  --align_classes
    // is still accepted - the GUI emits it, and it now simply asks for the default -
    // so existing job.star files and scripts keep working; --dont_align_classes is
    // what turns it off.  Parsed identically here and in the other parse path, so
    // that --continue behaves the same as a fresh run.
    parser.checkOption("--align_classes", "Align all classes to the largest class at the last iteration (Class3D only; this is the default)");
    do_align_classes = !parser.checkOption("--dont_align_classes", "Do not align all classes to the largest class at the last iteration");
    // Only the last iteration's files are kept by default (plus it000 of a run
    // that started from an initial reference); see pruneOldIterations().
    parseKeepAllIterations();
    parseSortClassesAndRefLowpass(false);
    parseCoarseEarly();
    parseFilamentContext();
    parseHelicalTiltWeight(false);
    parseHelicalEndWeight();
    // Aligning the two half-maps to each other is ON by default.  --align_halves is
    // still accepted - the GUI emits it, and it now simply asks for the default -
    // so existing job.star files and scripts keep working; --dont_align_halves is
    // what turns it off.  Parsed identically here and in the other parse path, so
    // that --continue behaves the same as a fresh run.
    parser.checkOption("--align_halves", "Align half-maps to each other at every iteration (auto-refine only; this is the default)");
    do_align_halves = !parser.checkOption("--dont_align_halves", "Do not align the two half-maps to each other at every iteration");

    // Initialisation
    int init_section = parser.addSection("Initialisation");
    fn_ref = parser.getOption("--ref", "Image, stack or star-file with the reference(s). (Compulsory for 3D refinement!)", "None");
    is_3d_model = parser.checkOption("--denovo_3dref", "Make an initial 3D model from randomly oriented 2D particles");
    mymodel.sigma2_offset = textToFloat(parser.getOption("--offset", "Initial estimated stddev for the origin offsets (in Angstroms)", "10"));
    mymodel.sigma2_offset *= mymodel.sigma2_offset;

    // If tomo optimiser set is passed, we use it to initialise data, reference and mask
    if (fn_OS != "")
    {
        optimisationSet.read(fn_OS);

        if (fn_data == "")
        {
            if (!optimisationSet.getValue(EMDL_TOMO_PARTICLES_FILE_NAME, fn_data))
                REPORT_ERROR("No particles filename was found from command line or in optimisation_set " + fn_OS);
        }
        if (fn_tomo == "")
        {
            if (!optimisationSet.getValue(EMDL_TOMO_TOMOGRAMS_FILE_NAME, fn_tomo))
                REPORT_ERROR("No tomograms filename was found from command line or  in optimisation_set " + fn_OS);
        }
         if (fn_motion == "")
        {
            // Motions are optional!
            if (optimisationSet.containsLabel(EMDL_TOMO_TRAJECTORIES_FILE_NAME))
                optimisationSet.getValue(EMDL_TOMO_TRAJECTORIES_FILE_NAME, fn_motion);
        }

    }

    // Perform cross-product comparison at first iteration
    do_firstiter_cc = parser.checkOption("--firstiter_cc", "Perform CC-calculation in the first iteration (use this if references are not on the absolute intensity scale)");
    ini_high = textToFloat(parser.getOption("--ini_high", "Resolution (in Angstroms) to which to limit refinement in the first iteration ", "-1"));

    // Set the orientations
    int orientations_section = parser.addSection("Orientations");
    // Move these to sampling
    adaptive_oversampling = textToInteger(parser.getOption("--oversampling", "Adaptive oversampling order to speed-up calculations (0=no oversampling, 1=2x, 2=4x, etc)", "1"));
    sampling.healpix_order = textToInteger(parser.getOption("--healpix_order", "Healpix order for the angular sampling (before oversampling) on the (3D) sphere: hp2=15deg, hp3=7.5deg, etc", "2"));
    sampling.psi_step = textToFloat(parser.getOption("--psi_step", "Sampling rate (before oversampling) for the in-plane angle (default=10deg for 2D, hp sampling for 3D)", "-1"));
    sampling.limit_tilt = textToFloat(parser.getOption("--limit_tilt", "Limited tilt angle: positive for keeping side views, negative for keeping top views", "-91"));

    std::string sym_ = parser.getOption("--sym", "Symmetry group", "c1");

    //Check if a comma separated list was provided
    if (sym_.find(",") != std::string::npos)
    {
        std::stringstream ss(sym_);
        std::string item;
        while (std::getline(ss, item, ','))
            fn_multi_sym.push_back(item);
    }
    else
        sampling.fn_sym = sym_;

    //Check for relax_symmetry option
    std::string sym_relax_ =  parser.getOption("--relax_sym", "Symmetry to be relaxed", "");
    sampling.fn_sym_relax = sym_relax_;

    sampling.offset_range = textToFloat(parser.getOption("--offset_range", "Search range for origin offsets (in pixels)", "6"));
    sampling.offset_step = textToFloat(parser.getOption("--offset_step", "Sampling rate (before oversampling) for origin offsets (in pixels)", "2"));

    // SHWS 25apr2023 for subtomogram averaging
    offset_range_x = textToFloat(parser.getOption("--offset_range_x", "Range for sampling offsets in X-direction (in Angstrom; default=auto)", "-1"));
    offset_range_y = textToFloat(parser.getOption("--offset_range_y", "Range for sampling offsets in Y-direction (in Angstrom; default=auto)", "-1"));
    offset_range_z = textToFloat(parser.getOption("--offset_range_z", "Range for sampling offsets in Z-direction (in Angstrom; default=auto)", "-1"));

    // Jun19,2015 - Shaoda, Helical refinement
    sampling.helical_offset_step = textToFloat(parser.getOption("--helical_offset_step", "Sampling rate (before oversampling) for offsets along helical axis (in Angstroms)", "-1"));
    sampling.perturbation_factor = textToFloat(parser.getOption("--perturb", "Perturbation factor for the angular sampling (0=no perturb; 0.5=perturb)", "0.5"));
    do_auto_refine = parser.checkOption("--auto_refine", "Perform 3D auto-refine procedure?");
    do_auto_sampling = parser.checkOption("--auto_sampling", "Perform auto-sampling (outside the 3D auto-refine procedure)?");
    autosampling_hporder_local_searches = textToInteger(parser.getOption("--auto_local_healpix_order", "Minimum healpix order (before oversampling) from which autosampling procedure will use local searches", "4"));
    parser.setSection(orientations_section);
    RFLOAT _sigma_ang = textToFloat(parser.getOption("--sigma_ang", "Stddev on all three Euler angles for local angular searches (of +/- 3 stddev)", "-1"));
    RFLOAT _sigma_rot = textToFloat(parser.getOption("--sigma_rot", "Stddev on the first Euler angle for local angular searches (of +/- 3 stddev)", "-1"));
    RFLOAT _sigma_tilt = textToFloat(parser.getOption("--sigma_tilt", "Stddev on the second Euler angle for local angular searches (of +/- 3 stddev)", "-1"));
    RFLOAT _sigma_psi = textToFloat(parser.getOption("--sigma_psi", "Stddev on the in-plane angle for local angular searches (of +/- 3 stddev)", "-1"));

    if (_sigma_ang > 0.)
    {
        mymodel.orientational_prior_mode = PRIOR_ROTTILT_PSI;
        // the sigma-values for the orientational prior are in model (and not in sampling) because one might like to estimate them
        // from the data by calculating weighted sums of all angular differences: therefore it needs to be in wsum_model and thus in mymodel.
        mymodel.sigma2_rot = mymodel.sigma2_tilt = mymodel.sigma2_psi = _sigma_ang * _sigma_ang;
    }
    else if (_sigma_rot > 0. || _sigma_tilt > 0. || _sigma_psi > 0.)
    {
        mymodel.orientational_prior_mode = PRIOR_ROTTILT_PSI;
        mymodel.sigma2_rot  = (_sigma_rot > 0. ) ? _sigma_rot * _sigma_rot   : 0.;
        mymodel.sigma2_tilt = (_sigma_tilt > 0.) ? _sigma_tilt * _sigma_tilt : 0.;
        mymodel.sigma2_psi  = (_sigma_psi > 0. ) ? _sigma_psi * _sigma_psi   : 0.;
    }
    else
    {
        //default
        // Very small to force the algorithm to take the current orientation
        if (sym_relax_ != "")
        {
            mymodel.orientational_prior_mode = PRIOR_ROTTILT_PSI;
            _sigma_ang = 0.0033;
            mymodel.sigma2_rot = mymodel.sigma2_tilt = mymodel.sigma2_psi = _sigma_ang * _sigma_ang;
        }
        else
        {
            mymodel.orientational_prior_mode = NOPRIOR;
            mymodel.sigma2_rot = mymodel.sigma2_tilt = mymodel.sigma2_psi = 0.;
        }
    }
    do_skip_align = parser.checkOption("--skip_align", "Skip orientational assignment (only classify)?");
    do_fix_classes = parser.checkOption("--fix_classes", "Keep every particle in its input class while refining orientations and translations?");
    // A run from an initial reference keeps it000, the reference as prepared:
    // a --ref that is not a de novo model, or the class averages of the input
    // class assignments (--fix_classes, as consensus Class2D runs)
    keep_first_iteration = (fn_ref != "None" && !is_3d_model) || do_fix_classes;
    do_skip_rotate = parser.checkOption("--skip_rotate", "Skip rotational assignment (only translate and classify)?");
    do_bimodal_psi = parser.checkOption("--bimodal_psi", "Do bimodal searches of psi angle?"); // Oct07,2015 - Shaoda, bimodal psi
    if (parser.checkOption("--dont_bimodal_psi", "Do not do bimodal searches of psi angle"))
        do_bimodal_psi = false;
    do_fix_gpu_bimodal_psi = parser.checkOption("--fix_gpu_bimodal_psi", "Also do the bimodal psi searches of --bimodal_psi on the GPU (2D)? Without it, the GPU only searches around the psi prior");
    if (parser.checkOption("--dont_fix_gpu_bimodal_psi", "Do not use the fixed GPU bimodal psi search"))
        do_fix_gpu_bimodal_psi = false;
    do_skip_maximization = false;
    keep_angular_priors_fixed = parser.checkOption("--keep_priors_fixed", "Keep priors fixed, even for local angular searches?");

    // Helical reconstruction
    int helical_section = parser.addSection("Helical reconstruction (in development...)");
    do_helical_refine = parser.checkOption("--helix", "Perform 3D classification or refinement for helices?");
    ignore_helical_symmetry = parser.checkOption("--ignore_helical_symmetry", "Ignore helical symmetry?");
    mymodel.helical_nr_asu = textToInteger(parser.getOption("--helical_nr_asu", "Number of new helical asymmetric units (asu) per box (1 means no helical symmetry is present)", "1"));
    helical_twist_initial = textToFloat(parser.getOption("--helical_twist_initial", "Helical twist (in degrees, positive values for right-handedness)", "0."));
    mymodel.helical_twist_min = textToFloat(parser.getOption("--helical_twist_min", "Minimum helical twist (in degrees, positive values for right-handedness)", "0."));
    mymodel.helical_twist_max = textToFloat(parser.getOption("--helical_twist_max", "Maximum helical twist (in degrees, positive values for right-handedness)", "0."));
    mymodel.helical_twist_inistep = textToFloat(parser.getOption("--helical_twist_inistep", "Initial step of helical twist search (in degrees)", "0."));
    helical_rise_initial = textToFloat(parser.getOption("--helical_rise_initial", "Helical rise (in Angstroms)", "0."));
    mymodel.helical_rise_min = textToFloat(parser.getOption("--helical_rise_min", "Minimum helical rise (in Angstroms)", "0."));
    mymodel.helical_rise_max = textToFloat(parser.getOption("--helical_rise_max", "Maximum helical rise (in Angstroms)", "0."));
    mymodel.helical_rise_inistep = textToFloat(parser.getOption("--helical_rise_inistep", "Initial step of helical rise search (in Angstroms)", "0."));
    helical_nstart = textToInteger(parser.getOption("--helical_nstart", "N-number for the N-start helix (only useful for rotational priors)", "1"));
    helical_z_percentage = textToFloat(parser.getOption("--helical_z_percentage", "This box length along the center of Z axis contains good information of the helix. Important in imposing and refining symmetry", "0.3"));
    helical_tube_inner_diameter = textToFloat(parser.getOption("--helical_inner_diameter", "Inner diameter of helical tubes in Angstroms (for masks of helical references and particles)", "-1."));
    helical_tube_outer_diameter = textToFloat(parser.getOption("--helical_outer_diameter", "Outer diameter of helical tubes in Angstroms (for masks of helical references and particles)", "-1."));
    // Default: the cylinder (helical Refine3D, 220 A mask around a 180 A tube: 4.9 -> 3.2 A with the same postprocess mask)
    helical_cylindrical_mask = true;
    parser.checkOption("--helical_cylindrical_mask", "Mask helical segments with a cylinder as wide as the tube and as long as the mask diameter (the default)");
    if (parser.checkOption("--dont_helical_cylindrical_mask", "Mask helical segments with the tube within a sphere of the mask diameter, as before"))
        helical_cylindrical_mask = false;
    {
        // Default on for helical 2D EM; RELION_HELICAL_AUTO_DIAMETER=0 disables
        const char *env = getenv("RELION_HELICAL_AUTO_DIAMETER");
        helical_auto_diameter = (env != NULL && env[0] != '\0') && !isEnvFlagOff("RELION_HELICAL_AUTO_DIAMETER");
        const bool aut_on = parser.checkOption("--helical_auto_diameter", "2D classes of helical segments: mask each class's reference with a tube as wide as its own average, measured every iteration; the tube of the job is then the mask diameter (default for helical 2D EM, RELION_HELICAL_AUTO_DIAMETER=0 disables)");
        const bool aut_off = parser.checkOption("--dont_helical_auto_diameter", "Mask all classes with the tube of the job");
        if (aut_on)
            helical_auto_diameter = true;
        if (aut_off)
            helical_auto_diameter = false;
        explicit_helical_auto_diameter_opt = (env != NULL && env[0] != '\0') || aut_on || aut_off;
    }
    do_helical_symmetry_local_refinement = parser.checkOption("--helical_symmetry_search", "Perform local refinement of helical symmetry?");
    do_helical_symmetrise_refs = parser.checkOption("--helical_symmetrise_refs", "Before the first iteration, give each class's starting map its own helical twist and rise (from the --ref STAR file)");
    helical_sigma_distance_A = textToFloat(parser.getOption("--helical_sigma_distance_A", "Sigma of distance along the helical tracks (Angstroms; the persistence length of the filament, independent of box size and pixel size)", "-1."));
    helical_sigma_distance = textToFloat(parser.getOption("--helical_sigma_distance", "OLD: sigma of distance along the helical tracks as a fraction of the box size (use --helical_sigma_distance_A)", "-1."));
    if (helical_sigma_distance_A >= 0. && helical_sigma_distance >= 0.)
        REPORT_ERROR("ERROR: give only one of --helical_sigma_distance_A and the older --helical_sigma_distance");

    parseHelicalContextOptions(false);
    helical_keep_tilt_prior_fixed = parser.checkOption("--helical_keep_tilt_prior_fixed", "Keep helical tilt priors fixed (at 90 degrees) in global angular searches?");
    if (ignore_helical_symmetry)
    {
        mymodel.helical_nr_asu = 1; // IMPORTANT !
        do_helical_symmetry_local_refinement = false;
        helical_twist_initial = mymodel.helical_twist_min = mymodel.helical_twist_max = mymodel.helical_twist_inistep = 0.;
        helical_rise_initial = mymodel.helical_rise_min = mymodel.helical_rise_max = mymodel.helical_rise_inistep = 0.;
        helical_z_percentage = 0.;
    }
    mymodel.initialiseHelicalParametersLists(helical_twist_initial, helical_rise_initial);
    mymodel.is_helix = do_helical_refine;
    RFLOAT tmp_RFLOAT = 0.;
    if (mymodel.helical_rise_min > mymodel.helical_rise_max)
        SWAP(mymodel.helical_rise_min, mymodel.helical_rise_max, tmp_RFLOAT);
    if (mymodel.helical_twist_min > mymodel.helical_twist_max)
        SWAP(mymodel.helical_twist_min, mymodel.helical_twist_max, tmp_RFLOAT);
    helical_fourier_mask_resols = parser.getOption("--helical_exclude_resols", "Resolutions (in A) along helical axis to exclude from refinement (comma-separated pairs, e.g. 50,5)", "");
    fn_fourier_mask = parser.getOption("--fourier_mask", "Originally-sized, FFTW-centred image with Fourier mask for Projector", "None");
    parseKeepFullFilaments(false);

    // CTF, norm, scale, bfactor correction etc.
    int corrections_section = parser.addSection("Corrections");
    do_ctf_correction = parser.checkOption("--ctf", "Perform CTF correction?");
    do_ctf_padding = parser.checkOption("--pad_ctf", "Perform CTF padding to treat CTF aliaising better?");
    if (do_ctf_padding)
        REPORT_ERROR("--pad_ctf currently disabled.");
    intact_ctf_first_peak = parser.checkOption("--ctf_intact_first_peak", "Ignore CTFs until their first peak?");
    refs_are_ctf_corrected = !parser.checkOption("--ctf_uncorrected_ref", "Have the input references not been CTF-amplitude corrected?");
    if (checkParameter(argc, argv, "--ctf_corrected_ref"))
        std::cerr << "Warning: the option --ctf_corrected_ref has been removed. By default, this is assumed to be true. If the reference is not CTF corrected, use --ctf_uncorrected_ref.\n" << std::endl;

    ctf_phase_flipped = parser.checkOption("--ctf_phase_flipped", "Have the data been CTF phase-flipped?");
    only_flip_phases = parser.checkOption("--only_flip_phases", "Only perform CTF phase-flipping? (default is full amplitude-correction)");
    do_norm_correction = parser.checkOption("--norm", "Perform normalisation-error correction?");
    do_scale_correction = parser.checkOption("--scale", "Perform intensity-scale corrections on image groups?");
    // Allow switching off norm and scale (which is on by default in the GUI)
    if (parser.checkOption("--no_norm", "Switch off normalisation-error correction?"))
        do_norm_correction = false;
    if (parser.checkOption("--no_scale", "Switch off intensity-scale corrections on image groups?"))
        do_scale_correction = false;

    // SGD stuff
    int grad_section = parser.addSection("Stochastic Gradient Descent");
    gradient_refine = parser.checkOption("--grad", "Perform gradient based optimisation (instead of default expectation-maximization)");
    grad_em_iters = textToInteger(parser.getOption("--grad_em_iters", "Number of iterations at the end of a gradient refinement using Expectation-Maximization", "0"));
    // Stochastic EM is implemented as a variant of SGD, though it is really a different algorithm!

    grad_ini_frac = textToFloat(parser.getOption("--grad_ini_frac", "Fraction of iterations in the initial phase of refinement", "0.3"));
    grad_fin_frac = textToFloat(parser.getOption("--grad_fin_frac", "Fraction of iterations in the final phase of refinement", "0.2"));

    if (grad_ini_frac <= 0 || 1 <= grad_ini_frac)
        REPORT_ERROR("Invalid value for --grad_ini_frac.");
    if (grad_fin_frac <= 0 || 1 <= grad_fin_frac)
        REPORT_ERROR("Invalid value for --grad_fin_frac.");

    if (grad_ini_frac + grad_fin_frac > 0.9) {
        RFLOAT sum = grad_ini_frac + grad_fin_frac + 0.1;
        grad_ini_frac /= sum;
        grad_fin_frac /= sum;
    }
    grad_ini_iter = nr_iter * grad_ini_frac;
    grad_fin_iter = nr_iter * grad_fin_frac;
    grad_inbetween_iter = nr_iter - grad_ini_iter - grad_fin_iter;
    if (grad_inbetween_iter < 0)
        grad_inbetween_iter = 0;

    grad_min_resol = textToInteger(parser.getOption("--grad_min_resol", "Adjusting the signal under-estimation during gradient optimization to this resolution.", "20"));
    grad_ini_resol = textToInteger(parser.getOption("--grad_ini_resol", "Resolution cutoff during the initial gradient refinement iterations (A)", "-1"));
    grad_fin_resol = textToInteger(parser.getOption("--grad_fin_resol", "Resolution cutoff during the final gradient refinement iterations (A)", "-1"));
    grad_ini_subset_size = textToInteger(parser.getOption("--grad_ini_subset", "Mini-batch size during the initial gradient refinement iterations", "-1"));
    grad_fin_subset_size = textToInteger(parser.getOption("--grad_fin_subset", "Mini-batch size during the final gradient refinement iterations", "-1"));
    mu = textToFloat(parser.getOption("--mu", "Momentum parameter for gradient refinement updates", "0.9"));

    grad_stepsize = textToFloat(parser.getOption("--grad_stepsize", "Step size parameter for gradient optimisation.", "-1"));
    grad_stepsize_scheme = parser.getOption("--grad_stepsize_scheme",
            "Gradient step size updates scheme. Valid values are plain or <inflate>-step . Where <inflate> is the initial inflate.","");

    write_every_grad_iter = textToInteger(parser.getOption("--grad_write_iter", "Write out model every so many iterations in SGD (default is writing out all iters)", "10"));
    maximum_significants_arg = textToInteger(parser.getOption("--maxsig", "Maximum number of most significant poses & translations to consider", "-1"));
    do_init_blobs = !parser.checkOption("--no_init_blobs", "Use this to switch off initializing models with random Gaussians (which is new in relion-4.0).");
    explicit_init_blobs = parser.checkOption("--init_blobs", "Force initialising models with random Gaussians (even for helical 2D)");
    if (explicit_init_blobs)
        do_init_blobs = true;
    do_som = parser.checkOption("--som", "Calculate self-organizing map instead of classification.");
    som_starting_nodes = textToInteger(parser.getOption("--som_ini_nodes", "Number of initial SOM nodes.", "2"));
    som_connectivity = textToFloat(parser.getOption("--som_connectivity", "Number of average active neighbour connections.", "5.0"));
    som_inactivity_threshold = textToFloat(parser.getOption("--som_inactivity_threshold", "Threshold for inactivity before node is dropped.", "0.01"));
    som_neighbour_pull = textToFloat(parser.getOption("--som_neighbour_pull", "Portion of gradient applied to connected nodes.", "0.2"));
    class_inactivity_threshold = textToFloat(parser.getOption("--class_inactivity_threshold", "Replace classes with little activity during gradient based classification.", "0"));

    if (do_som && !gradient_refine)
        REPORT_ERROR("SOM can only be calculated with a gradient optimization.");

    if (do_som && mymodel.nr_classes < 3)
        REPORT_ERROR("Too low maximum class limit for SOM calculations.");

    if (do_som && som_starting_nodes > mymodel.nr_classes)
        REPORT_ERROR("Cannot initiate more nodes than maximum number of nodes.");

    if (som_neighbour_pull < 0 || 1 <= som_neighbour_pull)
        REPORT_ERROR("--som_neighbour_pull should be more then or equal to zero and less than one.");

    // Subtomo Avg stuff
    int subtomogram_section = parser.addSection("Subtomogram averaging");
    normalised_subtomos = parser.checkOption("--normalised_subtomo", "Have subtomograms been multiplicity normalised? (Default=False)");
    do_skip_subtomo_correction = parser.checkOption("--skip_subtomo_multi", "Skip subtomo multiplicity correction");
    ctf3d_squared = !parser.checkOption("--ctf3d_not_squared", "CTF3D files contain sqrt(CTF^2) patterns");
    subtomo_multi_thr = textToFloat(parser.getOption("--subtomo_multi_thr", "Threshold to remove marginal voxels during expectation", "0.01"));

    // Computation stuff
    // The number of threads is always read from the command line
    int computation_section = parser.addSection("Computation");
    x_pool = textToInteger(parser.getOption("--pool", "Number of images to pool for each thread task", "1"));
    nr_threads = threadsOption(parser.getOption("--j", "Number of threads to run in parallel (default: one per CPU core the process may use)", "auto"));
    combine_weights_thru_disc = !parser.checkOption("--dont_combine_weights_via_disc", "Send the large arrays of summed weights through the MPI network, instead of writing large files to disc");
    do_shifts_onthefly = parser.checkOption("--onthefly_shifts", "Calculate shifted images on-the-fly, do not store precalculated ones in memory");
    do_parallel_disc_io = !parser.checkOption("--no_parallel_disc_io", "Do NOT let parallel (MPI) processes access the disc simultaneously (use this option with NFS)");
    do_preread_images  = parser.checkOption("--preread_images", "Use this to let the leader process read all particles into memory. Be careful you have enough RAM for large data sets!");
    fn_scratch = parser.getOption("--scratch_dir", "If provided, particle stacks will be copied to this local scratch disk prior to refinement.", "");
    keep_free_scratch_Gb = textToFloat(parser.getOption("--keep_free_scratch", "Space available for copying particle stacks (in Gb)", "10"));
    do_reuse_scratch = parser.checkOption("--reuse_scratch", "Re-use data on scratchdir, instead of wiping it and re-copying all data.");
    keep_scratch = parser.checkOption("--keep_scratch", "Don't remove scratch after convergence. Following jobs that use EXACTLY the same particles should use --reuse_scratch.");
    fn_cache = parser.getOption("--cache_dir", "Local SSD cache directory for persistent particle stack caching", "");
    cache_copy_threads = textToInteger(parser.getOption("--cache_copy_threads", "Number of parallel threads for cache file copy (default 4)", "4"));
    do_prefetch = !parser.checkOption("--no_prefetch", "Disable background prefetching of the next pool's particle images");
    do_fast_subsets = parser.checkOption("--fast_subsets", "Use faster optimisation by using subsets of the data in the first 15 iterations");
#ifdef ALTCPU
    do_cpu = parser.checkOption("--cpu", "Use intel vectorisation implementation for CPU");
#else
    do_cpu = false;
#endif

#ifdef _SYCL_ENABLED
	char* pEnvSyclCuda = std::getenv("relionSyclUseCuda");
	std::string strSyclCuda = (pEnvSyclCuda == nullptr) ? "0" : pEnvSyclCuda;
	std::transform(strSyclCuda.begin(), strSyclCuda.end(), strSyclCuda.begin(), [](unsigned char c){return static_cast<char>(std::tolower(c));});
	const bool isSyclCuda = (strSyclCuda == "1" || strSyclCuda == "on") ? true : false;

	char* pEnvSyclHip = std::getenv("relionSyclUseHip");
	std::string strSyclHip = (pEnvSyclHip == nullptr) ? "0" : pEnvSyclHip;
	std::transform(strSyclHip.begin(), strSyclHip.end(), strSyclHip.begin(), [](unsigned char c){return static_cast<char>(std::tolower(c));});
	const bool isSyclHip = (strSyclHip == "1" || strSyclHip == "on") ? true : false;

	do_sycl = parser.checkOption("--gpu", "Use available SYCL Level Zero GPU resources for some calculations");
	if(! do_sycl) do_sycl = parser.checkOption("--sycl", "Use available SYCL Level Zero GPU resources for some calculations");
	do_sycl_levelzero = parser.checkOption("--sycl-levelzero", "Use available SYCL Level Zero GPU resources for some calculations");
	do_sycl_cuda = parser.checkOption("--sycl-cuda", "Use available SYCL CUDA GPU resources for some calculations");
	do_sycl_hip = parser.checkOption("--sycl-hip", "Use available SYCL HIP GPU resources for some calculations");
	do_sycl_opencl = parser.checkOption("--sycl-opencl", "Use available SYCL OpenCL GPU resources for some calculations");
	do_sycl_cpu = parser.checkOption("--sycl-cpu", "Use available SYCL OpenCL CPU resources for some calculations");

	if(do_sycl_levelzero)
		gpu_ids = parser.getOption("--sycl-levelzero", "Device ids for each MPI-thread","default");
	else if(do_sycl_cuda)
		gpu_ids = parser.getOption("--sycl-cuda", "Device ids for each MPI-thread","default");
	else if(do_sycl_hip)
		gpu_ids = parser.getOption("--sycl-hip", "Device ids for each MPI-thread","default");
	else if(do_sycl_opencl)
		gpu_ids = parser.getOption("--sycl-opencl", "Device ids for each MPI-thread","default");
	else if(do_sycl_cpu)
		gpu_ids = parser.getOption("--sycl-cpu", "Device ids for each MPI-thread","default");
	else if (do_sycl)
	{
		gpu_ids = parser.getOption("--gpu", "Device ids for each MPI-thread","default");
		if (gpu_ids == "default")
			gpu_ids = parser.getOption("--sycl", "Device ids for each MPI-thread","default");
	}

	if (isSyclCuda && do_sycl)
		do_sycl_cuda = true;
	else if (isSyclHip && do_sycl)
		do_sycl_hip = true;
	else if (do_sycl)
		do_sycl_levelzero = true;
	if (do_sycl_levelzero || do_sycl_cuda || do_sycl_hip || do_sycl_opencl || do_sycl_cpu)
		do_sycl = true;
#else
	do_sycl = false;
	do_sycl_levelzero = do_sycl_cuda = do_sycl_hip = do_sycl_opencl = do_sycl_cpu = false;

    do_gpu = parser.checkOption("--gpu", "Use available gpu resources for some calculations");
    gpu_ids = parser.getOption("--gpu", "Device ids for each MPI-thread","default");
#endif
#if !defined _CUDA_ENABLED && !defined _HIP_ENABLED
    if(do_gpu)
    {
        std::cerr << "+ WARNING : Relion was compiled without CUDA >= 7.0 or HIP with ROCm >= 4.0 - you do NOT have support for GPUs" << std::endl;
        do_gpu = false;
    }
#endif
    double temp_reqSize = textToDouble(parser.getOption("--free_gpu_memory", "GPU device memory (in Mb) to leave free after allocation.", "0"));
    if(!do_zero_mask)
        temp_reqSize += 100;
    temp_reqSize *= 1000*1000;
    if(temp_reqSize<0)
        REPORT_ERROR("Invalid free_gpu_memory value.");
    else
        requested_free_gpu_memory =  temp_reqSize;

    // Expert options
    int expert_section = parser.addSection("Expert options");
    mymodel.padding_factor = textToFloat(parser.getOption("--pad", "Oversampling factor for the Fourier transforms of the references", "2"));

    ref_angpix = textToFloat(parser.getOption("--ref_angpix", "Pixel size (in A) for the input reference (default is to read from header)", "-1."));
    mymodel.interpolator = (parser.checkOption("--NN", "Perform nearest-neighbour instead of linear Fourier-space interpolation?")) ? NEAREST_NEIGHBOUR : TRILINEAR;
    mymodel.r_min_nn = textToInteger(parser.getOption("--r_min_nn", "Minimum number of Fourier shells to perform linear Fourier-space interpolation", "10"));
    // Reference central slices use NUFFT by default; RELION_INTERPOLATION=linear
    // selects the classic trilinear interpolation.  Seed the NUFFT tuning knobs
    // from the environment first, so an explicit command-line value still wins.
    Projector::applyFinufftEnvDefaults();
    Projector::finufft_mode_crop = textToFloat(parser.getOption("--finufft_mode_crop", "Size of the NUFFT mode array as a multiple of the box size (higher is more accurate and much more expensive)", Projector::finufftModeCropAsString()));
    Projector::finufft_tol = textToDouble(parser.getOption("--finufft_tol", "Requested relative accuracy of the NUFFT central-slice transforms", Projector::finufftTolAsString()));
    finufft_batch_budget_mb = textToInteger(parser.getOption("--finufft_batch_mb", "Memory budget (MB, per thread) for the batch of pre-computed NUFFT reference slices", getFinufftBatchBudgetDefault()));
    refproj_cache_budget_mb = textToInteger(parser.getOption("--finufft_cache_mb", "Memory budget (MB) for the shared, once-per-iteration cache of NUFFT reference projections (0 disables it)", getFinufftCacheBudgetDefault()));
    verb = textToInteger(parser.getOption("--verb", "Verbosity (1=normal, 0=silent)", "1"));
    random_seed = textToInteger(parser.getOption("--random_seed", "Number for the random seed generator", "-1"));
    max_coarse_size = textToInteger(parser.getOption("--coarse_size", "Maximum image size for the first pass of the adaptive sampling approach", "-1"));
    adaptive_fraction = textToFloat(parser.getOption("--adaptive_fraction", "Fraction of the weights to be considered in the first pass of adaptive oversampling ", "0.999"));
    width_mask_edge = textToInteger(parser.getOption("--maskedge", "Width of the soft edge of the spherical mask (in pixels). The default is 10 for helical refinement, otherwise 5.", "5"));
    // If we're doing helical, and maskedge is not given, use a default maskedge of 10
    if (helical_tube_outer_diameter > 0. && !checkParameter(argc, argv, "--maskedge")) width_mask_edge = 10.;
    fix_sigma_noise = parser.checkOption("--fix_sigma_noise", "Fix the experimental noise spectra?");
    fix_sigma_offset = parser.checkOption("--fix_sigma_offset", "Fix the stddev in the origin offsets?");
    incr_size = textToInteger(parser.getOption("--incr_size", "Number of Fourier shells beyond the current resolution to be included in refinement", "10"));
    do_print_metadata_labels = parser.checkOption("--print_metadata_labels", "Print a table with definitions of all metadata labels, and exit");
    do_print_symmetry_ops = parser.checkOption("--print_symmetry_ops", "Print all symmetry transformation matrices, and exit");
    strict_highres_exp = textToFloat(parser.getOption("--strict_highres_exp", "High resolution limit (in Angstrom) to restrict probability calculations in the expectation step", "-1"));
    strict_lowres_exp = textToFloat(parser.getOption("--strict_lowres_exp", "Low resolution limit (in Angstrom) to restrict probability calculations in the expectation step", "-1"));
    dont_raise_norm_error = parser.checkOption("--dont_check_norm", "Skip the check whether the images are normalised correctly");
    do_always_cc  = parser.checkOption("--always_cc", "Perform CC-calculation in all iterations (useful for faster denovo model generation?)");
    do_phase_random_fsc = parser.checkOption("--solvent_correct_fsc", "Correct FSC curve for the effects of the solvent mask?");
    do_skip_maximization = parser.checkOption("--skip_maximize", "Skip maximization step (only write out data.star file)?");
    failsafe_threshold = textToInteger(parser.getOption("--failsafe_threshold", "Maximum number of particles permitted to be handled by fail-safe mode, due to zero sum of weights, before exiting with an error (GPU only).", "40"));

    do_blush = parser.checkOption("--blush", "Perform the reconstruction with the Blush algorithm.");
    blush_model = parser.getOption("--blush_model", "File location of a non-standard blush model", "");
    skip_spectral_trailing = parser.checkOption("--blush_skip_spectral_trailing", "Skip spectral trailing during Blush reconstruction (WARNING: This may inflate resolution estimates)");

    do_external_reconstruct = parser.checkOption("--external_reconstruct", "Perform the reconstruction step outside relion_refine, e.g. for learned priors?)");

    // Ewald-sphere correction options
    int ewald_section = parser.addSection("Ewald-sphere correction options");
    do_ewald = parser.checkOption("--ewald", "Correct for Ewald-sphere curvature (developmental)");
    is_reverse = parser.checkOption("--reverse_curvature", "Try curvature the other way around");
    if (do_ewald && !do_ctf_correction)
        do_ctf_correction = true;

    nr_iter_max = textToInteger(parser.getOption("--auto_iter_max", "In auto-refinement, stop at this iteration.", "999"));
    auto_ignore_angle_changes = parser.checkOption("--auto_ignore_angles", "In auto-refinement, update angular sampling regardless of changes in orientations for convergence. This makes convergence faster.");
    auto_resolution_based_angles= parser.checkOption("--auto_resol_angles", "In auto-refinement, update angular sampling based on resolution-based required sampling. This makes convergence faster.");
    allow_coarser_samplings = parser.checkOption("--allow_coarser_sampling", "In 2D/3D classification, allow coarser angular and translational samplings if accuracies are bad (typically in earlier iterations.");
    do_trust_ref_size = parser.checkOption("--trust_ref_size", "Trust the pixel and box size of the input reference; by default the program will die if these are different from the first optics group of the data");
    minimum_nr_particles_sigma2_noise = textToInteger(parser.getOption("--nr_parts_sigma2noise", "Number of particles (per optics group) for initial noise spectra estimation (default 1000 for SPA and 100 for STA).", "-1"));
    ///////////////// Special stuff for first iteration (only accessible via CL, not through readSTAR ////////////////////

    // When reading from the CL: always start at iteration 1 and subset 1
    iter = 0;
    // When starting from CL: always calculate initial sigma_noise
    do_calculate_initial_sigma_noise = true;
    // Start average norm correction at 1!
    mymodel.avg_norm_correction = 1.;
    // Always initialise the PDF of the directions
    directions_have_changed = true;

    // Only reconstruct and join random halves are only available when continuing an old run
    do_join_random_halves = false;

    // For auto-sampling and convergence check
    nr_iter_wo_resol_gain = 0;
    nr_iter_wo_large_hidden_variable_changes = 0;
    current_changes_optimal_classes = 9999999;
    current_changes_optimal_offsets = 999.;
    current_changes_optimal_orientations = 999.;
    smallest_changes_optimal_classes = 9999999;
    smallest_changes_optimal_offsets = 999.;
    smallest_changes_optimal_orientations = 999.;
    acc_rot = acc_trans = 999.;

    best_resol_thus_far = 1./999.;
    has_converged = false;
    has_high_fsc_at_limit = false;
    has_large_incr_size_iter_ago = 0;
    do_initialise_bodies = false;

    // By default, start with nr_bodies to 1
    mymodel.nr_bodies = 1;
    fn_body_masks = "None";

    // Debugging/analysis/hidden stuff
    do_map = !checkParameter(argc, argv, "--no_map");
    minres_map = textToInteger(getParameter(argc, argv, "--minres_map", "5"));
    abort_at_resolution = textToFloat(parser.getOption("--abort_at_resolution", "Abort when resolution reaches beyond this value", "-1", true));
    do_bfactor = checkParameter(argc, argv, "--bfactor");
    gridding_nr_iter = textToInteger(getParameter(argc, argv, "--gridding_iter", "10"));
    debug1 = textToFloat(getParameter(argc, argv, "--debug1", "0"));
    debug2 = textToFloat(getParameter(argc, argv, "--debug2", "0"));
    debug3 = textToFloat(getParameter(argc, argv, "--debug3", "0"));
    // Read in initial sigmaNoise spectrum
    fn_sigma = getParameter(argc, argv, "--sigma","");
    do_calculate_initial_sigma_noise = (fn_sigma == "") ? true : false;
    sigma2_fudge = textToFloat(getParameter(argc, argv, "--sigma2_fudge", "1"));
    do_acc_currentsize_despite_highres_exp = checkParameter(argc, argv, "--accuracy_current_size");
    do_sequential_halves_recons  = checkParameter(argc, argv, "--sequential_halves_recons");
    do_always_join_random_halves = checkParameter(argc, argv, "--always_join_random_halves");
    do_use_all_data = checkParameter(argc, argv, "--use_all_data");
    do_only_sample_tilt  = checkParameter(argc, argv, "--only_sample_tilt");
    minimum_angular_sampling = textToFloat(getParameter(argc, argv, "--minimum_angular_sampling", "0"));
    maximum_angular_sampling = textToFloat(getParameter(argc, argv, "--maximum_angular_sampling", "0"));
    asymmetric_padding = parser.checkOption("--asymmetric_padding", "", "false", true);
    skip_gridding = !parser.checkOption("--dont_skip_gridding", "Perform gridding in the reconstruction step (obsolete?)");
    debug_split_random_half = textToInteger(getParameter(argc, argv, "--debug_split_random_half", "0"));
    skip_realspace_helical_sym = parser.checkOption("--skip_realspace_helical_sym", "", "false", true);
    do_shared_ref_seeds = !parser.checkOption("--no_shared_ref_seeds", "Do not seed randomly among classes that start from the same map (by default, classes whose --ref rows hold identical maps, or the same rlnReferenceSeedGroup, are seeded together: in the first iteration each particle goes to one random class of its group)");

	min_sigma2_offset = textToFloat(parser.getOption("--min_sigma2_offset", "Lower bound for sigma2 for offset", "2.", true));

#ifdef DEBUG_READ
    std::cerr<<"MlOptimiser::parseInitial Done"<<std::endl;
#endif
}

void MlOptimiser::read(FileName fn_in, int rank, bool do_prevent_preread)
{
//#define DEBUG_READ
#ifdef DEBUG_READ
    std::cerr<<"MlOptimiser::readStar entering ..."<<std::endl;
#endif

    if (rank == 0)
        std::cout << " Reading in optimiser.star ..." << std::endl;

    // Open input file
    std::ifstream in(fn_in.data(), std::ios_base::in);
    if (in.fail())
        REPORT_ERROR( (std::string) "MlOptimiser::readStar: File " + fn_in + " cannot be read." );

    MetaDataTable MD;

    // Read general stuff
    FileName fn_model, fn_model2, fn_sampling;
    MD.readStar(in, "optimiser_general");
    in.close();

    if (!MD.getValue(EMDL_OPTIMISER_OUTPUT_ROOTNAME, fn_out) ||
        !MD.getValue(EMDL_OPTIMISER_MODEL_STARFILE, fn_model) ||
        !MD.getValue(EMDL_OPTIMISER_DATA_STARFILE, fn_data) ||
        !MD.getValue(EMDL_OPTIMISER_SAMPLING_STARFILE, fn_sampling) ||
        !MD.getValue(EMDL_OPTIMISER_ITERATION_NO, iter) ||
        !MD.getValue(EMDL_OPTIMISER_NR_ITERATIONS, nr_iter) ||
        !MD.getValue(EMDL_OPTIMISER_DO_SPLIT_RANDOM_HALVES, do_split_random_halves) ||
        !MD.getValue(EMDL_OPTIMISER_LOWRES_JOIN_RANDOM_HALVES, low_resol_join_halves) ||
        !MD.getValue(EMDL_OPTIMISER_ADAPTIVE_OVERSAMPLING, adaptive_oversampling) ||
        !MD.getValue(EMDL_OPTIMISER_ADAPTIVE_FRACTION, adaptive_fraction) ||
        !MD.getValue(EMDL_OPTIMISER_RANDOM_SEED, random_seed) ||
        !MD.getValue(EMDL_OPTIMISER_PARTICLE_DIAMETER, particle_diameter) ||
        !MD.getValue(EMDL_OPTIMISER_WIDTH_MASK_EDGE, width_mask_edge) ||
        !MD.getValue(EMDL_OPTIMISER_DO_ZERO_MASK, do_zero_mask) ||
        !MD.getValue(EMDL_OPTIMISER_DO_SOLVENT_FLATTEN, do_solvent) ||
        !MD.getValue(EMDL_OPTIMISER_SOLVENT_MASK_NAME, fn_mask) ||
        !MD.getValue(EMDL_OPTIMISER_SOLVENT_MASK2_NAME, fn_mask2) ||
        !MD.getValue(EMDL_OPTIMISER_TAU_SPECTRUM_NAME, fn_tau) ||
        !MD.getValue(EMDL_OPTIMISER_MAX_COARSE_SIZE, max_coarse_size) ||
        !MD.getValue(EMDL_OPTIMISER_HIGHRES_LIMIT_EXP, strict_highres_exp) ||
        !MD.getValue(EMDL_OPTIMISER_INCR_SIZE, incr_size) ||
        !MD.getValue(EMDL_OPTIMISER_DO_MAP, do_map) ||
        !MD.getValue(EMDL_OPTIMISER_DO_AUTO_REFINE, do_auto_refine) ||
        !MD.getValue(EMDL_OPTIMISER_AUTO_LOCAL_HP_ORDER, autosampling_hporder_local_searches) ||
        !MD.getValue(EMDL_OPTIMISER_NR_ITER_WO_RESOL_GAIN, nr_iter_wo_resol_gain) ||
        !MD.getValue(EMDL_OPTIMISER_BEST_RESOL_THUS_FAR, best_resol_thus_far) ||
        !MD.getValue(EMDL_OPTIMISER_NR_ITER_WO_HIDDEN_VAR_CHANGES, nr_iter_wo_large_hidden_variable_changes) ||
        !MD.getValue(EMDL_OPTIMISER_DO_SKIP_ALIGN, do_skip_align) ||
        //!MD.getValue(EMDL_OPTIMISER_DO_SKIP_ROTATE, do_skip_rotate) ||
        !MD.getValue(EMDL_OPTIMISER_ACCURACY_ROT, acc_rot) ||
        !MD.getValue(EMDL_OPTIMISER_CHANGES_OPTIMAL_ORIENTS, current_changes_optimal_orientations) ||
        !MD.getValue(EMDL_OPTIMISER_CHANGES_OPTIMAL_OFFSETS, current_changes_optimal_offsets) ||
        !MD.getValue(EMDL_OPTIMISER_CHANGES_OPTIMAL_CLASSES, current_changes_optimal_classes) ||
        !MD.getValue(EMDL_OPTIMISER_SMALLEST_CHANGES_OPT_ORIENTS, smallest_changes_optimal_orientations) ||
        !MD.getValue(EMDL_OPTIMISER_SMALLEST_CHANGES_OPT_OFFSETS, smallest_changes_optimal_offsets) ||
        !MD.getValue(EMDL_OPTIMISER_SMALLEST_CHANGES_OPT_CLASSES, smallest_changes_optimal_classes) ||
        !MD.getValue(EMDL_OPTIMISER_HAS_CONVERGED, has_converged) ||
        !MD.getValue(EMDL_OPTIMISER_HAS_HIGH_FSC_AT_LIMIT, has_high_fsc_at_limit) ||
        !MD.getValue(EMDL_OPTIMISER_HAS_LARGE_INCR_SIZE_ITER_AGO, has_large_incr_size_iter_ago) ||
        !MD.getValue(EMDL_OPTIMISER_DO_CORRECT_NORM, do_norm_correction) ||
        !MD.getValue(EMDL_OPTIMISER_DO_CORRECT_SCALE, do_scale_correction) ||
        !MD.getValue(EMDL_OPTIMISER_DO_CORRECT_CTF, do_ctf_correction) ||
        !MD.getValue(EMDL_OPTIMISER_IGNORE_CTF_UNTIL_FIRST_PEAK, intact_ctf_first_peak) ||
        !MD.getValue(EMDL_OPTIMISER_DATA_ARE_CTF_PHASE_FLIPPED, ctf_phase_flipped) ||
        !MD.getValue(EMDL_OPTIMISER_DO_ONLY_FLIP_CTF_PHASES, only_flip_phases) ||
        !MD.getValue(EMDL_OPTIMISER_REFS_ARE_CTF_CORRECTED, refs_are_ctf_corrected) ||
        !MD.getValue(EMDL_OPTIMISER_FIX_SIGMA_NOISE, fix_sigma_noise) ||
        !MD.getValue(EMDL_OPTIMISER_FIX_SIGMA_OFFSET, fix_sigma_offset) ||
        !MD.getValue(EMDL_OPTIMISER_MAX_NR_POOL, nr_pool)  )
        REPORT_ERROR("MlOptimiser::readStar: incorrect optimiser_general table");

	if (!MD.getValue(EMDL_OPTIMISER_DO_FIX_CLASSES, do_fix_classes))
		do_fix_classes = false;

    // Backward compatibility with RELION-1.4
    if (!MD.getValue(EMDL_OPTIMISER_LOCAL_SYMMETRY_FILENAME, fn_local_symmetry))
        fn_local_symmetry = "None";
    if (!MD.getValue(EMDL_OPTIMISER_DO_HELICAL_REFINE, do_helical_refine))
        do_helical_refine = false;
    if (!MD.getValue(EMDL_OPTIMISER_IGNORE_HELICAL_SYMMETRY, ignore_helical_symmetry))
        ignore_helical_symmetry = false;
    if (!MD.getValue(EMDL_OPTIMISER_HELICAL_TWIST_INITIAL, helical_twist_initial))
        helical_twist_initial = 0.;
    if (!MD.getValue(EMDL_OPTIMISER_HELICAL_RISE_INITIAL, helical_rise_initial))
            helical_rise_initial = 0.;
    if (!MD.getValue(EMDL_OPTIMISER_HELICAL_Z_PERCENTAGE, helical_z_percentage))
        helical_z_percentage = 0.3;
    if (!MD.getValue(EMDL_OPTIMISER_HELICAL_NSTART, helical_nstart))
        helical_nstart = 1;
    if (!MD.getValue(EMDL_OPTIMISER_HELICAL_TUBE_INNER_DIAMETER, helical_tube_inner_diameter))
        helical_tube_inner_diameter = -1.;
    if (!MD.getValue(EMDL_OPTIMISER_HELICAL_TUBE_OUTER_DIAMETER, helical_tube_outer_diameter))
        helical_tube_outer_diameter = -1.;
    if (!MD.getValue(EMDL_OPTIMISER_HELICAL_CYLINDRICAL_MASK, helical_cylindrical_mask))
        helical_cylindrical_mask = false;   // runs from before the option
    if (!MD.getValue(EMDL_OPTIMISER_HELICAL_AUTO_TUBE_DIAMETER, helical_auto_diameter))
        helical_auto_diameter = false;
    if (!MD.getValue(EMDL_OPTIMISER_HELICAL_SYMMETRY_LOCAL_REFINEMENT, do_helical_symmetry_local_refinement))
        do_helical_symmetry_local_refinement = false;
    // The Angstrom value written by this version wins; otherwise the older fraction of the box size
    if (!MD.getValue(EMDL_OPTIMISER_HELICAL_SIGMA_DISTANCE_ANGSTROM, helical_sigma_distance_A))
        helical_sigma_distance_A = -1.;
    if (helical_sigma_distance_A >= 0. || !MD.getValue(EMDL_OPTIMISER_HELICAL_SIGMA_DISTANCE, helical_sigma_distance))
        helical_sigma_distance = -1.;
    if (!MD.getValue(EMDL_OPTIMISER_HELICAL_KEEP_TILT_PRIOR_FIXED, helical_keep_tilt_prior_fixed))
            helical_keep_tilt_prior_fixed = false;
    if (!MD.getValue(EMDL_OPTIMISER_HELICAL_KEEP_FULL_FILAMENTS, do_keep_full_filaments))
        do_keep_full_filaments = false;
    if (!MD.getValue(EMDL_OPTIMISER_DO_BIMODAL_PSI, do_bimodal_psi))
        do_bimodal_psi = false;
    if (!MD.getValue(EMDL_OPTIMISER_DO_SORT_CLASSES, do_sort_classes))
        do_sort_classes = false;
    if (!MD.getValue(EMDL_OPTIMISER_SORT_CLASSES_JUNK, sort_classes_junk))
        sort_classes_junk = 1.5;
    if (!MD.getValue(EMDL_OPTIMISER_DO_HELICAL_CONTEXT, do_helical_context))
        do_helical_context = false;
    if (!MD.getValue(EMDL_OPTIMISER_HELICAL_CONTEXT_START, helical_context_start_iter))
        helical_context_start_iter = 4;
    if (!MD.getValue(EMDL_OPTIMISER_HELICAL_CONTEXT_TYPES, helical_context.nr_types))
        helical_context.nr_types = 4;
    if (!MD.getValue(EMDL_OPTIMISER_HELICAL_CONTEXT_TYPES_MIN, helical_context_types_min))
        helical_context_types_min = helical_context.nr_types;
    if (!MD.getValue(EMDL_OPTIMISER_HELICAL_CONTEXT_TYPES_MAX, helical_context_types_max))
        helical_context_types_max = -1;
    if (!MD.getValue(EMDL_OPTIMISER_HELICAL_CONTEXT_TYPES_SELECTED, helical_context_types_selected))
        helical_context_types_selected = false;
    if (!MD.getValue(EMDL_OPTIMISER_HELICAL_CONTEXT_TYPES_LAST_ITER, helical_context_types_last_iter))
        helical_context_types_last_iter = -1;
    if (!MD.getValue(EMDL_OPTIMISER_HELICAL_CONTEXT_TEMPER, helical_context.temper))
        helical_context.temper = -1.;
    if (!MD.getValue(EMDL_OPTIMISER_HELICAL_CONTEXT_EXCLUDE, helical_context.exclude_angst))
        helical_context.exclude_angst = -1.;
    if (!MD.getValue(EMDL_OPTIMISER_DO_FIX_GPU_BIMODAL_PSI, do_fix_gpu_bimodal_psi))
        do_fix_gpu_bimodal_psi = false;
    if (!MD.getValue(EMDL_OPTIMISER_HELICAL_CONTEXT_TYPES_TOL, helical_context_types_tol))
        helical_context_types_tol = 0.01;
    if (!MD.getValue(EMDL_OPTIMISER_HELICAL_CONTEXT_TYPES_AGREE, helical_context_types_agree))
        helical_context_types_agree = 0.75;
    if (!MD.getValue(EMDL_OPTIMISER_HELICAL_CONTEXT_TYPES_EVERY, helical_context_types_every))
        helical_context_types_every = 5;
    if (!MD.getValue(EMDL_OPTIMISER_HELICAL_CONTEXT_WARM, helical_context_warm))
        helical_context_warm = false;
    if (!MD.getValue(EMDL_OPTIMISER_HELICAL_TRACK_SIGMA_ANGSTROM, helical_track_sigma_A))
        helical_track_sigma_A = 3.5;
    if (!MD.getValue(EMDL_OPTIMISER_DO_HELICAL_POLARITY, do_helical_polarity))
        do_helical_polarity = false;
    if (!MD.getValue(EMDL_OPTIMISER_HELICAL_POLARITY_START, helical_polarity_start_iter))
        helical_polarity_start_iter = 3;
    if (!MD.getValue(EMDL_OPTIMISER_DO_HELICAL_TRACK_SMOOTH, do_helical_track_smooth))
        do_helical_track_smooth = (do_helical_context && !isEnvFlagOff("RELION_HELICAL_TRACK_SMOOTH"));
    if (!MD.getValue(EMDL_OPTIMISER_HELICAL_TILT_WEIGHT_SIGMA, helical_tilt_weight_sigma))
        helical_tilt_weight_sigma = -1.;
    // New SGD (13Feb2018)
    if (!MD.getValue(EMDL_OPTIMISER_GRAD_REFINE, gradient_refine))
        gradient_refine = false;
    if (!MD.getValue(EMDL_OPTIMISER_DO_GRAD, do_grad))
        do_grad = false;
    grad_pseudo_halfsets = do_grad;
    if (!MD.getValue(EMDL_OPTIMISER_GRAD_EM_ITERS, grad_em_iters))
        grad_em_iters = 1;
    if (!MD.getValue(EMDL_OPTIMISER_GRAD_HAS_CONVERGED, grad_has_converged))
        grad_has_converged = false;
    if (!MD.getValue(EMDL_OPTIMISER_GRAD_CURRENT_STEPSIZE, grad_current_stepsize))
        grad_current_stepsize = 0.9;
    if (!MD.getValue(EMDL_OPTIMISER_AUTO_SUBSET_ORDER, auto_subset_size_order))
        auto_subset_size_order = 0;
    if (!MD.getValue(EMDL_OPTIMISER_GRAD_SUSPEND_FINER_SAMPLING_ITER, grad_suspended_finer_sampling_iter))
        grad_suspended_finer_sampling_iter = 0;
    if (!MD.getValue(EMDL_OPTIMISER_GRAD_SUSPEND_LOCAL_SAMPLING_ITER, grad_suspended_local_searches_iter))
        grad_suspended_local_searches_iter = -1;
    if (!MD.getValue(EMDL_OPTIMISER_SGD_STEPSIZE, grad_stepsize))
        grad_stepsize = -1;
    if (!MD.getValue(EMDL_OPTIMISER_SGD_STEPSIZE_SCHEME, grad_stepsize_scheme))
        grad_stepsize_scheme = "";
    if (!MD.getValue(EMDL_OPTIMISER_TAU2_FUDGE_SCHEME, tau2_fudge_scheme))
        tau2_fudge_scheme = "";
    if (!MD.getValue(EMDL_OPTIMISER_TAU2_FUDGE_ARG, tau2_fudge_arg))
        tau2_fudge_arg = -1.;
    if (!MD.getValue(EMDL_OPTIMISER_SGD_INI_FRAC, grad_ini_frac)) {
        grad_ini_frac = 0.3;
        grad_ini_iter = nr_iter * grad_ini_frac;
    }
    if (!MD.getValue(EMDL_OPTIMISER_SGD_FIN_FRAC, grad_fin_frac)) {
        grad_fin_frac = 0.2;
        grad_ini_iter = nr_iter * grad_fin_frac;
    }
    if (!MD.getValue(EMDL_OPTIMISER_SGD_MIN_RESOL, grad_min_resol))
        grad_min_resol = 20.;
    if (!MD.getValue(EMDL_OPTIMISER_SGD_INI_RESOL, grad_ini_resol))
        grad_ini_resol = 35.;
    if (!MD.getValue(EMDL_OPTIMISER_SGD_FIN_RESOL, grad_fin_resol))
        grad_fin_resol = 15.;
    if (!MD.getValue(EMDL_OPTIMISER_SGD_INI_SUBSET_SIZE, grad_ini_subset_size))
        grad_ini_subset_size = -1;
    if (!MD.getValue(EMDL_OPTIMISER_SGD_FIN_SUBSET_SIZE, grad_fin_subset_size))
        grad_fin_subset_size = -1;
    if (!MD.getValue(EMDL_OPTIMISER_SGD_MU, mu))
        mu = 0.9;
    if (!MD.getValue(EMDL_OPTIMISER_SGD_CLASS_INACTIVITY_THRESHOLD, class_inactivity_threshold))
        class_inactivity_threshold = 0.;
    if (!MD.getValue(EMDL_OPTIMISER_SGD_MU, mu))
        mu = 0.9;
    if (!MD.getValue(EMDL_OPTIMISER_SGD_SUBSET_SIZE, subset_size))
        subset_size = -1;
    if (!MD.getValue(EMDL_OPTIMISER_SGD_WRITE_EVERY_SUBSET, write_every_grad_iter))
        write_every_grad_iter = 1;
    if (!MD.getValue(EMDL_MAX_SIGNIFICANTS, maximum_significants_arg))
        maximum_significants_arg = -1;
    if (!MD.getValue(EMDL_BODY_STAR_FILE, fn_body_masks))
        fn_body_masks = "None";
    if (!MD.getValue(EMDL_OPTIMISER_DO_SOLVENT_FSC, do_phase_random_fsc))
        do_phase_random_fsc = false;
    if (!MD.getValue(EMDL_OPTIMISER_AUTO_MASK, do_auto_mask))
        do_auto_mask = false;
    if (!MD.getValue(EMDL_OPTIMISER_AUTO_MASK_START_RES, auto_mask_start_res))
        auto_mask_start_res = 12.;
    if (!MD.getValue(EMDL_OPTIMISER_AUTO_MASK_SOFT_EDGE, auto_mask_soft_edge))
        auto_mask_soft_edge = -1.;
    if (!MD.getValue(EMDL_OPTIMISER_AUTO_MASK_MASS, auto_mask_mass))
        auto_mask_mass = -1.;
    if (!MD.getValue(EMDL_OPTIMISER_FAST_SUBSETS, do_fast_subsets))
        do_fast_subsets = false;
    if (!MD.getValue(EMDL_OPTIMISER_DO_EXTERNAL_RECONSTRUCT, do_external_reconstruct))
        do_external_reconstruct = false;

    if (!MD.getValue(EMDL_OPTIMISER_DO_BLUSH, do_blush))
        do_blush = false;
    if (!MD.getValue(EMDL_OPTIMISER_DO_BLUSH_NO_SPECTRAL_TRAILING, skip_spectral_trailing))
        skip_spectral_trailing = false;

    // backward compatibility with relion-3.0
    if (!MD.getValue(EMDL_OPTIMISER_ACCURACY_TRANS_ANGSTROM, acc_trans))
    {
        if (!MD.getValue(EMDL_OPTIMISER_ACCURACY_TRANS, acc_trans))
            REPORT_ERROR("MlOptimiser::readStar::ERROR no accuracy of translations defined!");
    }
    if (!MD.getValue(EMDL_OPTIMISER_FOURIER_MASK, fn_fourier_mask))
        fn_fourier_mask = "None";

    if (do_split_random_halves &&
        !MD.getValue(EMDL_OPTIMISER_MODEL_STARFILE2, fn_model2))
            REPORT_ERROR("MlOptimiser::readStar: splitting data into two random halves, but rlnModelStarFile2 not found in optimiser_general table");
    if (do_split_random_halves && fn_model2 == "")
        REPORT_ERROR("MlOptimiser::readStar: splitting data into two random halves, but rlnModelStarFile2 is empty. Probably you specified an optimiser STAR file generated with --force_converge. You cannot perform continuation or subtraction from this file. Please use one from the previous iteration.");
    if (!MD.getValue(EMDL_OPTIMISER_LOWRES_LIMIT_EXP, strict_lowres_exp))
        strict_lowres_exp = -1.;
    if (!MD.getValue(EMDL_OPTIMISER_DO_CENTER_CLASSES, do_center_classes))
        do_center_classes = false;
    if (!MD.getValue(EMDL_OPTIMISER_RECT_MASK_LENGTH, do_rect_mask_length))
        do_rect_mask_length = false;
    if (!MD.getValue(EMDL_OPTIMISER_DO_AUTO_SAMPLING, do_auto_sampling))
        do_auto_sampling = false;
    if (!MD.getValue(EMDL_TOMO_TOMOGRAMS_FILE_NAME, fn_tomo))
        fn_tomo = "";
    if (!MD.getValue(EMDL_TOMO_TRAJECTORIES_FILE_NAME, fn_motion))
        fn_motion = "";
    if (!MD.getValue(EMDL_OPTIMISER_OFFSET_RANGE_X, offset_range_x))
        offset_range_x = -1.;
    if (!MD.getValue(EMDL_OPTIMISER_OFFSET_RANGE_Y, offset_range_y))
        offset_range_y = -1.;
    if (!MD.getValue(EMDL_OPTIMISER_OFFSET_RANGE_Z, offset_range_z))
        offset_range_z = -1.;

    // Initialise some stuff for first-iteration only (not relevant here...)
    do_calculate_initial_sigma_noise = false;
    do_average_unaligned = false;
    do_generate_seeds = false;
    do_firstiter_cc = false;
    ini_high = 0;

    // Initialise some of the other, hidden or debugging stuff
    minres_map = 5;
    do_bfactor = false;
    gridding_nr_iter = 10;
    debug1 = debug2 = debug3 = 0.;

    // Then read in sampling, mydata and mymodel stuff
    // If do_preread_images: when not do_parallel_disc_io: only the leader reads all images into RAM; otherwise: everyone reads in images into RAM
#ifdef DEBUG_READ
    std::cerr<<"MlOptimiser::readStar before data."<<std::endl;
#endif
    bool do_preread = (do_preread_images) ? (do_parallel_disc_io || rank == 0) : false;
    if (do_prevent_preread) do_preread = false;
    bool is_helical_segment = (do_helical_refine) || ((mymodel.ref_dim == 2) && (helical_tube_outer_diameter > 0.));

    remove_offset_priors_again = mydata.read(fn_data, fn_tomo, fn_motion, false, false,
                do_preread, is_helical_segment, offset_range_x > 0.);

#ifdef DEBUG_READ
    std::cerr<<"MlOptimiser::readStar before model."<<std::endl;
#endif
    if (do_split_random_halves)
    {
        if (debug_split_random_half == 1)
        {
            mymodel.read(fn_model, mydata.obsModel.numberOfOpticsGroups());
        }
        else if (debug_split_random_half == 2)
        {
            mymodel.read(fn_model2, mydata.obsModel.numberOfOpticsGroups());
        }
        else if (rank % 2 == 1)
        {
            mymodel.read(fn_model, mydata.obsModel.numberOfOpticsGroups());
        }
        else
        {
            mymodel.read(fn_model2, mydata.obsModel.numberOfOpticsGroups());
        }
    }
    else
    {
        mymodel.read(fn_model, mydata.obsModel.numberOfOpticsGroups(), do_grad, grad_pseudo_halfsets);
    }
    // Set up the bodies in the model, if this is a continuation of a multibody refinement (otherwise this is done in initialiseGeneral)
    if (fn_body_masks != "None")
    {
        mymodel.initialiseBodies(fn_body_masks, fn_out, false, rank); // also_initialise_rest = false

        if (mymodel.nr_bodies != mydata.nr_bodies)
            REPORT_ERROR("ERROR: Unequal number of bodies in model.star and data.star files!");
    }

#ifdef DEBUG_READ
    std::cerr<<"MlOptimiser::readStar before sampling."<<std::endl;
#endif
    sampling.read(fn_sampling);

#ifdef DEBUG_READ
    std::cerr<<"MlOptimiser::readStar done."<<std::endl;
#endif
}


void MlOptimiser::write(bool do_write_sampling, bool do_write_data, bool do_write_optimiser, bool do_write_model, int random_subset)
{
    if (do_grad && subset_size > 0 && (iter % write_every_grad_iter) != 0 && iter != nr_iter)
        return;

    double wt0 = itNow(), wt1 = 0, wt2 = 0, wt3 = 0;
    FileName fn_root, fn_tmp, fn_model, fn_model2, fn_data, fn_sampling, fn_root2;
    std::ofstream  fh;
    if (iter > -1)
        fn_root.compose(fn_out+"_it", iter, "", 3);
    else
        fn_root = fn_out;
    // fn_root2 is used to write out the model and optimiser, and adds a subset number in SGD
    fn_root2 = fn_root;
    bool do_write_bild = !(do_skip_align || do_skip_rotate || do_grad);

    // First write "main" STAR file with all information from this run
    // Do this for random_subset==0 and random_subset==1
    if (do_write_optimiser && random_subset < 2)
    {
        fn_tmp = fn_root2+"_optimiser.star";
        // RELION_ASYNC_STAR_WRITE: the text is formatted here, and the background thread opens and writes the file
        const bool async_star = AsyncFileWriter::enabled() && AsyncFileWriter::starMode() > 0;
        std::ostringstream fstr;
        if (!async_star)
        {
            fh.open((fn_tmp).c_str(), std::ios::out);
            if (!fh)
                REPORT_ERROR( (std::string)"MlOptimiser::write: Cannot write file: " + fn_tmp);
        }
        std::ostream &fo = async_star ? static_cast<std::ostream &>(fstr) : static_cast<std::ostream &>(fh);

        // Write the command line as a comment in the header
        fo << "# RELION optimiser; version " << g_RELION_VERSION <<std::endl;
        fo << "# ";
        parser.writeCommandLine(fo);

        if (do_split_random_halves && !do_join_random_halves)
        {
            fn_model  = fn_root2 + "_half1_model.star";
            fn_model2 = fn_root2 + "_half2_model.star";
        }
        else
        {
            fn_model = fn_root2 + "_model.star";
        }
        fn_data = fn_root + "_data.star";
        fn_sampling = fn_root + "_sampling.star";

        MetaDataTable MD;
        MD.setIsList(true);
        MD.setName("optimiser_general");
        MD.addObject();
        MD.setValue(EMDL_OPTIMISER_OUTPUT_ROOTNAME, fn_out);
        if (do_split_random_halves)
        {
            MD.setValue(EMDL_OPTIMISER_MODEL_STARFILE, fn_model);
            MD.setValue(EMDL_OPTIMISER_MODEL_STARFILE2, fn_model2);
        }
        else
        {
            MD.setValue(EMDL_OPTIMISER_MODEL_STARFILE, fn_model);
        }
        MD.setValue(EMDL_OPTIMISER_DATA_STARFILE, fn_data);
        MD.setValue(EMDL_TOMO_TOMOGRAMS_FILE_NAME, fn_tomo);
        MD.setValue(EMDL_TOMO_TRAJECTORIES_FILE_NAME, fn_motion);
        MD.setValue(EMDL_OPTIMISER_SAMPLING_STARFILE, fn_sampling);
        MD.setValue(EMDL_OPTIMISER_ITERATION_NO, iter);
        MD.setValue(EMDL_OPTIMISER_NR_ITERATIONS, nr_iter);
        MD.setValue(EMDL_OPTIMISER_DO_SPLIT_RANDOM_HALVES, do_split_random_halves);
        MD.setValue(EMDL_OPTIMISER_LOWRES_JOIN_RANDOM_HALVES, low_resol_join_halves);
        MD.setValue(EMDL_OPTIMISER_ADAPTIVE_OVERSAMPLING, adaptive_oversampling);
        MD.setValue(EMDL_OPTIMISER_ADAPTIVE_FRACTION, adaptive_fraction);
        MD.setValue(EMDL_OPTIMISER_RANDOM_SEED, random_seed);
        MD.setValue(EMDL_OPTIMISER_PARTICLE_DIAMETER, particle_diameter);
        MD.setValue(EMDL_OPTIMISER_WIDTH_MASK_EDGE, width_mask_edge);
        MD.setValue(EMDL_OPTIMISER_DO_ZERO_MASK, do_zero_mask);
        MD.setValue(EMDL_OPTIMISER_DO_SOLVENT_FLATTEN, do_solvent);
        MD.setValue(EMDL_OPTIMISER_DO_SOLVENT_FSC, do_phase_random_fsc);
        MD.setValue(EMDL_OPTIMISER_AUTO_MASK, do_auto_mask);
        MD.setValue(EMDL_OPTIMISER_AUTO_MASK_START_RES, auto_mask_start_res);
        MD.setValue(EMDL_OPTIMISER_AUTO_MASK_SOFT_EDGE, auto_mask_soft_edge);
        MD.setValue(EMDL_OPTIMISER_AUTO_MASK_MASS, auto_mask_mass);
        MD.setValue(EMDL_OPTIMISER_SOLVENT_MASK_NAME, fn_mask);
        MD.setValue(EMDL_OPTIMISER_SOLVENT_MASK2_NAME, fn_mask2);
        MD.setValue(EMDL_BODY_STAR_FILE, fn_body_masks);
        MD.setValue(EMDL_OPTIMISER_TAU_SPECTRUM_NAME, fn_tau);
        MD.setValue(EMDL_OPTIMISER_MAX_COARSE_SIZE, max_coarse_size);
        MD.setValue(EMDL_OPTIMISER_HIGHRES_LIMIT_EXP, strict_highres_exp);
        MD.setValue(EMDL_OPTIMISER_LOWRES_LIMIT_EXP, strict_lowres_exp);
        MD.setValue(EMDL_OPTIMISER_INCR_SIZE, incr_size);
        MD.setValue(EMDL_OPTIMISER_DO_MAP, do_map);
        MD.setValue(EMDL_OPTIMISER_FAST_SUBSETS, do_fast_subsets);
        MD.setValue(EMDL_OPTIMISER_DO_EXTERNAL_RECONSTRUCT, do_external_reconstruct);
        MD.setValue(EMDL_OPTIMISER_DO_BLUSH, do_blush);
        MD.setValue(EMDL_OPTIMISER_DO_BLUSH_NO_SPECTRAL_TRAILING, skip_spectral_trailing);
        MD.setValue(EMDL_OPTIMISER_GRAD_REFINE, gradient_refine);
        MD.setValue(EMDL_OPTIMISER_DO_GRAD, do_grad);
        MD.setValue(EMDL_OPTIMISER_GRAD_EM_ITERS, grad_em_iters);

        MD.setValue(EMDL_OPTIMISER_GRAD_HAS_CONVERGED, grad_has_converged);
        MD.setValue(EMDL_OPTIMISER_GRAD_CURRENT_STEPSIZE, grad_current_stepsize);
        MD.setValue(EMDL_OPTIMISER_AUTO_SUBSET_ORDER, auto_subset_size_order);
        MD.setValue(EMDL_OPTIMISER_GRAD_SUSPEND_FINER_SAMPLING_ITER, grad_suspended_finer_sampling_iter);
        MD.setValue(EMDL_OPTIMISER_GRAD_SUSPEND_LOCAL_SAMPLING_ITER, grad_suspended_local_searches_iter);

        MD.setValue(EMDL_OPTIMISER_SGD_INI_FRAC, grad_ini_frac);
        MD.setValue(EMDL_OPTIMISER_SGD_FIN_FRAC, grad_fin_frac);
        MD.setValue(EMDL_OPTIMISER_SGD_MIN_RESOL, grad_min_resol);
        MD.setValue(EMDL_OPTIMISER_SGD_INI_RESOL, grad_ini_resol);
        MD.setValue(EMDL_OPTIMISER_SGD_FIN_RESOL, grad_fin_resol);
        MD.setValue(EMDL_OPTIMISER_SGD_INI_SUBSET_SIZE, grad_ini_subset_size);
        MD.setValue(EMDL_OPTIMISER_SGD_FIN_SUBSET_SIZE, grad_fin_subset_size);
        MD.setValue(EMDL_OPTIMISER_SGD_MU, mu);
        MD.setValue(EMDL_OPTIMISER_SGD_SKIP_ANNNEAL, do_grad_skip_anneal);
        MD.setValue(EMDL_OPTIMISER_SGD_CLASS_INACTIVITY_THRESHOLD, class_inactivity_threshold);
        MD.setValue(EMDL_OPTIMISER_SGD_SUBSET_SIZE, subset_size);
        MD.setValue(EMDL_OPTIMISER_SGD_WRITE_EVERY_SUBSET, write_every_grad_iter);
        MD.setValue(EMDL_OPTIMISER_SGD_STEPSIZE, grad_stepsize);
        MD.setValue(EMDL_OPTIMISER_SGD_STEPSIZE_SCHEME, grad_stepsize_scheme);
        MD.setValue(EMDL_OPTIMISER_TAU2_FUDGE_SCHEME, tau2_fudge_scheme);
        MD.setValue(EMDL_OPTIMISER_TAU2_FUDGE_ARG, tau2_fudge_arg);
        MD.setValue(EMDL_MAX_SIGNIFICANTS, maximum_significants_arg);
        MD.setValue(EMDL_OPTIMISER_DO_AUTO_REFINE, do_auto_refine);
        MD.setValue(EMDL_OPTIMISER_DO_AUTO_SAMPLING, do_auto_sampling);
        MD.setValue(EMDL_OPTIMISER_AUTO_LOCAL_HP_ORDER, autosampling_hporder_local_searches);
        MD.setValue(EMDL_OPTIMISER_NR_ITER_WO_RESOL_GAIN, nr_iter_wo_resol_gain);
        MD.setValue(EMDL_OPTIMISER_BEST_RESOL_THUS_FAR,best_resol_thus_far);
        MD.setValue(EMDL_OPTIMISER_NR_ITER_WO_HIDDEN_VAR_CHANGES, nr_iter_wo_large_hidden_variable_changes);
        MD.setValue(EMDL_OPTIMISER_DO_SKIP_ALIGN, do_skip_align);
        MD.setValue(EMDL_OPTIMISER_DO_FIX_CLASSES, do_fix_classes);
        MD.setValue(EMDL_OPTIMISER_DO_SKIP_ROTATE, do_skip_rotate);
        MD.setValue(EMDL_OPTIMISER_ACCURACY_ROT, acc_rot);
        MD.setValue(EMDL_OPTIMISER_ACCURACY_TRANS_ANGSTROM, acc_trans);
        MD.setValue(EMDL_OPTIMISER_CHANGES_OPTIMAL_ORIENTS, current_changes_optimal_orientations);
        MD.setValue(EMDL_OPTIMISER_CHANGES_OPTIMAL_OFFSETS, current_changes_optimal_offsets);
        MD.setValue(EMDL_OPTIMISER_CHANGES_OPTIMAL_CLASSES, current_changes_optimal_classes);
        MD.setValue(EMDL_OPTIMISER_SMALLEST_CHANGES_OPT_ORIENTS, smallest_changes_optimal_orientations);
        MD.setValue(EMDL_OPTIMISER_SMALLEST_CHANGES_OPT_OFFSETS, smallest_changes_optimal_offsets);
        MD.setValue(EMDL_OPTIMISER_SMALLEST_CHANGES_OPT_CLASSES, smallest_changes_optimal_classes);
        MD.setValue(EMDL_OPTIMISER_LOCAL_SYMMETRY_FILENAME, fn_local_symmetry);
        MD.setValue(EMDL_OPTIMISER_DO_HELICAL_REFINE, do_helical_refine);
        MD.setValue(EMDL_OPTIMISER_IGNORE_HELICAL_SYMMETRY, ignore_helical_symmetry);
        MD.setValue(EMDL_OPTIMISER_FOURIER_MASK, fn_fourier_mask);
        MD.setValue(EMDL_OPTIMISER_HELICAL_TWIST_INITIAL, helical_twist_initial);
        MD.setValue(EMDL_OPTIMISER_HELICAL_RISE_INITIAL, helical_rise_initial);
        MD.setValue(EMDL_OPTIMISER_HELICAL_Z_PERCENTAGE, helical_z_percentage);
        MD.setValue(EMDL_OPTIMISER_HELICAL_NSTART, helical_nstart);
        MD.setValue(EMDL_OPTIMISER_HELICAL_TUBE_INNER_DIAMETER, helical_tube_inner_diameter);
        MD.setValue(EMDL_OPTIMISER_HELICAL_TUBE_OUTER_DIAMETER, helical_tube_outer_diameter);
        MD.setValue(EMDL_OPTIMISER_HELICAL_CYLINDRICAL_MASK, helical_cylindrical_mask);
        MD.setValue(EMDL_OPTIMISER_HELICAL_AUTO_TUBE_DIAMETER, helical_auto_diameter);
        MD.setValue(EMDL_OPTIMISER_HELICAL_SYMMETRY_LOCAL_REFINEMENT, do_helical_symmetry_local_refinement);
        if (helical_sigma_distance_A < 0. && helical_sigma_distance >= 0.)
            MD.setValue(EMDL_OPTIMISER_HELICAL_SIGMA_DISTANCE, helical_sigma_distance);   // older run, still a fraction of the box
        else
            MD.setValue(EMDL_OPTIMISER_HELICAL_SIGMA_DISTANCE_ANGSTROM, helical_sigma_distance_A);
        MD.setValue(EMDL_OPTIMISER_HELICAL_KEEP_TILT_PRIOR_FIXED, helical_keep_tilt_prior_fixed);
        MD.setValue(EMDL_OPTIMISER_HELICAL_KEEP_FULL_FILAMENTS, do_keep_full_filaments);
        MD.setValue(EMDL_OPTIMISER_DO_BIMODAL_PSI, do_bimodal_psi);
        MD.setValue(EMDL_OPTIMISER_DO_SORT_CLASSES, do_sort_classes);
        MD.setValue(EMDL_OPTIMISER_SORT_CLASSES_JUNK, sort_classes_junk);
        MD.setValue(EMDL_OPTIMISER_DO_HELICAL_CONTEXT, do_helical_context);
        MD.setValue(EMDL_OPTIMISER_HELICAL_CONTEXT_START, helical_context_start_iter);
        MD.setValue(EMDL_OPTIMISER_HELICAL_CONTEXT_TYPES, helical_context.nr_types);
        MD.setValue(EMDL_OPTIMISER_HELICAL_CONTEXT_TYPES_MIN, helical_context_types_min);
        MD.setValue(EMDL_OPTIMISER_HELICAL_CONTEXT_TYPES_MAX, helical_context_types_max);
        MD.setValue(EMDL_OPTIMISER_HELICAL_CONTEXT_TYPES_SELECTED, helical_context_types_selected);
        MD.setValue(EMDL_OPTIMISER_HELICAL_CONTEXT_TYPES_LAST_ITER, helical_context_types_last_iter);
        MD.setValue(EMDL_OPTIMISER_HELICAL_CONTEXT_TEMPER, helical_context.temper);
        MD.setValue(EMDL_OPTIMISER_HELICAL_CONTEXT_EXCLUDE, helical_context.exclude_angst);
        MD.setValue(EMDL_OPTIMISER_DO_FIX_GPU_BIMODAL_PSI, do_fix_gpu_bimodal_psi);
        MD.setValue(EMDL_OPTIMISER_HELICAL_CONTEXT_TYPES_TOL, helical_context_types_tol);
        MD.setValue(EMDL_OPTIMISER_HELICAL_CONTEXT_TYPES_AGREE, helical_context_types_agree);
        MD.setValue(EMDL_OPTIMISER_HELICAL_CONTEXT_TYPES_EVERY, helical_context_types_every);
        MD.setValue(EMDL_OPTIMISER_HELICAL_CONTEXT_WARM, helical_context_warm);
        MD.setValue(EMDL_OPTIMISER_HELICAL_TRACK_SIGMA_ANGSTROM, helical_track_sigma_A);
        MD.setValue(EMDL_OPTIMISER_DO_HELICAL_POLARITY, do_helical_polarity);
        MD.setValue(EMDL_OPTIMISER_HELICAL_POLARITY_START, helical_polarity_start_iter);
        MD.setValue(EMDL_OPTIMISER_DO_HELICAL_TRACK_SMOOTH, do_helical_track_smooth);
        MD.setValue(EMDL_OPTIMISER_HELICAL_TILT_WEIGHT_SIGMA, helical_tilt_weight_sigma);
        MD.setValue(EMDL_OPTIMISER_HAS_CONVERGED, has_converged);
        MD.setValue(EMDL_OPTIMISER_HAS_HIGH_FSC_AT_LIMIT, has_high_fsc_at_limit);
        MD.setValue(EMDL_OPTIMISER_HAS_LARGE_INCR_SIZE_ITER_AGO, has_large_incr_size_iter_ago);
        MD.setValue(EMDL_OPTIMISER_DO_CORRECT_NORM, do_norm_correction);
        MD.setValue(EMDL_OPTIMISER_DO_CORRECT_SCALE, do_scale_correction);
        MD.setValue(EMDL_OPTIMISER_DO_CORRECT_CTF, do_ctf_correction);
        MD.setValue(EMDL_OPTIMISER_DO_CENTER_CLASSES, do_center_classes);
        MD.setValue(EMDL_OPTIMISER_RECT_MASK_LENGTH, do_rect_mask_length);
        MD.setValue(EMDL_OPTIMISER_IGNORE_CTF_UNTIL_FIRST_PEAK, intact_ctf_first_peak);
        MD.setValue(EMDL_OPTIMISER_DATA_ARE_CTF_PHASE_FLIPPED, ctf_phase_flipped);
        MD.setValue(EMDL_OPTIMISER_DO_ONLY_FLIP_CTF_PHASES, only_flip_phases);
        MD.setValue(EMDL_OPTIMISER_REFS_ARE_CTF_CORRECTED, refs_are_ctf_corrected);
        MD.setValue(EMDL_OPTIMISER_FIX_SIGMA_NOISE, fix_sigma_noise);
        MD.setValue(EMDL_OPTIMISER_FIX_SIGMA_OFFSET, fix_sigma_offset);
        MD.setValue(EMDL_OPTIMISER_MAX_NR_POOL, nr_pool);
        MD.setValue(EMDL_OPTIMISER_OFFSET_RANGE_X, offset_range_x);
        MD.setValue(EMDL_OPTIMISER_OFFSET_RANGE_Y, offset_range_y);
        MD.setValue(EMDL_OPTIMISER_OFFSET_RANGE_Z, offset_range_z);


        MD.write(fo);
        if (async_star)
        {
            std::shared_ptr<std::string> text = std::make_shared<std::string>(fstr.str());
            AsyncFileWriter::putText(fn_tmp, [text] { return text; }, true);
        }
        else
            fh.close();
    }

    // Then write the mymodel to file
    if (itTimingOn()) wt1 = itNow();
    if (do_write_model)
    {
        if (do_split_random_halves && !do_join_random_halves)
            mymodel.write(fn_root2 + "_half" + integerToString(random_subset), sampling, do_write_bild, false, true);
        else
            mymodel.write(fn_root2, sampling, do_write_bild, false, true);
    }
    if (itTimingOn()) wt2 = itNow();

    // And write the mydata to file
    if (do_write_data)
    {
        // Keep the class under a name of its own, so that later jobs (which overwrite rlnClassNumber) do not lose it
        const EMDLabel kind = (mymodel.ref_dim == 2) ? EMDL_PARTICLE_CLASS_2D :
                (mymodel.ref_dim == 3 && !do_auto_refine && mymodel.nr_classes > 1 && mymodel.nr_bodies == 1) ? EMDL_PARTICLE_CLASS_3D : EMDL_UNDEFINED;
        if (kind != EMDL_UNDEFINED && mydata.MDimg.containsLabel(EMDL_PARTICLE_CLASS))
        {
            int iclass;
            FOR_ALL_OBJECTS_IN_METADATA_TABLE(mydata.MDimg)
            {
                mydata.MDimg.getValue(EMDL_PARTICLE_CLASS, iclass);
                mydata.MDimg.setValue(kind, iclass);
            }
        }
        mydata.write(fn_root + "_data.star", remove_offset_priors_again, true);
    }
    if (itTimingOn()) { wt3 = itNow(); fprintf(stderr, "ITER_TIMING write it%d ms: optimiser %.0f model %.0f data %.0f\n", iter, 1e3*(wt1-wt0), 1e3*(wt2-wt1), 1e3*(wt3-wt2)); }

    // And write the sampling object
    if (do_write_sampling)
        sampling.write(fn_root);

    if (do_som) {
        FileName som_fn = fn_root + "_som.txt";
        mymodel.som.print_to_file(som_fn);
    }

    // Creating output tomo optimiser set, if required
    if (do_write_data && (mymodel.data_dim == 3 || mydata.is_tomo) )
    {
        if (optimisationSet.numberOfObjects() == 0)
        {
            optimisationSet.addObject();
            optimisationSet.setIsList(true);
        }
        optimisationSet.setValue(EMDL_TOMO_PARTICLES_FILE_NAME, fn_root + "_data.star");
        optimisationSet.setValue(EMDL_TOMO_TOMOGRAMS_FILE_NAME, fn_tomo);
        optimisationSet.setValue(EMDL_TOMO_TRAJECTORIES_FILE_NAME, fn_motion);

        optimisationSet.write(fn_root + "_optimisation_set.star");
    }
}

/** ========================== Initialisation  =========================== */

void MlOptimiser::initialise()
{
#ifdef DEBUG
    std::cerr<<"MlOptimiser::initialise Entering"<<std::endl;
#endif

    if (nr_threads < 1)
    {
        const int cores = std::max<int>(1, resrep::allowedCores().size());
        int gpus = 0;
        double free_gpu_bytes = 0;
#if defined _CUDA_ENABLED || defined _HIP_ENABLED
        if (do_gpu && accGPUGetDeviceCount(&gpus) == 0 && gpus > 0)
        {
            for (int d = 0; d < gpus; d++)
            {
                size_t f = 0, t = 0;
                if (accGPUSetDevice(d) == 0 && accGPUMemGetInfo(&f, &t) == 0)
                    free_gpu_bytes += (double)f;
            }
            accGPUSetDevice(0);
        }
        else
            gpus = 0;
#endif
        const long nr_particles = (fn_data != "") ? parhint::countParticlesInStar(fn_data) : 0;
        const int cap = parhint::autoThreadsCapFromEnv();
        nr_threads = (cap > 0) ? parhint::autoThreads(cores, 1, gpus, cap, free_gpu_bytes, nr_particles) : cores;
        auto_threads_note = " Using " + integerToString(nr_threads) + " threads: --j was not given, and this process may use "
                          + integerToString(cores) + " CPU cores.";
        if (nr_threads < cores)
            auto_threads_note += " Limited by the GPUs (" + integerToString(cap) + " threads per GPU, and their free memory) or the number of particles ("
                                 + integerToString((int)nr_particles) + "); RELION_AUTO_THREADS_CAP=off removes the limits.";
    }

    if (do_gpu)
    {
#if defined _CUDA_ENABLED || defined _HIP_ENABLED
        int devCount;
        HANDLE_ERROR(accGPUGetDeviceCount(&devCount));
        
        accGPUDeviceProp deviceProp;
        int compatibleDevices(0);
        // Send device count seen by this follower
        HANDLE_ERROR(accGPUGetDeviceCount(&devCount));
        for(int i=0; i<devCount; i++ )
        {
            HANDLE_ERROR(accGPUGetDeviceProperties(&deviceProp, i));
#ifdef _CUDA_ENABLED
            if(deviceProp.major>CUDA_CC_MAJOR)
                compatibleDevices+=1;
            else if(deviceProp.major==CUDA_CC_MAJOR && deviceProp.minor>=CUDA_CC_MINOR)
                compatibleDevices+=1;
#elif _HIP_ENABLED
            compatibleDevices+=1;
#endif
            //else
            //std::cout << "Found a " << deviceProp.name << " GPU with compute-capability " << deviceProp.major << "." << deviceProp.minor << std::endl;
        }
        if(compatibleDevices==0)
            REPORT_ERROR("You have no GPUs compatible with RELION (CUDA/HIP-capable for supported GPU targets");
        else if(compatibleDevices!=devCount)
            std::cerr << "WARNING : at least one of your GPUs is not compatible with RELION (CUDA/HIP-capable for supported GPU targets)" << std::endl;

        std::vector < std::vector < std::string > > allThreadIDs;
        untangleDeviceIDs(gpu_ids, allThreadIDs);

        // Sequential initialisation of GPUs on all ranks
        bool fullAutomaticMapping(true);
        bool semiAutomaticMapping(true);
        if (allThreadIDs[0].size()==0 || (!std::isdigit(*gpu_ids.begin())) )
            std::cout << "gpu-ids not specified, threads will automatically be mapped to devices (incrementally)."<< std::endl;
        else
        {
            fullAutomaticMapping=false;
            if(allThreadIDs[0].size()!=nr_threads)
            {
                std::cout << " Will distribute threads over devices ";
                for (int j = 0; j < allThreadIDs[0].size(); j++)
                    std::cout << " "  << allThreadIDs[0][j];
                std::cout  << std::endl;
            }
            else
            {
                semiAutomaticMapping = false;
                std::cout << " Using explicit indexing to assign devices ";
                for (int j = 0; j < allThreadIDs[0].size(); j++)
                    std::cout << " "  << allThreadIDs[0][j];
                std::cout  << std::endl;
            }
        }

        for (int i = 0; i < nr_threads; i ++)
        {
            int dev_id;
            if (semiAutomaticMapping)
            {
                // Sjors: hack to make use of several cards; will only work if all MPI followers are on the same node!
                // Bjorn: Better hack
                if (fullAutomaticMapping)
                    dev_id = devCount*i / nr_threads;
                else
                    dev_id = textToInteger(allThreadIDs[0][i % (allThreadIDs[0]).size()].c_str());
                    //dev_id = textToInteger(allThreadIDs[0][(allThreadIDs[0].size()*i)/nr_threads].c_str());
            }
            else // not semiAutomatic => explicit
            {
                    dev_id = textToInteger(allThreadIDs[0][i].c_str());
            }


            std::cout << " Thread " << i << " mapped to device " << dev_id << std::endl;

            //Only make a new bundle of not existing on device
            int bundleId(-1);

            for (int j = 0; j < gpuDevices.size(); j++)
                if (gpuDevices[j] == dev_id)
                    bundleId = j;

            if (bundleId == -1)
            {
                bundleId = gpuDevices.size();
                gpuDevices.push_back(dev_id);
            }

            gpuOptimiserDeviceMap.push_back(bundleId);
        }
        mymodel.do_gpu = do_gpu;
#else
        REPORT_ERROR("GPU usage requested, but RELION was compiled without CUDA or HIP support");
#endif
    }

	if (do_sycl)
	{
#ifdef _SYCL_ENABLED
		char* pEnvSubSub = std::getenv("relionSyclUseSubSubDevice");
		char* pEnvInOrderQueue = std::getenv("relionSyclUseInOrderQueue");
		char* pEnvAsyncSubmission = std::getenv("relionSyclUseAsyncSubmission");

		std::string strSubSub = (pEnvSubSub == nullptr) ? "0" : pEnvSubSub;
		std::string strInOrderQueue = (pEnvInOrderQueue == nullptr) ? "0" : pEnvInOrderQueue;
		std::string strAsyncSubmission = (pEnvAsyncSubmission == nullptr) ? "0" : pEnvAsyncSubmission;

		std::transform(strSubSub.begin(), strSubSub.end(), strSubSub.begin(), [](unsigned char c){return static_cast<char>(std::tolower(c));});
		std::transform(strInOrderQueue.begin(), strInOrderQueue.end(), strInOrderQueue.begin(), [](unsigned char c){return static_cast<char>(std::tolower(c));});
		std::transform(strAsyncSubmission.begin(), strAsyncSubmission.end(), strAsyncSubmission.begin(), [](unsigned char c){return static_cast<char>(std::tolower(c));});

		const bool isSubSub = (strSubSub == "1" || strSubSub == "on") ? true : false;
		const bool isInOrderQueue = (strInOrderQueue == "1" || strInOrderQueue == "on") ? true : false;
		const bool isAsyncSubmission = (strAsyncSubmission == "1" || strAsyncSubmission == "on") ? true : false;
		const auto syclOpt = std::make_tuple(isSubSub, isInOrderQueue, isAsyncSubmission);

		if (do_sycl_levelzero)
			syclDeviceList = MlOptimiserSYCL::getDevices(syclDeviceType::gpu, syclOpt, syclBackendType::levelZero);
		else if (do_sycl_cuda)
			syclDeviceList = MlOptimiserSYCL::getDevices(syclDeviceType::gpu, syclOpt, syclBackendType::CUDA);
		else if (do_sycl_hip)
			syclDeviceList = MlOptimiserSYCL::getDevices(syclDeviceType::gpu, syclOpt, syclBackendType::HIP);
		else if (do_sycl_opencl)
			syclDeviceList = MlOptimiserSYCL::getDevices(syclDeviceType::gpu, syclOpt, syclBackendType::openCL);
		else
			syclDeviceList = MlOptimiserSYCL::getDevices(syclDeviceType::cpu, syclOpt, syclBackendType::openCL);

		auto devCount = syclDeviceList.size();
		if (devCount == 0)
			REPORT_ERROR("You have no SYCL device available");

		std::cout << std::string(80, '*') << std::endl;

		std::vector <std::vector<std::string>> allThreadIDs;
		untangleDeviceIDs(gpu_ids, allThreadIDs);

		bool fullAutomaticMapping;
		bool semiAutomaticMapping;
		if (allThreadIDs[0].size()==0 || ! std::isdigit(*gpu_ids.begin()) )
		{
			fullAutomaticMapping = true;
			semiAutomaticMapping = true;
			std::cout << "GPU-ids not specified, threads will automatically be mapped to devices (incrementally)."<< std::endl;
		}
		else
		{
			fullAutomaticMapping = false;
			if(allThreadIDs[0].size() != nr_threads)
			{
				semiAutomaticMapping = true;
				std::cout << " Will distribute threads over devices: ";
				for (int j = 0; j < allThreadIDs[0].size(); j++)
					std::cout << " "  << allThreadIDs[0][j];
				std::cout  << std::endl;
			}
			else
			{
				semiAutomaticMapping = false;
				std::cout << " Using explicit indexing to assign devices: ";
				for (int j = 0; j < allThreadIDs[0].size(); j++)
					std::cout << " "  << allThreadIDs[0][j];
				std::cout  << std::endl;
			}
		}

		for (int i = 0; i < nr_threads; i++)
		{
			int dev_id;
			if (semiAutomaticMapping)
			{
				if (fullAutomaticMapping)
#if 1
					dev_id = 0;	// Do not span multiple devices between threads for automatic mapping
#else
					dev_id = devCount*i / nr_threads;
#endif
				else
					dev_id = textToInteger(allThreadIDs[0][i % (allThreadIDs[0]).size()].c_str());
			}
			else // not semiAutomatic => explicit
				dev_id = textToInteger(allThreadIDs[0][i].c_str());

			if (dev_id < 0 || dev_id > devCount-1)
				REPORT_ERROR("You have specified SYCL device which is not available");

			std::cout << " Thread " << i << " mapped to device " << syclDeviceList[dev_id]->getName() << std::endl;

			int bundleId(-1);

			for (int j = 0; j < gpuDevices.size(); j++)
				if (gpuDevices[j] == dev_id)
					bundleId = j;

			if (bundleId == -1)
			{
				bundleId = gpuDevices.size();
				gpuDevices.push_back(dev_id);
			}
			gpuOptimiserDeviceMap.push_back(bundleId);
		}

		std::cout << std::string(80, '*') << std::endl;
#else
		REPORT_ERROR("SYCL usage requested, but RELION was compiled without SYCL support");
#endif
	}

    grad_pseudo_halfsets = gradient_refine && !do_split_random_halves;

    // Enable multi-threaded FFTW, and let plans before the expectation use the threads
    relionFftwInitThreads();
    relionFftwPlanThreads(nr_threads);

    initialiseGeneral();

    initialiseWorkLoad();

    initialiseSigma2Noise();

    initialiseReferences();

        // Initialise the data_versus_prior ratio to get the initial current_size right
        if (iter == 0 && !do_initialise_bodies)
            mymodel.initialiseDataVersusPrior(fix_tau); // fix_tau was set in initialiseGeneral

    // Write out initial mymodel
    write(DONT_WRITE_SAMPLING, DO_WRITE_DATA, DO_WRITE_OPTIMISER, DO_WRITE_MODEL, 0);

#ifdef DEBUG
    std::cerr<<"MlOptimiser::initialise Done"<<std::endl;
#endif
}

void MlOptimiser::checkMask(FileName &_fn_mask, int solvent_nr, int rank)
{
    int ref_box_size = XSIZE(mymodel.Iref[0]);

    Image<RFLOAT> Isolvent;
    RFLOAT mask_pixel_size;
    Isolvent.read(_fn_mask);
    Isolvent().setXmippOrigin();
    Isolvent.MDMainHeader.getValue(EMDL_IMAGE_SAMPLINGRATE_X, mask_pixel_size);

    bool need_new_mask = false;
    if (fabs(mask_pixel_size-mymodel.pixel_size) > 0.001)
    {
        need_new_mask = true;

        if (verb > 0)
        {
            std::cerr << " + WARNING: solvent mask pixel size: " << mask_pixel_size
                    << " is not the same as the reference pixel size: " << mymodel.pixel_size << std::endl;
            std::cerr << " + WARNING: re-scaling the mask... " << std::endl;
        }

        if (rank == 0) // only leader writes out the new mask
        {
            int rescale_size = ROUND(XSIZE(Isolvent()) * mask_pixel_size / mymodel.pixel_size);
            rescale_size += rescale_size % 2; //make even in case it is not already
            resizeMap(Isolvent(), rescale_size);
            Isolvent.setSamplingRateInHeader(mymodel.pixel_size);
        }
    }

    if (XSIZE(Isolvent()) != ref_box_size)
    {
        need_new_mask = true;

        if (verb > 0)
        {
            std::cerr << " + WARNING: solvent mask box size: " << XSIZE(Isolvent())
                    << " is not the same as the reference box size: " << ref_box_size << std::endl;
            std::cerr << " + WARNING: re-windowing the mask... " << std::endl;
        }

        if (rank == 0) // only leader writes out the new mask
        {
            Isolvent().setXmippOrigin();
            Isolvent().window(FIRST_XMIPP_INDEX(ref_box_size), FIRST_XMIPP_INDEX(ref_box_size), FIRST_XMIPP_INDEX(ref_box_size),
                              LAST_XMIPP_INDEX(ref_box_size), LAST_XMIPP_INDEX(ref_box_size),  LAST_XMIPP_INDEX(ref_box_size));
            Isolvent().setXmippOrigin();
        }
    }

    RFLOAT solv_min = Isolvent().computeMin();
    RFLOAT solv_max = Isolvent().computeMax();
    if (solv_min < 0. || solv_max > 1.)
    {
        need_new_mask = true;

        if (verb > 0)
        {
            std::cerr << " + WARNING: solvent mask minimum: " << solv_min
                    << " or maximum: " << solv_max << " are outside the [0,1] range."<< std::endl;
            std::cerr << " + WARNING: thresholding the mask value to [0,1] range ... " << std::endl;
        }

        FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Isolvent())
        {
            if (DIRECT_MULTIDIM_ELEM(Isolvent(),n) < 0.) DIRECT_MULTIDIM_ELEM(Isolvent(), n) = 0.;
            else if (DIRECT_MULTIDIM_ELEM(Isolvent(),n) > 1.) DIRECT_MULTIDIM_ELEM(Isolvent(), n) = 1.;
        }
    }

    if (need_new_mask)
    {
        // everyone should know about the new mask
        if (solvent_nr == 1)
        {
            _fn_mask = fn_out + "_solvent_mask.mrc";
        }
        else
        {
            _fn_mask = fn_out + "_solvent" + integerToString(solvent_nr) + ".mrc";
        }
        if (rank == 0) Isolvent.write(_fn_mask);
    }

    return;
}

void MlOptimiser::initialiseGeneral(int rank)
{

#ifdef DEBUG
    std::cerr << "Entering initialiseGeneral" << std::endl;
#endif

#ifdef TIMING
    //DIFFF = timer.setNew("difff");
    TIMING_EXP =           timer.setNew("expectation");
    TIMING_EXP_1 =           timer.setNew("expectation_1");
    TIMING_EXP_1a =           timer.setNew("expectation_1a");
    TIMING_EXP_2 =           timer.setNew("expectation_2");
    TIMING_EXP_3 =           timer.setNew("expectation_3");
    TIMING_EXP_4 =           timer.setNew("expectation_4");
    TIMING_EXP_4a =           timer.setNew("expectation_4a");
    TIMING_EXP_4b =           timer.setNew("expectation_4b");
    TIMING_EXP_4c =           timer.setNew("expectation_4c");
    TIMING_EXP_4d =           timer.setNew("expectation_4d");
    TIMING_EXP_5 =           timer.setNew("expectation_5");
    TIMING_EXP_6 =           timer.setNew("expectation_6");
    TIMING_EXP_7 =           timer.setNew("expectation_7");
    TIMING_EXP_8 =           timer.setNew("expectation_8");
    TIMING_EXP_9 =           timer.setNew("expectation_9");

    TIMING_EXP_METADATA =  timer.setNew(" - EXP: metadata shuffling");
    TIMING_EXP_CHANGES =   timer.setNew(" - EXP: monitor changes hidden variables");
    TIMING_MAX =           timer.setNew("maximization");
    TIMING_SOLVFLAT =      timer.setNew("flatten solvent");
    TIMING_UPDATERES =     timer.setNew("update resolution");
    TIMING_RECONS =        timer.setNew("reconstruction");
    TIMING_ESP =           timer.setNew("expectationSomeParticles");
    TIMING_ESP_THR =       timer.setNew("doThreadExpectationSomeParticles");
    TIMING_ESP_ONEPART =   timer.setNew("expectationOneParticle (thr0)");
    TIMING_ESP_ONEPARTN =  timer.setNew("expectationOneParticle (thrN)");
    TIMING_ESP_INI=        timer.setNew(" - EOP: initialise memory");
    TIMING_ESP_FT =        timer.setNew(" - EOP: getFourierTransforms");
    TIMING_ESP_READ_ORIGINAL = timer.setNew(" - ESP: read original");
    TIMING_ESP_READ_SCRATCH  = timer.setNew(" - ESP: read scratch");
    TIMING_ESP_READ_CACHE    = timer.setNew(" - ESP: read cache");
    TIMING_ESP_READ_PREREAD  = timer.setNew(" - ESP: read preread");
    TIMING_ESP_PREFETCH_WAIT = timer.setNew(" - ESP: wait for prefetch");
    TIMING_PREFETCH_ORIGINAL = timer.setNew(" - PREFETCH: read original");
    TIMING_PREFETCH_SCRATCH  = timer.setNew(" - PREFETCH: read scratch");
    TIMING_PREFETCH_CACHE    = timer.setNew(" - PREFETCH: read cache");
    TIMING_ESP_PREC1 =     timer.setNew(" - EOP: precalcShifts1");
    TIMING_ESP_PREC2 =     timer.setNew(" - EOP: precalcShifts2");
    TIMING_ESP_DIFF1 =     timer.setNew(" - EOP: getAllSquaredDifferences1");
    TIMING_ESP_DIFF2 =     timer.setNew(" - EOP: getAllSquaredDifferences2");
    TIMING_ESP_DIFF2_A =   timer.setNew(" - EOP: getD2: A");
    TIMING_ESP_DIFF2_B =   timer.setNew(" - EOP: getD2: B");
    TIMING_ESP_DIFF2_C =   timer.setNew(" - EOP: getD2: C");
    TIMING_ESP_DIFF2_D =   timer.setNew(" - EOP: getD2: D");
    TIMING_ESP_DIFF2_E =   timer.setNew(" - EOP: getD2: E");
    TIMING_DIFF_PROJ =     timer.setNew(" -  - EOPdiff2: project");
    TIMING_DIFF_SHIFT =    timer.setNew(" -  - EOPdiff2: shift");
    TIMING_DIFF2_GETSHIFT =timer.setNew(" -  - EOPdiff2: get shifted img");
    TIMING_DIFF_DIFF2 =    timer.setNew(" -  - EOPdiff2: diff2");
    TIMING_ESP_WEIGHT1 =   timer.setNew(" - EOP: convertDiff2ToWeights1");
    TIMING_ESP_WEIGHT2 =   timer.setNew(" - EOP: convertDiff2ToWeights2");
    TIMING_WEIGHT_EXP =    timer.setNew(" -  - EOPweight: exp");
    TIMING_WEIGHT_SORT =   timer.setNew(" -  - EOPweight: sort");
    TIMING_ESP_WSUM =      timer.setNew(" - EOP: storeWeightedSums");
    TIMING_ESP_PRECW =     timer.setNew(" -  - EOPwsum: precalcShiftsW");
    TIMING_WSUM_PROJ =     timer.setNew(" -  - EOPwsum: project");
    TIMING_WSUM_GETSHIFT = timer.setNew(" -  - EOPwsum: get shifted img");
    TIMING_WSUM_DIFF2 =    timer.setNew(" -  - EOPwsum: diff2");
    TIMING_WSUM_LOCALSUMS =timer.setNew(" -  - EOPwsum: localsums");
    TIMING_WSUM_SUMSHIFT = timer.setNew(" -  - EOPwsum: shiftimg");
    TIMING_WSUM_BACKPROJ = timer.setNew(" -  - EOPwsum: backproject");

    TIMING_ITER_HELICALREFINE = timer.setNew("iterate:  helicalRefinement");
    TIMING_ITER_WRITE         = timer.setNew("iterate:  writeOutput");
    TIMING_ITER_LOCALSYM      = timer.setNew("iterate:  ApplyLocalSymmetry");

    TIMING_EXTRA1= timer.setNew(" -extra1");
    TIMING_EXTRA2= timer.setNew(" -extra2");
    TIMING_EXTRA3= timer.setNew(" -extra3");

    RCT_1 = timer.setNew(" RcT1_BPrefRecon ");
    RCT_2 = timer.setNew(" RcT2_BroadCast ");
    RCT_3 = timer.setNew(" RcT3_maxiOthers ");
    RCT_4 = timer.setNew(" RcT4_monitorHidden ");
    RCT_5 = timer.setNew(" RcT5_sums ");
    RCT_6 = timer.setNew(" RcT6_updatePdf ");
    RCT_7 = timer.setNew(" RcT7_updateNoise ");
    RCT_8 = timer.setNew(" RcT8_initials ");

#endif

    if (nr_iter < 0) {
        if (gradient_refine)
            nr_iter = 200;
        else
            nr_iter = 50;
    }

    // Check for errors in the command-line option
    if (parser.checkForErrors(verb))
        REPORT_ERROR("Errors encountered on the command line (see above), exiting...");
    if (verb > 0 && !auto_threads_note.empty())
        std::cout << auto_threads_note << std::endl;

#ifdef RELION_SINGLE_PRECISION
        if (verb > 0)
            std::cout << " Running CPU instructions in single precision. Runs might not be exactly reproducible." << std::endl;
#else
        if (verb > 0)
            std::cout << " Running CPU instructions in double precision. " << std::endl;
#endif

    // print symmetry operators or metadata labels before doing anything else...
    if (do_print_symmetry_ops)
    {
        if (verb > 0)
        {
            SymList SL;
            SL.writeDefinition(std::cout, sampling.symmetryGroup());
        }
        exit(0);
    }

    if (do_print_metadata_labels)
    {
        if (verb > 0)
            EMDL::printDefinitions(std::cout);
        exit(0);
    }

    if (fn_data == "" || fn_out == "")
    {
        REPORT_ERROR("ERROR: provide both --i and --o arguments");
    }

    // For safeguarding the gold-standard separation. Half already set in mpiversion. We only overwrite if debugging.
    // my_halfset used to read specific reference halfmap
    if (debug_split_random_half > 0)
        my_halfset = debug_split_random_half;

    // Check if output directory exists
    FileName fn_dir = fn_out.beforeLastOf("/");
    if (!exists(fn_dir))
        REPORT_ERROR("ERROR: output directory does not exist!");

    char *env_blush_args = getenv("RELION_BLUSH_ARGS");
    if (env_blush_args != nullptr)
    {
        blush_args += std::string(env_blush_args);
    }

    if (blush_model != "")
        blush_args += std::string(" -m " + blush_model);

    if (skip_spectral_trailing)
        blush_args += " --skip-spectral-trailing ";

    if (verb > 0 && blush_args != "")
    {
        std::cout << " +  Passing the below additional arguments to blush: " << std::endl;
        std::cout << " +  " << blush_args << std::endl;
    }


    if (do_gpu)
    {
        blush_args += " --gpu ";
        for (auto &d : gpuDevices)
            blush_args += integerToString(d) + ",";
        blush_args += " ";
    }
    else
        blush_args = blush_args + " --gpu -1 ";

    // (before --skip_align switches the GPU off: the M-step can still use it, RELION_GPU_RECONSTRUCT=1)
    gpurec::setGpuRequested(do_gpu);
    if (do_gpu && verb > 0)
    {
        size_t n_names = 0;
        const char *const *names = gpuswitch::defaultOnNames(n_names);
        std::string off;
        for (size_t i = 0; i < n_names; i++)
            if (!gpuswitch::on(names[i]))
                off += std::string(off.empty() ? "" : ", ") + names[i];
        if (gpuswitch::on("RELION_PREP_AHEAD"))
            std::cout << " RELION_PREP_AHEAD is on (=0 turns it off): the CTF images of the expectation step are memoised per distinct set of CTF values (exact copies, capped at RELION_PREP_AHEAD_CTF_MB, default 256 MB or 1/32 of the free memory)." << std::endl;
        std::cout << " GPU speed-ups (float2 projection texture, coarse cross-term pass, GPU reconstruction and helical symmetrisation, no send-back of back-projection sums at the join, pooled pinned copy buffers, weighted-average sums of 2D data, block-wise sort of the weights, one-pass significance selection of the weights, one-block significance pass of --skip_align, per-thread cache of small device blocks reused on the same stream) are on by default, each backing off to the older path when its conditions are not met; "
                  << (off.empty() ? "none is switched off" : "switched off: " + off) << " (VAR=0 turns one off)." << std::endl;
    }
    if (do_gpu && verb > 0)
    {
        const int as = gpuswitch::mode("RELION_GPU_ASYNC_STORE"), af = gpuswitch::mode("RELION_GPU_ASYNC_FINE");
        if (as || af)
            std::cout << " GPU host-wait reduction (on by default, VAR=0 turns one off): asynchronous store of the weighted sums "
                      << (as == 2 ? "on, with check" : as ? "on" : "off") << " (RELION_GPU_ASYNC_STORE), fine-pass minimum kept on the device "
                      << (af == 2 ? "on, with check" : af ? "on" : "off") << " (RELION_GPU_ASYNC_FINE)." << std::endl;
    }
    // --skip_align / --skip_rotate keep the GPU (upstream switches the accelerators off here);
    // RELION_GPU_SKIP_ALIGN=0 restores the upstream behaviour. Only the CUDA code was validated for
    // this case: a HIP build keeps the upstream behaviour unless RELION_GPU_SKIP_ALIGN=1 asks for the GPU.
#ifdef _CUDA_ENABLED
    const bool keep_gpu_skip_align = gpuswitch::on("RELION_GPU_SKIP_ALIGN");
#else
    const char *gpu_skip_align_env = getenv("RELION_GPU_SKIP_ALIGN");
    const bool keep_gpu_skip_align = gpu_skip_align_env != NULL && std::string(gpu_skip_align_env) == "1";
#endif
    if ((do_skip_align || do_skip_rotate) && !(keep_gpu_skip_align && do_gpu))
    {
        do_gpu = false;
        do_sycl = false;
        do_cpu = false;

        std::cerr << "WARNING: you cannot use accelerators (like the GPU) when skipping alignments." << std::endl
                  << "Will continue without accelerators and maintain setting for external tasks (like Blush regularization)." << std::endl;
    }
    else if ((do_skip_align || do_skip_rotate) && verb > 0)
        std::cout << " Using the GPU although alignments are skipped: the GPU code for this case is on by default (RELION_GPU_SKIP_ALIGN=0 switches the GPU off for such jobs, as upstream does)." << std::endl;

    if (do_always_cc)
        do_calculate_initial_sigma_noise = false;

    // The forward projectors may use a different interpolator than the backprojectors.
    // Do this after the model has been read (so --continue picks up the right
    // default) and after the accelerator options have been settled.
    mymodel.projector_interpolator = Projector::resolveForwardInterpolator(do_gpu || do_sycl || do_cpu, verb);
    if (mymodel.projector_interpolator != FINUFFT)
        mymodel.projector_interpolator = mymodel.interpolator;   // honours --NN


    if (do_shifts_onthefly && (do_gpu || do_sycl || do_cpu))
    {
        std::cerr << "WARNING: --onthefly_shifts cannot be combined with --cpu, --sycl or --gpu, setting do_shifts_onthefly to false" << std::endl;
        do_shifts_onthefly = false;
    }

    // If we are not continuing an old run, now read in the data and the reference images
    if (iter == 0)
    {
        // Read in the experimental image metadata
        // If do_preread_images: only the leader reads all images into RAM
        bool do_preread = (do_preread_images) ? (do_parallel_disc_io || rank == 0) : false;
        bool is_helical_segment = (do_helical_refine) || ((mymodel.ref_dim == 2) && (helical_tube_outer_diameter > 0.));
        int myverb = (rank==0) ? 1 : 0;
        remove_offset_priors_again = mydata.read(fn_data, fn_tomo, fn_motion, true, false,
                    do_preread, is_helical_segment, offset_range_x > 0., myverb); // true means ignore original particle name

        // Without this check, the program crashes later.
        if (mydata.numberOfParticles() == 0)
        {
            std::cerr << "The input STAR file " << fn_data << " does not contain any particles! Exiting..." << std::endl;
            exit(RELION_EXIT_SUCCESS);
        }

        // Read in the reference(s) and initialise mymodel
        int refdim = (fn_ref == "denovo") ? 3 : 2;
        mymodel.initialiseFromImages(
                fn_ref, is_3d_model, mydata,
                do_average_unaligned, do_generate_seeds,refs_are_ctf_corrected,
                ref_angpix, gradient_refine, grad_pseudo_halfsets, do_trust_ref_size, (rank==0));

        // Each class starts from the helical twist and rise of its --ref STAR row when given, else from the command line
        // (MlModel::initialise() gives classes beyond --K a twist and rise of 0)
        MlModel::ClassSettings &cs = mymodel.class_settings;
        if (do_helical_refine && !ignore_helical_symmetry && mymodel.ref_dim == 3)
        {
            for (int k = 0; k < mymodel.nr_classes; k++)
            {
                mymodel.helical_twist[k] = (k < (int)cs.twist.size()) ? cs.twist[k] : helical_twist_initial;
                mymodel.helical_rise[k] = (k < (int)cs.rise.size()) ? cs.rise[k] : helical_rise_initial;
            }
            if (!cs.twist.empty() || !cs.rise.empty())
            {
                // the translations along the helical axis must cover the largest rise
                helical_rise_initial = *std::max_element(mymodel.helical_rise.begin(), mymodel.helical_rise.end());
                if (rank == 0)
                    for (int k = 0; k < mymodel.nr_classes; k++)
                        std::cout << " Class " << k + 1 << " starts with helical twist " << mymodel.helical_twist[k]
                                  << " deg and rise " << mymodel.helical_rise[k] << " A (from the reference STAR file)" << std::endl;
            }
        }
        if (do_helical_refine && mymodel.ref_dim == 3)
        {
            // A class that falls back to the job's tube (diameter < 0) gets the job's value written in, so that
            // widening the job's tube below (and saving it) does not change that class's tube
            for (RFLOAT &d : cs.outer_diameter)
                if (d <= 0.) d = helical_tube_outer_diameter;
            for (RFLOAT &d : cs.inner_diameter)
                if (d < 0.) d = helical_tube_inner_diameter;
            // The particle images are masked with the job's tube, so it must hold every class's tube:
            // the widest outer diameter, and the smallest inner one (none if any class has none)
            for (RFLOAT d : cs.outer_diameter)
                helical_tube_outer_diameter = std::max(helical_tube_outer_diameter, d);
            if (!cs.inner_diameter.empty())
                helical_tube_inner_diameter = *std::min_element(cs.inner_diameter.begin(), cs.inner_diameter.end());
            if (rank == 0 && (!cs.inner_diameter.empty() || !cs.outer_diameter.empty()))
                std::cout << " Particle images masked with a tube of "
                          << (helical_tube_inner_diameter > 0. ? floatToString(helical_tube_inner_diameter) + " to " : std::string("up to "))
                          << helical_tube_outer_diameter << " A diameter (all classes); each class's reference with its own" << std::endl;
        }
    }

	if (do_fix_classes)
	{
		if (do_grad || gradient_refine)
			REPORT_ERROR("ERROR: --fix_classes is only supported by EM refinement");
		if (mymodel.ref_dim != 2 || mymodel.data_dim != 2 || mydata.is_tomo)
			REPORT_ERROR("ERROR: --fix_classes currently supports only non-tomographic 2D refinement");
		if (mymodel.nr_classes < 2)
			REPORT_ERROR("ERROR: --fix_classes requires at least two class slots");
		if (do_generate_seeds)
			REPORT_ERROR("ERROR: --fix_classes requires a reference STAR or fresh initialization without --ref; a single shared reference is not supported");
		if (do_som) REPORT_ERROR("ERROR: --fix_classes cannot be combined with SOM classification");
		const bool fresh = do_fix_classes && fn_ref == "None" && iter == 0;
		if (fresh)
		{
			if (random_seed == 0 || random_seed < -1)
				REPORT_ERROR("ERROR: fresh fixed-class initialization requires a positive random seed or -1 for automatic selection");
			resetClass2DConsensusAlignments(mydata.MDimg);
			mymodel.pdf_class.assign(mymodel.nr_classes, 0.);
		}
		for (long int particle = 0; particle < mydata.MDimg.numberOfObjects(); ++particle)
		{
			int class_number = 0;
			if (!mydata.MDimg.getValue(EMDL_PARTICLE_CLASS, class_number, particle) ||
				class_number < 1 || class_number > mymodel.nr_classes)
				REPORT_ERROR("ERROR: --fix_classes found an rlnClassNumber outside the class range");
			if (fresh) mymodel.pdf_class[class_number - 1] += 1.;
		}
		if (fresh)
		{
			for (auto &mass : mymodel.pdf_class) mass /= mydata.MDimg.numberOfObjects();
			if (verb > 0) std::cout << " Fresh fixed-class initialization: up to 100 members per occupied class; fitted poses reset, supported priors preserved." << std::endl;
		}
	}

    if (do_ctf_correction && mydata.hasCtfCorrected())
    {
        do_ctf_correction = false;
        if (verb > 0)
            std::cout << " + CTFs have already been corrected, switching off CTF correction ..." << std::endl;

    }
    if (do_ctf_correction && mydata.hasCtfPremultiplied() && verb > 0)
    {
        if (mydata.obsModel.hasCtfPremultipliedIntactFirstPeak())
        {
            for (int og = 0; og < mydata.obsModel.numberOfOpticsGroups(); og++)
            {
                if (!mydata.obsModel.getCtfPremultiplied(og)) continue;
                const bool data_intact = mydata.obsModel.getCtfPremultipliedIntactFirstPeak(og);
                if (data_intact != intact_ctf_first_peak)
                {
                    std::cerr << "WARNING: Optics group " << (og + 1)
                              << " was CTF-premultiplied with rlnCtfDataAreCtfPremultipliedIntactFirstPeak="
                              << (data_intact ? "1" : "0") << ", which mismatches "
                              << (intact_ctf_first_peak ? "--ctf_intact_first_peak" : "omitting --ctf_intact_first_peak")
                              << " in this run; low-frequency CTF weighting before the first peak will be inconsistent!"
                              << std::endl;
                }
            }
        }
        else if (intact_ctf_first_peak)
        {
            std::cerr << "WARNING: --ctf_intact_first_peak is enabled on CTF-premultiplied input whose optics table lacks "
                      << "rlnCtfDataAreCtfPremultipliedIntactFirstPeak; verify the particles were also premultiplied "
                      << "with --ctf_intact_first_peak so low frequencies before the first peak are consistent."
                      << std::endl;
        }
    }

    if (mymodel.nr_classes > 1 && do_split_random_halves)
        REPORT_ERROR("ERROR: One cannot use --split_random_halves with more than 1 reference... You could first classify, and then refine each class separately using --random_halves.");

    if (do_halves_by_micrograph && !do_split_random_halves)
        REPORT_ERROR("ERROR: --halves_by_micrograph only works together with --split_random_halves");

    if (do_join_random_halves && !do_split_random_halves)
        REPORT_ERROR("ERROR: cannot join random halves because they were not split in the previous run");

    checkRectangularSupport();

    // Check all images have the same image_size, otherwise disable non-parallel disc I/O
    if (!mydata.obsModel.allBoxSizesIdentical() && !do_parallel_disc_io)
        REPORT_ERROR("ERROR: non-parallel disc I/O is not implemented when multiple different box sizes are present in the data set. Sorry....");

    // Local symmetry operators
    fn_local_symmetry_masks.clear();
    fn_local_symmetry_operators.clear();
    if (fn_local_symmetry != "None")
        readRelionFormatMasksAndOperators(fn_local_symmetry, fn_local_symmetry_masks, fn_local_symmetry_operators, local_symmetry_weights, mymodel.pixel_size, false);

    // For multi-body refinement: Read in the masks in the input STAR file, add a soft-edge to them, and write them to disc with the standard name
    if (do_initialise_bodies)
    {

        if (verb > 0)
            std::cout << " + Initialising multi-body refinement ..." << std::endl;

        if (mymodel.nr_classes > 1)
            REPORT_ERROR("ERROR: One cannot use multiple classes with multi-body refinement!");
        if (gradient_refine)
            REPORT_ERROR("ERROR: One cannot use SGD with multi-body refinement!");
        if (do_helical_refine)
            REPORT_ERROR("ERROR: One cannot use helical symmetry with multi-body refinement!");
        if (!do_split_random_halves)
            REPORT_ERROR("ERROR: One has to use split random halves with multi-body refinement!");

        // This reads the masks, calculates com_bodies and orient_bodies
        mymodel.initialiseBodies(fn_body_masks, fn_out, true, rank);
        mymodel.writeBildFileBodies(fn_out + "_bodies.bild");

        // For multi-body refinement: expand the MetaDataTables with orientations for all bodies
        mydata.initialiseBodies(mymodel.nr_bodies);

        nr_iter_wo_resol_gain = 0;
        nr_iter_wo_large_hidden_variable_changes = 0;
        current_changes_optimal_classes = 9999999;
        current_changes_optimal_offsets = 999.;
        current_changes_optimal_orientations = 999.;
        smallest_changes_optimal_classes = 9999999;
        smallest_changes_optimal_offsets = 999.;
        smallest_changes_optimal_orientations = 999.;

        if (autosampling_hporder_local_searches > sampling.healpix_order)
        {
            mymodel.sigma2_rot = mymodel.sigma2_tilt = mymodel.sigma2_psi = 0.;
        }

        // We're not using pdf_directions anyway (only in wsum for bild file), so reset the sizes of the vectors just in case
        directions_have_changed = true;

        // TMP?
        //do_norm_correction = false;

        // don't perturb angles anymore
        //sampling.perturbation_factor = 0.;
        // Only do a single pass through the local-search orientations
        //adaptive_oversampling = 0;

        // Start at iteration 1 again
        iter = 0;

    }
    else if (fn_body_masks == "")
    {
        mymodel.nr_bodies = 1;
    }

    if (mymodel.nr_bodies > 1)
    {
        // This creates a rotation matrix for (rot,tilt,psi) = (0,90,0)
        // It will be used to make all Abody orientation matrices relative to (0,90,0) instead of the more logical (0,0,0)
        // This is useful, as psi-priors are ill-defined around tilt=0, as rot becomes the same as -psi!!
        //SHWS 2feb2024: found bug in rotation around Y: reverse direction!
        //rotation3DMatrix(-90., 'Y', A_rot90, false);
        rotation3DMatrix(90., 'Y', A_rot90, false);
        A_rot90T = A_rot90.transpose();
    }

    if (fn_fourier_mask != "None")
    {
        // Used also for continuations...
        Image<RFLOAT> Itmp;
        Itmp.read(fn_fourier_mask);
        helical_fourier_mask = Itmp();
    }

    // Jun09, 2015 - Shaoda, Helical refinement
    if (do_helical_refine)
    {
        if (fn_fourier_mask == "None" && helical_fourier_mask_resols != "")
        {
            std::vector<std::string> resols;
            std::vector<RFLOAT> resols_end, resols_start;

            splitString(helical_fourier_mask_resols, ",", resols);
            if (resols.size()%2 == 1) REPORT_ERROR("Provide an even number of start-end resolutions for --fourier_exclude_resols");
            for (int nshell = 0; nshell < resols.size()/2; nshell++)
            {
                resols_start.push_back(textToFloat(resols[2*nshell]));
                resols_end.push_back(textToFloat(resols[2*nshell+1]));
            }

            MultidimArray<RFLOAT> tmpmsk;
            tmpmsk.resize(ZSIZE(mymodel.Iref[0]), YSIZE(mymodel.Iref[0]), XSIZE(mymodel.Iref[0])/2+1);
            generateBinaryHelicalFourierMask(tmpmsk, resols_start, resols_end, mymodel.pixel_size);
            // make a 2-pixel soft edge of fourier mask
            autoMask(tmpmsk, helical_fourier_mask, 0.5, 0.0, 2.0, false, nr_threads);

            // Save the mask to the output directory
            fn_fourier_mask = fn_out + "fourier_mask.mrc";
            if (verb > 0)
            {
                Image<RFLOAT> Itmp;
                Itmp() = helical_fourier_mask;
                // use this also for continuation
                Itmp.write(fn_fourier_mask);
            }

        }


        if (mymodel.nr_bodies != 1)
            REPORT_ERROR("ERROR: cannot do multi-body refinement for helices!");

        if ( (do_shifts_onthefly) && (!ignore_helical_symmetry) && (verb > 0) )
        {
            std::cerr << " WARNING: On-the-fly shifts slow down helical reconstructions with CPUs considerably. "
                    << "Enable this option only if limited RAM causes trouble (e.g. too large segment boxes used or in 3D sub-tomogram averaging). "
                    << std::endl;
        }

        // Set particle diameter to 90% the box size if user does not give this parameter
        if (particle_diameter < 0.)
        {
            // Rectangular images: the box width, or with --rect_mask_length the long axis of an elliptical mask
            const RFLOAT helix_box = !mymodel.isRect() ? (RFLOAT)(mymodel.ori_size) :
                    (rectMaskAlongLength() ? (RFLOAT)rectMaskLength() : (RFLOAT)XMIPP_MIN(mymodel.imgX(), mymodel.imgY()));
            particle_diameter = helix_box;
            if ( (helix_box * 0.05) < width_mask_edge)
                particle_diameter -= 2. * width_mask_edge;
            particle_diameter = floor(particle_diameter * 0.90 * mymodel.pixel_size);   // whole Angstroms
            if (verb > 0)
                std::cout << " Mask diameter set automatically to " << particle_diameter << " A: 90% of the box for helical segments" << std::endl;
        }

        if (ignore_helical_symmetry)
            mymodel.helical_nr_asu = 1;

        if ( (!do_helical_symmetry_local_refinement) || (ignore_helical_symmetry) )
        {
            mymodel.helical_twist_min = mymodel.helical_twist_max = helical_twist_initial;
            mymodel.helical_rise_min = mymodel.helical_rise_max = helical_rise_initial;
        }

        if (mymodel.ref_dim == 3)
        {
            checkParametersFor3DHelicalReconstruction(
                ignore_helical_symmetry,
                do_helical_symmetry_local_refinement,
                mymodel.helical_nr_asu,
                helical_rise_initial,
                mymodel.helical_rise_min,
                mymodel.helical_rise_max,
                helical_twist_initial,
                mymodel.helical_twist_min,
                mymodel.helical_twist_max,
                mymodel.isRect() ? mymodel.boxZ() : mymodel.ori_size, // the helical axis is z
                mymodel.pixel_size,
                helical_z_percentage,
                particle_diameter,
                helical_tube_inner_diameter,
                helical_tube_outer_diameter,
                false,
                rectMaskAlongLength() ? mymodel.boxX() : -1); // a cuboid reference with an ellipsoidal mask
        }
    }
    else
    {
        if (do_helical_symmetry_local_refinement)
            REPORT_ERROR("ERROR: cannot do local refinement of helical parameters for non-helical segments!");
    }
    if (iter == 0)
    {
        detectSharedReferenceGroups();   // (on the maps as read)
        imposeClassHelicalSymmetryOnStartingReferences();
        warnIdenticalStartingReferences();
    }
    else
        updateSharedReferenceGroups();
    // Fresh CLI helical runs default to the validated helical typing parameter combinations
    if (iter == 0 && !continued_from_star)
    {
        if (mymodel.ref_dim == 2 && !mydata.is_3D && !mydata.is_tomo &&
            mymodel.nr_classes > 1 && !do_fix_classes && !gradient_refine &&
            (do_helical_refine || helical_tube_outer_diameter > 0.))
        {
            if (!explicit_helical_context_opt && filctx_opt.mode == filctx::OFF && hasMultiSegmentHelicalTracks(mydata.MDimg))
            {
                do_helical_context = true;
                if (!do_helical_track_smooth_off && !isEnvFlagOff("RELION_HELICAL_TRACK_SMOOTH"))
                    do_helical_track_smooth = true;
                if (verb > 0)
                    std::cout << " Helical 2D classification: enabling --helical_context ("
                              << helical_context_types_min << ".." << helical_context_types_max
                              << " types) by default (--dont_helical_context to disable)" << std::endl;
            }
            if (!explicit_helical_auto_diameter_opt && helical_cylindrical_mask && fn_mask == "None")
                helical_auto_diameter = true;
            if (!explicit_sort_classes_opt && do_helical_context)
                do_sort_classes = true;
            if (!explicit_auto_mask_opt && do_solvent && fn_mask == "None")
            {
                do_auto_mask = true;
                if (!explicit_auto_mask_start_res_opt)
                    auto_mask_start_res = 15.;
                if (verb > 0)
                    std::cout << " Helical 2D classification: enabling --auto_mask --auto_mask_start_res "
                              << auto_mask_start_res << " by default (--dont_auto_mask to disable)" << std::endl;
            }
        }
        if (mymodel.ref_dim == 3 && !mydata.is_tomo && mymodel.nr_bodies == 1 &&
            mymodel.nr_classes > 1 && !do_auto_refine && !do_fix_classes && !gradient_refine &&
            do_helical_refine)
        {
            if (hasMultiSegmentHelicalTracks(mydata.MDimg))
            {
                if (!explicit_filament_context_opt)
                {
                    filctx_opt.mode = filctx::FILAMENT;
                    if (!do_helical_track_smooth_off && !isEnvFlagOff("RELION_HELICAL_TRACK_SMOOTH"))
                        do_helical_track_smooth = true;
                    if (verb > 0)
                        std::cout << " Helical 3D classification: enabling --filament_context filament by default (--filament_context off to disable)" << std::endl;
                }
                if (!explicit_keep_full_filaments_opt)
                    do_keep_full_filaments = true;
            }
            if (!explicit_auto_mask_opt && do_solvent && fn_mask == "None" && mymodel.class_settings.mask.empty())
            {
                do_auto_mask = true;
                if (!explicit_auto_mask_start_res_opt)
                    auto_mask_start_res = 15.;
                if (verb > 0)
                    std::cout << " Helical 3D classification: enabling --auto_mask --auto_mask_start_res "
                              << auto_mask_start_res << " by default (--dont_auto_mask to disable)" << std::endl;
            }
        }
        // The default of --helical_track_smooth for 3D --helix with --filament_context is set while parsing, before
        // the reference dimension is known: in 2D, track smoothing is the default only with --helical_context
        if (mymodel.ref_dim == 2 && do_helical_track_smooth && !do_helical_context && !explicit_helical_track_smooth_opt)
            do_helical_track_smooth = false;
    }
    // Automatic class diameters: keep experimental particle images masked at --helical_outer_diameter,
    // while class references adapt up to max(helical_tube_outer_diameter, particle_diameter)
    if (helical_auto_diameter && helical_cylindrical_mask && fn_mask == "None" &&
        mymodel.ref_dim == 2 && helical_tube_outer_diameter > 0. && particle_diameter > 0. &&
        helical_tube_outer_diameter != particle_diameter && !rectMaskAlongLength() && verb > 0)
    {
        std::cout << " Helical auto diameter: particle images stay masked at " << helical_tube_outer_diameter
                  << " A while each class reference adapts up to " << std::max(helical_tube_outer_diameter, particle_diameter)
                  << " A" << std::endl;
    }
    // (with --rect_mask_length: checkRectangularMask() checks the tube against the short axis of the elliptical mask)
    if ( (mymodel.ref_dim == 2) && (helical_tube_outer_diameter > 0.) && (particle_diameter < helical_tube_outer_diameter) && !rectMaskAlongLength() )
        REPORT_ERROR("ERROR: 2D classification: Helical tube diameter should be smaller than particle diameter!");

    if (do_always_join_random_halves)
        std::cout << " Joining half-reconstructions at each iteration: this is a developmental option to test sub-optimal FSC usage only! " << std::endl;

    // If fn_tau is provided, read in the tau spectrum
    fix_tau = false;
    if (fn_tau != "None")
    {
        fix_tau = true;
        mymodel.readTauSpectrum(fn_tau, verb);
    }

    if (do_auto_refine)
    {
        nr_iter = nr_iter_max;
        has_fine_enough_angular_sampling = false;
        has_converged = false;
        do_auto_sampling = true;

        if (mymodel.tau2_fudge_factor > 1. && verb > 0)
        {
            std::cerr << " WARNING: Using tau2_fudge of " <<mymodel.tau2_fudge_factor << ", which will lead to inflated resolution estimates during refinement." << std::endl;
            std::cerr << " WARNING: This option will most likely lead to overfitting and therefore difficult to interpret maps: proceed with caution and know the risks!" << std::endl;
            std::cerr << " WARNING: You have to run postprocessing afterwards to get a reliable, gold-standard resolution estimate! " << std::endl;
        }

        if (iter == 0 && sampling.healpix_order >= autosampling_hporder_local_searches)
        {
            mymodel.orientational_prior_mode = PRIOR_ROTTILT_PSI;
            sampling.is_3D = (mymodel.ref_dim == 3);
            RFLOAT rottilt_step = sampling.getAngularSampling(adaptive_oversampling);
            //SHWS 9may2022: Briggs lab uses --sigma_ang together with sampling.healpix_order >= autosampling_hporder_local_searches...
            if (mymodel.sigma2_rot <= 0. || mymodel.sigma2_tilt <= 0. || mymodel.sigma2_psi <= 0.)
            {
                mymodel.sigma2_rot = mymodel.sigma2_tilt = mymodel.sigma2_psi = 2. * 2. * rottilt_step * rottilt_step;
            }
        }

        // Check whether we had converged already
        // Jobs often fail in the last iteration, these lines below allow restarting of only the last iteration
        if (do_auto_refine && iter > 0)
        {
            if (do_force_converge)
            {
                has_converged = true;
                do_join_random_halves = true;
                // In the last iteration, include all data until Nyquist
                do_use_all_data = true;
            }
        }

    }

    // Initialise the sampling object (sets prior mode and fills translations and rotations inside sampling object)
    // May06,2015 - Shaoda & Sjors, initialise for helical translations
    bool do_local_searches_helical = ((do_auto_refine || do_auto_sampling) && (do_helical_refine) &&
            (sampling.healpix_order >= autosampling_hporder_local_searches));

    if (iter == 0)
    {
        // Sjors 26Jul2019: the sampling.offset_step and range are in Angstroms, but inputs from command line are in pixels!
        // For continuation runs, this is done in parseContinue, but for new refinements this still needs to be done.
        // Use the pixel size from the model for this!
        sampling.offset_range *= mymodel.pixel_size;
        sampling.offset_step *= mymodel.pixel_size;
    }
    // Neighbouring helical segments share their coarse projections on the GPU (see filament_groups.h)
    // Decided by the data, not the hardware, so that CPU and GPU runs visit the particles in the same order
    filgroup::defaultOn() = mymodel.ref_dim == 3 && mymodel.data_dim == 2 && !mydata.is_tomo &&
            mydata.MDimg.containsLabel(EMDL_PARTICLE_HELICAL_TUBE_ID);
    if (filgroup::defaultOn() && do_gpu && verb > 0)
    {
        std::cout << " Helical segments on the GPU: neighbouring segments of a filament go through the coarse pass in groups"
                  << " that share their reference projections (results unchanged; RELION_GPU_GROUP_SHARED=0 turns this off).";
        // --pool counts particles per thread, and a thread takes --pool consecutive particles at a time
        if (x_pool < 8)
            std::cout << " --pool " << x_pool << " allows groups of only " << std::max(1, x_pool)
                      << " segments: --pool 8 or more is faster.";
        std::cout << std::endl;
    }
    sampling.initialise(mymodel.ref_dim, (mymodel.data_dim == 3 || mydata.is_tomo), do_gpu || do_sycl || do_cpu, (verb>0),
            do_local_searches_helical, (do_helical_refine) && (!ignore_helical_symmetry),
            helical_rise_initial, helical_twist_initial);

    // Now that sampling is initialised, also modify sigma2_rot for the helical refinement
    if ((do_auto_refine || do_auto_sampling) && do_helical_refine && !ignore_helical_symmetry && iter == 0 && sampling.healpix_order >= autosampling_hporder_local_searches)
    {
        // Aug20,2015 - Shaoda, Helical refinement
        RFLOAT rottilt_step = sampling.getAngularSampling(adaptive_oversampling);
        mymodel.sigma2_rot = getHelicalSigma2Rot(helical_rise_initial, helical_twist_initial, sampling.helical_offset_step, rottilt_step, mymodel.sigma2_rot);
    }

    // Rectangular images: the box width, or with --rect_mask_length the long axis of an elliptical mask
    if (particle_diameter < 0.)
    {
        // The largest that fits the box, in whole Angstroms
        particle_diameter = floor(((!mymodel.isRect() ? mymodel.ori_size :
                (rectMaskAlongLength() ? rectMaskLength() : XMIPP_MIN(mymodel.imgX(), mymodel.imgY()))) - width_mask_edge) * mymodel.pixel_size);
        if (verb > 0)
            std::cout << " Mask diameter set automatically to " << particle_diameter << " A: the box minus the soft edge" << std::endl;
    }
    checkRectangularMask();
    warnRectangularWrapAround();

    // For do_average_unaligned, always use initial low_pass filter
    if (do_average_unaligned && ini_high < 0.)
    {
        // By default, use 0.07 dig.freq. low-pass filter
        // See S.H.W. Scheres (2010) Meth Enzym.
        ini_high = 1./mymodel.getResolution(ROUND(0.07 * mymodel.ori_size));
    }

    // For skipped alignments
    // Also do not perturb this orientation, nor do oversampling or priors
    // Switch off on-the-fly shifts, as that will not work when skipping alignments! (it isn't necessary anyway in that case)
    if (do_skip_align || do_skip_rotate)
    {
        mymodel.orientational_prior_mode = NOPRIOR;
        adaptive_oversampling = 0;
        sampling.perturbation_factor = 0.;
        sampling.random_perturbation = 0.;
        sampling.addOneOrientation(0.,0.,0., true);
        directions_have_changed = true;
    }
    else if (do_only_sample_tilt)
    {
        std::cout << " Only sampling tilt, keep rot and psi fixed." << std::endl;

        mymodel.orientational_prior_mode = NOPRIOR;
        adaptive_oversampling = 0;
        sampling.perturbation_factor = 0.;
        sampling.random_perturbation = 0.;

        sampling.directions_ipix.clear();
        sampling.rot_angles.clear();
        sampling.tilt_angles.clear();
        RFLOAT rot = 0., psi = 0., tilt;
        int ipix = 0;
        for (tilt = -180.; tilt < 180.; tilt+= sampling.getAngularSampling(), ipix++)
        {
            sampling.rot_angles.push_back(rot);
            sampling.tilt_angles.push_back(tilt);
            sampling.directions_ipix.push_back(ipix);
        }
        sampling.psi_angles.clear();
        sampling.psi_angles.push_back(psi);
        directions_have_changed = true;
    }
    if (do_skip_align)
    {
        RFLOAT dummy=0.;
        sampling.addOneTranslation(dummy, dummy, dummy, true);
        do_shifts_onthefly = false; // on-the-fly shifts are incompatible with do_skip_align!
    }
    if ( (do_bimodal_psi) && (mymodel.sigma2_psi > 0.) && (verb > 0) )
        std::cout << " Using bimodal priors on the psi angle..." << std::endl;

    // Resize the pdf_direction arrays to the correct size and fill with an even distribution
    if (directions_have_changed)
        mymodel.initialisePdfDirection(sampling.NrDirections());

    // Initialise the wsum_model according to the mymodel
    wsum_model.initialise(mymodel, sampling.symmetryGroup(), asymmetric_padding, skip_gridding, grad_pseudo_halfsets);

    // Each class's point group from its --ref STAR row (rlnSymmetryGroup), applied when reconstructing it; the
    // orientations are still sampled in the run's --sym, which must then be C1
    const std::vector<std::string> &class_sym = mymodel.class_settings.sym;
    auto upper = [](std::string s) { for (char &c : s) c = toupper(c); return s; };
    const std::string run_sym = upper(sampling.symmetryGroup());
    bool class_syms = false;
    for (const std::string &s : class_sym)
    {
        if (run_sym != "C1" && upper(s) != run_sym)
            REPORT_ERROR("ERROR: point groups per reference (rlnSymmetryGroup in the --ref STAR file) need --sym C1");
        class_syms = class_syms || upper(s) != "C1";
    }
    if (class_syms && run_sym == "C1" && mymodel.ref_dim == 3)
    {
        if (wsum_model.pseudo_halfsets || mymodel.nr_bodies > 1)
            REPORT_ERROR("ERROR: point groups per reference are not supported with pseudo half-sets or multiple bodies");
        for (int k = 0; k < mymodel.nr_classes && k < (int)class_sym.size(); k++)
        {
            wsum_model.BPref[k].SL = SymList();
            wsum_model.BPref[k].SL.read_sym_file(class_sym[k]);
            if (verb > 0)
                std::cout << " Class " << k + 1 << " is reconstructed with point group " << class_sym[k] << " (from the reference STAR file)" << std::endl;
        }
    }

    // Initialise sums of hidden variable changes
    // In later iterations, this will be done in updateOverallChangesInHiddenVariables
    sum_changes_optimal_orientations = 0.;
    sum_changes_optimal_offsets = 0.;
    sum_changes_optimal_classes = 0.;
    sum_changes_count = 0.;

    int check = 0;
    if (offset_range_x > 0.) check++;
    if (offset_range_y > 0.) check++;
    if (offset_range_z > 0.) check++;
    int mymincheck = (mymodel.data_dim == 3 || mydata.is_tomo) ? 3 : 2;
    if (check > 0)
    {
        if (check < mymincheck) REPORT_ERROR("ERROR: set ranges for all of X,Y (&Z) directions (for tomos)!");
        std::cout << " Using user-specified ranges on offset searches... " << std::endl;
    }

    if (mymodel.data_dim == 3 || mydata.is_tomo)
    {

        // TODO: later do norm correction?!
        // Don't do norm correction for volume averaging at this stage....
        do_norm_correction = false;

        if (!((do_helical_refine) && (!ignore_helical_symmetry)) && !(do_cpu || do_sycl || do_gpu)) // For 3D helical sub-tomogram averaging, either is OK, so let the user decide
            do_shifts_onthefly = true; // save RAM for volume data (storing all shifted versions would take a lot!)

        if (do_skip_align)
            do_shifts_onthefly = false; // on-the-fly shifts are incompatible with do_skip_align!

        // getMetaAndImageData is not made for passing multiple volumes!
        do_parallel_disc_io = true;
    }

    // Tabulated sine and cosine values (for 2D helical segments / 3D helical sub-tomogram averaging with on-the-fly shifts)
    if ( mydata.is_tomo || mydata.is_3D || ((do_shifts_onthefly) && (do_helical_refine) && (!ignore_helical_symmetry)) )
    {
        tab_sin.initialise(100000);
        tab_cos.initialise(100000);
    }

    // Skip scale correction if there are no groups
    if (mymodel.nr_groups == 1)
        do_scale_correction = false;

    // Check for rlnReconstructImageName in the data.star file. If it is present, set do_use_reconstruct_images to true
    do_use_reconstruct_images = mydata.MDimg.containsLabel(EMDL_IMAGE_RECONSTRUCT_NAME);
    if (do_use_reconstruct_images && verb > 0)
        std::cout <<" Using rlnReconstructImageName from the input data.star file!" << std::endl;

    // For new thread-parallelization: each thread does 1 particle, so nr_pool=nr_threads
    nr_pool = x_pool*nr_threads;

    if (do_fast_subsets)
    {
        if (nr_iter < 20)
            REPORT_ERROR("ERROR: when using --fast_subsets you have to perform at least 20 iterations!");
        if (do_auto_refine)
            REPORT_ERROR("ERROR: you cannot use --fast_subsets together with --auto_refine.");
        if (gradient_refine)
            REPORT_ERROR("ERROR: you cannot use --fast_subsets together with --grad.");
        if (mymodel.ref_dim == 2 && (do_helical_refine || helical_tube_outer_diameter > 0.) && verb > 0)
            std::cerr << "WARNING: --fast_subsets in polymorphic helical 2D classification can collapse classes into featureless blobs/dominant attractors; full-dataset iterations are strongly recommended." << std::endl;
    }

    // Check mask angpix, boxsize and [0,1] compliance right away.
    if (fn_mask != "None") checkMask(fn_mask, 1, rank);
    if (fn_mask2 != "None") checkMask(fn_mask2, 2, rank);

    // An "auto" mask in --ref asks for automatic masks of that class; a continuation keeps what was saved
    // (so that --dont_auto_mask still switches them off)
    const bool auto_in_ref = std::count(mymodel.class_settings.mask.begin(), mymodel.class_settings.mask.end(), "auto") > 0;
    if (iter == 0 && auto_in_ref && !explicit_dont_auto_mask)
        do_auto_mask = true;
    const std::string asked_by = auto_in_ref ? "automatic masks (\"auto\" in the --ref STAR file)" : "--auto_mask";
    if (do_auto_mask)
    {
        // Multi-body refinement masks each body with its own mask (also when it continues an auto-masked refinement)
        if (mymodel.nr_bodies > 1 || do_initialise_bodies)
            do_auto_mask = false;
        else if (mymodel.ref_dim != 2 && mymodel.ref_dim != 3)
            REPORT_ERROR("ERROR: " + asked_by + " work only with 2D or 3D references");
        else if (fn_mask != "None")
            REPORT_ERROR("ERROR: give either a --solvent_mask or " + asked_by + ", not both (--dont_auto_mask switches automatic masks off in a continuation)");
        else if (!do_solvent)
            REPORT_ERROR("ERROR: " + asked_by + " needs --flatten_solvent");
        auto_masks.resize(mymodel.nr_classes);
    }

    // Write out unmasked 2D class averages
    do_write_unmasked_refs = (mymodel.ref_dim == 2 && !gradient_refine);

    if (gradient_refine)
    {
        auto_ignore_angle_changes = true;
        if (do_auto_refine)
        {
            auto_resolution_based_angles = true;
            do_auto_sampling = true;
        }
        else
        {
            // for continuation jobs (iter>0): could do some more iterations as specified by nr_iter
            nr_iter = grad_ini_iter + grad_fin_iter + grad_inbetween_iter;
        }
        updateStepSize();
        updateTau2Fudge();

        // determine default subset sizes


        if (grad_ini_subset_size == -1)
        {
            unsigned long dataset_size = mydata.numberOfParticles();
            if (mymodel.ref_dim == 2) // 2D Classification
            {
                grad_ini_subset_size = XMIPP_MAX(XMIPP_MIN(dataset_size * 0.005, 10000), 200);
            }
            else
            {
                if (is_3d_model) // 3D Initial model
                {
                    grad_ini_subset_size = XMIPP_MAX(XMIPP_MIN(dataset_size * 0.005, 5000), 200);
                }
                else // 3D Classification / Auto-refine
                {
                    grad_ini_subset_size = XMIPP_MAX(XMIPP_MIN(dataset_size * 0.1, 100000), 200);
                }
            }

            if (rank==0) std::cout << " Initial subset size set to " << grad_ini_subset_size << std::endl;
        }

        if (grad_fin_subset_size == -1)
        {
            unsigned long dataset_size = mydata.numberOfParticles();
            if (mymodel.ref_dim == 2) // 2D Classification
            {
                grad_fin_subset_size = XMIPP_MAX(XMIPP_MIN(dataset_size * 0.05, 100000), 1000);
            }
            else
            {
                if (is_3d_model) // 3D Initial model
                {
                    grad_fin_subset_size = XMIPP_MAX(XMIPP_MIN(dataset_size * 0.1, 50000), 1000);
                }
                else // 3D Classification / Auto-refine
                {
                    grad_fin_subset_size = XMIPP_MAX(XMIPP_MIN(dataset_size * 0.1, 100000), 1000);
                }
            }

            if (rank==0) std::cout << " Final subset size set to " << grad_fin_subset_size << std::endl;
        }

    }
    else
    {
        subset_size = -1;
        mu = 0.;
    }

    if (minimum_nr_particles_sigma2_noise < 0)
    {
        minimum_nr_particles_sigma2_noise = (mymodel.data_dim == 3 || mydata.is_tomo) ? 10 : 1000;
    }

    initialiseFilamentContext();
    initialiseHelicalEndWeight();

#ifdef DEBUG
    std::cerr << "Leaving initialiseGeneral" << std::endl;
#endif

}

void MlOptimiser::initialiseWorkLoad()
{
    // Note, this function is overloaded in ml_optimiser_mpi (where random_seed is only set by the leader and then send to all followers!)

    // Randomise the order of the particles
    if (random_seed == -1) random_seed = time(NULL);
    // Also randomize random-number-generator for perturbations on the angles
    init_random_generator(random_seed);

    if (do_split_random_halves && debug_split_random_half > 0)
    {

        // Split the data into two random halves
        mydata.divideParticlesInRandomHalves(random_seed, do_helical_refine, do_halves_by_micrograph, verb);
        // rank=0 will work on subset 2, because rank%2==0
        my_halfset = debug_split_random_half;

        // Set the number of particles per group
        mydata.getNumberOfParticlesPerGroup(mymodel.nr_particles_per_group, my_halfset);
    }
    else
    {
        // Set the number of particles per group
        mydata.getNumberOfParticlesPerGroup(mymodel.nr_particles_per_group);
    }

    divide_equally(mydata.numberOfParticles(), 1, 0, my_first_particle_id, my_last_particle_id);

    // Now copy particle stacks to scratch if needed
    if (fn_scratch != "" && !do_preread_images)
    {
            mydata.setScratchDirectory(fn_scratch, do_reuse_scratch, 1);

        if (!do_reuse_scratch)
        {
            mydata.prepareScratchDirectory(fn_scratch);
            bool also_do_ctfimage = (mymodel.data_dim == 3 && do_ctf_correction);
            mydata.copyParticlesToScratch(1, true, also_do_ctfimage, keep_free_scratch_Gb);
        }
    }

}

void MlOptimiser::initialiseSigma2Noise()
{

    // Get noise spectra
    if (do_fix_classes && fn_ref == "None" && iter == 0 && fn_sigma != "")
    {
        MultidimArray<RFLOAT> Mavg;
        calculateSumOfPowerSpectraAndAverageImage(Mavg);
        setSigmaNoiseEstimatesAndSetAverageImage(Mavg);
    }
    if (fn_sigma != "")
    {
        // Read in sigma_noise spectrum from file DEVELOPMENTAL!!! FOR DEBUGGING ONLY....
        MetaDataTable MDsigma;
        RFLOAT val;
        int idx;
        MDsigma.read(fn_sigma);
        FOR_ALL_OBJECTS_IN_METADATA_TABLE(MDsigma)
        {
            MDsigma.getValue(EMDL_SPECTRAL_IDX, idx);
            MDsigma.getValue(EMDL_MLMODEL_SIGMA2_NOISE, val);
            if (idx < XSIZE(mymodel.sigma2_noise[0]))
                mymodel.sigma2_noise[0](idx) = val;
        }
        if (idx < XSIZE(mymodel.sigma2_noise[0]) - 1)
        {
            if (verb > 0) std::cout<< " WARNING: provided sigma2_noise-spectrum has fewer entries ("<<idx+1<<") than needed ("<<XSIZE(mymodel.sigma2_noise[0])<<"). Set rest to zero..."<<std::endl;
        }

        // Use the same spectrum for all optics groups
        for (int igroup = 0; igroup< mymodel.nr_optics_groups; igroup++)
        {
            mymodel.sigma2_noise[igroup] =  mymodel.sigma2_noise[0];
        }
    }
    else if (do_calculate_initial_sigma_noise || do_average_unaligned)
    {
        MultidimArray<RFLOAT> Mavg;

        // Calculate initial sigma noise model from power_class spectra of the individual images
        calculateSumOfPowerSpectraAndAverageImage(Mavg);

        // Set sigma2_noise and Iref from averaged poser spectra and Mavg
        setSigmaNoiseEstimatesAndSetAverageImage(Mavg);
    }

}

void MlOptimiser::initialiseReferences()
{
    if (iter == 0)
    {
        if (do_som)
        {
            mymodel.som.set_max_node_count(mymodel.nr_classes);
            // Add the initial nodes to the graph and connect them with an edge
            for (unsigned i = 0; i < som_starting_nodes; i++)
                mymodel.som.add_node();

            std::vector<unsigned> nodes = mymodel.som.get_all_nodes();
            for (unsigned i = 0; i < nodes.size(); i++)
            {
                mymodel.pdf_class[nodes[i]] = 1. / nodes.size();
                mymodel.som.set_node_activity(nodes[i], 1);
            }

            // Clear all non-node
            for (unsigned i = 0; i < mymodel.nr_classes; i++)
            {
                bool clear = true;
                for (unsigned j = 0; j < nodes.size(); j++)
                    if (i == nodes[j])
                        clear = false;

                if (clear)
                {
                    mymodel.pdf_class[i] = 0.;
                    mymodel.Iref[i] *= 0.;
                    mymodel.Igrad1[i].initZeros();
                    mymodel.Igrad2[i].initZeros();
                }
            }
        }

        // Low-pass filter the initial references
        if (ref_lowpass > ini_high && fn_ref != "None" && verb > 0)
            std::cout << " Low-pass filtering the references to " << ref_lowpass << " A (--ref_lowpass)" << std::endl;
        initialLowPassFilterReferences(fn_ref != "None" ? std::max(ini_high, ref_lowpass) : -1.);

        if (do_init_blobs && !explicit_init_blobs && mymodel.ref_dim == 2 &&
            (do_helical_refine || helical_tube_outer_diameter > 0.))
        {
            do_init_blobs = false;
            if (verb > 0)
                std::cout << " Note: disabling --init_blobs for helical 2D classification (use --init_blobs to override)." << std::endl;
        }
        if (do_init_blobs && !do_fix_classes && fn_ref == "None" && !(mydata.is_tomo || mymodel.data_dim == 3))
        {
            bool is_helical_segment =
                    (do_helical_refine) || ((mymodel.ref_dim == 2) && (helical_tube_outer_diameter > 0.));
            RFLOAT diameter = particle_diameter / mymodel.pixel_size;
            // --rect_mask_length: the diameter is the long axis of the elliptical mask; the
            // blobs spread over its short axis, so that they stay inside the box
            if (rectMaskAlongLength())
            {
                const MultidimArray<RFLOAT> &ref = mymodel.Iref[0];
                long int longest = XMIPP_MAX(XSIZE(ref), YSIZE(ref)), shortest = XMIPP_MIN(XSIZE(ref), YSIZE(ref));
                if (ref.getDim() == 3)
                {
                    longest = XMIPP_MAX(longest, ZSIZE(ref));
                    shortest = XMIPP_MIN(shortest, ZSIZE(ref));
                }
                diameter *= (RFLOAT)shortest / (RFLOAT)longest;
            }
            const char *env_st = getenv("RELION_STARTUP_THREADS");
            const int startup_threads = (env_st && std::string(env_st) == "0") ? 1 : nr_threads;
            for (unsigned i = 0; i < mymodel.nr_classes; i++)
            {
                if (mymodel.pdf_class[i] > 0. || !do_som)
                {
                    MultidimArray<RFLOAT> blobs_pos(mymodel.Iref[i]), blobs_neg(mymodel.Iref[i]);
                    if (mymodel.ref_dim == 2)
                    {
                        SomGraph::make_blobs_2d(
                                blobs_pos, mymodel.Iref[i], 40,
                                diameter, is_helical_segment, startup_threads);
                        SomGraph::make_blobs_2d(
                                blobs_neg, mymodel.Iref[i], 40,
                                diameter, is_helical_segment, startup_threads);
                    }
                    else
                    {
                        SomGraph::make_blobs_3d(
                                blobs_pos, mymodel.Iref[i], 40,
                                diameter, is_helical_segment, startup_threads);
                        SomGraph::make_blobs_3d(
                                blobs_neg, mymodel.Iref[i], 40,
                                diameter, is_helical_segment, startup_threads);
                    }
                    //Maintain standard deviation
                    RFLOAT std = SomGraph::std(mymodel.Iref[i]);
                    mymodel.Iref[i] = blobs_pos - blobs_neg / 2;
                    mymodel.Iref[i] *= std / SomGraph::std(mymodel.Iref[i]);
                }
            }

            initialLowPassFilterReferences();
            for (unsigned i = 0; i < mymodel.nr_classes; i++)
                softMaskOutsideMap(mymodel.Iref[i], diameter / 2., (RFLOAT) width_mask_edge, NULL, mymodel.isRect(), rectMaskAlongLength());
        }
    }
}

void MlOptimiser::calculateSumOfPowerSpectraAndAverageImage(MultidimArray<RFLOAT> &Mavg, bool myverb)
{

#ifdef DEBUG_INI
    std::cerr<<"MlOptimiser::calculateSumOfPowerSpectraAndAverageImage Entering"<<std::endl;
#endif

    // As pre relion-4.0, this is only done per optics group, and only for 1000 particles per optics group.
    // It is therefore no longer done in parallel over MPI
    int total_nr_particles_todo = minimum_nr_particles_sigma2_noise * mymodel.nr_optics_groups;
    int barstep;
    const bool fresh_fixed = do_fix_classes && fn_ref == "None" && iter == 0;

    // Check that we always have at least 5 particles per class if no references are provided
    if (fn_ref == "None" && !fresh_fixed) total_nr_particles_todo = XMIPP_MAX(mymodel.nr_classes*5, total_nr_particles_todo);

    if (myverb > 0)
    {
        std::cout << " Estimating initial noise spectra from at most " << total_nr_particles_todo << " particles " << std::endl;
        init_progress_bar(total_nr_particles_todo);
        barstep = XMIPP_MAX(1, total_nr_particles_todo / 60);
    }

    // Initialise Mavg
    if (mydata.is_3D)
    {
        Mavg.initZeros(mymodel.ori_size, mymodel.ori_size, mymodel.ori_size);
    }
    else
    {
        Mavg.initZeros(mymodel.imgY(), mymodel.imgX());
    }
    Mavg.setXmippOrigin();

    // Only open stacks once and then read multiple images
    fImageHandler hFile;
    FileName fn_open_stack="";

    long nr_particles_done = 0;
    std::vector<long> nr_particles_done_per_optics_group(mymodel.nr_optics_groups, 0);
    FileName fn_img, fn_stack;
    // For spectrum calculation: recycle the transformer (so do not call getSpectrum all the time)
    MultidimArray<Complex > Faux;
    FourierTransformer transformer;
    MetaDataTable MDimg;

    // Start reconstructions at ini_high or 0.07 digital frequencies....
    if (ini_high <= 0.)
    {
        wsum_model.current_size = 1./mymodel.getResolution(ROUND(0.07 * mymodel.ori_size));
    }
    else
    {
        wsum_model.current_size  = mymodel.getPixelFromResolution(1./ini_high);
        // A box of 0 or 1 pixels leaves the back-projector with r_max = 0, and its reconstruction then reads outside its arrays
        const int min_current_size = 2;
        if (wsum_model.current_size < min_current_size)
        {
            std::cerr << " WARNING: --ini_high " << ini_high << " A is lower than the resolution of the first Fourier shell of this box ("
                      << mymodel.ori_size * mymodel.pixel_size << " A); using the lowest resolution the initial reconstruction can handle." << std::endl;
            wsum_model.current_size = min_current_size;
        }
    }
    wsum_model.initZeros();

    auto report_norm_warning = [&](const FileName &fn, RFLOAT sum, RFLOAT sum2, bool is_helical_segment,
                                   RFLOAT cyl_radius_pix, RFLOAT psi_prior, RFLOAT tilt_prior, RFLOAT sphere_radius_pix)
    {
        std::cerr << " fn_img= " << fn << " bg_avg= " << sum << " bg_stddev= " << sum2 << std::flush;
        if (is_helical_segment)
            std::cerr << " tube_bg_radius= " << cyl_radius_pix << " psi_deg= " << psi_prior << " tilt_deg= " << tilt_prior << " (this is a particle from a helix)" << std::flush;
        else
            std::cerr << " bg_radius= " << sphere_radius_pix << std::flush;
        std::cerr << std::endl;
        std::cerr << "WARNING: It appears that these images have not been normalised to an average background value of 0 and a stddev value of 1. \n \
                            Note that the average and stddev values for the background are calculated: \n \
                            (1) for single particles: outside a circle with the particle diameter \n \
                            (2) for helical segments: outside a cylinder (tube) with the helical tube diameter \n \
                            You can use the relion_preprocess program to normalise your images \n \
                            If you are sure you have normalised the images correctly (also see the RELION Wiki), you can switch off this warning message using the --dont_check_norm command line option" <<std::endl;
        dont_raise_norm_error = true;
    };

    // Seed membership selection is independent of optics-group noise quotas.
    std::vector<char> seed_particle;
    if (fresh_fixed)
    {
        FixedClassSeedSelection selection(mymodel.nr_classes, random_seed);
        for (long int particle = 0; particle < mydata.numberOfParticles(); ++particle)
        {
            int class_number = 0;
            if (!mydata.MDimg.getValue(EMDL_PARTICLE_CLASS, class_number, particle))
                REPORT_ERROR("Missing rlnClassNumber during fresh fixed-class initialization");
            selection.add(mydata.particles[particle].name, particle, class_number);
        }
        seed_particle.assign(mydata.numberOfParticles(), false);
        for (long int particle : selection.takeIndices()) seed_particle[particle] = true;
    }
    bool is_done_all_optics_groups = false;

    // The particles that take part, in the order of the serial loop below. Reading each image, masking
    // it and taking its power spectrum is independent from particle to particle, so it is done by
    // all threads, a block of particles at a time; the sums are then added up in the serial order,
    // so that the result does not depend on the number of threads. Without a reference (2D classification,
    // initial model) the threads also prepare the transform and CTF that go into the starting references;
    // the random angles are drawn and the back-projections done in the serial order. (Threading this case
    // follows RELION-5 Neon, https://github.com/LabBMH/relion-5-neon.)
    bool parallel_done = false;
    {
        const bool build_refs = (fn_ref == "None");
        const char *env_st = getenv("RELION_STARTUP_THREADS");
        const bool threads_allowed = !(env_st && std::string(env_st) == "0");
        if (!mydata.is_tomo && !fresh_fixed && nr_threads > 1 && threads_allowed)
        {
            std::vector<long int> selected, selected_sorted;
            {
                std::vector<long> count_per_group(mymodel.nr_optics_groups, 0);
                for (long int part_id_sorted = 0; part_id_sorted < mydata.numberOfParticles(); part_id_sorted++)
                {
                    long int part_id = mydata.sorted_idx[part_id_sorted];
                    long int og = mydata.getOpticsGroup(part_id);
                    if (count_per_group[og] >= minimum_nr_particles_sigma2_noise) continue;
                    selected.push_back(part_id);
                    selected_sorted.push_back(part_id_sorted);
                    count_per_group[og]++;
                    bool all_full = true;
                    for (int i = 0; i < count_per_group.size(); i++)
                        if (count_per_group[i] < minimum_nr_particles_sigma2_noise) all_full = false;
                    if (all_full) break;
                }
            }

            struct NoiseJob
            {
                Image<RFLOAT> img;
                MultidimArray<RFLOAT> spectrum;
                RFLOAT psi = 0., tilt = 0., bg_sum = 0., bg_sum2 = 0.;
                bool check = false;
                FileName fn_img;
                // for the starting references
                MultidimArray<Complex> Fimg;
                MultidimArray<RFLOAT> Fctf;
                RFLOAT ewald_radius = -1.;
            };
            const int nt = XMIPP_MIN((long int)nr_threads, (long int)selected.size());
            const size_t block = XMIPP_MAX(nt * 4, 16);
            std::vector<NoiseJob> jobs(XMIPP_MIN(block, selected.size()));
            const int spectral_size = (mymodel.ori_size / 2) + 1;
            const bool check_norm_possible = !(mymodel.data_dim == 3) && verb > 0 && !dont_raise_norm_error;
            struct timeval t_start; gettimeofday(&t_start, NULL);

            // plans made by the worker threads are single-threaded; the main thread's setting comes back below
            relionFftwPlanThreads(1);
            std::vector<FourierTransformer> thread_transformers(nt);
            std::vector<OpenStacks> thread_stacks(nt);

            auto work = [&](int tid, size_t first, size_t count, std::atomic<size_t> &next)
            {
                MultidimArray<Complex> FauxT;
                size_t j;
                while ((j = next++) < count)
                {
                    NoiseJob &job = jobs[j];
                    const long int part_id = selected[first + j];
                    const long int optics_group = mydata.getOpticsGroup(part_id);
                    MetaDataTable MDrow = mydata.getMetaDataParticle(part_id);
                    Image<RFLOAT> &img = job.img;
                    job.fn_img = mydata.particles[part_id].name;
                    if (do_preread_images && do_parallel_disc_io)
                    {
                        img().reshape(mydata.particles[part_id].img);
                        FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(mydata.particles[part_id].img)
                        {
                            DIRECT_MULTIDIM_ELEM(img(), n) = (RFLOAT)DIRECT_MULTIDIM_ELEM(mydata.particles[part_id].img, n);
                        }
                    }
                    else
                    {
                        FileName fn_i, fn_s;
                        long int dump;
                        if (!mydata.getImageNameOnScratch(part_id, fn_i))
                            fn_i = mydata.particles[part_id].name;
                        else if (!do_parallel_disc_io)
                        {
                            fn_i.decompose(dump, fn_s);
                            if (!exists(fn_s)) MDrow.getValue(EMDL_IMAGE_NAME, fn_i);
                        }
                        fn_i.decompose(dump, fn_s);
                        img.readFromOpenFile(fn_i, thread_stacks[tid].get(fn_s), -1, false);
                        img().setXmippOrigin();
                        job.fn_img = fn_i;
                    }

                    RFLOAT my_pixel_size = mydata.getOpticsPixelSize(optics_group);
                    RFLOAT psi_prior = 0., tilt_prior = 0.;
                    bool is_helical_segment = (do_helical_refine) || ((mymodel.ref_dim == 2) && (helical_tube_outer_diameter > 0.));
                    if (is_helical_segment)
                    {
                        if (!MDrow.getValue(EMDL_ORIENT_PSI_PRIOR, psi_prior))
                        {
                            if (!MDrow.getValue(EMDL_ORIENT_PSI, psi_prior))
                                REPORT_ERROR("ml_optimiser.cpp::calculateSumOfPowerSpectraAndAverageImage: Psi priors of helical segments are missing!");
                        }
                        if (!MDrow.getValue(EMDL_ORIENT_TILT_PRIOR, tilt_prior))
                        {
                            if (!MDrow.getValue(EMDL_ORIENT_TILT, tilt_prior))
                                REPORT_ERROR("ml_optimiser.cpp::calculateSumOfPowerSpectraAndAverageImage: Tilt priors of helical segments are missing!");
                        }
                    }
                    job.psi = psi_prior;
                    job.tilt = tilt_prior;

                    job.check = check_norm_possible;
                    if (job.check)
                    {
                        RFLOAT cyl_radius_pix = helical_tube_outer_diameter / (2. * my_pixel_size);
                        RFLOAT bg_radius_pix = particle_diameter / (2. * my_pixel_size);
                        if (rectMaskAlongLength())   // as the serial loop below
                            bg_radius_pix *= (RFLOAT)XMIPP_MIN(XSIZE(img()), YSIZE(img())) / (RFLOAT)XMIPP_MAX(XSIZE(img()), YSIZE(img()));
                        calculateBackgroundAvgStddev(img, job.bg_sum, job.bg_sum2, (int)(ROUND(bg_radius_pix)), is_helical_segment,
                                                     cyl_radius_pix, tilt_prior, psi_prior, mymodel.isRect());
                    }

                    if (do_zero_mask)
                    {
                        if (is_helical_segment)
                            softMaskOutsideMapForHelix(img(), psi_prior, tilt_prior, (particle_diameter / (2. * my_pixel_size)),
                                    (helical_tube_outer_diameter / (2. * my_pixel_size)), width_mask_edge, NULL,
                                    rectMaskAlongLength(), helical_cylindrical_mask);   // as the serial loop below
                        else
                            softMaskOutsideMap(img(), particle_diameter / (2. * my_pixel_size), width_mask_edge, NULL, mymodel.isRect(), rectMaskAlongLength());
                    }

                    if (fabs(my_pixel_size - mymodel.pixel_size) > 0.0001)
                    {
                        int rescalesize = ROUND(XSIZE(img()) * (my_pixel_size/ mymodel.pixel_size));
                        rescalesize += rescalesize%2;
                        resizeMap(img(), rescalesize);
                    }
                    img().setXmippOrigin();
                    if (mymodel.isRect())
                    {
                        if (XSIZE(img()) != mymodel.imgX() || YSIZE(img()) != mymodel.imgY())
                            REPORT_ERROR("ERROR: particle image size differs from the rectangular box of the model.");
                    }
                    else if (fabs(XSIZE(img()) - mymodel.ori_size) > 0)
                    {
                        if (mymodel.data_dim == 2)
                            img().window(FIRST_XMIPP_INDEX(mymodel.ori_size), FIRST_XMIPP_INDEX(mymodel.ori_size),
                                         LAST_XMIPP_INDEX(mymodel.ori_size), LAST_XMIPP_INDEX(mymodel.ori_size));
                        else if (mymodel.data_dim == 3)
                            img().window(FIRST_XMIPP_INDEX(mymodel.ori_size), FIRST_XMIPP_INDEX(mymodel.ori_size), FIRST_XMIPP_INDEX(mymodel.ori_size),
                                         LAST_XMIPP_INDEX(mymodel.ori_size), LAST_XMIPP_INDEX(mymodel.ori_size), LAST_XMIPP_INDEX(mymodel.ori_size));
                    }

                    MultidimArray<RFLOAT> &ind_spectrum = job.spectrum, count;
                    ind_spectrum.initZeros(spectral_size);
                    count.initZeros(spectral_size);
                    thread_transformers[tid].FourierTransform(img(), FauxT, false);
                    if (mymodel.isRect())
                    {
                        FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM_RECT(FauxT)
                        {
                            long int idx = shellOf(kp, ip, jp);
                            if (idx < spectral_size)
                            {
                                ind_spectrum(idx) += norm(dAkij(FauxT, k, i, j));
                                count(idx) += 1.;
                            }
                        }
                    }
                    else
                    {
                        FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM(FauxT)
                        {
                            long int idx = ROUND(sqrt(kp*kp + ip*ip + jp*jp));
                            if (idx < spectral_size)
                            {
                                ind_spectrum(idx) += norm(dAkij(FauxT, k, i, j));
                                count(idx) += 1.;
                            }
                        }
                    }
                    ind_spectrum /= count;

                    if (build_refs)
                    {
                        windowFT(FauxT, job.Fimg, wsum_model.current_size);
                        CenterFFTbySign(job.Fimg);
                        job.Fctf.resize(job.Fimg);
                        job.Fctf.initConstant(1.);
                        if (do_ctf_correction && mymodel.data_dim != 3)
                        {
                            CTF ctf;
                            ctf.readByGroup(MDrow, &mydata.obsModel, 0);
                            ctf.getFftwImage(job.Fctf, mymodel.imgX(), mymodel.imgY(), mymodel.pixel_size,
                                             ctf_phase_flipped, only_flip_phases, intact_ctf_first_peak, true, do_ctf_padding);
                            if (do_ewald)
                            {
                                ctf.applyWeightEwaldSphereCurvature_noAniso(job.Fctf, mymodel.ori_size, mymodel.ori_size, mymodel.pixel_size, particle_diameter);
                                job.ewald_radius = wsum_model.current_size * mymodel.pixel_size / ctf.lambda;
                            }
                            FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(job.Fimg)
                            {
                                DIRECT_MULTIDIM_ELEM(job.Fimg, n) *= DIRECT_MULTIDIM_ELEM(job.Fctf, n);
                                DIRECT_MULTIDIM_ELEM(job.Fctf, n) *= DIRECT_MULTIDIM_ELEM(job.Fctf, n);
                            }
                        }
                    }
                }
            };

            // An error in a worker (an unreadable image, missing priors) is reported by the main thread
            std::exception_ptr worker_error;
            std::mutex worker_error_mutex;
            auto safe_work = [&](int tid, size_t first, size_t count, std::atomic<size_t> &next)
            {
                try { work(tid, first, count, next); }
                catch (...)
                {
                    next = count;
                    std::lock_guard<std::mutex> lock(worker_error_mutex);
                    if (!worker_error) worker_error = std::current_exception();
                }
            };

            for (size_t first = 0; first < selected.size(); first += jobs.size())
            {
                const size_t count = XMIPP_MIN(jobs.size(), selected.size() - first);
                std::atomic<size_t> next(0);
                std::vector<std::thread> workers;
                for (int t = 1; t < nt; t++)
                    workers.emplace_back(safe_work, t, first, count, std::ref(next));
                safe_work(0, first, count, next);
                for (auto &w : workers) w.join();
                if (worker_error) std::rethrow_exception(worker_error);

                // in the serial order
                for (size_t j = 0; j < count; j++)
                {
                    NoiseJob &job = jobs[j];
                    const long int part_id = selected[first + j];
                    const long int optics_group = mydata.getOpticsGroup(part_id);
                    if (job.check && !dont_raise_norm_error)
                    {
                        RFLOAT my_pixel_size = mydata.getOpticsPixelSize(optics_group);
                        if (ABS(job.bg_sum/job.bg_sum2) > 0.5 || job.bg_sum2 < 0.5 || job.bg_sum2 > 2.0)
                        {
                            bool is_helical_segment = (do_helical_refine) || ((mymodel.ref_dim == 2) && (helical_tube_outer_diameter > 0.));
                            report_norm_warning(job.fn_img, job.bg_sum, job.bg_sum2, is_helical_segment,
                                                helical_tube_outer_diameter / (2. * my_pixel_size), job.psi, job.tilt,
                                                particle_diameter / (2. * my_pixel_size));
                        }
                    }
                    wsum_model.sigma2_noise[optics_group] += job.spectrum;
                    wsum_model.sumw_group[optics_group] += 1.;
                    nr_particles_done++;
                    nr_particles_done_per_optics_group[optics_group]++;

                    if (build_refs)
                    {
                        // the same random numbers, in the same order, as the serial loop below
                        init_random_generator(random_seed + part_id);
                        const bool is_helical_segment = (do_helical_refine) || ((mymodel.ref_dim == 2) && (helical_tube_outer_diameter > 0.));
                        const RFLOAT rot = (mymodel.ref_dim == 2) ? 0. : rnd_unif() * 360.;
                        RFLOAT tilt = 0., psi = job.psi;
                        if (mymodel.ref_dim != 2) tilt = is_helical_segment ? job.tilt : rnd_unif() * 180.;
                        if (!is_helical_segment) psi = rnd_unif() * 360.;
                        Matrix2D<RFLOAT> A;
                        Euler_angles2matrix(rot, tilt, psi, A, false);
                        if (do_ewald && job.ewald_radius >= 0.) ewald_r_ewald_sphere = job.ewald_radius;
                        const int iclass = selected_sorted[first + j] % mymodel.nr_classes;
                        wsum_model.BPref[iclass].set2DFourierTransform(job.Fimg, A, &job.Fctf,
                                do_ewald ? ewald_r_ewald_sphere : -1., do_ewald ? !is_reverse : true);
                    }
                }
                // the average image: each pixel adds the particles in the serial order
                {
                    const long int npix = MULTIDIM_SIZE(Mavg);
                    const long int chunk = (npix + nt - 1) / nt;
                    auto add = [&](long int from, long int to)
                    {
                        for (size_t j = 0; j < count; j++)
                        {
                            const RFLOAT *src = MULTIDIM_ARRAY(jobs[j].img());
                            RFLOAT *dst = MULTIDIM_ARRAY(Mavg);
                            for (long int n = from; n < to; n++) dst[n] += src[n];
                        }
                    };
                    std::vector<std::thread> adders;
                    for (int t = 1; t < nt; t++)
                        adders.emplace_back(add, XMIPP_MIN(npix, t * chunk), XMIPP_MIN(npix, (t + 1) * chunk));
                    add(0, XMIPP_MIN(npix, chunk));
                    for (auto &a : adders) a.join();
                }
                if (myverb > 0) progress_bar(nr_particles_done);
                if (pipeline_control_check_abort_job()) break;
            }
            thread_transformers.clear();
            relionFftwPlanThreads(nr_threads);
            parallel_done = true;
            if (myverb > 0)
            {
                struct timeval t_end; gettimeofday(&t_end, NULL);
                std::cout << " The noise spectra of " << nr_particles_done << " particles were calculated with " << nt << " threads in "
                          << (t_end.tv_sec - t_start.tv_sec) + 1e-6 * (t_end.tv_usec - t_start.tv_usec)
                          << " s (RELION_STARTUP_THREADS=0 for one thread)." << std::endl;
            }
        }
    }
    for (long int part_id_sorted = 0; !parallel_done && part_id_sorted < mydata.numberOfParticles(); part_id_sorted++)
    {

        long int part_id = mydata.sorted_idx[part_id_sorted];
        long int optics_group = mydata.getOpticsGroup(part_id);

        const bool use_for_noise = nr_particles_done_per_optics_group[optics_group] < minimum_nr_particles_sigma2_noise;
        const bool use_for_seed = fresh_fixed && seed_particle[part_id];
        if (!use_for_noise && !use_for_seed) continue;

        // Extract the relevant MetaDataTable row from MDimg
        MDimg = mydata.getMetaDataParticle(part_id);

        // Read image from disc
        Image<RFLOAT> img;
        if (do_preread_images && do_parallel_disc_io)
        {
            img().reshape(mydata.particles[part_id].img);
            FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(mydata.particles[part_id].img)
            {
                DIRECT_MULTIDIM_ELEM(img(), n) = (RFLOAT)DIRECT_MULTIDIM_ELEM(mydata.particles[part_id].img, n);
            }
        }
        else
        {
            long int dump;
            if (!mydata.getImageNameOnScratch(part_id, fn_img))
            {
                fn_img = mydata.particles[part_id].name;
            }
            else if (!do_parallel_disc_io)
            {
                // When not doing parallel disk IO,
                // only those MPI processes running on the same node as the leader have scratch.
                fn_img.decompose(dump, fn_stack);
                if (!exists(fn_stack))
                    MDimg.getValue(EMDL_IMAGE_NAME, fn_img);
            }

            fn_img.decompose(dump, fn_stack);
            if (fn_stack != fn_open_stack)
            {
                hFile.openFile(fn_stack, WRITE_READONLY);
                fn_open_stack = fn_stack;
            }
            img.readFromOpenFile(fn_img, hFile, -1, false);
            img().setXmippOrigin();
        }

        MultidimArray<RFLOAT> wholestack;
        if (mydata.is_tomo) wholestack = img();

        for (int img_id = 0; img_id < mydata.numberOfImagesInParticle(part_id); img_id++)
        {

            // For 2D stacks in subtomogram averaging:
            if (mydata.is_tomo)
            {
                MultidimArray<RFLOAT> my_img;
                wholestack.getImage(img_id, my_img);
                img() = my_img;
            }

            RFLOAT my_pixel_size = mydata.getOpticsPixelSize(optics_group);
            int my_image_size = mydata.getOpticsNominalImageSize(optics_group);

            // May24,2015 - Shaoda & Sjors, Helical refinement
            RFLOAT psi_prior = 0., tilt_prior = 0.;
            bool is_helical_segment = (do_helical_refine) || ((mymodel.ref_dim == 2) && (helical_tube_outer_diameter > 0.));
            if (is_helical_segment)
            {
                if (!MDimg.getValue(EMDL_ORIENT_PSI_PRIOR, psi_prior))
                {
                    if (!MDimg.getValue(EMDL_ORIENT_PSI, psi_prior))
                        REPORT_ERROR("ml_optimiser.cpp::calculateSumOfPowerSpectraAndAverageImage: Psi priors of helical segments are missing!");
                }
                if (!MDimg.getValue(EMDL_ORIENT_TILT_PRIOR, tilt_prior))
                {
                    if (!MDimg.getValue(EMDL_ORIENT_TILT, tilt_prior))
                        REPORT_ERROR("ml_optimiser.cpp::calculateSumOfPowerSpectraAndAverageImage: Tilt priors of helical segments are missing!");
                }
            }

            // Check that the average in the noise area is approximately zero and the stddev is one
            if (!dont_raise_norm_error && !(mymodel.data_dim == 3 || mydata.is_tomo) && verb > 0)
            {
                // NEW METHOD
                RFLOAT sum, sum2, sphere_radius_pix, cyl_radius_pix;
                cyl_radius_pix = helical_tube_outer_diameter / (2. * my_pixel_size);
                sphere_radius_pix = particle_diameter / (2. * my_pixel_size);
                // For a rectangular image the background lies outside an ellipse whose radius
                // there is on the short side. With --rect_mask_length the ellipse of the mask has
                // its long semi-axis sphere_radius_pix, so its short one is shorter by the aspect ratio
                RFLOAT bg_radius_pix = sphere_radius_pix;
                if (rectMaskAlongLength())
                    bg_radius_pix *= (RFLOAT)XMIPP_MIN(XSIZE(img()), YSIZE(img())) / (RFLOAT)XMIPP_MAX(XSIZE(img()), YSIZE(img()));
                calculateBackgroundAvgStddev(img, sum, sum2, (int)(ROUND(bg_radius_pix)), is_helical_segment, cyl_radius_pix, tilt_prior, psi_prior, mymodel.isRect());

                // Average should be close to zero, i.e. max +/-50% of stddev...
                // Stddev should be close to one, i.e. larger than 0.5 and smaller than 2)
                if (ABS(sum/sum2) > 0.5 || sum2 < 0.5 || sum2 > 2.0)
                    report_norm_warning(fn_img, sum, sum2, is_helical_segment, cyl_radius_pix, psi_prior, tilt_prior, sphere_radius_pix);
            }


            // Apply a similar softMask as below (assume zero translations)
            if (do_zero_mask)
            {
                // May24,2015 - Shaoda & Sjors, Helical refinement
                if (is_helical_segment)
                {
                    softMaskOutsideMapForHelix(img(), psi_prior, tilt_prior, (particle_diameter / (2. * my_pixel_size)),
                            (helical_tube_outer_diameter / (2. * my_pixel_size)), width_mask_edge, NULL, rectMaskAlongLength(), helical_cylindrical_mask);
                }
                else
                {
                    softMaskOutsideMap(img(), particle_diameter / (2. * my_pixel_size), width_mask_edge, NULL, mymodel.isRect(), rectMaskAlongLength());
                }
            }

            // Keep track of the average image (only to correct power spectra, no longer for initial references!)

            // Rescale img() onto Mavg, as optics_groups may have different box sizes and pixel sizes...
            // a) rescale to same pixel size
            if (fabs(my_pixel_size - mymodel.pixel_size) > 0.0001)
            {
                int rescalesize = ROUND(XSIZE(img()) * (my_pixel_size/ mymodel.pixel_size));
                rescalesize += rescalesize%2; //make even in case it is not already
                resizeMap(img(), rescalesize);
            }
            // b) window to same box size
            img().setXmippOrigin();
            if (mymodel.isRect())
            {
                if (XSIZE(img()) != mymodel.imgX() || YSIZE(img()) != mymodel.imgY())
                    REPORT_ERROR("ERROR: particle image size differs from the rectangular box of the model.");
            }
            else if (fabs(XSIZE(img()) - mymodel.ori_size) > 0)
            {
                if (mymodel.data_dim == 2)
                {
                    img().window(FIRST_XMIPP_INDEX(mymodel.ori_size), FIRST_XMIPP_INDEX(mymodel.ori_size),
                                                  LAST_XMIPP_INDEX(mymodel.ori_size), LAST_XMIPP_INDEX(mymodel.ori_size));
                }
                else if (mymodel.data_dim == 3)
                {
                    img().window(FIRST_XMIPP_INDEX(mymodel.ori_size), FIRST_XMIPP_INDEX(mymodel.ori_size), FIRST_XMIPP_INDEX(mymodel.ori_size),
                                                  LAST_XMIPP_INDEX(mymodel.ori_size), LAST_XMIPP_INDEX(mymodel.ori_size), LAST_XMIPP_INDEX(mymodel.ori_size));
                }
            }
            if (use_for_noise) Mavg += img();

            // Calculate the power spectrum of this particle
            MultidimArray<RFLOAT> ind_spectrum, count;
            int spectral_size = (mymodel.ori_size / 2) + 1;
            ind_spectrum.initZeros(spectral_size);
            count.initZeros(spectral_size);
            // recycle the same transformer for all images
            transformer.FourierTransform(img(), Faux, false);

            if (mymodel.isRect())
            {
                FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM_RECT(Faux)
                {
                    long int idx = shellOf(kp, ip, jp);
                    if (idx < spectral_size)
                    {
                        ind_spectrum(idx) += norm(dAkij(Faux, k, i, j));
                        count(idx) += 1.;
                    }
                }
            }
            else
            {
                FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM(Faux)
                {
                    long int idx = ROUND(sqrt(kp*kp + ip*ip + jp*jp));
                    if (idx < spectral_size)
                    {
                        ind_spectrum(idx) += norm(dAkij(Faux, k, i, j));
                        count(idx) += 1.;
                    }
                }
            }
            ind_spectrum /= count;

            // Resize the power_class spectrum to the correct size and keep sum
            if (use_for_noise)
            {
                wsum_model.sigma2_noise[optics_group] += ind_spectrum;
                wsum_model.sumw_group[optics_group] += 1.;
            }

            if (fn_ref == "None" && (!fresh_fixed || use_for_seed))
            {

                MultidimArray<RFLOAT> Fctf, Fweight;
                MultidimArray<Complex > Fimg;

                // Make sure MPI and sequential behave exactly the same
                init_random_generator(random_seed + part_id);
                // Randomize the initial orientations for initial reference generation at this step....
                // TODO: this is not an even angular distribution....
                RFLOAT rot, tilt, psi;
                rot  = (mymodel.ref_dim == 2) ? 0. : rnd_unif() * 360.;
                if (is_helical_segment)
                {
                    tilt = (mymodel.ref_dim == 2) ? 0. : tilt_prior;
                    psi = psi_prior;
                }
                else
                {
                    tilt = (mymodel.ref_dim == 2) ? 0. : rnd_unif() * 180.;
                    psi  = rnd_unif() * 360.;
                }
                // SHWS 25Aug2022: make sure all classes have particles in them, their order has been randomised already
                int iclass  = part_id_sorted % mymodel.nr_classes;
                if (fresh_fixed)
                {
                    MDimg.getValue(EMDL_PARTICLE_CLASS, iclass);
                    --iclass;
                    // Independent from sampling and from upstream fitted poses.
                    if (!is_helical_segment) psi = fixedClassInitialPsi(mydata.particles[part_id].name, random_seed);
                }
                Matrix2D<RFLOAT> A;
                Euler_angles2matrix(rot, tilt, psi, A, false);

                if (mydata.is_tomo) A = mydata.getRotationMatrix(part_id, img_id) * A;

                // At this point anisotropic magnification shouldn't matter
                // Also: dont applyScaleDifference, as img() was rescaled to mymodel.ori_size and mymodel.pixel_size
                //A = mydata.obsModel.applyAnisoMag(A, optics_group);
                //A = mydata.obsModel.applyScaleDifference(A, optics_group, mymodel.ori_size, mymodel.pixel_size);
                // Construct initial references from random subsets
                windowFT(Faux, Fimg, wsum_model.current_size);
                CenterFFTbySign(Fimg);
                Fctf.resize(Fimg);
                Fctf.initConstant(1.);

                // Apply CTF if necessary (skip this for subtomograms!)
                if (do_ctf_correction && mymodel.data_dim != 3)
                {
                    CTF ctf;

                    if (mydata.is_tomo)
                    {
                        ctf.setValuesByGroup(
                                &mydata.obsModel, optics_group,
                                mydata.particles[part_id].images[img_id].defU,
                                mydata.particles[part_id].images[img_id].defV,
                                mydata.particles[part_id].images[img_id].defAngle,
                                mydata.particles[part_id].images[img_id].bfactor,
                                mydata.particles[part_id].images[img_id].scale,
                                mydata.particles[part_id].images[img_id].phase_shift,
                                mydata.particles[part_id].images[img_id].dose);
                    }
                    else
                    {
                        ctf.readByGroup(MDimg, &mydata.obsModel, 0); // This MDimg only contains one particle!
                    }

                    ctf.getFftwImage(Fctf, mymodel.imgX(), mymodel.imgY(), mymodel.pixel_size,
                                     ctf_phase_flipped, only_flip_phases, intact_ctf_first_peak, true, do_ctf_padding);

                    if (do_ewald)
                    {
                        ctf.applyWeightEwaldSphereCurvature_noAniso(Fctf, mymodel.ori_size, mymodel.ori_size, mymodel.pixel_size, particle_diameter);
                        ewald_r_ewald_sphere = wsum_model.current_size * mymodel.pixel_size / ctf.lambda;
                    }

                    FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Fimg)
                    {
                        DIRECT_MULTIDIM_ELEM(Fimg, n) *= DIRECT_MULTIDIM_ELEM(Fctf, n);
                        DIRECT_MULTIDIM_ELEM(Fctf, n) *= DIRECT_MULTIDIM_ELEM(Fctf, n);
                    }
                }

                wsum_model.BPref[iclass].set2DFourierTransform(Fimg, A, &Fctf, do_ewald ? ewald_r_ewald_sphere : -1., do_ewald ? !is_reverse : true);
            }

            // Keep track how many particles have been done
            if (use_for_noise)
            {
                nr_particles_done++;
                nr_particles_done_per_optics_group[optics_group]++;
            }

            // If we now reach a full optics_group, check whether all optics groups are full, and if so, exit)
            if (nr_particles_done_per_optics_group[optics_group] >= minimum_nr_particles_sigma2_noise)
            {
                is_done_all_optics_groups = true;
                for (int i = 0; i < nr_particles_done_per_optics_group.size(); i++)
                {
                    if (nr_particles_done_per_optics_group[i] < minimum_nr_particles_sigma2_noise) is_done_all_optics_groups = false;
                }
            }

        } // end loop img_id

        if (is_done_all_optics_groups && !fresh_fixed)
        {
            break;
        }

        if (fresh_fixed && pipeline_control_check_abort_job())
            REPORT_ERROR("Fresh fixed-class initialization aborted");
        if (myverb > 0 && use_for_noise && nr_particles_done % barstep == 0)
        {
            progress_bar(nr_particles_done);
            // Abort through the pipeline_control system
            if (pipeline_control_check_abort_job())
                break;
        }

    } // end loop part_id

    // Clean up the fftw object completely
    // This is something that needs to be done manually, as among multiple threads only one of them may actually do this
    transformer.cleanup();

    if (myverb > 0)
        progress_bar(total_nr_particles_todo);

#ifdef DEBUG_INI
    std::cerr<<"MlOptimiser::calculateSumOfPowerSpectraAndAverageImage Leaving"<<std::endl;
#endif

}

void MlOptimiser::setSigmaNoiseEstimatesAndSetAverageImage(MultidimArray<RFLOAT> &Mavg)
{

#ifdef DEBUG_INI
    std::cerr<<"MlOptimiser::setSigmaNoiseEstimatesAndSetAverageImage Entering"<<std::endl;
#endif


    // First calculate average image
    RFLOAT total_sum = 0.;
    for (int igroup = 0; igroup < mymodel.nr_optics_groups; igroup++)
        total_sum += wsum_model.sumw_group[igroup];

    Mavg /= total_sum;

    if (fn_ref == "None")
    {
        for (int iclass = 0; iclass < mymodel.nr_classes * mymodel.nr_bodies; iclass++)
        {

            if (do_fix_classes && mymodel.pdf_class[iclass] == 0.)
            {
                mymodel.Iref[iclass].initZeros();
                continue;
            }
            MultidimArray<RFLOAT> dummy;
            (wsum_model.BPref[iclass]).reconstruct(mymodel.Iref[iclass], gridding_nr_iter, false, dummy);
                        refs_are_ctf_corrected = true;
        }
    }

    // Calculate sigma2_noise estimates as average of power class spectra, and subtract power spectrum of the average image from that
    if (do_calculate_initial_sigma_noise)
    {
        // Calculate power spectrum of the average image
        MultidimArray<RFLOAT> spect;
        getSpectrum(Mavg, spect, POWER_SPECTRUM);
        spect /= 2.; // because of 2-dimensionality of the complex plane
        spect.resize(mymodel.sigma2_noise[0]);

        // Set noise spectra, once for each group
        for (int igroup = 0; igroup < wsum_model.nr_optics_groups; igroup++)
        {
            // Factor 2 because of 2-dimensionality of the complex plane
            if (wsum_model.sumw_group[igroup] > 0.)
            {
                //std::cerr << " igroup= " << igroup << " wsum_model.sigma2_noise[igroup].sum()= " << wsum_model.sigma2_noise[igroup].sum() << " wsum_model.sumw_group[igroup]= " << wsum_model.sumw_group[igroup] << std::endl;
                mymodel.sigma2_noise[igroup] = wsum_model.sigma2_noise[igroup] / ( 2. * wsum_model.sumw_group[igroup] );

                // Now subtract power spectrum of the average image from the average power spectrum of the individual images
                mymodel.sigma2_noise[igroup] -= spect;

                FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(spect)
                {
                    // Remove any negative sigma2_noise values: replace by positive neighbouring value
                    if (DIRECT_MULTIDIM_ELEM(mymodel.sigma2_noise[igroup], n) < 0. )
                    {
                        // First try the previous value
                        if (n - 1 >= 0 && DIRECT_MULTIDIM_ELEM(mymodel.sigma2_noise[igroup], n - 1) > 0.)
                        {
                            DIRECT_MULTIDIM_ELEM(mymodel.sigma2_noise[igroup], n) = DIRECT_MULTIDIM_ELEM(mymodel.sigma2_noise[igroup], n - 1);
                        }
                        else
                        {
                            bool is_positive = false;
                            int nn = n;
                            while (!is_positive)
                            {
                                nn++;
                                if (nn > XSIZE(mymodel.sigma2_noise[igroup]))
                                {
                                    std::cerr << " igroup= " << igroup << " n= " << n << " mymodel.sigma2_noise[igroup]= " << mymodel.sigma2_noise[igroup] << std::endl;
                                    REPORT_ERROR("BUG! cannot find positive values in sigma2_noise spectrum");
                                }
                                if (DIRECT_MULTIDIM_ELEM(mymodel.sigma2_noise[igroup], nn) > 0.)
                                {
                                    is_positive = true;
                                    DIRECT_MULTIDIM_ELEM(mymodel.sigma2_noise[igroup], n) = DIRECT_MULTIDIM_ELEM(mymodel.sigma2_noise[igroup], nn);
                                }
                            }
                        }
                    }
                }
            }
            else // no particles in this group...
            {
                mymodel.sigma2_noise[igroup].initZeros();
            }

        }
    }

#ifdef DEBUG_INI
    std::cerr<<"MlOptimiser::setSigmaNoiseEstimatesAndSetAverageImage Leaving"<<std::endl;
#endif

}

void MlOptimiser::initialLowPassFilterReferences(RFLOAT lowpass)
{
    if (lowpass <= 0.)
        lowpass = ini_high;
    if (lowpass > 0.)
    {

        // Make a soft (raised cosine) filter in Fourier space to prevent artefacts in real-space
        // The raised cosine goes through 0.5 at the filter frequency and has a width of width_mask_edge fourier pixels
        RFLOAT radius = mymodel.ori_size * mymodel.pixel_size / lowpass;
        radius -= WIDTH_FMASK_EDGE / 2.;
        RFLOAT radius_p = radius + WIDTH_FMASK_EDGE;
        FourierTransformer transformer;
        MultidimArray<Complex > Faux;
        for (int iclass = 0; iclass < mymodel.nr_classes; iclass++)
        {
            transformer.FourierTransform(mymodel.Iref[iclass], Faux);
            if (mymodel.isRect())
            {
                const RFLOAT fx = (RFLOAT)mymodel.ori_size / mymodel.boxX();
                const RFLOAT fy = (RFLOAT)mymodel.ori_size / mymodel.boxY();
                const RFLOAT fz = (mymodel.ref_dim == 3) ? (RFLOAT)mymodel.ori_size / mymodel.boxZ() : 1.;
                FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM_RECT(Faux)
                {
                    RFLOAT r = sqrt((RFLOAT)((kp*fz)*(kp*fz) + (ip*fy)*(ip*fy) + (jp*fx)*(jp*fx)));
                    if (r < radius)
                        continue;
                    else if (r > radius_p)
                        DIRECT_A3D_ELEM(Faux, k, i, j) = 0.;
                    else
                        DIRECT_A3D_ELEM(Faux, k, i, j) *= 0.5 - 0.5 * cos(PI * (radius_p - r) / WIDTH_FMASK_EDGE);
                }
            }
            else
            {
                // every element is independent of the others: over threads for large volumes
                const int nt = relionBulkThreads(MULTIDIM_SIZE(Faux));
                #pragma omp parallel for num_threads(nt) if(nt > 1)
                for (long int k = 0; k < ZSIZE(Faux); k++)
                {
                    const long int kp = (k < XSIZE(Faux)) ? k : k - ZSIZE(Faux);
                    for (long int i = 0; i < YSIZE(Faux); i++)
                    {
                        const long int ip = (i < XSIZE(Faux)) ? i : i - YSIZE(Faux);
                        for (long int j = 0; j < XSIZE(Faux); j++)
                        {
                            const long int jp = j;
                            RFLOAT r = sqrt((RFLOAT)(kp*kp + ip*ip + jp*jp));
                            if (r < radius)
                                continue;
                            else if (r > radius_p)
                                DIRECT_A3D_ELEM(Faux, k, i, j) = 0.;
                            else
                                DIRECT_A3D_ELEM(Faux, k, i, j) *= 0.5 - 0.5 * cos(PI * (radius_p - r) / WIDTH_FMASK_EDGE);
                        }
                    }
                }
            }
            transformer.inverseFourierTransform(Faux, mymodel.Iref[iclass]);
        }

    }

}

/** ========================== EM-Iteration  ================================= */

void MlOptimiser::iterateSetup()
{
    // Set up the thread task distributors for the particles and the orientations (will be resized later on)
    exp_ipart_ThreadTaskDistributor = new ThreadTaskDistributor(nr_threads, 1);

    omp_init_lock(&global_mutex);
    for (int i = 0; i < NR_CLASS_MUTEXES; i++)
        omp_init_lock(global_mutex2 + i);
}
void MlOptimiser::reportHelicalSymmetry()
{
    if (!do_helical_refine || mymodel.ref_dim != 3 || !helixreport::enabled() || mymodel.helical_twist.empty() || mymodel.helical_rise.empty())
        return;
    helixreport::Result r = helixreport::analyse(mydata.MDimg, [&](int optics_group) { return (double) mydata.getOpticsPixelSize(optics_group - 1); },
            mymodel.helical_twist[0], mymodel.helical_rise[0]);
    if (r.text.empty())
        return;
    std::cout << std::endl << r.text;
    std::ofstream(fn_out + "_helical_symmetry_report.txt") << r.text;
    std::ofstream(fn_out + "_helical_symmetry_filaments.csv") << helixreport::csv(r);
}

void MlOptimiser::iterateWrapUp()
{

    AsyncFileWriter::instance().wait();

    // delete barrier, threads and task distributors
    delete exp_ipart_ThreadTaskDistributor;

    omp_destroy_lock(&global_mutex);
    for (int i = 0; i < NR_CLASS_MUTEXES; i++)
        omp_destroy_lock(global_mutex2 + i);

    // Delete volatile space on scratch
    if (!keep_scratch)
        mydata.deleteDataOnScratch();

    relionFftwCleanupThreads();
}

void MlOptimiser::initialiseHelicalContext()
{
    if (mymodel.ref_dim != 2 || mydata.is_3D || mydata.is_tomo)
        REPORT_ERROR("ERROR: --helical_context and --helical_polarity are only implemented for 2D classification of helical segments");
    // measured on a 3-type mix: with VDAM the types came out wrong and the run took 5-10x longer (each mini-batch sees part of the filaments)
    if (do_helical_context && gradient_refine)
        REPORT_ERROR("ERROR: --helical_context needs the EM algorithm (it does not work with --grad)");
    // both turn the classes of the other segments of a filament into a prior: together they would count that evidence twice
    if (do_helical_context && filctx_opt.mode != filctx::OFF)
        REPORT_ERROR("ERROR: use either --helical_context or --filament_context chain/filament, not both (check RELION_FILAMENT_CONTEXT too)");
    // Auto-enable polarity tracking when helical context is run with bimodal psi searches
    if (!do_helical_polarity && !do_helical_polarity_off && do_helical_context &&
        do_bimodal_psi && mymodel.sigma2_psi > 0. && mymodel.orientational_prior_mode != NOPRIOR &&
        !do_skip_align && !do_skip_rotate)
    {
        const char *env_pol = getenv("RELION_HELICAL_POLARITY");
        const bool env_pol_off = (env_pol && env_pol[0] && (std::string(env_pol) == "0" || std::string(env_pol) == "off"));
        if (!env_pol_off)
            do_helical_polarity = true;
    }
    if (do_helical_polarity)
    {
        if (!do_bimodal_psi || mymodel.sigma2_psi <= 0. || mymodel.orientational_prior_mode == NOPRIOR)
            REPORT_ERROR("ERROR: --helical_polarity needs --bimodal_psi and --sigma_psi > 0");
        if (do_skip_align || do_skip_rotate)
            REPORT_ERROR("ERROR: --helical_polarity needs rotational searches");
        // both psi modes have to be searched on the GPU as well
        do_fix_gpu_bimodal_psi = true;
        helical_polarity_psi_prior.assign(mydata.numberOfParticles(), 0.);
    }
    long int nr_parts = mydata.numberOfParticles();
    helical_context_rows.resize(nr_parts);
    for (long int part_id = 0; part_id < nr_parts; part_id++)
        helical_context_rows[part_id] = mydata.particles[part_id].id;
    helical_context.verb = verb;
    helical_context.pol_class_weight.assign(mymodel.nr_classes, 1.f);
    if (mymodel.nr_classes >= 2)
    {
        helical_context_types_min = std::max(1, std::min(helical_context_types_min, mymodel.nr_classes));
        if (helical_context_types_max > 0)
            helical_context_types_max = std::max(1, std::min(helical_context_types_max, mymodel.nr_classes));
        helical_context.nr_types = std::max(1, std::min(helical_context.nr_types, mymodel.nr_classes));
    }
    RFLOAT diameter = (particle_diameter > 0.) ? particle_diameter : mymodel.ori_size * mymodel.pixel_size;
    if (helical_tube_outer_diameter > 0.)
        diameter = std::min(diameter, helical_tube_outer_diameter);
    helical_context.initialise(mydata.MDimg, helical_context_rows, mymodel.nr_classes, diameter);
    if (do_helical_track_smooth && mydata.MDimg.containsLabel(EMDL_IMAGE_COORD_X) && mydata.MDimg.containsLabel(EMDL_IMAGE_COORD_Y) &&
        !mydata.MDimg.containsLabel(EMDL_ORIENT_ORIGIN_X_PRIOR_ANGSTROM))
    {
        mydata.MDimg.addLabel(EMDL_ORIENT_ORIGIN_X_PRIOR_ANGSTROM);
        mydata.MDimg.addLabel(EMDL_ORIENT_ORIGIN_Y_PRIOR_ANGSTROM);
        FOR_ALL_OBJECTS_IN_METADATA_TABLE(mydata.MDimg)
        {
            mydata.MDimg.setValue(EMDL_ORIENT_ORIGIN_X_PRIOR_ANGSTROM, (RFLOAT)0.);
            mydata.MDimg.setValue(EMDL_ORIENT_ORIGIN_Y_PRIOR_ANGSTROM, (RFLOAT)0.);
        }
    }
}

void MlOptimiser::helicalContextStore(long int part_id, const std::vector<RFLOAT> &class_post)
{
    std::vector<RFLOAT> used(mymodel.nr_classes, 1.);
    for (int iclass = 0; iclass < mymodel.nr_classes; iclass++)
    {
        used[iclass] = helicalContextPrior(part_id, iclass) * helical2dClassFactor(part_id, iclass);
        if (do_skip_align || do_skip_rotate)
            used[iclass] *= mymodel.pdf_class[iclass];
        else if (mymodel.orientational_prior_mode == NOPRIOR && MULTIDIM_SIZE(mymodel.pdf_direction[iclass]) > 0)
            used[iclass] *= DIRECT_MULTIDIM_ELEM(mymodel.pdf_direction[iclass], 0);
    }
    helical_context.storePosterior(part_id, class_post, &used);
}

void MlOptimiser::helicalPolarityAdjustPsiPrior(long int part_id, RFLOAT prior_psi,
        const std::vector<int> &pointer_psi_nonzeroprior, std::vector<RFLOAT> &psi_prior)
{
    if (!do_helical_polarity)
        return;
    helical_polarity_psi_prior[part_id] = prior_psi;
    if (iter < helical_polarity_start_iter)
        return;
    RFLOAT f0 = helicalPolarityFactor(part_id, 0), f1 = helicalPolarityFactor(part_id, 1);
    for (size_t i = 0; i < psi_prior.size(); i++)
        psi_prior[i] *= (helicalPolarityMode(part_id, pointer_psi_nonzeroprior[i]) == 1) ? f1 : f0;
}

void MlOptimiser::helicalPolarityGaugeSigns(std::vector<int> &sc)
{
    long int nr_parts = helical_context_rows.size();
    int K = mymodel.nr_classes;
    long int F = helical_context.pol_members.size();
    std::vector<long int> seg_fil(nr_parts, -1);
    for (long int f = 0; f < F; f++)
        for (long int i : helical_context.pol_members[f])
            seg_fil[i] = f;

    // Measure each class's polar asymmetry weight [0.05, 1.0] and zero-mean low-passed tube template
    helical_context.pol_class_weight.assign(K, 1.f);
    const RFLOAT apix = mymodel.pixel_size;
    const RFLOAT tube_half_y = (helical_tube_outer_diameter > 0.) ? (0.55 * helical_tube_outer_diameter / apix) : 1e9;
    std::vector<std::vector<double> > img_normed(K);
    std::vector<int> ny_c(K, 0), nx_c(K, 0);
    for (int c = 0; c < K; c++)
    {
        if (c >= (int)mymodel.Iref.size() || MULTIDIM_SIZE(mymodel.Iref[c]) == 0 || mymodel.pdf_class[c] <= 0.)
            continue;
        MultidimArray<RFLOAT> fc = mymodel.Iref[c];
        if (YSIZE(fc) >= 8 && apix > 0.)
            lowPassFilterMap(fc, std::max((RFLOAT)12., (RFLOAT)(2.5 * apix)), apix);
        const int ny = YSIZE(fc), nx = XSIZE(fc);
        ny_c[c] = ny; nx_c[c] = nx;
        const double max_x = 0.45 * nx;
        double diff2 = 0., sum2 = 0., mean_v = 0.;
        long int cnt_v = 0;
        FOR_ALL_ELEMENTS_IN_ARRAY2D(fc)
        {
            if (fabs((double)i) > tube_half_y || fabs((double)j) > max_x) continue;
            if (-i < STARTINGY(fc) || -i > FINISHINGY(fc) || -j < STARTINGX(fc) || -j > FINISHINGX(fc)) continue;
            const double v = A2D_ELEM(fc, i, j);
            const double vr = A2D_ELEM(fc, -i, -j);
            diff2 += (v - vr) * (v - vr);
            sum2 += v * v + vr * vr;
            mean_v += v;
            cnt_v++;
        }
        const double asym = (sum2 > 1e-20) ? std::sqrt(diff2 / sum2) : 0.;
        helical_context.pol_class_weight[c] = (float)std::max(0.05, std::min(1.0, asym / 0.12));

        if (cnt_v > 0)
        {
            mean_v /= cnt_v;
            img_normed[c].assign((size_t)ny * nx, 0.);
            double n2 = 0.;
            FOR_ALL_ELEMENTS_IN_ARRAY2D(fc)
            {
                if (fabs((double)i) > tube_half_y || fabs((double)j) > max_x) continue;
                const int yi = i - STARTINGY(fc), xj = j - STARTINGX(fc);
                const double val = A2D_ELEM(fc, i, j) - mean_v;
                img_normed[c][(size_t)yi * nx + xj] = val;
                n2 += val * val;
            }
            const double nv = (n2 > 1e-20) ? std::sqrt(n2) : 1.;
            for (double &x : img_normed[c]) x /= nv;
        }
    }

    // B[c][f] = sum over the segments of filament f in class c of +-w_c
    std::vector<int> cls(nr_parts), flip(nr_parts);
    std::vector<double> B((size_t)K * F, 0.);
    std::vector<double> class_count(K, 0.);
    for (long int i = 0; i < nr_parts; i++)
    {
        RFLOAT psi, prior;
        mydata.MDimg.getValue(EMDL_PARTICLE_CLASS, cls[i], helical_context_rows[i]);
        mydata.MDimg.getValue(EMDL_ORIENT_PSI, psi, helical_context_rows[i]);
        mydata.MDimg.getValue(EMDL_ORIENT_PSI_PRIOR, prior, helical_context_rows[i]);
        cls[i]--;
        RFLOAT d = fmod(fabs(psi - prior), (RFLOAT)360.);
        flip[i] = ((d > 180.) ? 360. - d : d) > 90.;
        if (cls[i] >= 0 && cls[i] < K && seg_fil[i] >= 0)
            B[(size_t)cls[i] * F + seg_fil[i]] += (flip[i] ? -1. : 1.) * (double)helical_context.pol_class_weight[cls[i]];
        if (cls[i] >= 0 && cls[i] < K)
            class_count[cls[i]] += 1.;
    }

    // Similarity matrix M = B B^T + direct shift-maximizing low-pass correlation affinity on co-occurring classes
    std::vector<double> M((size_t)K * K, 0.);
    for (int a = 0; a < K; a++)
        for (int b = a; b < K; b++)
        {
            double s = 0., co = 0., co_mass = 0.;
            for (long int f = 0; f < F; f++)
            {
                const double ba = B[(size_t)a * F + f], bb = B[(size_t)b * F + f];
                s += ba * bb;
                if (ba != 0. && bb != 0.)
                {
                    co += 1.;
                    co_mass += std::min(std::fabs(ba), std::fabs(bb));
                }
            }
            if (a != b && co > 0. && !img_normed[a].empty() && !img_normed[b].empty() &&
                ny_c[a] == ny_c[b] && nx_c[a] == nx_c[b])
            {
                const int ny = ny_c[a], nx = nx_c[a];
                const int sx_max = std::min(nx / 4, std::max(1, (int)ROUND(30. / std::max(0.5, (double)apix))));
                const int sx_step = std::max(1, sx_max / 8);
                double best_same = -1., best_flip = -1.;
                for (int sx = -sx_max; sx <= sx_max; sx += sx_step)
                {
                    const int x0 = std::max(0, -sx), x1 = std::min(nx, nx - sx);
                    double ab_s = 0., aa_s = 0., bb_s = 0.;
                    double ab_f = 0., aa_f = 0., bb_f = 0.;
                    for (int y = 0; y < ny; y++)
                    {
                        const int yr = ny - 1 - y;
                        const double *ra = &img_normed[a][(size_t)y * nx];
                        const double *rbs = &img_normed[b][(size_t)y * nx];
                        const double *rbf = &img_normed[b][(size_t)yr * nx];
                        for (int x = x0; x < x1; x++)
                        {
                            const double va = ra[x];
                            if (va == 0.) continue;
                            const int xs = x + sx;
                            const double vs = rbs[xs];
                            if (vs != 0.) { ab_s += va * vs; aa_s += va * va; bb_s += vs * vs; }
                            const double vf = rbf[nx - 1 - xs];
                            if (vf != 0.) { ab_f += va * vf; aa_f += va * va; bb_f += vf * vf; }
                        }
                    }
                    if (aa_s > 0. && bb_s > 0.) best_same = std::max(best_same, ab_s / std::sqrt(aa_s * bb_s));
                    if (aa_f > 0. && bb_f > 0.) best_flip = std::max(best_flip, ab_f / std::sqrt(aa_f * bb_f));
                }
                if (best_same > -1. && best_flip > -1.)
                {
                    if (iter >= helical_polarity_start_iter)
                        s = 0.25 * s + 2.0 * co_mass * (best_same - best_flip);
                    else
                        s += 0.50 * std::sqrt(class_count[a] * class_count[b]) * (best_same - best_flip);
                }
            }
            M[(size_t)a * K + b] = M[(size_t)b * K + a] = s;
        }

    // Solve Z2 synchronisation per connected component of M
    sc.assign(K, 1);
    std::vector<char> vis(K, 0);
    for (int root = 0; root < K; root++)
    {
        if (vis[root] || class_count[root] <= 0.) { vis[root] = 1; continue; }
        std::vector<int> comp;
        std::vector<int> q(1, root);
        vis[root] = 1;
        for (size_t qi = 0; qi < q.size(); qi++)
        {
            const int a = q[qi];
            comp.push_back(a);
            for (int b = 0; b < K; b++)
                if (!vis[b] && class_count[b] > 0. && std::fabs(M[(size_t)a * K + b]) > 1e-6)
                {
                    vis[b] = 1;
                    q.push_back(b);
                }
        }
        const int m = (int)comp.size();
        std::vector<double> u(m), v(m);
        for (int ia = 0; ia < m; ia++) u[ia] = 1. + 0.01 * ia;
        for (int it = 0; it < 500; it++)
        {
            double norm = 0.;
            for (int ia = 0; ia < m; ia++)
            {
                v[ia] = 0.;
                for (int ib = 0; ib < m; ib++)
                    v[ia] += M[(size_t)comp[ia] * K + comp[ib]] * u[ib];
                norm += v[ia] * v[ia];
            }
            norm = std::sqrt(norm);
            if (norm <= 1e-12) break;
            for (int ia = 0; ia < m; ia++) u[ia] = v[ia] / norm;
        }
        for (int ia = 0; ia < m; ia++)
            sc[comp[ia]] = (u[ia] < 0.) ? -1 : 1;
        std::vector<int> tf(F, 1);
        for (int it = 0; it < 100; it++)
        {
            bool changed = false;
            for (long int f = 0; f < F; f++)
            {
                double x = 0.;
                for (int c : comp) x += B[(size_t)c * F + f] * sc[c];
                tf[f] = (x < 0.) ? -1 : 1;
            }
            for (int c : comp)
            {
                double x = 0.;
                for (long int f = 0; f < F; f++) x += B[(size_t)c * F + f] * tf[f];
                int sn = (x < 0.) ? -1 : (x > 0. ? 1 : sc[c]);
                if (sn != sc[c]) changed = true;
                sc[c] = sn;
            }
            if (!changed) break;
        }
        double mass_neg = 0., mass_all = 0.;
        for (int c : comp)
        {
            mass_all += class_count[c];
            if (sc[c] < 0) mass_neg += class_count[c];
        }
        if (mass_neg > 0.5 * mass_all)
            for (int c : comp) sc[c] = -sc[c];
    }
    if (iter > 4)
        for (int c = 0; c < K; c++)
            if (class_count[c] < 20.) sc[c] = 1;

    double before = 0., after = 0.;
    for (long int f = 0; f < F; f++)
    {
        double x0 = 0., x1 = 0.;
        for (int c = 0; c < K; c++)
        {
            x0 += B[(size_t)c * F + f];
            x1 += B[(size_t)c * F + f] * sc[c];
        }
        before += fabs(x0);
        after += fabs(x1);
    }
    helical_polarity_gauge_before = before / std::max(1L, nr_parts);
    helical_polarity_gauge_after = after / std::max(1L, nr_parts);
}

void MlOptimiser::helicalPolarityGaugeModel(const std::vector<int> &sc)
{
    // rotate the classes with sign -1 by 180 degrees
    for (int c = 0; c < mymodel.nr_classes; c++)
    {
        if (sc[c] > 0 || c >= mymodel.Iref.size() || MULTIDIM_SIZE(mymodel.Iref[c]) == 0)
            continue;
        MultidimArray<RFLOAT> &I = mymodel.Iref[c];
        MultidimArray<RFLOAT> R = I;
        FOR_ALL_ELEMENTS_IN_ARRAY2D(I)
        {
            if (-i >= STARTINGY(I) && -i <= FINISHINGY(I) && -j >= STARTINGX(I) && -j <= FINISHINGX(I))
                A2D_ELEM(R, i, j) = A2D_ELEM(I, -i, -j);
        }
        I = R;
        // gradient-descent momenta are Fourier transforms (origin at the centre): a rotation by 180 is a conjugation
        if (c < mymodel.Igrad1.size())
            FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(mymodel.Igrad1[c])
                DIRECT_MULTIDIM_ELEM(mymodel.Igrad1[c], n) = conj(DIRECT_MULTIDIM_ELEM(mymodel.Igrad1[c], n));
        if (c < mymodel.Igrad2.size())
            FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(mymodel.Igrad2[c])
                DIRECT_MULTIDIM_ELEM(mymodel.Igrad2[c], n) = conj(DIRECT_MULTIDIM_ELEM(mymodel.Igrad2[c], n));
    }
}

void MlOptimiser::helicalPolarityGaugeData(const std::vector<int> &sc)
{
    // the psi angles and polarity evidence of the segments in rotated classes
    long int nr_parts = helical_context_rows.size();
    int K = mymodel.nr_classes;
    int nr_rotated = 0;
    for (int c = 0; c < K; c++)
        nr_rotated += (sc[c] < 0);
    for (long int i = 0; i < nr_parts; i++)
    {
        int icls;
        mydata.MDimg.getValue(EMDL_PARTICLE_CLASS, icls, helical_context_rows[i]);
        icls--;
        if (icls < 0 || icls >= K || sc[icls] > 0)
            continue;
        RFLOAT psi;
        mydata.MDimg.getValue(EMDL_ORIENT_PSI, psi, helical_context_rows[i]);
        psi += 180.;
        if (psi > 180.)
            psi -= 360.;
        mydata.MDimg.setValue(EMDL_ORIENT_PSI, psi, helical_context_rows[i]);
        if (!std::isnan(helical_context.pol_llr[i]))
            helical_context.pol_llr[i] = -helical_context.pol_llr[i];
    }
    if (verb > 0)
        std::cout << " Filament polarity: rotated " << nr_rotated << " classes by 180 degrees; segments consistent with the polarity of their filament "
                  << ROUND(1000. * (0.5 + 0.5 * helical_polarity_gauge_before)) / 10. << "% -> " << ROUND(1000. * (0.5 + 0.5 * helical_polarity_gauge_after)) / 10. << "%" << std::endl;
}


void MlOptimiser::helicalPolarityGauge()
{
    std::vector<int> sc;
    helicalPolarityGaugeSigns(sc);
    helicalPolarityGaugeModel(sc);
    helicalPolarityGaugeData(sc);
}

void MlOptimiser::writeHelicalTypeFiles()
{
    FileName fn_root;
    fn_root.compose(fn_out + "_it", iter, "", 3);
    if (verb > 0)
        std::cout << " Filament context: files per helical type" << std::endl;
    HelicalContext::writeTypeFiles(fn_root, mydata.obsModel.opticsMdt, mydata.MDimg, helical_context.nr_types,
                                   fn_root + "_classes.mrcs", helical_context_class_min_frac, helical_context_class_min_segs, verb);
}

void MlOptimiser::updateHelicalPolarity()
{
    double t_start = omp_get_wtime();
    if (iter < helical_polarity_start_iter)
        helical_context.pol_prior_max = 0.50;
    else if (iter < helical_polarity_start_iter + 2)
        helical_context.pol_prior_max = 0.85;
    else if (iter < helical_polarity_start_iter + 5)
        helical_context.pol_prior_max = 0.95;
    else
        helical_context.pol_prior_max = 0.985;
    helical_context.updatePolarity();
    helical_context.writePolarityLabels(mydata.MDimg, helical_context_rows);
    if (verb > 0)
    {
        long int nr_fil = helical_context.pol_members.size();
        std::cout << " Filament polarity: " << helical_context.pol_nr_consistent << " of " << nr_fil
                  << " filaments without polarity switches (" << helical_context.pol_nr_switches << " switches in total); "
                  << ROUND(1000. * helical_context.pol_frac_flipped) / 10. << "% of the segments opposite to their picking direction" << std::endl;
        if (iter + 1 >= helical_polarity_start_iter)
            std::cout << " The filament polarity prior will be used in the next iteration" << std::endl;
        std::cout << " Filament polarity: update took " << omp_get_wtime() - t_start << " s" << std::endl;
    }
}

void MlOptimiser::updateHelicalContext()
{
    double t_start = omp_get_wtime();
    if (verb > 0)
        std::cout << " Updating the filament context ..." << std::endl;
    if (do_helical_track_smooth && iter < nr_iter)
        helical_context.smoothFilamentTracks(mydata.MDimg, helical_context_rows, mymodel.pixel_size,
                                             (offset_range_x > 0. ? (RFLOAT)offset_range_x : std::max((RFLOAT)12., (RFLOAT)(1.5 * sampling.offset_range * mymodel.pixel_size))), iter, &mydata.obsModel.opticsMdt);
    // Start the chain model again from the current classes (they keep changing between
    // iterations, and a model that is carried over drifts: it explains the changed classes by
    // type switches), unless asked to continue from the last one after the prior is in use
    if (!helical_context_warm || iter + 1 < helical_context_start_iter)
        helical_context.initialised_model = false;
    if (iter > helical_context.split_lock_until)
        helical_context.split_lock_owner.assign(mymodel.nr_classes, -1);
    helical_split_happened = false;
    long int nr_parts = helical_context_rows.size();
    std::vector<RFLOAT> psi(nr_parts), psi_prior(nr_parts);
    std::vector<int> cls(nr_parts);
    bool has_psi_prior = mydata.MDimg.containsLabel(EMDL_ORIENT_PSI_PRIOR);
    for (long int i = 0; i < nr_parts; i++)
    {
        mydata.MDimg.getValue(EMDL_ORIENT_PSI, psi[i], helical_context_rows[i]);
        psi_prior[i] = psi[i];
        if (has_psi_prior)
            mydata.MDimg.getValue(EMDL_ORIENT_PSI_PRIOR, psi_prior[i], helical_context_rows[i]);
        mydata.MDimg.getValue(EMDL_PARTICLE_CLASS, cls[i], helical_context_rows[i]);
        cls[i]--;
    }
    double t_read = omp_get_wtime();
    // Junk classes (no type, no type evidence; helixtypes::junkClasses): resolution worse than --sort_classes_junk x
    // the median, wider than 80% of the box (helical_class_diameter), or not continuing the helix along the filaments
    // (helixtypes::classContinuity: carbon edges, ice, blobs)
    {
        const int K = mymodel.nr_classes;
        mymodel.calculateTotalFourierCoverage();
        std::vector<RFLOAT> res(mymodel.estimated_resolution.begin(), mymodel.estimated_resolution.begin() + K), track(nr_parts);
        std::vector<long int> chain(nr_parts);
        std::vector<char> flipped(nr_parts);
        const bool use_smooth_pol = (do_helical_polarity && (long int)helical_context.pol_post.size() == nr_parts);
        for (long int i = 0; i < nr_parts; i++)
        {
            chain[i] = helical_context.seg_chain[i];
            track[i] = helical_context.seg_pos[i] * helical_context.step;
            flipped[i] = use_smooth_pol ? (helical_context.pol_post[i] > 0.5f) : (fabs(remainder(psi[i] - psi_prior[i], 360.)) > 90.);
        }
        std::string note;
        const std::vector<RFLOAT> cont = helixtypes::classContinuity(mymodel.Iref, mymodel.pixel_size, chain, track, cls, flipped, note, helical_tube_outer_diameter);
        helical_context.junk_class = helixtypes::junkClasses(res, helical_class_diameter, YSIZE(mymodel.Iref[0]) * mymodel.pixel_size,
                                                             sort_classes_junk > 0. ? sort_classes_junk : 1.5, cont, mymodel.pdf_class);
        std::vector<long int> cls_cnt(K, 0);
        for (long int i = 0; i < nr_parts; i++)
            if (cls[i] >= 0 && cls[i] < K)
                cls_cnt[cls[i]]++;
        const long int min_cls_segs = (nr_parts >= 2000) ? 5 : 1;
        for (int k = 0; k < K; k++)
            if (cls_cnt[k] < min_cls_segs)
                helical_context.junk_class[k] = 1;
        if (verb > 0)
        {
            int nj = 0, nc = 0;
            for (int k = 0; k < K; k++) nj += helical_context.junk_class[k], nc += (std::isfinite(cont[k]) && cont[k] < 0.6);
            std::cout << " Filament context: " << nj << " junk classes, " << nc << " below continuity 0.6 ("
                      << note << ")" << std::endl;
        }
    }
    double t_junk = omp_get_wtime();

    // Build view-equivalence class clustering for defocus/shift stability during typing
    helical_context.computeClassEquivalence(mymodel.Iref, mymodel.pixel_size, helical_tube_outer_diameter);

    // Number of types: select as soon as the context prior starts (and re-select over full range while classes sharpen)
    const bool auto_select = (helical_context_types_max > helical_context_types_min);
    int nr_good_classes = 0;
    for (int k = 0; k < mymodel.nr_classes; k++)
        if (helical_context.junk_class.empty() || !helical_context.junk_class[k])
            nr_good_classes++;
    const bool cont_wait_every = (continued_from_star && helical_context_types_selected &&
                                  (helical_context_types_every <= 0 ||
                                   iter - helical_context_types_last_iter < helical_context_types_every));
    const bool use_hier_final = (iter == nr_iter && auto_select && do_helical_context_hierarchical &&
                                 !cont_wait_every && nr_good_classes >= 2 &&
                                 (int)helical_context.filament_name.size() >= 20);
    if (auto_select && iter + 1 < helical_context_start_iter && !helical_context_types_selected)
    {
        helical_context.nr_types = 1;
        helical_context.initialised_model = false;
    }
    else if (!use_hier_final && auto_select && iter + 1 >= helical_context_start_iter)
    {
        int tmin = helical_context_types_min, tmax = helical_context_types_max;
        const int every = (helical_context.nr_types <= 1 && iter <= 12 && helical_context_types_every > 0)
                        ? std::min(2, helical_context_types_every) : helical_context_types_every;
        bool do_select = false;
        if (!helical_context_types_selected)
            do_select = true;
        else if (every > 0 && iter - helical_context_types_last_iter >= every)
        {
            do_select = true;
            if (iter > 12 && helical_context.nr_types >= 2)
            {
                tmin = std::max(tmin, helical_context.nr_types - 1);
                tmax = std::min(tmax, helical_context.nr_types + 2);
            }
        }
        if (do_select)
        {
            const int prev_ntypes = helical_context.nr_types;
            helical_context.selectNrTypes(tmin, tmax, 3, helical_context_types_tol, helical_context_types_agree, helical_context_types_selected);
            if (helical_context.nr_types != prev_ntypes)
                helical_context.split_lock_owner.assign(mymodel.nr_classes, -1);
            helical_context_types_selected = true;
            helical_context_types_last_iter = iter;
        }
    }

    if (!use_hier_final)
        helical_context.update();

    // Split chimeric multi-polymorph crossover classes before late convergence iterations
    helical_split_happened = false;
    const char *env_split = getenv("RELION_HELICAL_SPLIT_CHIMERIC");
    const bool allow_split = !(env_split && env_split[0] && std::string(env_split) == "0");
    if (allow_split && (iter == 8 || iter == 12 || iter == 16 || iter == 20) && iter + 4 <= nr_iter && helical_context.nr_types >= 2)
        splitChimericHelicalClasses();

    double t_update = omp_get_wtime();

    // Final iteration: surgical flicker filter -- fix disallowed type-mismatches and isolated 1-/2-step chain flickers
    const char *env_final = getenv("RELION_HELICAL_FINAL_SMOOTH");
    const bool allow_final_smooth = !(env_final && env_final[0] && std::string(env_final) == "0");
    auto runFinalSmooth = [&]()
    {
        const int K = mymodel.nr_classes, T = helical_context.nr_types;
        const std::vector<int> orig_cls = cls;
        auto is_junk_k = [&](int k) { return k < 0 || k >= K || (!helical_context.junk_class.empty() && helical_context.junk_class[k]); };
        auto is_allowed_tk = [&](int k, int t) {
            return !is_junk_k(k) && ((int)helical_context.class_allowed.size() != K * T || helical_context.class_allowed[(size_t)k * T + t]);
        };
        std::vector<int> fil_best_t(nr_parts, 0);
        for (long int i = 0; i < nr_parts; i++)
        {
            int bt = 0;
            if ((long int)helical_context.tpost.size() == nr_parts * (long int)T)
                for (int t = 1; t < T; t++)
                    if (helical_context.tpost[(size_t)i * T + t] > helical_context.tpost[(size_t)i * T + bt]) bt = t;
            fil_best_t[i] = bt;
        }
        long int nr_smoothed = 0;
        for (size_t c = 0; c < helical_context.chains.size(); c++)
        {
            const std::vector<long int> &grid = helical_context.chains[c];
            const size_t G = grid.size();
            for (size_t p = 0; p < G; p++)
            {
                const long int i = grid[p];
                if (i < 0 || is_junk_k(orig_cls[i])) continue;
                const int bt = fil_best_t[i];
                int new_k = orig_cls[i];
                if (!is_allowed_tk(orig_cls[i], bt))
                {
                    int best_k = -1;
                    float best_p = 0.f;
                    for (int k = 0; k < K; k++)
                    {
                        if (!is_allowed_tk(k, bt)) continue;
                        const float pv = helical_context.post[(size_t)i * K + k];
                        if (pv > best_p) { best_p = pv; best_k = k; }
                    }
                    if (best_k >= 0) new_k = best_k;
                }
                else if (p > 0 && p + 1 < G && grid[p - 1] >= 0 && grid[p + 1] >= 0 &&
                         orig_cls[grid[p - 1]] == orig_cls[grid[p + 1]] &&
                         orig_cls[grid[p - 1]] != orig_cls[i] && is_allowed_tk(orig_cls[grid[p - 1]], bt))
                {
                    new_k = orig_cls[grid[p - 1]];
                }
                else if (p > 0 && p + 2 < G && grid[p - 1] >= 0 && grid[p + 1] >= 0 && grid[p + 2] >= 0 &&
                         orig_cls[grid[p + 1]] == orig_cls[i] &&
                         orig_cls[grid[p - 1]] == orig_cls[grid[p + 2]] &&
                         orig_cls[grid[p - 1]] != orig_cls[i] && is_allowed_tk(orig_cls[grid[p - 1]], bt))
                {
                    new_k = orig_cls[grid[p - 1]];
                }
                else if (p >= 2 && p + 1 < G && grid[p - 2] >= 0 && grid[p - 1] >= 0 && grid[p + 1] >= 0 &&
                         orig_cls[grid[p - 1]] == orig_cls[i] &&
                         orig_cls[grid[p - 2]] == orig_cls[grid[p + 1]] &&
                         orig_cls[grid[p - 2]] != orig_cls[i] && is_allowed_tk(orig_cls[grid[p - 2]], bt))
                {
                    new_k = orig_cls[grid[p - 2]];
                }
                if (new_k != cls[i])
                {
                    cls[i] = new_k;
                    mydata.MDimg.setValue(EMDL_PARTICLE_CLASS, new_k + 1, helical_context_rows[i]);
                    nr_smoothed++;
                }
            }
        }
        if (verb > 0 && nr_smoothed > 0)
            std::cout << " Filament context: surgical final filter updated " << nr_smoothed << " segments" << std::endl;
    };
    if (use_hier_final)
    {
        const int eff_max = std::min(helical_context_types_max, mymodel.nr_classes);
        helical_context.runHierarchicalTyping(
            psi, psi_prior,
            helical_context_types_min,
            std::max(2, std::min(eff_max, 10)),
            eff_max, 20, 3,
            helical_context_types_tol,
            helical_context_types_agree,
            helical_context.use_twist_rate_split);
        helical_context_types_selected = true;
    }

    if (allow_final_smooth && iter == nr_iter && (long int)helical_context.post.size() == nr_parts * (long int)mymodel.nr_classes)
        runFinalSmooth();

    helical_context.fitPeriods(psi, psi_prior);
    if (iter + 1 >= helical_context_start_iter + 2 && iter < nr_iter)
        helical_context.applyPhaseRingPriors(psi, psi_prior);
    if (!use_hier_final && iter == nr_iter && helical_context_types_max > helical_context.nr_types)
    {
        const int prev_nt = helical_context.nr_types;
        if (helical_context.splitTypesByTwistRate(helical_context_types_max) > prev_nt)
        {
            if (allow_final_smooth && (long int)helical_context.post.size() == nr_parts * (long int)mymodel.nr_classes)
                runFinalSmooth();
            helical_context.fitPeriods(psi, psi_prior);
        }
    }
    double t_periods = omp_get_wtime();
    helical_context.writeLabels(mydata.MDimg, helical_context_rows, &cls);
    // Exclusive class-to-type ownership for model_classes (or majority fallback if class_owner empty)
    {
        const int K = mymodel.nr_classes, T = helical_context.nr_types;
        std::vector<long int> count((size_t)K * T, 0), total(K, 0);
        for (long int i = 0; i < nr_parts; i++)
            if (cls[i] >= 0 && cls[i] < K && helical_context.seg_type[i] >= 0 && helical_context.seg_type[i] < T)
                count[(size_t)cls[i] * T + helical_context.seg_type[i]]++, total[cls[i]]++;
        mymodel.helical_type_class.assign(K, 0);
        mymodel.helical_type_class_frac.assign(K, 0.);
        for (int k = 0; k < K; k++)
        {
            if (!helical_context.junk_class.empty() && helical_context.junk_class[k])
                continue;
            const int ow = (k < (int)helical_context.class_owner.size()) ? helical_context.class_owner[k] : -1;
            if (ow >= 0 && ow < T)
            {
                mymodel.helical_type_class[k] = ow + 1;
                mymodel.helical_type_class_frac[k] = (total[k] > 0) ? (RFLOAT)count[(size_t)k * T + ow] / total[k] : (RFLOAT)1.;
            }
            else
            {
                for (int t = 0; t < T; t++)
                    if (count[(size_t)k * T + t] > 0 && (mymodel.helical_type_class[k] == 0 || count[(size_t)k * T + t] > count[(size_t)k * T + mymodel.helical_type_class[k] - 1]))
                    {
                        mymodel.helical_type_class[k] = t + 1;
                        mymodel.helical_type_class_frac[k] = (RFLOAT)count[(size_t)k * T + t] / total[k];
                    }
            }
        }
    }
    helical_context.writeStar(fn_out + "_it" + integerToString(iter, 3) + "_filaments.star");
    double t_write = omp_get_wtime();

    if (verb > 0)
    {
        std::cout << " Filament context: " << helical_context.nr_types << " helical types, type switch every "
                  << ((helical_context.rho > 0.) ? (helical_context.step / helical_context.rho) : 1e12) << " A on average" << std::endl;
        for (int t = 0; t < helical_context.nr_types; t++)
            std::cout << "   type " << t + 1 << ": " << ROUND(helical_context.type_mass[t]) << " segments, "
                      << helical_context.type_nr_filaments[t] << " filaments, " << helical_context.type_nr_sections[t]
                      << " sections (mean " << helical_context.type_section_angst[t] << " A), period "
                      << helical_context.type_period[t] << " A (score " << helical_context.type_period_R[t] << ")" << std::endl;
        if (iter + 1 >= helical_context_start_iter)
            std::cout << " The filament context prior will be used in the next iteration" << std::endl;
        std::cout << " Filament context: update took " << omp_get_wtime() - t_start << " s (reading psi/classes " << t_read - t_start
                  << ", junk classes " << t_junk - t_read << ", chain model " << t_update - t_junk << ", periods " << t_periods - t_update
                  << ", labels and filament table " << t_write - t_periods << ")" << std::endl;
    }
}

void MlOptimiser::splitChimericHelicalClasses()
{
    const int K = mymodel.nr_classes, T = helical_context.nr_types;
    const long int N = helical_context.N;
    if (K < 4 || T < 2 || N <= 0 || (long int)helical_context.tpost.size() != N * T)
        return;

    // Tally soft filament-type segment counts per MAP-likelihood class k
    std::vector<double> M_kt((size_t)K * T, 0.), M_tot(K, 0.);
    for (long int i = 0; i < N; i++)
    {
        if (helical_context.seg_chain[i] < 0 || std::isnan(helical_context.loglik[i * K]))
            continue;
        int best_k = 0;
        for (int k = 1; k < K; k++)
            if (helical_context.loglik[i * K + k] > helical_context.loglik[i * K + best_k])
                best_k = k;
        if (!helical_context.junk_class.empty() && helical_context.junk_class[best_k])
            continue;
        for (int t = 0; t < T; t++)
        {
            const double w = helical_context.tpost[(size_t)i * T + t];
            M_kt[(size_t)best_k * T + t] += w;
            M_tot[best_k] += w;
        }
    }

    // Collect chimeric candidates ranked by secondary type occupancy + transverse broadening
    struct Cand { int k, t1, t2; double w1, w2, score; RFLOAT D_px, y_mid; };
    std::vector<Cand> cands;
    const RFLOAT apix = std::max((RFLOAT)1e-3, mymodel.pixel_size);
    for (int k = 0; k < K; k++)
    {
        if (M_tot[k] < 40.0) continue;
        int t1 = 0, t2 = 1;
        if (M_kt[(size_t)k * T + 1] > M_kt[(size_t)k * T + 0]) std::swap(t1, t2);
        for (int t = 2; t < T; t++)
        {
            const double v = M_kt[(size_t)k * T + t];
            if (v > M_kt[(size_t)k * T + t1]) { t2 = t1; t1 = t; }
            else if (v > M_kt[(size_t)k * T + t2]) { t2 = t; }
        }
        const double w1 = M_kt[(size_t)k * T + t1], w2 = M_kt[(size_t)k * T + t2];
        if (w2 >= 25.0 && w2 / M_tot[k] > 0.20)
        {
            const RFLOAT ref_d_px = (k < (int)helical_class_diameter.size() && helical_class_diameter[k] > 0.)
                ? (helical_class_diameter[k] / apix)
                : ((helical_tube_outer_diameter > 0.) ? (helical_tube_outer_diameter / apix) : (0.5 * (RFLOAT)YSIZE(mymodel.Iref[k])));
            const RFLOAT D_px = std::max((RFLOAT)4., ref_d_px);
            const RFLOAT half_D = 0.5 * D_px;
            const RFLOAT y_mid = (STARTINGY(mymodel.Iref[k]) == 0) ? (0.5 * (RFLOAT)YSIZE(mymodel.Iref[k])) : (RFLOAT)0.;
            double sum_e = 0., sum_y2e = 0.;
            FOR_ALL_ELEMENTS_IN_ARRAY2D(mymodel.Iref[k])
            {
                const RFLOAT yc = (RFLOAT)i - y_mid;
                if (std::fabs(yc) > half_D) continue;
                const double v = (double)A2D_ELEM(mymodel.Iref[k], i, j);
                const double e = v * v;
                sum_e += e;
                sum_y2e += (double)yc * (double)yc * e;
            }
            const double mix_bal = 4.0 * w1 * w2 / std::max(1e-6, (w1 + w2) * (w1 + w2));
            const double trans_var = (sum_e > 1e-12) ? std::min(2.0, sum_y2e / (sum_e * 0.25 * (double)half_D * (double)half_D)) : 0.0;
            const double bonus = 0.5 * mix_bal + 0.25 * trans_var;
            cands.push_back({k, t1, t2, w1, w2, w2 * (1.0 + bonus), D_px, y_mid});
        }
    }
    if (cands.empty()) return;
    std::sort(cands.begin(), cands.end(), [](const Cand &a, const Cand &b) { return a.score > b.score; });

    // Donor slots: unused classes first, then tiny (<2.5%) junk classes (keeping >= 1 active junk class),
    // then near-empty non-candidate micro-classes (<0.3% and <0.5% pdf_class)
    std::vector<int> donors;
    std::vector<char> used_donor(K, 0), is_cand(K, 0);
    for (const Cand &cd : cands) is_cand[cd.k] = 1;
    int junk_active = 0;
    for (int k = 0; k < K; k++)
        if (!helical_context.junk_class.empty() && helical_context.junk_class[k] && mymodel.pdf_class[k] > 1e-5)
            junk_active++;
    for (int k = 0; k < K; k++)
        if (mymodel.pdf_class[k] <= 1e-5 && k < (int)mymodel.Iref.size() && MULTIDIM_SIZE(mymodel.Iref[k]) > 0)
        {
            donors.push_back(k);
            used_donor[k] = 1;
        }
    std::vector<std::pair<RFLOAT, int> > small_junk;
    for (int k = 0; k < K; k++)
        if (!used_donor[k] && !is_cand[k] && !helical_context.junk_class.empty() && helical_context.junk_class[k] &&
            mymodel.pdf_class[k] < 0.025 && k < (int)mymodel.Iref.size() && MULTIDIM_SIZE(mymodel.Iref[k]) > 0)
            small_junk.push_back({mymodel.pdf_class[k], k});
    std::sort(small_junk.begin(), small_junk.end());
    for (size_t idx = 0; idx < small_junk.size() && junk_active > 1; idx++, junk_active--)
    {
        donors.push_back(small_junk[idx].second);
        used_donor[small_junk[idx].second] = 1;
    }
    const double empty_thresh = std::max(15.0, 0.003 * (double)N);
    std::vector<std::pair<RFLOAT, int> > near_empty;
    for (int k = 0; k < K; k++)
        if (!used_donor[k] && !is_cand[k] && M_tot[k] < empty_thresh && mymodel.pdf_class[k] < 0.005 &&
            k < (int)mymodel.Iref.size() && MULTIDIM_SIZE(mymodel.Iref[k]) > 0)
            near_empty.push_back({(RFLOAT)M_tot[k], k});
    std::sort(near_empty.begin(), near_empty.end());
    for (size_t idx = 0; idx < near_empty.size(); idx++)
    {
        donors.push_back(near_empty[idx].second);
        used_donor[near_empty[idx].second] = 1;
    }
    if (donors.size() < 2 && (int)helical_context.class_equiv.size() == K)
    {
        std::map<int, std::pair<RFLOAT, int> > equiv_best;
        std::map<int, int> equiv_count;
        for (int k = 0; k < K; k++)
        {
            if (!helical_context.junk_class.empty() && helical_context.junk_class[k]) continue;
            const int eq = helical_context.class_equiv[k];
            equiv_count[eq]++;
            auto it = equiv_best.find(eq);
            if (it == equiv_best.end() || mymodel.pdf_class[k] > it->second.first)
                equiv_best[eq] = {mymodel.pdf_class[k], k};
        }
        std::vector<std::pair<RFLOAT, int> > dup_minor;
        for (int k = 0; k < K; k++)
        {
            if (used_donor[k] || is_cand[k]) continue;
            if (!helical_context.junk_class.empty() && helical_context.junk_class[k]) continue;
            if (mymodel.pdf_class[k] >= (RFLOAT)(0.75 / K)) continue;
            const int eq = helical_context.class_equiv[k];
            if (equiv_count[eq] >= 2 && equiv_best[eq].second != k &&
                k < (int)mymodel.Iref.size() && MULTIDIM_SIZE(mymodel.Iref[k]) > 0)
                dup_minor.push_back({mymodel.pdf_class[k], k});
        }
        std::sort(dup_minor.begin(), dup_minor.end());
        for (size_t idx = 0; idx < dup_minor.size() && idx < 2; idx++)
        {
            donors.push_back(dup_minor[idx].second);
            used_donor[dup_minor[idx].second] = 1;
        }
    }
    if (donors.empty()) return;

    int splits = 0;
    const size_t max_splits = std::min((size_t)4, donors.size());
    struct SplitDone { int k, k_new, t1, t2; };
    std::vector<SplitDone> done_splits;
    for (size_t cidx = 0; cidx < cands.size() && (size_t)splits < max_splits; cidx++)
    {
        const Cand &cd = cands[cidx];
        const int k = cd.k, k_new = donors[splits];
        if (k == k_new) continue;
        if (MULTIDIM_SIZE(mymodel.Iref[k_new]) != MULTIDIM_SIZE(mymodel.Iref[k]))
            continue;

        // Deterministic transverse cosine mode inside the tube (2% RMS) so axial translations do not wash it out
        const RFLOAT D_px = cd.D_px;
        const RFLOAT half_D = 0.5 * D_px;
        const RFLOAT y_mid = cd.y_mid;
        double tube_sum2 = 0., cos2_sum = 0.;
        long int tube_n = 0;
        FOR_ALL_ELEMENTS_IN_ARRAY2D(mymodel.Iref[k])
        {
            const RFLOAT yc = (RFLOAT)i - y_mid;
            if (std::fabs(yc) > half_D) continue;
            const RFLOAT v = A2D_ELEM(mymodel.Iref[k], i, j);
            const RFLOAT c = std::cos(2.0 * PI * yc / D_px);
            tube_sum2 += (double)v * v;
            cos2_sum += (double)c * c;
            tube_n++;
        }
        const RFLOAT tube_rms = (tube_n > 0) ? (RFLOAT)std::sqrt(tube_sum2 / tube_n) : (RFLOAT)0.;
        const RFLOAT cos_rms = (tube_n > 0) ? (RFLOAT)std::sqrt(cos2_sum / tube_n) : (RFLOAT)1.;
        const RFLOAT amp = (cos_rms > 1e-12) ? (RFLOAT)(0.02 * tube_rms / cos_rms) : (RFLOAT)(0.02 * tube_rms);
        mymodel.Iref[k_new] = mymodel.Iref[k];
        FOR_ALL_ELEMENTS_IN_ARRAY2D(mymodel.Iref[k])
        {
            const RFLOAT yc = (RFLOAT)i - y_mid;
            if (std::fabs(yc) > half_D) continue;
            const RFLOAT eps = amp * (RFLOAT)std::cos(2.0 * PI * yc / D_px);
            A2D_ELEM(mymodel.Iref[k], i, j) += eps;
            A2D_ELEM(mymodel.Iref[k_new], i, j) -= eps;
        }
        const RFLOAT r1 = std::max((RFLOAT)0.2, std::min((RFLOAT)0.8, (RFLOAT)(cd.w1 / (cd.w1 + cd.w2))));
        const RFLOAT p_k = std::max((RFLOAT)1e-4, mymodel.pdf_class[k]);
        mymodel.pdf_class[k] = p_k * r1;
        mymodel.pdf_class[k_new] = p_k * (1. - r1);
        if (k < (int)mymodel.data_vs_prior_class.size() && k_new < (int)mymodel.data_vs_prior_class.size())
            mymodel.data_vs_prior_class[k_new] = mymodel.data_vs_prior_class[k];
        if (k < (int)mymodel.sigma2_class.size() && k_new < (int)mymodel.sigma2_class.size())
            mymodel.sigma2_class[k_new] = mymodel.sigma2_class[k];
        if (k < (int)mymodel.fourier_coverage_class.size() && k_new < (int)mymodel.fourier_coverage_class.size())
            mymodel.fourier_coverage_class[k_new] = mymodel.fourier_coverage_class[k];
        if (k < (int)mymodel.estimated_resolution.size() && k_new < (int)mymodel.estimated_resolution.size())
            mymodel.estimated_resolution[k_new] = mymodel.estimated_resolution[k];
        if (k < (int)helical_class_diameter.size() && k_new < (int)helical_class_diameter.size())
            helical_class_diameter[k_new] = helical_class_diameter[k];
        if (k < (int)mymodel.class_settings.outer_diameter.size() && k_new < (int)mymodel.class_settings.outer_diameter.size())
            mymodel.class_settings.outer_diameter[k_new] = mymodel.class_settings.outer_diameter[k];

        if ((int)helical_context.junk_class.size() == K) helical_context.junk_class[k_new] = 0;
        if ((int)helical_context.class_owner.size() == K)
        {
            helical_context.class_owner[k] = cd.t1;
            helical_context.class_owner[k_new] = cd.t2;
        }
        helical_context.split_lock_owner.resize(K, -1);
        helical_context.split_lock_owner[k] = cd.t1;
        helical_context.split_lock_owner[k_new] = cd.t2;
        helical_context.split_lock_until = iter + 4;
        if ((int)helical_context.class_allowed.size() == K * T)
        {
            for (int t = 0; t < T; t++)
            {
                helical_context.class_allowed[(size_t)k * T + t] = (t == cd.t1) ? 1 : 0;
                helical_context.class_allowed[(size_t)k_new * T + t] = (t == cd.t2) ? 1 : 0;
            }
        }
        // Copy segment emission evidence to k_new before update() so forward-backward does not read stale donor loglik
        if ((long int)helical_context.loglik.size() == N * (long int)K)
            for (long int i = 0; i < N; i++)
                helical_context.loglik[(size_t)i * K + k_new] = helical_context.loglik[(size_t)i * K + k];
        done_splits.push_back({k, k_new, cd.t1, cd.t2});
        helical_split_happened = true;
        splits++;
        if (verb > 0)
            std::cout << " Filament context: split chimeric class " << k + 1 << " into type " << cd.t1 + 1
                      << " (class " << k + 1 << ") and type " << cd.t2 + 1 << " (class " << k_new + 1
                      << "; raw counts " << ROUND(cd.w1) << " vs " << ROUND(cd.w2) << ")" << std::endl;
    }
    if (helical_split_happened)
    {
        helical_context.initialised_model = false;
        helical_context.update();
        // Route next E-step priors cleanly between k (t1) and k_new (t2) after update()
        if ((long int)helical_context.prior.size() == N * (long int)K &&
            (long int)helical_context.tpost.size() == N * (long int)T)
        {
            for (const SplitDone &sd : done_splits)
            {
                for (long int i = 0; i < N; i++)
                {
                    const float s1 = helical_context.tpost[(size_t)i * T + sd.t1];
                    const float s2 = helical_context.tpost[(size_t)i * T + sd.t2];
                    const float den = std::max(1e-6f, s1 + s2);
                    const float p_sum = helical_context.prior[(size_t)i * K + sd.k] + helical_context.prior[(size_t)i * K + sd.k_new];
                    helical_context.prior[(size_t)i * K + sd.k] = std::max((float)helical_context.prior_floor, p_sum * (s1 / den));
                    helical_context.prior[(size_t)i * K + sd.k_new] = std::max((float)helical_context.prior_floor, p_sum * (s2 / den));
                }
            }
        }
    }
}

// Cap on the significant coarse samples per particle. The VDAM gradient mode always caps it (as upstream
// does). RELION_AUTO_MAXSIG=1 applies the same cap, 100 per class, to 3D EM runs, where it only binds in the
// early iterations in which the posterior is nearly flat and tens of thousands of orientations "survive".
void MlOptimiser::selectMaximumSignificants(bool announce)
{
    static const bool auto_cap = [] { const char *e = getenv("RELION_AUTO_MAXSIG"); return e && *e && atoi(e) > 0; }();
    const char *reason = nullptr;
    if (maximum_significants_arg != -1)
        maximum_significants = maximum_significants_arg;
    else if (do_grad)
        maximum_significants = (mymodel.ref_dim == 2 ? 5 : 100) * mymodel.nr_classes;
    else if (auto_cap && mymodel.ref_dim == 3)
    {
        maximum_significants = 100 * mymodel.nr_classes;
        reason = "RELION_AUTO_MAXSIG=1: 100 per class, as in VDAM";
    }
    else
        maximum_significants = -1;

    static bool announced = false;
    if (announce && !announced && reason != nullptr && verb > 0)
    {
        announced = true;
        std::cout << " Maximum number of significant coarse samples per particle: " << maximum_significants
                  << " (" << reason << ")" << std::endl;
    }
}

void MlOptimiser::iterate()
{

    if (do_split_random_halves && debug_split_random_half == 0)
        REPORT_ERROR("ERROR: Cannot split data into random halves without using MPI! For debugging ONLY, use --debug_split_random_half 1 (or 2)");


    // launch threads etc
    iterateSetup();

    if (mymodel.ref_dim == 2 && (do_helical_context || do_helical_polarity || do_helical_track_smooth))
        initialiseHelicalContext();
    else if (mymodel.ref_dim == 3)
        initialiseHelical3DContext();


    // Update the current resolution and image sizes, and precalculate resolution pointers
    // The rest of the time this will be done after maximization and before writing output files,
    // so that current resolution is in the output files of the current iteration
    updateCurrentResolution();

    /*
    // If we're doing a restart from subsets, then do not increment the iteration number in the restart!
    if (subset > 0)
    {

        iter--;
        std::cerr << " iter= " << iter << std::endl;
    }
    */

    bool has_already_reached_convergence = false;
    for (iter = iter + 1; iter <= nr_iter; iter++)
    {
#ifdef DEBUG_HELICAL_ORIENTATIONAL_SEARCH
        // May18,2015 - Shaoda & Sjors, Helical refinement (orientational searches)
        std::cerr << std::endl << std::endl;
        std::cerr << "MlOptimiser::iterate()" << std::endl;
        std::cerr << "iter = " << iter << ", do_helical_refine == " << std::flush;
        if(do_helical_refine)
            std::cerr << "true" << std::flush;
        else
            std::cerr << "false" << std::flush;
        std::cerr << std::endl;
#endif


#ifdef TIMING
        timer.tic(TIMING_EXP);
#endif

        IT_MARK(0);
        if (gradient_refine && iter < 10) {
            nr_iter_wo_resol_gain = 0;
            nr_iter_wo_large_hidden_variable_changes = 0;
        }

        if (do_auto_refine)
        {
            // Check whether we have converged by now
            // If we have, set do_join_random_halves and do_use_all_data for the next iteration
            checkConvergence();
        }

        if (gradient_refine)
        {
            updateStepSize();
            updateTau2Fudge();
            do_grad = !(has_converged || iter > nr_iter - grad_em_iters) &&
                      !(do_firstiter_cc && iter == 1) &&
                      !grad_has_converged;
            int iter_next = iter + 1;
            do_grad_next_iter = !(has_converged || iter_next > nr_iter - grad_em_iters) &&
                                !(do_firstiter_cc && iter_next == 1) &&
                                !grad_has_converged;
            grad_pseudo_halfsets = do_grad;
        }

        selectMaximumSignificants(true);

        if(do_som)
        {
            if (do_generate_seeds && !do_firstiter_cc && iter == 1)
                is_som_iter = false;
            else
                is_som_iter = true;

            for (unsigned i = 0; i < mymodel.nr_classes; i ++)
                mymodel.pdf_class[i] = 0;

            std::vector<unsigned> nodes = mymodel.som.get_all_nodes();
            for (unsigned i = 0; i < nodes.size(); i ++)
                mymodel.pdf_class[nodes[i]] = 1./nodes.size();

            mymodel.som.set_connectivity(som_connectivity);

            wsum_model.som.clone_nodes(mymodel.som);
            wsum_model.som.reset_activities();
        }

        // Update subset_size
        updateSubsetSize();

        // Randomly take different subset of the particles each time we do a new "iteration" in SGD
        if (random_seed != 0)
        {
            mydata.randomiseParticlesOrder(random_seed+iter, do_split_random_halves,  subset_size);
        }
        else if (verb > 0)
        {
            std::cerr << " WARNING: skipping randomisation of particle order because random_seed equals zero..." << std::endl;
        }
        else if (do_grad)
            REPORT_ERROR("ERROR: Random seed must be set for gradient optimisation.");

        //if (grad_pseudo_halfsets)
        //	std::cerr << "DEBUG: doing pseudo gold standard" << std::endl;

        IT_MARK(1);
        startResourceMonitor();
        expectation();
        stopResourceMonitor();
        IT_MARK(7);


        // Sjors & Shaoda Apr 2015
        // This function does enforceHermitianSymmetry, applyHelicalSymmetry and applyPointGroupSymmetry sequentially.
        // First it enforces Hermitian symmetry to the back-projected Fourier 3D matrix.
        // Then helical symmetry is applied in Fourier space. It does rise and twist for all asymmetrical units in Fourier space.
        // Finally it applies point group symmetry (such as Cn, ...).
        // DEBUG
        if (verb > 0)
        {
            if ( (do_helical_refine) && (!ignore_helical_symmetry) )
            {
                if (mymodel.helical_nr_asu > 1)
                    std::cout << " Applying helical symmetry from the last iteration for all asymmetrical units in Fourier space..." << std::endl;
                if ( (iter > 1) && (do_helical_symmetry_local_refinement) )
                {
                    std::cout << " Refining helical symmetry in real space..." << std::endl;
                    std::cout << " Applying refined helical symmetry in real space..." << std::endl;
                }
                else
                    std::cout << " Applying helical symmetry from the last iteration in real space..." << std::endl;
            }
        }
        symmetriseReconstructions();
        IT_MARK(8);

#ifdef TIMING
        timer.toc(TIMING_EXP);
        timer.tic(TIMING_MAX);
#endif

        if (do_skip_maximization)
        {
            if (do_grad)
                write(DO_WRITE_SAMPLING, DO_WRITE_DATA, DO_WRITE_OPTIMISER, DO_WRITE_MODEL, 0);
            else // Only write data.star file and break from the iteration loop
                write(DONT_WRITE_SAMPLING, DO_WRITE_DATA, DONT_WRITE_OPTIMISER, DONT_WRITE_MODEL, 0);
            break;
        }

        maximization();
        IT_MARK(9);

#ifdef TIMING
        timer.toc(TIMING_MAX);
        timer.tic(TIMING_ITER_LOCALSYM);
#endif

        // Apply local symmetry according to a list of masks and their operators
        applyLocalSymmetryForEachRef();

#ifdef TIMING
        timer.toc(TIMING_ITER_LOCALSYM);
        timer.tic(TIMING_ITER_HELICALREFINE);
#endif
        // Shaoda Jul26,2015
        // Helical symmetry refinement and imposition of real space helical symmetry.
        if (do_helical_refine && mymodel.ref_dim == 3)
        {
            if (!ignore_helical_symmetry && !skip_realspace_helical_sym)
            {
                makeGoodHelixForEachRef();
            }

            if ( (!do_skip_align) && (!do_skip_rotate) )
            {
                updatePriorsForHelicalReconstruction(
                        mydata.MDimg,
                        helicalSigmaDistanceAngst(),
                        mymodel.helical_rise,
                        mymodel.helical_twist,
                        helical_nstart,
                        (mymodel.data_dim == 3 || mydata.is_tomo),
                        (do_auto_refine || do_auto_sampling),
                        mymodel.sigma2_rot,
                        mymodel.sigma2_tilt,
                        mymodel.sigma2_psi,
                        mymodel.sigma2_offset,
                        helical_keep_tilt_prior_fixed,
                        verb);
            }
        }

        // Skip center classes in the final stages of gradient descent steps
        if (do_center_classes && (!do_grad_next_iter || iter < grad_ini_iter + grad_inbetween_iter))
            centerClasses();

        // Align all classes to the largest class at the last iteration
        if (do_align_classes && mymodel.nr_classes > 1 && iter == nr_iter)
            alignClasses();

        // Directly use fn_out, without "_it" specifier, so unmasked refs will be overwritten at every iteration
        if (do_write_unmasked_refs)
            mymodel.write(fn_out+"_unmasked", sampling, false, true, true);

#ifdef TIMING
        timer.toc(TIMING_ITER_HELICALREFINE);
        timer.tic(TIMING_SOLVFLAT);
#endif
        // With --write_unmasked_maps: the maps as they are before the mask
        writeUnmaskedMaps(0);

        // Apply masks to the reference images
        // At the last iteration, do not mask the map for validation purposes
        if (do_auto_mask && do_solvent && !has_converged)
            calculateAutoMasks();
        if (do_solvent && !has_converged)
            solventFlatten();

#ifdef TIMING
        timer.toc(TIMING_SOLVFLAT);
        timer.tic(TIMING_UPDATERES);
#endif
        // Re-calculate the current resolution, do this before writing to get the correct values in the output files
        updateCurrentResolution();

        if (mymodel.ref_dim == 2)
        {
            if (do_helical_polarity)
            {
                helicalPolarityGauge();
                updateHelicalPolarity();
            }
            if (do_helical_context)
                updateHelicalContext();
            else if (do_helical_track_smooth)
                helical_context.smoothFilamentTracks(mydata.MDimg, helical_context_rows, mymodel.pixel_size,
                                                     (offset_range_x > 0. ? (RFLOAT)offset_range_x : std::max((RFLOAT)12., (RFLOAT)(1.5 * sampling.offset_range * mymodel.pixel_size))), iter, &mydata.obsModel.opticsMdt);
        }
        else if (mymodel.ref_dim == 3)
        {
            updateHelical3DContextAfterIter();
        }

        if (do_sort_classes && iter == nr_iter)
            sortClasses();

#ifdef TIMING
        timer.toc(TIMING_UPDATERES);
        timer.tic(TIMING_ITER_WRITE);
#endif
        IT_MARK(10);
        // Write output files
        write(DO_WRITE_SAMPLING, DO_WRITE_DATA, DO_WRITE_OPTIMISER, DO_WRITE_MODEL, 0);
        if (do_helical_context)
        {
            AsyncFileWriter::instance().wait();
            writeHelicalTypeFiles();
        }
        pruneOldIterations(iter);
        IT_MARK(11); IT_REPORT(); stagetimer::reportAndReset(iter);

#ifdef TIMING
        timer.toc(TIMING_ITER_WRITE);
#endif

#ifdef TIMING
        if (verb > 0)
            timer.printTimes(false);
#endif

        if (1. / mymodel.current_resolution < abort_at_resolution)
        {
            std::cout << "Current resolution " << 1. / mymodel.current_resolution << " exceeds --abort_at_resolution " << abort_at_resolution << std::endl;
            break;
        }

    } // end loop iters

    if (resrep::enabled() && resource_total_.wall > 0.)
    {
        resrep::finish(resource_total_);
        reportResources(std::vector<resrep::ProcessStats>(1, resource_total_), false);
        const std::string learned = rlaunch::learnFromRun(std::vector<resrep::ProcessStats>(1, resource_total_), false,
                mydata.numberOfParticles(), resource_nr_steps_);
        if (!learned.empty() && verb > 0)
            std::cout << learned << std::endl;
    }

    reportHelicalSymmetry();

    // delete threads etc
    iterateWrapUp();

}

// With a GPU the next iteration fills the host arrays of the projectors again from the
// device, and a fresh allocation costs about a third of a second of page faults per
// reference, so keep them when memory is plentiful (RELION_KEEP_PPREF=0 frees them).
bool MlOptimiser::keepProjectorHostData()
{
	if (!do_gpu)
		return false;
	if (const char *e = getenv("RELION_KEEP_PPREF"))
		if (atoi(e) == 0)
			return false;
	double need_kb = 0.;
	for (int iclass = 0; iclass < (int) mymodel.PPref.size(); iclass++)
		need_kb += mymodel.PPref[iclass].data.nzyxdimAlloc * sizeof(Complex) / 1024.;
	double avail_kb = 0.;
	if (FILE *f = fopen("/proc/meminfo", "r"))
	{
		char line[256];
		long kb;
		while (fgets(line, sizeof(line), f))
			if (sscanf(line, "MemAvailable: %ld kB", &kb) == 1)
				avail_kb = kb;
		fclose(f);
	}
	return avail_kb > 16. * need_kb;
}


void MlOptimiser::setupPrepAhead()
{
    if (!(do_gpu || do_cpu || do_sycl) || !gpuswitch::on("RELION_PREP_AHEAD") || mydata.is_tomo || mymodel.data_dim != 2)
    {
        ctf_memo_.reset();
        return;
    }
    if (!ctf_memo_)
    {
        // Cap: RELION_PREP_AHEAD_CTF_MB, else 256 MB, never more than 1/32 of the available memory
        size_t cap = (size_t)256 << 20;
        const char *e = getenv("RELION_PREP_AHEAD_CTF_MB");
        if (e != NULL && atof(e) > 0.) cap = (size_t)(atof(e) * 1048576.);
        else
        {
            std::ifstream mi("/proc/meminfo");
            std::string key, unit;
            size_t kb = 0;
            while (mi >> key >> kb >> unit)
                if (key == "MemAvailable:") { cap = std::min(cap, (kb << 10) / 32); break; }
            }
        ctf_memo_ = std::make_shared<CtfMemo>(cap, gpuswitch::mode("RELION_PREP_AHEAD") == 2);
    }
    if (getenv("RELION_ITER_TIMING") != NULL && ctf_memo_->hits() + ctf_memo_->misses() > 0)
        std::cerr << "PREP_AHEAD CTF memo before iteration " << iter << ": " << ctf_memo_->entries() << " images, "
                  << (ctf_memo_->bytes() >> 10) << " kB, hits " << ctf_memo_->hits() << ", misses " << ctf_memo_->misses()
                  << ", skipped (cap) " << ctf_memo_->skipped()
                  << (ctf_memo_->checking() ? ", check: " + std::to_string(ctf_memo_->checkedSame()) + " identical, " + std::to_string(ctf_memo_->checkedDifferent()) + " DIFFERENT" : std::string())
                  << std::endl;
    std::ostringstream sig;
    for (size_t i = 0; i < image_current_size.size(); i++) sig << image_current_size[i] << ",";
    ctf_memo_->beginIteration(sig.str());
}

std::string MlOptimiser::readingAdvice(double wait_percent)
{
    std::ostringstream o;
    o << " The E-step waited for particle images " << (int) (wait_percent + 0.5) << "% of the time, so reading them, not computing, sets the pace."
      << " More processes read in parallel (relion_launch chooses them for the node), --preread_images reads them into memory once"
      << " if they fit, and --scratch_dir copies them to a local disk.";
    if (mydata.particles.size() > 0)
    {
        long int imgno;
        FileName fn_stack;
        mydata.particles[0].name.decompose(imgno, fn_stack);
        if (vparticles::isVirtualStackFile(fn_stack))
            o << " These are virtual particles: they are computed from their micrographs unless their cache (RELION_VPARTICLE_CACHE,"
              << " by default Cache/virtual_particles in the project) has them, so check that it can be written (a warning says so if not).";
    }
    return o.str();
}

void MlOptimiser::expectation()
{

//#define DEBUG_EXP
#ifdef DEBUG_EXP
    std::cerr << "Entering expectation" << std::endl;
#endif

    // Allow parallel FFTW execution
    relionFftwPlanThreads(nr_threads);

    // Initialise some stuff
    // A. Update current size (may have been changed to ori_size in autoAdjustAngularSampling) and resolution pointers
    updateImageSizeAndResolutionPointers();
    setupPrepAhead();

    // B. Initialise Fouriertransform, set weights in wsum_model to zero, initialise AB-matrices for FFT-phase shifts, etc
    expectationSetup();
        IT_MARK(2);

#ifdef DEBUG_EXP
    std::cerr << "Expectation: done setup" << std::endl;
#endif

    // C. Calculate expected angular errors
    // Skip for maxCC
    // Skip if not doing alignment
    // During gradient refinement only do this every 10 iterations
    if (!((iter==1 && do_firstiter_cc) || do_always_cc) && !(do_skip_align && do_skip_rotate || do_only_sample_tilt) &&
        (do_auto_refine || !do_grad || iter % 10 == 0 || iter == nr_iter || iter <= 1))
    {
        // Set the exp_metadata (but not the exp_imagedata which is not needed for calculateExpectedAngularErrors)
        int n_trials_acc = (mymodel.ref_dim==3 && (mymodel.data_dim != 3 || mydata.is_tomo)) ? 100 : 10;
        n_trials_acc = XMIPP_MIN(n_trials_acc, mydata.numberOfParticles());
        // The trials are the first particles: in random order, not a few micrographs or filaments
        mydata.swapInRandomOrder();
        getMetaAndImageDataSubset(0, n_trials_acc-1, false);
        calculateExpectedAngularErrors(0, n_trials_acc-1);
        mydata.swapInRandomOrder();
    }

    applyCoarseEarly(verb > 0);

    // D. Update the angular sampling (all nodes except leader)
    if ( ( (do_auto_refine || do_auto_sampling) && iter > 1) ||
         ( mymodel.nr_classes > 1 && allow_coarser_samplings) )
    {

        // Only do this once every 10 iterations for gradient refinement
        if (!(do_grad && iter % 10 != 0))
        {
            updateAngularSampling();
        }
    }

    // E. Check whether everything fits into memory
    expectationSetupCheckMemory(verb);
        IT_MARK(3);


#ifdef DEBUG_EXP
    std::cerr << "Expectation: done setupCheckMemory" << std::endl;
#endif

#if defined _CUDA_ENABLED || _HIP_ENABLED
    /************************************************************************/
    //GPU memory setup

    if (do_gpu)
    {
        for (int i = 0; i < gpuDevices.size(); i ++)
        {
            MlDeviceBundle *b = new MlDeviceBundle(this);
            b->setDevice(gpuDevices[i]);
            b->keep_allocator = true; // not set for MPI jobs, where processes share GPUs
            b->setupFixedSizedObjects();
            accDataBundles.push_back((void*)b);
        }

        std::vector<unsigned> threadcountOnDevice(accDataBundles.size(),0);

        for (int i = 0; i < gpuOptimiserDeviceMap.size(); i ++)
        {
            std::stringstream didSs;
            didSs << "RRt" << i;
            MlOptimiserAccGPU *b = new MlOptimiserAccGPU(this, (MlDeviceBundle*) accDataBundles[gpuOptimiserDeviceMap[i]], didSs.str().c_str());
            b->resetData();
            gpuOptimisers.push_back((void*)b);
            threadcountOnDevice[gpuOptimiserDeviceMap[i]] ++;
        }

        int devCount;
        HANDLE_ERROR(accGPUGetDeviceCount(&devCount));
        HANDLE_ERROR(accGPUDeviceSynchronize());
        for (int i = 0; i < accDataBundles.size(); i ++)
        {
            if(((MlDeviceBundle*)accDataBundles[i])->device_id >= devCount || ((MlDeviceBundle*)accDataBundles[i])->device_id < 0 )
            {
                //std::cerr << " using device_id=" << ((MlDeviceBundle*)accDataBundles[i])->device_id << " (device no. " << ((MlDeviceBundle*)accDataBundles[i])->device_id+1 << ") which is not within the available device range" << devCount << std::endl;
                CRITICAL(ERR_GPUID);
            }
            else
                HANDLE_ERROR(accGPUSetDevice(((MlDeviceBundle*)accDataBundles[i])->device_id));
            
            size_t free, total, allocationSize;
            HANDLE_ERROR(accGPUMemGetInfo( &free, &total ));
            free += ((MlDeviceBundle*)accDataBundles[i])->retainedBytes(); // kept from the last iteration

            size_t required_free = requested_free_gpu_memory + GPU_THREAD_MEMORY_OVERHEAD_MB*1000*1000*threadcountOnDevice[i];

            if (free < required_free)
            {
                printf("WARNING: Ignoring required free GPU memory amount of %zu MB, due to space insufficiency.\n", required_free/1000000);
                allocationSize = (double)free *0.7;
            }
            else
                allocationSize = free - required_free;

            if (allocationSize < 200000000)
                printf("WARNING: The available space on the GPU after initialization (%zu MB) might be insufficient for the expectation step.\n", allocationSize/1000000);

#ifdef PRINT_GPU_MEM_INFO
            printf("INFO: Projector model size %dx%dx%d\n", (int)mymodel.PPref[0].data.xdim, (int)mymodel.PPref[0].data.ydim, (int)mymodel.PPref[0].data.zdim );
            printf("INFO: Free memory for Custom Allocator of device bundle %d is %d MB\n", i, (int) ( ((float)allocationSize)/1000000.0 ) );
#endif

            ((MlDeviceBundle*)accDataBundles[i])->setupTunableSizedObjects(allocationSize);
        }
    }
#endif
        IT_MARK(4);
#ifdef _SYCL_ENABLED
	if (do_sycl)
	{
		char* pEnvStream = std::getenv("relionSyclUseStream");
		std::string strStream = (pEnvStream == nullptr) ? "0" : pEnvStream;
		std::transform(strStream.begin(), strStream.end(), strStream.begin(), [](unsigned char c){return static_cast<char>(std::tolower(c));});
		const bool isStream = (strStream == "1" || strStream == "on") ? true : false;

		for (int i = 0; i < gpuDevices.size(); i++)
		{
			accDataBundles.push_back((void*)(new MlSyclDataBundle(syclDeviceList[gpuDevices[i]])));
			((MlSyclDataBundle*)accDataBundles[i])->setup(this);
		}

		for (int i = 0; i < gpuOptimiserDeviceMap.size(); i++)
		{
			MlOptimiserSYCL *b = new MlOptimiserSYCL(this, (MlSyclDataBundle*)(accDataBundles[gpuOptimiserDeviceMap[i]]), isStream, "sycl_optimiser");
			b->resetData();
			b->threadID = i;
			gpuOptimisers.push_back((void*)b);
		}
	}
#endif
#ifdef ALTCPU
    if (do_cpu)
    {
        unsigned nr_classes = mymodel.PPref.size();
        // Allocate Array of complex arrays for this class
        if (posix_memalign((void **)&mdlClassComplex, MEM_ALIGN, nr_classes * sizeof (std::complex<XFLOAT> *)))
            CRITICAL(RAMERR);

        // Set up XFLOAT complex array shared by all threads for each class
        for (int iclass = 0; iclass < nr_classes; iclass++)
        {
            int mdlX = mymodel.PPref[iclass].data.xdim;
            int mdlY = mymodel.PPref[iclass].data.ydim;
            int mdlZ = mymodel.PPref[iclass].data.zdim;
            size_t mdlXYZ;
            if(mdlZ == 0)
                mdlXYZ = (size_t)mdlX*(size_t)mdlY;
            else
                mdlXYZ = (size_t)mdlX*(size_t)mdlY*(size_t)mdlZ;

            try
            {
                mdlClassComplex[iclass] = new std::complex<XFLOAT>[mdlXYZ];
            }
            catch (std::bad_alloc& ba)
            {
                CRITICAL(RAMERR);
            }

            std::complex<XFLOAT> *pData = mdlClassComplex[iclass];

            // Copy results into complex number array
            for (size_t i = 0; i < mdlXYZ; i ++)
            {
                std::complex<XFLOAT> arrayval(
                    (XFLOAT) mymodel.PPref[iclass].data.data[i].real,
                    (XFLOAT) mymodel.PPref[iclass].data.data[i].imag
                );
                pData[i] = arrayval;
            }
        }

        MlDataBundle *b = new MlDataBundle();
        b->setup(this);
        accDataBundles.push_back((void*)b);
    }  // do_cpu
#endif // ALTCPU
    /************************************************************************/

    // Single-threaded FFTW execution for code inside parallel processing loop
    relionFftwPlanThreads(1);

    // Now perform real expectation over all particles
    // Use local parameters here, as also done in the same overloaded function in MlOptimiserMpi

    long int my_nr_particles = (subset_size > 0) ? subset_size : mydata.numberOfParticles();
    int barstep = XMIPP_MAX(1, my_nr_particles / 60);
    long int prev_barstep = 0;
    long int my_first_part_id = 0.;
    long int my_last_part_id = my_nr_particles - 1;
    long int nr_particles_done = 0;
    if (verb > 0)
    {
        if (do_grad)
        {
            std::cout << " Gradient optimisation iteration " << iter;
            if (!do_auto_refine)
                std::cout << " of " << nr_iter;
            if (my_nr_particles < mydata.numberOfParticles())
                std::cout << " with " << my_nr_particles << " particles";
            std::cout << " (Step size " << (float) ( (int) (grad_current_stepsize * 100 + .5) ) / 100 << ")";
        }
        else
        {
            std::cout << " Expectation iteration " << iter;
            if (!do_auto_refine)
                std::cout << " of " << nr_iter;
            if (my_nr_particles < mydata.numberOfParticles())
                std::cout << " (with " << my_nr_particles << " particles)";
        }
        std::cout << std::endl;
        init_progress_bar(my_nr_particles);
    }

    // SHWS10052021: reduce frequency of abort check 10-fold
    long int icheck= 0;

    // Background prefetching: read next pool's images while computing current pool
    bool use_prefetch = do_prefetch && do_parallel_disc_io && !do_preread_images && mymodel.data_dim != 3;
    if (verb > 0 && nr_particles_done == 0)
    {
        if (do_preread_images)
            std::cout << " Reading particles: pre-read all into memory." << std::endl;
        else if (fn_cache != "")
            std::cout << " Reading particles: from cache (prefetch=" << (use_prefetch ? "on" : "off") << ")." << std::endl;
        else if (fn_scratch != "")
            std::cout << " Reading particles: from scratch (prefetch=" << (use_prefetch ? "on" : "off") << ")." << std::endl;
        else
            std::cout << " Reading particles: from original locations (prefetch=" << (use_prefetch ? "on" : "off") << ")." << std::endl;
    }
    if (use_prefetch)
    {
        prefetch_global_last_ = my_last_part_id;
        // readers mostly wait on the disk, so up to 4 per thread (at most 32); each doubling is kept only if it helps
        int max_readers = XMIPP_MAX(nr_threads, XMIPP_MIN(32, 4 * nr_threads));
        if (const char *e = getenv("RELION_PREFETCH_THREADS")) // most reader threads per pool (1 = the old single reader)
            max_readers = XMIPP_MAX(1, atoi(e));
        prefetcher_ = new AsyncImagePrefetcher(&mydata, max_readers);
        prefetcher_->setReadAhead(my_last_part_id);   // this process takes its pools in order
        prefetch_start_ = std::chrono::steady_clock::now();
        long int first = my_first_part_id + nr_particles_done;
        long int last = XMIPP_MIN(my_last_part_id, first + nr_pool - 1);
        getMetaAndImageDataSubset(first, last, false);
        prefetcher_->startPrefetch(first, last);
    }

    while (nr_particles_done < my_nr_particles)
    {

#ifdef TIMING
        timer.tic(TIMING_EXP_METADATA);
#endif

        long int my_pool_first_part_id = my_first_part_id + nr_particles_done;
        long int my_pool_last_part_id = XMIPP_MIN(my_last_part_id, my_pool_first_part_id + nr_pool - 1);

        if (!use_prefetch)
        {
            // Get the metadata for these particles
            getMetaAndImageDataSubset(my_pool_first_part_id, my_pool_last_part_id, !do_parallel_disc_io);
        }

#ifdef TIMING
        timer.toc(TIMING_EXP_METADATA);
#endif

        // Abort through the pipeline_control system
        if (icheck%10 == 0)
        {
            if (pipeline_control_check_abort_job()) exit(RELION_EXIT_ABORTED);
        }
        icheck++;

        // perform the actual expectation step on several particles
        expectationSomeParticles(my_pool_first_part_id, my_pool_last_part_id);

#ifdef TIMING
        timer.tic(TIMING_EXP_CHANGES);
#endif

        // Also monitor the changes in the optimal orientations and classes
        monitorHiddenVariableChanges(my_pool_first_part_id, my_pool_last_part_id);

#ifdef TIMING
        timer.toc(TIMING_EXP_CHANGES);
        timer.tic(TIMING_EXP_METADATA);
#endif

        // Set the metadata for these particles
        setMetaDataSubset(my_pool_first_part_id, my_pool_last_part_id);

#ifdef TIMING
        timer.toc(TIMING_EXP_METADATA);
#endif

        nr_particles_done += my_pool_last_part_id - my_pool_first_part_id + 1;

        // In prefetch mode, set up metadata for the next pool now (it was skipped at loop top)
        if (use_prefetch && nr_particles_done < my_nr_particles)
        {
            long int next_first = my_first_part_id + nr_particles_done;
            long int next_last = XMIPP_MIN(my_last_part_id, next_first + nr_pool - 1);
            getMetaAndImageDataSubset(next_first, next_last, false);
        }

        if (verb > 0 && nr_particles_done - prev_barstep > barstep)
        {
            prev_barstep = nr_particles_done;
            progress_bar(nr_particles_done);
        }

    }

    if (use_prefetch)
    {
        if (verb > 0 && prefetcher_->nrPools() > 0)
        {
            long int np = prefetcher_->nrPools();
            std::cout << " Image prefetch: " << np << " pools of " << nr_pool << " images, read in "
                      << prefetcher_->poolReadTimeUs() / 1.e6 / np << " s each on average; the E-step waited "
                      << prefetcher_->waitTimeUs() / 1.e6 << " s in total, " << prefetcher_->nrLatePools()
                      << " pools were late; " << prefetcher_->readers() << " threads read a pool (RELION_PREFETCH_THREADS caps them), up to "
                      << prefetcher_->depth() << " pools were read ahead (RELION_PREFETCH_DEPTH fixes it; --no_prefetch turns the prefetcher off)." << std::endl;
            if (!prefetcher_->warmReport().empty())
                std::cout << " " << prefetcher_->warmReport() << std::endl;
            const double estep = std::chrono::duration<double>(std::chrono::steady_clock::now() - prefetch_start_).count();
            if (estep > 60. && prefetcher_->waitTimeUs() / 1.e6 > 0.3 * estep)
                std::cout << readingAdvice(100. * prefetcher_->waitTimeUs() / 1.e6 / estep) << std::endl;
        }
        delete prefetcher_;
        prefetcher_ = NULL;
    }

    if (verb > 0)
        progress_bar(my_nr_particles);
    IT_MARK(5);

    updateFilamentContext();

    // If requested, enforce that all segments from the same filament have the same class
    enforceFilamentConsistency();

#if defined _CUDA_ENABLED || defined _HIP_ENABLED
    if (do_gpu)
    {
        for (int i = 0; i < accDataBundles.size(); i ++)
        {
            MlDeviceBundle* b = ((MlDeviceBundle*)accDataBundles[i]);
            b->syncAllBackprojects();
#ifdef _CUDA_ENABLED
            b->flushBackprojectAccumulator();
#endif
            waitForWsumZeroing();

            for (int j = 0; j < b->projectors.size(); j++)
                b->projectors[j].clear();

            // Classes are independent (own stream, own wsum_model.BPref[j]): stream through pooled pinned staging buffers
            const int nbp = b->backprojectors.size();
            size_t total_vox = 0;
            for (int j = 0; j < nbp; j++)
                total_vox += b->backprojectors[j].mdlXYZ;
            const int nt_post = (nbp > 1 && total_vox >= 262144) ? std::max(1, std::min(nr_threads, nbp)) : 1;
            const int nt_inner = (nt_post == 1) ? std::max(1, nr_threads) : 1;
            #pragma omp parallel for schedule(dynamic, 1) num_threads(nt_post) if(nt_post > 1)
            for (int j = 0; j < nbp; j++)
            {
                if (nt_post > 1) b->bindThreadToDevice();
                b->backprojectors[j].addMdlDataToHost(
                        wsum_model.BPref[j].data.data,
                        wsum_model.BPref[j].weight.data,
                        nt_inner);
                b->backprojectors[j].clear();
            }

            for (int j = 0; j < b->coarseProjectionPlans.size(); j++)
                b->coarseProjectionPlans[j].clear();
        }

        for (int i = 0; i < gpuOptimisers.size(); i ++)
            delete (MlOptimiserAccGPU*) gpuOptimisers[i];

        gpuOptimisers.clear();


        for (int i = 0; i < accDataBundles.size(); i ++)
        {

            ((MlDeviceBundle*)accDataBundles[i])->allocator->syncReadyEvents();
            ((MlDeviceBundle*)accDataBundles[i])->allocator->freeReadyAllocs();

#if defined DEBUG_CUDA || defined DEBUG_HIP
            if (((MlDeviceBundle*) accDataBundles[i])->allocator->getNumberOfAllocs() != 0)
            {
                printf("DEBUG_ERROR: Non-zero allocation count encountered in custom allocator between iterations.\n");
                ((MlDeviceBundle*) accDataBundles[i])->allocator->printState();
                fflush(stdout);
                CRITICAL(ERR_CANZ);
            }

#endif
        }

        for (int i = 0; i < accDataBundles.size(); i ++)
            delete (MlDeviceBundle*) accDataBundles[i];

        accDataBundles.clear();
    }
#endif
        IT_MARK(6);
#ifdef _SYCL_ENABLED
	if (do_sycl)
	{
		for (int i = 0; i < accDataBundles.size(); i++)
		{
			MlSyclDataBundle *b = (MlSyclDataBundle*)accDataBundles[i];
			b->syncAllBackprojects();

			for (int j = 0; j < b->backprojectors.size(); j++)
			{
				unsigned long s = wsum_model.BPref[j].data.nzyxdim;
				deviceStream_t stream = b->backprojectors[j].stream;
				XFLOAT *reals = (XFLOAT*)(stream->syclMalloc(s * sizeof(XFLOAT), syclMallocType::host));
				XFLOAT *imags = (XFLOAT*)(stream->syclMalloc(s * sizeof(XFLOAT), syclMallocType::host));
				XFLOAT *weights = (XFLOAT*)(stream->syclMalloc(s * sizeof(XFLOAT), syclMallocType::host));

				b->backprojectors[j].getMdlData(reals, imags, weights);

				for (unsigned long n = 0; n < s; n++)
				{
					wsum_model.BPref[j].data.data[n].real += (RFLOAT) reals[n];
					wsum_model.BPref[j].data.data[n].imag += (RFLOAT) imags[n];
					wsum_model.BPref[j].weight.data[n] += (RFLOAT) weights[n];
				}

				stream->syclFree(reals);
				stream->syclFree(imags);
				stream->syclFree(weights);

				b->backprojectors[j].clear();
			}

			for (int j = 0; j < b->projectors.size(); j++)
				b->projectors[j].clear();

			for (int j = 0; j < b->coarseProjectionPlans.size(); j++)
				b->coarseProjectionPlans[j].clear();
		}

		for (int i = 0; i < gpuOptimisers.size(); i++)
			delete (MlOptimiserSYCL*)gpuOptimisers[i];

		gpuOptimisers.clear();

		for (int i = 0; i < accDataBundles.size(); i++)
			delete (MlSyclDataBundle*)accDataBundles[i];

		accDataBundles.clear();
	}
#endif
#ifdef ALTCPU
    if (do_cpu)
    {
        MlDataBundle* b = (MlDataBundle*) accDataBundles[0];

        for (int j = 0; j < b->backprojectors.size(); j++)
        {
            unsigned long s = wsum_model.BPref[j].data.nzyxdim;
            XFLOAT *reals = NULL;
            XFLOAT *imags = NULL;
            XFLOAT *weights = NULL;

            b->backprojectors[j].getMdlDataPtrs(reals, imags, weights);

            for (unsigned long n = 0; n < s; n++)
            {
                wsum_model.BPref[j].data.data[n].real += (RFLOAT) reals[n];
                wsum_model.BPref[j].data.data[n].imag += (RFLOAT) imags[n];
                wsum_model.BPref[j].weight.data[n] += (RFLOAT) weights[n];
            }

            b->backprojectors[j].clear();
        }

        for (int j = 0; j < b->projectors.size(); j++)
            b->projectors[j].clear();

        for (int j = 0; j < b->coarseProjectionPlans.size(); j++)
            b->coarseProjectionPlans[j].clear();

        delete b;
        accDataBundles.clear();

        // Now clean up
        unsigned nr_classes = mymodel.nr_classes;
        for (int iclass = 0; iclass < nr_classes; iclass++)
        {
            delete [] mdlClassComplex[iclass];
        }
        free(mdlClassComplex);

        tbbCpuOptimiser.clear();
    }
#endif  // ALTCPU
    // Allow parallel FFTW execution to continue now that we are outside the parallel
    // portion of expectation
    relionFftwPlanThreads(nr_threads);

    waitForWsumZeroing();

    // Clean up some memory
    if (!keepProjectorHostData())
        for (int iclass = 0; iclass < mymodel.nr_classes; iclass++)
            mymodel.PPref[iclass].data.clear();

#ifdef DEBUG_EXP
    std::cerr << "Expectation: done " << std::endl;
#endif

}


void MlOptimiser::waitForWsumZeroing()
{
    if (!wsum_zero_task_.pending())
        return;
    const double waited = wsum_zero_task_.wait();
    if (getenv("RELION_ITER_TIMING") != NULL)
        fprintf(stderr, "SETUP_TIMING it%d wsum_zero_background ms %.0f waited_ms %.0f\n", iter, 1e3 * wsum_zero_task_.fillSeconds(), 1e3 * waited);
}

void MlOptimiser::expectationSetup()
{
#ifdef DEBUG
    std::cerr << "Entering expectationSetup" << std::endl;
#endif

    // Re-initialise the random seed, because with a noisy_mask, inside the previous iteration different timings of different MPI nodes may have given rise to different number of calls to ran1
    // Use the iteration number so that each iteration has a different random seed
    init_random_generator(random_seed + iter);

    // Classes that start from one map: whether this iteration seeds among them
    updateSharedReferenceGroups();

    // Reset the random perturbation for this sampling
    sampling.resetRandomlyPerturbedSampling();

    // Initialise Projectors and fill vector with power_spectra for all classes
    MultidimArray<RFLOAT> *my_fourier_mask = (XSIZE(helical_fourier_mask) > 0) ? &helical_fourier_mask : NULL;
    const bool setup_tm = getenv("RELION_ITER_TIMING") != NULL;
    auto setup_t0 = std::chrono::steady_clock::now();
    mymodel.setFourierTransformMaps(!fix_tau, nr_threads, strict_lowres_exp, my_fourier_mask);
    auto setup_t1 = std::chrono::steady_clock::now();

    // Initialise all weighted sums to zero. With RELION_ASYNC_SERIAL on a GPU, only the sizes are set
    // here and the zero-fill of the big arrays runs in the background: the GPU accumulates into its own
    // copy and the host arrays are first written when the E-step ends (waitForWsumZeroing).
    bool zero_deferred = false;
    if (asyncserial::enabled() && do_gpu)
    {
        std::vector<asyncserial::ZeroSpan> spans;
        wsum_model.initZeros(&spans);
        const int zt = asyncserial::helperThreads(nr_threads);
        zero_deferred = wsum_zero_task_.start(spans, zt);
        if (!zero_deferred)
            for (const asyncserial::ZeroSpan &sp : spans)
                memset(sp.p, 0, sp.bytes);
        if (verb > 0 && !wsum_zero_reported_)
        {
            wsum_zero_reported_ = true;
            std::cout << " RELION_ASYNC_SERIAL: the weighted sums are zeroed in the background (" << zt
                      << " threads, lowest priority) while the E-step runs" << std::endl;
        }
    }
    else
        wsum_model.initZeros();
    if (setup_tm)
    {
        auto setup_t2 = std::chrono::steady_clock::now();
        fprintf(stderr, "SETUP_TIMING it%d setFourierTransformMaps ms %.0f wsum_initZeros ms %.0f\n", iter,
                1e3 * std::chrono::duration<double>(setup_t1 - setup_t0).count(), 1e3 * std::chrono::duration<double>(setup_t2 - setup_t1).count());
    }

    // Initialise per-class orientation tracking for filament consistency / 3D phase coherence
    if (needPerClassMetadata())
        exp_per_class_metadata_.initZeros(mydata.numberOfParticles(), mymodel.nr_classes * METADATA_NR_CLASS_PARAMS);

    if (needFilamentLoglik())
    {
        filctx_loglik.assign((size_t)mydata.numberOfParticles() * mymodel.nr_classes, 0.f);
        filctx_visited.assign((size_t)mydata.numberOfParticles(), 0);
    }

    // Precompute per-image logsigma2 per optics_group for storeWeightedSums
    const size_t n_og = Mresol_fine.size();
    exp_logsigma2_cache_.resize(n_og);
    for (size_t og = 0; og < n_og; og++)
    {
        RFLOAT remap_image_sizes = 0.;
        RFLOAT logsigma2 = 0.;
        if (og < (size_t)mydata.obsModel.numberOfOpticsGroups() && og < mymodel.sigma2_noise.size())
        {
            int my_image_size = mydata.obsModel.hasBoxSizes ? mydata.getOpticsNominalImageSize((int)og) : mymodel.ori_size;
            RFLOAT my_pixel_size = mydata.getOpticsPixelSize((int)og);
            if (my_image_size > 0 && my_pixel_size > 0.)
            {
                remap_image_sizes = (mymodel.ori_size * mymodel.pixel_size) / (my_image_size * my_pixel_size);
                const long int n_sigma = XSIZE(mymodel.sigma2_noise[og]);
                FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Mresol_fine[og])
                {
                    int ires = DIRECT_MULTIDIM_ELEM(Mresol_fine[og], n);
                    int ires_remapped = ROUND(remap_image_sizes * ires);
                    if (ires > 0 && ires_remapped < n_sigma)
                        logsigma2 += log(2. * PI * DIRECT_A1D_ELEM(mymodel.sigma2_noise[og], ires_remapped));
                }
            }
        }
        exp_logsigma2_cache_[og] = std::make_pair(remap_image_sizes, logsigma2);
    }
}

void MlOptimiser::expectationSetupCheckMemory(int myverb)
{

    std::vector<int> pointer_dir_nonzeroprior, pointer_psi_nonzeroprior;
    std::vector<RFLOAT> directions_prior, psi_prior;
    if (mymodel.orientational_prior_mode != NOPRIOR)
    {
        // First select one random direction and psi-angle for selectOrientationsWithNonZeroPriorProbability
        // This is to get an idea how many non-zero probabilities there will be
        RFLOAT ran_rot, ran_tilt, ran_psi;
        if (mymodel.nr_bodies > 1)
        {
            ran_rot = ran_psi = 0.;
            ran_tilt = 90.;
        }
        else
        {
            int randir = (int)(rnd_unif() * sampling.NrDirections() );
            int ranpsi = (int)(rnd_unif() * sampling.NrPsiSamplings() );
            sampling.getDirection(randir, ran_rot, ran_tilt);
            sampling.getPsiAngle(ranpsi, ran_psi);
        }
        // Calculate local searches for these angles
        // Jun04,2015 - Shaoda & Sjors, bimodal psi searches for helices
        if (do_helical_refine && mymodel.ref_dim == 3)
        {
            bool do_auto_refine_local_searches = (do_auto_refine || do_auto_sampling) && (sampling.healpix_order >= autosampling_hporder_local_searches);
            bool do_classification_local_searches = (!do_auto_refine) && (mymodel.orientational_prior_mode == PRIOR_ROTTILT_PSI)
                    && (mymodel.sigma2_rot > 0.) && (mymodel.sigma2_tilt > 0.) && (mymodel.sigma2_psi > 0.);
            bool do_local_angular_searches = (do_auto_refine_local_searches) || (do_classification_local_searches);
            sampling.selectOrientationsWithNonZeroPriorProbabilityFor3DHelicalReconstruction(ran_rot, ran_tilt, ran_psi,
                                    sqrt(mymodel.sigma2_rot), sqrt(mymodel.sigma2_tilt), sqrt(mymodel.sigma2_psi),
                                    pointer_dir_nonzeroprior, directions_prior, pointer_psi_nonzeroprior, psi_prior,
                                    do_local_angular_searches);
        }
        else if (mymodel.nr_bodies > 1)
        {
            sampling.selectOrientationsWithNonZeroPriorProbability(ran_rot, ran_tilt, ran_psi,
                                    sqrt(mymodel.sigma2_rot), sqrt(mymodel.sigma2_tilt), sqrt(mymodel.sigma2_psi),
                                    pointer_dir_nonzeroprior, directions_prior, pointer_psi_nonzeroprior, psi_prior,
                                    false, 3., mymodel.sigma_tilt_bodies[0], mymodel.sigma_psi_bodies[0]);
        }
        else
        {
            sampling.selectOrientationsWithNonZeroPriorProbability(ran_rot, ran_tilt, ran_psi,
                                    sqrt(mymodel.sigma2_rot), sqrt(mymodel.sigma2_tilt), sqrt(mymodel.sigma2_psi),
                                    pointer_dir_nonzeroprior, directions_prior, pointer_psi_nonzeroprior, psi_prior,
                                    ((do_bimodal_psi) && (mymodel.sigma2_psi > 0.)) );
        }
    }


    if (myverb > 0)
    {
        // Calculate number of sampled hidden variables:
        int nr_ang_steps = CEIL(PI * particle_diameter * mymodel.current_resolution);
        RFLOAT myresol_angstep = 360. / nr_ang_steps;
        std::cout << " CurrentResolution= " << 1./mymodel.current_resolution << " Angstroms, which requires orientationSampling of at least "<< myresol_angstep
                   <<" degrees for a particle of diameter "<< particle_diameter << " Angstroms"<< std::endl;
        for (int oversampling = 0; oversampling <= adaptive_oversampling; oversampling++)
        {
            std::cout << " Oversampling= " << oversampling << " NrHiddenVariableSamplingPoints= " << mymodel.nr_classes * sampling.NrSamplingPoints(oversampling, &pointer_dir_nonzeroprior, &pointer_psi_nonzeroprior) << std::endl;
            if (sampling.fn_sym_relax != "")
                std::cout<<"Relaxing symmetry to "<<sampling.fn_sym_relax<<std::endl;
            int nr_orient = (do_only_sample_tilt) ? sampling.NrDirections(oversampling, &pointer_dir_nonzeroprior) : sampling.NrDirections(oversampling, &pointer_dir_nonzeroprior) * sampling.NrPsiSamplings(oversampling, &pointer_psi_nonzeroprior);
            if (do_skip_rotate || do_skip_align)
                nr_orient = 1;
            std::cout << " OrientationalSampling= " << sampling.getAngularSampling(oversampling) << " NrOrientations= "<< nr_orient <<std::endl;
            if ( (do_helical_refine) && (!ignore_helical_symmetry) )
                std::cout << " TranslationalSamplingAlongHelicalAxis= " << sampling.getHelicalTranslationalSampling(oversampling) << std::flush;
            int nr_trans = (do_skip_align) ? 1 : sampling.NrTranslationalSamplings(oversampling);
            std::cout << " TranslationalSampling= " << sampling.getTranslationalSampling(oversampling)
                    << " NrTranslations= " << nr_trans << std::endl;
            std::cout << "=============================" << std::endl;
        }
    }


    if (myverb > 1)
    {
        // Check whether things will fit into memory
        // Each RFLOAT takes 8 bytes, and their are mymodel.nr_classes references, express in Gb
        RFLOAT Gb = sizeof(RFLOAT) / (1024. * 1024. * 1024.);
        // A. Calculate approximate size of the reference maps
        // Forward projector has complex data, backprojector has complex data and real weight
        RFLOAT mem_references = Gb * mymodel.nr_classes * (2 * MULTIDIM_SIZE((mymodel.PPref[0]).data) + 3 * MULTIDIM_SIZE((wsum_model.BPref[0]).data));
        // B. Weight vectors
        RFLOAT mem_pool = Gb * mymodel.nr_classes * sampling.NrSamplingPoints(adaptive_oversampling,
                &pointer_dir_nonzeroprior, &pointer_psi_nonzeroprior);
        // C. The original image data
        int nr_pix = (mymodel.data_dim == 2) ? mymodel.current_size * mymodel.current_size : mymodel.current_size * mymodel.current_size * mymodel.current_size;
        mem_pool += Gb * nr_pix;
        if (!do_shifts_onthefly)
        {
            // D. All precalculated shifted images as well (both masked and unmasked)
            mem_pool += Gb * nr_pix * 2 * sampling.NrTranslationalSamplings(adaptive_oversampling);
        }
        // Estimate the rest of the program at 0.1 Gb?
        RFLOAT mem_rest = 0.1; // This one does NOT scale with nr_pool
        // Use tabulated sine and cosine values instead for 2D helical segments / 3D helical sub-tomogram averaging with on-the-fly shifts
        if ( (do_shifts_onthefly) && (!((do_helical_refine) && (!ignore_helical_symmetry))) )
        {
            // E. Store all AB-matrices
            mem_rest += Gb * nr_pix * sampling.NrTranslationalSamplings(adaptive_oversampling);
        }

        RFLOAT total_mem_Gb_exp = mem_references + nr_pool * mem_pool + mem_rest;
        // Each reconstruction has to store 1 extra complex array (Fconv) and 4 extra RFLOAT arrays (Fweight, Fnewweight. vol_out and Mconv in convoluteBlobRealSpace),
        // in adddition to the RFLOAT weight-array and the complex data-array of the BPref
        // That makes a total of 2*2 + 5 = 9 * a RFLOAT array of size BPref
        RFLOAT total_mem_Gb_max = Gb * 9 * MULTIDIM_SIZE((wsum_model.BPref[0]).data);

        std::cout << " Estimated memory for expectation  step > " << total_mem_Gb_exp << " Gb."<<std::endl;
        std::cout << " Estimated memory for maximization step > " << total_mem_Gb_max << " Gb."<<std::endl;
    }

#ifdef DEBUG
    std::cerr << "Leaving expectationSetup" << std::endl;
#endif

}

void MlOptimiser::expectationSomeParticles(long int my_first_part_id, long int my_last_part_id)
{

#ifdef TIMING
    timer.tic(TIMING_ESP);
#endif

//#define DEBUG_EXPSOME
#ifdef DEBUG_EXPSOME
    std::cerr << "Entering expectationSomeParticles..." << std::endl;
#endif

    const double esp_t0 = itNow();

    // Use global variables for thread visibility (before there were local ones for similar call in MPI version!)
    exp_my_first_part_id = my_first_part_id;
    exp_my_last_part_id = my_last_part_id;

    // Make sure random division is always the same with the same seed
    if (do_generate_seeds && ((do_firstiter_cc && iter == 2) || (!do_firstiter_cc && iter == 1)) )
    {
        // calculate the random class for these SomeParticles
        exp_random_class_some_particles.clear();
        const char *env_sec_seed = getenv("RELION_HELICAL_SECTION_SEED");
        const bool use_section_seed = (!do_som && do_helical_context && mymodel.ref_dim == 2 &&
                                       helical_context.N == mydata.numberOfParticles() && helical_context.step > 0. &&
                                       !(env_sec_seed && env_sec_seed[0] && std::string(env_sec_seed) == "0"));
        if (!do_som) {
            const double sec_len = std::max(180., 1.2 * (double)helical_context.diameter);
            for (long int part_id = my_first_part_id; part_id <= my_last_part_id; part_id++) {
                int random_class = 0;
                if (use_section_seed)
                {
                    const long int real_id = mydata.sorted_idx[part_id];
                    const long int ch = (real_id >= 0 && real_id < helical_context.N) ? helical_context.seg_chain[real_id] : -1;
                    if (ch >= 0)
                    {
                        const long int sec = (long int)std::floor(helical_context.seg_pos[real_id] * helical_context.step / sec_len);
                        uint64_t h = (uint64_t)(random_seed + 1315423911ULL) ^ ((uint64_t)(ch + 1) * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)(sec + 17) * 0xbf58476d1ce4e5b9ULL);
                        h ^= (h >> 30); h *= 0xbf58476d1ce4e5b9ULL;
                        h ^= (h >> 27); h *= 0x94d049bb133111ebULL;
                        h ^= (h >> 31);
                        random_class = (int)(h % (uint64_t)mymodel.nr_classes);
                    }
                    else
                    {
                        init_random_generator(random_seed + part_id);
                        random_class = rand() % mymodel.nr_classes;
                    }
                }
                else
                {
                    init_random_generator(random_seed + part_id);
                    random_class = rand() % mymodel.nr_classes;
                }
                exp_random_class_some_particles.push_back(random_class);
            }
        }
        else {
            std::vector<unsigned> nodes = mymodel.som.get_all_nodes();
            for (long int part_id = my_first_part_id; part_id <= my_last_part_id; part_id++) {
                                init_random_generator(random_seed + part_id);
                int random_node = rand() % nodes.size();
                exp_random_class_some_particles.push_back(nodes[random_node]);
            }
        }
    }

    // Only open/close stacks once
    fImageHandler hFile;
    long int dump;
    FileName fn_img, fn_stack, fn_open_stack="";

    // Store total number of particle images in this bunch of SomeParticles, and set translations and orientations for skip_align/rotate
    const bool prefetch_active = prefetcher_ != NULL && do_parallel_disc_io && !do_preread_images && mymodel.data_dim != 3;
    bool imgs_prefetched = false;
    if (prefetch_active && prefetch_speculative_)
    {
        // the images of this pool were read while the previous one was being processed, if the guess was right
        const double w0 = itNow();
        imgs_prefetched = prefetcher_->waitAndSwap(exp_imgs, my_first_part_id, my_last_part_id, true);
        image_wait_s_ += itNow() - w0;
        if (imgs_prefetched)
            prefetch_hits_++;
        else if (++prefetch_misses_ >= 3 && prefetch_hits_ == 0)
        {
            // pools do not arrive in order (several followers share a half set): stop guessing
            delete prefetcher_;
            prefetcher_ = NULL;
        }
        if (prefetcher_ != NULL)
        {
            // the pool the leader reserved for this follower's next request, else a guess: the pool after this one
            if (prefetch_next_first_ >= 0)
                prefetcher_->startPrefetch(prefetch_next_first_, prefetch_next_last_);
            else
            {
                long int next_first = my_last_part_id + 1;
                if (next_first <= prefetch_global_last_)
                    prefetcher_->startPrefetch(next_first, XMIPP_MIN(prefetch_global_last_, next_first + nr_pool - 1));
            }
        }
    }
    if (!imgs_prefetched && (prefetcher_ == NULL || prefetch_speculative_))
        exp_imgs.clear();
    int metadata_offset = 0;
    for (long int part_id_sorted = my_first_part_id; part_id_sorted <= my_last_part_id; part_id_sorted++, metadata_offset++)
    {

        long int part_id = mydata.sorted_idx[part_id_sorted];

        // If skipping alignment or rotations, then store the old translation and orientation for each particle
        // If we do local angular searches, get the previously assigned angles to center the prior
        bool do_clear = (part_id_sorted == my_first_part_id);
        if (do_skip_align || do_skip_rotate)
        {
            // Also set the rotations
            RFLOAT old_rot, old_tilt, old_psi;
            old_rot = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_ROT);
            old_tilt = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_TILT);
            old_psi = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_PSI);
            sampling.addOneOrientation(old_rot, old_tilt, old_psi, do_clear);
        }
        else if (do_only_sample_tilt)
        {
            if (do_clear) // only clear psi_angles for the first particle, as one psi-angle is stored for each particle!
                sampling.psi_angles.clear();
            RFLOAT old_psi = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_PSI);
            sampling.psi_angles.push_back(old_psi);
        }
        if (do_skip_align)
        {
            // Rounded translations will be applied to the image upon reading,
            // set the unique translation in the sampling object to the fractional difference
            RFLOAT my_old_offset_x, my_old_offset_y, my_old_offset_z;
            RFLOAT rounded_offset_x, rounded_offset_y, rounded_offset_z;
            RFLOAT rot_deg, tilt_deg, psi_deg;
            my_old_offset_x = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_XOFF);
            my_old_offset_y = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_YOFF);

            // For for 2Dstacks in STA, there is no ROUNDING!!!
            if (mydata.is_tomo)
            {
                rounded_offset_x = rounded_offset_y = rounded_offset_z = 0.;
            }
            else
            {
                rounded_offset_x = my_old_offset_x - ROUND(my_old_offset_x);
                rounded_offset_y = my_old_offset_y - ROUND(my_old_offset_y);
                if (mymodel.data_dim == 3 || mydata.is_tomo)
                {
                    my_old_offset_z = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_ZOFF);
                    rounded_offset_z = my_old_offset_z - ROUND(my_old_offset_z);
                }
            }

            if (do_helical_refine)
            {
                rot_deg = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_ROT);
                tilt_deg = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_TILT);
                psi_deg = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_PSI);
            }

            RFLOAT my_pixel_size = mydata.getImagePixelSize(part_id);
            sampling.addOneTranslation(rounded_offset_x * my_pixel_size, rounded_offset_y * my_pixel_size, rounded_offset_z * my_pixel_size,
                    do_clear, (do_helical_refine) && (!ignore_helical_symmetry), rot_deg, tilt_deg, psi_deg); // clear for first particle
        }


        // Sjors 7 March 2016 to prevent too high disk access... Read in all pooled images simultaneously
        // Don't do this for sub-tomograms to save RAM!
        // With prefetch: images are loaded in background by AsyncImagePrefetcher
        if (!imgs_prefetched && (prefetcher_ == NULL || prefetch_speculative_) && do_parallel_disc_io && !do_preread_images && mymodel.data_dim != 3)
        {
            // Read in the actual image from disc, only open/close common stacks once

            // Get the filename and determine its source
            bool on_scratch = mydata.getImageNameOnScratch(part_id, fn_img);
            if (!on_scratch)
            {
                std::istringstream split(exp_fn_img);
                for (int i = 0; i <= metadata_offset; i++)
                {
                    getline(split, fn_img);
                }
            }

            // Stacks stay open between pools (see OpenStacks)
            fn_img.decompose(dump, fn_stack);
            fImageHandler &hFile = open_stacks_.get(fn_stack);
            Image<RFLOAT> img;
#ifdef DEBUG_BODIES
            std::cerr << " fn_img= " << fn_img << " part_id= " << part_id << std::endl;
#endif
#ifdef TIMING
            int read_timer;
            if (mydata.cacheMode)
                read_timer = TIMING_ESP_READ_CACHE;
            else if (!on_scratch)
                read_timer = TIMING_ESP_READ_ORIGINAL;
            else
                read_timer = TIMING_ESP_READ_SCRATCH;
            timer.tic(read_timer);
#endif
            const double r0 = itNow();
            img.readFromOpenFile(fn_img, hFile, -1, false);
            image_wait_s_ += itNow() - r0;
#ifdef TIMING
            timer.toc(read_timer);
#endif
            img().setXmippOrigin();
            exp_imgs.push_back(img());

        } // end if do_parallel_disc_io

    } //end loop over part_id

    // If prefetching, swap the background-loaded images into exp_imgs
    // and start reading the next pool in the background
    if (prefetcher_ != NULL && !prefetch_speculative_ && do_parallel_disc_io && !do_preread_images && mymodel.data_dim != 3)
    {
#ifdef TIMING
        timer.tic(TIMING_ESP_PREFETCH_WAIT);
#endif
        const double w0 = itNow();
        prefetcher_->waitAndSwap(exp_imgs, my_first_part_id, my_last_part_id);
        image_wait_s_ += itNow() - w0;
#ifdef TIMING
        timer.toc(TIMING_ESP_PREFETCH_WAIT);
#endif

        long int next_first = my_last_part_id + 1;
        if (next_first <= prefetch_global_last_)
        {
            long int next_last = XMIPP_MIN(prefetch_global_last_, next_first + nr_pool - 1);
            prefetcher_->startPrefetch(next_first, next_last);
        }
    }

#ifdef DEBUG_EXPSOME
    std::cerr << " exp_my_first_part_id= " << exp_my_first_part_id << " exp_my_last_part_id= " << exp_my_last_part_id << std::endl;
#endif
    const double esp_t1 = itNow();
    exp_time_serial_s += esp_t1 - esp_t0;
    if (!do_cpu)
    {
        // GPU and traditional CPU case - use RELION's built-in task manager to
        // process multiple particles at once
        // Particle groups on the GPU (RELION_GPU_PARTICLE_GROUP) in filament order: each thread takes a block of
        // consecutive particles, so that a group holds neighbouring segments (not every nr_threads-th particle)
        long int task_block = 1;
        {
            const char *g = getenv("RELION_GPU_PARTICLE_GROUP"), *o = getenv("RELION_PARTICLE_ORDER");
            const bool groups = filgroup::envSet("RELION_GPU_PARTICLE_GROUP") ? (!strcmp(g, "auto") || atoi(g) > 1) : filgroup::defaultOn().load();
            const bool by_filament = filgroup::envSet("RELION_PARTICLE_ORDER") ? !strcmp(o, "filament") : filgroup::defaultOn().load();
            if (do_gpu && groups && by_filament)
                task_block = XMIPP_MAX(1, XMIPP_MIN(16, (my_last_part_id - my_first_part_id + 1) / XMIPP_MAX(1, nr_threads)));
        }
        exp_ipart_ThreadTaskDistributor->resize(my_last_part_id - my_first_part_id + 1, task_block);
        exp_ipart_ThreadTaskDistributor->reset();
        #pragma omp parallel for num_threads(nr_threads)
        for (int thread_id = 0; thread_id < nr_threads; thread_id++)
            globalThreadExpectationSomeParticles(this, thread_id);
    }
#ifdef ALTCPU
    else
    {
        // "New" CPU case - use TBB's tasking system to process multiple
        // particles in parallel.  Like the GPU implementation, the lower-
        // level parallelism is implemented by compiler vectorization
        // (roughly equivalent to GPU "threads").
        std::atomic<int> tCount(0);

        // Set the size of the TBB thread pool for these particles
        tbb::global_control gc(tbb::global_control::max_allowed_parallelism, nr_threads);
        // process all passed particles in parallel
        //for(unsigned long i=my_first_part_id; i<=my_last_part_id; i++) {
        tbb::parallel_for(my_first_part_id, my_last_part_id+1, [&](long int i) {
            CpuOptimiserType::reference ref = tbbCpuOptimiser.local();
            MlOptimiserCpu *cpuOptimiser = (MlOptimiserCpu *)ref;
            if(cpuOptimiser == NULL) {
                cpuOptimiser = new MlOptimiserCpu(this, (MlDataBundle*)accDataBundles[0], "cpu_optimiser");
                cpuOptimiser->resetData();
                ref = cpuOptimiser;

                cpuOptimiser->thread_id = tCount.fetch_add(1);
            }  // cpuOptimiser == NULL

            cpuOptimiser->expectationOneParticle(i, cpuOptimiser->thread_id);
        });
        //}
    }  // do_cpu
#endif  // ifdef ALTCPU

    exp_time_par_s += itNow() - esp_t1;

    if (threadException != NULL)
        throw *threadException;

#ifdef TIMING
    timer.toc(TIMING_ESP);
#endif


}


void MlOptimiser::doThreadExpectationSomeParticles(int thread_id)
{

#ifdef TIMING
    // Only time one thread
    if (thread_id == 0)
        timer.tic(TIMING_ESP_THR);
#endif

    size_t first_ipart = 0, last_ipart = 0;
    while (exp_ipart_ThreadTaskDistributor->getTasks(first_ipart, last_ipart))
    {
//#define DEBUG_EXPSOMETHR
#ifdef DEBUG_EXPSOMETHR
        omp_set_lock(&global_mutex);
        std::cerr << " thread_id= " << thread_id << " first_ipart= " << first_ipart << " last_ipart= " << last_ipart << std::endl;
        std::cerr << " exp_my_first_part_id= " << exp_my_first_part_id << " exp_my_last_part_id= " << exp_my_last_part_id << std::endl;
        omp_unset_lock(&global_mutex);
#endif

        for (long int ipart = first_ipart; ipart <= last_ipart; ipart++)
        {
#ifdef TIMING
            // Only time one thread
            if (thread_id == 0)
                timer.tic(TIMING_ESP_ONEPART);
            else if (thread_id == nr_threads -1)
                timer.tic(TIMING_ESP_ONEPARTN);
#endif
            expectationOneParticle(exp_my_first_part_id + ipart, thread_id);

#ifdef TIMING
            // Only time one thread
            if (thread_id == 0)
                timer.toc(TIMING_ESP_ONEPART);
            else if (thread_id == nr_threads -1)
                timer.toc(TIMING_ESP_ONEPARTN);
#endif

        }
    }

#ifdef TIMING
    // Only time one thread
    if (thread_id == 0)
        timer.toc(TIMING_ESP_THR);
#endif

}


void MlOptimiser::expectationOneParticle(long int part_id_sorted, int thread_id)
{
#ifdef TIMING
    if (part_id_sorted == exp_my_first_part_id)
        timer.tic(TIMING_ESP_INI);
#endif

    long int part_id = mydata.sorted_idx[part_id_sorted];

    // In the first iteration, multiple seeds will be generated
    // A single random class is selected for each pool of images, and one does not marginalise over the orientations
    // A single random class is selected for each pool of images, and one does not marginalise over the orientations
    // The optimal orientation is based on signal-product (rather than the signal-intensity sensitive Gaussian)
    // If do_firstiter_cc, then first perform a single iteration with K=1 and cross-correlation criteria, afterwards

    // Decide which classes to integrate over (for random class assignment in 1st iteration)
    int exp_iclass_min = 0;
    int exp_iclass_max = mymodel.nr_classes - 1;
	if (do_fix_classes)
		exp_iclass_min = exp_iclass_max = fixedClassFromMetadata(part_id_sorted - exp_my_first_part_id);
    // low-pass filter again and generate the seeds
    if (do_generate_seeds)
    {
        if (do_firstiter_cc && iter == 1)
        {
            // In first (CC) iter, use a single reference (and CC)
            exp_iclass_min = exp_iclass_max = 0;
        }
        else if ( (do_firstiter_cc && iter == 2) || (!do_firstiter_cc && iter == 1))
        {
            // In second CC iter, or first iter without CC: generate the seeds
            // Now select a single random class
            // exp_part_id_sorted is already in randomized order (controlled by -seed)
            // WARNING: USING SAME iclass_min AND iclass_max FOR SomeParticles!!
            long int idx = part_id_sorted - exp_my_first_part_id;
            if (idx >= exp_random_class_some_particles.size())
                REPORT_ERROR("BUG: expectationOneParticle idx>random_class_some_particles.size()");
            exp_iclass_min = exp_iclass_max = exp_random_class_some_particles[idx];
        }
    }


// This debug is a good one to step through the separate steps of the expectation to see where trouble lies....
//#define DEBUG_ESP_MEM
#ifdef DEBUG_ESP_MEM


    std::cerr << "Entering MlOptimiser::expectationOneParticle" << std::endl;
    std::cerr << " part_id= " << part_id << std::endl;
    if (thread_id==0)
    {
        char c;
        std::cerr << "Before getFourierTransformsAndCtfs, press any key to continue... " << std::endl;
        std::cin >> c;
    }
    #pragma omp barrier
#endif


    // Loop over all bodies of the multi-body refinement
    // Basically, subsequently align and store weighted sums for each body
    for (int ibody = 0; ibody < mymodel.nr_bodies; ibody++)
    {

        // Skip this body if keep_fixed_bodies[ibody] or if it's angular accuracy is worse than 1.5x the sampling rate
        if ( mymodel.nr_bodies > 1 && mymodel.keep_fixed_bodies[ibody] > 0)
            continue;

        // Here define all kind of local arrays that will be needed
        std::vector<MultidimArray<Complex > > exp_Fimg, exp_Fimg_nomask;
        std::vector<std::vector<MultidimArray<Complex > > > exp_local_Fimgs_shifted, exp_local_Fimgs_shifted_nomask;
        std::vector<MultidimArray<RFLOAT> > exp_Fctf, exp_local_Fctf;
        std::vector<int> exp_pointer_dir_nonzeroprior, exp_pointer_psi_nonzeroprior;
        std::vector<RFLOAT> exp_directions_prior, exp_psi_prior, exp_local_sqrtXi2;
        int exp_current_image_size, exp_current_oversampling;
        std::vector<RFLOAT> exp_highres_Xi2_img;
        MultidimArray<RFLOAT> exp_Mweight, exp_STMulti, exp_local_Minvsigma2;
        MultidimArray<bool> exp_Mcoarse_significant;
        // And from storeWeightedSums
        RFLOAT exp_min_diff2, exp_sum_weight, exp_significant_weight, exp_max_weight;
        Matrix1D<RFLOAT> exp_old_offset, exp_prior;
        std::vector<RFLOAT> exp_wsum_norm_correction;
        std::vector<MultidimArray<RFLOAT> > exp_power_imgs;

        int my_nr_images = mydata.numberOfImagesInParticle(part_id);
        // Global exp_metadata array has metadata of all ori_particles. Where does my_ori_particle start?
        int metadata_offset = 0;
        for (long int iori = exp_my_first_part_id; iori <= exp_my_last_part_id; iori++)
        {
            if (iori == part_id_sorted)
                break;
            metadata_offset += 1;
        }

        // Resize vectors for all particles
        exp_power_imgs.resize(my_nr_images);
        exp_highres_Xi2_img.resize(my_nr_images);
        exp_Fimg.resize(my_nr_images);
        exp_Fimg_nomask.resize(my_nr_images);
        exp_Fctf.resize(my_nr_images);

        // Then calculate all Fourier Transform of masked and unmasked image and the CTF
#ifdef TIMING
        if (part_id_sorted == exp_my_first_part_id)
        {
            timer.toc(TIMING_ESP_INI);
            timer.tic(TIMING_ESP_FT);
        }
#endif
        getFourierTransformsAndCtfs(part_id, ibody, metadata_offset, exp_Fimg, exp_Fimg_nomask, exp_Fctf,
                exp_old_offset, exp_prior, exp_power_imgs, exp_highres_Xi2_img,
                exp_pointer_dir_nonzeroprior, exp_pointer_psi_nonzeroprior,
                exp_directions_prior, exp_psi_prior, exp_STMulti);

#ifdef TIMING
        if (part_id_sorted == exp_my_first_part_id)
            timer.toc(TIMING_ESP_FT);
#endif

#ifdef DEBUG_ESP_MEM
        if (thread_id==0)
        {
            char c;
            std::cerr << " my_nr_images= " << my_nr_images << " metadata_offset= " << metadata_offset << std::endl;
            std::cerr << "After getFourierTransformsAndCtfs, press any key to continue... " << std::endl;
            std::cin >> c;
        }
        #pragma omp barrier
#endif

        // To deal with skipped alignments/rotations
        int exp_itrans_min, exp_itrans_max, exp_idir_min, exp_idir_max, exp_ipsi_min, exp_ipsi_max;
        if (do_skip_align)
        {
            exp_itrans_min = exp_itrans_max = part_id_sorted - exp_my_first_part_id;
        }
        else
        {
            exp_itrans_min = 0;
            exp_itrans_max = sampling.NrTranslationalSamplings() - 1;
        }
        if (do_skip_align || do_skip_rotate)
        {
            exp_idir_min = exp_idir_max = exp_ipsi_min = exp_ipsi_max =
                    part_id_sorted - exp_my_first_part_id;
        }
        else if (do_only_sample_tilt)
        {
            exp_idir_min = 0;
            exp_idir_max = sampling.NrDirections(0, &exp_pointer_dir_nonzeroprior) - 1;
            exp_ipsi_min = exp_ipsi_max = part_id_sorted - exp_my_first_part_id;
        }
        else
        {
            exp_idir_min = exp_ipsi_min = 0;
            exp_idir_max = sampling.NrDirections(0, &exp_pointer_dir_nonzeroprior) - 1;
            exp_ipsi_max = sampling.NrPsiSamplings(0, &exp_pointer_psi_nonzeroprior ) - 1;
        }

        // Initialise significant weight to minus one, so that all coarse sampling points will be handled in the first pass
        exp_significant_weight = -1.;

        // Only perform a second pass when using adaptive oversampling
        int nr_sampling_passes = (adaptive_oversampling > 0) ? 2 : 1;

        // Pass twice through the sampling of the entire space of rot, tilt and psi
        // The first pass uses a coarser angular sampling and possibly smaller FFTs than the second pass.
        // Only those sampling points that contribute to the highest x% of the weights in the first pass are oversampled in the second pass
        // Only those sampling points will contribute to the weighted sums in the third loop below
        for (int exp_ipass = 0; exp_ipass < nr_sampling_passes; exp_ipass++)
        {

            // Use coarse sampling in the first pass, oversampled one the second pass
            exp_current_oversampling = (exp_ipass == 0) ? 0 : adaptive_oversampling;

#ifdef DEBUG_ESP_MEM
            if (thread_id==0)
            {
                char c;
                std::cerr << " exp_current_image_size= " << exp_current_image_size << " exp_current_oversampling= " << exp_current_oversampling << " nr_sampling_passes= " << nr_sampling_passes << std::endl;
                std::cerr << "Before getAllSquaredDifferences, use top to see memory usage and then press any key to continue... " << std::endl;
                std::cin >> c;
            }
            #pragma omp barrier
#endif

            // Calculate the squared difference terms inside the Gaussian kernel for all hidden variables
            getAllSquaredDifferences(part_id, ibody, exp_ipass, exp_current_oversampling,
                    metadata_offset, exp_idir_min, exp_idir_max, exp_ipsi_min, exp_ipsi_max,
                    exp_itrans_min, exp_itrans_max, exp_iclass_min, exp_iclass_max, exp_min_diff2, exp_highres_Xi2_img,
                    exp_Fimg, exp_Fctf, exp_old_offset, exp_Mweight, exp_Mcoarse_significant,
                    exp_pointer_dir_nonzeroprior, exp_pointer_psi_nonzeroprior, exp_directions_prior, exp_psi_prior,
                    exp_local_Fimgs_shifted, exp_local_Minvsigma2, exp_local_Fctf, exp_local_sqrtXi2, exp_STMulti);


#ifdef DEBUG_ESP_MEM
            if (thread_id==0)
            {
                char c;
                std::cerr << "After getAllSquaredDifferences, use top to see memory usage and then press any key to continue... " << std::endl;
                std::cin >> c;
            }
            #pragma omp barrier
#endif

            // Now convert the squared difference terms to weights,
            // also calculate exp_sum_weight, and in case of adaptive oversampling also exp_significant_weight
            convertAllSquaredDifferencesToWeights(part_id, ibody, exp_ipass, exp_current_oversampling, metadata_offset,
                    exp_idir_min, exp_idir_max, exp_ipsi_min, exp_ipsi_max,
                    exp_itrans_min, exp_itrans_max, exp_iclass_min, exp_iclass_max,
                    exp_Mweight, exp_Mcoarse_significant, exp_significant_weight,
                    exp_sum_weight, exp_old_offset, exp_prior, exp_min_diff2,
                    exp_pointer_dir_nonzeroprior, exp_pointer_psi_nonzeroprior, exp_directions_prior, exp_psi_prior);

#ifdef DEBUG_ESP_MEM
        if (thread_id==0)
        {
            char c;
            std::cerr << "After convertAllSquaredDifferencesToWeights, press any key to continue... " << std::endl;
            std::cin >> c;
        }
        #pragma omp barrier
#endif

        }// end loop over 2 exp_ipass iterations

#ifdef RELION_TESTING
        std::string mode;
        if (do_gpu)
        {
            mode="gpu";
        }
        else
        {
            mode="cpu";
        }
        std::cerr << " "<< std::endl;
        std::cerr << " finished running diffs in  " << mode << " mode."<< std::endl;
        Image<RFLOAT> tt;
        tt().resize(exp_current_image_size, exp_current_image_size);
        MultidimArray<Complex> Fimg1;
        Fimg1 = exp_local_Fimgs_shifted[0][0];
        FourierTransformer transformer;
        transformer.inverseFourierTransform(Fimg1, tt());
        CenterFFT(tt(),false);
        std::string fnm = mode + std::string("_out_shifted_image.mrc");
        tt.write(fnm);
        tt().resize(YSIZE(Mresol_coarse[optics_group]),XSIZE(Mresol_coarse[optics_group]));
        FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(tt())
        {
            DIRECT_MULTIDIM_ELEM(tt(), n) = (RFLOAT)DIRECT_MULTIDIM_ELEM(Mresol_coarse[optics_group], n);
        }
        fnm = mode + std::string("_out_mresol_coarse.mrc");
        tt.write(fnm);
        tt().resize(YSIZE(Mresol_fine),XSIZE(Mresol_fine[optics_group]));
        FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(tt())
        {
            DIRECT_MULTIDIM_ELEM(tt(), n) = (RFLOAT)DIRECT_MULTIDIM_ELEM(Mresol_fine[optics_group], n);
        }
        fnm = mode + std::string("_out_mresol_fine.mrc");
        tt.write(fnm);
        tt().resize(YSIZE(exp_local_Fctfs[0]),XSIZE(exp_local_Fctfs[0]));
        FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(exp_local_Fctfs[0])
        {
            DIRECT_MULTIDIM_ELEM(tt(), n) = (RFLOAT)DIRECT_MULTIDIM_ELEM(exp_local_Fctfs[0], n);
        }
        fnm = mode + std::string("_out_ctf.mrc");
        tt.write(fnm);
//		exp_local_Fctfs[0]), tt());
//		CenterFFT(tt(),false);
//		fnm = mode + std::string("_out_ctf.mrc");
//		tt.write(fnm);
        fnm = mode + std::string("_out_10k_weights.txt");
        char *text = &fnm[0];
        freopen(text,"w",stdout);
        for(int n=0; n<10000; n++)
        {
            printf("%4.8f \n",DIRECT_MULTIDIM_ELEM(exp_Mweight, n)); // << std::endl;
        }
        fclose(stdout);
//      	exit(0);
#endif
        // For the reconstruction step use mymodel.current_size!
        // as of 3.1 no longer needed?? CHECK!! exp_current_image_size = mymodel.current_size;

#ifdef DEBUG_ESP_MEM
        if (thread_id==0)
        {
            char c;
            std::cerr << "Before storeWeightedSums, press any key to continue... " << std::endl;
            std::cin >> c;
        }
        #pragma omp barrier
#endif

        storeWeightedSums(part_id, ibody, exp_current_oversampling, metadata_offset,
                exp_idir_min, exp_idir_max, exp_ipsi_min, exp_ipsi_max,
                exp_itrans_min, exp_itrans_max, exp_iclass_min, exp_iclass_max,
                exp_min_diff2, exp_highres_Xi2_img, exp_Fimg, exp_Fimg_nomask, exp_Fctf,
                exp_power_imgs, exp_old_offset, exp_prior, exp_Mweight, exp_Mcoarse_significant,
                exp_significant_weight, exp_sum_weight, exp_max_weight,
                exp_pointer_dir_nonzeroprior, exp_pointer_psi_nonzeroprior, exp_directions_prior, exp_psi_prior,
                exp_local_Fimgs_shifted, exp_local_Fimgs_shifted_nomask, exp_local_Minvsigma2, exp_local_Fctf,
                exp_local_sqrtXi2, exp_STMulti);

#ifdef RELION_TESTING
//		std::string mode;
        if (do_gpu)
        {
            mode="gpu";
        }
        else
        {
            mode="cpu";
        }
        std::cerr << " "<< std::endl;
        std::cerr << " finished running diffs in  " << mode << " mode."<< std::endl;
        fnm = mode + std::string("_out_10k_weights_afterstore.txt");
        text = &fnm[0];
        freopen(text,"w",stdout);
        // Write the first 10k diffs to be sure
        for(int n=0; n<10000; n++)
        {
            //std::cout << DIRECT_MULTIDIM_ELEM(exp_Mweight, n) << std::endl;
            printf("%4.8f \n",DIRECT_MULTIDIM_ELEM(exp_Mweight, n));
        }
        //For tests we want to exit now
        //if(iter == 2)
        //	exit(0);

#endif

#ifdef DEBUG_ESP_MEM
        if (thread_id==0)
        {
            char c;
            std::cerr << "After storeWeightedSums, press any key to continue... " << std::endl;
            std::cin >> c;
        }
        #pragma omp barrier
#endif

    } // end for ibody

#ifdef DEBUG_BODIES
    if (part_id_sorted == ROUND(debug1))
        exit(1);
#endif

#ifdef DEBUG_EXPSINGLE
        std::cerr << "Leaving expectationOneParticle..." << std::endl;
#endif

}

int MlOptimiser::symmetriseThreads()
{
    // The GPUs are idle while the reconstructions are symmetrised, so use the cores the
    // ranks that symmetrise at the same time can share; never fewer than --j.
    // The result does not depend on the number of threads.
    static int cached = -1;
    if (cached < 0)
    {
        int n = nr_threads;
        const char *e = getenv("RELION_SYMMETRISE_THREADS");
        if (e)
            n = XMIPP_MAX(1, atoi(e));
        else
        {
            int cpus = (int)std::thread::hardware_concurrency();
#ifdef __linux__
            cpu_set_t set;
            if (sched_getaffinity(0, sizeof(set), &set) == 0)
                cpus = CPU_COUNT(&set);
#endif
            n = XMIPP_MAX(nr_threads, cpus / XMIPP_MAX(1, symmetrise_sharing_ranks));
        }
        cached = n;
        if (verb > 0 && getenv("RELION_ITER_TIMING"))
            std::cerr << " Symmetrisation uses " << n << " threads (--j " << nr_threads << ", sharing ranks "
                      << symmetrise_sharing_ranks << (e ? ", set by RELION_SYMMETRISE_THREADS" : "") << ")" << std::endl;
    }
    return cached;
}

void MlOptimiser::symmetriseReconstructions()
{
    const int sym_threads = symmetriseThreads();
    for (int ibody = 0; ibody < mymodel.nr_bodies; ibody++)
    {
        if (mymodel.nr_bodies > 1 && mymodel.keep_fixed_bodies[ibody] > 0)
            continue;

        for (int iclass = 0; iclass < mymodel.nr_classes; iclass++)
        {
            // either ibody or iclass can be larger than 0, never 2 at the same time!
            int ith_recons = (mymodel.nr_bodies > 1) ? ibody : iclass;

            if (mymodel.pdf_class[iclass] > 0.)
            {
                // Immediately after expectation process. Do rise and twist for all asymmetrical units in Fourier space
                // Also convert helical rise to pixels for BPref object
                const bool sym_timing = getenv("RELION_ITER_TIMING") != NULL;
                auto sym_t0 = std::chrono::steady_clock::now();
                auto sym_lap = [&](const char *what)
                {
                    if (!sym_timing) return;
                    auto t = std::chrono::steady_clock::now();
                    fprintf(stderr, "SYM_TIMING it%d %s ms %.0f threads %d\n", iter, what,
                            1e3 * std::chrono::duration<double>(t - sym_t0).count(), sym_threads);
                    sym_t0 = t;
                };
                wsum_model.BPref[ith_recons].enforceHermitianSymmetry();
                sym_lap("hermitian");

                // Then apply helical and point group symmetry (order irrelevant?)
                if (mymodel.nr_bodies == 1)
                    wsum_model.BPref[ith_recons].applyHelicalSymmetry(
                            mymodel.helical_nr_asu,
                            mymodel.helical_twist[ith_recons],
                            mymodel.helical_rise[ith_recons] / mymodel.pixel_size, sym_threads);
                sym_lap("helical");

                if (fn_multi_sym.size() > ith_recons) // Always false if size=0
                {
                    //Modify symmetry settings
                    wsum_model.BPref[ith_recons].SL.read_sym_file(fn_multi_sym[ith_recons]);
                    std::cerr << " Applying point symmetry " << fn_multi_sym[ith_recons] << " to body/class " << ith_recons << std::endl;
                }


                wsum_model.BPref[ith_recons].applyPointGroupSymmetry(sym_threads);
                sym_lap("pointgroup");


                if (grad_pseudo_halfsets)
                {
                    int iclass_half = iclass + mymodel.nr_classes;

                    wsum_model.BPref[iclass_half].enforceHermitianSymmetry();

                    // Then apply helical and point group symmetry (order irrelevant?)
                    if (mymodel.nr_bodies == 1)
                        wsum_model.BPref[iclass_half].applyHelicalSymmetry(
                                mymodel.helical_nr_asu,
                                mymodel.helical_twist[ith_recons],
                                mymodel.helical_rise[ith_recons] / mymodel.pixel_size, sym_threads);

                    if (fn_multi_sym.size() > ith_recons) // Always false if size=0
                    {
                        //Modify symmetry settings
                        wsum_model.BPref[iclass_half].SL.read_sym_file(fn_multi_sym[ith_recons]);
                    }


                    wsum_model.BPref[iclass_half].applyPointGroupSymmetry(sym_threads);

                }

            }
        }
    }
    return;
}

void MlOptimiser::applyLocalSymmetryForEachRef()
{

    if ( (fn_local_symmetry_masks.size() == 0) || (fn_local_symmetry_operators.size() == 0) )
        return;

    if (verb > 0)
        std::cout << " Applying local symmetry in real space..." << std::endl;

    for (int ibody = 0; ibody < mymodel.nr_bodies; ibody++)
    {
        if (mymodel.nr_bodies > 1 && mymodel.keep_fixed_bodies[ibody] > 0)
            continue;

        for (int iclass = 0; iclass < mymodel.nr_classes; iclass++)
        {
            // either ibody or iclass can be larger than 0, never 2 at the same time!
            int ith_recons = (mymodel.nr_bodies > 1) ? ibody : iclass;
            applyLocalSymmetry(mymodel.Iref[ith_recons], fn_local_symmetry_masks, fn_local_symmetry_operators, local_symmetry_weights);
        }
    }
}

void MlOptimiser::helicalSearchRange(int iclass, RFLOAT &rise_min, RFLOAT &rise_max, RFLOAT &twist_min, RFLOAT &twist_max) const
{
    // A class's own range (rlnHelicalTwistMin/Max, rlnHelicalRiseMin/Max in --ref), else the run's range moved
    // to be centred on the class's own start (rlnHelicalTwist/Rise), else the run's range
    const MlModel::ClassSettings &cs = mymodel.class_settings;
    rise_min = mymodel.helical_rise_min; rise_max = mymodel.helical_rise_max;
    twist_min = mymodel.helical_twist_min; twist_max = mymodel.helical_twist_max;
    const RFLOAT rh = 0.5 * (rise_max - rise_min), th = 0.5 * (twist_max - twist_min);
    if (iclass < (int)cs.rise_min.size())
        rise_min = cs.rise_min[iclass], rise_max = cs.rise_max[iclass];
    else if (iclass < (int)cs.rise.size())
        rise_min = cs.rise[iclass] - rh, rise_max = cs.rise[iclass] + rh;
    if (iclass < (int)cs.twist_min.size())
        twist_min = cs.twist_min[iclass], twist_max = cs.twist_max[iclass];
    else if (iclass < (int)cs.twist.size())
        twist_min = cs.twist[iclass] - th, twist_max = cs.twist[iclass] + th;
}

void MlOptimiser::helicalSearchStep(int iclass, RFLOAT &rise_step, RFLOAT &twist_step) const
{
    const MlModel::ClassSettings &cs = mymodel.class_settings;
    rise_step = mymodel.helical_rise_inistep;
    twist_step = mymodel.helical_twist_inistep;
    if (iclass < (int)cs.rise_step.size() && cs.rise_step[iclass] > 0.)
        rise_step = cs.rise_step[iclass];
    if (iclass < (int)cs.twist_step.size() && cs.twist_step[iclass] > 0.)
        twist_step = cs.twist_step[iclass];
}

RFLOAT MlOptimiser::classTubeDiameter(int iclass, bool outer) const
{
    // A class's own tube (rlnHelicalMaskTubeInner/OuterDiameter in --ref), else the job's
    const std::vector<RFLOAT> &d = outer ? mymodel.class_settings.outer_diameter : mymodel.class_settings.inner_diameter;
    if (iclass < (int)d.size() && (outer ? d[iclass] > 0. : d[iclass] >= 0.))
        return d[iclass];
    return outer ? helical_tube_outer_diameter : helical_tube_inner_diameter;
}

void MlOptimiser::imposeClassHelicalSymmetryOnStartingReferences()
{
    // A --ref STAR row with its own twist and rise says which symmetry that class stands for. Otherwise the symmetry
    // is first imposed after the first E-step, so classes that share one map start out identical (and are seeded
    // together, see detectSharedReferenceGroups). With this option the first E-step already compares each particle
    // with every class's own symmetry.
    const MlModel::ClassSettings &cs = mymodel.class_settings;
    if (!do_helical_symmetrise_refs)
        return;
    if (!do_helical_refine || ignore_helical_symmetry || skip_realspace_helical_sym || mymodel.ref_dim != 3 ||
        mymodel.nr_bodies > 1 || (cs.twist.empty() && cs.rise.empty()))
    {
        if (verb > 0)
            std::cerr << " WARNING: --helical_symmetrise_refs needs 3D helical classification (--helix) without --ignore_helical_symmetry, "
                      << "and a --ref STAR file with rlnHelicalTwist or rlnHelicalRise: the starting maps are left as they are" << std::endl;
        return;
    }
    // (each MPI rank reads the references itself, and does the same here)
    for (int iclass = 0; iclass < mymodel.nr_classes; iclass++)
        imposeHelicalSymmetryInRealSpace(
                mymodel.Iref[iclass],
                mymodel.pixel_size,
                (particle_diameter / 2.),
                (classTubeDiameter(iclass, false) / 2.),
                (classTubeDiameter(iclass, true) / 2.),
                helical_z_percentage,
                mymodel.helical_rise[iclass],
                mymodel.helical_twist[iclass],
                width_mask_edge,
                rectMaskAlongLength(),
                nr_threads,
                helical_cylindrical_mask);
    if (verb > 0)
        std::cout << " Each class's starting map has been given its own helical twist and rise (from the reference STAR file)" << std::endl;
}

void MlOptimiser::warnIdenticalStartingReferences() const
{
    // One map for all classes gets random seeds in the first iteration (do_generate_seeds), and so do classes whose
    // STAR rows share a map (shared_ref_groups); other identical classes can never separate. (Without --ref the maps
    // are made later.)
    if (verb <= 0 || !fn_ref.isStarFile() || do_generate_seeds || do_average_unaligned || do_som ||
        mymodel.nr_bodies > 1 || mymodel.nr_classes < 2)
        return;
    for (int i = 0; i < mymodel.nr_classes; i++)
        for (int j = i + 1; j < mymodel.nr_classes; j++)
        {
            if (!shared_ref_group_of_class.empty() && shared_ref_group_of_class[i] >= 0 &&
                shared_ref_group_of_class[i] == shared_ref_group_of_class[j])
                continue;
            const MultidimArray<RFLOAT> &a = mymodel.Iref[i], &b = mymodel.Iref[j];
            if (!a.sameShape(b) || !std::equal(MULTIDIM_ARRAY(a), MULTIDIM_ARRAY(a) + MULTIDIM_SIZE(a), MULTIDIM_ARRAY(b)))
                continue;
            std::cerr << " WARNING: classes " << i + 1 << " and " << j + 1 << " start from identical maps"
                      << (do_helical_refine && mymodel.ref_dim == 3 ? " with the same helical twist and rise" : "")
                      << ": they will stay identical"
                      << (do_firstiter_cc ? ", and the first iteration (--firstiter_cc) puts every particle in class " + integerToString(i + 1) : std::string(""))
                      << std::endl;
            break;
        }
}

bool MlOptimiser::sharedRefSeedsSupported() const
{
    // Seeding works through the class priors of the EM algorithm (with or without alignment: without, the prior of a
    // class is its pdf_class, and the factor is applied to it in the same place)
    return do_shared_ref_seeds && !gradient_refine && !do_som && !do_always_cc &&
           !do_fix_classes && mymodel.nr_bodies == 1 && mymodel.nr_classes > 1;
}

void MlOptimiser::detectSharedReferenceGroups()
{
    // A single --ref map for K classes is seeded randomly (do_generate_seeds). A STAR file that lists one map in
    // several rows is not: those classes start identical, and with --firstiter_cc every particle ties and goes to the
    // first of them. Seed them like a single map, but only among themselves.
    std::vector<int> &group = mymodel.class_settings.seed_group;
    const int K = mymodel.nr_classes;
    if (group.empty() && sharedRefSeedsSupported() && fn_ref.isStarFile() && !do_generate_seeds && !do_average_unaligned)
    {
        group.assign(K, 0);
        bool shared = false;
        for (int i = 0; i < K; i++)
        {
            if (group[i] > 0)
                continue;
            group[i] = i + 1;
            const MultidimArray<RFLOAT> &a = mymodel.Iref[i];
            for (int j = i + 1; j < K; j++)
            {
                const MultidimArray<RFLOAT> &b = mymodel.Iref[j];
                if (group[j] == 0 && a.sameShape(b) &&
                    std::equal(MULTIDIM_ARRAY(a), MULTIDIM_ARRAY(a) + MULTIDIM_SIZE(a), MULTIDIM_ARRAY(b)))
                {
                    group[j] = i + 1;
                    shared = true;
                }
            }
        }
        if (!shared)
            group.clear();
    }
    else if (!group.empty() && (int)group.size() != K)
        REPORT_ERROR("ERROR: rlnReferenceSeedGroup needs a value for every class");
    updateSharedReferenceGroups();
    if (!group.empty() && shared_ref_groups.empty() && do_shared_ref_seeds && verb > 0 && !sharedRefSeedsSupported())
        std::cerr << " WARNING: rlnReferenceSeedGroup is ignored: seeding among classes needs EM classification "
                  << "(not --grad, --som or --always_cc)" << std::endl;
    if (shared_ref_groups.empty())
        return;

    // A group given by rlnReferenceSeedGroup starts from the map of its first class
    for (const std::vector<int> &members : shared_ref_groups)
        for (size_t i = 1; i < members.size(); i++)
            mymodel.Iref[members[i]] = mymodel.Iref[members[0]];

    if (verb > 0)
        for (const std::vector<int> &members : shared_ref_groups)
        {
            std::cout << " Classes";
            for (size_t i = 0; i < members.size(); i++)
                std::cout << (i == 0 ? " " : (i + 1 == members.size() ? " and " : ", ")) << members[i] + 1;
            std::cout << " start from the same map: in iteration " << (do_firstiter_cc ? 2 : 1)
                      << " each particle goes to one random class among them (--no_shared_ref_seeds switches this off)" << std::endl;
        }

    // The --firstiter_cc iteration takes the best class of each particle: only the first class of each group takes
    // part (the others would tie with it), and copySharedReferenceLeaders() fills in the others afterwards
    if (do_firstiter_cc)
        for (const std::vector<int> &members : shared_ref_groups)
            for (size_t i = 1; i < members.size(); i++)
            {
                mymodel.pdf_class[members[0]] += mymodel.pdf_class[members[i]];
                mymodel.pdf_class[members[i]] = 0.;
            }
}

void MlOptimiser::updateSharedReferenceGroups()
{
    shared_ref_groups.clear();
    shared_ref_group_of_class.assign(mymodel.nr_classes, -1);
    shared_ref_seed_iter = false;
    const std::vector<int> &group = mymodel.class_settings.seed_group;
    if (!sharedRefSeedsSupported() || (int)group.size() != mymodel.nr_classes)
        return;
    std::map<int, int> index;   // group value -> position in shared_ref_groups
    for (int k = 0; k < mymodel.nr_classes; k++)
    {
        if (group[k] <= 0)
            continue;
        auto it = index.find(group[k]);
        if (it == index.end())
        {
            index[group[k]] = shared_ref_groups.size();
            shared_ref_groups.push_back(std::vector<int>(1, k));
        }
        else
            shared_ref_groups[it->second].push_back(k);
    }
    // groups of one class are not groups
    shared_ref_groups.erase(std::remove_if(shared_ref_groups.begin(), shared_ref_groups.end(),
                                           [](const std::vector<int> &m) { return m.size() < 2; }),
                            shared_ref_groups.end());
    for (size_t g = 0; g < shared_ref_groups.size(); g++)
        for (int k : shared_ref_groups[g])
            shared_ref_group_of_class[k] = g;
    // The first iteration that is not the --firstiter_cc one seeds; afterwards the groups are dropped (see
    // maximizationOtherParameters). (A run continued after the CC iteration has do_firstiter_cc false.)
    shared_ref_seed_iter = !shared_ref_groups.empty() && iter >= 1 && !(iter == 1 && do_firstiter_cc);
}

void MlOptimiser::copySharedReferenceLeaders()
{
    // As for do_generate_seeds: the other classes of a group take the first class's map and statistics, and an equal
    // share of its particles. Each keeps its own helical twist and rise, imposed here (under MPI the real-space
    // symmetry was imposed during the reconstruction, before this; serially it is imposed again after it).
    const bool helix = do_helical_refine && !ignore_helical_symmetry && !skip_realspace_helical_sym && mymodel.ref_dim == 3;
    for (const std::vector<int> &members : shared_ref_groups)
    {
        const int lead = members[0];
        const RFLOAT pdf = mymodel.pdf_class[lead] / members.size();
        for (int k : members)
        {
            mymodel.pdf_class[k] = pdf;
            if (k == lead)
                continue;
            mymodel.tau2_class[k] = mymodel.tau2_class[lead];
            mymodel.data_vs_prior_class[k] = mymodel.data_vs_prior_class[lead];
            mymodel.pdf_direction[k] = mymodel.pdf_direction[lead];
            mymodel.Iref[k] = mymodel.Iref[lead];
            if (helix && (mymodel.helical_twist[k] != mymodel.helical_twist[lead] || mymodel.helical_rise[k] != mymodel.helical_rise[lead]))
                imposeHelicalSymmetryInRealSpace(
                        mymodel.Iref[k],
                        mymodel.pixel_size,
                        (particle_diameter / 2.),
                        (classTubeDiameter(k, false) / 2.),
                        (classTubeDiameter(k, true) / 2.),
                        helical_z_percentage,
                        mymodel.helical_rise[k],
                        mymodel.helical_twist[k],
                        width_mask_edge,
                        rectMaskAlongLength(),
                        nr_threads,
                        helical_cylindrical_mask);
        }
    }
}

void MlOptimiser::makeGoodHelixForEachRef()
{
    if ( (!do_helical_refine) || (ignore_helical_symmetry) || (mymodel.ref_dim == 2) )
        return;

    gpurec::ScopedHelixRealSpaceCache gpu_helix_cache(gpurec::gpuRequested() && mymodel.nr_classes * mymodel.nr_bodies > 1);
    for (int ibody = 0; ibody < mymodel.nr_bodies; ibody++)
    {
        if (mymodel.nr_bodies > 1 && mymodel.keep_fixed_bodies[ibody] > 0)
            continue;

        for (int iclass = 0; iclass < mymodel.nr_classes; iclass++)
        {
            // either ibody or iclass can be larger than 0, never 2 at the same time!
            int ith_recons = (mymodel.nr_bodies > 1) ? ibody : iclass;
            if (mymodel.pdf_class[iclass] > 0.)
            {
                if ( (iter > 1) && (do_helical_symmetry_local_refinement) )
                {
                    RFLOAT rmin, rmax, tmin, tmax, rstep, tstep;
                    helicalSearchRange(iclass, rmin, rmax, tmin, tmax);
                    helicalSearchStep(iclass, rstep, tstep);
                    localSearchHelicalSymmetry(
                            mymodel.Iref[ith_recons],
                            mymodel.pixel_size,
                            (particle_diameter / 2.),
                            (classTubeDiameter(iclass, false) / 2.),
                            (classTubeDiameter(iclass, true) / 2.),
                            helical_z_percentage,
                            rmin,
                            rmax,
                            rstep,
                            mymodel.helical_rise[iclass],
                            tmin,
                            tmax,
                            tstep,
                            mymodel.helical_twist[iclass],
                            NULL,
                            rectMaskAlongLength(),
                            nr_threads);
                }
                imposeHelicalSymmetryInRealSpace(
                        mymodel.Iref[ith_recons],
                        mymodel.pixel_size,
                        (particle_diameter / 2.),
                        (classTubeDiameter(iclass, false) / 2.),
                        (classTubeDiameter(iclass, true) / 2.),
                        helical_z_percentage,
                        mymodel.helical_rise[iclass],
                        mymodel.helical_twist[iclass],
                        width_mask_edge,
                        rectMaskAlongLength(),
                        nr_threads,
                        helical_cylindrical_mask);
            }
        }
    }

    if (verb > 0)
    {
        outputHelicalSymmetryStatus(
                iter,
                helical_rise_initial,
                mymodel.helical_rise_min,
                mymodel.helical_rise_max,
                helical_twist_initial,
                mymodel.helical_twist_min,
                mymodel.helical_twist_max,
                do_helical_symmetry_local_refinement,
                mymodel.helical_rise,
                mymodel.helical_twist,
                0., 0., 0., 0., false,
                std::cout);
    }
    return;
}

bool MlOptimiser::setAverageCTF2(MultidimArray<RFLOAT> &avgctf2)
{
    // When doing ctf_premultiplied, correct the tau2 estimates for the average CTF^2
    bool do_correct_tau2_by_avgctf2 = false;
    if (mydata.hasCtfPremultiplied() && !mydata.hasCtfCorrected() && !fix_tau && !do_split_random_halves)
    {
        do_correct_tau2_by_avgctf2 = true;
        MultidimArray<RFLOAT> sumw;
        avgctf2.initZeros(mymodel.sigma2_noise[0]);
        sumw.initZeros(mymodel.sigma2_noise[0]);

        bool do_subtomo_correction = wsum_model.sumw_stMulti[0].sum() > 0.;
        for (int igroup = 0; igroup < mymodel.nr_optics_groups; igroup++)
        {
            if (do_subtomo_correction)
            {
                FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(avgctf2)
                {
                    DIRECT_MULTIDIM_ELEM(avgctf2, n) += DIRECT_MULTIDIM_ELEM(wsum_model.sumw_ctf2[igroup], n);
                    DIRECT_MULTIDIM_ELEM(sumw, n) += DIRECT_MULTIDIM_ELEM(wsum_model.sumw_stMulti[igroup], n);
                }
            }
            else
            {
                FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(avgctf2)
                {
                    DIRECT_MULTIDIM_ELEM(avgctf2, n) += DIRECT_MULTIDIM_ELEM(wsum_model.sumw_ctf2[igroup], n);
                    DIRECT_MULTIDIM_ELEM(sumw, n) += wsum_model.sumw_group[igroup] * DIRECT_MULTIDIM_ELEM(Npix_per_shell, n);
                }
            }
        }

        // Store the updated avgctf2 inside the wsum_model.sumw_ctf2 array of the first group
        FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(avgctf2)
        {
            if (DIRECT_MULTIDIM_ELEM(sumw, n) > 0.)
                DIRECT_MULTIDIM_ELEM(avgctf2, n) = DIRECT_MULTIDIM_ELEM(avgctf2, n) / DIRECT_MULTIDIM_ELEM(sumw, n);
        }

    }

    return do_correct_tau2_by_avgctf2;

}

void MlOptimiser::maximization()
{
    int skip_class(-1);
    if (do_grad)
        skip_class = maximizationGradientParameters();

    if (verb > 0)
    {
		if (do_blush && skip_spectral_trailing)
			std::cout << " Maximization (using Blush regularization without spectral trailing)..." << std::endl;
		else if (do_blush)
			std::cout << " Maximization (with Blush regularization)..." << std::endl;
		else
			std::cout << " Maximization..." << std::endl;
		init_progress_bar(mymodel.nr_classes);
    }

    // When doing ctf_premultiplied, correct the tau2 estimates for the average CTF^2
    MultidimArray<RFLOAT> avgctf2;
    bool do_correct_tau2_by_avgctf2 = setAverageCTF2(avgctf2);

    // First reconstruct the images for each class
    // multi-body refinement will never get here, as it is only 3D auto-refine and that requires MPI!
    // With many small classes (VDAM 2D) each class goes to its own thread, with single-threaded FFTs:
    // the classes are independent, so the results do not depend on the number of threads.
    // RELION_CLASS_THREADS=1 turns it off, N sets the number of threads.
    int nr_class_threads = 1;
#ifndef TIMING
    if (do_grad && !do_external_reconstruct && !do_blush && nr_threads > 1 && mymodel.nr_classes > 1)
    {
        const size_t padded_side = (size_t)(mymodel.ori_size * mymodel.padding_factor);
        const size_t padded_elements = padded_side * padded_side * (mymodel.ref_dim == 3 ? padded_side : 1);
        const char *ct = getenv("RELION_CLASS_THREADS");
        if (ct != NULL && atoi(ct) >= 1)
            nr_class_threads = XMIPP_MIN(atoi(ct), mymodel.nr_classes);
        else if (padded_elements < ((size_t)1 << 20))
            nr_class_threads = XMIPP_MIN(nr_threads, mymodel.nr_classes);
    }
#endif
    long int nr_classes_done = 0;
    if (nr_class_threads > 1)
        relionFftwPlanThreads(1);
    gpurec::ScopedReconstructCache gpu_rec_cache(gpurec::requested() && gpurec::gpuRequested() && mymodel.ref_dim == 3 && nr_class_threads == 1);
    #pragma omp parallel for schedule(dynamic, 1) num_threads(nr_class_threads) if(nr_class_threads > 1)
    for (int iclass = 0; iclass < mymodel.nr_classes * mymodel.nr_bodies; iclass++)
    {
        if (iclass == skip_class)
            continue;
        RCTIC(timer,RCT_1);
        if (mymodel.pdf_class[iclass] > 0. || mymodel.nr_bodies > 1 )
        {
            if ((wsum_model.BPref[iclass].weight).sum() > XMIPP_EQUAL_ACCURACY)
            {
                (wsum_model.BPref[iclass]).updateSSNRarrays(mymodel.tau2_fudge_factor,
                        mymodel.tau2_class[iclass],
                        mymodel.sigma2_class[iclass],
                        mymodel.data_vs_prior_class[iclass],
                        mymodel.fourier_coverage_class[iclass],
                        mymodel.fsc_halves_class[0],
                        avgctf2,
                        false,
                        false,
                        do_correct_tau2_by_avgctf2);

                if (do_external_reconstruct || do_blush)
                {
                    FileName fn_ext_root;
                    if (iter > -1) fn_ext_root.compose(fn_out+"_it", iter, "", 3);
                    else fn_ext_root = fn_out;
                    fn_ext_root.compose(fn_ext_root+"_class", iclass+1, "", 3);
                    (wsum_model.BPref[iclass]).externalReconstruct(
                            mymodel.Iref[iclass],
                            fn_ext_root,
                            mymodel.fsc_halves_class[iclass],
                            mymodel.tau2_class[iclass],
                            mymodel.sigma2_class[iclass],
                            mymodel.data_vs_prior_class[iclass],
                            mymodel.pixel_size,
                            particle_diameter,
                            (do_join_random_halves || do_always_join_random_halves),
                            do_blush,
                            blush_args,
                            mymodel.tau2_fudge_factor,
                            1
                            ); // verbose
                }
                else
                {
                    if(do_grad) {
                        (wsum_model.BPref[iclass]).reconstructGrad(
                                mymodel.Iref[iclass],
                                mymodel.fsc_halves_class[iclass],
                                grad_current_stepsize * (1-std::exp(-(3*mymodel.nr_classes+10)*mymodel.pdf_class[iclass])),
                                mymodel.tau2_fudge_factor,
                                mymodel.getPixelFromResolution(1./grad_min_resol),
                                do_split_random_halves,
                                (iclass == 0));
                    }
                    else
                        (wsum_model.BPref[iclass]).reconstruct(mymodel.Iref[iclass],
                                gradient_refine ? 0: gridding_nr_iter,
                                do_map,
                                mymodel.tau2_class[iclass],
                                mymodel.tau2_fudge_factor,
                                wsum_model.pdf_class[iclass],
                                minres_map,
                                (iclass==0));
                }
            }
        }
        else
        {
            // When not doing SGD, initialise to zero, but when doing SGD just keep the previous reference
            if (!do_grad)
                mymodel.Iref[iclass].initZeros();

        }
        RCTOC(timer,RCT_1);
        if (verb > 0)
        {
            #pragma omp critical(maximization_progress)
            progress_bar(++nr_classes_done);
        }
    }
    if (nr_class_threads > 1)
        relionFftwPlanThreads(nr_threads);

    RCTIC(timer,RCT_3);
    // Then perform the update of all other model parameters
    maximizationOtherParameters();
    RCTOC(timer,RCT_3);
    RCTIC(timer,RCT_4);
    // Keep track of changes in hidden variables
    updateOverallChangesInHiddenVariables();
    RCTOC(timer,RCT_4);
    if (verb > 0)
        progress_bar(mymodel.nr_classes);

//	if (skip_class >= 0)
//		std::cerr << " Class " << skip_class << " replaced due to inactivity." << std::endl;
}

void MlOptimiser::centerClasses()
{
    // Don't do this for auto_refinement or multibody refinement
    if (mymodel.nr_bodies > 1 || do_split_random_halves)
        return;

    RFLOAT offset_range_pix = sampling.offset_range / mymodel.pixel_size;

    // 2D classes of helical segments: turn each by the in-plane angle of its segments' axes and centre it across
    // the axis by its centre of mass (helical_class_align.h), instead of moving its centre of mass in 2D (which
    // along the axis means nothing). VDAM keeps momenta of the references in Fourier space: there, only shift.
    // RELION_HELICAL_CLASS_CENTER=com: the centre of mass in 2D, as upstream.
    static const bool helical_com = [] { const char *e = getenv("RELION_HELICAL_CLASS_CENTER"); return e && std::string(e) == "com"; }();
    if (mymodel.ref_dim == 2 && helical_tube_outer_diameter > 0. && !helical_com)
    {
        std::vector<double> angles;
        angles.swap(helical_class_angles);
        if (angles.empty())
            helicalClassAngles(angles);
        double sum_turn = 0., max_turn = 0., sum_shift = 0., max_shift = 0.;
        int n = 0;
        for (int iclass = 0; iclass < mymodel.nr_classes; iclass++)
        {
            if (mymodel.pdf_class[iclass] == 0.) continue;
            // Each turn interpolates the class once more: not for less than a quarter of a degree
            double angle = angles[iclass];
            if (do_grad || std::isnan(angle) || ABS(angle) < 0.25)
                angle = 0.;
            const double offset = XMIPP_MIN(offset_range_pix, XMIPP_MAX(-offset_range_pix,
                    helixalign::offsetAcross(mymodel.Iref[iclass], angle)));
            if (do_grad)
            {
                // Prevent small "vibrations", as below
                if (ABS(offset) < XMIPP_MAX(0.01 * particle_diameter / mymodel.pixel_size, 2))
                    continue;
                MultidimArray<Complex> aux = mymodel.Igrad1[iclass];
                shiftImageInContinuousFourierTransform(aux, mymodel.Igrad1[iclass],
                                                       mymodel.ori_size * mymodel.padding_factor, 0., -offset, 0.);
                if (mymodel.pseudo_halfsets)
                {
                    aux = mymodel.Igrad1[iclass + mymodel.nr_classes];
                    shiftImageInContinuousFourierTransform(aux, mymodel.Igrad1[iclass + mymodel.nr_classes],
                                                           mymodel.ori_size * mymodel.padding_factor, 0., -offset, 0.);
                }
            }
            helixalign::apply(mymodel.Iref[iclass], angle, offset);
            n++;
            sum_turn += ABS(angle);
            max_turn = XMIPP_MAX(max_turn, ABS(angle));
            sum_shift += ABS(offset);
            max_shift = XMIPP_MAX(max_shift, ABS(offset));
        }
        if (verb > 0 && n > 0)
            std::cout << " Helical classes turned by the in-plane angle of their segments (mean " << sum_turn / n << ", max "
                      << max_turn << " degrees) and centred across the axis (mean " << sum_shift / n * mymodel.pixel_size
                      << ", max " << max_shift * mymodel.pixel_size << " A)" << std::endl;
        return;
    }

    // Shift all classes to their center-of-mass, and store all center-of-mass in coms vector
    for (int iclass = 0; iclass < mymodel.nr_classes; iclass++)
    {
        if (do_fix_classes && mymodel.pdf_class[iclass] == 0.) continue;
        Matrix1D< RFLOAT > my_com;
        mymodel.Iref[iclass].centerOfMass(my_com);
        // Maximum number of pixels to shift center-of-mass is the current search range of translations
        if (my_com.module() > offset_range_pix)
            my_com *= offset_range_pix/my_com.module();
        my_com *= -1;

        // Prevent small "vibrations", which seem to cause mismatches between momenta and ref
        if (do_grad &&
            my_com.module() < XMIPP_MAX(0.01 * particle_diameter / mymodel.pixel_size, 2))
            continue;

#ifdef RELION_USE_FINUFFT
        // RELION_MAP_INTERPOLATION=nufft: the same shift, exact
        if (ExactMap3D::use(mymodel.Iref[iclass], "class centring"))
        {
            Matrix2D<RFLOAT> T;
            translation3DMatrix(XX(my_com), YY(my_com), mymodel.Iref[iclass].getDim() == 3 ? ZZ(my_com) : 0., T);
            const ExactMap3D em(mymodel.Iref[iclass], nr_threads);
            em.applyGeometry(mymodel.Iref[iclass], T, IS_NOT_INV, nr_threads);
        }
        else
#endif
        {
        MultidimArray<RFLOAT> aux = mymodel.Iref[iclass];
        translate(aux, mymodel.Iref[iclass], my_com, DONT_WRAP, (RFLOAT)0.);
        }

//		std::cout << "CENTER CLASS " << iclass << " " << XX(my_com) << " " << YY(my_com) << " " << ZZ(my_com) << std::endl;

        if (do_grad)
        {
            MultidimArray<Complex > aux = mymodel.Igrad1[iclass];
            RFLOAT x(XX(my_com)), y(YY(my_com)), z(0);
            if (mymodel.Iref[iclass].getDim() == 3)
                z = ZZ(my_com);
            shiftImageInContinuousFourierTransform(aux, mymodel.Igrad1[iclass],
                                                   mymodel.ori_size * mymodel.padding_factor, x, y, z);

            if (mymodel.pseudo_halfsets)
                shiftImageInContinuousFourierTransform(aux, mymodel.Igrad1[iclass + mymodel.nr_classes],
                                                       mymodel.ori_size * mymodel.padding_factor, x, y, z);
        }
    }
}

void MlOptimiser::helicalClassAngles(std::vector<double> &angles)
{
    const int K = mymodel.nr_classes;
    angles.assign(K, std::numeric_limits<double>::quiet_NaN());
    MetaDataTable &md = mydata.MDimg;
    if (!md.containsLabel(EMDL_ORIENT_PSI_PRIOR))
        return;
    std::vector<std::vector<double> > d(K);
    FOR_ALL_OBJECTS_IN_METADATA_TABLE(md)
    {
        int iclass;
        RFLOAT psi, prior;
        md.getValue(EMDL_PARTICLE_CLASS, iclass);
        md.getValue(EMDL_ORIENT_PSI, psi);
        md.getValue(EMDL_ORIENT_PSI_PRIOR, prior);
        if (iclass >= 1 && iclass <= K && prior < 998.99)
            d[iclass - 1].push_back(psi - prior);
    }
    for (int k = 0; k < K; k++)
        angles[k] = helixalign::classAngle(d[k]);
}

int MlOptimiser::classAlignmentFreedom()
{
    // Search degrees of freedom from the symmetry: 6 (C1), 2 (Cn with n >= 2, or helical), 0 (Dn, T, O, I: the symmetry fixes the orientation)
    int nr_freedom = 6; // default C1
    if ( (do_helical_refine) && (!ignore_helical_symmetry) )
    {
        nr_freedom = 2;
    }
    else if (sampling.fn_sym != "C1" && sampling.fn_sym != "c1")
    {
        SymList SL;
        int pgGroup, pgOrder;
        if (SL.isSymmetryGroup(sampling.fn_sym, pgGroup, pgOrder))
        {
            if (pgGroup == pg_CN)
            {
                if (pgOrder >= 2)
                    nr_freedom = 2;
                else
                    nr_freedom = 6;
            }
            else if (pgGroup == pg_CI || pgGroup == pg_CS)
            {
                nr_freedom = 6; // or could be 0; C1 and Cs have no symmetry
            }
            else
            {
                // Dn, T, O, I: skip alignment (symmetry fixes orientation)
                nr_freedom = 0;
            }
        }
    }
    return nr_freedom;
}

void MlOptimiser::applyMapAlignmentToParticle(long int part_id, int nr_freedom,
        RFLOAT best_rot, RFLOAT best_tilt, RFLOAT best_psi,
        RFLOAT best_dx, RFLOAT best_dy, RFLOAT best_dz)
{
    const bool has_z = (mymodel.data_dim == 3 || mydata.is_tomo);

    RFLOAT rot, tilt, psi, dx, dy, dz;
    mydata.MDimg.getValue(EMDL_ORIENT_ROT, rot, part_id);
    mydata.MDimg.getValue(EMDL_ORIENT_TILT, tilt, part_id);
    mydata.MDimg.getValue(EMDL_ORIENT_PSI, psi, part_id);
    mydata.MDimg.getValue(EMDL_ORIENT_ORIGIN_X_ANGSTROM, dx, part_id);
    mydata.MDimg.getValue(EMDL_ORIENT_ORIGIN_Y_ANGSTROM, dy, part_id);
    dz = 0.;
    if (has_z)
        mydata.MDimg.getValue(EMDL_ORIENT_ORIGIN_Z_ANGSTROM, dz, part_id);

    const RFLOAT dx_old = dx, dy_old = dy, dz_old = dz;
    applyInverseOrientationAdjustment(
        nr_freedom,
        best_rot, best_tilt, best_psi,
        best_dx, best_dy, best_dz,
        rot, tilt, psi, dx, dy, dz);

    if (!has_z)
    {
        // The offsets of 2D particle images are in the image plane, but the map was moved in
        // 3D: the image-plane offset that follows from a 3D shift t depends on the particle's
        // (new) orientation, it is the first two components of A * t. Subtracting t from the
        // offsets, as for 3D data, left the particles inconsistent with the aligned map.
        Matrix2D<RFLOAT> A;
        Euler_angles2matrix(rot, tilt, psi, A);
        const RFLOAT tx = (nr_freedom == 6) ? best_dx : 0.;
        const RFLOAT ty = (nr_freedom == 6) ? best_dy : 0.;
        const RFLOAT tz = best_dz;
        dx = dx_old + A(0, 0) * tx + A(0, 1) * ty + A(0, 2) * tz;
        dy = dy_old + A(1, 0) * tx + A(1, 1) * ty + A(1, 2) * tz;
    }

    mydata.MDimg.setValue(EMDL_ORIENT_ROT, rot, part_id);
    mydata.MDimg.setValue(EMDL_ORIENT_TILT, tilt, part_id);
    mydata.MDimg.setValue(EMDL_ORIENT_PSI, psi, part_id);
    mydata.MDimg.setValue(EMDL_ORIENT_ORIGIN_X_ANGSTROM, dx, part_id);
    mydata.MDimg.setValue(EMDL_ORIENT_ORIGIN_Y_ANGSTROM, dy, part_id);
    if (has_z)
        mydata.MDimg.setValue(EMDL_ORIENT_ORIGIN_Z_ANGSTROM, dz, part_id);

    // The priors move with the offsets
    // 999 = no prior: getValue leaves the value as it is when the column is missing, and an
    // uninitialised value below 999 gave half-2 particles a random offset prior
    RFLOAT prior_x = 999., prior_y = 999., prior_z = 999.;
    mydata.MDimg.getValue(EMDL_ORIENT_ORIGIN_X_PRIOR_ANGSTROM, prior_x, part_id);
    mydata.MDimg.getValue(EMDL_ORIENT_ORIGIN_Y_PRIOR_ANGSTROM, prior_y, part_id);
    if (prior_x < 999.)
    {
        prior_x += dx - dx_old;
        prior_y += dy - dy_old;
        mydata.MDimg.setValue(EMDL_ORIENT_ORIGIN_X_PRIOR_ANGSTROM, prior_x, part_id);
        mydata.MDimg.setValue(EMDL_ORIENT_ORIGIN_Y_PRIOR_ANGSTROM, prior_y, part_id);
        if (has_z)
        {
            mydata.MDimg.getValue(EMDL_ORIENT_ORIGIN_Z_PRIOR_ANGSTROM, prior_z, part_id);
            if (prior_z < 999.)
            {
                prior_z += dz - dz_old;
                mydata.MDimg.setValue(EMDL_ORIENT_ORIGIN_Z_PRIOR_ANGSTROM, prior_z, part_id);
            }
        }
    }
}

void MlOptimiser::applyClassAlignmentToParticles(int iclass, int nr_freedom,
        RFLOAT best_rot, RFLOAT best_tilt, RFLOAT best_psi,
        RFLOAT best_dx, RFLOAT best_dy, RFLOAT best_dz)
{
    FOR_ALL_OBJECTS_IN_METADATA_TABLE(mydata.MDimg)
    {
        int this_class;
        mydata.MDimg.getValue(EMDL_PARTICLE_CLASS, this_class, current_object);
        if (this_class != iclass + 1) continue; // 1-indexed
        applyMapAlignmentToParticle(current_object, nr_freedom, best_rot, best_tilt, best_psi,
                                    best_dx, best_dy, best_dz);
    }
}

void MlOptimiser::alignClasses()
{
    if (mymodel.nr_bodies > 1 || do_split_random_halves)
        return;

    if (mymodel.nr_classes <= 1)
        return;

    // alignMapToMap is a 3D search throughout - a 3D Projector, ZYZ Euler angles
    // and 4x4 matrices - so it cannot be pointed at 2D class averages.  Doing so
    // aborted in applyGeometry with "2D transformation matrix is not 3x3" as soon
    // as a non-zero rotation was found.  This matches the --align_classes help
    // text, which already scopes the option to Class3D.
    if (mymodel.ref_dim != 3)
        return;

    // Identify the largest class
    int iclass_ref = 0;
    RFLOAT max_pdf = mymodel.pdf_class[0];
    for (int iclass = 1; iclass < mymodel.nr_classes; iclass++)
    {
        if (mymodel.pdf_class[iclass] > max_pdf)
        {
            max_pdf = mymodel.pdf_class[iclass];
            iclass_ref = iclass;
        }
    }

    const int nr_freedom = classAlignmentFreedom();

    if (nr_freedom == 0)
        return;

    std::cout << " Aligning " << mymodel.nr_classes << " classes to class " << iclass_ref + 1
              << " (largest) with " << ((nr_freedom == 2) ? "2" : "6")
              << " DOF ..." << std::endl;

    RFLOAT maxres = mymodel.current_resolution;
    gpurec::ScopedDownsampleCache gpu_ds_cache(gpurec::requested() && gpurec::gpuRequested());
    const AlignMapReference prepared_ref = prepareAlignReference(
        mymodel.Iref[iclass_ref], mymodel.pixel_size, maxres, nr_threads, false);
    // For each other class, align to the largest class
    for (int iclass = 0; iclass < mymodel.nr_classes; iclass++)
    {
        if (iclass == iclass_ref) continue;
        if (do_fix_classes && mymodel.pdf_class[iclass] == 0.) continue;

        std::cout << "  Aligning class " << iclass + 1 << " to class " << iclass_ref + 1 << " ..." << std::endl;

        RFLOAT best_rot, best_tilt, best_psi, best_dx, best_dy, best_dz;

        alignCuboidMapToMap(
            mymodel.Iref[iclass],
            mymodel.Iref[iclass_ref],
            nr_freedom,
            mymodel.pixel_size,
            maxres,
            3,                           // search_range: ±3 steps
            1.,                          // search_step_rot (degrees)
            1.,                          // search_step_trans (Angstrom)
            best_rot, best_tilt, best_psi,
            best_dx, best_dy, best_dz,
            nr_threads,
            true,
            false,
            &prepared_ref);

        std::cout << "   Best: rot=" << best_rot << " tilt=" << best_tilt
                  << " psi=" << best_psi << " dx=" << best_dx
                  << " dy=" << best_dy << " dz=" << best_dz << std::endl;

        // Apply the cumulative alignment to all particles in this class
        applyClassAlignmentToParticles(iclass, nr_freedom, best_rot, best_tilt, best_psi, best_dx, best_dy, best_dz);
    }

    std::cout << " Done aligning classes." << std::endl;
}

void MlOptimiser::maximizationOtherParameters()
{
    // Note that reconstructions are done elsewhere!
#ifdef DEBUG
    std::cerr << "Entering maximizationOtherParameters" << std::endl;
#endif

    RCTIC(timer,RCT_5);
    // Calculate total sum of weights, and average CTF for each class (for SSNR estimation)
    RFLOAT sum_weight = 0.;
    for (int iclass = 0; iclass < mymodel.nr_classes; iclass++)
        sum_weight += wsum_model.pdf_class[iclass];

    // For multi-body refinement: it is possible we haven't done any bodies anymore, so sum_weight is zero
    // in that case we need to leave all parameters as they were
    if (sum_weight < XMIPP_EQUAL_ACCURACY)
        return;

    RFLOAT my_mu = mu;
    if (!do_grad || subset_size == -1)
        my_mu = 0.;

    // Update average norm_correction, don't update norm corrections anymore for multi-body refinements!
    if (do_norm_correction  && mymodel.nr_bodies == 1)
    {
        mymodel.avg_norm_correction *= my_mu;
        mymodel.avg_norm_correction += (1. - my_mu) * wsum_model.avg_norm_correction / sum_weight;
    }

    // Don't update scales in maxCC or in multi-body refinement
    if (do_scale_correction && !( (iter==1 && do_firstiter_cc) || do_always_cc || mymodel.nr_bodies > 1 ) )
    {
        for (int igroup = 0; igroup < mymodel.nr_groups; igroup++)
        {
            mymodel.scale_correction[igroup] *= my_mu;
            if (wsum_model.wsum_reference_power[igroup] > 0.)
                mymodel.scale_correction[igroup] += (1. - my_mu) * wsum_model.wsum_signal_product[igroup] / wsum_model.wsum_reference_power[igroup];
            else
                mymodel.scale_correction[igroup] += (1. - my_mu);
        }

        // TODO! Avoid extremities in scale estimates, because they lead to catastrophic events and instabilities in refinement
        // Let's exclude anything bigger than 5x the median or smaller than 1/5 of the median...
        // Use the median instead of the mean, because it is much more robust to outliers.
        std::vector<RFLOAT> sorted = mymodel.scale_correction;
        std::sort(sorted.begin(), sorted.end());
        RFLOAT median = sorted[mymodel.nr_groups / 2];

        RFLOAT avg_scale_correction = 0., nr_part = 0.;
        for (int igroup = 0; igroup < mymodel.nr_groups; igroup++)
        {

            if (mymodel.scale_correction[igroup] > 5. * median)
                mymodel.scale_correction[igroup] = 5. * median;
            else if (mymodel.scale_correction[igroup] < median / 5.)
                mymodel.scale_correction[igroup] =  median / 5.;

            avg_scale_correction += (RFLOAT)(mymodel.nr_particles_per_group[igroup]) * mymodel.scale_correction[igroup];
            nr_part += (RFLOAT)(mymodel.nr_particles_per_group[igroup]);
        }

        // Constrain average scale_correction to one.
        avg_scale_correction /= nr_part;
        for (int igroup = 0; igroup < mymodel.nr_groups; igroup++)
        {
            mymodel.scale_correction[igroup] /= avg_scale_correction;
//#define DEBUG_UPDATE_SCALE
#ifdef DEBUG_UPDATE_SCALE
            if (verb > 0)
            {
                std::cerr<< "Group "<<igroup+1<<": scale_correction= "<<mymodel.scale_correction[igroup]<<std::endl;
                for (int i = 0; i < XSIZE(wsum_model.wsum_reference_power[igroup]); i++)
                    if (wsum_model.wsum_reference_power[igroup](i)> 0.)
                        std::cerr << " i= " << i << " XA= " << wsum_model.wsum_signal_product[igroup](i)
                                            << " A2= " << wsum_model.wsum_reference_power[igroup](i)
                                            << " XA/A2= " << wsum_model.wsum_signal_product[igroup](i)/wsum_model.wsum_reference_power[igroup](i) << std::endl;

            }
#endif
        }

    }
    RCTOC(timer,RCT_5);
    RCTIC(timer,RCT_6);
    // Update model.pdf_class vector (for each k)
    RFLOAT pdf_class_sum = 0;
    for (int iclass = 0; iclass < mymodel.nr_classes; iclass++)
    {
        // Update pdf_class (for SGD: update with taking mu into account! For non-SGD: mu equals zero)
        mymodel.pdf_class[iclass] *= my_mu;
        mymodel.pdf_class[iclass] += (1. - my_mu) * wsum_model.pdf_class[iclass] / sum_weight;

        // for 2D also update priors of translations for each class!
        if (mymodel.ref_dim == 2)
        {
            if (wsum_model.pdf_class[iclass] > 0.)
            {
                mymodel.prior_offset_class[iclass] *= my_mu;
                mymodel.prior_offset_class[iclass] += (1. - my_mu) * wsum_model.prior_offset_class[iclass] / sum_weight;
            }
            else
                mymodel.prior_offset_class[iclass].initZeros();
        }
        pdf_class_sum += mymodel.pdf_class[iclass];
    }
    if (pdf_class_sum > 0.)
        for (int iclass = 0; iclass < mymodel.nr_classes; iclass++)
            mymodel.pdf_class[iclass] /= pdf_class_sum;

    for (int iclass = 0; iclass < mymodel.nr_classes * mymodel.nr_bodies; iclass++)
    {
        // Use sampling.NrDirections() to include all directions (also those with zero prior probability for any given image)
        if (!(do_skip_align || do_skip_rotate))
        {
            for (int idir = 0; idir < sampling.NrDirections(); idir++)
            {
                if (do_som)
                    mymodel.pdf_direction[iclass](idir) = 1;
                else {
                    mymodel.pdf_direction[iclass](idir) *= my_mu;
                    mymodel.pdf_direction[iclass](idir) +=
                            (1. - my_mu) * wsum_model.pdf_direction[iclass](idir) / sum_weight;
                }
            }
        }
    }

    // Update sigma2_offset
    // Factor 2 because of the 2-dimensionality of the xy-plane
    if (!fix_sigma_offset && mymodel.nr_bodies == 1)
    {
        mymodel.sigma2_offset *= my_mu;
        if (mymodel.data_dim == 3 || mydata.is_tomo)
        {
            if ( (do_helical_refine) && (!ignore_helical_symmetry) )
                mymodel.sigma2_offset += (1. - my_mu) * (wsum_model.sigma2_offset) / (2. * sum_weight);
            else
                mymodel.sigma2_offset += (1. - my_mu) * (wsum_model.sigma2_offset) / (3. * sum_weight);
        }
        else
        {
            if ( (do_helical_refine) && (!ignore_helical_symmetry) )
                mymodel.sigma2_offset += (1. - my_mu) * (wsum_model.sigma2_offset) / (1. * sum_weight);
            else
                mymodel.sigma2_offset += (1. - my_mu) * (wsum_model.sigma2_offset) / (2. * sum_weight);
        }

        // Impose lower bound for offset sigma square
        if (mymodel.sigma2_offset < min_sigma2_offset)
            mymodel.sigma2_offset = min_sigma2_offset;
    }

    // TODO: update estimates for sigma2_rot, sigma2_tilt and sigma2_psi!
    RCTOC(timer,RCT_6);
    RCTIC(timer,RCT_7);
    // Also refrain from updating sigma_noise after the first iteration with first_iter_cc!
    if (!fix_sigma_noise && !((iter == 1 && do_firstiter_cc) || do_always_cc) )
    {
        bool do_subtomo_correction = wsum_model.sumw_stMulti[0].sum() > 0.;
        for (int igroup = 0; igroup < mymodel.nr_optics_groups; igroup++)
        {
            RFLOAT tsum = wsum_model.sigma2_noise[igroup].sum();
            if(tsum!=0)
            {
                // Factor 2 because of the 2-dimensionality of the complex-plane
                FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(mymodel.sigma2_noise[igroup])
                {
                    DIRECT_MULTIDIM_ELEM(mymodel.sigma2_noise[igroup], n) *= my_mu;

                    if (do_subtomo_correction && DIRECT_MULTIDIM_ELEM(wsum_model.sumw_stMulti[igroup], n) > 0.)
                    {
                        // If wsum_model.sumw_stMulti is zero, just keep the old sigma2_noise
                        DIRECT_MULTIDIM_ELEM(mymodel.sigma2_noise[igroup], n) +=
                                (1. - my_mu) * DIRECT_MULTIDIM_ELEM(wsum_model.sigma2_noise[igroup], n) /
                                (2. * DIRECT_MULTIDIM_ELEM(wsum_model.sumw_stMulti[igroup], n) );
                    }
                    else
                    {
                        DIRECT_MULTIDIM_ELEM(mymodel.sigma2_noise[igroup], n) +=
                                (1. - my_mu) * DIRECT_MULTIDIM_ELEM(wsum_model.sigma2_noise[igroup], n) /
                                (2. * wsum_model.sumw_group[igroup] * DIRECT_MULTIDIM_ELEM(Npix_per_shell, n));
                    }

                    // Watch out for all-zero sigma2 in case of CTF-premultiplication!
                    if (mydata.hasCtfPremultiplied())
                        DIRECT_MULTIDIM_ELEM(mymodel.sigma2_noise[igroup], n) = XMIPP_MAX(DIRECT_MULTIDIM_ELEM(mymodel.sigma2_noise[igroup], n), 1e-15);

                    // With unequal box sizes and pixel sizes in optics groups, some pixels in the 1D-spectra may contain zeros:
                    // in that case, set sigma2_noise to the value in the previous pixel.
                    if (DIRECT_MULTIDIM_ELEM(mymodel.sigma2_noise[igroup], n) < 1e-14 && n > 0)
                    {
                        DIRECT_MULTIDIM_ELEM(mymodel.sigma2_noise[igroup], n) = DIRECT_MULTIDIM_ELEM(mymodel.sigma2_noise[igroup], n-1);
                    }
                }
            }
        }
    }

    RCTOC(timer,RCT_7);
    RCTIC(timer,RCT_8);
    // After the first iteration the references are always CTF-corrected
    if (do_ctf_correction)
        refs_are_ctf_corrected = true;

    // Some statistics to output
    mymodel.LL = 	wsum_model.LL;
    if ((iter==1 && do_firstiter_cc) || do_always_cc)
        mymodel.LL /= sum_weight; // this now stores the average ccf
    mymodel.ave_Pmax = wsum_model.ave_Pmax / sum_weight;

    // After the first, special iteration, apply low-pass filter of -ini_high again
    if (iter == 1 && do_firstiter_cc)
    {
        initialLowPassFilterReferences();
        if (ini_high > 0.)
        {
            // Adjust the tau2_class and data_vs_prior_class, because they were calculated on the unfiltered maps
            // This is merely a matter of having correct output in the model.star file (these values are not used in the calculations)
            RFLOAT radius = mymodel.ori_size * mymodel.pixel_size / ini_high;
            radius -= WIDTH_FMASK_EDGE / 2.;
            RFLOAT radius_p = radius + WIDTH_FMASK_EDGE;

            for (int iclass = 0; iclass < mymodel.nr_classes; iclass++)
            {
                for (int rr = 0; rr < XSIZE(mymodel.tau2_class[iclass]); rr++)
                {
                    RFLOAT r = (RFLOAT)rr;
                    if (r < radius)
                        continue;
                    else if (r > radius_p)
                    {
                        DIRECT_A1D_ELEM(mymodel.tau2_class[iclass], rr) = 0.;
                        DIRECT_A1D_ELEM(mymodel.data_vs_prior_class[iclass], rr) = 0.;
                    }
                    else
                    {
                        RFLOAT raisedcos = 0.5 - 0.5 * cos(PI * (radius_p - r) / WIDTH_FMASK_EDGE);
                        DIRECT_A1D_ELEM(mymodel.tau2_class[iclass], rr) *= raisedcos * raisedcos;
                        DIRECT_A1D_ELEM(mymodel.data_vs_prior_class[iclass], rr) *= raisedcos * raisedcos;
                    }
                }
            }
        }

        if (do_generate_seeds && mymodel.nr_classes > 1)
        {
            // In the first CC-iteration only a single reference was used
            // Now copy this one reference to all K references, for seed generation in the second iteration
            for (int iclass = 1; iclass < mymodel.nr_classes; iclass++)
            {
                mymodel.tau2_class[iclass] =  mymodel.tau2_class[0];
                mymodel.data_vs_prior_class[iclass] = mymodel.data_vs_prior_class[0];
                mymodel.pdf_class[iclass] = mymodel.pdf_class[0] / mymodel.nr_classes;
                mymodel.pdf_direction[iclass] = mymodel.pdf_direction[0];
                mymodel.Iref[iclass] = mymodel.Iref[0];
            }
            mymodel.pdf_class[0] /= mymodel.nr_classes;
        }
        else if (!shared_ref_groups.empty())
            copySharedReferenceLeaders();
    }
    // The classes of a group have been seeded: they are ordinary classes from now on (also in model.star, so that
    // --continue does not seed them again)
    if (shared_ref_seed_iter)
    {
        mymodel.class_settings.seed_group.clear();
        shared_ref_seed_iter = false;
    }
    RCTOC(timer,RCT_8);
#ifdef DEBUG
    std::cerr << "Leaving maximizationOtherParameters" << std::endl;
#endif
}


int MlOptimiser::maximizationGradientParameters() {

    if (do_som) {
        wsum_model.som.normalize_activity();
        mymodel.som.update_edge_activities(wsum_model.som, mu);
        mymodel.som.update_node_activities(wsum_model.som, mu);
    }

    int skip_class = -1;
    int nr_active_classes = 0;
    float wsum_mode_pdf_class_sum = 0;
    for (int i = 0; i < mymodel.nr_classes; i ++) {
        wsum_mode_pdf_class_sum += wsum_model.pdf_class[i];
        if (mymodel.pdf_class[i] > 0.)
            nr_active_classes ++;
    }

    std::vector<float> avg_class_errors(mymodel.nr_classes * mymodel.nr_bodies, 0);
    for (int iclass = 0; iclass < mymodel.nr_classes * mymodel.nr_bodies; iclass++)
    {
        mymodel.class_age[iclass] += wsum_model.pdf_class[iclass]/wsum_mode_pdf_class_sum;

        if (mymodel.pdf_class[iclass] > 0. || mymodel.nr_bodies > 1)
        {
            if ((wsum_model.BPref[iclass].weight).sum() > XMIPP_EQUAL_ACCURACY)
            {
                wsum_model.BPref[iclass].reweightGrad();
                wsum_model.BPref[iclass].getFristMoment(
                        mymodel.Igrad1[iclass]);

                if (grad_pseudo_halfsets)
                {
                    int iclass_half = iclass + mymodel.nr_classes;
                    wsum_model.BPref[iclass_half].reweightGrad();
                    wsum_model.BPref[iclass_half].getFristMoment(
                            mymodel.Igrad1[iclass_half]);
                    wsum_model.BPref[iclass].getSecondMoment(
                            mymodel.Igrad2[iclass],
                            wsum_model.BPref[iclass_half].data);
                    wsum_model.BPref[iclass].applyMomenta(
                            mymodel.Igrad1[iclass],
                            mymodel.Igrad1[iclass_half],
                            mymodel.Igrad2[iclass]);
                }
                else
                {
                    MultidimArray<Complex> dummy;
                    wsum_model.BPref[iclass].getSecondMoment(
                            mymodel.Igrad2[iclass],
                            dummy);
                    wsum_model.BPref[iclass].applyMomenta(
                            mymodel.Igrad1[iclass],
                            dummy,
                            mymodel.Igrad2[iclass]);
                }

                RFLOAT avg_grad(0);
                for (unsigned i = 0; i < wsum_model.BPref[iclass].data.nzyxdim; i++)
                    avg_grad += norm(wsum_model.BPref[iclass].data.data[i]);
                avg_grad /= (RFLOAT) wsum_model.BPref[iclass].data.nzyxdim;

                avg_class_errors[iclass] = avg_grad * mymodel.pdf_class[iclass];
            }
        }
    }

    if (grad_ini_iter < iter && iter < grad_ini_iter + grad_inbetween_iter) {
        int drop_class_idx = -1, expand_class_idx = -1;

        // Determine the class with the largest average error to expand
        std::vector<unsigned> s = SomGraph::arg_sort(avg_class_errors, false);
        expand_class_idx = s[0];

        // Determine if a class should be dropped
        if (class_inactivity_threshold > 0) {
            std::vector<unsigned> idx = SomGraph::arg_sort(mymodel.pdf_class);
            int most_inactive = idx[0];
            if (mymodel.pdf_class[most_inactive] < class_inactivity_threshold/(float) nr_active_classes)
                drop_class_idx = most_inactive;
        }

        // If both drop and expand are set, replace drop with expand
        if (drop_class_idx != -1 && expand_class_idx != -1) {
            mymodel.reset_class(drop_class_idx, expand_class_idx);
            FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY1D(mymodel.Igrad1[drop_class_idx]) { // Dampen momentum
                mymodel.Igrad1[drop_class_idx].data[i].real *= 0.9;
                mymodel.Igrad1[drop_class_idx].data[i].imag *= 0.9;
            }
            mymodel.class_age[drop_class_idx] = mymodel.class_age[expand_class_idx] * 0.9;
            skip_class = drop_class_idx;
        }

        // If SOM, sometimes expand without a drop
        if (do_som && expand_class_idx != -1 &&
            mymodel.som.get_node_count() < mymodel.nr_classes &&
            iter - mymodel.last_som_add_iter > 3) {
            unsigned nn = mymodel.som.add_node(expand_class_idx, 0); //TODO Should be a parameter
            mymodel.reset_class(nn, expand_class_idx);
            FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY1D(mymodel.Igrad1[drop_class_idx]) { // Dampen momentum
                mymodel.Igrad1[nn].data[i].real *= 0.9;
                mymodel.Igrad1[nn].data[i].imag *= 0.9;
            }
            mymodel.class_age[nn] = mymodel.class_age[expand_class_idx] * 0.5;
            skip_class = nn;
            mymodel.last_som_add_iter = iter;
            std::cerr << "Expanding class " << expand_class_idx << std::endl;
        }
    }

    return skip_class;
}

// 1 up to edge, a raised cosine down to 0 over width, then 0 (as the circular solvent mask)
static RFLOAT softStep(RFLOAT x, RFLOAT edge, RFLOAT width)
{
    if (x < edge) return 1.;
    if (x > edge + width) return 0.;
    return 0.5 - 0.5 * cos(PI * (edge + width - x) / width);
}

void MlOptimiser::writeUnmaskedMaps(int random_subset)
{
    // Converged auto-refinements are not masked: their maps are the unmasked ones already
    if (!do_write_unmasked_maps || !do_solvent || has_converged || mymodel.ref_dim != 3 || mymodel.nr_bodies > 1 || iter < 0)
        return;
    // Only in the iterations whose maps write() writes
    if (do_grad && subset_size > 0 && (iter % write_every_grad_iter) != 0 && iter != nr_iter)
        return;

    FileName fn_root;
    fn_root.compose(fn_out + "_it", iter, "", 3);
    if (do_split_random_halves && !do_join_random_halves)
        fn_root += "_half" + integerToString(random_subset);
    for (int iclass = 0; iclass < mymodel.nr_classes; iclass++)
    {
        std::shared_ptr<Image<RFLOAT> > pimg = std::make_shared<Image<RFLOAT> >();
        (*pimg)() = mymodel.Iref[iclass];
        pimg->setSamplingRateInHeader(mymodel.pixel_size);
        FileName fn_img;
        fn_img.compose(fn_root + "_class", iclass + 1, "", 3);
        fn_img += "_unmasked.mrc";
        AsyncFileWriter::instance().submit([pimg, fn_img] { pimg->write(fn_img); });
    }
}

void MlOptimiser::solventFlatten()
{
#ifdef DEBUG
    std::cerr << "Entering MlOptimiser::solventFlatten" << std::endl;
#endif

    // If we're doing multibody refinement: don't do solvent flattening anymore. This is already done per body
    if (mymodel.nr_bodies > 1)
        return;

    // First read solvent mask from disc (or reuse cached static mask), or pre-calculate it
    Image<RFLOAT> Isolvent, Isolvent2, Ilowpass;
    const MultidimArray<RFLOAT> *p_solvent = nullptr;
    if (fn_mask == "None")
    {
        // Jun09,2015 - Shaoda, Helical refinement
        // Solvent flatten for helices has already been done in 'makeHelicalReferenceInRealSpace()'
        if (do_helical_refine && mymodel.ref_dim == 3)
        {
            if (ignore_helical_symmetry)
            {
                createCylindricalReference(
                        Isolvent(),
                        XSIZE(mymodel.Iref[0]),
                        helical_tube_inner_diameter / mymodel.pixel_size,
                        helical_tube_outer_diameter / mymodel.pixel_size,
                        width_mask_edge,
                        ZSIZE(mymodel.Iref[0])); // as deep as a cuboid reference
                // As long as the mask diameter along the helical axis (Z), as the particles
                if (helical_cylindrical_mask)
                {
                    const RFLOAT half_length = particle_diameter / (2. * mymodel.pixel_size);
                    #pragma omp parallel for collapse(2) schedule(static) num_threads(nr_threads) if(nr_threads > 1 && MULTIDIM_SIZE(Isolvent()) >= 65536)
                    for (long int k = STARTINGZ(Isolvent()); k <= FINISHINGZ(Isolvent()); k++)
                        for (long int i = STARTINGY(Isolvent()); i <= FINISHINGY(Isolvent()); i++)
                            for (long int j = STARTINGX(Isolvent()); j <= FINISHINGX(Isolvent()); j++)
                                A3D_ELEM(Isolvent(), k, i, j) *= softStep(ABS(k), half_length, width_mask_edge);
                }
                p_solvent = &Isolvent();
            }
            // else: uniform all-ones mask — skip allocating or multiplying by 1.0
        }
        else if (helical_cylindrical_mask && mymodel.ref_dim == 2 && helical_tube_outer_diameter > 0.)
        {
            // 2D classes of helical segments (helical axis along X): as wide as the tube and as long
            // as the mask diameter, as the particles. With --helical_auto_diameter, let class references
            // span up to particle_diameter while per-class tubes in class_masks bound each class's width.
            Isolvent().resizeNoCp(1, ZSIZE(mymodel.Iref[0]), YSIZE(mymodel.Iref[0]), XSIZE(mymodel.Iref[0]));
            Isolvent().setXmippOrigin();
            const RFLOAT ref_outer_w = helical_auto_diameter ? std::max(helical_tube_outer_diameter, particle_diameter) : helical_tube_outer_diameter;
            const RFLOAT half_length = particle_diameter / (2. * mymodel.pixel_size);
            const RFLOAT half_width = ref_outer_w / (2. * mymodel.pixel_size);
            #pragma omp parallel for collapse(2) schedule(static) num_threads(nr_threads) if(nr_threads > 1 && MULTIDIM_SIZE(Isolvent()) >= 65536)
            for (long int k = STARTINGZ(Isolvent()); k <= FINISHINGZ(Isolvent()); k++)
                for (long int i = STARTINGY(Isolvent()); i <= FINISHINGY(Isolvent()); i++)
                    for (long int j = STARTINGX(Isolvent()); j <= FINISHINGX(Isolvent()); j++)
                        A3D_ELEM(Isolvent(), k, i, j) = std::min(softStep(ABS(j), half_length, width_mask_edge),
                                                                 softStep(ABS(i), half_width, width_mask_edge));
            p_solvent = &Isolvent();
        }
        else
        {
            Isolvent().resizeNoCp(1, ZSIZE(mymodel.Iref[0]), YSIZE(mymodel.Iref[0]), XSIZE(mymodel.Iref[0]));
            Isolvent().setXmippOrigin();
            RFLOAT radius = (particle_diameter / (2. * mymodel.pixel_size));
            RFLOAT radius_p = radius + width_mask_edge;
            if (rectMaskAlongLength())
            {
                // Rectangular images (cuboid references): an ellipse (ellipsoid) whose long axis is the mask diameter
                const BoxEllipse ellipse(Isolvent(), radius, width_mask_edge);
                #pragma omp parallel for collapse(2) schedule(static) num_threads(nr_threads) if(nr_threads > 1 && MULTIDIM_SIZE(Isolvent()) >= 65536)
                for (long int k = STARTINGZ(Isolvent()); k <= FINISHINGZ(Isolvent()); k++)
                    for (long int i = STARTINGY(Isolvent()); i <= FINISHINGY(Isolvent()); i++)
                        for (long int j = STARTINGX(Isolvent()); j <= FINISHINGX(Isolvent()); j++)
                        {
                            const RFLOAT t = ellipse.edge(j, i, k);
                            A3D_ELEM(Isolvent(), k, i, j) = (t <= 0.) ? 1. : ((t >= 1.) ? 0. : 0.5 + 0.5 * cos(PI * t));
                        }
            }
            else
            {
                // The radius on the shortest side of a rectangular box (an ellipse with its proportions)
                RFLOAT sx = 1., sy = 1., sz = 1.;
                if (mymodel.isRect())
                    boxShapeScales(Isolvent(), sx, sy, sz);
                #pragma omp parallel for collapse(2) schedule(static) num_threads(nr_threads) if(nr_threads > 1 && MULTIDIM_SIZE(Isolvent()) >= 65536)
                for (long int k = STARTINGZ(Isolvent()); k <= FINISHINGZ(Isolvent()); k++)
                    for (long int i = STARTINGY(Isolvent()); i <= FINISHINGY(Isolvent()); i++)
                        for (long int j = STARTINGX(Isolvent()); j <= FINISHINGX(Isolvent()); j++)
                        {
                            RFLOAT r = sqrt((RFLOAT)((k*sz) * (k*sz) + (i*sy) * (i*sy) + (j*sx) * (j*sx)));
                            if (r < radius)
                                A3D_ELEM(Isolvent(), k, i, j) = 1.;
                            else if (r > radius_p)
                                A3D_ELEM(Isolvent(), k, i, j) = 0.;
                            else
                                A3D_ELEM(Isolvent(), k, i, j) = 0.5 - 0.5 * cos(PI * (radius_p - r) / width_mask_edge );
                        }
            }
            p_solvent = &Isolvent();
        }
    }
    else
    {
        struct stat st;
        const bool have_stat = (stat(fn_mask.c_str(), &st) == 0);
        const bool cache_hit = have_stat &&
                               cached_solvent_mask_fn_ == fn_mask &&
                               cached_solvent_mask_mtime_ == st.st_mtime &&
                               cached_solvent_mask_size_ == st.st_size &&
                               cached_solvent_mask_.sameShape(mymodel.Iref[0]);
        if (!cache_hit)
        {
            Isolvent.read(fn_mask);
            Isolvent().setXmippOrigin();

            const long int nsolv = MULTIDIM_SIZE(Isolvent());
            if (nsolv > 0)
            {
                RFLOAT vmin = Isolvent().data[0], vmax = Isolvent().data[0];
                const int nt_s = relionBulkThreads((size_t)nsolv);
                #pragma omp parallel for reduction(min:vmin) reduction(max:vmax) num_threads(nt_s) if(nt_s > 1)
                for (long int n = 0; n < nsolv; n++)
                {
                    const RFLOAT val = Isolvent().data[n];
                    if (val < vmin) vmin = val;
                    if (val > vmax) vmax = val;
                }
                if (vmin < 0. || vmax > 1.)
                    REPORT_ERROR("MlOptimiser::solventFlatten: ERROR solvent mask should contain values between 0 and 1 only...");
            }

            if (have_stat && Isolvent().sameShape(mymodel.Iref[0]))
            {
                cached_solvent_mask_fn_ = fn_mask;
                cached_solvent_mask_mtime_ = st.st_mtime;
                cached_solvent_mask_size_ = st.st_size;
                cached_solvent_mask_ = Isolvent();
                p_solvent = &cached_solvent_mask_;
            }
            else
            {
                p_solvent = &Isolvent();
            }
        }
        else
        {
            p_solvent = &cached_solvent_mask_;
        }
    }

    // Each class's own mask from --ref, inside the one above: a mask file (rlnSolventMaskName), or a tube with its
    // own diameters (rlnHelicalMaskTubeInner/OuterDiameter). "None" and "auto" (automatic masks) add nothing here.
    const MlModel::ClassSettings &cs = mymodel.class_settings;
    if (class_masks.empty() && mymodel.ref_dim == 3 && (!cs.mask.empty() || !cs.inner_diameter.empty() || !cs.outer_diameter.empty()))
    {
        class_masks.resize(mymodel.nr_classes);
        for (int k = 0; k < mymodel.nr_classes; k++)
        {
            const bool has_file = k < (int)cs.mask.size() && cs.mask[k] != "None" && cs.mask[k] != "auto";
            const bool has_in = k < (int)cs.inner_diameter.size() && cs.inner_diameter[k] >= 0.;
            const bool has_out = k < (int)cs.outer_diameter.size() && cs.outer_diameter[k] > 0.;
            std::string what;  // for the message
            if (has_file)
            {
                Image<RFLOAT> Imask;
                Imask.read(cs.mask[k]);
                Imask().setXmippOrigin();
                if (!Imask().sameShape(mymodel.Iref[0]))
                    REPORT_ERROR("ERROR: the mask of class " + integerToString(k + 1) + " (" + cs.mask[k] + ") is not of the size of the references");
                if (Imask().computeMin() < 0. || Imask().computeMax() > 1.)
                    REPORT_ERROR("ERROR: the mask of class " + integerToString(k + 1) + " (" + cs.mask[k] + ") must have values between 0 and 1");
                class_masks[k] = Imask();
                what = cs.mask[k];
            }
            else if (do_helical_refine && (has_in || has_out))
            {
                const RFLOAT din = classTubeDiameter(k, false), dout = classTubeDiameter(k, true);
                class_masks[k].resize(mymodel.Iref[0]);
                class_masks[k].setXmippOrigin();
                createCylindricalReference(class_masks[k], XSIZE(mymodel.Iref[0]), din / mymodel.pixel_size,
                                           dout / mymodel.pixel_size, width_mask_edge, ZSIZE(mymodel.Iref[0]));
                what = "a tube of " + (din > 0. ? floatToString(din) + " to " : std::string("up to ")) + floatToString(dout) + " A diameter";
            }
            if (verb > 0 && !what.empty())
                std::cout << " Class " << k + 1 << " reference masked with " << what << " (from the reference STAR file)" << std::endl;
        }
    }

    // 2D classes of helical segments: always measure each class's diameter (and with --helical_auto_diameter mask it with its own tube)
    if (mymodel.ref_dim == 2 && helical_tube_outer_diameter > 0. && !mydata.is_tomo)
        updateHelicalClassDiameters(class_masks);

    // Also read a second solvent mask if necessary
    if (fn_mask2 != "None")
    {
        Isolvent2.read(fn_mask2);
        Isolvent2().setXmippOrigin();
        if (!Isolvent2().sameShape(mymodel.Iref[0]))
            REPORT_ERROR("MlOptimiser::solventFlatten ERROR: second solvent mask is of incorrect size.");
    }

    // Also read a lowpass mask if necessary
    if (fn_lowpass_mask != "None" && mymodel.isRect())
        REPORT_ERROR("ERROR: --lowpass mask is not supported with rectangular images or volumes.");
    if (fn_lowpass_mask != "None")
    {
        Ilowpass.read(fn_lowpass_mask);
        Ilowpass().setXmippOrigin();
        if (!Ilowpass().sameShape(mymodel.Iref[0]))
            REPORT_ERROR("MlOptimiser::solventFlatten ERROR: second solvent mask is of incorrect size.");
    }

    for (int iclass = 0; iclass < mymodel.nr_classes; iclass++)
    {
        MultidimArray<RFLOAT> Itmp;
        if (fn_lowpass_mask != "None")
        {
            Itmp = mymodel.Iref[iclass];
            Itmp *= Ilowpass();
            lowPassFilterMap(Itmp, lowpass, mymodel.pixel_size);
        }

        const bool use_solv = (p_solvent != nullptr && p_solvent->sameShape(mymodel.Iref[iclass], true));
        if (p_solvent != nullptr && !use_solv)
            mymodel.Iref[iclass] *= (*p_solvent); // fallback if shape differs (same check as before)
        const bool has_auto = (iclass < (int)auto_masks.size() && auto_masks[iclass].sameShape(mymodel.Iref[iclass], true));
        const bool has_cls  = (iclass < (int)class_masks.size() && class_masks[iclass].sameShape(mymodel.Iref[iclass], true));
        const long int nvox = MULTIDIM_SIZE(mymodel.Iref[iclass]);
        if (nvox > 0 && (use_solv || has_auto || has_cls))
        {
            RFLOAT * __restrict__ iref_d = MULTIDIM_ARRAY(mymodel.Iref[iclass]);
            const RFLOAT * __restrict__ solv_d = use_solv ? MULTIDIM_ARRAY(*p_solvent) : nullptr;
            const RFLOAT * __restrict__ auto_d = has_auto ? MULTIDIM_ARRAY(auto_masks[iclass]) : nullptr;
            const RFLOAT * __restrict__ cls_d  = has_cls  ? MULTIDIM_ARRAY(class_masks[iclass]) : nullptr;
            const int nt_m = relionBulkThreads((size_t)nvox);
            if (solv_d && !auto_d && !cls_d)
            {
                #pragma omp parallel for schedule(static) num_threads(nt_m) if(nt_m > 1)
                for (long int n = 0; n < nvox; n++)
                    iref_d[n] *= solv_d[n];
            }
            else if (solv_d && !auto_d && cls_d)
            {
                #pragma omp parallel for schedule(static) num_threads(nt_m) if(nt_m > 1)
                for (long int n = 0; n < nvox; n++)
                    iref_d[n] = (iref_d[n] * solv_d[n]) * cls_d[n];
            }
            else
            {
                #pragma omp parallel for schedule(static) num_threads(nt_m) if(nt_m > 1)
                for (long int n = 0; n < nvox; n++)
                {
                    RFLOAT v = iref_d[n];
                    if (solv_d) v *= solv_d[n];
                    if (auto_d) v *= auto_d[n];
                    if (cls_d)  v *= cls_d[n];
                    iref_d[n] = v;
                }
            }
        }

        if (fn_lowpass_mask != "None")
            mymodel.Iref[iclass] += Itmp;

        // Apply a second solvent mask if necessary
        // This may for example be useful to set the interior of icosahedral viruses to a constant density value that is higher than the solvent
        // Invert the solvent mask, so that an input mask can be given where 1 is the masked area and 0 is protein....
        if (fn_mask2 != "None")
            softMaskOutsideMap(mymodel.Iref[iclass], Isolvent2(), true);

    } // end for iclass
#ifdef DEBUG
    std::cerr << "Leaving MlOptimiser::solventFlatten" << std::endl;
#endif

}

void MlOptimiser::updateHelicalClassDiameters(std::vector<MultidimArray<RFLOAT> > &masks)
{
    const int K = mymodel.nr_classes;
    const RFLOAT apix = mymodel.pixel_size;
    // Dark stripes inside a filament are narrower than this; filter at ~35 A shape scale first
    const RFLOAT gap_px = 15. / apix;
    const RFLOAT shape_sigma_px = std::max((RFLOAT)0.7, (RFLOAT)(35. / (3.81 * apix)));
    helical_class_diameter.assign(K, -1.);
    for (int k = 0; k < K; k++)
        if (mymodel.pdf_class[k] > 0.)
            helical_class_diameter[k] = apix * helixalign::classDiameter(mymodel.Iref[k], gap_px, 0.1, 0.1, shape_sigma_px);
    if (!helical_auto_diameter || !helical_cylindrical_mask || fn_mask != "None")
        return;

    // A class's tube: its measured diameter, between dmin and dmax; it narrows to at most 75% per
    // iteration (the average is measured before masking, so a narrow tube does not narrow the next one), widens at
    // once. Late-gated (default iter >= 6, override via RELION_HELICAL_AUTO_DIAMETER_START) until classes stabilize.
    std::vector<RFLOAT> &d = mymodel.class_settings.outer_diameter;
    if ((int)d.size() != K)
        d.assign(K, helical_tube_outer_diameter);
    int start_iter = 6;
    if (const char *env = getenv("RELION_HELICAL_AUTO_DIAMETER_START"))
        if (env[0] != '\0')
            start_iter = std::max(0, std::atoi(env));
    if (iter < start_iter)
        return;
    const RFLOAT dmax = helical_auto_diameter ? std::max(helical_tube_outer_diameter, particle_diameter) : helical_tube_outer_diameter;
    const RFLOAT dmin = std::min(helical_tube_outer_diameter, std::max((RFLOAT)(6. * apix), (RFLOAT)40.));
    std::vector<RFLOAT> used;
    for (int k = 0; k < K; k++)
    {
        const RFLOAT prev = (d[k] > 0.) ? std::min(d[k], dmax) : dmax;
        const RFLOAT box_A = (YSIZE(mymodel.Iref[k]) > 0) ? (RFLOAT)YSIZE(mymodel.Iref[k]) * apix : dmax;
        if (helical_class_diameter[k] > 0. && std::isfinite(helical_class_diameter[k]) &&
            helical_class_diameter[k] < (RFLOAT)(0.85 * box_A))
        {
            const RFLOAT target = std::max(dmin, std::min(dmax, helical_class_diameter[k]));
            d[k] = (target < prev) ? std::max(target, (RFLOAT)(0.75 * prev)) : target;
        }
        else
        {
            const RFLOAT target = (helical_tube_outer_diameter > 0.) ? std::min(helical_tube_outer_diameter, dmax) : dmax;
            d[k] = (target < prev) ? std::max(target, (RFLOAT)(0.75 * prev)) : target;
        }
        if (mymodel.pdf_class[k] > 0.)
            used.push_back(d[k]);
    }
    // The class's tube across the axis (Y), inside the job's mask, which is as long as the mask diameter
    masks.resize(K);
    for (int k = 0; k < K; k++)
    {
        masks[k].resize(mymodel.Iref[k]);
        masks[k].setXmippOrigin();
        const RFLOAT half_width = d[k] / (2. * apix);
        FOR_ALL_ELEMENTS_IN_ARRAY2D(masks[k])
            A2D_ELEM(masks[k], i, j) = softStep(ABS(i), half_width, width_mask_edge);
    }
    if (verb > 0 && !used.empty())
    {
        std::sort(used.begin(), used.end());
        std::cout << " Helical class tubes (--helical_auto_diameter): median " << ROUND(used[used.size() / 2]) << " A, "
                  << ROUND(used.front()) << " to " << ROUND(used.back()) << " A over " << used.size() << " classes (at most "
                  << ROUND(dmax) << " A)" << std::endl;
    }
}

bool MlOptimiser::autoMaskThisIteration() const
{
    const bool is_class_mask = !do_split_random_halves;
    const RFLOAT eff_start = is_class_mask
        ? std::max(auto_mask_start_res, (RFLOAT)(2.5 * mymodel.pixel_size))
        : auto_mask_start_res;
    return do_auto_mask && (mymodel.ref_dim == 2 || mymodel.ref_dim == 3) && mymodel.nr_bodies == 1 &&
           (!is_class_mask || iter >= 6) &&
           mymodel.current_resolution > 0. && 1. / mymodel.current_resolution <= eff_start;
}

bool MlOptimiser::autoMaskClassResolution(int iclass, RFLOAT &resolution, RFLOAT &lowpass) const
{
    // The FSC between half-maps that goes with the class's SSNR (data_vs_prior): the SSNR of the
    // full map gives its FSC with the truth, SSNR / (1 + SSNR), and the FSC between half-maps is
    // FSC / (2 - FSC) of that, i.e. SSNR / (2 + SSNR)
    const MultidimArray<RFLOAT> &ssnr = mymodel.data_vs_prior_class[iclass];
    MultidimArray<RFLOAT> fsc;
    fsc.initZeros(XSIZE(ssnr));
    FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY1D(ssnr)
    {
        const RFLOAT d = XMIPP_MAX(0., DIRECT_A1D_ELEM(ssnr, i));
        DIRECT_A1D_ELEM(fsc, i) = d / (2. + d);
    }
    // The lowest frequency always has signal
    if (XSIZE(fsc) > 0)
        DIRECT_A1D_ELEM(fsc, 0) = 1.;

    resolution = autoMaskResolutionAtFsc(fsc, 0.143, mymodel.ori_size, mymodel.pixel_size);
    if (resolution < 0.)
        resolution = 2. * mymodel.pixel_size;
    lowpass = autoMaskResolutionAtFsc(fsc, 0.8, mymodel.ori_size, mymodel.pixel_size);
    if (lowpass < 0.)
        lowpass = 2. * mymodel.pixel_size;
    // With a mask column in --ref, only the classes marked "auto" get automatic masks
    const std::vector<std::string> &class_mask = mymodel.class_settings.mask;
    const bool wanted = class_mask.empty() || (iclass < (int)class_mask.size() && class_mask[iclass] == "auto");
    const RFLOAT eff_start = std::max(auto_mask_start_res, (RFLOAT)(2.5 * mymodel.pixel_size));
    return wanted && mymodel.pdf_class[iclass] > 0. && resolution <= eff_start;
}

void MlOptimiser::calculateAutoMaskOfClass(int iclass, RFLOAT resolution, RFLOAT lowpass, AutoMaskReport &report)
{
    const RFLOAT soft_px = (auto_mask_soft_edge >= 0.) ? auto_mask_soft_edge / mymodel.pixel_size : -1.;
    if ((int)auto_masks.size() != mymodel.nr_classes)
        auto_masks.resize(mymodel.nr_classes);
    // On the final iteration, alignClasses() rotates/shifts 3D classes just before masking,
    // so bypass asymmetric hysteresis against the pre-alignment mask frame.
    const bool was_aligned = (mymodel.ref_dim == 3 && do_align_classes && mymodel.nr_classes > 1 && iter == nr_iter);
    const MultidimArray<RFLOAT> *prev_ptr =
        (!was_aligned && auto_masks[iclass].sameShape(mymodel.Iref[iclass], true)) ? &auto_masks[iclass] : NULL;
    MultidimArray<RFLOAT> next_mask;
    if (mymodel.ref_dim == 2)
    {
        AutoMask2DOptions opt2d;
        opt2d.lowpass = lowpass;
        opt2d.min_lowpass = 35.;
        opt2d.extend_angst = 18.;
        opt2d.soft_edge = soft_px;
        opt2d.mass = auto_mask_mass;
        opt2d.helix_tube_diam = (helical_tube_outer_diameter > 0.) ? helical_tube_outer_diameter : -1.;
        autoMask2DClass(mymodel.Iref[iclass], mymodel.pixel_size, resolution, opt2d, next_mask, prev_ptr, &report, nr_threads);
    }
    else
    {
        AutoMask3DOptions opt3d;
        opt3d.lowpass = lowpass;
        opt3d.min_lowpass = 30.;
        const long int min_box = std::min(XSIZE(mymodel.Iref[iclass]),
                                          std::min(YSIZE(mymodel.Iref[iclass]), ZSIZE(mymodel.Iref[iclass])));
        opt3d.extend_angst = std::min((RFLOAT)12., (RFLOAT)(0.10 * (double)min_box * mymodel.pixel_size));
        opt3d.soft_edge = soft_px;
        opt3d.mass = auto_mask_mass;
        if (do_helical_refine)
        {
            const RFLOAT tube_d = classTubeDiameter(iclass, true);
            opt3d.helix_tube_diam = (tube_d > 0.) ? tube_d : -1.;
            opt3d.helix_length_angst = (particle_diameter > 0.) ? particle_diameter : -1.;
        }
        autoMask3DClass(mymodel.Iref[iclass], mymodel.pixel_size, resolution, opt3d, next_mask, prev_ptr, &report, nr_threads);
    }
    auto_masks[iclass] = next_mask;
}

void MlOptimiser::printAutoMaskReport(int iclass, const AutoMaskReport &report) const
{
    std::cout << " Auto mask";
    if (mymodel.nr_classes > 1)
        std::cout << " of class " << iclass + 1;
    if (report.lowpass < 0. && report.mass == 0. && report.soft_edge == 0.)
    {
        std::cout << ": skipped (fallback to unmasked, resolution " << report.resolution << " A)" << std::endl;
        return;
    }
    std::cout << ": low-pass " << ((report.lowpass > 0.) ? floatToString(report.lowpass) + " A" : std::string("none"))
              << ", threshold " << report.threshold << ", " << ROUND(report.mass) << " kDa inside, soft edge "
              << report.soft_edge * mymodel.pixel_size << " A" << (report.soft_edge_optimised ? " (optimised)" : "")
              << " (resolution " << report.resolution << " A)" << std::endl;
}

void MlOptimiser::writeAutoMask(int iclass)
{
    if (iclass >= (int)auto_masks.size() || MULTIDIM_SIZE(auto_masks[iclass]) == 0)
        return;
    FileName fn_mask_out;
    fn_mask_out.compose(fn_out + "_it", iter, "", 3);
    if (mymodel.nr_classes > 1)
        fn_mask_out.compose(fn_mask_out + "_class", iclass + 1, "", 3);
    fn_mask_out += "_automask.mrc";
    Image<RFLOAT> Imask;
    Imask() = auto_masks[iclass];
    Imask.setStatisticsInHeader();
    Imask.setSamplingRateInHeader(mymodel.pixel_size);
    Imask.write(fn_mask_out);
}

void MlOptimiser::calculateAutoMasks()
{
    if (!autoMaskThisIteration())
        return;
    for (int iclass = 0; iclass < mymodel.nr_classes; iclass++)
    {
        RFLOAT resolution, lowpass;
        if (!autoMaskClassResolution(iclass, resolution, lowpass))
        {
            if (iclass < (int)auto_masks.size())
                auto_masks[iclass].clear();
            continue;
        }
        AutoMaskReport report;
        calculateAutoMaskOfClass(iclass, resolution, lowpass, report);
        if (verb > 0)
            printAutoMaskReport(iclass, report);
        writeAutoMask(iclass);
    }
}

void MlOptimiser::updateCurrentResolution()
{
#ifdef DEBUG
    std::cerr << "Entering MlOptimiser::updateCurrentResolution" << std::endl;
#endif
    {
        RFLOAT best_current_resolution = 0.;
        int nr_iter_wo_resol_gain_sum_bodies = 0;
        for (int ibody = 0; ibody < mymodel.nr_bodies; ibody++)
        {

            int maxres = 0;
            if (do_map)
            {
                // Set current resolution
                if (ini_high > 0. && (iter == 0 || (iter == 1 && do_firstiter_cc)))
                {
                    maxres = ROUND(mymodel.ori_size * mymodel.pixel_size / ini_high);
                }
                else
                {
                    // Calculate at which resolution shell the data_vs_prior drops below 1
                    int ires;
                    for (int iclass = 0; iclass < mymodel.nr_classes; iclass++)
                    {
                        int iclass_body = (mymodel.nr_bodies > 1) ? ibody: iclass;
                        for (ires = 1; ires < mymodel.ori_size/2; ires++)
                        {
                            if (DIRECT_A1D_ELEM(mymodel.data_vs_prior_class[iclass_body], ires) < 1.)
                                break;
                        }
                        // Subtract one shell to be back on the safe side
                        ires--;

                        if (do_split_random_halves && do_auto_refine)
                        {
                            // Let's also try and check from the high-res side. Sometimes phase-randomisation gives artefacts
                            int ires2;
                            for (ires2 = mymodel.ori_size/2-1; ires2 >= ires; ires2--)
                            {
                                if (DIRECT_A1D_ELEM(mymodel.data_vs_prior_class[iclass_body], ires2) > 1.)
                                    break;
                            }
                            if (ires2 > ires + 3)
                            {
                                if (verb > 0)
                                {
                                    float higher = mymodel.getResolutionAngstrom(ires2);
                                    float lower  = mymodel.getResolutionAngstrom(ires);
                                    if (mymodel.nr_bodies > 1)
                                    {
                                        std::cerr << " WARNING: For the " << ibody+1 << "th body:" << std::endl;
                                        std::cerr << " WARNING: FSC dipped below 0.5 and rose again. Using higher resolution of "
                                                  << higher << " A, instead of " << lower << " A." << std::endl;
                                        std::cerr << "          This is not necessarily a bad thing. Often it is caused by too tight masks." << std::endl;
                                    }
                                }
                                ires = ires2;
                            }
                        }

                        if (ires > maxres)
                            maxres = ires;
                    }

                    // Never allow smaller maxres than minres_map
                    maxres = XMIPP_MAX(maxres, minres_map);
                }
            }
            else
            {
                // If we are not doing MAP-estimation, set maxres to Nyquist
                maxres = mymodel.ori_size/2;
            }
            RFLOAT newres = mymodel.getResolution(maxres);

            // best resolution over all bodies
            best_current_resolution = XMIPP_MAX(best_current_resolution, newres);

            // Check whether resolution improved, if not increase nr_iter_wo_resol_gain
            //if (newres <= best_resol_thus_far)
            if (newres <= mymodel.current_resolution+0.0001) // Add 0.0001 to avoid problems due to rounding error
                nr_iter_wo_resol_gain_sum_bodies++;
            else
                nr_iter_wo_resol_gain = 0;

            // Store best resolution thus far (but no longer do anything with it anymore...)
            if (newres > best_resol_thus_far)
                best_resol_thus_far = newres;

        } // end for ibody

        // Set the new resolution to be the highest resolution over all bodies
        mymodel.current_resolution = best_current_resolution;

        if (nr_iter_wo_resol_gain_sum_bodies == mymodel.nr_bodies)
            nr_iter_wo_resol_gain++;
    }

#ifdef DEBUG
    std::cerr << "Leaving MlOptimiser::updateCurrentResolution" << std::endl;
#endif

}

void MlOptimiser::updateImageSizeAndResolutionPointers()
{

    // Increment the current_size
    // If we are far from convergence (in the initial stages of refinement) take steps of 25% the image size
    // Do this whenever the FSC at the current_size is larger than 0.2, but NOT when this is in combination with very low Pmax values,
    // in the latter case, over-marginalisation may lead to spuriously high FSCs (2 smoothed maps may look very similar at high-res: all zero!)
    //
    int maxres = mymodel.getPixelFromResolution(mymodel.current_resolution);
    if (mymodel.ave_Pmax > 0.1 && has_high_fsc_at_limit)
    {
        maxres += ROUND(0.25 * mymodel.ori_size / 2);
    }
    else
    {
        // If we are near our resolution limit, use incr_size (by default 10 shells)
        maxres += incr_size;
    }

    // Go back from resolution shells (i.e. radius) to image size, which are BTW always even...
    mymodel.current_size = maxres * 2;

    // Go all the way because resolution increase may be substantial
    if (do_use_all_data)
        mymodel.current_size = mymodel.ori_size;

    // current_size can never be larger than ori_size:
    mymodel.current_size = XMIPP_MIN(mymodel.current_size, mymodel.ori_size);

    // The current size is also used in wsum_model (in unpacking)
    wsum_model.current_size = mymodel.current_size;

    // Calculate number of pixels per resolution shell
    Npix_per_shell.initZeros(mymodel.ori_size / 2 + 1);
    MultidimArray<RFLOAT> aux;
    if (mymodel.isRect())
        aux.resize(mymodel.imgY(), mymodel.imgX() / 2 + 1);
    else if (mymodel.data_dim == 3)
        aux.resize(mymodel.ori_size, mymodel.ori_size, mymodel.ori_size / 2 + 1);
    else
        aux.resize(mymodel.ori_size, mymodel.ori_size / 2 + 1);
    FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM_RECT(aux)
    {
        int ires = mymodel.isRect() ? shellOf(kp, ip, jp) : ROUND(sqrt((RFLOAT)(kp*kp + ip*ip + jp*jp)));
        // TODO: better check for volume_refine, but the same still seems to hold... Half of the yz plane (either ip<0 or kp<0 is redundant at jp==0)
        // Exclude points beyond XSIZE(Npix_per_shell), and exclude half of the x=0 column that is stored twice in FFTW
        if (ires < mymodel.ori_size / 2 + 1 && !(jp==0 && ip < 0))
            Npix_per_shell(ires) += 1;
    }

    // Also set sizes for the images in all optics groups
    int nr_optics_groups = mydata.numberOfOpticsGroups();
    image_coarse_size.resize(nr_optics_groups);
    image_current_size.resize(nr_optics_groups);
    image_full_size.resize(nr_optics_groups);
    Mresol_fine.resize(nr_optics_groups);
    Mresol_coarse.resize(nr_optics_groups);
    for (int optics_group = 0; optics_group < nr_optics_groups; optics_group++)
    {

        RFLOAT my_pixel_size = mydata.getOpticsPixelSize(optics_group);
        int my_image_size = mydata.getOpticsNominalImageSize(optics_group);
        RFLOAT remap_sizes = (my_pixel_size * my_image_size) / (mymodel.pixel_size * mymodel.ori_size);

        image_full_size[optics_group] = my_image_size;
        // Remap from model size to mysize, and keep even!
        image_current_size[optics_group] = 2 * CEIL(0.5 * remap_sizes * mymodel.current_size);
        // Current size can never become bigger than original image size for this optics_group!
        image_current_size[optics_group] = XMIPP_MIN(my_image_size, image_current_size[optics_group]);

        int my_max_coarse_size = (max_coarse_size > 0) ?  remap_sizes * max_coarse_size : image_full_size[optics_group];

        // Update coarse_size
        if (strict_highres_exp > 0.)
        {
            // Strictly limit the coarse size to the one corresponding to strict_highres_exp
            image_coarse_size[optics_group] = 2 * ROUND((RFLOAT)(remap_sizes * mymodel.ori_size * mymodel.pixel_size / strict_highres_exp));
        }
        else if (adaptive_oversampling > 0.)
        {
            // Dependency of coarse_size on the angular sampling used in the first pass
            RFLOAT rotated_distance = (sampling.getAngularSampling() / 360.) * PI * particle_diameter;
            RFLOAT keepsafe_factor = (mymodel.ref_dim == 3) ? 1.2 : 1.5;
            RFLOAT coarse_resolution = rotated_distance / keepsafe_factor;
            // Note coarse_size should be even-valued!
            image_coarse_size[optics_group] = 2 * CEIL(remap_sizes * mymodel.pixel_size * mymodel.ori_size / coarse_resolution);
            // Coarse size can never be larger than max_coarse_size
            image_coarse_size[optics_group] = XMIPP_MIN(my_max_coarse_size, image_coarse_size[optics_group]);
        }
        else
        {
            image_coarse_size[optics_group] = image_current_size[optics_group];
        }

        // Coarse_size can never become bigger than current_size
        image_coarse_size[optics_group] = XMIPP_MIN(image_current_size[optics_group], image_coarse_size[optics_group]);

        /// Also update the resolution pointers here
        if (mymodel.isRect())
            Mresol_fine[optics_group].resize(rectSizeY(image_current_size[optics_group]), rectSizeX(image_current_size[optics_group]) / 2 + 1);
        else if (mymodel.data_dim == 3)
            Mresol_fine[optics_group].resize(image_current_size[optics_group], image_current_size[optics_group], (image_current_size[optics_group] / 2 + 1));
        else
            Mresol_fine[optics_group].resize(image_current_size[optics_group], (image_current_size[optics_group] / 2 + 1));
        Mresol_fine[optics_group].initConstant(-1);
        FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM_RECT(Mresol_fine[optics_group])
        {
            int ires = mymodel.isRect() ? shellOf(kp, ip, jp) : ROUND(sqrt((RFLOAT)(kp*kp + ip*ip + jp*jp)));
            // TODO: better check for volume_refine, but the same still seems to hold... Half of the yz plane (either ip<0 or kp<0 is redundant at jp==0)
            // Exclude points beyond ires, and exclude and half (y<0) of the x=0 column that is stored twice in FFTW
            if (ires < image_current_size[optics_group] / 2 + 1  && !(jp==0 && ip < 0))
            {
                DIRECT_A3D_ELEM(Mresol_fine[optics_group], k, i, j) = ires;
            }
        }

        if (mymodel.isRect())
            Mresol_coarse[optics_group].resize(rectSizeY(image_coarse_size[optics_group]), rectSizeX(image_coarse_size[optics_group]) / 2 + 1);
        else if (mymodel.data_dim == 3)
            Mresol_coarse[optics_group].resize(image_coarse_size[optics_group], image_coarse_size[optics_group], (image_coarse_size[optics_group] / 2 + 1));
        else
            Mresol_coarse[optics_group].resize(image_coarse_size[optics_group], (image_coarse_size[optics_group] / 2 + 1));

        Mresol_coarse[optics_group].initConstant(-1);
        FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM_RECT(Mresol_coarse[optics_group])
        {
            int ires = mymodel.isRect() ? shellOf(kp, ip, jp) : ROUND(sqrt((RFLOAT)(kp*kp + ip*ip + jp*jp)));
            // Exclude points beyond ires, and exclude and half (y<0) of the x=0 column that is stored twice in FFTW
            // exclude lowest-resolution points
            if (ires < (image_coarse_size[optics_group] / 2 + 1) && !(jp==0 && ip < 0))
            {
                DIRECT_A3D_ELEM(Mresol_coarse[optics_group], k, i, j) = ires;
            }
        }

//#define DEBUG_MRESOL
#ifdef DEBUG_MRESOL
        Image<RFLOAT> img;
        img().resize(YSIZE(Mresol_fine[optics_group]),XSIZE(Mresol_fine[optics_group]));
        FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(img())
        {
            DIRECT_MULTIDIM_ELEM(img(), n) = (RFLOAT)DIRECT_MULTIDIM_ELEM(Mresol_fine[optics_group], n);
        }
        img.write("Mresol_fine.mrc");
        img().resize(YSIZE(Mresol_coarse[optics_group]),XSIZE(Mresol_coarse[optics_group]));
        FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(img())
        {
            DIRECT_MULTIDIM_ELEM(img(), n) = (RFLOAT)DIRECT_MULTIDIM_ELEM(Mresol_coarse[optics_group], n);
        }
        img.write("Mresol_coarse.mrc");
#endif

#ifdef DEBUG
        std::cerr << " current_size= " << mymodel.current_size << " optics_group= " << optics_group << " image_current_size= " << image_current_size[optics_group] << " image_coarse_size= " << image_coarse_size[optics_group] << " current_resolution= " << mymodel.current_resolution << std::endl;
#endif

    } // end loop optics_group


}


void MlOptimiser::getFourierTransformsAndCtfs(
        long int part_id, int ibody, int metadata_offset,
        std::vector<MultidimArray<Complex > > &exp_Fimg,
        std::vector<MultidimArray<Complex > > &exp_Fimg_nomask,
        std::vector<MultidimArray<RFLOAT> > &exp_Fctf,
        Matrix1D<RFLOAT> &exp_old_offset,
        Matrix1D<RFLOAT> &exp_prior,
        std::vector<MultidimArray<RFLOAT> > &exp_power_img,
        std::vector<RFLOAT> &exp_highres_Xi2_img,
        std::vector<int> &exp_pointer_dir_nonzeroprior,
        std::vector<int> &exp_pointer_psi_nonzeroprior,
        std::vector<RFLOAT> &exp_directions_prior,
        std::vector<RFLOAT> &exp_psi_prior,
        MultidimArray<RFLOAT> &exp_STMulti)
{

    Matrix2D<RFLOAT> Aori;
    int shiftdim = (mymodel.data_dim == 3 || mydata.is_tomo) ? 3 : 2 ;
    Matrix1D<RFLOAT> my_projected_com(shiftdim), my_refined_ibody_offset(shiftdim);
    int exp_nr_images = mydata.numberOfImagesInParticle(part_id);

    // Get the norm_correction (for multi-body refinement: still use the one from the consensus refinement!)
    RFLOAT normcorr = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_NORM);

    // Safeguard against gold-standard separation
    if (do_split_random_halves)
    {
        int halfset = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_NR_SIGN);
        if (halfset != my_halfset)
        {
            std::cerr << "BUG!!! halfset= " << halfset << " my_halfset= " << my_halfset << " part_id= " << part_id << std::endl;
            REPORT_ERROR("BUG! Mixing gold-standard separation!!!!");
        }
    }

    // Get the old offsets and the priors on the offsets
    // Sjors 5mar18: it is very important that my_old_offset has baseMLO->mymodel.data_dim and not just (3), as transformCartesianAndHelicalCoords will give different results!!!
    Matrix1D<RFLOAT> my_old_offset(shiftdim), my_prior(shiftdim), my_old_offset_ori;

    int icol_rot, icol_tilt, icol_psi, icol_xoff, icol_yoff, icol_zoff;
    XX(my_old_offset) = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_XOFF);
    XX(my_prior)      = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_XOFF_PRIOR);
    YY(my_old_offset) = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_YOFF);
    YY(my_prior)      = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_YOFF_PRIOR);
    if (mymodel.data_dim == 3 || mydata.is_tomo)
    {
        ZZ(my_old_offset) = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_ZOFF);
        ZZ(my_prior)      = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_ZOFF_PRIOR);
    }

    if (mymodel.nr_bodies > 1)
    {

        // 17May2017: Shift image to the projected COM for this body!
        // Aori is the original transformation matrix of the consensus refinement
        Euler_angles2matrix(DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_ROT),
                            DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_TILT),
                            DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_PSI), Aori, false);
        my_projected_com = Aori * mymodel.com_bodies[ibody];
        // This will have made my_projected_com of size 3 again! resize to mymodel.data_dim
        int shiftdim = (mymodel.data_dim == 3 || mydata.is_tomo) ? 3 : 2 ;
        my_projected_com.resize(shiftdim);

#ifdef DEBUG_BODIES
        if (part_id == ROUND(debug1))
            {
                std::cerr << "ibody: " << ibody+1 << " projected COM: " << XX(my_projected_com) << " , " << YY(my_projected_com) << std::endl;
                std::cerr << "ibody: " << ibody+1 << " consensus offset: " << XX(my_old_offset) << " , " << YY(my_old_offset) << std::endl;
            }
#endif

        // Subtract the projected COM offset, to position this body in the center
        // Also keep the my_old_offset in my_old_offset_ori
        my_old_offset_ori = my_old_offset;
        my_old_offset -= my_projected_com;

        // Also get refined offset for this body
        icol_xoff = 3 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS;
        icol_yoff = 4 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS;
        icol_zoff = 5 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS;
        XX(my_refined_ibody_offset) = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, icol_xoff);
        YY(my_refined_ibody_offset) = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, icol_yoff);
        if (mymodel.data_dim == 3 || mydata.is_tomo)
            ZZ(my_refined_ibody_offset) = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, icol_zoff);

        // For multi-body refinement: set the priors of the translations to zero (i.e. everything centred around consensus offset)
        my_prior.initZeros();

#ifdef DEBUG_BODIES
        if (part_id == ROUND(debug1))
                    {
                        std::cerr << "ibody: " << ibody+1 << " refined x,y= " << DIRECT_A2D_ELEM(exp_metadata, metadata_offset, icol_xoff)
                                << "  , " << DIRECT_A2D_ELEM(exp_metadata, metadata_offset, icol_yoff) << std::endl;
                        std::cerr << "FINAL translation ibody: " << ibody+1 << " : " << XX(my_old_offset) << " , " << YY(my_old_offset) << std::endl;
                    }
#endif


    }

    // Uninitialised priors were set to 999.
    if (XX(my_prior) > 998.99 && XX(my_prior) < 999.01)
        XX(my_prior) = 0.;
    if (YY(my_prior) > 998.99 && YY(my_prior) < 999.01)
        YY(my_prior) = 0.;
    if (mymodel.data_dim == 3 || mydata.is_tomo && ZZ(my_prior) > 998.99 && ZZ(my_prior) < 999.01)
        ZZ(my_prior) = 0.;

    // Store the prior on translations
    exp_prior = my_prior;

    // Orientational priors
    if (mymodel.nr_bodies > 1 )
    {

        // Centre local searches around the orientation from the previous iteration, this one goes with overall sigma2_ang
        // On top of that, apply prior on the deviation from (0,0,0) with mymodel.sigma_tilt_bodies[ibody] and mymodel.sigma_psi_bodies[ibody]
        icol_rot  = 0 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS;
        icol_tilt = 1 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS;
        icol_psi  = 2 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS;
        RFLOAT prior_rot  = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, icol_rot);
        RFLOAT prior_tilt = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, icol_tilt);
        RFLOAT prior_psi =  DIRECT_A2D_ELEM(exp_metadata, metadata_offset, icol_psi);
        sampling.selectOrientationsWithNonZeroPriorProbability(prior_rot, prior_tilt, prior_psi,
                                                               sqrt(mymodel.sigma2_rot), sqrt(mymodel.sigma2_tilt), sqrt(mymodel.sigma2_psi),
                                                               exp_pointer_dir_nonzeroprior, exp_directions_prior,
                                                               exp_pointer_psi_nonzeroprior, exp_psi_prior, false, 3.,
                                                               mymodel.sigma_tilt_bodies[ibody], mymodel.sigma_psi_bodies[ibody]);

    }
    else if (mymodel.orientational_prior_mode != NOPRIOR && !(do_skip_align || do_skip_rotate || do_only_sample_tilt))
    {
        // First try if there are some fixed prior angles
        // For multi-body refinements, ignore the original priors and get the refined residual angles from the previous iteration
        RFLOAT prior_rot =  DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_ROT_PRIOR);
        RFLOAT prior_tilt = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_TILT_PRIOR);
        RFLOAT prior_psi =  DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_PSI_PRIOR);
        RFLOAT prior_psi_flip_ratio = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_PSI_PRIOR_FLIP_RATIO);
        RFLOAT prior_rot_flip_ratio = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_ROT_PRIOR_FLIP_RATIO);  // Kthurber

        bool do_auto_refine_local_searches = (do_auto_refine || do_auto_sampling) && (sampling.healpix_order >= autosampling_hporder_local_searches);
        bool do_classification_local_searches = (!do_auto_refine) && (mymodel.orientational_prior_mode == PRIOR_ROTTILT_PSI)
                                                && (mymodel.sigma2_rot > 0.) && (mymodel.sigma2_tilt > 0.) && (mymodel.sigma2_psi > 0.);
        bool do_local_angular_searches = (do_auto_refine_local_searches) || (do_classification_local_searches);

        // If there were no defined priors (i.e. their values were 999.), then use the "normal" angles
        // Also do this for local angular searches when not doing helical refinement (e.g. for subtomograms picked on certain geometries)
        // Note that helical refinement deals with priors in a special manner... So leave that untouched...
        if ( (prior_rot > 998.99 && prior_rot < 999.01) || (!do_helical_refine && do_local_angular_searches && !keep_angular_priors_fixed) )
            prior_rot = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_ROT);
        if ( (prior_tilt > 998.99 && prior_tilt < 999.01) || (!do_helical_refine && do_local_angular_searches && !keep_angular_priors_fixed) )
            prior_tilt = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_TILT);
        if ( (prior_psi > 998.99 && prior_psi < 999.01) || (!do_helical_refine && do_local_angular_searches && !keep_angular_priors_fixed) )
            prior_psi = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_PSI);
        if (prior_psi_flip_ratio > 998.99 && prior_psi_flip_ratio < 999.01)
            prior_psi_flip_ratio = 0.5;
        if (prior_rot_flip_ratio > 998.99 && prior_rot_flip_ratio < 999.01) // Kthurber
            prior_rot_flip_ratio = 0.5; // Kthurber

        // Select only those orientations that have non-zero prior probability
        // Jun04,2015 - Shaoda & Sjors, bimodal psi searches for helices
        if (do_helical_refine && mymodel.ref_dim == 3)
        {
            sampling.selectOrientationsWithNonZeroPriorProbabilityFor3DHelicalReconstruction(prior_rot, prior_tilt, prior_psi,
                                                                                             sqrt(mymodel.sigma2_rot), sqrt(mymodel.sigma2_tilt), sqrt(mymodel.sigma2_psi),
                                                                                             exp_pointer_dir_nonzeroprior, exp_directions_prior, exp_pointer_psi_nonzeroprior, exp_psi_prior,
                                                                                             do_local_angular_searches, prior_psi_flip_ratio, prior_rot_flip_ratio);
        }
        else
        {
            sampling.selectOrientationsWithNonZeroPriorProbability(prior_rot, prior_tilt, prior_psi,
                                                                   sqrt(mymodel.sigma2_rot), sqrt(mymodel.sigma2_tilt), sqrt(mymodel.sigma2_psi),
                                                                   exp_pointer_dir_nonzeroprior, exp_directions_prior, exp_pointer_psi_nonzeroprior, exp_psi_prior,
                                                                   ((do_bimodal_psi) && (mymodel.sigma2_psi > 0.)) );
        }
        if (do_helical_polarity && mymodel.ref_dim == 2)
            helicalPolarityAdjustPsiPrior(part_id, prior_psi, exp_pointer_psi_nonzeroprior, exp_psi_prior);

        long int nr_orients = sampling.NrDirections(0, &exp_pointer_dir_nonzeroprior) * sampling.NrPsiSamplings(0, &exp_pointer_psi_nonzeroprior);
        if (nr_orients == 0)
        {
            std::cerr << " sampling.NrDirections()= " << sampling.NrDirections(0, &exp_pointer_dir_nonzeroprior)
                      << " sampling.NrPsiSamplings()= " << sampling.NrPsiSamplings(0, &exp_pointer_psi_nonzeroprior) << std::endl;
            REPORT_ERROR("Zero orientations fall within the local angular search. Increase the sigma-value(s) on the orientations!");
        }

    }

    // Helical reconstruction: calculate old_offset in the system of coordinates of the helix, i.e. parallel & perpendicular, depending on psi-angle!
    // For helices do NOT apply old_offset along the direction of the helix!!
    Matrix1D<RFLOAT> my_old_offset_helix_coords;
    RFLOAT rot_deg = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_ROT);
    RFLOAT tilt_deg = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_TILT);
    RFLOAT psi_deg = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_PSI);
    if ( (do_helical_refine) && (!ignore_helical_symmetry) )
    {
        // Calculate my_old_offset_helix_coords from my_old_offset and psi angle
        transformCartesianAndHelicalCoords(my_old_offset, my_old_offset_helix_coords, rot_deg, tilt_deg, psi_deg, CART_TO_HELICAL_COORDS);
#ifdef DEBUG_HELICAL_ORIENTATIONAL_SEARCH
        // May 18, 2015 - Shaoda & Sjors - Helical refinement (orientational searches)
            std::cerr << "MlOptimiser::getFourierTransformsAndCtfs()" << std::endl;
            std::cerr << " Transform old Cartesian offsets to helical ones..." << std::endl;
            if(my_old_offset.size() == 2)
            {
                std::cerr << "  psi_deg = " << psi_deg << " degrees" << std::endl;
                std::cerr << "  old_offset(x, y) = (" << XX(my_old_offset) << ", " << YY(my_old_offset) << ")" << std::endl;
                std::cerr << "  old_offset_helix(r, p) = (" << XX(my_old_offset_helix_coords) << ", " << YY(my_old_offset_helix_coords) << ")" << std::endl;
            }
            else
            {
                std::cerr << "  psi_deg = " << psi_deg << " degrees, tilt_deg = " << tilt_deg << " degrees"<< std::endl;
                std::cerr << "  old_offset(x, y, z) = (" << XX(my_old_offset) << ", " << YY(my_old_offset) << ", " << ZZ(my_old_offset) << ")" << std::endl;
                std::cerr << "  old_offset_helix(p1, p2, z) = (" << XX(my_old_offset_helix_coords) << ", " << YY(my_old_offset_helix_coords) << "," << ZZ(my_old_offset_helix_coords) << ")" << std::endl;
            }
#endif
        // We do NOT want to accumulate the offsets in the direction along the helix (which is X in the 2D and 3D helical coordinate system)
        // However, when doing helical local searches, we accumulate offsets
        if ( (!do_skip_align) && (!do_skip_rotate) )
        {
            // TODO: check whether the following lines make sense
            bool do_auto_refine_local_searches = (do_auto_refine || do_auto_sampling) && (sampling.healpix_order >= autosampling_hporder_local_searches);
            bool do_classification_local_searches = (!do_auto_refine) && (mymodel.orientational_prior_mode == PRIOR_ROTTILT_PSI)
                                                    && (mymodel.sigma2_rot > 0.) && (mymodel.sigma2_tilt > 0.) && (mymodel.sigma2_psi > 0.);
            bool do_local_angular_searches = (do_auto_refine_local_searches) || (do_classification_local_searches);
            if (!do_local_angular_searches)
            {
                XX(my_old_offset_helix_coords) = 0.;
            }
        }
#ifdef DEBUG_HELICAL_ORIENTATIONAL_SEARCH
        std::cerr << " Set r (translation along helical axis) to zero..." << std::endl;
            if(my_old_offset.size() == 2)
                std::cerr << "  old_offset_helix(r, p) = (" << XX(my_old_offset_helix_coords) << ", " << YY(my_old_offset_helix_coords) << ")" << std::endl;
            else
                std::cerr << "  old_offset_helix(p1, p2, z) = (" << XX(my_old_offset_helix_coords) << ", " << YY(my_old_offset_helix_coords) << "," << ZZ(my_old_offset_helix_coords) << ")" << std::endl;
#endif
        // Now re-calculate the my_old_offset in the real (or image) system of coordinate (rotate -psi angle)
        transformCartesianAndHelicalCoords(my_old_offset_helix_coords, my_old_offset, rot_deg, tilt_deg, psi_deg, HELICAL_TO_CART_COORDS);
#ifdef DEBUG_HELICAL_ORIENTATIONAL_SEARCH
        std::cerr << " Transform helical offsets back to Cartesian ones..." << std::endl;
            if(my_old_offset.size() == 2)
                std::cerr << "  old_offset(x, y) = (" << XX(my_old_offset) << ", " << YY(my_old_offset) << ")" << std::endl;
            else
                std::cerr << "  old_offset(x, y, z) = (" << XX(my_old_offset) << ", " << YY(my_old_offset) << ", " << ZZ(my_old_offset) << ")" << std::endl;
#endif
    }

    if (!mydata.is_tomo) my_old_offset.selfROUND(); // Below, this rounded my_old_offset will be applied to the actual images

#ifdef DEBUG_HELICAL_ORIENTATIONAL_SEARCH
    if ( (do_helical_refine) && (!ignore_helical_symmetry) )
        {
            std::cerr << " Apply (rounded) old offsets (r = 0, p) & (psi, tilt) for helices..." << std::endl;
            if(my_old_offset.size() == 2)
                std::cerr << "  old_offset(x, y) = (" << XX(my_old_offset) << ", " << YY(my_old_offset) << ")" << std::endl;
            else
                std::cerr << "  old_offset(x, y, z) = (" << XX(my_old_offset) << ", " << YY(my_old_offset) << ", " << ZZ(my_old_offset) << ")" << std::endl;
            Image<RFLOAT> tt;
            tt = img;
            tt.write("selftranslated_helix.spi");
            tt.clear();
            std::cerr << " written selftranslated_helix.spi; press any key to continue..." << std::endl;
            std::string str;
            std::cin >> str;
        }
#endif

    if ( (do_helical_refine) && (!ignore_helical_symmetry) )
    {
        // Transform rounded Cartesian offsets to corresponding helical ones
        transformCartesianAndHelicalCoords(my_old_offset, my_old_offset_helix_coords, rot_deg, tilt_deg, psi_deg, CART_TO_HELICAL_COORDS);
        exp_old_offset = my_old_offset_helix_coords;
    }
    else
    {
        // For multi-bodies: store only the old refined offset, not the constant consensus offset or the projected COM of this body
        if (mymodel.nr_bodies > 1)
            if (mydata.is_tomo) // no application of my_old_offset for is_tomo!
                exp_old_offset = my_old_offset + my_refined_ibody_offset;
            else
                exp_old_offset = my_refined_ibody_offset;
        else
            exp_old_offset = my_old_offset;  // Not doing helical refinement. Rounded Cartesian offsets are stored.
    }
#ifdef DEBUG_HELICAL_ORIENTATIONAL_SEARCH
    if ( (do_helical_refine) && (!ignore_helical_symmetry) )
        {
            if(exp_old_offset[img_id].size() == 2)
                std::cerr << "exp_old_offset = (" << XX(exp_old_offset[img_id]) << ", " << YY(exp_old_offset[img_id][img_id]) << ")" << std::endl;
            else
                std::cerr << "exp_old_offset = (" << XX(exp_old_offset[img_id]) << ", " << YY(exp_old_offset[img_id]) << ", " << ZZ(exp_old_offset[img_id]) << ")" << std::endl;
        }
#endif


    // To which group do I belong?
    int group_id = mydata.getGroupId(part_id);
    // What is my optics group?
    int optics_group = mydata.getOpticsGroup(part_id);
    bool ctf_premultiplied = mydata.obsModel.getCtfPremultiplied(optics_group);
    RFLOAT my_pixel_size = mydata.getOpticsPixelSize(optics_group);
    int my_image_size = mydata.getOpticsNominalImageSize(optics_group);

    Image<RFLOAT> img, rec_img;
    MultidimArray<Complex > Fimg, Faux;
    MultidimArray<RFLOAT> Fctf, FstMulti; // SubtomoWeights

    // Get the image and recimg data for this particle
    if (do_parallel_disc_io)
    {
        // If all followers had preread images into RAM: get those now
        if (do_preread_images)
        {
            img().reshape(mydata.particles[part_id].img);

            FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(mydata.particles[part_id].img)
            {
                DIRECT_MULTIDIM_ELEM(img(), n) = (RFLOAT)DIRECT_MULTIDIM_ELEM(mydata.particles[part_id].img, n);
            }
        }
        else
        {

            if (mymodel.data_dim == 3)
            {

                // Read sub-tomograms from disc in parallel (to save RAM in exp_imgs)
                FileName fn_img;
                if (!mydata.getImageNameOnScratch(part_id, fn_img))
                {
                    std::istringstream split(exp_fn_img);
                    for (int i = 0; i <= metadata_offset; i++)
                        getline(split, fn_img);
                }
                img.read(fn_img);
                img().setXmippOrigin();
            }
            else
            {
                img() = exp_imgs[metadata_offset];
            }

        }
        if (has_converged && do_use_reconstruct_images)
        {

            FileName fn_recimg;
            std::istringstream split2(exp_fn_recimg);
            // Get the right line in the exp_fn_img string
            for (int i = 0; i <= metadata_offset; i++)
                getline(split2, fn_recimg);
            rec_img.read(fn_recimg);
            rec_img().setXmippOrigin();
        }
    }
    else // !do_parallel_disc_io
    {

        if (mymodel.data_dim == 3 || mydata.is_tomo) REPORT_ERROR("BUG: subtomogram averaging should always use parallel disc I/O");

        // Unpack the image from the imagedata
        img().resize(image_full_size[optics_group], image_full_size[optics_group]);
        FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY2D(img())
        {
            DIRECT_A2D_ELEM(img(), i, j) = DIRECT_A3D_ELEM(exp_imagedata, metadata_offset, i, j);
        }
        img().setXmippOrigin();
        if (has_converged && do_use_reconstruct_images)
        {

            int nr_images = 0;
            for (long int part_id_sorted = exp_my_first_part_id; part_id_sorted <= exp_my_last_part_id; part_id_sorted++)
            {
                long int part_id_p = mydata.sorted_idx[part_id_sorted];
                nr_images += mydata.numberOfImagesInParticle(part_id_p);
            }

            rec_img().resize(image_full_size[optics_group], image_full_size[optics_group]);
            FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY2D(rec_img())
            {
                DIRECT_A2D_ELEM(rec_img(), i, j) = DIRECT_A3D_ELEM(exp_imagedata, nr_images + metadata_offset, i, j);
            }
            rec_img().setXmippOrigin();
        }

    }

    // Apply the norm_correction term
    if (do_norm_correction)
    {
//#define DEBUG_NORM
#ifdef DEBUG_NORM
        if (normcorr < 0.001 || normcorr > 1000. || mymodel.avg_norm_correction < 0.001 || mymodel.avg_norm_correction > 1000.)
            {
                std::cerr << " ** normcorr= " << normcorr << std::endl;
                std::cerr << " ** mymodel.avg_norm_correction= " << mymodel.avg_norm_correction << std::endl;
                std::cerr << " ** fn_img= " << fn_img << " part_id= " << part_id << " img_id= " << img_id << std::endl;
                std::cerr << " ml_model.sigma2_noise[optics_group]= " << mymodel.sigma2_noise[optics_group] << " optics_group= " << optics_group <<std::endl;
                std::cerr << " img_id= " << img_id << std::endl;
                REPORT_ERROR("Very small or very big (avg) normcorr!");
            }
#endif
        img() *= mymodel.avg_norm_correction / normcorr;
    }

    // Don't pre-shift for subtomo 2D stacks, as those are no longer integer shifts in the projections
    // Subtomos are re-centered often anyway.
    if (!mydata.is_tomo)
    {
        selfTranslate(img(), my_old_offset, DONT_WRAP);
        if (has_converged && do_use_reconstruct_images)
            selfTranslate(rec_img(), my_old_offset, DONT_WRAP);
    }

    MultidimArray<RFLOAT> wholestack;
    if (mydata.is_tomo) wholestack=img();

    FourierTransformer transformer;
    for (int img_id = 0; img_id < exp_nr_images; img_id++)
    {

        // For 2D stacks in subtomogram averaging:
        if (mydata.is_tomo)
        {
            MultidimArray<RFLOAT> my_img;
            wholestack.getImage(img_id, my_img);
            img() = my_img;
        }

//#define DEBUG_SOFTMASK
#ifdef DEBUG_SOFTMASK
        Image<RFLOAT> tt;
        tt()=img();
        tt.write("Fimg_unmasked.spi");
        std::cerr << "written Fimg_unmasked.spi; press any key to continue..." << std::endl;
        char c;
//		std::cin >> c;
#endif

        // Always store FT of image without mask (to be used for the reconstruction)
        MultidimArray<RFLOAT> img_aux;
        img_aux = (has_converged && do_use_reconstruct_images) ? rec_img() : img();
        transformer.FourierTransform(img_aux, Faux);
        windowFT(Faux, Fimg, image_current_size[optics_group]);
        CenterFFTbySign(Fimg);

        // Here apply the aberration corrections if necessary
        mydata.obsModel.demodulatePhase(optics_group, Fimg);
        mydata.obsModel.divideByMtf(optics_group, Fimg);
        exp_Fimg_nomask[img_id] = Fimg;

        MultidimArray<RFLOAT> Mnoise;
        bool is_helical_segment = (do_helical_refine) || ((mymodel.ref_dim == 2) && (helical_tube_outer_diameter > 0.));
        // For multibodies: have the mask radius equal to maximum radius within body mask plus the translational offset search range
        RFLOAT my_mask_radius = (mymodel.nr_bodies > 1 ) ? (mymodel.max_radius_mask_bodies[ibody] + sampling.offset_range)/my_pixel_size: (particle_diameter / (2. * my_pixel_size));
        if (!do_zero_mask)
        {
            // Make a noisy background image with the same spectrum as the sigma2_noise

            // Different MPI-distributed subsets may otherwise have different instances of the random noise below,
            // because work is on an on-demand basis and therefore variable with the timing of distinct nodes...
            // Have the seed based on the part_id, so that each particle has a different instant of the noise
            init_random_generator(random_seed + part_id); // This only serves for exact reproducibility tests with 1.3-code...

            // Create noisy image for outside the mask
            MultidimArray<Complex > Fnoise;
            Mnoise.resize(img());
            transformer.setReal(Mnoise);
            transformer.getFourierAlias(Fnoise);

            // Remap mymodel.sigma2_noise[optics_group] onto remapped_sigma2_noise for this images's size and angpix
            MultidimArray<RFLOAT > remapped_sigma2_noise;
            remapped_sigma2_noise.initZeros(mymodel.isRect() ? mymodel.ori_size/2+1 : XSIZE(Mnoise)/2+1);
            RFLOAT remap_image_sizes = (my_image_size * my_pixel_size) / (mymodel.ori_size * mymodel.pixel_size);
            FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY1D(mymodel.sigma2_noise[optics_group])
            {
                int i_remap = ROUND(remap_image_sizes * i);
                if (i_remap < XSIZE(remapped_sigma2_noise))
                    DIRECT_A1D_ELEM(remapped_sigma2_noise, i_remap) = DIRECT_A1D_ELEM(mymodel.sigma2_noise[optics_group], i);
            }

            // Fill Fnoise with random numbers, use power spectrum of the noise for its variance
            FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM_RECT(Fnoise)
            {
                int ires = mymodel.isRect() ? shellOf(kp, ip, jp) : ROUND( sqrt( (RFLOAT)(kp * kp + ip * ip + jp * jp) ) );
                if (ires >= 0 && ires < XSIZE(remapped_sigma2_noise))
                {
                    RFLOAT sigma = sqrt(sigma2_fudge * DIRECT_A1D_ELEM(remapped_sigma2_noise, ires));
                    DIRECT_A3D_ELEM(Fnoise, k, i, j).real = rnd_gaus(0., sigma);
                    DIRECT_A3D_ELEM(Fnoise, k, i, j).imag = rnd_gaus(0., sigma);
                }
                else
                {
                    DIRECT_A3D_ELEM(Fnoise, k, i, j) = 0.;
                }
            }
            // Back to real space Mnoise
            transformer.inverseFourierTransform();
            Mnoise.setXmippOrigin();

            // May24,2014 - Shaoda & Sjors, Helical refinement
            if (is_helical_segment)
            {
                RFLOAT myrot_deg, mytilt_deg, mypsi_deg;
                if (mydata.is_tomo)
                {
                    Matrix2D<RFLOAT> A;
                    Euler_angles2matrix(0, tilt_deg, psi_deg, A, false);
                    A = mydata.getRotationMatrix(part_id, img_id) * A;
                    Euler_matrix2angles(A, myrot_deg, mytilt_deg, mypsi_deg);
                }
                else
                {
                    mypsi_deg = psi_deg;
                    mytilt_deg = tilt_deg;
                }
                softMaskOutsideMapForHelix(img(), mypsi_deg, mytilt_deg, my_mask_radius,
                    (helical_tube_outer_diameter / (2. * my_pixel_size)), width_mask_edge, &Mnoise, rectMaskAlongLength(), helical_cylindrical_mask);
            }
            else
                softMaskOutsideMap(img(), my_mask_radius, (RFLOAT)width_mask_edge, &Mnoise, mymodel.isRect(), rectMaskAlongLength());
        }
        else
        {
            // May24,2014 - Shaoda & Sjors, Helical refinement
            if (is_helical_segment)
            {
                softMaskOutsideMapForHelix(img(), psi_deg, tilt_deg, my_mask_radius,
                        (helical_tube_outer_diameter / (2. * my_pixel_size)), width_mask_edge, NULL, rectMaskAlongLength(), helical_cylindrical_mask);
            }
            else
                softMaskOutsideMap(img(), my_mask_radius, (RFLOAT)width_mask_edge, NULL, mymodel.isRect(), rectMaskAlongLength());
        }
#ifdef DEBUG_SOFTMASK
        tt()=img();
        tt.write("Fimg_masked.spi");
        std::cerr << "written Fimg_masked.spi; dying now..." << std::endl;
//		exit(0);
#endif

        // Store the Fourier Transform of the image Fimg
        transformer.FourierTransform(img(), Faux);

        // Store the power_class spectrum of the whole image (to fill sigma2_noise between current_size and ori_size
        if (image_current_size[optics_group] < image_full_size[optics_group])
        {
            MultidimArray<RFLOAT> spectrum;
            spectrum.initZeros(image_full_size[optics_group]/2 + 1);
            RFLOAT highres_Xi2 = 0.;
            FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM_RECT(Faux)
            {
                int ires = mymodel.isRect() ? shellOf(kp, ip, jp) : ROUND( sqrt( (RFLOAT)(kp*kp + ip*ip + jp*jp) ) );
                // Skip Hermitian pairs in the x==0 column

                if (ires > 0 && ires < image_full_size[optics_group]/2 + 1 && !(jp==0 && ip < 0) )
                {
                    RFLOAT normFaux = norm(DIRECT_A3D_ELEM(Faux, k, i, j));
                    DIRECT_A1D_ELEM(spectrum, ires) += normFaux;
                    // Store sumXi2 from current_size until ori_size
                    if (ires >= image_current_size[optics_group]/2 + 1)
                        highres_Xi2 += normFaux;
                }
            }

            // Let's use .at() here instead of [] to check whether we go outside the vectors bounds
            exp_power_img[img_id] = spectrum;
            exp_highres_Xi2_img[img_id] = highres_Xi2;
        }
        else
        {
            exp_highres_Xi2_img[img_id] = 0.;
        }

        // We never need any resolutions higher than current_size
        // So resize the Fourier transforms
        windowFT(Faux, Fimg, image_current_size[optics_group]);
        // Inside Projector and Backprojector the origin of the Fourier Transform is centered!
        CenterFFTbySign(Fimg);

        // Also perform aberration correction on the masked image (which will be used for alignment)
        mydata.obsModel.demodulatePhase(optics_group, Fimg);
        mydata.obsModel.divideByMtf(optics_group, Fimg);

        exp_Fimg[img_id] = Fimg;

        // Also store its CTF
        Fctf.resize(Fimg);

        // Now calculate the actual CTF
        if (do_ctf_correction)
        {
            if (mymodel.data_dim == 3)
            {
                Image<RFLOAT> Ictf;
                if (do_parallel_disc_io)
                {
                    // Read CTF-image from disc
                    FileName fn_ctf;
                    if (!mydata.getImageNameOnScratch(part_id, fn_ctf, true))
                    {
                        std::istringstream split(exp_fn_ctf);
                        // Get the right line in the exp_fn_img string
                        for (int i = 0; i <= metadata_offset; i++)
                            getline(split, fn_ctf);
                    }
                    Ictf.read(fn_ctf);
                }
                else
                {
                    // Unpack the CTF-image from the exp_imagedata array
                    Ictf().resize(image_full_size[optics_group], image_full_size[optics_group], image_full_size[optics_group]);
                    FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY3D(Ictf())
                    {
                        DIRECT_A3D_ELEM(Ictf(), k, i, j) = DIRECT_A3D_ELEM(exp_imagedata, image_full_size[optics_group] + k, i, j);
                    }
                }

                get3DCTFAndMulti(Ictf(), Fctf, FstMulti, ctf_premultiplied);
            }
            else
            {
                // Get parameters that change per-particle from the exp_metadata
                CTF ctf;

                if (mydata.is_tomo)
                    ctf.setValuesByGroup(
                            &mydata.obsModel, optics_group,
                            mydata.particles[part_id].images[img_id].defU,
                            mydata.particles[part_id].images[img_id].defV,
                            mydata.particles[part_id].images[img_id].defAngle,
                            mydata.particles[part_id].images[img_id].bfactor,
                            mydata.particles[part_id].images[img_id].scale,
                            mydata.particles[part_id].images[img_id].phase_shift,
                            mydata.particles[part_id].images[img_id].dose);
                else
                    ctf.setValuesByGroup(
                        &mydata.obsModel, optics_group,
                        DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_CTF_DEFOCUS_U),
                        DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_CTF_DEFOCUS_V),
                        DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_CTF_DEFOCUS_ANGLE),
                        DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_CTF_BFACTOR),
                        DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_CTF_KFACTOR),
                        DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_CTF_PHASE_SHIFT),
                        -1.);

                ctf.getFftwImage(Fctf, fullSizeX(optics_group), fullSizeY(optics_group), my_pixel_size,
                        ctf_phase_flipped, only_flip_phases, intact_ctf_first_peak, true, do_ctf_padding);

                if (ctf_premultiplied)
                {
                    FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Fctf)
                    {
                        DIRECT_MULTIDIM_ELEM(Fctf, n) *= DIRECT_MULTIDIM_ELEM(Fctf, n);
                    }
                }

                if (do_ewald)
                {
                    if (ctf_premultiplied)
                        REPORT_ERROR("Cannot perform Ewald sphere correction on CTF premultiplied particles.");

                    ctf.applyWeightEwaldSphereCurvature_noAniso(Fctf, image_full_size[optics_group], image_full_size[optics_group], my_pixel_size, particle_diameter);
                    ewald_r_ewald_sphere = image_full_size[optics_group] * my_pixel_size / ctf.lambda;
                }
            }

//#define DEBUG_CTF_FFTW_IMAGE
#ifdef DEBUG_CTF_FFTW_IMAGE
            Image<RFLOAT> tt;
            tt()=Fctf;
            tt.write("relion_ctf.spi");
            std::cerr << "Written relion_ctf.spi, now exiting..." << std::endl;
            exit(1);
#endif
//#define DEBUG_GETCTF
#ifdef DEBUG_GETCTF
            std::cerr << " intact_ctf_first_peak= " << intact_ctf_first_peak << std::endl;
            ctf.write(std::cerr);
            Image<RFLOAT> tmp;
            tmp()=Fctf;
            tmp.write("Fctf.spi");
            tmp().resize(mymodel.ori_size, mymodel.ori_size);
            ctf.getCenteredImage(tmp(), mymodel.pixel_size, ctf_phase_flipped, only_flip_phases, intact_ctf_first_peak, true);
            tmp.write("Fctf_cen.spi");
            std::cerr << "Written Fctf.spi, Fctf_cen.spi. Press any key to continue..." << std::endl;
            char c;
            std::cin >> c;
#endif
        }
        else
        {
            Fctf.initConstant(1.);
        }

        // Correct images and CTFs by Multiplicity, if required, and store it
        if ( NZYXSIZE(FstMulti) > 0 && img_id == 0)
        {
            applySubtomoCorrection(exp_Fimg[img_id], exp_Fimg_nomask[img_id], Fctf, FstMulti);
            exp_STMulti = FstMulti;
        }

        // Store Fctf
        exp_Fctf[img_id] = Fctf;

        // If we're doing multibody refinement, now subtract projections of the other bodies from both the masked and the unmasked particle
        if (mymodel.nr_bodies > 1)
        {
            MultidimArray<Complex> Fsum_obody;
            Fsum_obody.initZeros(Fimg);

            for (int obody = 0; obody < mymodel.nr_bodies; obody++)
            {
                if (obody != ibody) // Only subtract if other body is not this body....
                {
                    // Get the right metadata
                    int ocol_rot  = 0 + METADATA_LINE_LENGTH_BEFORE_BODIES + (obody) * METADATA_NR_BODY_PARAMS;
                    int ocol_tilt = 1 + METADATA_LINE_LENGTH_BEFORE_BODIES + (obody) * METADATA_NR_BODY_PARAMS;
                    int ocol_psi  = 2 + METADATA_LINE_LENGTH_BEFORE_BODIES + (obody) * METADATA_NR_BODY_PARAMS;
                    int ocol_xoff = 3 + METADATA_LINE_LENGTH_BEFORE_BODIES + (obody) * METADATA_NR_BODY_PARAMS;
                    int ocol_yoff = 4 + METADATA_LINE_LENGTH_BEFORE_BODIES + (obody) * METADATA_NR_BODY_PARAMS;
                    int ocol_zoff = 5 + METADATA_LINE_LENGTH_BEFORE_BODIES + (obody) * METADATA_NR_BODY_PARAMS;
                    int ocol_norm = 6 + METADATA_LINE_LENGTH_BEFORE_BODIES + (obody) * METADATA_NR_BODY_PARAMS;

                    Matrix2D<RFLOAT> Aresi,  Abody;
                    // Aresi is the residual orientation for this obody
                    Euler_angles2matrix(DIRECT_A2D_ELEM(exp_metadata, metadata_offset, ocol_rot),
                                        DIRECT_A2D_ELEM(exp_metadata, metadata_offset, ocol_tilt),
                                        DIRECT_A2D_ELEM(exp_metadata, metadata_offset, ocol_psi), Aresi, false);
                    // The real orientation to be applied is the obody transformation applied and the original one
                    Abody = Aori * (mymodel.orient_bodies[obody]).transpose() * A_rot90 * Aresi * mymodel.orient_bodies[obody];

                    // Apply anisotropic mag and scaling
                    Abody = mydata.obsModel.applyAnisoMag(Abody, optics_group);
                    Abody = mydata.obsModel.applyScaleDifference(Abody, optics_group, mymodel.ori_size, mymodel.pixel_size);

                    // Get the FT of the projection in the right direction
                    MultidimArray<Complex> FTo;
                    FTo.initZeros(Fimg);
                    // The following line gets the correct pointer to account for overlap in the bodies
                    int oobody = DIRECT_A2D_ELEM(mymodel.pointer_body_overlap, ibody, obody);
                    mymodel.PPref[oobody].get2DFourierTransform(FTo, Abody);

#ifdef DEBUG_BODIES
                    if (part_id == ROUND(debug1))
                    {
                        /*
                        for (int j = 0; j < XSIZE(exp_metadata); j++)
                            std::cerr << " j= " << j << " DIRECT_A2D_ELEM(exp_metadata, metadata_offset, j)= " << DIRECT_A2D_ELEM(exp_metadata, metadata_offset, j) << std::endl;
                        Matrix2D<RFLOAT> B;
                        B = (mymodel.orient_bodies[obody]).transpose() * Aresi * mymodel.orient_bodies[obody];
                        std::cerr << " B= " << B << std::endl;
                        std::cerr << " Aresi= " << Aresi << std::endl;
                        std::cerr << " mymodel.orient_bodies[obody]= " << mymodel.orient_bodies[obody] << std::endl;
                        std::cerr << " Aori= " << Aori << std::endl;
                        std::cerr << " Abody= " << Abody << std::endl;
                        std::cerr << " obody= " << obody+1 << "ocol_rot= " << DIRECT_A2D_ELEM(exp_metadata, mmetadata_offset, ocol_rot)
                                << " obody= " << obody+1 << "ocol_tilt= " << DIRECT_A2D_ELEM(exp_metadata, metadata_offset, ocol_tilt)
                                << " obody= " << obody+1 << "ocol_psi= " << DIRECT_A2D_ELEM(exp_metadata, metadata_offset, ocol_psi)
                                << " ocol_xoff= " << DIRECT_A2D_ELEM(exp_metadata, metadata_offset, ocol_xoff)
                                << " ocol_yoff= " << DIRECT_A2D_ELEM(exp_metadata, metadata_offset, ocol_yoff) << std::endl;
                        */
                        windowFourierTransform(FTo, Faux, mymodel.ori_size);
                        transformer.inverseFourierTransform(Faux, img());
                        CenterFFT(img(), false);
                        FileName fn_img = "unshifted.spi";
                        fn_img = fn_img.insertBeforeExtension("_ibody" + integerToString(ibody+1));
                        fn_img = fn_img.insertBeforeExtension("_obody" + integerToString(obody+1));
                        img.write(fn_img);
                        std::cerr << "written " << fn_img << std::endl;
                    }
#endif

                    // 17May2017: Body is centered at its own COM
                    // move it back to its place in the original particle image
                    int shiftdim = (mymodel.data_dim == 3 || mydata.is_tomo) ? 3 : 2 ;
                    Matrix1D<RFLOAT> other_projected_com(shiftdim);

                    // Projected COM for this body (using Aori, just like above for ibody and my_projected_com!!!)
                    other_projected_com = Aori * (mymodel.com_bodies[obody]);

                    // This will have made other_projected_com of size 3 again! resize to mymodel.data_dim
                    other_projected_com.resize(shiftdim);

                    // Do the exact same as was done for the ibody, but DONT selfROUND here, as later phaseShift applied to ibody below!!!
                    other_projected_com -= my_old_offset_ori;

#ifdef DEBUG_BODIES
                    if (part_id == ROUND(debug1))
                        std::cerr << " obody: " << obody+1 << " projected COM= " << other_projected_com.transpose() << std::endl;
                        std::cerr << " obody: " << obody+1 << " refined (x,y)= " << DIRECT_A2D_ELEM(exp_metadata, metadata_offset, ocol_xoff)
                            << "  , " << DIRECT_A2D_ELEM(exp_metadata, metadata_offset, ocol_yoff) << std::endl;
#endif

                    // Subtract refined obody-displacement
                    XX(other_projected_com) -= DIRECT_A2D_ELEM(exp_metadata, metadata_offset, ocol_xoff);
                    YY(other_projected_com) -= DIRECT_A2D_ELEM(exp_metadata, metadata_offset, ocol_yoff);
                    if (mymodel.data_dim == 3 || mydata.is_tomo)
                    {
                        ZZ(other_projected_com) -= DIRECT_A2D_ELEM(exp_metadata, metadata_offset, ocol_zoff);
                    }

                    // Add the my_old_offset=selfRound(my_old_offset_ori - my_projected_com) already applied to this image for ibody
                    if (!mydata.is_tomo)
                        other_projected_com += my_old_offset;

#ifdef DEBUG_BODIES
                    if (part_id == ROUND(debug1))
                    {
                        std::cerr << " obody: " << obody+1 << " APPLIED translation obody= " << other_projected_com.transpose() << std::endl;
                    }
#endif

                    if (mydata.is_tomo)
                    {
                        RFLOAT xshift, yshift, zshift;
                        mydata.getTranslationInTiltSeries(part_id, img_id, XX(other_projected_com), YY(other_projected_com), ZZ(other_projected_com), xshift, yshift, zshift);
                        shiftFT(FTo, Faux, (RFLOAT)mymodel.ori_size, xshift, yshift);
                    }
                    else
                        shiftFT(FTo, Faux, (RFLOAT)mymodel.ori_size,
                            XX(other_projected_com), YY(other_projected_com), (mymodel.data_dim == 3) ? ZZ(other_projected_com) : 0);

                    // Sum the Fourier transforms of all the obodies
                    Fsum_obody += Faux;

                } // end if obody != ibody
            } // end for obody

            // Now that we have all the summed projections of the obodies, apply CTF, masks etc
            // Apply the CTF to this reference projection
            if (do_ctf_correction)
            {
                FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Fsum_obody)
                {
                    DIRECT_MULTIDIM_ELEM(Fsum_obody, n) *= DIRECT_MULTIDIM_ELEM(Fctf, n);
                }

                // Also do phase modulation, for beam tilt correction and other asymmetric aberrations
                mydata.obsModel.demodulatePhase(optics_group, Fsum_obody, true); // true means do_modulate_instead
                mydata.obsModel.divideByMtf(optics_group, Fsum_obody, true); // true means do_multiply_instead
            }

            // Subtract the other-body FT from the current image FT
            // First the unmasked one, which will be used for reconstruction
            // Only do this if the flag below is true. Otherwise, use the original particles for reconstruction
            if (do_reconstruct_subtracted_bodies)
            {
                exp_Fimg_nomask[img_id]  -= Fsum_obody;
            }

            // For the masked one, have to mask outside the circular mask to prevent negative values outside the mask in the subtracted image!
            windowFourierTransform(Fsum_obody, Faux, image_full_size[optics_group]);
            transformer.inverseFourierTransform(Faux, img());
            CenterFFT(img(), false);

#ifdef DEBUG_BODIES
            if (part_id == ROUND(debug1))
            {
                fn_img = "shifted_beforemask.spi";
                fn_img = fn_img.insertBeforeExtension("_ibody" + integerToString(ibody+1));
                img.write(fn_img);
                std::cerr << "Written::: " << fn_img << std::endl;
            }
#endif
            softMaskOutsideMap(img(), my_mask_radius, (RFLOAT)width_mask_edge, NULL, mymodel.isRect(), rectMaskAlongLength());

#ifdef DEBUG_BODIES
            if (part_id == ROUND(debug1))
            {
                fn_img = "shifted_aftermask.spi";
                fn_img = fn_img.insertBeforeExtension("_ibody" + integerToString(ibody+1));
                img.write(fn_img);
                std::cerr << "Written::: " << fn_img << std::endl;
            }
#endif
            // And back to Fourier space now
            transformer.FourierTransform(img(), Faux);
            windowFourierTransform(Faux, Fsum_obody, image_current_size[optics_group]);
            CenterFFTbySign(Fsum_obody);

            // Subtract the other-body FT from the masked exp_Fimgs
            exp_Fimg[img_id] -= Fsum_obody;

            if (!mydata.is_tomo)
            {
                // 23jul17: NEW: as we haven't applied the (nonROUNDED!!)  my_refined_ibody_offset yet, do this now in the FourierTransform
                Faux = exp_Fimg[img_id];
                shiftFT(Faux, exp_Fimg[img_id], (RFLOAT)image_full_size[optics_group],
                        XX(my_refined_ibody_offset), YY(my_refined_ibody_offset), (mymodel.data_dim == 3) ? ZZ(my_refined_ibody_offset) : 0.);
                Faux = exp_Fimg_nomask[img_id];
                shiftFT(Faux, exp_Fimg_nomask[img_id], (RFLOAT)image_full_size[optics_group],
                        XX(my_refined_ibody_offset), YY(my_refined_ibody_offset), (mymodel.data_dim == 3) ? ZZ(my_refined_ibody_offset) : 0.);
            }

#ifdef DEBUG_BODIES
            if (part_id == ROUND(debug1))
            {
                windowFourierTransform(exp_Fimg, Faux, image_full_size[optics_group]);
                transformer.inverseFourierTransform(Faux, img());
                CenterFFT(img(), false);
                fn_img = "exp_Fimgs_subtracted.spi";
                fn_img = fn_img.insertBeforeExtension("_ibody" + integerToString(ibody+1));
                img.write(fn_img);
                std::cerr << "written " << fn_img << std::endl;
                windowFourierTransform(exp_Fimg_nomask[img_id], Faux, image_full_size[optics_group]);
                transformer.inverseFourierTransform(Faux, img());
                CenterFFT(img(), false);
                fn_img = "exp_Fimgs_nomask_subtracted.spi";
                fn_img = fn_img.insertBeforeExtension("_ibody" + integerToString(ibody+1));
                img.write(fn_img);
                std::cerr << "written " << fn_img << std::endl;
            }
#endif
        } // end if mymodel.nr_bodies > 1

    } // end loop img_id


    transformer.clear();

#ifdef DEBUG
    std::cerr << " leaving getFourierTransformsAndCtfs..." << std::endl;
#endif

}

void MlOptimiser::precalculateShiftedImagesCtfsAndInvSigma2s(bool do_also_unmasked, bool is_for_store_wsums,
        long int part_id, int exp_current_oversampling, int metadata_offset,
        int exp_itrans_min, int exp_itrans_max,
        std::vector<MultidimArray<Complex > > &exp_Fimg,
        std::vector<MultidimArray<Complex > > &exp_Fimg_nomask,
        std::vector<MultidimArray<RFLOAT> > &exp_Fctf,
        Matrix1D<RFLOAT> &exp_old_offset,
        std::vector<std::vector<MultidimArray<Complex > > > &exp_local_Fimgs_shifted,
        std::vector<std::vector<MultidimArray<Complex > > > &exp_local_Fimgs_shifted_nomask,
        std::vector<MultidimArray<RFLOAT> >&exp_local_Fctf,
        std::vector<RFLOAT> &exp_local_sqrtXi2,
        MultidimArray<RFLOAT> &exp_local_Minvsigma2,
        MultidimArray<RFLOAT> &exp_STMulti,
        MultidimArray<RFLOAT> &exp_local_STMulti)
{

#ifdef TIMING
    if (part_id == mydata.sorted_idx[exp_my_first_part_id])
    {
        if (do_also_unmasked)
            timer.tic(TIMING_ESP_PRECW);
        else if (exp_current_oversampling == 0) timer.tic(TIMING_ESP_PREC1);
        else timer.tic(TIMING_ESP_PREC2);
    }
#endif


    int exp_nr_images = mydata.numberOfImagesInParticle(part_id);
    int nr_shifts = (do_shifts_onthefly || do_skip_align) ? exp_nr_images : exp_nr_images * sampling.NrTranslationalSamplings(exp_current_oversampling);
    // Don't re-do if nothing has changed....

    // Use pre-sized vectors instead of push_backs!!
    // NO! Use .reserve()!!!  --JZ
    exp_local_Fimgs_shifted.resize(exp_nr_images);
    if (do_also_unmasked)
        exp_local_Fimgs_shifted_nomask.resize(exp_nr_images);
    exp_local_Fctf.resize(exp_nr_images);
    exp_local_sqrtXi2.resize(exp_nr_images);

    // This used to be NZYXSIZE(exp_STMulti) > 0, but the GPU resizes this array to non-zero xsize, where ysize=zsize=1!
    bool do_subtomo_correction = YSIZE(exp_STMulti) > 1;

    int group_id = mydata.getGroupId(part_id);
    int optics_group = mydata.getOpticsGroup(part_id);
    RFLOAT my_pixel_size = mydata.getOpticsPixelSize(optics_group);
    int my_image_size = mydata.getOpticsNominalImageSize(optics_group);

    int exp_current_image_size;
    if (is_for_store_wsums)
    {
        // Always use full size of images for weighted sums in reconstruction!
        exp_current_image_size = image_current_size[optics_group];
    }
    else if (strict_highres_exp > 0.)
    {
        // Use smaller images in both passes and keep a maximum on coarse_size, just like in FREALIGN
        exp_current_image_size = image_coarse_size[optics_group];
    }
    else if (adaptive_oversampling > 0)
    {
        // Use smaller images in the first pass, larger ones in the second pass
        exp_current_image_size = (exp_current_oversampling == 0) ? image_coarse_size[optics_group] : image_current_size[optics_group];
    }
    else
    {
        exp_current_image_size = image_current_size[optics_group];
    }
    bool do_ctf_invsig = (exp_local_Fctf.size() > 0) ? nominalSizeOf(exp_local_Fctf[0])  != exp_current_image_size : true; // size has changed
    bool do_masked_shifts = (do_ctf_invsig || nr_shifts != exp_local_Fimgs_shifted[0].size()); // size or nr_shifts has changed

    MultidimArray<Complex > Fimg, Fimg_nomask;
    for (int img_id = 0, my_trans_image = 0; img_id < exp_nr_images; img_id++)
    {
        if (do_masked_shifts)
        {
            windowFT(exp_Fimg[img_id], Fimg, exp_current_image_size);
            exp_local_Fimgs_shifted[img_id].resize(nr_shifts);
        }
        if (do_also_unmasked)
        {
            windowFT(exp_Fimg_nomask[img_id], Fimg_nomask, exp_current_image_size);
            exp_local_Fimgs_shifted_nomask[img_id].resize(nr_shifts);
        }

        // Map from model_size sigma2_noise array to my_image_size
        RFLOAT remap_image_sizes = (mymodel.ori_size * mymodel.pixel_size) / (my_image_size * my_pixel_size);
        int *myMresol = (nominalSizeOf(Fimg) == image_coarse_size[optics_group]) ? Mresol_coarse[optics_group].data : Mresol_fine[optics_group].data;
        if (do_ctf_invsig)
        {
            // Also precalculate the sqrt of the sum of all Xi2
            // Could exp_current_image_size ever be different from mymodel.current_size?
            // Probably therefore do it here rather than in getFourierTransforms
            if ((iter == 1 && do_firstiter_cc) || do_always_cc)
            {
                RFLOAT sumxi2 = 0.;
                FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Fimg)
                {
                    sumxi2 += norm(DIRECT_MULTIDIM_ELEM(Fimg, n));
                }
                // Normalised cross-correlation coefficient: divide by power of reference (power of image is a constant)
                exp_local_sqrtXi2[img_id] = sqrt(sumxi2);
            }

            // Also store downsized Fctfs
            // In the second pass of the adaptive approach this will have no effect,
            // since then exp_current_image_size will be the same as the size of exp_Fctfs
            windowFT(exp_Fctf[img_id], exp_local_Fctf[img_id], exp_current_image_size);

            // Also prepare Minvsigma2, which is the same for all img_id...
            if (img_id == 0)
            {
                if (mymodel.data_dim == 3)
                    exp_local_Minvsigma2.initZeros(ZSIZE(Fimg), YSIZE(Fimg), XSIZE(Fimg));
                else
                    exp_local_Minvsigma2.initZeros(YSIZE(Fimg), XSIZE(Fimg));

                // With optics_group and relevant size of Fimg, calculate inverse of sigma^2 for relevant parts of Mresol
                FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(exp_local_Minvsigma2)
                {
                    int ires = *(myMresol + n);
                    int ires_remapped = ROUND(remap_image_sizes * ires);
                    // Exclude origin (ires==0) from the Probability-calculation
                    // This way we are invariant to additive factors
                    if (ires > 0 && ires_remapped < XSIZE(mymodel.sigma2_noise[optics_group]))
                        DIRECT_MULTIDIM_ELEM(exp_local_Minvsigma2, n) = 1. / (sigma2_fudge * DIRECT_A1D_ELEM(mymodel.sigma2_noise[optics_group], ires_remapped));
                }
            }

        }

        if (do_subtomo_correction)
        {
            MultidimArray<RFLOAT> STmult;
            windowFourierTransform(exp_STMulti, STmult, exp_current_image_size);

            if (is_for_store_wsums)
            {
                // We store the downsized subtomogram Fourier Multiplicity weights for updates of sigma2_noise in the storeWeightedSums function
                exp_local_STMulti = STmult;

                // We also undo the division by STmult in the first pass for getAllSquareDifferences, if in this pass do_ctf_invsig is false
                if (!do_ctf_invsig)
                {
                    FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(exp_local_Minvsigma2)
                    {
                        if (DIRECT_MULTIDIM_ELEM(STmult, n) > 0.1)
                        {
                            DIRECT_MULTIDIM_ELEM(exp_local_Minvsigma2, n) *= DIRECT_MULTIDIM_ELEM(STmult, n);
                        }
                    }
                }
            }
            else
            {
                // SHWS 23may2022: For getAllSquareDifferences: use ||CTF X- CTF^2*P*V||^2 / (sigma2_noise * M)
                // For storedWeightedSums, the factor M should not be there anymore!
                FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(exp_local_Minvsigma2)
                {
                    if (DIRECT_MULTIDIM_ELEM(STmult, n) > 0.1)
                    {
                        DIRECT_MULTIDIM_ELEM(exp_local_Minvsigma2, n) /= DIRECT_MULTIDIM_ELEM(STmult, n);
                    }
                }
            }
        }

        //Shifts are done on the fly on the gpu, if do_gpu || do_sycl || do_cpu, do_shifts_onthefly is always false!
        if (do_shifts_onthefly)
        {
            // Store a single, down-sized version of exp_Fimg[img_id] in exp_local_Fimgs_shifted[img_id]
            if (do_masked_shifts)
                exp_local_Fimgs_shifted[img_id][0] = Fimg;
            if (do_also_unmasked)
                exp_local_Fimgs_shifted_nomask[img_id][0] = Fimg_nomask;
#ifdef DEBUG_HELICAL_ORIENTATIONAL_SEARCH
            std::cerr << " MlOptimiser::precalculateShiftedImagesCtfsAndInvSigma2s(): do_shifts_onthefly && !do_gpu" << std::endl;
#endif
        }
        else if(!(do_gpu || do_sycl || do_cpu))
        {
#ifdef DEBUG_HELICAL_ORIENTATIONAL_SEARCH
            Image<RFLOAT> img_save_ori, img_save_mask, img_save_nomask;
            img_save_ori.clear();
            img_save_ori().resize((mymodel.data_dim == 3) ? (mymodel.ori_size) : (1), mymodel.ori_size, mymodel.ori_size);
            img_save_ori().initZeros();
            img_save_mask.clear();
            img_save_mask().resize((mymodel.data_dim == 3) ? (mymodel.ori_size) : (1), mymodel.ori_size, mymodel.ori_size);
            img_save_mask().initZeros();
            img_save_nomask.clear();
            img_save_nomask().resize((mymodel.data_dim == 3) ? (mymodel.ori_size) : (1), mymodel.ori_size, mymodel.ori_size);
            img_save_nomask().initZeros();
#endif
            // Store all translated variants of Fimg
            int my_trans_image = 0;
            for (long int itrans = exp_itrans_min; itrans <= exp_itrans_max; itrans++)
            {

                // First get the non-oversampled translations as defined by the sampling object
                std::vector<RFLOAT > oversampled_translations_x, oversampled_translations_y, oversampled_translations_z;
                // Jun01,2014 - Shaoda & Sjors, Helical refinement
                sampling.getTranslationsInPixel(itrans, exp_current_oversampling, my_pixel_size, oversampled_translations_x, oversampled_translations_y, oversampled_translations_z,
                        (do_helical_refine) && (!ignore_helical_symmetry));
#ifdef DEBUG_HELICAL_ORIENTATIONAL_SEARCH
                std::cerr << "MlOptimiser::precalculateShiftedImagesCtfsAndInvSigma2s(): Store all translated variants of Fimg" << std::endl;
#endif
                // Then loop over all its oversampled relatives
                for (long int iover_trans = 0; iover_trans < oversampled_translations_x.size(); iover_trans++, my_trans_image++)
                {
                    // Helical reconstruction: rotate oversampled_translations_x[iover_trans] and oversampled_translations_y[iover_trans] according to rlnAnglePsi of this particle!
                    RFLOAT xshift = 0., yshift = 0., zshift = 0.;

                    xshift = oversampled_translations_x[iover_trans];
                    yshift = oversampled_translations_y[iover_trans];
                    if (mymodel.data_dim == 3 || mydata.is_tomo)
                        zshift = oversampled_translations_z[iover_trans];

                    // For subtomo: convert 3D shifts in the tomogram to 2D shifts in the tilt series images
                    if (mydata.is_tomo)
                    {
                        // exp_old_offset has not been applied (as it is selfRounded() for 2D images...), so do this now
                        // For helices: op.old_offset is in HELICAL COORDS, not CART_COORDS!
                        xshift += XX(exp_old_offset);
                        yshift += YY(exp_old_offset);
                        zshift += ZZ(exp_old_offset);
                    }

                    if ( (do_helical_refine) && (!ignore_helical_symmetry) )
                    {
                        RFLOAT rot_deg = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_ROT);
                        RFLOAT tilt_deg = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_TILT);
                        RFLOAT psi_deg = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_PSI);
#ifdef DEBUG_HELICAL_ORIENTATIONAL_SEARCH
                        std::cerr << "Helical xyz shift = (" << xshift << ", " << yshift << ", " << zshift << ")" << std::endl;
#endif
                        transformCartesianAndHelicalCoords(xshift, yshift, zshift, xshift, yshift, zshift, rot_deg, tilt_deg, psi_deg, mymodel.data_dim, HELICAL_TO_CART_COORDS);
#ifdef DEBUG_HELICAL_ORIENTATIONAL_SEARCH
                        std::cerr << "Cartesian xyz shift = (" << xshift << ", " << yshift << ", " << zshift << ")" << std::endl;
#endif
                    }

                    // For subtomo: convert 3D shifts in the tomogram to 2D shifts in the tilt series images
                    if (mydata.is_tomo)
                    {
                        mydata.getTranslationInTiltSeries(part_id, img_id, xshift, yshift, zshift, xshift, yshift, zshift);
                    }

                    // Shift through phase-shifts in the Fourier transform
                    // Note that the shift search range is centered around (exp_old_xoff, exp_old_yoff)
                    if (do_masked_shifts)
                    {
                        exp_local_Fimgs_shifted[img_id][my_trans_image].resize(Fimg);
                        shiftFT(Fimg, exp_local_Fimgs_shifted[img_id][my_trans_image], (RFLOAT)mymodel.ori_size, xshift, yshift, zshift);
#ifdef DEBUG_HELICAL_ORIENTATIONAL_SEARCH
                        if ( (do_helical_refine) && (!ignore_helical_symmetry) )  // Shall we let 2D classification do this as well?
                        {
                            std::cerr << " Size of Fourier map (Z, Y, X) = "
                                    << ZSIZE(exp_local_Fimgs_shifted[img_id][my_trans_image]) << ", "
                                    << YSIZE(exp_local_Fimgs_shifted[img_id][my_trans_image]) << ", "
                                    << XSIZE(exp_local_Fimgs_shifted[img_id][my_trans_image]) << std::endl;
                            std::cerr << " mymodel.ori_size = " << mymodel.ori_size << std::endl;
                            MultidimArray<Complex> Faux, Fo;
                            Image<RFLOAT> tt;
                            FourierTransformer transformer;
                            tt().resize((mymodel.data_dim == 3) ? (mymodel.ori_size) : (1), mymodel.ori_size, mymodel.ori_size);
                            Faux = exp_local_Fimgs_shifted[img_id][my_trans_image];
                            windowFT(Faux, Fo, mymodel.ori_size);
                            transformer.inverseFourierTransform(Fo, tt());
                            CenterFFT(tt(), false);
                            img_save_mask() += tt();
                            img_save_mask.write("translational_searches_mask_helix.spi");
                            std::cerr << " written translational_searches_mask_helix.spi; press any key to continue..." << std::endl;
                            std::string str;
                            std::cin >> str;
                        }
#endif
                    }
                    if (do_also_unmasked)
                    {
                        exp_local_Fimgs_shifted_nomask[img_id][my_trans_image].resize(Fimg_nomask);
                        shiftFT(Fimg_nomask, exp_local_Fimgs_shifted_nomask[img_id][my_trans_image], (RFLOAT)mymodel.ori_size, xshift, yshift, zshift);
#ifdef DEBUG_HELICAL_ORIENTATIONAL_SEARCH
                        if ( (do_helical_refine) && (!ignore_helical_symmetry) )
                        {
                            std::cerr << " Size of Fourier map (Z, Y, X) = "
                                    << ZSIZE(exp_local_Fimgs_shifted_nomask[img_id][my_trans_image]) << ", "
                                    << YSIZE(exp_local_Fimgs_shifted_nomask[img_id][my_trans_image]) << ", "
                                    << XSIZE(exp_local_Fimgs_shifted_nomask[img_id][my_trans_image]) << std::endl;
                            std::cerr << " mymodel.ori_size = " << mymodel.ori_size << std::endl;
                            copMultidimArray<Complex> Faux, Fo;
                            Image<RFLOAT> tt;
                            FourierTransformer transformer;
                            tt().resize((mymodel.data_dim == 3) ? (mymodel.ori_size) : (1), mymodel.ori_size, mymodel.ori_size);
                            Faux = exp_local_Fimgs_shifted_nomask[img_id][my_trans_image];
                            windowFT(Faux, Fo, mymodel.ori_size);
                            transformer.inverseFourierTransform(Fo, tt());
                            CenterFFT(tt(), false);
                            img_save_nomask() += tt();
                            img_save_nomask.write("translational_searches_nomask_helix.spi");
                            std::cerr << " written translational_searches_nomask_helix.spi; press any key to continue..." << std::endl;
                            std::string str;
                            std::cin >> str;
                        }
#endif
                    }
                }
            }
        }
    }
#ifdef TIMING
    if (part_id == mydata.sorted_idx[exp_my_first_part_id])
    {
        if (do_also_unmasked)
            timer.toc(TIMING_ESP_PRECW);
        else if (exp_current_oversampling == 0) timer.toc(TIMING_ESP_PREC1);
        else timer.toc(TIMING_ESP_PREC2);
    }
#endif

}

bool MlOptimiser::isSignificantAnyImageAnyTranslation(long int iorient, int exp_itrans_min, int exp_itrans_max, MultidimArray<bool> &exp_Mcoarse_significant)
{

    long int exp_nr_trans = exp_itrans_max - exp_itrans_min + 1;
    long int ihidden = iorient * exp_nr_trans;
    for (long int itrans = exp_itrans_min; itrans <= exp_itrans_max; itrans++, ihidden++)
    {
#ifdef DEBUG_CHECKSIZES
        if (ihidden >= XSIZE(exp_Mcoarse_significant))
        {
            std::cerr << " ihidden= " << ihidden << " XSIZE(exp_Mcoarse_significant)= " << XSIZE(exp_Mcoarse_significant) << std::endl;
            std::cerr << " iorient= " << iorient << " itrans= " << itrans << " exp_nr_trans= " << exp_nr_trans << std::endl;
            REPORT_ERROR("ihidden > XSIZE: ");
        }
#endif
        if (DIRECT_A1D_ELEM(exp_Mcoarse_significant, ihidden))
            return true;
    }
    return false;

}



const std::vector<MultidimArray<Complex > >* MlOptimiser::getCachedReferenceProjections(
        int iclass, int optics_group, int ipass,
        long int idir_min, long int idir_max,
        long int ipsi_min, long int ipsi_max,
        long int nr_oversampled_rot, int current_oversampling,
        long int slice_xdim, long int slice_ydim, long int slice_zdim)
{
    // Only worth doing for the NUFFT projector, whose cost per slice is orders of
    // magnitude above the trilinear stencil's.
    if (mymodel.projector_interpolator != FINUFFT) return NULL;
    if (refproj_cache_budget_mb <= 0) return NULL;

    // Every condition below is one under which the orientation behind a given
    // (idir, ipsi, iover_rot) index is *not* the same for every particle:
    //  - multi-body: the Euler matrix is composed with the particle's own Aori
    //  - tomography: composed with the per-image tilt-series rotation
    //  - orientational priors: idir/ipsi index into a per-particle subset
    //    (HealpixSampling::getOrientations redirects through
    //     pointer_dir_nonzeroprior / pointer_psi_nonzeroprior)
    //  - skipped alignment/rotation: the angles come from the particle metadata
    if (mymodel.nr_bodies > 1) return NULL;
    if (mydata.is_tomo) return NULL;
    if (mymodel.orientational_prior_mode != NOPRIOR) return NULL;
    if (do_skip_align || do_skip_rotate) return NULL;

    const long int nr_dir = idir_max - idir_min + 1;
    const long int nr_psi = ipsi_max - ipsi_min + 1;
    if (nr_dir <= 0 || nr_psi <= 0 || nr_oversampled_rot <= 0) return NULL;

    const long int nr_slices = nr_dir * nr_psi * nr_oversampled_rot;
    const size_t slice_elems = (size_t)slice_xdim * (size_t)slice_ydim * (size_t)slice_zdim;
    const size_t need = (size_t)nr_slices * slice_elems * sizeof(Complex);
    const size_t budget = (size_t)refproj_cache_budget_mb * 1024u * 1024u;

    const long int key = ((long int)iclass * (long int)mydata.obsModel.numberOfOpticsGroups()
                          + (long int)optics_group) * 2 + (long int)ipass;

    const std::vector<MultidimArray<Complex > > *result = NULL;

    #pragma omp critical(RELION_refproj_cache)
    {
        // The references change every iteration, and so may the image size
        if (refproj_cache_iter != iter)
        {
            refproj_cache.clear();
            refproj_cache_bytes = 0;
            refproj_cache_iter = iter;
        }

        std::map<long int, std::vector<MultidimArray<Complex > > >::iterator it = refproj_cache.find(key);

        if (it != refproj_cache.end())
        {
            // Guard against anything that would make the stored slices the wrong
            // shape or the wrong length; falling back is always safe.
            const std::vector<MultidimArray<Complex > > &have = it->second;
            if ((long int)have.size() == nr_slices && nr_slices > 0
                && (long int)XSIZE(have[0]) == slice_xdim
                && (long int)YSIZE(have[0]) == slice_ydim
                && (long int)ZSIZE(have[0]) == slice_zdim)
            {
                result = &have;
            }
        }
        else if (need <= budget && refproj_cache_bytes + need <= budget)
        {
            std::vector<MultidimArray<Complex > > &slices = refproj_cache[key];
            slices.resize(nr_slices);

            std::vector<Matrix2D<RFLOAT> > As(nr_slices);
            std::vector<RFLOAT> my_rot, my_tilt, my_psi;
            // Deliberately empty: this path is only taken when there are no priors
            std::vector<int> no_dir_ptr, no_psi_ptr;
            std::vector<RFLOAT> no_dir_prior, no_psi_prior;

            long int n = 0;
            for (long int idir = idir_min; idir <= idir_max; idir++)
            for (long int ipsi = ipsi_min; ipsi <= ipsi_max; ipsi++)
            {
                sampling.getOrientations(idir, ipsi, current_oversampling, my_rot, my_tilt, my_psi,
                        no_dir_ptr, no_dir_prior, no_psi_ptr, no_psi_prior);

                for (long int iover_rot = 0; iover_rot < nr_oversampled_rot; iover_rot++, n++)
                {
                    Euler_angles2matrix(my_rot[iover_rot], my_tilt[iover_rot], my_psi[iover_rot], As[n], false);
                    As[n] = mydata.obsModel.applyAnisoMag(As[n], optics_group);
                    As[n] = mydata.obsModel.applyScaleDifference(As[n], optics_group, mymodel.ori_size, mymodel.pixel_size);
                    slices[n].resize(slice_zdim, slice_ydim, slice_xdim);
                    slices[n].initZeros();
                }
            }

            // Project in chunks: one batched FINUFFT call holds coordinate and
            // output buffers for every query point at once, so an unbounded batch
            // would need more transient memory than the cache itself.
            const size_t max_points_per_call = 4000000;
            const long int chunk = XMIPP_MAX((long int)1,
                    (long int)(max_points_per_call / XMIPP_MAX((size_t)1, slice_elems)));

            Projector &myproj = mymodel.PPref[iclass];
            for (long int first = 0; first < nr_slices; first += chunk)
            {
                const long int last = XMIPP_MIN(nr_slices - 1, first + chunk - 1);
                std::vector<Matrix2D<RFLOAT> > chunk_A(As.begin() + first, As.begin() + last + 1);
                std::vector<MultidimArray<Complex > *> chunk_out(last - first + 1);
                for (long int i = 0; i <= last - first; i++)
                    chunk_out[i] = &slices[first + i];

                myproj.get2DFourierTransformMany(chunk_out, chunk_A);
            }

            refproj_cache_bytes += need;
            result = &slices;

            if (verb > 0 && refproj_cache.size() == 1)
            {
                std::cout << " Caching " << nr_slices << " shared NUFFT reference projections per class"
                          << " (" << (need / (1024 * 1024)) << " MB); they are the same for every particle"
                          << " under a global angular search." << std::endl;
            }
        }
    }

    return result;
}

void MlOptimiser::getAllSquaredDifferences(long int part_id, int ibody,
        int exp_ipass, int exp_current_oversampling, int metadata_offset,
        int exp_idir_min, int exp_idir_max, int exp_ipsi_min, int exp_ipsi_max,
        int exp_itrans_min, int exp_itrans_max, int exp_iclass_min, int exp_iclass_max,
        RFLOAT &exp_min_diff2,
        std::vector<RFLOAT> &exp_highres_Xi2_img,
        std::vector<MultidimArray<Complex > > &exp_Fimg,
        std::vector<MultidimArray<RFLOAT> > &exp_Fctf,
        Matrix1D<RFLOAT> &exp_old_offset,
        MultidimArray<RFLOAT> &exp_Mweight,
        MultidimArray<bool> &exp_Mcoarse_significant,
        std::vector<int> &exp_pointer_dir_nonzeroprior, std::vector<int> &exp_pointer_psi_nonzeroprior,
        std::vector<RFLOAT> &exp_directions_prior, std::vector<RFLOAT> &exp_psi_prior,
        std::vector<std::vector<MultidimArray<Complex > > > &exp_local_Fimgs_shifted,
        MultidimArray<RFLOAT> &exp_local_Minvsigma2,
        std::vector<MultidimArray<RFLOAT> > &exp_local_Fctf,
        std::vector<RFLOAT> &exp_local_sqrtXi2,
        MultidimArray<RFLOAT> &exp_STMulti)
{

#ifdef TIMING
    if (part_id == mydata.sorted_idx[exp_my_first_part_id])
    {
        if (exp_ipass == 0) timer.tic(TIMING_ESP_DIFF1);
        else timer.tic(TIMING_ESP_DIFF2);
    }
#endif

//#define DEBUG_GETALLDIFF2
#ifdef DEBUG_GETALLDIFF2
    std::cerr << " ipass= " << exp_ipass << " exp_current_oversampling= " << exp_current_oversampling << std::endl;
    std::cerr << " sampling.NrPsiSamplings(exp_current_oversampling)= " << sampling.NrPsiSamplings(exp_current_oversampling) << std::endl;
    std::cerr << " sampling.NrTranslationalSamplings(exp_current_oversampling)= " << sampling.NrTranslationalSamplings(exp_current_oversampling) << std::endl;
    std::cerr << " sampling.NrSamplingPoints(exp_current_oversampling)= " << sampling.NrSamplingPoints(exp_current_oversampling) << std::endl;
    std::cerr << " sampling.oversamplingFactorOrientations(exp_current_oversampling)= "<<sampling.oversamplingFactorOrientations(exp_current_oversampling) << std::endl;
    std::cerr << " sampling.oversamplingFactorTranslations(exp_current_oversampling)= "<<sampling.oversamplingFactorTranslations(exp_current_oversampling) << std::endl;
#endif

    // Initialise min_diff and exp_Mweight for this pass
    int exp_nr_images = mydata.numberOfImagesInParticle(part_id);
    long int exp_nr_dir = (do_skip_align || do_skip_rotate) ? 1 : sampling.NrDirections(0, &exp_pointer_dir_nonzeroprior);
    long int exp_nr_psi = (do_skip_align || do_skip_rotate || do_only_sample_tilt) ? 1 : sampling.NrPsiSamplings(0, &exp_pointer_psi_nonzeroprior);
    long int exp_nr_trans = (do_skip_align) ? 1 : sampling.NrTranslationalSamplings();
    long int exp_nr_oversampled_rot = sampling.oversamplingFactorOrientations(exp_current_oversampling);
    long int exp_nr_oversampled_trans = sampling.oversamplingFactorTranslations(exp_current_oversampling);

    int group_id = mydata.getGroupId(part_id);
    RFLOAT my_pixel_size = mydata.getImagePixelSize(part_id);
    int optics_group = mydata.getOpticsGroup(part_id);

    exp_Mweight.resize(mymodel.nr_classes * exp_nr_dir * exp_nr_psi * exp_nr_trans * exp_nr_oversampled_rot * exp_nr_oversampled_trans);
    exp_Mweight.initConstant(-999.);
    if (exp_ipass==0)
        exp_Mcoarse_significant.clear();

    exp_min_diff2 = LARGE_NUMBER;

    std::vector<MultidimArray<Complex > > dummy;
    std::vector<std::vector<MultidimArray<Complex > > > dummy2;
    MultidimArray<RFLOAT> dymmyR;

    precalculateShiftedImagesCtfsAndInvSigma2s(false, false, part_id, exp_current_oversampling, metadata_offset,
            exp_itrans_min, exp_itrans_max, exp_Fimg, dummy, exp_Fctf, exp_old_offset, exp_local_Fimgs_shifted, dummy2,
            exp_local_Fctf, exp_local_sqrtXi2, exp_local_Minvsigma2, exp_STMulti, dymmyR);

    // Loop only from exp_iclass_min to exp_iclass_max to deal with seed generation in first iteration
    for (int exp_iclass = exp_iclass_min; exp_iclass <= exp_iclass_max; exp_iclass++)
    {
        if (mymodel.pdf_class[exp_iclass] > 0.)
        {
            // Local variables
            std::vector< RFLOAT > oversampled_rot, oversampled_tilt, oversampled_psi;
            std::vector< RFLOAT > oversampled_translations_x, oversampled_translations_y, oversampled_translations_z;
            MultidimArray<Complex > Fimg, Fref, Frefctf, Fimg_otfshift;
            RFLOAT *Minvsigma2;
            Matrix2D<RFLOAT> A, Abody, Aori;

            if (mymodel.nr_bodies > 1)
            {
                RFLOAT rot_ori = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_ROT);
                RFLOAT tilt_ori = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_TILT);
                RFLOAT psi_ori = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_PSI);
                Euler_angles2matrix(rot_ori, tilt_ori, psi_ori, Aori, false);
            }

            Fref.resize(exp_local_Minvsigma2);
            Frefctf.resize(exp_local_Minvsigma2);
            if (do_shifts_onthefly)
                Fimg_otfshift.resize(Frefctf);

            // A single FINUFFT type-2 call costs one FFT of FINUFFT's internal
            // upsampled grid however few points it evaluates, so projecting one
            // orientation at a time would be hopeless: the whole point of the
            // batched interface is to spread that one FFT over as many slices as
            // will fit in memory.  Directions are therefore processed in blocks,
            // and every slice the loops below will ask for in the current block is
            // pre-projected in one call.  The cache is keyed on
            // (idir, ipsi, iover_rot, img_id) rather than on iteration order, so if
            // this enumeration ever drifts out of step with the main loop the cost
            // is a fallback projection, not a wrong answer.
            // First choice: the shared, once-per-iteration cache.  Under a global
            // angular search every particle asks for exactly the same projections,
            // so the NUFFT cost is paid once for the whole job rather than once per
            // particle.  NULL means it does not apply here (local searches,
            // multi-body, tomography) or does not fit in --finufft_cache_mb, and we
            // fall back to the per-particle batching below.
            const std::vector<MultidimArray<Complex > > *shared_refproj =
                    getCachedReferenceProjections(exp_iclass, optics_group, exp_ipass,
                            exp_idir_min, exp_idir_max, exp_ipsi_min, exp_ipsi_max,
                            exp_nr_oversampled_rot, exp_current_oversampling,
                            XSIZE(exp_local_Minvsigma2), YSIZE(exp_local_Minvsigma2), ZSIZE(exp_local_Minvsigma2));

            const bool do_finufft_batch = (mymodel.projector_interpolator == FINUFFT) && (shared_refproj == NULL);
            const long int nr_ipsi_batch = exp_ipsi_max - exp_ipsi_min + 1;
            const long int nr_per_dir = nr_ipsi_batch * exp_nr_oversampled_rot * exp_nr_images;
            long int nr_dir_per_batch = 1;
            std::vector<MultidimArray<Complex > > finufft_batch_slices;
            std::vector<long int> finufft_batch_index;
            long int finufft_block_first_dir = -1;

            if (do_finufft_batch)
            {
                const size_t slice_bytes = MULTIDIM_SIZE(exp_local_Minvsigma2) * sizeof(Complex);
                const size_t budget = (size_t)finufft_batch_budget_mb * 1024u * 1024u;
                const size_t per_dir_bytes = XMIPP_MAX((size_t)1, (size_t)nr_per_dir * slice_bytes);
                nr_dir_per_batch = (long int)XMIPP_MAX((size_t)1, budget / per_dir_bytes);
                nr_dir_per_batch = XMIPP_MIN(nr_dir_per_batch, exp_idir_max - exp_idir_min + 1);
            }

            for (long int idir = exp_idir_min, iorient = 0; idir <= exp_idir_max; idir++)
            {
                if (do_finufft_batch && (finufft_block_first_dir < 0 || idir >= finufft_block_first_dir + nr_dir_per_batch))
                {
                    finufft_block_first_dir = idir;
                    const long int block_last_dir = XMIPP_MIN(exp_idir_max, idir + nr_dir_per_batch - 1);

                    finufft_batch_slices.clear();
                    finufft_batch_index.assign((size_t)nr_dir_per_batch * nr_per_dir, -1);

                    std::vector<Matrix2D<RFLOAT> > batch_A;
                    std::vector<long int> batch_key;
                    std::vector<RFLOAT> batch_rot, batch_tilt, batch_psi;

                    for (long int jdir = idir; jdir <= block_last_dir; jdir++)
                    for (long int ipsi = exp_ipsi_min; ipsi <= exp_ipsi_max; ipsi++)
                    {
                        const long int my_iorient = (jdir - exp_idir_min) * nr_ipsi_batch + (ipsi - exp_ipsi_min);
                        const long int my_iorientclass = exp_iclass * exp_nr_dir * exp_nr_psi + my_iorient;

                        RFLOAT my_pdf;
                        if (do_skip_align || do_skip_rotate)
                            my_pdf = mymodel.pdf_class[exp_iclass];
                        else if (mymodel.orientational_prior_mode == NOPRIOR)
                            my_pdf = DIRECT_MULTIDIM_ELEM(mymodel.pdf_direction[exp_iclass], jdir);
                        else
                            my_pdf = exp_directions_prior[jdir] * exp_psi_prior[ipsi];

                        const bool my_proceed = (exp_ipass == 0) ? true :
                            isSignificantAnyImageAnyTranslation(my_iorientclass, exp_itrans_min, exp_itrans_max, exp_Mcoarse_significant);

                        if (!(my_proceed && my_pdf > 0.)) continue;

                        sampling.getOrientations(jdir, ipsi, exp_current_oversampling, batch_rot, batch_tilt, batch_psi,
                                exp_pointer_dir_nonzeroprior, exp_directions_prior, exp_pointer_psi_nonzeroprior, exp_psi_prior);

                        for (long int iover_rot = 0; iover_rot < exp_nr_oversampled_rot; iover_rot++)
                        for (int img_id = 0; img_id < exp_nr_images; img_id++)
                        {
                            Matrix2D<RFLOAT> Abatch;
                            Euler_angles2matrix(batch_rot[iover_rot], batch_tilt[iover_rot], batch_psi[iover_rot], Abatch, false);
                            if (mymodel.nr_bodies > 1)
                                Abatch = Aori * (mymodel.orient_bodies[ibody]).transpose() * A_rot90 * Abatch * mymodel.orient_bodies[ibody];
                            if (mydata.is_tomo) Abatch = mydata.getRotationMatrix(part_id, img_id) * Abatch;
                            Abatch = mydata.obsModel.applyAnisoMag(Abatch, optics_group);
                            Abatch = mydata.obsModel.applyScaleDifference(Abatch, optics_group, mymodel.ori_size, mymodel.pixel_size);

                            batch_A.push_back(Abatch);
                            batch_key.push_back(((jdir - idir) * nr_per_dir)
                                    + (((ipsi - exp_ipsi_min) * exp_nr_oversampled_rot + iover_rot) * exp_nr_images) + img_id);
                        }
                    }

                    if (!batch_A.empty())
                    {
                        finufft_batch_slices.resize(batch_A.size());
                        for (size_t ib = 0; ib < batch_A.size(); ib++)
                        {
                            finufft_batch_slices[ib].resize(exp_local_Minvsigma2);
                            finufft_batch_slices[ib].initZeros();
                            finufft_batch_index[batch_key[ib]] = (long int)ib;
                        }
                        Projector &myproj = (mymodel.nr_bodies > 1) ? mymodel.PPref[ibody] : mymodel.PPref[exp_iclass];
                        myproj.get2DFourierTransformMany(finufft_batch_slices, batch_A);
                    }
                }

                for (long int ipsi = exp_ipsi_min; ipsi <= exp_ipsi_max; ipsi++, iorient++)
                {
                    long int iorientclass = exp_iclass * exp_nr_dir * exp_nr_psi + iorient;

                    // Get prior for this direction and skip calculation if prior==0
                    RFLOAT pdf_orientation;
                    if (do_skip_align || do_skip_rotate)
                    {
                        #ifdef DEBUG_CHECKSIZES
                        if (exp_iclass >= mymodel.pdf_class.size())
                        {
                            std::cerr<< "exp_iclass= "<<exp_iclass<<" mymodel.pdf_class.size()= "<< mymodel.pdf_class.size() <<std::endl;
                            REPORT_ERROR("exp_iclass >= mymodel.pdf_class.size()");
                        }
                        #endif
                        pdf_orientation = mymodel.pdf_class[exp_iclass];
                    }
                    else if (mymodel.orientational_prior_mode == NOPRIOR)
                    {
#ifdef DEBUG_CHECKSIZES
                        if (idir >= XSIZE(mymodel.pdf_direction[exp_iclass]))
                        {
                            std::cerr<< "idir= "<<idir<<" XSIZE(mymodel.pdf_direction[exp_iclass])= "<< XSIZE(mymodel.pdf_direction[exp_iclass]) <<std::endl;
                            REPORT_ERROR("idir >= mymodel.pdf_direction[exp_iclass].size()");
                        }
#endif
                        pdf_orientation = DIRECT_MULTIDIM_ELEM(mymodel.pdf_direction[exp_iclass], idir);
                    }
                    else
                    {
                        pdf_orientation = exp_directions_prior[idir] * exp_psi_prior[ipsi];
                    }
                    // In the first pass, always proceed
                    // In the second pass, check whether one of the translations for this orientation had a significant weight in the first pass
                    // if so, proceed with projecting the reference in that direction
                    bool do_proceed = (exp_ipass==0) ? true :
                        isSignificantAnyImageAnyTranslation(iorientclass, exp_itrans_min, exp_itrans_max, exp_Mcoarse_significant);

                    if (do_proceed && pdf_orientation > 0.)
                    {
                        // Now get the oversampled (rot, tilt, psi) triplets
                        // This will be only the original (rot,tilt,psi) triplet in the first pass (exp_current_oversampling==0)
                        sampling.getOrientations(idir, ipsi, exp_current_oversampling, oversampled_rot, oversampled_tilt, oversampled_psi,
                                exp_pointer_dir_nonzeroprior, exp_directions_prior, exp_pointer_psi_nonzeroprior, exp_psi_prior);
                        // Loop over all oversampled orientations (only a single one in the first pass)
                        for (long int iover_rot = 0; iover_rot < exp_nr_oversampled_rot; iover_rot++)
                        {

                            // loop over all images inside this particle
                            for (int img_id = 0; img_id < exp_nr_images; img_id++)
                            {

                                // Get the Euler matrix
                                Euler_angles2matrix(oversampled_rot[iover_rot],
                                        oversampled_tilt[iover_rot],
                                        oversampled_psi[iover_rot], A, false);

                                // Project the reference map (into Fref)
#ifdef TIMING
                                // Only time one thread, as I also only time one MPI process
                                if (part_id == mydata.sorted_idx[exp_my_first_part_id])
                                    timer.tic(TIMING_DIFF_PROJ);
#endif


                                // For multi-body refinements, A are only 'residual' orientations, Abody is the complete Euler matrix
                                // Where this slice comes from, in order of preference:
                                // the shared per-iteration cache, then the
                                // per-direction batch, then a direct projection.
                                // The two caches are keyed on the orientation
                                // indices rather than on iteration order, so a
                                // mismatch costs a fallback projection, never a
                                // wrong answer.
                                const MultidimArray<Complex > *my_cached_ref = NULL;
                                if (shared_refproj != NULL)
                                {
                                    const long int shared_key = (((idir - exp_idir_min) * nr_ipsi_batch
                                            + (ipsi - exp_ipsi_min)) * exp_nr_oversampled_rot) + iover_rot;
                                    if (shared_key >= 0 && shared_key < (long int)shared_refproj->size())
                                        my_cached_ref = &((*shared_refproj)[shared_key]);
                                }
                                else if (do_finufft_batch)
                                {
                                    const long int my_finufft_key = ((idir - finufft_block_first_dir) * nr_per_dir)
                                            + (((ipsi - exp_ipsi_min) * exp_nr_oversampled_rot + iover_rot) * exp_nr_images) + img_id;
                                    if (my_finufft_key >= 0 && my_finufft_key < (long int)finufft_batch_index.size())
                                    {
                                        const long int idx = finufft_batch_index[my_finufft_key];
                                        if (idx >= 0) my_cached_ref = &finufft_batch_slices[idx];
                                    }
                                }

                                if (mymodel.nr_bodies > 1)
                                {
                                    Abody =  Aori * (mymodel.orient_bodies[ibody]).transpose() * A_rot90 * A * mymodel.orient_bodies[ibody];
                                    if (mydata.is_tomo) Abody = mydata.getRotationMatrix(part_id, img_id) * Abody;
                                    Abody = mydata.obsModel.applyAnisoMag(Abody, optics_group);
                                    Abody = mydata.obsModel.applyScaleDifference(Abody, optics_group, mymodel.ori_size, mymodel.pixel_size);
                                    if (my_cached_ref != NULL)
                                        Fref = *my_cached_ref;
                                    else
                                    {
                                        if (do_finufft_batch) Fref.initZeros();
                                        (mymodel.PPref[ibody]).get2DFourierTransform(Fref, Abody);
                                    }
                                }
                                else
                                {
                                    if (mydata.is_tomo) A = mydata.getRotationMatrix(part_id, img_id) * A;
                                    A = mydata.obsModel.applyAnisoMag(A, optics_group);
                                    A = mydata.obsModel.applyScaleDifference(A, optics_group, mymodel.ori_size, mymodel.pixel_size);
                                    if (my_cached_ref != NULL)
                                        Fref = *my_cached_ref;
                                    else
                                    {
                                        if (do_finufft_batch) Fref.initZeros();
                                        (mymodel.PPref[exp_iclass]).get2DFourierTransform(Fref, A);
                                    }
                                }

#ifdef TIMING
                                // Only time one thread, as I also only time one MPI process
                                if (part_id == mydata.sorted_idx[exp_my_first_part_id])
                                    timer.toc(TIMING_DIFF_PROJ);
#endif

                                Minvsigma2 = exp_local_Minvsigma2.data;

                                // Apply CTF to reference projection
                                if (do_ctf_correction && refs_are_ctf_corrected)
                                {
                                    // JO 5Mar2020: For both 2D and 3D data, CTF^2 will be provided if ctf_premultiplied!
                                    // TODO: ignore CTF until first peak of premultiplied CTF?
                                    FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Fref)
                                    {
                                        DIRECT_MULTIDIM_ELEM(Frefctf, n) = DIRECT_MULTIDIM_ELEM(Fref, n) * DIRECT_MULTIDIM_ELEM(exp_local_Fctf[img_id], n);
                                    }
                                }
                                else
                                    Frefctf = Fref;

                                if (do_scale_correction)
                                {
                                    RFLOAT myscale = mymodel.scale_correction[group_id];
                                    FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Frefctf)
                                    {
                                        DIRECT_MULTIDIM_ELEM(Frefctf, n) *= myscale;
                                    }
                                }

                                long int ihidden = iorientclass * exp_nr_trans;
                                for (long int itrans = exp_itrans_min; itrans <= exp_itrans_max; itrans++, ihidden++)
                                {
#ifdef DEBUG_CHECKSIZES
                                    if (exp_ipass > 0 && ihidden >= XSIZE(exp_Mcoarse_significant))
                                    {
                                        std::cerr<< "ihidden= "<<ihidden<<" XSIZE(exp_Mcoarse_significant)= "<< XSIZE(exp_Mcoarse_significant) <<std::endl;
                                        REPORT_ERROR("ihidden >= XSIZE(exp_Mcoarse_significant)");
                                    }
#endif
                                    // In the first pass, always proceed
                                    // In the second pass, check whether this translations (&orientation) had a significant weight in the first pass
                                    bool do_proceed = (exp_ipass == 0) ? true : DIRECT_A1D_ELEM(exp_Mcoarse_significant, ihidden);
                                    if (do_proceed)
                                    {
                                        // Jun01,2015 - Shaoda & Sjors, Helical refinement
                                        sampling.getTranslationsInPixel(itrans, exp_current_oversampling, my_pixel_size, oversampled_translations_x, oversampled_translations_y, oversampled_translations_z,
                                                (do_helical_refine) && (!ignore_helical_symmetry));
                                        for (long int iover_trans = 0; iover_trans < exp_nr_oversampled_trans; iover_trans++)
                                        {
#ifdef TIMING
                                            // Only time one thread, as I also only time one MPI process
                                            if (part_id == mydata.sorted_idx[exp_my_first_part_id])
                                                timer.tic(TIMING_DIFF2_GETSHIFT);
#endif
                                            long int ihidden_over = sampling.getPositionOversampledSamplingPoint(ihidden, exp_current_oversampling,
                                                                                                                 iover_rot, iover_trans);
                                            /// Now get the shifted image
                                            // Use a pointer to avoid copying the entire array again in this highly expensive loop
                                            Complex *Fimg_shift;
                                            if (!do_shifts_onthefly)
                                            {
                                                long int ishift = (do_skip_align) ? 0 : (itrans - exp_itrans_min) * exp_nr_oversampled_trans + iover_trans;
#ifdef DEBUG_CHECKSIZES
                                                if (ishift >= exp_local_Fimgs_shifted.size())
                                                {
                                                    std::cerr<< "ishift= "<<ishift<<" exp_local_Fimgs_shifted.size()= "<< exp_local_Fimgs_shifted.size() <<std::endl;
                                                    std::cerr << " itrans= " << itrans << std::endl;
                                                    std::cerr << " img_id= " << img_id << std::endl;
                                                    std::cerr << " exp_nr_oversampled_trans= " << exp_nr_oversampled_trans << " exp_nr_trans= " << exp_nr_trans << " iover_trans= " << iover_trans << std::endl;
                                                    REPORT_ERROR("ishift >= exp_local_Fimgs_shifted.size()");
                                                }
#endif
                                                Fimg_shift = exp_local_Fimgs_shifted[img_id][ishift].data;
                                            }
                                            else
                                            {
                                                // Calculate shifted image on-the-fly to save replicating memory in multi-threaded jobs.
                                                // Feb01,2017 - Shaoda, on-the-fly shifts in helical reconstuctions (2D and 3D)
                                                bool use_coarse_size = ((exp_current_oversampling == 0) && (nominalSizeOf(Frefctf) == image_coarse_size[optics_group]))
                                                        || ((exp_current_oversampling > 0) && (strict_highres_exp > 0.));

                                                RFLOAT zshift = 0.;
                                                RFLOAT xshift = (exp_current_oversampling == 0) ? (oversampled_translations_x[0]) : (oversampled_translations_x[iover_trans]);
                                                RFLOAT yshift = (exp_current_oversampling == 0) ? (oversampled_translations_y[0]) : (oversampled_translations_y[iover_trans]);
                                                if (mymodel.data_dim == 3 || mydata.is_tomo)
                                                    zshift = (exp_current_oversampling == 0) ? (oversampled_translations_z[0]) : (oversampled_translations_z[iover_trans]);

                                                // For subtomo: convert 3D shifts in the tomogram to 2D shifts in the tilt series images
                                                if (mydata.is_tomo)
                                                {
                                                    // exp_old_offset was not yet applied for subtomos!
                                                    // For helices: op.old_offset is in HELICAL COORDS, not CART_COORDS!
                                                    xshift += XX(exp_old_offset);
                                                    yshift += YY(exp_old_offset);
                                                    zshift += ZZ(exp_old_offset);
                                                }

                                                if ((do_helical_refine) && (!ignore_helical_symmetry))
                                                {
                                                    RFLOAT rot_deg = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_ROT);
                                                    RFLOAT tilt_deg = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_TILT);
                                                    RFLOAT psi_deg = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_PSI);
                                                    transformCartesianAndHelicalCoords(
                                                                xshift, yshift, zshift,
                                                                xshift, yshift, zshift,
                                                                rot_deg, tilt_deg, psi_deg,
                                                                mymodel.data_dim,
                                                                HELICAL_TO_CART_COORDS);
                                                }

                                                // For subtomo: convert 3D shifts in the tomogram to 2D shifts in the tilt series images
                                                if (mydata.is_tomo)
                                                {
                                                    mydata.getTranslationInTiltSeries(part_id, img_id,
                                                                                      xshift, yshift, zshift,
                                                                                      xshift, yshift, zshift);
                                                }

                                                shiftTabFT(
                                                        exp_local_Fimgs_shifted[img_id][0],
                                                        Fimg_otfshift,
                                                        (RFLOAT)mymodel.ori_size,
                                                        (use_coarse_size) ? (image_coarse_size[optics_group]) : (image_current_size[optics_group]),
                                                        tab_sin, tab_cos,
                                                        xshift, yshift, zshift);

                                                Fimg_shift = Fimg_otfshift.data;
                                            }
#ifdef TIMING
                                            // Only time one thread, as I also only time one MPI process
                                            if (part_id == mydata.sorted_idx[exp_my_first_part_id])
                                                timer.toc(TIMING_DIFF2_GETSHIFT);
#endif

#ifdef TIMING
                                            // Only time one thread, as I also only time one MPI process
                                            if (part_id == mydata.sorted_idx[exp_my_first_part_id])
                                                timer.tic(TIMING_DIFF_DIFF2);
#endif

                                            RFLOAT diff2;
                                            if ((iter == 1 && do_firstiter_cc) || do_always_cc)
                                            {
                                                // Do not calculate squared-differences, but signal product
                                                // Negative values because smaller is worse in this case
                                                diff2 = 0.;
                                                RFLOAT suma2 = 0.;
                                                FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Frefctf)
                                                {
                                                    diff2 -= (DIRECT_MULTIDIM_ELEM(Frefctf, n)).real * (*(Fimg_shift + n)).real;
                                                    diff2 -= (DIRECT_MULTIDIM_ELEM(Frefctf, n)).imag * (*(Fimg_shift + n)).imag;
                                                    suma2 += norm(DIRECT_MULTIDIM_ELEM(Frefctf, n));
                                                }
                                                // Normalised cross-correlation coefficient: divide by power of reference (power of image is a constant)
                                                // For multi-images, also divide by nr_images to calculate average CCF over all images
                                                diff2 /= sqrt(suma2) * exp_local_sqrtXi2[img_id];
                                            }
                                            else
                                            {
                                                // Calculate the actual squared difference term of the Gaussian probability function
                                                // If current_size < mymodel.ori_size diff2 is initialised to the sum of
                                                // all |Xij|2 terms that lie between current_size and ori_size
                                                // Factor two because of factor 2 in division below, NOT because of 2-dimensionality of the complex plane!
                                                diff2 = exp_highres_Xi2_img[img_id] / 2.;
                                                FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Frefctf)
                                                {
                                                    RFLOAT diff_real = (DIRECT_MULTIDIM_ELEM(Frefctf, n)).real - (*(Fimg_shift + n)).real;
                                                    RFLOAT diff_imag = (DIRECT_MULTIDIM_ELEM(Frefctf, n)).imag - (*(Fimg_shift + n)).imag;
                                                    diff2 += (diff_real * diff_real + diff_imag * diff_imag) * 0.5 * (*(Minvsigma2 + n));
                                                }
                                            }

#ifdef TIMING
                                            // Only time one thread, as I also only time one MPI process
                                            if (part_id == mydata.sorted_idx[exp_my_first_part_id])
                                                timer.toc(TIMING_DIFF_DIFF2);
#endif

//#define DEBUG_GETALLDIFF2
#ifdef DEBUG_GETALLDIFF2
                                            omp_set_lock(&global_mutex);
                                            if (itrans == exp_itrans_min && iover_trans == 0 && ipsi == exp_ipsi_min)
                                            //if (ibody==1 && part_id == 0 && exp_ipass==0 && ihidden_over == 40217)
                                            {
                                                //std::cerr << " iover_rot= "<<iover_rot << "exp_nr_oversampled_rot= " << exp_nr_oversampled_rot << " oversampled_rot[iover_rot]= " << oversampled_rot[iover_rot]
                                                //		  << " oversampled_tilt[iover_rot]= " << oversampled_tilt[iover_rot]
                                                //	      << " oversampled_psi[iover_rot]= " <<  oversampled_psi[iover_rot];
                                                RFLOAT rrot,ttilt,ppsi;
                                                Euler_matrix2angles(A, rrot,ttilt,ppsi);
                                                std::cerr << " ihidden_over= " << ihidden_over << " diff2= " << diff2
                                                        << " sumdiff2= " << DIRECT_A1D_ELEM(exp_Mweight, ihidden_over)
                                                        << " rot= " << rrot
                                                        << " tilt= " << ttilt
                                                        << " psi= " << ppsi
                                                        // non-oversampling correct only!!
                                                        << " x= " << oversampled_translations_x[0] << " y=" << oversampled_translations_y[0];
                                                if (mydata.is_tomo)
                                                    std::cerr << " z= " <<  oversampled_translations_z[0];
                                                //std::cerr << " A= " << A << std::endl;
                                                //Euler_matrix2angles(Abody, rrot,ttilt,ppsi);
                                                //std::cerr << " Brot= " << rrot
                                                //		<< " Btilt= " << ttilt
                                                //		<< " Bpsi= " << ppsi << std::endl;

                                                FourierTransformer transformer;
                                                MultidimArray<Complex> Fish;
                                                Fish.resize(exp_local_Minvsigma2);
                                                FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Fish)
                                                {
                                                    DIRECT_MULTIDIM_ELEM(Fish, n) = *(Fimg_shift + n);
                                                }
                                                Image<RFLOAT> tt;
                                                int exp_current_image_size;
                                                if (strict_highres_exp > 0.)
                                                    // Use smaller images in both passes and keep a maximum on coarse_size, just like in FREALIGN
                                                    exp_current_image_size = image_coarse_size[optics_group];
                                                else if (adaptive_oversampling > 0)
                                                    // Use smaller images in the first pass, larger ones in the second pass
                                                    exp_current_image_size = (exp_current_oversampling == 0) ? image_coarse_size[optics_group] : image_current_size[optics_group];
                                                else
                                                    exp_current_image_size = image_current_size[optics_group];
                                                if (mymodel.data_dim == 3)
                                                    tt().resize(exp_current_image_size, exp_current_image_size, exp_current_image_size);
                                                else
                                                    tt().resize(exp_current_image_size, exp_current_image_size);
                                                transformer.inverseFourierTransform(Fish, tt());
                                                CenterFFT(tt(),false);
                                                FileName fnt = "Fimg.spi";
                                                //fnt.compose("Fimg_shift1_i", ihidden_over, "spi");
                                                tt.write(fnt);

                                                transformer.inverseFourierTransform(Frefctf, tt());
                                                CenterFFT(tt(),false);
                                                fnt="Fref.spi";
                                                //fnt.compose("Fref1_i", ihidden_over, "spi");
                                                tt.write(fnt);

                                                tt().resize(exp_local_Fctf[img_id]);
                                                FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(exp_local_Fctf[img_id])
                                                {
                                                    DIRECT_MULTIDIM_ELEM(tt(), n) = DIRECT_MULTIDIM_ELEM(exp_local_Fctf[img_id], n);
                                                }
                                                tt.write("ctf.spi");

                                                //for (int i = 0; i< mymodel.scale_correction.size(); i++)
                                                //	std::cerr << i << " scale="<<mymodel.scale_correction[i]<<std::endl;
                                                int group_id = mydata.getGroupId(part_id);
                                                RFLOAT myscale = mymodel.scale_correction[group_id];
                                                //std::cerr << " oversampled_rot[iover_rot]= " << oversampled_rot[iover_rot] << " oversampled_tilt[iover_rot]= " << oversampled_tilt[iover_rot] << " oversampled_psi[iover_rot]= " << oversampled_psi[iover_rot] << std::endl;
                                                //std::cerr << " group_id= " << group_id << " myscale= " << myscale <<std::endl;
                                                std::cerr << " itrans= " << itrans << " itrans * exp_nr_oversampled_trans +  iover_trans= " << itrans * exp_nr_oversampled_trans +  iover_trans << " ihidden= " << ihidden << std::endl;
                                                std::cerr <<" img_id= "<<img_id<<" name= "<< mydata.particles[part_id].name << std::endl;

                                                //std::cerr << " myrank= "<< myrank<<std::endl;
                                                //std::cerr << "Written Fimg_shift.spi and Fref.spi. Press any key to continue... part_id= " << part_id<< std::endl;
                                                char c;
                                                //std::cin >> c;
                                                //exit(0);
                                            }
                                            omp_unset_lock(&global_mutex);

#endif
//#define DEBUG_DIFF2_ISNAN
#ifdef DEBUG_DIFF2_ISNAN
                                            if (std::isnan(diff2))
                                            {
                                                omp_set_lock(&global_mutex);
                                                std::cerr <<" img_id= "<<img_id<<" name= "<< mydata.particles[part_id].images[img_id].name << std::endl;
                                                std::cerr << " exp_iclass= " << exp_iclass << std::endl;
                                                std::cerr << " diff2= " << diff2 << std::endl;
                                                std::cerr << " exp_highres_Xi2_img[img_id]= " << exp_highres_Xi2_img[img_id] << std::endl;
                                                std::cerr<< " exp_nr_oversampled_trans="<<exp_nr_oversampled_trans<<std::endl;
                                                std::cerr<< " exp_nr_oversampled_rot="<<exp_nr_oversampled_rot<<std::endl;
                                                std::cerr << " iover_rot= " << iover_rot << " iover_trans= " << iover_trans << " ihidden= " << ihidden << std::endl;
                                                std::cerr << " exp_current_oversampling= " << exp_current_oversampling << std::endl;
                                                std::cerr << " ihidden_over= " << ihidden_over << " XSIZE(Mweight)= " << XSIZE(exp_Mweight) << std::endl;
                                                std::cerr << " (mymodel.PPref[exp_iclass]).ori_size= " << (mymodel.PPref[exp_iclass]).ori_size << " (mymodel.PPref[exp_iclass]).r_max= " << (mymodel.PPref[exp_iclass]).r_max << std::endl;
                                                int group_id = mydata.getGroupId(part_id);
                                                std::cerr << " mymodel.scale_correction[group_id]= " << mymodel.scale_correction[group_id] << std::endl;
                                                if (std::isnan(mymodel.scale_correction[group_id]))
                                                {
                                                    for (int i=0; i < mymodel.scale_correction.size(); i++)
                                                        std::cerr << " i= " << i << " mymodel.scale_correction[i]= " << mymodel.scale_correction[i] << std::endl;
                                                }
                                                std::cerr << " group_id= " << group_id << std::endl;
                                                Image<RFLOAT> It;
                                                std::cerr << "Frefctf shape= "; Frefctf.printShape(std::cerr);
                                                MultidimArray<Complex> Fish;
                                                Fish.resize(exp_local_Minvsigma2);
                                                FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Fish)
                                                {
                                                    DIRECT_MULTIDIM_ELEM(Fish, n) = *(Fimg_shift + n);
                                                }
                                                std::cerr << "Fimg_shift shape= "; (Fish).printShape(std::cerr);
                                                It()=exp_local_Fctf[img_id];
                                                It.write("exp_local_Fctf.spi");
                                                std::cerr << "written exp_local_Fctf.spi" << std::endl;
                                                FourierTransformer transformer;
                                                Image<RFLOAT> tt;
                                                int exp_current_image_size;
                                                if (strict_highres_exp > 0.)
                                                    // Use smaller images in both passes and keep a maximum on coarse_size, just like in FREALIGN
                                                    exp_current_image_size = image_coarse_size[optics_group];
                                                else if (adaptive_oversampling > 0)
                                                    // Use smaller images in the first pass, larger ones in the second pass
                                                    exp_current_image_size = (exp_current_oversampling == 0) ? image_coarse_size[optics_group] : image_current_size[optics_group];
                                                else
                                                    exp_current_image_size = image_current_size[optics_group];
                                                tt().resize(exp_current_image_size, exp_current_image_size);
                                                transformer.inverseFourierTransform(Fish, tt());
                                                CenterFFT(tt(),false);
                                                tt.write("Fimg_shift.spi");
                                                std::cerr << "written Fimg_shift.spi" << std::endl;
                                                FourierTransformer transformer2;
                                                tt().initZeros();
                                                transformer2.inverseFourierTransform(Frefctf, tt());
                                                CenterFFT(tt(),false);
                                                tt.write("Frefctf.spi");
                                                std::cerr << "written Frefctf.spi" << std::endl;
                                                FourierTransformer transformer3;
                                                tt().initZeros();
                                                transformer3.inverseFourierTransform(Fref, tt());
                                                CenterFFT(tt(),false);
                                                tt.write("Fref.spi");
                                                std::cerr << "written Fref.spi" << std::endl;
                                                std::cerr << " A= " << A << std::endl;
                                                std::cerr << "written Frefctf.spi" << std::endl;

                                                std::cerr << " exp_iclass= " << exp_iclass << std::endl;
                                                Fref.resize(exp_local_Minvsigma2);
                                                (mymodel.PPref[exp_iclass]).get2DFourierTransform(Fref, A);
                                                transformer3.inverseFourierTransform(Fref, tt());
                                                CenterFFT(tt(),false);
                                                tt.write("Fref2.spi");
                                                std::cerr << "written Fref2.spi" << std::endl;
                                                Image<RFLOAT> Itt;
                                                Itt().resize(ZSIZE(mymodel.PPref[exp_iclass].data), YSIZE(mymodel.PPref[exp_iclass].data), XSIZE(mymodel.PPref[exp_iclass].data));
                                                FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Itt())
                                                {
                                                    DIRECT_MULTIDIM_ELEM(Itt(), n) = abs(DIRECT_MULTIDIM_ELEM(mymodel.PPref[exp_iclass].data, n));
                                                }
                                                Itt.write("PPref_data.spi");
                                                REPORT_ERROR("diff2 is not a number");
                                                omp_unset_lock(&global_mutex);
                                                exit(0);
                                            }
#endif
//#define DEBUG_VERBOSE
#ifdef DEBUG_VERBOSE
                                            omp_set_lock(&global_mutex);
                                            std::cout <<" name= "<< mydata.particles[part_id].images[img_id].name << " rot= " << oversampled_rot[iover_rot] << " tilt= "<< oversampled_tilt[iover_rot] << " psi= " << oversampled_psi[iover_rot] << std::endl;
                                            std::cout <<" name= "<< mydata.particles[part_id].images[img_id].name << " ihidden_over= " << ihidden_over << " diff2= " << diff2 << " exp_min_diff2= " << exp_min_diff2 << std::endl;
                                            omp_unset_lock(&global_mutex);
#endif
#ifdef DEBUG_CHECKSIZES
                                            if (ihidden_over >= XSIZE(exp_Mweight) )
                                            {
                                                std::cerr<< " exp_nr_oversampled_trans="<<exp_nr_oversampled_trans<<std::endl;
                                                std::cerr<< " exp_nr_oversampled_rot="<<exp_nr_oversampled_rot<<std::endl;
                                                std::cerr << " iover_rot= " << iover_rot << " iover_trans= " << iover_trans << " ihidden= " << ihidden << std::endl;
                                                std::cerr << " exp_current_oversampling= " << exp_current_oversampling << std::endl;
                                                std::cerr << " exp_itrans_min= " << exp_itrans_min <<" exp_nr_trans= " << exp_nr_trans << std::endl;
                                                std::cerr << " exp_itrans_max= " << exp_itrans_max << " iorientclass= " << iorientclass << " itrans= " << itrans << std::endl;
                                                std::cerr << " exp_nr_dir= " << exp_nr_dir << " exp_idir_min= " << exp_idir_min << " exp_idir_max= " << exp_idir_max << std::endl;
                                                std::cerr << " exp_nr_psi= " << exp_nr_psi << " exp_ipsi_min= " << exp_ipsi_min << " exp_ipsi_max= " << exp_ipsi_max << std::endl;
                                                std::cerr << " exp_iclass= " << exp_iclass << std::endl;
                                                std::cerr << " iorient= " << iorient << std::endl;
                                                std::cerr << " ihidden_over= " << ihidden_over << " XSIZE(Mweight)= " << XSIZE(exp_Mweight) << std::endl;
                                                REPORT_ERROR("ihidden_over >= XSIZE(Mweight)");
                                            }
#endif

                                            //if (ihidden_over == 0 )
                                            //{
                                            //    std::cerr << "img_id= " << img_id << " Xi2= " << exp_local_sqrtXi2[img_id] << " diff2= " << diff2 << " exp_Mweight= " << DIRECT_A1D_ELEM(exp_Mweight, ihidden_over) << std::endl;
                                            //}

                                            // Store all diff2 in exp_Mweight
                                            // SHWS 6July2022: += instead of =, as summing over all imag_id....
                                            if (fabs(DIRECT_A1D_ELEM(exp_Mweight, ihidden_over) + 999.) < 0.001 )
                                                DIRECT_A1D_ELEM(exp_Mweight, ihidden_over) = diff2;
                                            else
                                                DIRECT_A1D_ELEM(exp_Mweight, ihidden_over) += diff2;

                                            // Keep track of minimum of all diff2, only for the last image in this series
                                            if (img_id == exp_nr_images-1 && DIRECT_A1D_ELEM(exp_Mweight, ihidden_over) < exp_min_diff2)
                                            {
                                                exp_min_diff2 = DIRECT_A1D_ELEM(exp_Mweight, ihidden_over);
#ifdef DEBUG_GETALLDIFF2
                                                    std::cerr << " part_id= " << part_id << " ihidden_over= " << ihidden_over << " exp_min_diff2= " << exp_min_diff2
                                                    << " x= " << oversampled_translations_x[iover_trans] << " y=" <<oversampled_translations_y[iover_trans]
                                                    << " z= " << oversampled_translations_z[iover_trans]
                                                    << std::endl;
#endif

                                            }

                                            /*
                                            if (part_id == 0 && img_id == exp_nr_images-1)
                                            {
                                                std::cout << " ihidden_over= " << ihidden_over
                                                << " exp_min_diff2= " << exp_min_diff2 << " diff2= " << DIRECT_A1D_ELEM(exp_Mweight, ihidden_over)
                                                << " x= " << oversampled_translations_x[iover_trans] << " y= " <<oversampled_translations_y[iover_trans]
                                                << " z= " << oversampled_translations_z[iover_trans]
                                                << " rot= " << oversampled_rot[iover_rot] << " tilt= " <<  oversampled_tilt[iover_rot]
                                                << " psi= " << oversampled_psi[iover_rot]
                                                << std::endl;
                                            }
                                            */

                                        } // end loop iover_trans
                                    } // end if do_proceed translations
                                } // end loop itrans
                            } // end loop img_id
                        }// end loop iover_rot
                    } // end if do_proceed orientations
                } // end loop ipsi
            } // end loop idir
        } // end if mymodel.pdf_class[iclass] > 0.
    } // end loop iclass

#ifdef TIMING
    if (part_id == mydata.sorted_idx[exp_my_first_part_id])
    {
        if (exp_ipass == 0) timer.toc(TIMING_ESP_DIFF1);
        else timer.toc(TIMING_ESP_DIFF2);
    }
#endif
}


void MlOptimiser::convertAllSquaredDifferencesToWeights(long int part_id, int ibody, int exp_ipass,
        int exp_current_oversampling, int metadata_offset,
        int exp_idir_min, int exp_idir_max, int exp_ipsi_min, int exp_ipsi_max,
        int exp_itrans_min, int exp_itrans_max, int exp_iclass_min, int exp_iclass_max,
        MultidimArray<RFLOAT> &exp_Mweight, MultidimArray<bool> &exp_Mcoarse_significant,
        RFLOAT &exp_significant_weight, RFLOAT &exp_sum_weight,
        Matrix1D<RFLOAT> &exp_old_offset, Matrix1D<RFLOAT> &exp_prior, RFLOAT &exp_min_diff2,
        std::vector<int> &exp_pointer_dir_nonzeroprior, std::vector<int> &exp_pointer_psi_nonzeroprior,
        std::vector<RFLOAT> &exp_directions_prior, std::vector<RFLOAT> &exp_psi_prior)
{

#ifdef TIMING
    if (part_id == mydata.sorted_idx[exp_my_first_part_id])
    {
        if (exp_ipass == 0) timer.tic(TIMING_ESP_WEIGHT1);
        else timer.tic(TIMING_ESP_WEIGHT2);
    }
#endif

    // Convert the squared differences into weights
    // Note there is only one weight for each part_id, because a whole series of images is treated as one particle

    long int exp_nr_dir = (do_skip_align || do_skip_rotate) ? 1 : sampling.NrDirections(0, &exp_pointer_dir_nonzeroprior);
    long int exp_nr_psi = (do_skip_align || do_skip_rotate || do_only_sample_tilt) ? 1 : sampling.NrPsiSamplings(0, &exp_pointer_psi_nonzeroprior);
    long int exp_nr_trans = (do_skip_align) ? 1 : sampling.NrTranslationalSamplings();
    int exp_nr_images = mydata.numberOfImagesInParticle(part_id);
    long int exp_nr_oversampled_rot = sampling.oversamplingFactorOrientations(exp_current_oversampling);
    long int exp_nr_oversampled_trans = sampling.oversamplingFactorTranslations(exp_current_oversampling);

    // Initialising...
    exp_sum_weight = 0.;
    // Filament polarity: sums of the coarse weights over psi angles that are not / are flipped
    bool do_polarity_evidence = (mymodel.ref_dim == 2) && do_helical_polarity && exp_ipass == 0 && !(do_skip_align || do_skip_rotate);
    double polarity_wsum[2] = {0., 0.};

    if (exp_ipass == 0 && useCoarseFilamentScores() && needFilamentLoglik() && !filctx_loglik.empty())
        storeFilamentLoglik(part_id, exp_Mweight, exp_nr_dir * exp_nr_psi * exp_nr_trans * exp_nr_oversampled_rot * exp_nr_oversampled_trans, exp_min_diff2);

    RFLOAT my_sigma2_offset_x, my_sigma2_offset_y, my_sigma2_offset_z;
    if (offset_range_x > 0.) // after initialise() this implies also y/z ranges are > 0
    {
        my_sigma2_offset_x = (offset_range_x * offset_range_x) / 9.; // The search ranges are 3 sigma wide
        my_sigma2_offset_y = (offset_range_y * offset_range_y) / 9.; // The search ranges are 3 sigma wide
        my_sigma2_offset_z = (offset_range_z * offset_range_z) / 9.; // The search ranges are 3 sigma wide
    }
    else
    {
        my_sigma2_offset_x = my_sigma2_offset_y = my_sigma2_offset_z = (mymodel.nr_bodies > 1) ?
            mymodel.sigma_offset_bodies[ibody]*mymodel.sigma_offset_bodies[ibody] : mymodel.sigma2_offset;
    }
    if (do_helical_track_smooth && do_helical_refine && !ignore_helical_symmetry &&
        mymodel.ref_dim == 2 &&
        iter >= 3 && helical_track_sigma_A > 0.)
    {
        const RFLOAT eff_track_sigma = std::max((RFLOAT)helical_track_sigma_A, (RFLOAT)(0.75 * sampling.offset_step * mymodel.pixel_size));
        my_sigma2_offset_y = std::min(my_sigma2_offset_y, eff_track_sigma * eff_track_sigma);
    }
    RFLOAT my_offset_norm = 2. * PI * sqrt(my_sigma2_offset_x) * sqrt(my_sigma2_offset_y);
    if (mymodel.data_dim == 3 || mydata.is_tomo) my_offset_norm *= sqrt(2. * PI * my_sigma2_offset_z);

//#define DEBUG_CONVERTDIFF2W
#ifdef DEBUG_CONVERTDIFF2W
    RFLOAT max_weight = -1.;
    RFLOAT opt_psi, opt_xoff, opt_yoff;
    int opt_iover_rot, opt_iover_trans, opt_ipsi, opt_itrans;
    long int opt_ihidden, opt_ihidden_over;
#endif

    RFLOAT my_pixel_size = mydata.getImagePixelSize(part_id);

    RFLOAT exp_thisimage_sumweight = 0.;
    RFLOAT old_offset_x, old_offset_y, old_offset_z;
    if (mymodel.nr_bodies > 1)
    {
        old_offset_x = old_offset_y = old_offset_z = 0.;
    }
    else
    {
        old_offset_x = XX(exp_old_offset);
        old_offset_y = YY(exp_old_offset);
        if (mymodel.data_dim == 3 || mydata.is_tomo)
            old_offset_z = ZZ(exp_old_offset);
    }

    if ((iter == 1 && do_firstiter_cc) || do_always_cc)
    {
        // Binarize the squared differences array to skip marginalisation
        RFLOAT mymindiff2 = 99.e10;
        long int myminidx = -1;
        // Find the smallest element in this row of exp_Mweight
        for (long int i = 0; i < XSIZE(exp_Mweight); i++)
        {

            RFLOAT cc = DIRECT_A1D_ELEM(exp_Mweight, i);
            // ignore non-determined cc
            if (cc == -999.)
                continue;

            // just search for the maximum
            if (cc < mymindiff2)
            {
                mymindiff2 = cc;
                myminidx = i;
            }
        }
        // Set all except for the best hidden variable to zero and the smallest element to 1
        for (long int i = 0; i < XSIZE(exp_Mweight); i++)
            DIRECT_A1D_ELEM(exp_Mweight, i)= 0.;

        DIRECT_A1D_ELEM(exp_Mweight, myminidx)= 1.;
        exp_thisimage_sumweight += 1.;

    }
    else
    {

        // Extra normalization
        RFLOAT pdf_orientation_mean(0),pdf_offset_mean(0);
        unsigned long pdf_orientation_count(0), pdf_offset_count(0);
        for (int exp_iclass = exp_iclass_min; exp_iclass <= exp_iclass_max; exp_iclass++)
        {
            for (long int idir = exp_idir_min, iorient = 0; idir <= exp_idir_max; idir++)
                for (long int ipsi = exp_ipsi_min; ipsi <= exp_ipsi_max; ipsi++, iorient++)
                {
                    if (do_skip_align || do_skip_rotate)
                        pdf_orientation_mean += mymodel.pdf_class[exp_iclass];
                    else if (mymodel.orientational_prior_mode == NOPRIOR)
                        pdf_orientation_mean += DIRECT_MULTIDIM_ELEM(mymodel.pdf_direction[exp_iclass], idir);
                    else
                        pdf_orientation_mean += exp_directions_prior[idir] * exp_psi_prior[ipsi];
                    pdf_orientation_count++;
                }

            RFLOAT myprior_x, myprior_y, myprior_z;
            if (mymodel.nr_bodies > 1)
            {
                myprior_x = myprior_y = myprior_z = 0.;
            }
            else if (mymodel.ref_dim == 2 && !do_helical_refine)
            {
                myprior_x = XX(mymodel.prior_offset_class[exp_iclass]);
                myprior_y = YY(mymodel.prior_offset_class[exp_iclass]);
            }
            else
            {
                myprior_x = XX(exp_prior);
                myprior_y = YY(exp_prior);
                if (mymodel.data_dim == 3 || mydata.is_tomo)
                    myprior_z = ZZ(exp_prior);
            }
            for (long int itrans = exp_itrans_min; itrans <= exp_itrans_max; itrans++)
            {
                RFLOAT offset_x = old_offset_x + sampling.translations_x[itrans];
                RFLOAT offset_y = old_offset_y + sampling.translations_y[itrans];
                RFLOAT tdiff2 = 0.;
                if ( (!do_helical_refine) || (ignore_helical_symmetry) )
                    tdiff2 += (offset_x - myprior_x) * (offset_x - myprior_x) / (-2. * my_sigma2_offset_x);
                tdiff2 += (offset_y - myprior_y) * (offset_y - myprior_y) / (-2. * my_sigma2_offset_y);
                if (mymodel.data_dim == 3 || mydata.is_tomo)
                {
                    RFLOAT offset_z = old_offset_z + sampling.translations_z[itrans];
                    if ( (!do_helical_refine) || (ignore_helical_symmetry) )
                        tdiff2 += (offset_z - myprior_z) * (offset_z - myprior_z) / (-2. * my_sigma2_offset_z);
                }
                // As of version 3.1, sigma_offsets are in Angstroms!
                tdiff2 *= my_pixel_size * my_pixel_size;

                // P(offset|sigma2_offset)
                // This is the probability of the offset, given the model offset and variance.
                RFLOAT pdf_offset;
                if (my_sigma2_offset_x < 0.0001)
                    pdf_offset_mean += ( tdiff2 > 0.) ? 0. : 1.;
                else
                {
                    pdf_offset_mean += exp(tdiff2) / my_offset_norm;
                }
                pdf_offset_count ++;
            }
        }
        pdf_orientation_mean /= (RFLOAT) pdf_orientation_count;
        pdf_offset_mean /= (RFLOAT) pdf_offset_count;

        // Loop from iclass_min to iclass_max to deal with seed generation in first iteration
        for (int exp_iclass = exp_iclass_min; exp_iclass <= exp_iclass_max; exp_iclass++)
        {

            // Make PdfOffset calculation much faster...
            RFLOAT myprior_x, myprior_y, myprior_z;
            if (mymodel.nr_bodies > 1)
            {
                myprior_x = myprior_y = myprior_z = 0.;
            }
            else if (mymodel.ref_dim == 2 && !do_helical_refine)
            {
                myprior_x = XX(mymodel.prior_offset_class[exp_iclass]);
                myprior_y = YY(mymodel.prior_offset_class[exp_iclass]);
            }
            else
            {
                myprior_x = XX(exp_prior);
                myprior_y = YY(exp_prior);
                if (mymodel.data_dim == 3 || mydata.is_tomo)
                    myprior_z = ZZ(exp_prior);
            }

            for (long int idir = exp_idir_min, iorient = 0; idir <= exp_idir_max; idir++)
            {
                for (long int ipsi = exp_ipsi_min; ipsi <= exp_ipsi_max; ipsi++, iorient++)
                {
                    long int iorientclass = exp_iclass * exp_nr_dir * exp_nr_psi + iorient;
                    RFLOAT pdf_orientation;

                    // Get prior for this direction
                    if (do_skip_align || do_skip_rotate)
                    {
                        pdf_orientation = mymodel.pdf_class[exp_iclass];
                    }
                    else if (mymodel.orientational_prior_mode == NOPRIOR)
                    {
                        pdf_orientation = DIRECT_MULTIDIM_ELEM(mymodel.pdf_direction[exp_iclass], idir);
                    }
                    else
                    {
                        // P(orientation) = P(idir|dir_prior) * P(ipsi|psi_prior)
                        // This is the probability of the orientation, given the gathered
                        // statistics of all assigned orientations of the dataset, since we
                        // are assigning a gaussian prior to all parameters.
                        pdf_orientation = exp_directions_prior[idir] * exp_psi_prior[ipsi];
                    }
                    pdf_orientation *= helicalContextPrior(part_id, exp_iclass);
                    int polarity_mode = (do_polarity_evidence) ? helicalPolarityMode(part_id, exp_pointer_psi_nonzeroprior[ipsi]) : 0;

                    if (pdf_orientation_mean != 0.)
                        pdf_orientation /= pdf_orientation_mean;
                    pdf_orientation *= helical2dClassFactor(part_id, exp_iclass) * filamentClassFactor(part_id, exp_iclass) * sharedRefSeedFactor(part_id, exp_iclass);

                    RFLOAT rot_myprior_x = myprior_x;
                    RFLOAT rot_myprior_y = myprior_y;
                    RFLOAT rot_myprior_z = myprior_z;
                    {
                        RFLOAT mypriors_len2 = rot_myprior_x * rot_myprior_x + rot_myprior_y * rot_myprior_y;
                        if (mymodel.data_dim == 3 || mydata.is_tomo)
                            mypriors_len2 += rot_myprior_z * rot_myprior_z;
                        if ( (do_helical_refine) && (!ignore_helical_symmetry) && (mypriors_len2 > 0.00001) )
                        {
                            RFLOAT rot_deg = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_ROT);
                            RFLOAT tilt_deg = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_TILT);
                            RFLOAT psi_deg = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_PSI);
                            transformCartesianAndHelicalCoords(rot_myprior_x, rot_myprior_y, rot_myprior_z, rot_myprior_x, rot_myprior_y, rot_myprior_z, rot_deg, tilt_deg, psi_deg, mymodel.data_dim, CART_TO_HELICAL_COORDS);
                        }
                    }

                    // Loop over all translations
                    long int ihidden = iorientclass * exp_nr_trans;
                    for (long int itrans = exp_itrans_min; itrans <= exp_itrans_max; itrans++, ihidden++)
                    {
                        // (For helical refinement) Now offset, old_offset, sampling.translations and rot_myprior are all in helical coordinates

                        // To speed things up, only calculate pdf_offset at the coarse sampling.
                        // That should not matter much, and that way one does not need to calculate all the OversampledTranslations
                        RFLOAT offset_x = old_offset_x + sampling.translations_x[itrans];
                        RFLOAT offset_y = old_offset_y + sampling.translations_y[itrans];
                        RFLOAT tdiff2 = 0.;
                        if ( (!do_helical_refine) || (ignore_helical_symmetry) )
                            tdiff2 += (offset_x - rot_myprior_x) * (offset_x - rot_myprior_x) / (-2. * my_sigma2_offset_x);
                        tdiff2 += (offset_y - rot_myprior_y) * (offset_y - rot_myprior_y) / (-2. * my_sigma2_offset_y);
                        if (mymodel.data_dim == 3 || mydata.is_tomo)
                        {
                            RFLOAT offset_z = old_offset_z + sampling.translations_z[itrans];
                            if ( (!do_helical_refine) || (ignore_helical_symmetry) )
                                tdiff2 += (offset_z - rot_myprior_z) * (offset_z - rot_myprior_z) / (-2. * my_sigma2_offset_z);
                        }

                        // As of version 3.1, sigma_offsets are in Angstroms!
                        tdiff2 *= my_pixel_size * my_pixel_size;

                        // P(offset|sigma2_offset)
                        // This is the probability of the offset, given the model offset and variance.
                        RFLOAT pdf_offset;
                        if (my_sigma2_offset_x < 0.0001)
                            pdf_offset = ( tdiff2 > 0.) ? 0. : 1.;
                        else
                        {
                            pdf_offset = exp ( tdiff2 ) / my_offset_norm;
                        }

                        if (pdf_offset_mean > 0.)
                            pdf_offset /= pdf_offset_mean;

#ifdef TIMING
                        // Only time one thread, as I also only time one MPI process
                        if (part_id == mydata.sorted_idx[exp_my_first_part_id])
                            timer.tic(TIMING_WEIGHT_EXP);
#endif
                        // Now first loop over iover_rot, because that is the order in exp_Mweight as well
                        long int ihidden_over = ihidden * exp_nr_oversampled_rot * exp_nr_oversampled_trans;
                        for (long int iover_rot = 0; iover_rot < exp_nr_oversampled_rot; iover_rot++)
                        {
                            // Then loop over iover_trans
                            for (long int iover_trans = 0; iover_trans < exp_nr_oversampled_trans; iover_trans++, ihidden_over++)
                            {
                                // Only exponentiate for determined values of exp_Mweight
                                // (this is always true in the first pass, but not so in the second pass)
                                // Only deal with this sampling point if its weight was significant
                                if (DIRECT_A1D_ELEM(exp_Mweight, ihidden_over) < 0.)
                                {
                                    DIRECT_A1D_ELEM(exp_Mweight, ihidden_over) = 0.;
                                }
                                else
                                {
                                    // Set the weight base to the probability of the parameters given the prior
                                    RFLOAT weight = pdf_orientation * pdf_offset;
                                    RFLOAT diff2 = DIRECT_A1D_ELEM(exp_Mweight, ihidden_over) - exp_min_diff2;
                                    // next line because of numerical precision of exp-function
#ifdef RELION_SINGLE_PRECISION
                                    if (diff2 > 88.)
                                        weight = 0.;
#else
                                    if (diff2 > 700.)
                                        weight = 0.;
#endif
                                    // TODO: use tabulated exp function?
                                    else weight *= exp(-diff2);


                                    //std::cerr << "ihidden_over= "<<ihidden_over << " weight= " << weight << " diff2= " << diff2
                                    //		<< " pdf_orientation= " << pdf_orientation << " pdf_offset= " << pdf_offset<< std::endl;
//#define DEBUG_PSIANGLE_PDISTRIBUTION
#ifdef DEBUG_PSIANGLE_PDISTRIBUTION
                                    std::cout << ipsi*360./sampling.NrPsiSamplings() << " "<< weight << std::endl;
#endif
                                    // Store the weight
                                    DIRECT_A1D_ELEM(exp_Mweight, ihidden_over) = weight;
#ifdef DEBUG_CHECKSIZES
                                    if (std::isnan(weight))
                                    {
                                        omp_set_lock(&global_mutex);
                                        std::cerr<< "weight= "<<weight<<" is not a number! " <<std::endl;
                                        std::cerr << " exp_min_diff2= " << exp_min_diff2 << std::endl;
                                        std::cerr << " part_id= " << part_id << " img_id= "<< img_id << std::endl;
                                        std::cerr << " DIRECT_A2D_ELEM(exp_Mweight, img_id, ihidden_over)= " << DIRECT_A2D_ELEM(exp_Mweight, img_id, ihidden_over) << std::endl;
                                        REPORT_ERROR("weight is not a number");
                                        omp_unset_lock(&global_mutex);
                                    }
#endif
                                    // Keep track of sum and maximum of all weights for this particle
                                    // Later add all to exp_thisimage_sumweight, but inside this loop sum to local thisthread_sumweight first
                                    exp_thisimage_sumweight += weight;
                                    if (do_polarity_evidence)
                                    {
                                        RFLOAT w_pol = (!helical_context.pol_class_weight.empty() &&
                                                        exp_iclass < (int)helical_context.pol_class_weight.size())
                                                       ? (RFLOAT)helical_context.pol_class_weight[exp_iclass] : (RFLOAT)1.;
                                        polarity_wsum[polarity_mode] += weight * w_pol;
                                    }
                                } // end if/else exp_Mweight < 0.
                            } // end loop iover_trans
                        }// end loop iover_rot
#ifdef TIMING
                        // Only time one thread, as I also only time one MPI process
                        if (part_id == mydata.sorted_idx[exp_my_first_part_id])
                            timer.toc(TIMING_WEIGHT_EXP);
#endif
                    } // end loop itrans
                } // end loop ipsi
            } // end loop idir
        } // end loop exp_iclass
    } // end if iter==1

    //Store parameters for this image
    exp_sum_weight = exp_thisimage_sumweight;
    if (do_polarity_evidence)
        helicalPolarityStore(part_id, polarity_wsum[0], polarity_wsum[1]);

    // Check the sum of weights is not zero
// On a Mac, the isnan function does not compile. Just uncomment the define statement, as this is merely a debugging statement
//#define MAC_OSX
#ifndef MAC_OSX
    if (exp_thisimage_sumweight == 0. || std::isnan(exp_thisimage_sumweight))
    {
        std::cerr << " exp_thisimage_sumweight= " << exp_thisimage_sumweight << std::endl;
        Image<RFLOAT> It;
        It() = exp_Mweight;
        It.write("Mweight.spi");
        //It() = DEBUGGING_COPY_exp_Mweight;
        //It.write("Mweight_copy.spi");
        It().resize(exp_Mcoarse_significant);
        if (MULTIDIM_SIZE(It()) > 0)
        {
            FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(It())
            {
                if (DIRECT_MULTIDIM_ELEM(exp_Mcoarse_significant, n))
                    DIRECT_MULTIDIM_ELEM(It(), n) = 1.;
                else
                    DIRECT_MULTIDIM_ELEM(It(), n) = 0.;
            }
            It.write("Mcoarse_significant.spi");
        }
        std::cerr << " part_id= " << part_id << std::endl;
        /*
        MultidimArray<Complex> Faux;
        FourierTransformer transformer;
        windowFT(exp_Fimg, Faux, mymodel.ori_size);
        It().resize(mymodel.ori_size, mymodel.ori_size);
        transformer.inverseFourierTransform(Faux, It());
        CenterFFT(It(), false);
        It.write("exp_Fimg.spi");
        std::cerr << "written exp_Fimgs.spi " << std::endl;
        */
        int group_id = mydata.getGroupId(part_id);
        int optics_group = mydata.getOpticsGroup(part_id);
        std::cerr << " group_id= " << group_id << " mymodel.scale_correction[group_id]= " << mymodel.scale_correction[group_id] << std::endl;
        std::cerr << " exp_ipass= " << exp_ipass << std::endl;
        std::cerr << " sampling.NrDirections(0, true)= " << sampling.NrDirections()
                << " sampling.NrDirections(0, false)= " << sampling.NrDirections(0, &exp_pointer_dir_nonzeroprior) << std::endl;
        std::cerr << " sampling.NrPsiSamplings(0, true)= " << sampling.NrPsiSamplings()
                << " sampling.NrPsiSamplings(0, false)= " << sampling.NrPsiSamplings(0, &exp_pointer_psi_nonzeroprior) << std::endl;
        std::cerr << " mymodel.sigma2_noise[optics_group]= " << mymodel.sigma2_noise[optics_group] << std::endl;
        if (do_norm_correction)
        {
            std::cerr << " mymodel.avg_norm_correction= " << mymodel.avg_norm_correction << std::endl;
            std::cerr << " wsum_model.avg_norm_correction= " << wsum_model.avg_norm_correction << std::endl;
        }

        std::cerr << "written out Mweight.spi" << std::endl;
        std::cerr << " exp_thisimage_sumweight= " << exp_thisimage_sumweight << std::endl;
        std::cerr << " exp_min_diff2= " << exp_min_diff2 << std::endl;
        REPORT_ERROR("ERROR!!! zero sum of weights....");
    }
#endif

    // Initialise exp_Mcoarse_significant
    if (exp_ipass==0)
        exp_Mcoarse_significant.resize(XSIZE(exp_Mweight));

    // Now, for each image,  find the exp_significant_weight that encompasses adaptive_fraction of exp_sum_weight
    exp_significant_weight = 0.;

#ifdef TIMING
        if (part_id == mydata.sorted_idx[exp_my_first_part_id])
            timer.tic(TIMING_WEIGHT_SORT);
#endif
    MultidimArray<RFLOAT> sorted_weight = exp_Mweight;

    // Only select non-zero probabilities to speed up sorting
    long int np = 0;
    FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(sorted_weight)
    {
        if (DIRECT_MULTIDIM_ELEM(sorted_weight, n) > 0.)
        {
            DIRECT_MULTIDIM_ELEM(sorted_weight, np) = DIRECT_MULTIDIM_ELEM(sorted_weight, n);
            np++;
        }
    }

    if (np == 0)
    {
        std::cerr << " part_id= " << part_id << std::endl;
        REPORT_ERROR("ERROR: zero non-zero weights were encountered...");
    }
    sorted_weight.resize(np);

    // Sort from low to high values
    sorted_weight.sort();

#ifdef TIMING
    if (part_id == mydata.sorted_idx[exp_my_first_part_id])
        timer.toc(TIMING_WEIGHT_SORT);
#endif
    RFLOAT frac_weight = 0.;
    RFLOAT my_significant_weight;
    long int my_nr_significant_coarse_samples = 0;
    for (long int i = XSIZE(sorted_weight) - 1; i >= 0; i--)
    {
        if (maximum_significants > 0 )
        {
            if(my_nr_significant_coarse_samples < maximum_significants)
            {
                if (exp_ipass==0)
                    my_nr_significant_coarse_samples++;
                my_significant_weight = DIRECT_A1D_ELEM(sorted_weight, i);
            }
        }
        else
        {
            if (exp_ipass==0)
                my_nr_significant_coarse_samples++;
            my_significant_weight = DIRECT_A1D_ELEM(sorted_weight, i);
        }
        frac_weight += DIRECT_A1D_ELEM(sorted_weight, i);
        if (frac_weight > adaptive_fraction * exp_sum_weight)
            break;
    }

#ifdef DEBUG_SORT
    // Check sorted array is really sorted
    RFLOAT prev = 0.;
    FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(sorted_weight)
    {
        if (DIRECT_MULTIDIM_ELEM(sorted_weight, n) < prev)
        {
            Image<RFLOAT> It;
            It()=sorted_weight;
            It() *= 10000;
            It.write("sorted_weight.spi");
            std::cerr << "written sorted_weight.spi" << std::endl;
            REPORT_ERROR("Error in sorting!");
        }
        prev=DIRECT_MULTIDIM_ELEM(sorted_weight, n);
    }
#endif

    if (exp_ipass==0 && my_nr_significant_coarse_samples == 0)
    {
        std::cerr << " part_id= " << part_id << " adaptive_fraction= " << adaptive_fraction << std::endl;
        std::cerr << " frac-weight= " << frac_weight << std::endl;
        std::cerr << " exp_sum_weight= " << exp_sum_weight << std::endl;
        Image<RFLOAT> It;
        std::cerr << " XSIZE(exp_Mweight)= " << XSIZE(exp_Mweight) << std::endl;
        It()=exp_Mweight;
        It() *= 10000;
        It.write("Mweight2.spi");
        std::cerr << "written Mweight2.spi" << std::endl;
        std::cerr << " np= " << np << std::endl;
        It()=sorted_weight;
        It() *= 10000;
        std::cerr << " XSIZE(sorted_weight)= " << XSIZE(sorted_weight) << std::endl;
        if (XSIZE(sorted_weight) > 0)
        {
            It.write("sorted_weight.spi");
            std::cerr << "written sorted_weight.spi" << std::endl;
        }
        REPORT_ERROR("my_nr_significant_coarse_samples == 0");
    }

    if (exp_ipass==0)
    {
        // Store nr_significant_coarse_samples for this particle
        // Don't do this for multibody, as it would be overwritten for each body,
        // and we also use METADATA_NR_SIGN in the new safeguard for the gold-standard separation
        if (mymodel.nr_bodies == 1)
            DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_NR_SIGN) = (RFLOAT)my_nr_significant_coarse_samples;

        // Keep track of which coarse samplings were significant were significant for this particle
        for (int ihidden = 0; ihidden < XSIZE(exp_Mcoarse_significant); ihidden++)
        {
            if (DIRECT_A1D_ELEM(exp_Mweight, ihidden) >= my_significant_weight)
                DIRECT_A1D_ELEM(exp_Mcoarse_significant, ihidden) = true;
            else
                DIRECT_A1D_ELEM(exp_Mcoarse_significant, ihidden) = false;
        }

    }
    exp_significant_weight = my_significant_weight;

#ifdef TIMING
    if (part_id == mydata.sorted_idx[exp_my_first_part_id])
    {
        if (exp_ipass == 0) timer.toc(TIMING_ESP_WEIGHT1);
        else timer.toc(TIMING_ESP_WEIGHT2);
    }
#endif

}

void MlOptimiser::storeWeightedSums(long int part_id, int ibody,
        int exp_current_oversampling, int metadata_offset,
        int exp_idir_min, int exp_idir_max, int exp_ipsi_min, int exp_ipsi_max,
        int exp_itrans_min, int exp_itrans_max, int exp_iclass_min, int exp_iclass_max,
        RFLOAT &exp_min_diff2,
        std::vector<RFLOAT> &exp_highres_Xi2_img,
        std::vector<MultidimArray<Complex > > &exp_Fimg,
        std::vector<MultidimArray<Complex > > &exp_Fimg_nomask,
        std::vector<MultidimArray<RFLOAT> > &exp_Fctf,
        std::vector<MultidimArray<RFLOAT> > &exp_power_img,
        Matrix1D<RFLOAT> &exp_old_offset,
        Matrix1D<RFLOAT> &exp_prior,
        MultidimArray<RFLOAT> &exp_Mweight,
        MultidimArray<bool> &exp_Mcoarse_significant,
        RFLOAT &exp_significant_weight,
        RFLOAT &exp_sum_weight,
        RFLOAT &exp_max_weight,
        std::vector<int> &exp_pointer_dir_nonzeroprior, std::vector<int> &exp_pointer_psi_nonzeroprior,
        std::vector<RFLOAT> &exp_directions_prior, std::vector<RFLOAT> &exp_psi_prior,
        std::vector<std::vector<MultidimArray<Complex > > > &exp_local_Fimgs_shifted,
        std::vector<std::vector<MultidimArray<Complex > > > &exp_local_Fimgs_shifted_nomask,
        MultidimArray<RFLOAT> &exp_local_Minvsigma2,
        std::vector<MultidimArray<RFLOAT> > &exp_local_Fctf,
        std::vector<RFLOAT> &exp_local_sqrtXi2,
        MultidimArray<RFLOAT> &exp_STMulti)
{
#ifdef TIMING
    if (part_id == mydata.sorted_idx[exp_my_first_part_id])
        timer.tic(TIMING_ESP_WSUM);
#endif

    int exp_nr_images = mydata.numberOfImagesInParticle(part_id);
    long int exp_nr_dir = (do_skip_align || do_skip_rotate) ? 1 : sampling.NrDirections(0, &exp_pointer_dir_nonzeroprior);
    long int exp_nr_psi = (do_skip_align || do_skip_rotate || do_only_sample_tilt) ? 1 : sampling.NrPsiSamplings(0, &exp_pointer_psi_nonzeroprior);
    long int exp_nr_trans = (do_skip_align) ? 1 : sampling.NrTranslationalSamplings();
    long int exp_nr_oversampled_rot = sampling.oversamplingFactorOrientations(exp_current_oversampling);
    long int exp_nr_oversampled_trans = sampling.oversamplingFactorTranslations(exp_current_oversampling);

    // Assuming one group_id and optics_group for all images in this particle....
    int group_id = mydata.getGroupId(part_id);
    const int optics_group = mydata.getOpticsGroup(part_id);
    RFLOAT my_pixel_size = mydata.getImagePixelSize(part_id);
    int my_image_size = mydata.getOpticsNominalImageSize(optics_group);
    bool ctf_premultiplied = mydata.obsModel.getCtfPremultiplied(optics_group);

    MultidimArray<RFLOAT> exp_local_STMulti;
    bool do_subtomo_correction = YSIZE(exp_STMulti) > 1;

    // Re-do below because now also want unmasked images AND if (stricht_highres_exp >0.) then may need to resize
    precalculateShiftedImagesCtfsAndInvSigma2s(true, true, part_id, exp_current_oversampling, metadata_offset,
            exp_itrans_min, exp_itrans_max, exp_Fimg, exp_Fimg_nomask, exp_Fctf, exp_old_offset, exp_local_Fimgs_shifted, exp_local_Fimgs_shifted_nomask,
            exp_local_Fctf, exp_local_sqrtXi2, exp_local_Minvsigma2, exp_STMulti, exp_local_STMulti);

    // In doThreadPrecalculateShiftedImagesCtfsAndInvSigma2s() the origin of the exp_local_Minvsigma2s was omitted.
    // Set those back here
    DIRECT_MULTIDIM_ELEM(exp_local_Minvsigma2, 0) = 1. / (sigma2_fudge * DIRECT_A1D_ELEM(mymodel.sigma2_noise[optics_group], 0));

    // Initialise the maximum of all weights to a negative value
    exp_max_weight = -1.;

    // For norm_correction and scale_correction of this particle
    RFLOAT exp_wsum_norm_correction = 0.;
    RFLOAT exp_wsum_scale_correction_XA = 0., exp_wsum_scale_correction_AA = 0.;
    RFLOAT thr_wsum_signal_product_spectra = 0., thr_wsum_reference_power_spectra = 0.;

    //Sigma2_noise estimation
    MultidimArray<RFLOAT> thr_wsum_sigma2_noise, thr_wsum_ctf2, thr_wsum_stMulti;
    thr_wsum_sigma2_noise.initZeros(image_full_size[optics_group]/2 + 1);
    thr_wsum_ctf2.initZeros(image_full_size[optics_group]/2 + 1);
    if (do_subtomo_correction)
        thr_wsum_stMulti.initZeros(image_full_size[optics_group]/2 + 1);

    std::vector< RFLOAT> oversampled_rot, oversampled_tilt, oversampled_psi;
    std::vector<RFLOAT> oversampled_translations_x, oversampled_translations_y, oversampled_translations_z;
    Matrix2D<RFLOAT> A, Abody, Aori;
    MultidimArray<Complex > Fimg, Fref, Frefctf, Fimg_otfshift, Fimg_otfshift_nomask, Fimg_store_grad;
    MultidimArray<RFLOAT> Minvsigma2, Mctf, Fweight;
    RFLOAT rot, tilt, psi;
    bool have_warned_small_scale = false;
    // Initialising... exp_Fimgs[0] has image_current_size[optics_group] (not coarse_size!)
    Fref.resize(exp_Fimg[0]);
    Frefctf.resize(exp_Fimg[0]);
    Fweight.resize(exp_Fimg[0]);
    Fimg.resize(exp_Fimg[0]);
    // Initialise Mctf to all-1 for if !do_ctf_corection
    Mctf.resize(exp_Fimg[0]);
    Mctf.initConstant(1.);
    // Initialise Minvsigma2 to all-1 for if !do_map
    Minvsigma2.resize(exp_Fimg[0]);
    Minvsigma2.initConstant(1.);
    if (do_shifts_onthefly)
    {
        Fimg_otfshift.resize(Frefctf);
        Fimg_otfshift_nomask.resize(Frefctf);
    }
    if (do_grad)
    {
        Fimg_store_grad.resize(Frefctf);
    }


    if (mymodel.nr_bodies > 1)
    {
        RFLOAT rot_ori = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_ROT);
        RFLOAT tilt_ori = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_TILT);
        RFLOAT psi_ori = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_PSI);
        Euler_angles2matrix(rot_ori, tilt_ori, psi_ori, Aori, false);
    }

    // Make local copies of weighted sums (except BPrefs, which are too big)
    // so that there are not too many mutex locks below
    std::vector<MultidimArray<RFLOAT> > thr_wsum_pdf_direction;
    RFLOAT thr_sumw_group =0.;
    std::vector<RFLOAT> thr_wsum_pdf_class, thr_wsum_prior_offsetx_class, thr_wsum_prior_offsety_class;
    RFLOAT thr_wsum_sigma2_offset;
    MultidimArray<RFLOAT> thr_metadata, zeroArray;
    // wsum_pdf_direction is a 1D-array (of length sampling.NrDirections()) for each class
    zeroArray.initZeros(sampling.NrDirections());
    thr_wsum_pdf_direction.resize(mymodel.nr_classes * mymodel.nr_bodies, zeroArray);
    // wsum_pdf_class is a RFLOAT for each class
    thr_wsum_pdf_class.resize(mymodel.nr_classes, 0.);
    if (mymodel.ref_dim == 2)
    {
        thr_wsum_prior_offsetx_class.resize(mymodel.nr_classes, 0.);
        thr_wsum_prior_offsety_class.resize(mymodel.nr_classes, 0.);
    }
    // wsum_sigma2_offset is just a RFLOAT
    thr_wsum_sigma2_offset = 0.;

    const long int nr_ipsi_cache = exp_ipsi_max - exp_ipsi_min + 1;

    // Loop from iclass_min to iclass_max to deal with seed generation in first iteration
    for (int exp_iclass = exp_iclass_min; exp_iclass <= exp_iclass_max; exp_iclass++)
    {
        // The same shared, once-per-iteration projections that
        // getAllSquaredDifferences() built for the fine pass serve this loop too:
        // it visits a subset of the same orientations at the same oversampling.
        // NULL (including whenever the slice shape does not match, e.g. under
        // --strict_highres_exp) simply means projecting per particle as before.
        const std::vector<MultidimArray<Complex > > *shared_refproj =
                (do_skip_maximization) ? NULL :
                getCachedReferenceProjections(exp_iclass, optics_group, 1,
                        exp_idir_min, exp_idir_max, exp_ipsi_min, exp_ipsi_max,
                        exp_nr_oversampled_rot, adaptive_oversampling,
                        XSIZE(Fref), YSIZE(Fref), ZSIZE(Fref));

        for (long int idir = exp_idir_min, iorient = 0; idir <= exp_idir_max; idir++)
        {
            for (long int ipsi = exp_ipsi_min; ipsi <= exp_ipsi_max; ipsi++, iorient++)
            {
                long int iorientclass = exp_iclass * exp_nr_dir * exp_nr_psi + iorient;

                // Only proceed if there was a significant coarsely sampled translation
                if (isSignificantAnyImageAnyTranslation(iorientclass, exp_itrans_min, exp_itrans_max, exp_Mcoarse_significant))
                {

                    // Now get the oversampled (rot, tilt, psi) triplets
                    // This will be only the original (rot,tilt,psi) triplet if (adaptive_oversampling==0)
                    sampling.getOrientations(idir, ipsi, adaptive_oversampling, oversampled_rot, oversampled_tilt, oversampled_psi,
                            exp_pointer_dir_nonzeroprior, exp_directions_prior, exp_pointer_psi_nonzeroprior, exp_psi_prior);

                    // The order of the looping here has changed for 3.1: different img_id have different optics_group and therefore different applyAnisoMag....
                    for (int img_id = 0; img_id < exp_nr_images; img_id++)
                    {

                        // Loop over all oversampled orientations (only a single one in the first pass)
                        for (long int iover_rot = 0; iover_rot < exp_nr_oversampled_rot; iover_rot++)
                        {
                            rot = oversampled_rot[iover_rot];
                            tilt = oversampled_tilt[iover_rot];
                            psi = oversampled_psi[iover_rot];
                            // Get the Euler matrix
                            Euler_angles2matrix(rot, tilt, psi, A, false);


                            // For multi-body refinements, A are only 'residual' orientations, Abody is the complete Euler matrix
                            if (mymodel.nr_bodies > 1)
                            {
                                Abody = Aori * (mymodel.orient_bodies[ibody]).transpose() * A_rot90 * A * mymodel.orient_bodies[ibody];
                                if (mydata.is_tomo) Abody = mydata.getRotationMatrix(part_id, img_id) * Abody;
                                Abody = mydata.obsModel.applyAnisoMag(Abody, optics_group);
                                Abody = mydata.obsModel.applyScaleDifference(Abody, optics_group, mymodel.ori_size, mymodel.pixel_size);
                            }
                            else
                            {
                                if (mydata.is_tomo) A = mydata.getRotationMatrix(part_id, img_id) * A;
                                A = mydata.obsModel.applyAnisoMag(A, optics_group);
                                A = mydata.obsModel.applyScaleDifference(A, optics_group, mymodel.ori_size, mymodel.pixel_size);
                            }

#ifdef TIMING
                            // Only time one thread, as I also only time one MPI process
                            if (part_id == mydata.sorted_idx[exp_my_first_part_id])
                                timer.tic(TIMING_WSUM_PROJ);
#endif
                            // Project the reference map (into Fref)
                            if (!do_skip_maximization)
                            {
                                const long int shared_key = (((idir - exp_idir_min) * nr_ipsi_cache
                                        + (ipsi - exp_ipsi_min)) * exp_nr_oversampled_rot) + iover_rot;

                                if (shared_refproj != NULL && shared_key >= 0
                                    && shared_key < (long int)shared_refproj->size())
                                {
                                    Fref = (*shared_refproj)[shared_key];
                                }
                                else if (mymodel.nr_bodies > 1)
                                {
                                    mymodel.PPref[ibody].get2DFourierTransform(Fref, Abody);
                                }
                                else
                                {
                                    mymodel.PPref[exp_iclass].get2DFourierTransform(Fref, A);
                                }
                            }
#ifdef TIMING
                            // Only time one thread, as I also only time one MPI process
                            if (part_id == mydata.sorted_idx[exp_my_first_part_id])
                                timer.toc(TIMING_WSUM_PROJ);
#endif
                            // Inside the loop over all translations and all part_id sum all shift Fimg's and their weights
                            // Then outside this loop do the actual backprojection
                            Fimg.initZeros();
                            Fweight.initZeros();

                            // This is an attempt to speed up illogically slow updates of wsum_sigma2_offset....
                            // It seems to make a big difference!
                            RFLOAT myprior_x, myprior_y, myprior_z, old_offset_z;
                            RFLOAT old_offset_x = XX(exp_old_offset);
                            RFLOAT old_offset_y = YY(exp_old_offset);
                            if (mymodel.ref_dim == 2 && mymodel.nr_bodies == 1 && !do_helical_refine)
                            {
                                myprior_x = XX(mymodel.prior_offset_class[exp_iclass]);
                                myprior_y = YY(mymodel.prior_offset_class[exp_iclass]);
                            }
                            else
                            {
                                myprior_x = XX(exp_prior);
                                myprior_y = YY(exp_prior);
                                if (mymodel.data_dim == 3 || mydata.is_tomo)
                                {
                                    myprior_z = ZZ(exp_prior);
                                    old_offset_z = ZZ(exp_old_offset);
                                }
                            }

                            if (!do_skip_maximization)
                            {
                                if (do_map) Minvsigma2 = exp_local_Minvsigma2;
                                // else Minvsigma2 was initialised to ones
                                // Apply CTF to reference projection
                                if (do_ctf_correction)
                                {
                                    Mctf = exp_local_Fctf[img_id];
                                    if (refs_are_ctf_corrected)
                                    {
                                        // JO 5Mar2020: For both 2D and 3D data, CTF^2 will be provided if ctf_premultiplied!
                                        FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Fref)
                                        {
                                            DIRECT_MULTIDIM_ELEM(Frefctf, n) = DIRECT_MULTIDIM_ELEM(Fref, n) * DIRECT_MULTIDIM_ELEM(Mctf, n);
                                        }
                                    }
                                    else
                                    {
                                        Frefctf = Fref;
                                    }
                                }
                                else
                                {
                                    // initialise because there are multiple particles and Mctf gets selfMultiplied for scale_correction
                                    Mctf.initConstant(1.);
                                    Frefctf = Fref;
                                }
                                if (do_scale_correction)
                                {
                                    RFLOAT myscale = mymodel.scale_correction[group_id];
                                    if (myscale > 10000.)
                                    {
                                        std::cerr << " rlnMicrographScaleCorrection= " << myscale << " group= " << group_id + 1 << std::endl;
                                        REPORT_ERROR("ERROR: rlnMicrographScaleCorrection is very high. Did you normalize your data?");
                                    }
                                    else if (myscale < 0.001)
                                    {
                                        if (!have_warned_small_scale)
                                        {
                                            std::cout << " WARNING: ignoring group " << group_id + 1 << " with very small or negative scale (" << myscale <<
                                                    "); Use larger groups for more stable scale estimates." << std::endl;
                                            have_warned_small_scale = true;
                                        }
                                        myscale = 0.001;
                                    }
                                    FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Frefctf)
                                    {
                                        DIRECT_MULTIDIM_ELEM(Frefctf, n) *= myscale;
                                    }
                                    // For CTF-terms in BP
                                    Mctf *= myscale;
                                }
                            } // end if !do_skip_maximization

                            long int ihidden = iorientclass * exp_nr_trans;
                            for (long int itrans = exp_itrans_min, iitrans = 0; itrans <= exp_itrans_max; itrans++, ihidden++)
                            {
                                // Jun01,2015 - Shaoda & Sjors, Helical refinement
                                sampling.getTranslationsInPixel(itrans, exp_current_oversampling, my_pixel_size, oversampled_translations_x, oversampled_translations_y, oversampled_translations_z,
                                        (do_helical_refine) && (!ignore_helical_symmetry));

                                for (long int iover_trans = 0; iover_trans < exp_nr_oversampled_trans; iover_trans++, iitrans++)
                                {
                                    // Only deal with this sampling point if its weight was significant
                                    long int ihidden_over = ihidden * exp_nr_oversampled_trans * exp_nr_oversampled_rot +
                                            iover_rot * exp_nr_oversampled_trans + iover_trans;
                                    RFLOAT weight = DIRECT_A1D_ELEM(exp_Mweight, ihidden_over);

                                    // Only sum weights for non-zero weights
                                    if (weight >= exp_significant_weight)
                                    {
                                        // Normalise the weight (do this after the comparison with exp_significant_weight!)
                                        weight /= exp_sum_weight;

                                        if (!do_skip_maximization)
                                        {

#ifdef TIMING
                                            // Only time one thread, as I also only time one MPI process
                                            if (part_id == mydata.sorted_idx[exp_my_first_part_id])
                                                timer.tic(TIMING_WSUM_GETSHIFT);
#endif

                                            /// Now get the shifted image
                                            // Use a pointer to avoid copying the entire array again in this highly expensive loop
                                            Complex *Fimg_shift, *Fimg_shift_nomask;
                                            if (!do_shifts_onthefly)
                                            {
                                                Fimg_shift = exp_local_Fimgs_shifted[img_id][iitrans].data;
                                                Fimg_shift_nomask = exp_local_Fimgs_shifted_nomask[img_id][iitrans].data;
                                            }
                                            else
                                            {

                                                RFLOAT zshift = 0.;
                                                RFLOAT xshift = oversampled_translations_x[iover_trans];
                                                RFLOAT yshift = oversampled_translations_y[iover_trans];
                                                if (mymodel.data_dim == 3 || mydata.is_tomo)
                                                    zshift = oversampled_translations_z[iover_trans];

                                                // For subtomo: convert 3D shifts in the tomogram to 2D shifts in the tilt series images
                                                if (mydata.is_tomo)
                                                {
                                                    // exp_old_offset was not yet applied for subtomos!
                                                    // For helices: op.old_offset is in HELICAL COORDS, not CART_COORDS!
                                                    xshift += XX(exp_old_offset);
                                                    yshift += YY(exp_old_offset);
                                                    zshift += ZZ(exp_old_offset);
                                                }

                                                // Feb01,2017 - Shaoda, on-the-fly shifts in helical reconstuctions (2D and 3D)
                                                if ( (do_helical_refine) && (!ignore_helical_symmetry) )
                                                {

                                                    RFLOAT rot_deg = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_ROT);
                                                    RFLOAT tilt_deg = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_TILT);
                                                    RFLOAT psi_deg = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_PSI);
                                                    transformCartesianAndHelicalCoords(
                                                                xshift, yshift, zshift,
                                                                xshift, yshift, zshift,
                                                                rot_deg, tilt_deg, psi_deg,
                                                                mymodel.data_dim,
                                                                HELICAL_TO_CART_COORDS);
                                                }

                                                // For subtomo: convert 3D shifts in the tomogram to 2D shifts in the tilt series images
                                                if (mydata.is_tomo)
                                                {
                                                    mydata.getTranslationInTiltSeries(part_id, img_id,
                                                                                      xshift, yshift, zshift,
                                                                                      xshift, yshift, zshift);
                                                }

                                                // Fimg_shift
                                                shiftTabFT(
                                                        exp_local_Fimgs_shifted[img_id][0],
                                                        Fimg_otfshift,
                                                        (RFLOAT)image_full_size[optics_group],
                                                        image_current_size[optics_group],
                                                        tab_sin, tab_cos,
                                                        xshift, yshift, zshift);
                                                // Fimg_shift_nomask
                                                shiftTabFT(
                                                        exp_local_Fimgs_shifted_nomask[img_id][0],
                                                        Fimg_otfshift_nomask,
                                                        (RFLOAT)image_full_size[optics_group],
                                                        image_current_size[optics_group],
                                                        tab_sin, tab_cos,
                                                        xshift, yshift, zshift);

                                                Fimg_shift = Fimg_otfshift.data;
                                                Fimg_shift_nomask = Fimg_otfshift_nomask.data;
                                            }
#ifdef TIMING
                                            // Only time one thread, as I also only time one MPI process
                                            if (part_id == mydata.sorted_idx[exp_my_first_part_id])
                                            {
                                                timer.toc(TIMING_WSUM_GETSHIFT);
                                                timer.tic(TIMING_WSUM_DIFF2);
                                            }
#endif
                                            // Store weighted sum of squared differences for sigma2_noise estimation
                                            // Suggestion Robert Sinkovitz: merge difference and scale steps to make better use of cache
                                            FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Mresol_fine[optics_group])
                                            {
                                                int ires = DIRECT_MULTIDIM_ELEM(Mresol_fine[optics_group], n);
                                                if (ires > -1)
                                                {
                                                    // Use FT of masked image for noise estimation!
                                                    RFLOAT diff_real = (DIRECT_MULTIDIM_ELEM(Frefctf, n)).real - (*(Fimg_shift + n)).real;
                                                    RFLOAT diff_imag = (DIRECT_MULTIDIM_ELEM(Frefctf, n)).imag - (*(Fimg_shift + n)).imag;
                                                    RFLOAT wdiff2 = weight * (diff_real*diff_real + diff_imag*diff_imag);
                                                    // group-wise sigma2_noise
                                                    DIRECT_MULTIDIM_ELEM(thr_wsum_sigma2_noise, ires) += wdiff2;
                                                    // For norm_correction
                                                    exp_wsum_norm_correction += wdiff2;
                                                    if (do_scale_correction  && DIRECT_A1D_ELEM(mymodel.data_vs_prior_class[exp_iclass], ires) > 3.)
                                                    {
                                                        RFLOAT sumXA, sumA2;
                                                        sumXA = (DIRECT_MULTIDIM_ELEM(Frefctf, n)).real * (*(Fimg_shift + n)).real;
                                                        sumXA += (DIRECT_MULTIDIM_ELEM(Frefctf, n)).imag * (*(Fimg_shift + n)).imag;
                                                        exp_wsum_scale_correction_XA += weight * sumXA;
                                                        sumA2 = (DIRECT_MULTIDIM_ELEM(Frefctf, n)).real * (DIRECT_MULTIDIM_ELEM(Frefctf, n)).real;
                                                        sumA2 += (DIRECT_MULTIDIM_ELEM(Frefctf, n)).imag * (DIRECT_MULTIDIM_ELEM(Frefctf, n)).imag;
                                                        exp_wsum_scale_correction_AA += weight * sumA2;
                                                    }
                                                }
                                            }
#ifdef TIMING
                                            // Only time one thread, as I also only time one MPI process
                                            if (part_id == mydata.sorted_idx[exp_my_first_part_id])
                                            {
                                                timer.toc(TIMING_WSUM_DIFF2);
                                                timer.tic(TIMING_WSUM_LOCALSUMS);
                                            }
#endif

                                            // Store sum of weights for this group
                                            thr_sumw_group += weight;
                                            // Store weights for this class and orientation
                                            thr_wsum_pdf_class[exp_iclass] += weight;

                                            // The following goes MUCH faster than the original lines below....
                                            if (mymodel.ref_dim == 2)
                                            {
                                                thr_wsum_prior_offsetx_class[exp_iclass] += weight * my_pixel_size * (old_offset_x + oversampled_translations_x[iover_trans]);
                                                thr_wsum_prior_offsety_class[exp_iclass] += weight * my_pixel_size * (old_offset_y + oversampled_translations_y[iover_trans]);
                                            }
                                            // May18,2015 - Shaoda & Sjors, Helical refinement (translational searches)
                                            // Transform a local copy of myprior so outer/subsequent iover_trans iterations never re-rotate it
                                            RFLOAT rot_myprior_x = myprior_x;
                                            RFLOAT rot_myprior_y = myprior_y;
                                            RFLOAT rot_myprior_z = myprior_z;
                                            RFLOAT mypriors_len2 = rot_myprior_x * rot_myprior_x + rot_myprior_y * rot_myprior_y;
                                            if (mymodel.data_dim == 3 || mydata.is_tomo)
                                                mypriors_len2 += rot_myprior_z * rot_myprior_z;
                                            // If it is doing helical refinement AND Cartesian vector myprior has a length > 0, transform the vector to its helical coordinates
                                            if ( (do_helical_refine) && (!ignore_helical_symmetry) && (mypriors_len2 > 0.00001) )
                                            {
                                                RFLOAT rot_deg = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_ROT);
                                                RFLOAT tilt_deg = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_TILT);
                                                RFLOAT psi_deg = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_PSI);
                                                transformCartesianAndHelicalCoords(rot_myprior_x, rot_myprior_y, rot_myprior_z, rot_myprior_x, rot_myprior_y, rot_myprior_z, rot_deg, tilt_deg, psi_deg, mymodel.data_dim, CART_TO_HELICAL_COORDS);
                                            }

                                            if ( (!do_helical_refine) || (ignore_helical_symmetry) )
                                            {
                                                RFLOAT diffx = rot_myprior_x - old_offset_x - oversampled_translations_x[iover_trans];
                                                thr_wsum_sigma2_offset += weight * my_pixel_size * my_pixel_size * diffx * diffx;
                                            }
                                            RFLOAT diffy = rot_myprior_y - old_offset_y - oversampled_translations_y[iover_trans];
                                            thr_wsum_sigma2_offset += weight * my_pixel_size * my_pixel_size * diffy * diffy;
                                            if (mymodel.data_dim == 3 || mydata.is_tomo)
                                            {
                                                RFLOAT diffz  = rot_myprior_z - old_offset_z - oversampled_translations_z[iover_trans];
                                                if ( (!do_helical_refine) || (ignore_helical_symmetry) )
                                                    thr_wsum_sigma2_offset += weight * my_pixel_size * my_pixel_size * diffz * diffz;
                                            }

                                            // Store weight for this direction of this class
                                            if (do_skip_align || do_skip_rotate )
                                            {
                                                //ignore pdf_direction
                                            }
                                            else if (mymodel.orientational_prior_mode == NOPRIOR)
                                            {
                                                DIRECT_MULTIDIM_ELEM(thr_wsum_pdf_direction[exp_iclass], idir) += weight;
                                            }
                                            else
                                            {
                                                // In the case of orientational priors, get the original number of the direction back
                                                long int mydir = exp_pointer_dir_nonzeroprior[idir];
                                                if (mymodel.nr_bodies > 1)
                                                    DIRECT_MULTIDIM_ELEM(thr_wsum_pdf_direction[ibody], mydir) += weight;
                                                else
                                                    DIRECT_MULTIDIM_ELEM(thr_wsum_pdf_direction[exp_iclass], mydir) += weight;
                                            }

#ifdef TIMING
                                            // Only time one thread, as I also only time one MPI process
                                            if (part_id == mydata.sorted_idx[exp_my_first_part_id])
                                            {
                                                timer.toc(TIMING_WSUM_LOCALSUMS);
                                                timer.tic(TIMING_WSUM_SUMSHIFT);
                                            }
#endif

                                            Complex *Fimg_store;
                                            if (do_grad)
                                            {
                                                FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Frefctf)
                                                {
                                                    (DIRECT_MULTIDIM_ELEM(Fimg_store_grad, n)).real = (*(Fimg_shift_nomask + n)).real - (DIRECT_MULTIDIM_ELEM(Frefctf, n)).real;
                                                    (DIRECT_MULTIDIM_ELEM(Fimg_store_grad, n)).imag = (*(Fimg_shift_nomask + n)).imag - (DIRECT_MULTIDIM_ELEM(Frefctf, n)).imag;
                                                }
                                                Fimg_store = Fimg_store_grad.data;
                                            }
                                            else
                                            {
                                                Fimg_store = Fimg_shift_nomask;
                                            }

//#define DEBUG_BODIES2
#ifdef DEBUG_BODIES2
                                            FourierTransformer transformer;
                                            MultidimArray<Complex> Ftt(Frefctf);
                                            FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Ftt)
                                                DIRECT_MULTIDIM_ELEM(Ftt, n) = *(Fimg_store + n);

                                            Image<RFLOAT> tt;
                                            tt().resize(exp_current_image_size, exp_current_image_size);
                                            transformer.inverseFourierTransform(Ftt, tt());
                                            CenterFFT(tt(),false);
                                            FileName fnt;
                                            fnt= "BPimg_body"+integerToString(ibody+1,1)+"_ihidden"+integerToString(ihidden_over)+".spi";
                                            tt.write(fnt);
                                            Ftt = Frefctf;
                                            tt().resize(exp_current_image_size, exp_current_image_size);
                                            transformer.inverseFourierTransform(Ftt, tt());
                                            CenterFFT(tt(),false);
                                            fnt= "Fref_body"+integerToString(ibody+1,1)+"_ihidden"+integerToString(ihidden_over)+".spi";
                                            tt.write(fnt);


                                            std::cerr << " rot= " << rot << " tilt= " << tilt << " psi= " << psi << std::endl;
                                            std::cerr << " itrans= " << itrans << " iover_trans= " << iover_trans << std::endl;
                                            std::cerr << " ihidden_over= " << ihidden_over << " weight= " << weight << std::endl;
                                            std::cerr << "written " << fnt <<std::endl;
#endif

                                            // Store sum of weight*SSNR*Fimg in data and sum of weight*SSNR in weight
                                            // Use the FT of the unmasked image to back-project in order to prevent reconstruction artefacts! SS 25oct11
                                            if (ctf_premultiplied)
                                            {
                                                // JO 5Mar2020: For both 2D and 3D data, CTF^2 will be provided if ctf_premultiplied!
                                                FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Fimg)
                                                {
                                                    RFLOAT myctf = DIRECT_MULTIDIM_ELEM(Mctf, n);
                                                    RFLOAT weightxinvsigma2 = weight * DIRECT_MULTIDIM_ELEM(Minvsigma2, n);
                                                    // now Fimg stores sum of all shifted w*Fimg
                                                    (DIRECT_MULTIDIM_ELEM(Fimg, n)).real += (*(Fimg_store + n)).real * weightxinvsigma2;
                                                    (DIRECT_MULTIDIM_ELEM(Fimg, n)).imag += (*(Fimg_store + n)).imag * weightxinvsigma2;
                                                    // now Fweight stores sum of all w and multiply by CTF^2
                                                    DIRECT_MULTIDIM_ELEM(Fweight, n) += weightxinvsigma2 * myctf;
                                                }
                                            }
                                            else
                                            {
                                                FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Fimg)
                                                {
                                                    RFLOAT myctf = DIRECT_MULTIDIM_ELEM(Mctf, n);
                                                    RFLOAT weightxinvsigma2 = weight * myctf * DIRECT_MULTIDIM_ELEM(Minvsigma2, n);
                                                    // now Fimg stores sum of all shifted w*Fimg
                                                    (DIRECT_MULTIDIM_ELEM(Fimg, n)).real += (*(Fimg_store + n)).real * weightxinvsigma2;
                                                    (DIRECT_MULTIDIM_ELEM(Fimg, n)).imag += (*(Fimg_store + n)).imag * weightxinvsigma2;
                                                    // now Fweight stores sum of all w
                                                    // Note that CTF needs to be squared in Fweight, weightxinvsigma2 already contained one copy
                                                    DIRECT_MULTIDIM_ELEM(Fweight, n) += weightxinvsigma2 * myctf;
                                                }
                                            }

#ifdef TIMING
                                            // Only time one thread, as I also only time one MPI process
                                            if (part_id == mydata.sorted_idx[exp_my_first_part_id])
                                                timer.toc(TIMING_WSUM_SUMSHIFT);
#endif
                                        } // end if !do_skip_maximization

                                        // Keep track of max_weight per class for filament consistency and 3D phase coherence
                                        if (img_id == 0 && needPerClassMetadata())
                                        {
                                            int class_base = METADATA_LINE_LENGTH_BEFORE_BODIES + (mymodel.nr_bodies) * METADATA_NR_BODY_PARAMS
                                                             + exp_iclass * METADATA_NR_CLASS_PARAMS;
                                            RFLOAT &class_best_weight = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, class_base + 6);
                                            if (weight > class_best_weight)
                                            {
                                                DIRECT_A2D_ELEM(exp_metadata, metadata_offset, class_base + 0) = rot;
                                                DIRECT_A2D_ELEM(exp_metadata, metadata_offset, class_base + 1) = tilt;
                                                DIRECT_A2D_ELEM(exp_metadata, metadata_offset, class_base + 2) = psi;
                                                RFLOAT cx = XX(exp_old_offset) + oversampled_translations_x[iover_trans];
                                                RFLOAT cy = YY(exp_old_offset) + oversampled_translations_y[iover_trans];
                                                RFLOAT cz = 0.;
                                                if (mymodel.data_dim == 3 || mydata.is_tomo)
                                                    cz = ZZ(exp_old_offset) + oversampled_translations_z[iover_trans];
                                                if ( (do_helical_refine) && (!ignore_helical_symmetry) )
                                                {
                                                    RFLOAT orot  = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_ROT);
                                                    RFLOAT otilt = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_TILT);
                                                    RFLOAT opsi  = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_PSI);
                                                    transformCartesianAndHelicalCoords(cx, cy, cz, cx, cy, cz, orot, otilt, opsi, mymodel.data_dim, HELICAL_TO_CART_COORDS);
                                                }
                                                DIRECT_A2D_ELEM(exp_metadata, metadata_offset, class_base + 3) = cx;
                                                DIRECT_A2D_ELEM(exp_metadata, metadata_offset, class_base + 4) = cy;
                                                DIRECT_A2D_ELEM(exp_metadata, metadata_offset, class_base + 5) = cz;
                                                class_best_weight = weight;
                                            }
                                            else if (weight == class_best_weight && class_best_weight == 0.)
                                            {
                                                // First zero-weight hidden variable: still record orientation
                                                // so enforceFilamentConsistency has data even when all weights are 0
                                                DIRECT_A2D_ELEM(exp_metadata, metadata_offset, class_base + 0) = rot;
                                                DIRECT_A2D_ELEM(exp_metadata, metadata_offset, class_base + 1) = tilt;
                                                DIRECT_A2D_ELEM(exp_metadata, metadata_offset, class_base + 2) = psi;
                                                RFLOAT cx = XX(exp_old_offset) + oversampled_translations_x[iover_trans];
                                                RFLOAT cy = YY(exp_old_offset) + oversampled_translations_y[iover_trans];
                                                RFLOAT cz = 0.;
                                                if (mymodel.data_dim == 3 || mydata.is_tomo)
                                                    cz = ZZ(exp_old_offset) + oversampled_translations_z[iover_trans];
                                                if ( (do_helical_refine) && (!ignore_helical_symmetry) )
                                                {
                                                    RFLOAT orot  = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_ROT);
                                                    RFLOAT otilt = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_TILT);
                                                    RFLOAT opsi  = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_PSI);
                                                    transformCartesianAndHelicalCoords(cx, cy, cz, cx, cy, cz, orot, otilt, opsi, mymodel.data_dim, HELICAL_TO_CART_COORDS);
                                                }
                                                DIRECT_A2D_ELEM(exp_metadata, metadata_offset, class_base + 3) = cx;
                                                DIRECT_A2D_ELEM(exp_metadata, metadata_offset, class_base + 4) = cy;
                                                DIRECT_A2D_ELEM(exp_metadata, metadata_offset, class_base + 5) = cz;
                                                class_best_weight = -1.; // sentinel: recorded orientation from zero-weight sample
                                            }
                                        }

                                        // Keep track of max_weight and the corresponding optimal hidden variables
                                        // SHWS7July2022: only do this for the first img_id
                                        if (img_id == 0 && weight > exp_max_weight)
                                        {
                                            // Store optimal image parameters
                                            exp_max_weight = weight;

                                            //This is not necessary as rot, tilt and psi remain unchanged!
                                            //Euler_matrix2angles(A, rot, tilt, psi);

                                            int icol_rot  = (mymodel.nr_bodies == 1) ? METADATA_ROT  : 0 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS;
                                            int icol_tilt = (mymodel.nr_bodies == 1) ? METADATA_TILT : 1 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS;
                                            int icol_psi  = (mymodel.nr_bodies == 1) ? METADATA_PSI  : 2 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS;
                                            int icol_xoff = (mymodel.nr_bodies == 1) ? METADATA_XOFF : 3 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS;
                                            int icol_yoff = (mymodel.nr_bodies == 1) ? METADATA_YOFF : 4 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS;
                                            int icol_zoff = (mymodel.nr_bodies == 1) ? METADATA_ZOFF : 5 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS;

                                            RFLOAT old_rot = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, icol_rot);
                                            DIRECT_A2D_ELEM(exp_metadata, metadata_offset, icol_rot) = rot;
                                            RFLOAT old_tilt = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, icol_tilt);
                                            DIRECT_A2D_ELEM(exp_metadata, metadata_offset, icol_tilt) = tilt;
                                            RFLOAT old_psi = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, icol_psi);
                                            DIRECT_A2D_ELEM(exp_metadata, metadata_offset, icol_psi) = psi;
                                            int shiftdim = (mymodel.data_dim == 3 || mydata.is_tomo) ? 3 : 2 ;
                                            Matrix1D<RFLOAT> shifts(shiftdim);

                                            // include old_offsets for normal refinement (i.e. non multi-body)
                                            XX(shifts) = XX(exp_old_offset) + oversampled_translations_x[iover_trans];
                                            YY(shifts) = YY(exp_old_offset) + oversampled_translations_y[iover_trans];
                                            if (mymodel.data_dim == 3 || mydata.is_tomo)
                                            {
                                                ZZ(shifts) = ZZ(exp_old_offset) + oversampled_translations_z[iover_trans];
                                            }

#ifdef DEBUG_BODIES2
                                            std::cerr << ihidden_over << " weight= " << weight;
                                            std::cerr << " exp_old_offset= " << exp_old_offset[img_id].transpose() << std::endl;
                                            std::cerr << " SET: rot= " << rot << " tilt= " << tilt << " psi= " << psi;
                                            std::cerr << " xx-old= " << XX(exp_old_offset[img_id]);
                                            std::cerr << " yy-old= " << YY(exp_old_offset[img_id]);
                                            std::cerr << " add-xx= " << oversampled_translations_x[iover_trans];
                                            std::cerr << " add-yy= " << oversampled_translations_y[iover_trans];
                                            std::cerr << " xnew= " << XX(shifts);
                                            std::cerr << " ynew= " << YY(shifts) << std::endl;
#endif

#ifdef DEBUG_HELICAL_ORIENTATIONAL_SEARCH
                                            std::cerr << "MlOptimiser::storeWeightedSums()" << std::endl;
                                            if (mymodel.data_dim == 2)
                                            {
                                                std::cerr << " exp_old_offset = (" << XX(exp_old_offset[img_id]) << ", " << YY(exp_old_offset[img_id]) << ")" << std::endl;
                                                std::cerr << " Oversampled trans = (" << oversampled_translations_x[iover_trans] << ", " << oversampled_translations_y[iover_trans] << ")" << std::endl;
                                                std::cerr << " shifts = (" << XX(shifts) << ", " << YY(shifts) << ")" << std::endl;
                                            }
                                            else
                                            {
                                                std::cerr << " exp_old_offset = (" << XX(exp_old_offset[img_id]) << ", " << YY(exp_old_offset[img_id]) << ", " << ZZ(exp_old_offset[img_id]) << ")" << std::endl;
                                                std::cerr << " Oversampled trans = (" << oversampled_translations_x[iover_trans] << ", " << oversampled_translations_y[iover_trans] << ", " << oversampled_translations_z[iover_trans] << ")" << std::endl;
                                                std::cerr << " shifts = (" << XX(shifts) << ", " << YY(shifts) << ", " << ZZ(shifts) << ")" << std::endl;
                                            }
#endif

                                            // Helical reconstruction: use oldpsi-angle to rotate back the XX(exp_old_offset) + oversampled_translations_x[iover_trans] and
                                            if ( (do_helical_refine) && (!ignore_helical_symmetry) )
                                            {
                                                // Bring xshift, yshift and zshift back to cartesian coords for outputting in the STAR file
#ifdef DEBUG_HELICAL_ORIENTATIONAL_SEARCH
                                                std::cerr << "MlOptimiser::storeWeightedSums()" << std::endl;
                                                std::cerr << "Bring xy(z) shifts back to Cartesian coordinates for output in the STAR file" << std::endl;
                                                std::cerr << " itrans = " << itrans << ", iover_trans = " << iover_trans << std::endl;
                                                if(shifts.size() == 2)
                                                {
                                                    std::cerr << "  old_psi = " << old_psi << " degrees" << std::endl;
                                                    std::cerr << "  Helical offsets (r, p) = (" << XX(shifts) << ", " << YY(shifts) << ")" << std::endl;
                                                }
                                                else
                                                {
                                                    std::cerr << "  old_psi = " << old_psi << " degrees, old_tilt = " << old_tilt << " degrees" << std::endl;
                                                    std::cerr << "  Helical offsets (p1, p2, r) = (" << XX(shifts) << ", " << YY(shifts) << ", " << ZZ(shifts) << ")" << std::endl;
                                                }
#endif
                                                transformCartesianAndHelicalCoords(shifts, shifts, old_rot, old_tilt, old_psi, HELICAL_TO_CART_COORDS);
#ifdef DEBUG_HELICAL_ORIENTATIONAL_SEARCH
                                                if(shifts.size() == 2)
                                                    std::cerr << "  Cartesian offsets (x, y) = (" << XX(shifts) << ", " << YY(shifts) << ")" << std::endl;
                                                else
                                                    std::cerr << "  Cartesian offsets (x, y, z) = (" << XX(shifts) << ", " << YY(shifts) << ", " << ZZ(shifts) << ")" << std::endl;
#endif
                                            }

                                            DIRECT_A2D_ELEM(exp_metadata, metadata_offset, icol_xoff) = XX(shifts);
                                            DIRECT_A2D_ELEM(exp_metadata, metadata_offset, icol_yoff) = YY(shifts);
                                            if (mymodel.data_dim == 3 || mydata.is_tomo)
                                                DIRECT_A2D_ELEM(exp_metadata, metadata_offset, icol_zoff) = ZZ(shifts);

                                            if (ibody == 0)
                                            {
                                                DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_CLASS) = (RFLOAT)exp_iclass + 1;
                                                DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_PMAX) = exp_max_weight;
                                            }
                                        } // end if weight > exp_max_weight[img_id]
                                    } // end if weight >= exp_significant_weight
                                } // end loop iover_trans
                            } // end loop itrans
#ifdef RELION_TESTING
                            std::string fnm = std::string("cpu_out_exp_wsum_norm_correction.txt");
                            char *text = &fnm[0];
                            freopen(text,"w",stdout);
                            printf("%4.8f \n",exp_wsum_norm_correction);
                            fclose(stdout);
                            //----------
                            fnm = std::string("cpu_out_thr_wsum_sigma2_noise.txt");
                            text = &fnm[0];
                            freopen(text,"w",stdout);
                            FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Mresol_fine[optics_group])
                            {
                                printf("%4.8f \n",thr_wsum_sigma2_noise[0].data[n]);
                            }
                            fclose(stdout);
                            //----------
                            fnm = std::string("cpu_out_Fweights.txt");
                            text = &fnm[0];
                            freopen(text,"w",stdout);
                            for(int n = 0; n < 1000; n++)
                            {
                                printf("%4.8f \n",*(Fweight.data + n*60+50));
                            }
                            fclose(stdout);
#endif

                            if (!do_skip_maximization)
                            {
#ifdef TIMING
                                // Only time one thread, as I also only time one MPI process
                                if (part_id == mydata.sorted_idx[exp_my_first_part_id])
                                    timer.tic(TIMING_WSUM_BACKPROJ);
#endif
                                // Perform the actual back-projection.
                                // This is done with the sum of all (in-plane) shifted Fimg's

                                // If doing pseudo gold standard select random half-model
                                int iproj_offset = 0;
                                if (grad_pseudo_halfsets)
                                    // Backproject every other particle into separate volumes
                                    iproj_offset = (part_id % 2) * mymodel.nr_classes;

                                // --helical_tilt_weight_sigma: down-weight this orientation in the reconstruction only
                                // (the sums for sigma2_noise, pdf_direction etc. above keep the full weight)
                                if (doHelicalTiltWeight())
                                {
                                    const RFLOAT tilt_weight = helicalTiltWeight(tilt);
                                    Fimg *= Complex(tilt_weight, 0.);
                                    Fweight *= tilt_weight;
                                }

                                // --helical_end_weight: down-weight segments at the ends of their filaments, also in the reconstruction only
                                const RFLOAT end_weight = helicalEndWeight(part_id);
                                if (end_weight != 1.)
                                {
                                    Fimg *= Complex(end_weight, 0.);
                                    Fweight *= end_weight;
                                }

                                // Perform this inside a mutex
                                if (end_weight > 0.)
                                {
                                    int my_mutex = exp_iclass % NR_CLASS_MUTEXES;
                                    omp_set_lock(&global_mutex2[my_mutex]);
                                    if (mymodel.nr_bodies > 1)
                                        (wsum_model.BPref[ibody + iproj_offset]).set2DFourierTransform(Fimg, Abody, &Fweight, do_ewald ? ewald_r_ewald_sphere : -1., do_ewald ? !is_reverse : true);
                                    else
                                        (wsum_model.BPref[exp_iclass + iproj_offset]).set2DFourierTransform(Fimg, A, &Fweight, do_ewald ? ewald_r_ewald_sphere : -1., do_ewald ? !is_reverse : true);
                                    omp_unset_lock(&global_mutex2[my_mutex]);
                                }
    #ifdef TIMING
                                // Only time one thread, as I also only time one MPI process
                                if (part_id == mydata.sorted_idx[exp_my_first_part_id])
                                    timer.toc(TIMING_WSUM_BACKPROJ);
    #endif
                            } // end if !do_skip_maximization
                        } // end loop iover_rot
                    } // end loop img_id
                }// end loop do_proceed
            } // end loop ipsi
        } // end loop idir
    } // end loop iclass

    // Extend norm_correction and sigma2_noise estimation to higher resolutions for all particles
    // Also calculate dLL for each particle and store in metadata
    RFLOAT thr_avg_norm_correction = 0.;
    RFLOAT thr_sum_dLL = 0., thr_sum_Pmax = 0.;

    // loop over all images inside this particle
    for (int img_id = 0; img_id < exp_nr_images; img_id++)
    {
        // If the current images were smaller than the original size, fill the rest of wsum_model.sigma2_noise with the power_class spectrum of the images
        for (int ires = image_current_size[optics_group]/2 + 1; ires < image_full_size[optics_group]/2 + 1; ires++)
        {
            DIRECT_A1D_ELEM(thr_wsum_sigma2_noise, ires) += DIRECT_A1D_ELEM(exp_power_img[img_id], ires);
            // Also extend the weighted sum of the norm_correction
            exp_wsum_norm_correction += DIRECT_A1D_ELEM(exp_power_img[img_id], ires);
        }
    }

    // Store norm_correction
    // Multiply by old value because the old norm_correction term was already applied to the image
    // Don't do this for multi-body refinement, where one always uses the norm_correction from the consensus refinement
    if (do_norm_correction && mymodel.nr_bodies == 1)
    {
        RFLOAT old_norm_correction = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_NORM);
        old_norm_correction /= mymodel.avg_norm_correction;
        // The factor two below is because exp_wsum_norm_correctiom is similar to sigma2_noise, which is the variance for the real/imag components
        // The variance of the total image (on which one normalizes) is twice this value!
        RFLOAT normcorr = old_norm_correction * sqrt(exp_wsum_norm_correction * 2.);
        thr_avg_norm_correction += normcorr;
        // Now set the new norm_correction in the relevant position of exp_metadata
        DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_NORM) = normcorr;

        // Print warning for strange norm-correction values
        if (!((iter == 1 && do_firstiter_cc) || do_always_cc) && DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_NORM) > 10.)
        {
            std::cout << " WARNING: norm_correction= "<< DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_NORM)
                    << " for particle " << part_id << " in group " << group_id + 1
                    << "; Are your groups large enough?  Or is the reference on the correct greyscale?" << std::endl;
        }

    }

    // Store weighted sums for scale_correction
    if (do_scale_correction)
    {
        // Divide XA by the old scale_correction and AA by the square of that, because was incorporated into Fctf
        exp_wsum_scale_correction_XA /= mymodel.scale_correction[group_id];
        exp_wsum_scale_correction_AA/= mymodel.scale_correction[group_id] * mymodel.scale_correction[group_id];

        thr_wsum_signal_product_spectra += exp_wsum_scale_correction_XA;
        thr_wsum_reference_power_spectra += exp_wsum_scale_correction_AA;
    }

    // Calculate DLL for each particle
    RFLOAT logsigma2 = 0.;
    RFLOAT remap_image_sizes = (mymodel.ori_size * mymodel.pixel_size) / (my_image_size * my_pixel_size);
    FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Mresol_fine[optics_group])
    {
        int ires = DIRECT_MULTIDIM_ELEM(Mresol_fine[optics_group], n);
        int ires_remapped = ROUND(remap_image_sizes * ires);
        // Note there is no sqrt in the normalisation term because of the 2-dimensionality of the complex-plane
        // Also exclude origin from logsigma2, as this will not be considered in the P-calculations
        if (ires > 0 && ires_remapped < XSIZE(mymodel.sigma2_noise[optics_group]))
            logsigma2 += exp_nr_images * log( 2. * PI * DIRECT_A1D_ELEM(mymodel.sigma2_noise[optics_group], ires_remapped));
    }
    if (exp_sum_weight==0)
    {
        std::cerr << " part_id= " << part_id << std::endl;
        std::cerr << " exp_min_diff2= " << exp_min_diff2<< std::endl;
        std::cerr << " logsigma2= " << logsigma2 << std::endl;
        int group_id = mydata.getGroupId(part_id);
        std::cerr << " group_id= " << group_id << std::endl;
        std::cerr << " ml_model.scale_correction[group_id]= " << mymodel.scale_correction[group_id] << std::endl;
        std::cerr << " exp_significant_weight= " << exp_significant_weight << std::endl;
        std::cerr << " exp_max_weight= " << exp_max_weight << std::endl;
        std::cerr << " ml_model.sigma2_noise[optics_group]= " << mymodel.sigma2_noise[optics_group] << std::endl;
        REPORT_ERROR("ERROR: exp_sum_weight==0");
    }
    RFLOAT dLL;
    if ((iter==1 && do_firstiter_cc) || do_always_cc)
        dLL = -exp_min_diff2/exp_nr_images;
    else
        dLL = log(exp_sum_weight) - exp_min_diff2 - logsigma2;

    // Store dLL of each image in the output array, and keep track of total sum
    DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_DLL) = dLL;
    thr_sum_dLL += dLL;

    // Also store sum of Pmax
    thr_sum_Pmax += DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_PMAX);

    // Now, inside a global_mutex, update the other weighted sums among all threads
    if (!do_skip_maximization)
    {
        omp_set_lock(&global_mutex);

        long int igroup = mydata.getGroupId(part_id);
        int optics_group = mydata.getOpticsGroup(part_id);
        if (do_subtomo_correction)
        {
            FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Mresol_fine[optics_group])
            {
                int ires = DIRECT_MULTIDIM_ELEM(Mresol_fine[optics_group], n);
                if (ires > -1)
                    DIRECT_MULTIDIM_ELEM(thr_wsum_stMulti, ires) += DIRECT_MULTIDIM_ELEM(exp_local_STMulti, n);
            }
        }

        if (mydata.obsModel.getCtfPremultiplied(optics_group))
        {
            RFLOAT myscale = XMIPP_MAX(0.001, mymodel.scale_correction[igroup]);
            for (int img_id =0; img_id < exp_nr_images; img_id++)
            {
                FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Mresol_fine[optics_group])
                {
                    int ires = DIRECT_MULTIDIM_ELEM(Mresol_fine[optics_group], n);
                    if (ires > -1)
                        DIRECT_MULTIDIM_ELEM(thr_wsum_ctf2, ires) += myscale * DIRECT_MULTIDIM_ELEM(exp_local_Fctf[img_id], n);
                }
            }
        }

        int my_image_size = mydata.getOpticsNominalImageSize(optics_group);
        RFLOAT my_pixel_size = mydata.getOpticsPixelSize(optics_group);
        RFLOAT remap_image_sizes = (mymodel.ori_size * mymodel.pixel_size) / (my_image_size * my_pixel_size);
        FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY1D(thr_wsum_sigma2_noise)
        {
            int i_resam = ROUND(i * remap_image_sizes);
            if (i_resam < XSIZE(wsum_model.sigma2_noise[optics_group]))
            {
                DIRECT_A1D_ELEM(wsum_model.sigma2_noise[optics_group], i_resam) += DIRECT_A1D_ELEM(thr_wsum_sigma2_noise, i);
                DIRECT_A1D_ELEM(wsum_model.sumw_ctf2[optics_group], i_resam) += DIRECT_A1D_ELEM(thr_wsum_ctf2, i);
                if (do_subtomo_correction)
                    DIRECT_A1D_ELEM(wsum_model.sumw_stMulti[optics_group], i_resam) += DIRECT_A1D_ELEM(thr_wsum_stMulti, i);
            }
        }
        wsum_model.sumw_group[optics_group] += thr_sumw_group;
        if (do_scale_correction)
        {
            wsum_model.wsum_signal_product[igroup] += thr_wsum_signal_product_spectra;
            wsum_model.wsum_reference_power[igroup] += thr_wsum_reference_power_spectra;
        }

        if (do_helical_context)
            helicalContextStore(part_id, thr_wsum_pdf_class);
        if (needFilamentLoglik() && !useCoarseFilamentScores())
            storeFilamentPosterior(part_id, thr_wsum_pdf_class, metadata_offset);

        for (int n = 0; n < mymodel.nr_classes; n++)
        {
            wsum_model.pdf_class[n] += thr_wsum_pdf_class[n];
            if (mymodel.ref_dim == 2)
            {
                XX(wsum_model.prior_offset_class[n]) += thr_wsum_prior_offsetx_class[n];
                YY(wsum_model.prior_offset_class[n]) += thr_wsum_prior_offsety_class[n];
            }
#ifdef CHECKSIZES
            if (XSIZE(wsum_model.pdf_direction[n]) != XSIZE(thr_wsum_pdf_direction[n]))
            {
                std::cerr << " XSIZE(wsum_model.pdf_direction[n])= " << XSIZE(wsum_model.pdf_direction[n]) << " XSIZE(thr_wsum_pdf_direction[n])= " << XSIZE(thr_wsum_pdf_direction[n]) << std::endl;
                REPORT_ERROR("XSIZE(wsum_model.pdf_direction[n]) != XSIZE(thr_wsum_pdf_direction[n])");
            }
#endif
        }
        for (int n = 0; n < mymodel.nr_classes * mymodel.nr_bodies; n++)
        {
            if (!(do_skip_align || do_skip_rotate) )
                wsum_model.pdf_direction[n] += thr_wsum_pdf_direction[n];
        }
        wsum_model.sigma2_offset += thr_wsum_sigma2_offset;
        if (do_norm_correction && mymodel.nr_bodies == 1)
            wsum_model.avg_norm_correction += thr_avg_norm_correction;
        wsum_model.LL += thr_sum_dLL;
        // Multiply by exp_nr_images because sumweight above has been summed over all images,
        // and by this wsum_model.ave_Pmax will be divided in maximizationOtherParameters()...
        wsum_model.ave_Pmax += exp_nr_images * thr_sum_Pmax;
        omp_unset_lock(&global_mutex);
    } // end if !do_skip_maximization

#ifdef TIMING
    if (part_id == mydata.sorted_idx[exp_my_first_part_id])
        timer.toc(TIMING_ESP_WSUM);
#endif
}

/** Monitor the changes in the optimal translations, orientations and class assignments for some particles */
void MlOptimiser::monitorHiddenVariableChanges(long int my_first_part_id, long int my_last_part_id)
{

    for (long int part_id_sorted = my_first_part_id, metadata_offset = 0; part_id_sorted <= my_last_part_id; part_id_sorted++, metadata_offset++)
    {

        long int part_id = mydata.sorted_idx[part_id_sorted];

        RFLOAT my_pixel_size = mydata.getImagePixelSize(part_id);

        for (int ibody = 0; ibody < mymodel.nr_bodies; ibody++)
        {

            if (mymodel.nr_bodies > 1 && mymodel.keep_fixed_bodies[ibody] > 0)
                continue;

            RFLOAT old_rot, old_tilt, old_psi, old_xoff, old_yoff, old_zoff = 0.;
            RFLOAT rot, tilt, psi, xoff, yoff, zoff = 0.;
            int old_iclass, iclass;

            if (mymodel.nr_bodies > 1)
            {

                // Old optimal parameters
                mydata.MDbodies[ibody].getValue(EMDL_ORIENT_ROT,  old_rot, part_id);
                mydata.MDbodies[ibody].getValue(EMDL_ORIENT_TILT, old_tilt, part_id);
                mydata.MDbodies[ibody].getValue(EMDL_ORIENT_PSI,  old_psi, part_id);
                mydata.MDbodies[ibody].getValue(EMDL_ORIENT_ORIGIN_X_ANGSTROM, old_xoff, part_id);
                mydata.MDbodies[ibody].getValue(EMDL_ORIENT_ORIGIN_Y_ANGSTROM, old_yoff, part_id);
                if (mymodel.data_dim == 3 || mydata.is_tomo)
                {
                    mydata.MDbodies[ibody].getValue(EMDL_ORIENT_ORIGIN_Z_ANGSTROM, old_zoff, part_id);
                }
                old_iclass = 0;

                // New optimal parameters
                rot = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, 0 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS);
                tilt = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, 1 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS);
                psi = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, 2 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS);
                xoff = my_pixel_size * DIRECT_A2D_ELEM(exp_metadata, metadata_offset, 3 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS);
                yoff = my_pixel_size * DIRECT_A2D_ELEM(exp_metadata, metadata_offset, 4 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS);
                if (mymodel.data_dim == 3 || mydata.is_tomo)
                    zoff = my_pixel_size * DIRECT_A2D_ELEM(exp_metadata, metadata_offset, 5 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS);
                iclass = 0;

            }
            else
            {

                // Old optimal parameters
                mydata.MDimg.getValue(EMDL_ORIENT_ROT,  old_rot, part_id);
                mydata.MDimg.getValue(EMDL_ORIENT_TILT, old_tilt, part_id);
                mydata.MDimg.getValue(EMDL_ORIENT_PSI,  old_psi, part_id);
                mydata.MDimg.getValue(EMDL_ORIENT_ORIGIN_X_ANGSTROM, old_xoff, part_id);
                mydata.MDimg.getValue(EMDL_ORIENT_ORIGIN_Y_ANGSTROM, old_yoff, part_id);
                if (mymodel.data_dim == 3 || mydata.is_tomo)
                {
                    mydata.MDimg.getValue(EMDL_ORIENT_ORIGIN_Z_ANGSTROM, old_zoff, part_id);
                }
                mydata.MDimg.getValue(EMDL_PARTICLE_CLASS, old_iclass, part_id);

                // New optimal parameters
                rot = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_ROT);
                tilt = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_TILT);
                psi = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_PSI);
                xoff = my_pixel_size * DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_XOFF);
                yoff = my_pixel_size * DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_YOFF);
                if (mymodel.data_dim == 3 || mydata.is_tomo)
                    zoff = my_pixel_size * DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_ZOFF);
                iclass = (int)DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_CLASS);

            }

            // Some orientational distance....
            sum_changes_optimal_orientations += sampling.calculateAngularDistance(rot, tilt, psi, old_rot, old_tilt, old_psi);
            sum_changes_optimal_offsets += (xoff-old_xoff)*(xoff-old_xoff) + (yoff-old_yoff)*(yoff-old_yoff) + (zoff-old_zoff)*(zoff-old_zoff);
            if (iclass != old_iclass)
                sum_changes_optimal_classes += 1.;
            sum_changes_count += 1.;

        } // end loop ibody

    } //end loop part_id


}

void MlOptimiser::updateOverallChangesInHiddenVariables()
{

    // Calculate hidden variable changes
    if (sum_changes_count > 0.)
    {
        current_changes_optimal_classes = sum_changes_optimal_classes / sum_changes_count;
        current_changes_optimal_orientations = sum_changes_optimal_orientations / sum_changes_count;
        current_changes_optimal_offsets = sqrt(sum_changes_optimal_offsets / (2. * sum_changes_count));
    }
    else
    {
        current_changes_optimal_classes = 0.;
        current_changes_optimal_orientations = 0.;
        current_changes_optimal_offsets = 0.;
    }

    // Reset the sums
    sum_changes_optimal_classes = 0.;
    sum_changes_optimal_orientations = 0.;
    sum_changes_optimal_offsets = 0.;
    sum_changes_count = 0.;

    RFLOAT ratio_orient_changes = current_changes_optimal_orientations /  sampling.getAngularSampling(adaptive_oversampling);
    RFLOAT ratio_trans_changes = current_changes_optimal_offsets /  sampling.getTranslationalSampling(adaptive_oversampling);

    // Update nr_iter_wo_large_hidden_variable_changes if all three assignment types are within 3% of the smallest thus far
    // Or if changes in offsets or orientations are smaller than 40% of the current sampling
    if (1.03 * current_changes_optimal_classes >= smallest_changes_optimal_classes &&
        (ratio_trans_changes < 0.40 || 1.03 * current_changes_optimal_offsets >= smallest_changes_optimal_offsets) &&
        (ratio_orient_changes < 0.40 || 1.03 * current_changes_optimal_orientations >= smallest_changes_optimal_orientations) )
        nr_iter_wo_large_hidden_variable_changes++;
    else
        nr_iter_wo_large_hidden_variable_changes = 0;

    // Update smallest changes in hidden variables thus far
    if (current_changes_optimal_classes < smallest_changes_optimal_classes)
        smallest_changes_optimal_classes = ROUND(current_changes_optimal_classes);
    if (current_changes_optimal_offsets < smallest_changes_optimal_offsets)
        smallest_changes_optimal_offsets = current_changes_optimal_offsets;
    if (current_changes_optimal_orientations < smallest_changes_optimal_orientations)
        smallest_changes_optimal_orientations = current_changes_optimal_orientations;


}


// calculateExpectedAngularErrors below tries each (class, particle) independently: the
// random numbers of a trial come from a generator seeded with random_seed + part_id at
// every step, so a trial's result depends only on its own particle. To run the trials in
// threads each thread needs its own generator giving the same numbers as the global
// srand()/rand() behind init_random_generator()/rnd_unif(): glibc's random_r() with a
// 128-byte state is that generator (initstate_r selects the same TYPE_3 scheme as the
// default state of rand()), and rnd_unif()'s float arithmetic is repeated below.
#if defined(__GLIBC__)
#define RELION_ACCERR_THREADS 1
struct ExpAccRng
{
	char state[128];
	struct random_data rd;
	ExpAccRng() { memset(&rd, 0, sizeof(rd)); memset(state, 0, sizeof(state)); initstate_r(1, state, sizeof(state), &rd); }
	void seed(int s) { srandom_r(static_cast<unsigned>(s), &rd); }
	float unif()
	{
		int32_t r;
		random_r(&rd, &r);
		const float a = 0., b = 1.;
		return a + static_cast<float>(r) / static_cast<float>(RAND_MAX / (b - a)); // as rnd_unif(0., 1.)
	}
};
#endif
// The global generator, for the trials run one after the other
struct ExpAccGlobalRng
{
	void seed(int s) { init_random_generator(s); }
	float unif() { return rnd_unif(); }
};
// What one trial (class, particle) leaves for the accumulation, which is then made in
// the original particle order (the sums must not change)
struct ExpAccUnit
{
	bool has_rot = false, has_trans = false;
	RFLOAT ang_error = 0., trans_error = 0.;
	std::vector<std::pair<int, RFLOAT> > contrib; // (resolution shell, increment) in the original order
};

void MlOptimiser::calculateExpectedAngularErrors(long int my_first_part_id, long int my_last_part_id)
{

     // Separate angular error estimate for each of the classes
    acc_rot = acc_trans = 999.; // later XMIPP_MIN will be taken to find the best class...

    // P(X | X_1) / P(X | X_2) = exp ( |F_1 - F_2|^2 / (-2 sigma2) )
    // exp(-4.60517) = 0.01
    RFLOAT pvalue = 4.60517;

    std::cout << " Estimating accuracies in the orientational assignment ... " << std::endl;
    int nr_particles = (my_last_part_id - my_first_part_id + 1);
    init_progress_bar( nr_particles * mymodel.nr_classes * mymodel.nr_bodies);

    // Threads (see ExpAccRng): not with a negative seed (time-based)
    long int acc_last_part_id = -1;
#ifdef RELION_ACCERR_THREADS
    // Only one MPI rank (or the single process) does this and the GPUs wait meanwhile, so it may use all the cores
    // of the node; the results do not depend on the number of threads
    int acc_threads = nr_threads;
    {
        const char *e = getenv("RELION_ACCURACY_THREADS");
        if (e)
            acc_threads = XMIPP_MAX(1, atoi(e));
        else if (nr_threads > 1)
        {
            int cpus = (int)std::thread::hardware_concurrency();
#ifdef __linux__
            cpu_set_t set;
            if (sched_getaffinity(0, sizeof(set), &set) == 0)
                cpus = CPU_COUNT(&set);
#endif
            acc_threads = XMIPP_MAX(nr_threads, cpus);
        }
        acc_threads = XMIPP_MIN(acc_threads, XMIPP_MAX(1, nr_particles));
        static bool reported = false;
        if (!reported && verb > 0 && acc_threads != nr_threads)
        {
            reported = true;
            std::cout << " Accuracy estimate uses " << acc_threads << " threads (--j " << nr_threads
                      << "; the other ranks wait meanwhile; RELION_ACCURACY_THREADS overrides)" << std::endl;
        }
    }
    const bool acc_parallel = acc_threads > 1 && random_seed >= 0 && nr_particles > 1;
    std::vector<ExpAccRng> acc_rngs(acc_parallel ? acc_threads : 0);
    if (acc_parallel)
        relionFftwPlanThreads(1);
#else
    const bool acc_parallel = false;
#endif
    for (int iclass = 0; iclass < mymodel.nr_classes * mymodel.nr_bodies; iclass++)
    {

        // Don't do this for (almost) empty classes, but always for multi-body refinement
        if (mymodel.nr_bodies == 1 && mymodel.pdf_class[iclass] < 0.01)
        {
            mymodel.acc_rot[iclass]   = 999.;
            mymodel.acc_trans[iclass] = 999.;
            continue;
        }

        // Initialise the orientability arrays that will be written out in the model.star file
        // These are for the user's information only: nothing will be actually done with them
#ifdef DEBUG_CHECKSIZES
        if (iclass >= (mymodel.orientability_contrib).size())
        {
            std::cerr<< "iclass= "<<iclass<<" (mymodel.orientability_contrib).size()= "<< (mymodel.orientability_contrib).size() <<std::endl;
            REPORT_ERROR("iclass >= (mymodel.orientability_contrib).size()");
        }
#endif
        (mymodel.orientability_contrib)[iclass].initZeros(mymodel.ori_size/2 + 1);

        // With RELION_INTERPOLATION=nufft the estimate projects with a trilinear copy of the reference, made as without
        // NUFFT: it asks for one slice at a time on the CPU, and each FINUFFT call costs a whole 3D transform (minutes per
        // iteration, on one thread). The estimate only steers the angular sampling and the reported accuracies.
        Projector *accProj = &mymodel.PPref[iclass];
        std::unique_ptr<Projector> accTrilinear;
        if (accProj->interpolator == FINUFFT)
        {
            accTrilinear.reset(new Projector(mymodel.ori_size, mymodel.interpolator, mymodel.padding_factor, mymodel.r_min_nn, mymodel.data_dim));
            MultidimArray<RFLOAT> map_storage, dummy;
            MultidimArray<RFLOAT> &map = (mymodel.nr_bodies == 1) ? mymodel.Iref[iclass] : (map_storage = mymodel.projectorMap(iclass));
            const int min_ires = (strict_lowres_exp > 0) ? ROUND(mymodel.pixel_size * mymodel.ori_size / strict_lowres_exp) : -1;
            accTrilinear->computeFourierTransformMap(map, dummy, mymodel.current_size, nr_threads, true, true, min_ires,
                    (XSIZE(helical_fourier_mask) > 0) ? &helical_fourier_mask : NULL, mymodel.do_gpu);
            accProj = accTrilinear.get();
        }

        RFLOAT acc_rot_class = 0.;
        RFLOAT acc_trans_class = 0.;
        // Particles are already in random order, so just move from 0 to n_trials
        long int sum_nr_images = 0;
        // The trials of the particles are independent (see ExpAccRng): run them in threads, in
        // batches whose results are then accumulated in the original particle order, so
        // that the sums, the orientability spectra, the progress bar and the final state of
        // the global random generator are those of the particle-by-particle loop
        auto run_unit = [&](auto &rng, long int part_id_sorted, long int metadata_offset, ExpAccUnit &res)
        {

            std::vector<MultidimArray<RFLOAT> > Fctfs;
            long int part_id = mydata.sorted_idx[part_id_sorted];

            int group_id = mydata.getGroupId(part_id);
            RFLOAT my_pixel_size = mydata.getImagePixelSize(part_id);
            const int optics_group = mydata.getOpticsGroup(part_id);
            bool ctf_premultiplied = mydata.obsModel.getCtfPremultiplied(optics_group);

            // Set current_image_size to the coarse_size to calculate expected angular errors
            int current_image_size;
            if (strict_highres_exp > 0. && !do_acc_currentsize_despite_highres_exp)
            {
                // Use smaller images in both passes and keep a maximum on coarse_size, just like in FREALIGN
                current_image_size = image_coarse_size[optics_group];
            }
            else
            {
                // Use smaller images in the first pass, but larger ones in the second pass
                current_image_size = image_current_size[optics_group];
            }

            const int imgSizeX = mymodel.isRect() ? rectSizeX(current_image_size) : current_image_size;
            const int imgSizeY = mymodel.isRect() ? rectSizeY(current_image_size) : current_image_size;
            RFLOAT remap_image_sizes = (mymodel.ori_size * mymodel.pixel_size) / (image_full_size[optics_group] * my_pixel_size);
            MultidimArray<int> * myMresol = (current_image_size == image_coarse_size[optics_group]) ? &Mresol_coarse[optics_group] : &Mresol_fine[optics_group];

            // Pre-calculate CTFs for all img_id of this particle
            if (do_ctf_correction)
            {
                for (int img_id = 0; img_id < mydata.numberOfImagesInParticle(part_id); img_id++)
                {

                    MultidimArray<RFLOAT> Fctf;
                    // Get CTF for this particle
                    if (mymodel.data_dim == 3)
                    {
                        Image<RFLOAT> Ictf;
                        // Read CTF-image from disc
                        FileName fn_ctf;
                        if (!mydata.getImageNameOnScratch(part_id, fn_ctf, true))
                        {
                            std::istringstream split(exp_fn_ctf);
                            // Get the right line in the exp_fn_img string
                            for (int i = 0; i <= metadata_offset; i++)
                                getline(split, fn_ctf);
                        }
                        Ictf.read(fn_ctf);
                        Fctf.resize(current_image_size, current_image_size, current_image_size / 2 + 1);

                        MultidimArray<RFLOAT> FstMulti;
                        get3DCTFAndMulti(Ictf(), Fctf, FstMulti, ctf_premultiplied);

                        if (NZYXSIZE(FstMulti) > 0)
                        {
                            if (normalised_subtomos)
                            {
                                FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Fctf)
                                    DIRECT_MULTIDIM_ELEM(Fctf, n) *= DIRECT_MULTIDIM_ELEM(FstMulti, n);
                            }
                            else if (do_skip_subtomo_correction)
                            {
                                FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Fctf)
                                {
                                    RFLOAT mySTMulti = DIRECT_MULTIDIM_ELEM(FstMulti, n);
                                    if (mySTMulti > 0)
                                        DIRECT_MULTIDIM_ELEM(Fctf, n) /= mySTMulti;
                                }
                            }
                            // If subtomos/CTFs ared non multiplicity normalised then Fctf is already correct
                        }
                    }
                    else
                    {
                        Fctf.resize(imgSizeY, imgSizeX / 2 + 1);

                        // Get parameters that change per-particle from the exp_metadata
                        CTF ctf;

                        if (mydata.is_tomo)
                            ctf.setValuesByGroup(
                                    &mydata.obsModel, optics_group,
                                    mydata.particles[part_id].images[img_id].defU,
                                    mydata.particles[part_id].images[img_id].defV,
                                    mydata.particles[part_id].images[img_id].defAngle,
                                    mydata.particles[part_id].images[img_id].bfactor,
                                    mydata.particles[part_id].images[img_id].scale,
                                    mydata.particles[part_id].images[img_id].phase_shift,
                                    mydata.particles[part_id].images[img_id].dose);
                        else
                            ctf.setValuesByGroup(
                                    &mydata.obsModel, optics_group,
                                    DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_CTF_DEFOCUS_U),
                                    DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_CTF_DEFOCUS_V),
                                    DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_CTF_DEFOCUS_ANGLE),
                                    DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_CTF_BFACTOR),
                                    DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_CTF_KFACTOR),
                                    DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_CTF_PHASE_SHIFT),
                                    -1.);

                        ctf.getFftwImage(Fctf, fullSizeX(optics_group), fullSizeY(optics_group),my_pixel_size,
                                         ctf_phase_flipped, only_flip_phases, intact_ctf_first_peak, true,
                                         do_ctf_padding);

                        // JO 5Mar2020: For both 2D and 3D data, CTF^2 will be provided if ctf_premultiplied!
                        if (ctf_premultiplied)
                        {
                            FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Fctf)
                            {
                                DIRECT_MULTIDIM_ELEM(Fctf, n) *= DIRECT_MULTIDIM_ELEM(Fctf, n);
                            }
                        }
                    }

                    // Store Fctf for each img_id
                    Fctfs.push_back(Fctf);

                } // end for img_id
            } // end if do_ctf

            // The unperturbed projection F1 and active Fourier pixels depend only on (iclass, part_id, img_id):
            // precompute F1_cache, CTF-multiplied active samples, and grouped 1D shift powers once per particle.
            const int n_imgs = mydata.numberOfImagesInParticle(part_id);
            struct ActivePix
            {
                long int n;
                int ires_remapped;
                RFLOAT inv_2s2;
                int jp;
                int abs_ip;
            };
            std::vector<ActivePix> active_pix;
            const long int total_mresol = NZYXSIZE(*myMresol);
            active_pix.reserve((size_t)total_mresol);
            const int sigma2_sz = XSIZE(mymodel.sigma2_noise[optics_group]);
            const RFLOAT * __restrict s2p = MULTIDIM_ARRAY(mymodel.sigma2_noise[optics_group]);
            const int * __restrict mrp = MULTIDIM_ARRAY(*myMresol);
            const int img_nx = imgSizeX / 2 + 1;
            for (long int n = 0; n < total_mresol; n++)
            {
                const int ires = mrp[n];
                if (ires > 0)
                {
                    const int ires_remapped = ROUND(remap_image_sizes * ires);
                    if (ires_remapped < sigma2_sz)
                    {
                        const int jp = (int)(n % img_nx);
                        const int iy = (int)((n / img_nx) % imgSizeY);
                        const int abs_ip = (iy < img_nx) ? iy : (imgSizeY - iy);
                        active_pix.push_back({n, ires_remapped, (RFLOAT)1. / (2. * sigma2_fudge * s2p[ires_remapped]), jp, abs_ip});
                    }
                }
            }
            const size_t n_act = active_pix.size();
            const bool fast_2d_shift = (mymodel.data_dim == 2 && !mydata.is_tomo && !mymodel.isRect());

            std::vector<MultidimArray<Complex> > F1_cache(n_imgs);
            std::vector<std::vector<Complex> > F1_ctf_act(n_imgs);
            std::vector<std::vector<RFLOAT> > f1_by_x, f1_by_y;
            if (fast_2d_shift)
            {
                f1_by_x.resize(n_imgs);
                f1_by_y.resize(n_imgs);
            }

            RFLOAT rot1 = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_ROT);
            RFLOAT tilt1 = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_TILT);
            RFLOAT psi1 = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_PSI);
            RFLOAT xoff1 = 0., yoff1 = 0., zoff1 = 0.;

            for (int img_id = 0; img_id < n_imgs; img_id++)
            {
                MultidimArray<Complex> &F1c = F1_cache[img_id];
                if (mymodel.data_dim == 2)
                    F1c.initZeros(imgSizeY, img_nx);
                else
                    F1c.initZeros(current_image_size, current_image_size, current_image_size / 2 + 1);

                Matrix2D<RFLOAT> A1;
                Euler_angles2matrix(rot1, tilt1, psi1, A1, false);
                if (mydata.is_tomo) A1 = mydata.getRotationMatrix(part_id, img_id) * A1;
                A1 = mydata.obsModel.applyAnisoMag(A1, optics_group);
                A1 = mydata.obsModel.applyScaleDifference(A1, optics_group, mymodel.ori_size, mymodel.pixel_size);
                accProj->get2DFourierTransform(F1c, A1);

                const Complex * __restrict f1p = MULTIDIM_ARRAY(F1c);
                const RFLOAT * __restrict ctfp = do_ctf_correction ? MULTIDIM_ARRAY(Fctfs[img_id]) : nullptr;
                auto &act = F1_ctf_act[img_id];
                act.resize(n_act);
                if (fast_2d_shift)
                {
                    f1_by_x[img_id].assign(img_nx, 0.);
                    f1_by_y[img_id].assign(imgSizeY / 2 + 1, 0.);
                    RFLOAT * __restrict bx = f1_by_x[img_id].data();
                    RFLOAT * __restrict by = f1_by_y[img_id].data();
                    for (size_t a = 0; a < n_act; a++)
                    {
                        const ActivePix &p = active_pix[a];
                        const Complex v = do_ctf_correction ? (f1p[p.n] * ctfp[p.n]) : f1p[p.n];
                        act[a] = v;
                        const RFLOAT w = norm(v) * p.inv_2s2;
                        bx[p.jp] += w;
                        by[p.abs_ip] += w;
                    }
                }
                else
                {
                    for (size_t a = 0; a < n_act; a++)
                    {
                        const long int n = active_pix[a].n;
                        act[a] = do_ctf_correction ? (f1p[n] * ctfp[n]) : f1p[n];
                    }
                }
            }

            MultidimArray<Complex> F2;
            if (mymodel.data_dim == 2)
                F2.initZeros(imgSizeY, img_nx);
            else
                F2.initZeros(current_image_size, current_image_size, current_image_size / 2 + 1);
            const size_t f2_bytes = (size_t)NZYXSIZE(F2) * sizeof(Complex);

            // Search 2 times: ang and off
            // Don't estimate rotational accuracies if we're doing do_skip_rotate
            int imode_start = (do_skip_rotate) ? 1 : 0;
            for (int imode = imode_start; imode < 2; imode++)
            {
                RFLOAT ang_error = 0.;
                RFLOAT sh_error = 0.;
                RFLOAT ang_step;
                RFLOAT sh_step;
                RFLOAT my_snr = 0.;

                // Search for ang_error and sh_error where there are at least 3-sigma differences!
                // 13feb12: change for explicit probability at P=0.01
                while (my_snr <= pvalue)
                {
                    // Gradually increase the step size
                    if (ang_error < 0.2)
                        ang_step = 0.05;
                    else if (ang_error < 1.)
                        ang_step = 0.1;
                    else if (ang_error < 2.)
                        ang_step = 0.2;
                    else if (ang_error < 5.)
                        ang_step = 0.5;
                    else if (ang_error < 10.)
                        ang_step = 1.0;
                    else if (ang_error < 20.)
                        ang_step = 2;
                    else
                        ang_step = 5.0;

                    if (sh_error < 1.)
                        sh_step = 0.1;
                    else if (sh_error < 2.)
                        sh_step = 0.2;
                    else if (sh_error < 5.)
                        sh_step = 0.5;
                    else if (sh_error < 10.)
                        sh_step = 1.0;
                    else
                        sh_step = 2.0;

                    ang_error += ang_step;
                    sh_error += sh_step;

                    // Prevent an endless while by putting boundaries on ang_error and sh_error
                    if ( (imode == 0 && ang_error > 30.) || (imode == 1 && sh_error > 10.) )
                        break;

                    // part_id to keep exactly the same as in relion-3.0....
                    rng.seed(random_seed + part_id);

                    Matrix2D<RFLOAT> A2;

                    // sum my_snr over all img_id
                    my_snr = 0.;
                    for (int img_id = 0; img_id < n_imgs; img_id++)
                    {
                        // Apply the angular or shift error
                        RFLOAT rot2 = rot1;
                        RFLOAT tilt2 = tilt1;
                        RFLOAT psi2 = psi1;
                        RFLOAT xshift = xoff1;
                        RFLOAT yshift = yoff1;
                        RFLOAT zshift = zoff1;

                        // Perturb psi or xoff , depending on the mode
                        if (imode == 0)
                        {
                            if (mymodel.ref_dim == 3)
                            {
                                // Randomly change rot, tilt or psi
                                RFLOAT ran = rng.unif();
                                if (ran < 0.3333)
                                    rot2 = rot1 + ang_error;
                                else if (ran < 0.6667)
                                    tilt2 = tilt1 + ang_error;
                                else
                                    psi2  = psi1 + ang_error;
                            }
                            else
                            {
                                psi2  = psi1 + ang_error;
                            }

                            Euler_angles2matrix(rot2, tilt2, psi2, A2, false);
                            if (mydata.is_tomo) A2 = mydata.getRotationMatrix(part_id, img_id) * A2;
                            A2 = mydata.obsModel.applyAnisoMag(A2, optics_group);
                            A2 = mydata.obsModel.applyScaleDifference(A2, optics_group, mymodel.ori_size, mymodel.pixel_size);
                            memset(MULTIDIM_ARRAY(F2), 0, f2_bytes);
                            accProj->get2DFourierTransform(F2, A2);

                            const Complex * __restrict f1act = F1_ctf_act[img_id].data();
                            const Complex * __restrict f2p = MULTIDIM_ARRAY(F2);
                            const RFLOAT * __restrict ctfp = do_ctf_correction ? MULTIDIM_ARRAY(Fctfs[img_id]) : nullptr;
                            for (size_t a = 0; a < n_act; a++)
                            {
                                const ActivePix &p = active_pix[a];
                                const Complex f2c = do_ctf_correction ? (f2p[p.n] * ctfp[p.n]) : f2p[p.n];
                                const Complex d = f1act[a] - f2c;
                                my_snr += (d.real * d.real + d.imag * d.imag) * p.inv_2s2;
                            }
                        }
                        else
                        {
                            // Randomly change xoff or yoff
                            RFLOAT ran = rng.unif();
                            if (fast_2d_shift)
                            {
                                const RFLOAT w = 2. * PI * sh_error / (RFLOAT)image_full_size[optics_group];
                                if (ran < 0.5)
                                {
                                    const RFLOAT * __restrict bx = f1_by_x[img_id].data();
                                    for (int jp = 0; jp < img_nx; jp++)
                                        my_snr += bx[jp] * (2. * (1. - cos(w * (RFLOAT)jp)));
                                }
                                else
                                {
                                    const RFLOAT * __restrict by = f1_by_y[img_id].data();
                                    const int ny_half = imgSizeY / 2;
                                    for (int ay = 0; ay <= ny_half; ay++)
                                        my_snr += by[ay] * (2. * (1. - cos(w * (RFLOAT)ay)));
                                }
                            }
                            else
                            {
                                if (mymodel.data_dim == 3 || mydata.is_tomo)
                                {
                                    if (ran < 0.3333)
                                        xshift = xoff1 + sh_error;
                                    else if (ran < 0.6667)
                                        yshift = yoff1 + sh_error;
                                    else
                                        zshift = zoff1 + sh_error;
                                }
                                else
                                {
                                    if (ran < 0.5)
                                        xshift = xoff1 + sh_error;
                                    else
                                        yshift = yoff1 + sh_error;
                                }
                                if (mydata.is_tomo)
                                    mydata.getTranslationInTiltSeries(part_id, img_id, xshift, yshift, zshift, xshift, yshift, zshift);

                                shiftFT(F1_cache[img_id], F2, (RFLOAT)image_full_size[optics_group], -xshift, -yshift, -zshift);

                                const Complex * __restrict f1act = F1_ctf_act[img_id].data();
                                const Complex * __restrict f2p = MULTIDIM_ARRAY(F2);
                                const RFLOAT * __restrict ctfp = do_ctf_correction ? MULTIDIM_ARRAY(Fctfs[img_id]) : nullptr;
                                for (size_t a = 0; a < n_act; a++)
                                {
                                    const ActivePix &p = active_pix[a];
                                    const Complex f2c = do_ctf_correction ? (f2p[p.n] * ctfp[p.n]) : f2p[p.n];
                                    const Complex d = f1act[a] - f2c;
                                    my_snr += (d.real * d.real + d.imag * d.imag) * p.inv_2s2;
                                }
                            }
                        }

                    } // end for img_id

                    // Only for the psi-angle and the translations, and only when my_prob < 0.01 calculate a histogram of the contributions at each resolution shell
                    if (my_snr > pvalue && imode == 0 && n_imgs > 0)
                    {
                        const int last_img = n_imgs - 1;
                        const Complex * __restrict f1act = F1_ctf_act[last_img].data();
                        const Complex * __restrict f2p = MULTIDIM_ARRAY(F2);
                        const RFLOAT * __restrict ctfp = do_ctf_correction ? MULTIDIM_ARRAY(Fctfs[last_img]) : nullptr;
                        for (size_t a = 0; a < n_act; a++)
                        {
                            const ActivePix &p = active_pix[a];
                            const Complex f2c = do_ctf_correction ? (f2p[p.n] * ctfp[p.n]) : f2p[p.n];
                            const Complex d = f1act[a] - f2c;
                            res.contrib.emplace_back(p.ires_remapped, (d.real * d.real + d.imag * d.imag) * p.inv_2s2);
                        }
                    }

                } // end while my_snr >= pvalue
                if (imode == 0)
                {
                    res.has_rot = true;
                    res.ang_error = ang_error;
                }
                else if (imode == 1)
                {
                    res.has_trans = true;
                    res.trans_error = my_pixel_size * sh_error; // now in Angstroms!
                }
            } // end for imode

        };

        const long int nr_units = my_last_part_id - my_first_part_id + 1;
        const long int batch = acc_parallel ? 2 * acc_threads : 1;
        std::vector<ExpAccUnit> units;
        for (long int first = 0; first < nr_units; first += batch)
        {
            const long int nb = XMIPP_MIN(batch, nr_units - first);
            units.assign(nb, ExpAccUnit());
#ifdef RELION_ACCERR_THREADS
            if (acc_parallel)
            {
                #pragma omp parallel for num_threads(acc_threads) schedule(dynamic, 1)
                for (long int k = 0; k < nb; k++)
                    run_unit(acc_rngs[omp_get_thread_num()], my_first_part_id + first + k, first + k, units[k]);
            }
            else
#endif
            {
                ExpAccGlobalRng global_rng;
                for (long int k = 0; k < nb; k++)
                    run_unit(global_rng, my_first_part_id + first + k, first + k, units[k]);
            }
            for (long int k = 0; k < nb; k++)
            {
                const ExpAccUnit &u = units[k];
                if (u.has_rot)
                    acc_rot_class += u.ang_error;
                if (u.has_trans)
                    acc_trans_class += u.trans_error;
                for (size_t c = 0; c < u.contrib.size(); c++)
                    (mymodel.orientability_contrib)[iclass](u.contrib[c].first) += u.contrib[c].second;
                progress_bar(nr_particles*iclass + (first + k));
            }
            acc_last_part_id = mydata.sorted_idx[my_first_part_id + first + nb - 1];
        }

        mymodel.acc_rot[iclass]   = acc_rot_class / (RFLOAT)nr_particles;
        mymodel.acc_trans[iclass] = acc_trans_class / (RFLOAT)nr_particles;

        // Store normalised spectral contributions to orientability
        if (mymodel.orientability_contrib[iclass].sum() > 0.)
            mymodel.orientability_contrib[iclass]   /= mymodel.orientability_contrib[iclass].sum();

        // Keep the orientational accuracy of the best class for the auto-sampling approach
        acc_rot     = XMIPP_MIN(mymodel.acc_rot[iclass], acc_rot);
        acc_trans   = XMIPP_MIN(mymodel.acc_trans[iclass], acc_trans);


        // Richard's formula with Greg's constant
        //RFLOAT b_orient = (acc_rot_class*acc_rot_class* particle_diameter*particle_diameter) / 3000.;
        //std::cout << " + expected B-factor from the orientational errors = "
        //		<< b_orient<<std::endl;
        // B=8 PI^2 U^2
        //std::cout << " + expected B-factor from the translational errors = "
        //		<< 8 * PI * PI * mymodel.pixel_size * mymodel.pixel_size * acc_trans_class * acc_trans_class << std::endl;

    } // end loop iclass
    progress_bar(nr_particles * mymodel.nr_classes * mymodel.nr_bodies);

#ifdef RELION_ACCERR_THREADS
    if (acc_parallel)
    {
        relionFftwPlanThreads(nr_threads);
        // The particle-by-particle loop leaves the global generator as the last trial's last
        // step set it: seeded with random_seed + part_id, then one draw per image of that
        // particle (the shift search, which always runs, draws once per image per step).
        if (acc_last_part_id >= 0)
        {
            init_random_generator(random_seed + acc_last_part_id);
            for (int img_id = 0; img_id < mydata.numberOfImagesInParticle(acc_last_part_id); img_id++)
                rnd_unif();
        }
    }
#endif


    std::cout << " Auto-refine: Estimated accuracy angles= " << acc_rot<< " degrees; offsets= " << acc_trans << " Angstroms" << std::endl;
    // Warn for inflated resolution estimates
    if (acc_rot > 10. && do_auto_refine)
    {
        std::cout << " Auto-refine: WARNING: Iter = " << iter << " The angular accuracy is worse than 10 degrees, so basically you cannot align your particles (yet)!" << std::endl;
        std::cout << " Auto-refine: WARNING: You probably need not worry if the accuracy improves during the next few iterations." << std::endl;
        std::cout << " Auto-refine: WARNING: However, if the problem persists it may lead to spurious FSC curves, so be wary of inflated resolution estimates..." << std::endl;
        std::cout << " Auto-refine: WARNING: Sometimes it is better to tune resolution yourself by adjusting T in a 3D-classification with a single class." << std::endl;
    }


}

// --coarse_early (default from RELION_COARSE_EARLY): a 3D classification with alignment searches one healpix order
// coarser than asked for, and the asked-for order in the last coarse_early_final_iters iterations. A function of the
// iteration only, so every MPI rank (the leader too) makes the same choice and nothing needs to be sent.
void MlOptimiser::parseCoarseEarly()
{
    const char *env = getenv("RELION_COARSE_EARLY");
    std::string v = (env == NULL) ? "" : env;
    for (size_t i = 0; i < v.size(); i++) v[i] = tolower(v[i]);
    coarse_early = !(v.empty() || v == "0" || v == "no" || v == "off" || v == "false");
    if (parser.checkOption("--coarse_early", "3D classification: search one healpix order coarser than --healpix_order, and that order in the last iterations (RELION_COARSE_EARLY=1 makes this the default)"))
        coarse_early = true;
    if (parser.checkOption("--dont_coarse_early", "3D classification: search at --healpix_order in every iteration (the default, unless RELION_COARSE_EARLY=1)"))
        coarse_early = false;
    const char *fenv = getenv("RELION_COARSE_EARLY_FINAL_ITERS");
    coarse_early_final_iters = textToInteger(parser.getOption("--coarse_early_final_iters", "With --coarse_early: number of last iterations at the full --healpix_order (default from RELION_COARSE_EARLY_FINAL_ITERS, else 3)",
                                                              (fenv && *fenv) ? fenv : "3"));
    if (coarse_early_final_iters < 1)
        REPORT_ERROR("--coarse_early_final_iters must be at least 1");
}

void MlOptimiser::applyCoarseEarly(bool myverb)
{
    if (!coarse_early || mymodel.ref_dim != 3 || do_auto_refine || do_auto_sampling || do_grad || allow_coarser_samplings ||
        do_skip_align || do_skip_rotate || sampling.healpix_order_ori < 2)
        return;
    const int final_iters = coarse_early_final_iters;
    const bool coarse = iter <= nr_iter - final_iters;
    const int order = coarse ? sampling.healpix_order_ori - 1 : sampling.healpix_order_ori;
    if (order == sampling.healpix_order)
        return;
    sampling.healpix_order = order;
    sampling.setOrientations(sampling.healpix_order, sampling.getAngularSampling());
    mymodel.initialisePdfDirection(sampling.NrDirections());
    wsum_model.nr_directions = mymodel.nr_directions;
    for (int iclass = 0; iclass < mymodel.nr_classes * mymodel.nr_bodies; iclass++)
        wsum_model.pdf_direction[iclass].initZeros(mymodel.nr_directions);
    if (myverb)
        std::cout << " Coarse early (--coarse_early): healpix order " << order << " (angular step " << sampling.getAngularSampling(adaptive_oversampling)
                  << " degrees) " << (coarse ? "until the last " + integerToString(final_iters) + " iterations"
                                             : "(the requested order) for the last iterations") << std::endl;
}

void MlOptimiser::updateAngularSampling(bool myverb)
{

    if ( mymodel.nr_classes > 1 && allow_coarser_samplings)
    {

        // A. Coarser rotational sampling
        // Stay a bit on the safe side: 80% of estimated accuracy
        if (mymodel.ref_dim == 3)
        {

            // If doing CC first iteration, there will not be a acc_rot yet: use minimum sampling based on resolution instead
            RFLOAT my_min_sampling = (iter == 1 && do_firstiter_cc) ? 360. / CEIL(PI * particle_diameter * mymodel.current_resolution) : acc_rot;

            // 3D classification
            int previous_healpix_order = sampling.healpix_order;
            // Always go down from original healpix order
            sampling.healpix_order = sampling.healpix_order_ori;
            bool is_decreased = false;
            while (sampling.getAngularSampling(adaptive_oversampling) < 0.8 * my_min_sampling)
            {
                sampling.healpix_order--;
                is_decreased = true;
            }
            // Now have healpix_order that gives coarser sampling than min_sampling, go one up to have finer sampling than min_sampling
            // Only do this is (is_decreased), as we don't want to go finer than the original one...
            if (is_decreased) sampling.healpix_order++;

            // Don't go beyond original sampling
            sampling.healpix_order = XMIPP_MIN(sampling.healpix_order, sampling.healpix_order_ori);
            if (sampling.healpix_order != previous_healpix_order)
            {
                sampling.setOrientations(sampling.healpix_order, sampling.getAngularSampling());

                // Resize the pdf_direction arrays to the correct size and fill with an even distribution
                mymodel.initialisePdfDirection(sampling.NrDirections());

                // Also reset the nr_directions in wsum_model
                wsum_model.nr_directions = mymodel.nr_directions;

                // Also resize and initialise wsum_model.pdf_direction for each class!
                for (int iclass=0; iclass < mymodel.nr_classes * mymodel.nr_bodies; iclass++)
                    wsum_model.pdf_direction[iclass].initZeros(mymodel.nr_directions);

            }
        }
        else
        {
            // 2D classification
            RFLOAT new_psi_step = 0.8 * acc_rot * std::pow(2., adaptive_oversampling);
            new_psi_step = XMIPP_MAX(new_psi_step, sampling.psi_step_ori);
            if (fabs(new_psi_step - sampling.psi_step) > 0.001 )
            {
                sampling.setOrientations(-1, new_psi_step);
            }
        }

        // B. Coarser translational sampling
        // Stay a bit on the safe side: 80% of estimated accuracy
        RFLOAT new_offset_step = 0.8 * acc_trans * std::pow(2., adaptive_oversampling);
        // Don't go coarser than the 95% of the offset_range (so at least 5 samplings are done)
        new_offset_step = XMIPP_MIN(new_offset_step, 0.95*sampling.offset_range);
        // Don't go finer than the original offset_step!
        new_offset_step = XMIPP_MAX(new_offset_step, sampling.offset_step_ori);
        sampling.setTranslations(new_offset_step, sampling.offset_range, false,
                (do_helical_refine) && (!ignore_helical_symmetry), sampling.helical_offset_step, helical_rise_initial, helical_twist_initial);

        // Print to screen
        if (myverb)
        {
            std::cout << " Coarser-sampling: Angular step= " << sampling.getAngularSampling(adaptive_oversampling) << " degrees." << std::endl;
            std::cout << " Coarser-sampling: Offset search range= " << sampling.offset_range << " Angstroms; offset step= " << sampling.getTranslationalSampling(adaptive_oversampling) << " Angstroms" << std::endl;
        }


    }
    else
    {

        if (!(do_split_random_halves || do_auto_sampling))
            REPORT_ERROR("MlOptimiser::updateAngularSampling: BUG! updating of angular sampling should only happen for gold-standard (auto-) refinements.");

        if (do_skip_rotate)
            REPORT_ERROR("ERROR: --skip_rotate can only be used in movie-frame refinement ...");

        // Only change the sampling if the resolution has not improved during the last 2 iterations
        // AND the hidden variables have not changed during the last 2 iterations
        RFLOAT old_rottilt_step = sampling.getAngularSampling(adaptive_oversampling);

        // If the angular accuracy and the necessary angular step for the current resolution is finer than the current angular step, make it finer.
        // But don't go to local search until it stabilises or look at change in angles?
        int nr_ang_steps = CEIL(PI * particle_diameter * mymodel.current_resolution);
        RFLOAT myresol_angstep = 360. / nr_ang_steps;
        // But don't go down to local searches too early, i.e. at last exhaustive sampling first stabilise resolution
        bool do_proceed_resolution = (auto_resolution_based_angles &&
                                      myresol_angstep < old_rottilt_step &&
                                      sampling.healpix_order + 1 != autosampling_hporder_local_searches);
        do_proceed_resolution = (do_proceed_resolution || nr_iter_wo_resol_gain >= MAX_NR_ITER_WO_RESOL_GAIN);

        const bool do_proceed_hidden_variables = (auto_ignore_angle_changes || nr_iter_wo_large_hidden_variable_changes >= MAX_NR_ITER_WO_LARGE_HIDDEN_VARIABLE_CHANGES);

        // Only use a finer angular sampling if the angular accuracy is still above 75% of the estimated accuracy
        // If it is already below, nothing will change and eventually nr_iter_wo_resol_gain or nr_iter_wo_large_hidden_variable_changes will go above MAX_NR_ITER_WO_RESOL_GAIN
        if (do_proceed_resolution && do_proceed_hidden_variables || grad_suspended_local_searches_iter >= 0)
        {

            bool all_bodies_are_done = false;
            // For multi-body refinement: switch off those bodies that don't have high enough angular accuracy
            if (mymodel.nr_bodies > 1)
            {
                all_bodies_are_done = true;
                for (int ibody = 0; ibody < mymodel.nr_bodies; ibody++)
                {
                    // Stop multi-body refinements a bit earlier than normal ones: no 75%, but 90% of accuracy
                    // if has_converged: in the final iteration include all bodies again!
                    if (old_rottilt_step < 0.90 * mymodel.acc_rot[ibody] && !has_converged)
                    {
                        if (myverb)
                            std::cout << " Body: " <<ibody << " with rotational accuracy of " << mymodel.acc_rot[ibody] << " will be kept fixed " << std::endl;
                        mymodel.keep_fixed_bodies[ibody] = 1;
                    }
                    else
                        all_bodies_are_done = false;
                }
            }

            // Old rottilt step is already below 75% of estimated accuracy: have to stop refinement?
            // If a minimum_angular_sampling is given and we're not there yet, also just continue
            if (all_bodies_are_done
                || (maximum_angular_sampling > 0. && old_rottilt_step < maximum_angular_sampling)
                || (old_rottilt_step < 0.75 * acc_rot && !(minimum_angular_sampling > 0. && old_rottilt_step > minimum_angular_sampling)))
            {
                // don't change angular sampling, as it is already fine enough
                has_fine_enough_angular_sampling = true;
            }
            else
            {
                has_fine_enough_angular_sampling = false;

                // A. Use translational sampling as suggested by acc_trans

                // Prevent very coarse translational samplings: max 1.5
                // Also stay a bit on the safe side with the translational sampling: 75% of estimated accuracy
                RFLOAT new_step = XMIPP_MIN(1.5, 0.75 * acc_trans) * std::pow(2., adaptive_oversampling);

                // For subtomogram averaging: use at least half times previous step size
                if (mymodel.data_dim == 3 || mydata.is_tomo) // TODO: check: this might just as well work for 2D data...
                    new_step = XMIPP_MAX(sampling.offset_step / 2., new_step);

                // Search ranges are five times the last observed changes in offsets
                // Only 3x for subtomogram averaging....
                RFLOAT new_range = (mymodel.data_dim == 2) ? 5. * current_changes_optimal_offsets : 3 * current_changes_optimal_offsets;

                // New range can only become 30% bigger than the previous range (to prevent very slow iterations in the beginning)
                new_range = XMIPP_MIN(1.3*sampling.offset_range, new_range);

                // Prevent too narrow searches: always at least 3x3 pixels in the coarse search
                new_range= XMIPP_MAX(new_range, 1.5 * new_step);

                // Also prevent too wide searches: that will lead to memory problems:
                // If steps size < 1/4th of search range, then decrease search range by 50%
                if (new_range > 4. * new_step)
                    new_range /= 2.;

                // If even that was not enough: use coarser step size and hope things will settle down later...
                if (new_range > 4. * new_step)
                    new_step = new_range / 4.;

                // Jun08,2015 Shaoda & Sjors, Helical refinement
                RFLOAT new_helical_offset_step = sampling.helical_offset_step;
                if (mymodel.ref_dim == 3)
                {
                    // Jun08,2015 Shaoda & Sjors, Helical refinement
                    //new_helical_offset_step /= 2.;

                    // AFTER AUG17,2015
                    // ??? new_step ~= 1/4 * helical_offset_step ??? still divide helical_offset_step by 2 ! That is reasonable... Because it cannot happen (see above)
                    if (new_step < new_helical_offset_step)
                        new_helical_offset_step /= 2.;
                }

                // B. Use twice as fine angular sampling
                int new_hp_order;
                RFLOAT new_rottilt_step, new_psi_step;
                // For gradient-driven classifications/initial model calculations: don't go to samplings that require local searches!
                if (mymodel.ref_dim == 3)
                {

                    if (!(do_grad && !do_auto_refine && sampling.healpix_order + 1 >= autosampling_hporder_local_searches) )
                    {
                        new_hp_order = sampling.healpix_order + 1;
                        new_rottilt_step = new_psi_step = 360. / (6 * ROUND(std::pow(2., new_hp_order + adaptive_oversampling)));

                        // Set the new sampling in the sampling-object
                        sampling.setOrientations(new_hp_order, new_psi_step * std::pow(2., adaptive_oversampling));

                        // Resize the pdf_direction arrays to the correct size and fill with an even distribution
                        mymodel.initialisePdfDirection(sampling.NrDirections());

                        // Also reset the nr_directions in wsum_model
                        wsum_model.nr_directions = mymodel.nr_directions;

                        // Also resize and initialise wsum_model.pdf_direction for each class!
                        for (int iclass=0; iclass < mymodel.nr_classes * mymodel.nr_bodies; iclass++)
                            wsum_model.pdf_direction[iclass].initZeros(mymodel.nr_directions);
                    }

                }
                else if (mymodel.ref_dim == 2)
                {
                    sampling.psi_step /= 2.;
                }
                else
                    REPORT_ERROR("MlOptimiser::autoAdjustAngularSampling BUG: ref_dim should be two or three");

                // Jun08,2015 Shaoda & Sjors, Helical refinement
                bool do_local_searches_helical = ((do_auto_refine || do_auto_sampling) && (do_helical_refine) &&
                        (sampling.healpix_order >= autosampling_hporder_local_searches));

                // Don't go to coarse angular samplings. Then just keep doing as it was
                if (new_step > sampling.offset_step)
                {
                    new_step = sampling.offset_step;
                    new_range = sampling.offset_range;
                }

                sampling.setTranslations(new_step, new_range, do_local_searches_helical, (do_helical_refine) && (!ignore_helical_symmetry), new_helical_offset_step, helical_rise_initial, helical_twist_initial);

                // Reset iteration counters
                nr_iter_wo_resol_gain = 0;
                nr_iter_wo_large_hidden_variable_changes = 0;

                // Reset smallest changes hidden variables
                smallest_changes_optimal_classes = 9999999;
                smallest_changes_optimal_offsets = 999.;
                smallest_changes_optimal_orientations = 999.;

                // If the angular sampling is smaller than autosampling_hporder_local_searches, then use local searches of +/- 6 times the angular sampling
                if (mymodel.ref_dim == 3 && new_hp_order >= autosampling_hporder_local_searches)
                {
                    // Switch ON local angular searches
                    mymodel.orientational_prior_mode = PRIOR_ROTTILT_PSI;
                    mymodel.sigma2_rot = mymodel.sigma2_psi = 2. * 2. * new_rottilt_step * new_rottilt_step;
                    if (!(do_helical_refine && helical_keep_tilt_prior_fixed))
                        mymodel.sigma2_tilt = mymodel.sigma2_rot;

                    // Aug20,2015 - Shaoda, Helical refinement
                    if ( (do_helical_refine) && (!ignore_helical_symmetry) )
                        mymodel.sigma2_rot = getHelicalSigma2Rot(helical_rise_initial, helical_twist_initial, sampling.helical_offset_step, new_rottilt_step, mymodel.sigma2_rot);
                }
            }
        }

        // Print to screen
        if (myverb)
        {
            std::cout << " Auto-refine: Angular step= " << sampling.getAngularSampling(adaptive_oversampling) << " degrees; local searches= ";
            if (mymodel.orientational_prior_mode == NOPRIOR)
                std:: cout << "false" << std::endl;
            else
                std:: cout << "true" << std::endl;
            // Jun08,2015 Shaoda & Sjors, Helical refine
            if ( (do_helical_refine) && (!ignore_helical_symmetry) )
            {
                std::cout << " Auto-refine: Helical refinement... Local translational searches along helical axis= ";
                if ( (mymodel.ref_dim == 3) && (do_auto_refine || do_auto_sampling) && (sampling.healpix_order >= autosampling_hporder_local_searches) )
                    std:: cout << "true" << std::endl;
                else
                    std:: cout << "false" << std::endl;
            }
            std::cout << " Auto-refine: Offset search range= " << sampling.offset_range << " Angstroms; offset step= " << sampling.getTranslationalSampling(adaptive_oversampling) << " Angstroms";
            if ( (do_helical_refine) && (!ignore_helical_symmetry) )
                std::cout << "; offset step along helical axis= " << sampling.getHelicalTranslationalSampling(adaptive_oversampling) << " pixels";
            std::cout << std::endl;
        }
    }

}

void MlOptimiser::updateSubsetSize(bool myverb)
{
    // If we're doing cisTEM-like acceleration of refinement through subsets: set the subset size here
    long int old_subset_size = subset_size;
    if (do_fast_subsets)
    {
        long int min_parts_per_class = (mymodel.ref_dim == 2)
            ? ((do_helical_refine || helical_tube_outer_diameter > 0.) ? 300 : 100)
            : 1500;
        if (iter <= 5)
        {
            subset_size = min_parts_per_class*mymodel.nr_classes;
        }
        else if (iter <= 10)
        {
            subset_size = 3*min_parts_per_class*mymodel.nr_classes;
        }
        else if (iter <= 15)
        {
            subset_size = XMIPP_MAX(3*min_parts_per_class*mymodel.nr_classes, 0.3 * mydata.numberOfParticles());
        }
        else
        {
            subset_size = -1;
        }
        if (subset_size > mydata.numberOfParticles())
            subset_size = -1;
    }
    else if (gradient_refine)
    {
        if (do_auto_refine)
        {
            subset_size = grad_ini_subset_size * std::pow(2, auto_subset_size_order);
            subset_size = XMIPP_MIN(subset_size, grad_fin_subset_size);
        }
        else
        {
            // Do grad_ini_iter iterations with completely identical K references, sigd_ini_subset_size, enforce non-negativity and grad_ini_resol resolution limit
            if (iter < grad_ini_iter) {
                subset_size = grad_ini_subset_size;
            }
            else if (iter < grad_ini_iter + grad_inbetween_iter) {
                subset_size = grad_ini_subset_size +
                              ROUND((RFLOAT(iter - grad_ini_iter) / RFLOAT(grad_inbetween_iter)) *
                                    (grad_fin_subset_size - grad_ini_subset_size));
            }
            else {
                subset_size = grad_fin_subset_size;
            }
        }

        long nr_particles = mydata.numberOfParticles();
        if (do_split_random_halves)
            nr_particles = floor(nr_particles/2);

        if (!do_grad ||
            nr_iter - iter < grad_em_iters ||
            (nr_iter == iter && mymodel.nr_classes > 1) || // If initial model with single class, then skip all particles in final iter
            subset_size >= nr_particles ||
            grad_suspended_local_searches_iter > 0 ||
            has_converged || grad_has_converged)
            subset_size = -1;
    }

    if (myverb && subset_size != old_subset_size && !gradient_refine)
        std::cout << " Setting subset size to " << subset_size << " particles" << std::endl;
}

void MlOptimiser::updateStepSize()
{
    RFLOAT _stepsize = grad_stepsize;
    std::string _scheme = grad_stepsize_scheme;

    if (_stepsize <= 0)
    {
        if (mymodel.ref_dim == 3 && !is_3d_model) // 3D classification
            _stepsize = 0.3;
        else if (mymodel.ref_dim == 3 && is_3d_model) // 3D initial model
            _stepsize = 0.5;
        else //2D classification
            _stepsize = 0.3;
    }

    if (_scheme.empty())
    {
        if (mymodel.ref_dim == 3 && !is_3d_model) // 3D classification
            _scheme = "plain";
        else if (mymodel.ref_dim == 3 && is_3d_model) // 3D initial model
            _scheme = std::to_string(0.9 / _stepsize) + "-step";
        else //2D classification
            _scheme = std::to_string(0.9 / _stepsize) + "-step";
    }

    if (_scheme == "plain")
    {
        grad_current_stepsize = _stepsize;
        return;
    }

    // If not plain scheme
    if (_scheme.find("-step") != std::string::npos)
    {
        float inflate = textToFloat(_scheme.substr(0, _scheme.find("-step")));
        if (inflate <= 0.)
            REPORT_ERROR("Invalid inflate value for --grad_stepsize_scheme <inflate>-step (inflate > 1)");

        float x = iter;
        float a = grad_inbetween_iter/2; //Sigmoid length
        float b = grad_ini_iter; //Sigmoid start
        float scale = 1. / (pow(10, (x - b - a / 2.) / (a / 4.)) + 1.); //Sigmoid function
        grad_current_stepsize = (_stepsize * inflate) * scale + _stepsize * (1-scale);
        return;
    }

    REPORT_ERROR("Invalid value for --grad_stepsize_scheme");
}

void MlOptimiser::updateTau2Fudge()
{
    RFLOAT _fudge = tau2_fudge_arg;
    std::string _scheme = tau2_fudge_scheme;

    if (_fudge <= 0)
    {
        if (do_auto_refine)
            _fudge = 1;
        else
        {
            if (mymodel.ref_dim == 3 && !is_3d_model) // 3D classification
                _fudge = 4;
            else if (mymodel.ref_dim == 3 && is_3d_model) // 3D initial model
                _fudge = 4;
            else //2D classification
                _fudge = 4;
        }
    }

    if (_scheme.empty())
    {
        if (mymodel.ref_dim == 3 && !is_3d_model) // 3D classification
            _scheme = "plain";
        else if (mymodel.ref_dim == 3 && is_3d_model) // 3D initial model
            _scheme = std::to_string(_fudge / 1.) + "-step";
        else //2D classification
            _scheme = std::to_string(_fudge / 1.) + "-step";
    }

    if (_scheme == "plain")
    {
        mymodel.tau2_fudge_factor = _fudge;
        return;
    }

    // If not plain scheme
    if (_scheme.find("-step") != std::string::npos)
    {
        float deflate = textToFloat(_scheme.substr(0, _scheme.find("-step")));
        if (deflate <= 0.)
            REPORT_ERROR("Invalid deflate value for --tau2_fudge_scheme <deflate>-step (deflate > 1)");

        float x = iter;
        float a = grad_inbetween_iter/4; //Sigmoid length
        float b = grad_ini_iter; //Sigmoid start
        float scale = 1. / (pow(10, (x - b - a / 2.) / (a / 4.)) + 1.); //Sigmoid function
        mymodel.tau2_fudge_factor = (_fudge / deflate) * scale + _fudge * (1-scale);
        return;
    }

    REPORT_ERROR("Invalid value for --tau2_fudge_scheme");
}

void MlOptimiser::checkConvergence(bool myverb)
{
    bool em_converged = nr_iter_wo_resol_gain >= MAX_NR_ITER_WO_RESOL_GAIN &&
                        (auto_ignore_angle_changes || nr_iter_wo_large_hidden_variable_changes >= MAX_NR_ITER_WO_LARGE_HIDDEN_VARIABLE_CHANGES);

    bool gd_converged = nr_iter_wo_resol_gain >= MAX_NR_ITER_WO_RESOL_GAIN_GRAD;

    if (gradient_refine && !grad_has_converged && gd_converged) {
        if (myverb)
            std::cout << " Auto-refine: Switching to Expectation Maximization " << std::endl;
        grad_has_converged = true;
        nr_iter_wo_resol_gain = 0;
        nr_iter_wo_large_hidden_variable_changes = 0;
        em_converged = false;
        gd_converged = false;
    }

    if (
            has_fine_enough_angular_sampling &&
            ( (!do_grad && em_converged) || (do_grad && gd_converged))
       )
    {
        has_converged = true;
        do_join_random_halves = true;
        // In the last iteration, include all data until Nyquist
        do_use_all_data = true;

        // For multibody refinement: reset all bodies to not-fixed (if they were originally) for the final iteration with all data to Nyquist
        if (mymodel.nr_bodies > 1)
        {
            for (int ibody = 0; ibody < mymodel.nr_bodies; ibody++)
            {
                if (mymodel.sigma_tilt_bodies[ibody] < 0.001 &&
                    mymodel.sigma_psi_bodies[ibody] < 0.001 &&
                    mymodel.sigma_offset_bodies[ibody] < 0.001)
                    mymodel.keep_fixed_bodies[ibody] = 1;
                else
                    mymodel.keep_fixed_bodies[ibody] = 0;
            }
        }
    }


    if (myverb)
    {
        std::cout << " Auto-refine: Iteration= "<< iter<< std::endl;
        if (do_grad)
        {
            if (iter > 10 && nr_iter_wo_resol_gain >= 0)
                std::cout << " Auto-refine: Resolution= "<< 1./mymodel.current_resolution<< " (no gain for " << nr_iter_wo_resol_gain << " iter) " << std::endl;
            else
                std::cout << " Auto-refine: Convergence check suspended" << std::endl;
        }
        else
        {
            std::cout << " Auto-refine: Resolution= "<< 1./mymodel.current_resolution<< " (no gain for " << nr_iter_wo_resol_gain << " iter) "<< std::endl;
            std::cout << " Auto-refine: Changes in angles= " << current_changes_optimal_orientations
                      << " degrees; and in offsets= " << current_changes_optimal_offsets
                      << " Angstroms (no gain for " << nr_iter_wo_large_hidden_variable_changes << " iter) "
                      << std::endl;
        }

        if (has_converged)
        {
            std::cout << " Auto-refine: Refinement has converged, entering last iteration where two halves will be combined..."<<std::endl;
            std::cout << " Auto-refine: The last iteration will use data to Nyquist frequency, which may take more CPU and RAM."<<std::endl;
        }
    }

}

void MlOptimiser::setMetaDataSubset(long int first_part_id, long int last_part_id)
{

    for (long int part_id_sorted = first_part_id, metadata_offset = 0; part_id_sorted <= last_part_id; part_id_sorted++, metadata_offset++)
    {

        long int part_id = mydata.sorted_idx[part_id_sorted];

        RFLOAT my_pixel_size = mydata.getImagePixelSize(part_id);

        if (mymodel.ref_dim > 2)
        {
            mydata.MDimg.setValue(EMDL_ORIENT_ROT,  DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_ROT), part_id);
            mydata.MDimg.setValue(EMDL_ORIENT_TILT, DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_TILT), part_id);
        }
        mydata.MDimg.setValue(EMDL_ORIENT_PSI,  DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_PSI), part_id);
        mydata.MDimg.setValue(EMDL_ORIENT_ORIGIN_X_ANGSTROM, my_pixel_size * DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_XOFF), part_id);
        mydata.MDimg.setValue(EMDL_ORIENT_ORIGIN_Y_ANGSTROM, my_pixel_size * DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_YOFF), part_id);
        if (mymodel.data_dim == 3 || mydata.is_tomo)
        {
            mydata.MDimg.setValue(EMDL_ORIENT_ORIGIN_Z_ANGSTROM, my_pixel_size * DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_ZOFF), part_id);
        }
        mydata.MDimg.setValue(EMDL_PARTICLE_CLASS, (int)DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_CLASS) , part_id);
        mydata.MDimg.setValue(EMDL_PARTICLE_DLL,  DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_DLL), part_id);
        mydata.MDimg.setValue(EMDL_PARTICLE_PMAX, DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_PMAX), part_id);
        mydata.MDimg.setValue(EMDL_PARTICLE_NR_SIGNIFICANT_SAMPLES,(int)DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_NR_SIGN), part_id);
        mydata.MDimg.setValue(EMDL_IMAGE_NORM_CORRECTION, DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_NORM), part_id);

        // For the moment, CTF, prior and transformation matrix info is NOT updated...
        RFLOAT prior_x = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_XOFF_PRIOR);
        RFLOAT prior_y = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_YOFF_PRIOR);
        if (prior_x < 999.)
        {
            mydata.MDimg.setValue(EMDL_ORIENT_ORIGIN_X_PRIOR_ANGSTROM, my_pixel_size * prior_x, part_id);
        }
        if (prior_y < 999.)
        {
            mydata.MDimg.setValue(EMDL_ORIENT_ORIGIN_Y_PRIOR_ANGSTROM, my_pixel_size * prior_y, part_id);
        }
        if (mymodel.data_dim == 3 || mydata.is_tomo)
        {
            RFLOAT prior_z = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_ZOFF_PRIOR);
            if (prior_z < 999.)
            {
                mydata.MDimg.setValue(EMDL_ORIENT_ORIGIN_Z_PRIOR_ANGSTROM, my_pixel_size * prior_z, part_id);
            }
        }

        // Extract per-class best orientations into global tracking array for filament consistency / 3D phase coherence
        if (needPerClassMetadata())
        {
            int nr_class_params = mymodel.nr_classes * METADATA_NR_CLASS_PARAMS;
            int class_col_offset = METADATA_LINE_LENGTH_BEFORE_BODIES + (mymodel.nr_bodies) * METADATA_NR_BODY_PARAMS;
            for (int j = 0; j < nr_class_params; j++)
                DIRECT_A2D_ELEM(exp_per_class_metadata_, part_id, j) =
                    DIRECT_A2D_ELEM(exp_metadata, metadata_offset, class_col_offset + j);
        }

        // For multi-body refinement
        if (mymodel.nr_bodies > 1)
        {
            for (int ibody = 0; ibody < mymodel.nr_bodies; ibody++)
            {
                int icol_rot  = 0 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS;
                int icol_tilt = 1 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS;
                int icol_psi  = 2 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS;
                int icol_xoff = 3 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS;
                int icol_yoff = 4 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS;
                int icol_zoff = 5 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS;
                RFLOAT rot =  DIRECT_A2D_ELEM(exp_metadata, metadata_offset, icol_rot);
                RFLOAT tilt = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, icol_tilt);
                RFLOAT psi =  DIRECT_A2D_ELEM(exp_metadata, metadata_offset, icol_psi);
                RFLOAT xoff = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, icol_xoff);
                RFLOAT yoff = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, icol_yoff);
                RFLOAT zoff = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, icol_zoff);
                mydata.MDbodies[ibody].setValue(EMDL_ORIENT_ROT, rot, part_id);
                mydata.MDbodies[ibody].setValue(EMDL_ORIENT_TILT, tilt, part_id);
                mydata.MDbodies[ibody].setValue(EMDL_ORIENT_PSI,  psi, part_id);
                mydata.MDbodies[ibody].setValue(EMDL_ORIENT_ORIGIN_X_ANGSTROM, my_pixel_size * xoff, part_id);
                mydata.MDbodies[ibody].setValue(EMDL_ORIENT_ORIGIN_Y_ANGSTROM, my_pixel_size * yoff, part_id);
                if (mymodel.data_dim == 3 || mydata.is_tomo)
                    mydata.MDbodies[ibody].setValue(EMDL_ORIENT_ORIGIN_Z_ANGSTROM, my_pixel_size * zoff, part_id);
            }
        }

    } // end for part_id

}

std::vector<std::string> MlOptimiser::gpuPciBusIds()
{
    std::vector<std::string> ids;
#ifdef _CUDA_ENABLED
    if (do_gpu)
        for (int d : gpuDevices)
        {
            char bus[64];
            if (cudaDeviceGetPCIBusId(bus, sizeof(bus), d) == cudaSuccess)
                ids.push_back(bus);
        }
#endif
    return ids;
}

void MlOptimiser::startResourceMonitor()
{
    if (resrep::enabled())
        resource_monitor_.start(gpuPciBusIds());
}

void MlOptimiser::stopResourceMonitor()
{
    if (!resrep::enabled())
        return;
    resrep::accumulate(resource_total_, resource_monitor_.stop(nr_threads));
    resource_nr_steps_++;
}

void MlOptimiser::reportResources(const std::vector<resrep::ProcessStats> &procs, bool mpi)
{
    const parhint::Work work = do_skip_align ? parhint::Work::SkipAlign
                             : do_auto_refine ? parhint::Work::AutoRefine
                             : mymodel.ref_dim == 2 ? parhint::Work::Class2D : parhint::Work::Class3D;
    std::vector<std::string> advice = resrep::advise(procs, mpi, parhint::workersPerGpuTarget(work));
    double wall = 0.;
    for (const auto &p : procs) wall = std::max(wall, p.wall);
    std::cout << " Resource use over " << resource_nr_steps_ << " E-steps (" << (int)std::lround(wall) << " s):" << std::endl;
    for (const auto &l : resrep::summary(procs, mpi))
        std::cout << "  " << l << std::endl;
    if (advice.empty())
        std::cout << "  CPUs and GPUs were well balanced." << std::endl;
    else
    {
        for (const auto &a : advice)
            std::cout << "  - " << a << std::endl;
        std::cout << "  (set RELION_RESOURCE_REPORT=off to silence these notes)" << std::endl;
    }
}

void MlOptimiser::parseKeepFullFilaments(bool is_continue)
{
    if (!is_continue)
    {
        const char *env = getenv("RELION_KEEP_FULL_FILAMENTS");
        std::string v = (env == NULL) ? "" : env;
        for (size_t i = 0; i < v.size(); i++) v[i] = tolower(v[i]);
        if (!v.empty())
            explicit_keep_full_filaments_opt = true;
        do_keep_full_filaments = !(v.empty() || v == "0" || v == "no" || v == "off" || v == "false");
    }
    const bool keep_on = parser.checkOption("--keep_full_filaments", "Assign all segments from the same full filament to the same 3D class (helical Class3D)");
    const bool keep_off = parser.checkOption("--dont_keep_full_filaments", "Do not force all segments of a filament into the same 3D class");
    if (keep_on && keep_off)
        REPORT_ERROR("ERROR: cannot specify both --keep_full_filaments and --dont_keep_full_filaments");
    if (keep_on || keep_off)
        explicit_keep_full_filaments_opt = true;
    if (keep_on) do_keep_full_filaments = true;
    if (keep_off) do_keep_full_filaments = false;
}

void MlOptimiser::parseHelicalContextOptions(bool is_continue)
{
    const bool ctx_on = parser.checkOption("--helical_context", "Use the other segments of each filament as a prior on the class of a segment (helical 2D classification)");
    const bool ctx_off = parser.checkOption("--dont_helical_context", "Disable the filament context prior in helical 2D classification");
    const bool context_just_enabled = (is_continue && !do_helical_context && ctx_on && !ctx_off);
    explicit_helical_context_opt = (ctx_on || ctx_off);
    if (!is_continue)
        do_helical_context = ctx_on && !ctx_off;
    else
    {
        if (ctx_on) do_helical_context = true;
        if (ctx_off) do_helical_context = false;
    }

    const std::string s_start = parser.getOption("--helical_context_start", "First iteration that uses the filament context prior", is_continue ? "OLD" : "4");
    if (!is_continue || s_start != "OLD")
        helical_context_start_iter = textToInteger(s_start);

    const std::string s_temper = parser.getOption("--helical_context_temper", "Factor on the class log-likelihoods in the filament chain (-1: auto)", is_continue ? "OLD" : "-1");
    if (!is_continue || s_temper != "OLD")
        helical_context.temper = textToFloat(s_temper);

    const std::string s_excl = parser.getOption("--helical_context_exclude", "The prior of a segment comes from segments at least this far away (A, default: leave-one-out)", is_continue ? "OLD" : "-1");
    if (!is_continue || s_excl != "OLD")
        helical_context.exclude_angst = textToFloat(s_excl);

    const std::string s_types = parser.getOption("--helical_context_types", "Number of helical types in the filament context (one more if there are junk filaments)", is_continue ? "OLD" : "2");
    if (!is_continue)
    {
        helical_context.nr_types = textToInteger(s_types);
        helical_context_types_min = helical_context.nr_types;
    }
    else if (s_types != "OLD")
    {
        const int new_tmin = textToInteger(s_types);
        if (new_tmin != helical_context_types_min)
        {
            helical_context_types_min = new_tmin;
            helical_context.nr_types = new_tmin;
            helical_context_types_selected = false;
        }
    }

    const std::string s_tmax = parser.getOption("--helical_context_types_max", "Choose the number of types between --helical_context_types and this by held-out log-likelihood of filaments (once, in the iteration before the prior is first used)", is_continue ? "OLD" : "10");
    if (!is_continue)
    {
        helical_context_types_max = textToInteger(s_tmax);
    }
    else if (s_tmax != "OLD")
    {
        const int new_tmax = textToInteger(s_tmax);
        if (new_tmax != helical_context_types_max)
        {
            helical_context_types_max = new_tmax;
            helical_context_types_selected = false;
            if (helical_context_types_max > 0 && helical_context.nr_types > helical_context_types_max)
                helical_context.nr_types = helical_context_types_min;
        }
    }

    const std::string s_tol = parser.getOption("--helical_context_types_tol", "With --helical_context_types_max: use the fewest types whose held-out log-likelihood per segment is within this of the best", is_continue ? "OLD" : "0.01");
    if (!is_continue || s_tol != "OLD")
        helical_context_types_tol = textToFloat(s_tol);
    const std::string s_agree = parser.getOption("--helical_context_types_agree", "With --helical_context_types_max: use the most types whose segment types, learnt from three separate thirds of the filaments, agree to at least this (adjusted Rand index; none does: the best agreement); 0: by log-likelihood (--helical_context_types_tol)", is_continue ? "OLD" : "0.75");
    if (!is_continue || s_agree != "OLD")
        helical_context_types_agree = textToFloat(s_agree);
    const std::string s_every = parser.getOption("--helical_context_types_every", "With --helical_context_types_max: choose the number of types again every this many iterations (one fewer to two more than now)", is_continue ? "OLD" : "5");
    if (!is_continue || s_every != "OLD")
        helical_context_types_every = textToInteger(s_every);
    helical_context.nr_bw_iter = textToInteger(parser.getOption("--helical_context_bw_iter", "Baum-Welch iterations of the filament chain per iteration", "3"));
    const bool warm_on = parser.checkOption("--helical_context_warm", "Continue the filament chain model from the last iteration (default: start again from the current classes)");
    const bool warm_off = parser.checkOption("--dont_helical_context_warm", "Start the filament chain model again from the current classes each iteration");
    if (warm_on && warm_off)
        REPORT_ERROR("ERROR: specify at most one of --helical_context_warm and --dont_helical_context_warm");
    if (!is_continue)
        helical_context_warm = warm_on && !warm_off;
    else if (warm_on)
        helical_context_warm = true;
    else if (warm_off)
        helical_context_warm = false;
    helical_context.use_polarity_order = parser.checkOption("--helical_context_polarity_order", "With --helical_polarity: run the class chain of filaments with flipped polarity backwards");
    const bool hier_on = parser.checkOption("--helical_context_hierarchical", "Use recursive hierarchical tree splitting + twist-rate refinement on the final iteration when selecting helical types");
    const bool hier_off = parser.checkOption("--dont_helical_context_hierarchical", "Disable hierarchical tree splitting and use flat mixture selection only");
    if (hier_on && hier_off)
        REPORT_ERROR("ERROR: cannot specify both --helical_context_hierarchical and --dont_helical_context_hierarchical");
    if (!is_continue)
        do_helical_context_hierarchical = !isEnvFlagOff("RELION_HELICAL_HIERARCHICAL");
    if (hier_on) do_helical_context_hierarchical = true;
    if (hier_off) do_helical_context_hierarchical = false;
    helical_context_class_min_frac = textToFloat(parser.getOption("--helical_context_class_min_frac", "Files per helical type: include a class if at least this fraction of its segments is of the type", "0.1"));
    helical_context_class_min_segs = textToInteger(parser.getOption("--helical_context_class_min_segs", "Files per helical type: ... and at least this many of its segments", "20"));
    {
        const bool opt_smooth = parser.checkOption("--helical_track_smooth", "Smooth picked filament centerlines and psi tangents along each filament (default with --helical_context or 3D --helix with --filament_context)");
        explicit_helical_track_smooth_opt = opt_smooth;
        do_helical_track_smooth_off = parser.checkOption("--dont_helical_track_smooth", "Disable filament centerline and tangent smoothing");
        const std::string s_track_sigma = parser.getOption("--helical_track_sigma_A", "Transverse offset prior sigma (A) around smoothed filament centerline in 2D classification (from iteration 3; 3D track smoothing updates psi priors only)", is_continue ? "OLD" : "3.5");
        if (!is_continue || s_track_sigma != "OLD")
            helical_track_sigma_A = textToFloat(s_track_sigma);
        const bool env_ts_off = isEnvFlagOff("RELION_HELICAL_TRACK_SMOOTH");
        if (!is_continue)
        {
            const bool default_3d_on = (do_helical_refine && mymodel.nr_classes > 1 && filctx_opt.mode != filctx::OFF);
            do_helical_track_smooth = !do_helical_track_smooth_off && (opt_smooth || ((do_helical_context || default_3d_on) && !env_ts_off));
        }
        else if (do_helical_track_smooth_off)
            do_helical_track_smooth = false;
        else if (opt_smooth || (context_just_enabled && !env_ts_off))
            do_helical_track_smooth = true;
    }
    const bool opt_pol = parser.checkOption("--helical_polarity", "All segments of a filament have the same polarity (helical classification)");
    do_helical_polarity_off = parser.checkOption("--dont_helical_polarity", "Disable automatic filament polarity prior with helical context");
    if (!is_continue)
        do_helical_polarity = opt_pol && !do_helical_polarity_off;
    else
    {
        if (opt_pol) do_helical_polarity = true;
        if (do_helical_polarity_off) do_helical_polarity = false;
    }
    const std::string s_pol_start = parser.getOption("--helical_polarity_start", "First iteration that uses the filament polarity prior", is_continue ? "OLD" : "3");
    if (!is_continue || s_pol_start != "OLD")
        helical_polarity_start_iter = textToInteger(s_pol_start);
    helical_context.pol_switch = textToFloat(parser.getOption("--helical_polarity_switch", "Probability per segment step that the polarity changes along a filament (picking errors)", "1e-4"));
    helical_context.pol_temper = textToFloat(parser.getOption("--helical_polarity_temper", "Factor on the polarity log-likelihood ratios of the segments (default: segment step / particle diameter)", "-1"));
    helical_context.pol_exclude_angst = textToFloat(parser.getOption("--helical_polarity_exclude", "The polarity prior of a segment comes from segments at least this far away (A, default: half the particle diameter)", "-1"));
}

void MlOptimiser::parseFilamentContext()
{
    filctx_opt = filctx::optionsFromEnvironment();
    const char *env_fc = getenv("RELION_FILAMENT_CONTEXT");
    std::string mode = parser.getOption("--filament_context", "Use the other segments of a filament as a prior on a segment's class: off, chain (Markov chain along the filament) or filament (one class distribution per filament). Default: RELION_FILAMENT_CONTEXT, else filament for fresh helical Class3D or off", "");
    if (env_fc && env_fc[0])
        explicit_filament_context_opt = true;
    if (!mode.empty())
    {
        filctx_opt.mode = filctx::modeFromString(mode, "--filament_context");
        explicit_filament_context_opt = true;
    }
    std::string temper = parser.getOption("--filament_temper", "Filament context: power on the segment likelihoods (<= 0: segment step / box length). Default: RELION_FILAMENT_TEMPER", "");
    if (!temper.empty())
        filctx_opt.temper = textToFloat(temper);
    std::string gap = parser.getOption("--filament_gap", "Filament context: leave out segments closer than this many steps (>= 1). Default: RELION_FILAMENT_GAP, else 1", "");
    if (!gap.empty())
    {
        if (textToInteger(gap) < 1)
            REPORT_ERROR("ERROR: --filament_gap should be at least 1.");
        filctx_opt.gap = textToInteger(gap);
    }
    std::string flr = parser.getOption("--filament_floor", "Filament context: fraction of the global class distribution mixed into the prior (0-1). Default: RELION_FILAMENT_FLOOR, else 0.02", "");
    if (!flr.empty())
    {
        double f = textToFloat(flr);
        if (f < 0. || f > 1.)
            REPORT_ERROR("ERROR: --filament_floor should be between 0 and 1.");
        filctx_opt.floor = f;
    }
    std::string alpha = parser.getOption("--filament_alpha", "Filament context, filament mode: weight of the global class distribution. Default: RELION_FILAMENT_ALPHA, else 1", "");
    if (!alpha.empty())
        filctx_opt.alpha = textToFloat(alpha);
    std::string clip = parser.getOption("--filament_clip", "Filament context: Huber clamp (nats before temper) on per-segment log-likelihood contrast (<= 0: off). Default: RELION_FILAMENT_CLIP, else 12", "");
    if (!clip.empty())
        filctx_opt.clip = textToFloat(clip);
    std::string excl = parser.getOption("--filament_exclude", "Filament context: physical leave-out radius along track (A; <= 0: step gap only). Default: RELION_FILAMENT_EXCLUDE", "");
    if (!excl.empty())
        filctx_opt.exclude_angst = textToFloat(excl);
    std::string st = parser.getOption("--filament_start", "Filament context: first iteration after which filament priors are active (>= 1). Default: RELION_FILAMENT_START, else 1", "");
    if (!st.empty())
    {
        if (textToInteger(st) < 1)
            REPORT_ERROR("ERROR: --filament_start should be at least 1.");
        filctx_opt.start_iter = textToInteger(st);
    }
    std::string pw = parser.getOption("--filament_phase_weight", "Filament context: weight on 3D helical azimuthal phase coherence along each filament (<= 0: off). Default: RELION_FILAMENT_PHASE_WEIGHT, else 1", "");
    if (!pw.empty())
        filctx_opt.phase_weight = textToFloat(pw);
}

void MlOptimiser::parseHelicalTiltWeight(bool is_continue)
{
    const std::string s_tw = parser.getOption("--helical_tilt_weight_sigma", "Down-weight orientations with a tilt away from 90 degrees in the reconstruction (not in the alignment) by a Gaussian of this sigma (in degrees; <= 0: off)", is_continue ? "OLD" : "-1");
    if (!is_continue || s_tw != "OLD")
        helical_tilt_weight_sigma = textToFloat(s_tw);
}

void MlOptimiser::parseHelicalEndWeight()
{
    helical_end_weight = textToFloat(parser.getOption("--helical_end_weight", "Weight in the reconstruction (not in the alignment) of helical segments whose box reaches beyond the start or end of their filament, from rlnHelicalTrackLengthAngst and rlnHelicalFilamentLengthAngst (1: off; 0: leave them out of the reconstruction)", "1"));
}

void MlOptimiser::initialiseHelicalEndWeight()
{
    helical_end_segment.clear();
    if (helical_end_weight == 1.)
        return;
    if (helical_end_weight < 0. || helical_end_weight > 1.)
        REPORT_ERROR("ERROR: --helical_end_weight should be between 0 and 1.");
    if (mydata.is_tomo || mymodel.nr_bodies > 1)
        REPORT_ERROR("ERROR: --helical_end_weight is for helical segments in 2D classification, 3D classification and 3D refinement (not for subtomograms or multi-body refinement).");

    const MetaDataTable &MD = mydata.MDimg;
    if (!MD.containsLabel(EMDL_PARTICLE_HELICAL_TRACK_LENGTH_ANGSTROM) || !MD.containsLabel(EMDL_PARTICLE_HELICAL_FILAMENT_LENGTH_ANGSTROM))
        REPORT_ERROR("ERROR: --helical_end_weight needs rlnHelicalTrackLengthAngst and rlnHelicalFilamentLengthAngst in the particle STAR file. Re-extract the segments to get rlnHelicalFilamentLengthAngst.");
    const long int nr_parts = mydata.numberOfParticles();
    if (MD.numberOfObjects() != nr_parts)
        REPORT_ERROR("BUG: --helical_end_weight: the particle table does not have one row per particle.");

    // A segment's box covers [track - box/2, track + box/2] along its filament, which runs from 0 to its
    // length (track 0 is the start of a filament picked by its start and end, or its first segment otherwise).
    // Allow half a pixel for rounding
    helical_end_segment.assign(nr_parts, false);
    long int nr_end = 0;
    for (long int part_id = 0; part_id < nr_parts; part_id++)
    {
        const int optics_group = mydata.getOpticsGroup(part_id);
        const RFLOAT angpix = mydata.getOpticsPixelSize(optics_group);
        const RFLOAT half_box = 0.5 * mydata.getOpticsImageSizeX(optics_group) * angpix;
        const RFLOAT tolerance = 0.5 * angpix;
        RFLOAT track, length;
        MD.getValue(EMDL_PARTICLE_HELICAL_TRACK_LENGTH_ANGSTROM, track, part_id);
        MD.getValue(EMDL_PARTICLE_HELICAL_FILAMENT_LENGTH_ANGSTROM, length, part_id);
        if (track - half_box < -tolerance || track + half_box > length + tolerance)
        {
            helical_end_segment[part_id] = true;
            nr_end++;
        }
    }

    if (verb > 0)
        std::cout << " Helical end segments: " << nr_end << " of " << nr_parts
                  << " segments reach beyond an end of their filament; their weight in the reconstruction is "
                  << helical_end_weight << std::endl;
}

void MlOptimiser::initialiseFilamentContext()
{
    const bool want_ctx = (filctx_opt.mode != filctx::OFF);
    const bool want_keep = (do_keep_full_filaments && mymodel.nr_classes > 1 && mymodel.nr_bodies == 1 && !mydata.is_tomo);
    if (!want_ctx && !want_keep)
        return;
    if (want_ctx && (mymodel.nr_classes < 2 || mymodel.nr_bodies > 1 || mydata.is_tomo))
        REPORT_ERROR("ERROR: filament context is for 2D or 3D classification of helical segments (several classes, no multi-body or tomography).");

    double step = -1.;
    filctx_filaments = filctx::groupFilamentsWithTracks(mydata.MDimg, step, filctx_tracks);
    filctx_step = step;
    if (want_ctx && filctx_filaments.empty())
        REPORT_ERROR("ERROR: filament context needs rlnHelicalTubeID (and rlnMicrographName) in the particle STAR file.");
    if (filctx_filaments.empty())
        return;

    long int nr_in_filaments = 0;
    for (const auto &f : filctx_filaments) nr_in_filaments += f.size();

    const bool step_in_angstrom = mydata.MDimg.containsLabel(EMDL_PARTICLE_HELICAL_TRACK_LENGTH_ANGSTROM);
    const RFLOAT box_length = mymodel.ori_size * mymodel.pixel_size;
    const RFLOAT eff_box = (mymodel.ref_dim == 3 && do_helical_refine && helical_z_percentage > 0.)
                           ? box_length * std::max((RFLOAT)0.35, helical_z_percentage)
                           : ((particle_diameter > 0. && particle_diameter < box_length) ? particle_diameter : box_length);
    if (filctx_opt.temper > 0.)
        filctx_temper = filctx_opt.temper;
    else if (step > 0. && step_in_angstrom && eff_box > 0.)
        filctx_temper = std::min(1., step / eff_box);
    else if (want_ctx)
        REPORT_ERROR("ERROR: filament context cannot work out the distance between segments (no rlnHelicalTrackLengthAngst); set --filament_temper (or RELION_FILAMENT_TEMPER).");
    else
        filctx_temper = 0.25;

    if (want_ctx && verb > 0)
        std::cout << " Filament context: " << filctx::modeName(filctx_opt.mode) << ", " << filctx_filaments.size()
                  << " filaments holding " << nr_in_filaments << " of " << mydata.numberOfParticles() << " segments"
                  << ", likelihood power " << filctx_temper << ", gap " << filctx_opt.gap
                  << ", floor " << filctx_opt.floor
                  << (filctx_opt.clip > 0. ? (", clip " + floatToString(filctx_opt.clip)) : "")
                  << (filctx_opt.exclude_angst > 0. ? (", exclude " + floatToString(filctx_opt.exclude_angst) + " A") : "")
                  << (filctx_opt.start_iter > 1 ? (", start " + integerToString(filctx_opt.start_iter)) : "")
                  << (filctx_opt.phase_weight > 0. && do_helical_refine && mymodel.ref_dim == 3 ? (", phase_weight " + floatToString(filctx_opt.phase_weight)) : "")
                  << std::endl;
}

void MlOptimiser::storeFilamentLoglik(long int part_id, const MultidimArray<RFLOAT> &Mdiff2, long int per_class, RFLOAT min_diff2)
{
    if (part_id >= 0 && part_id < (long int)filctx_visited.size())
        filctx_visited[part_id] = 1;
    const int K = mymodel.nr_classes;
    float *row = &filctx_loglik[(size_t)part_id * K];
    if (isFilamentSeedIter())
    {
        for (int k = 0; k < K; k++) row[k] = 0.f;
        return;
    }
    for (int k = 0; k < K; k++)
    {
        RFLOAT best = LARGE_NUMBER;
        const long int start = (long int)k * per_class;
        for (long int i = start; i < start + per_class && i < XSIZE(Mdiff2); i++)
        {
            const RFLOAT d = DIRECT_A1D_ELEM(Mdiff2, i);
            if (d != -999. && d < best) best = d;
        }
        // relative to the best class, so a row of zeros only ever means "not computed"
        row[k] = (best < LARGE_NUMBER) ? (float)(min_diff2 - best) : -1e30f;
    }
}

void MlOptimiser::storeFilamentPosterior(long int part_id, const std::vector<RFLOAT> &class_post, long int metadata_offset)
{
    if (!needFilamentLoglik() || filctx_loglik.empty() || mydata.numberOfImagesInParticle(part_id) != 1)
        return;
    const int K = mymodel.nr_classes;
    if (part_id < 0 || (size_t)(part_id + 1) * K > filctx_loglik.size())
        return;
    if (part_id < (long int)filctx_visited.size())
        filctx_visited[part_id] = 1;

    float *row = &filctx_loglik[(size_t)part_id * K];
    const bool is_seed_iter = isFilamentSeedIter();
    if (is_seed_iter)
    {
        for (int k = 0; k < K; k++) row[k] = 0.f;
        return;
    }

    const bool prior_includes_class = (do_skip_align || do_skip_rotate || mymodel.orientational_prior_mode == NOPRIOR);
    std::vector<double> used_v(K, 0.);
    for (int k = 0; k < K; k++)
    {
        if (mymodel.pdf_class[k] <= 0.) continue;
        double u = (double)filamentClassFactor(part_id, k) *
                   (double)sharedRefSeedFactor(part_id, k) *
                   (double)helicalContextPrior(part_id, k) *
                   (double)helical2dClassFactor(part_id, k);
        if (prior_includes_class)
            u *= (double)mymodel.pdf_class[k];
        used_v[k] = u;
    }

    static const bool force_marginal = []() {
        const char *e = std::getenv("RELION_FILAMENT_SCORE");
        return e != NULL && std::string(e) == "marginal";
    }();
    std::vector<double> ll(K, -1e30);

    // For 3D helical alignment, score each class by its best-pose weight (profile likelihood) rather than
    // rot-marginalized class_post, avoiding phase-volume bias toward low-twist cylinders at low resolution.
    if (!force_marginal && mymodel.ref_dim == 3 && do_helical_refine && needPerClassMetadata() &&
        metadata_offset >= 0 && metadata_offset < (long int)YSIZE(exp_metadata))
    {
        const int col0 = METADATA_LINE_LENGTH_BEFORE_BODIES + mymodel.nr_bodies * METADATA_NR_BODY_PARAMS;
        double mx = -1e30;
        std::vector<char> has_bw(K, 0);
        bool any_bw = false;
        for (int k = 0; k < K; k++)
        {
            if (used_v[k] <= 0.) continue;
            const RFLOAT bw = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, col0 + k * METADATA_NR_CLASS_PARAMS + 6);
            if (bw > 0.)
            {
                ll[k] = std::log((double)bw / used_v[k]);
                if (ll[k] > mx) mx = ll[k];
                has_bw[k] = 1;
                any_bw = true;
            }
        }
        if (any_bw)
        {
            const double floor_pen = std::max(10., (double)(filctx_opt.clip > 0. ? filctx_opt.clip : 12.));
            for (int k = 0; k < K; k++)
            {
                if (mymodel.pdf_class[k] <= 0.)
                    row[k] = -1e30f;
                else
                {
                    const double v = has_bw[k] ? ll[k] : (mx - floor_pen);
                    row[k] = (float)(v - mx);
                }
            }
            return;
        }
    }

    double mx = -1e30;
    bool any = false;
    for (int k = 0; k < K; k++)
    {
        if (used_v[k] <= 0.) continue;
        const double p = std::max((double)class_post[k], 1e-30);
        ll[k] = std::log(p / used_v[k]);
        if (ll[k] > mx) mx = ll[k];
        any = true;
    }
    if (!any)
    {
        for (int k = 0; k < K; k++) row[k] = 0.f;
        return;
    }
    for (int k = 0; k < K; k++)
        row[k] = (mymodel.pdf_class[k] > 0.) ? (float)(ll[k] - mx) : -1e30f;
}

void MlOptimiser::updateFilamentContext()
{
    if (filctx_opt.mode == filctx::OFF || filctx_loglik.empty())
        return;
    const int K = mymodel.nr_classes;
    filctx_phase_bonus.clear();
    const bool is_seed_iter = isFilamentSeedIter();
    if (iter + 1 < filctx_opt.start_iter || is_seed_iter)
    {
        filctx_logprior.clear();
        return;
    }

    const bool prior_includes_class = (do_skip_align || do_skip_rotate || mymodel.orientational_prior_mode == NOPRIOR);
    std::vector<double> pi(K, 0.);
    if (prior_includes_class)
    {
        double s = 0.;
        for (int k = 0; k < K; k++) s += pi[k] = std::max((RFLOAT)0., mymodel.pdf_class[k]);
        for (int k = 0; k < K; k++) pi[k] = (s > 0.) ? pi[k] / s : 1. / K;
    }
    else
    {
        int n_act = 0;
        for (int k = 0; k < K; k++) if (mymodel.pdf_class[k] > 0.) n_act++;
        for (int k = 0; k < K; k++)
            pi[k] = (mymodel.pdf_class[k] > 0. && n_act > 0) ? (1. / n_act) : (n_act == 0 ? 1. / K : 0.);
    }

    const int first_ml_multi = do_generate_seeds ? (do_firstiter_cc ? 3 : 2) : (do_firstiter_cc ? 2 : 1);
    double ramp = 1.;
    if (first_ml_multi > 1)
    {
        if (iter == first_ml_multi) ramp = 0.50;
        else if (iter == first_ml_multi + 1) ramp = 0.80;
    }
    if (coarse_early && mymodel.ref_dim == 3 && !do_auto_refine && !do_auto_sampling && !do_grad &&
        !allow_coarser_samplings && !do_skip_align && !do_skip_rotate && sampling.healpix_order_ori >= 2 &&
        (iter + 1) <= nr_iter - coarse_early_final_iters)
    {
        ramp = std::min(ramp, 0.55);
    }

    if (!is_seed_iter && mymodel.ref_dim == 3 && do_helical_refine && !ignore_helical_symmetry &&
        !do_skip_align && !do_skip_rotate && filctx_opt.phase_weight > 0. &&
        mymodel.current_resolution > 0. && 1. / mymodel.current_resolution <= 16. &&
        !filctx_tracks.empty() && exp_per_class_metadata_.getSize() > 0 && mydata.numberOfParticles() > 0)
    {
        const long int nr_parts = mydata.numberOfParticles();
        std::vector<filctx::ClassHelixParams> hparams(K);
        SymList SL;
        for (int k = 0; k < K; k++)
        {
            hparams[k].twist_deg = (k < (int)mymodel.helical_twist.size()) ? mymodel.helical_twist[k] : 0.;
            hparams[k].rise_angst = (k < (int)mymodel.helical_rise.size()) ? mymodel.helical_rise[k] : 0.;
            std::string sym_name = (!mymodel.class_settings.sym.empty() && k < (int)mymodel.class_settings.sym.size() &&
                                    !mymodel.class_settings.sym[k].empty()) ? mymodel.class_settings.sym[k] : std::string(sampling.fn_sym);
            int pgGroup = pg_CI, pgOrder = 1;
            int cn = 1;
            if (!sym_name.empty() && SL.isSymmetryGroup(sym_name, pgGroup, pgOrder))
            {
                if (pgGroup == pg_CN || pgGroup == pg_CNV || pgGroup == pg_CNH ||
                    pgGroup == pg_DN || pgGroup == pg_DNV || pgGroup == pg_DNH)
                    cn = std::max(1, pgOrder);
            }
            hparams[k].sym_order = cn * std::max(1, helical_nstart);
        }
        std::vector<double> rot_v((size_t)nr_parts * K, 0.), psi_v((size_t)nr_parts * K, 0.),
                            dx_v((size_t)nr_parts * K, 0.), dy_v((size_t)nr_parts * K, 0.),
                            psi_prior_v(nr_parts, 999.);
        std::vector<char> valid_v((size_t)nr_parts * K, 0);
        const bool has_pp = mydata.MDimg.containsLabel(EMDL_ORIENT_PSI_PRIOR);
        for (long int p = 0; p < nr_parts; p++)
        {
            const RFLOAT px = mydata.getImagePixelSize(p);
            if (has_pp) mydata.MDimg.getValue(EMDL_ORIENT_PSI_PRIOR, psi_prior_v[p], p);
            for (int k = 0; k < K; k++)
            {
                const int base = k * METADATA_NR_CLASS_PARAMS;
                const RFLOAT bw = DIRECT_A2D_ELEM(exp_per_class_metadata_, p, base + 6);
                if (bw == 0.) continue;
                const size_t pk = (size_t)p * K + k;
                rot_v[pk] = DIRECT_A2D_ELEM(exp_per_class_metadata_, p, base + 0);
                psi_v[pk] = DIRECT_A2D_ELEM(exp_per_class_metadata_, p, base + 2);
                dx_v[pk] = DIRECT_A2D_ELEM(exp_per_class_metadata_, p, base + 3) * px;
                dy_v[pk] = DIRECT_A2D_ELEM(exp_per_class_metadata_, p, base + 4) * px;
                valid_v[pk] = 1;
            }
        }
        filctx::computeHelicalPhaseBonus(filctx_filaments, filctx_tracks, nr_parts, K,
                                         rot_v, psi_v, dx_v, dy_v, valid_v, psi_prior_v,
                                         hparams, filctx_opt.gap, filctx_opt.exclude_angst,
                                         0.5 * filctx_opt.phase_weight * ramp, filctx_phase_bonus);
    }

    const float *extra_phase = (!filctx_phase_bonus.empty()) ? &filctx_phase_bonus[0] : NULL;
    if (extra_phase != NULL)
        filctx::computePriors(filctx_filaments, filctx_tracks, filctx_step, filctx_loglik, K, pi,
                              filctx_opt, filctx_temper * ramp, filctx_T, filctx_logprior, &filctx_phase_bonus);
    else
        filctx::computePriors(filctx_filaments, filctx_tracks, filctx_step, filctx_loglik, K, pi,
                              filctx_opt, filctx_temper * ramp, filctx_T, filctx_logprior, NULL);

    if (subset_size < 0 && !is_seed_iter && !filctx_visited.empty())
    {
        long int nr_unscored = 0;
        for (unsigned char v : filctx_visited)
            if (!v) nr_unscored++;
        if (verb > 0 && nr_unscored > 0)
            std::cout << " Filament context: WARNING " << nr_unscored << " of " << filctx_visited.size() << " segments have no class scores" << std::endl;
    }

    if (verb > 0 && filctx_opt.mode == filctx::CHAIN)
    {
        double stay = 0.;
        for (int k = 0; k < K; k++) stay += pi[k] * filctx_T[(size_t)k * K + k];
        std::cout << " Filament context: probability that the next segment keeps its class = " << stay << std::endl;
        FileName fn_t = fn_out + "_it" + integerToString(iter, 3) + "_filament_transitions.txt";
        std::ofstream fh(fn_t.c_str());
        for (int j = 0; j < K; j++)
        {
            for (int k = 0; k < K; k++)
                fh << (k ? " " : "") << filctx_T[(size_t)j * K + k];
            fh << "\n";
        }
    }
}

void MlOptimiser::initialiseHelical3DContext()
{
    if (do_helical_context)
        REPORT_ERROR("ERROR: --helical_context is for 2D classification; for 3D helical classification use --filament_context");
    if (!do_helical_refine || mydata.is_tomo || mymodel.nr_bodies > 1 || mymodel.ref_dim != 3)
    {
        do_helical_track_smooth = false;
        do_helical_polarity = false;
        return;
    }
    if (do_auto_refine || mymodel.nr_classes <= 1)
    {
        if (do_helical_polarity) do_helical_polarity = false;
        return;
    }

    const long int nr_parts = mydata.numberOfParticles();
    const MetaDataTable &MD = mydata.MDimg;
    const bool has_tla = MD.containsLabel(EMDL_PARTICLE_HELICAL_TUBE_ID) &&
                         MD.containsLabel(EMDL_PARTICLE_HELICAL_TRACK_LENGTH_ANGSTROM);
    const bool has_coords = has_tla && MD.containsLabel(EMDL_IMAGE_COORD_X) &&
                            MD.containsLabel(EMDL_IMAGE_COORD_Y) &&
                            MD.containsLabel(EMDL_ORIENT_PSI_PRIOR);

    if (filctx_filaments.empty() && has_tla)
        filctx_filaments = filctx::groupFilamentsWithTracks(MD, filctx_step, filctx_tracks);

    bool has_multi = false;
    for (const auto &f : filctx_filaments)
        if (f.size() > 1) { has_multi = true; break; }

    if (!has_tla || !has_multi || filctx_step <= 0.)
    {
        do_helical_track_smooth = false;
        do_helical_polarity = false;
        return;
    }
    if (!has_coords)
        do_helical_track_smooth = false;

    const bool unimodal_local_searches = do_auto_sampling ||
        (mymodel.orientational_prior_mode == PRIOR_ROTTILT_PSI &&
         mymodel.sigma2_rot > 0. && mymodel.sigma2_tilt > 0. && mymodel.sigma2_psi > 0.);
    const bool can_pol_3d = !unimodal_local_searches && !do_skip_align && !do_skip_rotate &&
                            mymodel.sigma2_psi > 0. && mymodel.orientational_prior_mode != NOPRIOR &&
                            MD.containsLabel(EMDL_ORIENT_PSI_PRIOR) &&
                            MD.containsLabel(EMDL_ORIENT_PSI_PRIOR_FLIP_RATIO);
    if (!do_helical_polarity && !do_helical_polarity_off && filctx_opt.mode != filctx::OFF && can_pol_3d)
    {
        const char *env_pol = getenv("RELION_HELICAL_POLARITY");
        const bool env_pol_off = (env_pol && env_pol[0] && (std::string(env_pol) == "0" || std::string(env_pol) == "off"));
        if (!env_pol_off)
            do_helical_polarity = true;
    }
    if (do_helical_polarity && !can_pol_3d)
        do_helical_polarity = false;

    if (!do_helical_track_smooth && !do_helical_polarity)
        return;

    helical_context_rows.resize(nr_parts);
    for (long int part_id = 0; part_id < nr_parts; part_id++)
        helical_context_rows[part_id] = mydata.particles[part_id].id;
    helical_context.verb = verb;
    helical_context.pol_class_weight.assign(mymodel.nr_classes, 1.f);
    if (mymodel.nr_classes >= 2)
    {
        helical_context_types_min = std::max(1, std::min(helical_context_types_min, mymodel.nr_classes));
        if (helical_context_types_max > 0)
            helical_context_types_max = std::max(1, std::min(helical_context_types_max, mymodel.nr_classes));
        helical_context.nr_types = std::max(1, std::min(helical_context.nr_types, mymodel.nr_classes));
    }
    RFLOAT diameter = (particle_diameter > 0.) ? particle_diameter : mymodel.ori_size * mymodel.pixel_size;
    if (helical_tube_outer_diameter > 0.)
        diameter = std::min(diameter, helical_tube_outer_diameter);
    helical_context.initialise(mydata.MDimg, helical_context_rows, mymodel.nr_classes, diameter);

    helical_context.orig_psi_prior.assign(nr_parts, 999.);
    helical3d_orig_flip_ratio_.assign(nr_parts, 0.5);
    for (long int part_id = 0; part_id < nr_parts; part_id++)
    {
        const long int r = helical_context_rows[part_id];
        if (MD.containsLabel(EMDL_ORIENT_PSI_PRIOR))
            MD.getValue(EMDL_ORIENT_PSI_PRIOR, helical_context.orig_psi_prior[part_id], r);
        if (MD.containsLabel(EMDL_ORIENT_PSI_PRIOR_FLIP_RATIO))
            MD.getValue(EMDL_ORIENT_PSI_PRIOR_FLIP_RATIO, helical3d_orig_flip_ratio_[part_id], r);
    }

    if (verb > 0)
        std::cout << " Filament 3D context helpers: track_smooth=" << (do_helical_track_smooth ? "on" : "off")
                  << ", polarity=" << (do_helical_polarity ? "on" : "off") << std::endl;
}

void MlOptimiser::updateHelical3DContextAfterIter()
{
    if (!do_helical_refine || mydata.is_tomo || mymodel.nr_bodies > 1 || mymodel.ref_dim != 3 || do_auto_refine)
        return;
    if (helicalSigmaDistanceAngst() >= 0.)
        return;
    if (do_helical_track_smooth)
    {
        const RFLOAT max_off_A = (offset_range_x > 0.) ? (RFLOAT)offset_range_x
                                 : std::max((RFLOAT)12., (RFLOAT)(1.5 * sampling.offset_range * mymodel.pixel_size));
        helical_context.smoothFilamentTracks(mydata.MDimg, helical_context_rows, mymodel.pixel_size,
                                             max_off_A, iter, &mydata.obsModel.opticsMdt, false);
    }
    if (do_helical_polarity)
        updateHelicalPolarity3D();
}

void MlOptimiser::updateHelicalPolarity3D()
{
    if (!do_helical_polarity || helical_context.pol_members.empty() || helical_context_rows.empty())
        return;
    MetaDataTable &MD = mydata.MDimg;
    if (!MD.containsLabel(EMDL_ORIENT_PSI) || !MD.containsLabel(EMDL_ORIENT_PSI_PRIOR) ||
        !MD.containsLabel(EMDL_ORIENT_PSI_PRIOR_FLIP_RATIO))
        return;

    const long int nr_parts = (long int)helical_context_rows.size();
    const bool has_orig_psi = ((long int)helical_context.orig_psi_prior.size() == nr_parts);
    const bool has_orig_flip = ((long int)helical3d_orig_flip_ratio_.size() == nr_parts);
    const bool has_pmax = MD.containsLabel(EMDL_PARTICLE_PMAX);

    double pmax = 0.50;
    if (iter >= helical_polarity_start_iter + 2)
        pmax = 0.95;
    else if (iter == helical_polarity_start_iter + 1)
        pmax = 0.90;
    else if (iter == helical_polarity_start_iter)
        pmax = 0.80;

    // Gather inputs sequentially from MetaDataTable (race-free)
    std::vector<double> seg_psi(nr_parts, 0.), seg_psi_pr(nr_parts, 0.), seg_pmax(nr_parts, 0.5);
    for (long int idx = 0; idx < nr_parts; idx++)
    {
        const long int r = helical_context_rows[idx];
        RFLOAT v = 0.;
        MD.getValue(EMDL_ORIENT_PSI, v, r); seg_psi[idx] = v;
        MD.getValue(EMDL_ORIENT_PSI_PRIOR, v, r);
        if (has_orig_psi && !do_helical_track_smooth && std::fabs(helical_context.orig_psi_prior[idx]) <= 361.)
        {
            const double op = helical_context.orig_psi_prior[idx];
            if (std::fabs(std::remainder(v - op, 360.)) > 90.)
            {
                v = (RFLOAT)std::remainder(v + 180., 360.);
                MD.setValue(EMDL_ORIENT_PSI_PRIOR, v, r);
            }
        }
        seg_psi_pr[idx] = v;
        if (has_pmax) { MD.getValue(EMDL_PARTICLE_PMAX, v, r); seg_pmax[idx] = v; }
    }

    const int K = std::max(1, mymodel.nr_classes);
    const long int nr_fil = (long int)helical_context.pol_members.size();
    const double step_eff = std::max(1., (double)helical_context.step);
    const double pol_temper = (helical_context.pol_temper > 0.) ? (double)helical_context.pol_temper
                              : (step_eff / std::max(50., (double)helical_context.diameter));
    const double excl_steps_d = (helical_context.pol_exclude_angst > 0.) ? (double)helical_context.pol_exclude_angst / step_eff
                                : std::max(1.0, (0.5 * (double)helical_context.diameter) / step_eff);
    const long int excl_steps = std::max(1L, (long int)std::llround(excl_steps_d));
    const double sw = std::max(1e-6, std::min(0.005, (double)helical_context.pol_switch));
    const double lmax = std::log(pmax / (1. - pmax));
    const double pol_unit = 3.5 * pol_temper;

    auto propagate = [&](double x, long int dsteps) -> double {
        if (dsteps <= 0 || x == 0.) return x;
        double p_sw = 0.5 * (1. - std::pow(1. - 2. * sw, (double)dsteps));
        p_sw = std::max(1e-6, std::min(0.49, p_sw));
        double a1 = std::exp(std::max(-30., std::min(30., x)));
        double q = (a1 * (1. - p_sw) + p_sw) / (a1 * p_sw + (1. - p_sw));
        return std::log(q);
    };

    std::vector<double> out_flip(nr_parts, -1.);
    long int nr_consistent = 0, nr_switches = 0, nr_flipped_total = 0;

    #pragma omp parallel for schedule(dynamic, 16) reduction(+ : nr_consistent, nr_switches, nr_flipped_total)
    for (long int f = 0; f < nr_fil; f++)
    {
        const std::vector<long int> &m = helical_context.pol_members[f];
        const std::vector<long int> &pos = helical_context.pol_pos[f];
        const long int n = (long int)m.size();
        if (n <= 1) continue;

        bool is_unimodal = false;
        if (has_orig_flip)
            for (long int j = 0; j < n; j++)
                if (helical3d_orig_flip_ratio_[m[j]] < 0.) { is_unimodal = true; break; }
        if (is_unimodal) continue;

        std::vector<double> e(n, 0.), a(n, 0.), b(n, 0.);
        for (long int j = 0; j < n; j++)
        {
            const long int idx = m[j];
            const bool flipped = (std::fabs(std::remainder(seg_psi[idx] - seg_psi_pr[idx], 360.)) > 90.);
            const double conf = 0.75 + 0.5 * std::max(0., std::min(1., seg_pmax[idx]));
            e[j] = (flipped ? 1. : -1.) * pol_unit * conf;
        }

        for (long int j = 0; j < n; j++)
            a[j] = e[j] + ((j > 0) ? propagate(a[j - 1], pos[j] - pos[j - 1]) : 0.);
        for (long int j = n - 1; j >= 0; j--)
            b[j] = e[j] + ((j + 1 < n) ? propagate(b[j + 1], pos[j + 1] - pos[j]) : 0.);

        long int jl = -1, jr = 0, sw_f = 0;
        int last = -1;
        for (long int j = 0; j < n; j++)
        {
            const long int idx = m[j];
            const double post_x = a[j] + ((j + 1 < n) ? propagate(b[j + 1], pos[j + 1] - pos[j]) : 0.);
            const int now = (post_x > 0.) ? 1 : 0;
            nr_flipped_total += now;
            if (last >= 0 && now != last) sw_f++;
            last = now;

            while (jl + 1 < n && pos[jl + 1] <= pos[j] - excl_steps) jl++;
            while (jr < n && pos[jr] < pos[j] + excl_steps) jr++;
            double c = 0.;
            if (jl >= 0) c += propagate(a[jl], pos[j] - pos[jl]);
            if (jr < n) c += propagate(b[jr], pos[jr] - pos[j]);
            c = std::max(-lmax, std::min(lmax, c));
            out_flip[idx] = 1. / (1. + std::exp(-c));
        }
        nr_switches += sw_f;
        if (sw_f == 0) nr_consistent++;
    }

    for (long int idx = 0; idx < nr_parts; idx++)
        if (out_flip[idx] >= 0.)
            MD.setValue(EMDL_ORIENT_PSI_PRIOR_FLIP_RATIO, (RFLOAT)out_flip[idx], helical_context_rows[idx]);

    if (verb > 0)
    {
        std::cout << " Filament 3D polarity: " << nr_consistent << " of " << nr_fil
                  << " filaments without polarity switches (" << nr_switches << " switches); "
                  << ROUND(1000. * ((nr_parts > 0) ? (double)nr_flipped_total / nr_parts : 0.)) / 10.
                  << "% opposite to picking direction (max prior " << pmax << ")" << std::endl;
    }
}

void MlOptimiser::enforceFilamentConsistency()
{
    if (!shouldEnforceFilamentConsistencyThisIter())
        return;

    // Save old class assignments before enforcing consistency
    long int nr_parts = mydata.MDimg.numberOfObjects();
    std::vector<int> old_classes(nr_parts);
    for (long int part_id = 0; part_id < nr_parts; part_id++)
        mydata.MDimg.getValue(EMDL_PARTICLE_CLASS, old_classes[part_id], part_id);

    // For iteration > 1 with scored segments, assign each filament using tempered, Huber-clipped
    // log-likelihoods + 3D phase coherence; keep majority voting for iter == 1 or RELION_FILAMENT_VOTE=count.
    const char *vote_env = getenv("RELION_FILAMENT_VOTE");
    const bool force_count = (vote_env != NULL && std::string(vote_env) == "count");
    const bool is_seed_iter = isFilamentSeedIter();
    bool have_scores = false;
    if (!force_count && !is_seed_iter && iter > 1 && !filctx_loglik.empty() && !filctx_filaments.empty())
        for (float v : filctx_loglik)
            if (v != 0.f) { have_scores = true; break; }
    const bool vote_ll = have_scores;
    long int n_changed = 0;
    if (vote_ll)
    {
        const int K = mymodel.nr_classes;
        const bool prior_includes_class = (do_skip_align || do_skip_rotate || mymodel.orientational_prior_mode == NOPRIOR);
        if (getenv("RELION_FILAMENT_VOTE_DUMP"))
        {
            std::ofstream fd((fn_out + "_it" + integerToString(iter, 3) + "_vote_dump.txt").c_str());
            for (size_t f = 0; f < filctx_filaments.size(); f++)
                for (long int p : filctx_filaments[f])
                {
                    fd << f << " " << p << " " << old_classes[p];
                    for (int k = 0; k < K; k++) fd << " " << filctx_loglik[(size_t)p * K + k];
                    fd << "\n";
                }
        }
        const bool use_visited = ((long int)filctx_visited.size() == nr_parts);
        for (const auto &fil : filctx_filaments)
        {
            std::vector<double> sum(K, -1e300), phase_acc(K, 0.);
            for (int k = 0; k < K; k++)
                if (mymodel.pdf_class[k] > 0.)
                    sum[k] = prior_includes_class ? std::log(std::max((RFLOAT)1e-30, mymodel.pdf_class[k])) : 0.;
            int n_eval = 0;
            for (long int p : fil)
            {
                if (use_visited && !filctx_visited[p]) continue;
                n_eval++;
                double mx = -1e300;
                for (int k = 0; k < K; k++)
                    if (mymodel.pdf_class[k] > 0. && (double)filctx_loglik[(size_t)p * K + k] > mx)
                        mx = filctx_loglik[(size_t)p * K + k];
                for (int k = 0; k < K; k++)
                {
                    if (mymodel.pdf_class[k] <= 0.) continue;
                    double d = (double)filctx_loglik[(size_t)p * K + k] - mx;
                    if (filctx_opt.clip > 0. && d < -filctx_opt.clip) d = -filctx_opt.clip;
                    sum[k] += filctx_temper * d;
                    if (!filctx_phase_bonus.empty())
                        phase_acc[k] += filctx_phase_bonus[(size_t)p * K + k];
                }
            }
            if (n_eval == 0) continue;
            for (int k = 0; k < K; k++)
                if (mymodel.pdf_class[k] > 0.)
                    sum[k] += phase_acc[k] / (double)n_eval;
            const int best = 1 + (int)(std::max_element(sum.begin(), sum.end()) - sum.begin());
            for (long int p : fil)
                if (old_classes[p] != best)
                    mydata.MDimg.setValue(EMDL_PARTICLE_CLASS, best, p), n_changed++;
        }
    }
    else
        n_changed = ::enforceFilamentConsistency(mydata.MDimg, mymodel.nr_classes, verb);

    // Short filaments flip between classes from one iteration to the next: give each segment the class
    // it had most often over the last N iterations (ties: the most recent). The class labels do not feed
    // the next E-step, so this only changes the written assignment (and orientations, from the per-class data).
    // shortcut: the history is not saved, so a --continue run starts it afresh
    const char *win_env = getenv("RELION_FILAMENT_VOTE_ITERS");
    const int vote_iters = win_env ? std::max(1, atoi(win_env)) : 1;
    long int n_smoothed = 0;
    if (vote_iters > 1)
    {
        std::vector<int> now(nr_parts);
        for (long int p = 0; p < nr_parts; p++)
            mydata.MDimg.getValue(EMDL_PARTICLE_CLASS, now[p], p);
        filament_class_history_.push_back(now);
        while ((int)filament_class_history_.size() > vote_iters)
            filament_class_history_.pop_front();
        std::vector<int> count(mymodel.nr_classes + 1);
        for (long int p = 0; p < nr_parts; p++)
        {
            std::fill(count.begin(), count.end(), 0);
            int best = now[p];
            for (auto h = filament_class_history_.rbegin(); h != filament_class_history_.rend(); ++h)
                if (++count[(*h)[p]] > count[best])
                    best = (*h)[p];
            if (best != now[p])
                mydata.MDimg.setValue(EMDL_PARTICLE_CLASS, best, p), n_smoothed++;
        }
        n_changed += n_smoothed;
    }

    if (n_changed > 0)
    {
        // Update orientations for particles whose class was changed
        for (long int part_id = 0; part_id < nr_parts; part_id++)
        {
            int new_class;
            mydata.MDimg.getValue(EMDL_PARTICLE_CLASS, new_class, part_id);
            if (new_class != old_classes[part_id])
            {
                int ic = new_class - 1; // 0-indexed class index
                int col_base = ic * METADATA_NR_CLASS_PARAMS;
                RFLOAT best_weight = DIRECT_A2D_ELEM(exp_per_class_metadata_, part_id, col_base + 6);
                if (best_weight != 0.)
                {
                    RFLOAT new_rot   = DIRECT_A2D_ELEM(exp_per_class_metadata_, part_id, col_base + 0);
                    RFLOAT new_tilt  = DIRECT_A2D_ELEM(exp_per_class_metadata_, part_id, col_base + 1);
                    RFLOAT new_psi   = DIRECT_A2D_ELEM(exp_per_class_metadata_, part_id, col_base + 2);
                    RFLOAT new_xoff  = DIRECT_A2D_ELEM(exp_per_class_metadata_, part_id, col_base + 3);
                    RFLOAT new_yoff  = DIRECT_A2D_ELEM(exp_per_class_metadata_, part_id, col_base + 4);

                    if (mymodel.ref_dim > 2)
                    {
                        mydata.MDimg.setValue(EMDL_ORIENT_ROT, new_rot, part_id);
                        mydata.MDimg.setValue(EMDL_ORIENT_TILT, new_tilt, part_id);
                    }
                    mydata.MDimg.setValue(EMDL_ORIENT_PSI, new_psi, part_id);
                    RFLOAT pixel_size = mydata.getImagePixelSize(part_id);
                    mydata.MDimg.setValue(EMDL_ORIENT_ORIGIN_X_ANGSTROM, new_xoff * pixel_size, part_id);
                    mydata.MDimg.setValue(EMDL_ORIENT_ORIGIN_Y_ANGSTROM, new_yoff * pixel_size, part_id);
                    if (mymodel.data_dim == 3 || mydata.is_tomo)
                    {
                        RFLOAT new_zoff = DIRECT_A2D_ELEM(exp_per_class_metadata_, part_id, col_base + 5);
                        mydata.MDimg.setValue(EMDL_ORIENT_ORIGIN_Z_ANGSTROM, new_zoff * pixel_size, part_id);
                    }
                }
            }
        }
    }

    if (verb > 0)
        std::cout << " Enforcing filament consistency: changed " << n_changed
                  << " particles (of " << nr_parts << (vote_ll ? ") to the class with the best summed score of their filament." : ") to match their filament majority.")
                  << std::endl;
    if (verb > 0 && vote_iters > 1)
        std::cout << " Filament classes voted over the last " << filament_class_history_.size() << " of "
                  << vote_iters << " iterations (RELION_FILAMENT_VOTE_ITERS): " << n_smoothed << " particles changed." << std::endl;
}

long int enforceFilamentConsistency(MetaDataTable &MDimg, int nr_classes, int verb)
{
    if (nr_classes <= 1)
        return 0;

    // Check that required labels are present
    if (!MDimg.containsLabel(EMDL_MICROGRAPH_NAME) ||
        !MDimg.containsLabel(EMDL_PARTICLE_HELICAL_TUBE_ID) ||
        !MDimg.containsLabel(EMDL_PARTICLE_CLASS))
    {
        std::cerr << " WARNING: --keep_full_filaments requires rlnMicrographName, rlnHelicalTubeID and rlnClassNumber in the input STAR file. Skipping." << std::endl;
        return 0;
    }

    long int nr_parts = MDimg.numberOfObjects();

    // Map filament key -> (class -> count)
    // filament key = (micrograph_name, tube_id)
    std::map<std::pair<FileName, int>, std::map<int, int> > filament_class_counts;
    std::map<std::pair<FileName, int>, std::vector<long int> > filament_part_ids;

    // First pass: group particles by filament
    for (long int part_id = 0; part_id < nr_parts; part_id++)
    {
        FileName fn_mic;
        int tube_id, iclass;
        MDimg.getValue(EMDL_MICROGRAPH_NAME, fn_mic, part_id);
        if (!MDimg.getValue(EMDL_PARTICLE_HELICAL_TUBE_ID, tube_id, part_id))
            tube_id = 0;
        MDimg.getValue(EMDL_PARTICLE_CLASS, iclass, part_id);

        auto key = std::make_pair(fn_mic, tube_id);
        filament_class_counts[key][iclass]++;
        filament_part_ids[key].push_back(part_id);
    }

    // Second pass: enforce filament consistency
    long int n_changed = 0;
    for (auto &f : filament_part_ids)
    {
        auto &key = f.first;
        auto &part_ids = f.second;

        if (part_ids.size() <= 1)
            continue;

        auto &class_counts = filament_class_counts[key];

        // Find majority class
        int majority_class = 1;
        int max_count = 0;
        for (auto &cc : class_counts)
        {
            if (cc.second > max_count)
            {
                max_count = cc.second;
                majority_class = cc.first;
            }
        }

        // Update all particles in this filament to the majority class
        for (long int part_id : part_ids)
        {
            int current_class;
            MDimg.getValue(EMDL_PARTICLE_CLASS, current_class, part_id);
            if (current_class != majority_class)
            {
                MDimg.setValue(EMDL_PARTICLE_CLASS, majority_class, part_id);
                n_changed++;
            }
        }
    }

    return n_changed;
}

void MlOptimiser::getMetaAndImageDataSubset(long int first_part_id, long int last_part_id, bool do_also_imagedata)
{

    // TODO!!! passing pre-read imagedata does not yet work for 2D stacks of tomo data....
    // Also logic of img_id needs checking below....

    // In case we're reading images here, only open stacks once and then read multiple images
    fImageHandler hFile;
    FileName fn_img, fn_stack, fn_open_stack="";;
    long int dump;

    // Initialise filename strings if not reading imagedata here
    if (!do_also_imagedata)
    {
        exp_fn_img = "";
        exp_fn_ctf = "";
        exp_fn_recimg = "";
    }

    int nr_images = 0;
    for (long int part_id_sorted = first_part_id; part_id_sorted <= last_part_id; part_id_sorted++)
    {
        long int part_id = mydata.sorted_idx[part_id_sorted];
        nr_images += mydata.numberOfImagesInParticle(part_id);
    }
    int nr_class_params = needPerClassMetadata() ? mymodel.nr_classes * METADATA_NR_CLASS_PARAMS : 0;
    exp_metadata.initZeros(last_part_id-first_part_id+1, METADATA_LINE_LENGTH_BEFORE_BODIES + (mymodel.nr_bodies) * METADATA_NR_BODY_PARAMS + nr_class_params);

    // This assumes all images in first_part_id to last_part_id have the same image_size
    // If not, then do_also_imagedata will not work! Also warn during intialiseGeneral!
    int common_image_size = mydata.getOpticsNominalImageSize(mydata.getOpticsGroup(first_part_id));

    if (do_also_imagedata)
    {
        if (mymodel.data_dim == 3 || mydata.is_tomo) REPORT_ERROR("BUG: there should not be do_also_imagedata, i.e !do_parallel_disc_io for STA...");

        if (has_converged && do_use_reconstruct_images)
            exp_imagedata.resize(2*nr_images, common_image_size, common_image_size);
        else
            exp_imagedata.resize(nr_images, common_image_size, common_image_size);
    }

    for (long int part_id_sorted = first_part_id, metadata_offset = 0; part_id_sorted <= last_part_id; part_id_sorted++, metadata_offset++)
    {

        long int part_id = mydata.sorted_idx[part_id_sorted];
        RFLOAT my_pixel_size = mydata.getImagePixelSize(part_id);
        int my_image_size = mydata.getOpticsNominalImageSize(mydata.getOpticsGroup(part_id));

        // Get the image names from the MDimg table
        FileName fn_img="", fn_rec_img="", fn_ctf="";
        bool on_scratch = mydata.getImageNameOnScratch(part_id, fn_img);
        if (!on_scratch)
            fn_img = mydata.particles[part_id].name;

        if (mymodel.data_dim == 3 && do_ctf_correction)
        {
            // Also read the CTF image from disc
            if (!mydata.getImageNameOnScratch(part_id, fn_ctf, true))
            {
                if (!mydata.MDimg.getValue(EMDL_CTF_IMAGE, fn_ctf, part_id))
                    REPORT_ERROR("MlOptimiser::getMetaAndImageDataSubset ERROR: cannot find rlnCtfImage for 3D CTF correction!");
            }
        }
        if (has_converged && do_use_reconstruct_images)
        {
            mydata.MDimg.getValue(EMDL_IMAGE_RECONSTRUCT_NAME, fn_rec_img, part_id);
        }

        if (do_also_imagedata)
        {
            if (my_image_size != common_image_size)
                REPORT_ERROR("ERROR: non-parallel disc I/O is not supported when images with different box sizes are present in the data set.");

            // First read the image from disc or get it from the preread images in the mydata structure
            Image<RFLOAT> img, rec_img;
            if (do_preread_images)
            {
#ifdef TIMING
                timer.tic(TIMING_ESP_READ_PREREAD);
#endif
                img().reshape(mydata.particles[part_id].img);
                FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(mydata.particles[part_id].img)
                {
                    DIRECT_MULTIDIM_ELEM(img(), n) = (RFLOAT)DIRECT_MULTIDIM_ELEM(mydata.particles[part_id].img, n);
                }
#ifdef TIMING
                timer.toc(TIMING_ESP_READ_PREREAD);
#endif
            }
            else
            {
                fn_img.decompose(dump, fn_stack);
                if (fn_stack != fn_open_stack)
                {
                    hFile.openFile(fn_stack, WRITE_READONLY);
                    fn_open_stack = fn_stack;
                }
#ifdef TIMING
                int read_timer;
                if (mydata.cacheMode)
                    read_timer = TIMING_ESP_READ_CACHE;
                else if (!on_scratch)
                    read_timer = TIMING_ESP_READ_ORIGINAL;
                else
                    read_timer = TIMING_ESP_READ_SCRATCH;
                timer.tic(read_timer);
#endif
                img.readFromOpenFile(fn_img, hFile, -1, false);
#ifdef TIMING
                timer.toc(read_timer);
#endif
                img().setXmippOrigin();
            }

            if (XSIZE(img()) != XSIZE(exp_imagedata) || YSIZE(img()) != YSIZE(exp_imagedata) )
            {
                std::cerr << " fn_img= " << fn_img << " XSIZE(img())= " << XSIZE(img()) << " YSIZE(img())= " << YSIZE(img()) << std::endl;
                std::cerr << " while XSIZE(exp_imagedata)= " << XSIZE(exp_imagedata) << " and YSIZE(exp_imagedata)= " << YSIZE(exp_imagedata) << std::endl;
                REPORT_ERROR("MlOptimiser::getMetaAndImageDataSubset ERROR: incorrect image size");
            }

            if (has_converged && do_use_reconstruct_images)
            {
                rec_img.read(fn_rec_img);
                if (XSIZE(rec_img()) != XSIZE(exp_imagedata) || YSIZE(rec_img()) != YSIZE(exp_imagedata) )
                {
                    std::cerr << " fn_rec_img= " << fn_rec_img << " XSIZE(rec_img())= " << XSIZE(rec_img()) << " YSIZE(rec_img())= " << YSIZE(rec_img()) << std::endl;
                    REPORT_ERROR("MlOptimiser::getMetaAndImageDataSubset ERROR: incorrect reconstruct_image size");
                }
            }

            FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY2D(img())
            {
                DIRECT_A3D_ELEM(exp_imagedata, metadata_offset, i, j) = DIRECT_A2D_ELEM(img(), i, j);
            }

            if (has_converged && do_use_reconstruct_images)
            {
                FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY2D(rec_img())
                {
                    DIRECT_A3D_ELEM(exp_imagedata, nr_images + metadata_offset, i, j) = DIRECT_A2D_ELEM(rec_img(), i, j);
                }
            }

        }
        else
        {
            exp_fn_img += fn_img + "\n";
            if (fn_ctf != "")
                exp_fn_ctf += fn_ctf + "\n";
            if (fn_rec_img != "")
                exp_fn_recimg += fn_rec_img + "\n";
        }

        // Now get the metadata

        int iaux;
        mydata.MDimg.getValue(EMDL_ORIENT_ROT,  DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_ROT), part_id);
        mydata.MDimg.getValue(EMDL_ORIENT_TILT, DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_TILT), part_id);
        mydata.MDimg.getValue(EMDL_ORIENT_PSI,  DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_PSI), part_id);
        RFLOAT xoff_A, yoff_A, zoff_A;
        mydata.MDimg.getValue(EMDL_ORIENT_ORIGIN_X_ANGSTROM, xoff_A, part_id);
        mydata.MDimg.getValue(EMDL_ORIENT_ORIGIN_Y_ANGSTROM, yoff_A, part_id);
        DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_XOFF) = xoff_A / my_pixel_size;
        DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_YOFF) = yoff_A / my_pixel_size;
        if (mymodel.data_dim == 3 || mydata.is_tomo)
        {
            mydata.MDimg.getValue(EMDL_ORIENT_ORIGIN_Z_ANGSTROM, zoff_A, part_id);
            DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_ZOFF) = zoff_A / my_pixel_size;
        }

        mydata.MDimg.getValue(EMDL_PARTICLE_CLASS, iaux, part_id);
        DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_CLASS) = (RFLOAT)iaux;
        mydata.MDimg.getValue(EMDL_PARTICLE_DLL,  DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_DLL), part_id);
        mydata.MDimg.getValue(EMDL_PARTICLE_PMAX, DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_PMAX), part_id);

        // 5jul17: we do not need EMDL_PARTICLE_NR_SIGNIFICANT_SAMPLES for calculations. Send randomsubset instead!
        if (do_split_random_halves)
            mydata.MDimg.getValue(EMDL_PARTICLE_RANDOM_SUBSET, iaux, part_id);
        else
            mydata.MDimg.getValue(EMDL_PARTICLE_NR_SIGNIFICANT_SAMPLES, iaux, part_id);
        DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_NR_SIGN) = (RFLOAT)iaux;
        if (!mydata.MDimg.getValue(EMDL_IMAGE_NORM_CORRECTION, DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_NORM), part_id))
            DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_NORM) = 1.;

        // If the priors are NOT set, then set their values to 999.
        if (!mydata.MDimg.getValue(EMDL_ORIENT_ROT_PRIOR,  DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_ROT_PRIOR), part_id))
            DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_ROT_PRIOR) = 999.;
        if (!mydata.MDimg.getValue(EMDL_ORIENT_TILT_PRIOR, DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_TILT_PRIOR), part_id))
            DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_TILT_PRIOR) = 999.;
        if (!mydata.MDimg.getValue(EMDL_ORIENT_PSI_PRIOR,  DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_PSI_PRIOR), part_id))
            DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_PSI_PRIOR) = 999.;
        if (mydata.MDimg.getValue(EMDL_ORIENT_ORIGIN_X_PRIOR_ANGSTROM, xoff_A, part_id))
        {
            DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_XOFF_PRIOR) = xoff_A / my_pixel_size;
        }
        else
        {
            DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_XOFF_PRIOR) = 999.;
        }
        if (mydata.MDimg.getValue(EMDL_ORIENT_ORIGIN_Y_PRIOR_ANGSTROM, yoff_A, part_id))
        {
            DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_YOFF_PRIOR) = yoff_A / my_pixel_size;
        }
        else
        {
            DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_YOFF_PRIOR) = 999.;
        }
        if (mymodel.data_dim == 3 || mydata.is_tomo)
        {
            if (mydata.MDimg.getValue(EMDL_ORIENT_ORIGIN_Z_PRIOR_ANGSTROM, zoff_A, part_id))
            {
                DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_ZOFF_PRIOR) = zoff_A / my_pixel_size;
            }
            else
            {
                DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_ZOFF_PRIOR) = 999.;
            }
        }
        if (!mydata.MDimg.getValue(EMDL_ORIENT_PSI_PRIOR_FLIP_RATIO,  DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_PSI_PRIOR_FLIP_RATIO), part_id))
            DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_PSI_PRIOR_FLIP_RATIO) = 999.;

        // The following per-particle parameters are passed around through metadata
        // Note beamtilt is no longer part of this: it is now in the optics group
        if (do_ctf_correction)
        {
            RFLOAT DeltafU, DeltafV, azimuthal_angle, Bfac, kfac, phase_shift;

            if (!mydata.MDimg.getValue(EMDL_CTF_DEFOCUSU, DeltafU, part_id))
                DeltafU=0;

            if (!mydata.MDimg.getValue(EMDL_CTF_DEFOCUSV, DeltafV, part_id))
                DeltafV=DeltafU;

            if (!mydata.MDimg.getValue(EMDL_CTF_DEFOCUS_ANGLE, azimuthal_angle, part_id))
                azimuthal_angle=0;

            if (!mydata.MDimg.getValue(EMDL_CTF_BFACTOR, Bfac, part_id))
                Bfac=0.;

            if (!mydata.MDimg.getValue(EMDL_CTF_SCALEFACTOR, kfac, part_id))
                kfac=1.;

            if (!mydata.MDimg.getValue(EMDL_CTF_PHASESHIFT, phase_shift, part_id))
                phase_shift=0.;

            DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_CTF_DEFOCUS_U) = DeltafU;
            DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_CTF_DEFOCUS_V) = DeltafV;
            DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_CTF_DEFOCUS_ANGLE) = azimuthal_angle;
            DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_CTF_BFACTOR) = Bfac;
            DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_CTF_KFACTOR) = kfac;
            DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_CTF_PHASE_SHIFT) = phase_shift;

        }

        // For multi-body refinement
        if (mymodel.nr_bodies > 1)
        {
            for (int ibody = 0; ibody < mymodel.nr_bodies; ibody++)
            {
                int icol_rot  = 0 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS;
                int icol_tilt = 1 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS;
                int icol_psi  = 2 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS;
                int icol_xoff = 3 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS;
                int icol_yoff = 4 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS;
                int icol_zoff = 5 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS;
                RFLOAT rot, tilt, psi, xoff, yoff, zoff=0.;
                mydata.MDbodies[ibody].getValue(EMDL_ORIENT_ROT, rot, part_id);
                mydata.MDbodies[ibody].getValue(EMDL_ORIENT_TILT, tilt, part_id);
                mydata.MDbodies[ibody].getValue(EMDL_ORIENT_PSI,  psi, part_id);
                mydata.MDbodies[ibody].getValue(EMDL_ORIENT_ORIGIN_X_ANGSTROM, xoff, part_id);
                mydata.MDbodies[ibody].getValue(EMDL_ORIENT_ORIGIN_Y_ANGSTROM, yoff, part_id);
                if (mymodel.data_dim == 3 || mydata.is_tomo)
                    mydata.MDbodies[ibody].getValue(EMDL_ORIENT_ORIGIN_Z_ANGSTROM, zoff, part_id);
                DIRECT_A2D_ELEM(exp_metadata, metadata_offset, icol_rot)  = rot;
                DIRECT_A2D_ELEM(exp_metadata, metadata_offset, icol_tilt) = tilt;
                DIRECT_A2D_ELEM(exp_metadata, metadata_offset, icol_psi)  = psi;
                DIRECT_A2D_ELEM(exp_metadata, metadata_offset, icol_xoff) = xoff / my_pixel_size;
                DIRECT_A2D_ELEM(exp_metadata, metadata_offset, icol_yoff) = yoff / my_pixel_size;
                DIRECT_A2D_ELEM(exp_metadata, metadata_offset, icol_zoff) = zoff / my_pixel_size;
            }
        }

    } // end for part_id

}

void MlOptimiser::get3DCTFAndMulti(MultidimArray<RFLOAT> &Ictf, MultidimArray<RFLOAT> &Fctf, MultidimArray<RFLOAT> &FstMulti,
                            bool ctf_premultiplied)
{
    // If there is a redundant half, get rid of it
    if (XSIZE(Ictf) == YSIZE(Ictf))
    {
        // Set the CTF-image in Fctf
        Ictf.setXmippOrigin();
        FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM(Fctf)
        {
            // Use negative kp,ip and jp indices, because the origin in the ctf_img lies half a pixel to the right of the actual center....
            DIRECT_A3D_ELEM(Fctf, k, i, j) = A3D_ELEM(Ictf, -kp, -ip, -jp);
        }
    }
    // In case we store a half it may be just CTF or CTF+Multiplicity
    else if (XSIZE(Ictf) == YSIZE(Ictf) / 2 + 1)
    {
        // CTF only. Just window the CTF to the current resolution
        if (ZSIZE(Ictf) == YSIZE(Ictf))
        {
            windowFourierTransform(Ictf, Fctf, YSIZE(Fctf));
        }
        // Subtomo Multiplicity weights included. Read both or solo CTF according to parameters
        else if (ZSIZE(Ictf) == YSIZE(Ictf)*2)
        {
            MultidimArray<RFLOAT> &Mctf = Ictf;
            long int max_r2 = (XSIZE(Mctf) -1) * (XSIZE(Mctf) - 1);
            // We just read the CTF from the file in case we don't apply subtomo correction
            if (do_skip_subtomo_correction && normalised_subtomos)
            {
                FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM(Fctf)
                {
                    // Make sure windowed FT has nothing in the corners, otherwise we end up with an asymmetric FT!
                    if (kp*kp + ip*ip + jp*jp <= max_r2)
                    {
                        FFTW_ELEM(Fctf, kp, ip, jp) = DIRECT_A3D_ELEM(Mctf, ((kp < 0) ? (kp + YSIZE(Mctf)) : (kp)), \
                        ((ip < 0) ? (ip + YSIZE(Mctf)) : (ip)), jp);
                    }
                }
            }
            else if (!ctf_premultiplied)
            {
                REPORT_ERROR("ERROR: subtomo multiplicity correction only applies to ctf_premultiplied data");
            }
            else
            {
                FstMulti.resize(Fctf);

                FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM(Fctf)
                {
                    // Make sure windowed FT has nothing in the corners, otherwise we end up with an asymmetric FT!
                    if (kp*kp + ip*ip + jp*jp <= max_r2)
                    {
                        FFTW_ELEM(Fctf, kp, ip, jp) = DIRECT_A3D_ELEM(Mctf, ((kp < 0) ? (kp + YSIZE(Mctf)) : (kp)), \
                        ((ip < 0) ? (ip + YSIZE(Mctf)) : (ip)), jp);

                        RFLOAT mySTMulti = DIRECT_A3D_ELEM(Mctf, ((kp < 0) ? (kp + ZSIZE(Mctf)) : (kp + YSIZE(Mctf))), \
                        ((ip < 0) ? (ip + YSIZE(Mctf)) : (ip)), jp);

                        // We store the sqrt(Multi) to speed up calculations
                        if (mySTMulti < 0)
                            REPORT_ERROR("MULTIPLICITY volume cannot contain negative values!");
                        // threshold to avoid dividing by small values
                        if (mySTMulti > subtomo_multi_thr)
                            FFTW_ELEM(FstMulti, kp, ip, jp) = mySTMulti;
                    }
                }
            }
        }
            // if Z dimension is neither containing CTF or CTF+MULTI, stop
        else
        {
            REPORT_ERROR("3D CTF volume in FFTW format must cointain CTF or CTF and MULTI concatenated along Z !");
        }
    }
        // if dimensions are neither cubical nor FFTW, stop
    else
    {
        REPORT_ERROR("3D CTF volume must be either cubical or adhere to FFTW format!");
    }

    if (ctf_premultiplied)
    {
        // SHWS 13feb2020: when using CTF-premultiplied on 3D data, Fctf will now contain ctf^2, but make sure they are all positive!!
        if (ctf3d_squared)
        {
            FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Fctf)
            {
                DIRECT_MULTIDIM_ELEM(Fctf, n) = fabs(DIRECT_MULTIDIM_ELEM(Fctf, n));
            }
        }
        else
        {
            FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Fctf)
            {
                DIRECT_MULTIDIM_ELEM(Fctf, n) *= DIRECT_MULTIDIM_ELEM(Fctf, n);
            }
        }
    }
}

void MlOptimiser::applySubtomoCorrection(MultidimArray<Complex > &Fimg, MultidimArray<Complex > &Fimg_nomask,
                                         MultidimArray<RFLOAT> &Fctf, MultidimArray<RFLOAT> &FstMulti)
{
    if (normalised_subtomos)
    {
        FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM(Fimg)
        {
            //SHWS 11may2022: removed sqrt!
            RFLOAT mySTMulti = FFTW_ELEM(FstMulti, kp, ip, jp);
            FFTW_ELEM(Fimg, kp, ip, jp) *= mySTMulti;
            FFTW_ELEM(Fimg_nomask, kp, ip, jp) *= mySTMulti;
            FFTW_ELEM(Fctf, kp, ip, jp) *= mySTMulti;
        }
    }
    else if (!do_skip_subtomo_correction)
    {
        // This is the default for subtomogram averaging in RELION-4.0: just use the sums!
        // SHWS 11may2022: removed all pre-divisions!
        // Just enforce the images are zero when M is zero!
        FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM(Fimg)
        {
            if (FFTW_ELEM(FstMulti, kp, ip, jp) < subtomo_multi_thr)
            {
                FFTW_ELEM(Fimg, kp, ip, jp) = 0.;
                FFTW_ELEM(Fimg_nomask, kp, ip, jp) = 0.;
                FFTW_ELEM(Fctf, kp, ip, jp) = 0.;
                FFTW_ELEM(FstMulti, kp, ip, jp) = 0.;
            }
        }
    }
    else // We apply the multiplicity normalisation to process in the old way, without the corrected algorithm
    {
        FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM(Fimg)
        {
            RFLOAT mySTMulti = FFTW_ELEM(FstMulti, kp, ip, jp);
            if (mySTMulti == 0)
            {
                FFTW_ELEM(Fimg, kp, ip, jp) = 0;
                FFTW_ELEM(Fimg_nomask, kp, ip, jp) = 0;
                FFTW_ELEM(Fctf, kp, ip, jp) = 0;
            }
            else
            {
                FFTW_ELEM(Fimg, kp, ip, jp) /= mySTMulti;
                FFTW_ELEM(Fimg_nomask, kp, ip, jp) /= mySTMulti;
                FFTW_ELEM(Fctf, kp, ip, jp)  /= mySTMulti;
            }
        }
        // We don't store the multiplicity to prevent applying the corrected algorithm during reconstruction/averaging
        FstMulti.clear();
    }
}

void MlOptimiser::selfTranslateSubtomoStack2D(MultidimArray<RFLOAT> &img, const Matrix1D<RFLOAT> &v, long int part_id, int img_id)
{


    RFLOAT xshift, yshift, zshift;
    mydata.getTranslationInTiltSeries(part_id, img_id, XX(v), YY(v), ZZ(v), xshift, yshift, zshift);

    FourierTransformer transformer;
    MultidimArray<Complex> FT, Faux;
    transformer.FourierTransform(img, FT, true);
    Faux = FT;
    
    shiftTabFT(Faux, FT, (RFLOAT)mymodel.ori_size, mymodel.ori_size, tab_sin, tab_cos, xshift, yshift);
    transformer.inverseFourierTransform(FT, img);

}


void MlOptimiser::parseKeepAllIterations()
{
    const char *env = getenv("RELION_KEEP_ALL_ITERATIONS");
    std::string v = (env == NULL) ? "" : env;
    for (size_t i = 0; i < v.size(); i++) v[i] = tolower(v[i]);
    keep_all_iterations = !(v.empty() || v == "0" || v == "no" || v == "off" || v == "false");
    if (parser.checkOption("--keep_all_iterations", "Keep the files of every iteration (default: only the last, plus it000 when starting from a reference; RELION_KEEP_ALL_ITERATIONS=1 makes keeping all the default)"))
        keep_all_iterations = true;
    if (parser.checkOption("--dont_keep_all_iterations", "Delete each iteration's files once the next has been written (the default, unless RELION_KEEP_ALL_ITERATIONS=1)"))
        keep_all_iterations = false;
}

void MlOptimiser::sortClasses()
{
    const int K = mymodel.nr_classes;
    if (mymodel.ref_dim != 2 || K < 2 || mymodel.nr_bodies != 1)
        return;
    mymodel.calculateTotalFourierCoverage();  // the class resolutions of this iteration
    std::string rule;
    const std::vector<int> order = MlModel::sortedClassOrder(mymodel.pdf_class, mymodel.estimated_resolution,
                                                              mymodel.helical_type_class, sort_classes_junk, rule,
                                                              do_helical_context ? helical_context.junk_class : std::vector<char>());
    std::vector<int> new_of_old(K);
    for (int i = 0; i < K; i++)
        new_of_old[order[i]] = i;
    // and the helical types by abundance (type 1: the most segments), in the classes and the particles
    int T = 0;
    for (int t : mymodel.helical_type_class) T = std::max(T, t);
    const bool have_types = mydata.MDimg.containsLabel(EMDL_PARTICLE_HELICAL_TYPE);
    if (have_types)
        FOR_ALL_OBJECTS_IN_METADATA_TABLE(mydata.MDimg)
        {
            int t;
            mydata.MDimg.getValue(EMDL_PARTICLE_HELICAL_TYPE, t);
            T = std::max(T, t);
        }
    const std::vector<int> new_type = MlModel::typeNumbersFromClassOrder(order, mymodel.helical_type_class, T);
    mymodel.reorderClasses(order);
    for (int &t : mymodel.helical_type_class)
        t = new_type[t];
    FOR_ALL_OBJECTS_IN_METADATA_TABLE(mydata.MDimg)
    {
        int c, t;
        if (mydata.MDimg.getValue(EMDL_PARTICLE_CLASS, c) && c >= 1 && c <= K)
            mydata.MDimg.setValue(EMDL_PARTICLE_CLASS, new_of_old[c - 1] + 1);
        if (have_types && mydata.MDimg.getValue(EMDL_PARTICLE_HELICAL_TYPE, t) && t >= 1 && t <= T)
            mydata.MDimg.setValue(EMDL_PARTICLE_HELICAL_TYPE, new_type[t]);
    }
    if (verb > 0)
    {
        std::cout << " Sorting the classes " << rule << " (--sort_classes). New class: old class" << std::endl;
        for (int i = 0; i < K; i++)
            std::cout << (i % 10 ? " " : (i ? "\n  " : "  ")) << i + 1 << ":" << order[i] + 1;
        std::cout << std::endl;
        if (T > 0)
        {
            std::cout << " Helical types renumbered by abundance. New type: old type";
            std::vector<int> old_of_new(T + 1);
            for (int t = 1; t <= T; t++) old_of_new[new_type[t]] = t;
            for (int t = 1; t <= T; t++) std::cout << " " << t << ":" << old_of_new[t];
            std::cout << std::endl;
        }
    }
}

void MlOptimiser::parseSortClassesAndRefLowpass(bool is_continue)
{
    if (!is_continue)
    {
        const char *env = getenv("RELION_SORT_CLASSES");
        std::string v = (env == NULL) ? "" : env;
        for (size_t i = 0; i < v.size(); i++) v[i] = tolower(v[i]);
        if (!v.empty())
            explicit_sort_classes_opt = true;
        do_sort_classes = !(v.empty() || v == "0" || v == "no" || v == "off" || v == "false");
    }
    if (parser.checkOption("--sort_classes", "Class2D: after the last iteration, renumber the classes by helical type (with --helical_context), then by size, junk last (default on for fresh helical 2D EM or RELION_SORT_CLASSES=1)"))
    {
        do_sort_classes = true;
        explicit_sort_classes_opt = true;
    }
    if (parser.checkOption("--dont_sort_classes", "Keep the classes in their original order (the default for non-helical runs, unless RELION_SORT_CLASSES=1)"))
    {
        do_sort_classes = false;
        explicit_sort_classes_opt = true;
    }
    const std::string s_junk = parser.getOption("--sort_classes_junk", "With --sort_classes: classes with a resolution worse than this times the median class are junk (sorted last)", is_continue ? "OLD" : "1.5");
    if (!is_continue || s_junk != "OLD")
        sort_classes_junk = textToFloat(s_junk);
    ref_lowpass = textToFloat(parser.getOption("--ref_lowpass", "Low-pass filter the references to this resolution (A) before the first iteration, when coarser than --ini_high (e.g. 20 for class maps of an earlier run)", "-1"));
}

static void pruneOldIterationsNow(const FileName fn_out, int iter, bool keep_first_iteration);

void MlOptimiser::pruneOldIterations(int iter)
{
    if (keep_all_iterations || iter <= 0) return;

    // With RELION_ASYNC_STAR_WRITE the files of this iteration are still queued for the background writer,
    // so the clean-up joins the queue too and runs after them.
    if (AsyncFileWriter::enabled() && AsyncFileWriter::starMode() > 0)
    {
        const FileName fo = fn_out;
        const bool keep_first = keep_first_iteration;
        AsyncFileWriter::instance().submit([fo, iter, keep_first] { pruneOldIterationsNow(fo, iter, keep_first); });
        return;
    }
    pruneOldIterationsNow(fn_out, iter, keep_first_iteration);
}

static void pruneOldIterationsNow(const FileName fn_out, int iter, bool keep_first_iteration)
{
    // Only once this iteration really is on disk (gradient runs write only
    // every few iterations, and write() returns early in between)
    FileName fn_now;
    fn_now.compose(fn_out + "_it", iter, "", 3);
    if (!exists(fn_now + "_optimiser.star") && !exists(fn_now + "_data.star")) return;

    const FileName dir = (fn_out.contains("/")) ? fn_out.beforeLastOf("/") : FileName(".");
    const std::string base = (fn_out.contains("/")) ? fn_out.afterLastOf("/") : fn_out;
    const std::string prefix = base + "_it";

    DIR *d = opendir(dir.c_str());
    if (d == NULL) return;
    std::vector<std::string> doomed;
    struct dirent *e;
    while ((e = readdir(d)) != NULL)
    {
        const std::string name = e->d_name;
        if (name.compare(0, prefix.size(), prefix) != 0) continue;
        // <base>_itNNN followed by '_' or '.': an iteration file of this run
        size_t k = prefix.size();
        while (k < name.size() && isdigit((unsigned char)name[k])) k++;
        if (k - prefix.size() < 3 || k >= name.size() || (name[k] != '_' && name[k] != '.')) continue;
        const int it = textToInteger(name.substr(prefix.size(), k - prefix.size()));
        if (it >= iter) continue;
        if (it == 0 && keep_first_iteration) continue;
        doomed.push_back(dir + "/" + name);
    }
    closedir(d);

    for (size_t i = 0; i < doomed.size(); i++)
    {
        struct stat st;
        if (lstat(doomed[i].c_str(), &st) == 0 && S_ISREG(st.st_mode))
            unlink(doomed[i].c_str());
    }
}
