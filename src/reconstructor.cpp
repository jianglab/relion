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
#include "src/reconstructor.h"
#include "src/gpu_reconstruct.h"
#include "src/extract_rect.h"
#include "src/helix.h"
#include "src/cache_manager.h"
#include "src/virtual_particles.h"
#include "src/fftw_rect.h"

#include "src/relion_finufft.h"

#include <complex>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>
#include <random>
#include <map>
#include <unistd.h>
#ifdef _OPENMP
#include <omp.h>
#endif

void Reconstructor::read(int argc, char **argv)
{
	parser.setCommandLine(argc, argv);

	int general_section = parser.addSection("General options");
	fn_sel = parser.getOption("--i", "Input STAR file with the projection images and their orientations", "");
	fn_out = parser.getOption("--o", "Name for output reconstruction","relion.mrc");
	fn_sym = parser.getOption("--sym", "Symmetry group", "c1");
	maxres = textToFloat(parser.getOption("--maxres", "Maximum resolution (in Angstrom) to consider in Fourier space (default Nyquist)", "-1"));
	padding_factor = textToFloat(parser.getOption("--pad", "Padding factor", "2"));
	image_path = parser.getOption("--img", "Optional: image path prefix", "");
	subset = textToInteger(parser.getOption("--subset", "Subset of images to consider (1: only reconstruct half1; 2: only half2; other: reconstruct all)", "-1"));
	chosen_class = textToInteger(parser.getOption("--class", "Consider only this class (-1: use all classes)", "-1"));
	angpix  = textToFloat(parser.getOption("--angpix", "Pixel size in the reconstruction (take from first optics group by default)", "-1"));
	do_half1 = parser.checkOption("--do_half1", "Reconstruct half-1 map (subset 1)");
	do_half2 = parser.checkOption("--do_half2", "Reconstruct half-2 map (subset 2)");
	do_alldata = parser.checkOption("--do_alldata", "Reconstruct full map from all data");
	do_prefetch = !parser.checkOption("--no_prefetch", "Disable background prefetching of particle images while backprojecting");
	random_subset_size = textToInteger(parser.getOption("--random_subset_size", "After reconstruction, also reconstruct a random subset of this many particles (for quick validation)", "-1"));
	random_subset_seed = textToInteger(parser.getOption("--random_subset_seed", "Seed for the random subset selection (deterministic across MPI ranks)", "42"));
	fn_cache = parser.getOption("--cache_dir", "Local SSD cache directory for persistent particle stack caching", "");
	cache_copy_threads = textToInteger(parser.getOption("--cache_copy_threads", "Number of parallel threads for cache file copy (default 4)", "4"));
	nr_threads = textToInteger(parser.getOption("--j", "Number of threads to run in parallel (only useful on multi-core machines)", "1"));
	do_gpu = parser.checkOption("--gpu", "Use GPU acceleration for final reconstruction (default: auto for 3D maps >= 128 px when a CUDA GPU is available; optional device IDs)");
	gpu_ids = parser.getOption("--gpu", "Device ids for --gpu, e.g. 0 or \"0:1\"", "default");
	dont_gpu = parser.checkOption("--dont_gpu", "Disable automatic GPU acceleration for final reconstruction (force CPU)");
#if !defined _CUDA_ENABLED
	if (do_gpu)
	{
		if (verb > 0)
			std::cerr << "+ WARNING : Relion was compiled without CUDA - --gpu is ignored in relion_reconstruct" << std::endl;
		do_gpu = false;
	}
#endif
	int ctf_section = parser.addSection("CTF options");
	do_ctf = parser.checkOption("--ctf", "Apply CTF correction");
	intact_ctf_first_peak = parser.checkOption("--ctf_intact_first_peak", "Leave CTFs intact until first peak");
	ctf_phase_flipped = parser.checkOption("--ctf_phase_flipped", "Images have been phase flipped");
	only_flip_phases = parser.checkOption("--only_flip_phases", "Do not correct CTF-amplitudes, only flip phases");

	int ewald_section = parser.addSection("Ewald-sphere correction options");
	do_ewald = parser.checkOption("--ewald", "Correct for Ewald-sphere curvature (developmental)");
	mask_diameter  = textToFloat(parser.getOption("--mask_diameter", "Diameter (in A) of mask for Ewald-sphere curvature correction", "-1."));
	width_mask_edge = textToInteger(parser.getOption("--width_mask_edge", "Width (in pixels) of the soft edge on the mask", "3"));
	is_reverse = parser.checkOption("--reverse_curvature", "Try curvature the other way around");
	rect_box_z = textToInteger(parser.getOption("--box_z", "Rectangular particle images only: size (pixels) of the cuboid reconstruction along z (the filament axis). Default: the image length (x). The cuboid's x and y are the image width (y)", "-1"));
	do_fused_extract = parser.checkOption("--fused_extract", "Particles are virtual stacks (.vstack, or .mrcs converted by relion_stacks_to_virtual): compute each one's Fourier transform directly from its micrograph on the output grid (--angpix, --box_x, --box_y), without an intermediate image. Particles in real stacks among them are read as they are and must be on that grid; with no virtual stacks at all, particles are cut from rlnMicrographName at rlnCoordinateX/Y");
	fused_box_x = textToInteger(parser.getOption("--box_x", "Fused extraction only: length (x, pixels, even) of the output particle images. Default: the same physical extent as the stored particles", "-1"));
	fused_box_y = textToInteger(parser.getOption("--box_y", "Fused extraction only: width (y, pixels, even) of the output particle images. Default: the same physical extent as the stored particles", "-1"));
	fused_recipe.normalise = parser.checkOption("--fused_norm", "Fused extraction from coordinates (particles that are not virtual stacks): normalise each particle as relion_preprocess --norm does");
	fused_recipe.bg_radius = textToFloat(parser.getOption("--fused_bg_radius", "Fused extraction from coordinates: background radius (pixels of the output images) for --fused_norm", "-1"));
	fused_recipe.ramp = !parser.checkOption("--fused_no_ramp", "Fused extraction from coordinates: do not subtract a fitted background plane");
	fused_recipe.invert_contrast = parser.checkOption("--fused_invert_contrast", "Fused extraction from coordinates: invert the contrast of the particles, as relion_preprocess --invert_contrast");
	// --fused_helical_diameter: the earlier name of --helical_outer_diameter, still accepted
	const RFLOAT fused_helical_diameter = textToFloat(parser.getOption("--fused_helical_diameter", "Same as --helical_outer_diameter (earlier name)", "-1"));
	fused_recipe.rotate = parser.checkOption("--fused_rotate_to_horizontal", "Fused extraction from coordinates: turn each box so that its tube lies horizontal, as relion_preprocess --rotate_to_horizontal: by rlnParticleExtractionAngle if the STAR file has it (particles from such an extraction), else by minus rlnAnglePsiPrior. The orientations in the STAR file must belong to the turned images");
	fused_recipe.mic_angpix = textToFloat(parser.getOption("--fused_mic_angpix", "Fused extraction from coordinates: pixel size (A) of the micrographs. Default: rlnMicrographOriginalPixelSize of the optics table", "-1"));
	newbox = textToInteger(parser.getOption("--newbox", "Box size of reconstruction after Ewald sphere correction", "-1"));
	nr_sectors = textToInteger(parser.getOption("--sectors", "Number of sectors for Ewald sphere correction", "2"));
	skip_mask = parser.checkOption("--skip_mask", "Do not apply real space mask during Ewald sphere correction");
	skip_weighting = parser.checkOption("--skip_weighting", "Do not apply weighting during Ewald sphere correction");

	if (verb > 0 && do_ewald && mask_diameter < 0 && !(skip_mask && skip_weighting))
		REPORT_ERROR("To apply Ewald sphere correction (--ewald), you have to specify the mask diameter(--mask_diameter).");

	int helical_section = parser.addSection("Helical options");
	nr_helical_asu = textToInteger(parser.getOption("--nr_helical_asu", "Number of helical asymmetrical units", "1"));
	helical_rise = textToFloat(parser.getOption("--helical_rise", "Helical rise (in Angstroms)", "0."));
	helical_twist = textToFloat(parser.getOption("--helical_twist", "Helical twist (in degrees, + for right-handedness)", "0."));
	helical_outer_diameter = textToFloat(parser.getOption("--helical_outer_diameter", "Outer diameter of helical tubes (A). With helical symmetry, the symmetry is also imposed in real space within the tube and the map outside it is set to zero (soft edge of --width_mask_edge), as relion_refine does; with fused extraction from coordinates, the background is the outside of the tube along the psi prior", "-1"));
	helical_inner_diameter = textToFloat(parser.getOption("--helical_inner_diameter", "Inner diameter of helical tubes (A), for imposing helical symmetry in real space", "-1"));
	helical_z_percentage = textToFloat(parser.getOption("--helical_z_percentage", "Central part along Z (fraction of the box) from which helical symmetry is imposed in real space", "0.3"));
	if (helical_outer_diameter <= 0. && fused_helical_diameter > 0.)
		helical_outer_diameter = fused_helical_diameter;
	fused_recipe.helical_diameter = helical_outer_diameter;

	int subtomogram_section = parser.addSection("Subtomogram averaging");
	normalised_subtomo = parser.checkOption("--normalised_subtomo", "Have subtomograms been multiplicity normalised? (Default=False)");
	skip_subtomo_correction = parser.checkOption("--skip_subtomo_multi", "Skip subtomo multiplicity correction? (For nomalised subtomos only)");
	ctf3d_squared = !parser.checkOption("--ctf3d_not_squared", "CTF3D files contain sqrt(CTF^2) patterns");

int expert_section = parser.addSection("Expert options");
do_invert_contrast = parser.checkOption("--invert_contrast", "Invert the contrast in the reconstruction");
fn_sub = parser.getOption("--subtract","Subtract projections of this map from the images used for reconstruction", "");
	if (parser.checkOption("--NN", "Use nearest-neighbour instead of linear interpolation before gridding correction"))
		interpolator = NEAREST_NEIGHBOUR;
	else
		interpolator = TRILINEAR;
	blob_radius = textToFloat(parser.getOption("--blob_r", "Radius of blob for gridding interpolation", "1.9"));
	blob_order = textToInteger(parser.getOption("--blob_m", "Order of blob for gridding interpolation", "0"));
	blob_alpha = textToFloat(parser.getOption("--blob_a", "Alpha-value of blob for gridding interpolation", "15"));
	iter = textToInteger(parser.getOption("--iter", "Number of gridding-correction iterations", "10"));
	ref_dim = textToInteger(parser.getOption("--refdim", "Dimension of the reconstruction (2D or 3D)", "3"));
	angular_error = textToFloat(parser.getOption("--angular_error", "Apply random deviations with this standard deviation (in degrees) to each of the 3 Euler angles", "0."));
	shift_error = textToFloat(parser.getOption("--shift_error", "Apply random deviations with this standard deviation (in Angstrom) to each of the 2 translations", "0."));
	do_fom_weighting = parser.checkOption("--fom_weighting", "Weight particles according to their figure-of-merit (_rlnParticleFigureOfMerit)");
	fn_fsc = parser.getOption("--fsc", "FSC-curve for regularized reconstruction", "");
	do_3d_rot = parser.checkOption("--3d_rot", "Perform 3D rotations instead of backprojections from 2D images");
	ctf_dim  = textToInteger(parser.getOption("--reconstruct_ctf", "Perform a 3D reconstruction from 2D CTF-images, with the given size in pixels", "-1"));
	do_reconstruct_ctf2 = parser.checkOption("--ctf2", "Reconstruct CTF^2 and then take the sqrt of that");
	skip_gridding = !parser.checkOption("--dont_skip_gridding", "Perform gridding in the reconstruction (obsolete?)");
	fn_debug = parser.getOption("--debug", "Rootname for debug reconstruction files", "");
	debug_ori_size =  textToInteger(parser.getOption("--debug_ori_size", "Rootname for debug reconstruction files", "1"));
	debug_size =  textToInteger(parser.getOption("--debug_size", "Rootname for debug reconstruction files", "1"));
	fn_noise = parser.getOption("--reconstruct_noise","Reconstruct noise using sigma2 values in this model STAR file", "");
	read_weights = parser.checkOption("--read_weights", "Developmental: read freq. weight files");
	do_debug = parser.checkOption("--write_debug_output", "Write out arrays with data and weight terms prior to reconstruct");
	do_external_reconstruct = parser.checkOption("--external_reconstruct", "Write out BP denominator and numerator for external_reconstruct program");
	verb = textToInteger(parser.getOption("--verb", "Verbosity", "1"));

	// Hidden
	r_min_nn = textToInteger(getParameter(argc, argv, "--r_min_nn", "10"));

	// Check for errors in the command-line option
	if (parser.checkForErrors())
		REPORT_ERROR("Errors encountered on the command line (see above), exiting...");
}

void Reconstructor::usage()
{
	parser.writeUsage(std::cout);
}

void Reconstructor::initialise()
{
	relionFftwInitThreads();
	relionFftwPlanThreads(nr_threads);

	do_reconstruct_ctf = (ctf_dim > 0);
	if (do_reconstruct_ctf)
	{
		do_ctf = false;
		padding_factor = 1.;
	}

	do_ignore_optics = false;
	// Read MetaData file, which should have the image names and their angles!
	if (fn_debug == "")
	{
        ObservationModel::loadSafely(fn_sel, obsModel, DF, "particles", 0, false);
        if (obsModel.isTomoStack2D) REPORT_ERROR("ERROR: reconstruct does not yet work with 2D subtomogram stacks....");

		if (obsModel.opticsMdt.numberOfObjects() == 0)
		{
			do_ignore_optics = true;
			DF.read(fn_sel);
		}
	}

	if (verb > 0 && (subset == 1 || subset == 2) && !DF.containsLabel(EMDL_PARTICLE_RANDOM_SUBSET))
	{
		REPORT_ERROR("The rlnRandomSubset column is missing in the input STAR file.");
	}

	if (verb > 0 && (chosen_class >= 0) && !DF.containsLabel(EMDL_PARTICLE_CLASS))
	{
		REPORT_ERROR("The rlnClassNumber column is missing in the input STAR file.");
	}

	if (fn_cache != "" && !skip_cache_init_in_read_)
	{
		ObservationModel *obsModel_ptr = do_ignore_optics ? NULL : &obsModel;
		CacheInitializer::initializeCache(fn_cache, cache_copy_threads, DF, verb, obsModel_ptr);
	}

	randomize_random_generator();

	if (do_ewald) do_ctf = true;

	// Is this 2D or 3D data?
	data_dim = 2; // Initial default value

	if (fn_noise != "")
	{
		model.read(fn_noise, obsModel.numberOfOpticsGroups());
	}

	// Get dimension of the images
	if (do_reconstruct_ctf)
	{
		if (obsModel.anyRectBox())
			REPORT_ERROR("ERROR: rectangular particle images are not supported together with --reconstruct_ctf.");
		output_boxsize = ctf_dim;
	}
	else
	{
		(DF).firstObject();
		const bool has_image_name = DF.getValue(EMDL_IMAGE_NAME, fn_img);
		if (do_fused_extract)
		{
			// With any particle in a virtual stack, those are computed from their micrographs and
			// the others, in real stacks, read as they are. With none, every particle is cut from
			// its micrograph, given coordinates. Each stack is told by its contents: one that
			// relion_stacks_to_virtual converted keeps its .mrcs name.
			fused_direct = true;
			if (has_image_name)
			{
				std::set<std::string> seen;
				FileName fn_first_virtual;
				for (long int i = 0; i < DF.numberOfObjects(); i++)
				{
					FileName fn_i, fn_stack_i;
					long int no_i;
					DF.getValue(EMDL_IMAGE_NAME, fn_i, i);
					fn_i.decompose(no_i, fn_stack_i);
					if (!seen.insert(fn_stack_i).second) continue;
					if (vparticles::isVirtualStackFile(fn_stack_i))
					{
						if (fused_direct) { fused_direct = false; fn_first_virtual = fn_i; }
					}
					else
						fused_real_stacks.insert(fn_stack_i);
				}
				if (!fused_direct)
				{
					// The output grid comes from a virtual stack
					fn_img = fn_first_virtual;
					if (!fused_real_stacks.empty())
						std::cout << " + Fused extraction: " << fused_real_stacks.size() << " of " << seen.size()
						          << " particle stacks are real; their particles are read as they are" << std::endl;
				}
				else
					fused_real_stacks.clear();
			}
			if (fused_direct && !(DF.containsLabel(EMDL_MICROGRAPH_NAME) && DF.containsLabel(EMDL_IMAGE_COORD_X) && DF.containsLabel(EMDL_IMAGE_COORD_Y)))
				REPORT_ERROR("ERROR: --fused_extract needs particles in virtual stacks (relion_preprocess --virtual), or a STAR file with rlnMicrographName, rlnCoordinateX and rlnCoordinateY.");
		}

		if (image_path != "" && has_image_name)
		{
			fn_img = image_path + "/" + fn_img.substr(fn_img.find_last_of("/")+1);
		}

		Image<RFLOAT> img0;
		if (!fused_direct)
		{
			FileName fn_stack;
			long int imgno_dummy;
			fn_img.decompose(imgno_dummy, fn_stack);
			if (!exists(fn_stack))
				REPORT_ERROR("First image stack not found: " + fn_stack);
			img0.read(fn_img, false);
		}
		int in_nx = fused_direct ? 0 : XSIZE(img0()), in_ny = fused_direct ? 0 : YSIZE(img0());
		if (do_fused_extract)
		{
			FileName fn_stack;
			long int imgno_dummy;
			if (!fused_direct)
				fn_img.decompose(imgno_dummy, fn_stack);
			if (do_ewald || newbox > 0 || fn_sub != "" || fn_noise != "" || read_weights)
				REPORT_ERROR("ERROR: --fused_extract cannot be combined with --ewald, --newbox, --subtract, --reconstruct_noise or --read_weights.");
			if (!do_ignore_optics && (obsModel.hasEvenZernike || obsModel.hasOddZernike || obsModel.hasMagMatrices || obsModel.hasMultipleMtfs))
				REPORT_ERROR("ERROR: --fused_extract does not support optics groups with higher-order aberrations, anisotropic magnification or several MTFs yet.");
			if (fused_direct)
			{
				if (angpix <= 0. || fused_box_x <= 0 || fused_box_y <= 0)
					REPORT_ERROR("ERROR: --fused_extract from coordinates needs --angpix, --box_x and --box_y (there are no stored particles to take them from).");
				if (fused_recipe.mic_angpix <= 0.)
				{
					RFLOAT p;
					if (!do_ignore_optics && obsModel.opticsMdt.getValue(EMDL_MICROGRAPH_ORIGINAL_PIXEL_SIZE, p, 0))
						fused_recipe.mic_angpix = p;
					else
					{
						// Last resort: the pixel size in the first micrograph's header
						std::string fn_mic;
						DF.getValue(EMDL_MICROGRAPH_NAME, fn_mic);
						Image<RFLOAT> mic;
						mic.read(fn_mic, false);
						RFLOAT hdr = 0.;
						if (mic.MDMainHeader.getValue(EMDL_IMAGE_SAMPLINGRATE_X, hdr) && hdr > 0.)
							fused_recipe.mic_angpix = hdr;
						else
							REPORT_ERROR("ERROR: --fused_extract from coordinates needs the micrograph pixel size: give --fused_mic_angpix, or rlnMicrographOriginalPixelSize in the optics table.");
					}
				}
				if (fused_recipe.normalise && fused_recipe.bg_radius <= 0.)
					REPORT_ERROR("ERROR: --fused_norm needs --fused_bg_radius.");
				if (fused_recipe.helical_diameter > 0.)
				{
					fused_recipe.helical = true;
					if (!DF.containsLabel(EMDL_ORIENT_PSI_PRIOR))
						REPORT_ERROR("ERROR: fused extraction of helical segments (--helical_outer_diameter) needs rlnAnglePsiPrior in the STAR file.");
				}
				if (fused_recipe.rotate && !DF.containsLabel(EMDL_ORIENT_PSI_PRIOR) && !DF.containsLabel(EMDL_PARTICLE_EXTRACTION_ANGLE))
					REPORT_ERROR("ERROR: --fused_rotate_to_horizontal needs rlnParticleExtractionAngle or rlnAnglePsiPrior in the STAR file.");
				std::cout << " + Fused extraction from coordinates, micrograph pixel size " << fused_recipe.mic_angpix << " A" << std::endl;
			}
			else if (angpix < 0.)
			{
				angpix = vparticles::readHeader(fn_stack).angpix;
				std::cout << " + Fused extraction: taking the output pixel size from the stored particles: " << angpix << std::endl;
			}
			if (!fused_direct)
				vparticles::sameExtentBox(fn_stack, angpix, in_nx, in_ny);
			if (fused_box_x > 0) in_nx = fused_box_x;
			if (fused_box_y > 0) in_ny = fused_box_y;
			if (in_nx % 2 != 0 || in_ny % 2 != 0)
				REPORT_ERROR("ERROR: --fused_extract needs even --box_x and --box_y.");
			fused_nx = in_nx;
			fused_ny = in_ny;
			std::cout << " + Fused extraction: " << fused_nx << " x " << fused_ny << " pixel images at " << angpix << " A/pixel computed from the micrographs" << std::endl;
		}
		output_boxsize = in_nx;
		if (in_ny != in_nx && (fused_direct || img0().getDim() == 2))
		{
			rect_box_x = in_nx;
			rect_box_y = in_ny;
			// Segments lie along image x, so the cuboid has its long axis along z:
			// map nz = image nx, map nx = ny = image ny
			if (rect_box_z <= 0)
				rect_box_z = rect_box_x;
			output_boxsize = XMIPP_MAX(XMIPP_MAX(rect_box_x, rect_box_y), rect_box_z);
		}
		else
			rect_box_z = 0;
		// When doing Ewald-curvature correction or when having optics groups: allow reconstructing smaller box than the input images (which should have large boxes!!)
		if ((do_ewald || !do_ignore_optics) && newbox > 0)
		{
			output_boxsize = newbox;
		}

		if (do_3d_rot)
			data_dim = 3;
		else if (fused_direct)
			data_dim = 2;
		else // If not specifically provided, we autodetect it
		{
			if (do_ignore_optics)
			{
				data_dim = img0().getDim();
				std::cout << " + Taking data dimensions from the first image: " << data_dim << std::endl;
			}
			else
			{
				obsModel.opticsMdt.getValue(EMDL_IMAGE_DIMENSIONALITY, data_dim, 0);
				std::cout << " + Taking data dimensions from the first optics group: " << data_dim << std::endl;
			}
		}
	}

	if (angpix < 0.)
	{
		if (do_ignore_optics)
		{
			if (DF.containsLabel(EMDL_CTF_MAGNIFICATION) && DF.containsLabel(EMDL_CTF_DETECTOR_PIXEL_SIZE))
			{
				RFLOAT mag, dstep;
				DF.getValue(EMDL_CTF_MAGNIFICATION, mag);
				DF.getValue(EMDL_CTF_DETECTOR_PIXEL_SIZE, dstep);
				angpix = 10000. * dstep / mag;
				if (verb > 0)
					std::cout << " + Using pixel size calculated from magnification and detector pixel size in the input STAR file: " << angpix << std::endl;
			}
			else
			{
				REPORT_ERROR("ERROR: cannot find pixel size in input STAR file, provide it using --angpix");
			}
		}
		else
		{
			angpix = obsModel.getPixelSize(0);
			std::cout << " + Taking angpix from the first optics group: " << angpix << std::endl;
		}
	}

	if (maxres < 0.)
		r_max = -1;
	else
		r_max = CEIL(output_boxsize * angpix / maxres);

	if (isRect())
		checkRectSupport();

}

bool Reconstructor::initGpuForRun(int box_sz, int rank)
{
	const bool auto_eligible = (ref_dim == 3 && skip_gridding && !do_reconstruct_ctf &&
	                            !do_external_reconstruct && !isRect() && box_sz >= 128);
	const bool want_gpu = !dont_gpu && gpurec::requested() && (do_gpu || auto_eligible);
	bool gpu_active = false;
	if (want_gpu)
	{
		const int dev = gpurec::selectDevice(gpu_ids, rank, verb);
		gpu_active = (dev >= 0);
		if (!gpu_active && do_gpu && verb > 0)
			std::cerr << " + Reconstruction GPU unavailable; running on CPU." << std::endl;
	}
	gpurec::setGpuRequested(gpu_active);
	return gpu_active;
}

void Reconstructor::run()
{
	if (fn_debug != "")
	{
		readDebugArrays();
		gpurec::ScopedReconstructCache gpu_rec_cache(initGpuForRun(debug_ori_size, 0));
		reconstruct();
		return;
	}

	initialise();
	gpurec::ScopedReconstructCache gpu_rec_cache(initGpuForRun(output_boxsize, 0));
	if (do_half1 || do_half2 || do_alldata)
	{
		FileName fn_out_orig = fn_out;
		// Half-1
		if (do_half1)
		{
			subset = 1;
			fn_out = fn_out_orig.insertBeforeExtension("_half1");
			MetaDataTable DF_restore = DF;
			DF = selectRandomSubset(DF, random_subset_size, 1, random_subset_seed, verb);
			if (verb > 0)
				std::cout << "=== Reconstructing half-1 (" << DF.numberOfObjects() << " particles) ===" << std::endl;
			backproject();
			reconstruct();
			DF = DF_restore;
		}
		// Half-2
		if (do_half2)
		{
			subset = 2;
			fn_out = fn_out_orig.insertBeforeExtension("_half2");
			MetaDataTable DF_restore = DF;
			DF = selectRandomSubset(DF, random_subset_size, 2, random_subset_seed, verb);
			if (verb > 0)
				std::cout << "=== Reconstructing half-2 (" << DF.numberOfObjects() << " particles) ===" << std::endl;
			backproject();
			reconstruct();
			DF = DF_restore;
		}
		// All data
		if (do_alldata)
		{
			subset = -1;
			fn_out = fn_out_orig;
			MetaDataTable DF_restore = DF;
			DF = selectRandomSubset(DF, random_subset_size, -1, random_subset_seed, verb);
			if (verb > 0)
				std::cout << "=== Reconstructing full map (" << DF.numberOfObjects() << " particles) ===" << std::endl;
			backproject();
			reconstruct();
			DF = DF_restore;
		}
		fn_out = fn_out_orig;
	}
	else
	{
		backproject();
		reconstruct();
	}
}

MetaDataTable Reconstructor::selectRandomSubset(const MetaDataTable &DF_in,
                                                 long int sample_size,
                                                 int random_subset_filter,
                                                 int seed, int verb) const
{
	// Collect candidate indices (filtering by random_subset if needed)
	std::vector<long int> candidates;
	for (long int p = 0; p < DF_in.numberOfObjects(); p++)
	{
		if (random_subset_filter >= 1 && random_subset_filter <= 2)
		{
			int rs = 0;
			DF_in.getValue(EMDL_PARTICLE_RANDOM_SUBSET, rs, p);
			if (rs != random_subset_filter)
				continue;
		}
		candidates.push_back(p);
	}

	long int n = (long int)candidates.size();
	if (sample_size <= 0 || sample_size >= n)
	{
		MetaDataTable out;
		out.reserve(n);
		for (long int i = 0; i < n; i++)
			out.addObject(DF_in.getObject(candidates[i]));
		return out;
	}

	// Fisher-Yates partial shuffle to select sample_size random indices
	std::mt19937 gen(static_cast<unsigned int>(seed));
	for (long int i = 0; i < sample_size; i++)
	{
		long int j = i + (long int)(gen() % (n - i));
		std::swap(candidates[i], candidates[j]);
	}

	MetaDataTable out;
	out.reserve(sample_size);
	for (long int i = 0; i < sample_size; i++)
		out.addObject(DF_in.getObject(candidates[i]));

	if (verb > 0)
		std::cout << "  Selected random subset of " << sample_size
		          << " particles (from " << n << " candidates)." << std::endl;

	return out;
}

void Reconstructor::readDebugArrays()
{
	if (verb > 0)
		std::cout << " + Reading in the debug arrays ... " << std::endl;

	// We first read the image to set the data_dim automatically from backprojector data
	Image<RFLOAT> It;
	It.read(fn_debug+"_data_real.mrc");
	data_dim = It().getDim();

	backprojector = BackProjector(debug_ori_size, 3, fn_sym, interpolator, padding_factor, r_min_nn, blob_order, blob_radius, blob_alpha, data_dim, skip_gridding);

	backprojector.initialiseDataAndWeight(debug_size);
	if (verb > 0)
	{
		std::cout << " Size of data array: " ;
		backprojector.data.printShape();
		std::cout << " Size of weight array: " ;
		backprojector.weight.printShape();
	}

	It().setXmippOrigin();
	It().xinit=0;

	if (verb > 0)
	{
		std::cout << " Size of reconstruction: " ;
		It().printShape();
	}
	FOR_ALL_ELEMENTS_IN_ARRAY3D(It())
	{
		A3D_ELEM(backprojector.data, k, i, j).real = A3D_ELEM(It(), k, i, j);
	}
	It.read(fn_debug+"_data_imag.mrc");
	It().setXmippOrigin();
	It().xinit=0;
	FOR_ALL_ELEMENTS_IN_ARRAY3D(It())
	{
		A3D_ELEM(backprojector.data, k, i, j).imag = A3D_ELEM(It(), k, i, j);
	}
	It.read(fn_debug+"_weight.mrc");
	It().setXmippOrigin();
	It().xinit=0;
	FOR_ALL_ELEMENTS_IN_ARRAY3D(It())
	{
		A3D_ELEM(backprojector.weight, k, i, j) = A3D_ELEM(It(), k, i, j);
	}
	output_boxsize = debug_ori_size;
}

void Reconstructor::checkRectSupport() const
{
	const std::string prefix = "ERROR: rectangular particle images (" + std::to_string(rect_box_x) + " x " + std::to_string(rect_box_y)
			+ ") are not supported together with ";
	if (data_dim != 2)
		REPORT_ERROR(prefix + "3D data.");
	if (do_ewald)
		REPORT_ERROR(prefix + "--ewald.");
	if (fn_sub != "")
		REPORT_ERROR(prefix + "--subtract.");
	if (newbox > 0)
		REPORT_ERROR(prefix + "--newbox.");
	if (do_reconstruct_ctf)
		REPORT_ERROR(prefix + "--reconstruct_ctf.");
	if (fn_noise != "")
		REPORT_ERROR(prefix + "--reconstruct_noise.");
	if (read_weights)
		REPORT_ERROR(prefix + "--read_weights.");
	if (do_external_reconstruct)
		REPORT_ERROR(prefix + "--external_reconstruct.");
	if (fn_debug != "" || do_debug)
		REPORT_ERROR(prefix + "the debug outputs.");
	if (do_ignore_optics)
		return;
	if (!obsModel.allBoxSizesIdentical() || !obsModel.allPixelSizesIdentical())
		REPORT_ERROR("ERROR: with rectangular images all optics groups must have the same box size and pixel size.");
}

// With RELION_RECONSTRUCT_PLANES (default on), the threads prepare a batch of images (FFT, CTF, shift) and then
// add them to the 3D map together, each thread owning a range of z planes, every image in the order of the
// particles: every voxel then gets its terms in the order of one thread, so the map is the same at any --j.
struct ReconstructBpSlot
{
	MultidimArray<Complex> F2D;
	MultidimArray<RFLOAT> Fctf;
	Matrix2D<RFLOAT> A;
	int z_lo = 0, z_hi = -1;
	bool used = false;
};
static thread_local ReconstructBpSlot *tls_bp_slot = NULL;

struct ReconstructWorkerWs
{
	OpenStacks stacks;
	FourierTransformer transformer;
	Image<RFLOAT> img;
	MultidimArray<Complex> F2D, Fsub, F2DP, F2DQ;
	MultidimArray<RFLOAT> Fctf, FstMulti;
	explicit ReconstructWorkerWs(size_t max_open) : stacks(max_open) {}
};
static thread_local ReconstructWorkerWs *tls_rec_ws = NULL;

struct ReconstructWsScope
{
	explicit ReconstructWsScope(ReconstructWorkerWs *ws)
	{
		tls_rec_ws = ws;
		relionFftwSetThreadPlanThreads(1);
	}
	~ReconstructWsScope()
	{
		tls_rec_ws = NULL;
		relionFftwSetThreadPlanThreads(0);
	}
};

void Reconstructor::backproject(int rank, int size)
{
	if (fn_sub != "")
	{
		projector = Projector(output_boxsize, interpolator, padding_factor, r_min_nn);
		Image<RFLOAT> sub;
		sub.read(fn_sub);
		MultidimArray<RFLOAT> dummy;
		projector.computeFourierTransformMap(sub(), dummy, 2 * r_max);
	}

	backprojector = BackProjector(output_boxsize, ref_dim, fn_sym, interpolator,
					padding_factor, r_min_nn, blob_order,
					blob_radius, blob_alpha, data_dim, skip_gridding);
	if (isRect())
		backprojector.setBoxSize(rect_box_y, rect_box_y, rect_box_z);
	backprojector.initZeros(2 * r_max);

	long int nr_parts = DF.numberOfObjects();
	long int barstep = XMIPP_MAX(1, nr_parts/(size*120));
	if (verb > 0)
	{
		std::cout << " + Back-projecting all images ..." << std::endl;
		time_config();
		init_progress_bar(nr_parts);
	}

	// Sort the particles by micrograph (or stack) and position, and give each rank whole
	// micrographs: each micrograph is then read by one rank only, and its threads, taking
	// consecutive particles in turn, work on the same micrograph at the same time.
	std::vector<long int> my_parts;
	{
		std::vector<std::string> group(nr_parts);
		std::vector<double> py(nr_parts, 0.), px(nr_parts, 0.);
		const bool has_mic = DF.containsLabel(EMDL_MICROGRAPH_NAME);
		const bool has_img = DF.containsLabel(EMDL_IMAGE_NAME);
		const bool has_cy = DF.containsLabel(EMDL_IMAGE_COORD_Y), has_cx = DF.containsLabel(EMDL_IMAGE_COORD_X);
		for (long int ipart = 0; ipart < nr_parts; ipart++)
		{
			long int imgno = ipart;
			std::string key;
			if (has_img)
			{
				FileName fn_img_p, fn_stack_p;
				DF.getValue(EMDL_IMAGE_NAME, fn_img_p, ipart);
				fn_img_p.decompose(imgno, fn_stack_p);
				key = fn_stack_p;
			}
			if (has_mic && (fused_direct || !has_img))
				DF.getValue(EMDL_MICROGRAPH_NAME, key, ipart);
			group[ipart] = key;
			RFLOAT c = 0.;
			py[ipart] = (double)imgno;
			if (has_cy) { DF.getValue(EMDL_IMAGE_COORD_Y, c, ipart); py[ipart] = c; }
			if (has_cx) { DF.getValue(EMDL_IMAGE_COORD_X, c, ipart); px[ipart] = c; }
		}
		std::vector<long int> order, cut;
		vparticles::orderByMicrograph(group, py, px, size, order, cut);
		my_parts.assign(order.begin() + cut[rank], order.begin() + cut[rank + 1]);
	}

	// (the paths that add to the map directly, not through tls_bp_slot, are all excluded here: fn_sub, Ewald)
	const char *env_planes = getenv("RELION_RECONSTRUCT_PLANES");
	const bool by_planes = nr_threads > 1 && ref_dim == 3 && data_dim == 2 && !isRect() && !do_ewald && fn_sub == ""
	                       && (interpolator == TRILINEAR || interpolator == NEAREST_NEIGHBOUR)
	                       && !(env_planes != NULL && std::string(env_planes) == "0");

	prefetcher_.reset();
	// (by planes, the threads read their own images while others add a batch: faster than one reader thread)
	const bool use_prefetch = do_prefetch && !do_fused_extract && !do_reconstruct_ctf && fn_noise == "" && !by_planes;
	if (use_prefetch)
	{
		prefetcher_.reset(new AsyncReconstructPrefetcher(&DF, my_parts, subset, chosen_class, nr_threads + 2));
		prefetcher_->start(nr_parts);
	}

	const int n_ws = std::max(1, nr_threads);
	const size_t max_open_per_ws = std::max<size_t>(8, 256 / (size_t)n_ws);
	std::vector<std::unique_ptr<ReconstructWorkerWs> > worker_ws(n_ws);
	for (int t = 0; t < n_ws; t++)
		worker_ws[t].reset(new ReconstructWorkerWs(max_open_per_ws));

	if (nr_threads > 1)
	{
		// Inside the OMP parallel loop, each thread uses single-threaded FFTW/FINUFFT.
		// Parallelism comes from OMP at the particle level.
		relionFftwPlanThreads(1);
		setFinufftThreadCount(1);
	}

	if (by_planes)
	{
		// Plane chunks with about the same work, from the views of each batch: an image's slice with in-plane
		// z extent s (A(0,2), A(1,2)) puts on plane z a chord of length 2 sqrt(R^2 - (z/s)^2), over 1/s planes.
		// More chunks than threads, handed out as threads come free.
		const long int zdim = ZSIZE(backprojector.data), z0 = STARTINGZ(backprojector.data);
		const double R = backprojector.r_max * backprojector.padding_factor;
		const int n_chunks = (int)std::min<long int>(zdim, 4 * nr_threads);
		std::vector<double> cum(zdim + 1);
		std::vector<int> lo(n_chunks), hi(n_chunks);
		if (verb > 0)
			std::cout << " + Adding the images to the map on " << nr_threads << " threads, by " << n_chunks << " ranges of planes"
			          << " (the same map at any --j; RELION_RECONSTRUCT_PLANES=0 for the old way)" << std::endl;

		// Batches of images: while the threads add one batch by planes, those that come free prepare the next
		const long int batch = 4 * nr_threads, n_parts = my_parts.size();
		std::vector<ReconstructBpSlot> slots(2 * batch);
		auto prepare = [&](long int idx, ReconstructBpSlot &slot)
		{
			slot.used = false;
			tls_bp_slot = &slot;
			backprojectOneParticle(my_parts[idx]);
			tls_bp_slot = NULL;
		};
		long int first = 0, last = std::min(n_parts, batch);
		std::exception_ptr err;
		#pragma omp parallel num_threads(nr_threads)
		{
#ifdef _OPENMP
			const int tid = omp_get_thread_num();
#else
			const int tid = 0;
#endif
			ReconstructWsScope ws_scope(worker_ws[tid].get());
			#pragma omp for schedule(dynamic, 1)
			for (long int idx = first; idx < last; idx++)
			{
				try { prepare(idx, slots[idx - first]); }
				catch (...) {
#pragma omp critical
					if (!err) err = std::current_exception();
				}
			}
		}
		if (err) std::rethrow_exception(err);
		for (int b = 0; first < n_parts; b++)
		{
			ReconstructBpSlot *cur = &slots[(b % 2) * batch], *next = &slots[((b + 1) % 2) * batch];
			std::fill(cum.begin(), cum.end(), 0.);
			for (long int k = 0; k < last - first; k++)
			{
				if (!cur[k].used)
					continue;
				const Matrix2D<RFLOAT> &A = cur[k].A;
				const double sz = sqrt(A(0, 2) * A(0, 2) + A(1, 2) * A(1, 2));
				const long int zmax = (long int)(R * sz);
				for (long int zz = -zmax; zz <= zmax; zz++)
				{
					const long int z = zz - z0;
					if (z >= 0 && z < zdim)
						cum[z + 1] += (sz * R < 1.) ? PI * R * R : 2. * sqrt(std::max(0., R * R - (zz / sz) * (zz / sz))) / sz;
				}
				const double nx = A(2, 0), ny = A(2, 1), nz = A(2, 2);
				const double n2 = nx * nx + ny * ny + nz * nz;
				const double max_abs_z = (n2 > 0.) ? (R * sqrt((nx * nx + ny * ny) / n2)) : R;
				cur[k].z_lo = (int)std::max<long>(0, (long)floor(-max_abs_z) - 2 - z0);
				cur[k].z_hi = (int)std::min<long>(zdim - 1, (long)ceil(max_abs_z) + 2 - z0);
			}
			for (long int z = 0; z < zdim; z++)
				cum[z + 1] += cum[z];
			long int z = 0;
			for (int c = 0; c < n_chunks; c++)
			{
				lo[c] = z;
				const double target = cum[zdim] * (c + 1) / n_chunks;
				while (z < zdim && (c == n_chunks - 1 || cum[z + 1] <= target || z == lo[c]))
					z++;
				hi[c] = z - 1;
			}

			const long int next_first = last, next_last = std::min(n_parts, last + batch);
			const long int n_items = n_chunks + (next_last - next_first);
			#pragma omp parallel num_threads(nr_threads)
			{
#ifdef _OPENMP
				const int tid = omp_get_thread_num();
#else
				const int tid = 0;
#endif
				ReconstructWsScope ws_scope(worker_ws[tid].get());
				#pragma omp for schedule(dynamic, 1)
				for (long int item = 0; item < n_items; item++)
				{
					try
					{
						if (item < n_chunks)
						{
							const int c = item;
							if (lo[c] <= hi[c])
							{
								for (long int k = 0; k < last - first; k++)
									if (cur[k].used && hi[c] >= cur[k].z_lo && lo[c] <= cur[k].z_hi)
										backprojector.backproject2Dto3D(cur[k].F2D, cur[k].A, &cur[k].Fctf, -1., true, 0, lo[c], hi[c]);
							}
						}
						else
						{
							const long int idx = next_first + item - n_chunks;
							prepare(idx, next[idx - next_first]);
						}
					}
					catch (...)
					{
#pragma omp critical
						if (!err) err = std::current_exception();
					}
				}
			}
			if (err) std::rethrow_exception(err);
			first = next_first;
			last = next_last;
		}
	}
	else
	{
		std::exception_ptr err;
		#pragma omp parallel num_threads(nr_threads)
		{
#ifdef _OPENMP
			const int tid = omp_get_thread_num();
#else
			const int tid = 0;
#endif
			ReconstructWsScope ws_scope(worker_ws[tid].get());
			#pragma omp for schedule(dynamic, 1)
			for (long int idx = 0; idx < (long int)my_parts.size(); idx++)
			{
				try { backprojectOneParticle(my_parts[idx]); }
				catch (...) {
#pragma omp critical
					if (!err) err = std::current_exception();
				}
			}
		}
		if (err) std::rethrow_exception(err);
	}

	if (nr_threads > 1)
	{
		relionFftwPlanThreads(nr_threads);
		setFinufftThreadCount(nr_threads);
	}

	if (verb > 0)
	{
		for (long int ipart : my_parts)
		{
			if (ipart % barstep == 0)
				progress_bar(ipart);
		}
		progress_bar(nr_parts);
	}

        if (prefetcher_)
        {
                prefetcher_->stop();
                prefetcher_.reset();
        }

        if (verb > 0)
                progress_bar(nr_parts);
}

void Reconstructor::backprojectOneParticle(long int p)
{
	RFLOAT rot, tilt, psi, fom, r_ewald_sphere;
	Matrix2D<RFLOAT> A3D;
	Matrix1D<RFLOAT> trans(3); // Always 3 elements so ZZ(trans) is valid for 2D data too

	FourierTransformer local_transformer;
	FourierTransformer &transformer = tls_rec_ws ? tls_rec_ws->transformer : local_transformer;
	MultidimArray<RFLOAT> local_Fctf, local_FstMulti;
	MultidimArray<RFLOAT> &Fctf = (tls_bp_slot != NULL && fn_sub == "" && !do_ewald) ? tls_bp_slot->Fctf
	                             : (tls_rec_ws ? tls_rec_ws->Fctf : local_Fctf);
	MultidimArray<RFLOAT> &FstMulti = tls_rec_ws ? tls_rec_ws->FstMulti : local_FstMulti;

	bool do_subtomo_correction = false;

	int randSubset = 0, classid = 0;
	DF.getValue(EMDL_PARTICLE_RANDOM_SUBSET, randSubset, p);
	DF.getValue(EMDL_PARTICLE_CLASS, classid, p);

	if (subset >= 1 && subset <= 2 && randSubset != subset)
		return;

	if (chosen_class >= 0 && chosen_class != classid)
		return;

	// Rotations
	if (ref_dim == 2)
	{
		rot = tilt = 0.;
	}
	else
	{
		DF.getValue(EMDL_ORIENT_ROT, rot, p);
		DF.getValue(EMDL_ORIENT_TILT, tilt, p);
	}

	psi = 0.;
	DF.getValue(EMDL_ORIENT_PSI, psi, p);

	if (angular_error > 0.)
	{
		rot += rnd_gaus(0., angular_error);
		tilt += rnd_gaus(0., angular_error);
		psi += rnd_gaus(0., angular_error);
		//std::cout << rnd_gaus(0., angular_error) << std::endl;
	}

	Euler_angles2matrix(rot, tilt, psi, A3D);

	// If we are considering Ewald sphere curvature, the mag. matrix
	// has to be provided to the backprojector explicitly
	// (to avoid creating an Ewald ellipsoid)
	int opticsGroup=-1;
	int myBoxSize = output_boxsize; // Without optics groups, the output box size is always the same as the one from the input images
	RFLOAT myPixelSize = angpix; // Without optics groups, the pixel size is always the same as the one from the input images
	bool ctf_premultiplied = false;
	if (!do_ignore_optics)
	{
		opticsGroup = obsModel.getOpticsGroup(DF, p);
		myBoxSize = (isRect() || do_fused_extract) ? output_boxsize : obsModel.getBoxSize(opticsGroup);
		myPixelSize = do_fused_extract ? angpix : obsModel.getPixelSize(opticsGroup);
		ctf_premultiplied = obsModel.getCtfPremultiplied(opticsGroup);
		if (do_ewald && ctf_premultiplied)
			REPORT_ERROR("We cannot perform Ewald sphere correction on CTF premultiplied particles.");
		Matrix2D<RFLOAT> magMat;
		if (!do_ewald)
		{
			A3D = obsModel.applyAnisoMag(A3D, opticsGroup);
		}
		if (!do_fused_extract)
			A3D = obsModel.applyScaleDifference(A3D, opticsGroup, output_boxsize, angpix);
	}

	// Translations (either through phase-shifts or in real space
	trans.initZeros();
	DF.getValue( EMDL_ORIENT_ORIGIN_X_ANGSTROM, XX(trans), p);
	DF.getValue( EMDL_ORIENT_ORIGIN_Y_ANGSTROM, YY(trans), p);

	if (shift_error > 0.)
	{
		XX(trans) += rnd_gaus(0., shift_error);
		YY(trans) += rnd_gaus(0., shift_error);
	}

	if (data_dim == 3)
	{
		trans.resize(3);
		DF.getValue( EMDL_ORIENT_ORIGIN_Z_ANGSTROM, ZZ(trans), p);

		if (shift_error > 0.)
		{
			ZZ(trans) += rnd_gaus(0., shift_error);
		}
	}

	// As of v3.1, shifts are in Angstroms in the STAR files, convert back to pixels here
	trans/= myPixelSize;

	if (do_fom_weighting)
	{
		DF.getValue( EMDL_PARTICLE_FOM, fom, p);
	}

	// Use either selfTranslate OR shiftImageInFourierTransform!!
	//selfTranslate(img(), trans, WRAP);

MultidimArray<Complex> local_Fsub, local_F2D, local_F2DP, local_F2DQ;
MultidimArray<Complex> &Fsub = tls_rec_ws ? tls_rec_ws->Fsub : local_Fsub;
MultidimArray<Complex> &F2D  = (tls_bp_slot != NULL && fn_sub == "" && !do_ewald) ? tls_bp_slot->F2D
                             : (tls_rec_ws ? tls_rec_ws->F2D : local_F2D);
MultidimArray<Complex> &F2DP = tls_rec_ws ? tls_rec_ws->F2DP : local_F2DP;
MultidimArray<Complex> &F2DQ = tls_rec_ws ? tls_rec_ws->F2DQ : local_F2DQ;
FileName fn_img;
Image<RFLOAT> local_img;
Image<RFLOAT> &img = tls_rec_ws ? tls_rec_ws->img : local_img;

        if (!do_reconstruct_ctf && fn_noise == "" && do_fused_extract)
        {
		if (fused_direct)
		{
			std::string fn_mic;
			RFLOAT cx = 0., cy = 0., psi_prior = 0., box_angle = 0.;
			DF.getValue(EMDL_MICROGRAPH_NAME, fn_mic, p);
			DF.getValue(EMDL_IMAGE_COORD_X, cx, p);
			DF.getValue(EMDL_IMAGE_COORD_Y, cy, p);
			if (fused_recipe.helical || (fused_recipe.rotate && !DF.containsLabel(EMDL_PARTICLE_EXTRACTION_ANGLE)))
				DF.getValue(EMDL_ORIENT_PSI_PRIOR, psi_prior, p);
			if (fused_recipe.rotate)
			{
				// Particles from a turned extraction record the angle; otherwise the box follows the psi prior
				if (DF.containsLabel(EMDL_PARTICLE_EXTRACTION_ANGLE))
					DF.getValue(EMDL_PARTICLE_EXTRACTION_ANGLE, box_angle, p);
				else
					box_angle = -psi_prior;
			}
			vparticles::readParticleFourierDirect(fn_mic, cx, cy, box_angle, psi_prior, fused_recipe, angpix, fused_nx, fused_ny, F2D);
			if (!fused_recipe.rotate)
			{
				// The box is cut around the rounded coordinate; the offsets refer to offsetCentre (rounded unless RELION_COORD_CENTRE=trunc)
				// shortcut: turned boxes are left as they were; correct them too if they are ever fed fractional coordinates
				static const bool rounded = extractrect::coordCentreRoundFromEnvironment();
				const double f = fused_recipe.mic_angpix / myPixelSize;
				XX(trans) += (std::floor(cx + 0.5) - extractrect::offsetCentre(cx, rounded)) * f;
				YY(trans) += (std::floor(cy + 0.5) - extractrect::offsetCentre(cy, rounded)) * f;
			}
		}
		else
		{
			DF.getValue(EMDL_IMAGE_NAME, fn_img, p);
			FileName fn_stack;
			long int img_no;
			fn_img.decompose(img_no, fn_stack);
			if (fused_real_stacks.count(fn_stack) == 0)
				vparticles::readParticleFourier(fn_stack, img_no - 1, angpix, fused_nx, fused_ny, F2D);
			else
			{
				// A real stack: its particles must already be on the output grid
				img.read(fn_img);
				const RFLOAT stack_angpix = do_ignore_optics ? img.samplingRateX() : obsModel.getPixelSize(opticsGroup);
				if (XSIZE(img()) != fused_nx || YSIZE(img()) != fused_ny || img().getDim() != 2 ||
				    std::fabs(stack_angpix - angpix) > 1e-3 * angpix)
					REPORT_ERROR("ERROR: --fused_extract: " + fn_stack + " is a real stack of " + integerToString(XSIZE(img())) + " x "
					             + integerToString(YSIZE(img())) + " pixel images at " + floatToString(stack_angpix)
					             + " A/pixel; mixed with virtual stacks, real stacks must be on the output grid ("
					             + integerToString(fused_nx) + " x " + integerToString(fused_ny) + " at " + floatToString(angpix)
					             + " A/pixel). Leave out --angpix, --box_x and --box_y, or run without --fused_extract.");
				img().setXmippOrigin();
				transformer.FourierTransform(img(), F2D);
				CenterFFTbySign(F2D);
			}
		}

		if (ABS(XX(trans)) > 0. || ABS(YY(trans)) > 0.)
		{
			if (isRect())
				shiftImageInFourierTransformRect(F2D, F2D, rect_box_x, rect_box_y, 1., XX(trans), YY(trans), 0.);
			else
				shiftImageInFourierTransform(F2D, F2D, fused_nx, XX(trans), YY(trans), 0.);
		}
	}
        else if (!do_reconstruct_ctf && fn_noise == "")
        {
                if (prefetcher_)
                {
                        if (!prefetcher_->waitAndPop(p, img))
                        {
                                REPORT_ERROR("Unexpected prefetch underflow while reconstructing particles.");
                        }
                }
                else
                {
DF.getValue(EMDL_IMAGE_NAME, fn_img, p);
			if (tls_rec_ws && data_dim == 2 && fn_img.contains("@"))
			{
				long int img_no;
				FileName fn_stack;
				fn_img.decompose(img_no, fn_stack);
				if (img_no > 0 && fn_stack.getExtension() != "vstack")
					img.readFromOpenFile(fn_img, tls_rec_ws->stacks.get(fn_stack), -1, false);
				else
					img.read(fn_img);
			}
			else
			{
				img.read(fn_img);
			}
		}
		img().setXmippOrigin();
		transformer.FourierTransform(img(), F2D);
		CenterFFTbySign(F2D);

		if (ABS(XX(trans)) > 0. || ABS(YY(trans)) > 0. || ABS(ZZ(trans)) > 0. ) // ZZ(trans) is 0 in case data_dim=2
		{
			if (isRect())
				shiftImageInFourierTransformRect(F2D, F2D, rect_box_x, rect_box_y, 1., XX(trans), YY(trans), 0.);
			else
				shiftImageInFourierTransform(F2D, F2D, XSIZE(img()), XX(trans), YY(trans), ZZ(trans));
		}
	}
	else
	{
		if (data_dim == 3) F2D.resize(myBoxSize, myBoxSize, myBoxSize / 2 + 1);
		else F2D.resize(myBoxSize, myBoxSize / 2 + 1);
	}

	if (fn_noise != "")
	{

		int optics_group = 0;
		DF.getValue(EMDL_IMAGE_OPTICS_GROUP, optics_group);

		// Make coloured noise image
		FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM(F2D)
		{
			int ires = ROUND(sqrt((RFLOAT)(kp*kp + ip*ip + jp*jp)));
			ires = XMIPP_MIN(ires, myBoxSize/2); // at freqs higher than Nyquist: use last sigma2 value

			RFLOAT sigma = sqrt(DIRECT_A1D_ELEM(model.sigma2_noise[optics_group], ires));
			DIRECT_A3D_ELEM(F2D, k, i, j).real += rnd_gaus(0., sigma);
			DIRECT_A3D_ELEM(F2D, k, i, j).imag += rnd_gaus(0., sigma);
		}
	}

	Fctf.resize(F2D);
	Fctf.initConstant(1.);

	// Apply CTF if necessary
	if (do_ctf || do_reconstruct_ctf)
	{

		// Also allow 3D CTF correction here
		if (data_dim == 3)
		{
			Image<RFLOAT> Ictf;
			FileName fn_ctf;
			if (!DF.getValue(EMDL_CTF_IMAGE, fn_ctf, p))
				REPORT_ERROR("ERROR: cannot find rlnCtfImage for 3D CTF correction!");
			Ictf.read(fn_ctf);

			// If there is a redundant half, get rid of it
			if (XSIZE(Ictf()) == YSIZE(Ictf()))
			{
				Ictf().setXmippOrigin();
				FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM(Fctf)
				{
					// Use negative kp,ip and jp indices, because the origin in the ctf_img lies half a pixel to the right of the actual center....
					DIRECT_A3D_ELEM(Fctf, k, i, j) = A3D_ELEM(Ictf(), -kp, -ip, -jp);
				}
			}
			// otherwise, just window the CTF to the current resolution
			else if (XSIZE(Ictf()) == YSIZE(Ictf()) / 2 + 1)
			{
				// If subtomos are not normalised MULTI is included and we don't need to read it
				if (ZSIZE(Ictf()) == YSIZE(Ictf()))
				{
					windowFourierTransform(Ictf(), Fctf, YSIZE(Fctf));
				}
				else if (ZSIZE(Ictf()) == YSIZE(Ictf())*2) // Subtomo multiplicity weights included in the CTF file
				{
					MultidimArray<RFLOAT> &Mctf = Ictf();
					long int max_r2 = (XSIZE(Mctf) - 1) * (XSIZE(Mctf) - 1);

					if (!normalised_subtomo || skip_subtomo_correction)
					{
						FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM(Fctf)
						{
							// Make sure windowed FT has nothing in the corners, otherwise we end up with an asymmetric FT!
							if (kp * kp + ip * ip + jp * jp <= max_r2)
							{
								FFTW_ELEM(Fctf, kp, ip, jp) = DIRECT_A3D_ELEM(Mctf, ((kp < 0) ? (kp + YSIZE(Mctf)) : (kp)), \
								((ip < 0) ? (ip + YSIZE(Mctf)) : (ip)), jp);
							}
							else
								FFTW_ELEM(Fctf, kp, ip, jp) = 0.;
						}
					}
					else
					{
						FstMulti.resize(F2D);
						do_subtomo_correction = true;
						FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM(Fctf)
						{
							// Make sure windowed FT has nothing in the corners, otherwise we end up with an asymmetric FT!
							if (kp * kp + ip * ip + jp * jp <= max_r2)
							{
								FFTW_ELEM(Fctf, kp, ip, jp) = DIRECT_A3D_ELEM(Mctf, ((kp < 0) ? (kp + YSIZE(Mctf)): (kp)), \
								((ip < 0) ? (ip + YSIZE(Mctf)) : (ip)), jp);
								FFTW_ELEM(FstMulti, kp, ip, jp) = DIRECT_A3D_ELEM(Mctf, ((kp < 0) ? (kp + ZSIZE(Mctf)) : (kp + YSIZE(Mctf))), \
								((ip < 0) ? (ip + YSIZE(Mctf)) : (ip)), jp);
							}
							else
							{
								FFTW_ELEM(Fctf, kp, ip, jp) = 0.;
								FFTW_ELEM(FstMulti, kp, ip, jp) = 0.;
							}
						}
					}
				}
			}
			// if dimensions are neither cubical nor FFTW, stop
			else
			{
				REPORT_ERROR("3D CTF volume must be either cubical or adhere to FFTW format!");
			}
		}
        else
        {
                CTF ctf;
                if (do_ignore_optics)
                {
                        ctf.read(DF, DF, p);
                }
                else
                {
                        ctf.readByGroup(DF, &obsModel, p);
                }

                ctf.getFftwImage(Fctf, isRect() ? rect_box_x : myBoxSize, isRect() ? rect_box_y : myBoxSize, myPixelSize,
                        ctf_phase_flipped, only_flip_phases,
                        intact_ctf_first_peak, true);

                if (!do_ignore_optics)
                {
                        obsModel.demodulatePhase(DF, p, F2D);
                        obsModel.divideByMtf(DF, p, F2D);
                }

                // Ewald-sphere curvature correction
if (do_ewald)
	{
		applyCTFPandCTFQ(F2D, ctf, transformer, F2DP, F2DQ, skip_mask);

		if (!skip_weighting)
		{
			// Also calculate W, store again in Fctf
			ctf.applyWeightEwaldSphereCurvature_noAniso(Fctf, myBoxSize, myBoxSize, myPixelSize, mask_diameter);
		}

		// Also calculate the radius of the Ewald sphere (in pixels)
		r_ewald_sphere = myBoxSize * myPixelSize / ctf.lambda;
	}
        }
        }

        // Subtract reference projection
        if (fn_sub != "")
	{
		Fsub.resize(F2D);
		projector.get2DFourierTransform(Fsub, A3D);

		// Apply CTF if necessary
		if (do_ctf)
		{
			FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Fsub)
			{
				DIRECT_MULTIDIM_ELEM(Fsub, n) *= DIRECT_MULTIDIM_ELEM(Fctf, n);
			}
		}

		FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Fsub)
		{
			DIRECT_MULTIDIM_ELEM(F2D, n) -= DIRECT_MULTIDIM_ELEM(Fsub, n);
		}
	// Back-project difference image
#pragma omp critical(backproject)
	backprojector.set2DFourierTransform(F2D, A3D);
	}
	else
	{
		if (do_reconstruct_ctf)
		{
			FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(F2D)
			{
				DIRECT_MULTIDIM_ELEM(F2D, n)  = DIRECT_MULTIDIM_ELEM(Fctf, n);
				if (do_reconstruct_ctf2)
					DIRECT_MULTIDIM_ELEM(F2D, n) *= DIRECT_MULTIDIM_ELEM(Fctf, n);
				DIRECT_MULTIDIM_ELEM(Fctf, n) = 1.;
			}
		}

		if (read_weights)
		{
			std::string name, fullName;

			DF.getValue(EMDL_IMAGE_NAME, fullName, 0);
			name = fullName.substr(fullName.find("@")+1);

			if (image_path != "")
			{
				name = image_path + "/" + name.substr(name.find_last_of("/")+1);
			}

			std::string wghName = name;
			wghName = wghName.substr(0, wghName.find_last_of('.')) + "_weight.mrc";

			Image<RFLOAT> wgh;
			wgh.read(wghName);

			if (   Fctf.ndim != wgh().ndim
			    || Fctf.zdim != wgh().zdim
			    || Fctf.ydim != wgh().ydim
			    || Fctf.xdim != wgh().xdim)
			{
				REPORT_ERROR(wghName + " and " + name + " are of unequal size.\n");
			}

			for (long int n = 0; n < Fctf.ndim; n++)
			for (long int z = 0; z < Fctf.zdim; z++)
			for (long int y = 0; y < Fctf.ydim; y++)
			for (long int x = 0; x < Fctf.xdim; x++)
			{
				DIRECT_NZYX_ELEM(Fctf, n, z, y, x) *= DIRECT_NZYX_ELEM(wgh(), n, z, y, x);
			}
		}

		DIRECT_A2D_ELEM(F2D, 0, 0) = 0.0;

		if (do_ewald)
		{
			Matrix2D<RFLOAT> magMat;

			if (!do_ignore_optics && obsModel.hasMagMatrices)
			{
				magMat = obsModel.getMagMatrix(opticsGroup);
			}
			else
			{
				magMat = Matrix2D<RFLOAT>(2,2);
				magMat.initIdentity();
			}

#pragma omp critical(backproject)
	{
	backprojector.set2DFourierTransform(F2DP, A3D, &Fctf, r_ewald_sphere, true, &magMat);
	backprojector.set2DFourierTransform(F2DQ, A3D, &Fctf, r_ewald_sphere, false, &magMat);
	}
		}
		else
		{
			if (do_ctf)
			{
				FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(F2D)
				{
					if (!ctf_premultiplied)
						DIRECT_MULTIDIM_ELEM(F2D, n) *= DIRECT_MULTIDIM_ELEM(Fctf, n);
					DIRECT_MULTIDIM_ELEM(Fctf, n) *= DIRECT_MULTIDIM_ELEM(Fctf, n);
				}
			}
		if (tls_bp_slot != NULL)
		{
			// F2D and Fctf were written directly into tls_bp_slot
			tls_bp_slot->A = A3D;
			tls_bp_slot->used = true;
		}
		else
		{
		#pragma omp critical(backproject)
		backprojector.set2DFourierTransform(F2D, A3D, &Fctf);
		}
		}
	}


}

void Reconstructor::reconstruct()
{
	bool do_map = false;
	bool do_use_fsc = false;
	MultidimArray<RFLOAT> fsc, dummy;
	Image<RFLOAT> vol;
	fsc.resize(output_boxsize/2+1);

	if (fn_fsc != "")
	{
		do_map = true;
		do_use_fsc =true;
		MetaDataTable MDfsc;
		MDfsc.read(fn_fsc);
		FOR_ALL_OBJECTS_IN_METADATA_TABLE(MDfsc)
		{
			int idx;
			RFLOAT val;
			MDfsc.getValue(EMDL_SPECTRAL_IDX, idx);
			MDfsc.getValue(EMDL_MLMODEL_FSC_HALVES_REF, val);
			fsc(idx) = val;
		}
	}

	if (verb > 0)
		std::cout << " + Starting the reconstruction ..." << std::endl;

#ifdef _OPENMP
	omp_set_num_threads(nr_threads);
#endif
	backprojector.symmetrise(nr_helical_asu, helical_twist, helical_rise/angpix, nr_threads);

	if (do_reconstruct_ctf)
	{

		vol().initZeros(ctf_dim, ctf_dim, ctf_dim);
		vol().setXmippOrigin();

		FOR_ALL_ELEMENTS_IN_ARRAY3D(vol())
		{
			int jp = j;
			int ip = i;
			int kp = k;

			// for negative j's: use inverse
			if (j < 0)
			{
				jp = -j;
				ip = -i;
				kp = -k;
			}

			if (jp >= STARTINGX(backprojector.data) && jp <= FINISHINGX(backprojector.data) &&
					ip >= STARTINGY(backprojector.data) && ip <= FINISHINGY(backprojector.data) &&
					kp >= STARTINGZ(backprojector.data) && kp <= FINISHINGZ(backprojector.data))
			{
				if (A3D_ELEM(backprojector.weight, kp, ip, jp) > 0.)
				{
					A3D_ELEM(vol(), k, i, j) = A3D_ELEM(backprojector.data, kp, ip, jp) / A3D_ELEM(backprojector.weight, kp, ip, jp);
					if (do_reconstruct_ctf2)
						A3D_ELEM(vol(), k, i, j) = sqrt(A3D_ELEM(vol(), k, i, j));
				}
			}
		}
	}
	else
	{

		if (do_debug)
		{
			Image<RFLOAT> It;
			FileName fn_tmp = fn_out.withoutExtension();
			It().resize(backprojector.data);
			FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(It())
			{
				DIRECT_MULTIDIM_ELEM(It(), n) = (DIRECT_MULTIDIM_ELEM(backprojector.data, n)).real;
			}
			It.write(fn_tmp+"_data_real.mrc");
			FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(It())
			{
				DIRECT_MULTIDIM_ELEM(It(), n) = (DIRECT_MULTIDIM_ELEM(backprojector.data, n)).imag;
			}
			It.write(fn_tmp+"_data_imag.mrc");
			It()=backprojector.weight;
			It.write(fn_tmp+"_weight.mrc");
		}

		MultidimArray<RFLOAT> tau2;
		if (do_use_fsc) backprojector.updateSSNRarrays(1., tau2, dummy, dummy, dummy, fsc, do_use_fsc, true);

		if (do_external_reconstruct)
		{
			FileName fn_root = fn_out.withoutExtension();
			backprojector.externalReconstruct(vol(),
					fn_root,
					tau2, dummy, dummy, dummy, false, 1., 1);
		}
		else
		{
			backprojector.reconstruct(vol(), iter, do_map, tau2);
		}
	}


// Helical symmetry in real space as well, as relion_refine does: each voxel within the tube the average of
// its symmetry copies in the central part along Z, the map outside the tube zero (soft edge)
if (!do_reconstruct_ctf && helical_outer_diameter > 0. && helical_rise > 0. && vol().getDim() == 3)
{
	const int box = std::min(XSIZE(vol()), std::min(YSIZE(vol()), ZSIZE(vol())));
	const RFLOAT sphere_radius_A = (box / 2 - width_mask_edge - 1) * angpix;   // half length along Z: as long as the box allows
	if (verb > 0)
		std::cout << " + Imposing helical symmetry in real space within a tube of " << helical_outer_diameter
		          << " A, from the central " << helical_z_percentage * 100. << "% along Z ..." << std::endl;
	vol().setXmippOrigin();
	imposeHelicalSymmetryInRealSpace(vol(), angpix, sphere_radius_A,
	                                 helical_inner_diameter / 2., helical_outer_diameter / 2.,
	                                 helical_z_percentage, helical_rise, helical_twist, width_mask_edge,
	                                 false, 0, true);   // a cylinder: the whole length of the box
}

vol.setSamplingRateInHeader(angpix);
if (do_invert_contrast)
	invert_contrast(vol);
vol.write(fn_out);
	if (verb > 0)
		std::cout << " + Done! Written output map in: "<<fn_out<<std::endl;


}

void Reconstructor::applyCTFPandCTFQ(MultidimArray<Complex> &Fin, CTF &ctf, FourierTransformer &transformer,
		MultidimArray<Complex> &outP, MultidimArray<Complex> &outQ, bool skip_mask)
{
	//FourierTransformer transformer;
	outP.resize(Fin);
	outQ.resize(Fin);
	float angle_step = 180./nr_sectors;
	for (float angle = 0.; angle < 180.;  angle +=angle_step)
	{
		MultidimArray<Complex> CTFP(Fin), Fapp(Fin);
		MultidimArray<RFLOAT> Iapp(YSIZE(Fin), YSIZE(Fin));
		// Two passes: one for CTFP, one for CTFQ
		for (int ipass = 0; ipass < 2; ipass++)
		{
			bool is_my_positive = (ipass == 1) ? is_reverse : !is_reverse;

			// Get CTFP and multiply the Fapp with it
			ctf.getCTFPImage(CTFP, YSIZE(Fin), YSIZE(Fin), angpix, is_my_positive, angle);

			Fapp = Fin * CTFP; // element-wise complex multiplication!

			if (!skip_mask)
			{
				// inverse transform and mask out the particle....
				CenterFFTbySign(Fapp);
				transformer.inverseFourierTransform(Fapp, Iapp);

				softMaskOutsideMap(Iapp, ROUND(mask_diameter/(angpix*2.)), (RFLOAT)width_mask_edge);

				// Back into Fourier-space
				transformer.FourierTransform(Iapp, Fapp, false); // false means: leave Fapp in the transformer
				CenterFFTbySign(Fapp);
			}

			// First time round: resize the output arrays
			if (ipass == 0 && fabs(angle) < XMIPP_EQUAL_ACCURACY)
			{
				outP.resize(Fapp);
				outQ.resize(Fapp);
			}

			// Now set back the right parts into outP (first pass) or outQ (second pass)
			float anglemin = angle + 90. - (0.5*angle_step);
			float anglemax = angle + 90. + (0.5*angle_step);

			// angles larger than 180
			bool is_angle_reverse = false;
			if (anglemin >= 180.)
			{
				anglemin -= 180.;
				anglemax -= 180.;
				is_angle_reverse = true;
			}
			MultidimArray<Complex> *myCTFPorQ, *myCTFPorQb;
			if (is_angle_reverse)
			{
				myCTFPorQ  = (ipass == 0) ? &outQ : &outP;
				myCTFPorQb = (ipass == 0) ? &outP : &outQ;
			}
			else
			{
				myCTFPorQ  = (ipass == 0) ? &outP : &outQ;
				myCTFPorQb = (ipass == 0) ? &outQ : &outP;
			}

			// Deal with sectors with the Y-axis in the middle of the sector...
			bool do_wrap_max = false;
			if (anglemin < 180. && anglemax > 180.)
			{
				anglemax -= 180.;
				do_wrap_max = true;
			}

			// use radians instead of degrees
			anglemin = DEG2RAD(anglemin);
			anglemax = DEG2RAD(anglemax);
			FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM2D(CTFP)
			{
				RFLOAT x = (RFLOAT)jp;
				RFLOAT y = (RFLOAT)ip;
				RFLOAT myangle = (x*x+y*y > 0) ? acos(std::max(-1.0, std::min(1.0, y/sqrt(x*x+y*y)))) : 0; // dot-product with Y-axis: (0,1)
				// Only take the relevant sector now...
				if (do_wrap_max)
				{
					if (myangle >= anglemin)
						DIRECT_A2D_ELEM(*myCTFPorQ, i, j) = DIRECT_A2D_ELEM(Fapp, i, j);
					else if (myangle < anglemax)
						DIRECT_A2D_ELEM(*myCTFPorQb, i, j) = DIRECT_A2D_ELEM(Fapp, i, j);
				}
				else
				{
					if (myangle >= anglemin && myangle < anglemax)
						DIRECT_A2D_ELEM(*myCTFPorQ, i, j) = DIRECT_A2D_ELEM(Fapp, i, j);
				}
			}
		}
	}
}
