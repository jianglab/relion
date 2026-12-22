/*
 * tests/unit/test_pipeline_jobs.cpp
 *
 * Unit tests for RelionJob option registration and command generation.
 * These guard against regressions in joboption definitions and the
 * command-line flags that getCommands*() emits.
 */

#include <catch2/catch.hpp>

#include "src/pipeline_jobs.h"
#include "src/pipeline_control.h"

#include <climits>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>
#include <unistd.h>
#include <sys/stat.h>

static bool generateCommand(RelionJob &job, std::string &command)
{
	std::string outputname, final_command, error_message;
	std::vector<std::string> commands;
	bool ok = job.getCommands(outputname, commands, final_command,
	                           false, 1, error_message);
	if (ok && !commands.empty())
		command = commands[0];
	return ok;
}

// ---------------------------------------------------------------------------
// Reconstruct3D
// ---------------------------------------------------------------------------

TEST_CASE("Reconstruct3D: cache_dir and cache_copy_threads options exist",
          "[pipeline][reconstruct3d]")
{
	RelionJob job;
	job.clear();
	job.initialise(PROC_RECONSTRUCT3D);
	REQUIRE(job.joboptions.find("cache_dir") != job.joboptions.end());
	REQUIRE(job.joboptions.find("cache_copy_threads") != job.joboptions.end());
}

TEST_CASE("Reconstruct3D: fused-extraction options emit flags only when asked",
          "[pipeline][reconstruct3d][fused]")
{
	RelionJob job;
	job.clear();
	job.initialise(PROC_RECONSTRUCT3D);
	job.label = get_proc_label(job.type);
	job.joboptions["fn_img"].setString("particles.star");
	job.joboptions["nr_mpi"].setString("1");
	job.joboptions["nr_threads"].setString("1");
	job.joboptions["do_queue"].setString("No");
	REQUIRE(job.joboptions.find("do_fused") != job.joboptions.end());
	REQUIRE_FALSE(job.joboptions["do_fused"].getBoolean());

	std::string command;
	REQUIRE(generateCommand(job, command));
	REQUIRE(command.find("--fused_extract") == std::string::npos);
	REQUIRE(command.find("--box_x") == std::string::npos);

	job.joboptions["do_fused"].setString("Yes");
	job.joboptions["fused_angpix"].setString("2.5");
	job.joboptions["fused_box_x"].setString("200");
	job.joboptions["fused_box_y"].setString("96");
	REQUIRE(generateCommand(job, command));
	REQUIRE(command.find(" --fused_extract") != std::string::npos);
	REQUIRE(command.find(" --angpix 2.5") != std::string::npos);
	REQUIRE(command.find(" --box_x 200") != std::string::npos);
	REQUIRE(command.find(" --box_y 96") != std::string::npos);

	// -1 means "take from the stored particles": no flag
	job.joboptions["fused_angpix"].setString("-1");
	job.joboptions["fused_box_x"].setString("-1");
	job.joboptions["fused_box_y"].setString("-1");
	REQUIRE(generateCommand(job, command));
	REQUIRE(command.find(" --fused_extract") != std::string::npos);
	REQUIRE(command.find("--angpix") == std::string::npos);
	REQUIRE(command.find("--box_x") == std::string::npos);
}

// ---------------------------------------------------------------------------
// MultiBody
// ---------------------------------------------------------------------------

TEST_CASE("MultiBody: cache_dir and cache_copy_threads options exist",
          "[pipeline][multibody]")
{
	RelionJob job;
	job.clear();
	job.initialise(PROC_MULTIBODY);
	REQUIRE(job.joboptions.find("cache_dir") != job.joboptions.end());
	REQUIRE(job.joboptions.find("cache_copy_threads") != job.joboptions.end());
}

// ---------------------------------------------------------------------------
// Class3D
// ---------------------------------------------------------------------------

TEST_CASE("Class3D: cache_dir and cache_copy_threads options exist",
          "[pipeline][class3d]")
{
	RelionJob job;
	job.clear();
	job.initialise(PROC_3DCLASS);
	REQUIRE(job.joboptions.find("cache_dir") != job.joboptions.end());
	REQUIRE(job.joboptions.find("cache_copy_threads") != job.joboptions.end());
}

// ---------------------------------------------------------------------------
// Class/half-map alignment flags
//
// These exist because the underlying bug was invisible: --align_classes and
// --align_halves default to on, but unchecking the GUI box emitted nothing at
// all, so the job kept aligning.  Assert that the negative flag is emitted, not
// merely that the positive one is.
// ---------------------------------------------------------------------------

TEST_CASE("Class3D: align-classes checkbox emits a flag either way",
          "[pipeline][class3d]")
{
	RelionJob job;
	job.clear();
	job.initialise(PROC_3DCLASS);
	job.label = get_proc_label(job.type);
	job.joboptions["fn_img"].setString("particles.star");
	job.joboptions["fn_ref"].setString("ref.mrc");
	job.joboptions["do_em"].setString("Yes");
	job.joboptions["do_grad"].setString("No");
	job.joboptions["nr_mpi"].setString("1");
	job.joboptions["nr_threads"].setString("1");
	job.joboptions["do_queue"].setString("No");
	job.joboptions["scratch_dir"].setString("");
	REQUIRE(job.joboptions.find("do_align") != job.joboptions.end());
	// Aligning classes to the largest is the default
	REQUIRE(job.joboptions["do_align"].getBoolean());

	std::string command;
	REQUIRE(generateCommand(job, command));
	REQUIRE(command.find(" --align_classes ") != std::string::npos);
	REQUIRE(command.find(" --dont_align_classes ") == std::string::npos);

	job.joboptions["do_align"].setString("No");
	command.clear();
	REQUIRE(generateCommand(job, command));
	REQUIRE(command.find(" --dont_align_classes ") != std::string::npos);
}

TEST_CASE("Class3D: coarser-sampling-early checkbox is on by default and emits a flag either way",
          "[pipeline][class3d]")
{
	RelionJob job;
	job.clear();
	job.initialise(PROC_3DCLASS);
	job.label = get_proc_label(job.type);
	job.joboptions["fn_img"].setString("particles.star");
	job.joboptions["fn_ref"].setString("ref.mrc");
	job.joboptions["do_em"].setString("Yes");
	job.joboptions["do_grad"].setString("No");
	job.joboptions["nr_mpi"].setString("1");
	job.joboptions["nr_threads"].setString("1");
	job.joboptions["do_queue"].setString("No");
	job.joboptions["scratch_dir"].setString("");
	REQUIRE(job.joboptions["coarse_early"].getBoolean());

	std::string command;
	REQUIRE(generateCommand(job, command));
	REQUIRE(command.find(" --coarse_early") != std::string::npos);
	REQUIRE(command.find(" --dont_coarse_early") == std::string::npos);

	job.joboptions["coarse_early"].setString("No");
	command.clear();
	REQUIRE(generateCommand(job, command));
	REQUIRE(command.find(" --dont_coarse_early") != std::string::npos);
}

TEST_CASE("Class3D: GPU with skipped alignment is on by default, RELION_GPU_SKIP_ALIGN=0 refuses it",
          "[pipeline][class3d]")
{
	RelionJob job;
	job.clear();
	job.initialise(PROC_3DCLASS);
	job.label = get_proc_label(job.type);
	job.joboptions["fn_img"].setString("particles.star");
	job.joboptions["fn_ref"].setString("ref.mrc");
	job.joboptions["do_em"].setString("Yes");
	job.joboptions["do_grad"].setString("No");
	job.joboptions["nr_mpi"].setString("1");
	job.joboptions["nr_threads"].setString("1");
	job.joboptions["do_queue"].setString("No");
	job.joboptions["scratch_dir"].setString("");
	job.joboptions["dont_skip_align"].setString("No");
	job.joboptions["use_gpu"].setString("Yes");
	job.joboptions["gpu_ids"].setString("0");

	const char *saved = getenv("RELION_GPU_SKIP_ALIGN");
	const std::string saved_value = saved ? saved : "";

	unsetenv("RELION_GPU_SKIP_ALIGN");
	std::string command;
	bool ok = generateCommand(job, command);
	REQUIRE(ok);
	REQUIRE(command.find(" --skip_align ") != std::string::npos);
	REQUIRE(command.find(" --gpu \"0\"") != std::string::npos);

	setenv("RELION_GPU_SKIP_ALIGN", "0", 1);
	command.clear();
	ok = generateCommand(job, command);
	if (saved) setenv("RELION_GPU_SKIP_ALIGN", saved_value.c_str(), 1);
	else unsetenv("RELION_GPU_SKIP_ALIGN");
	REQUIRE_FALSE(ok);
}

TEST_CASE("Refine3D: align-halves checkbox emits a flag either way",
          "[pipeline][refine3d]")
{
	RelionJob job;
	job.clear();
	job.initialise(PROC_3DAUTO);
	job.label = get_proc_label(job.type);
	job.joboptions["fn_img"].setString("particles.star");
	job.joboptions["fn_ref"].setString("ref.mrc");
	job.joboptions["nr_mpi"].setString("3");
	job.joboptions["nr_threads"].setString("1");
	job.joboptions["do_queue"].setString("No");
	job.joboptions["scratch_dir"].setString("");
	REQUIRE(job.joboptions.find("do_align_halves") != job.joboptions.end());
	// Aligning the two half-maps to each other is the default
	REQUIRE(job.joboptions["do_align_halves"].getBoolean());

	std::string command;
	REQUIRE(generateCommand(job, command));
	REQUIRE(command.find(" --align_halves ") != std::string::npos);
	REQUIRE(command.find(" --dont_align_halves ") == std::string::npos);

	job.joboptions["do_align_halves"].setString("No");
	command.clear();
	REQUIRE(generateCommand(job, command));
	REQUIRE(command.find(" --dont_align_halves ") != std::string::npos);
}

TEST_CASE("Refine3D: half-sets by micrograph is off by default and only passed to new runs",
          "[pipeline][refine3d]")
{
	RelionJob job;
	job.clear();
	job.initialise(PROC_3DAUTO);
	job.label = get_proc_label(job.type);
	job.joboptions["fn_img"].setString("particles.star");
	job.joboptions["fn_ref"].setString("ref.mrc");
	job.joboptions["nr_mpi"].setString("3");
	job.joboptions["nr_threads"].setString("1");
	job.joboptions["do_queue"].setString("No");
	job.joboptions["scratch_dir"].setString("");
	REQUIRE(job.joboptions.find("do_halves_by_micrograph") != job.joboptions.end());

	std::string command;
	REQUIRE(generateCommand(job, command));
	REQUIRE(command.find("--halves_by_micrograph") == std::string::npos);

	job.joboptions["do_halves_by_micrograph"].setString("Yes");
	command.clear();
	REQUIRE(generateCommand(job, command));
	REQUIRE(command.find(" --split_random_halves --halves_by_micrograph ") != std::string::npos);

	// The half-sets of a continued run are in its data.star
	job.is_continue = true;
	job.joboptions["fn_cont"].setString("Refine3D/job001/run_it005_optimiser.star");
	command.clear();
	REQUIRE(generateCommand(job, command));
	REQUIRE(command.find("--halves_by_micrograph") == std::string::npos);
}

TEST_CASE("Class3D and Refine3D: the unmasked-maps checkbox is on by default and adds --write_unmasked_maps, also in a continuation",
          "[pipeline][class3d][refine3d]")
{
	for (int type : {PROC_3DCLASS, PROC_3DAUTO})
	{
		INFO("job type " << type);
		RelionJob job;
		job.clear();
		job.initialise(type);
		job.label = get_proc_label(job.type);
		job.joboptions["fn_img"].setString("particles.star");
		job.joboptions["fn_ref"].setString("ref.mrc");
		if (type == PROC_3DCLASS)
		{
			job.joboptions["do_em"].setString("Yes");
			job.joboptions["do_grad"].setString("No");
		}
		job.joboptions["nr_mpi"].setString(type == PROC_3DAUTO ? "3" : "1");
		job.joboptions["nr_threads"].setString("1");
		job.joboptions["do_queue"].setString("No");
		job.joboptions["scratch_dir"].setString("");
		REQUIRE(job.joboptions.find("do_write_unmasked") != job.joboptions.end());
		REQUIRE(job.joboptions["do_write_unmasked"].getBoolean());

		std::string command;
		REQUIRE(generateCommand(job, command));
		CHECK(command.find(" --write_unmasked_maps") != std::string::npos);

		job.joboptions["do_write_unmasked"].setString("No");
		command.clear();
		REQUIRE(generateCommand(job, command));
		CHECK(command.find("--write_unmasked_maps") == std::string::npos);

		job.joboptions["do_write_unmasked"].setString("Yes");

		// The option is not in the optimiser.star, so a continuation gives it again
		job.is_continue = true;
		job.joboptions["fn_cont"].setString(type == PROC_3DAUTO ? "Refine3D/job001/run_it005_optimiser.star"
		                                                        : "Class3D/job001/run_it005_optimiser.star");
		command.clear();
		REQUIRE(generateCommand(job, command));
		CHECK(command.find(" --continue ") != std::string::npos);
		CHECK(command.find(" --write_unmasked_maps") != std::string::npos);
	}
}

TEST_CASE("Extract: virtual-particles checkbox emits a flag either way",
          "[pipeline][extract]")
{
	RelionJob job;
	job.clear();
	job.initialise(PROC_EXTRACT);
	job.label = get_proc_label(job.type);
	job.joboptions["star_mics"].setString("CtfFind/job003/micrographs_ctf.star");
	job.joboptions["coords_suffix"].setString("AutoPick/job006/autopick.star");
	job.joboptions["nr_mpi"].setString("1");
	job.joboptions["do_queue"].setString("No");
	REQUIRE(job.joboptions.find("do_virtual") != job.joboptions.end());

	// Explicit both ways, so the job does not depend on the environment it
	// happens to run in (RELION_VIRTUAL_PARTICLES only sets the GUI default)
	job.joboptions["do_virtual"].setString("Yes");
	std::string command;
	REQUIRE(generateCommand(job, command));
	REQUIRE(command.find(" --virtual ") != std::string::npos);
	REQUIRE(command.find(" --no_virtual ") == std::string::npos);

	job.joboptions["do_virtual"].setString("No");
	command.clear();
	REQUIRE(generateCommand(job, command));
	REQUIRE(command.find(" --no_virtual ") != std::string::npos);
}

TEST_CASE("Extract: CTF premultiplication is on by default, off for rectangular and rotated boxes",
          "[pipeline][extract]")
{
	RelionJob job;
	job.clear();
	job.initialise(PROC_EXTRACT);
	job.label = get_proc_label(job.type);
	job.joboptions["star_mics"].setString("CtfFind/job003/micrographs_ctf.star");
	job.joboptions["coords_suffix"].setString("AutoPick/job006/autopick.star");
	job.joboptions["nr_mpi"].setString("1");
	job.joboptions["do_queue"].setString("No");
	REQUIRE(job.joboptions["do_premultiply"].getBoolean());

	std::string command;
	REQUIRE(generateCommand(job, command));
	REQUIRE(command.find(" --premultiply_ctf --premultiply_extract_size auto ") != std::string::npos);

	job.joboptions["do_premultiply"].setString("No");
	command.clear();
	REQUIRE(generateCommand(job, command));
	REQUIRE(command.find("--premultiply") == std::string::npos);

	job.joboptions["do_premultiply"].setString("Yes");
	job.joboptions["do_rect_box"].setString("Yes");
	job.joboptions["extract_size_x"].setString("768");
	job.joboptions["extract_size_y"].setString("256");
	command.clear();
	REQUIRE(generateCommand(job, command));
	REQUIRE(command.find("--premultiply") == std::string::npos);

	job.joboptions["do_rect_box"].setString("No");
	job.joboptions["do_extract_helix"].setString("Yes");
	job.joboptions["do_rotate_horizontal"].setString("Yes");
	command.clear();
	REQUIRE(generateCommand(job, command));
	REQUIRE(command.find("--premultiply") == std::string::npos);
}

TEST_CASE("Extract and Polish: job STAR files from before the new defaults keep virtual and premultiplication off",
          "[pipeline][extract][polish]")
{
	unsetenv("RELION_VIRTUAL_PARTICLES");
	unsetenv("RELION_VIRTUAL_POLISH");
	for (int type : {PROC_EXTRACT, PROC_MOTIONREFINE})
	{
		RelionJob job;
		job.clear();
		job.initialise(type);
		job.label = get_proc_label(job.type);
		std::string fn = "old_defaults_" + integerToString(type) + "_" + integerToString((int)std::time(NULL)) + ".star";
		job.write(fn);

		// drop the rows of the options, as a job saved before they existed has none
		std::ifstream in(fn);
		std::string text, line;
		while (std::getline(in, line))
			if (line.find("do_virtual") == std::string::npos && line.find("do_premultiply") == std::string::npos
			    && line.find("do_ctf_multiply") == std::string::npos)
				text += line + "\n";
		in.close();
		std::ofstream(fn) << text;

		RelionJob loaded;
		loaded.clear();
		bool is_continue = false;
		REQUIRE(loaded.read(fn, is_continue, true));
		REQUIRE_FALSE(loaded.joboptions["do_virtual"].getBoolean());
		const char* premult = type == PROC_EXTRACT ? "do_premultiply" : "do_ctf_multiply";
		REQUIRE_FALSE(loaded.joboptions[premult].getBoolean());
		std::remove(fn.c_str());
	}
}

TEST_CASE("Extract: rectangular box and rotation options are emitted only when used",
          "[pipeline][extract]")
{
	RelionJob job;
	job.clear();
	job.initialise(PROC_EXTRACT);
	job.label = get_proc_label(job.type);
	job.joboptions["star_mics"].setString("CtfFind/job003/micrographs_ctf.star");
	job.joboptions["coords_suffix"].setString("AutoPick/job006/autopick.star");
	job.joboptions["nr_mpi"].setString("1");
	job.joboptions["do_queue"].setString("No");

	std::string command;
	REQUIRE(generateCommand(job, command));
	REQUIRE(command.find(" --extract_size ") != std::string::npos);
	REQUIRE(command.find("--extract_size_x") == std::string::npos);
	REQUIRE(command.find("--extract_size_y") == std::string::npos);
	REQUIRE(command.find("--rotate_to_horizontal") == std::string::npos);
	REQUIRE(command.find("--interpolation") == std::string::npos);

	job.joboptions["do_rect_box"].setString("Yes");
	job.joboptions["extract_size_x"].setString("768");
	job.joboptions["extract_size_y"].setString("256");
	command.clear();
	REQUIRE(generateCommand(job, command));
	REQUIRE(command.find(" --extract_size_x 768") != std::string::npos);
	REQUIRE(command.find(" --extract_size_y 256") != std::string::npos);
	REQUIRE(command.find(" --extract_size ") == std::string::npos);
	REQUIRE(command.find("--rotate_to_horizontal") == std::string::npos);

	job.joboptions["do_extract_helix"].setString("Yes");
	job.joboptions["do_rotate_horizontal"].setString("Yes");
	job.joboptions["extract_interpolation"].setString("cubic");
	command.clear();
	REQUIRE(generateCommand(job, command));
	REQUIRE(command.find(" --rotate_to_horizontal --interpolation cubic") != std::string::npos);

	// A rectangular box is downscaled by a factor (the re-scaled size is for square boxes);
	// both sides must stay even whole numbers, which is checked before the job runs
	job.joboptions["do_rescale"].setString("Yes");
	job.joboptions["rescale"].setString("384");
	job.joboptions["rescale_factor"].setString("2");
	job.joboptions["do_norm"].setString("Yes");
	job.joboptions["bg_diameter"].setString("200");
	command.clear();
	REQUIRE(generateCommand(job, command));
	REQUIRE(command.find(" --downscale_factor 2") != std::string::npos);
	REQUIRE(command.find(" --scale ") == std::string::npos);
	REQUIRE(command.find(" --bg_radius 50") != std::string::npos); // 200 / 2 pixels before, halved

	job.joboptions["rescale_factor"].setString("3");      // 256 / 3 rows
	command.clear();
	REQUIRE_FALSE(generateCommand(job, command));
	{
		std::string outputname, final_command, error_message;
		std::vector<std::string> commands;
		REQUIRE_FALSE(job.getCommands(outputname, commands, final_command, false, 1, error_message));
		REQUIRE(error_message.find("2.97674 (258 x 86)") != std::string::npos);
	}

	job.joboptions["rescale_factor"].setString("2");
	job.joboptions["extract_size_y"].setString("250");   // 125 rows
	command.clear();
	REQUIRE_FALSE(generateCommand(job, command));

	// A square box is still re-scaled to a size
	job.joboptions["do_rect_box"].setString("No");
	job.joboptions["extract_size"].setString("256");
	command.clear();
	REQUIRE(generateCommand(job, command));
	REQUIRE(command.find(" --scale 384") != std::string::npos);
	REQUIRE(command.find("--downscale_factor") == std::string::npos);
}

// relion_refine deletes old iteration files unless told to keep them; every
// refinement job must say which, so the job does what its GUI box shows even
// when RELION_KEEP_ALL_ITERATIONS changes relion_refine's own default.
static void setUpRefineJob(RelionJob &job, int type)
{
	job.clear();
	job.initialise(type);
	job.label = get_proc_label(job.type);
	job.joboptions["fn_img"].setString("particles.star");
	if (job.joboptions.find("fn_ref") != job.joboptions.end())
		job.joboptions["fn_ref"].setString("ref.mrc");
	if (job.joboptions.find("do_grad") != job.joboptions.end())
		job.joboptions["do_grad"].setString("No");
	if (job.joboptions.find("do_em") != job.joboptions.end())
		job.joboptions["do_em"].setString("Yes");
	job.joboptions["nr_mpi"].setString(type == PROC_3DAUTO ? "3" : "1");
	job.joboptions["nr_threads"].setString("1");
	job.joboptions["do_queue"].setString("No");
	job.joboptions["scratch_dir"].setString("");
}

TEST_CASE("Refinement jobs: keep-all-iterations emits a flag either way",
          "[pipeline][keep_iterations]")
{
	unsetenv("RELION_KEEP_ALL_ITERATIONS");
	const int types[] = {PROC_2DCLASS, PROC_INIMODEL, PROC_3DCLASS, PROC_3DAUTO};
	for (int t : types)
	{
		INFO("job type " << t);
		RelionJob job;
		setUpRefineJob(job, t);
		REQUIRE(job.joboptions.find("keep_all_iter") != job.joboptions.end());
		// Pruning old iterations is the default
		REQUIRE_FALSE(job.joboptions["keep_all_iter"].getBoolean());

		std::string command;
		REQUIRE(generateCommand(job, command));
		REQUIRE(command.find(" --dont_keep_all_iterations") != std::string::npos);
		REQUIRE(command.find(" --keep_all_iterations") == std::string::npos);

		job.joboptions["keep_all_iter"].setString("Yes");
		command.clear();
		REQUIRE(generateCommand(job, command));
		REQUIRE(command.find(" --keep_all_iterations") != std::string::npos);
		REQUIRE(command.find(" --dont_keep_all_iterations") == std::string::npos);
	}
}

TEST_CASE("Refinement jobs: RELION_KEEP_ALL_ITERATIONS sets the GUI default",
          "[pipeline][keep_iterations]")
{
	setenv("RELION_KEEP_ALL_ITERATIONS", "1", 1);
	RelionJob job;
	setUpRefineJob(job, PROC_3DCLASS);
	REQUIRE(job.joboptions["keep_all_iter"].getBoolean());
	std::string command;
	REQUIRE(generateCommand(job, command));
	REQUIRE(command.find(" --keep_all_iterations") != std::string::npos);
	unsetenv("RELION_KEEP_ALL_ITERATIONS");
}

TEST_CASE("Refinement jobs: the mask diameter defaults to automatic (-1, the largest that fits the box)",
          "[pipeline]")
{
	const int types[] = {PROC_2DCLASS, PROC_INIMODEL, PROC_3DCLASS, PROC_3DAUTO};
	for (int t : types)
	{
		INFO("job type " << t);
		RelionJob job;
		setUpRefineJob(job, t);
		std::string command;
		REQUIRE(generateCommand(job, command));
		REQUIRE(command.find(" --particle_diameter -1 ") != std::string::npos);
	}
}

TEST_CASE("Refinement jobs: masks along the length of rectangular boxes only when asked",
          "[pipeline][rectangular]")
{
	const int types[] = {PROC_2DCLASS, PROC_3DCLASS, PROC_3DAUTO};
	for (int t : types)
	{
		INFO("job type " << t);
		RelionJob job;
		setUpRefineJob(job, t);
		REQUIRE_FALSE(job.joboptions["do_rect_mask_length"].getBoolean());
		std::string command;
		REQUIRE(generateCommand(job, command));
		REQUIRE(command.find("--rect_mask_length") == std::string::npos);

		job.joboptions["do_rect_mask_length"].setString("Yes");
		command.clear();
		REQUIRE(generateCommand(job, command));
		REQUIRE(command.find(" --rect_mask_length") != std::string::npos);
	}
}

// Polish: virtual polished particles, always passed explicitly
static void setUpPolishJob(RelionJob &job)
{
	job.clear();
	job.initialise(PROC_MOTIONREFINE);
	job.label = get_proc_label(job.type);
	job.joboptions["fn_mic"].setString("MotionCorr/job002/corrected_micrographs.star");
	job.joboptions["fn_data"].setString("Refine3D/job003/run_data.star");
	job.joboptions["fn_post"].setString("PostProcess/job004/postprocess.star");
	job.joboptions["do_param_optim"].setString("No");
	job.joboptions["do_polish"].setString("Yes");
	job.joboptions["do_own_params"].setString("Yes");
	job.joboptions["nr_mpi"].setString("1");
	job.joboptions["nr_threads"].setString("1");
	job.joboptions["do_queue"].setString("No");
}

TEST_CASE("Polish: virtual polished particles emit a flag either way", "[pipeline][polish]")
{
	unsetenv("RELION_VIRTUAL_POLISH");
	RelionJob job;
	setUpPolishJob(job);
	REQUIRE(job.joboptions["do_virtual"].getBoolean());        // on by default
	REQUIRE(job.joboptions["do_ctf_multiply"].getBoolean());

	std::string command;
	REQUIRE(generateCommand(job, command));
	REQUIRE(command.find(" --virtual") != std::string::npos);
	REQUIRE(command.find("--no_virtual") == std::string::npos);
	REQUIRE(command.find(" --ctf_multiply") != std::string::npos);

	job.joboptions["do_virtual"].setString("No");
	job.joboptions["do_ctf_multiply"].setString("No");
	command.clear();
	REQUIRE(generateCommand(job, command));
	REQUIRE(command.find(" --no_virtual") != std::string::npos);
	REQUIRE(command.find("--ctf_multiply") == std::string::npos);

	// RELION_VIRTUAL_POLISH=0 makes No the default
	setenv("RELION_VIRTUAL_POLISH", "0", 1);
	RelionJob job2;
	setUpPolishJob(job2);
	REQUIRE_FALSE(job2.joboptions["do_virtual"].getBoolean());
	unsetenv("RELION_VIRTUAL_POLISH");
}

// MotionCorr: how micrographs are stored, always passed explicitly
static void setUpMotioncorrJob(RelionJob &job)
{
	job.clear();
	job.initialise(PROC_MOTIONCORR);
	job.label = get_proc_label(job.type);
	job.joboptions["input_star_mics"].setString("Import/job001/movies.star");
	job.joboptions["nr_mpi"].setString("1");
	job.joboptions["nr_threads"].setString("1");
	job.joboptions["do_queue"].setString("No");
}

TEST_CASE("MotionCorr: movie averages choice emits a flag either way", "[pipeline][motioncorr]")
{
	unsetenv("RELION_VIRTUAL_MOVIE_AVERAGES");
	RelionJob job;
	setUpMotioncorrJob(job);
	REQUIRE(job.joboptions.find("movie_averages") != job.joboptions.end());
	REQUIRE(job.joboptions["movie_averages"].getString() == job_movie_average_options[0]);   // legacy by default

	const char *flags[] = {" --movie_averages legacy", " --movie_averages real", " --movie_averages virtual"};
	for (int i = 0; i < 3; i++)
	{
		INFO("choice " << i);
		job.joboptions["movie_averages"].setString(job_movie_average_options[i]);
		std::string command;
		REQUIRE(generateCommand(job, command));
		REQUIRE(command.find(flags[i]) != std::string::npos);
	}

	// Refused where they cannot work
	std::string command;
	job.joboptions["movie_averages"].setString(job_movie_average_options[2]);
	job.joboptions["do_save_ps"].setString("No");
	job.joboptions["do_float16"].setString("No");
	REQUIRE_FALSE(generateCommand(job, command));          // CTFFIND would have nothing to read
	job.joboptions["do_save_ps"].setString("Yes");
	job.joboptions["do_own_motioncor"].setString("No");
	job.joboptions["movie_averages"].setString(job_movie_average_options[1]);
	REQUIRE_FALSE(generateCommand(job, command));          // MotionCor2's sums cannot be regenerated
	// Legacy with MotionCor2 is fine (MotionCor2 writes no power spectra)
	job.joboptions["movie_averages"].setString(job_movie_average_options[0]);
	job.joboptions["do_save_ps"].setString("No");
	REQUIRE(generateCommand(job, command));
	REQUIRE(command.find(" --movie_averages legacy") != std::string::npos);
}

TEST_CASE("MotionCorr: RELION_VIRTUAL_MOVIE_AVERAGES sets the default choice", "[pipeline][motioncorr]")
{
	const char *env[] = {"1", "real"};
	for (int i = 0; i < 2; i++)
	{
		setenv("RELION_VIRTUAL_MOVIE_AVERAGES", env[i], 1);
		RelionJob job;
		setUpMotioncorrJob(job);
		REQUIRE(job.joboptions["movie_averages"].getString() == job_movie_average_options[i == 0 ? 2 : 1]);
	}
	unsetenv("RELION_VIRTUAL_MOVIE_AVERAGES");
}

#ifdef RELION_USE_FINUFFT
TEST_CASE("MotionCorr: exact local shifts emit a flag either way", "[pipeline][motioncorr]")
{
	unsetenv("RELION_MOTIONCORR_INTERP");
	RelionJob job;
	setUpMotioncorrJob(job);
	REQUIRE(job.joboptions["do_nufft_local"].getString() == "No");   // off by default
	std::string command;
	REQUIRE(generateCommand(job, command));
	REQUIRE(command.find(" --local_interpolation linear") != std::string::npos);
	job.joboptions["do_nufft_local"].setString("Yes");
	REQUIRE(generateCommand(job, command));
	REQUIRE(command.find(" --local_interpolation nufft") != std::string::npos);
	job.joboptions["do_own_motioncor"].setString("No");
	job.joboptions["do_float16"].setString("No");
	job.joboptions["do_save_ps"].setString("No");
	REQUIRE_FALSE(generateCommand(job, command));          // MotionCor2 has no such option

	setenv("RELION_MOTIONCORR_INTERP", "nufft", 1);
	setUpMotioncorrJob(job);
	REQUIRE(job.joboptions["do_nufft_local"].getString() == "Yes");
	unsetenv("RELION_MOTIONCORR_INTERP");
}
#endif

static bool generateCommands(RelionJob &job, std::vector<std::string> &commands,
		std::string &final_command, std::string &error_message,
		bool do_makedir = false, std::string outputname = "")
{
	return job.getCommands(outputname, commands, final_command,
	                       do_makedir, 1, error_message);
}

static RelionJob makeClass2DJob()
{
	RelionJob job;
	job.clear();
	job.initialise(PROC_2DCLASS);
	job.label = get_proc_label(job.type);
	job.joboptions["fn_img"].setString("particles.star");
	job.joboptions["do_em"].setString("Yes");
	job.joboptions["do_grad"].setString("No");
	job.joboptions["nr_mpi"].setString("1");
	job.joboptions["nr_threads"].setString("1");
	job.joboptions["do_queue"].setString("No");
	job.joboptions["scratch_dir"].setString("");
	return job;
}

// ---------------------------------------------------------------------------
// Class2D parallel replicas
// ---------------------------------------------------------------------------

TEST_CASE("Class2D: filament context options reach the command line",
          "[pipeline][class2d][filament_context]")
{
	unsetenv("RELION_HELICAL_TRACK_SMOOTH");
	unsetenv("RELION_HELICAL_POLARITY");
	unsetenv("RELION_HELICAL_HIERARCHICAL");
	RelionJob job = makeClass2DJob();
	for (const char *name : {"filctx_mode", "filctx_temper", "filctx_gap", "filctx_floor", "filctx_alpha",
	                          "helctx_types_min", "helctx_types_max", "helctx_hierarchical", "helctx_start", "helctx_agree",
	                          "helctx_temper", "helctx_exclude", "helctx_track_smooth", "helctx_polarity"})
		REQUIRE(job.joboptions.find(name) != job.joboptions.end());

	std::vector<std::string> commands;
	std::string final_command, error_message;

	SECTION("not a helical job: nothing is emitted")
	{
		REQUIRE(generateCommands(job, commands, final_command, error_message));
		REQUIRE(commands[0].find("--filament_") == std::string::npos);
		REQUIRE(commands[0].find("--helical_context") == std::string::npos);
	}

	job.joboptions["do_helix"].setString("Yes");

	SECTION("helical types (EM only), 2 up to 10 but not more than the classes, with all context flags")
	{
		job.joboptions["filctx_mode"].setString(job_filament_context_options_2d[3]);
		job.joboptions["do_em"].setString("No");
		job.joboptions["do_grad"].setString("Yes");
		REQUIRE_FALSE(generateCommands(job, commands, final_command, error_message));
		REQUIRE(error_message.find("EM algorithm") != std::string::npos);
		error_message = "";
		job.joboptions["do_em"].setString("Yes");
		job.joboptions["do_grad"].setString("No");
		job.joboptions["nr_classes"].setString("50");
		REQUIRE(generateCommands(job, commands, final_command, error_message));
		REQUIRE(commands[0].find(" --filament_context off --helical_context --helical_context_types 2 --helical_context_types_max 10"
		                         " --helical_context_start 4 --helical_context_types_agree 0.75"
		                         " --helical_context_temper -1 --helical_context_exclude -1"
		                         " --helical_context_hierarchical --helical_track_smooth --helical_polarity") != std::string::npos);
		REQUIRE(commands[0].find("--filament_temper") == std::string::npos);

		// Custom settings and negative flags
		job.joboptions["helctx_types_min"].setString("4");
		job.joboptions["helctx_types_max"].setString("4");
		job.joboptions["helctx_hierarchical"].setString("No");
		job.joboptions["helctx_start"].setString("6");
		job.joboptions["helctx_agree"].setString("0.8");
		job.joboptions["helctx_temper"].setString("0.2");
		job.joboptions["helctx_exclude"].setString("150");
		job.joboptions["helctx_track_smooth"].setString("No");
		job.joboptions["helctx_polarity"].setString("No");
		REQUIRE(generateCommands(job, commands, final_command, error_message));
		CHECK(commands[0].find(" --helical_context --helical_context_types 4 --helical_context_types_max 4"
		                       " --helical_context_start 6 --helical_context_types_agree 0.8"
		                       " --helical_context_temper 0.2 --helical_context_exclude 150"
		                       " --dont_helical_context_hierarchical --dont_helical_track_smooth --dont_helical_polarity") != std::string::npos);

		// Without bimodal_psi, polarity propagation is disabled cleanly
		job.joboptions["helctx_polarity"].setString("Yes");
		job.joboptions["do_bimodal_psi"].setString("No");
		REQUIRE(generateCommands(job, commands, final_command, error_message));
		CHECK(commands[0].find(" --dont_helical_polarity") != std::string::npos);
		CHECK(commands[0].find(" --helical_polarity") == std::string::npos);

		job.joboptions["helctx_types_min"].setString("2");
		job.joboptions["helctx_types_max"].setString("10");
		job.joboptions["nr_classes"].setString("4");
		REQUIRE(generateCommands(job, commands, final_command, error_message));
		REQUIRE(commands[0].find(" --helical_context_types_max 4") != std::string::npos);
		job.joboptions["nr_classes"].setString("1");
		REQUIRE(generateCommands(job, commands, final_command, error_message));
		REQUIRE(commands[0].find(" --filament_context off") != std::string::npos);
		REQUIRE(commands[0].find("--helical_context") == std::string::npos);
	}

	SECTION("helical types reject invalid context parameter ranges")
	{
		job.joboptions["filctx_mode"].setString(job_filament_context_options_2d[3]);
		job.joboptions["do_em"].setString("Yes");
		job.joboptions["do_grad"].setString("No");

		job.joboptions["helctx_types_min"].setString("0");
		REQUIRE_FALSE(generateCommands(job, commands, final_command, error_message));
		CHECK(error_message.find("minimum helical types") != std::string::npos);

		job.joboptions["helctx_types_min"].setString("5");
		job.joboptions["helctx_types_max"].setString("3");
		error_message = "";
		REQUIRE_FALSE(generateCommands(job, commands, final_command, error_message));
		CHECK(error_message.find("maximum helical types") != std::string::npos);

		job.joboptions["helctx_types_max"].setString("10");
		job.joboptions["helctx_start"].setString("0");
		error_message = "";
		REQUIRE_FALSE(generateCommands(job, commands, final_command, error_message));
		CHECK(error_message.find("start iteration") != std::string::npos);

		job.joboptions["helctx_start"].setString("4");
		job.joboptions["helctx_agree"].setString("1.5");
		error_message = "";
		REQUIRE_FALSE(generateCommands(job, commands, final_command, error_message));
		CHECK(error_message.find("agreement") != std::string::npos);
	}

	SECTION("helical, default: off is emitted explicitly, no helical types")
	{
		REQUIRE(job.joboptions["filctx_mode"].getString() == job_filament_context_options[0]);
		REQUIRE(generateCommands(job, commands, final_command, error_message));
		REQUIRE(commands[0].find(" --filament_context off") != std::string::npos);
		REQUIRE(commands[0].find("--helical_context") == std::string::npos);
		REQUIRE(commands[0].find("--filament_temper") == std::string::npos);
	}

	SECTION("chain mode with its settings")
	{
		job.joboptions["filctx_mode"].setString(job_filament_context_options[1]);
		job.joboptions["filctx_gap"].setString("3");
		job.joboptions["filctx_floor"].setString("0.05");
		REQUIRE(generateCommands(job, commands, final_command, error_message));
		REQUIRE(commands[0].find(" --filament_context chain") != std::string::npos);
		REQUIRE(commands[0].find(" --filament_temper -1") != std::string::npos);
		REQUIRE(commands[0].find(" --filament_gap 3") != std::string::npos);
		REQUIRE(commands[0].find(" --filament_floor 0.05") != std::string::npos);
		REQUIRE(commands[0].find("--filament_alpha") == std::string::npos);
	}

	SECTION("filament mode also passes alpha")
	{
		job.joboptions["filctx_mode"].setString(job_filament_context_options[2]);
		job.joboptions["filctx_temper"].setString("0.25");
		job.joboptions["filctx_alpha"].setString("2");
		REQUIRE(generateCommands(job, commands, final_command, error_message));
		REQUIRE(commands[0].find(" --filament_context filament") != std::string::npos);
		REQUIRE(commands[0].find(" --filament_temper 0.25") != std::string::npos);
		REQUIRE(commands[0].find(" --filament_alpha 2") != std::string::npos);
	}

	SECTION("a gap below 1 is refused")
	{
		job.joboptions["filctx_mode"].setString(job_filament_context_options[1]);
		job.joboptions["filctx_gap"].setString("0");
		REQUIRE_FALSE(generateCommands(job, commands, final_command, error_message));
		REQUIRE(error_message.find("gap") != std::string::npos);
	}
}

static RelionJob makeClass3DJob()
{
	RelionJob job;
	job.clear();
	job.initialise(PROC_3DCLASS);
	job.label = get_proc_label(job.type);
	job.joboptions["fn_img"].setString("particles.star");
	job.joboptions["fn_ref"].setString("ref.mrc");
	job.joboptions["do_em"].setString("Yes");
	job.joboptions["do_grad"].setString("No");
	job.joboptions["nr_mpi"].setString("1");
	job.joboptions["nr_threads"].setString("1");
	job.joboptions["do_queue"].setString("No");
	job.joboptions["scratch_dir"].setString("");
	return job;
}

TEST_CASE("Class3D: filament context options reach the command line",
          "[pipeline][class3d][filament_context]")
{
	RelionJob job = makeClass3DJob();
	for (const char *name : {"filctx_mode", "filctx_temper", "filctx_gap", "filctx_floor", "filctx_alpha",
	                         "helctx_track_smooth", "helctx_polarity"})
		REQUIRE(job.joboptions.find(name) != job.joboptions.end());
	REQUIRE(job.joboptions["filctx_mode"].getString() == job_filament_context_options[2]);
	CHECK_FALSE(job.joboptions["do_two_rounds"].getBoolean());
	CHECK_FALSE(job.joboptions["do_auto_mask"].getBoolean());

	std::vector<std::string> commands;
	std::string final_command, error_message;

	SECTION("not a helical job: nothing is emitted")
	{
		REQUIRE(generateCommands(job, commands, final_command, error_message));
		REQUIRE(commands[0].find("--filament_") == std::string::npos);
	}

	job.joboptions["do_helix"].setString("Yes");
	job.joboptions["helical_tube_outer_diameter"].setString("200");

	SECTION("helical, default: Per filament is emitted explicitly")
	{
		REQUIRE(generateCommands(job, commands, final_command, error_message));
		REQUIRE(commands[0].find(" --filament_context filament") != std::string::npos);
		REQUIRE(commands[0].find(" --keep_full_filaments") != std::string::npos);
		REQUIRE(commands[0].find(" --helical_track_smooth") != std::string::npos);
		REQUIRE(commands[0].find(" --helical_polarity") != std::string::npos);

		job.joboptions["filctx_mode"].setString(job_filament_context_options[0]);
		REQUIRE(generateCommands(job, commands, final_command, error_message));
		REQUIRE(commands[0].find(" --filament_context off") != std::string::npos);
		REQUIRE(commands[0].find("--filament_temper") == std::string::npos);
	}

	SECTION("helical context negative flags are emitted explicitly when turned off")
	{
		job.joboptions["do_keep_full_filaments"].setString("No");
		job.joboptions["helctx_track_smooth"].setString("No");
		job.joboptions["helctx_polarity"].setString("No");
		REQUIRE(generateCommands(job, commands, final_command, error_message));
		REQUIRE(commands[0].find(" --dont_keep_full_filaments") != std::string::npos);
		REQUIRE(commands[0].find(" --dont_helical_track_smooth") != std::string::npos);
		REQUIRE(commands[0].find(" --dont_helical_polarity") != std::string::npos);
	}

	SECTION("polarity is suppressed on Class3D command line when alignment is skipped, local searches are on, or range_psi is 0")
	{
		job.joboptions["dont_skip_align"].setString("No");
		REQUIRE(generateCommands(job, commands, final_command, error_message));
		REQUIRE(commands[0].find(" --dont_helical_polarity") != std::string::npos);

		job.joboptions["dont_skip_align"].setString("Yes");
		job.joboptions["do_local_ang_searches"].setString("Yes");
		REQUIRE(generateCommands(job, commands, final_command, error_message));
		REQUIRE(commands[0].find(" --dont_helical_polarity") != std::string::npos);

		job.joboptions["do_local_ang_searches"].setString("No");
		job.joboptions["range_psi"].setString("0");
		REQUIRE(generateCommands(job, commands, final_command, error_message));
		REQUIRE(commands[0].find(" --dont_helical_polarity") != std::string::npos);
	}

	SECTION("chain mode with its settings")
	{
		job.joboptions["filctx_mode"].setString(job_filament_context_options[1]);
		job.joboptions["filctx_gap"].setString("3");
		job.joboptions["filctx_floor"].setString("0.05");
		REQUIRE(generateCommands(job, commands, final_command, error_message));
		REQUIRE(commands[0].find(" --filament_context chain") != std::string::npos);
		REQUIRE(commands[0].find(" --filament_temper -1") != std::string::npos);
		REQUIRE(commands[0].find(" --filament_gap 3") != std::string::npos);
		REQUIRE(commands[0].find(" --filament_floor 0.05") != std::string::npos);
		REQUIRE(commands[0].find("--filament_alpha") == std::string::npos);
	}

	SECTION("filament mode also passes alpha")
	{
		job.joboptions["filctx_mode"].setString(job_filament_context_options[2]);
		job.joboptions["filctx_temper"].setString("0.25");
		job.joboptions["filctx_alpha"].setString("2");
		REQUIRE(generateCommands(job, commands, final_command, error_message));
		REQUIRE(commands[0].find(" --filament_context filament") != std::string::npos);
		REQUIRE(commands[0].find(" --filament_temper 0.25") != std::string::npos);
		REQUIRE(commands[0].find(" --filament_alpha 2") != std::string::npos);
	}

	SECTION("it is also emitted next to --keep_full_filaments")
	{
		job.joboptions["filctx_mode"].setString(job_filament_context_options[1]);
		REQUIRE(job.joboptions["do_keep_full_filaments"].getBoolean());
		REQUIRE(generateCommands(job, commands, final_command, error_message));
		REQUIRE(commands[0].find(" --keep_full_filaments") != std::string::npos);
		REQUIRE(commands[0].find(" --filament_context chain") != std::string::npos);
	}

	SECTION("a continued job emits it too, so that it can be changed or switched off")
	{
		job.is_continue = true;
		job.joboptions["fn_cont"].setString("Class3D/job007/run_it025_optimiser.star");
		SECTION("off")
		{
			job.joboptions["filctx_mode"].setString(job_filament_context_options[0]);
			REQUIRE(generateCommands(job, commands, final_command, error_message));
			REQUIRE(commands[0].find(" --continue ") != std::string::npos);
			REQUIRE(commands[0].find(" --filament_context off") != std::string::npos);
		}
		SECTION("per filament")
		{
			job.joboptions["filctx_mode"].setString(job_filament_context_options[2]);
			REQUIRE(generateCommands(job, commands, final_command, error_message));
			REQUIRE(commands[0].find(" --continue ") != std::string::npos);
			REQUIRE(commands[0].find(" --filament_context filament") != std::string::npos);
			REQUIRE(commands[0].find(" --keep_full_filaments") != std::string::npos);
		}
		SECTION("keep_full_filaments disabled on continue")
		{
			job.joboptions["do_keep_full_filaments"].setString("No");
			REQUIRE(generateCommands(job, commands, final_command, error_message));
			REQUIRE(commands[0].find(" --continue ") != std::string::npos);
			REQUIRE(commands[0].find(" --dont_keep_full_filaments") != std::string::npos);
		}
	}

	SECTION("a gap below 1 is refused")
	{
		job.joboptions["filctx_mode"].setString(job_filament_context_options[1]);
		job.joboptions["filctx_gap"].setString("0");
		REQUIRE_FALSE(generateCommands(job, commands, final_command, error_message));
		REQUIRE(error_message.find("gap") != std::string::npos);
	}

	SECTION("a floor outside 0..1 is refused")
	{
		job.joboptions["filctx_mode"].setString(job_filament_context_options[1]);
		job.joboptions["filctx_floor"].setString("1.5");
		REQUIRE_FALSE(generateCommands(job, commands, final_command, error_message));
		REQUIRE(error_message.find("floor") != std::string::npos);
	}
}

TEST_CASE("Class2D: parallel replica options have backward-compatible defaults",
          "[pipeline][class2d]")
{
	RelionJob job = makeClass2DJob();
	REQUIRE(job.joboptions.find("nr_parallel_runs") != job.joboptions.end());
	REQUIRE(job.joboptions.find("random_seed") != job.joboptions.end());
	REQUIRE(job.joboptions.find("do_fast_subsets") != job.joboptions.end());
	REQUIRE(job.joboptions["nr_parallel_runs"].getString() == "1");
	REQUIRE(job.joboptions["random_seed"].getString() == "-1");
	REQUIRE_FALSE(job.joboptions["do_fast_subsets"].getBoolean());

	std::vector<std::string> commands;
	std::string final_command, error_message;
	REQUIRE(generateCommands(job, commands, final_command, error_message));
	REQUIRE(commands.size() == 1);
	REQUIRE(commands[0].find(" --o Class2D/job001/run ") != std::string::npos);
	REQUIRE(commands[0].find("--random_seed") == std::string::npos);
	REQUIRE(commands[0].find("pipeline_control_task") == std::string::npos);
}

TEST_CASE("Class2D: replica options survive job STAR round trip",
          "[pipeline][class2d]")
{
	RelionJob job = makeClass2DJob();
	job.joboptions["nr_parallel_runs"].setString("3");
	job.joboptions["random_seed"].setString("12345");
	job.joboptions["do_fast_subsets"].setString("Yes");
	std::string fn = "class2d_replica_roundtrip_" + integerToString((int)std::time(NULL)) + ".star";
	job.write(fn);

	RelionJob loaded;
	loaded.clear();
	bool is_continue = false;
	REQUIRE(loaded.read(fn, is_continue, true));
	REQUIRE(loaded.joboptions["nr_parallel_runs"].getString() == "3");
	REQUIRE(loaded.joboptions["random_seed"].getString() == "12345");
	REQUIRE(loaded.joboptions["do_fast_subsets"].getBoolean());
	std::remove(fn.c_str());
}

TEST_CASE("Class2D: three replicas get independent roots seeds GPUs scratch and nodes",
          "[pipeline][class2d]")
{
	RelionJob job = makeClass2DJob();
	job.joboptions["nr_parallel_runs"].setString("3");
	job.joboptions["random_seed"].setString("4100");
	job.joboptions["do_fast_subsets"].setString("Yes");
	job.joboptions["scratch_dir"].setString("/scratch/class2d");
	job.joboptions["cache_dir"].setString("/cache/shared");
	job.joboptions["use_gpu"].setString("Yes");
	job.joboptions["gpu_ids"].setString("0;1;2:3");

	std::vector<std::string> commands;
	std::string final_command, error_message;
	REQUIRE(generateCommands(job, commands, final_command, error_message));
	REQUIRE(commands.size() == 3);
	for (int i = 0; i < 3; i++)
	{
		std::string suffix = integerToString(i + 1, 3);
		REQUIRE(commands[i].find(" --o Class2D/job001/run" + suffix) != std::string::npos);
		REQUIRE(commands[i].find("--random_seed " + integerToString(4100 + i)) != std::string::npos);
		REQUIRE(commands[i].find("--scratch_dir /scratch/class2d/run" + suffix) != std::string::npos);
		REQUIRE(commands[i].find("--cache_dir /cache/shared") != std::string::npos);
		REQUIRE(commands[i].find("--fast_subsets") != std::string::npos);
		REQUIRE(commands[i].find("--pipeline_control_task_id " + integerToString(i + 1)) != std::string::npos);
	}
	REQUIRE(commands[0].find("--gpu \"0\"") != std::string::npos);
	REQUIRE(commands[1].find("--gpu \"1\"") != std::string::npos);
	REQUIRE(commands[2].find("--gpu \"2:3\"") != std::string::npos);
	REQUIRE(job.outputNodes.size() == 6);
	REQUIRE(job.outputNodes[0].name.find("run001_it025_data.star") != std::string::npos);
	REQUIRE(job.outputNodes[5].name.find("run003_it025_optimiser.star") != std::string::npos);
	REQUIRE(final_command.find("run001.out") != std::string::npos);
	REQUIRE(final_command.find("run002.err") != std::string::npos);
	REQUIRE(final_command.find("&&") == std::string::npos);
	REQUIRE(final_command.find(") & (") != std::string::npos);
}

TEST_CASE("Class2D: automatic replica seed is frozen and consecutive",
          "[pipeline][class2d]")
{
	RelionJob job = makeClass2DJob();
	job.joboptions["nr_parallel_runs"].setString("2");
	std::vector<std::string> commands;
	std::string final_command, error_message;
	REQUIRE(generateCommands(job, commands, final_command, error_message));
	REQUIRE(job.joboptions["random_seed"].getString() != "-1");
	int seed = textToInteger(job.joboptions["random_seed"].getString());
	REQUIRE(commands[0].find("--random_seed " + integerToString(seed)) != std::string::npos);
	REQUIRE(commands[1].find("--random_seed " + integerToString(seed + 1)) != std::string::npos);
}

TEST_CASE("Class2D: invalid replica configurations are rejected",
          "[pipeline][class2d]")
{
	std::vector<std::string> commands;
	std::string final_command, error_message;

	SECTION("non-integral run count")
	{
		RelionJob job = makeClass2DJob();
		job.joboptions["nr_parallel_runs"].setString("2.5");
		REQUIRE_FALSE(generateCommands(job, commands, final_command, error_message));
	}
	SECTION("seed overflow")
	{
		RelionJob job = makeClass2DJob();
		job.joboptions["nr_parallel_runs"].setString("2");
		job.joboptions["random_seed"].setString(integerToString(INT_MAX));
		REQUIRE_FALSE(generateCommands(job, commands, final_command, error_message));
	}
	SECTION("mismatched GPU groups")
	{
		RelionJob job = makeClass2DJob();
		job.joboptions["nr_parallel_runs"].setString("3");
		job.joboptions["use_gpu"].setString("Yes");
		job.joboptions["gpu_ids"].setString("0;1");
		REQUIRE_FALSE(generateCommands(job, commands, final_command, error_message));
	}
	SECTION("non-Slurm queue")
	{
		RelionJob job = makeClass2DJob();
		job.joboptions["nr_parallel_runs"].setString("2");
		job.joboptions["do_queue"].setString("Yes");
		job.joboptions["qsub"].setString("qsub");
		REQUIRE_FALSE(generateCommands(job, commands, final_command, error_message));
		REQUIRE(error_message.find("Slurm sbatch") != std::string::npos);
	}
	SECTION("fast subsets with VDAM")
	{
		RelionJob job = makeClass2DJob();
		job.joboptions["do_em"].setString("No");
		job.joboptions["do_grad"].setString("Yes");
		job.joboptions["do_fast_subsets"].setString("Yes");
		REQUIRE_FALSE(generateCommands(job, commands, final_command, error_message));
	}
	SECTION("fast subsets with too few EM iterations")
	{
		RelionJob job = makeClass2DJob();
		job.joboptions["do_fast_subsets"].setString("Yes");
		job.joboptions["nr_iter_em"].setString("19");
		REQUIRE_FALSE(generateCommands(job, commands, final_command, error_message));
	}
}

TEST_CASE("Class2D: continuation keeps the selected replica root and runs once",
          "[pipeline][class2d]")
{
	RelionJob job = makeClass2DJob();
	job.is_continue = true;
	job.joboptions["fn_cont"].setString("Class2D/job007/run002_it025_optimiser.star");
	job.joboptions["nr_parallel_runs"].setString("3");
	job.joboptions["scratch_dir"].setString("/scratch/class2d");
	job.joboptions["use_gpu"].setString("Yes");
	job.joboptions["gpu_ids"].setString("0;1;2");
	std::vector<std::string> commands;
	std::string final_command, error_message;
	REQUIRE(generateCommands(job, commands, final_command, error_message));
	REQUIRE(commands.size() == 1);
	REQUIRE(commands[0].find(" --o Class2D/job001/run002") != std::string::npos);
	REQUIRE(commands[0].find("--scratch_dir /scratch/class2d/run002") != std::string::npos);
	REQUIRE(commands[0].find("--gpu \"1\"") != std::string::npos);
	REQUIRE(commands[0].find("--random_seed") == std::string::npos);
	REQUIRE(commands[0].find("pipeline_control_task") == std::string::npos);
}

TEST_CASE("Class2D: legacy continuation keeps the run root",
          "[pipeline][class2d]")
{
	RelionJob job = makeClass2DJob();
	job.is_continue = true;
	job.joboptions["fn_cont"].setString("Class2D/job007/run_it025_optimiser.star");
	std::vector<std::string> commands;
	std::string final_command, error_message;
	REQUIRE(generateCommands(job, commands, final_command, error_message));
	REQUIRE(commands.size() == 1);
	REQUIRE(commands[0].find(" --o Class2D/job001/run ") != std::string::npos);
}

TEST_CASE("Class2D: queued replicas use one Slurm array dispatcher",
          "[pipeline][class2d]")
{
	RelionJob job = makeClass2DJob();
	job.joboptions["nr_parallel_runs"].setString("3");
	job.joboptions["random_seed"].setString("700");
	job.joboptions["do_queue"].setString("Yes");
	job.joboptions["qsub"].setString("sbatch");
	std::string stem = "class2d_array_test_" + integerToString((int)std::clock());
	std::string templ = stem + ".template";
	std::ofstream ft(templ.c_str());
	ft << "#!/bin/sh\n#SBATCH --output=XXXoutfileXXX\n#SBATCH --error=XXXerrfileXXX\nsrun -n XXXmpinodesXXX XXXcommandXXX\n";
	ft.close();
	job.joboptions["qsubscript"].setString(templ);

	std::vector<std::string> commands;
	std::string final_command, error_message;
	std::string outputname = stem + "/";
	REQUIRE(generateCommands(job, commands, final_command, error_message, true, outputname));
	REQUIRE(final_command.find("sbatch --array=1-3") != std::string::npos);

	std::ifstream fd((outputname + "run_replicas.sh").c_str());
	std::string dispatcher((std::istreambuf_iterator<char>(fd)), std::istreambuf_iterator<char>());
	REQUIRE(dispatcher.find("SLURM_ARRAY_TASK_ID") != std::string::npos);
	REQUIRE(dispatcher.find("run001.out") != std::string::npos);
	REQUIRE(dispatcher.find("--random_seed 702") != std::string::npos);
	std::ifstream fs((outputname + "run_submit.script").c_str());
	std::string submission((std::istreambuf_iterator<char>(fs)), std::istreambuf_iterator<char>());
	REQUIRE(submission.find("sh " + outputname + "run_replicas.sh") != std::string::npos);
	REQUIRE(submission.find("slurm_%A_%a.out") != std::string::npos);
	REQUIRE(submission.find("srun -n 1") != std::string::npos);

	// the GUI's preview of a new job: the site template as it is now, nothing written
	std::ofstream ft2(templ.c_str());
	ft2 << "#!/bin/sh\n#SBATCH --output=XXXoutfileXXX\n#SBATCH --account=edited\nsrun -n XXXmpinodesXXX XXXcommandXXX\n";
	ft2.close();
	const std::string preview_name = stem + "_preview/";
	job.preview_script = true;
	REQUIRE(generateCommands(job, commands, final_command, error_message, false, preview_name));
	job.preview_script = false;
	CHECK(final_command.find("sbatch --array=1-3 " + preview_name + "run_submit.script") == 0);
	CHECK(job.script_text.find("#SBATCH --account=edited\n") != std::string::npos);
	CHECK(job.script_text.find("srun -n 1 sh " + preview_name + "run_replicas.sh") != std::string::npos);
	CHECK(job.script_text.find(preview_name + "slurm_%A_%a.out") != std::string::npos);
	CHECK(job.script_text.find("--random_seed 702") != std::string::npos);  // the replicas' commands are shown too
	struct stat st;
	CHECK(stat(preview_name.c_str(), &st) != 0);
	CHECK(stat((preview_name + "run_replicas.sh").c_str(), &st) != 0);

	std::remove((outputname + "run_replicas.sh").c_str());
	std::remove((outputname + "run_submit.script").c_str());
	std::remove(templ.c_str());
	::rmdir(stem.c_str());
}

TEST_CASE("Pipeline control aggregates replica completion with status precedence",
          "[pipeline][class2d]")
{
	std::string old_outputname = pipeline_control_outputname;
	int old_task_id = pipeline_control_task_id;
	int old_task_count = pipeline_control_task_count;
	std::string prefix = "pipeline_task_test_" + integerToString((int)std::clock()) + "_";
	pipeline_control_outputname = prefix;
	pipeline_control_task_count = 3;
	{
		std::ofstream stale((prefix + RELION_JOB_EXIT_SUCCESS + "_001").c_str());
	}
	pipeline_control_delete_task_exit_files(prefix, 3);
	REQUIRE_FALSE(exists(prefix + RELION_JOB_EXIT_SUCCESS + "_001"));
	std::remove((prefix + RELION_JOB_EXIT_SUCCESS).c_str());
	std::remove((prefix + RELION_JOB_EXIT_FAILURE).c_str());
	std::remove((prefix + RELION_JOB_EXIT_ABORTED).c_str());

	pipeline_control_task_id = 1;
	REQUIRE(pipeline_control_relion_exit(0) == 0);
	REQUIRE_FALSE(exists(prefix + RELION_JOB_EXIT_SUCCESS));
	pipeline_control_task_id = 2;
	REQUIRE(pipeline_control_relion_exit(1) == 1);
	REQUIRE_FALSE(exists(prefix + RELION_JOB_EXIT_FAILURE));
	pipeline_control_task_id = 3;
	REQUIRE(pipeline_control_relion_exit(2) == 2);
	REQUIRE(exists(prefix + RELION_JOB_EXIT_FAILURE));
	REQUIRE_FALSE(exists(prefix + RELION_JOB_EXIT_ABORTED));

	pipeline_control_delete_task_exit_files(prefix, 3);
	std::remove((prefix + RELION_JOB_EXIT_FAILURE).c_str());
	pipeline_control_task_id = 1;
	pipeline_control_relion_exit(0);
	pipeline_control_task_id = 2;
	pipeline_control_relion_exit(2);
	pipeline_control_task_id = 3;
	pipeline_control_relion_exit(0);
	REQUIRE(exists(prefix + RELION_JOB_EXIT_ABORTED));
	REQUIRE_FALSE(exists(prefix + RELION_JOB_EXIT_SUCCESS));
	pipeline_control_delete_task_exit_files(prefix, 3);
	std::remove((prefix + RELION_JOB_EXIT_ABORTED).c_str());
	pipeline_control_task_id = 1;
	pipeline_control_relion_exit(0);
	pipeline_control_task_id = 2;
	pipeline_control_relion_exit(0);
	pipeline_control_task_id = 3;
	pipeline_control_relion_exit(0);
	REQUIRE(exists(prefix + RELION_JOB_EXIT_SUCCESS));
	pipeline_control_delete_task_exit_files(prefix, 3);
	std::remove((prefix + RELION_JOB_EXIT_SUCCESS).c_str());
	pipeline_control_outputname = old_outputname;
	pipeline_control_task_id = old_task_id;
	pipeline_control_task_count = old_task_count;
}

// ---------------------------------------------------------------------------
// Class2D consensus
// ---------------------------------------------------------------------------

// Real metadata, deliberately independent of the source job's saved K.
static void writeConsensusSourceModel(const std::string &directory, int classes)
{
	std::ofstream optimiser(directory + "run001_it025_optimiser.star");
	optimiser << "data_optimiser_general\n_rlnModelStarFile " << directory << "model.star\n";
	std::ofstream model(directory + "model.star");
	model << "data_model_general\n_rlnNrClasses " << classes << "\n_rlnReferenceDimensionality 2\n";
}

static void removeConsensusSourceModel(const std::string &directory)
{
	std::remove((directory + "run001_it025_optimiser.star").c_str());
	std::remove((directory + "model.star").c_str());
}

TEST_CASE("Class2DConsensus: generates preparation and configurable frozen-class refinement", "[pipeline][consensus]")
{
	const std::string directory = "class2d_consensus_source_" + integerToString((int)std::clock()) + "/";
	REQUIRE(::mkdir(directory.c_str(), 0700) == 0);
	RelionJob source = makeClass2DJob();
	source.joboptions["nr_parallel_runs"].setString("3");
	source.joboptions["nr_classes"].setString("7");
	source.joboptions["psi_sampling"].setString("5");
	source.write(directory);
	writeConsensusSourceModel(directory, 9);

	RelionJob job;
	job.clear();
	job.initialise(PROC_CLASS2D_CONSENSUS);
	job.joboptions["fn_optimiser"].setString(directory + "run001_it025_optimiser.star");
	job.joboptions["nr_mpi"].setString("1");
	job.joboptions["nr_threads"].setString("2");
	job.joboptions["do_queue"].setString("No");
	job.joboptions["scratch_dir"].setString("");

	REQUIRE(job.joboptions["nr_iter"].getString() == "25");
	REQUIRE(job.joboptions["do_reset_alignments"].getBoolean());
	int iterations = 25;
	std::string iteration_suffix = "025";
	bool legacy_keep = false;
	int classes = 9;
	std::string method = "categorical_em";
	REQUIRE(job.joboptions["consensus_method"].getString() == "Categorical EM");
	SECTION("defaults") {}
	SECTION("sparse NMF") { method = "sparse_nmf"; job.joboptions["consensus_method"].setString("Sparse NMF (experimental)"); }
	SECTION("one iteration") { iterations = 1; iteration_suffix = "001"; }
	SECTION("custom iteration count") { iterations = 7; iteration_suffix = "007"; }
	SECTION("above the GUI slider range") { iterations = 51; iteration_suffix = "051"; }
	SECTION("more than three digits") { iterations = 1000; iteration_suffix = "1000"; }
	SECTION("largest representable iteration count") { iterations = INT_MAX; iteration_suffix = std::to_string(INT_MAX); }
	SECTION("old keep-alignments setting is ignored")
	{
		legacy_keep = true;
		job.joboptions["do_reset_alignments"].setString("No");
	}
	SECTION("smaller consensus count") { classes = 3; job.joboptions["nr_classes"].setString("3"); }
	SECTION("larger consensus count") { classes = 12; job.joboptions["nr_classes"].setString("12"); }
	job.joboptions["nr_iter"].setString(integerToString(iterations));

	std::vector<std::string> commands;
	std::string final_command, error_message;
	REQUIRE(generateCommands(job, commands, final_command, error_message));
	REQUIRE(commands.size() == 2);
	REQUIRE(commands[0].find(" --method " + method) != std::string::npos);
	REQUIRE(commands[1].find("--method") == std::string::npos);
	REQUIRE(commands[1].find("--nmf_") == std::string::npos);
	REQUIRE(commands[0].find("relion_class2d_consensus") != std::string::npos);
	REQUIRE(commands[0].find("--nr_runs 3") != std::string::npos);
	REQUIRE((commands[0].find(" --legacy_keep_alignments") != std::string::npos) == legacy_keep);
	REQUIRE(commands[0].find(" --K " + integerToString(classes) + " ") != std::string::npos);
	REQUIRE(commands[0].find("--pipeline_control") == std::string::npos);
	REQUIRE(commands[1].find("relion_refine") != std::string::npos);
	REQUIRE(commands[1].find("--iter " + integerToString(iterations) + " ") != std::string::npos);
	REQUIRE(commands[1].find("--reset_alignments") == std::string::npos);
	REQUIRE(commands[1].find("--fix_classes") != std::string::npos);
	REQUIRE(commands[1].find("--K " + integerToString(classes) + " ") != std::string::npos);
	REQUIRE(commands[1].find(" --ref ") == std::string::npos);
	REQUIRE(commands[1].find("--random_seed 1") != std::string::npos);
	REQUIRE(commands[1].find("--psi_step 10") != std::string::npos);
	REQUIRE(commands[1].find("--pipeline_control") != std::string::npos);
	REQUIRE(final_command.find(" && ") != std::string::npos);
	REQUIRE(job.inputNodes.size() == 3);
	REQUIRE(job.inputNodes[2].name.find("run003_it025_optimiser.star") != std::string::npos);
	REQUIRE(job.outputNodes.size() == 3);
	REQUIRE(job.outputNodes[0].name.find("consensus_data.star") != std::string::npos);
	REQUIRE(job.outputNodes[1].name.find("run_it" + iteration_suffix + "_data.star") != std::string::npos);
	REQUIRE(job.outputNodes[2].name.find("run_it" + iteration_suffix + "_optimiser.star") != std::string::npos);

	removeConsensusSourceModel(directory);
	std::remove((directory + "job.star").c_str());
	::rmdir(directory.c_str());
}

TEST_CASE("Class2DConsensus: the helical types choice emits a flag either way", "[pipeline][consensus]")
{
	const std::string directory = "class2d_consensus_types_" + integerToString((int)std::clock()) + "/";
	REQUIRE(::mkdir(directory.c_str(), 0700) == 0);
	bool helix = true, types = true, expect = true;
	SECTION("helical source, Yes") {}
	SECTION("helical source, No") { types = false; expect = false; }
	SECTION("source not helical") { helix = false; expect = false; }
	RelionJob source = makeClass2DJob();
	source.joboptions["nr_parallel_runs"].setString("2");
	source.joboptions["do_helix"].setString(helix ? "Yes" : "No");
	source.write(directory);
	writeConsensusSourceModel(directory, 4);

	RelionJob job;
	job.clear();
	job.initialise(PROC_CLASS2D_CONSENSUS);
	job.joboptions["fn_optimiser"].setString(directory + "run001_it025_optimiser.star");
	job.joboptions["nr_mpi"].setString("1");
	job.joboptions["do_queue"].setString("No");
	job.joboptions["do_helical_types"].setString(types ? "Yes" : "No");
	std::vector<std::string> commands;
	std::string final_command, error_message;
	REQUIRE(generateCommands(job, commands, final_command, error_message));
	REQUIRE((commands[0].find(" --helical_types") != std::string::npos) == expect);
	REQUIRE((commands[0].find(" --dont_helical_types") != std::string::npos) == !expect);
	if (expect)
	{
		CHECK(commands[0].find(" --types_max 10 --types_jaccard 0.6") != std::string::npos);
		job.joboptions["helical_types_max"].setString("6");
		job.joboptions["helical_types_jaccard"].setString("0.7");
		REQUIRE(generateCommands(job, commands, final_command, error_message));
		CHECK(commands[0].find(" --helical_types --types_max 6 --types_jaccard 0.7") != std::string::npos);
		job.joboptions["helical_types_max"].setString("1");
		error_message = "";
		REQUIRE_FALSE(generateCommands(job, commands, final_command, error_message));
		CHECK(error_message.find("at least 2") != std::string::npos);
	}
	REQUIRE(commands[1].find("helical_types") == std::string::npos);

	removeConsensusSourceModel(directory);
	std::remove((directory + "job.star").c_str());
	::rmdir(directory.c_str());
}

TEST_CASE("Class2D, Class3D and Class2DConsensus: new Yes defaults stay No for older saved job.star files", "[pipeline][class2d][class3d][consensus][helix]")
{
	unsetenv("RELION_HELICAL_AUTO_DIAMETER");
	unsetenv("RELION_CONSENSUS_HELICAL_TYPES");
	unsetenv("RELION_HELICAL_TRACK_SMOOTH");
	unsetenv("RELION_HELICAL_POLARITY");
	unsetenv("RELION_HELICAL_HIERARCHICAL");

	RelionJob fresh2d = makeClass2DJob();
	CHECK(fresh2d.joboptions["helical_auto_diameter"].getBoolean());
	CHECK(fresh2d.joboptions["helctx_track_smooth"].getBoolean());
	CHECK(fresh2d.joboptions["helctx_polarity"].getBoolean());
	CHECK(fresh2d.joboptions["helctx_hierarchical"].getBoolean());
	RelionJob fresh3d = makeClass3DJob();
	CHECK(fresh3d.joboptions["filctx_mode"].getString() == job_filament_context_options[2]);
	CHECK(fresh3d.joboptions["helctx_track_smooth"].getBoolean());
	CHECK(fresh3d.joboptions["helctx_polarity"].getBoolean());
	RelionJob freshcons;
	freshcons.clear();
	freshcons.initialise(PROC_CLASS2D_CONSENSUS);
	CHECK(freshcons.joboptions["do_helical_types"].getBoolean());
	RelionJob freshsub;
	freshsub.clear();
	freshsub.initialise(PROC_HELIX_SUBCLASSIFY);
	freshsub.label = get_proc_label(PROC_HELIX_SUBCLASSIFY);
	CHECK(freshsub.joboptions["do_hierarchical"].getBoolean());
	CHECK(freshsub.joboptions["do_auto_mask"].getBoolean());
	CHECK(freshsub.joboptions["auto_mask_start_res"].getString() == "15");

	auto stripAndReload = [](RelionJob &job, const std::vector<std::string> &drop_keys, const std::string &fn)
	{
		job.write(fn);
		std::ifstream in(fn.c_str());
		std::string line, text;
		while (std::getline(in, line))
		{
			bool drop = false;
			for (const std::string &k : drop_keys)
				if (line.find(k) != std::string::npos) { drop = true; break; }
			if (!drop)
				text += line + "\n";
		}
		in.close();
		std::ofstream(fn.c_str()) << text;
		RelionJob loaded;
		loaded.clear();
		bool is_cont = false;
		REQUIRE(loaded.read(fn, is_cont, true));
		std::remove(fn.c_str());
		return loaded;
	};

	const std::string tag = integerToString((int)std::clock());
	RelionJob old2d = stripAndReload(fresh2d, {"helical_auto_diameter", "helctx_track_smooth", "helctx_polarity", "helctx_hierarchical"}, "old2d_" + tag + ".star");
	CHECK_FALSE(old2d.joboptions["helical_auto_diameter"].getBoolean());
	CHECK_FALSE(old2d.joboptions["helctx_track_smooth"].getBoolean());
	CHECK_FALSE(old2d.joboptions["helctx_polarity"].getBoolean());
	CHECK_FALSE(old2d.joboptions["helctx_hierarchical"].getBoolean());

	RelionJob old3d = stripAndReload(fresh3d, {"filctx_mode", "helctx_track_smooth", "helctx_polarity"}, "old3d_" + tag + ".star");
	CHECK(old3d.joboptions["filctx_mode"].getString() == job_filament_context_options[0]);
	CHECK_FALSE(old3d.joboptions["helctx_track_smooth"].getBoolean());
	CHECK_FALSE(old3d.joboptions["helctx_polarity"].getBoolean());

	freshcons.label = get_proc_label(PROC_CLASS2D_CONSENSUS);
	RelionJob oldcons = stripAndReload(freshcons, {"do_helical_types"}, "oldcons_" + tag + ".star");
	CHECK_FALSE(oldcons.joboptions["do_helical_types"].getBoolean());

	RelionJob oldsub = stripAndReload(freshsub, {"do_hierarchical", "do_auto_mask"}, "oldsub_" + tag + ".star");
	CHECK_FALSE(oldsub.joboptions["do_hierarchical"].getBoolean());
	CHECK_FALSE(oldsub.joboptions["do_auto_mask"].getBoolean());
}

TEST_CASE("Class2DConsensus: rejects invalid refinement iteration counts", "[pipeline][consensus]")
{
	const char *invalid[] = {"", "0", "-1", "2.5", "25x", "1e2", "2147483648", "9999999999999999999999"};
	RelionJob job;
	job.clear();
	job.initialise(PROC_CLASS2D_CONSENSUS);
	for (const char *iterations : invalid)
	{
		INFO("Iteration input: " << iterations);
		job.joboptions["nr_iter"].setString(iterations);
		std::vector<std::string> commands;
		std::string final_command, error_message;
		REQUIRE_FALSE(generateCommands(job, commands, final_command, error_message));
		REQUIRE(error_message.find("iterations must be a positive integer") != std::string::npos);
	}
}

TEST_CASE("Class2DConsensus: validates independent class count and initialization seed", "[pipeline][consensus]")
{
	RelionJob job;
	job.clear();
	job.initialise(PROC_CLASS2D_CONSENSUS);
	std::string option = "nr_classes", expected = "consensus classes";
	std::vector<std::string> invalid{"", "1", "-1", "2.5", "2x", "2147483648"};
	SECTION("class count") {}
	SECTION("seed")
	{
		option = "random_seed";
		expected = "random seed";
		invalid = {"", "0", "-1", "2.5", "2x", "2147483648"};
	}
	for (const auto &value : invalid)
	{
		job.joboptions[option].setString(value);
		std::vector<std::string> commands;
		std::string final_command, error_message;
		REQUIRE_FALSE(generateCommands(job, commands, final_command, error_message));
		REQUIRE(error_message.find(expected) != std::string::npos);
	}
}

TEST_CASE("Class2DConsensus: refinement options survive saved jobs and default in older jobs", "[pipeline][consensus]")
{
	const std::string filename = "class2d_consensus_options_" + integerToString((int)std::clock()) + ".star";
	RelionJob job;
	job.clear();
	job.initialise(PROC_CLASS2D_CONSENSUS);
	std::string expected_iterations = "25";
	bool expected_reset = true;
	std::string expected_method = "Categorical EM";
	SECTION("default options round trip") {}
	SECTION("custom options round trip")
	{
		expected_iterations = "51";
		expected_method = "Sparse NMF (experimental)";
		job.joboptions["consensus_method"].setString(expected_method);
		expected_reset = false;
		job.joboptions["nr_classes"].setString("12");
		job.joboptions["random_seed"].setString("17");
		job.joboptions["nr_iter"].setString(expected_iterations);
		job.joboptions["do_reset_alignments"].setString("No");
	}
	SECTION("old job missing new options")
	{
		job.joboptions.erase("consensus_method");
		job.joboptions.erase("nr_classes");
		job.joboptions.erase("random_seed");
		job.joboptions.erase("nr_iter");
		job.joboptions.erase("do_reset_alignments");
	}
	job.label = get_proc_label(job.type);
	job.write(filename);
	RelionJob restored;
	restored.clear();
	bool is_continue = false;
	REQUIRE(restored.read(filename, is_continue, true));
	REQUIRE(restored.joboptions["consensus_method"].getString() == expected_method);
	REQUIRE(restored.joboptions["nr_iter"].getString() == expected_iterations);
	REQUIRE(restored.joboptions["nr_classes"].getString() == (expected_reset ? "0" : "12"));
	REQUIRE(restored.joboptions["random_seed"].getString() == (expected_reset ? "1" : "17"));
	REQUIRE(restored.joboptions["do_reset_alignments"].getBoolean() == expected_reset);
	std::remove(filename.c_str());
}

TEST_CASE("Class2DConsensus: rejects reserved refinement overrides", "[pipeline][consensus]")
{
	const std::string directory = "class2d_consensus_reserved_" + integerToString((int)std::clock()) + "/";
	REQUIRE(::mkdir(directory.c_str(), 0700) == 0);
	RelionJob source = makeClass2DJob();
	source.joboptions["nr_parallel_runs"].setString("2");
	source.joboptions["nr_classes"].setString("3");
	source.write(directory);
	writeConsensusSourceModel(directory, 3);

	RelionJob job;
	job.clear();
	job.initialise(PROC_CLASS2D_CONSENSUS);
	job.joboptions["fn_optimiser"].setString(directory + "run001_it025_optimiser.star");
	std::string reserved = "--iter";
	SECTION("iteration") {}
	SECTION("references") { reserved = "--ref"; }
	SECTION("classes") { reserved = "--K"; }
	SECTION("seed") { reserved = "--random_seed"; }
	SECTION("SOM") { reserved = "--som"; }
	job.joboptions["other_args"].setString(reserved + " 4");
	std::vector<std::string> commands;
	std::string final_command, error_message;
	REQUIRE_FALSE(generateCommands(job, commands, final_command, error_message));
	REQUIRE(error_message.find(reserved) != std::string::npos);

	removeConsensusSourceModel(directory);
	std::remove((directory + "job.star").c_str());
	::rmdir(directory.c_str());
}

// ---------------------------------------------------------------------------
// Select2D filament voting
// ---------------------------------------------------------------------------

TEST_CASE("Select2D: keeps runtime controls out of the pipeline window",
          "[pipeline][select2d]")
{
	RelionJob job;
	job.clear();
	job.initialise(PROC_SELECT2D);
	REQUIRE(job.joboptions.find("fn_optimiser") != job.joboptions.end());
	REQUIRE(job.joboptions.find("nr_types") == job.joboptions.end());
	REQUIRE(job.joboptions.find("do_similarity_sort") == job.joboptions.end());
}

TEST_CASE("Select2D: launches the dedicated interactive program",
          "[pipeline][select2d]")
{
	RelionJob job;
	job.clear();
	job.initialise(PROC_SELECT2D);
	job.joboptions["fn_optimiser"].setString("Class2D/job001/run_it025_optimiser.star");

	std::string command;
	REQUIRE(generateCommand(job, command));
	REQUIRE(command.find("relion_select_2d_classes") != std::string::npos);
	REQUIRE(command.find("relion_display") == std::string::npos);
	REQUIRE(command.find("--i Class2D/job001/run_it025_optimiser.star") != std::string::npos);
	REQUIRE(command.find("--o Select2D/job001/") != std::string::npos);
	REQUIRE(job.outputNodes.empty()); // The GUI registers its runtime-selected outputs dynamically.
}

TEST_CASE("Select2D: requires an optimiser input", "[pipeline][select2d]")
{
	RelionJob job;
	job.clear();
	job.initialise(PROC_SELECT2D);

	std::string command;
	REQUIRE_FALSE(generateCommand(job, command));
}

// ---------------------------------------------------------------------------
// Select: recover full filaments
// ---------------------------------------------------------------------------

static bool generateSelectCommands(RelionJob &job, std::vector<std::string> &commands)
{
	std::string outputname, final_command, error_message;
	return job.getCommands(outputname, commands, final_command, false, 1, error_message);
}

static bool hasOutputNode(const RelionJob &job, const std::string &name)
{
	for (const auto &node : job.outputNodes)
		if (node.name == name) return true;
	return false;
}

static void setUpSelectJob(RelionJob &job)
{
	job.clear();
	job.initialise(PROC_CLASSSELECT);
	job.joboptions["min_fraction_threshold"].setString("0.6");
}

TEST_CASE("Select: interactive selection recovers full filaments in relion_display after each save",
          "[pipeline][select][recover_filaments]")
{
	// The selection window runs in the background, so a second command could run before the selection is saved
	RelionJob job;
	setUpSelectJob(job);
	job.joboptions["fn_model"].setString("Class2D/job010/run_it025_optimiser.star");

	std::vector<std::string> commands;
	REQUIRE(generateSelectCommands(job, commands));
	REQUIRE(commands.size() == 1);
	REQUIRE(commands[0].find("relion_display") != std::string::npos);
	REQUIRE(commands[0].find("--fn_parts Select/job001/particles.star") != std::string::npos);
	REQUIRE(commands[0].find("--fn_full_filaments Select/job001/particles_fullfilaments_0.6.star") != std::string::npos);
	REQUIRE(commands[0].find("--full_filaments_min_fraction 0.6") != std::string::npos);
	REQUIRE(commands[0].find("--full_filaments_star") == std::string::npos);
	REQUIRE(commands[0].find("relion_star_handler") == std::string::npos);
	REQUIRE(commands[0].find("helicon") == std::string::npos);
	REQUIRE(commands[0].find("--pipeline_control Select/job001/") != std::string::npos);

	REQUIRE(hasOutputNode(job, "Select/job001/particles.star"));
	REQUIRE(hasOutputNode(job, "Select/job001/particles_fullfilaments_0.6.star"));
}

TEST_CASE("Select: passes the full STAR file and makes it an input node",
          "[pipeline][select][recover_filaments]")
{
	RelionJob job;
	setUpSelectJob(job);
	job.joboptions["fn_data"].setString("Class3D/job020/run_it025_data.star");
	job.joboptions["full_particle_star_file_path"].setString("Extract/job005/particles.star");

	std::vector<std::string> commands;
	REQUIRE(generateSelectCommands(job, commands));
	REQUIRE(commands.size() == 1);
	REQUIRE(commands[0].find("--fn_imgs Select/job001/particles.star") != std::string::npos);
	REQUIRE(commands[0].find("--full_filaments_star Extract/job005/particles.star") != std::string::npos);
	bool has_input = false;
	for (const auto &node : job.inputNodes)
		if (node.name == "Extract/job005/particles.star") has_input = true;
	REQUIRE(has_input);
}

TEST_CASE("Select: recovers full filaments with relion_star_handler after automated 2D class selection",
          "[pipeline][select][recover_filaments]")
{
	RelionJob job;
	setUpSelectJob(job);
	job.joboptions["fn_model"].setString("Class2D/job010/run_it025_optimiser.star");
	job.joboptions["do_class_ranker"].setString("Yes");
	job.joboptions["full_particle_star_file_path"].setString("Extract/job005/particles.star");

	std::vector<std::string> commands;
	REQUIRE(generateSelectCommands(job, commands));
	REQUIRE(commands.size() == 2);
	REQUIRE(commands[0].find("relion_class_ranker") != std::string::npos);
	REQUIRE(commands[0].find("--fn_full_filaments") == std::string::npos);
	REQUIRE(commands[1].find("`which relion_star_handler` --recover_full_filaments") != std::string::npos);
	REQUIRE(commands[1].find("--i Select/job001/particles.star") != std::string::npos);
	REQUIRE(commands[1].find("--o Select/job001/particles_fullfilaments_0.6.star") != std::string::npos);
	REQUIRE(commands[1].find("--min_fraction 0.6") != std::string::npos);
	REQUIRE(commands[1].find("--full_star Extract/job005/particles.star") != std::string::npos);

	// Only the last command marks the job as finished
	REQUIRE(commands[0].find("--pipeline_control") == std::string::npos);
	REQUIRE(commands[1].find("--pipeline_control Select/job001/") != std::string::npos);
	REQUIRE(hasOutputNode(job, "Select/job001/particles_fullfilaments_0.6.star"));
}

TEST_CASE("Select: no filament recovery when it is off or there are no particles",
          "[pipeline][select][recover_filaments]")
{
	RelionJob job;
	std::vector<std::string> commands;

	SECTION("switched off")
	{
		setUpSelectJob(job);
		job.joboptions["fn_model"].setString("Class2D/job010/run_it025_optimiser.star");
		job.joboptions["do_recover_full_filaments"].setString("No");
		REQUIRE(generateSelectCommands(job, commands));
		REQUIRE(commands.size() == 1);
		REQUIRE(commands[0].find("--fn_full_filaments") == std::string::npos);
		REQUIRE(commands[0].find("--pipeline_control Select/job001/") != std::string::npos);
		REQUIRE_FALSE(hasOutputNode(job, "Select/job001/particles_fullfilaments_0.6.star"));
	}

	SECTION("selecting micrographs")
	{
		setUpSelectJob(job);
		job.joboptions["fn_mic"].setString("CtfFind/job003/micrographs_ctf.star");
		REQUIRE(generateSelectCommands(job, commands));
		REQUIRE(commands.size() == 1);
		REQUIRE(commands[0].find("--fn_full_filaments") == std::string::npos);
	}

	SECTION("removing duplicates")
	{
		setUpSelectJob(job);
		job.joboptions["fn_data"].setString("Refine3D/job030/run_data.star");
		job.joboptions["do_remove_duplicates"].setString("Yes");
		REQUIRE(generateSelectCommands(job, commands));
		REQUIRE(commands.size() == 1);
		REQUIRE(commands[0].find("--recover_full_filaments") == std::string::npos);
	}
}

TEST_CASE("Class2DConsensus: rejects unknown assignment methods", "[pipeline][consensus]")
{
    RelionJob job;
    job.clear();
    job.initialise(PROC_CLASS2D_CONSENSUS);
    job.joboptions["consensus_method"].setString("invalid");
    std::vector<std::string> commands;
    std::string final_command, error_message;
    REQUIRE_FALSE(generateCommands(job, commands, final_command, error_message));
    REQUIRE(error_message.find("unknown consensus assignment method") != std::string::npos);
}

// ---------------------------------------------------------------------------
// MPI processes and threads chosen from a number of CPUs
// ---------------------------------------------------------------------------

TEST_CASE("Refinement jobs: MPI processes and threads chosen from the number of CPUs", "[pipeline]")
{
	setenv("RELION_CPUS_PER_GPU", "8", 1);
	setenv("RELION_GPU_MEMORY_GB", "24", 1); // independent of the GPU of the test computer
	RelionJob job = makeClass2DJob();
	REQUIRE(job.joboptions.find("auto_parallel") != job.joboptions.end());
	REQUIRE(job.joboptions.find("nr_cpus") != job.joboptions.end());
	job.joboptions["auto_parallel"].setString("Yes");
	job.joboptions["use_gpu"].setString("Yes");
	job.joboptions["gpu_ids"].setString("0:1");
	job.joboptions["nr_cpus"].setString("16");

	std::vector<std::string> commands;
	std::string final_command, error_message;
	REQUIRE(generateCommands(job, commands, final_command, error_message));
	REQUIRE(commands.size() == 1);
	// the measured rule (EM Class2D: 4 workers per GPU), as in the hover hint and relion_launch
	CHECK(job.joboptions["nr_mpi"].getString() == "9");
	CHECK(job.joboptions["nr_threads"].getString() == "2");
	CHECK(commands[0].find("relion_refine_mpi") != std::string::npos);
	CHECK(commands[0].find("--j 2") != std::string::npos);
	// run here, relion_launch makes the final choice on this computer, as on a queue node
	CHECK(final_command.find("`which relion_launch` `which relion_refine_mpi`") != std::string::npos);
	CHECK(final_command.find("mpirun") == std::string::npos);

	// chosen by hand: the numbers given are used
	job.joboptions["auto_parallel"].setString("No");
	job.joboptions["nr_mpi"].setString("1");
	job.joboptions["nr_threads"].setString("2");
	REQUIRE(generateCommands(job, commands, final_command, error_message));
	CHECK(commands[0].find("relion_refine_mpi") == std::string::npos);
	CHECK(commands[0].find("--j 2") != std::string::npos);
	unsetenv("RELION_CPUS_PER_GPU");
	unsetenv("RELION_GPU_MEMORY_GB");
}

TEST_CASE("Refinement jobs: jobs saved before the automatic choice keep their numbers", "[pipeline]")
{
	RelionJob job = makeClass2DJob();
	job.joboptions["auto_parallel"].setString("Yes");
	std::string fn = "auto_parallel_old_" + integerToString((int)std::time(NULL)) + ".star";
	job.write(fn);
	// remove the options from the file, as an older RELION would have written it
	{
		std::ifstream in(fn.c_str());
		std::string line, text;
		while (std::getline(in, line))
			if (line.find("auto_parallel") == std::string::npos && line.find("nr_cpus") == std::string::npos)
				text += line + "\n";
		in.close();
		std::ofstream(fn.c_str()) << text;
	}
	RelionJob loaded;
	loaded.clear();
	bool is_continue = false;
	REQUIRE(loaded.read(fn, is_continue, true));
	CHECK(loaded.joboptions["auto_parallel"].getString() == "No");
	std::remove(fn.c_str());
}

TEST_CASE("Refinement jobs: only refinement jobs choose MPI processes and threads", "[pipeline]")
{
	for (int type : {PROC_2DCLASS, PROC_3DCLASS, PROC_INIMODEL, PROC_3DAUTO, PROC_MULTIBODY})
	{
		RelionJob job;
		job.initialise(type);
		CHECK(job.joboptions.find("auto_parallel") != job.joboptions.end());
	}
	for (int type : {PROC_EXTRACT, PROC_MOTIONCORR, PROC_AUTOPICK, PROC_RECONSTRUCT3D})
	{
		RelionJob job;
		job.initialise(type);
		CHECK(job.joboptions.find("auto_parallel") == job.joboptions.end());
	}
}

TEST_CASE("Queued jobs: an empty submission-script field means RELION's own Slurm script", "[pipeline]")
{
	setenv("RELION_CPUS_PER_GPU", "8", 1);
	const char *saved = getenv("RELION_QSUB_TEMPLATE");
	const std::string saved_value = saved ? saved : "";
	unsetenv("RELION_QSUB_TEMPLATE");

	RelionJob job;
	job.clear();
	job.initialise(PROC_3DAUTO);
	job.label = get_proc_label(job.type);
	REQUIRE(job.joboptions["qsubscript"].getString() == "");
	for (const char *key : {"slurm_gpus", "slurm_mem", "slurm_time", "slurm_exclude", "slurm_args"})
		REQUIRE(job.joboptions.find(key) != job.joboptions.end());
	job.joboptions["fn_img"].setString("particles.star");
	job.joboptions["fn_ref"].setString("ref.mrc");
	job.joboptions["do_queue"].setString("Yes");
	job.joboptions["qsub"].setString("bash");          // ignored by the built-in script
	job.joboptions["queuename"].setString("");
	job.joboptions["use_gpu"].setString("Yes");
	job.joboptions["slurm_gpus"].setString("1");
	job.joboptions["slurm_mem"].setString("12");
	job.joboptions["slurm_time"].setString("1-00:00:00");
	job.joboptions["slurm_exclude"].setString("n3,n7");
	job.joboptions["auto_parallel"].setString("Yes");
	job.joboptions["nr_cpus"].setString("8");
	job.joboptions["scratch_dir"].setString("");

	std::string stem = "builtin_slurm_test_" + integerToString((int)std::clock());
	std::string outputname = stem + "/";
	std::vector<std::string> commands;
	std::string final_command, error_message;
	REQUIRE(generateCommands(job, commands, final_command, error_message, true, outputname));
	CHECK(final_command.find("sbatch " + outputname + "run_submit.script") == 0);
	std::ifstream fs((outputname + "run_submit.script").c_str());
	std::string script((std::istreambuf_iterator<char>(fs)), std::istreambuf_iterator<char>());
	INFO(script);
	// auto parallel: one task with the job's 8 CPUs; relion_launch chooses the processes on the node
	CHECK(script.find("#SBATCH --ntasks=1\n") != std::string::npos);
	CHECK(script.find("#SBATCH --cpus-per-task=8\n") != std::string::npos);
	CHECK(script.find("#SBATCH --gpus=1\n") != std::string::npos);
	CHECK(script.find("#SBATCH --mem=12G\n") != std::string::npos);
	CHECK(script.find("#SBATCH --time=1-00:00:00\n") != std::string::npos);
	CHECK(script.find("#SBATCH --exclude=n3,n7\n") != std::string::npos);
	CHECK(script.find("#SBATCH --output=" + outputname + "run.out") != std::string::npos);
	CHECK(script.find("relion_launch `which relion_refine_mpi`") != std::string::npos);
	CHECK(script.find("mpirun") == std::string::npos);
	CHECK(script.find("XXX") == std::string::npos);

	// numbers given by hand: auto-refine on 1 GPU, a leader and 2 workers with 4 threads each
	job.joboptions["auto_parallel"].setString("No");
	job.joboptions["nr_mpi"].setString("3");
	job.joboptions["nr_threads"].setString("4");
	REQUIRE(generateCommands(job, commands, final_command, error_message, true, outputname));
	{
		std::ifstream fh((outputname + "run_submit.script").c_str());
		const std::string hand((std::istreambuf_iterator<char>(fh)), std::istreambuf_iterator<char>());
		INFO(hand);
		CHECK(hand.find("#SBATCH --ntasks=2\n") != std::string::npos);
		CHECK(hand.find("#SBATCH --cpus-per-task=4\n") != std::string::npos);
		CHECK(hand.find("mpirun --oversubscribe --bind-to none -n 3 ") != std::string::npos);
		CHECK(hand.find("relion_launch") == std::string::npos);
	}
	job.joboptions["auto_parallel"].setString("Yes");

	// the GUI's preview: the script as the fields are now, with nothing written (not the job's
	// existing script, no new folder)
	job.preview_script = true;
	job.joboptions["slurm_time"].setString("2:00:00");
	REQUIRE(generateCommands(job, commands, final_command, error_message, false, outputname));
	CHECK(job.script_text.find("#SBATCH --time=2:00:00\n") != std::string::npos);
	{
		std::ifstream fh((outputname + "run_submit.script").c_str());
		const std::string on_disc((std::istreambuf_iterator<char>(fh)), std::istreambuf_iterator<char>());
		CHECK(on_disc.find("#SBATCH --time=2:00:00") == std::string::npos);
	}
	REQUIRE(generateCommands(job, commands, final_command, error_message, false, stem + "_new/"));
	CHECK(job.script_text.find("#SBATCH --output=" + stem + "_new/run.out") != std::string::npos);
	struct stat st;
	CHECK(stat((stem + "_new").c_str(), &st) != 0);
	job.preview_script = false;
	job.joboptions["slurm_time"].setString("1-00:00:00");

	// no GPUs asked for when the job does not use them; a bad memory value is refused
	job.joboptions["use_gpu"].setString("No");
	REQUIRE(generateCommands(job, commands, final_command, error_message, true, outputname));
	std::ifstream fs2((outputname + "run_submit.script").c_str());
	std::string script2((std::istreambuf_iterator<char>(fs2)), std::istreambuf_iterator<char>());
	CHECK(script2.find("--gpus") == std::string::npos);
	job.joboptions["slurm_mem"].setString("lots");
	CHECK_FALSE(generateCommands(job, commands, final_command, error_message, true, outputname));
	CHECK(error_message.find("Memory must be a number of GB") != std::string::npos);

	if (saved) setenv("RELION_QSUB_TEMPLATE", saved_value.c_str(), 1);
	unsetenv("RELION_CPUS_PER_GPU");
	std::remove((outputname + "run_submit.script").c_str());
	std::remove((outputname + "note.txt").c_str());
	std::string cleanup = "rm -rf " + stem;
	CHECK(system(cleanup.c_str()) == 0);
}

TEST_CASE("Queued jobs: in RELION's own Slurm script every process of other programs works", "[pipeline]")
{
	const char *saved = getenv("RELION_QSUB_TEMPLATE");
	const std::string saved_value = saved ? saved : "";
	unsetenv("RELION_QSUB_TEMPLATE");
	RelionJob job;
	job.clear();
	job.initialise(PROC_CTFFIND);
	job.label = get_proc_label(job.type);
	job.joboptions["input_star_mics"].setString("mics.star");
	job.joboptions["do_queue"].setString("Yes");
	job.joboptions["queuename"].setString("");
	job.joboptions["nr_mpi"].setString("4");
	job.joboptions["slurm_mem"].setString("8");
	std::string stem = "builtin_slurm_ctf_" + integerToString((int)std::clock());
	std::string outputname = stem + "/";
	std::vector<std::string> commands;
	std::string final_command, error_message;
	REQUIRE(generateCommands(job, commands, final_command, error_message, true, outputname));
	std::ifstream fs((outputname + "run_submit.script").c_str());
	std::string script((std::istreambuf_iterator<char>(fs)), std::istreambuf_iterator<char>());
	INFO(script);
	CHECK(script.find("#SBATCH --ntasks=4\n") != std::string::npos);
	CHECK(script.find("--oversubscribe") == std::string::npos);
	CHECK(script.find("--gpus") == std::string::npos);
	if (saved) setenv("RELION_QSUB_TEMPLATE", saved_value.c_str(), 1);
	std::string cleanup = "rm -rf " + stem;
	CHECK(system(cleanup.c_str()) == 0);
}

TEST_CASE("Queued jobs: only jobs that run on GPUs ask Slurm for them", "[pipeline]")
{
	const char *saved = getenv("RELION_QSUB_TEMPLATE");
	const std::string saved_value = saved ? saved : "";
	unsetenv("RELION_QSUB_TEMPLATE");
	RelionJob mc;
	mc.initialise(PROC_MOTIONCORR);
	mc.joboptions["slurm_gpus"].setString("1");
	mc.joboptions["do_own_motioncor"].setString("Yes");
	CHECK_FALSE(mc.usesGpu());
	CHECK(mc.slurmRequest().gpus == 0);
	mc.joboptions["do_own_motioncor"].setString("No");      // MotionCor2
	CHECK(mc.usesGpu());
	CHECK(mc.slurmRequest().gpus == 1);

	RelionJob pick;
	pick.initialise(PROC_AUTOPICK);
	pick.joboptions["use_gpu"].setString("Yes");
	pick.joboptions["do_log"].setString("Yes");
	CHECK_FALSE(pick.usesGpu());
	pick.joboptions["do_log"].setString("No");
	CHECK(pick.usesGpu());

	for (int type : {PROC_CTFFIND, PROC_EXTRACT, PROC_POST, PROC_MASKCREATE})
	{
		RelionJob job;
		job.initialise(type);
		job.joboptions["slurm_gpus"].setString("2");
		CHECK_FALSE(job.usesGpu());
		CHECK(job.slurmRequest().gpus == 0);
	}
	RelionJob refine;
	refine.initialise(PROC_3DAUTO);
	refine.joboptions["slurm_gpus"].setString("2");
	refine.joboptions["use_gpu"].setString("No");
	CHECK(refine.slurmRequest().gpus == 0);
	refine.joboptions["use_gpu"].setString("Yes");
	CHECK(refine.slurmRequest().gpus == 2);
	// auto parallel: one task with all the CPUs, the processes chosen by relion_launch on the node
	REQUIRE(refine.joboptions.find("auto_parallel") != refine.joboptions.end());
	refine.joboptions["auto_parallel"].setString("No");
	CHECK_FALSE(refine.slurmRequest().launch);
	{
		refine.joboptions["auto_parallel"].setString("Yes");
		refine.joboptions["nr_cpus"].setString("24");
		const slurmscript::Request lr = refine.slurmRequest();
		CHECK(lr.launch);
		CHECK(lr.mpi == 1);
		CHECK(lr.threads == 24);
		CHECK(lr.gpus == 2);
		refine.joboptions["auto_parallel"].setString("No");
	}

	// Class3D without alignment: the GPU unless RELION_GPU_SKIP_ALIGN=0; the default needs no
	// variable on the node
	const char *saved_skip = getenv("RELION_GPU_SKIP_ALIGN");
	const std::string saved_skip_value = saved_skip ? saved_skip : "";
	RelionJob c3d;
	c3d.initialise(PROC_3DCLASS);
	c3d.joboptions["slurm_gpus"].setString("1");
	c3d.joboptions["use_gpu"].setString("Yes");
	unsetenv("RELION_GPU_SKIP_ALIGN");
	CHECK(c3d.usesGpu());                       // with alignment
	CHECK(c3d.slurmRequest().exports.empty());
	c3d.joboptions["dont_skip_align"].setString("No");
	CHECK(c3d.usesGpu());                       // without alignment: still on the GPU
	CHECK(c3d.slurmRequest().gpus == 1);
	CHECK(c3d.slurmRequest().exports.empty());
	setenv("RELION_GPU_SKIP_ALIGN", "0", 1);
	CHECK_FALSE(c3d.usesGpu());
	CHECK(c3d.slurmRequest().gpus == 0);
	if (saved_skip) setenv("RELION_GPU_SKIP_ALIGN", saved_skip_value.c_str(), 1);
	else unsetenv("RELION_GPU_SKIP_ALIGN");
	if (saved) setenv("RELION_QSUB_TEMPLATE", saved_value.c_str(), 1);
}

TEST_CASE("Queued jobs: a site template keeps its extra fields and no built-in ones", "[pipeline]")
{
	const char *saved = getenv("RELION_QSUB_TEMPLATE");
	const std::string saved_value = saved ? saved : "";
	setenv("RELION_QSUB_TEMPLATE", "/some/site/template.sh", 1);
	RelionJob job;
	job.initialise(PROC_3DAUTO);
	CHECK(job.joboptions["qsubscript"].getString() == "/some/site/template.sh");
	CHECK(job.joboptions.find("slurm_mem") == job.joboptions.end());
	if (saved) setenv("RELION_QSUB_TEMPLATE", saved_value.c_str(), 1);
	else unsetenv("RELION_QSUB_TEMPLATE");
}

// ---------------------------------------------------------------------------
// Helical local averaging range: Angstroms, whatever the box size or pixel size
// ---------------------------------------------------------------------------

TEST_CASE("Refine3D: helical averaging range is sent in Angstroms",
          "[pipeline][refine3d][helical]")
{
	RelionJob job;
	job.clear();
	job.initialise(PROC_3DAUTO);
	job.label = get_proc_label(job.type);
	job.joboptions["fn_img"].setString("particles_not_readable.star");   // the box size must not matter
	job.joboptions["fn_ref"].setString("ref.mrc");
	job.joboptions["nr_mpi"].setString("3");
	job.joboptions["nr_threads"].setString("1");
	job.joboptions["do_queue"].setString("No");
	job.joboptions["scratch_dir"].setString("");
	job.joboptions["do_helix"].setString("Yes");
	job.joboptions["helical_range_distance"].setString("90");
	std::vector<std::string> commands;
	std::string final_command, error_message;
	REQUIRE(generateCommands(job, commands, final_command, error_message));
	REQUIRE(commands[0].find(" --helical_sigma_distance_A 30") != std::string::npos);
	REQUIRE(commands[0].find(" --helical_sigma_distance ") == std::string::npos);
}

// ---------------------------------------------------------------------------
// Helical segments: cylindrical mask, and the tube in 3D reconstruction
// ---------------------------------------------------------------------------

TEST_CASE("Helical refinement jobs: cylindrical-mask choice emits a flag either way", "[pipeline][helix]")
{
	for (int type : {PROC_2DCLASS, PROC_3DCLASS, PROC_3DAUTO})
	{
		INFO("job type " << type);
		RelionJob job;
		setUpRefineJob(job, type);
		REQUIRE(job.joboptions.find("helical_cylindrical_mask") != job.joboptions.end());
		CHECK(job.joboptions["helical_cylindrical_mask"].getBoolean());   // default Yes
		job.joboptions["do_helix"].setString("Yes");
		if (job.joboptions.find("helical_rise") != job.joboptions.end())
			job.joboptions["helical_rise"].setString("4.75");
		std::string command;
		REQUIRE(generateCommand(job, command));
		CHECK(command.find(" --helical_cylindrical_mask") != std::string::npos);
		job.joboptions["helical_cylindrical_mask"].setString("No");
		REQUIRE(generateCommand(job, command));
		CHECK(command.find(" --dont_helical_cylindrical_mask") != std::string::npos);
		// not helical: neither
		job.joboptions["do_helix"].setString("No");
		REQUIRE(generateCommand(job, command));
		CHECK(command.find("helical_cylindrical_mask") == std::string::npos);
	}
}

TEST_CASE("Class2D: the per-class tube diameter choice emits a flag either way", "[pipeline][helix]")
{
	RelionJob job;
	setUpRefineJob(job, PROC_2DCLASS);
	REQUIRE(job.joboptions.find("helical_auto_diameter") != job.joboptions.end());
	job.joboptions["do_helix"].setString("Yes");
	std::string command;
	job.joboptions["helical_auto_diameter"].setString("Yes");
	REQUIRE(generateCommand(job, command));
	CHECK(command.find(" --helical_auto_diameter") != std::string::npos);
	job.joboptions["helical_cylindrical_mask"].setString("No");
	REQUIRE(generateCommand(job, command));
	CHECK(command.find(" --dont_helical_auto_diameter") != std::string::npos);
	job.joboptions["helical_cylindrical_mask"].setString("Yes");
	job.joboptions["helical_auto_diameter"].setString("No");
	REQUIRE(generateCommand(job, command));
	CHECK(command.find(" --dont_helical_auto_diameter") != std::string::npos);
	job.joboptions["do_helix"].setString("No");
	REQUIRE(generateCommand(job, command));
	CHECK(command.find("helical_auto_diameter") == std::string::npos);
}

TEST_CASE("Class2DConsensus: forwards helical_auto_diameter from source job", "[pipeline][helix][consensus]")
{
	const std::string directory = "class2d_consensus_autodian_" + integerToString((int)std::clock()) + "/";
	REQUIRE(::mkdir(directory.c_str(), 0700) == 0);
	for (bool auto_d : {false, true})
	{
		RelionJob source = makeClass2DJob();
		source.joboptions["nr_parallel_runs"].setString("2");
		source.joboptions["do_helix"].setString("Yes");
		source.joboptions["helical_cylindrical_mask"].setString("Yes");
		source.joboptions["helical_auto_diameter"].setString(auto_d ? "Yes" : "No");
		source.write(directory);
		writeConsensusSourceModel(directory, 4);

		RelionJob job;
		job.clear();
		job.initialise(PROC_CLASS2D_CONSENSUS);
		job.joboptions["fn_optimiser"].setString(directory + "run001_it025_optimiser.star");
		job.joboptions["nr_mpi"].setString("1");
		job.joboptions["do_queue"].setString("No");
		std::vector<std::string> commands;
		std::string final_command, error_message;
		REQUIRE(generateCommands(job, commands, final_command, error_message));
		REQUIRE(commands.size() == 2);
		CHECK((commands[1].find(" --helical_auto_diameter") != std::string::npos) == auto_d);
		CHECK((commands[1].find(" --dont_helical_auto_diameter") != std::string::npos) == !auto_d);

		removeConsensusSourceModel(directory);
		std::remove((directory + "job.star").c_str());
	}
	::rmdir(directory.c_str());
}

TEST_CASE("Class3D and Refine3D: automatic mask options emit explicit flags and settings", "[pipeline][auto_mask]")
{
	RelionJob refine;
	refine.clear();
	refine.initialise(PROC_3DAUTO);
	refine.label = get_proc_label(refine.type);
	refine.joboptions["fn_img"].setString("particles.star");
	refine.joboptions["fn_ref"].setString("ref.mrc");
	refine.joboptions["nr_mpi"].setString("3");
	refine.joboptions["nr_threads"].setString("1");
	refine.joboptions["do_queue"].setString("No");
	refine.joboptions["scratch_dir"].setString("");

	std::vector<RelionJob> jobs = {makeClass3DJob(), refine};
	for (RelionJob &job : jobs)
	{
		INFO("job type " << job.type);
		REQUIRE(job.joboptions.find("do_auto_mask") != job.joboptions.end());
		REQUIRE(job.joboptions.find("auto_mask_start_res") != job.joboptions.end());
		REQUIRE(job.joboptions.find("auto_mask_soft") != job.joboptions.end());
		REQUIRE(job.joboptions.find("auto_mask_mass") != job.joboptions.end());

		std::vector<std::string> commands;
		std::string final_command, error_message;

		job.joboptions["do_auto_mask"].setString("No");
		REQUIRE(generateCommands(job, commands, final_command, error_message));
		CHECK(commands[0].find(" --dont_auto_mask") != std::string::npos);
		CHECK(commands[0].find(" --auto_mask ") == std::string::npos);

		job.joboptions["do_auto_mask"].setString("Yes");
		job.joboptions["auto_mask_start_res"].setString("10");
		job.joboptions["auto_mask_soft"].setString("6");
		job.joboptions["auto_mask_mass"].setString("450");
		REQUIRE(generateCommands(job, commands, final_command, error_message));
		CHECK(commands[0].find(" --auto_mask --auto_mask_start_res 10 --auto_mask_soft 6 --auto_mask_mass 450") != std::string::npos);
		CHECK(commands[0].find(" --dont_auto_mask") == std::string::npos);

		job.joboptions["fn_mask"].setString("mask.mrc");
		error_message = "";
		REQUIRE_FALSE(generateCommands(job, commands, final_command, error_message));
		CHECK(error_message.find("not both") != std::string::npos);
	}
}

TEST_CASE("Helical refinement jobs: jobs saved before the cylindrical mask keep their mask", "[pipeline][helix]")
{
	RelionJob job;
	setUpRefineJob(job, PROC_3DCLASS);
	std::string fn = "cylmask_old_" + integerToString((int)std::time(NULL)) + ".star";
	job.write(fn);
	{
		std::ifstream in(fn.c_str());
		std::string line, text;
		while (std::getline(in, line))
			if (line.find("helical_cylindrical_mask") == std::string::npos)
				text += line + "\n";
		in.close();
		std::ofstream(fn.c_str()) << text;
	}
	RelionJob loaded;
	loaded.clear();
	bool is_continue = false;
	REQUIRE(loaded.read(fn, is_continue, true));
	CHECK(loaded.joboptions["helical_cylindrical_mask"].getString() == "No");
	std::remove(fn.c_str());
}

TEST_CASE("Reconstruct3D: the tube diameter goes to relion_reconstruct for symmetry and fused extraction", "[pipeline][reconstruct3d][helix]")
{
	RelionJob job;
	job.clear();
	job.initialise(PROC_RECONSTRUCT3D);
	job.label = get_proc_label(job.type);
	job.joboptions["fn_img"].setString("particles.star");
	job.joboptions["nr_mpi"].setString("1");
	job.joboptions["nr_threads"].setString("1");
	job.joboptions["do_queue"].setString("No");
	REQUIRE(job.joboptions["helical_tube_outer_diameter"].getString() == "-1");

	std::string command;
	REQUIRE(generateCommand(job, command));
	CHECK(command.find("--helical_outer_diameter") == std::string::npos);

	// helical symmetry without a tube: as before
	job.joboptions["do_apply_helical_symmetry"].setString("Yes");
	job.joboptions["helical_rise"].setString("4.75");
	job.joboptions["helical_twist"].setString("-1.2");
	REQUIRE(generateCommand(job, command));
	CHECK(command.find("--helical_rise 4.75") != std::string::npos);
	CHECK(command.find("--helical_outer_diameter") == std::string::npos);
	CHECK(command.find("--helical_z_percentage") == std::string::npos);

	// with a tube: real-space symmetry within it
	job.joboptions["helical_tube_outer_diameter"].setString("200");
	REQUIRE(generateCommand(job, command));
	CHECK(command.find("--helical_outer_diameter 200") != std::string::npos);
	CHECK(command.find("--helical_z_percentage 0.3") != std::string::npos);

	// a tube without symmetry (fused extraction of segments): the tube, no Z percentage
	job.joboptions["do_apply_helical_symmetry"].setString("No");
	REQUIRE(generateCommand(job, command));
	CHECK(command.find("--helical_outer_diameter 200") != std::string::npos);
	CHECK(command.find("--helical_z_percentage") == std::string::npos);
	CHECK(command.find("--fused_helical_diameter") == std::string::npos);
}

// ---------------------------------------------------------------------------
// Class order, two rounds
// ---------------------------------------------------------------------------

TEST_CASE("Class2D: sort-classes checkbox emits a flag either way", "[pipeline][class2d][class_order]")
{
	unsetenv("RELION_SORT_CLASSES");
	RelionJob job = makeClass2DJob();
	REQUIRE_FALSE(job.joboptions["do_sort_classes"].getBoolean());
	std::vector<std::string> commands;
	std::string final_command, error_message;
	REQUIRE(generateCommands(job, commands, final_command, error_message));
	CHECK(commands[0].find(" --dont_sort_classes") != std::string::npos);
	job.joboptions["do_sort_classes"].setString("Yes");
	REQUIRE(generateCommands(job, commands, final_command, error_message));
	CHECK(commands[0].find(" --sort_classes") != std::string::npos);
	CHECK(commands[0].find(" --dont_sort_classes") == std::string::npos);
}

TEST_CASE("Class3D: two rounds", "[pipeline][class3d][class_order]")
{
	RelionJob job;
	job.clear();
	job.initialise(PROC_3DCLASS);
	job.label = get_proc_label(job.type);
	job.joboptions["fn_img"].setString("particles.star");
	job.joboptions["fn_ref"].setString("ref.mrc");
	job.joboptions["nr_mpi"].setString("1");
	job.joboptions["nr_threads"].setString("1");
	job.joboptions["do_queue"].setString("No");
	job.joboptions["scratch_dir"].setString("");
	std::vector<std::string> commands;
	std::string final_command, error_message;

	SECTION("default: one round")
	{
		REQUIRE(generateCommands(job, commands, final_command, error_message));
		REQUIRE(commands.size() == 1);
		CHECK(commands[0].find("_round1") == std::string::npos);
	}
	SECTION("two rounds: the second from the first's last model, low-passed to 20 A")
	{
		job.joboptions["do_two_rounds"].setString("Yes");
		REQUIRE(generateCommands(job, commands, final_command, error_message));
		REQUIRE(commands.size() == 2);
		const std::string &r1 = commands[0], &r2 = commands[1];
		CHECK(r1.find("run_round1 ") != std::string::npos);
		CHECK(r1.find(" --ref ref.mrc") != std::string::npos);
		CHECK(r1.find("--pipeline_control") == std::string::npos);  // only the second round ends the job
		CHECK(r2.find("run_round1_it025_model.star") != std::string::npos);
		CHECK(r2.find(" --ref ref.mrc") == std::string::npos);
		CHECK(r2.find("run_round1 ") == std::string::npos);
		CHECK(r2.find(" --ref_lowpass 20") != std::string::npos);
		CHECK(r2.find(" --ini_high 20") != std::string::npos);  // the default 60 is too coarse for round 2
		CHECK(r2.find(" --ini_high 60") == std::string::npos);
		CHECK(r2.find("--pipeline_control") != std::string::npos);
		CHECK(final_command.find(" && ") != std::string::npos);
	}
	SECTION("two rounds keep a finer initial low-pass filter")
	{
		job.joboptions["do_two_rounds"].setString("Yes");
		job.joboptions["ini_high"].setString("10");
		REQUIRE(generateCommands(job, commands, final_command, error_message));
		REQUIRE(commands.size() == 2);
		CHECK(commands[1].find(" --ini_high 10") != std::string::npos);
		CHECK(commands[1].find(" --ini_high 20") == std::string::npos);
	}
	SECTION("a continuation runs once")
	{
		job.is_continue = true;
		job.joboptions["fn_cont"].setString("Class3D/job007/run_it025_optimiser.star");
		job.joboptions["do_two_rounds"].setString("Yes");
		REQUIRE(generateCommands(job, commands, final_command, error_message));
		REQUIRE(commands.size() == 1);
		CHECK(commands[0].find("_round1") == std::string::npos);
	}
}

// ---------------------------------------------------------------------------
// Down-weighting of filament-end segments (Class2D, Class3D, Refine3D)
// ---------------------------------------------------------------------------

TEST_CASE("Helical jobs: the weight of filament-end segments reaches the command line only when below 1",
          "[pipeline][class2d][class3d][refine3d][helical_end_weight]")
{
	RelionJob refine;
	refine.clear();
	refine.initialise(PROC_3DAUTO);
	refine.label = get_proc_label(refine.type);
	refine.joboptions["fn_img"].setString("particles.star");
	refine.joboptions["fn_ref"].setString("ref.mrc");
	refine.joboptions["nr_mpi"].setString("3");
	refine.joboptions["nr_threads"].setString("1");
	refine.joboptions["do_queue"].setString("No");
	refine.joboptions["scratch_dir"].setString("");

	std::vector<RelionJob> jobs = {makeClass2DJob(), makeClass3DJob(), refine};
	for (RelionJob &job : jobs)
	{
		INFO("job type " << job.type);
		REQUIRE(job.joboptions.find("helical_end_weight") != job.joboptions.end());
		std::vector<std::string> commands;
		std::string final_command, error_message;
		REQUIRE(job.joboptions["helical_end_weight"].getNumber(error_message) == 1.);
		REQUIRE(error_message == "");

		// Not a helical job: nothing, whatever the weight
		job.joboptions["helical_end_weight"].setString("0.5");
		REQUIRE(generateCommands(job, commands, final_command, error_message));
		CHECK(commands[0].find("--helical_end_weight") == std::string::npos);

		job.joboptions["do_helix"].setString("Yes");
		job.joboptions["helical_tube_outer_diameter"].setString("200");

		job.joboptions["helical_end_weight"].setString("1");
		REQUIRE(generateCommands(job, commands, final_command, error_message));
		CHECK(commands[0].find("--helical_end_weight") == std::string::npos);

		job.joboptions["helical_end_weight"].setString("0.5");
		REQUIRE(generateCommands(job, commands, final_command, error_message));
		CHECK(commands[0].find(" --helical_end_weight 0.5") != std::string::npos);

		job.joboptions["helical_end_weight"].setString("0");
		REQUIRE(generateCommands(job, commands, final_command, error_message));
		CHECK(commands[0].find(" --helical_end_weight 0") != std::string::npos);

		job.joboptions["helical_end_weight"].setString("1.5");
		error_message = "";
		REQUIRE_FALSE(generateCommands(job, commands, final_command, error_message));
		CHECK(error_message.find("between 0 and 1") != std::string::npos);
	}
}

TEST_CASE("Class2D and Class2DConsensus: automatic mask options emit explicit flags and settings", "[pipeline][auto_mask]")
{
	RelionJob job2d = makeClass2DJob();
	REQUIRE(job2d.joboptions.find("do_auto_mask") != job2d.joboptions.end());
	REQUIRE(job2d.joboptions.find("auto_mask_start_res") != job2d.joboptions.end());
	REQUIRE(job2d.joboptions.find("auto_mask_soft") != job2d.joboptions.end());
	REQUIRE(job2d.joboptions.find("auto_mask_mass") != job2d.joboptions.end());
	CHECK_FALSE(job2d.joboptions["do_auto_mask"].getBoolean());

	std::vector<std::string> commands;
	std::string final_command, error_message;

	job2d.joboptions["do_auto_mask"].setString("No");
	REQUIRE(generateCommands(job2d, commands, final_command, error_message));
	CHECK(commands[0].find(" --dont_auto_mask") != std::string::npos);
	CHECK(commands[0].find(" --auto_mask ") == std::string::npos);

	job2d.joboptions["do_auto_mask"].setString("Yes");
	job2d.joboptions["auto_mask_start_res"].setString("14");
	job2d.joboptions["auto_mask_soft"].setString("8");
	job2d.joboptions["auto_mask_mass"].setString("350");
	REQUIRE(generateCommands(job2d, commands, final_command, error_message));
	CHECK(commands[0].find(" --auto_mask --auto_mask_start_res 14 --auto_mask_soft 8 --auto_mask_mass 350") != std::string::npos);
	CHECK(commands[0].find(" --dont_auto_mask") == std::string::npos);

	// Class2DConsensus forwards the auto-mask configuration from the source Class2D job
	const std::string directory = "class2d_consensus_automask_" + integerToString((int)std::clock()) + "/";
	REQUIRE(::mkdir(directory.c_str(), 0700) == 0);
	RelionJob source = makeClass2DJob();
	source.joboptions["nr_parallel_runs"].setString("2");
	source.joboptions["do_auto_mask"].setString("Yes");
	source.joboptions["auto_mask_start_res"].setString("14");
	source.joboptions["auto_mask_soft"].setString("8");
	source.joboptions["auto_mask_mass"].setString("350");
	source.write(directory);
	writeConsensusSourceModel(directory, 6);

	RelionJob consensus;
	consensus.clear();
	consensus.initialise(PROC_CLASS2D_CONSENSUS);
	consensus.joboptions["fn_optimiser"].setString(directory + "run001_it025_optimiser.star");
	consensus.joboptions["nr_mpi"].setString("1");
	consensus.joboptions["nr_threads"].setString("2");
	consensus.joboptions["do_queue"].setString("No");
	consensus.joboptions["scratch_dir"].setString("");
	REQUIRE(generateCommands(consensus, commands, final_command, error_message));
	REQUIRE(commands.size() == 2);
	CHECK(commands[1].find(" --auto_mask --auto_mask_start_res 14 --auto_mask_soft 8 --auto_mask_mass 350") != std::string::npos);
	CHECK(commands[1].find(" --dont_auto_mask") == std::string::npos);

	removeConsensusSourceModel(directory);
	std::remove((directory + "job.star").c_str());
	std::remove((directory + "run.job").c_str());
	::rmdir(directory.c_str());
}

TEST_CASE("HelixSubClassify: job options, CLI flags, Slurm script, and validation", "[pipeline][helix_subclassify]")
{
	unsetenv("RELION_KEEP_ALL_ITERATIONS");
	unsetenv("RELION_HELICAL_HIERARCHICAL");
	RelionJob job;
	job.clear();
	job.initialise(PROC_HELIX_SUBCLASSIFY);
	job.label = get_proc_label(job.type);
	job.joboptions["fn_img"].setString("Class2D/job001/run_it025_data.star");
	job.joboptions["do_queue"].setString("No");

	std::vector<std::string> commands;
	std::string final_command, error_message;

	// Defaults: hierarchical 2..10, auto CTF premult, auto-mask on @ 15 A, keep_all_iter off, GPU none, output merged_particles.star
	REQUIRE(generateCommands(job, commands, final_command, error_message));
	REQUIRE(commands.size() == 1);
	CHECK(commands[0].find("`which relion_helix_subclassify` --i Class2D/job001/run_it025_data.star --o ") != std::string::npos);
	CHECK(commands[0].find(" --hierarchical --types 2 --types_max 10") != std::string::npos);
	CHECK(commands[0].find(" --auto_premultiply_ctf") != std::string::npos);
	CHECK(commands[0].find(" --auto_mask --auto_mask_start_res 15") != std::string::npos);
	CHECK(commands[0].find(" --dont_keep_all_iterations") != std::string::npos);
	CHECK(commands[0].find(" --pool 30") != std::string::npos);
	CHECK(commands[0].find(" --gpu none") != std::string::npos);
	CHECK(job.outputNodes.size() == 1);
	CHECK(job.outputNodes[0].type == LABEL_CLASS2D_PARTS_HELIX);

	// Toggled options round-trip through job.star and emit matching CLI flags
	job.joboptions["do_retype"].setString("Yes");
	job.joboptions["do_hierarchical"].setString("No");
	job.joboptions["types_min"].setString("1");
	job.joboptions["types_max"].setString("5");
	job.joboptions["extract_size"].setString("512");
	job.joboptions["scale_size"].setString("256");
	job.joboptions["do_premultiply"].setString("No");
	job.joboptions["do_auto_mask"].setString("No");
	job.joboptions["auto_mask_start_res"].setString("12");
	job.joboptions["auto_mask_soft"].setString("6");
	job.joboptions["auto_mask_mass"].setString("300");
	job.joboptions["keep_all_iter"].setString("Yes");
	job.joboptions["use_gpu"].setString("Yes");
	job.joboptions["gpu_ids"].setString("0:1");
	job.joboptions["do_prepare_only"].setString("Yes");

	const std::string rw_star = "tmp_helix_subclassify_job_" + integerToString((int)std::clock()) + ".star";
	job.write(rw_star);
	RelionJob reloaded;
	bool is_cont = false;
	REQUIRE(reloaded.read(rw_star, is_cont, true));
	std::remove(rw_star.c_str());
	CHECK(reloaded.type == PROC_HELIX_SUBCLASSIFY);
	CHECK(reloaded.joboptions["do_retype"].getString() == "Yes");
	CHECK(reloaded.joboptions["do_hierarchical"].getString() == "No");
	CHECK(reloaded.joboptions["do_auto_mask"].getString() == "No");
	CHECK(reloaded.joboptions["extract_size"].getString() == "512");
	CHECK(reloaded.joboptions["scale_size"].getString() == "256");
	CHECK(reloaded.joboptions["do_premultiply"].getString() == "No");
	CHECK(reloaded.joboptions["auto_mask_start_res"].getString() == "12");

	REQUIRE(generateCommands(reloaded, commands, final_command, error_message));
	CHECK(commands[0].find(" --retype") != std::string::npos);
	CHECK(commands[0].find(" --dont_hierarchical --types 1 --types_max 5") != std::string::npos);
	CHECK(commands[0].find(" --dont_premultiply_ctf") != std::string::npos);
	CHECK(commands[0].find(" --dont_auto_mask") != std::string::npos);
	CHECK(commands[0].find(" --keep_all_iterations") != std::string::npos);
	CHECK(commands[0].find(" --gpu \"0:1\"") != std::string::npos);
	CHECK(commands[0].find(" --prepare_only") != std::string::npos);
	CHECK(reloaded.outputNodes.empty());

	// Built-in Slurm script reserves one node with (nr_mpi - 1) tasks, no relion_launch, no outer mpirun
	const char *saved_tmpl = getenv("RELION_QSUB_TEMPLATE");
	const std::string saved_tmpl_val = saved_tmpl ? saved_tmpl : "";
	unsetenv("RELION_QSUB_TEMPLATE");
	RelionJob slurm_job;
	slurm_job.clear();
	slurm_job.initialise(PROC_HELIX_SUBCLASSIFY);
	slurm_job.label = get_proc_label(slurm_job.type);
	slurm_job.joboptions["fn_img"].setString("Class2D/job001/run_it025_data.star");
	slurm_job.joboptions["do_queue"].setString("Yes");
	slurm_job.joboptions["queuename"].setString("");
	slurm_job.joboptions["nr_mpi"].setString("3");
	slurm_job.joboptions["nr_threads"].setString("4");
	slurm_job.joboptions["use_gpu"].setString("Yes");
	slurm_job.joboptions["slurm_gpus"].setString("1");
	slurm_job.joboptions["slurm_mem"].setString("8");

	const std::string slurm_dir = "tmp_helix_subclassify_slurm_" + integerToString((int)std::clock());
	const std::string outputname = slurm_dir + "/";
	REQUIRE(generateCommands(slurm_job, commands, final_command, error_message, true, outputname));
	{
		std::ifstream fs((outputname + "run_submit.script").c_str());
		const std::string script((std::istreambuf_iterator<char>(fs)), std::istreambuf_iterator<char>());
		INFO(script);
		CHECK(script.find("#SBATCH --nodes=1\n") != std::string::npos);
		CHECK(script.find("#SBATCH --ntasks=2\n") != std::string::npos);
		CHECK(script.find("#SBATCH --cpus-per-task=4\n") != std::string::npos);
		CHECK(script.find("#SBATCH --gpus=1\n") != std::string::npos);
		CHECK(script.find("`which relion_helix_subclassify`") != std::string::npos);
		CHECK(script.find("relion_launch") == std::string::npos);
		CHECK(script.find("mpirun") == std::string::npos);
	}
	if (saved_tmpl) setenv("RELION_QSUB_TEMPLATE", saved_tmpl_val.c_str(), 1);
	const std::string cleanup = "rm -rf " + slurm_dir;
	CHECK(system(cleanup.c_str()) == 0);

	// Validation errors
	job.joboptions["do_queue"].setString("No");
	job.joboptions["fn_img"].setString("");
	CHECK_FALSE(generateCommands(job, commands, final_command, error_message));

	job.joboptions["fn_img"].setString("Class2D/job001/run_it025_data.star");
	job.joboptions["extract_size"].setString("127");
	CHECK_FALSE(generateCommands(job, commands, final_command, error_message));

	job.joboptions["extract_size"].setString("512");
	job.joboptions["scale_size"].setString("127");
	CHECK_FALSE(generateCommands(job, commands, final_command, error_message));

	job.joboptions["scale_size"].setString("256");
	job.joboptions["types_min"].setString("4");
	job.joboptions["types_max"].setString("2");
	CHECK_FALSE(generateCommands(job, commands, final_command, error_message));

	job.joboptions["types_max"].setString("6");
	job.joboptions["other_args"].setString("--i bad.star");
	CHECK_FALSE(generateCommands(job, commands, final_command, error_message));
	job.joboptions["other_args"].setString("--o bad_out");
	CHECK_FALSE(generateCommands(job, commands, final_command, error_message));
}

TEST_CASE("Class2D, Consensus, Class3D, and Extract: explicit negative flags, --continue --no_init_blobs, and intact first peak",
          "[pipeline][class2d][class3d][extract]")
{
	SECTION("Class2D emits --center_classes/--dont_center_classes, --bimodal_psi/--dont_bimodal_psi, --dont_helical_context, and omits --no_init_blobs on continue")
	{
		RelionJob job = makeClass2DJob();
		job.joboptions["do_helix"].setString("Yes");
		job.joboptions["nr_classes"].setString("10");
		job.joboptions["do_center"].setString("Yes");
		job.joboptions["do_bimodal_psi"].setString("Yes");
		job.joboptions["filctx_mode"].setString("Off");

		std::vector<std::string> commands;
		std::string final_command, error_message;
		REQUIRE(generateCommands(job, commands, final_command, error_message));
		CHECK(commands[0].find(" --center_classes ") != std::string::npos);
		CHECK(commands[0].find(" --bimodal_psi") != std::string::npos);
		CHECK(commands[0].find(" --no_init_blobs") != std::string::npos);
		CHECK(commands[0].find(" --dont_helical_context") != std::string::npos);

		job.joboptions["do_center"].setString("No");
		job.joboptions["do_bimodal_psi"].setString("No");
		commands.clear();
		REQUIRE(generateCommands(job, commands, final_command, error_message));
		CHECK(commands[0].find(" --dont_center_classes ") != std::string::npos);
		CHECK(commands[0].find(" --dont_bimodal_psi") != std::string::npos);
		CHECK(commands[0].find(" --dont_helical_context") != std::string::npos);

		job.joboptions["filctx_mode"].setString(job_filament_context_options_2d[3]);
		job.joboptions["nr_classes"].setString("1");
		commands.clear();
		REQUIRE(generateCommands(job, commands, final_command, error_message));
		CHECK(commands[0].find(" --dont_helical_context") != std::string::npos);

		job.joboptions["nr_classes"].setString("10");
		job.joboptions["filctx_mode"].setString(job_filament_context_options[1]); // Chain
		commands.clear();
		REQUIRE(generateCommands(job, commands, final_command, error_message));
		CHECK(commands[0].find(" --filament_context chain") != std::string::npos);
		CHECK(commands[0].find(" --dont_helical_context") != std::string::npos);

		job.is_continue = true;
		job.joboptions["fn_cont"].setString("Class2D/job007/run_it010_optimiser.star");
		commands.clear();
		REQUIRE(generateCommands(job, commands, final_command, error_message));
		CHECK(commands[0].find("--no_init_blobs") == std::string::npos);
		CHECK(commands[0].find(" --dont_center_classes ") != std::string::npos);
		CHECK(commands[0].find(" --dont_bimodal_psi") != std::string::npos);
	}

	SECTION("Class2DConsensus emits --dont_center_classes and --dont_bimodal_psi when unchecked")
	{
		const std::string directory = "class2d_consensus_neg_" + integerToString((int)std::clock()) + "/";
		REQUIRE(::mkdir(directory.c_str(), 0700) == 0);
		RelionJob source = makeClass2DJob();
		source.joboptions["nr_parallel_runs"].setString("2");
		source.joboptions["nr_classes"].setString("6");
		source.joboptions["psi_sampling"].setString("5");
		source.joboptions["do_helix"].setString("Yes");
		source.joboptions["do_center"].setString("No");
		source.joboptions["do_bimodal_psi"].setString("No");
		source.write(directory);
		writeConsensusSourceModel(directory, 6);

		RelionJob job;
		job.clear();
		job.initialise(PROC_CLASS2D_CONSENSUS);
		job.joboptions["fn_optimiser"].setString(directory + "run001_it025_optimiser.star");
		job.joboptions["nr_mpi"].setString("1");
		job.joboptions["nr_threads"].setString("1");
		job.joboptions["do_queue"].setString("No");
		job.joboptions["scratch_dir"].setString("");

		std::vector<std::string> commands;
		std::string final_command, error_message;
		REQUIRE(generateCommands(job, commands, final_command, error_message));
		REQUIRE(commands.size() >= 1);
		const std::string &cmd = commands.back();
		CHECK(cmd.find("--dont_center_classes") != std::string::npos);
		CHECK(cmd.find("--dont_bimodal_psi") != std::string::npos);
		CHECK(system(("rm -rf " + directory).c_str()) == 0);
	}

	SECTION("Class3D emits --center_classes or --dont_center_classes explicitly")
	{
		RelionJob job;
		job.clear();
		job.initialise(PROC_3DCLASS);
		job.label = get_proc_label(job.type);
		job.joboptions["fn_img"].setString("particles.star");
		job.joboptions["fn_ref"].setString("ref.mrc");
		job.joboptions["do_em"].setString("Yes");
		job.joboptions["do_grad"].setString("No");
		job.joboptions["nr_mpi"].setString("1");
		job.joboptions["nr_threads"].setString("1");
		job.joboptions["do_queue"].setString("No");
		job.joboptions["scratch_dir"].setString("");

		std::string command;
		job.joboptions["do_center"].setString("Yes");
		REQUIRE(generateCommand(job, command));
		CHECK(command.find(" --center_classes ") != std::string::npos);

		command.clear();
		job.joboptions["do_center"].setString("No");
		REQUIRE(generateCommand(job, command));
		CHECK(command.find(" --dont_center_classes ") != std::string::npos);
	}

	SECTION("Extract emits --ctf_intact_first_peak only when premultiplying and valid")
	{
		RelionJob job;
		job.clear();
		job.initialise(PROC_EXTRACT);
		job.label = get_proc_label(job.type);
		job.joboptions["star_mics"].setString("CtfFind/job003/micrographs_ctf.star");
		job.joboptions["coords_suffix"].setString("AutoPick/job006/autopick.star");
		job.joboptions["nr_mpi"].setString("1");
		job.joboptions["do_queue"].setString("No");
		REQUIRE_FALSE(job.joboptions["ctf_intact_first_peak"].getBoolean());

		std::string command;
		REQUIRE(generateCommand(job, command));
		CHECK(command.find(" --premultiply_ctf --premultiply_extract_size auto ") != std::string::npos);
		CHECK(command.find("--ctf_intact_first_peak") == std::string::npos);

		command.clear();
		job.joboptions["ctf_intact_first_peak"].setString("Yes");
		REQUIRE(generateCommand(job, command));
		CHECK(command.find("--premultiply_ctf") != std::string::npos);
		CHECK(command.find("--ctf_intact_first_peak") != std::string::npos);

		command.clear();
		job.joboptions["do_premultiply"].setString("No");
		REQUIRE(generateCommand(job, command));
		CHECK(command.find("--premultiply_ctf") == std::string::npos);
		CHECK(command.find("--ctf_intact_first_peak") == std::string::npos);

		command.clear();
		job.joboptions["do_premultiply"].setString("Yes");
		job.joboptions["do_rect_box"].setString("Yes");
		job.joboptions["extract_size_x"].setString("256");
		job.joboptions["extract_size_y"].setString("128");
		REQUIRE(generateCommand(job, command));
		CHECK(command.find("--ctf_intact_first_peak") == std::string::npos);

		command.clear();
		job.joboptions["do_rect_box"].setString("No");
		job.joboptions["do_extract_helix"].setString("Yes");
		job.joboptions["do_rotate_horizontal"].setString("Yes");
		REQUIRE(generateCommand(job, command));
		CHECK(command.find("--ctf_intact_first_peak") == std::string::npos);
	}
}

TEST_CASE("Class3D: auto-mask joboptions retain 3D descriptions", "[pipeline][class3d]")
{
	RelionJob job;
	job.clear();
	job.initialise(PROC_3DCLASS);
	REQUIRE(job.joboptions.find("do_auto_mask") != job.joboptions.end());
	REQUIRE(job.joboptions.find("auto_mask_mass") != job.joboptions.end());
	CHECK(job.joboptions["do_auto_mask"].helptext.find("_automask.mrc") != std::string::npos);
	CHECK(job.joboptions["do_auto_mask"].helptext.find("2D contour") == std::string::npos);
	CHECK(job.joboptions["auto_mask_mass"].helptext.find("0.81 Da/A^3") != std::string::npos);
	CHECK(job.joboptions["auto_mask_mass"].helptext.find("recommended in 2D") == std::string::npos);
}
