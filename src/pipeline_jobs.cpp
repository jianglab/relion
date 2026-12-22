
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
#include "src/pipeline_jobs.h"
#include "src/rect_downscale.h"
#include "src/virtual_movie_averages.h"
#include "src/virtual_particles.h"
#include <set>
#include "src/parallel_hint.h"
#include "src/reference_list.h"
#include "src/slurm_script.h"
#include "src/gpu_switch.h"
#include <unistd.h>
#include <cerrno>
#include <algorithm>
#include <climits>
#include <cstdlib>
#include <ctime>


// Default of the "Keep all iterations?" option of refinement jobs: No, unless
// RELION_KEEP_ALL_ITERATIONS is set to a true value (as relion_refine reads it)
static bool envFlagDefault(const char *name)
{
	const char *env = getenv(name);
	std::string v = (env == NULL) ? "" : env;
	for (size_t i = 0; i < v.size(); i++) v[i] = tolower(v[i]);
	return !(v.empty() || v == "0" || v == "no" || v == "off" || v == "false");
}
static bool envFlagDefaultOn(const char *name)
{
	const char *env = getenv(name);
	std::string v = (env == NULL) ? "" : env;
	for (size_t i = 0; i < v.size(); i++) v[i] = tolower(v[i]);
	return !(v == "0" || v == "no" || v == "off" || v == "false");
}
static bool keepAllIterationsDefault()
{
	return envFlagDefault("RELION_KEEP_ALL_ITERATIONS");
}
static std::string appendPathComponent(std::string path, const std::string &component)
{
	if (path == "" || component == "")
		return path + component;

	if (path[path.length() - 1] != '/' && path[path.length() - 1] != '\\')
		path += "/";

	if (component[0] == '/' || component[0] == '\\')
		return path + component.substr(1);
	else
		return path + component;
}

static bool parseStrictInteger(const std::string &text, long long &value)
{
	if (text.empty())
		return false;
	char *end = NULL;
	errno = 0;
	value = std::strtoll(text.c_str(), &end, 10);
	if (errno == ERANGE || end == text.c_str())
		return false;
	while (*end == ' ' || *end == '\t' || *end == '\r' || *end == '\n')
		end++;
	return *end == '\0';
}

static std::vector<std::string> splitPreservingEmpty(const std::string &text, char separator)
{
	std::vector<std::string> result;
	std::string::size_type start = 0;
	while (true)
	{
		std::string::size_type pos = text.find(separator, start);
		result.push_back(text.substr(start, pos == std::string::npos ? pos : pos - start));
		if (pos == std::string::npos)
			break;
		start = pos + 1;
	}
	return result;
}

static bool containsCommandLineOption(const std::string &arguments, const std::string &option)
{
	std::string::size_type position = 0;
	while ((position = arguments.find(option, position)) != std::string::npos)
	{
		const bool valid_before = position == 0 || arguments[position - 1] == ' ' || arguments[position - 1] == '\t';
		const std::string::size_type after = position + option.size();
		const bool valid_after = after == arguments.size() || arguments[after] == ' ' || arguments[after] == '\t' || arguments[after] == '=';
		if (valid_before && valid_after) return true;
		position = after;
	}
	return false;
}

// Filament context fields shared by Class2D and Class3D; 'what' completes the sentence "... they share the polymorph, and <what>."
static void addFilamentContextOptions(std::map<std::string, JobOption> &joboptions_, const char *what, bool class2d = false)
{
	joboptions_["filctx_mode"] = JobOption("Filament context:", class2d ? job_filament_context_options_2d : job_filament_context_options, class2d ? 0 : 2, "The segments of one filament are not independent: they share the polymorph, and " + std::string(what) + ". \
If set to anything but Off, each segment gets a prior over the classes from the other segments of its filament, computed from their class likelihoods of the previous iteration (the segment's own data is never counted in its prior). \
'Markov chain' (along the filament) learns, from the data, how likely the class of the next segment is given the class of this one (use it when the classes follow each other along the filament). \
'Per filament' (one class distribution per filament) lets all segments of a filament share one class distribution (use it when every filament is of one kind). \
Needs several classes and particles with rlnHelicalTubeID and rlnMicrographName (and rlnHelicalTrackLengthAngst, unless the likelihood power is given below), as written by helical extraction. " +
	std::string(class2d ? "'Helical types' (needs the EM algorithm on the Optimisation tab) groups the classes into helical types (the views of one kind of filament) and uses the types of the other segments of the filament as the prior; it chooses the number of types (2 to 10 by default, configurable below) as the most that are found again from separate thirds of the filaments, and writes the type of each segment (rlnHelicalType) and one particle and class file per type (run_itNNN_typeK_*). It needs rlnHelicalTrackLengthAngst. Setting 'Classify 2D helical segments?' to Yes picks it, together with the EM algorithm." : "Setting 'Do helical reconstruction?' to Yes picks 'Per filament'.") +
	" The RELION_FILAMENT_CONTEXT environment variable does not apply to jobs started from this window.");
	joboptions_["filctx_temper"] = JobOption("Likelihood power:", std::string("-1"), "Overlapping segments share pixels, so their likelihoods repeat the same noise. Each likelihood is raised to this power before it is used for the prior of its neighbours, so that every pixel of the filament counts about once. \
A negative value (the default) uses the distance between consecutive segments divided by the box length, which needs rlnHelicalTrackLengthAngst in the particle STAR file.");
	joboptions_["filctx_gap"] = JobOption("Gap (segments):", 1, 1, 20, 1, "Segments closer than this many steps along the filament are left out of a segment's prior. 1 leaves out only the segment itself. Larger values make the prior less dependent on the immediate neighbours, which share most of their pixels with the segment.");
	joboptions_["filctx_floor"] = JobOption("Class floor:", 0.02, 0., 1., 0.01, "This fraction of the overall class distribution is mixed into every prior, so that no class can be ruled out completely by the other segments of the filament.");
	joboptions_["filctx_alpha"] = JobOption("Global class weight:", 1., 0., 100., 1., "Only for 'Per filament': how strongly the overall class distribution counts against the evidence from the other segments of the filament. Larger values make filaments with few segments follow the overall distribution more.");
	joboptions_["helctx_track_smooth"] = JobOption("Smooth filament tracks?", envFlagDefaultOn("RELION_HELICAL_TRACK_SMOOTH"), "If set to Yes, smooth picked filament centerlines and psi tangents along each filament and apply a transverse offset prior (--helical_track_smooth / --dont_helical_track_smooth). Default Yes unless RELION_HELICAL_TRACK_SMOOTH=0.");
	joboptions_["helctx_polarity"] = JobOption("Propagate filament polarity?", envFlagDefaultOn("RELION_HELICAL_POLARITY"), "If set to Yes (with bimodal angular searches), enforce coherent filament polarity along each filament's picking order (--helical_polarity / --dont_helical_polarity). Default Yes unless RELION_HELICAL_POLARITY=0.");
	if (class2d)
	{
		joboptions_["helctx_types_min"] = JobOption("Min helical types:", std::string("2"), "Minimum number of helical types for 'Helical types' (--helical_context_types). Set equal to the maximum to fix an exact number of types; when max > min, a single homogeneous type (1) is also checked automatically.");
		joboptions_["helctx_types_max"] = JobOption("Max helical types:", std::string("10"), "Maximum number of helical types searched by 3-fold filament mixture cross-validation (--helical_context_types_max), capped at the number of classes K.");
		joboptions_["helctx_start"] = JobOption("Start iteration:", std::string("4"), "First EM iteration that applies the helical-context prior (--helical_context_start), allowing unbiased 2D view classes to form first before progressive annealing.");
		joboptions_["helctx_agree"] = JobOption("Min fold agreement:", std::string("0.75"), "Minimum 3-fold filament agreement (adjusted Rand index, 0 to 1) required when choosing the number of helical types (--helical_context_types_agree). Set to 0 to select purely by held-out log-likelihood.");
		joboptions_["helctx_temper"] = JobOption("Context power:", std::string("-1"), "Factor on class log-likelihoods in the filament Markov chain (--helical_context_temper). -1 (the default) sets this automatically from segment step / box size with progressive annealing.");
		joboptions_["helctx_exclude"] = JobOption("Exclude radius (A):", std::string("-1"), "Only segments at least this far away along the filament track (in Angstroms) contribute to a segment's context prior (--helical_context_exclude). -1 (the default) uses exact leave-one-out.");
		joboptions_["helctx_hierarchical"] = JobOption("Hierarchical typing?", envFlagDefaultOn("RELION_HELICAL_HIERARCHICAL"), "Refine helical types on the final iteration using recursive hierarchical tree splitting + twist-rate refinement (--helical_context_hierarchical, default Yes; RELION_HELICAL_HIERARCHICAL=0 or --dont_helical_context_hierarchical uses flat selection only).");
	}
}

// Down-weighting of helical segments at the ends of their filaments, shared by Class2D, Class3D and Refine3D
static void addHelicalEndWeightOption(std::map<std::string, JobOption> &joboptions_, const char *reconstruction)
{
	joboptions_["helical_end_weight"] = JobOption("Weight of filament-end segments:", 1., 0., 1., 0.1, "A segment near the start or end of its filament has a box that reaches beyond the end: part of the box is empty, which blurs the ends of the " + std::string(reconstruction) + ". Such segments still take part in the alignment and classification as usual, but their contribution to the " + std::string(reconstruction) + " is multiplied by this weight. 1 switches the down-weighting off; 0 leaves these segments out of the " + std::string(reconstruction) + ". A segment counts as an end segment when its position along the filament (rlnHelicalTrackLengthAngst) is less than half the box size from 0 or from the filament length (rlnHelicalFilamentLengthAngst), which helical extraction writes. Can be changed when continuing a run.");
}

static bool addHelicalEndWeightCommand(std::map<std::string, JobOption> &joboptions_, std::string &command, std::string &error_message)
{
	RFLOAT end_weight = joboptions_["helical_end_weight"].getNumber(error_message);
	if (error_message != "") return false;
	if (end_weight < 0. || end_weight > 1.)
	{
		error_message = "ERROR: the weight of filament-end segments should be between 0 and 1.";
		return false;
	}
	if (end_weight < 1.)
		command += " --helical_end_weight " + joboptions_["helical_end_weight"].getString();
	return true;
}

// One of --filament_context off / chain / filament is always emitted, so that an environment variable cannot decide behind the window's back
static bool addFilamentContextCommand(std::map<std::string, JobOption> &joboptions_, std::string &command, std::string &error_message, bool is_2d = false)
{
	const std::string choice = joboptions_["filctx_mode"].getString();
	if (choice == job_filament_context_options_2d[3])
	{
		if (!joboptions_["do_em"].getBoolean())
		{
			error_message = "ERROR: Filament context 'Helical types' needs the EM algorithm (Optimisation tab); with VDAM the types come out wrong.";
			return false;
		}
		long long tmin_ll = 0, tmax_ll = 0, start_ll = 0;
		if (!parseStrictInteger(joboptions_["helctx_types_min"].getString(), tmin_ll) || tmin_ll < 1 || tmin_ll > INT_MAX)
		{
			error_message = "ERROR: minimum helical types must be an integer at least 1.";
			return false;
		}
		if (!parseStrictInteger(joboptions_["helctx_types_max"].getString(), tmax_ll) || tmax_ll < tmin_ll || tmax_ll > INT_MAX)
		{
			error_message = "ERROR: maximum helical types must be an integer at least the minimum.";
			return false;
		}
		if (!parseStrictInteger(joboptions_["helctx_start"].getString(), start_ll) || start_ll < 1 || start_ll > INT_MAX)
		{
			error_message = "ERROR: helical context start iteration must be an integer at least 1.";
			return false;
		}
		RFLOAT agree = joboptions_["helctx_agree"].getNumber(error_message);
		if (error_message != "") return false;
		if (agree < 0. || agree > 1.)
		{
			error_message = "ERROR: helical context fold agreement must be between 0 and 1.";
			return false;
		}
		RFLOAT htemper = joboptions_["helctx_temper"].getNumber(error_message);
		if (error_message != "") return false;
		RFLOAT hexcl = joboptions_["helctx_exclude"].getNumber(error_message);
		if (error_message != "") return false;
		// more types than classes cannot be told apart
		const int K = (int)joboptions_["nr_classes"].getNumber(error_message);
		if (error_message != "") return false;
		command += " --filament_context off";
		if (K >= 2)
		{
			const int eff_min = std::min((int)tmin_ll, K);
			const int eff_max = std::min((int)tmax_ll, K);
			command += " --helical_context --helical_context_types " + integerToString(eff_min)
			         + " --helical_context_types_max " + integerToString(eff_max)
			         + " --helical_context_start " + integerToString((int)start_ll)
			         + " --helical_context_types_agree " + floatToString(agree)
			         + " --helical_context_temper " + floatToString(htemper)
			         + " --helical_context_exclude " + floatToString(hexcl);
			command += joboptions_["helctx_hierarchical"].getBoolean() ? " --helical_context_hierarchical" : " --dont_helical_context_hierarchical";
			command += joboptions_["helctx_track_smooth"].getBoolean() ? " --helical_track_smooth" : " --dont_helical_track_smooth";
			RFLOAT range_psi = joboptions_["range_psi"].getNumber(error_message);
			if (error_message != "") return false;
			const bool can_pol = joboptions_["dont_skip_align"].getBoolean()
			                  && joboptions_["do_bimodal_psi"].getBoolean()
			                  && range_psi > 0.;
			command += (can_pol && joboptions_["helctx_polarity"].getBoolean())
			         ? " --helical_polarity" : " --dont_helical_polarity";
		}
		else if (is_2d)
		{
			command += " --dont_helical_context";
		}
		return true;
	}
	if (choice != job_filament_context_options[1] && choice != job_filament_context_options[2])
	{
		command += " --filament_context off";
		if (is_2d) command += " --dont_helical_context";
		return true;
	}

	command += (choice == job_filament_context_options[1]) ? " --filament_context chain" : " --filament_context filament";
	if (is_2d) command += " --dont_helical_context";

	RFLOAT temper = joboptions_["filctx_temper"].getNumber(error_message);
	if (error_message != "") return false;
	command += " --filament_temper " + floatToString(temper);

	RFLOAT gap = joboptions_["filctx_gap"].getNumber(error_message);
	if (error_message != "") return false;
	if (gap < 1.)
	{
		error_message = "ERROR: the filament context gap should be at least 1.";
		return false;
	}
	command += " --filament_gap " + integerToString((int)gap);

	RFLOAT flr = joboptions_["filctx_floor"].getNumber(error_message);
	if (error_message != "") return false;
	if (flr < 0. || flr > 1.)
	{
		error_message = "ERROR: the filament context floor should be between 0 and 1.";
		return false;
	}
	command += " --filament_floor " + floatToString(flr);

	if (choice == job_filament_context_options[2])
	{
		RFLOAT alpha = joboptions_["filctx_alpha"].getNumber(error_message);
		if (error_message != "") return false;
		command += " --filament_alpha " + floatToString(alpha);
	}
	return true;
}

static std::string getCurrentProjectDirectoryName()
{
	char cwd[4096];
	if (::getcwd(cwd, sizeof(cwd)) == NULL)
		return "relion_project";

	std::string project_dir = cwd;
	while (project_dir.length() > 1 &&
	       (project_dir[project_dir.length() - 1] == '/' || project_dir[project_dir.length() - 1] == '\\'))
	{
		project_dir.erase(project_dir.length() - 1);
	}

	size_t last_slash = project_dir.find_last_of("/\\");
	if (last_slash == std::string::npos)
		return project_dir;

	std::string project_name = project_dir.substr(last_slash + 1);
	if (project_name == "")
		return "relion_project";
	else
		return project_name;
}

static std::string normaliseScratchPath(std::string path)
{
	for (size_t i = 0; i < path.length(); i++)
	{
		if (path[i] == '\\')
			path[i] = '/';
	}

	while (path.length() > 1 && path[path.length() - 1] == '/')
	{
		path.erase(path.length() - 1);
	}

	return path;
}

static bool scratchPathStartsWith(const std::string &path, const std::string &prefix)
{
	std::string norm_path = normaliseScratchPath(path);
	std::string norm_prefix = normaliseScratchPath(prefix);

	if (norm_path == norm_prefix)
		return true;

	if (norm_path.length() <= norm_prefix.length())
		return false;

	return norm_path.compare(0, norm_prefix.length(), norm_prefix) == 0
			&& norm_path[norm_prefix.length()] == '/';
}

std::string getDefaultJobOutputName(int type, int job_counter)
{
	FileName dirname = proc_type2dirname.at(type);
	if (job_counter < 1000)
		return dirname + "/job" + integerToString(job_counter, 3) + "/";
	else
		return dirname + "/job" + integerToString(job_counter) + "/";
}

std::string getDefaultJobScratchDirectory(const std::string &scratch_root, const std::string &outputname)
{
	if (scratch_root == "")
		return "";

	return appendPathComponent(
			appendPathComponent(scratch_root, getCurrentProjectDirectoryName()),
			outputname);
}

bool isScratchDirectoryDefaultOrExpandedDefault(const std::string &scratch_dir, const std::string &scratch_root, int type)
{
	if (scratch_root == "")
		return false;

	std::string norm_scratch_dir = normaliseScratchPath(scratch_dir);
	std::string norm_scratch_root = normaliseScratchPath(scratch_root);
	if (norm_scratch_dir == norm_scratch_root)
		return true;

	std::string proc_root = appendPathComponent(
			appendPathComponent(scratch_root, getCurrentProjectDirectoryName()),
			proc_type2dirname.at(type));
	std::string norm_proc_root = normaliseScratchPath(proc_root);
	if (!scratchPathStartsWith(scratch_dir, norm_proc_root))
		return false;
	if (norm_scratch_dir.length() <= norm_proc_root.length())
		return false;

	std::string job_name = norm_scratch_dir.substr(norm_proc_root.length() + 1);
	if (job_name.length() < 4 || job_name.substr(0, 3) != "job")
		return false;

	for (size_t i = 3; i < job_name.length(); i++)
	{
		if (job_name[i] < '0' || job_name[i] > '9')
			return false;
	}

	return true;
}

std::vector<Node> getOutputNodesRefine(std::string outputname, std::string jobtype, int iter, int K, int dim, int nr_bodies, bool _is_tomo)
{
	std::vector<Node> result;

	if (dim < 2 || dim > 3)
		REPORT_ERROR("getOutputNodesRefine ERROR: invalid dim value");

	FileName fn_out;
	if (iter < 0)
	{
		// 3D auto-refine
		fn_out = outputname;
	}
	else
	{
		// 2D or 3D classification
		fn_out.compose(outputname+"_it", iter, "", 3);
	}

	// Data and model.star files
	if (nr_bodies > 1)
	{
		FileName fn_tmp;
		for (int ibody = 0; ibody < nr_bodies; ibody++)
		{
			fn_tmp.compose(fn_out+"_half1_body", ibody+1, "", 3);
			fn_tmp += "_unfil.mrc";
			Node node4(fn_tmp, LABEL_MULTIBODY_HALFMAP);
			result.push_back(node4);
		}
	}
	else // normal refinements/classifications
	{
		if (jobtype == "Refine3D")
		{
			Node node1(fn_out + "_data.star", LABEL_REFINE3D_PARTS);
			Node node2(fn_out + "_optimiser.star", LABEL_REFINE3D_OPT);
			result.push_back(node1);
			result.push_back(node2);
		}
		if (jobtype == "Class3D")
		{
			Node node1(fn_out + "_data.star", LABEL_REFINE3D_PARTS);
			Node node2(fn_out + "_optimiser.star", LABEL_CLASS3D_OPT);
			result.push_back(node1);
			result.push_back(node2);
		}
		if (jobtype == "Class2D")
		{
			Node node1(fn_out + "_data.star", LABEL_CLASS2D_PARTS);
			Node node2(fn_out + "_optimiser.star", LABEL_CLASS2D_OPT);
			result.push_back(node1);
			result.push_back(node2);
		}

		// For auto-refine: also output the run_half1_class001_unfil.mrc map
		if (iter < 0)
		{
			if (jobtype == "Refine3D")
			{
				Node node4(fn_out+"_half1_class001_unfil.mrc", LABEL_REFINE3D_HALFMAP);
				result.push_back(node4);
			}
			if (jobtype == "MultiBody")
			{
				Node node4(fn_out+"_half1_class001_unfil.mrc", LABEL_MULTIBODY_HALFMAP);
				result.push_back(node4);
			}
		}

		// For 3D classification or 3D auto-refine, also use individual 3D maps as outputNodes
		if (dim == 3)
		{
			FileName fn_tmp;
			for (int iclass = 0; iclass < K; iclass++)
			{
				fn_tmp.compose(fn_out+"_class", iclass+1, "mrc", 3);
				if (jobtype == "Refine3D")
				{
					Node node3(fn_tmp, LABEL_REFINE3D_MAP);
					result.push_back(node3);
				}
				if (jobtype == "Class3D")
				{
					Node node3(fn_tmp, LABEL_CLASS3D_MAP);
					result.push_back(node3);
				}
			}
		}

        if (_is_tomo)
        {
            std::string mylabel = LABEL_CLASS3D_OPTSET;
            if (jobtype == "Refine3D") mylabel = LABEL_REFINE3D_OPTSET;
            else if (jobtype == "MultiBody") mylabel = LABEL_MULTIBODY_OPTSET;
            Node node(fn_out + "_optimisation_set.star", mylabel);
			result.push_back(node);
        }
	}

	return result;
}

// Any constructor
JobOption::JobOption(std::string _label, std::string _default_value, std::string _helptext)
{
	clear();
	initialise(_label, _default_value, _helptext);
	joboption_type = JOBOPTION_ANY;
}

// FileName constructor
JobOption::JobOption(std::string _label, std::string  _default_value, std::string _pattern, std::string _directory, std::string _helptext)
{
	clear();
	initialise(_label, _default_value, _helptext);
	joboption_type = JOBOPTION_FILENAME;
	pattern = _pattern;
	directory = _directory;
}

// InputNode constructor
JobOption::JobOption(std::string _label, std::string _nodetype, int _node_type_depth, std::string _default_value, std::string _pattern, std::string _helptext)
{
	clear();
	initialise(_label, _default_value, _helptext);
	joboption_type = JOBOPTION_INPUTNODE;
	pattern = _pattern;
    node_type_depth = _node_type_depth;
	node_type = _nodetype;
}

// Radio constructor
JobOption::JobOption(std::string _label, std::vector<std::string> _radio_options, int ioption,  std::string _helptext)
{
	clear();
	std::string defaultval;
	radio_options = _radio_options;

	defaultval = radio_options[ioption];

	initialise(_label, defaultval, _helptext);
	joboption_type = JOBOPTION_RADIO;
}

// Boolean constructor
JobOption::JobOption(std::string _label, bool _boolvalue, std::string _helptext)
{
	clear();
	std::string _default_value = (_boolvalue) ? "Yes" : "No";
	initialise(_label, _default_value, _helptext);
	joboption_type = JOBOPTION_BOOLEAN;
}

// Slider constructor
JobOption::JobOption(std::string _label, float _default_value, float _min_value, float _max_value, float _step_value, std::string _helptext)
{
	clear();
	initialise(_label, floatToString(_default_value), _helptext);
	joboption_type = JOBOPTION_SLIDER;
	min_value = _min_value;
	max_value = _max_value;
	step_value = _step_value;
}

void JobOption::writeToMetaDataTable(MetaDataTable& MD) const
{

	MD.addObject();
	MD.setValue(EMDL_JOBOPTION_VARIABLE, variable);
	MD.setValue(EMDL_JOBOPTION_VALUE, value);

	return;
}


void JobOption::clear()
{
	label = value = default_value = helptext = label_gui = pattern = directory = "undefined";
	joboption_type = JOBOPTION_UNDEFINED;
	radio_options = job_undefined_options;
	node_type = "";
    min_value = max_value = step_value = 0.;
	multiple_files = false;
}

void JobOption::initialise(std::string _label, std::string _default_value, std::string _helptext)
{
	label = label_gui = _label;
	value = default_value = _default_value;
	helptext = _helptext;
}

bool JobOption::isSchedulerVariable()
{
	std::string pat="$$";
	return (value.find(pat) != std::string::npos);
}

// Get a string value
std::string JobOption::getString()
{
	return value;
}

// Set a string value
void JobOption::setString(std::string set_to)
{
	value = set_to;
}

int JobOption::getHealPixOrder(std::string s)
{
	for (int i = 0; i < 9; i++)
	{
		if (s == job_sampling_options[i])
			return i + 1;
	}

	return -1;
}

std::string JobOption::getCtfFitString(std::string s)
{
	if (s == job_ctffit_options[0]) return "f";
	else if (s == job_ctffit_options[1]) return "m";
	else if (s == job_ctffit_options[2]) return "p";
	else return "";
}

// Get a numbered value
float JobOption::getNumber(std::string &errmsg)
{
	errmsg = "";
	if (value.substr(0, 2) == "$$")
	{
		return 0;
	}
	else
	{
		float retval;
		int ok = sscanf(value.c_str(), "%f", &retval);

		if (ok)
		{
			return retval;
		}
		else
		{
			errmsg = "Error in textToFloat of " + value;
			return 0.;
		}
	}
}

// Get a boolean value
bool JobOption::getBoolean()
{
	if (joboption_type != JOBOPTION_BOOLEAN)
	{
		std::cerr << " joboption_type= " << joboption_type << " label= " << label << " value= " << value << std::endl;
		REPORT_ERROR("ERROR: this jobOption does not return a boolean: " + label);
	}
	else
		return (value == "Yes");
}

bool JobOption::readValue(std::ifstream& in)
{
	if (label != "")
	{
		std::string search_for = label;
		if (label == "Estimate beamtilt?") // 3.0 compatibility
			search_for = "Perform beamtilt estimation?";
		else if (label == "Perform MTF correction?")
		{
			std::cerr << "A legacy job option \"Perform MTF correction?\" is ignored. If an MTF file name is supplied, MTF correction will be applied." << std::endl;
			return false;
		}

		// Start reading the ifstream at the top
		in.clear(); // reset eof if happened...
		in.seekg(0, std::ios::beg);
		std::string line;
		while (getline(in, line, '\n'))
		{
			if (line.rfind(search_for) == 0)
			{
				// found my label
				int equalsigns = line.rfind("==");
				value = line.substr(equalsigns + 3, line.length() - equalsigns - 3);
				return true;
			}
		}
	}
	return false;
}

void JobOption::writeValue(std::ostream& out)
{
	out << label << " == " << value << std::endl;
}

bool RelionJob::containsLabel(std::string _label, std::string &option)
{
	for (std::map<std::string,JobOption>::iterator it=joboptions.begin(); it!=joboptions.end(); ++it)
	{
		if ((it->second).label == _label)
		{
			option = it->first;
			return true;
		}
	}
	return false;
}

void RelionJob::setOption(std::string setOptionLine)
{
	std::size_t equalsigns = setOptionLine.find("==");
	if (equalsigns == std::string::npos)
		REPORT_ERROR(" ERROR: no '==' entry on JobOptionLine: " + setOptionLine);

	std::string label, value, option;
	label = setOptionLine.substr(0, equalsigns - 1);
	value = setOptionLine.substr(equalsigns + 3, setOptionLine.length() - equalsigns - 3);

	if (joboptions.find(label) != joboptions.end())
	{
		joboptions[label].setString(value);
	}
	else if (containsLabel(label, option))
	{
		joboptions[option].setString(value);
	}
	else
	{
		REPORT_ERROR(" ERROR: Job does not contain label: " + label);
	}
}

bool RelionJob::read(std::string fn, bool &_is_continue, bool do_initialise)
{
	// If fn is empty, use the hidden name
	FileName myfilename = (fn=="") ? hidden_name : fn;
	bool have_read = false;

	// For backwards compatibility
	if (!exists(myfilename + "job.star") && exists(myfilename + "run.job"))
	{
		std::ifstream fh;
		fh.open((myfilename+"run.job").c_str(), std::ios_base::in);
		if (fh.fail())
		{
			REPORT_ERROR("ERROR reading file: " + myfilename + "run.job");
		}
		else
		{
			std::string line;

			// Get job type from first line
			getline(fh, line, '\n');
			size_t idx = line.find("==");
			idx++;

			type = (int)textToFloat((line.substr(idx+1,line.length()-idx)).c_str());

			// Get is_continue from second line
			getline(fh, line, '\n');
			if (line.rfind("is_continue == true") == 0)
				is_continue = true;
			else
				is_continue = false;
			_is_continue = is_continue;

			if (do_initialise)
				initialise(type);

			// Read in all the stored options
			bool read_all = true;
			std::set<std::string> missing_keys;
			for (std::map<std::string,JobOption>::iterator it=joboptions.begin(); it!=joboptions.end(); ++it)
			{
				if (!(it->second).readValue(fh))
				{
					read_all = false;
					missing_keys.insert(it->first);
				}
			}
			if (joboptions.find("auto_parallel") != joboptions.end())
				joboptions["auto_parallel"].value = "No"; // run.job files predate it
			for (const char* k : {"do_virtual", "do_premultiply", "do_ctf_multiply", "helical_auto_diameter", "do_helical_types", "helctx_track_smooth", "helctx_polarity"})   // and these
				if (joboptions.find(k) != joboptions.end()) joboptions[k].value = "No";
			for (const char* k : {"helctx_hierarchical", "do_hierarchical"})
				if (missing_keys.count(k) && joboptions.find(k) != joboptions.end()) joboptions[k].value = "No";
			if (missing_keys.count("filctx_mode") && joboptions.find("filctx_mode") != joboptions.end() && type == PROC_3DCLASS)
				joboptions["filctx_mode"].value = job_filament_context_options[0];
			if (missing_keys.count("do_auto_mask") && joboptions.find("do_auto_mask") != joboptions.end() && type == PROC_HELIX_SUBCLASSIFY)
				joboptions["do_auto_mask"].value = "No";
			have_read = true;
		}

		fh.close();
	}

	if (!have_read)
	{
		// Read from STAR
		MetaDataTable MDhead;
		MetaDataTable MDvals;

		FileName fn_star = myfilename;
		if (fn_star.getExtension() != "star" || !exists(fn_star)) // full name was given
		{
			fn_star += "job.star"; // "Refine3D/job123" OR ".gui_auto3d"
			if (!exists(fn_star))
				return false;
		}

		MDhead.read(fn_star, "job");
		if (MDhead.containsLabel(EMDL_JOB_TYPE_LABEL))
		{
			MDhead.getValue(EMDL_JOB_TYPE_LABEL, label);
			type = get_proc_type(label);
		}
		else
		{
			// backwards compatibility with 3.0
			MDhead.getValue(EMDL_JOB_TYPE, type);
		}

		MDhead.getValue(EMDL_JOB_IS_CONTINUE, is_continue);
		_is_continue = is_continue;
		MDhead.getValue(EMDL_JOB_IS_TOMO, is_tomo);
		if (do_initialise)
			initialise(type);

		MDvals.read(fn_star, "joboptions_values");
		std::string label, value;
		bool read_auto_parallel = false;
		bool read_cylindrical_mask = false;
		// Saved before these options existed or became Yes by default: the job keeps what it did then
		std::set<std::string> read_new_yes;
		const char* new_yes[] = {"do_virtual", "do_premultiply", "do_ctf_multiply", "helical_auto_diameter", "do_helical_types", "helctx_track_smooth", "helctx_polarity", "helctx_hierarchical", "do_hierarchical"};
		FOR_ALL_OBJECTS_IN_METADATA_TABLE(MDvals)
		{
			MDvals.getValue(EMDL_JOBOPTION_VARIABLE, label);
			MDvals.getValue(EMDL_JOBOPTION_VALUE, value);
			if (label == "auto_parallel") read_auto_parallel = true;
			if (label == "helical_cylindrical_mask") read_cylindrical_mask = true;
			read_new_yes.insert(label);
			if (joboptions.find(label) == joboptions.end())
			{
				std::cerr << "WARNING: cannot find " << label << " in the defined joboptions. Ignoring it ..." <<std::endl;
			}
			else
			{
				joboptions[label].value = value;
			}
		}
		// Jobs saved before RELION could choose MPI processes and threads keep their numbers
		if (!read_auto_parallel && joboptions.find("auto_parallel") != joboptions.end())
			joboptions["auto_parallel"].value = "No";
		// Jobs saved before the cylindrical mask existed keep the mask they had
		if (!read_cylindrical_mask && joboptions.find("helical_cylindrical_mask") != joboptions.end())
			joboptions["helical_cylindrical_mask"].value = "No";
		for (const char* k : new_yes)
			if (!read_new_yes.count(k) && joboptions.find(k) != joboptions.end())
				joboptions[k].value = "No";
		if (!read_new_yes.count("filctx_mode") && joboptions.find("filctx_mode") != joboptions.end() && type == PROC_3DCLASS)
			joboptions["filctx_mode"].value = job_filament_context_options[0];
		if (!read_new_yes.count("do_auto_mask") && joboptions.find("do_auto_mask") != joboptions.end() && type == PROC_HELIX_SUBCLASSIFY)
			joboptions["do_auto_mask"].value = "No";
		have_read = true;
	}

	if (have_read)
	{
		// Just check that went OK
		if (type != PROC_IMPORT &&
		    type != PROC_MOTIONCORR &&
		    type != PROC_CTFFIND &&
		    type != PROC_MANUALPICK &&
		    type != PROC_AUTOPICK &&
		    type != PROC_EXTRACT &&
		    type != PROC_CLASSSELECT &&
		    type != PROC_SELECT2D &&
		    type != PROC_CLASS2D_CONSENSUS &&
		    type != PROC_HELIX_SUBCLASSIFY &&
		    type != PROC_2DCLASS &&
		    type != PROC_3DCLASS &&
		    type != PROC_3DAUTO &&
		    type != PROC_MULTIBODY &&
		    type != PROC_MASKCREATE &&
		    type != PROC_JOINSTAR &&
		    type != PROC_SUBTRACT &&
		    type != PROC_POST &&
		    type != PROC_RESMAP &&
		    type != PROC_INIMODEL &&
		    type != PROC_MOTIONREFINE &&
		    type != PROC_CTFREFINE &&
		    type != PROC_MODELANGELO &&
		    type != PROC_DYNAMIGHT &&
		    type != PROC_TOMO_IMPORT &&
		    type != PROC_TOMO_SUBTOMO &&
		    type != PROC_TOMO_CTFREFINE &&
		    type != PROC_TOMO_ALIGN &&
		    type != PROC_TOMO_ALIGN_TILTSERIES &&
		    type != PROC_TOMO_RECONSTRUCT_TOMOGRAM &&
		    type != PROC_TOMO_DENOISE_TOMOGRAM &&
		    type != PROC_TOMO_PICK_TOMOGRAM &&
		    type != PROC_TOMO_RECONSTRUCT &&
		    type != PROC_TOMO_EXCLUDE_TILT_IMAGES &&
		    type != PROC_RECONSTRUCT3D &&
		    type != PROC_COOCCURRENCE &&
		    type != PROC_EXTERNAL)
			return false;

		return true;
	}
	else
	{
		return false;
	}
}

void RelionJob::write(std::string fn)
{
	// If fn is empty, use the hidden name
	FileName myfilename = (fn=="") ? hidden_name : fn;

	FileName fn_star = myfilename;
	if (fn_star.getExtension() != "star") // full name was given
	{
		fn_star += "job.star"; // "Refine3D/job123" OR ".gui_auto3d"
	}

	std::ofstream fh;
	fh.open((fn_star).c_str(), std::ios::out);
	if (!fh)
		REPORT_ERROR("ERROR: Cannot write to file: " + fn_star);

	MetaDataTable MDhead;
	MetaDataTable MDvals, MDopts;

	MDhead.setIsList(true);
	MDhead.addObject();
	// as of 3.1-beta do not write integer into the STAR files anymore....
	// MDhead.setValue(EMDL_JOB_TYPE, type);
	MDhead.setValue(EMDL_JOB_TYPE_LABEL, label);
	MDhead.setValue(EMDL_JOB_IS_CONTINUE, is_continue);
	MDhead.setValue(EMDL_JOB_IS_TOMO, is_tomo);
	// TODO: add name for output directories!!! make a std:;map between type and name for all options!
	//MDhead.setValue(EMDL_JOB_TYPE_NAME, type);
	MDhead.setName("job");
	MDhead.write(fh);

	// Now make a table with all the values
	for (std::map<std::string,JobOption>::iterator it=joboptions.begin(); it!=joboptions.end(); ++it)
	{
		(it->second).writeToMetaDataTable(MDvals);
	}
	MDvals.setName("joboptions_values");
	MDvals.write(fh);

	fh.close();
}

bool RelionJob::saveJobSubmissionScript(std::string newfilename, std::string outputname, std::vector<std::string> commands, std::string &error_message,
                                        int nr_parallel_runs, bool stop_on_failure)
{
	if (stop_on_failure)
		for (size_t command = 0; command + 1 < commands.size(); ++command)
			commands[command] += " || exit $?";

	// Open the standard job submission file; empty: RELION's own Slurm script (slurm_script.h)
	FileName fn_qsub = joboptions["qsubscript"].getString();
	std::ifstream ftemplate;
	std::istringstream fbuiltin;
	std::istream *template_in = &ftemplate;
	bool template_ok = true;
	if (fn_qsub == "")
	{
		std::string text;
		if (!slurmscript::build(slurmRequest(), text, error_message))
			return false;
		fbuiltin.str(text);
		template_in = &fbuiltin;
	}
	else
	{
		ftemplate.open(fn_qsub.c_str(), std::ios_base::in);
		template_ok = !ftemplate.fail();
	}
	std::istream &fh = *template_in;

	std::ofstream ffile;
	std::ostringstream ftext;
	if (!preview_script)
		ffile.open(newfilename.c_str(), std::ios::out);
	std::ostream &fo = preview_script ? static_cast<std::ostream &>(ftext) : ffile;
	if (!template_ok)
	{
		error_message = "Error reading template submission script in: " + fn_qsub;
		return false;
	}
	else if (fo.fail())
	{
		error_message = "Error writing to job submission script in: " + newfilename;
		return false;
	}
	else
	{
		std::string dispatcher, dispatcher_text;
		if (nr_parallel_runs > 1)
		{
			if ((int)commands.size() != nr_parallel_runs)
			{
				error_message = "Internal error: the number of Class2D replica commands does not match nr_parallel_runs.";
				return false;
			}

			dispatcher = outputname + "run_replicas.sh";
			std::ostringstream fd;
			fd << "#!/bin/sh\n"
			   << "task_id=${SLURM_ARRAY_TASK_ID:-}\n"
			   << "rank=${SLURM_PROCID:-${OMPI_COMM_WORLD_RANK:-${PMI_RANK:-0}}}\n"
			   << "case \"$task_id\" in\n";
			for (int i = 0; i < nr_parallel_runs; i++)
			{
				std::string run_name = "run" + integerToString(i + 1, 3);
				fd << "  " << (i + 1) << ")\n"
				   << "    if [ \"$rank\" = 0 ]; then echo \"Starting Class2D replica " << (i + 1) << " at $(date)\" >> " << outputname << "run.out; fi\n"
				   << "    " << commands[i] << " >> " << outputname << run_name << ".out 2>> " << outputname << run_name << ".err\n"
				   << "    status=$?\n"
				   << "    if [ \"$rank\" = 0 ]; then echo \"Finished Class2D replica " << (i + 1) << " with status $status at $(date)\" >> " << outputname << "run.out; fi\n"
				   << "    exit $status\n"
				   << "    ;;\n";
			}
			fd << "  *)\n"
			   << "    echo \"Invalid SLURM_ARRAY_TASK_ID: $task_id\" >> " << outputname << "run.err\n"
			   << "    exit 2\n"
			   << "    ;;\n"
			   << "esac\n";
			dispatcher_text = fd.str();
			if (!preview_script)
			{
				std::ofstream fdisc(dispatcher.c_str(), std::ios::out);
				if (!(fdisc << dispatcher_text))
				{
					error_message = "Error writing Class2D replica dispatcher: " + dispatcher;
					return false;
				}
			}
		}

		int nmpi = (joboptions.find("nr_mpi") != joboptions.end()) ? joboptions["nr_mpi"].getNumber(error_message) : 1;
		if (error_message != "") return false;

		int nthr = (joboptions.find("nr_threads") != joboptions.end()) ? joboptions["nr_threads"].getNumber(error_message) : 1;
		if (error_message != "") return false;

		int ncores = nmpi * nthr;
		int ndedi = joboptions["min_dedicated"].getNumber(error_message);
		if (error_message != "") return false;

		float fnodes = (float)ncores / (float)ndedi;
		int nnodes = CEIL(fnodes);
		/*
        if (fmod(fnodes, 1) > 0)
		{
			std:: cout << std::endl;
			std::cout << " Warning! You're using " << nmpi << " MPI processes with " << nthr << " threads each (i.e. " << ncores << " cores), while asking for " << nnodes << " nodes with " << ndedi << " cores." << std::endl;
			std::cout << " It is more efficient to make the number of cores (i.e. mpi*threads) a multiple of the minimum number of dedicated cores per node " << std::endl;
		}
        */

		fh.clear(); // reset eof if happened...
		fh.seekg(0, std::ios::beg);
		std::string line;
		std::map<std::string, std::string> replacing;
		replacing["XXXmpinodesXXX"] = floatToString(nmpi);
		replacing["XXXthreadsXXX"] = floatToString(nthr);
		replacing["XXXcoresXXX"] = floatToString(ncores);
		replacing["XXXdedicatedXXX"] = floatToString(ndedi);
		replacing["XXXnodesXXX"] = floatToString(nnodes);
		replacing["XXXnameXXX"] = outputname;
		replacing["XXXerrfileXXX"] = outputname + ((nr_parallel_runs > 1) ? "slurm_%A_%a.err" : "run.err");
		replacing["XXXoutfileXXX"] = outputname + ((nr_parallel_runs > 1) ? "slurm_%A_%a.out" : "run.out");
		replacing["XXXqueueXXX"] = joboptions["queuename"].getString();
		char *extra_count_text = getenv("RELION_QSUB_EXTRA_COUNT");
		const char extra_count_val = (extra_count_text ? atoi(extra_count_text) : 2);
		for (int i=1; i<=extra_count_val; i++)
		{
			std::stringstream out;
			out<<i;
			const std::string i_str=out.str();
			if (joboptions.find(std::string("qsub_extra")+i_str) != joboptions.end())
			{
				replacing[std::string("XXXextra")+i_str+"XXX"] = joboptions[std::string("qsub_extra")+i_str].getString();
			}
		}

		while (getline(fh, line, '\n'))
		{
			// Replace all entries in the replacing map
			for (std::map<std::string,std::string>::iterator it=replacing.begin(); it!=replacing.end(); ++it)
			{
				std::string from = it->first;
				std::string to = it->second;

				// Replace all instances of the string on the line
				size_t start_pos = 0;
				while((start_pos = line.find(from, start_pos)) != std::string::npos)
				{
					line.replace(start_pos, from.length(), to);
					start_pos += to.length();
				}
			}

			if (line.find("XXXcommandXXX") == std::string::npos)
			{
				fo << line << std::endl;;
			}
			else
			{
				if (nr_parallel_runs > 1)
				{
					std::string from = "XXXcommandXXX";
					std::string to = "sh " + dispatcher;
					line.replace(line.find(from), from.length(), to);
					fo << line << std::endl;
					continue;
				}

				// Append the commands
				std::string ori_line = line;
				for (int icom = 0; icom < commands.size(); icom++)
				{
					// For multiple relion mpi commands: add multiple lines from the XXXcommandXXX template
					if ((commands[icom]).find("relion_") != std::string::npos &&
							((commands[icom]).find("_mpi`") != std::string::npos || nmpi==1) ) // if there are no MPI programs, then still use XXXcommandXXX once
					{
						std::string from = "XXXcommandXXX";
						std::string to = commands[icom];
						line.replace(line.find(from), from.length(), to);
						fo << line << std::endl;
						line = ori_line;
					}
					else
					{
						// Just add the sequential command
						fo << commands[icom] << std::endl;
					}
				}
			}
		}

		fo << std::endl;

		ffile.close();
		script_text = ftext.str();
		if (preview_script && !dispatcher_text.empty())  // the replicas' commands
			script_text += "# " + dispatcher + " (written when the job runs):\n" + dispatcher_text;
	}

	return true;
}

bool RelionJob::usesGpu()
{
	auto yes = [this](const char *key)
	{
		auto it = joboptions.find(key);
		return it != joboptions.end() && it->second.value == "Yes";
	};
	switch (type)
	{
	case PROC_MOTIONCORR:
		// MotionCor2 runs on GPUs, RELION's own motion correction on CPUs
		return joboptions.find("do_own_motioncor") != joboptions.end() && !yes("do_own_motioncor");
	case PROC_AUTOPICK:
		// the Laplacian-of-Gaussian picker has no GPU code
		return yes("do_amyloid_tracing") || (yes("use_gpu") && !yes("do_log"));
	case PROC_TOMO_ALIGN_TILTSERIES:
		return yes("do_aretomo2");      // IMOD runs on CPUs
	case PROC_3DCLASS:
	{
		// without alignment the GPU is used unless RELION_GPU_SKIP_ALIGN=0 (the same rule as the
		// command: the job window refuses the GPU then)
		const bool skips = joboptions.find("dont_skip_align") != joboptions.end() && !yes("dont_skip_align");
		return yes("use_gpu") && (!skips || gpuswitch::on("RELION_GPU_SKIP_ALIGN"));
	}
	case PROC_TOMO_DENOISE_TOMOGRAM:  // cryoCARE
	case PROC_DYNAMIGHT:
	case PROC_MODELANGELO:
		return true;
	default:
		return yes("use_gpu");
	}
}

slurmscript::Request RelionJob::slurmRequest()
{
	slurmscript::Request r;
	auto value = [this](const std::string &key, const std::string &otherwise)
	{
		auto it = joboptions.find(key);
		return (it != joboptions.end()) ? it->second.value : otherwise;
	};
	r.partition = value("queuename", "");
	r.mpi = std::max(1, (int)textToInteger(value("nr_mpi", "1")));
	r.threads = std::max(1, (int)textToInteger(value("nr_threads", "1")));
	// the leader of relion_refine_mpi (and helix_subclassify's internal relion_refine_mpi) only coordinates;
	// in other programs every process works
	r.leader_idle = parhint::kindOf(type, false) != parhint::Kind::Other || type == PROC_HELIX_SUBCLASSIFY;
	// GPUs only for jobs that, as set up, run on them
	if (usesGpu())
	{
		if (joboptions.find("slurm_gpus") != joboptions.end())
			r.gpus = std::max(0, (int)textToInteger(value("slurm_gpus", "1")));
		else
			r.gpus = std::max(1, parhint::countGpuIds(value("gpu_ids", "")));
	}
	// auto parallel: the processes and threads are chosen on the node the job lands on
	if (r.leader_idle && r.gpus > 0 && value("auto_parallel", "No") == "Yes")
	{
		r.launch = true;
		r.mpi = 1;
		r.threads = std::max(1, (int)textToInteger(value("nr_cpus", "1")));
	}
	r.mem = value("slurm_mem", "auto");
	r.time = value("slurm_time", "");
	r.exclude = value("slurm_exclude", "");
	r.args = value("slurm_args", "");
	return r;
}

void RelionJob::initialisePipeline(std::string &outputname, int job_counter)
{
	outputNodes.clear();
	inputNodes.clear();

	if (outputname == "") // for continue jobs, use the same outputname
		outputname = getDefaultJobOutputName(type, job_counter);

	// This is the default label, deeper levels can be added for specific jobs
	label = get_proc_label(type);
	outputName = outputname;
}

bool RelionJob::prepareFinalCommand(std::string &outputname, std::vector<std::string> &commands,
                                    std::string &final_command, bool do_makedir, std::string &error_message,
                                    bool do_dash_for_python, int nr_parallel_runs, bool pipeline_control_last_only)
{
	int nr_mpi = (joboptions.find("nr_mpi") != joboptions.end()) ? joboptions["nr_mpi"].getNumber(error_message) : 1;
	if (error_message != "") return false;
	if (nr_parallel_runs < 1 || (nr_parallel_runs > 1 && (int)commands.size() != nr_parallel_runs))
	{
		error_message = "Internal error: invalid number of parallel commands.";
		return false;
	}
	if (nr_parallel_runs > 1 && joboptions["do_queue"].getBoolean() &&
	    joboptions["qsub"].getString().find("sbatch") == std::string::npos)
	{
		error_message = "Parallel Class2D queue execution requires a Slurm sbatch submission command.";
		return false;
	}

	// Create output directory if the outname contains a "/"
	if (do_makedir)
	{
		int last_slash = outputname.rfind("/");
		if (last_slash < outputname.size())
		{
			mktree(outputname.substr(0, last_slash));
		}
	}

	// Add the --pipeline_control argument to all relion_ programs
	for (int icom = 0; icom < commands.size(); icom++)
	{
		if ((!pipeline_control_last_only || icom == commands.size() - 1) &&
			(commands[icom]).find("relion_") != std::string::npos)
		{
			if (do_dash_for_python)
				commands[icom] += " --pipeline-control " + outputname;
			else
				commands[icom] += " --pipeline_control " + outputname;
			if (nr_parallel_runs > 1)
				commands[icom] += " --pipeline_control_task_id " + integerToString(icom + 1) +
				                  " --pipeline_control_task_count " + integerToString(nr_parallel_runs);
		}
	}

	// Prepare full mpi commands or save jobsubmission script to disc
	if (joboptions["do_queue"].getBoolean() && (do_makedir || preview_script))
	{
		// Make the submission script and write it to disc
		std::string output_script = outputname + "run_submit.script";

		if (!saveJobSubmissionScript(output_script, outputname, commands, error_message, nr_parallel_runs, pipeline_control_last_only))
			return false;
		// RELION's own Slurm script goes to sbatch, whatever the submit command for templates
		final_command = (joboptions["qsubscript"].getString() == "") ? std::string("sbatch") : joboptions["qsub"].getString();
		if (nr_parallel_runs > 1)
			final_command += " --array=1-" + integerToString(nr_parallel_runs);
		final_command += " " + output_script + " &";
	}
	else if (nr_parallel_runs > 1)
	{
		final_command = "";
		for (size_t icom = 0; icom < commands.size(); icom++)
		{
			std::string one_command;
			if (nr_mpi > 1 &&
			    commands[icom].find("_mpi`") != std::string::npos &&
			    commands[icom].find("relion_") != std::string::npos)
			{
				const char *default_mpirun = getenv("RELION_MPIRUN");
				if (default_mpirun == NULL)
					default_mpirun = DEFAULTMPIRUN;
				one_command = std::string(default_mpirun) + " -n " + floatToString(nr_mpi) + " " + commands[icom];
			}
			else
				one_command = commands[icom];

			std::string run_name = "run" + integerToString((int)icom + 1, 3);
			final_command += "( echo \"Starting Class2D replica " + integerToString((int)icom + 1) + " at $(date)\" >> " + outputname + "run.out; ";
			final_command += one_command + " >> " + outputname + run_name + ".out 2>> " + outputname + run_name + ".err; ";
			final_command += "status=$?; echo \"Finished Class2D replica " + integerToString((int)icom + 1) + " with status $status at $(date)\" >> " + outputname + "run.out; exit $status ) & ";
		}
	}
	else
	{
		// If there are multiple commands, then join them all on a single line (final_command)
		// Also add mpirun in front of those commands that have relion_ and _mpi` in it (if no submission via the queue is done)
		std::string one_command;
		final_command = "";
		// auto parallel GPU refinement: relion_launch chooses processes and threads here, as on a queue node
		const bool launch = slurmRequest().launch;
		for (size_t icom = 0; icom < commands.size(); icom++)
		{
			if (launch && commands[icom].find("relion_refine") != std::string::npos)
				one_command = "`which relion_launch` " + commands[icom];
			// Is this a relion mpi program?
			else if (nr_mpi > 1 &&
					(commands[icom]).find("_mpi`") != std::string::npos &&
					(commands[icom]).find("relion_") != std::string::npos)
			{

				const char *default_mpirun = getenv("RELION_MPIRUN");
				if (default_mpirun == NULL)
				{
					default_mpirun = DEFAULTMPIRUN;
				}
				one_command = std::string(default_mpirun) + " -n " + floatToString(nr_mpi) + " " + commands[icom] ;
			}
			else
				one_command = commands[icom];

			// Save stdout and stderr to a .out and .err files
			// But only when a re-direct '>' is NOT already present on the command line!
			if (std::string::npos == commands[icom].find(">"))
				one_command += " >> " + outputname + "run.out 2>> " + outputname + "run.err";
			final_command += one_command;
			if (icom == commands.size() - 1)
				final_command += " & "; // end by putting composite job in the background
			else
				final_command += " && "; // execute one command after the other...
		}
	}

	char * my_warn = getenv("RELION_ERROR_LOCAL_MPI");
	int my_nr_warn = (my_warn == NULL) ? DEFAULTWARNINGLOCALMPI : textToInteger(my_warn);

	if (!joboptions["do_queue"].getBoolean() && nr_mpi * nr_parallel_runs > my_nr_warn)
	{
		if (nr_parallel_runs == 1)
			error_message = "You're submitting a local job with " + floatToString(nr_mpi) + " parallel MPI processes. That's more than allowed by the RELION_ERROR_LOCAL_MPI environment variable.";
		else
			error_message = "You're submitting a local job with " + floatToString(nr_mpi * nr_parallel_runs) + " parallel MPI processes across all replicas. That's more than allowed by the RELION_ERROR_LOCAL_MPI environment variable.";
		return false;
	}
	else
	{
		return true;
	}
}

// Initialise
void RelionJob::initialise(int _job_type)
{
	type = _job_type;

	bool has_mpi, has_thread;
	if (type == PROC_IMPORT)
	{
		has_mpi = has_thread = false;
		initialiseImportJob();
	}
	else if (type == PROC_MOTIONCORR)
	{
		has_mpi = has_thread = true;
		initialiseMotioncorrJob();
	}
	else if (type == PROC_CTFFIND)
	{
		has_mpi = true;
		has_thread = false;
		initialiseCtffindJob();
	}
	else if (type == PROC_MANUALPICK)
	{
		has_mpi = has_thread = false;
		initialiseManualpickJob();
	}
	else if (type == PROC_AUTOPICK)
	{
		has_mpi = true;
		has_thread = true;
		initialiseAutopickJob();
	}
	else if (type == PROC_EXTRACT)
	{
		has_mpi = true;
		has_thread = false;
		initialiseExtractJob();
	}
	else if (type == PROC_CLASSSELECT)
	{
		has_mpi = has_thread = false;
		initialiseSelectJob();
	}
	else if (type == PROC_SELECT2D)
	{
		has_mpi = has_thread = false;
		initialiseSelect2DJob();
	}
	else if (type == PROC_COOCCURRENCE)
	{
		has_mpi = has_thread = false;
		initialiseCoOccurrenceJob();
	}
	else if (type == PROC_CLASS2D_CONSENSUS)
	{
		has_mpi = has_thread = true;
		initialiseClass2DConsensusJob();
	}
	else if (type == PROC_HELIX_SUBCLASSIFY)
	{
		has_mpi = has_thread = true;
		initialiseHelixSubclassifyJob();
	}
	else if (type == PROC_2DCLASS)
	{
		has_mpi = has_thread = true;
		initialiseClass2DJob();
	}
	else if (type == PROC_INIMODEL)
	{
		has_mpi = has_thread = true;
		initialiseInimodelJob();
	}
	else if (type == PROC_3DCLASS)
	{
		has_mpi = has_thread = true;
		initialiseClass3DJob();
	}
	else if (type == PROC_3DAUTO)
	{
		has_mpi = has_thread = true;
		initialiseAutorefineJob();
	}
	else if (type == PROC_MULTIBODY)
	{
		has_mpi = has_thread = true;
		initialiseMultiBodyJob();
	}
	else if (type == PROC_MASKCREATE)
	{
		has_mpi = false;
		has_thread = true;
		initialiseMaskcreateJob();
	}
	else if (type == PROC_JOINSTAR)
	{
		has_mpi = has_thread = false;
		initialiseJoinstarJob();
	}
	else if (type == PROC_SUBTRACT)
	{
		has_mpi = true;
		has_thread = false;
		initialiseSubtractJob();
	}
	else if (type == PROC_POST)
	{
		has_mpi = has_thread = false;
		initialisePostprocessJob();
	}
	else if (type == PROC_RESMAP)
	{
		has_mpi = true;
		has_thread = false;
		initialiseLocalresJob();
	}
	else if (type == PROC_MOTIONREFINE)
	{
		has_mpi = has_thread = true;
		initialiseMotionrefineJob();
	}
	else if (type == PROC_CTFREFINE)
	{
		has_mpi = has_thread = true;
		initialiseCtfrefineJob();
	}
	else if (type == PROC_DYNAMIGHT)
	{
		has_mpi = false;
		has_thread = true;
		initialiseDynaMightJob();
	}
	else if (type == PROC_MODELANGELO)
	{
		has_mpi = has_thread = false;
		initialiseModelAngeloJob();
	}
	else if (type == PROC_TOMO_IMPORT)
	{
		has_mpi = has_thread = false;
		initialiseTomoImportJob();
	}
	else if (type == PROC_TOMO_EXCLUDE_TILT_IMAGES)
	{
		has_mpi = has_thread = false;
		initialiseTomoExcludeTiltImagesJob();
	}
	else if (type == PROC_TOMO_ALIGN_TILTSERIES)
	{
		has_mpi = true;
        has_thread = false;
		initialiseTomoAlignTiltSeriesJob();
	}
	else if (type == PROC_TOMO_RECONSTRUCT_TOMOGRAM)
	{
		has_mpi = has_thread = true;
		initialiseTomoReconstructTomogramsJob();
	}
	else if (type == PROC_TOMO_DENOISE_TOMOGRAM)
	{
		has_mpi = has_thread = false;
		initialiseTomoDenoiseTomogramsJob();
	}
	else if (type == PROC_TOMO_PICK_TOMOGRAM)
	{
		has_mpi = has_thread = false;
		initialiseTomoPickTomogramsJob();
	}
	else if (type == PROC_TOMO_EXCLUDE_TILT_IMAGES)
	{
		has_mpi = has_thread = false;
		initialiseTomoExcludeTiltImagesJob();
	}
	else if (type == PROC_TOMO_SUBTOMO)
	{
		has_mpi = has_thread = true;
		initialiseTomoSubtomoJob();
	}
	else if (type == PROC_TOMO_CTFREFINE)
	{
		has_mpi = has_thread = true;
		initialiseTomoCtfRefineJob();
	}
	else if (type == PROC_TOMO_ALIGN)
	{
		has_mpi = has_thread = true;
		initialiseTomoAlignJob();
	}
	else if (type == PROC_TOMO_RECONSTRUCT)
	{
		has_mpi = has_thread = true;
		initialiseTomoReconPartJob();
	}
	else if (type == PROC_RECONSTRUCT3D)
	{
		has_mpi = true;
		has_thread = true;
		initialiseReconstruct3DJob();
	}
	else if (type == PROC_EXTERNAL)
	{
		has_mpi = false;
		has_thread = true;
		initialiseExternalJob();
	}
	else
		REPORT_ERROR("ERROR: unrecognised job-type");

	// Check for environment variable RELION_MPI_MAX and RELION_QSUB_NRMPI
	const char *mpi_max_input = getenv("RELION_MPI_MAX");
	int mpi_max = (mpi_max_input == NULL) ? DEFAULTMPIMAX : textToInteger(mpi_max_input);
	char * qsub_nrmpi_text = getenv("RELION_QSUB_NRMPI");
	const char qsub_nrmpi_val = (qsub_nrmpi_text ? atoi(qsub_nrmpi_text) : DEFAULTNRMPI);
	if (has_mpi)
	{
		joboptions["nr_mpi"] = JobOption("Number of MPI procs:", qsub_nrmpi_val , 1, mpi_max, 1, "Number of MPI nodes to use in parallel. When set to 1, MPI will not be used. The maximum can be set through the environment variable RELION_MPI_MAX.");
	}

	const char *thread_max_input = getenv("RELION_THREAD_MAX");
	int thread_max = (thread_max_input == NULL) ? DEFAULTTHREADMAX : textToInteger(thread_max_input);
	char * qsub_nrthr_text = getenv("RELION_QSUB_NRTHREADS");
	const char qsub_nrthreads_val = (qsub_nrthr_text ? atoi(qsub_nrthr_text) : DEFAULTNRTHREADS);
	if (has_thread)
	{
		joboptions["nr_threads"] = JobOption("Number of threads:", qsub_nrthreads_val, 1, thread_max, 1, "Number of shared-memory (POSIX) threads to use in parallel. \
When set to 1, no multi-threading will be used. The maximum can be set through the environment variable RELION_THREAD_MAX.");
	}

	// Refinement jobs can take a number of CPUs and choose MPI processes and threads themselves
	// (parallel_hint.h)
	if (has_mpi && has_thread && parhint::kindOf(type, false) != parhint::Kind::Other)
	{
		const char *auto_input = getenv("RELION_AUTO_PARALLEL");
		const bool auto_default = (auto_input == NULL) ? true : textToBool(auto_input);
		joboptions["auto_parallel"] = JobOption("Choose MPI and threads automatically?", auto_default, "If set to Yes, you only give the number of CPUs, \
and RELION chooses the number of MPI processes and threads from it, the number of GPUs and the kind of job: one process for one GPU, \
a leader plus one worker per GPU for several GPUs, one process for VDAM (which does not support MPI), and an odd number of at least 3 processes for auto-refine. \
Rest the mouse on the fields to see the numbers it chooses and why. \
GPU refinements submitted to a queue with RELION's own Slurm script choose again on the node they land on (relion_launch): \
more worker processes per GPU when its GPUs have the memory for them, learned per GPU model from how busy earlier runs kept the GPUs. Set to No to give the numbers of MPI processes and threads yourself. \
The default can be set through the environment variable RELION_AUTO_PARALLEL.");
		joboptions["nr_cpus"] = JobOption("Number of CPUs:", parhint::THREADS_PER_GPU_CAP, 1, thread_max, 1, "The number of CPU cores for this job, \
split into MPI processes and threads by RELION when it chooses them automatically. Rest the mouse on the field for a suggestion based on the number of GPUs.");
	}

	const char * use_queue_input = getenv("RELION_QUEUE_USE");
	bool use_queue = (use_queue_input == NULL) ? DEFAULTQUEUEUSE : textToBool(use_queue_input);
	joboptions["do_queue"] = JobOption("Submit to queue?", use_queue, "If set to Yes, the job will be submit to a queue, otherwise \
the job will be executed locally. Note that only MPI jobs may be sent to a queue. The default can be set through the environment variable RELION_QUEUE_USE.");

	// Check for environment variable RELION_QUEUE_NAME
	const char * default_queue = getenv("RELION_QUEUE_NAME");
	if (default_queue==NULL)
	{
		default_queue = DEFAULTQUEUENAME;
	}

	// Need the std::string(), as otherwise it will be overloaded and passed as a boolean....
	joboptions["queuename"] = JobOption("Queue name: ", std::string(default_queue), "Name of the queue to which to submit the job. The default name can be set through the environment variable RELION_QUEUE_NAME.\n\n\
With Slurm, Choose lists the queues and how many of their nodes are idle.");

	// Check for environment variable RELION_QSUB_COMMAND
	const char * default_command = getenv("RELION_QSUB_COMMAND");
	if (default_command==NULL)
	{
		default_command = DEFAULTQSUBCOMMAND;
	}

	joboptions["qsub"] = JobOption("Queue submit command:", std::string(default_command), "Name of the command used to submit scripts to the queue, e.g. qsub or bsub.\n\n\
Note that the person who installed RELION should have made a custom script for your cluster/queue setup. Check this is the case \
(or create your own script following the RELION Wiki) if you have trouble submitting jobs. The default command can be set through the environment variable RELION_QSUB_COMMAND.");

	// Without a site template (RELION_QSUB_TEMPLATE), RELION writes Slurm scripts itself
	// (slurm_script.h) from these fields instead of the template's extra variables
	const char *site_template = getenv("RELION_QSUB_TEMPLATE");
	const bool builtin_slurm = (site_template == NULL || *site_template == '\0');
	if (builtin_slurm)
	{
		joboptions["slurm_gpus"] = JobOption("Number of GPUs:", 1, 0, 8, 1, "GPUs to ask Slurm for, for jobs that use GPUs \
(\"Use GPU acceleration?\" on the Compute tab); jobs that do not use GPUs ask for none.");
		joboptions["slurm_mem"] = JobOption("Memory (GB):", std::string("auto"), "Memory to ask Slurm for. auto: the job's share of the memory \
of the smallest node of the queue that fits the job, by its share of that node's CPU cores or of its GPUs, whichever is larger. \
Rest the mouse on the field to see the amount.");
		joboptions["slurm_time"] = JobOption("Walltime:", std::string(""), "Maximum run time, as Slurm takes it (for example 2-00:00:00 for two days). \
Leave empty for the queue's default.");
		joboptions["slurm_exclude"] = JobOption("Exclude nodes:", std::string(""), "Nodes the job must not run on, separated by commas \
(sbatch --exclude). Choose lists the nodes of the queue to tick. The memory for auto is still worked out from all nodes of the queue.");
		joboptions["slurm_args"] = JobOption("Additional sbatch arguments:", std::string(""), "Any other options for sbatch, for example --account=myaccount.");
	}

	// additional options that may be set through environment variables RELION_QSUB_EXTRAi and RELION_QSUB_EXTRAi (for more flexibility)
	char * extra_count_text = getenv("RELION_QSUB_EXTRA_COUNT");
	const char extra_count_val = builtin_slurm ? 0 : (extra_count_text ? atoi(extra_count_text) : 2);
	for (int i=1; i<=extra_count_val; i++)
	{
		std::stringstream out;
		out<<i;
		const std::string i_str=out.str();
		char * extra_text = getenv((std::string("RELION_QSUB_EXTRA")+i_str).c_str());
		if (extra_text != NULL)
		{
			const std::string query_default=std::string("RELION_QSUB_EXTRA")+i_str+"_DEFAULT";
			char *extra_default = getenv(query_default.c_str());
			char emptychar[] = "";
			if (extra_default == NULL)
			{
				extra_default=emptychar;
			}
			const std::string query_help=std::string("RELION_QSUB_EXTRA")+i_str+"_HELP";
			char *extra_help = getenv(query_help.c_str());
			std::string txt;
			if (extra_help == NULL)
			{
				txt = std::string("Extra option to pass to the qsub template script. Any occurrences of XXXextra")+i_str+"XXX will be changed by this value.";
			}
			else
			{
				txt=std::string(extra_help);
			}
			joboptions[std::string("qsub_extra")+i_str] = JobOption(std::string(extra_text), std::string(extra_default), txt.c_str());
		}
	}

	// Check for environment variable RELION_QSUB_TEMPLATE; empty: RELION's own Slurm script
	joboptions["qsubscript"] = JobOption("Submission script template (optional):", std::string(builtin_slurm ? "" : site_template), "Script Files (*.{csh,sh,bash,script})", ".",
"The template for your standard queue job submission script. \
Leave it empty to let RELION write a Slurm script itself (one node; MPI processes, threads, GPUs and memory from this tab); \
this is the default when the environment variable RELION_QSUB_TEMPLATE is not set. \
Its default location may be changed by setting the environment variable RELION_QSUB_TEMPLATE. \
In the template script a number of variables will be replaced: \n \
XXXcommandXXX = relion command + arguments; \n \
XXXqueueXXX = The queue name; \n \
XXXmpinodesXXX = The number of MPI nodes; \n \
XXXthreadsXXX = The number of threads; \n \
XXXcoresXXX = XXXmpinodesXXX * XXXthreadsXXX; \n \
XXXdedicatedXXX = The minimum number of dedicated cores on each node; \n \
XXXnodesXXX = The number of requested nodes = CEIL(XXXcoresXXX / XXXdedicatedXXX); \n \
If these options are not enough for your standard jobs, you may define a user-specified number of extra variables: XXXextra1XXX, XXXextra2XXX, etc. \
The number of extra variables is controlled through the environment variable RELION_QSUB_EXTRA_COUNT. \
Their help text is set by the environment variables RELION_QSUB_EXTRA1, RELION_QSUB_EXTRA2, etc \
For example, setenv RELION_QSUB_EXTRA_COUNT 1, together with setenv RELION_QSUB_EXTRA1 \"Max number of hours in queue\" will result in an additional (text) ein the GUI \
Any variables XXXextra1XXX in the template script will be replaced by the corresponding value.\
Likewise, default values for the extra entries can be set through environment variables RELION_QSUB_EXTRA1_DEFAULT, RELION_QSUB_EXTRA2_DEFAULT, etc. \
But note that (unlike all other entries in the GUI) the extra values are not remembered from one run to the other.");

	// Check for environment variable RELION_QSUB_TEMPLATE
	char * my_minimum_dedicated = getenv ("RELION_MINIMUM_DEDICATED");
	int minimum_nr_dedicated = (my_minimum_dedicated == NULL) ? DEFAULTMININIMUMDEDICATED : textToInteger(my_minimum_dedicated);
	joboptions["min_dedicated"] = JobOption("Minimum dedicated cores per node:", minimum_nr_dedicated, 1, 64, 1, "Minimum number of dedicated cores that need to be requested on each node. This is useful to force the queue to fill up entire nodes of a given size. The default can be set through the environment variable RELION_MINIMUM_DEDICATED.");

	// Need the std::string(), as otherwise it will be overloaded and passed as a boolean....
	joboptions["other_args"] = JobOption("Additional arguments:", std::string(""), "In this box command-line arguments may be provided that are not generated by the GUI. \
This may be useful for testing developmental options and/or expert use of the program. \
To print a list of possible options, run the corresponding program from the command line without any arguments.");

	// Set the variable name in all joboptions

	std::map<std::string, JobOption>::iterator it;
	for ( it = joboptions.begin(); it != joboptions.end(); it++ )
	{
		(it->second).variable = it->first;
	}
}

parhint::JobView RelionJob::parallelView()
{
	parhint::JobView view;
	view.job_type = type;
	view.value = [this](const std::string &key)
	{
		auto it = joboptions.find(key);
		return (it != joboptions.end()) ? it->second.value : std::string();
	};
	view.label = [this](const std::string &key)
	{
		auto it = joboptions.find(key);
		return (it != joboptions.end()) ? it->second.label : std::string();
	};
	return view;
}

void RelionJob::applyAutoParallel()
{
	parhint::Suggestion s;
	if (!parhint::autoSplit(parallelView(), s))
		return;
	joboptions["nr_mpi"].value = integerToString(s.mpi);
	joboptions["nr_threads"].value = integerToString(s.threads);
}

void RelionJob::applyVirtualSerial()
{
	auto it = joboptions.find("do_virtual");
	if (type != PROC_EXTRACT || it == joboptions.end() || it->second.value != "Yes")
		return;
	// Virtual particles only write small descriptors: run locally, on one CPU
	for (const char *key : {"nr_mpi", "nr_threads", "nr_cpus"})
		if (joboptions.find(key) != joboptions.end())
			joboptions[key].value = "1";
	if (joboptions.find("do_queue") != joboptions.end())
		joboptions["do_queue"].value = "No";
}

bool RelionJob::getCommands(std::string &outputname, std::vector<std::string> &commands,
		std::string &final_command, bool do_makedir, int job_counter, std::string &error_message)
{
	bool result = false;

	applyAutoParallel();
	applyVirtualSerial();

	if (type == PROC_IMPORT)
	{
		result = getCommandsImportJob(outputname, commands, final_command, do_makedir, job_counter, error_message);
	}
	else if (type == PROC_MOTIONCORR)
	{
		result = getCommandsMotioncorrJob(outputname, commands, final_command, do_makedir, job_counter, error_message);
	}
	else if (type == PROC_CTFFIND)
	{
		result = getCommandsCtffindJob(outputname, commands, final_command, do_makedir, job_counter, error_message);
	}
	else if (type == PROC_MANUALPICK)
	{
		result = getCommandsManualpickJob(outputname, commands, final_command, do_makedir, job_counter, error_message);
	}
	else if (type == PROC_AUTOPICK)
	{
		result = getCommandsAutopickJob(outputname, commands, final_command, do_makedir, job_counter, error_message);
	}
	else if (type == PROC_EXTRACT)
	{
		result = getCommandsExtractJob(outputname, commands, final_command, do_makedir, job_counter, error_message);
	}
	else if (type == PROC_CLASSSELECT)
	{
		result = getCommandsSelectJob(outputname, commands, final_command, do_makedir, job_counter, error_message);
	}
	else if (type == PROC_SELECT2D)
	{
		result = getCommandsSelect2DJob(outputname, commands, final_command, do_makedir, job_counter, error_message);
	}
	else if (type == PROC_COOCCURRENCE)
	{
		result = getCommandsCoOccurrenceJob(outputname, commands, final_command, do_makedir, job_counter, error_message);
	}
	else if (type == PROC_CLASS2D_CONSENSUS)
	{
		result = getCommandsClass2DConsensusJob(outputname, commands, final_command, do_makedir, job_counter, error_message);
	}
	else if (type == PROC_HELIX_SUBCLASSIFY)
	{
		result = getCommandsHelixSubclassifyJob(outputname, commands, final_command, do_makedir, job_counter, error_message);
	}
	else if (type == PROC_2DCLASS)
	{
		result = getCommandsClass2DJob(outputname, commands, final_command, do_makedir, job_counter, error_message);
	}
	else if (type == PROC_INIMODEL)
	{
		result = getCommandsInimodelJob(outputname, commands, final_command, do_makedir, job_counter, error_message);
	}
	else if (type == PROC_3DCLASS)
	{
		result = getCommandsClass3DJob(outputname, commands, final_command, do_makedir, job_counter, error_message);
	}
	else if (type == PROC_3DAUTO)
	{
		result = getCommandsAutorefineJob(outputname, commands, final_command, do_makedir, job_counter, error_message);
	}
	else if (type == PROC_MULTIBODY)
	{
		result = getCommandsMultiBodyJob(outputname, commands, final_command, do_makedir, job_counter, error_message);
	}
	else if (type == PROC_MASKCREATE)
	{
		result = getCommandsMaskcreateJob(outputname, commands, final_command, do_makedir, job_counter, error_message);
	}
	else if (type == PROC_JOINSTAR)
	{
		result = getCommandsJoinstarJob(outputname, commands, final_command, do_makedir, job_counter, error_message);
	}
	else if (type == PROC_SUBTRACT)
	{
		result = getCommandsSubtractJob(outputname, commands, final_command, do_makedir, job_counter, error_message);
	}
	else if (type == PROC_POST)
	{
		result = getCommandsPostprocessJob(outputname, commands, final_command, do_makedir, job_counter, error_message);
	}
	else if (type == PROC_RESMAP)
	{
		result = getCommandsLocalresJob(outputname, commands, final_command, do_makedir, job_counter, error_message);
	}
	else if (type == PROC_MOTIONREFINE)
	{
		result = getCommandsMotionrefineJob(outputname, commands, final_command, do_makedir, job_counter, error_message);
	}
	else if (type == PROC_CTFREFINE)
	{
		result = getCommandsCtfrefineJob(outputname, commands, final_command, do_makedir, job_counter, error_message);
	}
	else if (type == PROC_DYNAMIGHT)
	{
		result = getCommandsDynaMightJob(outputname, commands, final_command, do_makedir, job_counter, error_message);
	}
	else if (type == PROC_MODELANGELO)
	{
		result = getCommandsModelAngeloJob(outputname, commands, final_command, do_makedir, job_counter, error_message);
	}
	else if (type == PROC_TOMO_IMPORT)
	{
		result = getCommandsTomoImportJob(outputname, commands, final_command, do_makedir, job_counter, error_message);
	}
	else if (type == PROC_TOMO_SUBTOMO)
	{
		result = getCommandsTomoSubtomoJob(outputname, commands, final_command, do_makedir, job_counter, error_message);
	}
	else if (type == PROC_TOMO_CTFREFINE)
	{
		result = getCommandsTomoCtfRefineJob(outputname, commands, final_command, do_makedir, job_counter,
											 error_message);
	}
	else if (type == PROC_TOMO_ALIGN)
	{
		result = getCommandsTomoAlignJob(outputname, commands, final_command, do_makedir, job_counter, error_message);
	}
	else if (type == PROC_TOMO_ALIGN_TILTSERIES)
	{
		result = getCommandsTomoAlignTiltSeriesJob(outputname, commands, final_command, do_makedir, job_counter, error_message);
	}
	else if (type == PROC_TOMO_EXCLUDE_TILT_IMAGES)
	{
		result = getCommandsTomoExcludeTiltImagesJob(outputname, commands, final_command, do_makedir, job_counter, error_message);
	}
	else if (type == PROC_TOMO_RECONSTRUCT_TOMOGRAM)
	{
		result = getCommandsTomoReconstructTomogramsJob(outputname, commands, final_command, do_makedir, job_counter, error_message);
	}
	else if (type == PROC_TOMO_DENOISE_TOMOGRAM)
	{
		result = getCommandsTomoDenoiseTomogramsJob(outputname, commands, final_command, do_makedir, job_counter, error_message);
	}
	else if (type == PROC_TOMO_PICK_TOMOGRAM)
	{
		result = getCommandsTomoPickTomogramsJob(outputname, commands, final_command, do_makedir, job_counter, error_message);
	}
	else if (type == PROC_TOMO_RECONSTRUCT)
	{
		result = getCommandsTomoReconPartJob(outputname, commands, final_command, do_makedir, job_counter, error_message);
	}
	else if (type == PROC_RECONSTRUCT3D)
	{
		result = getCommandsReconstruct3DJob(outputname, commands, final_command, do_makedir, job_counter, error_message);
	}
	else if (type == PROC_EXTERNAL)
	{
		result = getCommandsExternalJob(outputname, commands, final_command, do_makedir, job_counter, error_message);
	}
	else
	{
		REPORT_ERROR("ERROR: unrecognised job-type: type = " + integerToString(type));
	}

	return result;
}

void RelionJob::initialiseImportJob()
{
	hidden_name = ".gui_import";

	joboptions["do_raw"] = JobOption("Import raw movies/micrographs?", true, "Set this to Yes if you plan to import raw movies or micrographs");
	joboptions["fn_in_raw"] = JobOption("Raw input files:", "Micrographs/*.tif", (std::string)"Movie or Image (*.{mrc,mrcs,tif,tiff,eer,mrc.bz2,mrcs.bz2,mrc.zst,mrcs.zst,mrc.xz,mrcs.xz})", ".", "Provide a Linux wildcard that selects all raw movies or micrographs to be imported. The path must be a relative path from the project directory. To import files outside the project directory, first make a symbolic link by an absolute path and then specify the link by a relative path. See the FAQ page on RELION wiki (https://www3.mrc-lmb.cam.ac.uk/relion/index.php/FAQs#What_is_the_right_way_to_import_files_outside_the_project_directory.3F) for details.\
\
To process compressed MRC movies, you need pbzip2, zstd and xz command in your PATH for bzip2, Zstandard and xzip compression, respectively.");
	joboptions["is_multiframe"] = JobOption("Are these multi-frame movies?", true, "Set to Yes for multi-frame movies, set to No for single-frame micrographs.");

	joboptions["optics_group_name"] = JobOption("Optics group name:", (std::string)"opticsGroup1", "Name of this optics group. Each group of movies/micrographs with different optics characteristics for CTF refinement should have a unique name.");
	joboptions["fn_mtf"] = JobOption("MTF of the detector:", "", "STAR Files (*.star)", ".", "As of release-3.1, the MTF of the detector is used in the refinement stages of refinement.  \
If you know the MTF of your detector, provide it here. Curves for some well-known detectors may be downloaded from the RELION Wiki. Also see there for the exact format \
\n If you do not know the MTF of your detector and do not want to measure it, then by leaving this entry empty, you include the MTF of your detector in your overall estimated B-factor upon sharpening the map.\
Although that is probably slightly less accurate, the overall quality of your map will probably not suffer very much. \n \n Note that when combining data from different detectors, the differences between their MTFs can no longer be absorbed in a single B-factor, and providing the MTF here is important!");

	joboptions["angpix"] = JobOption("Pixel size (Angstrom):", 1.4, 0.5, 3, 0.1, "Pixel size in Angstroms. ");
	joboptions["kV"] = JobOption("Voltage (kV):", 300, 50, 500, 10, "Voltage the microscope was operated on (in kV)");
	joboptions["Cs"] = JobOption("Spherical aberration (mm):", 2.7, 0, 8, 0.1, "Spherical aberration of the microscope used to collect these images (in mm). Typical values are 2.7 (FEI Titan & Talos, most JEOL CRYO-ARM), 2.0 (FEI Polara), 1.4 (some JEOL CRYO-ARM) and 0.01 (microscopes with a Cs corrector).");
	joboptions["Q0"] = JobOption("Amplitude contrast:", 0.1, 0, 0.3, 0.01, "Fraction of amplitude contrast. Often values around 10% work better than theoretically more accurate lower values...");
	joboptions["beamtilt_x"] = JobOption("Beamtilt in X (mrad):", 0.0, -1.0, 1.0, 0.1, "Known beamtilt in the X-direction (in mrad). Set to zero if unknown.");
	joboptions["beamtilt_y"] = JobOption("Beamtilt in Y (mrad):", 0.0, -1.0, 1.0, 0.1, "Known beamtilt in the Y-direction (in mrad). Set to zero if unknown.");


	joboptions["do_other"] = JobOption("Import other node types?", false, "Set this to Yes  if you plan to import anything else than movies or micrographs");

	joboptions["fn_in_other"] = JobOption("Input file:", "ref.mrc", "Input file (*.*)", ".", "Select any file(s) to import. \n \n \
Note that for importing coordinate files, one has to give a Linux wildcard, where the *-symbol is before the coordinate-file suffix, e.g. if the micrographs are called mic1.mrc and the coordinate files mic1.box or mic1_autopick.star, one HAS to give '*.box' or '*_autopick.star', respectively.\n \n \
Also note that micrographs, movies and coordinate files all need to be in the same directory (with the same rootnames, e.g.mic1 in the example above) in order to be imported correctly. 3D masks or references can be imported from anywhere. \n \n \
Note that movie-particle STAR files cannot be imported from a previous version of RELION, as the way movies are handled has changed in RELION-2.0. \n \n \
For the import of a particle, 2D references or micrograph STAR file or of a 3D reference or mask, only a single file can be imported at a time. \n \n \
Note that due to a bug in a fltk library, you cannot import from directories that contain a substring  of the current directory, e.g. dont important from /home/betagal if your current directory is called /home/betagal_r2. In this case, just change one of the directory names.");

	joboptions["node_type"] = JobOption("Node type:", job_nodetype_options, 0, "Select the type of Node this is.");
	joboptions["optics_group_particles"] = JobOption("Rename optics group for particles:", (std::string)"", "Only for the import of a particles STAR file with a single, or no, optics groups defined: rename the optics group for the imported particles to this string.");
}

// Generate the correct commands
bool RelionJob::getCommandsImportJob(std::string &outputname, std::vector<std::string> &commands,
		std::string &final_command, bool do_makedir, int job_counter, std::string &error_message)
{
	commands.clear();
	initialisePipeline(outputname, job_counter);

	std::string command;
	FileName fn_out, fn_in;
	command = "relion_import ";

	bool do_raw = joboptions["do_raw"].getBoolean();
	bool do_other = joboptions["do_other"].getBoolean();

	if (do_raw && do_other)
	{
		error_message = "ERROR: you cannot import BOTH raw movies/micrographs AND other node types at the same time...";
		return false;
	}
	if ((!do_raw) && (!do_other))
	{
		error_message = "ERROR: nothing to do... ";
		return false;
	}

	if (do_raw)
	{
		label += ".movies";

		fn_in = joboptions["fn_in_raw"].getString();

		if (fn_in.rfind("../") != std::string::npos) // Forbid at any place
		{
			error_message = "ERROR: don't import files outside the project directory.\nPlease make a symbolic link by an absolute path before importing.";
			return false;
		}

		if (fn_in.rfind("/", 0) == 0) // Forbid only at the beginning
		{
			error_message = "ERROR: please import files by a relative path.\nIf you want to import files outside the project directory, make a symbolic link by an absolute path and\nimport the symbolic link by a relative path.";
			return false;
		}

		if (joboptions["is_multiframe"].getBoolean())
		{
			fn_out = "movies.star";
			Node node(outputname + fn_out, LABEL_IMPORT_MOVIES);
			outputNodes.push_back(node);
			command += " --do_movies ";
		}
		else
		{
			fn_out = "micrographs.star";
			Node node(outputname + fn_out, LABEL_IMPORT_MICS);
			outputNodes.push_back(node);
			command += " --do_micrographs ";
		}

		FileName optics_group = joboptions["optics_group_name"].getString();
		if (optics_group == "")
		{
			error_message = "ERROR: please specify an optics group name.";
			return false;
		}

		if (!optics_group.validateCharactersStrict(true)) // true means: do_allow_double_dollar (for scheduler)
		{
			error_message = "ERROR: an optics group name may contain only numbers, alphabets and hyphen(-).";
			return false;
		}

		command += " --optics_group_name \"" + optics_group + "\"";
		if (joboptions["fn_mtf"].getString().length() > 0)
		{
			command += " --optics_group_mtf " + joboptions["fn_mtf"].getString();
		}
		command += " --angpix " + joboptions["angpix"].getString();
		command += " --kV " + joboptions["kV"].getString();
		command += " --Cs " + joboptions["Cs"].getString();
		command += " --Q0 " + joboptions["Q0"].getString();
		command += " --beamtilt_x " + joboptions["beamtilt_x"].getString();
		command += " --beamtilt_y " + joboptions["beamtilt_y"].getString();

	}
	else if (do_other)
	{
		label += ".other";

		fn_in = joboptions["fn_in_other"].getString();
		std::string node_type = joboptions["node_type"].getString();
		if (node_type == "Particle coordinates (*.box, *_pick.star)")
		{
			// Make a suffix file, which contains the actual suffix as a suffix
			// Get the coordinate-file suffix
			fn_out = "coords_suffix" + fn_in.afterLastOf("*");
			Node node(outputname + fn_out, LABEL_IMPORT_COORDS);
			outputNodes.push_back(node);
			command += " --do_coordinates ";
		}
		else
		{
			fn_out = "/" + fn_in;
			fn_out = fn_out.afterLastOf("/");

			std::string mynodetype;
			if (node_type == "Particles STAR file (.star)")
				mynodetype = LABEL_IMPORT_PARTS;
			else if (node_type == "CryoSPARC .cs file (.cs)")
			{
				mynodetype = LABEL_IMPORT_PARTS;
				fn_out = fn_out.withoutExtension() + ".star";
			}
			else if (node_type == "Multiple (2D or 3D) references (.star or .mrcs)")
				mynodetype = LABEL_IMPORT_2DIMG;
			else if (node_type == "3D reference (.mrc)")
				mynodetype = LABEL_IMPORT_MAP;
			else if (node_type == "3D mask (.mrc)")
				mynodetype = LABEL_IMPORT_MASK;
			else if (node_type == "Micrographs STAR file (.star)")
				mynodetype = LABEL_IMPORT_MICS;
			else if (node_type == "Unfiltered half-map (unfil.mrc)")
				mynodetype = LABEL_IMPORT_HALFMAP;
			else
			{
				error_message = "Unrecognized menu option for node_type = " + node_type;
				return false;
			}

			Node node(outputname + fn_out, mynodetype);
			outputNodes.push_back(node);

			// Also get the other half-map
			if (mynodetype == LABEL_HALFMAP_CPIPE)
			{
				FileName fn_inb = "/" + fn_in;
				size_t pos = fn_inb.find("half1");
				if (pos != std::string::npos)
				{
					fn_inb.replace(pos, 5, "half2");
				}
				else
				{
					pos = fn_inb.find("half2");
					if (pos != std::string::npos)
					{
						fn_inb.replace(pos, 5, "half1");
					}
				}
				fn_inb = fn_inb.afterLastOf("/");
				Node node2(outputname + fn_inb, mynodetype);
				outputNodes.push_back(node2);
				command += " --do_halfmaps";
			}
			else if (mynodetype == LABEL_PARTS_CPIPE)
			{
				if (node_type == "CryoSPARC .cs file (.cs)")
				{
					command += " --do_cryosparc";
				}
				else
				{
					command += " --do_particles";
					FileName optics_group = joboptions["optics_group_particles"].getString();
					if (optics_group != "")
					{
						if (!optics_group.validateCharactersStrict())
						{
							error_message = "ERROR: an optics group name may contain only numbers, alphabets and hyphen(-).";
							return false;
						}
						command += " --particles_optics_group_name \"" + optics_group + "\"";
					}
				}
			}
			else
			{
				command += " --do_other";
			}
		}
	}

	// Now finish the command call to relion_import program, which does the actual copying
	command += " --i \"" + fn_in + "\"";
	command += " --odir " + outputname;
	command += " --ofile " + fn_out;

	if (is_continue)
		command += " --continue ";

    // Other arguments
	command += " " + joboptions["other_args"].getString();

	commands.push_back(command);

	return prepareFinalCommand(outputname, commands, final_command, do_makedir, error_message);
}

void RelionJob::initialiseMotioncorrJob()
{
	hidden_name = ".gui_motioncorr";

	if (is_tomo)
	{
		joboptions["input_star_mics"] = JobOption("Input tilt series: ", LABEL_TOMOGRAMS_CPIPE, 1, "", "Tilt series STAR file (*.star)", "Input global tilt series star file");
	}
	else
	{
		joboptions["input_star_mics"] = JobOption("Input movies STAR file:", LABEL_MOVIES_CPIPE, 1, "", "STAR files (*.star)", "A STAR file with all micrographs to run MOTIONCORR on");
	}
	if (!is_tomo) joboptions["first_frame_sum"] = JobOption("First frame for corrected sum:", 1, 1, 32, 1, "First frame to use in corrected average (starts counting at 1). ");
	if (!is_tomo) joboptions["last_frame_sum"] = JobOption("Last frame for corrected sum:", -1, 0, 32, 1, "Last frame to use in corrected average. Values equal to or smaller than 0 mean 'use all frames'.");
	joboptions["eer_grouping"] = JobOption("EER fractionation:", 32, 1, 100, 1, "The number of hardware frames to group into one fraction. This option is relevant only for Falcon4 movies in the EER format. Note that all 'frames' in the GUI (e.g. first and last frame for corrected sum, dose per frame) refer to fractions, not raw detector frames. See https://www3.mrc-lmb.cam.ac.uk/relion/index.php/Image_compression#Falcon4_EER for detailed guidance on EER processing.");
	joboptions["do_float16"] = JobOption("Write output in float16?", true ,"If set to Yes, RelionCor2 will write output images in float16 MRC format. This will save a factor of two in disk space compared to the default of writing in float32. Note that RELION and CCPEM will read float16 images, but other programs may not (yet) do so. For example, Gctf will not work with float16 images. Also note that this option does not work with UCSF MotionCor2. For CTF estimation, use CTFFIND-4.1 with pre-calculated power spectra (activate the 'Save sum of power spectra' option).");
	if (!is_tomo)
	{
		// Default from RELION_VIRTUAL_MOVIE_AVERAGES, as relion_run_motioncorr reads it
		const vmovies::Mode m = vmovies::mode();
		joboptions["movie_averages"] = JobOption("Movie averages:", job_movie_average_options,
			(m == vmovies::VIRTUAL) ? 2 : (m == vmovies::REAL) ? 1 : 0,
			"How the motion-corrected micrographs are stored (RELION's own implementation only). "
			"Real (legacy): as before. Real, regenerable: real files, made so that they can be regenerated bit for bit "
			"from the movies later, e.g. to replace them by descriptors with Project > Virtualize. "
			"Virtual: a small descriptor under each micrograph's name; the micrograph is computed from its movie "
			"when a program reads it, and kept in a disposable cache (Cache/virtual_movie_averages). "
			"Virtual micrographs need their movies, and CTFFIND must then use the power spectra from this job. "
			"The default comes from the environment variable RELION_VIRTUAL_MOVIE_AVERAGES (1 or real).");
	}
	if (is_tomo)
	{
	joboptions["do_even_odd_split"] = JobOption("Save images for denoising?", false ,"If set to Yes, MotionCor2 will write output images summed from both the even frames of the input movie and the odd frames of the input movie. This generates two versions of the same movie which essential if you wish to carry out denoising later. If you are unsure whether you will need denoising later, it is best to select Yes, but be aware this option increases the processing time for MotionCor. At the moment, this is only available in Shawn Zheng's MotionCor2 (>=v1.3.0)  and therefore do_float_16 must equal false too.");
	}

	// Motioncor2
	char *default_location = getenv ("RELION_MOTIONCOR2_EXECUTABLE");
	char default_motioncor2[] = DEFAULTMOTIONCOR2LOCATION;
	if (default_location == NULL)
	{
		default_location = default_motioncor2;
	}

	// Common arguments RELION and UCSF implementation
	joboptions["bfactor"] = JobOption("Bfactor:", 150, 0, 1500, 50, "The B-factor that will be applied to the micrographs.");
	joboptions["patch_x"] = JobOption("Number of patches X:", std::string("1"), "Number of patches (in X and Y direction) to apply motioncor2.");
	joboptions["patch_y"] = JobOption("Number of patches Y:", std::string("1"), "Number of patches (in X and Y direction) to apply motioncor2.");
	joboptions["group_frames"] = JobOption("Group frames:", 1, 1, 5, 1, "Average together this many frames before calculating the beam-induced shifts.");
	joboptions["bin_factor"] = JobOption("Binning factor:", 1, 1, 2, 1, "Bin the micrographs this much by a windowing operation in the Fourier Tranform. Binning at this level is hard to un-do later on, but may be useful to down-scale super-resolution images. Float-values may be used. Do make sure though that the resulting micrograph size is even.");
	joboptions["fn_gain_ref"] = JobOption("Gain-reference image:", "", "*.{mrc,gain}", ".", "Location of the gain-reference file to be applied to the input micrographs. Leave this empty if the movies are already gain-corrected.");
	joboptions["gain_rot"] = JobOption("Gain rotation:", job_gain_rotation_options, 0, "Rotate the gain reference by this number times 90 degrees clockwise in relion_display. This is the same as -RotGain in MotionCor2. Note that MotionCor2 uses a different convention for rotation so it says 'counter-clockwise'. Valid values are 0, 1, 2 and 3.");
	joboptions["gain_flip"] = JobOption("Gain flip:", job_gain_flip_options, 0, "Flip the gain reference after rotation. This is the same as -FlipGain in MotionCor2. 0 means do nothing, 1 means flip Y (upside down) and 2 means flip X (left to right).");

	// UCSF-wrapper
	joboptions["do_own_motioncor"] = JobOption("Use RELION's own implementation?", true ,"If set to Yes, use RELION's own implementation of a MotionCor2-like algorithm by Takanori Nakane. Otherwise, wrap to the UCSF implementation. Note that Takanori's program only runs on CPUs but uses multiple threads, while the UCSF-implementation needs a GPU but uses only one CPU thread. Takanori's implementation is most efficient when the number of frames is divisible by the number of threads (e.g. 12 or 18 threads per MPI process for 36 frames). On some machines, setting the OMP_PROC_BIND environmental variable to TRUE accelerates the program.\n\
When running on 4k x 4k movies and using 6 to 12 threads, the speeds should be similar. Note that Takanori's program uses the same model as the UCSF program and gives results that are almost identical.\n\
Whichever program you use, 'Motion Refinement' is highly recommended to get the most of your dataset.");
	joboptions["fn_motioncor2_exe"] = JobOption("MOTIONCOR2 executable:", std::string(default_location), "*.*", ".", "Location of the MOTIONCOR2 executable. You can control the default of this field by setting environment variable RELION_MOTIONCOR2_EXECUTABLE, or by editing the first few lines in src/gui_jobwindow.h and recompile the code.");
#ifdef RELION_USE_FINUFFT
	{
		const char *v = getenv("RELION_MOTIONCORR_INTERP");
		joboptions["do_nufft_local"] = JobOption("Exact local shifts (NUFFT)?", v != NULL && std::string(v) == "nufft",
			"RELION's own implementation only. If set to Yes, the local (patch) motion is applied exactly, by evaluating each frame's Fourier series "
			"at the shifted positions, instead of by bilinear interpolation, which damps the signal near Nyquist. "
			"It keeps about 5% more signal-to-noise at 0.7 Nyquist and 15-20% near Nyquist, which matters only for data that reach close to "
			"the micrographs' Nyquist before Bayesian polishing; it adds several seconds per micrograph. "
			"The default comes from the environment variable RELION_MOTIONCORR_INTERP (nufft).");
	}
#endif
	joboptions["fn_defect"] = JobOption("Defect file:", "", "*", ".", "Location of a UCSF MotionCor2-style defect text file or a defect map that describe the defect pixels on the detector. Each line of a defect text file should contain four numbers specifying x, y, width and height of a defect region. A defect map is an image (MRC or TIFF), where 0 means good and 1 means bad pixels. The coordinate system is the same as the input movie before application of binning, rotation and/or flipping.\nNote that the format of the defect text is DIFFERENT from the defect text produced by SerialEM! One can convert a SerialEM-style defect file into a defect map using IMOD utilities e.g. \"clip defect -D defect.txt -f tif movie.mrc defect_map.tif\". See explanations in the SerialEM manual.\n\nLeave empty if you don't have any defects, or don't want to correct for defects on your detector.");
	joboptions["gpu_ids"] = JobOption("Which GPUs to use:", std::string("0"), "Provide a list of which GPUs (0,1,2,3, etc) to use. MPI-processes are separated by ':'. For example, to place one rank on device 0 and one rank on device 1, provide '0:1'.\n\
Note that multiple MotionCor2 processes should not share a GPU; otherwise, it can lead to crash or broken outputs (e.g. black images) .");
    joboptions["other_motioncor2_args"] = JobOption("Other MOTIONCOR2 arguments", std::string(""), "Additional arguments that need to be passed to MOTIONCOR2.");

	// Dose-weight
	if (!is_tomo) joboptions["do_dose_weighting"] = JobOption("Do dose-weighting?", true ,"If set to Yes, the averaged micrographs will be dose-weighted.");
	if (!is_tomo) joboptions["do_save_noDW"] = JobOption("Save non-dose weighted as well?", false, "Aligned but non-dose weighted images are sometimes useful in CTF estimation, although there is no difference in most cases. Whichever the choice, CTF refinement job is always done on dose-weighted particles.");
	if (!is_tomo) joboptions["dose_per_frame"] = JobOption("Dose per frame (e/A2):", 1, 0, 5, 0.2, "Dose per movie frame (in electrons per squared Angstrom).");
	if (!is_tomo) joboptions["pre_exposure"] = JobOption("Pre-exposure (e/A2):", 0, 0, 5, 0.5, "Pre-exposure dose (in electrons per squared Angstrom).");

	joboptions["do_save_ps"] = JobOption("Save sum of power spectra?", true, "Sum of non-dose weighted power spectra provides better signal for CTF estimation. The power spectra can be used by CTFFIND4 but not by GCTF. This option is not available for UCSF MotionCor2. You must use this option when writing in float16.");
	if (!is_tomo) joboptions["group_for_ps"] = JobOption("Sum power spectra every e/A2:", 4, 0, 10, 0.5, "McMullan et al (Ultramicroscopy, 2015) suggest summing power spectra every 4.0 e/A2 gives optimal Thon rings");
	else {
		joboptions["group_for_ps"] = JobOption("Sum power spectra every n frames:", 4, 0, 10, 0.5, "McMullan et al (Ultramicroscopy, 2015) suggest summing power spectra every 4.0 e/A2 gives optimal Thon rings");
	}
}

bool RelionJob::getCommandsMotioncorrJob(std::string &outputname, std::vector<std::string> &commands,
		std::string &final_command, bool do_makedir, int job_counter, std::string &error_message)
{
	commands.clear();
	initialisePipeline(outputname, job_counter);

	std::string command;
	if (joboptions["nr_mpi"].getNumber(error_message) > 1)
		command="`which relion_run_motioncorr_mpi`";
	else
		command="`which relion_run_motioncorr`";
	if (error_message != "") return false;

	// I/O
	if (joboptions["input_star_mics"].getString() == "")
	{
		error_message = "ERROR: empty field for input STAR file...";
		return false;
	}
	command += " --i " + joboptions["input_star_mics"].getString();
	Node node(joboptions["input_star_mics"].getString(), joboptions["input_star_mics"].node_type);
	inputNodes.push_back(node);

	command += " --o " + outputname;
	outputName = outputname;
	if (is_tomo)
	{
		Node node2(outputname + "corrected_tilt_series.star", LABEL_MOCORR_TOMOGRAMS);
		outputNodes.push_back(node2);
	}
	else
	{
		Node node2(outputname + "corrected_micrographs.star", LABEL_MOCORR_MICS);
		outputNodes.push_back(node2);
	}
	Node node4(outputname + "logfile.pdf", LABEL_MOCORR_LOG);
	outputNodes.push_back(node4);

	if (!is_tomo) command += " --first_frame_sum " + joboptions["first_frame_sum"].getString();
	if (!is_tomo) command += " --last_frame_sum " + joboptions["last_frame_sum"].getString();

	if (is_tomo && joboptions["do_even_odd_split"].getBoolean())
	{
		command += " --even_odd_split ";
	}
	
	// Always explicit, so the job does what its GUI box shows whatever
	// RELION_VIRTUAL_MOVIE_AVERAGES says where it runs
	if (!is_tomo && joboptions.find("movie_averages") != joboptions.end())
	{
		int choice = -1;
		for (size_t i = 0; i < job_movie_average_options.size(); i++)
			if (joboptions["movie_averages"].getString() == job_movie_average_options[i]) choice = (int)i;
		if (choice < 0)
		{
			error_message = "ERROR: unknown choice for Movie averages: " + joboptions["movie_averages"].getString();
			return false;
		}
		if (choice > 0 && !joboptions["do_own_motioncor"].getBoolean())
		{
			error_message = "ERROR: regenerable or virtual movie averages need RELION's own implementation of motion correction.";
			return false;
		}
		if (choice == 2 && !joboptions["do_save_ps"].getBoolean())
		{
			error_message = "ERROR: virtual movie averages hold no pixels CTFFIND can read: save the sum of power spectra, and use them in CtfFind.";
			return false;
		}
		command += std::string(" --movie_averages ") + job_movie_average_flags[choice];
	}

	if (joboptions["do_own_motioncor"].getBoolean())
	{
		label += ".own";

		command += " --use_own ";
		command += " --j " + joboptions["nr_threads"].getString();
#ifdef RELION_USE_FINUFFT
		// always explicit, so the job does what the box shows whatever RELION_MOTIONCORR_INTERP says where it runs
		command += std::string(" --local_interpolation ") + (joboptions["do_nufft_local"].getBoolean() ? "nufft" : "linear");
#endif
		if (joboptions["do_float16"].getBoolean())
		{
			if (!joboptions["do_save_ps"].getBoolean())
			{
				error_message = "When writing to float16, you have to write power spectra for CTFFIND-4.1.";
				return false;
			}

			command +=" --float16";
		}
	}
	else
	{
		label += ".motioncor2";

		command += " --use_motioncor2 ";
#ifdef RELION_USE_FINUFFT
		if (joboptions["do_nufft_local"].getBoolean())
		{
			error_message = "ERROR: exact local shifts (NUFFT) need RELION's own implementation of motion correction.";
			return false;
		}
#endif
		command += " --motioncor2_exe " + joboptions["fn_motioncor2_exe"].getString();

		if (joboptions["do_float16"].getBoolean())
		{
			error_message = "ERROR: MotionCor2 cannot write float16 files.";
			return false;
		}

		if ((joboptions["other_motioncor2_args"].getString()).length() > 0)
			command += " --other_motioncor2_args \" " + joboptions["other_motioncor2_args"].getString() + " \"";

		// Which GPUs to use?
		command += " --gpu \"" + joboptions["gpu_ids"].getString() + "\"";
	}

	if ((joboptions["fn_defect"].getString()).length() > 0)
		command += " --defect_file " + joboptions["fn_defect"].getString();

	command += " --bin_factor " + joboptions["bin_factor"].getString();
	command += " --bfactor " + joboptions["bfactor"].getString();
	if (!is_tomo) command += " --dose_per_frame " + joboptions["dose_per_frame"].getString();
	if (!is_tomo) command += " --preexposure " + joboptions["pre_exposure"].getString();
	command += " --patch_x " + joboptions["patch_x"].getString();
	command += " --patch_y " + joboptions["patch_y"].getString();
	command += " --eer_grouping " + joboptions["eer_grouping"].getString();

	if (joboptions["group_frames"].getNumber(error_message) > 1.)
		command += " --group_frames " + joboptions["group_frames"].getString();
	if (error_message != "") return false;

	if ((joboptions["fn_gain_ref"].getString()).length() > 0)
	{

		int gain_rot = -1, gain_flip = -1;
		for (int i = 0; i <= 3; i++)
		{
			if (strcmp((joboptions["gain_rot"].getString()).c_str(), job_gain_rotation_options[i].c_str()) == 0)
			{
				gain_rot = i;
				break;
			}
		}

		for (int i = 0; i <= 2; i++)
		{
			if (strcmp((joboptions["gain_flip"].getString()).c_str(), job_gain_flip_options[i].c_str()) == 0)
			{
				gain_flip = i;
				break;
			}
		}

		if (gain_rot == -1 || gain_flip == -1)
			REPORT_ERROR("Illegal gain_rot and/or gain_flip.");

		command += " --gainref " + joboptions["fn_gain_ref"].getString();
		command += " --gain_rot " + integerToString(gain_rot);
		command += " --gain_flip " + integerToString(gain_flip);
	}

	if (!is_tomo && joboptions["do_dose_weighting"].getBoolean())
	{
		command += " --dose_weighting ";
		if (joboptions["do_save_noDW"].getBoolean())
		{
			command += " --save_noDW ";
		}
	}

	if (joboptions["do_save_ps"].getBoolean())
	{
		if (!joboptions["do_own_motioncor"].getBoolean())
		{
			error_message = "'Save sum of power spectra' is not available with UCSF MotionCor2.";
			return false;
		}

		float dose_for_ps = joboptions["group_for_ps"].getNumber(error_message);
		if (error_message != "") return false;

		float dose_rate = 1.0;
		if (!is_tomo)
		{
		dose_rate = joboptions["dose_per_frame"].getNumber(error_message);
		}
		if (error_message != "") return false;
		if (dose_rate <= 0)
		{
			error_message = "Please specify the dose rate to calculate the grouping for power spectra.";
			return false;
		}
		if (dose_for_ps <= 0)
		{
			error_message = "Invalid dose for the grouping for power spectra.";
			return false;
		}

		int grouping_for_ps = ROUND(dose_for_ps / dose_rate);
		if (grouping_for_ps == 0)
			grouping_for_ps = 1;

		command += " --grouping_for_ps " + integerToString(grouping_for_ps) + " ";
	}

	if (is_continue)
		command += " --only_do_unfinished ";

	// Other arguments
	command += " " + joboptions["other_args"].getString();

	commands.push_back(command);

	return prepareFinalCommand(outputname, commands, final_command, do_makedir, error_message);
}

void RelionJob::initialiseCtffindJob()
{
	hidden_name = ".gui_ctffind";

	char *default_location;

	if (is_tomo)
	{
		joboptions["input_star_mics"] = JobOption("Input tilt series: ", LABEL_TOMOGRAMS_CPIPE, 1, "", "Tilt series STAR file (*.star)", "Input global tilt series star file.");
	}
	else
	{
		joboptions["input_star_mics"] = JobOption("Input micrographs STAR file:", LABEL_MICS_CPIPE, 1, "", "STAR files (*.star)", "A STAR file with all micrographs to run CTFFIND or Gctf on");
	}

	if (!is_tomo) joboptions["use_noDW"] = JobOption("Use micrograph without dose-weighting?", false, "If set to Yes, the CTF estimation will be done using the micrograph without dose-weighting as in rlnMicrographNameNoDW (_noDW.mrc from MotionCor2). If set to No, the normal rlnMicrographName will be used.");

	joboptions["do_phaseshift"] = JobOption("Estimate phase shifts?", false, "If set to Yes, CTFFIND4 will estimate the phase shift, e.g. as introduced by a Volta phase-plate");
	joboptions["phase_min"] = JobOption("Phase shift (deg) - Min:", std::string("0"), "Minimum, maximum and step size (in degrees) for the search of the phase shift");
	joboptions["phase_max"] = JobOption("Phase shift (deg) - Max:", std::string("180"), "Minimum, maximum and step size (in degrees) for the search of the phase shift");
	joboptions["phase_step"] = JobOption("Phase shift (deg) - Step:", std::string("10"), "Minimum, maximum and step size (in degrees) for the search of the phase shift");

	joboptions["dast"] = JobOption("Amount of astigmatism (A):", 100, 0, 2000, 100,"CTFFIND's dAst parameter, GCTFs -astm parameter");

	joboptions["maxres_hist_limit"] = JobOption("Histogram limit for CTF resolution (A):", 10, 0, 30, 1, "In logfile.pdf, the x-axis of the histogram of rlnCtfMaxResolution only covers micrographs with fits better than this resolution (in A). All worse fits are counted together and plotted as a single grey outlier bar to the right, so that a few failed fits (e.g. at 25 A) do not squeeze the good ones into a couple of bins. Use 0 to plot the full range. This only affects the plot, not the CTF estimation, and can be changed when continuing a job.");

	// CTFFIND options

	// Check for environment variable RELION_CTFFIND_EXECUTABLE
	joboptions["use_given_ps"] = JobOption("Use power spectra from MotionCorr job?", true, "If set to Yes, the CTF estimation will be done using power spectra calculated during motion correction. You must use this option if you used float16 in motion correction.");
	default_location = getenv ("RELION_CTFFIND_EXECUTABLE");
	char default_ctffind[] = DEFAULTCTFFINDLOCATION;
	if (default_location == NULL)
	{
		default_location = default_ctffind;
	}
	joboptions["fn_ctffind_exe"] = JobOption("CTFFIND-4.1 executable:", std::string(default_location), "*", ".", "Location of the CTFFIND (release 4.1 or later) executable. You can control the default of this field by setting environment variable RELION_CTFFIND_EXECUTABLE, or by editing the first few lines in src/gui_jobwindow.h and recompile the code.");
	joboptions["slow_search"] = JobOption("Use exhaustive search?", false, "If set to Yes, CTFFIND4 will use slower but more exhaustive search. This option is recommended for CTFFIND version 4.1.8 and earlier, but probably not necessary for 4.1.10 and later. It is also worth trying this option when astigmatism and/or phase shifts are difficult to fit.");

	joboptions["box"] = JobOption("FFT box size (pix):", 512, 64, 1024, 8, "CTFFIND's Box parameter");
	joboptions["resmin"] = JobOption("Minimum resolution (A):", 30, 10, 200, 10, "CTFFIND's ResMin parameter");
	joboptions["resmax"] = JobOption("Maximum resolution (A):", 5, 1, 20, 1, "CTFFIND's ResMax parameter");
	joboptions["dfmin"] = JobOption("Minimum defocus value (A):", 5000, 0, 25000, 1000, "CTFFIND's dFMin parameter");
	joboptions["dfmax"] = JobOption("Maximum defocus value (A):", 50000, 20000, 100000, 1000, "CTFFIND's dFMax parameter");
	joboptions["dfstep"] = JobOption("Defocus step size (A):", 500, 200, 2000, 100,"CTFFIND's FStep parameter");

    if (is_tomo)
    {
        joboptions["localsearch_nominal_defocus"] = JobOption("Nominal defocus search range (A) ", 10000, 0, 20000, 1000, "If a positive value is given, the defocus search range will be set to +/- this value (in A) around the nominal defocus value from the input STAR file. If a zero or negative value are given, then the overall min-max defocus search ranges above will be used instead.");
        joboptions["exp_factor_dose"] = JobOption("Dose-dependent Thon ring fading (e/A^2) ", 100, 0, 200, 10, "If a positive value is given, then the maximum resolution for CTF estimation is lowerered by exp(dose/this_factor) times the original maximum resolution specified above. Remember that exp(1) ~=2.7, so a value of 100 e/A^2 for this factor will yield 2.7x higher maxres for an accumulated dose of 100 e/A^2; Smaller values will lead to faster decay of the maxres. If zero or a negative value is given, the maximum value specified above will be used for all images.");
    }

	joboptions["ctf_win"] = JobOption("Estimate CTF on window size (pix) ", -1, -16, 4096, 16, "If a positive value is given, a squared window of this size at the center of the micrograph will be used to estimate the CTF. This may be useful to exclude parts of the micrograph that are unsuitable for CTF estimation, e.g. the labels at the edge of phtographic film. \n \n The original micrograph will be used (i.e. this option will be ignored) if a negative value is given.");

}

bool RelionJob::getCommandsCtffindJob(std::string &outputname, std::vector<std::string> &commands,
		std::string &final_command, bool do_makedir, int job_counter, std::string &error_message)
{
	commands.clear();
	initialisePipeline(outputname, job_counter);
	std::string command;

	outputName = outputname;
	if (is_tomo)
	{
		Node node(outputname + "tilt_series_ctf.star", LABEL_CTFFIND_TOMOGRAMS);
		outputNodes.push_back(node);
	}
	else
	{
		Node node(outputname + "micrographs_ctf.star", LABEL_CTFFIND_MICS);
		outputNodes.push_back(node);
	}

	// PDF with histograms of the eigenvalues
	Node node3(outputname + "logfile.pdf", LABEL_CTFFIND_LOG);
	outputNodes.push_back(node3);

	if (joboptions["nr_mpi"].getNumber(error_message) > 1)
		command="`which relion_run_ctffind_mpi`";
	else
		command="`which relion_run_ctffind`";
	if (error_message != "") return false;

	// I/O
	if (joboptions["input_star_mics"].getString() == "")
	{
		error_message = "ERROR: empty field for input STAR file...";
		return false;
	}
	command += " --i " + joboptions["input_star_mics"].getString();
	Node node(joboptions["input_star_mics"].getString(), joboptions["input_star_mics"].node_type);
	inputNodes.push_back(node);

	command += " --o " + outputname;
	command += " --Box " + joboptions["box"].getString();
	command += " --ResMin " + joboptions["resmin"].getString();
	command += " --ResMax " + joboptions["resmax"].getString();
	command += " --dFMin " + joboptions["dfmin"].getString();
	command += " --dFMax " + joboptions["dfmax"].getString();
	command += " --FStep " + joboptions["dfstep"].getString();
	command += " --dAst " + joboptions["dast"].getString();
	command += " --maxres_hist_limit " + joboptions["maxres_hist_limit"].getString();

    if (is_tomo)
    {
        // tomo-specific options
        command += " --localsearch_nominal_defocus " + joboptions["localsearch_nominal_defocus"].getString();
        command += " --exp_factor_dose " +  joboptions["exp_factor_dose"].getString();

        // Tomo-specific output file for display button
        Node node4(outputname + "power_spectra_fits.star", LABEL_CTFFIND_POWER_SPECTRA);
        outputNodes.push_back(node4);

    }
	else
	{
		if (joboptions["use_noDW"].getBoolean())
			command += " --use_noDW ";
	}
	if (joboptions["do_phaseshift"].getBoolean())
	{
		command += " --do_phaseshift ";
		command += " --phase_min " + joboptions["phase_min"].getString();
		command += " --phase_max " + joboptions["phase_max"].getString();
		command += " --phase_step " + joboptions["phase_step"].getString();
	}

    label += ".ctffind4";

    command += " --ctffind_exe " + joboptions["fn_ctffind_exe"].getString();
    command += " --ctfWin " + joboptions["ctf_win"].getString();
    command += " --is_ctffind4 ";
    if (!joboptions["slow_search"].getBoolean())
    {
        command += " --fast_search ";
    }
    if (joboptions["use_given_ps"].getBoolean())
    {
        command += " --use_given_ps ";
    }

	if (is_continue)
		command += " --only_do_unfinished ";

	// Other arguments
	command += " " + joboptions["other_args"].getString();
	commands.push_back(command);

	return prepareFinalCommand(outputname, commands, final_command, do_makedir, error_message);
}

void RelionJob::initialiseManualpickJob()
{
	hidden_name = ".gui_manualpick";

	joboptions["fn_in"] = JobOption("Input micrographs:", LABEL_MICS_CPIPE, 1, "", "Input micrographs (*.{star,mrc})", "Input STAR file (with or without CTF information), OR a unix-type wildcard with all micrographs in MRC format (in this case no CTFs can be used).");

	joboptions["diameter"] = JobOption("Particle diameter (A):", 100, 0, 500, 50, "The diameter of the circle used around picked particles (in Angstroms). Only used for display." );
	joboptions["micscale"] = JobOption("Scale for micrographs:", 0.2, 0.1, 1, 0.05, "The micrographs will be displayed at this relative scale, i.e. a value of 0.5 means that only every second pixel will be displayed." );
	joboptions["sigma_contrast"] = JobOption("Sigma contrast:", 3, 0, 10, 0.5, "The micrographs will be displayed with the black value set to the average of all values MINUS this values times the standard deviation of all values in the micrograph, and the white value will be set \
to the average PLUS this value times the standard deviation. Use zero to set the minimum value in the micrograph to black, and the maximum value to white ");
	joboptions["white_val"] = JobOption("White value:", 0, 0, 512, 16, "Use non-zero values to set the value of the whitest pixel in the micrograph.");
	joboptions["black_val"] = JobOption("Black value:", 0, 0, 512, 16, "Use non-zero values to set the value of the blackest pixel in the micrograph.");

	joboptions["lowpass"] = JobOption("Lowpass filter (A)", 20, 10, 100, 5, "Lowpass filter that will be applied to the micrographs. Give a negative value to skip the lowpass filter.");
	joboptions["highpass"] = JobOption("Highpass filter (A)", -1, 100, 1000, 100, "Highpass filter that will be applied to the micrographs. This may be useful to get rid of background ramps due to uneven ice distributions. Give a negative value to skip the highpass filter. Useful values are often in the range of 200-400 Angstroms.");
	joboptions["angpix"] = JobOption("Pixel size (A)", -1, 0.3, 5, 0.1, "Pixel size in Angstroms. This will be used to calculate the filters and the particle diameter in pixels. If a CTF-containing STAR file is input, then the value given here will be ignored, and the pixel size will be calculated from the values in the STAR file. A negative value can then be given here.");
	joboptions["do_topaz_denoise"] = JobOption("OR: use Topaz denoising?", false, "If set to true, Topaz denoising will be performed instead of lowpass filtering.");

	joboptions["do_startend"] = JobOption("Pick start-end coordinates helices?", false, "If set to true, start and end coordinates are picked subsequently and a line will be drawn between each pair");
	std::vector<std::string> startend_style_opts = {"box", "H-shape", "classic"};
	joboptions["startend_style"] = JobOption("Start-end display style:", startend_style_opts, 0, "How each start-end pair is drawn: \n \
box: a rectangle from start to end, one particle diameter wide; \n \
H-shape: the centre line from start to end, with a bar of one particle diameter across each end; \n \
classic: a circle at the start and at the end, joined by a line.");
    joboptions["do_lines"] = JobOption("Pick helices as lines?", false, "If set to true, lines of coordinates are picked as one drags the mouse");

	joboptions["do_fom_threshold"] = JobOption("Use autopick FOM threshold?", false, "If set to Yes, only particles with rlnAutopickFigureOfMerit values below the threshold below will be extracted.");
	joboptions["minimum_pick_fom"] = JobOption("Minimum autopick FOM: ", 0, -5, 10, 0.1, "The minimum value for the rlnAutopickFigureOfMerit for particles to be extracted.");

	std::vector<std::string> sort_opts = {"none", "CTF resolution", "defocus (high->low)", "defocus (low->high)"};
	joboptions["sort_micrographs_by"] = JobOption("Sort micrographs by", sort_opts, 0, "Select how to sort the micrographs before displaying them.");

	joboptions["do_color"] = JobOption("Blue<>red color particles?", false, "If set to true, then the circles for each particles are coloured from red to blue (or the other way around) for a given metadatalabel. If this metadatalabel is not in the picked coordinates STAR file \
(basically only the rlnAutopickFigureOfMerit or rlnClassNumber) would be useful values there, then you may provide an additional STAR file (e.g. after classification/refinement below. Particles with values -999, or that are not in the additional STAR file will be coloured the default color: green");
	joboptions["color_label"] = JobOption("MetaDataLabel for color:", std::string("rlnAutopickFigureOfMerit"), "The Metadata label of the value to plot from red<>blue. Useful examples might be: \n \
rlnParticleSelectZScore \n rlnClassNumber \n rlnAutopickFigureOfMerit \n rlnAngleTilt \n rlnLogLikeliContribution \n rlnMaxValueProbDistribution \n rlnNrOfSignificantSamples\n");
	joboptions["fn_color"] = JobOption("STAR file with color label: ", "", "STAR file (*.star)", ".", "The program will figure out which particles in this STAR file are on the current micrograph and color their circles according to the value in the corresponding column. \
Particles that are not in this STAR file, but present in the picked coordinates file will be colored green. If this field is left empty, then the color label (e.g. rlnAutopickFigureOfMerit) should be present in the coordinates STAR file.");
	joboptions["blue_value"] = JobOption("Blue value: ", 0., 0., 4., 0.1, "The value of this entry will be blue. There will be a linear scale from blue to red, according to this value and the one given below.");
	joboptions["red_value"] = JobOption("Red value: ", 2., 0., 4., 0.1, "The value of this entry will be red. There will be a linear scale from blue to red, according to this value and the one given above.");

	joboptions["nr_preload"] = JobOption("Micrographs to preload:", 3, 0, 10, 1, "While you pick on one micrograph, this many of the following ones are read, filtered and scaled in the background, so that the next one (X) opens at once. \
The one before is kept as well, for going back (Z). Each takes the memory of one displayed micrograph. Use 0 to load each micrograph only when it is opened.");
	joboptions["nr_load_threads"] = JobOption("Loading threads:", 2, 1, 8, 1, "How many of the preloaded micrographs are loaded at the same time. A virtual micrograph that is not in the cache yet is built from its movie by the thread that loads it, \
which takes the memory of a motion correction; more threads keep up with faster picking, at the cost of memory. The CPU cores are shared out among these threads and the builders below.");
	joboptions["nr_vmovie_builders"] = JobOption("Virtual micrograph builders:", 2, 0, 8, 1, "Only for virtual micrographs (movie averages that are built from the movies when read), when their cache is on. \
This many are built into the cache at once in the background, further ahead than the preloaded ones, so that they only need to be read when their turn comes. Fewer builders run if the memory is short. Use 0 to build none in the background.");
	joboptions["nr_prebuild"] = JobOption("Prebuild virtual micrographs:", 0, 0, 200, 10, "Only for virtual micrographs, when their cache is on. When the picker starts, this many virtual micrographs, from the one where you left off \
(the one opened last) onwards, are built into the cache in the background by the builders above, while you start picking. Those already in the cache are skipped. Use 0 to build only those just ahead of the one you view.");
}

std::string RelionJob::getManualpickLoadingArguments()
{
	// Settings saved before these options existed lack them: the program's defaults hold
	std::string args;
	if (joboptions.count("nr_preload"))
		args += " --preload " + joboptions["nr_preload"].getString();
	if (joboptions.count("nr_load_threads"))
		args += " --load_threads " + joboptions["nr_load_threads"].getString();
	if (joboptions.count("nr_vmovie_builders"))
		args += " --vmovie_builders " + joboptions["nr_vmovie_builders"].getString();
	std::string error_message;
	if (joboptions.count("nr_prebuild") && joboptions["nr_prebuild"].getNumber(error_message) > 0. && error_message == "")
		args += " --prebuild " + joboptions["nr_prebuild"].getString();
	return args;
}

bool RelionJob::getCommandsManualpickJob(std::string &outputname, std::vector<std::string> &commands,
		std::string &final_command, bool do_makedir, int job_counter, std::string &error_message)
{
	commands.clear();
	initialisePipeline(outputname, job_counter);
	std::string command;

	command="`which relion_manualpick`";

	if (joboptions["fn_in"].getString() == "")
	{
		error_message = "ERROR: empty field for input STAR file...";
		return false;
	}

	command += " --i " + joboptions["fn_in"].getString();
	Node node(joboptions["fn_in"].getString(), joboptions["fn_in"].node_type);
	inputNodes.push_back(node);

	command += " --odir " + outputname;
	command += " --pickname manualpick";

	// Allow saving, and always save default selection file upon launching the program
	FileName fn_outstar = outputname + "micrographs_selected.star";
	Node node3(fn_outstar, LABEL_MANPICK_MICS);
	outputNodes.push_back(node3);
	command += " --allow_save --fast_save --selection " + fn_outstar;

	command += " --scale " + joboptions["micscale"].getString();
	command += " --sigma_contrast " + joboptions["sigma_contrast"].getString();
	command += " --black " + joboptions["black_val"].getString();
	command += " --white " + joboptions["white_val"].getString();

	if (joboptions["do_topaz_denoise"].getBoolean())
	{
		command += " --topaz_denoise";
	}
	else
	{
		if (joboptions["lowpass"].getNumber(error_message) > 0.)
			command += " --lowpass " + joboptions["lowpass"].getString();
		if (error_message != "") return false;

		if (joboptions["highpass"].getNumber(error_message) > 0.)
			command += " --highpass " + joboptions["highpass"].getString();
		if (error_message != "") return false;

		if (joboptions["angpix"].getNumber(error_message) > 0.)
			command += " --angpix " + joboptions["angpix"].getString();
		if (error_message != "") return false;
	}

	if (joboptions["do_fom_threshold"].getBoolean())
	{
		command += " --minimum_pick_fom " + joboptions["minimum_pick_fom"].getString();
	}

	std::string sort_mode = joboptions["sort_micrographs_by"].getString();
	if (sort_mode == "CTF resolution")
		command += " --sort_by_ctf_res";
	else if (sort_mode == "defocus (high->low)")
		command += " --sort_by_defocus_high_low";
	else if (sort_mode == "defocus (low->high)")
		command += " --sort_by_defocus_low_high";

	command += " --particle_diameter " + joboptions["diameter"].getString();
	command += getManualpickLoadingArguments();

	if (joboptions["do_startend"].getBoolean() || joboptions["do_lines"].getBoolean())
	{
		label += ".helical";

		if (joboptions["do_lines"].getBoolean()) command += " --pick_lines ";
        else command += " --pick_start_end --startend_style " + joboptions["startend_style"].getString();

		// new version: no longer save coords_suffix nodetype, but 2-column list of micrographs and coordinate files
		Node node2(outputname + "manualpick.star", LABEL_MANPICK_COORDS_HELIX);
		outputNodes.push_back(node2);
	}

	else
	{
		// new version: no longer save coords_suffix nodetype, but 2-column list of micrographs and coordinate files
		Node node2(outputname + "manualpick.star", LABEL_MANPICK_COORDS);
		outputNodes.push_back(node2);
	}

	if (joboptions["do_color"].getBoolean())
	{
		command += " --color_label " + joboptions["color_label"].getString();
		command += " --blue " + joboptions["blue_value"].getString();
		command += " --red " + joboptions["red_value"].getString();
		if (joboptions["fn_color"].getString().length() > 0)
			command += " --color_star " + joboptions["fn_color"].getString();
	}

	// Other arguments for extraction
	command += " " + joboptions["other_args"].getString();

	commands.push_back(command);

	return prepareFinalCommand(outputname, commands, final_command, do_makedir, error_message);
}

void RelionJob::initialiseAutopickJob()
{
	hidden_name = ".gui_autopick";

	joboptions["fn_input_autopick"] = JobOption("Input micrographs for autopick:", LABEL_MICS_CPIPE, 1, "", "Input micrographs (*.{star})", "Input STAR file (preferably with CTF information) with all micrographs to pick from.");
	joboptions["angpix"] = JobOption("Pixel size in micrographs (A)", -1, 0.3, 5, 0.1, "Pixel size in Angstroms. If a CTF-containing STAR file is input, then the value given here will be ignored, and the pixel size will be calculated from the values in the STAR file. A negative value can then be given here.");
	joboptions["continue_manual"] = JobOption("OR: continue manually?", false, "If set to Yes, an Autopick job can be continued as a manualpick job, so that incorrect picks can be corrected interactively.");

	joboptions["do_log"] = JobOption("OR: use Laplacian-of-Gaussian?", false, "If set to Yes, a Laplacian-of-Gaussian blob detection will be used (you can then leave the 'References' field empty. The preferred way to autopick is by setting this to no and providing references that were generated by 2D classification from this data set in RELION. The Laplacian-of-Gaussian method may be useful to kickstart a new data set. Please note that some options in the autopick tab are ignored in this method. See help messages of each option for details.");
	joboptions["log_diam_min"] = JobOption("Min. diameter for LoG filter (A)", 200, 50, 500, 10, "The smallest allowed diameter for the blob-detection algorithm. This should correspond to the smallest size of your particles in Angstroms.");
	joboptions["log_diam_max"] = JobOption("Max. diameter for LoG filter (A)", 250, 50, 500, 10, "The largest allowed diameter for the blob-detection algorithm. This should correspond to the largest size of your particles in Angstroms.");
	joboptions["log_invert"] = JobOption("Are the particles white?", false, "Set this option to No if the particles are black, and to Yes if the particles are white.");
	joboptions["log_maxres"] = JobOption("Maximum resolution to consider (A)", 20, 10, 100, 5, "The Laplacian-of-Gaussian filter will be applied to downscaled micrographs with the corresponding size. Give a negative value to skip downscaling.");
	joboptions["log_adjust_thr"] = JobOption("Adjust default threshold (stddev):", 0, -1., 1., 0.05, "Use this to pick more (negative number -> lower threshold) or less (positive number -> higher threshold) particles compared to the default setting. The threshold is moved this many standard deviations away from the average.");
	joboptions["log_upper_thr"] = JobOption("Upper threshold (stddev):", 999., 0., 10., 0.5, "Use this to discard picks with LoG thresholds that are this many standard deviations above the average, e.g. to avoid high contrast contamination like ice and ethane droplets. Good values depend on the contrast of micrographs and need to be interactively explored; for low contrast micrographs, values of ~ 1.5 may be reasonable, but the same value will be too low for high-contrast micrographs.");

	joboptions["do_topaz"] = JobOption("OR: use Topaz?", false, "If set to Yes, topaz will be used for autopicking. Run 2 separate jobs from the Topaz tab: one for training the model and for the actual picking.");
	joboptions["do_topaz_train"] = JobOption("Perform topaz training?", false, "Set this option to Yes if you want to train a topaz model.");
	joboptions["topaz_train_picks"] = JobOption("Input picked coordinates for training:", LABEL_COORDS_CPIPE, 1, "", "Input micrographs (*.{star})", "Input STAR file (preferably with CTF information) with all micrographs to pick from.");
	joboptions["do_topaz_train_parts"] = JobOption("OR train on a set of particles? ", false, "If set to Yes, the input Coordinates above will be ignored. Instead, one uses a _data.star file from a previous 2D or 3D refinement or selection to use those particle positions for training.");
	joboptions["topaz_train_parts"] = JobOption("Particles STAR file for training: ", LABEL_PARTS_CPIPE, 1, "", "Input STAR file (*.{star})", "Filename of the STAR file with the particle coordinates to be used for training, e.g. from a previous 2D or 3D classification or selection.");
	joboptions["do_topaz_pick"] = JobOption("Perform topaz picking?", false, "Set this option to Yes if you want to use a topaz model for autopicking.");
    joboptions["topaz_particle_diameter"] = JobOption("Particle diameter (A) ", -1, 0, 2000, 20, "Diameter of the particle (to be used to infer topaz downscale factor and particle radius)");
	joboptions["topaz_nr_particles"] = JobOption("Nr of particles per micrograph: ", -1, 0, 2000, 20, "Expected average number of particles per micrograph");
	joboptions["topaz_model"] = JobOption("Trained topaz model: ", "", "SAV Files (*.sav)", ".", "Trained topaz model for topaz-based picking. Use on job for training and a next job for picking. Leave this empty to use the default (general) model.");
	joboptions["fn_topaz_exe"]= JobOption("Topaz executable:", std::string("relion_python_topaz"), "Executable for running topaz. The default relion_python_topaz gets installed automatically through conda in a typical relion install. Only change this if this executable gives you problems.");
    joboptions["do_topaz_filaments"] = JobOption("Pick filaments?", false, "If set to Yes, this option will activate the -f option in our modified version of topaz that can pick filaments, as described in Lovestam & Scheres, Faraday Discussions 2022");
    joboptions["topaz_filament_threshold"] = JobOption("Threshold:", std::string("-5"),  "This sets the filament picking threshold and the length of the Hough transform, as described in Lovestam & Scheres, Faraday Discussions 2022. Useful values in our work on recombinant tau for the threshold range from −4 to −7. We typically do not change the default length of the Hough transform, which is set to be equal to the particle diameter when a negative value is given here. You can provide the additional option -fp to display images of intermediate steps of the algorithm to tune difficult cases.");
    joboptions["topaz_hough_length"] = JobOption("Hough length (A):", std::string("-1"), "This sets the filament picking threshold and the length of the Hough transform, as described in Lovestam & Scheres, Faraday Discussions 2022. Useful values in our work on recombinant tau for the threshold range from −4 to −7. We typically do not change the default length of the Hough transform, which is set to be equal to the particle diameter when a negative value is given here. You can provide the additional option -fp to display images of intermediate steps of the algorithm to tune difficult cases.");
	joboptions["topaz_other_args"]= JobOption("Additional topaz arguments:", std::string(""), "These additional arguments will be passed onto all topaz programs.");

	joboptions["do_refs"] = JobOption("Use reference-based template-matching?", false, "If set to Yes, 2D or 3D references, as defined on the References tab will be used for autopicking.");
	joboptions["fn_refs_autopick"] = JobOption("2D references:", LABEL_2DIMGS_CPIPE, 1, "", "Input references (*.{star,mrcs})", "Input STAR file or MRC stack with the 2D references to be used for picking. Note that the absolute greyscale needs to be correct, so only use images created by RELION itself, e.g. by 2D class averaging or projecting a RELION reconstruction.");
	joboptions["do_ref3d"]= JobOption("OR: provide a 3D reference?", false, "Set this option to Yes if you want to provide a 3D map, which will be projected into multiple directions to generate 2D references.");
	joboptions["fn_ref3d_autopick"] = JobOption("3D reference:", LABEL_MAP_CPIPE, 1, "", "Input reference (*.{mrc})", "Input MRC file with the 3D reference maps, from which 2D references will be made by projection. Note that the absolute greyscale needs to be correct, so only use maps created by RELION itself from this data set.");
	joboptions["ref3d_symmetry"] = JobOption("Symmetry:", std::string("C1"), "Symmetry point group of the 3D reference. Only projections in the asymmetric part of the sphere will be generated.");
	joboptions["ref3d_sampling"] = JobOption("3D angular sampling:", job_sampling_options, 0, "There are only a few discrete \
angular samplings possible because we use the HealPix library to generate the sampling of the first two Euler angles on the sphere. \
The samplings are approximate numbers and vary slightly over the sphere.\n\n For autopicking, 30 degrees is usually fine enough, but for highly symmetrical objects one may need to go finer to adequately sample the asymmetric part of the sphere.");

	joboptions["lowpass"] = JobOption("Lowpass filter references (A)", 20, 10, 100, 5, "Lowpass filter that will be applied to the references before template matching. Do NOT use very high-resolution templates to search your micrographs. The signal will be too weak at high resolution anyway, and you may find Einstein from noise.... Give a negative value to skip the lowpass filter.");
	joboptions["highpass"] = JobOption("Highpass filter (A)", -1, 100, 1000, 100, "Highpass filter that will be applied to the micrographs. This may be useful to get rid of background ramps due to uneven ice distributions. Give a negative value to skip the highpass filter.  Useful values are often in the range of 200-400 Angstroms.");
	joboptions["angpix_ref"] = JobOption("Pixel size in references (A)", -1, 0.3, 5, 0.1, "Pixel size in Angstroms for the provided reference images. This will be used to calculate the filters and the particle diameter in pixels. If a negative value is given here, the pixel size in the references will be assumed to be the same as the one in the micrographs, i.e. the particles that were used to make the references were not rescaled upon extraction.");
	joboptions["psi_sampling_autopick"] = JobOption("In-plane angular sampling (deg)", 5, 1, 30, 1, "Angular sampling in degrees for exhaustive searches of the in-plane rotations for all references.");

	joboptions["do_invert_refs"] = JobOption("References have inverted contrast?", true, "Set to Yes to indicate that the reference have inverted contrast with respect to the particles in the micrographs.");
	joboptions["do_ctf_autopick"] = JobOption("Are References CTF corrected?", true, "Set to Yes if the references were created with CTF-correction inside RELION. \n \n If set to Yes, the input micrographs can only be given as a STAR file, which should contain the CTF information for each micrograph.");
	joboptions["do_ignore_first_ctfpeak_autopick"] = JobOption("Ignore CTFs until first peak?", false,"Set this to Yes, only if this option was also used to generate the references.");

	joboptions["threshold_autopick"] = JobOption("Picking threshold:", 0.05, 0, 1., 0.01, "Use lower thresholds to pick more particles (and more junk probably).\
\n\nThis option is ignored in the Laplacian-of-Gaussian picker. Please use 'Adjust default threshold' in the 'Laplacian' tab instead.");
	joboptions["mindist_autopick"] = JobOption("Minimum inter-particle distance (A):", 100, 0, 1000, 20, "Particles closer together than this distance will be consider to be a single cluster. From each cluster, only one particle will be picked. \
\n\nThis option takes no effect for picking helical segments. The inter-box distance is calculated with the number of asymmetrical units and the helical rise on 'Helix' tab. This option is also ignored in the Laplacian-of-Gaussian picker. The inter-box distance is calculated from particle diameters.");
	joboptions["maxstddevnoise_autopick"] = JobOption("Maximum stddev noise:", 1.1, 0.9, 1.5, 0.02, "This is useful to prevent picking in carbon areas, or areas with big contamination features. Peaks in areas where the background standard deviation in the normalized micrographs is higher than this value will be ignored. Useful values are probably in the range 1.0 to 1.2. Set to -1 to switch off the feature to eliminate peaks due to high background standard deviations.\
\n\nThis option is ignored in the Laplacian-of-Gaussian picker.");
	joboptions["minavgnoise_autopick"] = JobOption("Minimum avg noise:", -999., -2, 0.5, 0.05, "This is useful to prevent picking in carbon areas, or areas with big contamination features. Peaks in areas where the background standard deviation in the normalized micrographs is higher than this value will be ignored. Useful values are probably in the range -0.5 to 0. Set to -999 to switch off the feature to eliminate peaks due to low average background densities.\
\n\nThis option is ignored in the Laplacian-of-Gaussian picker.");
	joboptions["do_write_fom_maps"] = JobOption("Write FOM maps?", false, "If set to Yes, intermediate probability maps will be written out, which (upon reading them back in) will speed up tremendously the optimization of the threshold and inter-particle distance parameters. However, with this option, one cannot run in parallel, as disc I/O is very heavy with this option set.");
	joboptions["do_read_fom_maps"] = JobOption("Read FOM maps?", false, "If written out previously, read the FOM maps back in and re-run the picking to quickly find the optimal threshold and inter-particle distance parameters");

	joboptions["shrink"] = JobOption("Shrink factor:", 0, 0, 1, 0.1, "This is useful to speed up the calculations, and to make them less memory-intensive. The micrographs will be downscaled (shrunk) to calculate the cross-correlations, and peak searching will be done in the downscaled FOM maps. When set to 0, the micrographs will de downscaled to the lowpass filter of the references, a value between 0 and 1 will downscale the micrographs by that factor. Note that the results will not be exactly the same when you shrink micrographs!\
\n\nIn the Laplacian-of-Gaussian picker, this option is ignored and the shrink factor always becomes 0.");
	joboptions["use_gpu"] = JobOption("Use GPU acceleration?", false, "If set to Yes, the job will try to use GPU acceleration. The Laplacian-of-Gaussian picker does not support GPU.");
    joboptions["gpu_ids"] = JobOption("Which GPUs to use:", std::string(""), "This argument is not necessary. If left empty, the job itself will try to allocate available GPU resources. You can override the default allocation by providing a list of which GPUs (0,1,2,3, etc) to use. MPI-processes are separated by ':'. For example: 0:1:0:1:0:1");

	joboptions["do_pick_helical_segments"] = JobOption("Pick 2D helical segments?", false, "Set to Yes if you want to pick 2D helical segments. Note this will run the old algorithms for reference-based helical segment picking, as described by He & Scheres, J Struct Biol, 2017. Often, we now run filament picking from the Topaz tab instead....");

	joboptions["helical_tube_outer_diameter"] = JobOption("Tube diameter (A): ", 200, 100, 1000, 10, "Outer diameter (in Angstroms) of helical tubes. \
This value should be slightly larger than the actual width of the tubes.");
	joboptions["helical_nr_asu"] = JobOption("Number of unique asymmetrical units:", 3, 1, 100, 1, "Number of unique helical asymmetrical units in each segment box. This integer should not be less than 1. The inter-box distance (pixels) = helical rise (Angstroms) * number of asymmetrical units / pixel size (Angstroms). \
The optimal inter-box distance might also depend on the box size, the helical rise and the flexibility of the structure. In general, an inter-box distance of ~10% * the box size seems appropriate.");
	joboptions["helical_rise"] = JobOption("Helical rise (A):", 4.75, 0, 100, 0.01, "Helical rise in Angstroms. (Please click '?' next to the option above for details about how the inter-box distance is calculated.)");
	joboptions["helical_tube_kappa_max"] = JobOption("Maximum curvature (kappa): ", 0.07, 0.05, 0.5, 0.01, "Maximum curvature allowed for picking helical tubes. \
Kappa = 0.3 means that the curvature of the picked helical tubes should not be larger than 30% the curvature of a circle (diameter = particle mask diameter). \
Kappa ~ 0.05 is recommended for long and straight tubes (e.g. TMV, VipA/VipB and AChR tubes) while 0.20 ~ 0.40 seems suitable for flexible ones (e.g. ParM and MAVS-CARD filaments).");
	joboptions["helical_tube_length_min"] = JobOption("Minimum length (A): ", 400, 100, 1000, 10, "Minimum length (in Angstroms) of helical tubes for auto-picking. \
Helical tubes with shorter lengths will not be picked. Note that a long helical tube seen by human eye might be treated as short broken pieces due to low FOM values or high picking threshold.");

    // find_amyloid
    joboptions["do_amyloid"] = JobOption("Pick amyloid segments?", false, "Set to Yes if you want to use the find_amyloid program that was developed specifically for picking amyloids. Note that autopicking of amyloids needs to be split into two separate jobs: the first job calculates FOM/PSI maps for all filaments. This job needs to be run multi-threaded (any n, where 36/n is an integer is a good number) on the CPU. The job job uses a neural network to trace filaments. This job takes the micrographs_autopick.star output file from the first job as input (or a subset selection thereof, e.g. with rlnMicrographScoreSkewness>1). And this second job only runs on GPUs.");
    joboptions["do_amyloid_fom"] = JobOption("Calculate amyloid FOM images (on CPU)? ", true, "Calculate FOM images with 4.7A Fourier signal for all input micrographs? Note this code runs only on the CPU, and best multi-threaded (any n with 36/n being an integer is a good number; we often use 18 threads on our cluster). You need to run a first job to calculate FOM images using this option, before you can use its output as input for a second job to trace the filaments, using the option below.");
    joboptions["do_amyloid_tracing"] = JobOption("Trace amyloids in FOM images (on GPU)? ", false, "Trace amyloids (as lines) in the FOM images that were calculated in a first (CPU-based) job? Note this part of the code runs on the GPU. This job takes the micrographs_autopick.star output file from the first job as input (or a subset selection thereof, e.g. with rlnMicrographScoreSkewness>1).");
    joboptions["amyloid_gpu_ids"] = JobOption("Which GPUs to use for tracing:", std::string(""), "This argument is not necessary. If left empty, the job itself will try to allocate available GPU resources. You can override the default allocation by providing a list of which GPUs to use. MPI-processes are separated by ':'. For example: 0:1:2:3. Note, only the amyloid tracing part of the job is run on the GPU; FOM calculation has only been implemented for the CPU.");
    joboptions["amyloid_threshold"] = JobOption("Amyloid pick threshold (sigma): ", 0.25, 0.05, 1, 0.05, "How many sigma does the peaks need to be above the mean for the filament tracing to include a coordinate?");
    joboptions["do_amyloid_plot"] = JobOption("Plot results per micrograph?", false, "Set this option to Yes to visualise intermediate results for amyloid tracing, which may help with setting values for filament length, width and picking threshold. This writes a PNG file for each micrograph, next to its output star file, so you may want to limit the number of input micrographs.");
    joboptions["amyloid_width"] = JobOption("Minimum distance between filaments (A): ", 100, 50, 1000, 10, "Minimum distance between ends of traced filaments (in Angstroms). ");
    joboptions["amyloid_length"] = JobOption("Minimum filament length (A): ", 500, 100, 1000, 10, "Length (in Angstroms) used for FOM calculation, and minimum length of filaments for tracing.");
    joboptions["do_amyloid_carbon"] = JobOption("Ignore filaments on carbon?", false, "Set to Yes if you want to use automated carbon detection to avoid picking filaments on carbon.");
    joboptions["amyloid_carbon_threshold"] = JobOption("Carbon threshold: ", 0.9, 0.05, 1, 0.05, "At what probability should pixels in the micrographs be deemed carbon? Use lower values to have more areas exclude from the picking.");

}

bool RelionJob::getCommandsAutopickJob(std::string &outputname, std::vector<std::string> &commands,
		std::string &final_command, bool do_makedir, int job_counter, std::string &error_message)
{
	commands.clear();
	initialisePipeline(outputname, job_counter);

	std::string command;
	if (is_continue && joboptions["continue_manual"].getBoolean())
	{

		label += ".continuemanual";

		command="`which relion_manualpick`";

		command += " --i " + joboptions["fn_input_autopick"].getString();
		command += " --odir " + outputname;
		command += " --pickname autopick";

		Node node(joboptions["fn_input_autopick"].getString(), joboptions["fn_input_autopick"].node_type);
		inputNodes.push_back(node);

		// Output new version: no longer save coords_suffix nodetype, but 2-column list of micrographs and coordinate files
		Node node2(outputname + "autopick.star", LABEL_AUTOPICK_COORDS);
		outputNodes.push_back(node2);

		// The output micrographs selection
		FileName fn_outstar = outputname + "micrographs_selected.star";
		Node node3(fn_outstar, LABEL_AUTOPICK_MICS);
		outputNodes.push_back(node3);
		command += " --allow_save  --selection " + fn_outstar;

		// A manualpicker jobwindow for display of micrographs....
		FileName fn_job = ".gui_manualpick";
		if (exists(fn_job+"job.star") || exists(fn_job+"run.job"))
		{
			RelionJob manualpickjob;
			bool iscont = false;
			manualpickjob.read(fn_job.c_str(), iscont, true); // true means do initialise

			command += " --scale " + manualpickjob.joboptions["micscale"].getString();
			command += " --sigma_contrast " + manualpickjob.joboptions["sigma_contrast"].getString();
			command += " --black " + manualpickjob.joboptions["black_val"].getString();
			command += " --white " + manualpickjob.joboptions["white_val"].getString();

			if (manualpickjob.joboptions["do_startend"].getBoolean())
			{
				command += " --pick_start_end --startend_style " + manualpickjob.joboptions["startend_style"].getString();
			}
			if (manualpickjob.joboptions["do_topaz_denoise"].getBoolean())
			{
				command += " --topaz_denoise ";
			}
			else
			{
				std::string error_message = "";
				float mylowpass = manualpickjob.joboptions["lowpass"].getNumber(error_message);
				if (mylowpass > 0.)
					command += " --lowpass " + manualpickjob.joboptions["lowpass"].getString();

				float myhighpass = manualpickjob.joboptions["highpass"].getNumber(error_message);
				if (myhighpass > 0.)
					command += " --highpass " + manualpickjob.joboptions["highpass"].getString();

				float myangpix = manualpickjob.joboptions["angpix"].getNumber(error_message);
				if (myangpix > 0.)
					command += " --angpix " + manualpickjob.joboptions["angpix"].getString();
			}

			command += " --particle_diameter " + manualpickjob.joboptions["diameter"].getString();
			command += manualpickjob.getManualpickLoadingArguments();
			if (manualpickjob.joboptions["do_fom_threshold"].getBoolean())
			{
				command += " --minimum_pick_fom " + manualpickjob.joboptions["minimum_pick_fom"].getString();
			}

			if (manualpickjob.joboptions["do_color"].getBoolean())
			{
				command += " --color_label " + manualpickjob.joboptions["color_label"].getString();
				command += " --blue " + manualpickjob.joboptions["blue_value"].getString();
				command += " --red " + manualpickjob.joboptions["red_value"].getString();
				if (manualpickjob.joboptions["fn_color"].getString().length() > 0)
					command += " --color_star " + manualpickjob.joboptions["fn_color"].getString();
			}

		}
		else
		{
			// Just use some defaults if no .gui_manualpickjob.star exists
			command += " --scale 0.25";
			command += " --sigma_contrast 3";
			command += " --lowpass 20";
			command += " --particle_diameter 100";
		}

	}
    else if (joboptions["do_amyloid"].getBoolean())
    {
        label += ".amypick";

        // Run find_amyloid instead of autopick!!
        if (joboptions["nr_mpi"].getNumber(error_message) > 1)
            command="`which relion_find_amyloid_mpi`";
        else
            command="`which relion_find_amyloid`";
        if (error_message != "") return false;

        if (joboptions["do_amyloid_plot"].getBoolean())
        {
            if (joboptions["nr_mpi"].getNumber(error_message) > 1 || joboptions["do_queue"].getBoolean())
            {
                error_message = "You cannot use parallel execution or job submission when plotting intermediate results.";
                return false;
            }
        }

        command += " --odir " + outputname;
        command += " --pickname autopick";


        if (joboptions["do_amyloid_fom"].getBoolean())
        {

            if (joboptions["do_amyloid_tracing"].getBoolean())
            {
                error_message = "ERROR: you need to run a separate FOM calculation job, followed by a tracing job. FOM is CPU-only; tracing is GPU-only!";
                return false;
            }

            command += " --j " + joboptions["nr_threads"].getString();

            // Also output micrographs.star file with kurtosis and skewness of the autopicking scores
            Node node3c(outputname + "micrographs_autopick.star", joboptions["fn_input_autopick"].node_type);
            outputNodes.push_back(node3c);

        }
        else
        {
            command += " --skip_fom ";
        }


        if (joboptions["do_amyloid_tracing"].getBoolean())
        {
            // Output new version: no longer save coords_suffix nodetype, but 2-column list of micrographs and coordinate files
            Node node3(outputname + "autopick.star", LABEL_AUTOPICK_COORDS);
            outputNodes.push_back(node3);

            command += " --trace_filament_length " + joboptions["amyloid_length"].getString();
            command += " --trace_filament_width " + joboptions["amyloid_width"].getString();
            command += " --threshold " + joboptions["amyloid_threshold"].getString();
            command += " --gpu \"" + joboptions["amyloid_gpu_ids"].getString() + "\"";

            if (joboptions["do_amyloid_carbon"].getBoolean())
            {
                command += " --detect_carbon --carbon_threshold " + joboptions["amyloid_carbon_threshold"].getString();
            }

            if (joboptions["do_amyloid_plot"].getBoolean()) command += " --plot ";

        }
        else
        {
            command += " --skip_tracing ";
        }

        command += " --i " + joboptions["fn_input_autopick"].getString();
        Node node(joboptions["fn_input_autopick"].getString(), joboptions["fn_input_autopick"].node_type);
        inputNodes.push_back(node);

        // PDF with histograms of the eigenvalues
        Node node3b(outputname + "logfile.pdf", LABEL_AUTOPICK_LOG);
        outputNodes.push_back(node3b);

        // If this is a continue job, then only process unfinished micrographs
        if (is_continue)
            command += " --only_do_unfinished ";


    }
    else
	{

        // Run autopicking
		if (joboptions["nr_mpi"].getNumber(error_message) > 1)
			command="`which relion_autopick_mpi`";
		else
			command="`which relion_autopick`";
		if (error_message != "") return false;

		// Input
		int icheck = 0;
		if (joboptions["do_log"].getBoolean()) icheck++;
		if (joboptions["do_topaz"].getBoolean()) icheck++;
        if (joboptions["do_refs"].getBoolean()) icheck++;
        if (joboptions["do_amyloid"].getBoolean()) icheck++;

		if ( icheck != 1)
		{
			error_message = "ERROR: On the I/O tab specify (only) one of four methods: template-matching, LoG, topaz or amyloid ...";
			return false;
		}

		if (joboptions["fn_input_autopick"].getString() == "" )
		{
			error_message = "ERROR: empty field for input STAR file...";
			return false;
		}

		command += " --fn_topaz_exe " + joboptions["fn_topaz_exe"].getString();
		command += " --i " + joboptions["fn_input_autopick"].getString();
		Node node(joboptions["fn_input_autopick"].getString(), joboptions["fn_input_autopick"].node_type);
		inputNodes.push_back(node);

		if (!(joboptions["do_topaz"].getBoolean() && joboptions["do_topaz_train"].getBoolean()))
		{

			// Output new version: no longer save coords_suffix nodetype, but 2-column list of micrographs and coordinate files
			Node node3(outputname + "autopick.star", LABEL_AUTOPICK_COORDS);
			outputNodes.push_back(node3);

			// PDF with histograms of the eigenvalues
			Node node3b(outputname + "logfile.pdf", LABEL_AUTOPICK_LOG);
			outputNodes.push_back(node3b);
		}

		command += " --odir " + outputname;
		command += " --pickname autopick";

		if (joboptions["do_topaz"].getBoolean())
		{

			label += ".topaz";

			icheck = 0;
			if (joboptions["do_topaz_train"].getBoolean()) icheck++;
			if (joboptions["do_topaz_pick"].getBoolean()) icheck++;
			if ( icheck != 1)
			{
				error_message = "ERROR: On the Topaz tab specify (only) one of two methods: training or picking...";
				return false;
			}

			if (joboptions["topaz_particle_diameter"].getNumber(error_message) > 0.)
				command += " --particle_diameter " + joboptions["topaz_particle_diameter"].getString();
			if (error_message != "") return false;

			if (joboptions["do_topaz_train"].getBoolean())
			{

				label += ".train";

				if (!joboptions["use_gpu"].getBoolean())
				{
					error_message ="ERROR: For Topaz training, specify which GPUs to use on the autopicking tab; for Topaz picking GPU usage is optional";
					return false;
				}

				command += " --topaz_train";

				if (joboptions["topaz_nr_particles"].getNumber(error_message) > 0.)
					command += " --topaz_nr_particles " + joboptions["topaz_nr_particles"].getString();
				if (error_message != "") return false;

				if (joboptions["do_topaz_train_parts"].getBoolean())
				{
					command += " --topaz_train_parts " + joboptions["topaz_train_parts"].getString();
					// Output new version: no longer save coords_suffix nodetype, but 2-column list of micrographs and coordinate files
					Node nodet(outputname + "input_training_coords.star", LABEL_COORDS_CPIPE);
					outputNodes.push_back(nodet);

				}
				else
				{
					command += " --topaz_train_picks " + joboptions["topaz_train_picks"].getString();
				}

			}
			else if (joboptions["do_topaz_pick"].getBoolean())
			{
				label += ".pick";

				command += " --topaz_extract";
				if (joboptions["topaz_model"].getString() != "")
					command += " --topaz_model " + joboptions["topaz_model"].getString();

				if (joboptions["do_topaz_filaments"].getBoolean())
                {
					command += " --helix ";
                    command += " --topaz_threshold " + joboptions["topaz_filament_threshold"].getString();
                    if (joboptions["topaz_hough_length"].getNumber(error_message) > 0.)
                    {
                        command += " --helical_tube_length_min " + joboptions["topaz_hough_length"].getString();
                    }
                }

			}

			if ((joboptions["topaz_other_args"].getString()).length() > 0)
				command += " --topaz_args \" " + joboptions["topaz_other_args"].getString() + " \"";

			// GPU-stuff
			if (joboptions["use_gpu"].getBoolean())
			{
				command += " --gpu \"" + joboptions["gpu_ids"].getString() + "\"";
			}

		}
        else if (joboptions["do_log"].getBoolean())
		{
			if (joboptions["use_gpu"].getBoolean())
			{
				error_message ="ERROR: The Laplacian-of-Gaussian picker does not support GPU.";
				return false;
			}

			label += ".log";

			command += " --LoG ";
			command += " --LoG_diam_min " + joboptions["log_diam_min"].getString();
			command += " --LoG_diam_max " + joboptions["log_diam_max"].getString();
			command += " --shrink 0 --lowpass " + joboptions["log_maxres"].getString();
			command += " --LoG_adjust_threshold " + joboptions["log_adjust_thr"].getString();
			if (joboptions["log_upper_thr"].getNumber(error_message) < 999.)
				command += " --LoG_upper_threshold " + joboptions["log_upper_thr"].getString();
			if (error_message != "") return false;

			if (joboptions["log_invert"].getBoolean())
				command += " --Log_invert ";
		}
		else if (joboptions["do_refs"].getBoolean())
		{
			if (joboptions["do_ref3d"].getBoolean())
			{

				if (joboptions["fn_ref3d_autopick"].getString() == "")
				{
					error_message ="ERROR: empty field for 3D reference...";
					return false;
				}

				label += ".ref3d";

				command += " --ref " + joboptions["fn_ref3d_autopick"].getString();
				Node node2(joboptions["fn_ref3d_autopick"].getString(), LABEL_MAP_CPIPE);
				inputNodes.push_back(node2);
				command += " --sym " + joboptions["ref3d_symmetry"].getString();

				// Sampling
				int ref3d_sampling = JobOption::getHealPixOrder(joboptions["ref3d_sampling"].getString());
				if (ref3d_sampling <= 0)
				{
					error_message = "Wrong choice for ref3d_sampling";
					return false;
				}

				command += " --healpix_order " + integerToString(ref3d_sampling);
			}
			else
			{
				if (joboptions["fn_refs_autopick"].getString() == "")
				{
					error_message ="ERROR: empty field for references...";
					return false;
				}

				label += ".ref2d";

				command += " --ref " + joboptions["fn_refs_autopick"].getString();
				Node node2(joboptions["fn_refs_autopick"].getString(), LABEL_2DIMGS_CPIPE);
				inputNodes.push_back(node2);
			}

			if (joboptions["do_invert_refs"].getBoolean())
				command += " --invert ";

			if (joboptions["do_ctf_autopick"].getBoolean())
			{
				command += " --ctf ";
				if (joboptions["do_ignore_first_ctfpeak_autopick"].getBoolean())
					command += " --ctf_intact_first_peak ";
			}
			command += " --ang " + joboptions["psi_sampling_autopick"].getString();

			command += " --shrink " + joboptions["shrink"].getString();
			if (joboptions["lowpass"].getNumber(error_message) > 0.)
				command += " --lowpass " + joboptions["lowpass"].getString();
			if (error_message != "") return false;

			if (joboptions["highpass"].getNumber(error_message) > 0.)
				command += " --highpass " + joboptions["highpass"].getString();
			if (error_message != "") return false;

			if (joboptions["angpix"].getNumber(error_message) > 0.)
				command += " --angpix " + joboptions["angpix"].getString();
			if (error_message != "") return false;

			if (joboptions["angpix_ref"].getNumber(error_message) > 0.)
				command += " --angpix_ref " + joboptions["angpix_ref"].getString();
			if (error_message != "") return false;

			command += " --threshold " + joboptions["threshold_autopick"].getString();
			if (joboptions["do_pick_helical_segments"].getBoolean())
				command += " --min_distance " + floatToString(joboptions["helical_nr_asu"].getNumber(error_message) * joboptions["helical_rise"].getNumber(error_message));
			else
				command += " --min_distance " + joboptions["mindist_autopick"].getString();
			if (error_message != "") return false;

			command += " --max_stddev_noise " + joboptions["maxstddevnoise_autopick"].getString();
			if (joboptions["minavgnoise_autopick"].getNumber(error_message) > -900.)
				command += " --min_avg_noise " + joboptions["minavgnoise_autopick"].getString();
			if (error_message != "") return false;

			// Helix
			if (joboptions["do_pick_helical_segments"].getBoolean())
			{
				command += " --helix";
				if (joboptions["do_amyloid"].getBoolean())
					command += " --amyloid";
				command += " --helical_tube_outer_diameter " + joboptions["helical_tube_outer_diameter"].getString();
				command += " --helical_tube_kappa_max " + joboptions["helical_tube_kappa_max"].getString();
				command += " --helical_tube_length_min " + joboptions["helical_tube_length_min"].getString();
			}

			// GPU-stuff
			if (joboptions["use_gpu"].getBoolean())
			{
				// for the moment always use --shrink 0 with GPUs ...
				command += " --gpu \"" + joboptions["gpu_ids"].getString() + "\"";
			}

		}

		if (joboptions["do_refs"].getBoolean() || joboptions["do_log"].getBoolean())
		{

			// Although mainly for debugging, LoG-picking does have write/read_fom_maps...
			if (joboptions["do_write_fom_maps"].getBoolean())
				command += " --write_fom_maps ";

			if (joboptions["do_read_fom_maps"].getBoolean())
				command += " --read_fom_maps ";

			if (is_continue && !(joboptions["do_read_fom_maps"].getBoolean() || joboptions["do_write_fom_maps"].getBoolean()))
				command += " --only_do_unfinished ";
		}
		else if (joboptions["do_topaz"].getBoolean() || joboptions["do_amyloid"].getBoolean() )
		{
			if (is_continue)
				command += " --only_do_unfinished ";
		}
	}

	// Other arguments
	command += " " + joboptions["other_args"].getString();

	commands.push_back(command);

	return prepareFinalCommand(outputname, commands, final_command, do_makedir, error_message);
}

void RelionJob::initialiseExtractJob()
{
	hidden_name = ".gui_extract";

	joboptions["star_mics"]= JobOption("micrograph STAR file: ", LABEL_MICS_CPIPE, 1, "", "Input STAR file (*.{star})", "Filename of the STAR file that contains all micrographs from which to extract particles.");
	// TO DOL set helical option for this
	joboptions["coords_suffix"] = JobOption("Input coordinates: ", LABEL_COORDS_CPIPE, 1, "", "Input coordinates list file (*.star)", "Starfile with a 2-column list of micrograph names and corresponding coordinate filenames (in .star, .box or as 2 or 3-column free text format)");
	joboptions["do_reextract"] = JobOption("OR re-extract refined particles? ", false, "If set to Yes, the input Coordinates above will be ignored. Instead, one uses a _data.star file from a previous 2D or 3D refinement to re-extract the particles in that refinement, possibly re-centered with their refined origin offsets. This is particularly useful when going from binned to unbinned particles.");
	joboptions["fndata_reextract"] = JobOption("Refined particles STAR file: ", LABEL_PARTS_CPIPE, 1, "", "Input STAR file (*.{star})", "Filename of the STAR file with the refined particle coordinates, e.g. from a previous 2D or 3D classification or auto-refine run.");
	joboptions["do_reset_offsets"] = JobOption("Reset the refined offsets to zero? ", false, "If set to Yes, the input origin offsets will be reset to zero. This may be useful after 2D classification of helical segments, where one does not want neighbouring segments to be translated on top of each other for a subsequent 3D refinement or classification.");
	joboptions["do_recenter"] = JobOption("OR: re-center refined coordinates? ", false, "If set to Yes, the input coordinates will be re-centered according to the refined origin offsets in the provided _data.star file. The unit is pixel, not angstrom. The origin is at the center of the box, not at the corner.");
	joboptions["recenter_x"] = JobOption("Re-center on X-coordinate (in pix): ", std::string("0"), "Re-extract particles centered on this X-coordinate (in pixels in the reference)");
	joboptions["recenter_y"] = JobOption("Re-center on Y-coordinate (in pix): ", std::string("0"), "Re-extract particles centered on this Y-coordinate (in pixels in the reference)");
	joboptions["recenter_z"] = JobOption("Re-center on Z-coordinate (in pix): ", std::string("0"), "Re-extract particles centered on this Z-coordinate (in pixels in the reference)");
	joboptions["extract_size"] = JobOption("Particle box size (pix):", 128, 64, 512, 8, "Size of the extracted particles (in pixels). This should be an even number! Ignored when 'Use a rectangular box?' is Yes: the rectangular length and width below are used instead.");
	joboptions["do_rect_box"] = JobOption("Use a rectangular box?", false, "If set to Yes, particles are extracted into a rectangular box of the length (x) and width (y) below instead of the square box above. This is useful for long helical segments. Not available with 3D, CTF phase flipping/premultiplication, re-windowing or re-centering. When rescaling, the box is downscaled by the downscale factor below (the re-scaled size is not used). Rotating a box with beam tilt or higher-order aberrations is refused by relion_preprocess unless --allow_unrotated_aberrations is given in the additional arguments.");
	joboptions["extract_size_x"] = JobOption("Rectangular length (pix):", 768, 64, 2048, 8, "Length (image x-dimension, in pixels, even number) of the rectangular box. For helical segments this is the segment length: the helix axis lies along x. Only used if a rectangular box is selected.");
	joboptions["extract_size_y"] = JobOption("Rectangular width (pix):", 256, 64, 2048, 8, "Width (image y-dimension, in pixels, even number) of the rectangular box, perpendicular to the helix axis for helical segments. This plays the role of the usual particle box size. Only used if a rectangular box is selected.");
	joboptions["do_rotate_horizontal"] = JobOption("Rotate helical segments to horizontal?", false, "If set to Yes (helical segments only), each segment is rotated so the helix axis is horizontal in the box. The residual in-plane angle prior becomes 0 and the rotation is stored in rlnParticleExtractionAngle.");
	joboptions["extract_interpolation"] = JobOption("Interpolation for rotation:", std::vector<std::string>{"linear","cubic","nufft"}, 0, "Interpolation used when rotating segments. nufft needs a build with FINUFFT and is the most accurate at high resolution.");
	joboptions["do_invert"] = JobOption("Invert contrast?", true, "If set to Yes, the contrast in the particles will be inverted.");
	joboptions["do_float16"] = JobOption("Write output in float16?", true ,"If set to Yes, this program will write output images in float16 MRC format. This will save a factor of two in disk space compared to the default of writing in float32. Note that RELION and CCPEM will read float16 images, but other programs may not (yet) do so.");
	{
		const char *env = getenv("RELION_VIRTUAL_PARTICLES");
		const bool default_virtual = env == NULL || env[0] == '\0' || vcache::envTruthy(env);
		joboptions["do_virtual"] = JobOption("Write virtual particles?", default_virtual, "If set to Yes, no particle images are written. Instead a small descriptor per micrograph records the coordinates and extraction settings, and particles are computed from the micrographs whenever a later job reads them, exactly as they would have been extracted. \
This saves the disk space of the particle stacks and makes re-extraction nearly instant, but the micrographs must be kept: deleting them makes the particles unreadable. Computed particles are cached in .relion_vparticle_cache/ in the project (or under RELION_VPARTICLE_CACHE / RELION_CACHE_DIRECTORY), which can be deleted at any time. \
Not available with CTF phase flipping, dust removal or sub-tomograms. Use relion_stack_create to write real stacks for other programs. Yes by default; RELION_VIRTUAL_PARTICLES=0 makes No the default.");
		joboptions["do_premultiply"] = JobOption("Premultiply with the CTF?", true, "If set to Yes, each particle is multiplied by its CTF \
while it is extracted, in a box as large as its defocus needs (chosen per particle), and then cut to the particle box. The signal that the CTF \
spreads outside the particle box is then kept, so a smaller particle box can be used without losing high resolution. Later jobs know the \
particles are premultiplied. Not available with rectangular or rotated boxes, where it is switched off.");
	}

	joboptions["do_norm"] = JobOption("Normalize particles?", true, "If set to Yes, particles will be normalized in the way RELION prefers it.");
	joboptions["bg_diameter"] = JobOption("Diameter background circle (pix): ", -1, -1, 600, 10, "Particles will be normalized to a mean value of zero and a standard-deviation of one for all pixels in the background area.\
The background area is defined as all pixels outside a circle with this given diameter in pixels (before rescaling). When specifying a negative value, a default value of 75% of the Particle box size will be used.");
	joboptions["white_dust"] = JobOption("Stddev for white dust removal: ", -1, -1, 10, 0.1, "Remove very white pixels from the extracted particles. \
Pixels values higher than this many times the image stddev will be replaced with values from a Gaussian distribution. \n \n Use negative value to switch off dust removal.");
	joboptions["black_dust"] = JobOption("Stddev for black dust removal: ", -1, -1, 10, 0.1, "Remove very black pixels from the extracted particles. \
Pixels values higher than this many times the image stddev will be replaced with values from a Gaussian distribution. \n \n Use negative value to switch off dust removal.");
	joboptions["do_rescale"] = JobOption("Rescale particles?", false, "If set to Yes, particles will be re-scaled. Note that the particle diameter below will be in the down-scaled images.");
	joboptions["rescale"] = JobOption("Re-scaled size (pixels): ", 128, 64, 512, 8, "The re-scaled value needs to be an even number. Only used for a square box; a rectangular box is downscaled by the factor below.");
	joboptions["rescale_factor"] = JobOption("Downscale factor (rectangular box):", 2, 1, 8, 0.5, "Only used for a rectangular box: both its length and its width are divided by this factor (2 halves each side), so the pixel size grows by the same factor. Both downscaled sides must be even whole numbers; otherwise the job is not run and the nearest factors that work are listed. For example a 768 x 256 box can be downscaled by 2 (384 x 128) or 4 (192 x 64), but not by 3.");
	joboptions["do_fom_threshold"] = JobOption("Use autopick FOM threshold?", false, "If set to Yes, only particles with rlnAutopickFigureOfMerit values below the threshold below will be extracted.");
	joboptions["minimum_pick_fom"] = JobOption("Minimum autopick FOM: ", 0, -5, 10, 0.1, "The minimum value for the rlnAutopickFigureOfMerit for particles to be extracted.");

	joboptions["ctf_intact_first_peak"] = JobOption("Ignore CTFs until first peak?", false, "If set to Yes (--ctf_intact_first_peak), leave frequencies intact until the first CTF peak when premultiplying particles by their CTF. Must match the setting used in later Class2D/3D jobs.");
	joboptions["do_extract_helix"] = JobOption("Extract helical segments?", false, "Set to Yes if you want to extract helical segments. RELION (.star), EMAN2 (.box) and XIMDISP (.coords) formats of tube or segment coordinates are supported.");
	joboptions["helical_tube_outer_diameter"] = JobOption("Tube diameter (A): ", 200, 100, 1000, 10, "Outer diameter (in Angstroms) of helical tubes. \
This value should be slightly larger than the actual width of helical tubes.");
	joboptions["helical_bimodal_angular_priors"] = JobOption("Use bimodal angular priors?", true, "Normally it should be set to Yes and bimodal angular priors will be applied in the following classification and refinement jobs. \
Set to No if the 3D helix looks the same when rotated upside down.");
	joboptions["helical_nr_asu"] = JobOption("Number of unique asymmetrical units:", 1, 1, 100, 1, "Number of unique helical asymmetrical units in each segment box. This integer should not be less than 1. The inter-box distance (pixels) = helical rise (Angstroms) * number of asymmetrical units / pixel size (Angstroms). \
The optimal inter-box distance might also depend on the box size, the helical rise and the flexibility of the structure. In general, an inter-box distance of ~10% * the box size seems appropriate.");
    joboptions["helical_rise"] = JobOption("Helical rise (A):", 1, 0, 100, 0.01, "Helical rise in Angstroms. (Please click '?' next to the option above for details about how the inter-box distance is calculated.)");

}

bool RelionJob::getCommandsExtractJob(std::string &outputname, std::vector<std::string> &commands,
		std::string &final_command, bool do_makedir, int job_counter, std::string &error_message)
{
	commands.clear();
	initialisePipeline(outputname, job_counter);
	std::string command;
	if (joboptions["nr_mpi"].getNumber(error_message) > 1)
		command="`which relion_preprocess_mpi`";
	else
		command="`which relion_preprocess`";
	if (error_message != "") return false;

	// Input
	if (joboptions["star_mics"].getString() == "")
	{
		error_message = "ERROR: empty field for input STAR file...";
		return false;
	}
	command += " --i " + joboptions["star_mics"].getString();
	Node node(joboptions["star_mics"].getString(), joboptions["star_mics"].node_type);
	inputNodes.push_back(node);

	if (joboptions["do_reextract"].getBoolean())
	{
		if (joboptions["fndata_reextract"].getString() == "")
		{
			error_message = "ERROR: empty field for refined particles STAR file...";
			return false;
		}

		if (joboptions["do_reset_offsets"].getBoolean() && joboptions["do_recenter"].getBoolean())
		{
			error_message = "ERROR: you cannot both reset refined offsets and recenter on refined coordinates, choose one...";
			return false;
		}

		label += ".reextract";

		command += " --reextract_data_star " + joboptions["fndata_reextract"].getString();
		Node node2(joboptions["fndata_reextract"].getString(), joboptions["fndata_reextract"].node_type);
		inputNodes.push_back(node2);
		if (joboptions["do_reset_offsets"].getBoolean())
		{
			command += " --reset_offsets";
		}
		else if (joboptions["do_recenter"].getBoolean())
		{
			command += " --recenter";
			command += " --recenter_x " + joboptions["recenter_x"].getString();
			command += " --recenter_y " + joboptions["recenter_y"].getString();
			command += " --recenter_z " + joboptions["recenter_z"].getString();
		}
	}
	else
	{
		FileName mylist = joboptions["coords_suffix"].getString();
		if (mylist == "")
		{
			error_message = "ERROR: empty field for coordinate STAR file...";
			return false;
		}
		// Attempt at backwards compatibility
		if (mylist.contains("coords_suffix"))
		{
			command += " --coord_dir " + mylist.beforeLastOf("/") + "/";
			command += " --coord_suffix " + (mylist.afterLastOf("/")).without("coords_suffix");
		}
		else
		{
			command += " --coord_list " + mylist;
		}
		Node node2(mylist, joboptions["coords_suffix"].node_type);
		inputNodes.push_back(node2);
	}

	// Output
	FileName fn_ostar = outputname + "particles.star";

	command += " --part_star " + fn_ostar;

	if (joboptions["do_reextract"].getBoolean())
	{
		FileName fn_pickstar = outputname + "extractpick.star";
		Node node(fn_pickstar, LABEL_EXTRACT_COORDS_REEX);
		outputNodes.push_back(node);
		command += " --pick_star " + fn_pickstar;
	}

	if (joboptions["do_extract_helix"].getBoolean()  )
	{
		FileName fn_pickstar = outputname + "extractpick.star";
		Node node(fn_pickstar, LABEL_EXTRACT_COORDS_HELIX);
		outputNodes.push_back(node);
		command += " --pick_star " + fn_pickstar;
	}


	command += " --part_dir " + outputname;
	command += " --extract";
	const bool rect_box = joboptions["do_rect_box"].getBoolean();
	if (rect_box)
	{
		command += " --extract_size_x " + joboptions["extract_size_x"].getString();
		command += " --extract_size_y " + joboptions["extract_size_y"].getString();
	}
	else
	{
		command += " --extract_size " + joboptions["extract_size"].getString();
	}
	if (joboptions["do_extract_helix"].getBoolean() && joboptions["do_rotate_horizontal"].getBoolean())
	{
		command += " --rotate_to_horizontal --interpolation " + joboptions["extract_interpolation"].getString();
	}

	if (joboptions["do_fom_threshold"].getBoolean())
	{
		command += " --minimum_pick_fom " + joboptions["minimum_pick_fom"].getString();
	}

	if (joboptions["do_float16"].getBoolean())
	{
		command += " --float16 ";
	}

	// Explicit either way, so the job does not depend on the environment it runs in
	command += joboptions["do_virtual"].getBoolean() ? " --virtual " : " --no_virtual ";
	// rectangular and rotated boxes cannot be premultiplied (relion_preprocess refuses): the option is off for them
	const bool rotated = joboptions["do_extract_helix"].getBoolean() && joboptions["do_rotate_horizontal"].getBoolean();
	if (joboptions["do_premultiply"].getBoolean() && !rect_box && !rotated)
	{
		command += " --premultiply_ctf --premultiply_extract_size auto ";
		if (joboptions["ctf_intact_first_peak"].getBoolean())
			command += "--ctf_intact_first_peak ";
	}

	// Operate stuff
	// Get an integer number for the bg_radius
	RFLOAT bg_radius = (joboptions["bg_diameter"].getNumber(error_message) < 0.) ? 0.75 * (rect_box ? std::min(joboptions["extract_size_x"].getNumber(error_message), joboptions["extract_size_y"].getNumber(error_message)) : joboptions["extract_size"].getNumber(error_message)) : joboptions["bg_diameter"].getNumber(error_message);
	if (error_message != "") return false;

	bg_radius /= 2.; // Go from diameter to radius
	if (joboptions["do_rescale"].getBoolean())
	{
		if (rect_box)
		{
			// A rectangular box is downscaled by a factor; both sides must stay even whole numbers
			const int box_x = ROUND(joboptions["extract_size_x"].getNumber(error_message));
			if (error_message != "") return false;
			const int box_y = ROUND(joboptions["extract_size_y"].getNumber(error_message));
			if (error_message != "") return false;
			const RFLOAT factor = joboptions["rescale_factor"].getNumber(error_message);
			if (error_message != "") return false;
			const std::string problem = extractrect::downscaleFactorProblem(box_x, box_y, factor);
			if (problem != "")
			{
				error_message = "ERROR: " + problem;
				return false;
			}
			command += " --downscale_factor " + joboptions["rescale_factor"].getString();
			bg_radius /= factor;
		}
		else
		{
			command += " --scale " + joboptions["rescale"].getString();
			bg_radius *= joboptions["rescale"].getNumber(error_message);
			if (error_message != "") return false;

			bg_radius /= joboptions["extract_size"].getNumber(error_message);
			if (error_message != "") return false;
		}
	}
	if (joboptions["do_norm"].getBoolean())
	{
		// Get an integer number for the bg_radius
		bg_radius = (int)bg_radius;
		command += " --norm --bg_radius " + floatToString(bg_radius);
		command += " --white_dust " + joboptions["white_dust"].getString();
		command += " --black_dust " + joboptions["black_dust"].getString();
	}
	if (joboptions["do_invert"].getBoolean())
		command += " --invert_contrast ";

	// Helix
	if (joboptions["do_extract_helix"].getBoolean())
	{
		Node node3(fn_ostar, LABEL_EXTRACT_PARTS_HELIX);
		outputNodes.push_back(node3);

		label += ".helical";

		command += " --helix";
		command += " --helical_outer_diameter " + joboptions["helical_tube_outer_diameter"].getString();
		if (joboptions["helical_bimodal_angular_priors"].getBoolean())
			command += " --helical_bimodal_angular_priors";
        command += " --helical_cut_into_segments";
        command += " --helical_nr_asu " + joboptions["helical_nr_asu"].getString();
        command += " --helical_rise " + joboptions["helical_rise"].getString();
	}
	else
	{
		Node node3(fn_ostar, LABEL_EXTRACT_PARTS);
		outputNodes.push_back(node3);
	}


	if (is_continue)
		command += " --only_do_unfinished ";


	// Other arguments for extraction
	command += " " + joboptions["other_args"].getString();
	commands.push_back(command);


	if (joboptions["do_reextract"].getBoolean())
	{
		Node node(outputname + "reextract.star", LABEL_EXTRACT_COORDS_REEX);
		outputNodes.push_back(node);
	}

	return prepareFinalCommand(outputname, commands, final_command, do_makedir, error_message);
}

void RelionJob::initialiseSelect2DJob()
{
	hidden_name = ".gui_select2d";

	joboptions["fn_optimiser"] = JobOption(
			"2D classification optimiser STAR:",
			LABEL_CLASS2D_OPT, 1, "", "STAR files (*_optimiser.star)",
			"An optimiser STAR file from a completed 2D classification. The corresponding model and data STAR files are read automatically.");
}

bool RelionJob::getCommandsSelect2DJob(std::string &outputname, std::vector<std::string> &commands,
		std::string &final_command, bool do_makedir, int job_counter, std::string &error_message)
{
	commands.clear();
	initialisePipeline(outputname, job_counter);

	FileName fn_opt = joboptions["fn_optimiser"].getString();
	if (fn_opt == "")
	{
		error_message = "ERROR: provide an optimiser STAR file from a 2D classification job.";
		return false;
	}

	label += ".filamentvote";
	inputNodes.push_back(Node(fn_opt, joboptions["fn_optimiser"].node_type));

	std::string command = "`which relion_select_2d_classes`";
	command += " --i " + fn_opt;
	command += " --o " + outputname;

	command += " " + joboptions["other_args"].getString();
	commands.push_back(command);
	return prepareFinalCommand(outputname, commands, final_command, do_makedir, error_message);
}

void RelionJob::initialiseCoOccurrenceJob()
{
	hidden_name = ".gui_cooccurrence";

	joboptions["fn_data_star"] = JobOption(
			"Class2D data STAR:",
			LABEL_CLASS2D_PARTS_HELIX, 1, "", "STAR files (*.star)",
			"The run_it025_data.star (or similar) output from a completed 2D classification job. "
			"Must contain _rlnClassNumber and _rlnHelicalTubeID columns.");

	joboptions["fn_mrcs"] = JobOption(
			"Class2D class images .mrcs:",
			std::string(""), "*.mrcs", "",
			"The class average stack produced by Class2D (e.g. run_it025_classes.mrcs). "
			"Displayed in the interactive cluster browser.");

	joboptions["fn_good_txt"] = JobOption(
			"Good classes list (optional):",
			std::string(""), "*.txt", "",
			"Output of the class triage step (good_classes.txt). "
			"If left blank, all classes found in the data STAR will be used.");

	joboptions["fn_refine3d_star"] = JobOption(
			"Refine3D run_data.star:",
			LABEL_REFINE3D_PARTS_HELIX, 1, "", "STAR files (*.star)",
			"The run_data.star from the Refine3D job whose particles you want to filter. "
			"One filtered STAR file per population is written to the output directory.");

	joboptions["min_segs"] = JobOption(
			"Min. segments per filament:",
			(float)20, (float)1, (float)500, (float)1,
			"Filaments contributing fewer than this many segments to any single class cluster "
			"are excluded from the membership vote and from all output STAR files.");
}

bool RelionJob::getCommandsCoOccurrenceJob(std::string &outputname, std::vector<std::string> &commands,
		std::string &final_command, bool do_makedir, int job_counter, std::string &error_message)
{
	commands.clear();
	initialisePipeline(outputname, job_counter);

	FileName fn_data = joboptions["fn_data_star"].getString();
	if (fn_data == "")
	{
		error_message = "ERROR: provide a Class2D data STAR file.";
		return false;
	}
	FileName fn_refine = joboptions["fn_refine3d_star"].getString();
	if (fn_refine == "")
	{
		error_message = "ERROR: provide a Refine3D run_data.star file.";
		return false;
	}
	FileName fn_mrcs = joboptions["fn_mrcs"].getString();
	if (fn_mrcs == "")
	{
		error_message = "ERROR: provide the Class2D class images .mrcs file.";
		return false;
	}

	inputNodes.push_back(Node(fn_data,   joboptions["fn_data_star"].node_type));
	inputNodes.push_back(Node(fn_refine, joboptions["fn_refine3d_star"].node_type));

	std::string command = "`which relion_python_cooccurrence`";
	command += " --i "             + fn_data;
	command += " --mrcs "          + fn_mrcs;
	command += " --refine3d_star " + fn_refine;
	command += " --o "             + outputname;

	FileName fn_good = joboptions["fn_good_txt"].getString();
	if (fn_good != "")
		command += " --good_txt " + fn_good;

	command += " --min_segs " + joboptions["min_segs"].getString();

	command += " " + joboptions["other_args"].getString();
	commands.push_back(command);

	// Register a placeholder output node; actual per-population files are written by the Python GUI
	outputNodes.push_back(Node(outputname + "particles_pop1.star", LABEL_COOCCURRENCE_PARTS));

	return prepareFinalCommand(outputname, commands, final_command, do_makedir, error_message);
}

void RelionJob::initialiseSelectJob()
{
	hidden_name = ".gui_select";

	joboptions["fn_model"] = JobOption("Select classes from job:", LABEL_OPTIMISER_CPIPE, 1, "", "STAR files (*_optimiser.star)", "A _optimiser.star (or for backwards compatibility also a _model.star) file from a previous 2D or 3D classification run to select classes from.");
	joboptions["fn_mic"] = JobOption("OR select from micrographs.star:", LABEL_MICS_CPIPE, 1, "", "STAR files (*.star)", "A micrographs.star file to select micrographs from.");
	joboptions["fn_data"] = JobOption("OR select from particles.star:", LABEL_PARTS_CPIPE, 1, "", "STAR files (*.star)", "A particles.star file to select individual particles from.");

	joboptions["do_recover_full_filaments"] = JobOption("Run recover full filaments after selection:", true, "If set to True, then after selecting particles (interactively or with automated 2D class selection), all segments of the filaments that are well represented in the selection are written to particles_fullfilaments_<fraction>.star, using relion_star_handler --recover_full_filaments. In interactive selection, this is done each time the selected particles are saved. Nothing is done for particles that are not helical segments (without rlnHelicalTubeID). To recover full filaments across multiple particle extraction jobs, run helicon images2star input.star output.star --selectCommonHelices target,star instead.");
	joboptions["min_fraction_threshold"] = JobOption("Min. fractions: ", 0.5, 0, 1, 0.05, "Only filaments with at least this fraction of their segments in the selection will be recovered. Set to 0 to recover all segments of every filament that has a selected segment.");
	joboptions["full_particle_star_file_path"] = JobOption("Full star file path:", LABEL_PARTS_CPIPE, 1, "", "STAR files (*.star)", "A particles.star file with all segments of the filaments. If nothing is given, the particles STAR file of the job that wrote the selected particle images is used (e.g. Extract/jobNNN/particles.star or Polish/jobNNN/shiny.star).");

	joboptions["do_class_ranker"] = JobOption("Automatically select 2D classes?", false, "If set to True, the class_ranker program will be used to make an automated class selection, based on the parameters below. This option only works when selecting classes from a relion_refine job (input optimiser.star on the I.O tab)");
	joboptions["rank_threshold"] = JobOption("Minimum threshold for auto-selection: ", 0.5, 0, 1, 0.05, "Only classes with a pre dicted threshold above this value will be selected.");
	joboptions["select_nr_parts"] = JobOption("Select at least this many particles: ", -1, -1, 10000, 500, "Even if they have scores below the minimum threshold, select at least this many particles with the best scores.");
	joboptions["select_nr_classes"] = JobOption("OR: select at least this many classes: ", -1, -1, 24, 1, "Even if they have scores below the minimum threshold, select at least this many classes with the best scores.");

	joboptions["do_recenter"] = JobOption("Re-center the class averages?", false, "This option is only used when selecting particles from 2D classes. The selected class averages will all re-centered on their center-of-mass. This is useful when you plane to use these class averages as templates for auto-picking.");
	joboptions["do_regroup"] = JobOption("Regroup the particles?", false, "If set to Yes, then the program will regroup the selected particles in 'more-or-less' the number of groups indicated below. For re-grouping from individual particle _data.star files, a _model.star file with the same prefix should exist, i.e. the particle star file should be generated by relion_refine");
	joboptions["nr_groups"] = JobOption("Approximate nr of groups: ", 1, 50, 20, 1, "It is normal that the actual number of groups may deviate a little from this number. ");

	joboptions["do_select_values"] = JobOption("Select based on metadata values?", false, "If set to Yes, the job will be non-interactive and the selected star file will be based only on the value of the corresponding metadata label. Note that this option is only valid for micrographs or particles STAR files.");
	joboptions["select_label"] = JobOption("Metadata label for subset selection:", (std::string)"rlnCtfMaxResolution", "This column from the input STAR file will be used for the subset selection.");
	joboptions["select_minval"] = JobOption("Minimum metadata value:",  (std::string)"-9999.", "Only lines in the input STAR file with the corresponding metadata value larger than or equal to this value will be included in the subset.");
	joboptions["select_maxval"] = JobOption("Maximum metadata value:",  (std::string)"9999.", "Only lines in the input STAR file with the corresponding metadata value smaller than or equal to this value will be included in the subset.");

	joboptions["do_discard"] = JobOption("OR: select on image statistics?", false, "If set to Yes, the job will be non-interactive and all images in the input star file that have average and/or stddev pixel values that are more than the specified sigma-values away from the ensemble mean will be discarded.");
	joboptions["discard_label"] = JobOption("Metadata label for images:", (std::string)"rlnImageName", "Specify which column from the input STAR contains the names of the images to be used to calculate the average and stddev values.");
	joboptions["discard_sigma"] = JobOption("Sigma-value for discarding images:", 4, 1, 10, 0.1, "Images with average and/or stddev values that are more than this many times the ensemble stddev away from the ensemble mean will be discarded.");

	joboptions["do_split"] = JobOption("OR: split into subsets?", false, "If set to Yes, the job will be non-interactive and the star file will be split into subsets as defined below.");
	joboptions["do_random"] = JobOption("Randomise order before making subsets?:", false, "If set to Yes, the input STAR file order will be randomised. If set to No, the original order in the input STAR file will be maintained.");
	joboptions["split_size"] = JobOption("Subset size: ", 100, 100, 10000, 100, "The number of lines in each of the output subsets. When this is -1, items are divided into a number of subsets specified in the next option.");
	joboptions["nr_split"] = JobOption("OR: number of subsets: ", -1, 1, 50, 1, "Give a positive integer to specify into how many equal-sized subsets the data will be divided. When the subset size is also specified, only this number of subsets, each with the specified size, will be written, possibly missing some items. When this is -1, all items are used, generating as many subsets as necessary.");

	joboptions["do_remove_duplicates"] = JobOption("OR: remove duplicates?", false, "If set to Yes, duplicated particles that are within a given distance are removed leaving only one. Duplicated particles are sometimes generated when particles drift into the same position during alignment. They inflate and invalidate gold-standard FSC calculation.");
	joboptions["duplicate_threshold"] = JobOption("Minimum inter-particle distance (A)", 30, 0, 1000, 1, "Particles within this distance are removed leaving only one.");
	joboptions["image_angpix"] = JobOption("Pixel size before extraction (A)", -1, -1, 10, 0.01, "The pixel size of particles (relevant to rlnOriginX/Y) is read from the STAR file. When the pixel size of the original micrograph used for auto-picking and extraction (relevant to rlnCoordinateX/Y) is different, specify it here. In other words, this is the pixel size after binning during motion correction, but before down-sampling during extraction.");

	joboptions["do_filaments"] = JobOption("OR: select filaments by dendrogram?", false, "If set to Yes, then the FilamentTools program by David Li will be used to perform a hierarchical clustering of the filaments, based on 2D class average assignments of their individual segments.");
	joboptions["dendrogram_threshold"] = JobOption("Dendrogram threshold: ", 0.85, 0, 1, 0.05, "Lower thresholds will produce more clusters; After the dendrogram has been calculated in the initial running of this job, subsequent continuation jobs can quickly test other threshold values. The output logfile.pdf can be visualised to follow the process until a good threshold has been achieved.");
	joboptions["dendrogram_minclass"] = JobOption("Minimum class size: ", -1000, -1000, 50000, 1000, "If set to a positive value, then particle star files with clusters that have at least this number of particles will be written out. Keep th default negative value for faster testing of the threshold.");
}

bool RelionJob::getCommandsSelectJob(std::string &outputname, std::vector<std::string> &commands,
		std::string &final_command, bool do_makedir, int job_counter, std::string &error_message)
{
	commands.clear();
	initialisePipeline(outputname, job_counter);
	std::string command;

	if (joboptions["fn_model"].getString() == "" &&
			joboptions["fn_mic"].getString() == "" && joboptions["fn_data"].getString() == "")
	{
		// Nothing was selected...
		error_message = "Please select an input file.";
		return false;
	}

	// Selected particles from which the full filaments can be recovered
	FileName fn_selected_parts = "";
	// relion_display saves the selection whenever the user asks, from a window that runs in the background,
	// so it recovers the full filaments itself after each save
	bool do_recover_in_display = false;

	int c = 0;
	if (joboptions["do_select_values"].getBoolean()) c++;
	if (joboptions["do_discard"].getBoolean()) c++;
	if (joboptions["do_split"].getBoolean()) c++;
	if (joboptions["do_remove_duplicates"].getBoolean()) c++;
	if (joboptions["do_filaments"].getBoolean()) c++;
	if (c > 1)
	{
		error_message = "You cannot do many tasks simultaneously...";
		return false;
	}

	if (joboptions["do_filaments"].getBoolean())
	{
		label += ".filamentsdendrogram";
		command="`which relion_filament_selection`";

		if (joboptions["fn_mic"].getString() != "" || joboptions["fn_data"].getString() != "")
		{
			error_message = "ERROR: Filament selection by dendrogram analysis is only possible for optimiser STAR files...";
			return false;
		}

		if (joboptions["fn_model"].getString() == "")
		{
			error_message = "ERROR: Filament selection by dendrogram analysis needs an optimiser STAR file...";
			return false;
		}

 		Node node(joboptions["fn_model"].getString(), joboptions["fn_model"].node_type);
		inputNodes.push_back(node);

		FileName fn_out = outputname + "run_optimiser.star";
		Node node2(fn_out, LABEL_SELECT_OPT);
		outputNodes.push_back(node2);

		Node node3(outputname + "logfile.pdf", LABEL_SELECT_LOG);
		outputNodes.push_back(node3);

		command += " -i " + joboptions["fn_model"].getString();
		command += " -o " + outputname;
		command += " -t " + joboptions["dendrogram_threshold"].getString();
		command += " -c " + joboptions["dendrogram_minclass"].getString();

	}
	else if (joboptions["do_remove_duplicates"].getBoolean())
	{

		label += ".removeduplicates";

		// Remove duplicates
		command="`which relion_star_handler`";

		if (joboptions["fn_mic"].getString() != "" || joboptions["fn_model"].getString() != "")
		{
			error_message = "ERROR: Duplicate removal is only possible for particle STAR files...";
			return false;
		}

		if (joboptions["fn_data"].getString() == "")
		{
			error_message = "ERROR: Duplicate removal needs a particle STAR file...";
			return false;
		}

		Node node(joboptions["fn_data"].getString(), joboptions["fn_data"].node_type);
		inputNodes.push_back(node);
		command += " --i " + joboptions["fn_data"].getString();

		FileName fn_out = outputname+"particles.star";
		Node node2(fn_out, LABEL_SELECT_PARTS);
		outputNodes.push_back(node2);
		command += " --o " + fn_out;

		command += " --remove_duplicates " + joboptions["duplicate_threshold"].getString();
		if (joboptions["image_angpix"].getNumber(error_message) > 0)
			command += " --image_angpix " + joboptions["image_angpix"].getString();
		if (error_message != "") return false;

	}
	else if (joboptions["do_select_values"].getBoolean() || joboptions["do_discard"].getBoolean() || joboptions["do_split"].getBoolean())
	{
		// Value-based selection
		command="`which relion_star_handler`";

		if (joboptions["fn_model"].getString() != "")
		{
			error_message = "ERROR: Value-selection or subset splitting is only possible for micrograph or particle STAR files...";
			return false;
		}

		FileName fn_out;
		if (joboptions["fn_mic"].getString() != "")
		{
			Node node(joboptions["fn_mic"].getString(), joboptions["fn_mic"].node_type);
			inputNodes.push_back(node);
			command += " --i " + joboptions["fn_mic"].getString();
			fn_out = outputname+"micrographs.star";

		}
		else if (joboptions["fn_data"].getString() != "")
		{
			Node node(joboptions["fn_data"].getString(), joboptions["fn_data"].node_type);
			inputNodes.push_back(node);
			command += " --i " + joboptions["fn_data"].getString();
			fn_out = outputname+"particles.star";
		}
		command += " --o " + fn_out;

		if (joboptions["do_select_values"].getBoolean() || joboptions["do_discard"].getBoolean())
		{

			if (joboptions["fn_mic"].getString() != "")
			{
				Node node2(fn_out, LABEL_SELECT_MICS);
				outputNodes.push_back(node2);
			}
			else if (joboptions["fn_data"].getString() != "")
			{
				Node node2(fn_out, LABEL_SELECT_PARTS);
				outputNodes.push_back(node2);
			}

			if (joboptions["do_select_values"].getBoolean())
			{
				label += ".onvalue";

				command += " --select " + joboptions["select_label"].getString();
				command += " --minval " + joboptions["select_minval"].getString();
				command += " --maxval " + joboptions["select_maxval"].getString();
			}
			else if (joboptions["do_discard"].getBoolean())
			{
				label += ".discard";

				command += " --discard_on_stats ";
				command += " --discard_label " + joboptions["discard_label"].getString();
				command += " --discard_sigma " + joboptions["discard_sigma"].getString();
			}

		}
		else if (joboptions["do_split"].getBoolean())
		{

			label += ".split";

			int nr_split=0;
			command += " --split ";
			if (joboptions["do_random"].getBoolean())
			{
				command += " --random_order ";
			}

			if (joboptions["nr_split"].getNumber(error_message) <= 0 && joboptions["split_size"].getNumber(error_message) <= 0
					&& !joboptions["nr_split"].isSchedulerVariable() && !joboptions["split_size"].isSchedulerVariable())
			{
				error_message = "ERROR: When splitting the input STAR file into subsets, set nr_split and/or split_size to a positive value";
				return false;
			}

			if (joboptions["nr_split"].getNumber(error_message) > 0 && !joboptions["nr_split"].isSchedulerVariable())
			{
				if (error_message != "") return false;

				nr_split = joboptions["nr_split"].getNumber(error_message);
				command += " --nr_split " + joboptions["nr_split"].getString();
			}
			if (joboptions["split_size"].getNumber(error_message) > 0 && !joboptions["split_size"].isSchedulerVariable())
			{
				if (error_message != "") return false;

				command += " --size_split " + joboptions["split_size"].getString();
			}

			// As of relion-3.1, star_handler will write out a star file with the output nodes, which will be read by the pipeliner
		}
	}
	else
	{

		// Automated 2D class selection through the class_ranker
		if (joboptions["do_class_ranker"].getBoolean())
		{

			label += ".class2dauto";

			if (joboptions["fn_model"].getString() == "")
			{
				error_message = "ERROR: When using automatically selecting 2D classes, one needs to provide an optimiser.star file";
				return false;
			}

			if (joboptions["do_regroup"].getBoolean() || joboptions["do_recenter"].getBoolean())
			{
				error_message = "ERROR: regrouping and recentering have not been implemented in class_ranker.";
				return false;
			}

			command = "`which relion_class_ranker`";

			// input
			command += " --opt " + joboptions["fn_model"].getString();
			Node node(joboptions["fn_model"].getString(), joboptions["fn_model"].node_type);
			inputNodes.push_back(node);

			//output
			command += " --o " + outputname + " --fn_sel_parts particles.star --fn_sel_classavgs class_averages.star";

			if (joboptions["select_nr_parts"].getNumber(error_message) > 0)
			{
				command += " --select_min_nr_particles " + joboptions["select_nr_parts"].getString();
			}
			else if (joboptions["select_nr_classes"].getNumber(error_message) > 0)
			{
				command += " --select_min_nr_classes " + joboptions["select_nr_classes"].getString();
			}

			FileName fn_parts = outputname+"particles.star";
			Node node2(fn_parts, LABEL_SELECT_PARTS);
			outputNodes.push_back(node2);
			fn_selected_parts = fn_parts;

			FileName fn_imgs = outputname+"class_averages.star";
			Node node3(fn_imgs, LABEL_SELECT_CLAVS);
			outputNodes.push_back(node3);

			// Also save optimiser.star, which could be used for next manual selection (but ordered for examples on the new scores)
			command += " --fn_root rank";

			// Only save the 2D class averages for 2D jobs
			FileName fn_opt = outputname+"rank_optimiser.star";
			Node node4(fn_opt, LABEL_SELECT_OPT);
			outputNodes.push_back(node4);

			// perform the actual prediction and selection
			command += " --do_granularity_features ";
			command += " --auto_select ";
			command += " --min_score " + joboptions["rank_threshold"].getString();
		}
		else
		{

			// Interactive selection
			label += ".interactive";

			command="`which relion_display`";
			do_recover_in_display = true;

			// I/O
			if (joboptions["fn_model"].getString() != "")
			{

				command += " --gui --i " + joboptions["fn_model"].getString();
				Node node(joboptions["fn_model"].getString(), joboptions["fn_model"].node_type);
				inputNodes.push_back(node);

				FileName fn_parts = outputname+"particles.star";
				command += " --allow_save --fn_parts " + fn_parts;
				Node node2(fn_parts, LABEL_SELECT_PARTS);
				outputNodes.push_back(node2);
				fn_selected_parts = fn_parts;

				// Only save the 2D class averages for 2D jobs (normal Class2D or from David's filament selection program)
				FileName fnt = joboptions["fn_model"].getString();
				if (fnt.contains("Class2D/") || ( fnt.contains("Select/") && fnt.contains("run_optimiser.star") ) )
				{
					FileName fn_imgs = outputname+"class_averages.star";
					command += " --fn_imgs " + fn_imgs;
					Node node3(fn_imgs, LABEL_SELECT_CLAVS);
					outputNodes.push_back(node3);

					if (joboptions["do_recenter"].getBoolean())
					{
						command += " --recenter ";
					}
				}
			}
			else if (joboptions["fn_mic"].getString() != "")
			{
				command += " --gui --i " + joboptions["fn_mic"].getString();
				Node node(joboptions["fn_mic"].getString(), joboptions["fn_mic"].node_type);
				inputNodes.push_back(node);

				FileName fn_mics = outputname+"micrographs.star";
				command += " --allow_save --fn_imgs " + fn_mics;
				Node node2(fn_mics, LABEL_SELECT_MICS);
				outputNodes.push_back(node2);
			}
			else if (joboptions["fn_data"].getString() != "")
			{
				command += " --gui --i " + joboptions["fn_data"].getString();
				Node node(joboptions["fn_data"].getString(), joboptions["fn_data"].node_type);
				inputNodes.push_back(node);

				FileName fn_parts = outputname+"particles.star";
				command += " --allow_save --fn_imgs " + fn_parts;
				Node node2(fn_parts, LABEL_SELECT_PARTS);
				outputNodes.push_back(node2);
				fn_selected_parts = fn_parts;
			}
		}
	}

	// Re-grouping
	if (joboptions["do_regroup"].getBoolean())
	{
		if (joboptions["fn_model"].getString() == "")
		{
			error_message = "Re-grouping only works for model.star/optimiser.star files...";
			return false;
		}
		command += " --regroup " + joboptions["nr_groups"].getString();
	}

	// Other arguments
	command += " " + joboptions["other_args"].getString();

	// Recover the full filaments from the selected helical segments
	std::string ff_command = "";
	if (joboptions["do_recover_full_filaments"].getBoolean() && fn_selected_parts != "")
	{
		const std::string min_fraction = joboptions["min_fraction_threshold"].getString();
		const FileName fn_full_star = joboptions["full_particle_star_file_path"].getString();
		FileName fn_full_filaments = outputname + "particles_fullfilaments_" + min_fraction + ".star";
		if (do_recover_in_display)
		{
			command += " --fn_full_filaments " + fn_full_filaments + " --full_filaments_min_fraction " + min_fraction;
			if (fn_full_star != "")
				command += " --full_filaments_star " + fn_full_star;
		}
		else
		{
			// The selection program has finished when this runs
			ff_command = "`which relion_star_handler` --recover_full_filaments";
			ff_command += " --i " + fn_selected_parts + " --o " + fn_full_filaments;
			ff_command += " --min_fraction " + min_fraction;
			if (fn_full_star != "")
				ff_command += " --full_star " + fn_full_star;
		}

		if (fn_full_star != "")
		{
			Node node(fn_full_star, joboptions["full_particle_star_file_path"].node_type);
			inputNodes.push_back(node);
		}
		Node node(fn_full_filaments, LABEL_SELECT_PARTS);
		outputNodes.push_back(node);
	}

	commands.push_back(command);
	if (ff_command != "")
		commands.push_back(ff_command);

	// With two commands, only the last one may mark the job as finished
	return prepareFinalCommand(outputname, commands, final_command, do_makedir, error_message,
	                           false, 1, ff_command != "");
}

void RelionJob::initialiseClass2DConsensusJob()
{
	hidden_name = ".gui_class2d_consensus";
	joboptions["fn_optimiser"] = JobOption("Parallel Class2D optimiser:", LABEL_CLASS2D_OPT, 1, "", "STAR Files (*_optimiser.star)",
		"Select any runNNN_itXXX_optimiser.star from a completed parallel Class2D job. All sibling replicas at the same iteration will be included automatically.");
	joboptions["consensus_method"] = JobOption("Consensus assignment method:", job_consensus_method_options, 0,
		"Categorical EM is the default. Experimental sparse NMF uses equal replica weights and normalized memberships, not posterior probabilities. Its dense membership factors require up to 8 * particles * consensus classes bytes; additional workspace is reported at runtime. NMF tuning is available through relion_class2d_consensus CLI options.");
	joboptions["nr_classes"] = JobOption("Number of consensus classes:", 0, 0, 200, 1,
		"0 inherits the source model class count; otherwise enter an integer at least 2. The number of occupied classes can be smaller. Identical source label patterns cannot be subdivided.");
	joboptions["random_seed"] = JobOption("Initialization random seed:", std::string("1"),
		"Positive integer seed for fresh images constructed from consensus members. No upstream images or fitted poses initialize refinement; supported priors are preserved.");
	joboptions["nr_iter"] = JobOption("Number of refinement iterations:", 25, 1, 50, 1,
		"Number of EM iterations to refine consensus class averages, keeping every particle in its assigned consensus class. Any positive integer is accepted, including values above the slider range.");
	joboptions["do_helical_types"] = JobOption("Consensus helical types?", envFlagDefaultOn("RELION_CONSENSUS_HELICAL_TYPES"),
		"Helical Class2D replicas only: if set to Yes (the default unless RELION_CONSENSUS_HELICAL_TYPES=0), the helical types of the filaments are found again across the replicas from their classes, using the most types on which the replicas agree, and written as rlnHelicalType. The types of a single run are checked only on parts of the same classification; replicas redo the classification. If set to No, no types are written.");
	joboptions["helical_types_max"] = JobOption("Max consensus types:", std::string("10"), "With Consensus helical types: maximum number of helical types searched across replicas (--types_max, integer >= 2).");
	joboptions["helical_types_jaccard"] = JobOption("Min replica Jaccard:", std::string("0.6"), "With Consensus helical types: minimum filament Jaccard index across replicas required for every type (--types_jaccard, in (0, 1]).");
	joboptions["do_reset_alignments"] = JobOption("Legacy reset alignments (ignored):", true,
		"Accepted for old job files. Fresh initialization always resets fitted poses and preserves supported priors.");

	joboptions["nr_pool"] = JobOption("Number of pooled particles:", 3, 1, 16, 1, "Number of particles read together per refinement thread.");
	joboptions["do_parallel_discio"] = JobOption("Use parallel disc I/O?", true, "Let all MPI followers read particle images directly.");
	joboptions["do_preread_images"] = JobOption("Pre-read all particles into RAM?", false, "Read particle images into memory before the frozen-class refinement.");
	const char *default_scratch = getenv("RELION_SCRATCH_DIR");
	if (default_scratch == NULL) default_scratch = DEFAULTSCRATCHDIR;
	joboptions["scratch_dir"] = JobOption("Copy particles to scratch directory:", std::string(default_scratch), "Use fast local storage for the frozen-class refinement.");
	const char *default_cache = getenv("RELION_CACHE_DIRECTORY");
	if (default_cache == NULL) default_cache = "";
	joboptions["cache_dir"] = JobOption("Local SSD cache directory:", std::string(default_cache), "Persistent particle-stack cache used by the frozen-class refinement.");
	joboptions["cache_copy_threads"] = JobOption("Cache copy threads:", std::string("4"), "Number of parallel cache copy threads.");
	joboptions["keep_all_iter"] = JobOption("Keep all iterations?", keepAllIterationsDefault(), "If set to No (the default), the files of each iteration are deleted once the next iteration has been written, keeping only the last iteration, plus iteration 0 (the prepared initial reference) of a job that starts from a reference. This saves most of the disk space of a classification or refinement. Set to Yes to keep every iteration, e.g. to continue from an earlier one. The default can be set with the environment variable RELION_KEEP_ALL_ITERATIONS.");
	joboptions["do_combine_thru_disc"] = JobOption("Combine iterations through disc?", false, "Combine MPI weighted sums through disk instead of the network.");
	joboptions["use_gpu"] = JobOption("Use GPU acceleration?", false, "Use the configured accelerator for the frozen-class refinement.");
	joboptions["gpu_ids"] = JobOption("Which GPUs to use:", std::string(""), "MPI processes are separated by ':' and threads by ','. Leave empty for automatic mapping.");
}

static bool appendAutoMaskCommand(std::map<std::string, JobOption> &joboptions, std::string &cmd, std::string &error_message)
{
	if (joboptions["do_auto_mask"].getBoolean())
	{
		joboptions["auto_mask_start_res"].getNumber(error_message);
		joboptions["auto_mask_soft"].getNumber(error_message);
		joboptions["auto_mask_mass"].getNumber(error_message);
		if (error_message != "") return false;
		cmd += " --auto_mask --auto_mask_start_res " + joboptions["auto_mask_start_res"].getString()
		     + " --auto_mask_soft " + joboptions["auto_mask_soft"].getString()
		     + " --auto_mask_mass " + joboptions["auto_mask_mass"].getString();
	}
	else
		cmd += " --dont_auto_mask";
	return true;
}

bool RelionJob::getCommandsClass2DConsensusJob(std::string &outputname, std::vector<std::string> &commands,
		std::string &final_command, bool do_makedir, int job_counter, std::string &error_message)
{
	commands.clear();
	initialisePipeline(outputname, job_counter);
	const std::string method_option = joboptions["consensus_method"].getString();
	if (method_option != job_consensus_method_options[0] && method_option != job_consensus_method_options[1])
	{
		error_message = "ERROR: unknown consensus assignment method.";
		return false;
	}
	const std::string method = method_option == job_consensus_method_options[0] ? "categorical_em" : "sparse_nmf";

	long long nr_iter_value = 0;
	if (!parseStrictInteger(joboptions["nr_iter"].getString(), nr_iter_value) || nr_iter_value < 1 || nr_iter_value > INT_MAX)
	{
		error_message = "ERROR: number of consensus refinement iterations must be a positive integer no greater than " + integerToString(INT_MAX) + ".";
		return false;
	}
	const int nr_iter = (int)nr_iter_value;
	long long requested_classes = 0, seed = 0;
	if (!parseStrictInteger(joboptions["nr_classes"].getString(), requested_classes) ||
		requested_classes < 0 || requested_classes == 1 || requested_classes > INT_MAX)
	{
		error_message = "ERROR: consensus classes must be 0 (inherit) or an integer at least 2, no greater than INT_MAX.";
		return false;
	}
	if (!parseStrictInteger(joboptions["random_seed"].getString(), seed) || seed < 1 || seed > INT_MAX)
	{
		error_message = "ERROR: initialization random seed must be a positive integer no greater than INT_MAX.";
		return false;
	}
	const std::string optimiser = joboptions["fn_optimiser"].getString();
	if (optimiser.empty())
	{
		error_message = "ERROR: provide an optimiser from a parallel Class2D job.";
		return false;
	}
	const std::string::size_type slash = optimiser.find_last_of("/\\");
	const std::string directory = slash == std::string::npos ? "" : optimiser.substr(0, slash + 1);
	const std::string basename = slash == std::string::npos ? optimiser : optimiser.substr(slash + 1);
	const std::string::size_type iteration_pos = basename.find("_it");
	const std::string optimiser_suffix = "_optimiser.star";
	const std::string::size_type optimiser_pos = basename.find(optimiser_suffix);
	if (basename.size() < 6 || basename.substr(0, 3) != "run" || iteration_pos != 6 ||
		optimiser_pos == std::string::npos || optimiser_pos <= iteration_pos + 3 ||
		optimiser_pos + optimiser_suffix.size() != basename.size())
	{
		error_message = "ERROR: expected a runNNN_itXXX_optimiser.star input.";
		return false;
	}
	long long selected_run = 0, selected_iteration = 0;
	if (!parseStrictInteger(basename.substr(3, 3), selected_run) || selected_run < 1 ||
		!parseStrictInteger(basename.substr(iteration_pos + 3, optimiser_pos - iteration_pos - 3), selected_iteration) || selected_iteration < 1)
	{
		error_message = "ERROR: invalid replica or iteration number in optimiser filename.";
		return false;
	}

	RelionJob source_job;
	source_job.clear();
	bool source_continue = false;
	if (!source_job.read(directory + "job.star", source_continue, true) || source_job.type != PROC_2DCLASS)
	{
		error_message = "ERROR: cannot read the source parallel Class2D job.star.";
		return false;
	}
	long long nr_runs_value = 0;
	if (!parseStrictInteger(source_job.joboptions["nr_parallel_runs"].getString(), nr_runs_value) || nr_runs_value < 2 || nr_runs_value > 999)
	{
		error_message = "ERROR: source Class2D job does not contain at least two parallel replicas.";
		return false;
	}
	if (selected_run > nr_runs_value)
	{
		error_message = "ERROR: selected optimiser run number exceeds the source replica count.";
		return false;
	}
	const int nr_runs = (int)nr_runs_value;
	int source_classes = 0;
	try
	{
		MetaDataTable source_optimiser, source_model;
		source_optimiser.read(optimiser, "optimiser_general");
		FileName model;
		if (!source_optimiser.getValue(EMDL_OPTIMISER_MODEL_STARFILE, model))
			REPORT_ERROR("Missing model path in source optimiser");
		source_model.read(model, "model_general");
		int dimension = 0;
		if (!source_model.getValue(EMDL_MLMODEL_NR_CLASSES, source_classes) || source_classes < 2 ||
			!source_model.getValue(EMDL_MLMODEL_DIMENSIONALITY, dimension) || dimension != 2)
			REPORT_ERROR("Invalid class count or dimensionality in source model");
	}
	catch (RelionError &error)
	{
		error_message = "ERROR: cannot read the completed source 2D model: " + error.msg;
		return false;
	}
	const int nr_classes = requested_classes == 0 ? source_classes : (int)requested_classes;

	const std::string replica_suffix = basename.substr(6);
	for (int run = 0; run < nr_runs; ++run)
		inputNodes.push_back(Node(directory + "run" + integerToString(run + 1, 3) + replica_suffix,
			joboptions["fn_optimiser"].node_type));
	commands.push_back("`which relion_class2d_consensus` --i " + optimiser +
		" --nr_runs " + integerToString(nr_runs) + " --K " + integerToString(nr_classes) + " --o " + outputname + "consensus --j " + joboptions["nr_threads"].getString());
	commands.back() += " --method " + method;
	long long tmax_val = 0;
	if (!parseStrictInteger(joboptions["helical_types_max"].getString(), tmax_val) || tmax_val < 2 || tmax_val > INT_MAX)
	{
		error_message = "ERROR: maximum consensus helical types must be an integer at least 2.";
		return false;
	}
	RFLOAT jacc_val = joboptions["helical_types_jaccard"].getNumber(error_message);
	if (error_message != "") return false;
	if (jacc_val <= 0. || jacc_val > 1.)
	{
		error_message = "ERROR: minimum replica Jaccard index must be between 0 and 1.";
		return false;
	}
	// Emitted either way, so that the job does what the GUI shows whatever RELION_CONSENSUS_HELICAL_TYPES says
	commands.back() += (joboptions["do_helical_types"].getBoolean() && source_job.joboptions["do_helix"].getBoolean()) ?
		(" --helical_types --types_max " + integerToString((int)tmax_val) + " --types_jaccard " + floatToString(jacc_val)) :
		" --dont_helical_types";
	if (!joboptions["do_reset_alignments"].getBoolean())
		commands.back() += " --legacy_keep_alignments";

	std::string refine = joboptions["nr_mpi"].getNumber(error_message) > 1 ? "`which relion_refine_mpi`" : "`which relion_refine`";
	if (error_message != "") return false;
	refine += " --i " + outputname + "consensus_data.star";
	refine += " --o " + outputname + "run --K " + integerToString(nr_classes);
	refine += " --random_seed " + integerToString((int)seed);
	refine += " --iter " + integerToString(nr_iter) + " --fix_classes --flatten_solvent --norm --scale --pad 2 --oversampling 1";

	if (source_job.joboptions["do_ctf_correction"].getBoolean())
	{
		refine += " --ctf";
		if (source_job.joboptions["ctf_intact_first_peak"].getBoolean()) refine += " --ctf_intact_first_peak";
	}
	refine += " --tau2_fudge " + source_job.joboptions["tau_fudge"].getString();
	refine += " --particle_diameter " + source_job.joboptions["particle_diameter"].getString();
	if (source_job.joboptions["do_zero_mask"].getBoolean()) refine += " --zero_mask";
	if (source_job.joboptions["highres_limit"].getNumber(error_message) > 0)
		refine += " --strict_highres_exp " + source_job.joboptions["highres_limit"].getString();
	if (error_message != "") return false;
	if (source_job.joboptions["do_center"].getBoolean()) refine += " --center_classes";
	else refine += " --dont_center_classes";
	if (source_job.joboptions.find("do_auto_mask") != source_job.joboptions.end())
	{
		if (!appendAutoMaskCommand(source_job.joboptions, refine, error_message))
			return false;
	}
	refine += " --psi_step " + floatToString(source_job.joboptions["psi_sampling"].getNumber(error_message) * 2.);
	refine += " --offset_range " + source_job.joboptions["offset_range"].getString();
	refine += " --offset_step " + floatToString(source_job.joboptions["offset_step"].getNumber(error_message) * 2.);
	if (error_message != "") return false;
	if (source_job.joboptions["allow_coarser"].getBoolean()) refine += " --allow_coarser_sampling";

	if (source_job.joboptions["do_helix"].getBoolean())
	{
		label += ".helical";
		refine += " --helical_outer_diameter " + source_job.joboptions["helical_tube_outer_diameter"].getString();
		const bool has_cyl = source_job.joboptions.find("helical_cylindrical_mask") != source_job.joboptions.end();
		const bool cyl = !has_cyl || source_job.joboptions["helical_cylindrical_mask"].getBoolean();
		if (has_cyl)
			refine += cyl ? " --helical_cylindrical_mask" : " --dont_helical_cylindrical_mask";
		if (source_job.joboptions.find("helical_auto_diameter") != source_job.joboptions.end())
			refine += (cyl && source_job.joboptions["helical_auto_diameter"].getBoolean()) ? " --helical_auto_diameter" : " --dont_helical_auto_diameter";
		refine += " --no_init_blobs";
		if (source_job.joboptions["do_bimodal_psi"].getBoolean()) refine += " --bimodal_psi";
		else refine += " --dont_bimodal_psi";
		refine += " --sigma_psi " + floatToString(source_job.joboptions["range_psi"].getNumber(error_message) / 3.);
		if (source_job.joboptions["do_restrict_xoff"].getBoolean())
			refine += " --helix --helical_rise_initial " + source_job.joboptions["helical_rise"].getString();
		if (error_message != "") return false;
	}

	if (!joboptions["do_combine_thru_disc"].getBoolean()) refine += " --dont_combine_weights_via_disc";
	// Emitted either way, so that the job does what the GUI shows whatever RELION_KEEP_ALL_ITERATIONS says
	refine += joboptions["keep_all_iter"].getBoolean() ? " --keep_all_iterations" : " --dont_keep_all_iterations";
	if (!joboptions["do_parallel_discio"].getBoolean()) refine += " --no_parallel_disc_io";
	if (joboptions["do_preread_images"].getBoolean()) refine += " --preread_images";
	else if (!joboptions["scratch_dir"].getString().empty()) refine += " --scratch_dir " + joboptions["scratch_dir"].getString();
	if (!joboptions["cache_dir"].getString().empty())
		refine += " --cache_dir " + joboptions["cache_dir"].getString() + " --cache_copy_threads " + joboptions["cache_copy_threads"].getString();
	refine += " --pool " + joboptions["nr_pool"].getString();
	refine += " --j " + joboptions["nr_threads"].getString();
	if (joboptions["use_gpu"].getBoolean()) refine += " --gpu \"" + joboptions["gpu_ids"].getString() + "\"";

	const std::string other = joboptions["other_args"].getString();
	const char *reserved[] = {"--i", "--ref", "--o", "--K", "--iter", "--continue", "--grad", "--fix_classes",
		"--random_seed", "--som", "--sigma", "--skip_align", "--skip_rotate", "--firstiter_cc", "--auto_refine", "--split_random_halves"};
	for (size_t i = 0; i < sizeof(reserved) / sizeof(reserved[0]); ++i)
		if (containsCommandLineOption(other, reserved[i]))
		{
			error_message = "ERROR: Additional arguments may not override " + std::string(reserved[i]) + ".";
			return false;
		}
	refine += " " + other;
	commands.push_back(refine);

	outputNodes.push_back(Node(outputname + "consensus_data.star", LABEL_CLASS2D_PARTS));
	std::vector<Node> final_nodes = getOutputNodesRefine(outputname + "run", "Class2D", nr_iter, nr_classes, 2, 1, false);
	outputNodes.insert(outputNodes.end(), final_nodes.begin(), final_nodes.end());
	return prepareFinalCommand(outputname, commands, final_command, do_makedir, error_message, false, 1, true);
}

void RelionJob::initialiseHelixSubclassifyJob()
{
	hidden_name = ".gui_helix_subclassify";

	// I/O & Typing
	joboptions["fn_img"] = JobOption("Input Stage-1 particles STAR:", LABEL_PARTS_CPIPE, 1, "", "STAR files (*.star)",
		"Stage-1 _data.star (or _optimiser.star) containing helical segments with rlnCoordinateX, rlnCoordinateY, rlnMicrographName (and optionally rlnHelicalType from a Helical types Class2D job).");
	joboptions["do_retype"] = JobOption("Re-estimate helical types?", false,
		"If set to Yes (--retype), re-run HelicalContext HMM typing + twist-rate splitting even if rlnHelicalType is already present in the input STAR file.");
	joboptions["do_hierarchical"] = JobOption("Hierarchical typing?", envFlagDefaultOn("RELION_HELICAL_HIERARCHICAL"),
		"If set to Yes (--hierarchical), run recursive hierarchical tree splitting + twist-rate refinement during Stage-1 typing (default Yes unless RELION_HELICAL_HIERARCHICAL=0 or --dont_hierarchical).");
	joboptions["types_min"] = JobOption("Min helical types:", std::string("2"),
		"Minimum number of helical types when running Stage-1 typing (--types).");
	joboptions["types_max"] = JobOption("Max helical types:", std::string("10"),
		"Maximum number of helical types searched by cross-validation + twist-rate splitting (--types_max). Set equal to Min types for a fixed count.");
	joboptions["types_agree"] = JobOption("Min fold agreement (ARI):", std::string("0.75"),
		"Minimum 3-fold filament agreement (adjusted Rand index, 0 to 1) required when selecting the number of helical types (--types_agree).");
	joboptions["min_segs"] = JobOption("Min segments per type:", 20, 5, 500, 5,
		"Minimum number of non-junk segments required in a polymorph type to run Stage-2 sub-classification (--min_segs).");
	joboptions["do_prepare_only"] = JobOption("Prepare virtual stacks only?", false,
		"If set to Yes (--prepare_only), write re-centered virtual .vstack descriptors, per-type STAR files, and stage2_commands.sh without running Stage-2 relion_refine.");

	// Extraction
	joboptions["extract_size"] = JobOption("Micrograph box size (pix, -1=auto):", std::string("-1"),
		"Extraction box size in original micrograph pixels (--extract_size, even integer >= 16, or -1 to match the Stage-1 field of view).");
	joboptions["scale_size"] = JobOption("Re-scaled box size (pix, -1=none):", std::string("-1"),
		"Stage-2 output box size in pixels (--scale, even integer >= 16, or -1 for unbinned --extract_size).");
	joboptions["angpix"] = JobOption("Micrograph pixel size (A, -1=auto):", std::string("-1"),
		"Original micrograph pixel size in Angstroms (--angpix, or -1 to read from optics / micrograph header).");
	joboptions["do_premultiply"] = JobOption("Premultiply virtual stacks by CTF?", true,
		"If set to Yes, premultiply virtual particles by their CTF in an expanded defocus-aware box when CTF metadata are available (--auto_premultiply_ctf); No emits --dont_premultiply_ctf.");
	joboptions["ctf_intact_first_peak"] = JobOption("Ignore CTFs until first peak?", false,
		"If set to Yes (--ctf_intact_first_peak), keep CTFs intact up to the first peak during premultiplication and Stage 2.");
	joboptions["do_invert"] = JobOption("Invert contrast?", true,
		"Invert particle contrast during virtual extraction (standard for cryo-EM; No emits --dont_invert_contrast).");
	joboptions["do_float16"] = JobOption("Write float16 virtual stacks?", true,
		"Store/round virtual particle stacks as float16 (No emits --dont_float16 for float32).");

	// Classification
	joboptions["nr_classes"] = JobOption("Sub-classes per type:", 12, 2, 100, 1,
		"Number of Stage-2 2D sub-classes per polymorph type (--K).");
	joboptions["nr_iter"] = JobOption("Number of EM iterations:", 25, 1, 50, 1,
		"Number of Stage-2 EM iterations per polymorph type (--iter).");
	joboptions["tau_fudge"] = JobOption("Regularisation parameter T:", std::string("2"),
		"Regularisation parameter T passed to Stage-2 relion_refine (--tau2_fudge).");
	joboptions["random_seed"] = JobOption("Base random seed:", std::string("1"),
		"Base random seed (--random_seed; type T uses random_seed + T).");
	joboptions["particle_diameter"] = JobOption("Mask diameter (A):", std::string("-1"),
		"Mask diameter in Angstroms (--particle_diameter; -1 uses 90% of the Stage-2 box).");
	joboptions["helical_tube_outer_diameter"] = JobOption("Outer tube diameter (A):", std::string("220"),
		"Helical outer tube diameter in Angstroms (--outer_diameter).");
	joboptions["helical_rise"] = JobOption("Helical rise (A):", std::string("4.75"),
		"Helical rise in Angstroms for longitudinal offset restriction (--rise; <= 0 disables).");
	joboptions["highres_limit"] = JobOption("Limit resolution E-step to (A):", std::string("-1"),
		"High-resolution limit for Stage-2 alignment in Angstroms (--highres_limit; -1 for unlimited).");
	joboptions["psi_sampling"] = JobOption("In-plane psi step (deg):", std::string("2"),
		"Stage-2 relion_refine psi sampling step in degrees before oversampling=1 (--psi_step).");
	joboptions["sigma_psi"] = JobOption("Local psi sigma (deg):", std::string("4"),
		"Local psi prior sigma around the smoothed Stage-1 filament tangent and resolved polarity (--sigma_psi).");
	joboptions["do_bimodal_psi"] = JobOption("Keep bimodal psi search?", false,
		"Keep bimodal +/-180 deg psi search in Stage 2 instead of trusting Stage-1 resolved polarity (--bimodal_psi).");
	joboptions["offset_range"] = JobOption("Offset search range (pix):", std::string("3"),
		"Stage-2 translational search range in output pixels (--offset_range).");
	joboptions["offset_step"] = JobOption("Offset search step (pix):", std::string("1"),
		"Stage-2 translational search step in output pixels before oversampling=1 (--offset_step).");
	joboptions["helical_context_weight"] = JobOption("Stage-2 context weight:", 0.5, 0., 2., 0.1,
		"Local helical context prior weight in Stage-2 EM refinement (--helical_context_weight; 0 disables).");
	joboptions["do_auto_mask"] = JobOption("Use automatic masks?", true,
		"If set to Yes (--auto_mask, default), compute 2D contour masks from class averages once they reach the start resolution.");
	joboptions["auto_mask_start_res"] = JobOption("Automatic masks from (A):", std::string("15"),
		"Start resolution in Angstroms for Stage-2 2D contour auto-masking (--auto_mask_start_res).");
	joboptions["auto_mask_soft"] = JobOption("Automatic mask soft edge (A):", std::string("-1"),
		"Width of the raised-cosine soft edge in Angstroms (--auto_mask_soft; -1 chooses 3x resolution).");
	joboptions["auto_mask_mass"] = JobOption("Automatic mask mass (kDa):", std::string("-1"),
		"Binarisation mass in kDa (--auto_mask_mass; -1 uses Otsu's threshold).");

	// Compute
	joboptions["nr_pool"] = JobOption("Number of pooled particles:", 30, 1, 100, 1,
		"Number of particles pooled per thread in Stage-2 relion_refine (--pool).");
	joboptions["keep_all_iter"] = JobOption("Keep all iterations?", keepAllIterationsDefault(),
		"Keep all Stage-2 iteration files (--keep_all_iterations) or prune old iterations (--dont_keep_all_iterations).");
	joboptions["use_gpu"] = JobOption("Use GPU acceleration?", false,
		"Use GPU acceleration for Stage-2 relion_refine.");
	joboptions["gpu_ids"] = JobOption("Which GPUs to use:", std::string(""),
		"GPU device IDs for Stage 2 (--gpu). Leave empty for automatic GPU selection.");
}

bool RelionJob::getCommandsHelixSubclassifyJob(std::string &outputname, std::vector<std::string> &commands,
		std::string &final_command, bool do_makedir, int job_counter, std::string &error_message)
{
	commands.clear();
	initialisePipeline(outputname, job_counter);

	const std::string fn_img = joboptions["fn_img"].getString();
	if (fn_img.empty())
	{
		error_message = "ERROR: empty field for Stage-1 particles STAR file...";
		return false;
	}

	long long tmin_ll = 0, tmax_ll = 0, min_segs_ll = 0;
	if (!parseStrictInteger(joboptions["types_min"].getString(), tmin_ll) || tmin_ll < 1 || tmin_ll > INT_MAX)
	{
		error_message = "ERROR: min helical types must be a positive integer.";
		return false;
	}
	if (!parseStrictInteger(joboptions["types_max"].getString(), tmax_ll) || tmax_ll < tmin_ll || tmax_ll > INT_MAX)
	{
		error_message = "ERROR: max helical types must be an integer at least min helical types.";
		return false;
	}
	const RFLOAT types_agree = joboptions["types_agree"].getNumber(error_message);
	if (error_message != "") return false;
	if (types_agree < 0. || types_agree > 1.)
	{
		error_message = "ERROR: min fold agreement (ARI) must be between 0 and 1.";
		return false;
	}
	if (!parseStrictInteger(joboptions["min_segs"].getString(), min_segs_ll) || min_segs_ll < 1 || min_segs_ll > INT_MAX)
	{
		error_message = "ERROR: min segments per type must be a positive integer.";
		return false;
	}

	long long ext_ll = 0, scale_ll = 0;
	if (!parseStrictInteger(joboptions["extract_size"].getString(), ext_ll) ||
	    !(ext_ll == -1 || (ext_ll >= 16 && ext_ll % 2 == 0 && ext_ll <= INT_MAX)))
	{
		error_message = "ERROR: micrograph box size must be -1 (auto) or an even integer >= 16.";
		return false;
	}
	if (!parseStrictInteger(joboptions["scale_size"].getString(), scale_ll) ||
	    !(scale_ll == -1 || (scale_ll >= 16 && scale_ll % 2 == 0 && scale_ll <= INT_MAX)))
	{
		error_message = "ERROR: re-scaled box size must be -1 (none) or an even integer >= 16.";
		return false;
	}
	joboptions["angpix"].getNumber(error_message);
	if (error_message != "") return false;

	long long nr_classes_ll = 0, nr_iter_ll = 0, seed_ll = 0, pool_ll = 0;
	if (!parseStrictInteger(joboptions["nr_classes"].getString(), nr_classes_ll) || nr_classes_ll < 2 || nr_classes_ll > INT_MAX)
	{
		error_message = "ERROR: sub-classes per type must be an integer >= 2.";
		return false;
	}
	if (!parseStrictInteger(joboptions["nr_iter"].getString(), nr_iter_ll) || nr_iter_ll < 1 || nr_iter_ll > INT_MAX)
	{
		error_message = "ERROR: number of EM iterations must be a positive integer.";
		return false;
	}
	const RFLOAT tau_fudge = joboptions["tau_fudge"].getNumber(error_message);
	if (error_message != "") return false;
	if (tau_fudge <= 0.)
	{
		error_message = "ERROR: regularisation parameter T must be positive.";
		return false;
	}
	if (!parseStrictInteger(joboptions["random_seed"].getString(), seed_ll) || seed_ll < 1 || seed_ll > INT_MAX)
	{
		error_message = "ERROR: base random seed must be a positive integer.";
		return false;
	}
	joboptions["particle_diameter"].getNumber(error_message);
	joboptions["helical_tube_outer_diameter"].getNumber(error_message);
	joboptions["helical_rise"].getNumber(error_message);
	joboptions["highres_limit"].getNumber(error_message);
	if (error_message != "") return false;

	const RFLOAT psi_step = joboptions["psi_sampling"].getNumber(error_message);
	if (error_message != "") return false;
	const RFLOAT sigma_psi = joboptions["sigma_psi"].getNumber(error_message);
	if (error_message != "") return false;
	const RFLOAT offset_range = joboptions["offset_range"].getNumber(error_message);
	if (error_message != "") return false;
	const RFLOAT offset_step = joboptions["offset_step"].getNumber(error_message);
	if (error_message != "") return false;
	const RFLOAT ctx_weight = joboptions["helical_context_weight"].getNumber(error_message);
	if (error_message != "") return false;
	if (psi_step <= 0. || sigma_psi <= 0. || offset_range < 0. || offset_step <= 0. || ctx_weight < 0.)
	{
		error_message = "ERROR: psi step, sigma psi, offset step must be > 0; offset range and context weight must be >= 0.";
		return false;
	}
	if (!parseStrictInteger(joboptions["nr_pool"].getString(), pool_ll) || pool_ll < 1 || pool_ll > INT_MAX)
	{
		error_message = "ERROR: number of pooled particles must be a positive integer.";
		return false;
	}
	const int nr_mpi = (int)joboptions["nr_mpi"].getNumber(error_message);
	if (error_message != "") return false;
	const int nr_threads = (int)joboptions["nr_threads"].getNumber(error_message);
	if (error_message != "") return false;
	if (nr_mpi < 1 || nr_threads < 1)
	{
		error_message = "ERROR: MPI processes and threads must be at least 1.";
		return false;
	}

	const std::string other = joboptions["other_args"].getString();
	if (containsCommandLineOption(other, "--i") || containsCommandLineOption(other, "--o"))
	{
		error_message = "ERROR: Additional arguments may not override --i or --o.";
		return false;
	}

	std::string command = "`which relion_helix_subclassify` --i " + fn_img + " --o " + outputname;
	if (joboptions["do_retype"].getBoolean())
		command += " --retype";
	command += joboptions["do_hierarchical"].getBoolean() ? " --hierarchical" : " --dont_hierarchical";
	command += " --types " + integerToString((int)tmin_ll)
	         + " --types_max " + integerToString((int)tmax_ll)
	         + " --types_agree " + joboptions["types_agree"].getString()
	         + " --min_segs " + integerToString((int)min_segs_ll);
	command += " --extract_size " + integerToString((int)ext_ll)
	         + " --scale " + integerToString((int)scale_ll)
	         + " --angpix " + joboptions["angpix"].getString();
	const bool premult = joboptions["do_premultiply"].getBoolean();
	command += premult ? " --auto_premultiply_ctf" : " --dont_premultiply_ctf";
	if (premult && joboptions["ctf_intact_first_peak"].getBoolean())
		command += " --ctf_intact_first_peak";
	if (!joboptions["do_invert"].getBoolean())
		command += " --dont_invert_contrast";
	if (!joboptions["do_float16"].getBoolean())
		command += " --dont_float16";

	command += " --K " + integerToString((int)nr_classes_ll)
	         + " --iter " + integerToString((int)nr_iter_ll)
	         + " --tau2_fudge " + joboptions["tau_fudge"].getString()
	         + " --random_seed " + integerToString((int)seed_ll);
	command += " --particle_diameter " + joboptions["particle_diameter"].getString()
	         + " --outer_diameter " + joboptions["helical_tube_outer_diameter"].getString()
	         + " --rise " + joboptions["helical_rise"].getString()
	         + " --highres_limit " + joboptions["highres_limit"].getString();
	command += " --psi_step " + joboptions["psi_sampling"].getString()
	         + " --sigma_psi " + joboptions["sigma_psi"].getString();
	if (joboptions["do_bimodal_psi"].getBoolean())
		command += " --bimodal_psi";
	command += " --offset_range " + joboptions["offset_range"].getString()
	         + " --offset_step " + joboptions["offset_step"].getString()
	         + " --helical_context_weight " + joboptions["helical_context_weight"].getString();
	if (!appendAutoMaskCommand(joboptions, command, error_message))
		return false;
	command += " --pool " + integerToString((int)pool_ll);
	command += joboptions["keep_all_iter"].getBoolean() ? " --keep_all_iterations" : " --dont_keep_all_iterations";
	command += " --mpi " + integerToString(nr_mpi) + " --j " + integerToString(nr_threads);
	if (!joboptions["use_gpu"].getBoolean())
		command += " --gpu none";
	else if (joboptions["gpu_ids"].getString().empty())
		command += " --gpu auto";
	else
		command += " --gpu \"" + joboptions["gpu_ids"].getString() + "\"";
	if (joboptions["do_prepare_only"].getBoolean())
		command += " --prepare_only";
	if (!other.empty())
		command += " " + other;

	inputNodes.push_back(Node(fn_img, joboptions["fn_img"].node_type));
	if (!joboptions["do_prepare_only"].getBoolean())
		outputNodes.push_back(Node(outputname + "merged_particles.star", LABEL_CLASS2D_PARTS_HELIX));

	commands.push_back(command);
	return prepareFinalCommand(outputname, commands, final_command, do_makedir, error_message);
}

void RelionJob::initialiseClass2DJob()
{
	hidden_name = ".gui_class2d";

	joboptions["fn_img"] = JobOption("Input images STAR file:", LABEL_PARTS_CPIPE, 1, "", "STAR files (*.star) \t Image stacks (not recommended, read help!) (*.{spi,mrcs})", "A STAR file with all images (and their metadata). \n \n Alternatively, you may give a Spider/MRC stack of 2D images, but in that case NO metadata can be included and thus NO CTF correction can be performed, \
nor will it be possible to perform noise spectra estimation or intensity scale corrections in image groups. Therefore, running RELION with an input stack will in general provide sub-optimal results and is therefore not recommended!! Use the Preprocessing procedure to get the input STAR file in a semi-automated manner. Read the RELION wiki for more information.");
	joboptions["fn_cont"] = JobOption("Continue from here: ", std::string(""), "STAR Files (*_optimiser.star)", "CURRENT_ODIR",  "Select the *_optimiser.star file for the iteration \
from which you want to continue a previous run. \
Note that the Output rootname of the continued run and the rootname of the previous run cannot be the same. \
If they are the same, the program will automatically add a '_ctX' to the output rootname, \
with X being the iteration from which one continues the previous run.");

	joboptions["do_ctf_correction"] = JobOption("Do CTF-correction?", true, "If set to Yes, CTFs will be corrected inside the MAP refinement. \
The resulting algorithm intrinsically implements the optimal linear, or Wiener filter. \
Note that CTF parameters for all images need to be given in the input STAR file. \
The command 'relion_refine --print_metadata_labels' will print a list of all possible metadata labels for that STAR file. \
See the RELION Wiki for more details.\n\n Also make sure that the correct pixel size (in Angstrom) is given above!)");
	joboptions["ctf_intact_first_peak"] = JobOption("Ignore CTFs until first peak?", false, "If set to Yes, then CTF-amplitude correction will \
only be performed from the first peak of each CTF onward. This can be useful if the CTF model is inadequate at the lowest resolution. \
Still, in general using higher amplitude contrast on the CTFs (e.g. 10-20%) often yields better results. \
Therefore, this option is not generally recommended: try increasing amplitude contrast (in your input STAR file) first!");

	joboptions["nr_classes"] = JobOption("Number of classes:", 1, 1, 50, 1, "The number of classes (K) for a multi-reference refinement. \
These classes will be made in an unsupervised manner from a single reference by division of the data into random subsets during the first iteration.");
	joboptions["tau_fudge"] = JobOption("Regularisation parameter T:", 2 , 0.1, 10, 0.1, "Bayes law strictly determines the relative weight between \
the contribution of the experimental data and the prior. However, in practice one may need to adjust this weight to put slightly more weight on \
the experimental data to allow optimal results. Values greater than 1 for this regularisation parameter (T in the JMB2011 paper) put more \
weight on the experimental data. Values around 2-4 have been observed to be useful for 3D refinements, values of 1-2 for 2D refinements. \
Too small values yield too-low resolution structures; too high values result in over-estimated resolutions, mostly notable by the apparition of high-frequency noise in the references.");


	joboptions["do_em"] = JobOption("Use EM algorithm?", false, "If set to Yes, the slower expectation-maximization algorithm will be used. This was the default option in releases prior to 4.0-beta. If set to No, then one needs to use the (faster) VDAM (variable metric gradient descent with adaptive moments) algorithm below. will be used.");
	joboptions["nr_iter_em"] = JobOption("Number of EM iterations:", 25, 1, 50, 1, "Number of EM iterations to be performed. \
Note that the current implementation of 2D class averaging and 3D classification does NOT comprise a convergence criterium. \
Therefore, the calculations will need to be stopped by the user if further iterations do not yield improvements in resolution or classes. \n\n \
Also note that upon restarting, the iteration number continues to be increased, starting from the final iteration in the previous run. \
The number given here is the TOTAL number of iterations. For example, if 10 iterations have been performed previously and one restarts to perform \
an additional 5 iterations (for example with a finer angular sampling), then the number given here should be 10+5=15.");
	joboptions["do_fast_subsets"] = JobOption("Use fast subsets (for large data sets)?", false, "For EM Class2D jobs, use random subsets of K*100 particles for the first 5 iterations, K*300 for the next 5, at least 30% of the data for the next 5, and all particles thereafter. At least 20 EM iterations are required.");


	joboptions["do_grad"] = JobOption("Use VDAM algorithm?", true, "If set to Yes, the faster VDAM algorithm will be used. This algorithm was introduced with relion-4.0. If set to No, then the slower EM algorithm needs to be used.");
	joboptions["nr_iter_grad"] = JobOption("Number of VDAM mini-batches:", 200, 50, 500, 10, "Number of mini-batches to be processed using the VDAM algorithm. Using 200 has given good results for many data sets. Using 100 will run faster, at the expense of some quality in the results.");
	joboptions["nr_parallel_runs"] = JobOption("Number of parallel runs:", 1, 1, 999, 1, "Run this many independent Class2D replicas in one pipeline job. Local replicas start concurrently; queued replicas use a Slurm job array.");
	joboptions["random_seed"] = JobOption("Base random seed:", std::string("-1"), "Use -1 to choose and save an automatic seed when multiple replicas are generated. Replica N uses base seed + N - 1.");

	joboptions["particle_diameter"] = JobOption("Mask diameter (A):", -1, 0, 1000, 10, "The experimental images will be masked with a soft \
circular mask with this diameter. Make sure this radius is not set too small because that may mask away part of the signal! \
The default, -1, uses the largest mask that fits the box: the box size minus the soft edge (90% of the box for helical \
segments), rounded down to a whole Angstrom; the output says which. A mask a little wider than the particle keeps out more noise. \
If set to a value larger than the image size no masking will be performed.\n\n\
The same diameter will also be used for a spherical mask of the reference structures if no user-provided mask is specified.\n\n\
For rectangular particles this diameter applies to the box width, unless the masks are set to follow the box length (Class2D, Class3D and Refine3D).");
	joboptions["do_rect_mask_length"] = JobOption("Mask rectangular boxes along their length?", false, "Only for rectangular particles. If set to Yes, the masks are ellipses (an ellipsoid for the reference) with the proportions of the box, whose long axis is the mask diameter above; for helical segments they are combined with the tube mask, so that the whole segment length is used for alignment. If set to No (the default), the mask diameter applies to the box width as before: helical segments are masked with a circle (sphere) that fits the width, and the length beyond it is used only in the reconstruction.\n\nWith Yes, keep the in-plane (psi) search narrow: relion_refine warns when it lets the reference reach across the box width, where its projections wrap around to the other side of the box.");
	joboptions["do_zero_mask"] = JobOption("Mask individual particles with zeros?", true, "If set to Yes, then in the individual particles, \
the area outside a circle with the radius of the particle will be set to zeros prior to taking the Fourier transform. \
This will remove noise and therefore increase sensitivity in the alignment and classification. However, it will also introduce correlations \
between the Fourier components that are not modelled. When set to No, then the solvent area is filled with random noise, which prevents introducing correlations.\
High-resolution refinements (e.g. ribosomes or other large complexes in 3D auto-refine) tend to work better when filling the solvent area with random noise (i.e. setting this option to No), refinements of smaller complexes and most classifications go better when using zeros (i.e. setting this option to Yes).");
	joboptions["highres_limit"] = JobOption("Limit resolution E-step to (A): ", -1, -1, 20, 1, "If set to a positive number, then the expectation step (i.e. the alignment) will be done only including the Fourier components up to this resolution (in Angstroms). \
This is useful to prevent overfitting, as the classification runs in RELION are not to be guaranteed to be 100% overfitting-free (unlike the 3D auto-refine with its gold-standard FSC). In particular for very difficult data sets, e.g. of very small or featureless particles, this has been shown to give much better class averages. \
In such cases, values in the range of 7-12 Angstroms have proven useful.");
	joboptions["do_center"] = JobOption("Center class averages?", true, "If set to Yes, every iteration the class average images will be centered on their center-of-mass. This will only work for positive signals, so the particles should be white.");
	joboptions["do_auto_mask"] = JobOption("Use automatic masks?", false, "If set to Yes, once classes reach the starting resolution below, 2D contour masks are computed automatically inside the particle/tube mask and applied to each class average.");
	joboptions["auto_mask_start_res"] = JobOption("Automatic masks from (A):", std::string("12"), "Spherical/tube masks are used until the resolution is better than this (in Angstroms, or 2.5 x pixel size for coarse pixels); from then on the automatic masks.");
	joboptions["auto_mask_soft"] = JobOption("Automatic mask soft edge (A):", std::string("-1"), "Width of the raised-cosine soft edge of the automatic masks (in Angstroms). If negative (-1, the default), chosen automatically: 3 times the resolution of the class.");
	joboptions["auto_mask_mass"] = JobOption("Automatic mask mass (kDa):", std::string("-1"), "Binarise the automatic masks at the threshold that encloses this mass (in kDa). If negative (-1, the default, recommended in 2D), Otsu's threshold is used.");

	joboptions["dont_skip_align"] = JobOption("Perform image alignment?", true, "If set to No, then rather than \
performing both alignment and classification, only classification will be performed. This allows the use of very focused masks.\
This requires that the optimal orientations of all particles are already stored in the input STAR file. ");
	joboptions["psi_sampling"] = JobOption("In-plane angular sampling:", 2., 0.5, 20, 0.5, "The sampling rate for the in-plane rotation angle (psi) in degrees. \
Using fine values will slow down the program. Recommended value for most 2D refinements: 5 degrees.\n\n \
If auto-sampling is used, this will be the value for the first iteration(s) only, and the sampling rate will be increased automatically after that.");
	joboptions["offset_range"] = JobOption("Offset search range (pix):", 5, 0, 30, 1, "Probabilities will be calculated only for translations \
in a circle with this radius (in pixels). The center of this circle changes at every iteration and is placed at the optimal translation \
for each image in the previous iteration.\n\n \
If auto-sampling is used, this will be the value for the first iteration(s) only, and the sampling rate will be increased automatically after that.");
	joboptions["offset_step"] = JobOption("Offset search step (pix):", 1, 0.1, 5, 0.1, "Translations will be sampled with this step-size (in pixels).\
Translational sampling is also done using the adaptive approach. \
Therefore, if adaptive=1, the translations will first be evaluated on a 2x coarser grid.\n\n \
If auto-sampling is used, this will be the value for the first iteration(s) only, and the sampling rate will be increased automatically after that.");
	joboptions["allow_coarser"] = JobOption("Allow coarser sampling?", false, "If set to Yes, the program will use coarser angular and translational samplings if the estimated accuracies of the assignments is still low in the earlier iterations. This may speed up the calculations.");

	joboptions["do_helix"] = JobOption("Classify 2D helical segments?", false, "Set to Yes if you want to classify 2D helical segments. Note that the helical segments should come with priors of psi angles");
	joboptions["helical_tube_outer_diameter"] = JobOption("Tube diameter (A): ", 200, 100, 1000, 10, "Outer diameter (in Angstroms) of helical tubes. \
This value should be slightly larger than the actual width of the tubes. You may want to copy the value from previous particle extraction job. \
If negative value is provided, this option is disabled and ordinary circular masks will be applied. Sometimes '--dont_check_norm' option is useful to prevent errors in normalisation of helical segments.");
	joboptions["helical_cylindrical_mask"] = JobOption("Use cylindrical mask?", true, "If set to Yes, helical segments are masked with a cylinder: as wide as the tube diameter \
and as long as the mask diameter (Optimisation tab) along the helical axis, with soft edges in both directions. \
If set to No, the tube is masked within a circle (sphere) of the mask diameter, as before.");
	joboptions["helical_auto_diameter"] = JobOption("Measure tube diameter per class?", envFlagDefaultOn("RELION_HELICAL_AUTO_DIAMETER"), "If set to Yes (the default unless RELION_HELICAL_AUTO_DIAMETER=0), each class gets its own tube: \
from iteration 2 on, its width is measured across the axis of the class average (where the profile falls to 10% of its peak, plus 10% on each side), \
and the class is masked with a tube that wide, up to the mask diameter (Optimisation tab). Particle images stay tightly masked by the Tube diameter above. \
Useful when the types in the data set have very different widths, and helps detect oversized junk classes.");
	joboptions["do_bimodal_psi"] = JobOption("Do bimodal angular searches?", true, "Do bimodal search for psi angles? \
Set to Yes if you want to classify 2D helical segments with priors of psi angles. The priors should be bimodal due to unknown polarities of the segments. \
Set to No if the 3D helix looks the same when rotated upside down. If it is set to No, ordinary angular searches will be performed.\n\nThis option will be invalid if you choose not to perform image alignment on 'Sampling' tab.");
	joboptions["range_psi"] = JobOption("Angular search range - psi (deg):", 6, 3, 30, 1, "Local angular searches will be performed \
within +/- the given amount (in degrees) from the psi priors estimated through helical segment picking. \
A range of 15 degrees is the same as sigma = 5 degrees. Note that the ranges of angular searches should be much larger than the sampling.\
\n\nThis option will be invalid if you choose not to perform image alignment on 'Sampling' tab.");
	joboptions["do_restrict_xoff"] = JobOption("Restrict helical offsets to rise:", true, "Set to Yes if you want to restrict the translational offsets along the helices to the rise of the helix given below. Set to No to allow free (conventional) translational offsets.");
	joboptions["helical_rise"] = JobOption("Helical rise (A):", 4.75, -1, 100, 1, "The helical rise (in Angstroms). Translational offsets along the helical axis will be limited from -rise/2 to +rise/2, with a flat prior.");
	addHelicalEndWeightOption(joboptions, "class averages");

	addFilamentContextOptions(joboptions, "along a twisted filament the 2D classes (views) follow each other in a fixed order", true);


	joboptions["nr_pool"] = JobOption("Number of pooled particles:", 3, 1, 16, 1, "Particles are processed in individual batches by MPI followers. During each batch, a stack of particle images is only opened and closed once to improve disk access times. \
All particle images of a single batch are read into memory together. The size of these batches is at least one particle per thread used. The nr_pooled_particles parameter controls how many particles are read together for each thread. If it is set to 3 and one uses 8 threads, batches of 3x8=24 particles will be read together. \
This may improve performance on systems where disk access, and particularly metadata handling of disk access, is a problem. It has a modest cost of increased RAM usage.");
	joboptions["do_parallel_discio"] = JobOption("Use parallel disc I/O?", true, "If set to Yes, all MPI followers will read images from disc. \
Otherwise, only the leader will read images and send them through the network to the followers. Parallel file systems like gluster of fhgfs are good at parallel disc I/O. NFS may break with many followers reading in parallel. If your datasets contain particles with different box sizes, you have to say Yes.");
	joboptions["do_preread_images"] = JobOption("Pre-read all particles into RAM?", false, "If set to Yes, all particle images will be read into computer memory, which will greatly speed up calculations on systems with slow disk access. However, one should of course be careful with the amount of RAM available. \
Because particles are read in float-precision, it will take ( N * box_size * box_size * 4 / (1024 * 1024 * 1024) ) Giga-bytes to read N particles into RAM. For 100 thousand 200x200 images, that becomes 15Gb, or 60 Gb for the same number of 400x400 particles. \
Remember that running a single MPI follower on each node that runs as many threads as available cores will have access to all available RAM. \n \n If parallel disc I/O is set to No, then only the leader reads all particles into RAM and sends those particles through the network to the MPI followers during the refinement iterations.");
	const char *default_scratch = getenv("RELION_SCRATCH_DIR");
	if (default_scratch == NULL)
	{
		default_scratch = DEFAULTSCRATCHDIR;
	}
	joboptions["scratch_dir"] = JobOption("Copy particles to scratch directory:", std::string(default_scratch), "If a directory is provided here, then RELION will create a sub-directory in it called relion_volatile. For new jobs, the default is expanded from RELION_SCRATCH_DIR into a project/job-specific scratch directory. If that relion_volatile directory already exists, it will be wiped. Then, the program will copy all input particles into a large stack inside the relion_volatile subdirectory. \
Provided this directory is on a fast local drive (e.g. an SSD drive), processing in all the iterations will be faster. If the job finishes correctly, the relion_volatile directory will be wiped. If the job crashes, you may want to remove it yourself.");

	const char *default_cache = getenv("RELION_CACHE_DIRECTORY");
	if (default_cache == NULL)
		default_cache = "";
	joboptions["cache_dir"] = JobOption("Local SSD cache directory:", std::string(default_cache), "If a directory is provided here, particle stacks will be cached in subdirectory relion_cache/ for reuse across multiple jobs. The default can be set via the RELION_CACHE_DIRECTORY environment variable. Unlike --scratch_dir, cached data persists after the job finishes and is reused on cache hit in subsequent jobs.");
	joboptions["cache_copy_threads"] = JobOption("Cache copy threads:", std::string("4"), "Number of parallel threads for cache file copy.");
	joboptions["do_sort_classes"] = JobOption("Sort the classes?", envFlagDefault("RELION_SORT_CLASSES"), "If set to Yes, the classes are renumbered after the last iteration: \
with Helical types (Helix tab) by type, the type with the most segments first, then each type's classes by size; otherwise by size. \
Junk comes last: empty classes and classes whose resolution is worse than 1.5 times the median class (relion_refine --sort_classes_junk). \
The output lists the new and the old number of each class. The default can be set with the environment variable RELION_SORT_CLASSES.");
	joboptions["keep_all_iter"] = JobOption("Keep all iterations?", keepAllIterationsDefault(), "If set to No (the default), the files of each iteration are deleted once the next iteration has been written, keeping only the last iteration, plus iteration 0 (the prepared initial reference) of a job that starts from a reference. This saves most of the disk space of a classification or refinement. Set to Yes to keep every iteration, e.g. to continue from an earlier one. The default can be set with the environment variable RELION_KEEP_ALL_ITERATIONS.");
	joboptions["do_combine_thru_disc"] = JobOption("Combine iterations through disc?", false, "If set to Yes, at the end of every iteration all MPI followers will write out a large file with their accumulated results. The MPI leader will read in all these files, combine them all, and write out a new file with the combined results. \
All MPI salves will then read in the combined results. This reduces heavy load on the network, but increases load on the disc I/O. \
This will affect the time it takes between the progress-bar in the expectation step reaching its end (the mouse gets to the cheese) and the start of the ensuing maximisation step. It will depend on your system setup which is most efficient.");

	joboptions["use_gpu"] = JobOption("Use GPU acceleration?", false, "If set to Yes, the job will try to use GPU acceleration.");
	joboptions["gpu_ids"] = JobOption("Which GPUs to use:", std::string(""), "This argument is not necessary. If left empty, the job itself will try to allocate available GPU resources. MPI-processes are separated by ':', threads by ','. For multiple Class2D replicas, separate one GPU mapping per replica with semicolons, for example '0;1;2' or '0:1;2:3'.");
}

bool RelionJob::getCommandsClass2DJob(std::string &outputname, std::vector<std::string> &commands,
		std::string &final_command, bool do_makedir, int job_counter, std::string &error_message)
{
	commands.clear();
	initialisePipeline(outputname, job_counter);
	std::string command_start;
	if (joboptions["nr_mpi"].getNumber(error_message) > 1)
		command_start = "`which relion_refine_mpi`";
	else
		command_start = "`which relion_refine`";
	if (error_message != "") return false;

	int nr_parallel_runs = 1;
	long long base_seed = -1;
	std::string continuation_root = "run";
	if (is_continue)
	{
		std::string fn_cont = joboptions["fn_cont"].getString();
		if (fn_cont == "")
		{
			error_message = "ERROR: empty field for continuation STAR file...";
			return false;
		}
		std::string::size_type basename_pos = fn_cont.find_last_of("/\\");
		std::string basename = (basename_pos == std::string::npos) ? fn_cont : fn_cont.substr(basename_pos + 1);
		std::string::size_type pos_it = basename.rfind("_it");
		std::string::size_type pos_op = basename.rfind("_optimiser");
		if (pos_it == std::string::npos || pos_op == std::string::npos || pos_it == 0 || pos_it >= pos_op)
		{
			error_message = "Warning: invalid optimiser.star filename provided for continuation run!";
			return false;
		}
		continuation_root = basename.substr(0, pos_it);
		command_start += " --continue " + fn_cont;
	}
	else
	{
		long long parsed_runs;
		if (!parseStrictInteger(joboptions["nr_parallel_runs"].getString(), parsed_runs) || parsed_runs < 1 || parsed_runs > 999)
		{
			error_message = "Number of parallel Class2D runs must be an integer between 1 and 999.";
			return false;
		}
		nr_parallel_runs = (int)parsed_runs;

		if (!parseStrictInteger(joboptions["random_seed"].getString(), base_seed) || base_seed < -1 || base_seed == 0)
		{
			error_message = "Class2D random seed must be -1 or a positive integer.";
			return false;
		}
		if (base_seed > INT_MAX || (base_seed > 0 && base_seed + nr_parallel_runs - 1 > INT_MAX))
		{
			error_message = "Class2D random seed is too large for all requested replicas.";
			return false;
		}
		if (base_seed == -1 && nr_parallel_runs > 1)
		{
			base_seed = (long long)time(NULL);
			if (base_seed < 1 || base_seed + nr_parallel_runs - 1 > INT_MAX)
				base_seed = 1 + (base_seed % (INT_MAX - nr_parallel_runs));
			joboptions["random_seed"].setString(integerToString((int)base_seed));
		}
		if (nr_parallel_runs > 1 && joboptions["other_args"].getString().find("--random_seed") != std::string::npos)
		{
			error_message = "Do not specify --random_seed in Other arguments when using parallel Class2D runs; use Base random seed instead.";
			return false;
		}
	}

	int my_classes = (int)joboptions["nr_classes"].getNumber(error_message);
	if (error_message != "") return false;

	// Optimisation
	int my_iter;
	std::string command_after_output;
	if (joboptions["do_em"].getBoolean())
	{
		if (joboptions["do_grad"].getBoolean())
		{
			error_message = "You cannot specify to use both the EM and the VDAM algorithm!";
			return false;
		}

		command_after_output += " --iter " + joboptions["nr_iter_em"].getString();

		my_iter = (int)joboptions["nr_iter_em"].getNumber(error_message);
		if (error_message != "") return false;
		if (!is_continue && joboptions["do_fast_subsets"].getBoolean() && my_iter < 20)
		{
			error_message = "Fast subsets require at least 20 EM iterations.";
			return false;
		}
	}
	else if (joboptions["do_grad"].getBoolean())
	{
		if (!is_continue && joboptions["do_fast_subsets"].getBoolean())
		{
			error_message = "Fast subsets are only supported with the EM algorithm, not VDAM.";
			return false;
		}
		if (joboptions["nr_mpi"].getNumber(error_message) > 1)
		{
			error_message = "Gradient refinement (running the VDAM algorithm) is not supported together with MPI.";
			return false;
		}

		command_after_output += " --grad --class_inactivity_threshold 0.1 --grad_write_iter 10";
		command_after_output += " --iter " + joboptions["nr_iter_grad"].getString();

		my_iter = (int)joboptions["nr_iter_grad"].getNumber(error_message);
		if (error_message != "") return false;
	}
	else
	{
		error_message = "You need to specify to use either the EM or the VDAM algorithm";
		return false;
	}

	if (!is_continue)
	{
		if (joboptions["fn_img"].getString() == "")
		{
			error_message = "ERROR: empty field for input STAR file...";
			return false;
		}
		command_after_output += " --i " + joboptions["fn_img"].getString();
		Node node(joboptions["fn_img"].getString(), joboptions["fn_img"].node_type);
		inputNodes.push_back(node);
	}

	// Always do compute stuff
	if (!joboptions["do_combine_thru_disc"].getBoolean())
		command_after_output += " --dont_combine_weights_via_disc";
	// Emitted either way, so that the job does what the GUI shows whatever RELION_KEEP_ALL_ITERATIONS says
	command_after_output += joboptions["keep_all_iter"].getBoolean() ? " --keep_all_iterations" : " --dont_keep_all_iterations";
	command_after_output += joboptions["do_sort_classes"].getBoolean() ? " --sort_classes" : " --dont_sort_classes";
	if (!joboptions["do_parallel_discio"].getBoolean())
		command_after_output += " --no_parallel_disc_io";
	if (joboptions["do_preread_images"].getBoolean())
		command_after_output += " --preread_images " ;

	std::string command_after_scratch;
	if (joboptions["cache_dir"].getString() != "")
		command_after_scratch += " --cache_dir " +  joboptions["cache_dir"].getString()
				   + " --cache_copy_threads " + joboptions["cache_copy_threads"].getString();
	command_after_scratch += " --pool " + joboptions["nr_pool"].getString();
	// Takanori observed bad 2D classifications with pad1, so use pad2 always. Memory isnt a problem here anyway.
	command_after_scratch += " --pad 2 ";

	// CTF stuff
	if (!is_continue)
	{
		if (joboptions["do_ctf_correction"].getBoolean())
		{
			command_after_scratch += " --ctf ";
			if (joboptions["ctf_intact_first_peak"].getBoolean())
				command_after_scratch += " --ctf_intact_first_peak ";
		}
	}

	command_after_scratch += " --tau2_fudge " + joboptions["tau_fudge"].getString();
	command_after_scratch += " --particle_diameter " + joboptions["particle_diameter"].getString();
	if (joboptions["do_rect_mask_length"].getBoolean())
		command_after_scratch += " --rect_mask_length";
	if (!is_continue)
	{
		if (joboptions["do_fast_subsets"].getBoolean())
			command_after_scratch += " --fast_subsets ";
		command_after_scratch += " --K " + joboptions["nr_classes"].getString();
		// Always flatten the solvent
		command_after_scratch += " --flatten_solvent ";
		if (joboptions["do_zero_mask"].getBoolean())
			command_after_scratch += " --zero_mask ";
		if (joboptions["highres_limit"].getNumber(error_message) > 0)
			command_after_scratch += " --strict_highres_exp " + joboptions["highres_limit"].getString();
		if (error_message != "") return false;

	}

	if (joboptions["do_center"].getBoolean())
	{
		command_after_scratch += " --center_classes ";
	}
	else
	{
		command_after_scratch += " --dont_center_classes ";
	}
	if (!appendAutoMaskCommand(joboptions, command_after_scratch, error_message))
		return false;
	// Sampling
	int iover = 1;
	command_after_scratch += " --oversampling " + floatToString((float)iover);

	if (!joboptions["dont_skip_align"].getBoolean())
	{
		command_after_scratch += " --skip_align ";
	}
	else
	{
		// The sampling given in the GUI will be the oversampled one!
		command_after_scratch += " --psi_step " + floatToString(joboptions["psi_sampling"].getNumber(error_message) * pow(2., iover));
		if (error_message != "") return false;

		// Offset range
		command_after_scratch += " --offset_range " + joboptions["offset_range"].getString();
		// The sampling given in the GUI will be the oversampled one!
		command_after_scratch += " --offset_step " + floatToString(joboptions["offset_step"].getNumber(error_message) * pow(2., iover));
		if (error_message != "") return false;

		if (joboptions["allow_coarser"].getBoolean())
		{
			command_after_scratch += " --allow_coarser_sampling";
		}

	}

	// Helix
	if (joboptions["do_helix"].getBoolean())
	{
		label += ".helical";

		command_after_scratch += " --helical_outer_diameter " + joboptions["helical_tube_outer_diameter"].getString();
		const bool cyl = joboptions["helical_cylindrical_mask"].getBoolean();
		command_after_scratch += cyl ? " --helical_cylindrical_mask" : " --dont_helical_cylindrical_mask";
		command_after_scratch += (cyl && joboptions["helical_auto_diameter"].getBoolean()) ? " --helical_auto_diameter" : " --dont_helical_auto_diameter";
		if (!is_continue)
			command_after_scratch += " --no_init_blobs";

		if (joboptions["dont_skip_align"].getBoolean())
		{
			if (joboptions["do_bimodal_psi"].getBoolean())
				command_after_scratch += " --bimodal_psi";
			else
				command_after_scratch += " --dont_bimodal_psi";

			RFLOAT val = joboptions["range_psi"].getNumber(error_message);
			if (error_message != "") return false;

			val = (val < 0.) ? (0.) : (val);
			val = (val > 90.) ? (90.) : (val);
			command_after_scratch += " --sigma_psi " + floatToString(val / 3.);

			if (joboptions["do_restrict_xoff"].getBoolean())
			{
				command_after_scratch += " --helix --helical_rise_initial " + joboptions["helical_rise"].getString();
			}
		}

		if (!addHelicalEndWeightCommand(joboptions, command_after_scratch, error_message)) return false;
		if (!addFilamentContextCommand(joboptions, command_after_scratch, error_message, true)) return false;
	}

	// Always do norm and scale correction
	if (!is_continue)
		command_after_scratch += " --norm --scale ";

	// Running stuff
	command_after_scratch += " --j " + joboptions["nr_threads"].getString();

	std::vector<std::string> gpu_groups(nr_parallel_runs, "");
	if (joboptions["use_gpu"].getBoolean() && joboptions["gpu_ids"].getString() != "")
	{
		gpu_groups = splitPreservingEmpty(joboptions["gpu_ids"].getString(), ';');
		if (is_continue && gpu_groups.size() > 1)
		{
			long long selected_run = -1;
			if (continuation_root.size() == 6 && continuation_root.substr(0, 3) == "run")
				parseStrictInteger(continuation_root.substr(3), selected_run);
			if (selected_run < 1 || selected_run > (long long)gpu_groups.size())
			{
				error_message = "Cannot select a GPU group for continuation root " + continuation_root + ".";
				return false;
			}
			std::string selected_group = gpu_groups[selected_run - 1];
			gpu_groups.assign(1, selected_group);
		}
		if ((int)gpu_groups.size() != nr_parallel_runs)
		{
			error_message = "The number of semicolon-separated GPU groups must match the number of parallel Class2D runs.";
			return false;
		}
		for (size_t i = 0; i < gpu_groups.size(); i++)
		{
			if (gpu_groups[i].empty())
			{
				error_message = "GPU groups may not be empty; leave the entire GPU field empty for automatic mapping.";
				return false;
			}
		}
	}

	for (int i = 0; i < nr_parallel_runs; i++)
	{
		std::string run_name = is_continue ? continuation_root :
			((nr_parallel_runs == 1) ? "run" : "run" + integerToString(i + 1, 3));
		std::string command = command_start + " --o " + outputname + run_name + command_after_output;
		if (!joboptions["do_preread_images"].getBoolean() && joboptions["scratch_dir"].getString() != "")
		{
			std::string scratch = joboptions["scratch_dir"].getString();
			if (nr_parallel_runs > 1 || (is_continue && continuation_root != "run"))
				scratch = appendPathComponent(scratch, run_name);
			command += " --scratch_dir " + scratch;
		}
		command += command_after_scratch;
		if (joboptions["use_gpu"].getBoolean())
			command += " --gpu \"" + gpu_groups[i] + "\"";
		if (!is_continue && base_seed > 0)
			command += " --random_seed " + integerToString((int)(base_seed + i));
		command += " " + joboptions["other_args"].getString();
		commands.push_back(command);

		std::vector<Node> run_nodes = getOutputNodesRefine(outputname + run_name, "Class2D", my_iter, my_classes, 2, 1, is_tomo);
		outputNodes.insert(outputNodes.end(), run_nodes.begin(), run_nodes.end());
	}

	return prepareFinalCommand(outputname, commands, final_command, do_makedir, error_message, false, nr_parallel_runs);
}

// Constructor for initial model job
void RelionJob::initialiseInimodelJob()
{
	hidden_name = ".gui_inimodel";

	if (is_tomo)
	{
        addTomoInputOptions(true, true, true, false);
	}
    else
    {
        joboptions["fn_img"] = JobOption("Input images STAR file:", LABEL_PARTS_CPIPE, 1, "", "STAR files (*.star) \t Image stacks (not recommended, read help!) (*.{spi,mrcs})", "A STAR file with all images (and their metadata). \
In Gradient optimisation, it is very important that there are particles from enough different orientations. One only needs a few thousand to 10k particles. When selecting good 2D classes in the Subset Selection jobtype, use the option to select a maximum number of particles from each class to generate more even angular distributions for SGD.\
\n \n Alternatively, you may give a Spider/MRC stack of 2D images, but in that case NO metadata can be included and thus NO CTF correction can be performed, \
nor will it be possible to perform noise spectra estimation or intensity scale corrections in image groups. Therefore, running RELION with an input stack will in general provide sub-optimal results and is therefore not recommended!! Use the Preprocessing procedure to get the input STAR file in a semi-automated manner. Read the RELION wiki for more information.");
    }
	joboptions["fn_cont"] = JobOption("Continue from here: ", std::string(""), "STAR Files (*_optimiser.star)", "CURRENT_ODIR", "Select the *_optimiser.star file for the iteration \
from which you want to continue a previous run. \
Note that the Output rootname of the continued run and the rootname of the previous run cannot be the same. \
If they are the same, the program will automatically add a '_ctX' to the output rootname, \
with X being the iteration from which one continues the previous run.");

	joboptions["nr_iter"] = JobOption("Number of VDAM mini-batches:", 200, 50, 500, 10, "How many iterations (i.e. mini-batches) to perform with the VDAM algorithm?");
	joboptions["tau_fudge"] = JobOption("Regularisation parameter T:", 4 , 0.1, 10, 0.1, "Bayes law strictly determines the relative weight between \
the contribution of the experimental data and the prior. However, in practice one may need to adjust this weight to put slightly more weight on \
the experimental data to allow optimal results. Values greater than 1 for this regularisation parameter (T in the JMB2011 paper) put more \
weight on the experimental data. Values around 2-4 have been observed to be useful for 3D initial model calculations");

	joboptions["nr_classes"] = JobOption("Number of classes:", 1, 1, 50, 1, "The number of classes (K) for a multi-reference ab initio SGD refinement. \
These classes will be made in an unsupervised manner, starting from a single reference in the initial iterations of the SGD, and the references will become increasingly dissimilar during the inbetween iterations.");
	joboptions["sym_name"] = JobOption("Symmetry:", std::string("C1"), "The initial model is always generated in C1 and then aligned to and symmetrized with the specified point group. If the automatic alignment fails, please manually rotate run_itNNN_class001.mrc (NNN is the number of iterations) so that it conforms the symmetry convention.");
	joboptions["do_run_C1"] = JobOption("Run in C1 and apply symmetry later? ", true, "If set to Yes, the gradient-driven optimisation is run in C1 and the symmetry orientation is searched and applied later. If set to No, the entire optimisation is run in the symmetry point group indicated above.");
	joboptions["particle_diameter"] = JobOption("Mask diameter (A):", -1, 0, 1000, 10, "The experimental images will be masked with a soft \
circular mask with this diameter. Make sure this radius is not set too small because that may mask away part of the signal! \
The default, -1, uses the largest mask that fits the box: the box size minus the soft edge (90% of the box for 3D helical \
refinement), rounded down to a whole Angstrom; the output says which. A mask a little wider than the particle keeps out more noise. \
If set to a value larger than the image size no masking will be performed.\n\n\
The same diameter will also be used for a spherical mask of the reference structures if no user-provided mask is specified.\n\n\
For rectangular particles this diameter applies to the box width, unless the masks are set to follow the box length (Class2D, Class3D and Refine3D).");
	joboptions["do_solvent"] = JobOption("Flatten and enforce non-negative solvent?", true, "If set to Yes, the job will apply a spherical mask and enforce all values in the reference to be non-negative.");

    if (is_tomo)
        joboptions["sigma_tilt"] = JobOption("Prior width on tilt angle (deg):", -1, -1, 30, 1, "The width of the prior on the tilt angle: angular searches will be +/-3 times this value. Tilt priors will be defined when particles have been picked as filaments, on spheres or on manifolds. Setting this width to a negative value will lead to no prior being used on the tilt angle.");

	joboptions["do_ctf_correction"] = JobOption("Do CTF-correction?", true, "If set to Yes, CTFs will be corrected inside the MAP refinement. \
The resulting algorithm intrinsically implements the optimal linear, or Wiener filter. \
Note that CTF parameters for all images need to be given in the input STAR file. \
The command 'relion_refine --print_metadata_labels' will print a list of all possible metadata labels for that STAR file. \
See the RELION Wiki for more details.\n\n Also make sure that the correct pixel size (in Angstrom) is given above!)");
	joboptions["ctf_intact_first_peak"] = JobOption("Ignore CTFs until first peak?", false, "If set to Yes, then CTF-amplitude correction will \
only be performed from the first peak of each CTF onward. This can be useful if the CTF model is inadequate at the lowest resolution. \
Still, in general using higher amplitude contrast on the CTFs (e.g. 10-20%) often yields better results. \
Therefore, this option is not generally recommended: try increasing amplitude contrast (in your input STAR file) first!");

	joboptions["do_parallel_discio"] = JobOption("Use parallel disc I/O?", true, "If set to Yes, all MPI followers will read their own images from disc. \
Otherwise, only the leader will read images and send them through the network to the followers. Parallel file systems like gluster of fhgfs are good at parallel disc I/O. NFS may break with many followers reading in parallel. If your datasets contain particles with different box sizes, you have to say Yes.");
	joboptions["nr_pool"] = JobOption("Number of pooled particles:", 3, 1, 16, 1, "Particles are processed in individual batches by MPI followers. During each batch, a stack of particle images is only opened and closed once to improve disk access times. \
All particle images of a single batch are read into memory together. The size of these batches is at least one particle per thread used. The nr_pooled_particles parameter controls how many particles are read together for each thread. If it is set to 3 and one uses 8 threads, batches of 3x8=24 particles will be read together. \
This may improve performance on systems where disk access, and particularly metadata handling of disk access, is a problem. It has a modest cost of increased RAM usage.");
	joboptions["do_preread_images"] = JobOption("Pre-read all particles into RAM?", false, "If set to Yes, all particle images will be read into computer memory, which will greatly speed up calculations on systems with slow disk access. However, one should of course be careful with the amount of RAM available. \
Because particles are read in float-precision, it will take ( N * box_size * box_size * 4 / (1024 * 1024 * 1024) ) Giga-bytes to read N particles into RAM. For 100 thousand 200x200 images, that becomes 15Gb, or 60 Gb for the same number of 400x400 particles. \
Remember that running a single MPI follower on each node that runs as many threads as available cores will have access to all available RAM. \n \n If parallel disc I/O is set to No, then only the leader reads all particles into RAM and sends those particles through the network to the MPI followers during the refinement iterations.");
	const char *default_scratch = getenv("RELION_SCRATCH_DIR");
	if (default_scratch == NULL)
	{
		default_scratch = DEFAULTSCRATCHDIR;
	}
	joboptions["scratch_dir"] = JobOption("Copy particles to scratch directory:", std::string(default_scratch), "If a directory is provided here, then RELION will create a sub-directory in it called relion_volatile. For new jobs, the default is expanded from RELION_SCRATCH_DIR into a project/job-specific scratch directory. If that relion_volatile directory already exists, it will be wiped. Then, the program will copy all input particles into a large stack inside the relion_volatile subdirectory. \
Provided this directory is on a fast local drive (e.g. an SSD drive), processing in all the iterations will be faster. If the job finishes correctly, the relion_volatile directory will be wiped. If the job crashes, you may want to remove it yourself.");

	const char *default_cache = getenv("RELION_CACHE_DIRECTORY");
	if (default_cache == NULL)
		default_cache = "";
	joboptions["cache_dir"] = JobOption("Local SSD cache directory:", std::string(default_cache), "If a directory is provided here, particle stacks will be cached in subdirectory relion_cache/ for reuse across multiple jobs. The default can be set via the RELION_CACHE_DIRECTORY environment variable. Unlike --scratch_dir, cached data persists after the job finishes and is reused on cache hit in subsequent jobs.");
	joboptions["cache_copy_threads"] = JobOption("Cache copy threads:", std::string("4"), "Number of parallel threads for cache file copy.");
	joboptions["keep_all_iter"] = JobOption("Keep all iterations?", keepAllIterationsDefault(), "If set to No (the default), the files of each iteration are deleted once the next iteration has been written, keeping only the last iteration, plus iteration 0 (the prepared initial reference) of a job that starts from a reference. This saves most of the disk space of a classification or refinement. Set to Yes to keep every iteration, e.g. to continue from an earlier one. The default can be set with the environment variable RELION_KEEP_ALL_ITERATIONS.");
	joboptions["do_combine_thru_disc"] = JobOption("Combine iterations through disc?", false, "If set to Yes, at the end of every iteration all MPI followers will write out a large file with their accumulated results. The MPI leader will read in all these files, combine them all, and write out a new file with the combined results. \
All MPI salves will then read in the combined results. This reduces heavy load on the network, but increases load on the disc I/O. \
This will affect the time it takes between the progress-bar in the expectation step reaching its end (the mouse gets to the cheese) and the start of the ensuing maximisation step. It will depend on your system setup which is most efficient.");

	joboptions["use_gpu"] = JobOption("Use GPU acceleration?", false, "If set to Yes, the job will try to use GPU acceleration.");
	joboptions["gpu_ids"] = JobOption("Which GPUs to use:", std::string(""), "This argument is not necessary. If left empty, the job itself will try to allocate available GPU resources. You can override the default allocation by providing a list of which GPUs (0,1,2,3, etc) to use. MPI-processes are separated by ':', threads by ','. For example: '0,0:1,1:0,0:1,1'");
}

bool RelionJob::getCommandsInimodelJob(std::string &outputname, std::vector<std::string> &commands,
		std::string &final_command, bool do_makedir, int job_counter, std::string &error_message)
{
	commands.clear();

	initialisePipeline(outputname, job_counter);

	if (joboptions["nr_mpi"].getNumber(error_message) > 1)
	{
		error_message = "Gradient refinement is not supported together with MPI.";
		return false;
	}
	if (error_message != "") return false;

	std::string command;
	command="`which relion_refine`";

	FileName fn_sym = joboptions["sym_name"].getString();

	FileName fn_run = "run";
	if (is_continue)
	{
		if (joboptions["fn_cont"].getString() == "")
		{
			error_message = "ERROR: empty field for continuation STAR file...";
			return false;
		}
		int pos_it = joboptions["fn_cont"].getString().rfind("_it");
		int pos_op = joboptions["fn_cont"].getString().rfind("_optimiser");
		if (pos_it < 0 || pos_op < 0)
			std::cerr << "Warning: invalid optimiser.star filename provided for continuation run: " << joboptions["fn_cont"].getString() << std::endl;
		// SHWS 10dec2020: switch off using run_ctXX output for continue jobs, as this will affect Schedulers
		//int it = (int)textToFloat((joboptions["fn_cont"].getString().substr(pos_it+3, 6)).c_str());
		//fn_run += "_ct" + floatToString(it);
		command += " --continue " + joboptions["fn_cont"].getString();

	}

	command += " --o " + outputname + fn_run;
	command += " --iter " + joboptions["nr_iter"].getString();

	if (is_tomo) label += ".tomo";

	int total_nr_iter = joboptions["nr_iter"].getNumber(error_message);
	if (error_message != "") return false;
	int nr_classes = joboptions["nr_classes"].getNumber(error_message);
	if (error_message != "") return false;

	if (!is_continue)
	{
		command += " --grad --denovo_3dref ";

		if (is_tomo)
        {
            error_message = getTomoInputCommmand(true, command, HAS_COMPULSORY, HAS_COMPULSORY, HAS_NOT, HAS_NOT);
            if (error_message != "") return false;

            Node node1( outputname + fn_run + "_optimisation_set.star", LABEL_INIMOD_OPTSET);
            outputNodes.push_back(node1);

            float sigma = joboptions["sigma_tilt"].getNumber(error_message);
            if (error_message != "") return false;
            if (sigma > 0.)
            {
                command += " --sigma_tilt " + joboptions["sigma_tilt"].getString();
            }

        }
        else
        {
            if (joboptions["fn_img"].getString() == "")
            {
                error_message = "ERROR: empty field for input STAR file...";
                return false;
            }
            else
            {
                command += " --i " + joboptions["fn_img"].getString();
                Node node(joboptions["fn_img"].getString(), joboptions["fn_img"].node_type);
                inputNodes.push_back(node);
            }
        }

		// CTF stuff
		if (joboptions["do_ctf_correction"].getBoolean())
		{
			command += " --ctf";
			if (joboptions["ctf_intact_first_peak"].getBoolean())
				command += " --ctf_intact_first_peak";
		}

		command += " --K " + joboptions["nr_classes"].getString();
		if (joboptions["do_run_C1"].getBoolean())
		{
			command += " --sym C1 ";
		}
		else
		{
			command += " --sym " + fn_sym;
		}

		if (joboptions["do_solvent"].getBoolean())
			command += " --flatten_solvent ";
		command += " --zero_mask ";
	}

	// Always do compute stuff
	if (!joboptions["do_combine_thru_disc"].getBoolean())
		command += " --dont_combine_weights_via_disc";
	// Emitted either way, so that the job does what the GUI shows whatever RELION_KEEP_ALL_ITERATIONS says
	command += joboptions["keep_all_iter"].getBoolean() ? " --keep_all_iterations" : " --dont_keep_all_iterations";
	if (!joboptions["do_parallel_discio"].getBoolean())
		command += " --no_parallel_disc_io";
	if (joboptions["do_preread_images"].getBoolean())
		command += " --preread_images " ;
	else if (joboptions["scratch_dir"].getString() != "")
		command += " --scratch_dir " +  joboptions["scratch_dir"].getString();
	if (joboptions["cache_dir"].getString() != "")
		command += " --cache_dir " +  joboptions["cache_dir"].getString()
			   + " --cache_copy_threads " + joboptions["cache_copy_threads"].getString();
	command += " --pool " + joboptions["nr_pool"].getString();
	command += " --pad 1 ";

	// Optimisation
	command += " --particle_diameter " + joboptions["particle_diameter"].getString();
	command += " --oversampling 1  --healpix_order 1  --offset_range 6  --offset_step 2 --auto_sampling ";
	command += " --tau2_fudge " + joboptions["tau_fudge"].getString();

	// Running stuff
	command += " --j " + joboptions["nr_threads"].getString();

	// GPU-stuff
	if (joboptions["use_gpu"].getBoolean())
	{
		command += " --gpu \"" + joboptions["gpu_ids"].getString() +"\"";
	}

	// Other arguments
	command += " " + joboptions["other_args"].getString();

	commands.push_back(command);

	// Quickly remove RELION_JOB_EXIT_SUCCESS
	std::string command0 = "rm -f " + outputname + RELION_JOB_EXIT_SUCCESS;
	commands.push_back(command0);


	FileName fn_model;
	fn_model.compose(outputname + fn_run + "_it", total_nr_iter,"",3);
	fn_model+="_model.star";

	// Align with symmetry axes and apply symmetry
	std::string command2 = "`which relion_align_symmetry`";
	command2 += " --i " + fn_model;
	command2 += " --o " + outputname + "initial_model.mrc";

	if ( joboptions["do_run_C1"].getBoolean() && !(fn_sym == "C1" || fn_sym == "c1") )
	{
		command2 += " --sym " + joboptions["sym_name"].getString();
	}
	else
	{
		command2 += " --sym C1 ";
	}
	command2 += " --apply_sym --select_largest_class ";
	commands.push_back(command2);

	// And re-introduce RELION_JOB_EXIT_SUCCESS
	std::string commandF = "touch " + outputname + RELION_JOB_EXIT_SUCCESS;
	commands.push_back(commandF);

	// Output nodes
	Node node2(outputname + "initial_model.mrc", LABEL_INIMOD_MAP);
    outputNodes.push_back(node2);

	// If doing more than 1 class, make them all available (one of them will be the same as initial_model.mrc)
	if (nr_classes > 1)
	{
		for (int iclass = 0; iclass < nr_classes; iclass++)
		{
			FileName fn_tmp;
			fn_tmp.compose(outputname + fn_run + "_it", total_nr_iter, "", 3);
			fn_tmp.compose(fn_tmp + "_class", iclass+1, "mrc", 3);
			Node node3(fn_tmp, LABEL_INIMOD_MAP);
			outputNodes.push_back(node3);
		}
	}

	return prepareFinalCommand(outputname, commands, final_command, do_makedir, error_message);
}

void RelionJob::initialiseClass3DJob()
{
	hidden_name = ".gui_class3d";

    if (is_tomo)
    {
        addTomoInputOptions(true, true, true, false);
    }
    else
    {
        joboptions["fn_img"] = JobOption("Input images STAR file:", LABEL_PARTS_CPIPE, 1, "", "STAR files (*.star)", "A STAR file with all images (and their metadata).");
    }

	joboptions["fn_cont"] = JobOption("Continue from here: ", std::string(""), "STAR Files (*_optimiser.star)", "CURRENT_ODIR", "Select the *_optimiser.star file for the iteration \
from which you want to continue a previous run. \
Note that the Output rootname of the continued run and the rootname of the previous run cannot be the same. \
If they are the same, the program will automatically add a '_ctX' to the output rootname, \
with X being the iteration from which one continues the previous run.");
	joboptions["ref_mode"] = JobOption("Reference mode:", job_ref_mode_options, 0, "How the classes start.\n\
\n\
" + job_ref_mode_options[0] + ": all K classes start from the one reference map below; they are made different by dividing the data into random subsets in the first iteration (the usual 3D classification).\n\
\n\
" + job_ref_mode_options[1] + ": every class starts from its own map, chosen in the table under the number of classes, which has one column per class (K columns). \
Each column also has the class's symmetry and mask and, for helical reconstruction, its helical twist and rise, tube diameters and (with local searches of symmetry) twist and rise search ranges and steps. \
These replace the fields on the other tabs that hold the same settings for the whole job, which are greyed out. \
The Browse button of a map takes several maps at once and puts them into consecutive classes (adding classes if needed). \
A mask is None, auto (an automatic mask made from the class, from the resolution given above) or a mask file. \
All maps need the same box size and pixel size. When the job is run, RELION writes the table as a STAR file in the References directory and gives it to relion_refine as --ref; \
a setting that is the same for every class is passed as the usual option instead. A symmetry that differs between classes is applied when reconstructing each class, while the orientations are searched in C1.");
	joboptions["ref_table"] = JobOption("Per-class references:", std::string(""), "");
	joboptions["fn_ref"] = JobOption("Reference map:", LABEL_MAP_CPIPE, 1, "", "Image Files (*.{spi,vol,mrc})", "A 3D map in MRC/Spider format. \
	Make sure this map has the same dimensions and the same pixel size as your input images, or specify that one can resize the reference if needed.\n\
\n\
To start each class from its own map, choose '" + job_ref_mode_options[1] + "' as Reference mode.");
	joboptions["do_auto_mask"] = JobOption("Use automatic masks?", false, "If set to Yes (and no reference mask is given), then once the resolution of a class is better than the value below, \
its reference is masked at every iteration with a mask made automatically from the reference itself, as trueFSC in helicon: \
low-pass filtered, binarised at Otsu's threshold, the regions that hold its brightest voxels kept, and a raised-cosine soft edge of 3 times the resolution of the class added. \
The automatic mask is applied inside the spherical mask of the mask diameter. Each iteration writes them as _itNNN_classNNN_automask.mrc.");
	joboptions["auto_mask_start_res"] = JobOption("Automatic masks from (A):", std::string("12"), "Spherical masks are used until the resolution is better than this (in Angstroms); from then on the automatic masks.");
	joboptions["auto_mask_soft"] = JobOption("Automatic mask soft edge (A):", std::string("-1"), "Width of the raised-cosine soft edge of the automatic masks (in Angstroms). If negative (-1, the default), chosen automatically: 3 times the resolution of the class.");
	joboptions["auto_mask_mass"] = JobOption("Automatic mask mass (kDa):", std::string("-1"), "Binarise the automatic masks at the threshold that encloses this mass (in kDa, at 0.81 Da/A^3). If 0 or negative (-1, the default), Otsu's threshold is used.");
	joboptions["do_write_unmasked"] = JobOption("Also write unmasked maps?", true, "If set to Yes, then at every iteration the maps are also written as they are before the reference mask (the mask above, the automatic masks or the spherical mask of the mask diameter) is applied, as run_itNNN_classNNN_unmasked.mrc, next to the masked ones. They are only written: the run uses the masked maps as before, so the results are the same. Like the other files of an iteration, they are deleted once the next iteration has been written, unless all iterations are kept.");
	joboptions["fn_mask"] = JobOption("Reference mask (optional):", LABEL_MASK_CPIPE, 1, "", "Image Files (*.{spi,vol,msk,mrc})", "\
If no mask is provided, a soft spherical mask based on the particle diameter will be used.\n\
\n\
Otherwise, provide a Spider/mrc map containing a (soft) mask with the same \
dimensions as the reference(s), and values between 0 and 1, with 1 being 100% protein and 0 being 100% solvent. \
The reconstructed reference map will be multiplied by this mask.\n\
\n\
In some cases, for example for non-empty icosahedral viruses, it is also useful to use a second mask. For all white (value 1) pixels in this second mask \
the corresponding pixels in the reconstructed map are set to the average value of these pixels. \
Thereby, for example, the higher density inside the virion may be set to a constant. \
Note that this second mask should have one-values inside the virion and zero-values in the capsid and the solvent areas. \
To use a second mask, use the additional option --solvent_mask2, which may given in the Additional arguments line (in the Running tab).");

	joboptions["ref_correct_greyscale"] = JobOption("Ref. map is on absolute greyscale?", false, "Probabilities are calculated based on a Gaussian noise model, \
which contains a squared difference term between the reference and the experimental image. This has a consequence that the \
reference needs to be on the same absolute intensity grey-scale as the experimental images. \
RELION and XMIPP reconstruct maps at their absolute intensity grey-scale. \
Other packages may perform internal normalisations of the reference density, which will result in incorrect grey-scales. \
Therefore: if the map was reconstructed in RELION or in XMIPP, set this option to Yes, otherwise set it to No. \
If set to No, RELION will use a (grey-scale invariant) cross-correlation criterion in the first iteration, \
and prior to the second iteration the map will be filtered again using the initial low-pass filter. \
This procedure is relatively quick and typically does not negatively affect the outcome of the subsequent MAP refinement. \
Therefore, if in doubt it is recommended to set this option to No.");
    joboptions["trust_ref_size"] = JobOption("Resize reference if needed?", true, "If true, and if the input reference map (and mask) do not have the same pixel size and/or box size, then they will be re-scaled and re-boxed accordingly. If this option is set to false, then the program will die with an error if the reference does not have the correct pixel and/or box size.");
	joboptions["ini_high"] = JobOption("Initial low-pass filter (A):", 60, 0, 200, 5, "It is recommended to strongly low-pass filter your initial reference map. \
If it has not yet been low-pass filtered, it may be done internally using this option. \
If set to 0, no low-pass filter will be applied to the initial reference(s).");
	joboptions["do_two_rounds"] = JobOption("Two rounds?", false, "If set to Yes, the job runs the classification twice. The second round starts from the class maps \
of the first (low-pass filtered to 20 A, and the initial low-pass filter at most 20 A), with each class's helical twist and rise and its per-class settings. \
On a helical test mix this made the classes purer and more consistent between random seeds than one round. \
It takes twice as long; the first round's files are called run_round1_*.");
	joboptions["sym_name"] = JobOption("Symmetry:", std::string("C1"), "If the molecule is asymmetric, \
set Symmetry group to C1. Note their are multiple possibilities for icosahedral symmetry: \n \
* I1: No-Crowther 222 (standard in Heymann, Chagoyen & Belnap, JSB, 151 (2005) 196–207) \n \
* I2: Crowther 222 \n \
* I3: 52-setting (as used in SPIDER?)\n \
* I4: A different 52 setting \n \
The command 'relion_refine --sym D2 --print_symmetry_ops' prints a list of all symmetry operators for symmetry group D2. \
RELION uses XMIPP's libraries for symmetry operations. \
Therefore, look at the XMIPP Wiki for more details:  http://xmipp.cnb.csic.es/twiki/bin/view/Xmipp/WebHome?topic=Symmetry");

	joboptions["do_ctf_correction"] = JobOption("Do CTF-correction?", true, "If set to Yes, CTFs will be corrected inside the MAP refinement. \
The resulting algorithm intrinsically implements the optimal linear, or Wiener filter. \
Note that CTF parameters for all images need to be given in the input STAR file. \
The command 'relion_refine --print_metadata_labels' will print a list of all possible metadata labels for that STAR file. \
See the RELION Wiki for more details.\n\n Also make sure that the correct pixel size (in Angstrom) is given above!)");
	joboptions["ctf_intact_first_peak"] = JobOption("Ignore CTFs until first peak?", false, "If set to Yes, then CTF-amplitude correction will \
only be performed from the first peak of each CTF onward. This can be useful if the CTF model is inadequate at the lowest resolution. \
Still, in general using higher amplitude contrast on the CTFs (e.g. 10-20%) often yields better results. \
Therefore, this option is not generally recommended: try increasing amplitude contrast (in your input STAR file) first!");

	joboptions["nr_classes"] = JobOption("Number of classes (K):", 1, 1, 50, 1, "The number of classes (K) for a multi-reference refinement. \
With '" + job_ref_mode_options[0] + "' these classes will be made in an unsupervised manner from a single reference by division of the data into random subsets during the first iteration. \
With '" + job_ref_mode_options[1] + "' it is the number of rows of the table of reference maps.");
	float default_T = (is_tomo) ? 1 : 4;
    joboptions["tau_fudge"] = JobOption("Regularisation parameter T:", default_T , 0.1, 10, 0.1, "Bayes law strictly determines the relative weight between \
the contribution of the experimental data and the prior. However, in practice one may need to adjust this weight to put slightly more weight on \
the experimental data to allow optimal results. Values greater than 1 for this regularisation parameter (T in the JMB2011 paper) put more \
weight on the experimental data. Values around 2-4 have been observed to be useful for 3D refinements, values of 1-2 for 2D refinements. \
Too small values yield too-low resolution structures; too high values result in over-estimated resolutions, mostly notable by the apparition of high-frequency noise in the references.");
	joboptions["nr_iter"] = JobOption("Number of iterations:", 25, 1, 50, 1, "Number of iterations to be performed. \
Note that the current implementation of 2D class averaging and 3D classification does NOT comprise a convergence criterium. \
Therefore, the calculations will need to be stopped by the user if further iterations do not yield improvements in resolution or classes. \n\n \
Also note that upon restarting, the iteration number continues to be increased, starting from the final iteration in the previous run. \
The number given here is the TOTAL number of iterations. For example, if 10 iterations have been performed previously and one restarts to perform \
an additional 5 iterations (for example with a finer angular sampling), then the number given here should be 10+5=15.");
	joboptions["do_fast_subsets"] = JobOption("Use fast subsets (for large data sets)?", false, "If set to Yes, the first 5 iterations will be done with random subsets of only K*1500 particles (K being the number of classes); the next 5 with K*4500 particles, the next 5 with 30% of the data set; and the final ones with all data. This was inspired by a cisTEM implementation by Niko Grigorieff et al.");

	joboptions["particle_diameter"] = JobOption("Mask diameter (A):", -1, 0, 1000, 10, "The experimental images will be masked with a soft \
circular mask with this diameter. Make sure this radius is not set too small because that may mask away part of the signal! \
The default, -1, uses the largest mask that fits the box: the box size minus the soft edge (90% of the box for 3D helical \
refinement), rounded down to a whole Angstrom; the output says which. A mask a little wider than the particle keeps out more noise. \
If set to a value larger than the image size no masking will be performed.\n\n\
The same diameter will also be used for a spherical mask of the reference structures if no user-provided mask is specified.\n\n\
For rectangular particles this diameter applies to the box width, unless the masks are set to follow the box length (Class2D, Class3D and Refine3D).");
	joboptions["do_rect_mask_length"] = JobOption("Mask rectangular boxes along their length?", false, "Only for rectangular particles. If set to Yes, the masks are ellipses (an ellipsoid for the reference) with the proportions of the box, whose long axis is the mask diameter above; for helical segments they are combined with the tube mask, so that the whole segment length is used for alignment. If set to No (the default), the mask diameter applies to the box width as before: helical segments are masked with a circle (sphere) that fits the width, and the length beyond it is used only in the reconstruction.\n\nWith Yes, keep the in-plane (psi) search narrow: relion_refine warns when it lets the reference reach across the box width, where its projections wrap around to the other side of the box.");
	joboptions["do_zero_mask"] = JobOption("Mask individual particles with zeros?", true, "If set to Yes, then in the individual particles, \
the area outside a circle with the radius of the particle will be set to zeros prior to taking the Fourier transform. \
This will remove noise and therefore increase sensitivity in the alignment and classification. However, it will also introduce correlations \
between the Fourier components that are not modelled. When set to No, then the solvent area is filled with random noise, which prevents introducing correlations.\
High-resolution refinements (e.g. ribosomes or other large complexes in 3D auto-refine) tend to work better when filling the solvent area with random noise (i.e. setting this option to No), refinements of smaller complexes and most classifications go better when using zeros (i.e. setting this option to Yes).");
	joboptions["highres_limit"] = JobOption("Limit resolution E-step to (A): ", -1, -1, 20, 1, "If set to a positive number, then the expectation step (i.e. the alignment) will be done only including the Fourier components up to this resolution (in Angstroms). \
This is useful to prevent overfitting, as the classification runs in RELION are not to be guaranteed to be 100% overfitting-free (unlike the 3D auto-refine with its gold-standard FSC). In particular for very difficult data sets, e.g. of very small or featureless particles, this has been shown to give much better class averages. \
In such cases, values in the range of 7-12 Angstroms have proven useful.");
    joboptions["do_blush"] = JobOption("Use Blush regularisation?", false, "If set to Yes, relion_refine will use a neural network to perform regularisation by denoising at every iteration, instead of the standard smoothness regularisation.");
    joboptions["blush_version"] = JobOption("Blush network version:", job_blush_version_options, 0, "Which version of the Blush network to use. v1.0 is the original version published in Kiamnius et al (2024) Nature Methods; amy-v1.0 is a newer version that was trained specifically for use with amyloid filaments.");	joboptions["do_ewald"] = JobOption("Use Ewald sphere correction?", false, "If set to Yes, correct for Ewald-sphere curvature (developmental).");
	joboptions["reverse_curvature"] = JobOption("Reverse Ewald curvature?", false, "Try curvature the other way around.");

	joboptions["do_center"] = JobOption("Center class averages?", true, "If set to Yes, every iteration the class average images will be centered on their center-of-mass. This will only work for positive signals, so the particles should be white.");
	joboptions["do_align"] = JobOption("Align classes to largest?", true, "If set to Yes, at the last iteration all classes will be rotationally and translationally aligned to the largest class. This ensures consistent orientation between classes for downstream analysis.");

	joboptions["dont_skip_align"] = JobOption("Perform image alignment?", true, "If set to No, then rather than \
performing both alignment and classification, only classification will be performed. This allows the use of very focused masks.\
This requires that the optimal orientations of all particles are already stored in the input STAR file. ");
	joboptions["sampling"] = JobOption("Angular sampling interval:", job_sampling_options, 2, "There are only a few discrete \
angular samplings possible because we use the HealPix library to generate the sampling of the first two Euler angles on the sphere. \
The samplings are approximate numbers and vary slightly over the sphere.\n\n \
If auto-sampling is used, this will be the value for the first iteration(s) only, and the sampling rate will be increased automatically after that.");
	joboptions["offset_range"] = JobOption("Offset search range (pix):", 5, 0, 30, 1, "Probabilities will be calculated only for translations \
in a circle with this radius (in pixels). The center of this circle changes at every iteration and is placed at the optimal translation \
for each image in the previous iteration.\n\n \
If auto-sampling is used, this will be the value for the first iteration(s) only, and the sampling rate will be increased automatically after that.");
	joboptions["offset_step"] = JobOption("Offset search step (pix):", 1, 0.1, 5, 0.1, "Translations will be sampled with this step-size (in pixels).\
Translational sampling is also done using the adaptive approach. \
Therefore, if adaptive=1, the translations will first be evaluated on a 2x coarser grid.\n\n \
If auto-sampling is used, this will be the value for the first iteration(s) only, and the sampling rate will be increased automatically after that.");
	joboptions["do_local_ang_searches"] = JobOption("Perform local angular searches?", false, "If set to Yes, then rather than \
performing exhaustive angular searches, local searches within the range given below will be performed. \
A prior Gaussian distribution centered at the optimal orientation in the previous iteration and \
with a stddev of 1/3 of the range given below will be enforced.");
	joboptions["sigma_angles"] = JobOption("Local angular search range:", 5., 0, 15, 0.1, "Local angular searches will be performed \
within +/- the given amount (in degrees) from the optimal orientation in the previous iteration. \
A Gaussian prior (also see previous option) will be applied, so that orientations closer to the optimal orientation \
in the previous iteration will get higher weights than those further away.");
	joboptions["coarse_early"] = JobOption("Coarser sampling early?", true, "If set to Yes (the default), the angular search uses one healpix order coarser than the sampling above (e.g. 1.8 instead of 0.9 degrees) until the last 3 iterations, which use the sampling above. In helical tests this took 2-3 times less time with the same resolution of the final classes, whereas the coarser sampling in all iterations lost resolution. Not used together with 'Allow coarser sampling', which then decides the sampling instead. The number of final iterations can be set with --coarse_early_final_iters (Additional arguments).");
	joboptions["allow_coarser"] = JobOption("Allow coarser sampling?", false, "If set to Yes, the program will use coarser angular and translational samplings if the estimated accuracies of the assignments is still low in the earlier iterations. This may speed up the calculations.");
	joboptions["relax_sym"] = JobOption("Relax symmetry:", std::string(""), "With this option, poses related to the standard local angular search range by the given point group will also be explored. For example, if you have a pseudo-symmetric dimer A-A', refinement or classification in C1 with symmetry relaxation by C2 might be able to improve distinction between A and A'. Note that the reference must be more-or-less aligned to the convention of (pseudo-)symmetry operators. For details, see Ilca et al 2019 and Abrishami et al 2020 cited in the About dialog.");

    if (is_tomo)
        joboptions["sigma_tilt"] = JobOption("Prior width on tilt angle (deg):", -1, -1, 30, 1, "The width of the prior on the tilt angle: angular searches will be +/-3 times this value. Tilt priors will be defined when particles have been picked as filaments, on spheres or on manifolds. Setting this width to a negative value will lead to no prior being used on the tilt angle.");


	joboptions["do_helix"] = JobOption("Do helical reconstruction?", false, "If set to Yes, then perform 3D helical reconstruction.");
	joboptions["helical_tube_inner_diameter"] = JobOption("Tube diameter - inner (A):", std::string("-1"),"Inner and outer diameter (in Angstroms) of the reconstructed helix spanning across Z axis. \
Set the inner diameter to negative value if the helix is not hollow in the center. The outer diameter should be slightly larger than the actual width of helical tubes because it also decides the shape of 2D \
particle mask for each segment. If the psi priors of the extracted segments are not accurate enough due to high noise level or flexibility of the structure, then set the outer diameter to a large value.");
	joboptions["helical_tube_outer_diameter"] = JobOption("Tube diameter - outer (A):", std::string("-1"),"Inner and outer diameter (in Angstroms) of the reconstructed helix spanning across Z axis. \
Set the inner diameter to negative value if the helix is not hollow in the center. The outer diameter should be slightly larger than the actual width of helical tubes because it also decides the shape of 2D \
particle mask for each segment. If the psi priors of the extracted segments are not accurate enough due to high noise level or flexibility of the structure, then set the outer diameter to a large value.");
	joboptions["helical_cylindrical_mask"] = JobOption("Use cylindrical mask?", true, "If set to Yes, helical segments are masked with a cylinder: as wide as the tube diameter \
and as long as the mask diameter (Optimisation tab) along the helical axis, with soft edges in both directions. \
If set to No, the tube is masked within a circle (sphere) of the mask diameter, as before.");
	joboptions["range_rot"] = JobOption("Angular search range - rot (deg):", std::string("-1"), "Local angular searches will be performed \
within +/- of the given amount (in degrees) from the optimal orientation in the previous iteration. The default negative value means that no local searches will be performed. \
A Gaussian prior will be applied, so that orientations closer to the optimal orientation \
in the previous iteration will get higher weights than those further away.\n\nThese ranges will only be applied to the \
rot, tilt and psi angles in the first few iterations (global searches for orientations) in 3D helical reconstruction. \
Values of 9 or 15 degrees are commonly used. Higher values are recommended for more flexible structures and more memory and computation time will be used. \
A range of 15 degrees means sigma = 5 degrees.\n\nThese options will be invalid if you choose to perform local angular searches or not to perform image alignment on 'Sampling' tab.");
	joboptions["range_tilt"] = JobOption("Angular search range - tilt (deg):", std::string("5"), "Local angular searches will be performed \
within +/- the given amount (in degrees) from the optimal orientation in the previous iteration. \
A Gaussian prior (also see previous option) will be applied, so that orientations closer to the optimal orientation \
in the previous iteration will get higher weights than those further away.\n\nThese ranges will only be applied to the \
rot, tilt and psi angles in the first few iterations (global searches for orientations) in 3D helical reconstruction. \
Values of 9 or 15 degrees are commonly used. Higher values are recommended for more flexible structures and more memory and computation time will be used. \
A range of 15 degrees means sigma = 5 degrees.\n\nThese options will be invalid if you choose to perform local angular searches or not to perform image alignment on 'Sampling' tab.");
	joboptions["range_psi"] = JobOption("Angular search range - psi (deg):", std::string("5"), "Local angular searches will be performed \
within +/- the given amount (in degrees) from the optimal orientation in the previous iteration. \
A Gaussian prior (also see previous option) will be applied, so that orientations closer to the optimal orientation \
in the previous iteration will get higher weights than those further away.\n\nThese ranges will only be applied to the \
rot, tilt and psi angles in the first few iterations (global searches for orientations) in 3D helical reconstruction. \
Values of 9 or 15 degrees are commonly used. Higher values are recommended for more flexible structures and more memory and computation time will be used. \
A range of 15 degrees means sigma = 5 degrees.\n\nThese options will be invalid if you choose to perform local angular searches or not to perform image alignment on 'Sampling' tab.");
	joboptions["helical_nr_asu"] = JobOption("Number of unique asymmetrical units:", 3, 1, 100, 1, "Number of unique helical asymmetrical units in each segment box. If the inter-box distance (set in segment picking step) \
is 100 Angstroms and the estimated helical rise is ~20 Angstroms, then set this value to 100 / 20 = 5 (nearest integer). This integer should not be less than 1. The correct value is essential in measuring the \
signal to noise ratio in helical reconstruction.");
	joboptions["helical_twist_initial"] =  JobOption("Initial helical twist (deg):", std::string("0"),"Initial helical symmetry. Set helical twist (in degrees) to positive value if it is a right-handed helix. \
Helical rise is a positive value in Angstroms. If local searches of helical symmetry are planned, initial values of helical twist and rise should be within their respective ranges.");
	joboptions["helical_rise_initial"] = JobOption("Initial helical rise (A):", std::string("0"), "Initial helical symmetry. Set helical twist (in degrees) to positive value if it is a right-handed helix. \
Helical rise is a positive value in Angstroms. If local searches of helical symmetry are planned, initial values of helical twist and rise should be within their respective ranges.");
	joboptions["helical_z_percentage"] = JobOption("Central Z length (%):", 30., 5., 80., 1., "Reconstructed helix suffers from inaccuracies of orientation searches. \
The central part of the box contains more reliable information compared to the top and bottom parts along Z axis, where Fourier artefacts are also present if the \
number of helical asymmetrical units is larger than 1. Therefore, information from the central part of the box is used for searching and imposing \
helical symmetry in real space. Set this value (%) to the central part length along Z axis divided by the box size. Values around 30% are commonly used.");
	joboptions["do_local_search_helical_symmetry"] = JobOption("Do local searches of symmetry?", false, "If set to Yes, then perform local searches of helical twist and rise within given ranges.");
	joboptions["helical_twist_min"] = JobOption("Helical twist search (deg) - Min:", std::string("0"), "Minimum, maximum and initial step for helical twist search. Set helical twist (in degrees) \
to positive value if it is a right-handed helix. Generally it is not necessary for the user to provide an initial step (less than 1 degree, 5~1000 samplings as default). But it needs to be set manually if the default value \
does not guarantee convergence. The program cannot find a reasonable symmetry if the true helical parameters fall out of the given ranges. Note that the final reconstruction can still converge if wrong helical and point group symmetry are provided.");
	joboptions["helical_twist_max"] = JobOption("Helical twist search (deg) - Max:", std::string("0"), "Minimum, maximum and initial step for helical twist search. Set helical twist (in degrees) \
to positive value if it is a right-handed helix. Generally it is not necessary for the user to provide an initial step (less than 1 degree, 5~1000 samplings as default). But it needs to be set manually if the default value \
does not guarantee convergence. The program cannot find a reasonable symmetry if the true helical parameters fall out of the given ranges. Note that the final reconstruction can still converge if wrong helical and point group symmetry are provided.");
	joboptions["helical_twist_inistep"] = JobOption("Helical twist search (deg) - Step:", std::string("0"), "Minimum, maximum and initial step for helical twist search. Set helical twist (in degrees) \
to positive value if it is a right-handed helix. Generally it is not necessary for the user to provide an initial step (less than 1 degree, 5~1000 samplings as default). But it needs to be set manually if the default value \
does not guarantee convergence. The program cannot find a reasonable symmetry if the true helical parameters fall out of the given ranges. Note that the final reconstruction can still converge if wrong helical and point group symmetry are provided.");
	joboptions["helical_rise_min"] = JobOption("Helical rise search (A) - Min:", std::string("0"), "Minimum, maximum and initial step for helical rise search. Helical rise is a positive value in Angstroms. \
Generally it is not necessary for the user to provide an initial step (less than 1% the initial helical rise, 5~1000 samplings as default). But it needs to be set manually if the default value \
does not guarantee convergence. The program cannot find a reasonable symmetry if the true helical parameters fall out of the given ranges. Note that the final reconstruction can still converge if wrong helical and point group symmetry are provided.");
	joboptions["helical_rise_max"] = JobOption("Helical rise search (A) - Max:", std::string("0"), "Minimum, maximum and initial step for helical rise search. Helical rise is a positive value in Angstroms. \
Generally it is not necessary for the user to provide an initial step (less than 1% the initial helical rise, 5~1000 samplings as default). But it needs to be set manually if the default value \
does not guarantee convergence. The program cannot find a reasonable symmetry if the true helical parameters fall out of the given ranges. Note that the final reconstruction can still converge if wrong helical and point group symmetry are provided.");
	joboptions["helical_rise_inistep"] = JobOption("Helical rise search (A) - Step:", std::string("0"), "Minimum, maximum and initial step for helical rise search. Helical rise is a positive value in Angstroms. \
Generally it is not necessary for the user to provide an initial step (less than 1% the initial helical rise, 5~1000 samplings as default). But it needs to be set manually if the default value \
does not guarantee convergence. The program cannot find a reasonable symmetry if the true helical parameters fall out of the given ranges. Note that the final reconstruction can still converge if wrong helical and point group symmetry are provided.");
	joboptions["helical_range_distance"] = JobOption("Local averaging - range (Å)", std::string("-1"), "Local averaging of orientations and translations will be performed within a range of +/- this value (in Angstroms). This also requires providing the N-start number of the helical symmetry (e.g. 2 for tau PHFs and 1 for tau SFs). Polarities are also set to be the same for segments coming from the same tube during local refinement. \
Values of ~ 100 Angstroms are recommended for the range. Set the range to negative to disable local averaging (in which case the Nstart number is also ignored).");
    joboptions["helical_nstart"] = JobOption("Local averaging - N-start symmetry", std::string("1"), "Local averaging of orientations and translations will be performed within a range of +/- this value (in Angstroms). This also requires providing the N-start number of the helical symmetry (e.g. 2 for tau PHFs and 1 for tau SFs). Polarities are also set to be the same for segments coming from the same tube during local refinement. \
Values of ~ 2.0 are recommended for the range. Set the range to negative to disable local averaging (in which case the Nstart number is also ignored).");
    joboptions["keep_tilt_prior_fixed"] = JobOption("Keep tilt-prior fixed:", true, "If set to yes, the tilt prior will not change during the optimisation. If set to No, at each iteration the tilt prior will move to the optimal tilt value for that segment from the previous iteration.");
	joboptions["helical_tilt_weight_sigma"] = JobOption("Tilt down-weighting sigma (deg):", std::string("-1"), "If positive, the contribution of each orientation to the reconstruction (not to the alignment) is multiplied by a Gaussian of this width (in degrees) centred at a tilt of 90 degrees. This counteracts the build-up of out-of-plane tilts at the edges of the tilt search range from one iteration to the next. Set to a negative value to switch it off. Can be changed when continuing a run.");
	addHelicalEndWeightOption(joboptions, "reconstruction");

	joboptions["do_keep_full_filaments"] = JobOption("Keep full filaments during classification?", true, "If set to Yes, then all segments from the same filament (i.e. same micrograph and same helical tube ID) will be assigned to the same 3D class at each iteration during classification. This helps ensure that entire filaments are classified consistently.");
	addFilamentContextOptions(joboptions, "the 3D classes of neighbouring segments are strongly correlated");

	joboptions["do_parallel_discio"] = JobOption("Use parallel disc I/O?", true, "If set to Yes, all MPI followers will read their own images from disc. \
Otherwise, only the leader will read images and send them through the network to the followers. Parallel file systems like gluster of fhgfs are good at parallel disc I/O. NFS may break with many followers reading in parallel. If your datasets contain particles with different box sizes, you have to say Yes.");
	joboptions["nr_pool"] = JobOption("Number of pooled particles:", 3, 1, 16, 1, "Particles are processed in individual batches by MPI followers. During each batch, a stack of particle images is only opened and closed once to improve disk access times. \
All particle images of a single batch are read into memory together. The size of these batches is at least one particle per thread used. The nr_pooled_particles parameter controls how many particles are read together for each thread. If it is set to 3 and one uses 8 threads, batches of 3x8=24 particles will be read together. \
This may improve performance on systems where disk access, and particularly metadata handling of disk access, is a problem. It has a modest cost of increased RAM usage.");
	joboptions["do_pad1"] = JobOption("Skip padding?", false, "If set to Yes, the calculations will not use padding in Fourier space for better interpolation in the references. Otherwise, references are padded 2x before Fourier transforms are calculated. Skipping padding (i.e. use --pad 1) gives nearly as good results as using --pad 2, but some artifacts may appear in the corners from signal that is folded back.");
	joboptions["do_preread_images"] = JobOption("Pre-read all particles into RAM?", false, "If set to Yes, all particle images will be read into computer memory, which will greatly speed up calculations on systems with slow disk access. However, one should of course be careful with the amount of RAM available. \
Because particles are read in float-precision, it will take ( N * box_size * box_size * 4 / (1024 * 1024 * 1024) ) Giga-bytes to read N particles into RAM. For 100 thousand 200x200 images, that becomes 15Gb, or 60 Gb for the same number of 400x400 particles. \
Remember that running a single MPI follower on each node that runs as many threads as available cores will have access to all available RAM. \n \n If parallel disc I/O is set to No, then only the leader reads all particles into RAM and sends those particles through the network to the MPI followers during the refinement iterations.");
	const char *default_scratch = getenv("RELION_SCRATCH_DIR");
	if (default_scratch == NULL)
	{
		default_scratch = DEFAULTSCRATCHDIR;
	}
	joboptions["scratch_dir"] = JobOption("Copy particles to scratch directory:", std::string(default_scratch), "If a directory is provided here, then RELION will create a sub-directory in it called relion_volatile. For new jobs, the default is expanded from RELION_SCRATCH_DIR into a project/job-specific scratch directory. If that relion_volatile directory already exists, it will be wiped. Then, the program will copy all input particles into a large stack inside the relion_volatile subdirectory. \
Provided this directory is on a fast local drive (e.g. an SSD drive), processing in all the iterations will be faster. If the job finishes correctly, the relion_volatile directory will be wiped. If the job crashes, you may want to remove it yourself.");

	const char *default_cache = getenv("RELION_CACHE_DIRECTORY");
	if (default_cache == NULL)
		default_cache = "";
	joboptions["cache_dir"] = JobOption("Local SSD cache directory:", std::string(default_cache), "If a directory is provided here, particle stacks will be cached in subdirectory relion_cache/ for reuse across multiple jobs. The default can be set via the RELION_CACHE_DIRECTORY environment variable. Unlike --scratch_dir, cached data persists after the job finishes and is reused on cache hit in subsequent jobs.");
	joboptions["cache_copy_threads"] = JobOption("Cache copy threads:", std::string("4"), "Number of parallel threads for cache file copy.");

	joboptions["keep_all_iter"] = JobOption("Keep all iterations?", keepAllIterationsDefault(), "If set to No (the default), the files of each iteration are deleted once the next iteration has been written, keeping only the last iteration, plus iteration 0 (the prepared initial reference) of a job that starts from a reference. This saves most of the disk space of a classification or refinement. Set to Yes to keep every iteration, e.g. to continue from an earlier one. The default can be set with the environment variable RELION_KEEP_ALL_ITERATIONS.");
	joboptions["do_combine_thru_disc"] = JobOption("Combine iterations through disc?", false, "If set to Yes, at the end of every iteration all MPI followers will write out a large file with their accumulated results. The MPI leader will read in all these files, combine them all, and write out a new file with the combined results. \
All MPI salves will then read in the combined results. This reduces heavy load on the network, but increases load on the disc I/O. \
This will affect the time it takes between the progress-bar in the expectation step reaching its end (the mouse gets to the cheese) and the start of the ensuing maximisation step. It will depend on your system setup which is most efficient.");

	joboptions["use_gpu"] = JobOption("Use GPU acceleration?", false, "If set to Yes, the job will try to use GPU acceleration.");
	joboptions["gpu_ids"] = JobOption("Which GPUs to use:", std::string(""), "This argument is not necessary. If left empty, the job itself will try to allocate available GPU resources. You can override the default allocation by providing a list of which GPUs (0,1,2,3, etc) to use. MPI-processes are separated by ':', threads by ','.  For example: '0,0:1,1:0,0:1,1'");
}

bool RelionJob::getCommandsClass3DJob(std::string &outputname, std::vector<std::string> &commands,
		std::string &final_command, bool do_makedir, int job_counter, std::string &error_message)
{
	commands.clear();
	initialisePipeline(outputname, job_counter);
	std::string command;

	if (joboptions["nr_mpi"].getNumber(error_message) > 1)
		command="`which relion_refine_mpi`";
	else
		command="`which relion_refine`";
	if (error_message != "") return false;

	FileName fn_run = "run";
	if (is_continue)
	{
		if (joboptions["fn_cont"].getString() == "")
		{
			error_message = "ERROR: empty field for continuation STAR file...";
			return false;
		}
		int pos_it = joboptions["fn_cont"].getString().rfind("_it");
		int pos_op = joboptions["fn_cont"].getString().rfind("_optimiser");
		if (pos_it < 0 || pos_op < 0)
			std::cerr << "Warning: invalid optimiser.star filename provided for continuation run: " << joboptions["fn_cont"].getString() << std::endl;
		// SHWS 10dec2020: switch off using run_ctXX output for continue jobs, as this will affect Schedulers
		//int it = (int)textToFloat((joboptions["fn_cont"].getString().substr(pos_it+3, 6)).c_str());
		//fn_run += "_ct" + floatToString(it);;
		command += " --continue " + joboptions["fn_cont"].getString();

	}

	command += " --o " + outputname + fn_run;

	int my_iter = (int)joboptions["nr_iter"].getNumber(error_message);
	if (error_message != "") return false;

	int my_classes = (int)joboptions["nr_classes"].getNumber(error_message);
	if (error_message != "") return false;

	// One reference per class: the table decides the maps and the job-wide options it covers
	const bool per_class = joboptions["ref_mode"].getString() == job_ref_mode_options[1];
	reflist::PerClassRefs table_refs;
	reflist::Resolved refs;
	if (per_class)
	{
		if (!is_continue && !reflist::perClassRefs(joboptions["ref_table"].getString(), my_classes,
		        joboptions["do_helix"].getBoolean(), joboptions["do_local_search_helical_symmetry"].getBoolean(), table_refs, error_message))
		{
			error_message = "ERROR: " + error_message;
			return false;
		}
		refs.maps = table_refs.table.maps;
		refs.ref_argument = reflist::tableStarNameFor(table_refs.table);
	}
	// Otherwise the field can still hold several maps (a list, or a STAR file, as saved by earlier versions):
	// one class per map, whatever K says
	else if (!reflist::resolve(joboptions["fn_ref"].getString(), refs, error_message))
	{
		error_message = "ERROR: " + error_message;
		return false;
	}
	else if (refs.is_list || (refs.is_star && refs.star_readable))
		my_classes = (int)refs.maps.size();
	// A job-wide option, or the value the per-class table gives it
	auto option = [&](const std::string &key) {
		auto it = table_refs.job.find(key);
		return it != table_refs.job.end() ? it->second : joboptions[key].getString();
	};
	auto number = [&](const std::string &key) {
		auto it = table_refs.job.find(key);
		return it != table_refs.job.end() ? textToFloat(it->second) : joboptions[key].getNumber(error_message);
	};

	outputNodes = getOutputNodesRefine(outputname + fn_run, "Class3D", my_iter, my_classes, 3, 1, is_tomo);

	if (!is_continue)
	{
        if (is_tomo)
        {
            error_message = getTomoInputCommmand(true, command, HAS_OPTIONAL, HAS_COMPULSORY, HAS_NOT, HAS_NOT);
            if (error_message != "") return false;

            Node node1( outputname + fn_run + "_optimisation_set.star", LABEL_CLASS3D_OPTSET);
            outputNodes.push_back(node1);

            float sigma = joboptions["sigma_tilt"].getNumber(error_message);
            if (error_message != "") return false;
            if (sigma > 0.)
            {
                command += " --sigma_tilt " + joboptions["sigma_tilt"].getString();
            }

        }
        else
        {
            if (joboptions["fn_img"].getString() == "")
            {
                error_message = "ERROR: empty field for input STAR file...";
                return false;
            }
            else
            {
                command += " --i " + joboptions["fn_img"].getString();
                Node node(joboptions["fn_img"].getString(), joboptions["fn_img"].node_type);
                inputNodes.push_back(node);
            }
        }

        if (!per_class && joboptions["fn_ref"].getString() == "")
        {
            error_message = "ERROR: empty field for reference.";
            return false;
        }
        else
		{
			if (per_class && do_makedir)
			{
				// One map may start several classes: check each once
				std::vector<std::string> unique;
				for (const std::string &map : refs.maps)
					if (std::find(unique.begin(), unique.end(), map) == unique.end())
						unique.push_back(map);
				if (!reflist::checkMaps(unique, error_message) ||
				    !reflist::writeTable(refs.ref_argument, table_refs.table, error_message))
				{
					error_message = "ERROR: " + error_message;
					return false;
				}
			}
			if (refs.is_list && do_makedir)
			{
				if (!reflist::checkMaps(refs.maps, error_message) ||
				    !reflist::writeStar(refs.ref_argument, refs.maps, error_message))
				{
					error_message = "ERROR: " + error_message;
					return false;
				}
			}
			// Per-class point groups only apply at reconstruction: the shared orientation search must be C1
			reflist::ClassTable settings;
			std::string ignored;
			const int sym_col = (refs.is_star && reflist::readTable(refs.ref_argument, settings, ignored)) ? settings.column("rlnSymmetryGroup") : -1;
			auto upper = [](std::string s) { for (char &c : s) c = toupper(c); return s; };
			const std::string job_sym = upper(joboptions["sym_name"].getString());
			if (sym_col >= 0 && job_sym != "C1")
				for (const std::vector<std::string> &row : settings.cells)
					if (upper(row[sym_col]) != job_sym)
					{
						error_message = "ERROR: the reference STAR file gives each class its own symmetry; set Symmetry on the Reference tab to C1.";
						return false;
					}
			command += " --ref " + refs.ref_argument;
			if (refs.ref_argument != "None")
            {
				// One input node per map; a STAR file that cannot be read yet only registers itself
				std::vector<std::string> registered;
				for (const std::string &map : refs.maps)
				{
					if (std::find(registered.begin(), registered.end(), map) != registered.end())
						continue;
					registered.push_back(map);
					Node node(map, joboptions["fn_ref"].node_type);
					inputNodes.push_back(node);
				}
				if (refs.maps.empty())
				{
					Node node(refs.ref_argument, joboptions["fn_ref"].node_type);
					inputNodes.push_back(node);
				}
				// Masks of single classes (one mask for all is the reference mask below)
				if (table_refs.table.column("rlnSolventMaskName") >= 0)
					for (const std::string &mask : table_refs.mask_files)
					{
						Node node(mask, joboptions["fn_mask"].node_type);
						inputNodes.push_back(node);
					}
            }
			if (!joboptions["ref_correct_greyscale"].getBoolean())
				command += " --firstiter_cc";

            if (joboptions["trust_ref_size"].getBoolean())
                command += " --trust_ref_size";
		}

		if (joboptions["ini_high"].getNumber(error_message) > 0.)
			command += " --ini_high " + joboptions["ini_high"].getString();
		if (error_message != "") return false;

	}

	// Always do compute stuff
	if (!joboptions["do_combine_thru_disc"].getBoolean())
		command += " --dont_combine_weights_via_disc";
	// Emitted either way, so that the job does what the GUI shows whatever RELION_KEEP_ALL_ITERATIONS says
	command += joboptions["keep_all_iter"].getBoolean() ? " --keep_all_iterations" : " --dont_keep_all_iterations";
	if (!joboptions["do_parallel_discio"].getBoolean())
		command += " --no_parallel_disc_io";
	if (joboptions["do_preread_images"].getBoolean())
		command += " --preread_images " ;
	else if (joboptions["scratch_dir"].getString() != "")
		command += " --scratch_dir " +  joboptions["scratch_dir"].getString();
	if (joboptions["cache_dir"].getString() != "")
		command += " --cache_dir " +  joboptions["cache_dir"].getString()
				   + " --cache_copy_threads " + joboptions["cache_copy_threads"].getString();
	command += " --pool " + joboptions["nr_pool"].getString();
	if (joboptions["do_pad1"].getBoolean())
		command += " --pad 1 ";
	else
		command += " --pad 2 ";

	// CTF stuff
	if (!is_continue)
	{
		if (joboptions["do_ctf_correction"].getBoolean())
		{
			command += " --ctf";
			if (joboptions["ctf_intact_first_peak"].getBoolean())
				command += " --ctf_intact_first_peak";
		}
	}

	// Optimisation
	command += " --iter " + joboptions["nr_iter"].getString();
	command += " --tau2_fudge " + joboptions["tau_fudge"].getString();
	command += " --particle_diameter " + joboptions["particle_diameter"].getString();
	if (joboptions["do_rect_mask_length"].getBoolean())
		command += " --rect_mask_length";
	if (!is_continue)
	{
		if (joboptions["do_fast_subsets"].getBoolean())
			command += " --fast_subsets ";

		command += " --K " + ((refs.is_list || (refs.is_star && refs.star_readable)) ? integerToString(my_classes) : joboptions["nr_classes"].getString());
		// Always flatten the solvent
		command += " --flatten_solvent";
		if (joboptions["do_zero_mask"].getBoolean())
			command += " --zero_mask";
		if (joboptions["highres_limit"].getNumber(error_message) > 0)
			command += " --strict_highres_exp " + joboptions["highres_limit"].getString();
		if (error_message != "") return false;
	}

	if (joboptions["do_blush"].getBoolean())
		command += " --blush ";
		command += " --blush_model " + joboptions["blush_version"].getString();

	if (joboptions["do_ewald"].getBoolean())
	{
		command += " --ewald";
		if (joboptions["reverse_curvature"].getBoolean())
			command += " --reverse_curvature";
	}

	if (joboptions["do_center"].getBoolean())
		command += " --center_classes ";
	else
		command += " --dont_center_classes ";
	if (joboptions["do_align"].getBoolean())
		command += " --align_classes ";
	else
		command += " --dont_align_classes ";

	// A continuation keeps the masks of each class from the run it continues
	const bool masks = !(per_class && is_continue);
	if (masks && option("fn_mask").length() > 0)
	{
		command += " --solvent_mask " + option("fn_mask");
		Node node(option("fn_mask"), joboptions["fn_mask"].node_type);
		inputNodes.push_back(node);
	}

	if (masks)
	{
		if (option("do_auto_mask") == "Yes")
		{
			if (option("fn_mask").length() > 0)
			{
				error_message = "ERROR: give either a reference mask or use automatic masks, not both.";
				return false;
			}
			joboptions["auto_mask_start_res"].getNumber(error_message);
			joboptions["auto_mask_soft"].getNumber(error_message);
			joboptions["auto_mask_mass"].getNumber(error_message);
			if (error_message != "") return false;
			command += " --auto_mask --auto_mask_start_res " + joboptions["auto_mask_start_res"].getString()
			         + " --auto_mask_soft " + joboptions["auto_mask_soft"].getString()
			         + " --auto_mask_mass " + joboptions["auto_mask_mass"].getString();
		}
		else
		{
			command += " --dont_auto_mask";
		}
	}

	// Not saved in the optimiser.star: given again in a continuation
	if (joboptions["do_write_unmasked"].getBoolean())
		command += " --write_unmasked_maps";

	// Sampling
	if (!joboptions["dont_skip_align"].getBoolean())
	{
		command += " --skip_align ";
	}
	else
	{
		int iover = 1;
		command += " --oversampling " + floatToString((float)iover);
		int sampling = JobOption::getHealPixOrder(joboptions["sampling"].getString());
		if (sampling <= 0)
		{
			error_message = "Wrong choice for sampling";
			return false;
		}
		// The sampling given in the GUI will be the oversampled one!
		command += " --healpix_order " + integerToString(sampling - iover);

		// Manually input local angular searches
		if (joboptions["do_local_ang_searches"].getBoolean())
		{
			command += " --sigma_ang " + floatToString(joboptions["sigma_angles"].getNumber(error_message) / 3.);
			if (joboptions["relax_sym"].getString().length() > 0)
				command += " --relax_sym " + joboptions["relax_sym"].getString();

			if (error_message != "") return false;
		}

		// Offset range
		command += " --offset_range " + joboptions["offset_range"].getString();
		// The sampling given in the GUI will be the oversampled one!
		command += " --offset_step " +  floatToString(joboptions["offset_step"].getNumber(error_message) * pow(2., iover));
		if (error_message != "") return false;

		if (joboptions["allow_coarser"].getBoolean())
		{
			command += " --allow_coarser_sampling";
		}
		command += joboptions["coarse_early"].getBoolean() ? " --coarse_early" : " --dont_coarse_early";
	}

	// Provide symmetry, and always do norm and scale correction
	if (!is_continue)
	{
		command += " --sym " + option("sym_name");
		command += " --norm --scale ";
	}

	if ( (!is_continue) && (joboptions["do_helix"].getBoolean()) )
	{
		label += ".helical";

		command += " --helix";

		float inner_diam = number("helical_tube_inner_diameter");
		if (error_message != "") return false;
		if (inner_diam > 0.)
			command += " --helical_inner_diameter " + option("helical_tube_inner_diameter");

		command += " --helical_outer_diameter " + option("helical_tube_outer_diameter");
		command += joboptions["helical_cylindrical_mask"].getBoolean() ? " --helical_cylindrical_mask" : " --dont_helical_cylindrical_mask";
        command += " --helical_nr_asu " + joboptions["helical_nr_asu"].getString();
        command += " --helical_twist_initial " + option("helical_twist_initial");
        command += " --helical_rise_initial " + option("helical_rise_initial");

        float myz = joboptions["helical_z_percentage"].getNumber(error_message) / 100.;
        if (error_message != "") return false;
        command += " --helical_z_percentage " + floatToString(myz);

        if (joboptions["do_local_search_helical_symmetry"].getBoolean())
        {
            command += " --helical_symmetry_search";
            command += " --helical_twist_min " + option("helical_twist_min");
            command += " --helical_twist_max " + option("helical_twist_max");

            float twist_inistep = number("helical_twist_inistep");
            if (error_message != "") return false;
            if (twist_inistep > 0.)
                command += " --helical_twist_inistep " + option("helical_twist_inistep");

            command += " --helical_rise_min " + option("helical_rise_min");
            command += " --helical_rise_max " + option("helical_rise_max");

            float rise_inistep = number("helical_rise_inistep");
            if (error_message != "") return false;
            if (rise_inistep > 0.)
                command += " --helical_rise_inistep " + option("helical_rise_inistep");
        }
        if (joboptions["keep_tilt_prior_fixed"].getBoolean())
			command += " --helical_keep_tilt_prior_fixed";
		if ( (joboptions["dont_skip_align"].getBoolean()) && (!joboptions["do_local_ang_searches"].getBoolean()) )
		{
			float val = joboptions["range_tilt"].getNumber(error_message);
			if (error_message != "") return false;
			val = (val < 0.) ? (0.) : (val);
			val = (val > 90.) ? (90.) : (val);
			command += " --sigma_tilt " + floatToString(val / 3.);

			val = joboptions["range_psi"].getNumber(error_message);
			if (error_message != "") return false;
			val = (val < 0.) ? (0.) : (val);
			val = (val > 90.) ? (90.) : (val);
			command += " --sigma_psi " + floatToString(val / 3.);

			val = joboptions["range_rot"].getNumber(error_message);
			if (error_message != "") return false;
			val = (val < 0.) ? (0.) : (val);
			val = (val > 90.) ? (90.) : (val);
			command += " --sigma_rot " + floatToString(val / 3.);

			val = joboptions["helical_range_distance"].getNumber(error_message);
			if (error_message != "") return false;
			if (val > 0.)
            {
                // val is the distance (3 sigma) over which neighbouring segments are averaged, in Angstroms
                command += " --helical_sigma_distance_A " + floatToString(val / 3.);
                int nstart = joboptions["helical_nstart"].getNumber(error_message);
                command += " --helical_nstart " + floatToString(nstart);
            }
		}
	}

	if (joboptions["do_helix"].getBoolean())
	{
		float tilt_weight_sigma = joboptions["helical_tilt_weight_sigma"].getNumber(error_message);
		if (error_message != "") return false;
		if (tilt_weight_sigma > 0.)
			command += " --helical_tilt_weight_sigma " + joboptions["helical_tilt_weight_sigma"].getString();
		if (!addHelicalEndWeightCommand(joboptions, command, error_message)) return false;
		if (!addFilamentContextCommand(joboptions, command, error_message)) return false;
		command += joboptions["do_keep_full_filaments"].getBoolean()
		         ? " --keep_full_filaments" : " --dont_keep_full_filaments";
		command += joboptions["helctx_track_smooth"].getBoolean()
		         ? " --helical_track_smooth" : " --dont_helical_track_smooth";
		RFLOAT range_psi = 0.;
		if (joboptions["dont_skip_align"].getBoolean() && !joboptions["do_local_ang_searches"].getBoolean())
		{
			range_psi = joboptions["range_psi"].getNumber(error_message);
			if (error_message != "") return false;
		}
		command += (range_psi > 0. && joboptions["helctx_polarity"].getBoolean())
		         ? " --helical_polarity" : " --dont_helical_polarity";
	}

	// Running stuff
	command += " --j " + joboptions["nr_threads"].getString();

	// GPU-stuff
	if (joboptions["use_gpu"].getBoolean())
	{
		if (!joboptions["dont_skip_align"].getBoolean() && !gpuswitch::on("RELION_GPU_SKIP_ALIGN"))
		{
			error_message = "ERROR: you cannot use GPUs when skipping image alignments (RELION_GPU_SKIP_ALIGN=0 is set; unset it to allow it).";
			return false;
		}
		command += " --gpu \"" + joboptions["gpu_ids"].getString() + "\"";
	}

	// Other arguments
	command += " " + joboptions["other_args"].getString();

	// Two rounds: the first with its own output root, the second from its last class maps
	const bool two_rounds = !is_continue && joboptions["do_two_rounds"].getBoolean();
	if (two_rounds)
	{
		const std::string out = " --o " + outputname + fn_run, ref = " --ref " + refs.ref_argument;
		const std::string out1 = " --o " + outputname + fn_run + "_round1";
		std::string round1 = command, round2 = command;
		round1.replace(round1.find(out), out.size(), out1);
		std::string fn_model = outputname + fn_run + "_round1_it" + integerToString(my_iter, 3) + "_model.star";
		round2.replace(round2.find(ref), ref.size(), " --ref " + fn_model);
		const RFLOAT ini_high = joboptions["ini_high"].getNumber(error_message);
		if (error_message != "") return false;
		if (ini_high <= 0. || ini_high > 20.)
		{
			const std::string ini = " --ini_high " + joboptions["ini_high"].getString();
			const size_t pos = round2.find(ini);
			if (pos != std::string::npos)
				round2.erase(pos, ini.size());
			round2 += " --ini_high 20";
		}
		round2 += " --ref_lowpass 20";
		commands.push_back(round1);
		commands.push_back(round2);
	}
	else
		commands.push_back(command);

	return prepareFinalCommand(outputname, commands, final_command, do_makedir, error_message, false, 1, two_rounds);
}

void RelionJob::initialiseAutorefineJob()
{
	type = PROC_3DAUTO;

	hidden_name = ".gui_auto3d";

    if (is_tomo)
    {
        addTomoInputOptions(true, true, true, false);
    }
    else
    {
        joboptions["fn_img"] = JobOption("Input images STAR file:", LABEL_PARTS_CPIPE, 1, "", "STAR files (*.star)", "A STAR file with all images (and their metadata).");
    }

	joboptions["fn_cont"] = JobOption("Continue from here: ", std::string(""), "STAR Files (*_it*_optimiser.star)", "CURRENT_ODIR", "Select the *_optimiser.star file for the iteration \
from which you want to continue a previous run. \
Note that the Output rootname of the continued run and the rootname of the previous run cannot be the same. \
If they are the same, the program will automatically add a '_ctX' to the output rootname, \
with X being the iteration from which one continues the previous run.");
	joboptions["fn_ref"] = JobOption("Reference map:", LABEL_MAP_CPIPE, 1, "", "Image Files (*.{spi,vol,mrc})", "A 3D map in MRC/Spider format. \
	Make sure this map has the same dimensions and the same pixel size as your input images, or specify that one can resize the reference if needed.");
	joboptions["do_auto_mask"] = JobOption("Use automatic masks?", false, "If set to Yes (and no reference mask is given), then once the resolution is better than the value below, \
the two half-maps are masked at every iteration with one mask made automatically from them, as trueFSC in helicon: \
their average is low-pass filtered where their FSC drops below 0.8, binarised at Otsu's threshold, the regions that hold its brightest voxels are kept, \
and a raised-cosine soft edge is added whose width best separates signal from noise in the FSCs of the masked half-maps and of the masked phase-randomised half-maps. \
The automatic mask is applied inside the spherical mask of the mask diameter. With solvent-flattened FSCs (Optimisation tab), the FSC of the next iteration is corrected for this mask. \
Each iteration writes it as _itNNN_automask.mrc. Searching for the soft edge takes a few Fourier transforms of the box per step on the first MPI follower.");
	joboptions["auto_mask_start_res"] = JobOption("Automatic masks from (A):", std::string("12"), "A spherical mask is used until the resolution is better than this (in Angstroms); from then on the automatic mask.");
	joboptions["auto_mask_soft"] = JobOption("Automatic mask soft edge (A):", std::string("-1"), "Width of the raised-cosine soft edge of the automatic masks (in Angstroms). If negative (-1, the default), chosen automatically: optimised from the two half-maps.");
	joboptions["auto_mask_mass"] = JobOption("Automatic mask mass (kDa):", std::string("-1"), "Binarise the automatic mask at the threshold that encloses this mass (in kDa, at 0.81 Da/A^3). If 0 or negative (-1, the default), Otsu's threshold is used.");
	joboptions["do_write_unmasked"] = JobOption("Also write unmasked maps?", true, "If set to Yes, then at every iteration the maps are also written as they are before the reference mask (the mask above, the automatic masks or the spherical mask of the mask diameter) is applied, as run_itNNN_half1_class001_unmasked.mrc and run_itNNN_half2_class001_unmasked.mrc, next to the masked ones. They are only written: the run uses the masked maps as before, so the results are the same. Like the other files of an iteration, they are deleted once the next iteration has been written, unless all iterations are kept. The final maps of a converged refinement are not masked, so they get no extra copy.");
	joboptions["fn_mask"] = JobOption("Reference mask (optional):", LABEL_MASK_CPIPE, 1, "", "Image Files (*.{spi,vol,msk,mrc})", "\
If no mask is provided, a soft spherical mask based on the particle diameter will be used.\n\
\n\
Otherwise, provide a Spider/mrc map containing a (soft) mask with the same \
dimensions as the reference(s), and values between 0 and 1, with 1 being 100% protein and 0 being 100% solvent. \
The reconstructed reference map will be multiplied by this mask.\n\
\n\
In some cases, for example for non-empty icosahedral viruses, it is also useful to use a second mask. For all white (value 1) pixels in this second mask \
the corresponding pixels in the reconstructed map are set to the average value of these pixels. \
Thereby, for example, the higher density inside the virion may be set to a constant. \
Note that this second mask should have one-values inside the virion and zero-values in the capsid and the solvent areas. \
To use a second mask, use the additional option --solvent_mask2, which may given in the Additional arguments line (in the Running tab).");

	joboptions["ref_correct_greyscale"] = JobOption("Ref. map is on absolute greyscale?", false, "Probabilities are calculated based on a Gaussian noise model, \
which contains a squared difference term between the reference and the experimental image. This has a consequence that the \
reference needs to be on the same absolute intensity grey-scale as the experimental images. \
RELION and XMIPP reconstruct maps at their absolute intensity grey-scale. \
Other packages may perform internal normalisations of the reference density, which will result in incorrect grey-scales. \
Therefore: if the map was reconstructed in RELION or in XMIPP, set this option to Yes, otherwise set it to No. \
If set to No, RELION will use a (grey-scale invariant) cross-correlation criterion in the first iteration, \
and prior to the second iteration the map will be filtered again using the initial low-pass filter. \
This procedure is relatively quick and typically does not negatively affect the outcome of the subsequent MAP refinement. \
Therefore, if in doubt it is recommended to set this option to No.");
    joboptions["trust_ref_size"] = JobOption("Resize reference if needed?", true, "If true, and if the input reference map (and mask) do not have the same pixel size and/or box size, then they will be re-scaled and re-boxed accordingly. If this option is set to false, then the program will die with an error if the reference does not have the correct pixel and/or box size.");
	joboptions["ini_high"] = JobOption("Initial low-pass filter (A):", 60, 0, 200, 5, "It is recommended to strongly low-pass filter your initial reference map. \
If it has not yet been low-pass filtered, it may be done internally using this option. \
If set to 0, no low-pass filter will be applied to the initial reference(s).");
	joboptions["sym_name"] = JobOption("Symmetry:", std::string("C1"), "If the molecule is asymmetric, \
set Symmetry group to C1. Note their are multiple possibilities for icosahedral symmetry: \n \
* I1: No-Crowther 222 (standard in Heymann, Chagoyen & Belnap, JSB, 151 (2005) 196–207) \n \
* I2: Crowther 222 \n \
* I3: 52-setting (as used in SPIDER?)\n \
* I4: A different 52 setting \n \
The command 'relion_refine --sym D2 --print_symmetry_ops' prints a list of all symmetry operators for symmetry group D2. \
RELION uses XMIPP's libraries for symmetry operations. \
Therefore, look at the XMIPP Wiki for more details:  http://xmipp.cnb.csic.es/twiki/bin/view/Xmipp/WebHome?topic=Symmetry");

	joboptions["do_ctf_correction"] = JobOption("Do CTF-correction?", true, "If set to Yes, CTFs will be applied to the projections of the map. This requires that CTF information is present in the input STAR file.");
	joboptions["ctf_intact_first_peak"] = JobOption("Ignore CTFs until first peak?", false, "If set to Yes, then CTF-amplitude correction will \
only be performed from the first peak of each CTF onward. This can be useful if the CTF model is inadequate at the lowest resolution. \
Still, in general using higher amplitude contrast on the CTFs (e.g. 10-20%) often yields better results. \
Therefore, this option is not generally recommended: try increasing amplitude contrast (in your input STAR file) first!");

	joboptions["particle_diameter"] = JobOption("Mask diameter (A):", -1, 0, 1000, 10, "The experimental images will be masked with a soft \
circular mask with this diameter. Make sure this radius is not set too small because that may mask away part of the signal! \
The default, -1, uses the largest mask that fits the box: the box size minus the soft edge (90% of the box for 3D helical \
refinement), rounded down to a whole Angstrom; the output says which. A mask a little wider than the particle keeps out more noise. \
If set to a value larger than the image size no masking will be performed.\n\n\
The same diameter will also be used for a spherical mask of the reference structures if no user-provided mask is specified.\n\n\
For rectangular particles this diameter applies to the box width, unless the masks are set to follow the box length (Class2D, Class3D and Refine3D).");
	joboptions["do_rect_mask_length"] = JobOption("Mask rectangular boxes along their length?", false, "Only for rectangular particles. If set to Yes, the masks are ellipses (an ellipsoid for the reference) with the proportions of the box, whose long axis is the mask diameter above; for helical segments they are combined with the tube mask, so that the whole segment length is used for alignment. If set to No (the default), the mask diameter applies to the box width as before: helical segments are masked with a circle (sphere) that fits the width, and the length beyond it is used only in the reconstruction.\n\nWith Yes, keep the in-plane (psi) search narrow: relion_refine warns when it lets the reference reach across the box width, where its projections wrap around to the other side of the box.");
	joboptions["do_zero_mask"] = JobOption("Mask individual particles with zeros?", true, "If set to Yes, then in the individual particles, \
the area outside a circle with the radius of the particle will be set to zeros prior to taking the Fourier transform. \
This will remove noise and therefore increase sensitivity in the alignment and classification. However, it will also introduce correlations \
between the Fourier components that are not modelled. When set to No, then the solvent area is filled with random noise, which prevents introducing correlations.\
High-resolution refinements (e.g. ribosomes or other large complexes in 3D auto-refine) tend to work better when filling the solvent area with random noise (i.e. setting this option to No), refinements of smaller complexes and most classifications go better when using zeros (i.e. setting this option to Yes).");
	joboptions["do_solvent_fsc"] = JobOption("Use solvent-flattened FSCs?", false, "If set to Yes, then instead of using unmasked maps to calculate the gold-standard FSCs during refinement, \
masked half-maps are used and a post-processing-like correction of the FSC curves (with phase-randomisation) is performed every iteration. This only works when a reference mask is provided on the I/O tab, or with automatic masks. \
This may yield higher-resolution maps, especially when the mask contains only a relatively small volume inside the box.");
	joboptions["do_blush"] = JobOption("Use Blush regularisation?", false, "If set to Yes, relion_refine will use a neural network to perform regularisation by denoising at every iteration, instead of the standard smoothness regularisation.");
    joboptions["blush_version"] = JobOption("Blush network version:", job_blush_version_options, 0, "Which version of the Blush network to use. v1.0 is the original version published in Kiamnius et al (2024) Nature Methods; amy-v1.0 is a newer version that was trained specifically for use with amyloid filaments.");
	joboptions["do_ewald"] = JobOption("Use Ewald sphere correction?", false, "If set to Yes, correct for Ewald-sphere curvature (developmental).");
	joboptions["reverse_curvature"] = JobOption("Reverse Ewald curvature?", false, "Try curvature the other way around.");

	float default_T = (is_tomo) ? 1 : 1;
	joboptions["tau_fudge"] = JobOption("Regularisation parameter T:", default_T , 0.1, 10, 0.1, "Bayes law strictly determines the relative weight between \
the contribution of the experimental data and the prior. However, in practice one may need to adjust this weight to put slightly more weight on \
the experimental data to allow optimal results. Values greater than 1 for this regularisation parameter (T in the JMB2011 paper) put more \
weight on the experimental data. Values around 2-4 have been observed to be useful for 3D refinements, values of 1-2 for 2D refinements. \
Too small values yield too-low resolution structures; too high values result in over-estimated resolutions, mostly notable by the apparition of high-frequency noise in the references.");
	joboptions["low_resol_join_halves"] = JobOption("Lowres join halves (A):", 40, 0, 100, 1, "Resolution (in Angstrom) up to which the two random \
half-reconstructions will not be independent, to prevent diverging orientations. Set to 0 to disable joining of low-resolution data.");
	joboptions["do_align_halves"] = JobOption("Align half-maps to each other?", true, "If set to Yes, at every iteration the two half-maps will be rotationally and translationally aligned to each other. This prevents the two half-maps from diverging orientation at all resolutions.");
	joboptions["do_halves_by_micrograph"] = JobOption("Split half-sets by micrograph?", false, std::string("If set to Yes, all particles from the same ") + (is_tomo ? "tomogram" : "micrograph") + " go to the same random half-set, so that the two half-maps share no micrographs. \
Whole micrographs are divided at random such that the numbers of particles in the two half-sets are as equal as possible. For helices, all filaments of a micrograph stay together. \
If set to No, the half-sets are divided by particle, or by filament for helices.\n\n \
If the input STAR file already has half-sets (rlnRandomSubset), e.g. from an earlier refinement, they are kept if they share no micrographs; otherwise they are replaced by new ones, with a warning in run.err. A continued run always keeps its half-sets.");

	joboptions["sampling"] = JobOption("Initial angular sampling:", job_sampling_options, 2, "There are only a few discrete \
angular samplings possible because we use the HealPix library to generate the sampling of the first two Euler angles on the sphere. \
The samplings are approximate numbers and vary slightly over the sphere.\n\n \
Note that this will only be the value for the first few iteration(s): the sampling rate will be increased automatically after that.");
	joboptions["offset_range"] = JobOption("Initial offset range (pix):", 5, 0, 30, 1, "Probabilities will be calculated only for translations \
in a circle with this radius (in pixels). The center of this circle changes at every iteration and is placed at the optimal translation \
for each image in the previous iteration.\n\n \
Note that this will only be the value for the first few iteration(s): the sampling rate will be increased automatically after that.");
	joboptions["offset_step"] = JobOption("Initial offset step (pix):", 1, 0.1, 5, 0.1, "Translations will be sampled with this step-size (in pixels).\
Translational sampling is also done using the adaptive approach. \
Therefore, if adaptive=1, the translations will first be evaluated on a 2x coarser grid.\n\n \
Note that this will only be the value for the first few iteration(s): the sampling rate will be increased automatically after that.");
	joboptions["auto_local_sampling"] = JobOption("Local searches from auto-sampling:", job_sampling_options, 4, "In the automated procedure to \
increase the angular samplings, local angular searches of -6/+6 times the sampling rate will be used from this angular sampling rate onwards. For most \
lower-symmetric particles a value of 1.8 degrees will be sufficient. Perhaps icosahedral symmetries may benefit from a smaller value such as 0.9 degrees.");
	joboptions["relax_sym"] = JobOption("Relax symmetry:", std::string(""), "With this option, poses related to the standard local angular search range by the given point group will also be explored. For example, if you have a pseudo-symmetric dimer A-A', refinement or classification in C1 with symmetry relaxation by C2 might be able to improve distinction between A and A'. Note that the reference must be more-or-less aligned to the convention of (pseudo-)symmetry operators. For details, see Ilca et al 2019 and Abrishami et al 2020 cited in the About dialog.");
	joboptions["auto_faster"] = JobOption("Use finer angular sampling faster?", false, "If set to Yes, then let auto-refinement proceed faster with finer angular samplings. Two additional command-line options will be passed to the refine program: \n \n \
--auto_ignore_angles lets angular sampling go down despite changes still happening in the angles \n \n \
--auto_resol_angles lets angular sampling go down if the current resolution already requires that sampling at the edge of the particle.  \n\n \
This option will make the computation faster, but hasn't been tested for many cases for potential loss in reconstruction quality upon convergence.");

    if (is_tomo)
        joboptions["sigma_tilt"] = JobOption("Prior width on tilt angle (deg):", -1, -1, 30, 1, "The width of the prior on the tilt angle: angular searches will be +/-3 times this value. Tilt priors will be defined when particles have been picked as filaments, on spheres or on manifolds. Setting this width to a negative value will lead to no prior being used on the tilt angle.");

    joboptions["do_helix"] = JobOption("Do helical reconstruction?", false, "If set to Yes, then perform 3D helical reconstruction.");
	joboptions["helical_tube_inner_diameter"] = JobOption("Tube diameter - inner (A):", std::string("-1"),"Inner and outer diameter (in Angstroms) of the reconstructed helix spanning across Z axis. \
Set the inner diameter to negative value if the helix is not hollow in the center. The outer diameter should be slightly larger than the actual width of helical tubes because it also decides the shape of 2D \
particle mask for each segment. If the psi priors of the extracted segments are not accurate enough due to high noise level or flexibility of the structure, then set the outer diameter to a large value.");
	joboptions["helical_tube_outer_diameter"] = JobOption("Tube diameter - outer (A):", std::string("-1"),"Inner and outer diameter (in Angstroms) of the reconstructed helix spanning across Z axis. \
Set the inner diameter to negative value if the helix is not hollow in the center. The outer diameter should be slightly larger than the actual width of helical tubes because it also decides the shape of 2D \
particle mask for each segment. If the psi priors of the extracted segments are not accurate enough due to high noise level or flexibility of the structure, then set the outer diameter to a large value.");
	joboptions["helical_cylindrical_mask"] = JobOption("Use cylindrical mask?", true, "If set to Yes, helical segments are masked with a cylinder: as wide as the tube diameter \
and as long as the mask diameter (Optimisation tab) along the helical axis, with soft edges in both directions. \
If set to No, the tube is masked within a circle (sphere) of the mask diameter, as before.");
	joboptions["range_rot"] = JobOption("Angular search range - rot (deg):", std::string("-1"), "Local angular searches will be performed \
within +/- of the given amount (in degrees) from the optimal orientation in the previous iteration. The default negative value means that no local searches will be performed. \
A Gaussian prior will be applied, so that orientations closer to the optimal orientation \
in the previous iteration will get higher weights than those further away.\n\nThese ranges will only be applied to the \
rot, tilt and psi angles in the first few iterations (global searches for orientations) in 3D helical reconstruction. \
Values of 9 or 15 degrees are commonly used. Higher values are recommended for more flexible structures and more memory and computation time will be used. \
A range of 15 degrees means sigma = 5 degrees.\n\nThese options will be invalid if you choose to perform local angular searches or not to perform image alignment on 'Sampling' tab.");
	joboptions["range_tilt"] = JobOption("Angular search range - tilt (deg):", std::string("15"), "Local angular searches will be performed \
within +/- the given amount (in degrees) from the optimal orientation in the previous iteration. \
A Gaussian prior (also see previous option) will be applied, so that orientations closer to the optimal orientation \
in the previous iteration will get higher weights than those further away.\n\nThese ranges will only be applied to the \
rot, tilt and psi angles in the first few iterations (global searches for orientations) in 3D helical reconstruction. \
Values of 9 or 15 degrees are commonly used. Higher values are recommended for more flexible structures and more memory and computation time will be used. \
A range of 15 degrees means sigma = 5 degrees.\n\nThese options will be invalid if you choose to perform local angular searches or not to perform image alignment on 'Sampling' tab.");
	joboptions["range_psi"] = JobOption("Angular search range - psi (deg):", std::string("10"), "Local angular searches will be performed \
within +/- the given amount (in degrees) from the optimal orientation in the previous iteration. \
A Gaussian prior (also see previous option) will be applied, so that orientations closer to the optimal orientation \
in the previous iteration will get higher weights than those further away.\n\nThese ranges will only be applied to the \
rot, tilt and psi angles in the first few iterations (global searches for orientations) in 3D helical reconstruction. \
Values of 9 or 15 degrees are commonly used. Higher values are recommended for more flexible structures and more memory and computation time will be used. \
A range of 15 degrees means sigma = 5 degrees.\n\nThese options will be invalid if you choose to perform local angular searches or not to perform image alignment on 'Sampling' tab.");
	joboptions["helical_nr_asu"] = JobOption("Number of unique asymmetrical units:", 1, 1, 100, 1, "Number of unique helical asymmetrical units in each segment box. If the inter-box distance (set in segment picking step) \
is 100 Angstroms and the estimated helical rise is ~20 Angstroms, then set this value to 100 / 20 = 5 (nearest integer). This integer should not be less than 1. The correct value is essential in measuring the \
signal to noise ratio in helical reconstruction.");
	joboptions["helical_twist_initial"] =  JobOption("Initial helical twist (deg):", std::string("0"),"Initial helical symmetry. Set helical twist (in degrees) to positive value if it is a right-handed helix. \
Helical rise is a positive value in Angstroms. If local searches of helical symmetry are planned, initial values of helical twist and rise should be within their respective ranges.");
	joboptions["helical_rise_initial"] = JobOption("Initial helical rise (A):", std::string("0"), "Initial helical symmetry. Set helical twist (in degrees) to positive value if it is a right-handed helix. \
Helical rise is a positive value in Angstroms. If local searches of helical symmetry are planned, initial values of helical twist and rise should be within their respective ranges.");
	joboptions["helical_z_percentage"] = JobOption("Central Z length (%):", 30., 5., 80., 1., "Reconstructed helix suffers from inaccuracies of orientation searches. \
The central part of the box contains more reliable information compared to the top and bottom parts along Z axis, where Fourier artefacts are also present if the \
number of helical asymmetrical units is larger than 1. Therefore, information from the central part of the box is used for searching and imposing \
helical symmetry in real space. Set this value (%) to the central part length along Z axis divided by the box size. Values around 30% are commonly used.");
	joboptions["do_local_search_helical_symmetry"] = JobOption("Do local searches of symmetry?", false, "If set to Yes, then perform local searches of helical twist and rise within given ranges.");
	joboptions["helical_twist_min"] = JobOption("Helical twist search (deg) - Min:", std::string("0"), "Minimum, maximum and initial step for helical twist search. Set helical twist (in degrees) \
to positive value if it is a right-handed helix. Generally it is not necessary for the user to provide an initial step (less than 1 degree, 5~1000 samplings as default). But it needs to be set manually if the default value \
does not guarantee convergence. The program cannot find a reasonable symmetry if the true helical parameters fall out of the given ranges. Note that the final reconstruction can still converge if wrong helical and point group symmetry are provided.");
	joboptions["helical_twist_max"] = JobOption("Helical twist search (deg) - Max:", std::string("0"), "Minimum, maximum and initial step for helical twist search. Set helical twist (in degrees) \
to positive value if it is a right-handed helix. Generally it is not necessary for the user to provide an initial step (less than 1 degree, 5~1000 samplings as default). But it needs to be set manually if the default value \
does not guarantee convergence. The program cannot find a reasonable symmetry if the true helical parameters fall out of the given ranges. Note that the final reconstruction can still converge if wrong helical and point group symmetry are provided.");
	joboptions["helical_twist_inistep"] = JobOption("Helical twist search (deg) - Step:", std::string("0"), "Minimum, maximum and initial step for helical twist search. Set helical twist (in degrees) \
to positive value if it is a right-handed helix. Generally it is not necessary for the user to provide an initial step (less than 1 degree, 5~1000 samplings as default). But it needs to be set manually if the default value \
does not guarantee convergence. The program cannot find a reasonable symmetry if the true helical parameters fall out of the given ranges. Note that the final reconstruction can still converge if wrong helical and point group symmetry are provided.");
	joboptions["helical_rise_min"] = JobOption("Helical rise search (A) - Min:", std::string("0"), "Minimum, maximum and initial step for helical rise search. Helical rise is a positive value in Angstroms. \
Generally it is not necessary for the user to provide an initial step (less than 1% the initial helical rise, 5~1000 samplings as default). But it needs to be set manually if the default value \
does not guarantee convergence. The program cannot find a reasonable symmetry if the true helical parameters fall out of the given ranges. Note that the final reconstruction can still converge if wrong helical and point group symmetry are provided.");
	joboptions["helical_rise_max"] = JobOption("Helical rise search (A) - Max:", std::string("0"), "Minimum, maximum and initial step for helical rise search. Helical rise is a positive value in Angstroms. \
Generally it is not necessary for the user to provide an initial step (less than 1% the initial helical rise, 5~1000 samplings as default). But it needs to be set manually if the default value \
does not guarantee convergence. The program cannot find a reasonable symmetry if the true helical parameters fall out of the given ranges. Note that the final reconstruction can still converge if wrong helical and point group symmetry are provided.");
	joboptions["helical_rise_inistep"] = JobOption("Helical rise search (A) - Step:", std::string("0"), "Minimum, maximum and initial step for helical rise search. Helical rise is a positive value in Angstroms. \
Generally it is not necessary for the user to provide an initial step (less than 1% the initial helical rise, 5~1000 samplings as default). But it needs to be set manually if the default value \
does not guarantee convergence. The program cannot find a reasonable symmetry if the true helical parameters fall out of the given ranges. Note that the final reconstruction can still converge if wrong helical and point group symmetry are provided.");
    joboptions["helical_range_distance"] = JobOption("Local averaging - range (Å)", std::string("-1"), "Local averaging of orientations and translations will be performed within a range of +/- this value (in Angstroms). This also requires providing the N-start number of the helical symmetry (e.g. 2 for tau PHFs and 1 for tau SFs). Polarities are also set to be the same for segments coming from the same tube during local refinement. \
Values of ~ 100 Angstroms are recommended for the range. Set the range to negative to disable local averaging (in which case the Nstart number is also ignored).");
    joboptions["helical_nstart"] = JobOption("Local averaging - N-start symmetry", std::string("1"), "Local averaging of orientations and translations will be performed within a range of +/- this value (in Angstroms). This also requires providing the N-start number of the helical symmetry (e.g. 2 for tau PHFs and 1 for tau SFs). Polarities are also set to be the same for segments coming from the same tube during local refinement. \
Values of ~ 2.0 are recommended for the range. Set the range to negative to disable local averaging (in which case the Nstart number is also ignored).");
	joboptions["keep_tilt_prior_fixed"] = JobOption("Keep tilt-prior fixed:", true, "If set to yes, the tilt prior will not change during the optimisation. If set to No, at each iteration the tilt prior will move to the optimal tilt value for that segment from the previous iteration.");
	joboptions["helical_tilt_weight_sigma"] = JobOption("Tilt down-weighting sigma (deg):", std::string("-1"), "If positive, the contribution of each orientation to the reconstruction (not to the alignment) is multiplied by a Gaussian of this width (in degrees) centred at a tilt of 90 degrees. This counteracts the build-up of out-of-plane tilts at the edges of the tilt search range from one iteration to the next. Set to a negative value to switch it off. Can be changed when continuing a run.");
	addHelicalEndWeightOption(joboptions, "reconstruction");

	joboptions["do_parallel_discio"] = JobOption("Use parallel disc I/O?", true, "If set to Yes, all MPI followers will read their own images from disc. \
Otherwise, only the leader will read images and send them through the network to the followers. Parallel file systems like gluster of fhgfs are good at parallel disc I/O. NFS may break with many followers reading in parallel. If your datasets contain particles with different box sizes, you have to say Yes.");
	joboptions["nr_pool"] = JobOption("Number of pooled particles:", 3, 1, 16, 1, "Particles are processed in individual batches by MPI followers. During each batch, a stack of particle images is only opened and closed once to improve disk access times. \
All particle images of a single batch are read into memory together. The size of these batches is at least one particle per thread used. The nr_pooled_particles parameter controls how many particles are read together for each thread. If it is set to 3 and one uses 8 threads, batches of 3x8=24 particles will be read together. \
This may improve performance on systems where disk access, and particularly metadata handling of disk access, is a problem. It has a modest cost of increased RAM usage.");
	joboptions["do_pad1"] = JobOption("Skip padding?", false, "If set to Yes, the calculations will not use padding in Fourier space for better interpolation in the references. Otherwise, references are padded 2x before Fourier transforms are calculated. Skipping padding (i.e. use --pad 1) gives nearly as good results as using --pad 2, but some artifacts may appear in the corners from signal that is folded back.");
	joboptions["do_preread_images"] = JobOption("Pre-read all particles into RAM?", false, "If set to Yes, all particle images will be read into computer memory, which will greatly speed up calculations on systems with slow disk access. However, one should of course be careful with the amount of RAM available. \
Because particles are read in float-precision, it will take ( N * box_size * box_size * 8 / (1024 * 1024 * 1024) ) Giga-bytes to read N particles into RAM. For 100 thousand 200x200 images, that becomes 15Gb, or 60 Gb for the same number of 400x400 particles. \
Remember that running a single MPI follower on each node that runs as many threads as available cores will have access to all available RAM. \n \n If parallel disc I/O is set to No, then only the leader reads all particles into RAM and sends those particles through the network to the MPI followers during the refinement iterations.");
	const char *default_scratch = getenv("RELION_SCRATCH_DIR");
	if (default_scratch == NULL)
	{
		default_scratch = DEFAULTSCRATCHDIR;
	}
	joboptions["scratch_dir"] = JobOption("Copy particles to scratch directory:", std::string(default_scratch), "If a directory is provided here, then RELION will create a sub-directory in it called relion_volatile. For new jobs, the default is expanded from RELION_SCRATCH_DIR into a project/job-specific scratch directory. If that relion_volatile directory already exists, it will be wiped. Then, the program will copy all input particles into a large stack inside the relion_volatile subdirectory. \
Provided this directory is on a fast local drive (e.g. an SSD drive), processing in all the iterations will be faster. If the job finishes correctly, the relion_volatile directory will be wiped. If the job crashes, you may want to remove it yourself.");

	const char *default_cache = getenv("RELION_CACHE_DIRECTORY");
	if (default_cache == NULL)
		default_cache = "";
	joboptions["cache_dir"] = JobOption("Local SSD cache directory:", std::string(default_cache), "If a directory is provided here, particle stacks will be cached in subdirectory relion_cache/ for reuse across multiple jobs. The default can be set via the RELION_CACHE_DIRECTORY environment variable. Unlike --scratch_dir, cached data persists after the job finishes and is reused on cache hit in subsequent jobs.");
	joboptions["cache_copy_threads"] = JobOption("Cache copy threads:", std::string("4"), "Number of parallel threads for cache file copy.");

	joboptions["keep_all_iter"] = JobOption("Keep all iterations?", keepAllIterationsDefault(), "If set to No (the default), the files of each iteration are deleted once the next iteration has been written, keeping only the last iteration, plus iteration 0 (the prepared initial reference) of a job that starts from a reference. This saves most of the disk space of a classification or refinement. Set to Yes to keep every iteration, e.g. to continue from an earlier one. The default can be set with the environment variable RELION_KEEP_ALL_ITERATIONS.");
	joboptions["do_combine_thru_disc"] = JobOption("Combine iterations through disc?", false, "If set to Yes, at the end of every iteration all MPI followers will write out a large file with their accumulated results. The MPI leader will read in all these files, combine them all, and write out a new file with the combined results. \
All MPI salves will then read in the combined results. This reduces heavy load on the network, but increases load on the disc I/O. \
This will affect the time it takes between the progress-bar in the expectation step reaching its end (the mouse gets to the cheese) and the start of the ensuing maximisation step. It will depend on your system setup which is most efficient.");
	joboptions["use_gpu"] = JobOption("Use GPU acceleration?", false, "If set to Yes, the job will try to use GPU acceleration.");
	joboptions["gpu_ids"] = JobOption("Which GPUs to use:", std::string(""), "This argument is not necessary. If left empty, the job itself will try to allocate available GPU resources. You can override the default allocation by providing a list of which GPUs (0,1,2,3, etc) to use. MPI-processes are separated by ':', threads by ','.  For example: '0,0:1,1:0,0:1,1'");
}

bool RelionJob::getCommandsAutorefineJob(std::string &outputname, std::vector<std::string> &commands,
		std::string &final_command, bool do_makedir, int job_counter, std::string &error_message)
{
	commands.clear();
	initialisePipeline(outputname, job_counter);
	std::string command;

	if (joboptions["nr_mpi"].getNumber(error_message) > 1)
		command="`which relion_refine_mpi`";
	else
		command="`which relion_refine`";
	if (error_message != "") return false;

	FileName fn_run = "run";
	if (is_continue)
	{
		if (joboptions["fn_cont"].getString() == "")
		{
			is_continue = false;
		}
		else
		{
			int pos_it = joboptions["fn_cont"].getString().rfind("_it");
			int pos_op = joboptions["fn_cont"].getString().rfind("_optimiser");
			if (pos_it < 0 || pos_op < 0)
			{
				error_message = "Invalid optimiser.star filename provided for auto-refine continuation run: " + joboptions["fn_cont"].getString();
				return false;
			}

			// SHWS 10dec2020: switch off using run_ctXX output for continue jobs, as this will affect Schedulers
			//int it = (int)textToFloat((joboptions["fn_cont"].getString().substr(pos_it+3, 6)).c_str());
			//fn_run += "_ct" + floatToString(it);
			command += " --continue " + joboptions["fn_cont"].getString();
		}
	}

	command += " --o " + outputname + fn_run;
	// TODO: add bodies!! (probably in next version)
	outputNodes = getOutputNodesRefine(outputname + fn_run, "Refine3D", -1, 1, 3, 1, is_tomo);

	if (is_tomo) label += ".tomo";

	if (!is_continue)
	{
		command += " --auto_refine --split_random_halves";
		if (joboptions["do_halves_by_micrograph"].getBoolean())
			command += " --halves_by_micrograph";


        if (is_tomo)
        {
            error_message = getTomoInputCommmand(true, command, HAS_OPTIONAL, HAS_COMPULSORY, HAS_NOT, HAS_NOT);
            if (error_message != "") return false;

            Node node1( outputname + fn_run + "_optimisation_set.star", LABEL_REFINE3D_OPTSET);
            outputNodes.push_back(node1);

            float sigma = joboptions["sigma_tilt"].getNumber(error_message);
            if (error_message != "") return false;
            if (sigma > 0.)
            {
                command += " --sigma_tilt " + joboptions["sigma_tilt"].getString();
            }

        }
        else
        {
            if (joboptions["fn_img"].getString() == "")
            {
                error_message = "ERROR: empty field for input STAR file...";
                return false;
            }
            else
            {
                command += " --i " + joboptions["fn_img"].getString();
                Node node(joboptions["fn_img"].getString(), joboptions["fn_img"].node_type);
                inputNodes.push_back(node);
            }
        }

        if (joboptions["fn_ref"].getString() == "")
        {
            error_message = "ERROR: empty field for input reference...";
            return false;
        }
        else
		{
			command += " --ref " + joboptions["fn_ref"].getString();
			if (joboptions["fn_ref"].getString() != "None")
            {
                Node node(joboptions["fn_ref"].getString(), joboptions["fn_ref"].node_type);
                inputNodes.push_back(node);
            }
			if (!joboptions["ref_correct_greyscale"].getBoolean())
				command += " --firstiter_cc";

            if (joboptions["trust_ref_size"].getBoolean())
                command += " --trust_ref_size";

        }
		if (joboptions["ini_high"].getNumber(error_message) > 0.)
		{
			if (error_message != "") return false;
			command += " --ini_high " + joboptions["ini_high"].getString();
		}

	}

    if (joboptions["do_blush"].getBoolean())
    {
        command += " --blush ";
        command += " --blush_model " + joboptions["blush_version"].getString();
    }

    if (joboptions["do_ewald"].getBoolean())
    {
        command += " --ewald";
        if (joboptions["reverse_curvature"].getBoolean())
            command += " --reverse_curvature";
    }

    // Always do compute stuff
	if (!joboptions["do_combine_thru_disc"].getBoolean())
		command += " --dont_combine_weights_via_disc";
	// Emitted either way, so that the job does what the GUI shows whatever RELION_KEEP_ALL_ITERATIONS says
	command += joboptions["keep_all_iter"].getBoolean() ? " --keep_all_iterations" : " --dont_keep_all_iterations";
	if (!joboptions["do_parallel_discio"].getBoolean())
		command += " --no_parallel_disc_io";
	if (joboptions["do_preread_images"].getBoolean())
		command += " --preread_images " ;
	else if (joboptions["scratch_dir"].getString() != "")
		command += " --scratch_dir " +  joboptions["scratch_dir"].getString();
	if (joboptions["cache_dir"].getString() != "")
		command += " --cache_dir " +  joboptions["cache_dir"].getString()
				   + " --cache_copy_threads " + joboptions["cache_copy_threads"].getString();
	command += " --pool " + joboptions["nr_pool"].getString();
	if (joboptions["do_pad1"].getBoolean())
		command += " --pad 1 ";
	else
		command += " --pad 2 ";
	if (joboptions["auto_faster"].getBoolean())
	{
		command += " --auto_ignore_angles --auto_resol_angles";
	}

	// CTF stuff
	if (!is_continue)
	{
		if (joboptions["do_ctf_correction"].getBoolean())
		{
			command += " --ctf";
			if (joboptions["ctf_intact_first_peak"].getBoolean())
				command += " --ctf_intact_first_peak";
		}
	}

	// Optimisation
	command += " --tau2_fudge " + joboptions["tau_fudge"].getString();
	command += " --low_resol_join_halves " + joboptions["low_resol_join_halves"].getString();
	if (joboptions["do_align_halves"].getBoolean())
		command += " --align_halves ";
	else
		command += " --dont_align_halves ";
	command += " --particle_diameter " + joboptions["particle_diameter"].getString();
	if (joboptions["do_rect_mask_length"].getBoolean())
		command += " --rect_mask_length";
	if (!is_continue)
	{
		// Always flatten the solvent
		command += " --flatten_solvent";
		if (joboptions["do_zero_mask"].getBoolean())
			command += " --zero_mask";
	}
	if (joboptions["fn_mask"].getString().length() > 0)
	{
		command += " --solvent_mask " + joboptions["fn_mask"].getString();

		if (joboptions["do_solvent_fsc"].getBoolean())
			command += " --solvent_correct_fsc ";

		Node node(joboptions["fn_mask"].getString(), joboptions["fn_mask"].node_type);
		inputNodes.push_back(node);
	}

	if (joboptions["do_auto_mask"].getBoolean())
	{
		if (joboptions["fn_mask"].getString().length() > 0)
		{
			error_message = "ERROR: give either a reference mask or use automatic masks, not both.";
			return false;
		}
		joboptions["auto_mask_start_res"].getNumber(error_message);
		joboptions["auto_mask_soft"].getNumber(error_message);
		joboptions["auto_mask_mass"].getNumber(error_message);
		if (error_message != "") return false;
		command += " --auto_mask --auto_mask_start_res " + joboptions["auto_mask_start_res"].getString()
		         + " --auto_mask_soft " + joboptions["auto_mask_soft"].getString()
		         + " --auto_mask_mass " + joboptions["auto_mask_mass"].getString();
		if (joboptions["do_solvent_fsc"].getBoolean())
			command += " --solvent_correct_fsc ";
	}
	else
	{
		command += " --dont_auto_mask";
	}

	// Not saved in the optimiser.star: given again in a continuation
	if (joboptions["do_write_unmasked"].getBoolean())
		command += " --write_unmasked_maps";

	if (!is_continue)
	{
		// Sampling
		int iover = 1;
		command += " --oversampling " + floatToString((float)iover);

		int sampling = JobOption::getHealPixOrder(joboptions["sampling"].getString());
		if (sampling <= 0)
		{
			error_message = "Wrong choice for sampling";
			return false;
		}
		// The sampling given in the GUI will be the oversampled one!
		command += " --healpix_order " + integerToString(sampling - iover);

		// Minimum sampling rate to perform local searches (may be changed upon continuation
		int auto_local_sampling = JobOption::getHealPixOrder(joboptions["auto_local_sampling"].getString());
		if (auto_local_sampling <= 0)
		{
			error_message = "Wrong choice for auto_local_sampling";
			return false;
		}
		// The sampling given in the GUI will be the oversampled one!
		command += " --auto_local_healpix_order " + integerToString(auto_local_sampling - iover);

		// Offset range
		command += " --offset_range " + joboptions["offset_range"].getString();
		// The sampling given in the GUI will be the oversampled one!
		command += " --offset_step " + floatToString(joboptions["offset_step"].getNumber(error_message) * pow(2., iover));
		if (error_message != "") return false;

		command += " --sym " + joboptions["sym_name"].getString();
		command += " --norm --scale ";

		// Helix
		if (joboptions["do_helix"].getBoolean())
		{
			label += ".helical";

			command += " --helix";

			float inner_diam = joboptions["helical_tube_inner_diameter"].getNumber(error_message);
			if (error_message != "") return false;
			if (inner_diam > 0.)
				command += " --helical_inner_diameter " + joboptions["helical_tube_inner_diameter"].getString();

			command += " --helical_outer_diameter " + joboptions["helical_tube_outer_diameter"].getString();
			command += joboptions["helical_cylindrical_mask"].getBoolean() ? " --helical_cylindrical_mask" : " --dont_helical_cylindrical_mask";
            command += " --helical_nr_asu " + joboptions["helical_nr_asu"].getString();
            command += " --helical_twist_initial " + joboptions["helical_twist_initial"].getString();
            command += " --helical_rise_initial " + joboptions["helical_rise_initial"].getString();

            float myz = joboptions["helical_z_percentage"].getNumber(error_message) / 100.;
            if (error_message != "") return false;
            command += " --helical_z_percentage " + floatToString(myz);

            if (joboptions["do_local_search_helical_symmetry"].getBoolean())
            {
                command += " --helical_symmetry_search";
                command += " --helical_twist_min " + joboptions["helical_twist_min"].getString();
                command += " --helical_twist_max " + joboptions["helical_twist_max"].getString();

                float twist_inistep = joboptions["helical_twist_inistep"].getNumber(error_message);
                if (error_message != "") return false;
                if (twist_inistep > 0.)
                    command += " --helical_twist_inistep " + joboptions["helical_twist_inistep"].getString();

                command += " --helical_rise_min " + joboptions["helical_rise_min"].getString();
                command += " --helical_rise_max " + joboptions["helical_rise_max"].getString();

                float rise_inistep = joboptions["helical_rise_inistep"].getNumber(error_message);
                if (error_message != "") return false;
                if (rise_inistep > 0.)
                    command += " --helical_rise_inistep " + joboptions["helical_rise_inistep"].getString();
            }

			float val;
			if (sampling != auto_local_sampling)
			{
				val = joboptions["range_tilt"].getNumber(error_message);
				if (error_message != "") return false;
				val = (val < 0.) ? (0.) : (val);
				val = (val > 90.) ? (90.) : (val);
				command += " --sigma_tilt " + floatToString(val / 3.);

				val = joboptions["range_psi"].getNumber(error_message);
				if (error_message != "") return false;
				val = (val < 0.) ? (0.) : (val);
				val = (val > 90.) ? (90.) : (val);
				command += " --sigma_psi " + floatToString(val / 3.);

				val = joboptions["range_rot"].getNumber(error_message);
				if (error_message != "") return false;
				val = (val < 0.) ? (0.) : (val);
				val = (val > 90.) ? (90.) : (val);
				command += " --sigma_rot " + floatToString(val / 3.);
			}

			val = joboptions["helical_range_distance"].getNumber(error_message);
			if (error_message != "") return false;
			if (val > 0.)
            {
                // val is the distance (3 sigma) over which neighbouring segments are averaged, in Angstroms
                command += " --helical_sigma_distance_A " + floatToString(val / 3.);
                int nstart = joboptions["helical_nstart"].getNumber(error_message);
                command += " --helical_nstart " + floatToString(nstart);
            }

			if (joboptions["keep_tilt_prior_fixed"].getBoolean())
				command += " --helical_keep_tilt_prior_fixed";
		}
	}

	if (joboptions["do_helix"].getBoolean())
	{
		float tilt_weight_sigma = joboptions["helical_tilt_weight_sigma"].getNumber(error_message);
		if (error_message != "") return false;
		if (tilt_weight_sigma > 0.)
			command += " --helical_tilt_weight_sigma " + joboptions["helical_tilt_weight_sigma"].getString();
		if (!addHelicalEndWeightCommand(joboptions, command, error_message)) return false;
	}

	if (joboptions["relax_sym"].getString().length() > 0)
		command += " --relax_sym " + joboptions["relax_sym"].getString();

	// Running stuff
	command += " --j " + joboptions["nr_threads"].getString();

	// GPU-stuff
	if (joboptions["use_gpu"].getBoolean())
	{
		command += " --gpu \"" + joboptions["gpu_ids"].getString() + "\"";
	}

	// Other arguments
	command += " " + joboptions["other_args"].getString();

	commands.push_back(command);

	return prepareFinalCommand(outputname, commands, final_command, do_makedir, error_message);
}

void RelionJob::initialiseMultiBodyJob()
{
	type = PROC_MULTIBODY;

	hidden_name = ".gui_multibody";

	joboptions["fn_in"] = JobOption("Consensus refinement optimiser.star: ", std::string(""), "STAR Files (run_it*_optimiser.star)", "Refine3D/.", "Select the *_optimiser.star file for the iteration of the consensus refinement \
from which you want to start multi-body refinement.");

	joboptions["fn_cont"] = JobOption("Continue from here: ", std::string(""), "STAR Files (*_optimiser.star)", "CURRENT_ODIR", "Select the *_optimiser.star file for the iteration \
from which you want to continue this multi-body refinement. \
Note that the Output rootname of the continued run and the rootname of the previous run cannot be the same. \
If they are the same, the program will automatically add a '_ctX' to the output rootname, \
with X being the iteration from which one continues the previous run.");

	joboptions["fn_bodies"] = JobOption("Body STAR file:", std::string(""), "STAR Files (*.{star})", ".", " Provide the STAR file with all information about the bodies to be used in multi-body refinement. \
An example for a three-body refinement would look like this: \n\
\n\
data_\n\
loop_\n\
_rlnBodyMaskName\n\
_rlnBodyRotateRelativeTo\n\
_rlnBodySigmaAngles\n\
_rlnBodySigmaOffset\n\
large_body_mask.mrc 2 10 2\n\
small_body_mask.mrc 1 10 2\n\
head_body_mask.mrc 2 10 2\n\
\n\
Where each data line represents a different body, and: \n \
 - rlnBodyMaskName contains the name of a soft-edged mask with values in [0,1] that define the body; \n\
 - rlnBodyRotateRelativeTo defines relative to which other body this body rotates (first body is number 1); \n\
 - rlnBodySigmaAngles and _rlnBodySigmaOffset are the standard deviations (widths) of Gaussian priors on the consensus rotations and translations; \n\
\n \
Optionally, there can be a fifth column with _rlnBodyReferenceName. Entries can be 'None' (without the ''s) or the name of a MRC map with an initial reference for that body. In case the entry is None, the reference will be taken from the density in the consensus refinement.\n \n\
Also note that larger bodies should be above smaller bodies in the STAR file. For more information, see the multi-body paper.");

	joboptions["do_subtracted_bodies"] = JobOption("Reconstruct subtracted bodies?", true, "If set to Yes, then the reconstruction of each of the bodies will use the subtracted images. This may give \
useful insights about how well the subtraction worked. If set to No, the original particles are used for reconstruction (while the subtracted ones are still used for alignment). This will result in fuzzy densities for bodies outside the one used for refinement.");
	joboptions["do_blush"] = JobOption("Use Blush regularisation?", false, "If set to Yes, relion_refine will use a neural network to perform regularisation by denoising at every iteration, instead of the standard smoothness regularisation.");
    joboptions["blush_version"] = JobOption("Blush network version:", job_blush_version_options, 0, "Which version of the Blush network to use. v1.0 is the original version published in Kiamnius et al (2024) Nature Methods; amy-v1.0 is a newer version that was trained specifically for use with amyloid filaments.");

	joboptions["sampling"] = JobOption("Initial angular sampling:", job_sampling_options, 4, "There are only a few discrete \
angular samplings possible because we use the HealPix library to generate the sampling of the first two Euler angles on the sphere. \
The samplings are approximate numbers and vary slightly over the sphere.\n\n \
Note that this will only be the value for the first few iteration(s): the sampling rate will be increased automatically after that.");
	joboptions["offset_range"] = JobOption("Initial offset range (pix):", 3, 0, 30, 1, "Probabilities will be calculated only for translations \
in a circle with this radius (in pixels). The center of this circle changes at every iteration and is placed at the optimal translation \
for each image in the previous iteration.\n\n \
Note that this will only be the value for the first few iteration(s): the sampling rate will be increased automatically after that.");
	joboptions["offset_step"] = JobOption("Initial offset step (pix):", 0.75, 0.1, 5, 0.1, "Translations will be sampled with this step-size (in pixels).\
Translational sampling is also done using the adaptive approach. \
Therefore, if adaptive=1, the translations will first be evaluated on a 2x coarser grid.\n\n \
Note that this will only be the value for the first few iteration(s): the sampling rate will be increased automatically after that.");


	joboptions["do_analyse"] = JobOption("Run flexibility analysis?", true, "If set to Yes, after the multi-body refinement has completed, a PCA analysis will be run on the orientations all all bodies in the data set. This can be set to No initially, and then the job can be continued afterwards to only perform this analysis.");
	joboptions["nr_movies"] = JobOption("Number of eigenvector movies:", 3, 0, 16, 1, "Series of ten output maps will be generated along this many eigenvectors. These maps can be opened as a 'Volume Series' in UCSF Chimera, and then displayed as a movie. They represent the principal motions in the particles.");
	joboptions["do_select"] = JobOption("Select particles based on eigenvalues?", false, "If set to Yes, a particles.star file is written out with all particles that have the below indicated eigenvalue in the selected range.");
	joboptions["select_eigenval"] = JobOption("Select on eigenvalue:", 1, 1, 20, 1, "This is the number of the eigenvalue to be used in the particle subset selection (start counting at 1).");
	joboptions["eigenval_min"] = JobOption("Minimum eigenvalue:", -999., -50, 50, 1, "This is the minimum value for the selected eigenvalue; only particles with the selected eigenvalue larger than this value will be included in the output particles.star file");
	joboptions["eigenval_max"] = JobOption("Maximum eigenvalue:", 999., -50, 50, 1, "This is the maximum value for the selected eigenvalue; only particles with the selected eigenvalue less than this value will be included in the output particles.star file");

	joboptions["do_parallel_discio"] = JobOption("Use parallel disc I/O?", true, "If set to Yes, all MPI followers will read their own images from disc. \
Otherwise, only the leader will read images and send them through the network to the followers. Parallel file systems like gluster of fhgfs are good at parallel disc I/O. NFS may break with many followers reading in parallel. If your datasets contain particles with different box sizes, you have to say Yes.");
	joboptions["nr_pool"] = JobOption("Number of pooled particles:", 3, 1, 16, 1, "Particles are processed in individual batches by MPI followers. During each batch, a stack of particle images is only opened and closed once to improve disk access times. \
All particle images of a single batch are read into memory together. The size of these batches is at least one particle per thread used. The nr_pooled_particles parameter controls how many particles are read together for each thread. If it is set to 3 and one uses 8 threads, batches of 3x8=24 particles will be read together. \
This may improve performance on systems where disk access, and particularly metadata handling of disk access, is a problem. It has a modest cost of increased RAM usage.");
	joboptions["do_pad1"] = JobOption("Skip padding?", false, "If set to Yes, the calculations will not use padding in Fourier space for better interpolation in the references. Otherwise, references are padded 2x before Fourier transforms are calculated. Skipping padding (i.e. use --pad 1) gives nearly as good results as using --pad 2, but some artifacts may appear in the corners from signal that is folded back.");
	joboptions["do_preread_images"] = JobOption("Pre-read all particles into RAM?", false, "If set to Yes, all particle images will be read into computer memory, which will greatly speed up calculations on systems with slow disk access. However, one should of course be careful with the amount of RAM available. \
Because particles are read in float-precision, it will take ( N * box_size * box_size * 8 / (1024 * 1024 * 1024) ) Giga-bytes to read N particles into RAM. For 100 thousand 200x200 images, that becomes 15Gb, or 60 Gb for the same number of 400x400 particles. \
Remember that running a single MPI follower on each node that runs as many threads as available cores will have access to all available RAM. \n \n If parallel disc I/O is set to No, then only the leader reads all particles into RAM and sends those particles through the network to the MPI followers during the refinement iterations.");
	const char *default_scratch = getenv("RELION_SCRATCH_DIR");
	if (default_scratch == NULL)
	{
		default_scratch = DEFAULTSCRATCHDIR;
	}
	joboptions["scratch_dir"] = JobOption("Copy particles to scratch directory:", std::string(default_scratch), "If a directory is provided here, then RELION will create a sub-directory in it called relion_volatile. For new jobs, the default is expanded from RELION_SCRATCH_DIR into a project/job-specific scratch directory. If that relion_volatile directory already exists, it will be wiped. Then, the program will copy all input particles into a large stack inside the relion_volatile subdirectory. \
Provided this directory is on a fast local drive (e.g. an SSD drive), processing in all the iterations will be faster. If the job finishes correctly, the relion_volatile directory will be wiped. If the job crashes, you may want to remove it yourself.");
	const char *default_cache = getenv("RELION_CACHE_DIRECTORY");
	if (default_cache == NULL)
		default_cache = "";
	joboptions["cache_dir"] = JobOption("Local SSD cache directory:", std::string(default_cache), "If a directory is provided here, particle stacks will be cached in subdirectory relion_cache/ for reuse across multiple jobs. The default can be set via the RELION_CACHE_DIRECTORY environment variable. Unlike --scratch_dir, cached data persists after the job finishes and is reused on cache hit in subsequent jobs.");
	joboptions["cache_copy_threads"] = JobOption("Cache copy threads:", std::string("4"), "Number of parallel threads for cache file copy.");
	joboptions["keep_all_iter"] = JobOption("Keep all iterations?", keepAllIterationsDefault(), "If set to No (the default), the files of each iteration are deleted once the next iteration has been written, keeping only the last iteration, plus iteration 0 (the prepared initial reference) of a job that starts from a reference. This saves most of the disk space of a classification or refinement. Set to Yes to keep every iteration, e.g. to continue from an earlier one. The default can be set with the environment variable RELION_KEEP_ALL_ITERATIONS.");
	joboptions["do_combine_thru_disc"] = JobOption("Combine iterations through disc?", false, "If set to Yes, at the end of every iteration all MPI followers will write out a large file with their accumulated results. The MPI leader will read in all these files, combine them all, and write out a new file with the combined results. \
All MPI salves will then read in the combined results. This reduces heavy load on the network, but increases load on the disc I/O. \
This will affect the time it takes between the progress-bar in the expectation step reaching its end (the mouse gets to the cheese) and the start of the ensuing maximisation step. It will depend on your system setup which is most efficient.");
	joboptions["use_gpu"] = JobOption("Use GPU acceleration?", false, "If set to Yes, the job will try to use GPU acceleration.");
	joboptions["gpu_ids"] = JobOption("Which GPUs to use:", std::string(""), "This argument is not necessary. If left empty, the job itself will try to allocate available GPU resources. You can override the default allocation by providing a list of which GPUs (0,1,2,3, etc) to use. MPI-processes are separated by ':', threads by ','.  For example: '0,0:1,1:0,0:1,1'");
}

bool RelionJob::getCommandsMultiBodyJob(std::string &outputname, std::vector<std::string> &commands,
		std::string &final_command, bool do_makedir, int job_counter, std::string &error_message)
{
	commands.clear();
	initialisePipeline(outputname, job_counter);
	std::string command;

	if (!exists(joboptions["fn_bodies"].getString()))
	{
		error_message = "ERROR: you have to specify an existing body STAR file.";
		return false;
	}

	if (is_continue && joboptions["fn_cont"].getString() == "" && !joboptions["do_analyse"].getBoolean())
	{
		error_message = "ERROR: either specify a optimiser file to continue multibody refinement from; OR run flexibility analysis...";
		return false;
	}

	FileName fn_run = "";
	if (!is_continue || (is_continue && joboptions["fn_cont"].getString() != ""))
	{

		if (joboptions["nr_mpi"].getNumber(error_message) > 1)
			command="`which relion_refine_mpi`";
		else
			command="`which relion_refine`";
		if (error_message != "") return false;

		MetaDataTable MD;
		MD.read(joboptions["fn_bodies"].getString());
		int nr_bodies = MD.numberOfObjects();

		if (is_continue)
		{
			int pos_it = joboptions["fn_cont"].getString().rfind("_it");
			int pos_op = joboptions["fn_cont"].getString().rfind("_optimiser");
			if (pos_it < 0 || pos_op < 0)
				std::cerr << "Warning: invalid optimiser.star filename provided for continuation run: " << joboptions["fn_cont"].getString() << std::endl;
			int it = (int)textToFloat((joboptions["fn_cont"].getString().substr(pos_it+3, 6)).c_str());
			fn_run = "run_ct" + floatToString(it);
			command += " --continue " + joboptions["fn_cont"].getString();
			command += " --o " + outputname + fn_run;
			outputNodes = getOutputNodesRefine(outputname + fn_run, "MultiBody", -1, 1, 3, nr_bodies, is_tomo);

		}
		else
		{
			fn_run = "run";
			command += " --continue " + joboptions["fn_in"].getString();
			command += " --o " + outputname + fn_run;
			outputNodes = getOutputNodesRefine(outputname + "run", "MultiBody", -1, 1, 3, nr_bodies, is_tomo);
			command += " --solvent_correct_fsc --multibody_masks " + joboptions["fn_bodies"].getString();

			Node node(joboptions["fn_in"].getString(), LABEL_REFINE3D_OPT);
			inputNodes.push_back(node);

			// Sampling
			int iover = 1;
			command += " --oversampling " + floatToString((float)iover);
			int sampling = JobOption::getHealPixOrder(joboptions["sampling"].getString());
			if (sampling <= 0)
			{
				error_message = "Wrong choice for sampling";
				return false;
			}
			// The sampling given in the GUI will be the oversampled one!
			command += " --healpix_order " + integerToString(sampling - iover);
			// Always perform local searches!
			command += " --auto_local_healpix_order " + integerToString(sampling - iover);

			// Offset range
			command += " --offset_range " + joboptions["offset_range"].getString();
			// The sampling given in the GUI will be the oversampled one!
			command += " --offset_step " + floatToString(joboptions["offset_step"].getNumber(error_message) * pow(2., iover));
			if (error_message != "") return false;
		}

        if (joboptions["do_blush"].getBoolean())
        {
            command += " --blush ";
            command += " --blush_model " + joboptions["blush_version"].getString();
        }

		if (joboptions["do_subtracted_bodies"].getBoolean())
			command += " --reconstruct_subtracted_bodies ";

		// Always do compute stuff
		if (!joboptions["do_combine_thru_disc"].getBoolean())
			command += " --dont_combine_weights_via_disc";
		// Emitted either way, so that the job does what the GUI shows whatever RELION_KEEP_ALL_ITERATIONS says
		command += joboptions["keep_all_iter"].getBoolean() ? " --keep_all_iterations" : " --dont_keep_all_iterations";
		if (!joboptions["do_parallel_discio"].getBoolean())
			command += " --no_parallel_disc_io";
		if (joboptions["do_preread_images"].getBoolean())
			command += " --preread_images " ;
		else if (joboptions["scratch_dir"].getString() != "")
			command += " --scratch_dir " +  joboptions["scratch_dir"].getString();
		if (joboptions["cache_dir"].getString() != "")
			command += " --cache_dir " +  joboptions["cache_dir"].getString()
					   + " --cache_copy_threads " + joboptions["cache_copy_threads"].getString();
		command += " --pool " + joboptions["nr_pool"].getString();
		if (joboptions["do_pad1"].getBoolean())
			command += " --pad 1 ";
		else
			command += " --pad 2 ";

		// Running stuff
		command += " --j " + joboptions["nr_threads"].getString();

		// GPU-stuff
		if (joboptions["use_gpu"].getBoolean())
		{
			command += " --gpu \"" + joboptions["gpu_ids"].getString() + "\"";
		}

		// Other arguments
		command += " " + joboptions["other_args"].getString();

		commands.push_back(command);
	} // end if (!is_continue || (is_continue && joboptions["fn_cont"].getString() != ""))

	if (joboptions["do_analyse"].getBoolean())
	{
		command = "`which relion_flex_analyse`";

		// If we had performed relion_refine command, then fn_run would be set now
		// Otherwise, we have to search for _model.star files that do NOT have a _it??? specifier
		if (fn_run == "")
		{
			FileName fn_wildcard = outputname + "run*_model.star";
			std::vector<FileName> fns_model;
			std::vector<FileName> fns_ok;
			fn_wildcard.globFiles(fns_model);
			for (int i = 0; i < fns_model.size(); i++)
			{
				if (!fns_model[i].contains("_it"))
					fns_ok.push_back(fns_model[i]);
			}
			if (fns_ok.size() == 0)
			{
				error_message = "ERROR: cannot find appropriate model.star file in the output directory";
				return false;
			}
			if (fns_ok.size() > 1)
			{
				error_message = "ERROR: there are more than one model.star files (without '_it' specifiers) in the output directory. Move all but one out of the way.";
				return false;
			}
			fn_run = fns_ok[0].beforeFirstOf("_model.star");
		}
		else
			fn_run = outputname + fn_run;

		// General I/O
		command += " --PCA_orient ";
		command += " --model " + fn_run + "_model.star";
		command += " --data " + fn_run + "_data.star";
		command += " --bodies " + joboptions["fn_bodies"].getString();
		command += " --o " + outputname + "analyse";

		// Eigenvector movie maps
		if (joboptions["nr_movies"].getNumber(error_message) > 0)
		{
			command += " --do_maps ";
			command += " --k " + joboptions["nr_movies"].getString();
		}
		if (error_message != "") return false;

		// Selection
		if (joboptions["do_select"].getBoolean())
		{
			float minval = joboptions["eigenval_min"].getNumber(error_message);
			if (error_message != "") return false;

			float maxval = joboptions["eigenval_max"].getNumber(error_message);
			if (error_message != "") return false;

			if ( minval >= maxval)
			{
				error_message = "ERROR: the maximum eigenvalue should be larger than the minimum one!";
				return false;
			}

			command += " --select_eigenvalue " + joboptions["select_eigenval"].getString();
			command += " --select_eigenvalue_min " + joboptions["eigenval_min"].getString();
			command += " --select_eigenvalue_max " + joboptions["eigenval_max"].getString();

			// Add output node: selected particles star file
			FileName fnt = outputname + "analyse_eval"+integerToString(joboptions["select_eigenval"].getNumber(error_message),3)+"_select";
			if (error_message != "") return false;

			int min = ROUND(joboptions["eigenval_min"].getNumber(error_message));
			if (error_message != "") return false;

			int max = ROUND(joboptions["eigenval_max"].getNumber(error_message));
			if (error_message != "") return false;

			if (min > -99998)
				fnt += "_min"+integerToString(min);
			if (max < 99998)
				fnt += "_max"+integerToString(max);
			fnt += ".star";
			Node node2(fnt, LABEL_MULTIBODY_SEL_PARTS);
			outputNodes.push_back(node2);

		}

		// PDF with histograms of the eigenvalues
		Node node3(outputname + "analyse_logfile.pdf", LABEL_MULTIBODY_FLEXLOG);
		outputNodes.push_back(node3);

		commands.push_back(command);
	}

	return prepareFinalCommand(outputname, commands, final_command, do_makedir, error_message);
}

void RelionJob::initialiseMaskcreateJob()
{
	hidden_name = ".gui_maskcreate";

	joboptions["fn_in"] = JobOption("Input 3D map:", LABEL_MAP_CPIPE, 1, "", "MRC map files (*.mrc)", "Provide an input MRC map from which to start binarizing the map.");

	joboptions["do_auto"] = JobOption("Make the mask automatically?", false, "If set to Yes, the mask is made as in trueFSC of helicon: the map is low-pass filtered, \
binarised at Otsu's threshold (or at the threshold that encloses the mass below), the regions that hold its brightest voxels are kept, and the soft edge is added. \
The initial binarisation threshold on the Mask tab is not used; the extension and the soft edge are. \
With a second half-map (the input map being the first), the mask is made from their average, the low-pass filter is where their FSC drops below 0.8 \
(the low-pass filter on the Mask tab is not used), and the soft edge can be optimised.");
	joboptions["fn_in2"] = JobOption("Second half-map (optional):", LABEL_MAP_CPIPE, 1, "", "MRC map files (*.mrc)", "With automatic masks: the other unfiltered half-map, if the input map is one (e.g. run_half1_class001_unfil.mrc and run_half2_class001_unfil.mrc of a 3D auto-refine job).");
	joboptions["auto_mass"] = JobOption("Mass inside the mask (kDa):", 0, 0, 5000, 50, "With automatic masks: binarise at the threshold that encloses this mass (at 0.81 Da/A^3). If 0, Otsu's threshold is used.");
	joboptions["auto_soft_optimise"] = JobOption("Optimise the soft edge?", true, "With automatic masks from two half-maps: if set to Yes, the soft edge is the width that best separates signal from noise \
in the FSCs of the masked half-maps and of the masked phase-randomised half-maps, and the soft-edge width on the Mask tab is not used.");

	joboptions["lowpass_filter"] = JobOption("Lowpass filter map (A)", 15, 10, 100, 5, "Lowpass filter that will be applied to the input map, prior to binarization. To calculate solvent masks, a lowpass filter of 15-20A may work well.");
	joboptions["angpix"] = JobOption("Pixel size (A)", -1, 0.3, 5, 0.1, "Provide the pixel size of the input map in Angstroms to calculate the low-pass filter. This value is also used in the output image header.");

	joboptions["inimask_threshold"] = JobOption("Initial binarisation threshold:", 0.02, 0., 0.5, 0.01, "This threshold is used to make an initial binary mask from the average of the two unfiltered half-reconstructions. \
If you don't know what value to use, display one of the unfiltered half-maps in a 3D surface rendering viewer and find the lowest threshold that gives no noise peaks outside the reconstruction.");
	joboptions["extend_inimask"] = JobOption("Extend binary map this many pixels:", 3, 0, 20, 1, "The initial binary mask is extended this number of pixels in all directions." );
	joboptions["width_mask_edge"] = JobOption("Add a soft-edge of this many pixels:", 3, 0, 20, 1, "The extended binary mask is further extended with a raised-cosine soft edge of the specified width." );

	joboptions["do_helix"] = JobOption("Mask a 3D helix?", false, "Generate a mask for 3D helix which spans across Z axis of the box.");
	joboptions["helical_z_percentage"] = JobOption("Central Z length (%):", 30., 5., 80., 1., "Reconstructed helix suffers from inaccuracies of orientation searches. \
The central part of the box contains more reliable information compared to the top and bottom parts along Z axis. Set this value (%) to the central part length along Z axis divided by the box size. Values around 30% are commonly used but you may want to try different lengths.");
}

bool RelionJob::getCommandsMaskcreateJob(std::string &outputname, std::vector<std::string> &commands,
		std::string &final_command, bool do_makedir, int job_counter, std::string &error_message)
{
	commands.clear();
	initialisePipeline(outputname, job_counter);
	std::string command;

	command="`which relion_mask_create`";

	// I/O
	if (joboptions["fn_in"].getString() == "")
	{
		error_message = "ERROR: empty field for input STAR file...";
		return false;
	}
	command += " --i " + joboptions["fn_in"].getString();
	Node node(joboptions["fn_in"].getString(), joboptions["fn_in"].node_type);
	inputNodes.push_back(node);

	command += " --o " + outputname + "mask.mrc";
	Node node2(outputname + "mask.mrc", LABEL_MASK3D_MASK);
	outputNodes.push_back(node2);

	const bool do_auto = joboptions["do_auto"].getBoolean();
	const bool has_half2 = do_auto && joboptions["fn_in2"].getString() != "";
	if (do_auto)
	{
		command += " --auto";
		if (has_half2)
		{
			command += " --i2 " + joboptions["fn_in2"].getString();
			Node node3(joboptions["fn_in2"].getString(), joboptions["fn_in2"].node_type);
			inputNodes.push_back(node3);
		}
		if (joboptions["auto_mass"].getNumber(error_message) > 0)
			command += " --auto_mass " + joboptions["auto_mass"].getString();
		if (error_message != "") return false;
	}

	// With two half-maps the low-pass filter comes from their FSC
	if (!has_half2 && joboptions["lowpass_filter"].getNumber(error_message) > 0)
	{
		command += " --lowpass " + joboptions["lowpass_filter"].getString();
	}
	if (error_message != "") return false;

	if (joboptions["angpix"].getNumber(error_message) > 0)
	{
		command += " --angpix " + joboptions["angpix"].getString();
	}
	if (error_message != "") return false;

	if (!do_auto)
		command += " --ini_threshold " + joboptions["inimask_threshold"].getString();
	command += " --extend_inimask " + joboptions["extend_inimask"].getString();
	if (!(has_half2 && joboptions["auto_soft_optimise"].getBoolean()))
		command += " --width_soft_edge " + joboptions["width_mask_edge"].getString();

	if (joboptions["do_helix"].getBoolean())
	{
		command += " --helix --z_percentage " + floatToString(joboptions["helical_z_percentage"].getNumber(error_message) / 100.);
		if (error_message != "") return false;
	}

	// Running stuff
	command += " --j " + joboptions["nr_threads"].getString();

	// Other arguments
	command += " " + joboptions["other_args"].getString();

	commands.push_back(command);

	return prepareFinalCommand(outputname, commands, final_command, do_makedir, error_message);
}

void RelionJob::initialiseJoinstarJob()
{
	hidden_name = ".gui_joinstar";

	joboptions["do_part"] = JobOption("Combine particle STAR files?", false, "");
	joboptions["fn_part1"] = JobOption("Particle STAR file 1: ", LABEL_PARTS_CPIPE, 1, "", "particle STAR file (*.star)", "The first of the particle STAR files to be combined.");
	joboptions["fn_part2"] = JobOption("Particle STAR file 2: ", LABEL_PARTS_CPIPE, 1, "", "particle STAR file (*.star)", "The second of the particle STAR files to be combined.");
	joboptions["fn_part3"] = JobOption("Particle STAR file 3: ", LABEL_PARTS_CPIPE, 1, "", "particle STAR file (*.star)", "The third of the particle STAR files to be combined. Leave empty if there are only two files to be combined.");
	joboptions["fn_part4"] = JobOption("Particle STAR file 4: ", LABEL_PARTS_CPIPE, 1, "", "particle STAR file (*.star)", "The fourth of the particle STAR files to be combined. Leave empty if there are only two or three files to be combined.");

	joboptions["do_mic"] = JobOption("Combine micrograph STAR files?", false, "");
	joboptions["fn_mic1"] = JobOption("Micrograph STAR file 1: ", LABEL_MICS_CPIPE, 1, "", "micrograph STAR file (*.star)", "The first of the micrograph STAR files to be combined.");
	joboptions["fn_mic2"] = JobOption("Micrograph STAR file 2: ", LABEL_MICS_CPIPE, 1, "", "micrograph STAR file (*.star)", "The second of the micrograph STAR files to be combined.");
	joboptions["fn_mic3"] = JobOption("Micrograph STAR file 3: ", LABEL_MICS_CPIPE, 1, "", "micrograph STAR file (*.star)", "The third of the micrograph STAR files to be combined. Leave empty if there are only two files to be combined.");
	joboptions["fn_mic4"] = JobOption("Micrograph STAR file 4: ", LABEL_MICS_CPIPE, 1, "", "micrograph STAR file (*.star)", "The fourth of the micrograph STAR files to be combined. Leave empty if there are only two or three files to be combined.");

	joboptions["do_mov"] = JobOption("Combine movie STAR files?", false, "");
	joboptions["fn_mov1"] = JobOption("Movie STAR file 1: ", LABEL_MOVIES_CPIPE, 1, "", "movie STAR file (*.star)", "The first of the micrograph movie STAR files to be combined.");
	joboptions["fn_mov2"] = JobOption("Movie STAR file 2: ", LABEL_MOVIES_CPIPE, 1, "", "movie STAR file (*.star)", "The second of the micrograph movie STAR files to be combined.");
	joboptions["fn_mov3"] = JobOption("Movie STAR file 3: ", LABEL_MOVIES_CPIPE, 1, "", "movie STAR file (*.star)", "The third of the micrograph movie STAR files to be combined. Leave empty if there are only two files to be combined.");
	joboptions["fn_mov4"] = JobOption("Movie STAR file 4: ", LABEL_MOVIES_CPIPE, 1, "", "movie STAR file (*.star)", "The fourth of the micrograph movie STAR files to be combined. Leave empty if there are only two or three files to be combined.");
}

bool RelionJob::getCommandsJoinstarJob(std::string &outputname, std::vector<std::string> &commands,
		std::string &final_command, bool do_makedir, int job_counter, std::string &error_message)
{
	commands.clear();
	initialisePipeline(outputname, job_counter);
	std::string command;
	command="`which relion_star_handler`";

	int ii = 0;
	if (joboptions["do_part"].getBoolean())
	{
		ii++;
		label += ".particles";
	}
	if (joboptions["do_mic"].getBoolean())
	{
		ii++;
		label += ".micrographs";
	}
	if (joboptions["do_mov"].getBoolean())
	{
		ii++;
		label += ".movies";
	}

	if (ii == 0)
	{
		error_message = "You've selected no type of files for joining. Select a single type!";
		return false;
	}

	if (ii > 1)
	{
		error_message = "You've selected more than one type of files for joining. Only select a single type!";
		return false;
	}

	// I/O
	if (joboptions["do_part"].getBoolean())
	{
		if (joboptions["fn_part1"].getString() == "" || joboptions["fn_part2"].getString() == "")
		{
			error_message = "ERROR: empty field for first or second input STAR file...";
			return false;
		}
		command += " --combine --i \" " + joboptions["fn_part1"].getString();
		Node node(joboptions["fn_part1"].getString(), joboptions["fn_part1"].node_type);
		inputNodes.push_back(node);
		command += " " + joboptions["fn_part2"].getString();
		Node node2(joboptions["fn_part2"].getString(), joboptions["fn_part2"].node_type);
		inputNodes.push_back(node2);
		if (joboptions["fn_part3"].getString() != "")
		{
			command += " " + joboptions["fn_part3"].getString();
			Node node3(joboptions["fn_part3"].getString(), joboptions["fn_part3"].node_type);
			inputNodes.push_back(node3);
		}
		if (joboptions["fn_part4"].getString() != "")
		{
			command += " " + joboptions["fn_part4"].getString();
			Node node4(joboptions["fn_part4"].getString(), joboptions["fn_part4"].node_type);
			inputNodes.push_back(node4);
		}
		command += " \" ";

		// Check for duplicates
		command += " --check_duplicates rlnImageName ";
		command += " --o " + outputname + "join_particles.star";
		Node node5(outputname + "join_particles.star", joboptions["fn_part1"].node_type);
		outputNodes.push_back(node5);

	}
	else if (joboptions["do_mic"].getBoolean())
	{
		if (joboptions["fn_mic1"].getString() == "" || joboptions["fn_mic2"].getString() == "")
		{
			error_message = "ERROR: empty field for first or second input STAR file...";
			return false;
		}
		command += " --combine --i \" " + joboptions["fn_mic1"].getString();
		Node node(joboptions["fn_mic1"].getString(), joboptions["fn_mic1"].node_type);
		inputNodes.push_back(node);
		command += " " + joboptions["fn_mic2"].getString();
		Node node2(joboptions["fn_mic2"].getString(), joboptions["fn_mic2"].node_type);
		inputNodes.push_back(node2);
		if (joboptions["fn_mic3"].getString() != "")
		{
			command += " " + joboptions["fn_mic3"].getString();
			Node node3(joboptions["fn_mic3"].getString(), joboptions["fn_mic3"].node_type);
			inputNodes.push_back(node3);
		}
		if (joboptions["fn_mic4"].getString() != "")
		{
			command += " " + joboptions["fn_mic4"].getString();
			Node node4(joboptions["fn_mic4"].getString(), joboptions["fn_mic4"].node_type);
			inputNodes.push_back(node4);
		}
		command += " \" ";

		// Check for duplicates
		command += " --check_duplicates rlnMicrographName ";
		command += " --o " + outputname + "join_mics.star";
		Node node5(outputname + "join_mics.star", joboptions["fn_mic1"].node_type);
		outputNodes.push_back(node5);

	}
	else if (joboptions["do_mov"].getBoolean())
	{
		if (joboptions["fn_mov1"].getString() == "" || joboptions["fn_mov2"].getString() == "")
		{
			error_message = "ERROR: empty field for first or second input STAR file...";
			return false;
		}
		command += " --combine --i \" " + joboptions["fn_mov1"].getString();
		Node node(joboptions["fn_mov1"].getString(), joboptions["fn_mov1"].node_type);
		inputNodes.push_back(node);
		command += " " + joboptions["fn_mov2"].getString();
		Node node2(joboptions["fn_mov2"].getString(), joboptions["fn_mov2"].node_type);
		inputNodes.push_back(node2);
		if (joboptions["fn_mov3"].getString() != "")
		{
			command += " " + joboptions["fn_mov3"].getString();
			Node node3(joboptions["fn_mov3"].getString(), joboptions["fn_mov3"].node_type);
			inputNodes.push_back(node3);
		}
		if (joboptions["fn_mov4"].getString() != "")
		{
			command += " " + joboptions["fn_mov4"].getString();
			Node node4(joboptions["fn_mov4"].getString(), joboptions["fn_mov4"].node_type);
			inputNodes.push_back(node4);
		}
		command += " \" ";

		// Check for duplicates
		command += " --check_duplicates rlnMicrographMovieName ";
		command += " --o " + outputname + "join_movies.star";
		Node node5(outputname + "join_movies.star", joboptions["fn_mov1"].node_type);
		outputNodes.push_back(node5);
	}

	// Other arguments
	command += " " + joboptions["other_args"].getString();

	commands.push_back(command);

	return prepareFinalCommand(outputname, commands, final_command, do_makedir, error_message);
}

void RelionJob::initialiseSubtractJob()
{
	hidden_name = ".gui_subtract";

	joboptions["fn_opt"] = JobOption("Input optimiser.star: ", LABEL_OPTIMISER_CPIPE, 1, "", "STAR Files (*_optimiser.star)", "Select the *_optimiser.star file for the iteration of the 3D refinement/classification \
which you want to use for subtraction. It will use the maps from this run for the subtraction, and of no particles input STAR file is given below, it will use all of the particles from this run.");
	joboptions["fn_mask"] = JobOption("Mask of the signal to keep:", LABEL_MASK_CPIPE, 1, "", "Image Files (*.{spi,vol,msk,mrc})", "Provide a soft mask where the protein density you wish to subtract from the experimental particles is black (0) and the density you wish to keep is white (1).");
	joboptions["do_data"] = JobOption("Use different particles?", false, "If set to Yes, subtraction will be performed on the particles in the STAR file below, instead of on all the particles of the 3D refinement/classification from the optimiser.star file.");
	joboptions["fn_data"] = JobOption("Input particle star file:", LABEL_PARTS_CPIPE, 1, "", "particle STAR file (*.star)", "The particle STAR files with particles that will be used in the subtraction. Leave this field empty if all particles from the input refinement/classification run are to be used.");
	joboptions["do_float16"] = JobOption("Write output in float16?", true ,"If set to Yes, this program will write output images in float16 MRC format. This will save a factor of two in disk space compared to the default of writing in float32. Note that RELION and CCPEM will read float16 images, but other programs may not (yet) do so.");

	joboptions["do_fliplabel"] = JobOption("OR revert to original particles?", false, "If set to Yes, no signal subtraction is performed. Instead, the labels of rlnImageName and rlnImageOriginalName are flipped in the input STAR file given in the field below. This will make the STAR file point back to the original, non-subtracted images.");
	joboptions["fn_fliplabel"] = JobOption("revert this particle star file:", LABEL_PARTS_CPIPE, 1, "", "particle STAR file (*.star)", "The particle STAR files with particles that will be used for label reversion.");

	joboptions["do_center_mask"] = JobOption("Do center subtracted images on mask?", true, "If set to Yes, the subtracted particles will be centered on projections of the center-of-mass of the input mask.");
	joboptions["do_center_xyz"] = JobOption("Do center on my coordinates?", false, "If set to Yes, the subtracted particles will be centered on projections of the x,y,z coordinates below. The unit is pixel, not angstrom. The origin is at the center of the box, not at the corner.");
	joboptions["center_x"] = JobOption("Center coordinate (pix) - X:", std::string("0"), "X-coordinate of the 3D center (in pixels).");
	joboptions["center_y"] = JobOption("Center coordinate (pix) - Y:", std::string("0"), "Y-coordinate of the 3D center (in pixels).");
	joboptions["center_z"] = JobOption("Center coordinate (pix) - Z:", std::string("0"), "Z-coordinate of the 3D center (in pixels).");

	joboptions["new_box"] = JobOption("New box size:", -1, 64, 512, 32, "Provide a non-negative value to re-window the subtracted particles in a smaller box size." );
}

bool RelionJob::getCommandsSubtractJob(std::string &outputname, std::vector<std::string> &commands,
		std::string &final_command, bool do_makedir, int job_counter, std::string &error_message)
{
	commands.clear();
	initialisePipeline(outputname, job_counter);
	std::string command;

	if (joboptions["do_fliplabel"].getBoolean())
	{
		if (joboptions["nr_mpi"].getNumber(error_message) > 1)
		{
			error_message = "You cannot use MPI parallelization to revert particle labels.";
			return false;
		}

		Node node(joboptions["fn_fliplabel"].getString(), joboptions["fn_fliplabel"].node_type);
		inputNodes.push_back(node);

		Node node2(outputname + "original.star", LABEL_SUBTRACT_REVERTED);
		outputNodes.push_back(node2);

		label += ".revert";

		command = "`which relion_particle_subtract`";
		command += " --revert " + joboptions["fn_fliplabel"].getString() + " --o " + outputname;
	}
	else
	{
		if (joboptions["nr_mpi"].getNumber(error_message) > 1)
			command="`which relion_particle_subtract_mpi`";
		else
			command="`which relion_particle_subtract`";
		if (error_message != "") return false;

		// I/O
		if (joboptions["fn_opt"].getString() == "")
		{
			error_message = "ERROR: empty field for input optimiser.star...";
			return false;
		}
		command += " --i " + joboptions["fn_opt"].getString();
		Node node(joboptions["fn_opt"].getString(), LABEL_OPTIMISER_CPIPE);
		inputNodes.push_back(node);

		if (joboptions["fn_mask"].getString() != "")
		{
			command += " --mask " + joboptions["fn_mask"].getString();
			Node node2(joboptions["fn_mask"].getString(), joboptions["fn_mask"].node_type);
			inputNodes.push_back(node2);
		}
		if (joboptions["do_data"].getBoolean())
		{
			if (joboptions["fn_data"].getString() == "")
			{
				error_message = "ERROR: empty field for the input particle STAR file...";
				return false;
			}
			command += " --data " + joboptions["fn_data"].getString();
			Node node3(joboptions["fn_data"].getString(), joboptions["fn_data"].node_type);
			inputNodes.push_back(node3);
		}

		command += " --o " + outputname;
		Node node4(outputname + "particles_subtracted.star", LABEL_SUBTRACT_SUBTRACTED);
		outputNodes.push_back(node4);

		if (joboptions["do_center_mask"].getBoolean())
		{
			command += " --recenter_on_mask";
		}
		else if (joboptions["do_center_xyz"].getBoolean())
		{
			command += " --center_x " + joboptions["center_x"].getString();
			command += " --center_y " + joboptions["center_y"].getString();
			command += " --center_z " + joboptions["center_z"].getString();
		}

		if (joboptions["do_float16"].getBoolean())
		{
			command += " --float16 ";
		}

		if (joboptions["new_box"].getNumber(error_message) > 0)
		{
			command += " --new_box " + joboptions["new_box"].getString();
		}
		if (error_message != "") return false;

	}

	// Other arguments
	command += " " + joboptions["other_args"].getString();

	commands.push_back(command);

	return prepareFinalCommand(outputname, commands, final_command, do_makedir, error_message);
}

void RelionJob::initialisePostprocessJob()
{
	hidden_name = ".gui_post";

	joboptions["fn_in"] = JobOption("One of the 2 unfiltered half-maps:", LABEL_HALFMAP_CPIPE, 1, "", "MRC map files (*half1*.mrc)",  "Provide one of the two unfiltered half-reconstructions that were output upon convergence of a 3D auto-refine run.");
	joboptions["fn_mask"] = JobOption("Solvent mask:", LABEL_MASK_CPIPE, 1, "", "Image Files (*.{spi,vol,msk,mrc})", "Provide a soft mask where the protein is white (1) and the solvent is black (0). Often, the softer the mask the higher resolution estimates you will get. A soft edge of 5-10 pixels is often a good edge width.");
	joboptions["angpix"] = JobOption("Calibrated pixel size (A)", -1, 0.3, 5, 0.1, "Provide the final, calibrated pixel size in Angstroms. This value may be different from the pixel-size used thus far, e.g. when you have recalibrated the pixel size using the fit to a PDB model. The X-axis of the output FSC plot will use this calibrated value.");

	joboptions["do_auto_bfac"] = JobOption("Estimate B-factor automatically?", true, "If set to Yes, then the program will use the automated procedure described by Rosenthal and Henderson (2003, JMB) to estimate an overall B-factor for your map, and sharpen it accordingly. \
Note that your map must extend well beyond the lowest resolution included in the procedure below, which should not be set to resolutions much lower than 10 Angstroms. ");
	joboptions["autob_lowres"] = JobOption("Lowest resolution for auto-B fit (A):", 10, 8, 15, 0.5, "This is the lowest frequency (in Angstroms) that will be included in the linear fit of the Guinier plot as described in Rosenthal and Henderson (2003, JMB). Dont use values much lower or higher than 10 Angstroms. If your map does not extend beyond 10 Angstroms, then instead of the automated procedure use your own B-factor.");
	joboptions["do_adhoc_bfac"] = JobOption("Use your own B-factor?", false, "Instead of using the automated B-factor estimation, provide your own value. Use negative values for sharpening the map. \
This option is useful if your map does not extend beyond the 10A needed for the automated procedure, or when the automated procedure does not give a suitable value (e.g. in more disordered parts of the map).");
	joboptions["adhoc_bfac"] = JobOption("User-provided B-factor:", -1000, -2000, 0, -50, "Use negative values for sharpening. Be careful: if you over-sharpen your map, you may end up interpreting noise for signal!");

	joboptions["fn_mtf"] = JobOption("MTF of the detector (STAR file)", "", "STAR Files (*.star)", ".", "If you know the MTF of your detector, provide it here. Curves for some well-known detectors may be downloaded from the RELION Wiki. Also see there for the exact format \
\n If you do not know the MTF of your detector and do not want to measure it, then by leaving this entry empty, you include the MTF of your detector in your overall estimated B-factor upon sharpening the map.\
Although that is probably slightly less accurate, the overall quality of your map will probably not suffer very much.");
	joboptions["mtf_angpix"] = JobOption("Original detector pixel size:", 1.0, 0.3, 2.0, 0.1, "This is the original pixel size (in Angstroms) in the raw (non-super-resolution!) micrographs.");

	joboptions["do_skip_fsc_weighting"] = JobOption("Skip FSC-weighting?", false, "If set to No (the default), then the output map will be low-pass filtered according to the mask-corrected, gold-standard FSC-curve. \
Sometimes, it is also useful to provide an ad-hoc low-pass filter (option below), as due to local resolution variations some parts of the map may be better and other parts may be worse than the overall resolution as measured by the FSC. \
In such cases, set this option to Yes and provide an ad-hoc filter as described below.");
	joboptions["low_pass"] = JobOption("Ad-hoc low-pass filter (A):",5,1,40,1,"This option allows one to low-pass filter the map at a user-provided frequency (in Angstroms). When using a resolution that is higher than the gold-standard FSC-reported resolution, take care not to interpret noise in the map for signal...");
}

bool RelionJob::getCommandsPostprocessJob(std::string &outputname, std::vector<std::string> &commands,
		std::string &final_command, bool do_makedir, int job_counter, std::string &error_message)
{
	commands.clear();
	initialisePipeline(outputname, job_counter);
	std::string command;

	command="`which relion_postprocess`";

	// Input mask
	if (joboptions["fn_mask"].getString() == "")
	{
		error_message = "ERROR: empty field for input mask...";
		return false;
	}
	command += " --mask " + joboptions["fn_mask"].getString();
	Node node3(joboptions["fn_mask"].getString(), joboptions["fn_mask"].node_type);
	inputNodes.push_back(node3);

	// Input half map (one of them)
	FileName fn_half1 = joboptions["fn_in"].getString();
	FileName fn_half2;

	if (fn_half1 == "")
	{
		error_message = "ERROR: empty field for input half-map...";
		return false;
	}

	if (fn_half1 != "")
	{
		if (!fn_half1.getTheOtherHalf(fn_half2))
		{
			error_message = "ERROR: cannot find 'half' substring in the input filename...";
			return false;
		}

		Node node(fn_half1, joboptions["fn_in"].node_type);
		inputNodes.push_back(node);
		command += " --i " + fn_half1;
	}

	// The output name contains a directory: use it for output
	command += " --o " + outputname + "postprocess";
	command += "  --angpix " + joboptions["angpix"].getString();
	Node node1(outputname+"postprocess.mrc", LABEL_POST_MAP);
	outputNodes.push_back(node1);
	Node node2(outputname+"postprocess_masked.mrc", LABEL_POST_MASKED);
	outputNodes.push_back(node2);

	Node node2b(outputname+"logfile.pdf", LABEL_POST_LOG);
	outputNodes.push_back(node2b);

	Node node2c(outputname+"postprocess.star", LABEL_POST_POST);
	outputNodes.push_back(node2c);

	// Sharpening
	if (joboptions["fn_mtf"].getString().length() > 0)
	{
		command += " --mtf " + joboptions["fn_mtf"].getString();
		command += " --mtf_angpix " + joboptions["mtf_angpix"].getString();
	}
	if (joboptions["do_auto_bfac"].getBoolean())
	{
		command += " --auto_bfac ";
		command += " --autob_lowres " + joboptions["autob_lowres"].getString();
	}
	if (joboptions["do_adhoc_bfac"].getBoolean())
	{
		command += " --adhoc_bfac " + joboptions["adhoc_bfac"].getString();
	}

	// Filtering
	if (joboptions["do_skip_fsc_weighting"].getBoolean())
	{
		command += " --skip_fsc_weighting ";
		command += " --low_pass "  + joboptions["low_pass"].getString();
	}

	// Other arguments for extraction
	command += " " + joboptions["other_args"].getString();

	commands.push_back(command);
	return prepareFinalCommand(outputname, commands, final_command, do_makedir, error_message);
}

void RelionJob::initialiseLocalresJob()
{
	hidden_name = ".gui_localres";

	joboptions["fn_in"] = JobOption("One of the 2 unfiltered half-maps:", LABEL_HALFMAP_CPIPE, 1, "", "MRC map files (*half1*.mrc)",  "Provide one of the two unfiltered half-reconstructions that were output upon convergence of a 3D auto-refine run.");
	joboptions["angpix"] = JobOption("Calibrated pixel size (A)", 1, 0.3, 5, 0.1, "Provide the final, calibrated pixel size in Angstroms. This value may be different from the pixel-size used thus far, e.g. when you have recalibrated the pixel size using the fit to a PDB model. The X-axis of the output FSC plot will use this calibrated value.");

	// Check for environment variable RELION_RESMAP_TEMPLATE
	char *default_location = getenv("RELION_RESMAP_EXECUTABLE");
	char default_resmap[] = DEFAULTRESMAPLOCATION;
	if (default_location == NULL)
	{
		default_location = default_resmap;
	}

	joboptions["do_resmap_locres"] = JobOption("Use ResMap?", true, "If set to Yes, then ResMap will be used for local resolution estimation.");
	joboptions["fn_resmap"] = JobOption("ResMap executable:", std::string(default_location), "ResMap*", ".", "Location of the ResMap executable. You can control the default of this field by setting environment variable RELION_RESMAP_EXECUTABLE, or by editing the first few lines in src/gui_jobwindow.h and recompile the code. \n \n Note that the ResMap wrapper cannot use MPI.");
	joboptions["fn_mask"] = JobOption("User-provided solvent mask:", LABEL_MASK_CPIPE, 1, "", "Image Files (*.{spi,vol,msk,mrc})", "Provide a mask with values between 0 and 1 around all domains of the complex. ResMap uses this mask for local resolution calculation. RELION does NOT use this mask for calculation, but makes a histogram of local resolution within this mask.");
	joboptions["pval"] = JobOption("P-value:", 0.05, 0., 1., 0.01, "This value is typically left at 0.05. If you change it, report the modified value in your paper!");
	joboptions["minres"] = JobOption("Highest resolution (A): ", 0., 0., 10., 0.1, "ResMaps minRes parameter. By default (0), the program will start at just above 2x the pixel size");
	joboptions["maxres"] = JobOption("Lowest resolution (A): ", 0., 0., 10., 0.1, "ResMaps maxRes parameter. By default (0), the program will stop at 4x the pixel size");
	joboptions["stepres"] = JobOption("Resolution step size (A)", 1., 0.1, 3, 0.1, "ResMaps stepSize parameter." );

	joboptions["do_relion_locres"] = JobOption("Use Relion?", false, "If set to Yes, then relion_postprocess will be used for local-rtesolution estimation. This program basically performs a series of post-processing operations with a small soft, spherical mask that is moved over the entire map, while using phase-randomisation to estimate the convolution effects of that mask. \
\n \n The output relion_locres.mrc map can be used to color the surface of a map in UCSF Chimera according to its local resolution. The output relion_locres_filtered.mrc is a composite map that is locally filtered to the estimated resolution. \
This is a developmental feature in need of further testing, but initial results indicate it may be useful. \n \n Note that only this program can use MPI, the ResMap wrapper cannot use MPI.");

	//joboptions["locres_sampling"] = JobOption("Sampling rate (A):", 25, 5, 50, 5, "The local-resolution map will be calculated every so many Angstroms, by placing soft spherical masks on a cubic grid with this spacing. Very fine samplings (e.g. < 15A?) may take a long time to compute and give spurious estimates!");
	//joboptions["randomize_at"] = JobOption("Frequency for phase-randomisation (A): ", 10., 5, 20., 1, "From this frequency onwards, the phases for the mask-corrected FSC-calculation will be randomized. Make sure this is a lower resolution (i.e. a higher number) than the local resolutions you are after in your map.");
	joboptions["adhoc_bfac"] = JobOption("User-provided B-factor:", -100, -500, 0, -25, "Probably, the overall B-factor as was estimated in the postprocess is a useful value for here. Use negative values for sharpening. Be careful: if you over-sharpen your map, you may end up interpreting noise for signal!");
	joboptions["fn_mtf"] = JobOption("MTF of the detector (STAR file)", "", "STAR Files (*.star)", ".", "The MTF of the detector is used to complement the user-provided B-factor in the sharpening. If you don't have this curve, you can leave this field empty.");
}


bool RelionJob::getCommandsLocalresJob(std::string &outputname, std::vector<std::string> &commands,
		std::string &final_command, bool do_makedir, int job_counter, std::string &error_message)
{
	commands.clear();
	initialisePipeline(outputname, job_counter);
	std::string command;

	if (joboptions["do_resmap_locres"].getBoolean() == joboptions["do_relion_locres"].getBoolean())
	{
		error_message = "ERROR: choose either ResMap or Relion for local resolution estimation";
		return false;
	}

	if (joboptions["fn_in"].getString() == "")
	{
		error_message = "ERROR: empty field for input half-map...";
		return false;
	}
	// Get the two half-reconstruction names from the single one
	FileName fn_half1 = joboptions["fn_in"].getString();
	FileName fn_half2;
	if (!fn_half1.getTheOtherHalf(fn_half2))
	{
		error_message = "ERROR: cannot find 'half' substring in the input filename...";
		return false;
	}

	Node node(joboptions["fn_in"].getString(), joboptions["fn_in"].node_type);
	inputNodes.push_back(node);

	if (joboptions["do_resmap_locres"].getBoolean())
	{

		label += ".resmap";

		// ResMap wrapper
		if (joboptions["fn_resmap"].getString().length() == 0)
		{
			error_message = "ERROR: please provide an executable for the ResMap program.";
			return false;
		}

		if (joboptions["fn_mask"].getString() == "")
		{
			error_message = "ERROR: Please provide an input mask for ResMap local-resolution estimation.";
			return false;
		}

		if (joboptions["do_queue"].getBoolean())
		{
			error_message = "ERROR: You cannot submit a ResMap job to the queue, as it needs user interaction.";
			return false;
		}

		if (joboptions["nr_mpi"].getNumber(error_message) > 1)
		{
			error_message = "You cannot use more than 1 MPI processor for the ResMap wrapper...";
			return false;
		}
		if (error_message != "") return false;

		// Make symbolic links to the half-maps in the output directory
		commands.push_back("ln -s ../../" + fn_half1 + " " + outputname + "half1.mrc");
		commands.push_back("ln -s ../../" + fn_half2 + " " + outputname + "half2.mrc");

		Node node2(joboptions["fn_mask"].getString(), joboptions["fn_mask"].node_type);
		inputNodes.push_back(node2);

		Node node3(outputname + "half1_resmap.mrc", LABEL_LOCRES_RESMAP);
		outputNodes.push_back(node3);

		command = joboptions["fn_resmap"].getString();
		command += " --maskVol=" + joboptions["fn_mask"].getString();
		command += " --noguiSplit " + outputname + "half1.mrc " +  outputname + "half2.mrc";
		command += " --vxSize=" + joboptions["angpix"].getString();
		command += " --pVal=" + joboptions["pval"].getString();
		command += " --minRes=" + joboptions["minres"].getString();
		command += " --maxRes=" + joboptions["maxres"].getString();
		command += " --stepRes=" + joboptions["stepres"].getString();

	}
	else if (joboptions["do_relion_locres"].getBoolean())
	{
		// Relion postprocessing
		label += ".own";

		if (joboptions["nr_mpi"].getNumber(error_message) > 1)
			command="`which relion_postprocess_mpi`";
		else
			command="`which relion_postprocess`";
		if (error_message != "") return false;

		command += " --locres --i " + joboptions["fn_in"].getString();
		command += " --o " + outputname + "relion";
		command += " --angpix " + joboptions["angpix"].getString();
		//command += " --locres_sampling " + joboptions["locres_sampling"].getString();
		//command += " --locres_randomize_at " + joboptions["randomize_at"].getString();
		command += " --adhoc_bfac " + joboptions["adhoc_bfac"].getString();
		if (joboptions["fn_mtf"].getString() != "")
			command += " --mtf " + joboptions["fn_mtf"].getString();

		if (joboptions["fn_mask"].getString() != "")
		{
			command += " --mask " + joboptions["fn_mask"].getString();
			Node node0(outputname+"histogram.pdf", LABEL_LOCRES_LOG);
			outputNodes.push_back(node0);
		}

		Node node1(outputname+"relion_locres_filtered.mrc", LABEL_LOCRES_FILTMAP);
		outputNodes.push_back(node1);
		Node node2(outputname+"relion_locres.mrc", LABEL_LOCRES_RESMAP);
		outputNodes.push_back(node2);
	}

	// Other arguments for extraction
	command += " " + joboptions["other_args"].getString();
	commands.push_back(command);

	return prepareFinalCommand(outputname, commands, final_command, do_makedir, error_message);
}

void RelionJob::initialiseDynaMightJob()
{
	hidden_name = ".gui_dynamight";

	joboptions["fn_star"] = JobOption("Input images STAR file:", LABEL_PARTS_CPIPE, 1, "", "STAR files (*.star) \t Image stacks (not recommended, read help!) (*.{spi,mrcs})", "A STAR file with all images (and their metadata).");
	joboptions["fn_map"] = JobOption("Consensus map:", LABEL_MAP_CPIPE, 1, "", "Image Files (*.{spi,vol,mrc})", "A 3D map in MRC/Spider format. Make sure this map has the same dimensions and the same pixel size as your input images.");
	//joboptions["fn_mask"] = JobOption("Mask (optional):", LABEL_MASK_CPIPE, "", "Image Files (*.{spi,vol,msk,mrc})", "Provide a mask to limit deformations to a specific region of the consensus structure. Regions outside the mask will be kept fized and will not be visualised.");
	joboptions["gpu_id"] = JobOption("Which (single) GPU to use:", std::string("0"), "Note that DynaMight can only use one GPU at a time. Data sets with many particles or large box sizes will require powerful GPUs, like an A100.");
	joboptions["do_preload"] = JobOption("Preload images in RAM?", false, "If set to Yes, dynamight will preload images into memory for learning the forward or inverse deformations and for deformed backprojection. This will speed up the calculations, but you need to make sure you have enough RAM to do so.");
	joboptions["fn_dynamight_exe"] = JobOption("DynaMight executable:", std::string("relion_python_dynamight"), "The DynaMight executable. By default, the relion_python_dynamight will be used, which was installed inside conda with a typical relion install. Only change this if that version is giving you problems.");

	joboptions["nr_gaussians"] = JobOption("Number of Gaussians: ", 10000, 5000, 40000, 1000, "Number of Gaussians to describe the consensus map with. Larger structures that one wishes to describe at higher resolutions will need more Gaussians. As a rule of thumb, you could try and use 1-2 Gaussians per amino acid or nucleotide in your complex. But note that running DynaMight with more than 30,000 Gaussians may be problematic on GPUs with a memory of 24 GB.");
	joboptions["initial_threshold"] = JobOption("Initial map threshold (optional): ",std::string("") , "If provided, this threshold will be used to position initial Gaussians in the consensus map. If left empty, an automated procedure will be used to estimate the appropriate threshold.");
	joboptions["reg_factor"] = JobOption("Regularization factor: ", 1, 0.2, 5, 0.1, "This regularization factor defines the relative weights between the data over the restraints. Values higher than one will put more weights on the restraints.");

	joboptions["fn_checkpoint"] = JobOption("Checkpoint file:", std::string(""), "Checkpoint files (*.pth)", "CURRENT_ODIR/forward_deformations/checkpoints", "Select the checkpoint file to use for visualization, inverse deformation estimation or deformed backprojection. If left empty, the last available checkpoint file will be used");

	joboptions["do_visualize"] = JobOption("Do visualization?", false, "If set to Yes, dynamight will be run to visualize the latent space and deformed models. One can also save series of maps to make movies in Chimera, or STAR files of particle subsets within this task.");
	joboptions["halfset"] = JobOption("Half-set to visualize: ", 1, 0, 2, 1, "Select halfset 1 or 2 to explore the latent space of that halfset. If you select halfset 0, then the validation set is being visualised, which will give you an estimate of the errors in the deformations.");

	joboptions["do_inverse"] = JobOption("Do inverse-deformation estimation?", false, "If set to Yes, dynamight will be run to estimate inverse-deformations. These are necessary if one want to perform deformed backprojection to calculate an improved consensus model.");
	joboptions["nr_epochs"] = JobOption("Number of epochs to perform: ", 200, 50, 500, 10, "Number of epochs to perform inverse deformations. You can monitor the convergence of the loss function to assess how many are necessary. Often 200 are enough");
	joboptions["do_store_deform"] = JobOption("Store deformations in RAM?", false, "If set to Yes, dynamight will store deformations in the GPU memory, which will speed up the calculations, but you need to have enough GPU memory to do this...");

	joboptions["do_reconstruct"] = JobOption("Do deformed backprojection?", false, "If set to Yes, dynamight will be run to perform a deformed backprojection, using inverse-deformations from a previous task, to get an improved consensus reconstruction.");
	joboptions["backproject_batchsize"] = JobOption("Backprojection batchsize: ", 10, 1, 500, 10, "Number of images to process in parallel. This will speed up the calculation, but will cost GPU memory. Try how high you can go on your GPU, given your box size and size of the neural network.");
}

bool RelionJob::getCommandsDynaMightJob(std::string &outputname, std::vector<std::string> &commands,
                                       std::string &final_command, bool do_makedir, int job_counter, std::string &error_message)
{
	commands.clear();
	initialisePipeline(outputname, job_counter);
	std::string command;

	command = joboptions["fn_dynamight_exe"].getString();

	if (!is_continue)
	{
		// New jobs need to add the input nodes

		Node node(joboptions["fn_star"].getString(), joboptions["fn_star"].node_type);
		inputNodes.push_back(node);
		Node node2(joboptions["fn_map"].getString(), joboptions["fn_map"].node_type);
		inputNodes.push_back(node2);
		/*
		if (joboptions["fn_mask"].getString() != "")
		{
			Node node3(joboptions["fn_mask"].getString(), joboptions["fn_mask"].node_type);
			inputNodes.push_back(node3);
		}
		*/
	}
	else
	{
		int c = 0;
		if (joboptions["do_visualize"].getBoolean()) c++;
		if (joboptions["do_inverse"].getBoolean()) c++;
		if (joboptions["do_reconstruct"].getBoolean()) c++;
		if (c == 0)
		{
			error_message = "You need to select at least one task on one of the tabs...";
			return false;
		}
		if (c > 1)
		{
			error_message = "You can not perform more than one task simultaneously...";
			return false;
		}
	}

	if (!is_continue || !(joboptions["do_visualize"].getBoolean() || joboptions["do_inverse"].getBoolean() || joboptions["do_reconstruct"].getBoolean()) )
	{
		command += " optimize-deformations ";
		command += " --refinement-star-file " + joboptions["fn_star"].getString();
		command += " --output-directory " + outputname;
		command += " --initial-model " + joboptions["fn_map"].getString();
		command += " --n-gaussians " + joboptions["nr_gaussians"].getString();
		if (joboptions["initial_threshold"].getString() != "")
		command += " --initial-threshold " + joboptions["initial_threshold"].getString();
		command += " --regularization-factor "  + joboptions["reg_factor"].getString();
		command += " --n-threads " + joboptions["nr_threads"].getString();

		if (joboptions["do_preload"].getBoolean())
			command += " --preload-images ";

		//if (joboptions["fn_mask"].getString() != "")
		//    command += " --mask-file " + joboptions["fn_mask"].getString();

	}
	else if (joboptions["do_visualize"].getBoolean())
	{

		command += " explore-latent-space " + outputname;
		command += " --half-set " + joboptions["halfset"].getString();

		if (joboptions["fn_checkpoint"].getString() != "")
			command += " --checkpoint-file " + joboptions["fn_checkpoint"].getString();

		//if (joboptions["fn_mask"].getString() != "")
		//    command += " --mask-file " + joboptions["fn_mask"].getString();
	}
	else if (joboptions["do_inverse"].getBoolean())
	{
		command += " optimize-inverse-deformations " + outputname;
		command += " --n-epochs " + joboptions["nr_epochs"].getString();

		if (joboptions["fn_checkpoint"].getString() != "")
			command += " --checkpoint-file " + joboptions["fn_checkpoint"].getString();

		if (joboptions["do_store_deform"].getBoolean())
			command += " --save-deformations ";

		if (joboptions["do_preload"].getBoolean())
			command += " --preload-images";
	}
	else if (joboptions["do_reconstruct"].getBoolean())
	{
		command += " deformable-backprojection " + outputname;
		command += " --batch-size " + joboptions["backproject_batchsize"].getString();

		if (joboptions["fn_checkpoint"].getString() != "")
			command += " --checkpoint-file " + joboptions["fn_checkpoint"].getString();

		if (joboptions["do_preload"].getBoolean())
			command += " --preload-images";

		//if (joboptions["fn_mask"].getString() != "")
		//    command += " --mask-file " + joboptions["fn_mask"].getString();

		Node onode(outputname + "backprojection/map_half1.mrc", LABEL_DYNAMIGHT_HALFMAP);
		outputNodes.push_back(onode);
		Node onode2(outputname + "backprojection/map_half2.mrc", LABEL_DYNAMIGHT_HALFMAP);
		outputNodes.push_back(onode2);

	}

	if (joboptions["gpu_id"].getString() != "")
		command += " --gpu-id " + joboptions["gpu_id"].getString();

	// Other arguments for model_angelo
	command += " " + joboptions["other_args"].getString();
	commands.push_back(command);

	// Besides

	return prepareFinalCommand(outputname, commands, final_command, do_makedir, error_message, true);
}


void RelionJob::initialiseModelAngeloJob()
{
	hidden_name = ".gui_modelangelo";

	joboptions["fn_map"] = JobOption("B-factor sharpened map:", LABEL_MAP_CPIPE, 1, "", "MRC map files (*.mrc)",  "Provide a (RELION-postprocessed) B-factor sharpened map for model building");
	joboptions["p_seq"] = JobOption("FASTA sequence for proteins:", LABEL_SEQUENCE_CPIPE, 1, "", "FASTA sequence files (*.{fasta,txt})",  "Provide a FASTA file with sequences for all protein chains to be built in the map. You can leave this empty if you don't know the proteins that are there, and then run a HMMer search to identify the unknown proteins. ModelAngelo will build much better models when provided with a FASTA sequence file!");
	joboptions["d_seq"] = JobOption("FASTA sequence for DNA:", LABEL_SEQUENCE_CPIPE, 1, "", "FASTA sequence files (*.{fasta,txt})",  "Provide a FASTA file with sequences for all DNA chains to be built in the map.");
	joboptions["r_seq"] = JobOption("FASTA sequence for RNA:", LABEL_SEQUENCE_CPIPE, 1, "", "FASTA sequence files (*.{fasta,txt})",  "Provide a FASTA file with sequences for all RNA chains to be built in the map.");
	joboptions["fn_modelangelo_exe"] = JobOption("ModelAngelo executable:", std::string("relion_python_modelangelo"), "The modelangelo executable. By default, the relion_python_modelangelo will be used, which was installed inside conda with a typical relion install. Only change this if that version is giving you problems.");
	joboptions["gpu_id"] = JobOption("Which GPUs to use:", std::string("0"), "Provide a number for the GPU to be used (e.g. 0, 1 etc). Use comma-separated values to use multiple GPUs, e.g. 0,1,2");

	joboptions["do_hhmer"] = JobOption("Perform HMMer search?", false ,"If set to Yes, model-angelo will perform a HMM search using HHMer in the output directory of the model-angelo run (without sequence). You can continue an old run with this option switched on, and the model building step will be skipped if the output .cif exists. This way, you can try multiple HHMer runs.");
	joboptions["fn_lib"] = JobOption("Library with sequences for HMMer search:", LABEL_SEQUENCE_CPIPE, 1, "", "FASTA sequence files (*.{fasta,txt})", "FASTA file with library with all sequences for HMMer search. This is often an entire proteome.");
    joboptions["alphabet"] = JobOption("Alphabet for the HMMer search:", job_modelangelo_alphabet_options, 0, "Type of Alphabet for HMM searches.");
	joboptions["F1"] = JobOption("HMMSearch F1: ", 0.02, 1., 10., 0.1, "F1 parameter for HMMSearch, see their documentation at http://eddylab.org/software/hmmer/Userguide.pdf");
	joboptions["F2"] = JobOption("HMMSearch F2: ", 0.001, 1., 10., 0.1, "F2 parameter for HMMSearch, see their documentation at http://eddylab.org/software/hmmer/Userguide.pdf");
	joboptions["F3"] = JobOption("HMMSearch F3: ", 0.00001, 0., 10., 0.1, "F3 parameter for HMMSearch, see their documentation at http://eddylab.org/software/hmmer/Userguide.pdf");
	joboptions["E"] = JobOption("HMMSearch E: ", 10, 0., 100., 10, "E parameter for HMMSearch, see their documentation at http://eddylab.org/software/hmmer/Userguide.pdf");
}


bool RelionJob::getCommandsModelAngeloJob(std::string &outputname, std::vector<std::string> &commands,
		       std::string &final_command, bool do_makedir, int job_counter, std::string &error_message)
{
	commands.clear();
	initialisePipeline(outputname, job_counter);

	FileName outputmodel = outputname;
	outputmodel = (outputmodel.afterFirstOf("/")).beforeLastOf("/");
	outputmodel = outputname + outputmodel + ".cif";

	// Only run model building for new job or if output.cif is not there yet.
	if (!is_continue || !exists(outputmodel) )
	{
		// Run on a map
		Node node(joboptions["fn_map"].getString(), joboptions["fn_map"].node_type);
		inputNodes.push_back(node);

		std::string command = joboptions["fn_modelangelo_exe"].getString();
		if (joboptions["p_seq"].getString() != "" || joboptions["d_seq"].getString() != "" || joboptions["r_seq"].getString() != "" )
		{
			command += " build ";

			if (joboptions["p_seq"].getString() != "" )
			{
				// Run with a protein sequence file
				Node node2(joboptions["p_seq"].getString(), joboptions["p_seq"].node_type);
				inputNodes.push_back(node2);

				command += " -pf " + joboptions["p_seq"].getString();
			}
			if (joboptions["d_seq"].getString() != "" )
			{
				// Run with a DNA sequence file
				Node node2(joboptions["d_seq"].getString(), joboptions["d_seq"].node_type);
				inputNodes.push_back(node2);

				command += " -df " + joboptions["d_seq"].getString();
			}
			if (joboptions["r_seq"].getString() != "" )
			{
				// Run with a protein sequence file
				Node node2(joboptions["r_seq"].getString(), joboptions["r_seq"].node_type);
				inputNodes.push_back(node2);

				command += " -rf " + joboptions["r_seq"].getString();
			}
		}
		else
		{
			command += " build_no_seq ";
		}

		command += " -v " + joboptions["fn_map"].getString();
		command += " -o " + outputname;
		command += " -d " + joboptions["gpu_id"].getString();

		Node node3(outputmodel, LABEL_ATOMCOORDS_CPIPE);
		outputNodes.push_back(node3);

		// Other arguments for model_angelo
		command += " " + joboptions["other_args"].getString();
		commands.push_back(command);
	}

	// If no sequence was provided, but a library was provided, then also run an HMM search
	if (joboptions["do_hhmer"].getBoolean())
	{
		if (joboptions["fn_lib"].getString() == "")
		{
			error_message = "ERROR: you need to provide a library to perform the HMM search against.";
			return false;
		}

		std::string command2 = joboptions["fn_modelangelo_exe"].getString();

		command2 += " hmm_search ";
		command2 += " -i " + outputname;
		command2 += " -f " + joboptions["fn_lib"].getString();
		command2 += " -o " + outputname;
		command2 += " -a " + joboptions["alphabet"].getString();

		//HMMSearch parameters
		command2 += " --F1 " + joboptions["F1"].getString();
		command2 += " --F2 " + joboptions["F2"].getString();
		command2 += " --F3 " + joboptions["F3"].getString();
		command2 += " --E " + joboptions["E"].getString();

		// Other arguments for model_angelo
		command2 += " " + joboptions["other_args"].getString();
		commands.push_back(command2);
	}

	return prepareFinalCommand(outputname, commands, final_command, do_makedir, error_message, true);
}

void RelionJob::initialiseMotionrefineJob()
{
	hidden_name = ".gui_bayespolish";

	// I/O
	joboptions["fn_mic"] = JobOption("Micrographs (from MotionCorr):", LABEL_MICS_CPIPE, 1, "", "STAR files (*.star)", "The input STAR file with the micrograph (and their movie metadata) from a MotionCorr job.");
	joboptions["fn_data"] = JobOption("Particles (from Refine3D or CtfRefine):", LABEL_PARTS_CPIPE, 1, "", "STAR files (*.star)", "The input STAR file with the metadata of all particles.");
	joboptions["fn_post"] = JobOption("Postprocess STAR file:", LABEL_POSTPROCESS_CPIPE, 1, "", "STAR files (postprocess.star)", "The STAR file generated by a PostProcess job. \
The mask used for this postprocessing will be applied to the unfiltered half-maps and should encompass the entire complex. The resulting FSC curve will be used for weighting the different frequencies.");
	joboptions["do_float16"] = JobOption("Write output in float16?", true ,"If set to Yes, this program will write output images in float16 MRC format. This will save a factor of two in disk space compared to the default of writing in float32. Note that RELION and CCPEM will read float16 images, but other programs may not (yet) do so.");

	{
		const char *env = getenv("RELION_VIRTUAL_POLISH");
		joboptions["do_virtual"] = JobOption("Write virtual polished particles?", env == NULL || env[0] == '\0' || vcache::envTruthy(env), "If set to Yes, no polished particle images are written. Instead a small descriptor per micrograph records the motion tracks, the frame weights and the CTF, and the polished particles are recombined from the movies whenever a later job reads them, exactly as they would have been written. \
This saves the disk space of the polished stacks, but the movies (and their motion records) must be kept: deleting them makes the particles unreadable, and reading is slower than reading a stack until the particles are cached (Cache/virtual_particles in the project). Use relion_stack_create to write real stacks for other programs. The default can be set with the RELION_VIRTUAL_POLISH environment variable.");
		joboptions["do_ctf_multiply"] = JobOption("Premultiply with the CTF?", true, "If set to Yes, the polished particles are multiplied \
by their CTF in a window as large as the largest defocus needs (virtual particles: a window per particle), then cut to the particle box, \
so the signal the CTF spreads outside the particle box is kept. The program chooses the window; the extraction size and re-scaled size \
below override it.");
	}

	// Frame range
	joboptions["first_frame"] = JobOption("First movie frame: ", 1., 1., 10., 1, "First movie frame to take into account in motion fit and combination step");
	joboptions["last_frame"] = JobOption("Last movie frame: ", -1., 5., 50., 1, "Last movie frame to take into account in motion fit and combination step. Values equal to or smaller than 0 mean 'use all frames'.");

	joboptions["extract_size"] = JobOption("Extraction size (pix in unbinned movie):", -1, 64, 1024, 8, "Size of the extracted particles in the unbinned original movie(in pixels). This should be an even number.");
	joboptions["rescale"] = JobOption("Re-scaled size (pixels): ", -1, 64, 1024, 8, "The re-scaled value needs to be an even number.");

	// Parameter optimisation
	joboptions["do_param_optim"] = JobOption("Train optimal parameters?", false, "If set to Yes, then relion_motion_refine will estimate optimal parameter values for the three sigma values above on a subset of the data (determined by the minimum number of particles to be used below).");
	joboptions["eval_frac"] = JobOption("Fraction of Fourier pixels for testing: ", 0.5, 0, 1., 0.01, "This fraction of Fourier pixels (at higher resolution) will be used for evaluation of the parameters (test set), whereas the rest (at lower resolution) will be used for parameter estimation itself (work set).");
	joboptions["optim_min_part"] = JobOption("Use this many particles: ", 10000, 5000, 50000, 1000, "Use at least this many particles for the meta-parameter optimisation. The more particles the more expensive in time and computer memory the calculation becomes, but the better the results may get.");

	// motion_fit
	joboptions["do_polish"] = JobOption("Perform particle polishing?", true, "If set to Yes, then relion_motion_refine will be run to estimate per-particle motion-tracks using the parameters below, and polished particles will be generated.");
	joboptions["opt_params"] = JobOption("Optimised parameter file:", LABEL_POLISH_PARAMS, 1, "", "TXT files (*.txt)", "The output TXT file from a previous Bayesian polishing job in which the optimal parameters were determined.");
	joboptions["do_own_params"] = JobOption("OR use your own parameters?", false, "If set to Yes, then the field for the optimised parameter file will be ignored and the parameters specified below will be used instead.");
	joboptions["sigma_vel"] = JobOption("Sigma for velocity (A/dose): ", 0.2, 1., 10., 0.1, "Standard deviation for the velocity regularisation. Smaller values requires the tracks to be shorter.");
	joboptions["sigma_div"] = JobOption("Sigma for divergence (A): ", 5000, 0, 10000, 10000, "Standard deviation for the divergence of tracks across the micrograph. Smaller values requires the tracks to be spatially more uniform in a micrograph.");
	joboptions["sigma_acc"] = JobOption("Sigma for acceleration (A/dose): ", 2, -1, 7, 0.1, "Standard deviation for the acceleration regularisation. Smaller values requires the tracks to be straighter.");

	//combine_frames
	joboptions["minres"] = JobOption("Minimum resolution for B-factor fit (A): ", 20, 8, 40, 1, "The minimum spatial frequency (in Angstrom) used in the B-factor fit.");
	joboptions["maxres"] = JobOption("Maximum resolution for B-factor fit (A): ", -1, -1, 15, 1, "The maximum spatial frequency (in Angstrom) used in the B-factor fit. If a negative value is given, the maximum is determined from the input FSC curve.");
}

bool RelionJob::getCommandsMotionrefineJob(std::string &outputname, std::vector<std::string> &commands,
		std::string &final_command, bool do_makedir, int job_counter, std::string &error_message)
{
	commands.clear();
	initialisePipeline(outputname, job_counter);
	std::string command;

	if (joboptions["nr_mpi"].getNumber(error_message) > 1)
		command="`which relion_motion_refine_mpi`";
	else
		command="`which relion_motion_refine`";
	if (error_message != "") return false;

	if (joboptions["fn_data"].getString() == "")
	{
		error_message = "ERROR: empty field for input particle STAR file...";
		return false;
	}
	if (joboptions["fn_mic"].getString() == "")
	{
		error_message = "ERROR: empty field for input micrograph STAR file...";
		return false;
	}
	if (joboptions["fn_post"].getString() == "")
	{
		error_message = "ERROR: empty field for input PostProcess STAR file...";
		return false;
	}

	if (joboptions["do_param_optim"].getBoolean() && joboptions["do_polish"].getBoolean())
	{
		error_message = "ERROR: Choose either parameter training or polishing, not both.";
		return false;
	}

	if (!joboptions["do_param_optim"].getBoolean() && !joboptions["do_polish"].getBoolean())
	{
		error_message = "ERROR: nothing to do, choose either parameter training or polishing.";
		return false;
	}

	if ((joboptions["eval_frac"].getNumber(error_message) <= 0.1 || joboptions["eval_frac"].getNumber(error_message) > 0.9 )
			&& !joboptions["eval_frac"].isSchedulerVariable() )
	{
		error_message = "ERROR: the fraction of Fourier pixels used for evaluation should be between 0.1 and 0.9.";
		return false;
	}
	if (error_message != "") return false;

	Node node(joboptions["fn_data"].getString(), joboptions["fn_data"].node_type);
	inputNodes.push_back(node);

	Node node2(joboptions["fn_post"].getString(), joboptions["fn_post"].node_type);
	inputNodes.push_back(node);

	command += " --i " + joboptions["fn_data"].getString();
	command += " --f " + joboptions["fn_post"].getString();
	command += " --corr_mic " + joboptions["fn_mic"].getString();
	command += " --first_frame " + joboptions["first_frame"].getString();
	command += " --last_frame " + joboptions["last_frame"].getString();
	command += " --o " + outputname;

	if (joboptions["do_float16"].getBoolean())
	{
		command += " --float16 ";
	}

	if (joboptions["do_param_optim"].getBoolean())
	{

		label += ".train";

		// Estimate meta-parameters
		RFLOAT align_frac = 1.0 - joboptions["eval_frac"].getNumber(error_message);
		if (error_message != "") return false;
		command += " --min_p " + joboptions["optim_min_part"].getString();
		command += " --eval_frac " + joboptions["eval_frac"].getString();
		command += " --align_frac " + floatToString(align_frac);

		if (joboptions["sigma_acc"].getNumber(error_message) < 0)
		{
			command += " --params2 ";
		}
		else
		{
			command += " --params3 ";
		}
		if (error_message != "") return false;

		Node node5(outputname+"opt_params_all_groups.txt", LABEL_POLISH_PARAMS);
		outputNodes.push_back(node5);
	}
	else if (joboptions["do_polish"].getBoolean())
	{
		if (joboptions["do_own_params"].getBoolean())
		{
			// User-specified Parameters
			command += " --s_vel " + joboptions["sigma_vel"].getString();
			command += " --s_div " + joboptions["sigma_div"].getString();
			command += " --s_acc " + joboptions["sigma_acc"].getString();
		}
		else
		{
			if (joboptions["opt_params"].getString() == "")
			{
				error_message = "ERROR: Please specify an optimised parameter file OR choose 'use own paramaeters' and set three sigma values.";
				return false;
			}
			command += " --params_file " + joboptions["opt_params"].getString();
		}

		command += " --combine_frames";
		command += joboptions["do_virtual"].getBoolean() ? " --virtual" : " --no_virtual";
		if (joboptions["do_ctf_multiply"].getBoolean()) command += " --ctf_multiply";
		command += " --bfac_minfreq " + joboptions["minres"].getString();
		command += " --bfac_maxfreq " + joboptions["maxres"].getString();

		const int window = ROUND(joboptions["extract_size"].getNumber(error_message));
		if (error_message != "") return false;

		const int scale = ROUND(joboptions["rescale"].getNumber(error_message));
		if (error_message != "") return false;

		if (window * scale <= 0)
		{
			error_message = "ERROR: Please specify both the extraction box size and the downsampled size, or leave both the default (-1)";
			return false;
		}

		if (window > 0 && scale > 0)
		{
			if (window % 2 != 0)
			{
				error_message = "ERROR: The extraction box size must be an even number";
				return false;
			}
			command += " --window " + joboptions["extract_size"].getString();

			if (scale % 2 != 0)
			{
				error_message = "ERROR: The downsampled box size must be an even number.";
				return false;
			}

			if (scale > window)
			{
				error_message = "ERROR: The downsampled box size cannot be larger than the extraction size.";
				return false;
			}
			command += " --scale " + joboptions["rescale"].getString();
		}

		Node node6(outputname+"logfile.pdf", LABEL_POLISH_LOG);
		outputNodes.push_back(node6);

		Node node7(outputname+"shiny.star", LABEL_POLISH_PARTS);
		outputNodes.push_back(node7);
	}

	// If this is a continue job, then only process unfinished micrographs
	if (is_continue)
		command += " --only_do_unfinished ";

	// Running stuff
	command += " --j " + joboptions["nr_threads"].getString();

	// Other arguments for extraction
	command += " " + joboptions["other_args"].getString();
	commands.push_back(command);

	return prepareFinalCommand(outputname, commands, final_command, do_makedir, error_message);
}

void RelionJob::initialiseCtfrefineJob()
{
	hidden_name = ".gui_ctfrefine";

	// I/O
	joboptions["fn_data"] = JobOption("Particles (from Refine3D):", LABEL_PARTS_CPIPE, 1, "", "STAR files (*.star)", "The input STAR file with the metadata of all particles.");
	joboptions["fn_post"] = JobOption("Postprocess STAR file:", LABEL_POSTPROCESS_CPIPE, 1, "", "STAR files (postprocess.star)", "The STAR file generated by a PostProcess job. \
The mask used for this postprocessing will be applied to the unfiltered half-maps and should encompass the entire complex. The resulting FSC curve will be used for weighting the different frequencies. \n \n Note that for helices it is common practice to use a mask only encompassing the central 30% or so of the box. \
This gives higher resolution estimates, as it disregards ill-defined regions near the box edges. However, for ctf_refine it is better to use a mask encompassing (almost) the entire box, as otherwise there may not be enough signal.");

	joboptions["minres"] = JobOption("Minimum resolution for fits (A): ", 30, 8, 40, 1, "The minimum spatial frequency (in Angstrom) used in the beamtilt fit.");

	// Defocus fit
	joboptions["do_ctf"] = JobOption("Perform CTF parameter fitting?", true, "If set to Yes, then relion_ctf_refine will be used to estimate the selected parameters below.");
	joboptions["do_defocus"] = JobOption("Fit defocus?", job_ctffit_options, 0, "If set to per-particle or per-micrograph, then relion_ctf_refine will estimate defocus values.");
	joboptions["do_astig"] = JobOption("Fit astigmatism?", job_ctffit_options, 0, "If set to per-particle or per-micrograph, then relion_ctf_refine will estimate astigmatism.");
	joboptions["do_bfactor"] = JobOption("Fit B-factor?", job_ctffit_options, 0, "If set to per-particle or per-micrograph, then relion_ctf_refine will estimate B-factors that describe the signal falloff.");
	joboptions["do_phase"] = JobOption("Fit phase-shift?", job_ctffit_options, 0, "If set to per-particle or per-micrograph, then relion_ctf_refine will estimate (VPP?) phase shift values.");

	// aberrations
	joboptions["do_aniso_mag"] = JobOption("Estimate (anisotropic) magnification?", false, "If set to Yes, then relion_ctf_refine will also estimate the (anisotropic) magnification per optics group. \
This option cannot be done simultaneously with higher-order aberration estimation. It's probably best to estimate the one that is most off first, and the other one second. It might be worth repeating the estimation if both are off.");

	joboptions["do_tilt"] = JobOption("Estimate beamtilt?", false, "If set to Yes, then relion_ctf_refine will also estimate the beamtilt per optics group. This option is only recommended for data sets that extend beyond 4.5 Angstrom resolution.");
	joboptions["do_trefoil"] = JobOption("Also estimate trefoil?", false, "If set to Yes, then relion_ctf_refine will also estimate the trefoil (3-fold astigmatism) per optics group. This option is only recommended for data sets that extend beyond 3.5 Angstrom resolution.");

	joboptions["do_4thorder"] = JobOption("Estimate 4th order aberrations?", false, "If set to Yes, then relion_ctf_refine will also estimate the Cs and the tetrafoil (4-fold astigmatism) per optics group. This option is only recommended for data sets that extend beyond 3 Angstrom resolution.");
}



bool RelionJob::getCommandsCtfrefineJob(std::string &outputname, std::vector<std::string> &commands,
		std::string &final_command, bool do_makedir, int job_counter, std::string &error_message)
{
	commands.clear();
	initialisePipeline(outputname, job_counter);
	std::string command;


	if (joboptions["nr_mpi"].getNumber(error_message) > 1)
		command="`which relion_ctf_refine_mpi`";
	else
		command="`which relion_ctf_refine`";
	if (error_message != "") return false;

	if (joboptions["fn_data"].getString() == "")
	{
		error_message = "ERROR: empty field for input particle STAR file...";
		return false;
	}
	if (joboptions["fn_post"].getString() == "")
	{
		error_message = "ERROR: empty field for input PostProcess STAR file...";
		return false;
	}

	if (!joboptions["do_aniso_mag"].getBoolean() &&
	    !joboptions["do_ctf"].getBoolean() &&
	    !joboptions["do_tilt"].getBoolean() &&
	    !joboptions["do_4thorder"].getBoolean())
	{
		error_message = "ERROR: you haven't selected to fit anything...";
		return false;
	}

	if (!joboptions["do_aniso_mag"].getBoolean() && joboptions["do_ctf"].getBoolean() &&
	    joboptions["do_defocus"].getString() == job_ctffit_options[0] &&
	    joboptions["do_astig"].getString() == job_ctffit_options[0] &&
	    joboptions["do_bfactor"].getString() == job_ctffit_options[0] &&
	    joboptions["do_phase"].getString() == job_ctffit_options[0])
	{
		error_message = "ERROR: you did not select any CTF parameter to fit. Either switch off CTF parameter fitting, or select one to fit.";
		return false;
	}

	Node node(joboptions["fn_data"].getString(), joboptions["fn_data"].node_type);
	inputNodes.push_back(node);

	Node node2(joboptions["fn_post"].getString(), joboptions["fn_post"].node_type);
	inputNodes.push_back(node);

	Node node6(outputname+"logfile.pdf", LABEL_CTFREFINE_LOG);
	outputNodes.push_back(node6);

	command += " --i " + joboptions["fn_data"].getString();
	command += " --f " + joboptions["fn_post"].getString();
	command += " --o " + outputname;

	// Always either do anisotropic magnification, or CTF,tilt-odd,even
	if (joboptions["do_aniso_mag"].getBoolean())
	{
		label += ".anisomag";

		command += " --fit_aniso";
		command += " --kmin_mag " + joboptions["minres"].getString();

		Node node5(outputname+"particles_ctf_refine.star", LABEL_CTFREFINE_ANISOPARTS);
		outputNodes.push_back(node5);

	}
	else
	{
		Node node5(outputname+"particles_ctf_refine.star", LABEL_CTFREFINE_REFINEPARTS);
		outputNodes.push_back(node5);

		if (joboptions["do_ctf"].getBoolean())
		{
			command += " --fit_defocus --kmin_defocus " + joboptions["minres"].getString();
			std::string fit_options = "";

			fit_options += JobOption::getCtfFitString(joboptions["do_phase"].getString());
			fit_options += JobOption::getCtfFitString(joboptions["do_defocus"].getString());
			fit_options += JobOption::getCtfFitString(joboptions["do_astig"].getString());
			fit_options += "f"; // always have Cs refinement switched off
			fit_options += JobOption::getCtfFitString(joboptions["do_bfactor"].getString());

			if (fit_options.size() != 5)
			{
				error_message = "Wrong CTF fitting options";
				return false;
			}

			command += " --fit_mode " + fit_options;
		}

		// do not allow anisotropic magnification to be done simultaneously with higher-order aberrations
		if (joboptions["do_tilt"].getBoolean())
		{
			command += " --fit_beamtilt";
			command += " --kmin_tilt " + joboptions["minres"].getString();

			if (joboptions["do_trefoil"].getBoolean())
			{
				command += " --odd_aberr_max_n 3";
			}
		}

		if (joboptions["do_4thorder"].getBoolean())
		{
			command += " --fit_aberr";
		}
	}

	// If this is a continue job, then only process unfinished micrographs
	if (is_continue)
	{
		command += " --only_do_unfinished ";
	}

	// Running stuff
	command += " --j " + joboptions["nr_threads"].getString();

	// Other arguments for extraction
	command += " " + joboptions["other_args"].getString();
	commands.push_back(command);

	return prepareFinalCommand(outputname, commands, final_command, do_makedir, error_message);
}


void RelionJob::initialiseExternalJob()
{
	hidden_name = ".gui_external";

	// I/O
	joboptions["fn_exe"] = JobOption("External executable:", "", "", ".", "Location of the script that will launch the external program. This script should write all its output in the directory specified with --o. Also, it should write in that same directory a file called RELION_JOB_EXIT_SUCCESS upon successful exit, and RELION_JOB_EXIT_FAILURE upon failure.");

	// Optional input nodes
	joboptions["in_mov"] = JobOption("Input movies: ", LABEL_MOVIES_CPIPE, 1, "", "movie STAR file (*.star)", "Input movies. This will be passed with a --in_movies argument to the executable.");
	joboptions["in_mic"] = JobOption("Input micrographs: ", LABEL_MICS_CPIPE, 1, "", "micrographs STAR file (*.star)", "Input micrographs. This will be passed with a --in_mics argument to the executable.");
	joboptions["in_part"] = JobOption("Input particles: ", LABEL_PARTS_CPIPE, 1, "", "particles STAR file (*.star)", "Input particles. This will be passed with a --in_parts argument to the executable.");
	joboptions["in_coords"] = JobOption("Input coordinates: ", LABEL_COORDS_CPIPE, 1, "", "STAR files (coords_suffix*.star)", "Input coordinates. This will be passed with a --in_coords argument to the executable.");
	joboptions["in_3dref"] = JobOption("Input 3D reference: ", LABEL_MAP_CPIPE, 1, "", "MRC files (*.mrc)", "Input 3D reference map. This will be passed with a --in_3dref argument to the executable.");
	joboptions["in_mask"] = JobOption("Input 3D mask: ", LABEL_MASK_CPIPE, 1, "", "MRC files (*.mrc)", "Input 3D mask. This will be passed with a --in_mask argument to the executable.");

	// Optional parameters
	joboptions["param1_label"] = JobOption("Param1 - label:", std::string(""), "Define label and value for optional parameters to the script. These will be passed as an argument --label value");
	joboptions["param1_value"] = JobOption("Param1 - value:" , std::string(""), "Define label and value for optional parameters to the script. These will be passed as an argument --label value");
	joboptions["param2_label"] = JobOption("Param2 - label:", std::string(""), "Define label and value for optional parameters to the script. These will be passed as an argument --label value");
	joboptions["param2_value"] = JobOption("Param2 - value:" , std::string(""), "Define label and value for optional parameters to the script. These will be passed as an argument --label value");
	joboptions["param3_label"] = JobOption("Param3 - label:", std::string(""), "Define label and value for optional parameters to the script. These will be passed as an argument --label value");
	joboptions["param3_value"] = JobOption("Param3 - value:" , std::string(""), "Define label and value for optional parameters to the script. These will be passed as an argument --label value");
	joboptions["param4_label"] = JobOption("Param4 - label:", std::string(""), "Define label and value for optional parameters to the script. These will be passed as an argument --label value");
	joboptions["param4_value"] = JobOption("Param4 - value:" , std::string(""), "Define label and value for optional parameters to the script. These will be passed as an argument --label value");
	joboptions["param5_label"] = JobOption("Param5 - label:", std::string(""), "Define label and value for optional parameters to the script. These will be passed as an argument --label value");
	joboptions["param5_value"] = JobOption("Param5 - value:" , std::string(""), "Define label and value for optional parameters to the script. These will be passed as an argument --label value");
	joboptions["param6_label"] = JobOption("Param6 - label:", std::string(""), "Define label and value for optional parameters to the script. These will be passed as an argument --label value");
	joboptions["param6_value"] = JobOption("Param6 - value:" , std::string(""), "Define label and value for optional parameters to the script. These will be passed as an argument --label value");
	joboptions["param7_label"] = JobOption("Param7 - label:", std::string(""), "Define label and value for optional parameters to the script. These will be passed as an argument --label value");
	joboptions["param7_value"] = JobOption("Param7 - value:" , std::string(""), "Define label and value for optional parameters to the script. These will be passed as an argument --label value");
	joboptions["param8_label"] = JobOption("Param8 - label:", std::string(""), "Define label and value for optional parameters to the script. These will be passed as an argument --label value");
	joboptions["param8_value"] = JobOption("Param8 - value:" , std::string(""), "Define label and value for optional parameters to the script. These will be passed as an argument --label value");
	joboptions["param9_label"] = JobOption("Param9 - label:", std::string(""), "Define label and value for optional parameters to the script. These will be passed as an argument --label value");
	joboptions["param9_value"] = JobOption("Param9 - value:" , std::string(""), "Define label and value for optional parameters to the script. These will be passed as an argument --label value");
	joboptions["param10_label"] = JobOption("Param10 - label:", std::string(""), "Define label and value for optional parameters to the script. These will be passed as an argument --label value");
	joboptions["param10_value"] = JobOption("Param10 - value:" , std::string(""), "Define label and value for optional parameters to the script. These will be passed as an argument --label value");
}

bool RelionJob::getCommandsExternalJob(std::string &outputname, std::vector<std::string> &commands,
		std::string &final_command, bool do_makedir, int job_counter, std::string &error_message)
{
	commands.clear();
	initialisePipeline(outputname, job_counter);
	std::string command;

	if (joboptions["fn_exe"].getString() == "")
	{
		error_message = "ERROR: empty field for the external executable script...";
		return false;
	}

	command=joboptions["fn_exe"].getString();
	command += " --o " + outputname;

	// Optional input nodes
	if (joboptions["in_mov"].getString() != "")
	{
		Node node(joboptions["in_mov"].getString(), joboptions["in_mov"].node_type);
		inputNodes.push_back(node);
		command += " --in_movies " + joboptions["in_mov"].getString();
	}
	if (joboptions["in_mic"].getString() != "")
	{
		Node node(joboptions["in_mic"].getString(), joboptions["in_mic"].node_type);
		inputNodes.push_back(node);
		command += " --in_mics " + joboptions["in_mic"].getString();
	}
	if (joboptions["in_part"].getString() != "")
	{
		Node node(joboptions["in_part"].getString(), joboptions["in_part"].node_type);
		inputNodes.push_back(node);
		command += " --in_parts " + joboptions["in_part"].getString();
	}
	if (joboptions["in_coords"].getString() != "")
	{
		Node node(joboptions["in_coords"].getString(), joboptions["in_coords"].node_type);
		inputNodes.push_back(node);
		command += " --in_coords " + joboptions["in_coords"].getString();
	}
	if (joboptions["in_3dref"].getString() != "")
	{
		Node node(joboptions["in_3dref"].getString(), joboptions["in_3dref"].node_type);
		inputNodes.push_back(node);
		command += " --in_3dref " + joboptions["in_3dref"].getString();
	}
	if (joboptions["in_mask"].getString() != "")
	{
		Node node(joboptions["in_mask"].getString(), joboptions["in_mask"].node_type);
		inputNodes.push_back(node);
		command += " --in_mask " + joboptions["in_mask"].getString();
	}

	// Optional arguments
	if (joboptions["param1_label"].getString() != "")
	{
		command += " --" + joboptions["param1_label"].getString() + " " + joboptions["param1_value"].getString();
	}
	if (joboptions["param2_label"].getString() != "")
	{
		command += " --" + joboptions["param2_label"].getString() + " " + joboptions["param2_value"].getString();
	}
	if (joboptions["param3_label"].getString() != "")
	{
		command += " --" + joboptions["param3_label"].getString() + " " + joboptions["param3_value"].getString();
	}
	if (joboptions["param4_label"].getString() != "")
	{
		command += " --" + joboptions["param4_label"].getString() + " " + joboptions["param4_value"].getString();
	}
	if (joboptions["param5_label"].getString() != "")
	{
		command += " --" + joboptions["param5_label"].getString() + " " + joboptions["param5_value"].getString();
	}
	if (joboptions["param6_label"].getString() != "")
	{
		command += " --" + joboptions["param6_label"].getString() + " " + joboptions["param6_value"].getString();
	}
	if (joboptions["param7_label"].getString() != "")
	{
		command += " --" + joboptions["param7_label"].getString() + " " + joboptions["param7_value"].getString();
	}
	if (joboptions["param8_label"].getString() != "")
	{
		command += " --" + joboptions["param8_label"].getString() + " " + joboptions["param8_value"].getString();
	}
	if (joboptions["param9_label"].getString() != "")
	{
		command += " --" + joboptions["param9_label"].getString() + " " + joboptions["param9_value"].getString();
	}
	if (joboptions["param10_label"].getString() != "")
	{
		command += " --" + joboptions["param10_label"].getString() + " " + joboptions["param10_value"].getString();
	}

	// Running stuff
	command += " --j " + joboptions["nr_threads"].getString();

	// Other arguments for extraction
	command += " " + joboptions["other_args"].getString();
	commands.push_back(command);

	return prepareFinalCommand(outputname, commands, final_command, do_makedir, error_message);
}

void RelionJob::addTomoInputOptions(bool has_tomograms, bool has_particles,
		bool has_trajectories, bool has_manifolds)
{
	joboptions["in_optimisation"] = JobOption("Input optimisation set: ", LABEL_TOMO_OPTSET_CPIPE, 1, "", "Optimisation set STAR file (*optimisation_set.star)", "Input optimisation set. This will be passed with a --i argument to the executable. If any inidividual components of the optimisation set are specified below, then they will override the components in this optimisation set.");

    // Optional input nodes
	joboptions["use_direct_entries"] = JobOption("OR: use direct entries?", false, "If set to to true, the optimisation set will be ignored and the direct entries below will be used instead.");
    if (has_particles) joboptions["in_particles"] = JobOption("Input particle set: ", LABEL_PARTS_CPIPE, 1, "", "Particle STAR file (*.star)", "Input particle set.");
	if (has_tomograms) joboptions["in_tomograms"] = JobOption("Input tomogram set: ", LABEL_TOMOGRAMS_CPIPE, 1, "", "Tomogram set STAR file (*.star)", "Input tomogram set STAR file. This file gets generated during Tomogram Reconstruction, and updated during Tomogram Frame Alignment or Tomogram CTF Refinement.");
    if (has_trajectories) joboptions["in_trajectories"] = JobOption("Input trajectory set: ", LABEL_TRAJECTORIES_CPIPE, 1, "", "Trajectory set STAR file (*.star)", "Input trajectory set. Leave empty if no particle motion tracks have been estimated during tomogram frame alignment.");
	if (has_manifolds) joboptions["in_manifolds"] = JobOption("Input manifold set: ", LABEL_MANIFOLDS_CPIPE, 1, "", "Manifold set STAR file (*.star)", "Input manifold set. Leave empty if no manifolds have been defined.");
}

std::string RelionJob::getTomoInputCommmand(bool is_for_refine, std::string &command, int has_tomograms, int has_particles,
		int has_trajectories, int has_manifolds)
{
	std::string error_message = "";

	if (!joboptions["use_direct_entries"].getBoolean())
    {
        if (joboptions["in_optimisation"].getString() == "")
        {
            error_message = "ERROR: no optimisation_set is provided, while you are also not using the direct input entries on the GUI.";
            return error_message;
        }
        else
        {
            Node node(joboptions["in_optimisation"].getString(), joboptions["in_optimisation"].node_type);
            inputNodes.push_back(node);
            if (is_for_refine)
                command += " --ios " + joboptions["in_optimisation"].getString();
            else
                command += " --i " + joboptions["in_optimisation"].getString();
        }

    }
    else
	{
        if (joboptions["in_optimisation"].getString() != "")
        {
            error_message = "ERROR: you have indicated to use direct input entries, but the entry for the optimisation set is not empty.";
            return error_message;
        }

        // Check all other necessary files are present
        if (has_tomograms == HAS_COMPULSORY && joboptions["in_tomograms"].getString() == "")
        {
            error_message = "ERROR: no tomogram set is specified (either by the optimisation_set or the direct entry)";
            return error_message;
        }
        if (has_particles == HAS_COMPULSORY && joboptions["in_particles"].getString() == "")
        {
            error_message = "ERROR: no particle set is specified (either by the optimisation_set or the direct entry)";
            return error_message;
        }
        if (has_trajectories == HAS_COMPULSORY && joboptions["in_trajectories"].getString() == "")
        {
            error_message = "ERROR: no trajectory set is specified (either by the optimisation_set or the direct entry)";
            return error_message;
        }
        if (has_manifolds == HAS_COMPULSORY && joboptions["in_manifolds"].getString() == "")
        {
            error_message = "ERROR: no manifold set is specified (either by the optimisation_set or the direct entry)";
            return error_message;
        }

        if (is_for_refine)
        {
            Node node(joboptions["in_particles"].getString(), joboptions["in_particles"].node_type);
            inputNodes.push_back(node);
            command += " --i " + joboptions["in_particles"].getString();

            if (joboptions["in_tomograms"].getString() != "")
            {
                Node node2(joboptions["in_tomograms"].getString(), joboptions["in_tomograms"].node_type);
                inputNodes.push_back(node2);
                command += " --tomograms " + joboptions["in_tomograms"].getString();
            }

            if (joboptions["in_trajectories"].getString() != "")
            {
                Node node3(joboptions["in_trajectories"].getString(), joboptions["in_trajectories"].node_type);
                inputNodes.push_back(node3);
                command += " --trajectories " + joboptions["in_trajectories"].getString();
            }

        }
        else
        {
            if (has_particles != HAS_NOT && joboptions["in_particles"].getString() != "")
            {
                Node node(joboptions["in_particles"].getString(), joboptions["in_particles"].node_type);
                inputNodes.push_back(node);
                command += " --p " + joboptions["in_particles"].getString();
            }
            if (has_tomograms != HAS_NOT && joboptions["in_tomograms"].getString() != "")
            {
                Node node(joboptions["in_tomograms"].getString(), joboptions["in_tomograms"].node_type);
                inputNodes.push_back(node);
                command += " --t " + joboptions["in_tomograms"].getString();
            }
            if (has_trajectories != HAS_NOT && joboptions["in_trajectories"].getString() != "")
            {
                Node node(joboptions["in_trajectories"].getString(), joboptions["in_trajectories"].node_type);
                inputNodes.push_back(node);
                command += " --mot " + joboptions["in_trajectories"].getString();
            }
            if (has_manifolds != HAS_NOT && joboptions["in_manifolds"].getString() != "")
            {
                Node node(joboptions["in_manifolds"].getString(), joboptions["in_manifolds"].node_type);
                inputNodes.push_back(node);
                command += " --man " + joboptions["in_manifolds"].getString();
            }

        }
    }

	return error_message;
}

void RelionJob::initialiseTomoImportJob()
{
	hidden_name = ".gui_tomo_import";

	joboptions["angpix"] = JobOption("Pixel size (Angstrom):", 0.675, 0.5, 10.0, 0.1, "Pixel size in Angstroms. ");
	joboptions["kV"] = JobOption("Voltage (kV):", 300, 80, 300, 10, "Voltage the microscope was operated on (in kV; default=300).");
	joboptions["Cs"] = JobOption("Spherical aberration (mm):", 2.7, 0.01, 4, 0.1 , "Spherical aberration of the microscope used to collect these images (in mm). Typical values are 2.7 (FEI Titan & Talos, most JEOL CRYO-ARM), 2.0 (FEI Polara), 1.4 (some JEOL CRYO-ARM) and 0.01 (microscopes with a Cs corrector).");
	joboptions["Q0"] = JobOption("Amplitude contrast:", 0.1, 0.05, 1, 0.01, "Fraction of amplitude contrast (default=0.1). Often values around 10% work better than theoretically more accurate lower values. ");
	joboptions["dose_rate"] = JobOption("Dose rate per tilt-image:", 3, 0, 20, 1, "Electron dose (in e/A^2) per image in the tilt series. If the option below is set to true, then you can provide the dose rate per movie frame here.");
	joboptions["dose_is_per_movie_frame"] = JobOption("Is dose rate per movie frame?", false, "If set to true, the dose rate above is taken per movie frame, otherwise the dose rate is assumed to be per tilt image.");

	joboptions["movie_files"] = JobOption("Tilt image files:", (std::string)"frames/*.mrc","File pattern matching all tilt image files. These can be multi-frame micrographs or single 2D images.");
	joboptions["mdoc_files"] = JobOption("mdoc files:", (std::string)"mdoc/*.mdoc","File pattern pointing to the mdoc files.");
	joboptions["prefix"] = JobOption("Prefix:", (std::string)"","Optional prefix added to avoid tilt-series name collisions when dealing with multiple datasets.");
	joboptions["optics_group_name"] = JobOption("Optics group name:", (std::string)"", "All imported tomograms will have this optics group. When left empty, each tomogram will be its own optics group, with the tomogram name as the optics group name");

    joboptions["tilt_axis_angle"] = JobOption("Tilt axis angle (deg):", 85.0, 0.0, 180.0, 1.0 , "Nominal value for the tilt-axis rotation angle (positive is CCW from Y)");
	joboptions["mtf_file"] = JobOption("MTF file:", (std::string)"","MTF file for the detector");
	joboptions["flip_tiltseries_hand"] = JobOption("Invert defocus handedness?", true, "Specify Yes to flip the handedness of the defocus geometry (default = Yes (value -1 in the STAR file), the same as the tutorial dataset: EMPIAR-10164)");
	joboptions["images_are_motion_corrected"] = JobOption("Movies already motion corrected?", false, "Select Yes if your input images in 'Tilt image movie files' have already been motion corrected and/or are summed single frame images. Make sure the image file names match the corresponding image file names under SubFramePath in the mdoc files");

    joboptions["do_coords"] = JobOption("Or Import coordinates instead?", false, "Set this to Yes for importing particle coordinates.");
    joboptions["in_coords"] = JobOption("Input coordinates: ", "", "Input file (*.star)", ".", "You can provide a 2-column STAR file (with columns rlnTomoName and  rlnTomoImportParticleFile for the tomogram names and their corrsesponding particle coordinate files, OR you can provide a linux wildcard to all the particle coordinate files. \n \n \
 The coordinate files can be in RELION STAR format, or in ASCII text files. Input STAR file should contain either rlnCoordinateX/Y/Z columns with non-centered coordinates in pixels of the tilt series, or rlnCenteredCoordinateX/Y/ZAngst column with coordinates in Angstroms from the center of the tomograms). \n \n \
 ASCII files may contain headers, but all lines where the first 3 columns contain numbers will be interpreted as data lines. The first 3 columns are assumed to be X, Y and Z coordinates. If 6 columns are present, columns 4,5 and 6 are assumed to be the rlnTomoSubtomogramRot/Tilt/Psi. \n \n  \
 For text files, the options below are used to indicate whether the coordinates are relative to the centre of the tomogram (in which case they need to be provided in Angstroms, or converted thereto using a pixel size). Or if the coordinates are decentered, they need to be provided in pixels of the tilt series, possibly using a multiplicative scaling factor.");
    joboptions["remove_substring"] = JobOption("Remove substring from filenames: ", (std::string)"", "If specified, this substring is removed from the coordinate filenames to get the tomogram names");
    joboptions["remove_substring2"] = JobOption("Second substring to remove: ", (std::string)"", "If specified, this substring is removed from the coordinate filenames to get the tomogram names");
	joboptions["is_center"] = JobOption("Text files contain centered coordinates?", false, "Specify Yes if coordinates in the input text files are relative to the center of the tomogram. ");
    joboptions["scale_factor"] = JobOption("Multiply coords in text files with:", 1, 0, 20, 1, "As also mentioned above, centered coordinates should be in Angstroms, decentered coordinates should be in pixels of the (motion-corrected) tilt series. If they are not, multiply them with this factor to convert them.");
    joboptions["add_factor"] = JobOption("Add this to coords in text files:", 0, -10, 10, 1, "After conversion of coordinates in text files to centered coordinates in Angstroms, or decentered coordinates in pixels of the tilt series, add this factor the coordinate values.");

}

bool RelionJob::getCommandsTomoImportJob(std::string &outputname, std::vector<std::string> &commands,
		 std::string &final_command, bool do_makedir, int job_counter, std::string &error_message)
{
	commands.clear();
	initialisePipeline(outputname, job_counter);
	std::string command;

    if (joboptions["do_coords"].getBoolean())
    {

        command = "relion_tomo_import_coordinates ";
        command += " --i \"" + joboptions["in_coords"].getString() + "\"";
        command += " --o " + outputname;
        if (joboptions["remove_substring"].getString() != "")
            command += " --remove_substring " + joboptions["remove_substring"].getString();
        if (joboptions["remove_substring2"].getString() != "")
            command += " --remove_substring2 " + joboptions["remove_substring2"].getString();
        if (joboptions["is_center"].getBoolean())
            command += " --centered ";
        command += " --scale_factor " + joboptions["scale_factor"].getString();
        command += " --add_factor " + joboptions["add_factor"].getString();

        Node node(outputname + "particles.star", LABEL_IMPORT_TOMO_COORDS);
        outputNodes.push_back(node);

    }
    else
    {

        command = "relion_python_tomo_import SerialEM ";
        command += " --tilt-image-movie-pattern \"" + joboptions["movie_files"].getString() + "\"";
        command += " --mdoc-file-pattern \"" + joboptions["mdoc_files"].getString() + "\"";
        command += " --nominal-tilt-axis-angle " + joboptions["tilt_axis_angle"].getString();
        command += " --nominal-pixel-size " + joboptions["angpix"].getString();
        command += " --voltage " + joboptions["kV"].getString();
        command += " --spherical-aberration " + joboptions["Cs"].getString();
        command += " --amplitude-contrast " + joboptions["Q0"].getString();
        command += " --tilt-image-movie-pattern \"" + joboptions["movie_files"].getString() + "\"";
        command += " --optics-group-name \"" + joboptions["optics_group_name"].getString() + "\"";

        if (joboptions["dose_is_per_movie_frame"].getBoolean())
            command += " --dose-per-movie-frame " + joboptions["dose_rate"].getString();
        else
            command += " --dose-per-tilt-image " + joboptions["dose_rate"].getString();
        if (joboptions["prefix"].getString() != "")
            command += " --prefix " + joboptions["prefix"].getString();
        if (joboptions["mtf_file"].getString() != "")
            command += " --mtf-file " + joboptions["mtf_file"].getString();
        if (joboptions["flip_tiltseries_hand"].getBoolean())
            command += " --invert-defocus-handedness ";
        if (joboptions["images_are_motion_corrected"].getBoolean())
            command += " --images-are-motion-corrected ";

        command += " --output-directory " + outputname;

        Node node(outputname + "tilt_series.star", LABEL_IMPORT_TOMOGRAMS);
        outputNodes.push_back(node);

    }

	// Other arguments for extraction
	command += " " + joboptions["other_args"].getString();
	commands.push_back(command);

	return prepareFinalCommand(outputname, commands, final_command, do_makedir, error_message);
}

void RelionJob::initialiseTomoAlignTiltSeriesJob()
{
	hidden_name = ".gui_tomo_align_tiltseries";

    joboptions["in_tiltseries"] = JobOption("Input tilt series:", LABEL_TOMOGRAMS_CPIPE, 1, "", "STAR files (*.star)",  "Input global tilt series star file.");
    joboptions["tomogram_thickness"] = JobOption("Estimated tomogram thickness (nm):", 300, 50, 500, 10, "Estimated tomogram thickness (in nm) to be used for projection matching in AreTomo2 and for patch tracking in IMOD");

    char *default_location = getenv ("RELION_BATCHTOMO_EXECUTABLE");
    char default_batchtomo[] = DEFAULTBATCHTOMOLOCATION;
    if (default_location == NULL)
    {
        default_location = default_batchtomo;
    }
    joboptions["fn_batchtomo_exe"] = JobOption("Batchruntomo executable:", std::string(default_location), "*", ".", "Location of the batchruntomo executable from IMOD. You can control the default of this field by setting environment variable RELION_BATCHTOMO_EXECUTABLE, or by editing the first few lines in src/gui_jobwindow.h and recompile the code.");

    joboptions["do_aretomo2"] = JobOption("Use AreTomo2?", false, "Set to Yes to perform tilt series alignment using Shawn Zheng's AreTomo2.");

    default_location = getenv ("RELION_ARETOMO_EXECUTABLE");
    char default_aretomo[] = DEFAULTARETOMOLOCATION;
    if (default_location == NULL)
    {
        default_location = default_aretomo;
    }
    joboptions["fn_aretomo_exe"] = JobOption("AreTomo2 executable:", std::string(default_location), "*", ".", "Location of the AreTomo2 executable. You can control the default of this field by setting environment variable RELION_ARETOMO_EXECUTABLE, or by editing the first few lines in src/gui_jobwindow.h and recompile the code.");

    joboptions["do_imod_fiducials"] = JobOption("Use IMOD's fiducial based alignment?", false, "Set to Yes to perform tilt series alignment using fiducials in IMOD.");
	joboptions["fiducial_diameter"] = JobOption("Fiducial diameter (nm): ", 10, 1, 20, 1, "The diameter of the fiducials (in nm)");

	joboptions["do_imod_patchtrack"] = JobOption("Use IMOD's patch-tracking for alignment?", false, "Set to Yes to perform tilt series alignment using patch-tracking in IMOD.");
    joboptions["patch_size"] = JobOption("Patch size (in nm): ", 100, 1, 500, 1, "The size of the patches in nanometer.");
	joboptions["patch_overlap"] = JobOption("Patch overlap (%): ", 50, 0, 100, 10, "The overlap (0-100%) between the patches.");

    joboptions["do_aretomo_ctf"] = JobOption("Also do CTF estimation? ", false, "If set to Yes, AreTomo2 will also perform CTF estimation and any CTF information that was already present in the input STAR files will be overwritten. Note that when using this option, it is no longer necessary to run a CTF estimation job");
    joboptions["do_aretomo_phaseshift"] = JobOption("Also estimate phase shift? ", false, "If set to Yes, AreTomo2 will also perform estimation of the phase shift (due to a phase plate) during CTF estimation.");
    joboptions["do_aretomo_tiltcorrect"] = JobOption("Correct Tilt Angle Offset?", false, "Specify Yes to correct the tilt angle offset in the tomogram (applies the AreTomo -TiltCor option). This is useful for correcting slanting in tomograms which can arise due to sample mounting or milling angle. This can be useful for in situ data.");
    joboptions["aretomo_tiltcorrect_angle"] = JobOption("Tilt Angle Offset:", 999 , -50, 50, 5, "The tilt angle (in degrees) to be offset. If set to a value larger than 180, AreTomo will search for the optimal value itself, otherwise the value specified here will be used.");


    joboptions["do_aretomo_reconstruct"] = JobOption("Reconstruct tomograms? ", false, "If set to Yes, AreTomo2 will also perform tomogram reconstruction (the default is to use weighted backprojection, but you can use SART by providing the additional argument --aretomo_sart.");
    joboptions["do_skip_aretomo_align"] = JobOption("Skip alignment and only reconstruct?", false, "If set to Yes, AreTomo2 alignment (and CTF estimation) will be skipped, and only tomogram reconstruction will be performed. For this to work, tilt series alignment parameters need to be present in the input tiltseries STAR file. This allows AreTomo2 reconstructions from IMOD alignments.");
    joboptions["aretomo_VolZ"] = JobOption("Tomogram thickness (in unbinned voxels):", 1000 , 50, 5000, 50, "The tomogram will be reconstructed to this thickness, using the -VolZ parameter from AreTomo.");
    joboptions["aretomo_OutBin"] = JobOption("Tomogram binning:", 4 , 1, 20, 1, "The tomogram will be reconstructed with this integer binning factor, using the -OutBin parameter from AreTomo.");

    joboptions["other_aretomo_args"] = JobOption("Other AreTomo2 arguments", std::string(""), "Additional arguments that need to be passed to AreTomo2.");
	joboptions["gpu_ids"] = JobOption("Which GPUs to use for AreTomo:", std::string(""), "Provide a list of which GPUs (e.g. 0:1:2:3) to use in AreTomo2. MPI-processes are separated by ':'. For example, to place one rank on device 0 and one rank on device 1, provide '0:1'.");

}
bool RelionJob::getCommandsTomoAlignTiltSeriesJob(std::string &outputname, std::vector<std::string> &commands,
                                       std::string &final_command, bool do_makedir, int job_counter, std::string &error_message)
{
	commands.clear();
	initialisePipeline(outputname, job_counter);
	std::string command;

	int i = 0;
	if (joboptions["do_imod_fiducials"].getBoolean()) i++;
	if (joboptions["do_imod_patchtrack"].getBoolean()) i++;
	if (joboptions["do_aretomo2"].getBoolean()) i++;
	if (i != 1)
	{
		error_message = "ERROR: you should (only) select ONE of the alignment methods: IMOD:fiducials or IMOD:patchtracking or AreTomo.";
		return false;
	}

	if (error_message != "") return false;

    if (joboptions["in_tiltseries"].getString() == "")
    {
        error_message = "ERROR: you need to provide an input STAR file";
        return false;
    }

    if (joboptions["nr_mpi"].getNumber(error_message) > 1)
        command="`which relion_align_tiltseries_mpi`";
    else
        command="`which relion_align_tiltseries`";


    command += " --i " + joboptions["in_tiltseries"].getString();
    command += " --o " + outputname;
    command += " --tomogram_thickness " + joboptions["tomogram_thickness"].getString();

    // Make sure the methods are the first argument to the program!
	if (joboptions["do_imod_fiducials"].getBoolean())
	{
        command += " --imod_fiducials";
        command += " --fiducial_diameter " + joboptions["fiducial_diameter"].getString() + ' ';
        command += " --batchtomo_exe " + joboptions["fn_batchtomo_exe"].getString();
	}
	else if (joboptions["do_imod_patchtrack"].getBoolean())
	{
        command += " --imod_patchtrack";
        command += " --patch_size " + joboptions["patch_size"].getString() + ' ';
		command += " --patch_overlap " + joboptions["patch_overlap"].getString() + ' ';
        command += " --batchtomo_exe " + joboptions["fn_batchtomo_exe"].getString();
	}
	else if (joboptions["do_aretomo2"].getBoolean())
	{
		command += " --aretomo2 ";
        command += " --aretomo_exe " + joboptions["fn_aretomo_exe"].getString();

		if (joboptions["do_aretomo_tiltcorrect"].getBoolean())
		{
			command += " --aretomo_tiltcorrect ";
            command += " --aretomo_tiltcorrect_angle " + joboptions["aretomo_tiltcorrect_angle"].getString();
		}

        if (joboptions["do_aretomo_ctf"].getBoolean())
        {
            command += " --aretomo_ctf ";
            if (joboptions["do_aretomo_phaseshift"].getBoolean())
            {
                command += " --aretomo_phaseshift ";
            }

            // Tomo-specific output file for display button
            Node node4(outputname + "power_spectra_fits.star", LABEL_CTFFIND_POWER_SPECTRA);
            outputNodes.push_back(node4);

        }

        if (joboptions["do_aretomo_reconstruct"].getBoolean())
        {
            command += " --aretomo_reconstruct ";
            if (joboptions["do_skip_aretomo_align"].getBoolean())
                command += " --aretomo_only_reconstruct ";
            command += " --aretomo_VolZ " + joboptions["aretomo_VolZ"].getString();
            command += " --aretomo_OutBin " + joboptions["aretomo_OutBin"].getString();

        }


        command += " --other_wrapper_args \" " + joboptions["other_aretomo_args"].getString() + " \"";
        command += " --gpu " + joboptions["gpu_ids"].getString() + ' ';

	}

    if (is_continue)
    {
        command += " --only_do_unfinished ";
    }

	Node node(joboptions["in_tiltseries"].getString(), joboptions["in_tiltseries"].node_type);
	inputNodes.push_back(node);

	FileName fn_output = (joboptions["do_aretomo2"].getBoolean() && joboptions["do_aretomo_reconstruct"].getBoolean()) ?
            outputname+"tomograms.star" : outputname+"aligned_tilt_series.star";
    Node node2(fn_output, LABEL_TILTALIGN_TOMOGRAMS);
	outputNodes.push_back(node2);

    Node node3(outputname + "logfile.pdf", LABEL_TILTALIGN_LOG);
    outputNodes.push_back(node3);

    // Other arguments from running tab
	command += " " + joboptions["other_args"].getString();
	commands.push_back(command);

	return prepareFinalCommand(outputname, commands, final_command, do_makedir, error_message);
}

void RelionJob::initialiseTomoReconstructTomogramsJob()
{
	hidden_name = ".gui_tomo_reconstruct_tomograms";

	joboptions["in_tiltseries"] = JobOption("Input tilt series:", LABEL_TOMOGRAMS_CPIPE, 1, "", "STAR files (*.star)",  "Input global tilt series star file.");
	joboptions["tiltangle_offset"] = JobOption("Tilt angle offset (deg): ", 0., -25., 25, 1, "The tomogram tilt angles will all be changed by this value. This may be useful to reconstruct lamellae that are all milled under a given angle. All tomograms will be reconstructed with the same offset. Use the tomogram name option below to reconstruct only a single tomogram.");
    joboptions["tomo_name"] = JobOption("Reconstruct only this tomogram:", std::string(""), "If not left empty, the program will only reconstruct this particular tomogram");
	joboptions["generate_split_tomograms"] = JobOption("Generate tomograms for denoising?:", false, "Generate tomograms for input into a denoising job. For this option to work, Save images for denoising? should have been True during Motion Correction. Additionally, adjust zdim to minimise the amount of empty space without sample within the tomograms.");


	joboptions["binned_angpix"] = JobOption("Binned pixel size (A): ", 10., 1, 20, 1, "The tomogram will be downscaled to this pixel size. For particle picking, often binning to pixel sizes of 5-10 A gives good enough tomograms. Note that the downsized tomograms are only used for picking; subsequent subtomogram averaging will not use these.");

	joboptions["xdim"] = JobOption("Unbinned tomogram width (Xdim): ", 4000, 1, 6000, 100, "The tomogram X-dimension in unbinned pixels.");
	joboptions["ydim"] = JobOption("Unbinned tomogram height (Ydim): ", 4000, 1, 6000, 100, "The tomogram Y-dimension in unbinned pixels.");
	joboptions["zdim"] = JobOption("Unbinned tomogram thickness (Zdim): ", 2000, 1, 6000, 100, "The tomogram Z-dimension in unbinned pixels.");

    joboptions["do_fourier"] = JobOption("Use Fourier-inversion?", true, "When set to Yes, instead of using real-space backprojection, a Fourier-space inversion algorithm is used.");
    joboptions["do_skip_wiener"] = JobOption("Skip Wiener filter?", false, "By default, the Fourier-inversion method uses a Wiener-filter, where the signal-to-noise ratios are calculated from Fourier shell correlations between the odd/even frames, which should have thus been calculated during MotionCorrection. If this option is true, then the odd/even frames are not necessary, and the images will only be pre-calculated with the CTF, without any division by CTF^2 as in the Wiener filter. This is the option that should be used for subsequent (real) sub-tomogram averaging");
    joboptions["ctf_intact_first_peak"] =JobOption("Ignore CTFs until first peak?", true, "When set to Yes, the lowest spatial frequencies will not be boosted through CTF-correction, which will lead to a reconstruction with less low-resolution contrast, but better high-resolution details>");

    joboptions["do_proj"] = JobOption("Also write 2D sums of central Z-slices?:", true, "When set to Yes, this option will result in the calculation of 2D sums of Z-slices from the reconstructed tomograms. These may be useful to quickly screen for bad tomograms using the relion_display program.");
    joboptions["centre_proj"] = JobOption("Central Z-slice (in binned pix): ", 0., -50, 50, 10, "This defines the central Z-slice of all Z-slices that will be summed to generate the 2D projection (in pixels in the tomogram). Zero means the middle (centre) of the tomogram.");
    joboptions["thickness_proj"] = JobOption("Number of Z-slices (in binned pix): ", 10., 1, 30, 1, "This defines how many Z-slices will be summed to generate the 2D projection (in pixels in the tomogram). Half of the slices will be above and half will be below the central slice defined above.");


}

bool RelionJob::getCommandsTomoReconstructTomogramsJob(std::string &outputname, std::vector<std::string> &commands,
                                            std::string &final_command, bool do_makedir, int job_counter, std::string &error_message)
{
	commands.clear();
	initialisePipeline(outputname, job_counter);
	std::string command;

	if (joboptions["nr_mpi"].getNumber(error_message) > 1)
		command="`which relion_tomo_reconstruct_tomogram_mpi`";
	else
		command="`which relion_tomo_reconstruct_tomogram`";
	if (error_message != "") return false;

	if (joboptions["in_tiltseries"].getString() == "")
	{
		error_message = "ERROR: you need to provide an input STAR file";
		return false;
	}

	command += " --t " + joboptions["in_tiltseries"].getString();

	Node node(joboptions["in_tiltseries"].getString(), joboptions["in_tiltseries"].node_type);
	inputNodes.push_back(node);

	command += " --o " + outputname;
	if (joboptions["tomo_name"].getString().length() > 0)
		command += " --tn " + joboptions["tomo_name"].getString();

	if (joboptions["generate_split_tomograms"].getBoolean())
	{
		if (joboptions["do_fourier"].getBoolean())
        {
            error_message = "ERROR: you cannot generate tomograms for denoising with the Fourier-inversion from odd/even frames method! Disable at least one of them.";
            return false;
        }

        command += " --generate_split_tomograms ";
	}

	command += " --w " + joboptions["xdim"].getString();
	command += " --h " + joboptions["ydim"].getString();
	command += " --d " + joboptions["zdim"].getString();

	command += " --binned_angpix " + joboptions["binned_angpix"].getString();

    if (joboptions["do_fourier"].getBoolean())
    {
        command += " --fourier ";
        if (joboptions["ctf_intact_first_peak"].getBoolean())
        {
            command += " --ctf_intact_first_peak ";
        }
        if (joboptions["do_skip_wiener"].getBoolean())
        {
            command += " --skip_fourier_wiener ";
        }
    }

    if (joboptions["do_proj"].getBoolean())
	{
		command += " --do_proj ";
        command += " --centre_proj " + joboptions["centre_proj"].getString();
        command += " --thickness_proj " + joboptions["thickness_proj"].getString();
	}

    if (fabs(joboptions["tiltangle_offset"].getNumber(error_message)) > 0.)
    {
        command += " --tiltangle_offset " + joboptions["tiltangle_offset"].getString();
    }
    if (error_message != "") return false;

	Node node1(outputname+"tomograms.star", LABEL_RECONSTRUCT_TOMOGRAMS);
	outputNodes.push_back(node1);

	if (is_continue)
	{
		command += " --only_do_unfinished ";
	}

	// Running stuff
	command += " --j " + joboptions["nr_threads"].getString();

	// Other arguments for extraction
	command += " " + joboptions["other_args"].getString();
	commands.push_back(command);

	return prepareFinalCommand(outputname, commands, final_command, do_makedir, error_message);
}
void RelionJob::initialiseTomoDenoiseTomogramsJob()
{
	hidden_name = ".gui_tomo_denoise_tomogram";

	joboptions["in_tomoset"] = JobOption("Input tomograms.star:", LABEL_TOMOGRAMS_CPIPE, 1, "", "STAR files (*.star)",  "Input global tomograms star file. Must contain rlnTomoReconstructedTomogramHalf1 and rlnTomoReconstructedTomogramHalf2 labels denoting the tomogram halves generated for denoising in a Reconstruct tomograms job.");

	joboptions["do_cryocare_train"] = JobOption("Train denoising model:", false, "Select Yes to train cryoCARE denoising model.");
    joboptions["cryocare_path"] = JobOption("Directory with cryoCARE executables:", std::string("/public/EM/cryoCARE"), "Provide the directory where your cryoCARE executables (cryoCARE_extract_train_data.py, cryoCARE_train.py & cryoCARE_predict.py) are located. You can leave this empty if the executables are already in your PATH. \n It might be necessary to write small script that launches the conda environment. For example, for cryoCARE_predict.py we use: \n\n #!/bin/bash \n source /public/EM/anaconda3/bin/activate cryocare_11\n cryoCARE_predict.py $@\n");
    joboptions["tomograms_for_training"] = JobOption("Tomograms for model training:", std::string(""), "List the tomograms to be used to train the denoising model. Ideally, these should cover the defocus range of your tomograms. List the tomograms according to their rlnTomoName, and separate the tomograms using ':'. For exampple, input should look something like: TS_01:TS_02 ");
    joboptions["number_training_subvolumes"] = JobOption("Number of sub-volumes per tomogram:",1200,100,2000,100, "Number of sub-volumes to be extracted per training tomogram. Corresponds to num_slices in cryoCARE_extract_train_data.py.");
	joboptions["subvolume_dimensions"] = JobOption("Sub-volume dimensions (px):",72,64,256,1, "Dimensions (XYZ) in pixels of the sub-volumes to be extracted from the training tomograms. Corresponds to patch_size in cryoCARE_extract_train_data.py.");

	joboptions["do_cryocare_predict"] = JobOption("Generate denoised tomograms:", false, "Use the cryoCARE denoising model generated in cryoCARE:train to denoise your tomograms.");

	joboptions["denoising_tomo_name"] = JobOption("Reconstruct only this tomogram:", std::string(""), "If not left empty, the program will only reconstruct this particular tomogram. Use the name in rlnTomoName to specify tomogram.");

	joboptions["care_denoising_model"] = JobOption("Path to denoising model:", std::string(""), "*", ".", "Provide the path to the denoising model generated in cryoCARE:train. This should be in the output directory of a cryoCARE:train job as a .tar.gz file."); 

	joboptions["ntiles_x"] = JobOption("Number of tiles - X:", std::string("2"), "Number of tiles to use in denoised tomogram generation (X, Y, and Z dimension)");
	joboptions["ntiles_y"] = JobOption("Number of tiles - Y:", std::string("2"), "Number of tiles to use in denoised tomogram generation (X, Y, and Z dimension)");
	joboptions["ntiles_z"] = JobOption("Number of tiles - Z:", std::string("2"), "Number of tiles to use in denoised tomogram generation (X, Y, and Z dimension). Default is 2,2,2. Increase if you get a Out of Memory (OOM) error in prediction. For us, 8,8,8 works well on a Nvidia GeForce RTX 2080.");

	joboptions["gpu_ids"] = JobOption("Which GPU to use:", std::string(""), "State which GPU (e.g. 0) to use in CryoCARE. Only a single GPU can be used. This must be provided.");
}

bool RelionJob::getCommandsTomoDenoiseTomogramsJob(std::string &outputname, std::vector<std::string> &commands,
                                            std::string &final_command, bool do_makedir, int job_counter, std::string &error_message)
{
	commands.clear();
	initialisePipeline(outputname, job_counter);
	std::string command;

	int i = 0;
	if (joboptions["do_cryocare_train"].getBoolean()) i++;
	if (joboptions["do_cryocare_predict"].getBoolean()) i++;

	if (i != 1)
	{
		error_message = "ERROR: you should (only) enable ONE of the methods: cryoCARE:train (--do_cryocare_train), cryoCARE:predict (--do_cryocare_predict)";
		return false;
	}

	if (joboptions["do_cryocare_train"].getBoolean() && joboptions["do_cryocare_predict"].getBoolean())
	{
		error_message = "ERROR: you should (only) enable ONE of the methods: cryoCARE:train (--do_cryocare_train), cryoCARE:predict (--do_cryocare_predict)";
	}
	if (joboptions["do_cryocare_train"].getBoolean() &&  joboptions["tomograms_for_training"].getString().length() == 0)
	{
		error_message = "ERROR: cryoCARE training is enabled but the tomograms to train (--tomograms_for_training) on have not been specified.";
		return false;
	}
	if (joboptions["do_cryocare_predict"].getBoolean() && joboptions["care_denoising_model"].getString().length() == 0)
	{
		error_message = "ERROR: cryoCARE predict is enabled but path to the denoising model (--care_denoising_model) generated in cryoCARE:train has not been specified.";
		return false;
	} 

	command="`which relion_python_tomo_denoise` ";

	if (error_message != "") return false;

	if (joboptions["do_cryocare_train"].getBoolean())
	{
		command += " cryoCARE:train ";
	}
	if (joboptions["do_cryocare_predict"].getBoolean())
	{
		command += " cryoCARE:predict ";
	}
	if (joboptions["in_tomoset"].getString() == "")
	{
		error_message = "ERROR: you need to provide an input STAR file";
		return false;
	}
	command += " --tomogram-star-file " + joboptions["in_tomoset"].getString();
	Node node(joboptions["in_tomoset"].getString(), joboptions["in_tomoset"].node_type);
	inputNodes.push_back(node);

    if (joboptions["cryocare_path"].getString() != "")
        command += " --cryocare-path "  + joboptions["cryocare_path"].getString();

	command += " --output-directory " + outputname;
	Node node2(outputname+"tomograms.star", LABEL_DENOISE_TOMOGRAMS);
	outputNodes.push_back(node2);  

	if (joboptions["gpu_ids"].getString().length() > 0)
	{
		std::string s = joboptions["gpu_ids"].getString();
		if (s.find(':') != std::string::npos || s.find(',') != std::string::npos) 
		{
			error_message = "ERROR: cryoCARE cannot currently use MPI or multiple GPUs in parallel. Only select one GPU.";
			return false;
		}
		else
			command += " --gpu " + joboptions["gpu_ids"].getString() + ' ';
	}
	else
	{
		error_message = "ERROR: You must state desired GPU ID.";
		return false;
	}
	if (joboptions["tomograms_for_training"].getString().length() > 0 && joboptions["do_cryocare_train"].getBoolean())
	{
		command += " --training-tomograms " + joboptions["tomograms_for_training"].getString();
		command += " --number-training-subvolumes " + joboptions["number_training_subvolumes"].getString();
		command += " --subvolume-sidelength " + joboptions["subvolume_dimensions"].getString();
	}
	if (joboptions["denoising_tomo_name"].getString().length() > 0 && joboptions["do_cryocare_predict"].getBoolean())
	{
		command += " --tomogram-name " + joboptions["denoising_tomo_name"].getString();
	}
	if (joboptions["care_denoising_model"].getString().length() > 0 && joboptions["do_cryocare_predict"].getBoolean())
	{
		command += " --model-file " + joboptions["care_denoising_model"].getString();
	}
	if (joboptions["ntiles_x"].getString().length() > 0 && joboptions["ntiles_y"].getString().length() > 0 && joboptions["ntiles_z"].getString().length() > 0 && joboptions["do_cryocare_predict"].getBoolean())
	{
		command += " --n-tiles " + joboptions["ntiles_x"].getString() + " " + joboptions["ntiles_y"].getString() + " " + joboptions["ntiles_z"].getString() + " ";
	}

	// Other arguments for extraction
	command += " " + joboptions["other_args"].getString();
	commands.push_back(command);

	return prepareFinalCommand(outputname, commands, final_command, do_makedir, error_message);
}

void RelionJob::initialiseTomoPickTomogramsJob()
{
	hidden_name = ".gui_tomo_pick_tomogram";

	joboptions["in_tomoset"] = JobOption("Input tomograms.star:", LABEL_TOMOGRAMS_CPIPE, 1, "", "STAR files (*.star)",  "Input tomograms star file that contains the reconstructed tomograms in which to pick particles. ");
	//joboptions["cache_size"] = JobOption("Number of cached tomograms:", 5, 1, 10, 1, "This controls the number of cached tomograms in Napari.");

	joboptions["pick_mode"] = JobOption("Picking mode:", job_tomo_pick_mode, 1, "Type of picking mode to use: particles, spheres or (todo:) cylinders.");

	// for filaments, cylinders and spheres
	joboptions["particle_spacing"] = JobOption("Particle spacing (A):",-1,10,250,10, "Spacing (in Angstroms) between particles sampled on a sphere, on surfaces, or in filaments. This option will be ignored if you are picking individual particles");

    joboptions["in_star_file"] = JobOption("Input particles.star (optional):", LABEL_PARTS_CPIPE, 1, "", "Particle STAR file (*.star)", "\
If Picking mode='particles', this star file is used to generate initial particle annotations on the input tomograms.\n\n\
If for a given tomogram X, the 'X_particles.star' file already exists in the 'annotations' directory, new annotations will not be created.\n\n\
For other picking modes, this file is ignored.");

}
bool RelionJob::getCommandsTomoPickTomogramsJob(std::string &outputname, std::vector<std::string> &commands,
                                       std::string &final_command, bool do_makedir, int job_counter, std::string &error_message)
{
	commands.clear();
	initialisePipeline(outputname, job_counter);
	std::string command0, command, command2;

	if (error_message != "") return false;

    if (joboptions["in_tomoset"].getString() == "")
    {
        error_message = "ERROR: you need to provide an input STAR file";
        return false;
    }

    MetaDataTable MDtest;
    MDtest.read(joboptions["in_tomoset"].getString(), "global");
    if (!MDtest.containsLabel(EMDL_TOMO_RECONSTRUCTED_TOMOGRAM_FILE_NAME))
    {
        error_message = "ERROR: the tomogram star file does not contain the label rlnTomoReconstructedTomogram";
        return false;
    }

    if (joboptions["pick_mode"].getString() == "particles" && joboptions["in_star_file"].getString().length() > 0)
    {
        command0 = "`which relion_python_tomo_get_particle_poses`";
        command0 += " particles-from-star";
        command0 += " --tomograms-file " + joboptions["in_tomoset"].getString();
        command0 += " --annotations-directory " + outputname + "annotations";
        command0 += " --in-star-file " + joboptions["in_star_file"].getString();

        command0 += " " + joboptions["other_args"].getString();
        commands.push_back(command0);

        Node node(joboptions["in_star_file"].getString(), joboptions["in_star_file"].node_type);
        inputNodes.push_back(node);
    }

	command="`which relion_python_tomo_pick` ";

	/*
	if (joboptions["pick_mode"].getString() == "surfaces" || joboptions["pick_mode"].getString() == "filaments")
	{
		error_message = "ERROR: sorry 'surfaces/filaments' picking is yet to be implemented. Please bear with us...";
		return false;
	}
	*/

	command += " " + joboptions["pick_mode"].getString();
	command += " --tilt-series-star-file " + joboptions["in_tomoset"].getString();
	//command += " --cache-size " + joboptions["cache_size"].getString() + ' ';

	Node node(joboptions["in_tomoset"].getString(), joboptions["in_tomoset"].node_type);
	inputNodes.push_back(node);

	command += " --output-directory " + outputname;

	// Other arguments for extraction
	command += " " + joboptions["other_args"].getString();
	commands.push_back(command);

	command2 = "`which relion_python_tomo_get_particle_poses`";
	command2 += " " + joboptions["pick_mode"].getString();
	command2 += " --tilt-series-star-file " + joboptions["in_tomoset"].getString();
	command2 += " --annotations-directory " + outputname + "annotations";
	command2 += " --output-directory " + outputname;

	FileName fnt = joboptions["pick_mode"].getString();
	if (!fnt.contains("particles"))
		command2 += " --spacing-angstroms " + joboptions["particle_spacing"].getString();

	// Other arguments for get-poses
	command2 += " " + joboptions["other_args"].getString();
	commands.push_back(command2);

	std::string mytype = LABEL_TOMOPICK_PARTS_PARTS;
    if (fnt.contains("filaments")) mytype = LABEL_TOMOPICK_PARTS_FILAMENT;
    else if (fnt.contains("spheres")) mytype = LABEL_TOMOPICK_PARTS_SPHERE;
    else if (fnt.contains("surface")) mytype = LABEL_TOMOPICK_PARTS_SURFACE;
    Node node2(outputname+"particles.star", mytype);
	outputNodes.push_back(node2);
	Node node3(outputname+"optimisation_set.star", LABEL_TOMOPICK_OPTSET);
	outputNodes.push_back(node3);

	return prepareFinalCommand(outputname, commands, final_command, do_makedir, error_message);
}

void RelionJob::initialiseTomoExcludeTiltImagesJob()
{
	hidden_name = ".gui_tomo_exclude_tilt_images";

	joboptions["in_tiltseries"] = JobOption("Input tilt series:", LABEL_TOMOGRAMS_CPIPE, 1, "", "Tilt sereis STAR files (*.star)",  "Input global tilt series star file.");
	joboptions["cache_size"] = JobOption("Number of cached tilt series ", 5, 1, 10, 1, "This controls the number of cached tilt series in Napari.");
}

bool RelionJob::getCommandsTomoExcludeTiltImagesJob(std::string &outputname, std::vector<std::string> &commands,
                                       std::string &final_command, bool do_makedir, int job_counter, std::string &error_message)
{
	commands.clear();
	initialisePipeline(outputname, job_counter);
	std::string command;

	if (error_message != "") return false;

	command="`which relion_python_tomo_exclude_tilt_images` ";

	if (joboptions["in_tiltseries"].getString() == "")
	{
		error_message = "ERROR: you need to provide an input STAR file";
		return false;
	}

	command += " --tilt-series-star-file " + joboptions["in_tiltseries"].getString();
	command += " --cache-size " + joboptions["cache_size"].getString() + ' ';

	Node node(joboptions["in_tiltseries"].getString(), joboptions["in_tiltseries"].node_type);
	inputNodes.push_back(node);

	command += " --output-directory " + outputname;
	Node node2(outputname+"selected_tilt_series.star", LABEL_EXCLUDE_TOMOGRAMS);
	outputNodes.push_back(node2);

	// Other arguments for extraction
	command += " " + joboptions["other_args"].getString();
	commands.push_back(command);

	return prepareFinalCommand(outputname, commands, final_command, do_makedir, error_message);
} 

void RelionJob::initialiseTomoSubtomoJob()
{

	hidden_name = ".gui_tomo_subtomo";

    addTomoInputOptions(true, true, true, false);


    joboptions["box_size_angst"] = JobOption("Box size (A):", 128, 32, 512, 16, "The final particle box size in Angstrom.");
    joboptions["binned_size_pix"] = JobOption("Binning to box size (pixels):", 64, 16, 256, 16, "The box size above will be binned to yield the number of pixels given here. Smaller boxes will refine faster and occupy less space, but will be limited to lower Nyquist frequency.");
    joboptions["precrop_size_angst"] = JobOption("Pre-cropping box size (A):", -1, -1, 512, 16, "If set to a positive value, then a larger box size can be used to extract 2D slices out of the micrograph, pre-multiply these with the CTF, and then crop to the box size above. A sufficiently large pre-crop box size therefore will allow more of the high-frequency signal to be captured that has been delocalised by the CTF. ");

    joboptions["max_dose"] = JobOption("Maximum dose (e/A^2):", -1, -1, 200, 1, "Tilt series frames with a dose higher than this maximum dose (in electrons per squared Angstroms) will not be included in the 3D pseudo-subtomogram, or in the 2D stack. For the latter, this will disc I/O operations and increase speed.");
    joboptions["min_frames"] = JobOption("Minimum nr. frames:", 1, 1, 40, 1, "Each selected pseudo-subtomogram need to be visible in at least this number of tilt series frames with doses below the maximum dose");

    joboptions["subtomo_format"] = JobOption("Subtomogram format:", job_subtomo_format_options, 0, "Format of the extracted subtomograms. Relion-5 type 2D stacks, relion-4 type 3D pseudo-subtomograms, or relion-3 type real-space subtomograms. Some people have reported that real-space 3D subtomograms are better for initial alignments than 2D stacks or 3D pseudo-subtomograms. You may want to use AreTomo2 reconstructions for extracting real-space subtomograms. They can be made as part of the Align tilt-series job.");
	joboptions["do_float16"] = JobOption("Write output in float16?", true ,"If set to Yes, this program will write output images in float16 MRC format. This will save a factor of two in disk space compared to the default of writing in float32. Note that RELION and CCPEM will read float16 images, but other programs may not (yet) do so.");

}

bool RelionJob::getCommandsTomoSubtomoJob(std::string &outputname, std::vector<std::string> &commands,
				std::string &final_command, bool do_makedir, int job_counter, std::string &error_message)
{
	commands.clear();
	initialisePipeline(outputname, job_counter);
	std::string command;

	if (joboptions["nr_mpi"].getNumber(error_message) > 1)
		command="`which relion_tomo_subtomo_mpi`";
	else
		command="`which relion_tomo_subtomo`";
	if (error_message != "") return false;

	// I/O
	error_message = getTomoInputCommmand(false, command, HAS_COMPULSORY, HAS_COMPULSORY, HAS_OPTIONAL, HAS_NOT);
	if (error_message != "") return false;

	command += " --theme classic --o " + outputname;

	Node node1(outputname+"optimisation_set.star", LABEL_SUBTOMO_OPTSET);
	outputNodes.push_back(node1);
	Node node2(outputname+"particles.star", LABEL_SUBTOMO_PARTS);
	outputNodes.push_back(node2);

	// Job-specific stuff goes here
	command += " --box_size_A " + joboptions["box_size_angst"].getString();
    command += " --precrop_size_A " + joboptions["precrop_size_angst"].getString();
    command += " --binned_size_pix " + joboptions["binned_size_pix"].getString();

    float max_dose = joboptions["max_dose"].getNumber(error_message);
    if (error_message != "") return false;
	if (max_dose > 0.) command += " --max_dose " + joboptions["max_dose"].getString();

    float min_frames = joboptions["min_frames"].getNumber(error_message);
    if (error_message != "") return false;
    if (min_frames > 0.) command += " --min_frames " + joboptions["min_frames"].getString();

    if (strcmp((joboptions["subtomo_format"].getString()).c_str(), job_subtomo_format_options[0].c_str()) == 0)
    {
        command += " --stack2d ";
    }
    else if (strcmp((joboptions["subtomo_format"].getString()).c_str(), job_subtomo_format_options[2].c_str()) == 0)
    {
        command += " --real_subtomo ";

        Node node2(outputname+"particles_for_class2d.star", LABEL_CLASS2D_PARTS);
        outputNodes.push_back(node2);
    }

    if (joboptions["do_float16"].getBoolean())
    {
        command += " --float16 ";
    }

    if (is_continue)
	{
		command += " --only_do_unfinished ";
	}

	// Running stuff
	command += " --j " + joboptions["nr_threads"].getString();

	// Other arguments for extraction
	command += " " + joboptions["other_args"].getString();
	commands.push_back(command);

	return prepareFinalCommand(outputname, commands, final_command, do_makedir, error_message);
}


void RelionJob::initialiseTomoCtfRefineJob()
{
	hidden_name = ".gui_tomo_refine_ctf";

	addTomoInputOptions(true, true, true, false);

    joboptions["in_halfmaps"] = JobOption("One of the 2 reference half-maps:", LABEL_RECONSPART_HALFMAP, 99, "", "MRC map files (*half1*.mrc)", "Provide one of the two reference half-reconstructions. Both maps will be passed with a --ref1 and --ref2 arguments to the executable. If specified, this will override the entry in the input optimisation set. If left empty, the entry from the optimisation set will be used.");
    joboptions["in_refmask"] = JobOption("Reference mask: ", LABEL_MASK_CPIPE, 1, "", "Image Files (*.mrc)", "Input reference mask. This will be passed with a --mask argument to the executable. If specified, this will override the entry in the input optimisation set. If left empty, the entry from the optimisation set will be used.");
    joboptions["in_post"] = JobOption("Input postprocess STAR: ", LABEL_POSTPROCESS_CPIPE, 1, "", "Postprocess STAR file (postprocess.star)", "Input STAR file from a relion_postprocess job. This will be passed with a --fsc argument to the executable. If specified, this will override the entry in the input optimisation set. If left empty, the entry from the optimisation set will be used.");

	joboptions["box_size"] = JobOption("Box size for estimation (pix):", 128, 32, 512, 16, "Box size to be used for the estimation. Note that this can be larger than the box size of the reference map. A sufficiently large box size allows more of the high-frequency signal to be captured that has been delocalised by the CTF.");
	joboptions["do_defocus"] = JobOption("Refine defocus?", true, "If set to Yes, then estimate the defoci of the individual tilt images.");
	joboptions["focus_range"] = JobOption("Defocus search range (A):", 3000, 0, 10000, 500, "Defocus search range (in A). This search range will be, by default, sampled in 100 steps. Use the additional argument --ds to change the number of sampling points.");
	joboptions["do_reg_def"] = JobOption("Do defocus regularisation?", false, "Apply defocus regularisation. " \
		"High-tilt images do not offer enough signal to recover the defocus value precisely. The regularisation " \
		"forces the estimated defoci to assume similar values within a given tilt series, which prevents those " \
		"high-tilt images from overfitting.");
	joboptions["lambda"] = JobOption("Defocus regularisation lambda:", 0.1, 0, 1, 0.05, "Defocus regularisation scale. ");
	joboptions["do_scale"] = JobOption("Refine contrast scale?", true, "If set to Yes, then estimate the signal " \
	"scale or ice thickness.");
	joboptions["do_frame_scale"] = JobOption("Refine scale per frame?", true, "If set to Yes, then estimate the " \
		"signal-scale parameter independently for each tilt. If not specified, the ice thickness, beam luminance and " \
		"surface normal are estimated instead. Those three parameters then imply the signal intensity for each frame. "\
		"Due to the smaller number of parameters, the ice thickness model is more robust to noise. By default, the "\
		"ice thickness and surface normal will be estimated per tilt-series, and the beam luminance globally.");
	joboptions["do_tomo_scale"] = JobOption("Refine scale per tomogram?", false, "If set to Yes, then estimate "\
	"the beam luminance separately for each tilt series. This is not recommended.");

	//joboptions["do_even_aberr"] = JobOption("Refine even aberrations?", false, "If set to Yes, then estimates the even higher-order aberrations.");
	//joboptions["nr_even_aberr"] = JobOption("Order of even aberrations:", 4, 4, 8, 2, "The maximum order for the even aberrations to be estimated.");
	//joboptions["do_odd_aberr"] = JobOption("Refine odd aberrations?", false, "If set to Yes, then estimates the odd higher-order aberrations.");
	//joboptions["nr_odd_aberr"] = JobOption("Order of odd aberrations:", 3, 3, 7, 2, "The maximum order for the odd aberrations to be estimated.");
}

bool RelionJob::getCommandsTomoCtfRefineJob(std::string &outputname, std::vector<std::string> &commands,
				std::string &final_command, bool do_makedir, int job_counter, std::string &error_message) {

    commands.clear();
    initialisePipeline(outputname, job_counter);
    std::string command;

    if (joboptions["nr_mpi"].getNumber(error_message) > 1)
        command = "`which relion_tomo_refine_ctf_mpi`";
    else
        command = "`which relion_tomo_refine_ctf`";
    if (error_message != "") return false;

    // I/O
    error_message = getTomoInputCommmand(false, command, HAS_COMPULSORY, HAS_COMPULSORY, HAS_OPTIONAL, HAS_NOT);
    if (error_message != "") return false;

    if (joboptions["in_halfmaps"].getString() == "")
    {
        error_message = "ERROR: no reference half map file is specified";
        return false;
    }
    else
    {
        // Input half map (one of them)
		FileName fn_half1 = joboptions["in_halfmaps"].getString();
		FileName fn_half2;
		if (!fn_half1.getTheOtherHalf(fn_half2))
		{
			error_message = "ERROR: cannot find 'half' substring in the halfmap filename...";
			return false;
		}
		Node node(fn_half1, joboptions["in_halfmaps"].node_type);
		inputNodes.push_back(node);
		command += " --ref1 " + fn_half1;
		command += " --ref2 " + fn_half2;
    }

    if (joboptions["in_refmask"].getString() != "")
    {
        Node node(joboptions["in_refmask"].getString(), joboptions["in_refmask"].node_type);
		inputNodes.push_back(node);
		command += " --mask " + joboptions["in_refmask"].getString();
    }

    if (joboptions["in_post"].getString() != "")
    {
        Node node(joboptions["in_post"].getString(), joboptions["in_post"].node_type);
		inputNodes.push_back(node);
		command += " --fsc " + joboptions["in_post"].getString();
    }

	command += " --theme classic --o " + outputname;

	Node node1(outputname+"optimisation_set.star", LABEL_CTFREFINE_OPTSET);
	outputNodes.push_back(node1);
	Node node2(outputname+"tomograms.star", LABEL_CTFREFINE_TOMOGRAMS);
	outputNodes.push_back(node2);
	Node node3(outputname + "logfile.pdf", LABEL_CTFREFINE_TOMO_LOG);
	outputNodes.push_back(node3);

	// Job-specific stuff goes here

	command += " --b " + joboptions["box_size"].getString();

	if (joboptions["do_defocus"].getBoolean())
	{
		command += " --do_defocus";
		command += " --d0 -" + joboptions["focus_range"].getString();
		command += " --d1 " + joboptions["focus_range"].getString();

		if (joboptions["do_reg_def"].getBoolean())
			command += " --do_reg_defocus --lambda " + joboptions["lambda"].getString();
	}

	if (joboptions["do_scale"].getBoolean())
	{
		command += " --do_scale";
		if (joboptions["do_frame_scale"].getBoolean() && joboptions["do_tomo_scale"].getBoolean())
		{
			error_message = "ERROR: per-tomogram scale estimation and per-frame scale estimation are mutually exclusive";
			return false;
		}
		if (joboptions["do_frame_scale"].getBoolean()) command += " --per_frame_scale";
		if (joboptions["do_tomo_scale"].getBoolean()) command += " --per_tomo_scale";

	}

    /*
	if (joboptions["do_even_aberr"].getBoolean())
	{
		command += " --do_even_aberrations --ne " + joboptions["nr_even_aberr"].getString();
	}

	if (joboptions["do_odd_aberr"].getBoolean())
	{
		command += " --do_odd_aberrations --no " + joboptions["nr_odd_aberr"].getString();
	}
     */

	if (is_continue)
	{
		command += " --only_do_unfinished ";
	}

	// Running stuff
	command += " --j " + joboptions["nr_threads"].getString();

	// Other arguments for extraction
	command += " " + joboptions["other_args"].getString();
	commands.push_back(command);

	return prepareFinalCommand(outputname, commands, final_command, do_makedir, error_message);
}

void RelionJob::initialiseTomoAlignJob()
{
	hidden_name = ".gui_tomo_align";

	addTomoInputOptions(true, true, true, false);

    joboptions["in_halfmaps"] = JobOption("One of the 2 reference half-maps:", LABEL_RECONSPART_HALFMAP, 99, "", "MRC map files (*half1*.mrc)", "Provide one of the two reference half-reconstructions. Both maps will be passed with a --ref1 and --ref2 arguments to the executable. If specified, this will override the entry in the input optimisation set. If left empty, the entry from the optimisation set will be used.");
    joboptions["in_refmask"] = JobOption("Reference mask: ", LABEL_MASK_CPIPE, 1, "", "Image Files (*.mrc)", "Input reference mask. This will be passed with a --mask argument to the executable. If specified, this will override the entry in the input optimisation set. If left empty, the entry from the optimisation set will be used.");
    joboptions["in_post"] = JobOption("Input postprocess STAR: ", LABEL_POSTPROCESS_CPIPE, 1, "", "Postprocess STAR file (postprocess.star)", "Input STAR file from a relion_postprocess job. This will be passed with a --fsc argument to the executable. If specified, this will override the entry in the input optimisation set. If left empty, the entry from the optimisation set will be used.");

	joboptions["box_size"] = JobOption("Box size for estimation (pix):", 128, 32, 512, 16, "Box size to be used for the estimation. Note that this can be larger than the box size of the reference map. A sufficiently large box size allows more of the high-frequency signal to be captured that has been delocalised by the CTF.");
	joboptions["max_error"] = JobOption("Max position error (pix):", 5, 0, 64, 1, "maximal assumed error in the initial 2D particle-positions (distances between the projected 3D positions and their true positions in the images), given in pixels.");

	joboptions["do_shift_align"] = JobOption("Align by shift only?", false, "If set to Yes, tilt series projection shifts are refined based on cross-correlation. Useful for very badly aligned frames. No iterative optimisation.");
	joboptions["shift_align_type"] = JobOption("Alignment model: ", job_tomo_align_shiftonly_options, 0, "If set to \"Only particles\", it estimates rigid shift by aligning only the particles instead of by predicting entire micrographs. In this case, only misalignments smaller than half the box size of the particle can be corrected.");

	joboptions["do_motion"] = JobOption("Fit per-particle motion?", false, "If set to Yes, then the subtomogram version of Bayesian polishing will be used to fit per-particle (3D) motion tracks, besides the rigid part of the motion in the tilt series.");
	joboptions["sigma_vel"] = JobOption("Sigma for velocity (A/dose): ", 0.2, 1., 10., 0.1, "The expected amount of motion (i.e. the std. deviation of particle positions in Angstroms after 1 electron per A^2 of radiation)");
	joboptions["sigma_div"] = JobOption("Sigma for divergence (A): ", 5000, 0, 10000, 10000, "The expected spatial smoothness of the particle trajectories in A (a greater value means spatially smoother motion");
	joboptions["do_sq_exp_ker"] = JobOption("Use Gaussian decay?", false, "If set to Yes, then assume that the correlation of the velocities of two particles decays as a Gaussian over their distance, instead of as an exponential. This will produce spatially smoother motion and result in a shorter program runtime.");

}

bool RelionJob::getCommandsTomoAlignJob(std::string &outputname, std::vector<std::string> &commands,
				std::string &final_command, bool do_makedir, int job_counter, std::string &error_message)
{

	commands.clear();
	initialisePipeline(outputname, job_counter);
	std::string command;

	if (joboptions["nr_mpi"].getNumber(error_message) > 1)
		command="`which relion_tomo_align_mpi`";
	else
		command="`which relion_tomo_align`";
	if (error_message != "") return false;

	// I/O
    error_message = getTomoInputCommmand(false, command, HAS_COMPULSORY, HAS_COMPULSORY, HAS_OPTIONAL, HAS_NOT);
    if (error_message != "") return false;

    if (joboptions["in_halfmaps"].getString() == "")
    {
        error_message = "ERROR: no reference half map file is specified";
        return false;
    }
    else
    {
        // Input half map (one of them)
        FileName fn_half1 = joboptions["in_halfmaps"].getString();
        FileName fn_half2;
        if (!fn_half1.getTheOtherHalf(fn_half2))
        {
            error_message = "ERROR: cannot find 'half' substring in the halfmap filename...";
            return false;
        }
        Node node(fn_half1, joboptions["in_halfmaps"].node_type);
        inputNodes.push_back(node);
        command += " --ref1 " + fn_half1;
        command += " --ref2 " + fn_half2;
    }

    if (joboptions["in_refmask"].getString() != "")
    {
        Node node(joboptions["in_refmask"].getString(), joboptions["in_refmask"].node_type);
        inputNodes.push_back(node);
        command += " --mask " + joboptions["in_refmask"].getString();
    }

    if (joboptions["in_post"].getString() != "")
    {
        Node node(joboptions["in_post"].getString(), joboptions["in_post"].node_type);
        inputNodes.push_back(node);
        command += " --fsc " + joboptions["in_post"].getString();
    }

	command += " --theme classic --o " + outputname;

	Node node1(outputname+"optimisation_set.star", LABEL_FRAMEALIGN_OPTSET);
	outputNodes.push_back(node1);
	Node node2(outputname+"tomograms.star", LABEL_FRAMEALIGN_TOMOGRAMS);
	outputNodes.push_back(node2);
	Node node3(outputname+"particles.star", LABEL_FRAMEALIGN_PARTS);
	outputNodes.push_back(node3);
	if (joboptions["do_motion"].getBoolean())
	{
		Node node4(outputname+"motion.star", LABEL_FRAMEALIGN_TRAJS);
		outputNodes.push_back(node4);
	}
	Node node5(outputname + "logfile.pdf", LABEL_FRAMEALIGN_LOG);
	outputNodes.push_back(node5);

	// Job-specific stuff goes here
	command += " --b " + joboptions["box_size"].getString();
	command += " --r " + joboptions["max_error"].getString();

	bool do_shift_align = joboptions["do_shift_align"].getBoolean();
	bool do_motion = joboptions["do_motion"].getBoolean();

	int i = 0;
	if (do_shift_align) i++;
	if (do_motion) i++;

	if (i > 1)
	{
		error_message = "ERROR: Per-particle motion and shift only corrections cannot be applied simultaneously.";
		return false;
	}

	if (do_shift_align)
	{
		command += " --shift_only ";
		if (joboptions["shift_align_type"].getString() == "Only particles")
		command += " --shift_only_by_particles ";
	}

	if (do_motion)
	{
		command += " --motion ";
		command += " --s_vel " + joboptions["sigma_vel"].getString();
		command += " --s_div " + joboptions["sigma_div"].getString();
		if (joboptions["do_sq_exp_ker"].getBoolean())
		{
			command += " --sq_exp_ker ";
		}
	}

	if (is_continue)
	{
		command += " --only_do_unfinished ";
	}

	// Running stuff
	command += " --j " + joboptions["nr_threads"].getString();

	// Other arguments for extraction
	command += " " + joboptions["other_args"].getString();
	commands.push_back(command);

    return prepareFinalCommand(outputname, commands, final_command, do_makedir, error_message);
}

void RelionJob::initialiseReconstruct3DJob()
{
	type = PROC_RECONSTRUCT3D;
	hidden_name = ".gui_reconstruct3d";

	joboptions["fn_img"] = JobOption("Input images STAR file:", LABEL_PARTS_CPIPE, 1, "", "STAR files (*.star)", "A STAR file with aligned particles (and their metadata).");
	joboptions["random_subset_size"] = JobOption("Random subset size:", 0, 0, 1000000, 100, "If set to a positive value, randomly subsample this many particles from each half-set (or all data). All MPI ranks use the same deterministic seed so the subset is identical across ranks. Set to 0 to use all particles.");
	joboptions["random_subset_seed"] = JobOption("Random subset seed:", 0, 0, 999999, 1, "Seed for the random subset selection. Different seeds produce different subsets. Use 0 for the default seed (0). All MPI ranks use the same seed to ensure identical subsets.");

	joboptions["sym_name"] = JobOption("Symmetry:", std::string("C1"), "If the molecule is asymmetric, \
set Symmetry group to C1. Note their are multiple possibilities for icosahedral symmetry: \n \
* I1: No-Crowther 222 (standard in Heymann, Chagoyen & Belnap, JSB, 151 (2005) 196–207) \n \
* I2: Crowther 222 \n \
* I3: 52-setting (as used in SPIDER?)\n \
* I4: A different 52 setting \n \
The command 'relion_refine --sym D2 --print_symmetry_ops' prints a list of all symmetry operators for symmetry group D2. \
RELION uses XMIPP's libraries for symmetry operations. \
Therefore, look at the XMIPP Wiki for more details:  http://xmipp.cnb.csic.es/twiki/bin/view/Xmipp/WebHome?topic=Symmetry");

	joboptions["do_ctf_correction"] = JobOption("Do CTF-correction?", true, "If set to Yes, CTFs will be applied to the projections of the map. This requires that CTF information is present in the input STAR file.");
	joboptions["ctf_intact_first_peak"] = JobOption("Ignore CTFs until first peak?", false, "If set to Yes, then CTF-amplitude correction will \
only be performed from the first peak of each CTF onward. This can be useful if the CTF model is inadequate at the lowest resolution. \
Still, in general using higher amplitude contrast on the CTFs (e.g. 10-20%) often yields better results. \
Therefore, this option is not generally recommended: try increasing amplitude contrast (in your input STAR file) first!");


	joboptions["do_ewald"] = JobOption("Use Ewald sphere correction?", false, "If set to Yes, correct for Ewald-sphere curvature (developmental).");
	joboptions["reverse_curvature"] = JobOption("Reverse Ewald curvature?", false, "Try curvature the other way around.");
	joboptions["mask_diameter"] = JobOption("Mask diameter (A):", 200, 0, 10000, 10, "Diameter of the circular mask that will be applied to the reconstruction. \
If the Ewald sphere correction is used, the mask diameter is required to compensate for Ewald curvature effects. \
If set to a value larger than the image size no masking will be performed.");

	joboptions["do_half1"] = JobOption("Reconstruct half-1 map?", true, "If set to Yes, reconstruct the half-1 map (random subset 1).");
	joboptions["do_half2"] = JobOption("Reconstruct half-2 map?", true, "If set to Yes, reconstruct the half-2 map (random subset 2).");
	joboptions["do_alldata"] = JobOption("Reconstruct full map from all data?", true, "If set to Yes, reconstruct the full map from all particles.");

	const char *default_cache = getenv("RELION_CACHE_DIRECTORY");
	if (default_cache == NULL)
		default_cache = "";
	joboptions["cache_dir"] = JobOption("Local SSD cache directory:", std::string(default_cache), "If a directory is provided here, particle stacks will be cached in subdirectory relion_cache/ for reuse across multiple jobs. The default can be set via the RELION_CACHE_DIRECTORY environment variable. Unlike --scratch_dir, cached data persists after the job finishes and is reused on cache hit in subsequent jobs.");
	joboptions["cache_copy_threads"] = JobOption("Cache copy threads:", std::string("4"), "Number of parallel threads for cache file copy.");
	joboptions["helical_nr_asu"] = JobOption("Number of helical asymmetrical units:", 1, 1, 100, 1, "Number of unique helical asymmetrical units in each segment box.");
	joboptions["helical_rise"] = JobOption("Helical rise (A):", 1., 0., 50., 0.5, "Helical rise in Angstroms.");
	joboptions["helical_twist"] = JobOption("Helical twist (deg):", -1., -50., 50., 1., "Helical twist in degrees. Positive for right-handed helix.");
	joboptions["helical_tube_outer_diameter"] = JobOption("Tube diameter (A):", std::string("-1"), "Outer diameter (in Angstroms) of the helical tubes. \
With helical symmetry, the symmetry is also imposed in real space within the tube and the map outside it is set to zero (with a soft edge), as in 3D auto-refine. \
For helical segments that are extracted and reconstructed in one step (Reconstruction tab), the background of each segment is taken from outside the tube along its psi prior, \
as when helical segments are extracted. Leave at -1 for particles that are not helical segments.");
	joboptions["helical_z_percentage"] = JobOption("Central Z length (%):", 30., 5., 80., 1., "Helical symmetry is imposed in real space from this central part of the box along Z \
(the helical axis), as in 3D auto-refine. Used only with a tube diameter.");
	joboptions["do_apply_helical_symmetry"] = JobOption("Apply helical symmetry?", false, "If set to Yes, helical symmetry will be applied in the reconstruction. Set to No if helical symmetry is unknown or not yet estimated.");

	joboptions["do_pad1"] = JobOption("Skip padding?", false, "If set to Yes, the reconstruction will not use padding in Fourier space. Otherwise, the reconstruction is padded 2x. Skipping padding (i.e. use --pad 1) gives nearly as good results as using --pad 2, but some artifacts may appear in the corners from signal that is folded back.");
	joboptions["do_invert_contrast"] = JobOption("Invert contrast?", false, "If set to Yes, multiply the reconstruction by -1 to flip the contrast.");
	joboptions["do_fused"] = JobOption("Extract and reconstruct in one step?", false, "If set to Yes, each particle is computed directly from its micrograph on the Fourier grid of the reconstruction, without an intermediate particle image. The particles must be virtual stacks (Extract job with 'Write virtual particles?'), or the input STAR file must have rlnMicrographName and rlnCoordinateX/Y, in which case the pixel size and box size below are required. Not available with Ewald correction, s2 mode or optics groups with higher-order aberrations. Extra options for extraction from coordinates (--fused_norm, --fused_helical_diameter, ...) can be given under Running > Additional arguments.");
	joboptions["fused_angpix"] = JobOption("Output pixel size (A):", -1, -1, 10, 0.1, "Pixel size of the particle images computed from the micrographs. A larger value than the stored particles' pixel size gives a smaller, faster reconstruction. -1: use the pixel size of the input optics group. Required when extracting from coordinates.");
	joboptions["fused_box_x"] = JobOption("Rectangular length (pix):", -1, -1, 2048, 2, "Length (image x-dimension, in pixels, even) of the particle images computed from the micrographs. -1: the same physical extent as the stored particles. Required when extracting from coordinates.");
	joboptions["fused_box_y"] = JobOption("Rectangular width (pix):", -1, -1, 2048, 2, "Width (image y-dimension, in pixels, even) of the particle images computed from the micrographs. Differs from the length for rectangular particles. -1: the same physical extent as the stored particles. Required when extracting from coordinates.");
}

bool RelionJob::getCommandsReconstruct3DJob(std::string &outputname, std::vector<std::string> &commands,
		std::string &final_command, bool do_makedir, int job_counter, std::string &error_message)
{
	commands.clear();
	initialisePipeline(outputname, job_counter);

	if (joboptions["fn_img"].getString() == "")
	{
		error_message = "ERROR: empty field for input STAR file...";
		return false;
	}

	// Single command with --do_half1/--do_half2/--do_alldata: conditionally generates
	// run_class001_half1.mrc, run_class001_half2.mrc and/or run_class001.mrc
	int nr_mpi = (joboptions.find("nr_mpi") != joboptions.end()) ? joboptions["nr_mpi"].getNumber(error_message) : 1;
	std::string command = (nr_mpi > 1) ? "`which relion_reconstruct_mpi`" : "`which relion_reconstruct`";
	command += " --i " + joboptions["fn_img"].getString();
	command += " --o " + outputname + "run_class001.mrc";
	if (joboptions["random_subset_size"].getNumber(error_message) > 0)
	{
		MetaDataTable MD;
		// Read the "particles" data block explicitly (RELION 5.0 format
		// has data_optics first; falling back to plain read() would
		// get the optics table instead of the particle table).
		if (!MD.read(joboptions["fn_img"].getString(), "particles"))
		{
			MD.read(joboptions["fn_img"].getString()); // older format fallback
		}
		long int nr_particles = MD.numberOfObjects();
		long int subset_size = (long int)joboptions["random_subset_size"].getNumber(error_message);
		if (subset_size > nr_particles)
		{
			error_message = "ERROR: Random subset size (" + floatToString(subset_size) + ") is larger than the number of particles in the input STAR file (" + floatToString(nr_particles) + ").";
			return false;
		}
		command += " --random_subset_size " + joboptions["random_subset_size"].getString();
		command += " --random_subset_seed " + joboptions["random_subset_seed"].getString();
	}
	if (joboptions["do_half1"].getBoolean())
		command += " --do_half1";
	if (joboptions["do_half2"].getBoolean())
		command += " --do_half2";
	if (joboptions["do_alldata"].getBoolean())
		command += " --do_alldata";
	if (joboptions["do_ctf_correction"].getBoolean())
		command += " --ctf";
	if (joboptions["ctf_intact_first_peak"].getBoolean())
		command += " --ctf_intact_first_peak";
	command += " --mask_diameter " + joboptions["mask_diameter"].getString();
	command += " --sym " + joboptions["sym_name"].getString();
	if (joboptions["do_ewald"].getBoolean())
	{
		command += " --ewald";
		if (joboptions["reverse_curvature"].getBoolean())
			command += " --reverse_curvature";
	}
	if (joboptions["do_apply_helical_symmetry"].getBoolean())
	{
		command += " --nr_helical_asu " + joboptions["helical_nr_asu"].getString();
		command += " --helical_rise " + joboptions["helical_rise"].getString();
		command += " --helical_twist " + joboptions["helical_twist"].getString();
		if (joboptions["helical_tube_outer_diameter"].getNumber(error_message) > 0.)
			command += " --helical_z_percentage " + floatToString(joboptions["helical_z_percentage"].getNumber(error_message) / 100.);
	}
	if (joboptions["helical_tube_outer_diameter"].getNumber(error_message) > 0.)
		command += " --helical_outer_diameter " + joboptions["helical_tube_outer_diameter"].getString();


	// Pre-read and cache options
	if (joboptions["cache_dir"].getString() != "")
		command += " --cache_dir " + joboptions["cache_dir"].getString()
		           + " --cache_copy_threads " + joboptions["cache_copy_threads"].getString();

	if (joboptions["do_pad1"].getBoolean())
		command += " --pad 1 ";
	if (joboptions["do_invert_contrast"].getBoolean())
		command += " --invert_contrast";
	if (joboptions["do_fused"].getBoolean())
	{
		command += " --fused_extract";
		if (joboptions["fused_angpix"].getNumber(error_message) > 0.)
			command += " --angpix " + joboptions["fused_angpix"].getString();
		if (joboptions["fused_box_x"].getNumber(error_message) > 0.)
			command += " --box_x " + joboptions["fused_box_x"].getString();
		if (joboptions["fused_box_y"].getNumber(error_message) > 0.)
			command += " --box_y " + joboptions["fused_box_y"].getString();
	}
	command += " --j " + joboptions["nr_threads"].getString();
	command += " " + joboptions["other_args"].getString();
	commands.push_back(command);

	// Output nodes (only for selected maps)
	if (joboptions["do_half1"].getBoolean())
	{
		Node node_half1(outputname + "run_class001_half1.mrc", LABEL_REFINE3D_HALFMAP);
		outputNodes.push_back(node_half1);
	}
	if (joboptions["do_half2"].getBoolean())
	{
		Node node_half2(outputname + "run_class001_half2.mrc", LABEL_REFINE3D_HALFMAP);
		outputNodes.push_back(node_half2);
	}
	if (joboptions["do_alldata"].getBoolean())
	{
		Node node_full(outputname + "run_class001.mrc", LABEL_REFINE3D_MAP);
		outputNodes.push_back(node_full);
	}

	// Register input node
	Node node(joboptions["fn_img"].getString(), joboptions["fn_img"].node_type);
	inputNodes.push_back(node);

	return prepareFinalCommand(outputname, commands, final_command, do_makedir, error_message);
}

void RelionJob::initialiseTomoReconPartJob()
{
	hidden_name = ".gui_tomo_reconstruct_particle";

	addTomoInputOptions(true, true, true, false);

    joboptions["binning"] = JobOption("Binning factor:", 1, 1, 16, 1, "The tilt series images will be binned by this (real-valued) factor and then reconstructed in the specified box size above. Note that thereby the reconstructed region becomes larger when specifying binning factors larger than one.");
	joboptions["box_size"] = JobOption("Box size (binned pix):", 128, 32, 512, 16, "Box size of the reconstruction. Note that this is independent of the box size that has been used to refine the particle. This allows the user to construct a 3D map of arbitrary size to gain an overview of the structure surrounding the particle. A sufficiently large box size also allows more of the high-frequency signal to be captured that has been delocalised by the CTF.");
	joboptions["crop_size"] = JobOption("Cropped box size (binned pix):", -1, -1, 512, 16, "If set to a positive value, the program will output an additional set of maps that have been cropped to this size. This is useful if a map is desired that is smaller than the box size required to retrieve the CTF-delocalised signal.");
	joboptions["snr"] = JobOption("Wiener SNR constant:", 0, 0, 0.0001, 0.00001, "If set to a positive value, apply a Wiener filter with this signal-to-noise ratio. If omitted, the reconstruction will use a heuristic to prevent divisions by excessively small numbers. Please note that using a low (even though realistic) SNR might wash out the higher frequencies, which could make the map unsuitable to be used for further refinement.");
	joboptions["sym_name"] = JobOption("Symmetry:", std::string("C1"), "If the molecule is asymmetric, \
set Symmetry group to C1. Note their are multiple possibilities for icosahedral symmetry: \n \
* I1: No-Crowther 222 (standard in Heymann, Chagoyen & Belnap, JSB, 151 (2005) 196–207) \n \
* I2: Crowther 222 \n \
* I3: 52-setting (as used in SPIDER?)\n \
* I4: A different 52 setting \n \
The command 'relion_refine --sym D2 --print_symmetry_ops' prints a list of all symmetry operators for symmetry group D2. \
RELION uses XMIPP's libraries for symmetry operations. \
Therefore, look at the XMIPP Wiki for more details:  http://xmipp.cnb.csic.es/twiki/bin/view/Xmipp/WebHome?topic=Symmetry");



    joboptions["do_helix"] = JobOption("Apply helical symmetry?", false, "If set to Yes, then apply helical symmetry in Fourier space. Note that you may also want to apply helical symmetry in real-space, but that needs to be done from the command line, using the relion_helix_toolbox...");
    joboptions["helical_nr_asu"] = JobOption("Number of unique asymmetrical units:", 1, 1, 100, 1, "Number of unique helical asymmetrical units in each segment box. If the inter-box distance (set in segment picking step) \
is 100 Angstroms and the estimated helical rise is ~20 Angstroms, then set this value to 100 / 20 = 5 (nearest integer). This integer should not be less than 1. The correct value is essential in measuring the \
signal to noise ratio in helical reconstruction.");
    joboptions["helical_twist"] =  JobOption("Helical twist (deg):", -1., -50, 50, 1, "Set helical twist (in degrees) to positive value if it is a right-handed helix. \
Helical rise is a positive value in Angstroms.");
    joboptions["helical_rise"] = JobOption("Helical rise (A):", 4.75, 0., 50, 0.5, "Set helical rise (in Amgstroms). This value is always positive");
    joboptions["helical_tube_outer_diameter"] = JobOption("Outer helical diameter (A):", 200, 50, 300, 10, "Outer diameter (in Angstroms) of the reconstructed helix. Real-space averaging will be performed within this diameter");
    joboptions["helical_z_percentage"] = JobOption("Central Z length (%):", 20., 5., 80., 1., "Reconstructed helix suffers from inaccuracies of orientation searches. \
The central part of the box contains more reliable information compared to the top and bottom parts along Z axis, where Fourier artefacts are also present if the \
number of helical asymmetrical units is larger than 1. Therefore, information from the central part of the box is used for searching and imposing \
helical symmetry in real space. Set this value (%) to the central part length along Z axis divided by the box size. Values around 30% are commonly used.");

}

bool RelionJob::getCommandsTomoReconPartJob(std::string &outputname, std::vector<std::string> &commands,
				std::string &final_command, bool do_makedir, int job_counter, std::string &error_message)
{

	commands.clear();
	initialisePipeline(outputname, job_counter);
	std::string command, command2;

    if (joboptions["nr_mpi"].getNumber(error_message) > 1)
        command="`which relion_tomo_reconstruct_particle_mpi`";
    else
        command="`which relion_tomo_reconstruct_particle`";
    if (error_message != "") return false;

    // I/O
    error_message = getTomoInputCommmand(false, command, HAS_COMPULSORY, HAS_COMPULSORY, HAS_OPTIONAL, HAS_NOT);
    if (error_message != "") return false;

    command += " --theme classic --o " + outputname;

    Node node1(outputname+"merged.mrc", LABEL_RECONSPART_MAP);
    outputNodes.push_back(node1);
    Node node2(outputname+"half1.mrc", LABEL_RECONSPART_HALFMAP, 99);
    outputNodes.push_back(node2);
    Node node3(outputname+"optimisation_set.star", LABEL_RECONSPART_OPTSET);
    outputNodes.push_back(node3);

    // Job-specific stuff goes here
    command += " --b " + joboptions["box_size"].getString();

    int crop_size = joboptions["crop_size"].getNumber(error_message);
    if (error_message != "") return false;
    if (crop_size > 0.) command += " --crop " + joboptions["crop_size"].getString();

    command += " --bin " + joboptions["binning"].getString();

    float SNR = joboptions["snr"].getNumber(error_message);
    if (error_message != "") return false;
    if (SNR > 0.) command += " --SNR " + joboptions["snr"].getString();

    if (joboptions["do_helix"].getBoolean())
    {
        command += " --nr_helical_asu " + joboptions["helical_nr_asu"].getString();
        command += " --helical_twist " + joboptions["helical_twist"].getString();
        command += " --helical_rise " + joboptions["helical_rise"].getString();
	}

	// Running stuff
	command += " --j " + joboptions["nr_threads"].getString();
    command += " --j_out " + joboptions["nr_threads"].getString();
    command += " --j_in 1 ";

    if (is_continue)
    {
        command += " --only_do_unfinished ";
    }

	command += " --sym " + joboptions["sym_name"].getString();

	// Other arguments for extraction
	command += " " + joboptions["other_args"].getString();
	commands.push_back(command);

    if (joboptions["do_helix"].getBoolean())
    {
        std::vector<std::string> maps;
        maps.push_back("half1");
        maps.push_back("half2");
        maps.push_back("merged");

        for (int i =0; i < maps.size(); i++)
        {
            std::string command2 = "`which relion_helix_toolbox` --impose ";
            command2 += " --i " + outputname + maps[i] + ".mrc ";
            command2 += " --o " + outputname + "helical_" + maps[i] + ".mrc ";
            command2 += " --twist " + joboptions["helical_twist"].getString();
            command2 += " --rise " + joboptions["helical_rise"].getString();
            command2 += " --z_percentage " + floatToString(joboptions["helical_z_percentage"].getNumber(error_message) / 100.);
            command2 += " --cyl_outer_diameter " + joboptions["helical_tube_outer_diameter"].getString();
            commands.push_back(command2);

            if (i==0 || i==2)
            {
                std::string mytype = (i < 2) ? LABEL_RECONSPART_HALFMAP : LABEL_RECONSPART_MAP;
                Node node2(outputname + "helical_" + maps[i] + ".mrc", mytype);
                outputNodes.push_back(node2);
            }

        }
    }

    return prepareFinalCommand(outputname, commands, final_command, do_makedir, error_message);
}

