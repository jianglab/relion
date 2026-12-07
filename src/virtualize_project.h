/***************************************************************************
 *
 * Author: "Jiang Lab"
 *
 * This complete copyright notice must be included in any revised version of the
 * source code. Additional authorship citations may be added, but existing
 * author citations must be preserved.
 ***************************************************************************/

#ifndef VIRTUALIZE_PROJECT_H
#define VIRTUALIZE_PROJECT_H

/* Converting a project to virtual data in place, as the GUI's
 * "Project > Virtualize movie averages and particles..." runs it:
 * relion_stacks_to_virtual (particle stacks of Extract jobs), then
 * relion_movie_averages_to_virtual (micrographs of MotionCorr jobs).
 *
 * Particles go first: verifying a stack reads its micrograph, which is fast
 * while the micrograph is still a real file. Either converter replaces a file
 * only after checking it is reproduced bit for bit, and is a dry run unless
 * told to convert.
 */

#include <string>
#include <vector>

namespace relion_virtualize {

struct Options {
	bool particles;
	bool movie_averages;
	bool accept_float16_fix;   ///< stacks with the pre-5.0 float16 writer's doubled pixels
	bool rebuild_unreadable;   ///< replace stacks that cannot be read by unverified descriptors
	bool convert;              ///< false: dry run, nothing is written
	int  threads;
	int  sample;               ///< dry run: stacks checked per Extract job (0: all); ignored when converting
	Options() : particles(true), movie_averages(true), accept_float16_fix(false), rebuild_unreadable(false),
	            convert(false), threads(8), sample(0) {}
};

/// Running on a Slurm queue instead of in the background on this computer
struct Queue {
	std::string partition;     ///< empty: the cluster's default
	std::string time;          ///< --time; empty: the queue's default
	std::string args;          ///< more sbatch options, as typed (e.g. --account=lab)
};

/// The commands, in the order they must run, each a single shell word list
/// (arguments quoted where needed). Empty if nothing is selected.
std::vector<std::string> commands(const Options& opt, const std::string& project = ".");

/// One shell command running all of them in turn, each followed by a line
/// "[exit N] <program>", and a final "=== finished ===".
std::string script(const Options& opt, const std::string& project = ".");

/// Where the GUI keeps a run's log: <project>/virtualization_<time>_<dryrun|convert>.log
std::string logPath(const std::string& project, bool convert);

/// A Slurm batch script (RELION's own, slurm_script.h: one task with opt.threads
/// cores, memory "auto", RELION_SLURM_PREAMBLE) running script(), its output
/// and errors going to `log`. False, with a message, if the queue cannot hold it.
bool slurmScript(const Options& opt, const std::string& project, const std::string& log, const Queue& q,
                 std::string& text, std::string& error_message);

/// The script's file beside its log: <log without .log>.sh
std::string slurmScriptPath(const std::string& log);

/// Slurm's job id in sbatch's answer ("Submitted batch job 123"), or "".
std::string submittedJobId(const std::string& sbatch_output);

} // namespace relion_virtualize

#endif
