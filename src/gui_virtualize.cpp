/***************************************************************************
 *
 * Author: "Jiang Lab"
 *
 * This complete copyright notice must be included in any revised version of the
 * source code. Additional authorship citations may be added, but existing
 * author citations must be preserved.
 ***************************************************************************/

#include "gui_virtualize.h"
#include "src/virtualize_project.h"
#include "src/slurm_script.h"

#include <FL/Fl.H>
#include <FL/fl_draw.H>
#include <FL/fl_ask.H>
#include <FL/Fl_Box.H>
#include <FL/Fl_Button.H>
#include <FL/Fl_Check_Button.H>
#include <FL/Fl_Input.H>
#include <FL/Fl_Int_Input.H>
#include <FL/Fl_Menu_Item.H>
#include <FL/Fl_Output.H>
#include <FL/Fl_Text_Buffer.H>
#include <FL/Fl_Text_Display.H>
#include <FL/Fl_Window.H>

#include <fcntl.h>
#include <signal.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

namespace {

const char INTRO[] =
	"Replaces files that RELION can recompute by small descriptors, in place:\n"
	" - particle stacks of Extract jobs (relion_stacks_to_virtual)\n"
	" - micrographs of MotionCorr jobs made with RELION_VIRTUAL_MOVIE_AVERAGES=real\n"
	"   (relion_movie_averages_to_virtual; older micrographs cannot be regenerated\n"
	"   exactly and are kept)\n"
	"A file is replaced only after it is reproduced bit for bit. Run a dry run first:\n"
	"it reports what would be replaced and how much space it would save.";

struct VirtualizeWindow {
	Fl_Window        *win;
	Fl_Check_Button  *particles, *movies, *float16_fix, *rebuild_unreadable, *use_slurm;
	Fl_Int_Input     *threads, *sample;
	Fl_Input         *queue, *time_limit, *sbatch_args;
	Fl_Button        *choose_queue;
	Fl_Output        *command;
	Fl_Button        *dry_btn, *convert_btn, *close_btn;
	Fl_Box           *status;
	Fl_Text_Buffer   *buffer;
	Fl_Text_Display  *log_view;

	std::string project, log_path, status_text, command_text, title_text, project_text;
	Fl_Box *project_box;
	pid_t pid;            ///< the background process on this computer, or -1
	std::string job_id;   ///< the Slurm job, or ""
	std::string slurm_end;   ///< Slurm's last word on the job once it ended ("gone": no longer listed)
	int   polls;
	long  log_offset;

	explicit VirtualizeWindow(const std::string &dir)
		: project(dir), pid(-1), polls(0), log_offset(0)
	{
		// The introduction's height depends on the display's font: measure it,
		// and lay everything else out below it
		const int W = 720, M = 15, inner = W - 2 * M;
		fl_font(FL_HELVETICA, 13);
		int tw = inner, th = 0;
		fl_measure(INTRO, tw, th, 0);
		int y = 10 + th + 8;
		const int log_h = 320;
		win = new Fl_Window(W, y + 26 + 26 * 4 + 10 + 22 + 26 + 10 + 30 + 10 + log_h + M,
		                    "Virtualize movie averages and particles");

		Fl_Box *intro = new Fl_Box(M, 10, inner, th, INTRO);
		intro->align(FL_ALIGN_LEFT | FL_ALIGN_INSIDE | FL_ALIGN_TOP);
		intro->labelfont(FL_HELVETICA);
		intro->labelsize(13);

		project_box = new Fl_Box(M, y, inner, 24, "");
		project_box->align(FL_ALIGN_LEFT | FL_ALIGN_INSIDE | FL_ALIGN_CLIP);
		project_box->labelfont(FL_HELVETICA_BOLD);
		project_box->labelsize(13);
		y += 26;

		particles = new Fl_Check_Button(M, y, 330, 24, "Particle stacks (Extract jobs)");
		particles->value(1);
		float16_fix = new Fl_Check_Button(360, y, 345, 24, "Accept the RELION 5.0-beta float16 fix");
		float16_fix->tooltip("Stacks written by RELION 5.0 betas hold a few pixels that the old float16 writer "
		                     "doubled. With this, such stacks are converted too, and those pixels come back "
		                     "corrected. Without it, they are kept.");
		y += 26;
		movies = new Fl_Check_Button(M, y, 330, 24, "Movie averages (MotionCorr jobs)");
		movies->value(1);
		rebuild_unreadable = new Fl_Check_Button(360, y, 345, 24, "Rebuild unreadable stacks (unverified)");
		rebuild_unreadable->tooltip("Stacks that cannot be read (I/O errors, damaged files) cannot be compared with "
		                            "their particles, so by default they are reported and kept. With this, they are "
		                            "replaced by descriptors computed from their micrographs with the job's recipe, "
		                            "centres and pixel size, unverified.");
		y += 26;
		threads = new Fl_Int_Input(M + 60, y, 60, 24, "Threads:");
		threads->value("8");
		sample = new Fl_Int_Input(W - M - 60, y, 60, 24, "Dry run: check only this many stacks per Extract job:");
		sample->value("0");
		sample->tooltip("A dry run reads every stack and recomputes it from its micrograph, which takes long on a\n"
		                "large project. With a number here, it checks that many stacks of each Extract job, spread\n"
		                "evenly over its micrographs, and estimates the savings of the whole job from them.\n"
		                "0: check every stack. Converting always checks every stack, whatever this says.");
		y += 26;
		use_slurm = new Fl_Check_Button(M, y, 145, 24, "Submit to Slurm");
		use_slurm->tooltip("Run on a node of a Slurm queue instead of in the background on this computer, with\n"
		                   "RELION's own Slurm script: one task with the threads above, memory from the queue's\n"
		                   "nodes, and the site lines of RELION_SLURM_PREAMBLE (module loads, ...). The script is\n"
		                   "kept beside the log in the project.");
		const char *default_queue = getenv("RELION_QUEUE_NAME");
		queue = new Fl_Input(M + 195, y, 100, 24, "Queue:");
		queue->value(default_queue ? default_queue : "");
		queue->tooltip("The Slurm partition; empty: the cluster's default.");
		choose_queue = new Fl_Button(M + 297, y, 60, 24, "Choose");
		choose_queue->callback(cb_choose_queue, this);
		time_limit = new Fl_Input(M + 425, y, 75, 24, "Time:");
		time_limit->tooltip("Slurm time limit (--time), e.g. 1-00:00:00; empty: the queue's default.\n"
		                    "A job stopped at its limit leaves the stacks it has not reached as they are.");
		sbatch_args = new Fl_Input(M + 575, y, inner - 575, 24, "sbatch:");
		sbatch_args->tooltip("More sbatch options, as you would type them, e.g. --account=mylab");
		for (Fl_Widget *w : {(Fl_Widget *)particles, (Fl_Widget *)movies, (Fl_Widget *)float16_fix,
		                     (Fl_Widget *)rebuild_unreadable, (Fl_Widget *)threads, (Fl_Widget *)sample,
		                     (Fl_Widget *)use_slurm})
		{
			w->callback(cb_options, this);
			w->when(FL_WHEN_CHANGED);
		}
		y += 26 + 10 + 22;   // room for the label above the command line

		command = new Fl_Output(M, y, inner, 26, "Equivalent command line:");
		command->align(FL_ALIGN_TOP_LEFT);
		command->textsize(12);
		y += 26 + 10;

		dry_btn = new Fl_Button(M, y, 110, 30, "Dry run");
		dry_btn->callback(cb_dry, this);
		convert_btn = new Fl_Button(M + 120, y, 110, 30, "Convert...");
		convert_btn->callback(cb_convert, this);
		status = new Fl_Box(M + 240, y, inner - 240 - 80, 30, "");
		status->align(FL_ALIGN_LEFT | FL_ALIGN_INSIDE | FL_ALIGN_CLIP);
		close_btn = new Fl_Button(W - M - 70, y, 70, 30, "Close");
		close_btn->callback(cb_close, this);
		y += 30 + 10;

		buffer = new Fl_Text_Buffer();
		log_view = new Fl_Text_Display(M, y, inner, log_h);
		log_view->buffer(buffer);
		log_view->textfont(FL_COURIER);
		log_view->textsize(12);

		win->callback(cb_close, this);
		win->resizable(log_view);
		win->end();
		setProject(dir);
	}

	void showAs(bool modal)
	{
		// Modality can only change while hidden
		if (win->shown() && (win->modal() != 0) != modal) win->hide();
		if (modal) win->set_modal(); else win->set_non_modal();
		win->show();
	}

	bool running() const { return pid >= 0 || !job_id.empty(); }

	/// Point the window at a project (only while nothing is running)
	void setProject(const std::string &dir)
	{
		project = dir;
		project_text = "Project: " + dir;
		project_box->label(project_text.c_str());
		title_text = "Virtualize: " + dir;
		win->label(title_text.c_str());
		if (!log_path.empty() && log_path.compare(0, dir.size() + 1, dir + "/") != 0)
		{
			buffer->text("");   // the previous project's log
			log_path.clear();
			setStatus("");
		}
		updateCommand();
		win->redraw();
	}

	relion_virtualize::Options options(bool convert) const
	{
		relion_virtualize::Options o;
		o.particles = particles->value();
		o.movie_averages = movies->value();
		o.accept_float16_fix = float16_fix->value();
		o.rebuild_unreadable = rebuild_unreadable->value();
		o.convert = convert;
		o.threads = atoi(threads->value());
		o.sample = atoi(sample->value());
		return o;
	}

	void updateCommand()
	{
		const std::vector<std::string> c = relion_virtualize::commands(options(false), project);
		command_text.clear();
		for (size_t i = 0; i < c.size(); i++)
			command_text += (i ? " ; " : "") + c[i];
		command->value(command_text.empty() ? "(nothing selected)" : command_text.c_str());
		const bool can_run = !c.empty() && !running();
		if (can_run) { dry_btn->activate(); convert_btn->activate(); }
		else { dry_btn->deactivate(); convert_btn->deactivate(); }
		if (particles->value()) sample->activate(); else sample->deactivate();
		for (Fl_Widget *w : {(Fl_Widget *)queue, (Fl_Widget *)choose_queue, (Fl_Widget *)time_limit,
		                     (Fl_Widget *)sbatch_args})
			if (use_slurm->value()) w->activate(); else w->deactivate();
	}

	void setStatus(const std::string &s)
	{
		status_text = s;
		status->label(status_text.c_str());
		status->redraw();
	}

	void start(bool convert)
	{
		const relion_virtualize::Options o = options(convert);
		if (relion_virtualize::commands(o, project).empty()) return;
		if (use_slurm->value()) { submit(o); return; }
		log_path = relion_virtualize::logPath(project, convert);

		const int fd = open(log_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
		if (fd < 0)
		{
			fl_alert("Cannot write the log %s.", log_path.c_str());
			return;
		}
		const std::string sh = relion_virtualize::script(o, project);
		const pid_t child = fork();
		if (child < 0)
		{
			close(fd);
			fl_alert("Cannot start the conversion.");
			return;
		}
		if (child == 0)
		{
			// Its own session: closing the window or the GUI does not stop it
			setsid();
			const int devnull = open("/dev/null", O_RDONLY);
			if (devnull >= 0) dup2(devnull, 0);
			dup2(fd, 1);
			dup2(fd, 2);
			execl("/bin/sh", "sh", "-c", sh.c_str(), (char *)NULL);
			_exit(127);
		}
		close(fd);
		pid = child;
		started();
		setStatus(std::string(convert ? "Converting" : "Dry run") + " running; log: " + logName());
	}

	void started()
	{
		log_offset = 0;
		polls = 0;
		slurm_end.clear();
		buffer->text("");
		status->labelcolor(FL_FOREGROUND_COLOR);
		updateCommand();
		Fl::add_timeout(1.0, cb_poll, this);
	}

	static std::string shellQuote(const std::string &s)
	{
		std::string out = "'";
		for (size_t i = 0; i < s.size(); i++)
		{
			if (s[i] == '\'') out += "'\\''";
			else out += s[i];
		}
		return out + "'";
	}

	/// Standard output and error of a short shell command; its exit status in `status`
	static std::string capture(const std::string &cmd, int &status)
	{
		std::string out;
		status = -1;
		FILE *p = popen((cmd + " 2>&1").c_str(), "r");
		if (p == NULL) return out;
		char buf[512];
		while (fgets(buf, sizeof(buf), p)) out += buf;
		status = pclose(p);
		return out;
	}

	/// The run as a Slurm job: the script beside the log, handed to sbatch
	void submit(const relion_virtualize::Options &o)
	{
		const std::string log = relion_virtualize::logPath(project, o.convert);
		relion_virtualize::Queue q;
		q.partition = queue->value();
		q.time = time_limit->value();
		q.args = sbatch_args->value();
		std::string text, error;
		if (!relion_virtualize::slurmScript(o, project, log, q, text, error))
		{
			fl_alert("Cannot submit to Slurm:\n%s", error.c_str());
			return;
		}
		const std::string script_path = relion_virtualize::slurmScriptPath(log);
		{
			std::ofstream f(script_path.c_str());
			if (!(f << text))
			{
				fl_alert("Cannot write the Slurm script %s.", script_path.c_str());
				return;
			}
		}
		int st;
		const std::string answer = capture("sbatch " + shellQuote(script_path), st);
		const std::string id = relion_virtualize::submittedJobId(answer);
		if (st != 0 || id.empty())
		{
			unlink(script_path.c_str());
			fl_alert("sbatch did not take the job:\n%s", answer.c_str());
			return;
		}
		log_path = log;
		job_id = id;
		started();
		buffer->text(("Submitted Slurm job " + job_id + " (" + script_path.substr(script_path.find_last_of('/') + 1) +
		              "); its output follows when it starts.\n").c_str());
		setStatus(std::string(o.convert ? "Converting" : "Dry run") + " as Slurm job " + job_id + "; log: " + logName());
	}

	/// The Slurm job's state, "" once Slurm no longer lists it, "?" if Slurm cannot be asked
	std::string slurmState() const
	{
		int st;
		std::string out = capture("squeue -h -j " + job_id + " -o %T", st);
		while (!out.empty() && (out[out.size() - 1] == '\n' || out[out.size() - 1] == ' ')) out.erase(out.size() - 1);
		if (st != 0) return (out.find("Invalid job id") != std::string::npos) ? "" : "?";
		return out;
	}

	/// Append what the log gained since last time; notice the process ending.
	void poll()
	{
		FILE *f = fopen(log_path.c_str(), "r");
		if (f != NULL)
		{
			fseek(f, log_offset, SEEK_SET);
			char chunk[8192];
			size_t n;
			std::string add;
			while ((n = fread(chunk, 1, sizeof(chunk), f)) > 0) add.append(chunk, n);
			log_offset = ftell(f);
			fclose(f);
			// Progress bars rewrite their line with '\r': keep the last state only
			std::string clean;
			for (size_t i = 0; i < add.size(); i++)
			{
				if (add[i] == '\r')
				{
					const size_t nl = clean.find_last_of('\n');
					clean.erase(nl == std::string::npos ? 0 : nl + 1);
				}
				else clean += add[i];
			}
			if (!clean.empty())
			{
				buffer->append(clean.c_str());
				log_view->insert_position(buffer->length());
				log_view->show_insert_position();
			}
		}

		char *all = buffer->text();
		const std::string text = all ? all : "";
		free(all);

		bool ended = false, lost = false;
		if (pid >= 0)
		{
			int st = 0;
			if (waitpid(pid, &st, WNOHANG) == pid) { pid = -1; ended = true; }
		}
		else if (!job_id.empty())
		{
			if (text.find("=== finished ===") != std::string::npos) ended = true;
			else if (!slurm_end.empty())
			{
				// Slurm said the job ended, and the log has been read since: it
				// did not finish (cancelled, out of time or memory, ...)
				ended = lost = true;
				buffer->append(("\nSlurm job " + job_id + " ended" + (slurm_end == "gone" ? "" : " (" + slurm_end + ")") +
				                " before the run finished.\n").c_str());
			}
			else if (polls++ % 10 == 0)
			{
				// Slurm is asked now and then; a job that ends without finishing leaves no line in the log
				const std::string state = slurmState();
				if (state.empty() || (state != "?" && state != "PENDING" && state != "RUNNING" && state != "CONFIGURING" &&
				                      state != "COMPLETING" && state != "SUSPENDED" && state != "REQUEUED" && state != "RESIZING"))
					slurm_end = state.empty() ? "gone" : state;   // decided at the next poll, after its last lines
				else if (state != "?")
				{
					const std::string s = status_text.substr(0, status_text.find(" as Slurm job "));
					setStatus(s + " as Slurm job " + job_id + " (" + state + "); log: " + logName());
				}
			}
		}
		if (ended)
		{
			job_id.clear();
			// Skipped jobs keep their files; make that impossible to miss
			const bool warned = lost || text.find(" WARNING: ") != std::string::npos ||
			                    text.find("DIFFERENT") != std::string::npos ||
			                    text.find("[exit 0]") == std::string::npos;
			setStatus(std::string(lost ? "Did NOT finish (see the log below): "
			                           : warned ? "Finished WITH WARNINGS (some files kept; see the log below): "
			                                    : "Finished; log: ") + logName());
			if (warned) status->labelcolor(FL_RED); else status->labelcolor(FL_FOREGROUND_COLOR);
			updateCommand();
			return;
		}
		Fl::repeat_timeout(1.0, cb_poll, this);
	}

	std::string logName() const { return log_path.substr(log_path.find_last_of('/') + 1); }

	static void cb_options(Fl_Widget *, void *v) { ((VirtualizeWindow *)v)->updateCommand(); }
	static void cb_poll(void *v) { ((VirtualizeWindow *)v)->poll(); }
	static void cb_dry(Fl_Widget *, void *v) { ((VirtualizeWindow *)v)->start(false); }

	// Slurm's queues, asked when clicked so that the idle counts are current
	static void cb_choose_queue(Fl_Widget *b, void *v)
	{
		VirtualizeWindow *w = (VirtualizeWindow *)v;
		const std::vector<slurmscript::Partition> parts = slurmscript::partitions();
		if (parts.empty())
		{
			fl_message("Slurm did not list any queues (sinfo).");
			return;
		}
		std::vector<std::string> labels;
		for (size_t i = 0; i < parts.size(); i++) labels.push_back(parts[i].label());
		std::vector<Fl_Menu_Item> items(parts.size() + 1);  // zero-filled: the last one ends the menu
		for (size_t i = 0; i < parts.size(); i++)
		{
			items[i].text = labels[i].c_str();
			if (!parts[i].up) items[i].flags = FL_MENU_INACTIVE;
		}
		const Fl_Menu_Item *m = items[0].popup(b->x(), b->y() + b->h());
		if (m != NULL) w->queue->value(parts[m - &items[0]].name.c_str());
	}

	static void cb_convert(Fl_Widget *, void *v)
	{
		VirtualizeWindow *w = (VirtualizeWindow *)v;
		const int ret = fl_choice(
			"Replace the verified files in this project by descriptors?\n\n"
			" - Only RELION builds with virtual data support can then read the project;\n"
			"   older builds fail with \"unsupported MRC mode\", and external programs\n"
			"   (cryoSPARC, crYOLO, ...) cannot read descriptors at all.\n"
			" - Virtual particles need their micrographs, and virtual micrographs need\n"
			"   their movies: keep those safe - they become the only copy of the data.\n"
			" - Files that are not reproduced bit for bit are kept.\n\n"
			"This reads every stack and regenerates every micrograph it replaces, which can\n"
			"take hours for a large project; it runs in the background (or on Slurm, if\n"
			"ticked). The dry run's sample does not apply: every stack is checked.",
			"Cancel", "Convert", NULL);
		if (ret == 1) w->start(true);
	}

	static void cb_close(Fl_Widget *, void *v)
	{
		VirtualizeWindow *w = (VirtualizeWindow *)v;
		if (w->running())
		{
			const int ret = fl_choice(w->job_id.empty()
			                          ? "The conversion is still running. It will carry on in the background\n"
			                            "after this window closes; its log is %s."
			                          : "The conversion is still on the Slurm queue, and carries on after this\n"
			                            "window closes; its log is %s.",
			                          "Keep window", "Close window", NULL, w->log_path.c_str());
			if (ret != 1) return;
		}
		// Hidden, not destroyed: polling (and reaping the process) carries on,
		// and the menu brings the same window back
		w->win->hide();
	}
};

} // namespace

void runVirtualizeDialog(const std::string &project_dir, bool modal)
{
	// One window, and so one conversion at a time, for the life of the GUI
	static VirtualizeWindow *instance = NULL;
	if (instance == NULL)
	{
		instance = new VirtualizeWindow(project_dir);
		instance->showAs(modal);
		if (modal) while (instance->win->shown()) Fl::wait();
		return;
	}
	if (instance->running() && instance->project != project_dir)
		fl_message("A conversion of %s is still running.\n"
		           "Only one conversion runs at a time; this window shows its progress.",
		           instance->project.c_str());
	else if (!instance->running())
		instance->setProject(project_dir);
	instance->showAs(modal);
	// A modal window's caller waits for it, as fl_choice() does; the
	// conversion itself carries on after it closes
	if (modal) while (instance->win->shown()) Fl::wait();
}
