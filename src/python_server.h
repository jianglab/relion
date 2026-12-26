#ifndef PYTHON_SERVER_H_
#define PYTHON_SERVER_H_

#include <mutex>
#include <string>
#include <sys/types.h>

/* One Python process that keeps Topaz or Blush loaded, for all the calls of this RELION process.
 *
 * Starting Python with PyTorch takes 15000 to 20000 file operations: seconds on a local disk, much longer on a network
 * file system, for each micrograph (Topaz) or reconstruction (Blush). Here that is paid once per (MPI) process.
 * The other side is scripts/python_server.py, started by "relion_python_topaz --relion-server" (or _blush); it runs
 * the same main() with the same arguments as a program of its own. RELION_PYTHON_SERVER=0 switches it off.
 *
 *   PythonServer server("relion_python_topaz", "Topaz");
 *   server.start(args);                         // does not wait: Python loads in the background
 *   if (!server.run(args, fn_log)) ...          // the caller starts the program itself, as without a server
 */
class PythonServer
{
public:
	PythonServer(const std::string &executable, const std::string &name);
	~PythonServer();   // ends the Python process

	PythonServer(const PythonServer&) = delete;
	PythonServer& operator=(const PythonServer&) = delete;

	// Start Python for calls with such arguments, if that was not done yet
	void start(const std::string &args);

	// Run the program with these arguments, written as for a shell. What it prints goes to fn_log, or to *output.
	// False if there is no server, or if it failed: then nothing is known about the results
	bool run(const std::string &args, const std::string &fn_log, std::string *output = NULL);

	// To be called after the caller had to start the program itself, and that worked: a server that failed is not used again
	void giveUp();

	bool isRunning() const { return fd >= 0; }

	// Could the arguments mean something else to a shell than words, quotes and backslashes?
	static bool needsShell(const std::string &args);

private:
	void stop();
	bool sendAll(const std::string &data);
	bool receive(char *data, size_t n);

	std::string executable, name;
	int fd;
	pid_t pid;
	bool may_start, has_failed;
	std::mutex mutex;
};

#endif
