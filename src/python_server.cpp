#include "src/python_server.h"

#include <cerrno>
#include <cstdlib>
#include <iostream>
#include <fcntl.h>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

extern char **environ;

PythonServer::PythonServer(const std::string &executable, const std::string &name):
	executable(executable), name(name), fd(-1), pid(-1), may_start(true), has_failed(false)
{
	const char *env = getenv("RELION_PYTHON_SERVER");
	if (env != NULL && std::string(env) == "0")
		may_start = false;
}

PythonServer::~PythonServer()
{
	stop();
}

void PythonServer::start(const std::string &args)
{
	std::lock_guard<std::mutex> lock(mutex);
	if (!may_start || needsShell(args))
		return;
	may_start = false;   // one attempt
	has_failed = true;   // until it runs

	int sv[2];
	if (socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, sv) != 0)
		return;
	const int theirs = fcntl(sv[1], F_DUPFD_CLOEXEC, 3);   // (dup2 of 0 onto itself would leave it to be closed)
	close(sv[1]);

	posix_spawn_file_actions_t actions;
	posix_spawn_file_actions_init(&actions);
	posix_spawn_file_actions_adddup2(&actions, theirs, 0);
	std::string option = "--relion-server";
	char *argv[] = {&executable[0], &option[0], NULL};
	const int error = theirs < 0 ? EMFILE : posix_spawnp(&pid, executable.c_str(), &actions, NULL, argv, environ);
	posix_spawn_file_actions_destroy(&actions);
	if (theirs >= 0)
		close(theirs);
	if (error != 0)
	{
		pid = -1;
		close(sv[0]);
		return;
	}
	fd = sv[0];
	has_failed = false;
}

void PythonServer::stop()
{
	if (fd >= 0)
		close(fd);   // Python ends when it sees this
	fd = -1;
	if (pid > 0)
	{
		// at most five seconds; an idle server needs milliseconds
		for (int i = 0; i < 500 && waitpid(pid, NULL, WNOHANG) == 0; i++)
			usleep(10000);
	}
	pid = -1;
}

void PythonServer::giveUp()
{
	std::lock_guard<std::mutex> lock(mutex);
	if (fd < 0 && !has_failed)
		return;   // there was no server
	has_failed = false;
	may_start = false;
	stop();
	std::cerr << " WARNING: the Python process that keeps " << name << " loaded failed, and a separate call worked. "
	          << name << " is now started for every call, which is slower. RELION_PYTHON_SERVER=0 does so from the start."
	          << std::endl;
}

bool PythonServer::needsShell(const std::string &args)
{
	return args.find_first_of("$`*?[]{}~|&;<>()#!\n\r") != std::string::npos;
}

bool PythonServer::sendAll(const std::string &data)
{
	for (size_t done = 0; done < data.size(); )
	{
		const ssize_t n = send(fd, data.data() + done, data.size() - done, MSG_NOSIGNAL);
		if (n < 0 && errno == EINTR) continue;
		if (n <= 0) return false;
		done += n;
	}
	return true;
}

bool PythonServer::receive(char *data, size_t size)
{
	for (size_t done = 0; done < size; )
	{
		const ssize_t n = recv(fd, data + done, size - done, 0);
		if (n < 0 && errno == EINTR) continue;
		if (n <= 0) return false;
		done += n;
	}
	return true;
}

bool PythonServer::run(const std::string &args, const std::string &fn_log, std::string *output)
{
	if (needsShell(args) || fn_log.find('\n') != std::string::npos)
		return false;
	start(args);

	std::lock_guard<std::mutex> lock(mutex);
	if (fd < 0)
		return false;

	const std::string request = fn_log + "\n" + args;
	bool ok = sendAll(std::to_string(request.size()) + "\n" + request);

	// "<exit status> <bytes>\n"
	std::string header;
	for (char c = 0; ok && c != '\n' && header.size() < 64; )
	{
		ok = receive(&c, 1);
		header += c;
	}
	char *end = NULL;
	const long status = ok ? strtol(header.c_str(), &end, 10) : -1;
	const long size = ok ? strtol(end, &end, 10) : -1;
	if (!ok || *end != '\n' || size < 0)
	{
		stop();   // it crashed, or never started
		has_failed = true;
		return false;
	}

	std::string text(size, '\0');
	if (size > 0 && !receive(&text[0], size))
	{
		stop();
		has_failed = true;
		return false;
	}
	if (output != NULL)
		output->swap(text);
	has_failed = status != 0;
	return status == 0;
}
