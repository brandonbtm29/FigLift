/* macOS app launcher: runs a Python app inside this .app's own process, so the
   Dock, Cmd-Tab and the menu bar show the bundle's name and icon, not "Python".
   Settings come from Info.plist: LauncherPython (the venv's bin/python),
   LauncherArguments (array, e.g. ["-m", "myapp"]), LauncherWorkingDirectory (optional). */
#include <Python.h>
#include <CoreFoundation/CoreFoundation.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static char *cf_to_utf8(CFTypeRef v) {
    if (!v || CFGetTypeID(v) != CFStringGetTypeID()) return NULL;
    CFIndex n = CFStringGetMaximumSizeForEncoding(CFStringGetLength((CFStringRef)v), kCFStringEncodingUTF8) + 1;
    char *s = malloc((size_t)n);
    if (s && CFStringGetCString((CFStringRef)v, s, n, kCFStringEncodingUTF8)) return s;
    free(s);
    return NULL;
}

int main(int argc, char **argv) {
    CFBundleRef bundle = CFBundleGetMainBundle();
    char *python = cf_to_utf8(CFBundleGetValueForInfoDictionaryKey(bundle, CFSTR("LauncherPython")));
    char *workdir = cf_to_utf8(CFBundleGetValueForInfoDictionaryKey(bundle, CFSTR("LauncherWorkingDirectory")));
    CFTypeRef extra = CFBundleGetValueForInfoDictionaryKey(bundle, CFSTR("LauncherArguments"));
    if (!python || !extra || CFGetTypeID(extra) != CFArrayGetTypeID()) {
        fprintf(stderr, "launcher: Info.plist needs LauncherPython and LauncherArguments\n");
        return 78;
    }
    if (workdir) (void)chdir(workdir);

    /* Tell the app where its bundle is, so "Restart" can relaunch the bundle (open -n) instead of bare python. */
    CFURLRef url = CFBundleCopyBundleURL(bundle);
    char bundle_path[4096];
    if (url && CFURLGetFileSystemRepresentation(url, true, (UInt8 *)bundle_path, sizeof bundle_path))
        setenv("APP_BUNDLE_PATH", bundle_path, 1);
    if (url) CFRelease(url);

    CFIndex n_extra = CFArrayGetCount((CFArrayRef)extra);
    char **args = calloc((size_t)(n_extra + argc + 1), sizeof(char *));
    int n = 0;
    args[n++] = python;
    for (CFIndex i = 0; i < n_extra; i++) {
        char *a = cf_to_utf8(CFArrayGetValueAtIndex((CFArrayRef)extra, i));
        if (a) args[n++] = a;
    }
    for (int i = 1; i < argc; i++) {
        if (strncmp(argv[i], "-psn_", 5) != 0) args[n++] = argv[i];  /* old Finder process-serial arg */
    }

    PyStatus status;
    PyConfig config;
    PyConfig_InitPythonConfig(&config);
    /* Point Python at the venv's interpreter: sys.executable is a real python (pip, subprocesses
       and multiprocessing keep working) and the venv's site-packages are found through pyvenv.cfg. */
    status = PyConfig_SetBytesString(&config, &config.program_name, python);
    if (!PyStatus_Exception(status)) status = PyConfig_SetBytesString(&config, &config.executable, python);
    if (!PyStatus_Exception(status)) status = PyConfig_SetBytesArgv(&config, n, args);
    if (!PyStatus_Exception(status)) status = Py_InitializeFromConfig(&config);
    PyConfig_Clear(&config);
    if (PyStatus_Exception(status)) Py_ExitStatusException(status);
    return Py_RunMain();
}
