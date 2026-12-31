#include <Python.h>
#include <cstdlib>

int TritonServerMain(int argc, char** argv);

int
main(int argc, char** argv)
{
  // CANN compiles graphs on Triton worker threads. Register the process main
  // thread with CPython before those workers import the compiler's modules.
  Py_InitializeEx(0);
  PyObject* threading = PyImport_ImportModule("threading");
  if (threading == nullptr) {
    PyErr_Print();
    Py_FinalizeEx();
    return EXIT_FAILURE;
  }
  Py_DECREF(threading);
  PyThreadState* main_thread = PyEval_SaveThread();
  const int result = TritonServerMain(argc, argv);
  if (Py_IsInitialized()) {
    PyEval_RestoreThread(main_thread);
    if (Py_FinalizeEx() < 0) {
      return EXIT_FAILURE;
    }
  }
  return result;
}
